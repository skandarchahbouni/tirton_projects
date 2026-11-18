"""
Online softmax (row-wise):  out[i][j] = exp(x[i][j] - m_i) / l_i
    m_i = max_k x[i][k]            (row max, for numerical stability)
    l_i = sum_k exp(x[i][k] - m_i) (normalizer)

1. Triton GPU kernels
     A. scalar running stats:   one (m, l) pair per row, updated chunk by chunk
     B. per-lane running stats: one (m, l) pair per lane, merged at the end
2. Test comparing against PyTorch

WHY "ONLINE"
------------
The fused kernel in softmax.py needs the whole row in registers at once.
For long rows that doesn't fit, so the row has to be read in chunks.

Naive chunked softmax = 3 passes over the row:
    pass 1: m = max(x)
    pass 2: l = sum(exp(x - m))       <- needs the FINAL m before it can start
    pass 3: out = exp(x - m) / l

Online softmax computes m and l TOGETHER in one pass -> 2 passes total.
The trick: keep a running max m and a running sum l that is always
"relative to the current m". When a chunk brings a bigger max, fix the old sum:

    m_new = max(m, max(chunk))
    l_new = l * exp(m - m_new)  +  sum(exp(chunk - m_new))
            ^^^^^^^^^^^^^^^^^^
            l was a sum of exp(x - m). Multiplying by exp(m - m_new) turns
            every term into exp(x - m) * exp(m - m_new) = exp(x - m_new).

WORKED EXAMPLE  row = [1, 3 | 2, 5]   chunks of 2
    start           m = -inf   l = 0
    chunk [1, 3]    m_new = 3
                    l = 0 * exp(-inf)          + (e^(1-3) + e^(3-3))
                      = 0                      + 0.1353 + 1      = 1.1353
    chunk [2, 5]    m_new = 5
                    l = 1.1353 * exp(3 - 5)    + (e^(2-5) + e^(5-5))
                      = 1.1353 * 0.1353        + 0.0498 + 1
                      = 0.1537                 + 1.0498          = 1.2035
    check: e^-4 + e^-2 + e^-3 + e^0 = 0.0183 + 0.1353 + 0.0498 + 1 = 1.2035  OK

THE MERGE RULE (used by kernel B, and by FlashAttention)
---------------------------------------------------------
Two partial results (m1, l1) and (m2, l2) over disjoint parts of a row combine as
    m = max(m1, m2)
    l = l1 * exp(m1 - m) + l2 * exp(m2 - m)
The order doesn't matter, so the row can be split any way you like and merged later -
just like the partial sums of the dot product.
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1A. Scalar running stats
# ---------------------------------------------------------------------------
@triton.jit
def online_softmax_kernel(
    x_ptr, out_ptr,
    n_cols,
    stride_xm, stride_om,      # row strides (columns are assumed contiguous)
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)                 # one program per row
    x_row = x_ptr + row * stride_xm
    o_row = out_ptr + row * stride_om

    # Running max and running sum for the whole row. Shape (1,) so their type
    # stays the same across loop iterations (Triton requires that for
    # loop-carried values).
    m = tl.full((1,), float("-inf"), tl.float32)
    l = tl.zeros((1,), tl.float32)

    # Pass 1: running max + running (rescaled) sum
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        # other=-inf: padded lanes don't change the max and exp(-inf) = 0
        x = tl.load(x_row + offs, mask=mask, other=float("-inf")).to(tl.float32)

        m_new = tl.maximum(m, tl.max(x, axis=0))
        # Every chunk has >= 1 real element, so m_new is finite.
        # 1st iteration: exp(-inf - m_new) = 0 -> the empty old sum vanishes.
        l = l * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new

    # Pass 2: m and l are now final -> normalize and write
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(x_row + offs, mask=mask, other=float("-inf")).to(tl.float32)
        out = tl.exp(x - m) / l
        tl.store(o_row + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# 1B. Per-lane running stats, merged at the end
# ---------------------------------------------------------------------------
# In 1A every chunk does two cross-lane reductions (tl.max, tl.sum), which
# need the threads of the program to exchange values. Here each lane j keeps
# its OWN (m[j], l[j]) over the elements it sees (columns j, j+BLOCK, j+2*BLOCK...),
# which is purely elementwise. Only at the end are the BLOCK_SIZE partial
# results merged with the merge rule - one cross-lane reduction in total.
@triton.jit
def online_softmax_lanes_kernel(
    x_ptr, out_ptr,
    n_cols,
    stride_xm, stride_om,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    x_row = x_ptr + row * stride_xm
    o_row = out_ptr + row * stride_om
    NEG_INF = float("-inf")

    m = tl.full((BLOCK_SIZE,), NEG_INF, tl.float32)    # one running max per lane
    l = tl.zeros((BLOCK_SIZE,), tl.float32)            # one running sum per lane

    # Pass 1: elementwise online update, lane by lane
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(x_row + offs, mask=mask, other=NEG_INF).to(tl.float32)

        m_new = tl.maximum(m, x)
        # A lane that has only seen padding has m = m_new = -inf, and
        # (-inf) - (-inf) = nan. Guard it: such a lane contributes nothing.
        empty = m_new == NEG_INF
        alpha = tl.where(empty, 0.0, tl.exp(m - m_new))     # rescale old sum
        p = tl.where(empty, 0.0, tl.exp(x - m_new))         # new term
        l = l * alpha + p
        m = m_new

    # Merge the BLOCK_SIZE per-lane results into one (m_row, l_row):
    #   m_row = max_j m[j]
    #   l_row = sum_j l[j] * exp(m[j] - m_row)
    m_row = tl.max(m, axis=0)
    scale = tl.where(m == NEG_INF, 0.0, tl.exp(m - m_row))
    l_row = tl.sum(l * scale, axis=0)

    # Pass 2: normalize and write (same as 1A)
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(x_row + offs, mask=mask, other=NEG_INF).to(tl.float32)
        out = tl.exp(x - m_row) / l_row
        tl.store(o_row + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def _launch(kernel, x: torch.Tensor, BLOCK_SIZE: int) -> torch.Tensor:
    assert x.ndim == 2 and x.is_cuda
    assert x.stride(1) == 1, "columns must be contiguous"
    M, N = x.shape
    out = torch.empty_like(x)
    kernel[(M,)](x, out, N, x.stride(0), out.stride(0), BLOCK_SIZE=BLOCK_SIZE)
    return out


def online_softmax_triton(x: torch.Tensor, BLOCK_SIZE: int = 1024) -> torch.Tensor:
    return _launch(online_softmax_kernel, x, BLOCK_SIZE)


def online_softmax_lanes_triton(x: torch.Tensor, BLOCK_SIZE: int = 1024) -> torch.Tensor:
    return _launch(online_softmax_lanes_kernel, x, BLOCK_SIZE)


# ---------------------------------------------------------------------------
# 2. Test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.manual_seed(0)

        # Long rows, block much smaller than the row, length not a multiple of the block
        x = torch.randn((64, 100_003), device="cuda")
        ref = torch.softmax(x, dim=1)
        for name, fn in [("scalar", online_softmax_triton), ("lanes ", online_softmax_lanes_triton)]:
            out = fn(x, BLOCK_SIZE=1024)
            print(f"{name} allclose          :", torch.allclose(out, ref, atol=1e-6, rtol=1e-4))

        # Short rows (N < BLOCK_SIZE): most lanes in kernel B never see a real value
        # -> exercises the -inf guards
        xs = torch.randn((128, 300), device="cuda")
        print("lanes  short rows        :",
              torch.allclose(online_softmax_lanes_triton(xs), torch.softmax(xs, dim=1), atol=1e-6))

        # Large values: max grows across chunks -> the rescaling must be right
        xb = torch.randn((64, 50_000), device="cuda") * 1000
        refb = torch.softmax(xb, dim=1)
        print("scalar stable (x*1000)   :", torch.allclose(online_softmax_triton(xb), refb, atol=1e-6))
        print("lanes  stable (x*1000)   :", torch.allclose(online_softmax_lanes_triton(xb), refb, atol=1e-6))
    else:
        print("CUDA not available - skipping Triton test.")
