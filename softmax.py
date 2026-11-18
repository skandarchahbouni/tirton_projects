"""
Row-wise softmax:  out[i][j] = exp(x[i][j]) / sum_k exp(x[i][k])      x, out: (M, N)

1. Triton GPU kernel (fused: one program per row, the whole row fits in one block)
2. Test comparing against PyTorch

For rows too long to fit in one block, see online_softmax.py.

Numerical stability: exp() overflows for large inputs (exp(1000) = inf in fp32).
Softmax doesn't change if you subtract the same constant from every element
of a row, so we subtract the row max first:
    softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
Now the largest exponent is exp(0) = 1, so nothing can overflow.

It's a reduction (like the dot product), but each row is reduced by ONE program,
so there are no race conditions and no partial sums across programs.
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Fused softmax: the whole row in one block
# ---------------------------------------------------------------------------
@triton.jit
def softmax_kernel(
    x_ptr, out_ptr,
    n_cols,
    stride_xm, stride_om,      # jump to the next row (columns are assumed contiguous)
    BLOCK_SIZE: tl.constexpr,  # power of 2 >= n_cols
):
    row = tl.program_id(axis=0)                 # one program per row

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols                        # BLOCK_SIZE is rounded up -> mask the tail

    # other=-inf: padded lanes don't affect the max, and exp(-inf) = 0
    # so they don't affect the sum either.
    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=float("-inf"))
    x = x.to(tl.float32)                        # compute in fp32 even for fp16 inputs

    # Three steps, all on data that stays in registers -> one read + one write
    # of global memory per element ("fused"; torch does several passes).
    x = x - tl.max(x, axis=0)                   # 1. subtract row max  (reduction)
    num = tl.exp(x)                             # 2. exponentiate      (elementwise)
    den = tl.sum(num, axis=0)                   # 3. sum               (reduction)
    out = num / den

    tl.store(out_ptr + row * stride_om + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2 and x.is_cuda
    assert x.stride(1) == 1, "columns must be contiguous"
    M, N = x.shape
    out = torch.empty_like(x)

    # tl.arange needs a power-of-2 size; the mask handles the extra lanes
    BLOCK_SIZE = triton.next_power_of_2(N)
    # Wider rows -> more threads per program to share the work
    num_warps = 4 if BLOCK_SIZE <= 2048 else (8 if BLOCK_SIZE <= 4096 else 16)

    softmax_kernel[(M,)](
        x, out,
        N,
        x.stride(0), out.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.manual_seed(0)
        M, N = 1823, 781                 # N not a power of 2 -> exercises the mask
        x = torch.randn((M, N), device="cuda")
        ref = torch.softmax(x, dim=1)

        out = softmax_triton(x)
        print("fused   allclose     :", torch.allclose(out, ref, atol=1e-6, rtol=1e-5))
        print("rows sum to 1        :", torch.allclose(out.sum(dim=1), torch.ones(M, device="cuda")))

        # Large values: without the max subtraction exp() would overflow to inf -> nan
        x_big = x * 1000
        out_big = softmax_triton(x_big)
        print("stable (x*1000) nan? :", torch.isnan(out_big).any().item())
        print("stable allclose      :", torch.allclose(out_big, torch.softmax(x_big, dim=1), atol=1e-6))
    else:
        print("CUDA not available - skipping Triton test.")
