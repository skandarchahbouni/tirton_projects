"""
FlashAttention forward - simplest version: ONE attention matrix.
No batch, no heads, no causal mask.

    O = softmax(Q @ K^T * scale) @ V          scale = 1 / sqrt(D)
    Q, K, V, O: (N, D)    N = sequence length, D = head dim

1. Triton GPU kernel
2. Test comparing against a plain PyTorch implementation

IDEA
----
Standard attention builds the full score matrix S = Q @ K^T of shape (N, N).
FlashAttention never stores it:

  - each program owns BLOCK_M rows of Q (one Q tile) and keeps them on-chip
  - it loops over K and V in tiles of BLOCK_N rows
  - per tile: scores S_tile = Q_tile @ K_tile^T  (BLOCK_M x BLOCK_N),
    online-softmax update, then accumulate P_tile @ V_tile

                 keys / values  ->
              +------+------+------+------+
     Q_tile   | S_0  | S_1  | S_2  | S_3  |   <- only ONE S_j exists at a time
  (BLOCK_M)   +------+------+------+------+
                @V_0   @V_1   @V_2   @V_3   -> summed into acc (BLOCK_M x D)

Per query row we keep (exactly like online_softmax.py, plus acc):
    m    running max of the scores
    l    running sum of exp(score - m)
    acc  running sum of exp(score - m) * v      (a D-vector)

For each K/V tile:
    m_new = max(m, rowmax(S_tile))
    alpha = exp(m - m_new)          # shrink factor for everything computed so far
    P     = exp(S_tile - m_new)
    l     = l   * alpha + rowsum(P)
    acc   = acc * alpha + P @ V_tile
    m     = m_new
At the end:  O = acc / l
"""

import math

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Triton version
# ---------------------------------------------------------------------------
@triton.jit
def flash_attn_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    N, sm_scale,
    stride_qn, stride_qd,
    stride_kn, stride_kd,
    stride_vn, stride_vd,
    stride_on, stride_od,
    D: tl.constexpr,               # head dim, power of 2 (tl.arange)
    BLOCK_M: tl.constexpr,         # query rows per program
    BLOCK_N: tl.constexpr,         # key/value rows per loop step
):
    pid = tl.program_id(axis=0)                     # which Q tile (1D grid)

    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)  # query rows of this program
    offs_n = tl.arange(0, BLOCK_N)                  # key rows within a K/V tile
    offs_d = tl.arange(0, D)

    # ---- load the Q tile once: (BLOCK_M, D) ----
    q_ptrs = q_ptr + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N, other=0.0)

    # ---- online softmax state, one value per query row ----
    m = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)

    # ---- loop over K/V tiles ----
    for start_n in range(0, N, BLOCK_N):
        cols = start_n + offs_n                     # key indices of this tile
        col_ok = cols < N

        # K tile, loaded already transposed: (D, BLOCK_N)
        # (pointer [d, j] -> K[cols[j], d], the trick from matrix_transpose.py)
        k_ptrs = k_ptr + offs_d[:, None] * stride_kd + cols[None, :] * stride_kn
        k = tl.load(k_ptrs, mask=col_ok[None, :], other=0.0)

        # scores: (BLOCK_M, D) @ (D, BLOCK_N) -> (BLOCK_M, BLOCK_N)
        s = tl.dot(q, k) * sm_scale
        s = tl.where(col_ok[None, :], s, float("-inf"))  # keys past N -> weight 0

        # online softmax update
        m_new = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp(m - m_new)                   # 1st iter: exp(-inf) = 0
        p = tl.exp(s - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)

        # V tile: (BLOCK_N, D)
        v_ptrs = v_ptr + cols[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=col_ok[:, None], other=0.0)

        # rescale old output, add this tile's contribution
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new

    # ---- normalize once and store ----
    o = acc / l[:, None]
    o_ptrs = o_ptr + offs_m[:, None] * stride_on + offs_d[None, :] * stride_od
    tl.store(o_ptrs, o.to(o_ptr.dtype.element_ty), mask=offs_m[:, None] < N)


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    BLOCK_M: int = 64, BLOCK_N: int = 64) -> torch.Tensor:
    assert q.ndim == 2 and q.shape == k.shape == v.shape
    assert q.is_cuda and k.is_cuda and v.is_cuda
    N, D = q.shape
    assert D in (16, 32, 64, 128), "D must be a power of 2 in [16, 128]"
    assert min(BLOCK_M, BLOCK_N) >= 16, "tl.dot needs block dims >= 16"

    o = torch.empty_like(q)
    grid = (triton.cdiv(N, BLOCK_M),)               # one program per Q tile
    flash_attn_kernel[grid](
        q, k, v, o,
        N, 1.0 / math.sqrt(D),
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        o.stride(0), o.stride(1),
        D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )
    return o


# ---------------------------------------------------------------------------
# 2. Test
# ---------------------------------------------------------------------------
def attention_reference(q, k, v):
    """Standard attention: builds the full (N, N) score matrix."""
    D = q.shape[-1]
    s = (q.float() @ k.float().T) / math.sqrt(D)    # (N, N)
    p = torch.softmax(s, dim=-1)
    return (p @ v.float()).to(q.dtype)


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.manual_seed(0)
        N, D = 1000, 64                             # N not a multiple of 64
        q = torch.randn((N, D), device="cuda", dtype=torch.float16)
        k = torch.randn((N, D), device="cuda", dtype=torch.float16)
        v = torch.randn((N, D), device="cuda", dtype=torch.float16)

        out = flash_attention(q, k, v)
        ref = attention_reference(q, k, v)
        print("shape        :", tuple(out.shape))
        print("max abs diff :", (out - ref).abs().max().item())
        print("allclose     :", torch.allclose(out, ref, atol=1e-2, rtol=1e-2))
    else:
        print("CUDA not available - skipping Triton test.")
