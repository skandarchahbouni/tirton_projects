"""
FlashAttention - forward pass only.

    O = softmax(Q @ K^T * scale) @ V          scale = 1 / sqrt(D)
    Q, K, V, O: (B, H, N, D)   batch, heads, sequence length, head dim

1. Triton GPU kernel
2. Test comparing against a plain PyTorch implementation

WHY
---
Standard attention builds the full score matrix S = Q @ K^T of shape (N, N),
writes it to global memory, reads it back for softmax, writes P, reads it back
for P @ V. For N = 8192 that's 64M scores PER head - memory traffic dominates.

FlashAttention never materializes S. It's matmul.py + online_softmax.py fused:

  - each program owns BLOCK_M query rows (a Q tile) and keeps it on-chip
  - it walks over K and V in tiles of BLOCK_N rows (like the K loop in matmul)
  - for each tile: compute the scores S_tile = Q_tile @ K_tile^T  (BLOCK_M x BLOCK_N),
    update the online softmax stats per query row, and accumulate P_tile @ V_tile

                 keys / values  ->
              +------+------+------+------+
     Q_tile   | S_0  | S_1  | S_2  | S_3  |   <- only ONE S_j exists at a time,
  (BLOCK_M)   +------+------+------+------+      in registers
                 |      |      |      |
                @V_0   @V_1   @V_2   @V_3   -> summed into acc (BLOCK_M x D)

THE ONLINE UPDATE (online_softmax.py, plus the output accumulator)
------------------------------------------------------------------
Per query row i we keep:
    m_i   running max of the scores seen so far
    l_i   running sum of exp(score - m_i)
    acc_i running sum of exp(score - m_i) * v      (a D-vector)

For each new K/V tile:
    m_new = max(m_i, rowmax(S_tile))
    alpha = exp(m_i - m_new)                 # how much to shrink the old stuff
    P     = exp(S_tile - m_new)
    l_i   = l_i   * alpha + rowsum(P)
    acc_i = acc_i * alpha + P @ V_tile       # <- the new part vs online_softmax.py
    m_i   = m_new

acc_i must be rescaled for the same reason l_i is: its terms were weighted
by exp(score - m_old), they must become exp(score - m_new).
At the end:  O_i = acc_i / l_i   (the softmax denominator, applied once).
"""

import math

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Triton version
# ---------------------------------------------------------------------------
@triton.jit
def flash_attn_fwd_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    sm_scale,
    H, N,
    stride_qb, stride_qh, stride_qn, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_on, stride_od,
    HEAD_DIM: tl.constexpr,        # D, must be a power of 2 (tl.arange)
    BLOCK_M: tl.constexpr,         # query rows per program
    BLOCK_N: tl.constexpr,         # key/value rows per inner-loop step
    CAUSAL: tl.constexpr,          # query i may only attend to keys j <= i
):
    # 2D grid: axis 0 = which query tile, axis 1 = which (batch, head)
    pid_m = tl.program_id(axis=0)
    pid_bh = tl.program_id(axis=1)
    b = pid_bh // H
    h = pid_bh % H

    # Base pointers of this (batch, head)'s (N, D) matrices
    q_base = q_ptr + b * stride_qb + h * stride_qh
    k_base = k_ptr + b * stride_kb + h * stride_kh
    v_base = v_ptr + b * stride_vb + h * stride_vh
    o_base = o_ptr + b * stride_ob + h * stride_oh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)    # query rows of this program
    offs_n = tl.arange(0, BLOCK_N)                      # key rows within a K/V tile
    offs_d = tl.arange(0, HEAD_DIM)

    # Load the Q tile ONCE - it stays in registers for the whole loop.
    q_ptrs = q_base + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N, other=0.0)     # (BLOCK_M, D)

    # Online softmax state, one entry per query row (fp32 for accuracy)
    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

    # Causal: keys beyond the last query row of this tile are all masked,
    # so don't even visit those tiles (~2x less work overall).
    if CAUSAL:
        hi = tl.minimum((pid_m + 1) * BLOCK_M, N)
    else:
        hi = N

    for start_n in range(0, hi, BLOCK_N):
        cols = start_n + offs_n                           # key indices of this tile

        # K tile loaded ALREADY TRANSPOSED: (D, BLOCK_N), by swapping the roles of
        # the row/col offsets in the pointer arithmetic (as in matrix_transpose.py).
        k_ptrs = k_base + offs_d[:, None] * stride_kd + cols[None, :] * stride_kn
        k = tl.load(k_ptrs, mask=cols[None, :] < N, other=0.0)   # (D, BLOCK_N)

        # Scores for this tile only
        s = tl.dot(q, k) * sm_scale                       # (BLOCK_M, BLOCK_N), fp32

        # Masked scores -> -inf, so exp() makes them exactly 0
        s = tl.where(cols[None, :] < N, s, float("-inf"))            # past the end
        if CAUSAL:
            s = tl.where(offs_m[:, None] >= cols[None, :], s, float("-inf"))
        # Every tile has >= 1 unmasked key per row on the first iteration
        # (start_n = 0 <= any row), so m_new is always finite -> no nan.

        # ---- online softmax update (row-wise, axis=1) ----
        m_new = tl.maximum(m_i, tl.max(s, axis=1))        # (BLOCK_M,)
        alpha = tl.exp(m_i - m_new)                       # rescale factor for old state
        p = tl.exp(s - m_new[:, None])                    # (BLOCK_M, BLOCK_N)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # ---- accumulate P @ V ----
        v_ptrs = v_base + cols[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=cols[:, None] < N, other=0.0)   # (BLOCK_N, D)
        acc = acc * alpha[:, None]                        # rescale old output
        acc += tl.dot(p.to(v.dtype), v)                   # fp16 inputs, fp32 accumulate

        m_i = m_new

    # Apply the softmax denominator once, at the end
    acc = acc / l_i[:, None]

    o_ptrs = o_base + offs_m[:, None] * stride_on + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty), mask=offs_m[:, None] < N)


def flash_attention_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                           causal: bool = False,
                           BLOCK_M: int = 64, BLOCK_N: int = 64) -> torch.Tensor:
    assert q.shape == k.shape == v.shape and q.ndim == 4
    assert q.is_cuda and k.is_cuda and v.is_cuda
    B, H, N, D = q.shape
    assert D in (16, 32, 64, 128), "head dim must be a power of 2 in [16, 128]"
    assert min(BLOCK_M, BLOCK_N) >= 16, "tl.dot needs block dims >= 16"

    o = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(D)

    grid = (triton.cdiv(N, BLOCK_M), B * H)
    flash_attn_fwd_kernel[grid](
        q, k, v, o,
        sm_scale,
        H, N,
        *q.stride(), *k.stride(), *v.stride(), *o.stride(),
        HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, CAUSAL=causal,
        num_warps=4, num_stages=2,
    )
    return o


# ---------------------------------------------------------------------------
# 2. Test
# ---------------------------------------------------------------------------
def attention_reference(q, k, v, causal=False):
    """Standard attention: materializes the full (N, N) score matrix."""
    N, D = q.shape[-2], q.shape[-1]
    s = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(D)      # (B, H, N, N)
    if causal:
        mask = torch.ones(N, N, device=q.device, dtype=torch.bool).tril()
        s = s.masked_fill(~mask, float("-inf"))
    p = torch.softmax(s, dim=-1)
    return (p @ v.float()).to(q.dtype)


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.manual_seed(0)
        B, H, N, D = 2, 4, 1000, 64                       # N not a multiple of the blocks
        q = torch.randn((B, H, N, D), device="cuda", dtype=torch.float16)
        k = torch.randn((B, H, N, D), device="cuda", dtype=torch.float16)
        v = torch.randn((B, H, N, D), device="cuda", dtype=torch.float16)

        for causal in (False, True):
            out = flash_attention_triton(q, k, v, causal=causal)
            ref = attention_reference(q, k, v, causal=causal)
            print(f"causal={causal!s:5}  max abs diff:", (out - ref).abs().max().item(),
                  " allclose:", torch.allclose(out, ref, atol=1e-2, rtol=1e-2))

        # Strides: works on non-contiguous inputs, e.g. (B, N, H, D) layout viewed as (B, H, N, D)
        q2 = torch.randn((B, N, H, D), device="cuda", dtype=torch.float16).transpose(1, 2)
        k2 = torch.randn((B, N, H, D), device="cuda", dtype=torch.float16).transpose(1, 2)
        v2 = torch.randn((B, N, H, D), device="cuda", dtype=torch.float16).transpose(1, 2)
        print("non-contiguous  allclose:",
              torch.allclose(flash_attention_triton(q2, k2, v2), attention_reference(q2, k2, v2),
                             atol=1e-2, rtol=1e-2))
    else:
        print("CUDA not available - skipping Triton test.")
