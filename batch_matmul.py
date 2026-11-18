"""
Batched matrix multiplication:  C[b] = A[b] @ B[b]   for every b
    A: (BATCH, M, K)    B: (BATCH, K, N)    C: (BATCH, M, N)

1. Triton GPU kernel
2. Test comparing against PyTorch

It's matmul.py with ONE extra grid axis:
  - axis 0, 1: which (BLOCK_M x BLOCK_N) tile of C       (same as matmul.py)
  - axis 2   : which batch element b                     (new)
Each program first jumps to the start of its own A[b], B[b], C[b] using the
batch stride, and from there it's exactly the 2D tiled matmul.
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Triton version
# ---------------------------------------------------------------------------
@triton.jit
def bmm_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # 3D grid: tile of C + batch index
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    pid_b = tl.program_id(axis=2)

    # ---- the only new part: move to this batch element's matrices ----
    # stride_ab = elements between A[b] and A[b+1] (= M*K if contiguous).
    # If a stride is 0, every b reads the SAME matrix -> broadcasting for free.
    a_ptr += pid_b * stride_ab
    b_ptr += pid_b * stride_bb
    c_ptr += pid_b * stride_cb

    # ---- from here on: identical to matmul.py ----
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak  # (BLOCK_M, BLOCK_K)
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn  # (BLOCK_K, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] + k0 < K)
        b_mask = (offs_k[:, None] + k0 < K) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


def bmm_triton(a: torch.Tensor, b: torch.Tensor,
               BLOCK_M: int = 64, BLOCK_N: int = 64, BLOCK_K: int = 32) -> torch.Tensor:
    assert a.ndim == 3 and b.ndim == 3
    assert a.shape[0] == b.shape[0], "batch sizes must match"
    assert a.shape[2] == b.shape[1], "inner dims must match"
    assert a.is_cuda and b.is_cuda
    assert min(BLOCK_M, BLOCK_N, BLOCK_K) >= 16, "tl.dot needs block dims >= 16"
    BATCH, M, K = a.shape
    _, _, N = b.shape
    c = torch.empty((BATCH, M, N), device=a.device, dtype=a.dtype)

    # One program per (tile of C, batch element)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), BATCH)
    bmm_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1), a.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        c.stride(0), c.stride(1), c.stride(2),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return c


# ---------------------------------------------------------------------------
# 2. Test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.manual_seed(0)
        BATCH, M, K, N = 8, 300, 200, 150             # not multiples of the blocks
        a = torch.randn((BATCH, M, K), device="cuda", dtype=torch.float16)
        b = torch.randn((BATCH, K, N), device="cuda", dtype=torch.float16)

        c = bmm_triton(a, b)
        ref = torch.bmm(a, b)
        print("shape          :", tuple(c.shape))
        print("max abs diff   :", (c - ref).abs().max().item())
        print("allclose       :", torch.allclose(c, ref, atol=1e-2, rtol=1e-2))

        # Broadcasting via stride 0: one weight matrix W shared by the whole batch.
        # expand() doesn't copy - it sets the batch stride to 0.
        W = torch.randn((K, N), device="cuda", dtype=torch.float16)
        W_b = W.expand(BATCH, K, N)
        print("W_b strides    :", W_b.stride())              # (0, N, 1)
        print("allclose (bcast):", torch.allclose(bmm_triton(a, W_b), a @ W, atol=1e-2, rtol=1e-2))
    else:
        print("CUDA not available - skipping Triton test.")
