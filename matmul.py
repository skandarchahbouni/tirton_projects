"""
Tiled matrix multiplication:  C = A @ B
    A: (M, K)    B: (K, N)    C: (M, N)
    C[i][j] = sum_k A[i][k] * B[k][j]

1. Triton GPU kernel
2. Test comparing against PyTorch

How the tiling works - each program (pid_m, pid_n) computes ONE
BLOCK_M x BLOCK_N tile of C, walking along K in chunks of BLOCK_K:

              K                          N
        +--+--+--+--+            +----+----+
   A:   |a0|a1|a2|a3|  <- strip  | b0 |    |      C tile = a0@b0 + a1@b1
        +--+--+--+--+       B:   +----+    |             + a2@b2 + a3@b3
                                 | b1 |    |
                                 +----+    |      each a_k @ b_k is a small
                                 | b2 |    |      (BLOCK_M x BLOCK_K) @
                                 +----+    |      (BLOCK_K x BLOCK_N) matmul
                                 | b3 |    |
                                 +----+----+

It combines everything from the previous files:
  - 2D grid of output tiles + 2D pointer blocks + strides   (matrix add / transpose)
  - a reduction (the sum over k)                            (dot product)
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Triton version
# ---------------------------------------------------------------------------
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Which tile of C am I computing?
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # rows of C (and of A)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # cols of C (and of B)
    offs_k = tl.arange(0, BLOCK_K)                     # position inside a K chunk

    # Pointer blocks for the FIRST K chunk (same broadcasting trick as matrix_add.py)
    #   a_ptrs: (BLOCK_M, BLOCK_K) -> &A[offs_m[a]][offs_k[c]]
    #   b_ptrs: (BLOCK_K, BLOCK_N) -> &B[offs_k[c]][offs_n[b]]
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # Accumulate in float32 even if inputs are float16: summing many fp16
    # products in fp16 would lose a lot of precision.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Walk along K. Unlike the (pid_m, pid_n) tiles, this loop is sequential
    # INSIDE each program - it's the reduction, like the sum in the dot product.
    # No race condition here: each program owns its acc, nobody else writes to it.
    for k0 in range(0, K, BLOCK_K):
        # Masks: rows/cols in bounds AND the K index in bounds (last chunk may be partial).
        # other=0.0 -> out-of-bounds entries contribute 0 to the sum.
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] + k0 < K)
        b_mask = (offs_k[:, None] + k0 < K) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)    # (BLOCK_M, BLOCK_K)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)    # (BLOCK_K, BLOCK_N)

        # Small tile matmul, mapped onto the GPU's tensor cores.
        acc += tl.dot(a, b)                             # (BLOCK_M, BLOCK_N)

        # Slide both pointer blocks to the next K chunk:
        #   A moves RIGHT (along its columns), B moves DOWN (along its rows).
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Write the finished tile of C once (masked for edge tiles).
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


def matmul_triton(a: torch.Tensor, b: torch.Tensor,
                  BLOCK_M: int = 64, BLOCK_N: int = 64, BLOCK_K: int = 32) -> torch.Tensor:
    assert a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0]
    assert a.is_cuda and b.is_cuda
    # tl.dot needs every block dimension >= 16
    assert min(BLOCK_M, BLOCK_N, BLOCK_K) >= 16
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    # One program per tile of C
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return c


# ---------------------------------------------------------------------------
# 2. Test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.manual_seed(0)
        M, K, N = 1000, 777, 513                          # not multiples of the blocks
        a = torch.randn((M, K), device="cuda", dtype=torch.float16)
        b = torch.randn((K, N), device="cuda", dtype=torch.float16)

        c_triton = matmul_triton(a, b)
        c_torch = a @ b
        print("shape        :", tuple(c_triton.shape))
        print("max abs diff :", (c_triton - c_torch).abs().max().item())
        # Reduction + fp16 output -> compare with a tolerance (see dot_product.py)
        print("allclose     :", torch.allclose(c_triton, c_torch, atol=1e-2, rtol=1e-2))

        # Strides -> works with non-contiguous inputs, e.g. B given as a transposed view
        bt = torch.randn((N, K), device="cuda", dtype=torch.float16).T
        print("allclose (B.T):", torch.allclose(matmul_triton(a, bt), a @ bt, atol=1e-2, rtol=1e-2))
    else:
        print("CUDA not available - skipping Triton test.")
