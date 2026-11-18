"""
Matrix transpose: out[j][i] = x[i][j]      x: (M, N)  ->  out: (N, M)

1. Triton GPU kernel (2D grid of tiles)
2. Test comparing against PyTorch

The grid is 2D: each program (pid_m, pid_n) handles one BLOCK_M x BLOCK_N
tile of the input:
    1. load the tile
    2. transpose it (rows <-> cols)
    3. store it at the mirrored tile position (pid_n, pid_m) in the output
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Triton version
# ---------------------------------------------------------------------------
@triton.jit
def transpose_kernel(
    x_ptr, out_ptr,
    M, N,
    stride_xm, stride_xn,      # how many elements to jump to move 1 row / 1 col in x
    stride_om, stride_on,      # same for out (shape N x M)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # 2D grid: which tile am I?
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # (BLOCK_M,)  row indices
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # (BLOCK_N,)  col indices

    # Broadcasting builds a 2D grid of addresses:
    #   offs_m[:, None] has shape (BLOCK_M, 1)
    #   offs_n[None, :] has shape (1, BLOCK_N)
    #   -> sum has shape (BLOCK_M, BLOCK_N): element [a, b] points to x[offs_m[a], offs_n[b]]
    in_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
    in_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tile = tl.load(in_ptrs, mask=in_mask)               # (BLOCK_M, BLOCK_N)

    # Output is (N, M): its rows are our columns and vice versa.
    # Element [b, a] of this pointer block points to out[offs_n[b], offs_m[a]].
    out_ptrs = out_ptr + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on
    out_mask = (offs_n[:, None] < N) & (offs_m[None, :] < M)
    tl.store(out_ptrs, tl.trans(tile), mask=out_mask)   # (BLOCK_N, BLOCK_M)


def transpose_triton(x: torch.Tensor, BLOCK_M: int = 32, BLOCK_N: int = 32) -> torch.Tensor:
    assert x.ndim == 2 and x.is_cuda
    M, N = x.shape
    out = torch.empty((N, M), device=x.device, dtype=x.dtype)

    # One program per tile, laid out as a 2D grid
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    transpose_kernel[grid](
        x, out,
        M, N,
        x.stride(0), x.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.manual_seed(0)
        M, N = 1000, 777                 # deliberately not multiples of 32
        x = torch.rand((M, N), device="cuda")

        out = transpose_triton(x)
        print("shape        :", tuple(out.shape))             # (777, 1000)
        # No arithmetic, just data movement -> result must match EXACTLY
        print("equal x.T    :", torch.equal(out, x.T))

        # Strides make it work on non-contiguous inputs too (e.g. a slice)
        x_slice = x[:, ::2]
        print("equal (slice):", torch.equal(transpose_triton(x_slice), x_slice.T))
    else:
        print("CUDA not available - skipping Triton test.")
