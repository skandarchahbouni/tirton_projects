"""
Matrix addition: out[i][j] = x[i][j] + y[i][j]      x, y, out: (M, N)

1. Triton GPU kernel (2D grid of tiles, stride-aware)
2. Test comparing against PyTorch

A 2D grid of programs: each (pid_m, pid_n) handles one BLOCK_M x BLOCK_N tile.
It's vector add, but with 2D offsets and a 2D mask (like the transpose).
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Triton version
# ---------------------------------------------------------------------------
@triton.jit
def matrix_add_kernel(
    x_ptr, y_ptr, out_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # (BLOCK_M,)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # (BLOCK_N,)

    # Same 2D mask for all three matrices: they share the shape (M, N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    # ------------------------------------------------------------------
    # Building a 2D block of pointers - what this line really does
    # ------------------------------------------------------------------
    # GOAL: get the memory address of every element x[i][j] in this tile,
    #       for all i in offs_m and all j in offs_n, in ONE expression.
    #
    # STEP 0 - memory is 1D.
    #   A matrix is stored as a flat array. "Strides" say how many elements
    #   you jump in that flat array to move by one row or one column:
    #       address of x[i][j] = x_ptr + i * stride_xm + j * stride_xn
    #
    #   Row-major 4 x 5 matrix (torch default): stride_xm = 5, stride_xn = 1
    #       flat index:  0  1  2  3  4 | 5  6  7  8  9 | 10 11 12 13 14 | 15 ...
    #       element:    x00 x01 ...    | x10 x11 ...   | x20 x21 ...    | x30 ...
    #   e.g. x[2][1] -> 2*5 + 1*1 = 11
    #
    # Worked example: BLOCK_M = 2, BLOCK_N = 3, this program is pid_m = 1, pid_n = 0
    #       offs_m = [2, 3]        (rows of this tile)
    #       offs_n = [0, 1, 2]     (cols of this tile)
    #
    # STEP 1 - turn the 1D vectors into a column and a row.
    #   offs_m[:, None] -> shape (2, 1)       offs_n[None, :] -> shape (1, 3)
    #       [[2],                                 [[0, 1, 2]]
    #        [3]]
    #   ([:, None] adds an axis of size 1 at the end, [None, :] at the front,
    #    same as NumPy / PyTorch.)
    #
    # STEP 2 - multiply by the strides (still a column and a row).
    #   offs_m[:, None] * stride_xm  (= *5)   offs_n[None, :] * stride_xn  (= *1)
    #       [[10],                                [[0, 1, 2]]
    #        [15]]
    #   10 = start of row 2, 15 = start of row 3; 0, 1, 2 = offsets within a row.
    #
    # STEP 3 - add them: BROADCASTING expands (2,1) + (1,3) -> (2,3).
    #   The column is copied across, the row is copied down, then added:
    #       [[10, 10, 10],     [[0, 1, 2],      [[10, 11, 12],
    #        [15, 15, 15]]  +   [0, 1, 2]]   =   [15, 16, 17]]
    #   Entry [a][b] = offs_m[a]*stride_xm + offs_n[b]*stride_xn
    #               = flat index of x[offs_m[a]][offs_n[b]]          <- exactly the tile
    #
    # STEP 4 - add the base pointer.
    #   x_ptr + that matrix -> a (BLOCK_M, BLOCK_N) block of POINTERS:
    #       [[&x[2][0], &x[2][1], &x[2][2]],
    #        [&x[3][0], &x[3][1], &x[3][2]]]
    #   tl.load(x_ptrs) then fetches all 6 values at once, as a 2x3 tile.
    #   (Pointer arithmetic counts in ELEMENTS, not bytes: Triton scales by
    #    the dtype size for you, so +1 means "next float", not "next byte".)
    #
    # WHY STRIDES INSTEAD OF HARD-CODING "i * N + j":
    #   The same line works for any layout. If x were column-major
    #   (e.g. a transposed view) with M = 4: stride_xm = 1, stride_xn = 4
    #       [[2], [3]] * 1  +  [[0, 1, 2]] * 4  =  [[2, 6, 10],
    #                                               [3, 7, 11]]
    #   -> still the addresses of x[2][0..2] and x[3][0..2], just in a
    #      different place in memory. The kernel never needs to know the layout.
    #
    # The mask above is built with the SAME broadcasting trick:
    #   (offs_m[:, None] < M) & (offs_n[None, :] < N) -> (BLOCK_M, BLOCK_N) of
    #   True/False, one per pointer, so out-of-bounds pointers are never touched.
    # ------------------------------------------------------------------
    # Each matrix gets its OWN strides: they may have different memory layouts
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    o_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on

    x = tl.load(x_ptrs, mask=mask)       # (BLOCK_M, BLOCK_N)
    y = tl.load(y_ptrs, mask=mask)
    tl.store(o_ptrs, x + y, mask=mask)   # same tile position, no transpose


def matrix_add_triton(x: torch.Tensor, y: torch.Tensor,
                      BLOCK_M: int = 32, BLOCK_N: int = 32) -> torch.Tensor:
    assert x.shape == y.shape and x.ndim == 2
    assert x.is_cuda and y.is_cuda
    M, N = x.shape
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    matrix_add_kernel[grid](
        x, y, out,
        M, N,
        x.stride(0), x.stride(1),
        y.stride(0), y.stride(1),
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
        y = torch.rand((M, N), device="cuda")

        out = matrix_add_triton(x, y)
        # One float add per element, same as torch -> results match exactly
        print("equal x + y  :", torch.equal(out, x + y))

        # Mixed layouts: y is a transposed view (column-major), x is row-major.
        # Works because every tensor passes its own strides.
        yt = torch.rand((N, M), device="cuda").T      # shape (M, N), non-contiguous
        print("equal (mixed):", torch.equal(matrix_add_triton(x, yt), x + yt))
    else:
        print("CUDA not available - skipping Triton test.")
