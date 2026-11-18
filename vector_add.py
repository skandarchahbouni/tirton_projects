"""
Vector addition: out[i] = x[i] + y[i]

1. Plain Python reference (the "pseudo code")
2. Triton GPU kernel
3. Test comparing the two against PyTorch
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Plain Python version (reference / pseudo code)
# ---------------------------------------------------------------------------
def vector_add_python(x, y):
    """Sequential version: one element per loop iteration."""
    assert len(x) == len(y)
    n = len(x)
    out = [0] * n
    for i in range(n):
        out[i] = x[i] + y[i]
    return out


def vector_add_python_blocked(x, y, BLOCK_SIZE=4):
    """
    Same computation, but structured the way Triton thinks about it:
    the vector is split into blocks, and each "program" (pid) handles one block.
    On the GPU, all blocks run in parallel instead of in this outer loop.
    """
    n = len(x)
    out = [0] * n
    num_programs = (n + BLOCK_SIZE - 1) // BLOCK_SIZE  # ceil(n / BLOCK_SIZE)

    for pid in range(num_programs):              # <- the GPU runs these in parallel
        block_start = pid * BLOCK_SIZE
        offsets = [block_start + j for j in range(BLOCK_SIZE)]
        mask = [off < n for off in offsets]      # guard the last, partial block

        for off, m in zip(offsets, mask):        # <- Triton does this as one vector op
            if m:
                out[off] = x[off] + y[off]
    return out


# ---------------------------------------------------------------------------
# 2. Triton version
# ---------------------------------------------------------------------------
@triton.jit
def vector_add_kernel(
    x_ptr,            # pointer to first input
    y_ptr,            # pointer to second input
    out_ptr,          # pointer to output
    n_elements,       # vector length
    BLOCK_SIZE: tl.constexpr,  # elements handled by each program
):
    # Which block is this program responsible for?
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE

    # Offsets of all elements in this block (a vector, not a loop)
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # Mask out-of-bounds elements in the last block
    mask = offsets < n_elements

    # Load, compute, store
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    out = x + y
    tl.store(out_ptr + offsets, out, mask=mask)


def vector_add_triton(x: torch.Tensor, y: torch.Tensor, BLOCK_SIZE: int = 1024) -> torch.Tensor:
    assert x.shape == y.shape
    assert x.is_cuda and y.is_cuda, "Triton kernels need GPU tensors"
    out = torch.empty_like(x)
    n_elements = out.numel()

    # One program per block: grid = ceil(n / BLOCK_SIZE)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    vector_add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


# ---------------------------------------------------------------------------
# 3. Test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Python versions
    a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    b = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    print("python        :", vector_add_python(a, b))
    print("python blocked:", vector_add_python_blocked(a, b, BLOCK_SIZE=4))

    # Triton version
    if torch.cuda.is_available():
        torch.manual_seed(0)
        size = 98_432  # deliberately not a multiple of BLOCK_SIZE
        x = torch.rand(size, device="cuda")
        y = torch.rand(size, device="cuda")

        out_triton = vector_add_triton(x, y)
        out_torch = x + y

        print("triton[:5]    :", out_triton[:5].tolist())
        print("torch [:5]    :", out_torch[:5].tolist())
        print("max abs diff  :", (out_triton - out_torch).abs().max().item())
    else:
        print("CUDA not available - skipping Triton test.")
