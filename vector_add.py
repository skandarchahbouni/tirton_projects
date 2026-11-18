"""
Vector addition: out[i] = x[i] + y[i]

1. Triton GPU kernel
2. Test comparing against PyTorch

The vector is split into blocks of BLOCK_SIZE elements; each "program" (pid)
handles one block, and all programs run in parallel on the GPU. A mask guards
the last, partial block.
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Triton version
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
# 2. Test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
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
