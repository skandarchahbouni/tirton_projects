"""
Dot product (a vector reduction): result = sum_i x[i] * y[i]

1. Plain Python reference (the "pseudo code")
2. Triton GPU kernels (two ways to combine per-block results)
3. Test comparing against PyTorch
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Plain Python version (reference / pseudo code)
# ---------------------------------------------------------------------------
def dot_python(x, y):
    """Sequential version: one running sum."""
    assert len(x) == len(y)
    acc = 0
    for i in range(len(x)):
        acc += x[i] * y[i]
    return acc


def dot_python_blocked(x, y, BLOCK_SIZE=4):
    """
    Same computation, structured the way Triton does it.

    Unlike vector add, the outputs of the blocks are NOT independent:
    every block contributes to the same single number. So it's two stages:
      stage 1: each program (pid) reduces its block to ONE partial sum
      stage 2: combine the partial sums into the final result
    """
    n = len(x)
    num_programs = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    partials = [0] * num_programs

    # Stage 1 - on the GPU these programs run in parallel
    for pid in range(num_programs):
        block_start = pid * BLOCK_SIZE
        offsets = [block_start + j for j in range(BLOCK_SIZE)]
        mask = [off < n for off in offsets]

        # load with mask: out-of-bounds lanes become 0, so they don't affect the sum
        xs = [x[off] if m else 0 for off, m in zip(offsets, mask)]
        ys = [y[off] if m else 0 for off, m in zip(offsets, mask)]

        products = [a * b for a, b in zip(xs, ys)]  # elementwise, like vector add
        partials[pid] = sum(products)               # in-block reduction (tl.sum)

    # Stage 2 - combine the per-block results
    return sum(partials)


# ---------------------------------------------------------------------------
# 2. Triton version
# ---------------------------------------------------------------------------

# Option A: each program writes its partial sum, the host (or a 2nd kernel) sums them.
# Deterministic: same input -> bit-identical result every run.
@triton.jit
def dot_partial_kernel(
    x_ptr, y_ptr, partial_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # other=0.0 -> masked lanes contribute nothing to the sum
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)

    block_sum = tl.sum(x * y, axis=0)       # reduce the whole block to a scalar
    tl.store(partial_ptr + pid, block_sum)  # one value per program


def dot_triton_two_stage(x: torch.Tensor, y: torch.Tensor, BLOCK_SIZE: int = 1024) -> torch.Tensor:
    assert x.shape == y.shape and x.ndim == 1
    assert x.is_cuda and y.is_cuda
    n = x.numel()
    num_programs = triton.cdiv(n, BLOCK_SIZE)
    partials = torch.empty(num_programs, device=x.device, dtype=torch.float32)

    dot_partial_kernel[(num_programs,)](x, y, partials, n, BLOCK_SIZE=BLOCK_SIZE)
    return partials.sum()  # stage 2: small reduction over num_programs values


# Option B: each program atomically adds its partial sum into a single output.
# One kernel launch, but the order of additions varies between runs, so the
# last few bits of a float result can differ from run to run.
@triton.jit
def dot_atomic_kernel(
    x_ptr, y_ptr, out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)

    block_sum = tl.sum(x * y, axis=0)
    tl.atomic_add(out_ptr, block_sum)       # out[0] += block_sum, safely across programs


def dot_triton_atomic(x: torch.Tensor, y: torch.Tensor, BLOCK_SIZE: int = 1024) -> torch.Tensor:
    assert x.shape == y.shape and x.ndim == 1
    assert x.is_cuda and y.is_cuda
    n = x.numel()
    out = torch.zeros(1, device=x.device, dtype=torch.float32)  # must start at 0

    grid = (triton.cdiv(n, BLOCK_SIZE),)
    dot_atomic_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out[0]


# ---------------------------------------------------------------------------
# 3. Test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    b = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    print("python        :", dot_python(a, b))                       # 3850
    print("python blocked:", dot_python_blocked(a, b, BLOCK_SIZE=4))  # 3850

    if torch.cuda.is_available():
        torch.manual_seed(0)
        size = 98_432  # deliberately not a multiple of BLOCK_SIZE
        x = torch.rand(size, device="cuda", dtype=torch.float32)
        y = torch.rand(size, device="cuda", dtype=torch.float32)

        ref = torch.dot(x, y)
        two_stage = dot_triton_two_stage(x, y)
        atomic = dot_triton_atomic(x, y)

        print("torch.dot     :", ref.item())
        print("triton 2-stage:", two_stage.item())
        print("triton atomic :", atomic.item())
        # Float sums depend on addition order, so compare with a tolerance, not ==
        print("2-stage close :", torch.allclose(two_stage, ref, rtol=1e-4))
        print("atomic close  :", torch.allclose(atomic, ref, rtol=1e-4))
    else:
        print("CUDA not available - skipping Triton test.")
