# Triton kernels

A collection of GPU kernels written in [Triton](https://github.com/triton-lang/triton) for learning purposes, going from simple element-wise operations up to FlashAttention. Each file is self-contained, explained with comments, and includes a test that checks the result against PyTorch.

| File | Kernel |
|---|---|
| `vector_add.py` | Vector addition |
| `dot_product.py` | Dot product (reduction, two-stage and atomic) |
| `matrix_add.py` | Matrix addition (2D tiles, strides) |
| `matrix_transpose.py` | Matrix transpose |
| `matmul.py` | Tiled matrix multiplication |
| `batch_matmul.py` | Batched matrix multiplication |
| `softmax.py` | Fused row-wise softmax |
| `online_softmax.py` | Online softmax for long rows |
| `flash_attention_simple.py` | FlashAttention forward, single matrix |
| `flash_attention.py` | FlashAttention forward, batch + heads + causal |

## Running

Requires an NVIDIA GPU with CUDA, plus PyTorch and Triton:

```
pip install torch triton
python matmul.py
```
