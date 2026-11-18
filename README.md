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

---

## The core idea: memory and programs

Every kernel here answers the same two questions:

1. **What does each program handle?** A Triton kernel is launched as a *grid* of
   programs that run in parallel. Each one gets an ID (`tl.program_id`) and must
   work out, from that ID alone, which piece of the data is its job.
2. **Where is that piece in memory?** A tensor is just a flat 1D array of numbers.
   The program has to turn "my piece" (indices, a row, a tile) into **addresses**
   in that flat array, then `tl.load` / `tl.store` them.

The rest is arithmetic on the loaded values.

### 1. A tensor is a flat array

Take a 4 x 6 matrix. In this diagram each value is its own position in memory:

```
logical view (what you think of)          memory (what actually exists)

         col 0  1  2  3  4  5
row 0  [    0  1  2  3  4  5 ]            | 0  1  2  3  4  5 | 6  7  8  9 10 11 | 12 13 14 15 16 17 | 18 19 20 21 22 23 |
row 1  [    6  7  8  9 10 11 ]              \----- row 0 ----/ \----- row 1 ----/ \------ row 2 ----/ \------ row 3 ----/
row 2  [   12 13 14 15 16 17 ]
row 3  [   18 19 20 21 22 23 ]
```

This is the default **contiguous (row-major)** layout: rows are stored one after
another. To find element `x[i][j]` you need the **strides**, which say how many
elements to skip in memory to move one step along each dimension:

```
address of x[i][j] = x_ptr + i * stride_row + j * stride_col

here: stride_row = 6   (next row = 6 elements further)
      stride_col = 1   (next column = next element)

x[2][3]  ->  2*6 + 3*1 = 15    OK
```

In PyTorch: `x.stride()` returns `(6, 1)`.

### 2. 1D: each program handles a block of the vector (`vector_add.py`)

A vector of 10 elements, `BLOCK_SIZE = 4`, so `cdiv(10, 4) = 3` programs:

```
memory:   [ 0  1  2  3 | 4  5  6  7 | 8  9  .  . ]
            \-- pid 0 -/ \-- pid 1 -/ \-- pid 2 -/
                                            ^  ^
                                            past the end -> masked
```

Each program computes its own addresses:

```python
pid     = tl.program_id(0)                       # 0, 1 or 2
offsets = pid * BLOCK_SIZE + tl.arange(0, 4)     # pid 2 -> [8, 9, 10, 11]
mask    = offsets < 10                           #       -> [T, T, F,  F ]
x = tl.load(x_ptr + offsets, mask=mask)          # only 8 and 9 are actually read
```

`tl.arange` gives the whole block at once. Triton has no per-element loop:
one program = one block = one vector operation.

### 3. 2D: each program handles a tile of the matrix (`matrix_add.py`)

The same 4 x 6 matrix, tiles of `BLOCK_M = 2` rows by `BLOCK_N = 3` columns
gives a 2 x 2 grid of programs:

```
              cols 0-2     cols 3-5
            +-----------+-----------+
 rows 0-1   | pid (0,0) | pid (0,1) |
            +-----------+-----------+
 rows 2-3   | pid (1,0) | pid (1,1) |
            +-----------+-----------+
```

Program `(1, 1)` builds the addresses of its tile with broadcasting:

```python
offs_m = 1 * 2 + tl.arange(0, 2)       # rows   [2, 3]
offs_n = 1 * 3 + tl.arange(0, 3)       # cols   [3, 4, 5]

ptrs = x_ptr + offs_m[:, None] * 6 + offs_n[None, :] * 1

#   offs_m[:, None] * 6     offs_n[None, :] * 1        ptrs (offsets)
#        [[12],          +      [[3, 4, 5]]      =   [[15, 16, 17],
#         [18]]                                       [21, 22, 23]]
```

That tile in the matrix and in memory:

```
logical view                           memory

[  0  1  2 |  3  4  5 ]
[  6  7  8 |  9 10 11 ]                 0 ...... 12 13 14 15 16 17 18 19 20 21 22 23
[ 12 13 14 | 15 16 17 ]  <- tile                          ^^^^^^^^          ^^^^^^^^
[ 18 19 20 | 21 22 23 ]  <- tile                          row 2 part        row 3 part
```

**A tile is not one contiguous chunk of memory.** It is `BLOCK_M` short contiguous
pieces, one per row, `stride_row` apart. Inside each piece, neighbouring
elements are neighbours in memory, which is what makes GPU loads fast.

If the matrix size is not a multiple of the tile, the edge tiles use a 2D mask:
`(offs_m[:, None] < M) & (offs_n[None, :] < N)`.

### 4. Same memory, different view: why strides matter (`matrix_transpose.py`)

`x.T` copies nothing. It is the same memory with the strides swapped:
shape `(6, 4)`, strides `(1, 6)`.

```
x.T logical view          address of x.T[i][j] = i*1 + j*6

[ 0  6 12 18 ]
[ 1  7 13 19 ]            tile rows 0-1, cols 0-2  ->  [[0,  6, 12],
[ 2  8 14 20 ]                                          [1,  7, 13]]
[ 3  9 15 21 ]
[ 4 10 16 22 ]            memory:  0  1  .  .  .  .  6  7  .  .  .  . 12 13 ...
[ 5 11 17 23 ]                     ^  ^              ^  ^              ^  ^
```

The kernel code is identical. It just receives different strides. That is why
every kernel here takes strides as arguments instead of assuming `i * N + j`.
A stride of **0** means "every index maps to the same data", which is how
`batch_matmul.py` broadcasts one matrix across a whole batch.

### 5. Matmul: one program, one output tile, many input tiles (`matmul.py`)

Program `(pid_m, pid_n)` computes one tile of `C`. For that it needs a
horizontal strip of `A` and a vertical strip of `B`, which it reads tile by tile
by sliding its pointers along K:

```
            K -->                              N
       +----+----+----+----+             +----+----+
  A    | a0 | a1 | a2 | a3 |  pid_m      | b0 |    |
       +----+----+----+----+   strip     +----+    |       C tile = a0@b0 + a1@b1
         a_ptrs += BLOCK_K * stride_ak   | b1 |    |              + a2@b2 + a3@b3
         (move right)                    +----+    |
                                         | b2 |    |     b_ptrs += BLOCK_K * stride_bk
                                         +----+    |     (move down)
                                         | b3 |    |
                                         +----+----+
                                         pid_n strip
```

Every input value loaded into a program gets reused for a whole row or column
of the tile. That reuse is why tiling is fast.

### 6. What each kernel's programs handle

| Kernel | Grid | Each program handles | Reads from memory |
|---|---|---|---|
| `vector_add` | `cdiv(n, BLOCK)` | one block of the vector | one contiguous chunk per input |
| `dot_product` | `cdiv(n, BLOCK)` | one block, reduced to one partial sum | one chunk; writes 1 value |
| `matrix_add` | `(cdiv(M,BM), cdiv(N,BN))` | one tile | one tile per input |
| `matrix_transpose` | `(cdiv(M,BM), cdiv(N,BN))` | one tile | tile at `(i, j)`, writes it at `(j, i)` |
| `matmul` | `(cdiv(M,BM), cdiv(N,BN))` | one tile of C | a strip of A + a strip of B |
| `batch_matmul` | `(cdiv(M,BM), cdiv(N,BN), BATCH)` | one tile of C[b] | same, offset by `b * stride_batch` |
| `softmax` | `M` (rows) | one whole row | `row * stride_row + [0 .. N)` |
| `online_softmax` | `M` (rows) | one row, in chunks | the row, chunk by chunk, twice |
| `flash_attention` | `cdiv(N, BM)` (x `B*H`) | one tile of query rows | its Q tile once + all K/V tiles |

### The recipe

Every kernel in this repo follows the same steps:

1. `pid = tl.program_id(...)`: who am I?
2. `offs = pid * BLOCK + tl.arange(0, BLOCK)`: which indices are mine?
3. `ptrs = base + offs_row * stride_row + offs_col * stride_col`: where are they in memory?
4. `mask = offs < size`: which of them really exist?
5. `tl.load` → compute → `tl.store`.

---

## Full example: FlashAttention with batch and heads (`flash_attention.py`)

A small configuration, so every address can be written out:

```
B = 2 (batch)   H = 3 (heads)   N = 8 (sequence length)   D = 4 (head dim)
BLOCK_M = 4 (query rows per program)   BLOCK_N = 4 (key rows per loop step)
```

### The tensor in memory

`Q` has shape `(B, H, N, D) = (2, 3, 8, 4)`, which is 192 numbers. Contiguous strides:

```
stride_b = H*N*D = 96     (next batch element)
stride_h =   N*D = 32     (next head)
stride_n =     D =  4     (next sequence position)
stride_d =         1      (next feature)
```

So the flat memory is 6 attention matrices of `N x D = 32` numbers, one after another:

```
memory:  0       32      64      96      128     160     192
         | b0 h0 | b0 h1 | b0 h2 | b1 h0 | b1 h1 | b1 h2 |
                                         \______/
                                    zoom: Q[1, 1] (8 x 4)

                                    row 0:  128 129 130 131
                                    row 1:  132 133 134 135
                                    row 2:  136 137 138 139
                                    row 3:  140 141 142 143
                                    row 4:  144 145 146 147
                                    row 5:  148 149 150 151
                                    row 6:  152 153 154 155
                                    row 7:  156 157 158 159
```

`K`, `V` and `O` have the same shape and strides, so the same offsets apply to each of their own buffers.

### The grid: who does what

```
grid = (cdiv(N, BLOCK_M), B * H) = (2, 6)   ->   12 programs

                 pid_bh:   0       1       2       3       4       5
                 (b, h):  (0,0)   (0,1)   (0,2)   (1,0)   (1,1)   (1,2)
                        +-------+-------+-------+-------+-------+-------+
pid_m = 0 (rows 0-3)    |       |       |       |       |       |       |
                        +-------+-------+-------+-------+-------+-------+
pid_m = 1 (rows 4-7)    |       |       |       |       |   X   |       |
                        +-------+-------+-------+-------+-------+-------+
```

Each program handles **one tile of query rows of one (batch, head) attention matrix**.
Heads and batch elements are completely independent, so they're just more programs.

### Following program X: `pid_m = 1`, `pid_bh = 4`

**Step 1: which (batch, head)?** The second grid axis packs both:

```python
b = pid_bh // H = 4 // 3 = 1
h = pid_bh %  H = 4 %  3 = 1
q_base = q_ptr + b * stride_b + h * stride_h = q_ptr + 96 + 32 = q_ptr + 128
```

From here on, the program only works inside one `(N, D)` matrix, exactly like
`flash_attention_simple.py`.

**Step 2: load my Q tile once** (rows 4-7, all 4 features):

```python
offs_m = 1 * 4 + tl.arange(0, 4)    # [4, 5, 6, 7]
offs_d = tl.arange(0, 4)            # [0, 1, 2, 3]
q_ptrs = q_base + offs_m[:, None] * 4 + offs_d[None, :] * 1

#  q_ptrs (offsets)            in memory
#  [[144, 145, 146, 147],      ... 140 141 142 143 | 144 ............. 159 | 160 ...
#   [148, 149, 150, 151],                            \___ Q tile (16) ___/
#   [152, 153, 154, 155],
#   [156, 157, 158, 159]]
```

The tile spans all `D` features, so here it's one contiguous chunk of 16 numbers.

**Step 3: loop over K/V tiles.** Every query must see every key, so the program walks
over all of `K[1, 1]` and `V[1, 1]` in tiles of `BLOCK_N = 4` rows:

```
start_n = 0:  keys 0-3  ->  K offsets 128-143    V offsets 128-143
start_n = 4:  keys 4-7  ->  K offsets 144-159    V offsets 144-159
```

K is loaded **already transposed**, as `(D, BLOCK_N)`, by swapping which offsets
go down and which go across:

```python
cols   = start_n + tl.arange(0, 4)                     # start_n = 0 -> [0, 1, 2, 3]
k_ptrs = k_base + offs_d[:, None] * 1 + cols[None, :] * 4

#  k_ptrs (offsets)         = K[1,1] rows 0-3, arranged as K^T
#  [[128, 132, 136, 140],     <- feature 0 of keys 0, 1, 2, 3
#   [129, 133, 137, 141],     <- feature 1
#   [130, 134, 138, 142],
#   [131, 135, 139, 143]]
```

Same 16 addresses as the rows `128-143`, just a different arrangement, so
`tl.dot(q, k)` gives the `(4 x 4)` score tile `Q_tile @ K_tileᵀ` directly.
For each K/V tile the program then:

```
S     = Q_tile @ K_tile^T * scale         (4 x 4)  only exists in registers
m_new = max(m, rowmax(S))                          online softmax, per query row
P     = exp(S - m_new)
l     = l   * exp(m - m_new) + rowsum(P)
acc   = acc * exp(m - m_new) + P @ V_tile (4 x 4)
```

**Step 4: write my O tile once.** `O = acc / l` goes to the same offsets as the Q tile
(`144-159`), but in `O`'s buffer.

In total, program X read 16 numbers of Q, 32 of K and 32 of V, and wrote 16 of O.
The `8 x 8` score matrix was never stored anywhere.

### Why strides again: a `(B, N, H, D)` layout

Many models store attention inputs as `(B, N, H, D)` and view them as `(B, H, N, D)`
with `.transpose(1, 2)`. The shape is the same but the strides change:

```
stride_b = 96   stride_h = 4   stride_n = 12   stride_d = 1

program X:  q_base = 1*96 + 1*4 = 100
            Q tile rows 4-7  ->  148-151,  160-163,  172-175,  184-187
                                 \______/  \______/  \______/  \______/
                                 4 pieces, 12 apart (other heads in between)
```

The kernel code doesn't change at all. It just receives different strides.
