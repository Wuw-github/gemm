# CUDA GEMM & FlashAttention — Learning Notes

A personal learning repo that walks through the classic CUDA SGEMM optimization journey
(from naive global-memory access to a double-buffered, register-tiled,
shared-memory-transposed kernel) and ends with a from-scratch FlashAttention v1 forward
kernel.

> This is a **study repo** — code is meant to mirror the steps in the tutorial videos.
> Several intermediate versions intentionally contain compile errors / bugs that get
> fixed in the next version. Don't copy these kernels into production verbatim; read
> them alongside the videos and treat the diff between versions as the lesson.

## Credits

All credit for the teaching content goes to the bilibili creator whose video series
this repo follows:

- **bilibili**: <https://space.bilibili.com/218427631/lists>

Please go subscribe / give them a 三连 if you find the material useful.

## Project layout

| File | Topic |
| --- | --- |
| `cpu_gemm.cpp` | Reference CPU SGEMM (the ground truth to compare against). |
| `gemm_v0_global.cu` | Naive kernel: each thread computes one C element directly from global memory. |
| `gemm_v1_sharedmem.cu` | First attempt at shared-memory tiling (whole-K tile staged into smem). |
| `gemm_v2_sharedmem.cu` | Proper K-direction tiling (`TILE × TILE` blocks, looped over K). |
| `gemm_v3_increase_work_per_thread.cu` | Increase work per thread (`STRIDE × STRIDE` outputs per thread). |
| `gemm_v4_using_float4.cu` | Vectorized loads with `float4` to widen smem traffic. |
| `gemm_v5_register_outer_product.cu` | Register-level outer product (load A/B fragments to registers, accumulate `2×2`). |
| `gemm_v6_register_outer_product_float4.cu` | Bigger thread tile (`4×4`) with `float4` register loads. |
| `gemm_v7_smem_transpose.cu` | Transpose A while staging into smem so the inner loop can issue `float4` loads on both A and B. |
| `gemm_v8_double_buffer.cu` | Double-buffered shared memory: overlap the next tile's load with the current tile's compute. |
| `flash_attention.cu` | FlashAttention v1 forward kernel (Q in inner loop, K/V in outer loop) for use as a PyTorch CUDA extension. |

## Optimization ladder (v0 → v8)

Each step targets a specific bottleneck identified in the previous one:

1. **v0 — global memory only**
   Every MAC re-reads A and B from global memory. Memory-bound.
2. **v1 / v2 — shared-memory tiling**
   Cooperatively load a tile of A and B into `__shared__`, then reuse `BLOCK_SIZE` times.
   v2 fixes v1 by tiling the K dimension (the practical, scalable form).
3. **v3 — work per thread**
   One thread now produces `STRIDE × STRIDE` outputs; reuses A/B fragments in registers,
   reduces instruction overhead.
4. **v4 — `float4` vectorized loads**
   Replace 4 scalar loads with 1 128-bit `LD.E.128`, halving the number of memory
   instructions and improving coalescing.
5. **v5 / v6 — register outer product**
   Hoist the inner reduction into registers. Each step over K loads a column slice of
   A and a row slice of B into registers and does an outer product into a `m × n` accumulator.
   v6 grows the thread tile to `4 × 4` with full `float4` loads.
6. **v7 — shared-memory transpose of A**
   Stage A *transposed* into smem so that, in the inner loop, both A and B can be
   issued as contiguous `float4` loads. Eliminates the asymmetry that limited v6.
7. **v8 — double buffering**
   Use two shared-memory buffers (`a_shared[2]`, `b_shared[2]`) and ping-pong between
   them: while the math units consume buffer `i ^ 1`, the LSU is already populating
   buffer `i` for the next K-tile. Hides global → smem latency.

## FlashAttention (v1 forward)

`flash_attention.cu` implements the v1 forward pass:

- **Grid**: `(B, nh)` — one block per (batch, head)
- **Block**: `(Bc, 1)` — one thread per row of the Br × Bc score tile
- **Algorithm**:
  - Outer loop over K/V tiles of size `Bc`
  - Inner loop over Q tiles of size `Br`
  - Online softmax with running `m` (max) and `l` (denominator) kept in HBM so they
    survive across outer-loop iterations
  - Output `O` is updated in-place using the standard rescaling formula

The host-side entry point `forward(Q, K, V)` is meant to be bound via
`torch::extension`/`pybind11` so the kernel can be called from PyTorch.

> **Heads up**: the kernel and a second draft `fattn_kernel2` are written for study.
> Known issues that the videos walk through (and that are good practice to spot
> yourself before reading the answer):
> - argument-order mismatches between host call and kernel signature
> - `softmax_scale` typing
> - missing `__syncthreads()` between Q-tile reads and the next iteration's writes
> - whether `m` and `l` are written back inside the inner loop
>
> Treat them as exercises rather than a drop-in library.

## Build

These files are written as standalone compilation units for study; there is no top-level
build system. To compile any single GEMM kernel for inspection / SASS dump:

```bash
nvcc -O3 -arch=sm_80 -c gemm_v8_double_buffer.cu -o gemm_v8.o
# or generate PTX / SASS:
nvcc -O3 -arch=sm_80 -ptx gemm_v8_double_buffer.cu
nvcc -O3 -arch=sm_80 -cubin gemm_v8_double_buffer.cu \
    && cuobjdump --dump-sass gemm_v8_double_buffer.cubin
```

For `flash_attention.cu` you'll need the libtorch headers in your include path. The
typical pattern is to wrap it with a `setup.py` using `torch.utils.cpp_extension`:

```python
from torch.utils.cpp_extension import load
fa = load(name="flash_attention",
          sources=["flash_attention.cu"],
          extra_cuda_cflags=["-O3"])
O = fa.forward(Q, K, V)  # Q, K, V: [B, nh, N, d] on CUDA
```

(Adjust `Bc`, `Br`, and the kernel/host signatures first — see the bug list above.)

## License

Personal learning repo, no license attached. The teaching ideas / kernel structures
follow the bilibili series linked above; please credit the original creator if you
re-share.
