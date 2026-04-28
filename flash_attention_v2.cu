#include <cuda.h>
#include <torch/types.h>
#include <cuda_runtime.h>


// FlashAttention v2 forward
//
// vs. v1 (flash_attention.cu):
//   * loop order swapped:  Q is the OUTER loop (parallelized across blocks),
//                          K/V is the INNER loop (serial inside a block)
//   * each Q-tile is owned by ONE block; the online-softmax state
//     (row_m, row_l) lives in REGISTERS for the whole inner loop
//     -- no more reading/writing m, l to HBM every iteration
//   * the O accumulator stays in shared memory across the inner loop;
//     we only divide by l once at the very end
//   * grid = (Tr, B * nh)  -- the extra Tr dimension is the v2 trick:
//     longer sequence -> more blocks -> better SM occupancy
//
// Tensor layout: Q, K, V, O are [B, nh, N, d] row-major
// Assumes N % Br == 0 and N % Bc == 0 (no boundary handling, same as v1)

// block (Br, 1)
// grid  (Tr, B * nh)

__global__ void fattn_kernel_v2(const float* Q,
                                const float* K,
                                const float* V,
                                int N, int d,
                                const int Tc,
                                const int Tr,
                                const int Bc,
                                const int Br,
                                const float softmax_scale,
                                float* m_out,
                                float* l_out,
                                float* O) {

    int tx = threadIdx.x;                              // owns one row of Q-tile
    int thread_per_block = blockDim.x * blockDim.y;
    int q_block_idx = blockIdx.x;                      // which Q-tile (0..Tr-1)
    int bid = blockIdx.y;                              // flattened (batch, head)

    const float* q_ptr = Q + bid * N * d;
    const float* k_ptr = K + bid * N * d;
    const float* v_ptr = V + bid * N * d;
    float* o_ptr = O + bid * N * d;

    extern __shared__ float shared_mem[];
    int offset = 0;
    float* q_shared = shared_mem + offset; offset += Br * d;
    float* k_shared = shared_mem + offset; offset += Bc * d;
    float* v_shared = shared_mem + offset; offset += Bc * d;
    float* s_shared = shared_mem + offset; offset += Br * Bc;
    float* o_shared = shared_mem + offset;             // Br * d

    // 1. Load Q-tile ONCE for the entire K/V loop (this is the v2 win:
    //    Q stays resident, while v1 reloaded Q every outer iteration).
    for (int k = 0; k < Br * d; k += thread_per_block) {
        q_shared[k + tx] = q_ptr[q_block_idx * Br * d + k + tx];
    }

    // 2. Init O accumulator and online-softmax running state.
    //    row_m / row_l live in REGISTERS for the rest of the kernel.
    for (int x = 0; x < d; x++) {
        o_shared[tx * d + x] = 0.f;
    }
    float row_m = -INFINITY;
    float row_l = 0.f;

    __syncthreads();

    // 3. Inner loop over K/V tiles.
    for (int j = 0; j < Tc; j++) {

        // 3a. Load K[j] and V[j] into shared memory.
        for (int k = 0; k < Bc * d; k += thread_per_block) {
            k_shared[k + tx] = k_ptr[j * Bc * d + k + tx];
            v_shared[k + tx] = v_ptr[j * Bc * d + k + tx];
        }
        __syncthreads();

        // 3b. S[tx, c] = (Q[tx] . K[c]) * softmax_scale, track per-row max.
        float local_max = -INFINITY;
        for (int c = 0; c < Bc; c++) {
            float acc = 0.f;
            for (int r = 0; r < d; r++) {
                acc += q_shared[tx * d + r] * k_shared[c * d + r];
            }
            acc *= softmax_scale;
            s_shared[tx * Bc + c] = acc;
            local_max = fmaxf(local_max, acc);
        }

        // 3c. Online softmax update -- entirely in registers.
        //   new_m = max(row_m, local_max)
        //   alpha = exp(row_m - new_m)  -- rescale old accumulator
        //   P[tx, c] = exp(S[tx, c] - new_m)
        //   new_l = alpha * row_l + sum_c P[tx, c]
        float new_m = fmaxf(row_m, local_max);
        float alpha = __expf(row_m - new_m);

        float local_sum = 0.f;
        for (int c = 0; c < Bc; c++) {
            float p = __expf(s_shared[tx * Bc + c] - new_m);
            s_shared[tx * Bc + c] = p;
            local_sum += p;
        }
        float new_l = alpha * row_l + local_sum;

        // 3d. O accumulator update (UN-normalized; no division by l yet):
        //     O[tx, :] = alpha * O[tx, :] + P[tx, :] @ V[j, :, :]
        for (int x = 0; x < d; x++) {
            float pv = 0.f;
            for (int y = 0; y < Bc; y++) {
                pv += s_shared[tx * Bc + y] * v_shared[y * d + x];
            }
            o_shared[tx * d + x] = alpha * o_shared[tx * d + x] + pv;
        }

        row_m = new_m;
        row_l = new_l;

        __syncthreads();  // before next iteration overwrites k_shared / v_shared
    }

    // 4. Final normalization: divide O by l ONCE, then write to HBM.
    float inv_l = 1.f / row_l;
    for (int x = 0; x < d; x++) {
        o_ptr[(q_block_idx * Br + tx) * d + x] = o_shared[tx * d + x] * inv_l;
    }

    // 5. (Optional, for backward) save final m and l for this row.
    //    v2 typically saves L = m + log(l) instead, but we keep the same
    //    interface as v1 for easy comparison.
    int row_idx = bid * N + q_block_idx * Br + tx;
    m_out[row_idx] = row_m;
    l_out[row_idx] = row_l;
}


torch::Tensor forward_v2(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    // TODO: determine Bc, Br dynamically based on d and shared-memory budget
    const int Bc = 32;
    const int Br = 32;

    const int B  = Q.size(0);
    const int nh = Q.size(1);
    const int N  = Q.size(2);
    const int d  = Q.size(3);

    const int Tc = ceil((float)N / Bc);
    const int Tr = ceil((float)N / Br);
    const float softmax_scale = 1.0f / sqrt((float)d);

    auto O = torch::zeros_like(Q);
    // Allocate directly on the same device/dtype as Q -- avoids the
    // CPU -> CUDA copy that v1 did.
    auto l = torch::zeros({B, nh, N}, Q.options());
    auto m = torch::full({B, nh, N}, -INFINITY, Q.options());

    // shared mem layout (in floats):
    //   Q (Br*d) + K (Bc*d) + V (Bc*d) + S (Br*Bc) + O_accum (Br*d)
    const int sram_size =
        (Br * d + Bc * d + Bc * d + Br * Bc + Br * d) * sizeof(float);

    int max_sram_size;
    cudaDeviceGetAttribute(&max_sram_size, cudaDevAttrMaxSharedMemoryPerBlock, 0);
    printf("Max shared memory: %d, requested shared memory: %d\n",
           max_sram_size, sram_size);

    // The v2 difference: extra Tr dimension on the grid.
    // grid.y flattens (B, nh) so block bid = b * nh + h, matching layout
    // [B, nh, N, d].
    dim3 grid_dim(Tr, B * nh);
    dim3 block_dim(Br);

    fattn_kernel_v2<<<grid_dim, block_dim, sram_size>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
        N, d, Tc, Tr, Bc, Br, softmax_scale,
        m.data_ptr<float>(), l.data_ptr<float>(), O.data_ptr<float>()
    );
    return O;
}
