#include <cuda.h>
#include <torch/types.h>
#include <cuda_runtime.h>


// block (32, 1)
// grid (B, nh)

__global__ void fattn_kernel(const float* Q, 
                            const float* K, 
                            const float* V,       
                            int N, int d,  
                            const int Tc,
                            const int Tr,
                            const int Bc,
                            const int Br,
                            const float softmax_scale,
                            float* l, 
                            float* m,
                            float* O) {
    
    int tx = threadIdx.x;
    int thread_per_block = blockDim.x * blockDim.y;
    int bid = blockIdx.y * gridDim.x + blockIdx.x;
    
    const float* q_ptr = Q + bid * N * d;
    const float* k_ptr = K + bid * N * d;
    const float* v_ptr = V + bid * N * d;

    float* o_ptr = O + bid * N * d;

    extern __shared__ float shared_mem[];

    int offset = 0;
    float* q_shared = shared_mem + offset;
    offset += Br * d;
    float* k_shared = shared_mem + offset;
    offset += Bc * d;
    float* v_shared = shared_mem + offset;
    offset += Bc * d;
    float* s_shared = shared_mem + offset;

    for (int i = 0; i < Tc; i++) {

        // load K,V to shared mem
        for (int j = 0; j < d * Bc; j += thread_per_block) {
            k_shared[j + tx] = k_ptr[i * d  * Bc + j + tx];
            v_shared[j + tx] = v_ptr[i * d  * Bc + j + tx];
        }

        __syncthreads();
        for (int j = 0; j < Tr; j++) {
            // load Q to shared mem
            for (int k = 0; k < d * Br; k += thread_per_block) {
                q_shared[k + tx] = q_ptr[j * Br * d + k + tx];
            }

            __syncthreads();

            // calculate S = Q * K^T, find the max value in each row for softmax
            float local_max = -INFINITY;
            for (int c = 0; c < Bc; c += 1) {
                float acc = 0.f;
                for (int r = 0; r < d; r += 1) {
                    acc += q_shared[tx * d + r] * k_shared[c * d + r];
                }
                // * (1 / sqrt(d))
                s_shared[tx * Bc + c] = acc * softmax_scale;
                local_max = fmaxf(local_max, s_shared[tx * Bc + c]);
            }

            float row_sum = 0.f;
            for (int c = 0; c < Bc; c += 1) {
                s_shared[tx * Bc + c] = __expf(s_shared[tx * Bc + c] - local_max);
                row_sum += s_shared[tx * Bc + c];
            }

            float row_m_prev = m[bid * N + Br * j + tx];
            float row_l_prev = l[bid * N + Br * j + tx];

            // compute new m and l
            float global_max = max(row_m_prev, local_max);
            float row_l_cur = __expf(row_m_prev - global_max) * row_l_prev + __expf(local_max - global_max) * row_sum;

            for (int x = 0; x < d; x += 1) {
                float pv = 0.f;
                for (int y = 0; y < Bc; y++) {
                    pv += s_shared[tx * Bc + y] * v_shared[d * y + x];
                }
                o_ptr[(j * Br + tx) * d + x] = 
                    (1 / row_l_cur) * (__expf(row_m_prev - global_max) * row_l_prev * o_ptr[(j * Br + tx) * d + x])
                    + (1 / row_l_cur) * __expf(local_max - global_max) * pv;
            }

            m[bid * N + Br * j + tx] = global_max;
            l[bid * N + Br * j + tx] = row_l_cur;

        }
        __syncthreads();
    }
}

__global__ void fattn_kernel2(const float* Q, const float* K, const float* V, int N, int d, int Tc, int Tr, int Bc, int Br, float softmax_scale, float* l, float* m, float* O) {

    int tidx = threadIdx.x;
    int num_thread_per_block = blockDim.x * blockDim.y;
    int bid = blockIdx.y * gridDim.x + blockIdx.x;

    const float* q_ptr = Q + bid * N * d;
    const float* k_ptr = K + bid * N * d;
    const float* v_ptr = V + bid * N * d;

    float* o_ptr = O + bid * N * d;

    extern __shared__ float shared_mem[];
    int offset = 0;
    float* q_shared = shared_mem + offset;
    offset += Br * d;
    float* k_shared = shared_mem + offset;
    offset += Bc * d;
    float* v_shared = shared_mem + offset;
    offset += Bc * d;
    float* s_shared = shared_mem + offset;

    for (int i = 0; i < Tc; i++) {
        // load K,V to shared mem
        for (int j = 0; j < d * Bc; j += num_thread_per_block) {
            k_shared[j + tidx] = k_ptr[i * d * Bc + j + tidx];
            v_shared[j + tidx] = v_ptr[i * d * Bc + j + tidx];
        }
        __syncthreads();

        for (int j = 0; j < Tr; j++) {
            // load Q to shared mem
            for (int k = 0; k < Br * d; k += num_thread_per_block) {
                q_shared[k + tidx] = q_ptr[j * Br * d + k + tidx];
            }
            __syncthreads();

            // calculate S = Q * K^T
            float local_max = -INFINITY;
            for (int c = 0; c < Bc; c += 1) {
                float acc = 0.f;
                for (int r = 0; r < d; r += 1) {
                    acc += q_shared[tidx * d + r] * k_shared[c * d + r];
                }
                acc *= softmax_scale;
                s_shared[tidx * Bc + c] = acc;
                local_max = fmaxf(local_max, s_shared[tidx * Bc + c]);
            }

            float row_sum = 0.f;
            for (int y = 0; y < Bc; y += 1) {
                s_shared[tidx * Bc + y] = __expf(s_shared[tidx * Bc + y] - local_max);
                row_sum += s_shared[tidx * Bc + y];
            }

            float row_m_prev = m[bid * N + Br * j + tidx];
            float row_l_prev = l[bid * N + Br * j + tidx];

            float global_max = fmaxf(row_m_prev, local_max);
            float row_l_new = __expf(row_m_prev - global_max) * row_l_prev
                                + __expf(local_max - global_max) * row_sum;
            
            for (int x = 0; x < d; x += 1) {
                float pv = 0.f;
                for (int y = 0; y < Bc; y += 1) {
                    pv += s_shared[tidx * Bc + y] * v_shared[d * y + x];
                }

                o_ptr[(j * Br + tidx) * d + x] = (1 / row_l_new) * 
                    (__expf(row_m_prev - global_max) * row_l_prev * o_ptr[(j * Br + tidx) * d + x]
                    + __expf(local_max - global_max) * pv);
            }
            m[bid * N + Br * j + tidx] = global_max;
            l[bid * N + Br * j + tidx] = row_l_new;
        }
        __syncthreads();
    }
}



torch::Tensor forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    // TODO: determine Bc, Br dynamically
    const int Bc = 32; const int Br = 32;

    const int B = Q.size(0); const int nh = Q.size(1);
    const int N = Q.size(2); const int d = Q.size(3);

    const int Tc = ceil((float) N / Bc); const int Tr = ceil((float) N / Br);
    const float softmax_scale = 1.0 / sqrt(d);

    // Initialize O, l, m to HBM
    auto O = torch::zeros_like(Q);
    auto l = torch::zeros({B, nh, N});
    auto m = torch::full({B, nh, N}, -INFINITY);
    torch::Device device(torch::kCUDA);
    l = l.to(device); m = m.to(device);

    // Calculate SRAM size needed per block
    const int sram_size = (2 * Bc * d * sizeof(float)) + (Bc * Br * sizeof(float)) + (Br * d * sizeof(float));
    int max_sram_size;
    cudaDeviceGetAttribute(&max_sram_size, cudaDevAttrMaxSharedMemoryPerBlock, 0);
    printf("Max shared memory: %d, requested shared memory: %d \\n", max_sram_size, sram_size);

    dim3 grid_dim(B, nh);  // batch_size x num_heads
    dim3 block_dim(Bc);  // Bc threads per block

    fattn_kernel<<<grid_dim, block_dim, sram_size>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
        N, d, Tc, Tr, Bc, Br, softmax_scale,
        l.data_ptr<float>(), m.data_ptr<float>(), O.data_ptr<float>()
    );
    return O;
}