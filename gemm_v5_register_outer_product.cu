#include <cuda.h>

#define M_NUM_PER_BLOCK 32
#define N_NUM_PER_BLOCK 32
#define K_NUM_PER_BLOCK 32
#define NUM_PER_THREAD 4

#define LOAD_FLOAT4(ptr) reinterpret_cast<float4>(&ptr)[0]

// block (8, 32)
// grid (N_NUM_PER_BLOCK / 32, M_NUM_PER_BLOCK / 32)

// use outer product
__global__ void cuda_sgemm(float* a_ptr, float* b_ptr, float* c_ptr, const int M, const int N, const int K) {
    int tidx = threadIdx.x;
    int tidy = threadIdx.y;

    float* a_ptr_start = a_ptr + blockIdx.y * K * M_NUM_PER_BLOCK;
    float* b_ptr_start = b_ptr + blockIdx.x * N_NUM_PER_BLOCK;

    __shared__ float a_shared[M_NUM_PER_BLOCK][K_NUM_PER_BLOCK];
    __shared__ float b_shared[K_NUM_PER_BLOCK][N_NUM_PER_BLOCK];

    constexpr int REG_NUM = sqrt(NUM_PER_THREAD);
    float a_reg[REG_NUM] = {0.f};
    float b_reg[REG_NUM] = {0.f};
    float tmp[REG_NUM][REG_NUM] = {0.0f};

    int tid = tidy * blockDim.x + tidx;

    int ctidx = tid % (M_NUM_PER_BLOCK / REG_NUM);
    int ctidy = tid / (M_NUM_PER_BLOCK / REG_NUM);

    for (int s = 0; s < K; s += K_NUM_PER_BLOCK) {
        LOAD_FLOAT4(a_shared[tidy][tidx * NUM_PER_THREAD])
            = LOAD_FLOAT4(a_ptr_start[tidy * K + s + tidx * NUM_PER_THREAD]);
        LOAD_FLOAT4(b_shared[tidy][tidx * NUM_PER_THREAD])
            = LOAD_FLOAT4(b_ptr_start[(tidy + s) * N + tidx * NUM_PER_THREAD]);
        
        __syncthreads();

        for (int k = 0; k < K_NUM_PER_BLOCK; k++) {
            
            a_reg[0] = a_shared[ctidy * REG_NUM][k];
            a_reg[1] = a_shared[ctidy * REG_NUM+ 1][k];
            b_reg[0] = b_shared[k][ctidx * REG_NUM];
            b_reg[1] = b_shared[k][ctidx * REG_NUM + 1];
            for (int i = 0; i < REG_NUM; i++) {
                for (int j = 0; j < REG_NUM; j++) {
                    tmp[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }
        __syncthreads();
    }

    float* c_ptr_start = c_ptr + blockDim.y * M_NUM_PER_BLOCK * N + blockDim.x * N_NUM_PER_BLOCK;

    for (int i = 0; i < REG_NUM; i++) {
        for (int j = 0; j < REG_NUM; j++) {
            c_ptr_start[(ctidy * REG_NUM + i) * N + ctidx * REG_NUM + j] = tmp[i][j];
        }
    }
}