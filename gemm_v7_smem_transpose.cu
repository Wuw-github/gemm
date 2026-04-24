#include <cuda.h>

#define M_NUM_PER_BLOCK 64
#define N_NUM_PER_BLOCK 64
#define K_NUM_PER_BLOCK 64
#define NUM_PER_THREAD 16
#define REF_TILE 4

#define M_NUM_PER_THREAD 4
#define K_NUM_PER_THREAD 4
#define N_NUM_PER_THREAD 4

#define LOAD_FLOAT4(ptr) reinterpret_cast<float4*>(&ptr)[0]

__global__ void cuda_sgemm(float* a_ptr, float* b_ptr, float* c_ptr, const int M, const int N, const int K) {
    int tidx = threadIdx.x;
    int tidy = threadIdx.y;

    float* a_ptr_s = a_ptr + blockIdx.y * M_NUM_PER_BLOCK * K;
    float* b_ptr_s = b_ptr + blockIdx.x * N_NUM_PER_BLOCK;s

    int tid = threadIdx.x + blockDim.x * threadIdx.y;

    int ctx = tid % 64;
    int cty = tid / 64;

    __shared__ float a_shared[K_NUM_PER_BLOCK][M_NUM_PER_BLOCK];
    __shared__ float b_shared[K_NUM_PER_BLOCK][N_NUM_PER_BLOCK];

    float a_reg[M_NUM_PER_THREAD] = {0.f};
    float b_reg[N_NUM_PER_THREAD] = {0.f};
    float a_reg_load[K_NUM_PER_THREAD] = {0.f};

    float tmp[M_NUM_PER_THREAD][M_NUM_PER_THREAD] = {0.f};


    for (int s = 0; s < K; s += K_NUM_PER_BLOCK) {
        for (int i = 0; i < M_NUM_PER_THREAD; i++) {
            // LOAD_FLOAT4(a_shared[tidy * M_NUM_PER_THREAD + i][tidx * K_NUM_PER_THREAD])
                // = LOAD_FLOAT4(a_ptr_s[(tidy * M_NUM_PER_THREAD + i) * K + s + tidx * K_NUM_PER_THREAD])
            LOAD_FLOAT4(a_reg_load[0]) 
                = LOAD_FLOAT4(a_ptr_s[(tidy * M_NUM_PER_THREAD + i) * K + s + tidx * K_NUM_PER_THREAD]);
            
            a_shared[tidx * K_NUM_PER_THREAD + 0][tidy * M_NUM_PER_THREAD + i] = a_reg_load[0];
            a_shared[tidx * K_NUM_PER_THREAD + 1][tidy * M_NUM_PER_THREAD + i] = a_reg_load[1];
            a_shared[tidx * K_NUM_PER_THREAD + 2][tidy * M_NUM_PER_THREAD + i] = a_reg_load[2];
            a_shared[tidx * K_NUM_PER_THREAD + 3][tidy * M_NUM_PER_THREAD + i] = a_reg_load[3];
        }
        for (int i = 0; i < K_NUM_PER_THREAD; i++) {
            LOAD_FLOAT4(b_shared[tidy * K_NUM_PER_THREAD + i][tidx * N_NUM_PER_THREAD])
                = LOAD_FLOAT4(b_ptr_s[(tidy * K_NUM_PER_THREAD + s + i) * N + tidx * N_NUM_PER_THREAD]);
        }
        __syncthreads();

        for (int k = 0; k < K_NUM_PER_BLOCK; k++) {
            // a_reg[0] = a_shared[tidy * M_NUM_PER_THREAD][k];
            // a_reg[1] = a_shared[tidy * M_NUM_PER_THREAD + 1][k];
            // a_reg[2] = a_shared[tidy * M_NUM_PER_THREAD + 2][k];
            // a_reg[3] = a_shared[tidy * M_NUM_PER_THREAD + 3][k];
            LOAD_FLOAT4(a_reg[0]) = LOAD_FLOAT4(a_shared[k][tidx * K_NUM_PER_THREAD])
            LOAD_FLOAT4(b_reg[0]) = LOAD_FLOAT4(b_shared[k][tidx * N_NUM_PER_THREAD])

            for (int i = 0; i < M_NUM_PER_THREAD) {
                for (int j = 0; j < N_NUM_PER_THREAD) {
                    tmp[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }
        __syncthreads();
    }

    float* c_ptr_s = c_ptr + blockIdx.y * M_NUM_PER_BLOCK * N + blockIdx.x * N_NUM_PER_BLOCK;
    for (int i = 0; i < M_NUM_PER_THREAD) {
        LOAD_FLOAT4(c_ptr_s[(tidy * M_NUM_PER_THREAD + i) * N + tidx * N_NUM_PER_THREAD]) 
            = LOAD_FLOAT4(tmp[i][0])
    }
}