#include <cuda.h>

#define M_NUM_PER_BLOCK 32
#define N_NUM_PER_BLOCK 32
#define K_NUM_PER_BLOCK 32
#define NUM_PER_THREAD 4

#define LOAD_FLOAT4(ptr) reinterpret_cast<float4*>(&(ptr))[0]


// block (8, 32)
// grid (N_NUM_PER_BLOCK / 32, M_NUM_PER_BLOCK / 32)
__global__ void cuda_sgemm(float* a_ptr, float* b_ptr, float* c_ptr, const int M, const int N, const int K) {
    int tidx = threadIdx.x;
    int tidy = threadIdx.y;

    float* a_ptr_s = a_ptr + K * blockIdx.y * M_NUM_PER_BLOCK;
    float* b_ptr_s = b_ptr + blockIdx.x * N_NUM_PER_BLOCK;

    __shared__ float a_shared[M_NUM_PER_BLOCK][K_NUM_PER_BLOCK];
    __shared__ float a_shared[K_NUM_PER_BLOCK][N_NUM_PER_BLOCK];
 
    float tmp[NUM_PER_THREAD] = {0.f};


    for (int s = 0; s < K; s += K_NUM_PER_BLOCK) {
        LOAD_FLOAT4(a_shared[tidy][tidx * NUM_PER_THREAD]) 
            = LOAD_FLOAT4(a_ptr_s[K * tidy + tidx * NUM_PER_THREAD + s]);
        // a_shared[tidy][tidx * NUM_PER_THREAD]     = a_ptr_s[K * tidy + tidx * NUM_PER_THREAD + s];
        // a_shared[tidy][tidx * NUM_PER_THREAD + 1] = a_ptr_s[K * tidy + tidx * NUM_PER_THREAD + 1 + s];
        // a_shared[tidy][tidx * NUM_PER_THREAD + 2] = a_ptr_s[K * tidy + tidx * NUM_PER_THREAD + 2 + s];
        // a_shared[tidy][tidx * NUM_PER_THREAD + 3] = a_ptr_s[K * tidy + tidx * NUM_PER_THREAD + 3 + s];
        LOAD_FLOAT4(b_shared[tidy][tidx * NUM_PER_THREAD]) 
            = LOAD_FLOAT4(b_ptr_s[N * (s + tidy) + tidx * NUM_PER_THREAD]);
        // b_shared[tidy][tidx * NUM_PER_THREAD]     = b_ptr_s[N * (s + tidy) + tidx * NUM_PER_THREAD];
        // b_shared[tidy][tidx * NUM_PER_THREAD + 1] = b_ptr_s[N * (s + tidy) + tidx * NUM_PER_THREAD + 1];
        // b_shared[tidy][tidx * NUM_PER_THREAD + 2] = b_ptr_s[N * (s + tidy) + tidx * NUM_PER_THREAD + 2];
        // b_shared[tidy][tidx * NUM_PER_THREAD + 3] = b_ptr_s[N * (s + tidy) + tidx * NUM_PER_THREAD + 3];

        __syncthreads();

        for (int i = 0; i < NUM_PER_THREAD; i++) {
            for (int k = 0; k < K_NUM_PER_BLOCK; k++) {
                tmp[i] += a_shared[tidy][k] * b_shared[k][tidx * NUM_PER_THREAD + i]
            }
        }

        __syncthreads();
    }

    float* c_ptr_s = c_ptr + blockIdx.y * M_NUM_PER_BLOCK * N + blockIdx.x * N_NUM_PER_BLOCK;
    for (int i = 0; i < NUM_PER_THREAD; i++) {
        c_ptr_s[tidy * N + tidx * NUM_PER_THREAD + i] = tmp[i];
    }
}