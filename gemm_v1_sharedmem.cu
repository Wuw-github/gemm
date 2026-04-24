#include <cuda.h>



template<unsigned int BLOCK_SIZE, unsigned int K_DIM>
__global__ void cuda_sgemm(float *a_ptr, float *b_ptr, float *c_ptr, const int M, const int N, const int K) {

    const int x = threadIdx.x + blockIdx.x * blockDim.x;
    const int y = threadIdx.y + blockIdx.y * blockDim.y;

    float* a_ptr_s = a_ptr + blockDim.y * blockIdx.y * K;
    float* b_ptr_s = b_ptr + blockDim.x * blockIdx.x;

    __shared__ float a_shared[BLOCK_SIZE][K_DIM];
    __shared__ float b_shared[K_DIM][BLOCK_SIZE];

    for (int i = 0; i < K; i += BLOCK_SIZE) {
        a_shared[threadIdx.y][i + threadIdx.x] = a_ptr_s[threadIdx.y * K + i + threadIdx.x];
        b_shared[threadIdx.y + i][threadIdx.x] = b_ptr_s[(threadIdx.y + i) * N + threadIdx.x];
    }

    __syncthreads();

    float tmp = 0.0f;

    for (int i = 0; i < K; i++) {
        tmp += a_shared[threadIdx.y][i] * b_shared[i][threadIdx.x];
    }

    c_ptr[y * N + x] = tmp;
}