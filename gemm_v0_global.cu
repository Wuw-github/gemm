#include <cuda.h>

__global__ void cuda_sgemm(float *a_ptr, float *b_ptr, float *c_ptr, const int M, const int N, const int K) {

    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    float* a_ptr_s = a_ptr + (blockDim.y * blockIdx.y) * K;
    float* b_ptr_s = b_ptr + (blockDim.x * blockIdx.x);

    float tmp = 0.0f;
    for (int k = 0; k < K; k++) {
        tmp += a_ptr_s[threadIdx.x * K + k] * b_ptr_s[k * N + threadIdx.x];
    }
    c_ptr[y * N + x] = tmp;
}