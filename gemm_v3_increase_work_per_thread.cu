#include <cuda.h>

template <unsigned int BLOCK_SIZE, unsigned int STRIDE>
__global__ void cuda_sgemm(float *a_ptr, float *b_ptr, float *c_ptr, const int M, const int N, const int K) {
    constexpr int TILE_SIZE = BLOCK_SIZE * STRIDE;
    int tidx = threadIdx.x;
    int tidy = threadIdx.y;
    float* a_ptr_s = a_ptr + blockDim.y *  blockIdx.y * K * STRIDE;
    float* b_ptr_s = b_ptr + blockDim.x * blockIdx.x * STRIDE;

    __shared__ float a_shared[TILE_SIZE][TILE_SIZE];
    __shared__ float b_shared[TILE_SIZE][TILE_SIZE];

    float tmp [STRIDE][STRIDE] = {0.f};

    for (int s = 0; s < K; s += TILE_SIZE) {
        for (int dx = 0; dx < STRIDE; dx++) {
            for (int dy = 0; dy < STRIDE; dy++) {
                a_shared[tidy + BLOCK_SIZE * dy][tidx + BLOCK_SIZE * dx] = 
                    a_ptr_s[(dy * BLOCK_SIZE + tidy) * K + s + tidx + BLOCK_SIZE * dx];
                b_shared[tidy + BLOCK_SIZE * dy][tidx + BLOCK_SIZE * dx] = 
                    b_ptr_s[(s + tidy + BLOCK_SIZE * dy) * N + tidx + BLOCK_SIZE * dx];
            }
        }

        __syncthreads();

        for (int dx = 0; dx < STRIDE; dx++) {
            for (int dy = 0; dy < STRIDE; dy++) {
                for (int i = 0; i < TILE_SIZE; i++) {
                    tmp[dy][dx] += 
                        a_shared[tidy + BLOCK_SIZE * dy][i] * 
                        b_shared[i][tidx + BLOCK_SIZE * dx];
                }
            }
        }
        __syncthreads();
    }

    for (int dy = 0; dy < STRIDE; dy++) {
        for (int dx = 0; dx < STRIDE; dx++) {
            int y = blockDim.y * blockIdx.y * STRIDE + threadIdx.y + BLOCK_SIZE * dy;
            int x = blockDim.x * blockIdx.x * STRIDE + threadIdx.x + BLOCK_SIZE * dx;
            c_ptr[y * N + x] = tmp[dy][dx];
        }
    }
}