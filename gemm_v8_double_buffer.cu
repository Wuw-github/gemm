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


template<const int BLOCK_SIZE_M,    // 128
        const int BLOCK_SIZE_N,     // 128
        const int BLOCK_SIZE_K,     // 8
        const int THREAD_SIZE_Y,    // 8
        const int THREAD_SIZE_X>    // 8
__global__ void cuda_sgemm(float* a_ptr, float* b_ptr, float* c_ptr, const int M, const int N, const int K) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int bx = blockIdx.x;
    int by = blockIdx.y;

    const int tid = ty * blockDim.x + tx;

    __shared__ float a_shared[2][BLOCK_SIZE_K][BLOCK_SIZE_M];
    __shared__ float b_shared[2][BLOCK_SIZE_K][BLOCK_SIZE_N];

    float tmp[THREAD_SIZE_Y][THREAD_SIZE_X] = {0.f};
    float a_reg[THREAD_SIZE_Y] = {0.f};
    float b_reg[THREAD_SIZE_X] = {0.f};
    float a_load[4] = {0.f}; // used to load float4 and do the transpose

    float* a_ptr_s = a_ptr + by * BLOCK_SIZE_M * K;
    float* b_ptr_s = b_ptr + bx * BLOCK_SIZE_N;

     const int a_tile_thread_per_row = BLOCK_SIZE_K / 4;
     const int b_tile_thread_per_row = BLOCK_SIZE_N / 4;

     const int a_tile_tx = tid % a_tile_thread_per_row;
     const int a_tile_ty = tid / a_tile_thread_per_row;

     const int b_tile_tx = tid % b_tile_thread_per_row;
     const int b_tile_ty = tid / b_tile_thread_per_row;

     LOAD_FLOAT4(a_load[0]) = LOAD_FLOAT4(a_ptr_s[a_tile_ty * K + a_tile_tx * 4]);
     a_shared[0][0 + a_tile_tx * 4][a_tile_ty] = a_load[0];
     a_shared[0][1 + a_tile_tx * 4][a_tile_ty] = a_load[1];
     a_shared[0][2 + a_tile_tx * 4][a_tile_ty] = a_load[2];
     a_shared[0][3 + a_tile_tx * 4][a_tile_ty] = a_load[3];

     LOAD_FLOAT4(b_shared[0][b_tile_ty][b_tile_tx * 4])
        = LOAD_FLOAT4(b_ptr_s[b_tile_ty * N + b_tile_tx * 4]);
    
    __syncthreads();

    int buffer_idx = 1;
    for (int s = BLOCK_SIZE_K; s < K; s += BLOCK_SIZE_K) {
        // load
        LOAD_FLOAT4(a_load[0]) = LOAD_FLOAT4(a_ptr_s[a_tile_ty * K + a_tile_tx * 4 + s]);
        a_shared[buffer_idx][0 + a_tile_tx * 4][a_tile_ty] = a_load[0];
        a_shared[buffer_idx][1 + a_tile_tx * 4][a_tile_ty] = a_load[1];
        a_shared[buffer_idx][2 + a_tile_tx * 4][a_tile_ty] = a_load[2];
        a_shared[buffer_idx][3 + a_tile_tx * 4][a_tile_ty] = a_load[3];

        LOAD_FLOAT4(b_shared[buffer_idx][b_tile_ty][b_tile_tx * 4])
            = LOAD_FLOAT4(b_ptr_s[(b_tile_ty + s) * N + b_tile_tx * 4]);
        
        // compute
        for (int k = 0; k < BLOCK_SIZE_K; k++) {
            LOAD_FLOAT4(a_reg[0]) = LOAD_FLOAT4(a_shared[buffer_idx ^ 1][k][ty * THREAD_SIZE_Y])
            LOAD_FLOAT4(a_reg[4]) = LOAD_FLOAT4(a_shared[buffer_idx ^ 1][k][ty * THREAD_SIZE_Y + 4])
            LOAD_FLOAT4(b_reg[0]) = LOAD_FLOAT4(b_shared[buffer_idx ^ 1][k][tx * THREAD_SIZE_X])
            LOAD_FLOAT4(b_reg[4]) = LOAD_FLOAT4(b_shared[buffer_idx ^ 1][k][tx * THREAD_SIZE_X + 4])

            for (int i = 0; i < THREAD_SIZE_Y; i ++ ) {
                for (int j = 0; j < THREAD_SIZE_X; j++) {
                    tmp[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }

        buffer_idx ^= 1;
        __syncthreads();
    }

    for (int k = 0; k < BLOCK_SIZE_K; k++) {
        LOAD_FLOAT4(a_reg[0]) = LOAD_FLOAT4(a_shared[buffer_idx ^ 1][k][ty * THREAD_SIZE_Y])
            LOAD_FLOAT4(a_reg[4]) = LOAD_FLOAT4(a_shared[buffer_idx ^ 1][k][ty * THREAD_SIZE_Y + 4])
            LOAD_FLOAT4(b_reg[0]) = LOAD_FLOAT4(b_shared[buffer_idx ^ 1][k][tx * THREAD_SIZE_X])
            LOAD_FLOAT4(b_reg[4]) = LOAD_FLOAT4(b_shared[buffer_idx ^ 1][k][tx * THREAD_SIZE_X + 4])

        for (int i = 0; i < THREAD_SIZE_Y; i ++ ) {
            for (int j = 0; j < THREAD_SIZE_X; j++) {
                tmp[i][j] += a_reg[i] * b_reg[j];
            }
        }
    }

    __syncthreads();

    float* c_ptr_s = c_ptr + by * BLOCK_SIZE_M * N + bx * BLOCK_SIZE_N;

    for (int i = 0; i < THREAD_SIZE_Y; i++) {
        LOAD_FLOAT4(c_ptr_s[(ty * THREAD_SIZE_Y + i) * N + tx * THREAD_SIZE_X]) = LOAD_FLOAT4(tmp[i][0]);
        LOAD_FLOAT4(c_ptr_s[(ty * THREAD_SIZE_Y + i) * N + tx * THREAD_SIZE_X + 4]) = LOAD_FLOAT4(tmp[i][4]);
    }
}