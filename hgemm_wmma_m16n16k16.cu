#include <cuda.h>
#include <mma.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>

using namespace nvcuda;

#define DIV_CEIL(a, b) (((a) + (b) - 1) / (b))

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n",                        \
                    __FILE__, __LINE__, cudaGetErrorString(err));              \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

template<const int WMMA_M = 16,
         const int WMMA_N = 16,
         const int WMMA_K = 16>
__global__ void hgemm_wmma_m16n16k16(
        const __half* a_ptr, const __half* b_ptr, float* c_ptr,
        const int M, const int N, const int K) {

    const int NUM_K_TILES = DIV_CEIL(K, WMMA_K);
    const int row = blockIdx.y * WMMA_M;
    const int col = blockIdx.x * WMMA_N;

    if (row >= M || col >= N) return;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    #pragma unroll
    for (int k_tile = 0; k_tile < NUM_K_TILES; k_tile++) {
        const __half* a_tile = a_ptr + row * K + k_tile * WMMA_K;
        const __half* b_tile = b_ptr + (k_tile * WMMA_K) * N + col;

        wmma::load_matrix_sync(a_frag, a_tile, K);
        wmma::load_matrix_sync(b_frag, b_tile, N);

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    wmma::store_matrix_sync(c_ptr + row * N + col, c_frag, N, wmma::row_major);
}


// CPU reference: C = A @ B, accumulate in fp32.
// Inputs are fp16 -- we convert to float for the math so CPU and GPU see the
// same quantized inputs (the only diff should be accumulation rounding).
static void cpu_gemm_ref(const __half* A, const __half* B, float* C,
                         int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.f;
            for (int k = 0; k < K; ++k) {
                acc += __half2float(A[i * K + k]) *
                       __half2float(B[k * N + j]);
            }
            C[i * N + j] = acc;
        }
    }
}


int main(int argc, char** argv) {
    // -------- 1. Pick problem size (must be multiples of 16 for this kernel)
    int M = 512, N = 512, K = 512;
    if (argc == 4) {
        M = std::atoi(argv[1]);
        N = std::atoi(argv[2]);
        K = std::atoi(argv[3]);
    }
    if (M % 16 || N % 16 || K % 16) {
        fprintf(stderr, "M, N, K must be multiples of 16; got %d %d %d\n",
                M, N, K);
        return EXIT_FAILURE;
    }
    printf("HGEMM (WMMA 16x16x16): M=%d N=%d K=%d\n", M, N, K);

    // -------- 2. Host buffers + random init in [-1, 1]
    auto* h_A     = new __half[(size_t)M * K];
    auto* h_B     = new __half[(size_t)K * N];
    auto* h_C     = new float [(size_t)M * N];
    auto* h_C_ref = new float [(size_t)M * N];

    std::mt19937 rng(0);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (size_t i = 0; i < (size_t)M * K; ++i) h_A[i] = __float2half(dist(rng));
    for (size_t i = 0; i < (size_t)K * N; ++i) h_B[i] = __float2half(dist(rng));

    // -------- 3. Device buffers + H2D
    __half *d_A = nullptr, *d_B = nullptr;
    float  *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, (size_t)M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)K * N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_C, (size_t)M * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, (size_t)M * K * sizeof(__half),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, (size_t)K * N * sizeof(__half),
                          cudaMemcpyHostToDevice));

    // -------- 4. Launch config
    constexpr int WMMA_M = 16, WMMA_N = 16, WMMA_K = 16;
    dim3 block(32);                                       // one warp = 32 threads
    dim3 grid(DIV_CEIL(N, WMMA_N), DIV_CEIL(M, WMMA_M));  // (col-tiles, row-tiles)

    // Warm-up
    hgemm_wmma_m16n16k16<WMMA_M, WMMA_N, WMMA_K>
        <<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // -------- 5. Time
    const int n_iters = 50;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < n_iters; ++i) {
        hgemm_wmma_m16n16k16<WMMA_M, WMMA_N, WMMA_K>
            <<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms_total = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
    float ms = ms_total / n_iters;
    double tflops = 2.0 * (double)M * N * K / (ms * 1e-3) / 1e12;
    printf("kernel: %.3f ms / iter, %.2f TFLOPS\n", ms, tflops);

    // -------- 6. D2H + verify against CPU reference
    CUDA_CHECK(cudaMemcpy(h_C, d_C, (size_t)M * N * sizeof(float),
                          cudaMemcpyDeviceToHost));

    cpu_gemm_ref(h_A, h_B, h_C_ref, M, N, K);

    float max_abs = 0.f, max_rel = 0.f;
    for (size_t i = 0; i < (size_t)M * N; ++i) {
        float diff = std::fabs(h_C[i] - h_C_ref[i]);
        max_abs = std::fmax(max_abs, diff);
        float ref = std::fabs(h_C_ref[i]);
        if (ref > 1e-3f) max_rel = std::fmax(max_rel, diff / ref);
    }
    // fp16 inputs + fp32 accumulator: ~sqrt(K) * fp16_eps * mag of value
    // For K=512, |a|,|b| ~ 1, expect max_abs around 1e-2 .. 5e-2.
    printf("max |err| = %.4e, max rel err = %.4e\n", max_abs, max_rel);
    bool ok = max_abs < 5e-2f;
    printf("%s\n", ok ? "[PASS]" : "[FAIL]");

    // -------- 7. Cleanup
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    delete[] h_A; delete[] h_B; delete[] h_C; delete[] h_C_ref;
    return ok ? 0 : 1;
}