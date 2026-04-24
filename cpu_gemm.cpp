#include <stdio.h>

void cpu_sgemm(int M, int N, int K, const float* a_ptr, const float* b_ptr, float* c_ptr) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += a_ptr[i * K + k] * b_ptr[k * N + j];
            }
            c_ptr[i * N + j] = sum;
        }
    }
}