#include <iostream>
#include <vector>
#include <random>
#include <chrono>

#include <mkl.h>
#include <mkl_cblas.h>

using Clock = std::chrono::high_resolution_clock;

void test_gemm(
    MKL_INT M,
    MKL_INT N,
    MKL_INT K,
    int repeat = 50
) {
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    std::vector<float> A(M * K);
    std::vector<float> B(K * N);
    std::vector<float> C(M * N);

    // 随机初始化
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto &x : A) x = dist(gen);
    for (auto &x : B) x = dist(gen);
    std::fill(C.begin(), C.end(), 0.0f);

    // warm up
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        M, N, K,
        alpha,
        A.data(), K,
        B.data(), N,
        beta,
        C.data(), N
    );

    // 计时
    auto start = Clock::now();
    for (int i = 0; i < repeat; ++i) {
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasNoTrans,
            M, N, K,
            alpha,
            A.data(), K,
            B.data(), N,
            beta,
            C.data(), N
        );
    }
    auto end = Clock::now();

    double total_ms =
        std::chrono::duration<double, std::milli>(end - start).count();
    double avg_ms = total_ms / repeat;

    // 计算 GFLOPS
    double flops = 2.0 * M * N * K;
    double gflops = flops / (avg_ms * 1e6);

    std::cout
        << "M=" << M
        << ", N=" << N
        << ", K=" << K
        << " | "
        << gflops << " GFLOPS"
        << std::endl;
}

int main() {
    std::vector<MKL_INT> sizes = {
        64, 128, 256, 512, 1024
    };

    std::cout << "MKL SGEMM GFLOPS test\n";

    for (auto s : sizes) {
        test_gemm(s, s, s);
    }

    // 非方阵
    test_gemm(256, 512, 128);
    test_gemm(4096, 11008, 128);

    return 0;
}

