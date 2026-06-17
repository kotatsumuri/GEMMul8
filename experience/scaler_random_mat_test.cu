#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include "../include/gemmul8.hpp"
#include "../test/common/common.hpp"
#include "../test/common/gpu_info.hpp"
#include "../test/common/make_matrix.hpp"
#include "util.hpp"

int main() {
    const std::vector<double> phi_list = {0.5, 1.0, 2.0, 3.0, 4.0};
    const std::vector<size_t> k_list   = {1024, 16384};
    const int num_moduli               = 20;
    const double log2_min_scale        = -10.0;
    const double log2_max_scale        = 10.0;

    std::chrono::system_clock::time_point now;
    const std::string dateTime   = getCurrentDateTime(now);
    const std::string deviceName = getDeviceName();
    const std::string fileName   = "scaler_random_mat_test_" + deviceName + "_" + dateTime + ".csv";

    std::ofstream outFile(fileName);
    if (!outFile) {
        std::fprintf(stderr, "Failed to open output file: %s\n", fileName.c_str());
        std::abort();
    }

    const size_t max_k = *std::max_element(k_list.begin(), k_list.end());
    const size_t max_m = max_k;
    const size_t max_n = max_k;

    const size_t max_size_A = max_m * max_n;
    const size_t max_size_B = max_m * max_n;
    const size_t max_size_C = max_m * max_n;

    double *A, *B, *A_scaled, *B_scaled, *C_scaled;
    DD_real *C_scaled_double2;
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&A), max_size_A * sizeof(double)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&B), max_size_B * sizeof(double)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&A_scaled), max_size_A * sizeof(double)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&B_scaled), max_size_B * sizeof(double)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&C_scaled), max_size_C * sizeof(double)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&C_scaled_double2), max_size_C * sizeof(DD_real)));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    CHECK_CUBLAS(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));

    double alpha = 1.0;
    double beta  = 0.0;

    PRINT(outFile, "phi, m, n, k, log2_scale, cublas_error, gemmul8_fast_error, gemmul8_accurate_error");

    for (const auto &phi : phi_list) {
        for (const auto &k : k_list) {
            const size_t m = k;
            const size_t n = k;

            makemat::randmat(m, n, A, phi, seedA);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaDeviceSynchronize());
            makemat::randmat(m, n, B, phi, seedB);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaDeviceSynchronize());

            void *work;
            CHECK_CUDA(cudaMalloc(&work, gemmul8::workSize<false, gemmul8::Backend::INT8>(m, n, k, num_moduli)));

            for (double log2_scale = log2_min_scale; log2_scale <= log2_max_scale; log2_scale += 1.0) {
                std::ostringstream oss;
                oss << phi << ", " << m << ", " << n << ", " << k << ", " << log2_scale << ", ";

                const double scale = std::pow(2.0, log2_scale);

                scaler_mat(m, n, A, scale, A_scaled);
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUDA(cudaDeviceSynchronize());
                scaler_mat(m, n, B, scale, B_scaled);
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUDA(cudaDeviceSynchronize());

                // dd gemm
                eval::DDgemm<double, double, DD_real>(CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, DD_real(alpha), A_scaled, m, B_scaled, k, DD_real(beta), C_scaled_double2, m);
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUDA(cudaDeviceSynchronize());

                // cublas gemm
                {
                    CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, A_scaled, m, B_scaled, k, &beta, C_scaled, m));
                    CHECK_CUDA(cudaGetLastError());
                    CHECK_CUDA(cudaDeviceSynchronize());
                    auto [err_max, err_avg] = eval::calc_err(m, n, C_scaled, m, C_scaled_double2, m);
                    oss << err_max << ", ";
                }

                // gemmul8 int8 gemm fast mode
                {
                    gemmul8::gemm<gemmul8::Backend::INT8>(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, A_scaled, m, B_scaled, k, &beta, C_scaled, m, num_moduli, true, work);
                    CHECK_CUDA(cudaGetLastError());
                    CHECK_CUDA(cudaDeviceSynchronize());
                    auto [err_max, err_avg] = eval::calc_err(m, n, C_scaled, m, C_scaled_double2, m);
                    oss << err_max << ", ";
                }

                // gemmul8 int8 gemm accurate mode
                {
                    gemmul8::gemm<gemmul8::Backend::INT8>(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, A_scaled, m, B_scaled, k, &beta, C_scaled, m, num_moduli, false, work);
                    CHECK_CUDA(cudaGetLastError());
                    CHECK_CUDA(cudaDeviceSynchronize());
                    auto [err_max, err_avg] = eval::calc_err(m, n, C_scaled, m, C_scaled_double2, m);
                    oss << err_max;
                }

                outFile << oss.str() << std::endl;
                std::cout << oss.str() << std::endl;
            }

            CHECK_CUDA(cudaFree(work));
        }
    }
    CHECK_CUDA(cudaFree(A));
    CHECK_CUDA(cudaFree(B));
    CHECK_CUDA(cudaFree(A_scaled));
    CHECK_CUDA(cudaFree(B_scaled));
    CHECK_CUDA(cudaFree(C_scaled));
    CHECK_CUDA(cudaFree(C_scaled_double2));
    CHECK_CUBLAS(cublasDestroy(handle));
}
