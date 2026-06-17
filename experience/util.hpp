#pragma once

__global__ void scaler_mat_kernel(size_t m, size_t n, const double *const mat, const double scale, double *const scaled_mat) {
    const size_t idx = size_t(threadIdx.x) + size_t(blockIdx.x) * size_t(blockDim.x);

    if (idx >= m * n)
        return;

    scaled_mat[idx] = mat[idx] * scale;
}

void scaler_mat(size_t m, size_t n, const double *const mat, const double scale, double *const scaled_mat) {
    constexpr size_t block_size = 256;
    const size_t grid_size      = (m * n + block_size - 1) / block_size;
    scaler_mat_kernel<<<grid_size, block_size>>>(m, n, mat, scale, scaled_mat);
}

__global__ void set_value_kernel(size_t m, size_t n, double *const mat, double value) {
    const size_t idx = size_t(threadIdx.x) + size_t(blockIdx.x) * size_t(blockDim.x);

    if (idx >= m * n)
        return;

    mat[idx] = value;
}

void set_value(size_t m, size_t n, double *const mat, double value) {
    constexpr size_t block_size = 256;
    const size_t grid_size      = (m * n + block_size - 1) / block_size;
    set_value_kernel<<<grid_size, block_size>>>(m, n, mat, value);
}