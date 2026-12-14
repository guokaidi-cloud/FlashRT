#include "activation.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace {
void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
    std::exit(1);
}

bool check_shape(int rows, int cols, int input_offset, int output_offset) {
    const int elements = rows * cols;
    __half *input, *actual, *expected;
    check(cudaMallocManaged(&input, (2 * elements + input_offset) * sizeof(__half)));
    // Keep a guard on either side of the output, including for aligned views.
    check(cudaMallocManaged(&actual, (elements + 8) * sizeof(__half)));
    check(cudaMallocManaged(&expected, (elements + 8) * sizeof(__half)));
    const int start = 4 + output_offset;
    std::mt19937 rng(42);
    for (int i = 0; i < 2 * elements; ++i)
        input[input_offset + i] = __float2half((static_cast<int>(rng() % 8192) - 4096) / 512.f);
    for (int i = 0; i < elements + 8; ++i)
        actual[i] = expected[i] = __float2half(123.f);

    const __half* merged = input + input_offset;
    gate_geglu_merged_fp16(merged, actual + start, rows, cols);
    for (int row = 0; row < rows; ++row) {
        const __half* gate = merged + row * 2 * cols;
        gate_geglu_fp16(gate, gate + cols, expected + start + row * cols, cols);
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    const bool equal = std::memcmp(actual, expected, (elements + 8) * sizeof(__half)) == 0;
    if (!equal)
        std::fprintf(stderr, "Mismatch: rows=%d cols=%d input_offset=%d output_offset=%d\n",
                     rows, cols, input_offset, output_offset);
    check(cudaFree(expected));
    check(cudaFree(actual));
    check(cudaFree(input));
    return equal;
}
}  // namespace

int main() {
    int devices = 0;
    const cudaError_t status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && devices == 0)) return 77;
    check(status);
    // The aligned shape spans multiple rows and a partial thread block.
    return check_shape(5, 260, 0, 0) && check_shape(5, 259, 0, 0) &&
           check_shape(5, 260, 1, 0) && check_shape(5, 260, 0, 1) ? 0 : 1;
}
