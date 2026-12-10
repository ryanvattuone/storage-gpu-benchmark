
#ifndef VERIFY_CUH
#define VERIFY_CUH

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>

// CPU reference implementation
inline uint32_t computeCPU(uint32_t x, int iterations) {
    for (int j = 0; j < iterations; j++) {
        x = x * 1664525u + 1013904223u;
    }

    return x;
}

// Compare GPU results against CPU results
inline void verifyResults(
    const uint32_t* original,
    const uint32_t* device_buffer,
    size_t n,
    int iterations
) {
    std::vector<uint32_t> results(n);

    cudaError_t err = cudaMemcpy(
        results.data(),
        device_buffer,
        n * sizeof(uint32_t),
        cudaMemcpyDeviceToHost
    );

    if (err != cudaSuccess) {
        std::cerr << cudaGetErrorString(err) << "\n";
        exit(EXIT_FAILURE);
    }

    for (size_t i = 0; i < n; i++) {
        uint32_t expected = computeCPU(original[i], iterations);

        if (results[i] != expected) {
            std::cerr << "Verification failed at element "
                      << i << "\n";
            std::cerr << "Expected: " << expected << "\n";
            std::cerr << "Actual: " << results[i] << "\n";
            exit(EXIT_FAILURE);
        }
    }
}

#endif
