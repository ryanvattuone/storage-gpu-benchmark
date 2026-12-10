#ifndef KERNELS_CUH
#define KERNELS_CUH

#include <cstdint>
#include <cuda_runtime.h>

__global__ void compute(uint32_t* data, size_t n, int iterations) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        uint32_t x = data[i];

        for (int j = 0; j < iterations; j++) {
            x = x * 1664525u + 1013904223u;
        }

        data[i] = x;
    }
}

#endif