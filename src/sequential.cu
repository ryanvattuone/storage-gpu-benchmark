
#include <iostream>
#include <fstream>
#include <chrono>
#include <cstdint>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            std::cerr << cudaGetErrorString(err) << std::endl;\
            exit(EXIT_FAILURE);                               \
        }                                                     \
    } while (0)

// GPU computation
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

int main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;

    // Configuration
    const char* filename = argc > 1 ? argv[1] : "data/dataset.bin";
    size_t chunk_size = argc > 2 ? std::stoull(argv[2]) : 1048576;
    int iterations = argc > 3 ? std::stoi(argv[3]) : 10;

    if (chunk_size == 0 || chunk_size % sizeof(uint32_t) != 0 ||
        iterations < 1) {
        std::cerr << "Invalid chunk size or iterations\n";
        return 1;
    }

    // Open the dataset
    std::ifstream file(filename, std::ios::binary);

    if (!file) {
        std::cerr << "Failed to open dataset\n";
        return 1;
    }

    // Allocate CPU and GPU buffers
    uint32_t* host_buffer;
    uint32_t* device_buffer;

    CUDA_CHECK(cudaMallocHost(&host_buffer, chunk_size));
    CUDA_CHECK(cudaMalloc(&device_buffer, chunk_size));

    // CUDA timing events
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    double read_time = 0;
    double copy_time = 0;
    double compute_time = 0;
    size_t total_bytes = 0;

    auto total_start = Clock::now();

    while (true) {
        // Stage 1: Storage -> CPU memory
        auto read_start = Clock::now();

        file.read(reinterpret_cast<char*>(host_buffer), chunk_size);
        size_t bytes_read = file.gcount();

        auto read_end = Clock::now();

        read_time += std::chrono::duration<double, std::milli>(
            read_end - read_start).count();

        if (bytes_read == 0) break;

        // Stage 2: CPU memory -> GPU memory
        CUDA_CHECK(cudaEventRecord(start));

        CUDA_CHECK(cudaMemcpy(
            device_buffer,
            host_buffer,
            bytes_read,
            cudaMemcpyHostToDevice
        ));

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float elapsed;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
        copy_time += elapsed;

        // Stage 3: GPU computation
        size_t n = bytes_read / sizeof(uint32_t);
        int threads = 256;
        int blocks = (n + threads - 1) / threads;

        if (n > 0) {
            CUDA_CHECK(cudaEventRecord(start));

            compute<<<blocks, threads>>>(
                device_buffer, n, iterations
            );

            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
            compute_time += elapsed;
        }

        total_bytes += bytes_read;
    }

    auto total_end = Clock::now();

    double total_time = std::chrono::duration<double>(
        total_end - total_start).count();

    double throughput = total_bytes / total_time / 1e9;

    // Print results
    std::cout << "Strategy: Sequential\n";
    std::cout << "Chunk size: " << chunk_size << " bytes\n";
    std::cout << "Iterations: " << iterations << "\n";
    std::cout << "Total bytes: " << total_bytes << "\n";
    std::cout << "Read time: " << read_time << " ms\n";
    std::cout << "Copy time: " << copy_time << " ms\n";
    std::cout << "Compute time: " << compute_time << " ms\n";
    std::cout << "Total time: " << total_time << " s\n";
    std::cout << "Throughput: " << throughput << " GB/s\n";

    // Cleanup
    CUDA_CHECK(cudaFreeHost(host_buffer));
    CUDA_CHECK(cudaFree(device_buffer));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}
