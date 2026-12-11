#include <iostream>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "../include/kernels.cuh"
#include "../include/verify.cuh"
#include "../include/storage.h"

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            std::cerr << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE);                               \
        }                                                     \
    } while (0)

int main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;

    // Configuration
    const char* filename = argc > 1 ? argv[1] : "data/dataset.bin";
    size_t chunk_size = argc > 2 ? std::stoull(argv[2]) : 1048576;
    int iterations = argc > 3 ? std::stoi(argv[3]) : 10;
    std::string access = argc > 5 ? argv[5] : "sequential";
    std::string io_mode = argc > 6 ? argv[6] : "buffered";

    const bool verify = std::getenv("VERIFY") != nullptr;

    if (chunk_size == 0 || chunk_size % sizeof(uint32_t) != 0 ||
        iterations < 1) {
        std::cerr << "Invalid chunk size or iterations\n";
        return 1;
    }

    if ((access != "sequential" && access != "random") ||
        (io_mode != "buffered" && io_mode != "direct")) {
        std::cerr << "Access must be sequential or random, I/O mode must be buffered or direct\n";
        return 1;
    }

    // Open the dataset
    StorageReader reader(filename, io_mode == "direct");
    std::vector<uint64_t> offsets = chunkOffsets(
        reader.size(), chunk_size, access == "random", 42
    );
    size_t next_chunk = 0;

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

    bool read_error = false;

    auto total_start = Clock::now();

    while (true) {
        // Stage 1: Storage -> CPU memory
        auto read_start = Clock::now();

        size_t bytes_read = 0;

        if (next_chunk < offsets.size()) {
            bytes_read = reader.readChunk(
                host_buffer, chunk_size, offsets[next_chunk]
            );
            next_chunk++;
        }

        auto read_end = Clock::now();

        read_time += std::chrono::duration<double, std::milli>(
            read_end - read_start
        ).count();

        // Check for incomplete integers
        if (bytes_read % sizeof(uint32_t) != 0) {

            read_error = true;
            break;
        }

        if (bytes_read == 0) {
            break;
        }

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

            CUDA_CHECK(cudaEventElapsedTime(
                &elapsed, start, stop
            ));

            compute_time += elapsed;

            // Optional correctness verification
            if (verify) {
                verifyResults(
                    host_buffer,
                    device_buffer,
                    n,
                    iterations
                );
            }
        }

        total_bytes += bytes_read;
    }

    auto total_end = Clock::now();

    double total_time = std::chrono::duration<double>(
        total_end - total_start
    ).count();

    double throughput = total_bytes / total_time / 1e9;

    // Print results
    if (!read_error) {
        std::cout << "Strategy: Sequential\n";
        std::cout << "Chunk size: " << chunk_size << " bytes\n";
        std::cout << "Iterations: " << iterations << "\n";
        std::cout << "Buffer count: 1\n";
        std::cout << "Access: " << access << "\n";
        std::cout << "I/O mode: " << io_mode << "\n";
        std::cout << "Total bytes: " << total_bytes << "\n";
        std::cout << "Read time: " << read_time << " ms\n";
        std::cout << "Copy time: " << copy_time << " ms\n";
        std::cout << "Compute time: " << compute_time << " ms\n";
        std::cout << "Total time: " << total_time << " s\n";
        std::cout << "Throughput: " << throughput << " GB/s\n";

        if (verify) {
            std::cout << "Verification: PASSED\n";
        }
    } else {
        std::cerr << "Dataset read error or incomplete integer\n";
    }

    // Cleanup
    CUDA_CHECK(cudaFreeHost(host_buffer));
    CUDA_CHECK(cudaFree(device_buffer));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return read_error ? 1 : 0;
}
