#include <iostream>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <thread>
#include <mutex>
#include <condition_variable>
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
    const int BUFFER_COUNT = argc > 4 ? std::stoi(argv[4]) : 2;
    std::string access = argc > 5 ? argv[5] : "sequential";
    std::string io_mode = argc > 6 ? argv[6] : "buffered";

    const bool verify = std::getenv("VERIFY") != nullptr;

    if (chunk_size == 0 || chunk_size % sizeof(uint32_t) != 0 ||
        iterations < 1 || BUFFER_COUNT < 1) {
        std::cerr << "Invalid chunk size, iterations, or buffer count\n";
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

    // Allocate configurable CPU buffers and one GPU buffer
    std::vector<uint32_t*> host_buffers(BUFFER_COUNT);
    uint32_t* device_buffer;

    for (int i = 0; i < BUFFER_COUNT; i++) {
        CUDA_CHECK(cudaMallocHost(&host_buffers[i], chunk_size));
    }

    CUDA_CHECK(cudaMalloc(&device_buffer, chunk_size));

    // Track each buffer's state
    std::vector<int> ready(BUFFER_COUNT, 0);
    std::vector<size_t> bytes_in_buffer(BUFFER_COUNT, 0);

    int readers_done = 0;
    bool read_error = false;

    // Thread synchronization
    std::mutex mtx;
    std::condition_variable cv;

    // CUDA timing events
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    double read_time = 0;
    double copy_time = 0;
    double compute_time = 0;
    size_t total_bytes = 0;

    // Preserve original input for optional verification
    std::vector<uint32_t> original;

    auto total_start = Clock::now();

    // READER THREADS: one per buffer, each reads the next unread chunk
    auto readChunks = [&](int index) {
        double my_read_time = 0;

        while (true) {
            uint64_t offset = 0;
            bool have_chunk = false;

            // Wait until this thread's buffer is free, then claim a chunk
            {
                std::unique_lock<std::mutex> lock(mtx);

                cv.wait(lock, [&]() {
                    return !ready[index];
                });

                if (next_chunk < offsets.size() && !read_error) {
                    offset = offsets[next_chunk];
                    next_chunk++;
                    have_chunk = true;
                }
            }

            if (!have_chunk) {
                break;
            }

            // Storage -> CPU memory
            auto read_start = Clock::now();

            size_t bytes_read = reader.readChunk(
                host_buffers[index], chunk_size, offset
            );

            auto read_end = Clock::now();

            my_read_time += std::chrono::duration<double, std::milli>(
                read_end - read_start
            ).count();

            // Mark the buffer as ready, or record an incomplete integer
            {
                std::lock_guard<std::mutex> lock(mtx);

                if (bytes_read == 0 || bytes_read % sizeof(uint32_t) != 0) {
                    read_error = true;
                } else {
                    bytes_in_buffer[index] = bytes_read;
                    ready[index] = true;
                }
            }

            cv.notify_all();
        }

        {
            std::lock_guard<std::mutex> lock(mtx);
            readers_done++;
            read_time += my_read_time;
        }

        cv.notify_all();
    };

    std::vector<std::thread> readers;

    for (int i = 0; i < BUFFER_COUNT; i++) {
        readers.push_back(std::thread(readChunks, i));
    }

    // CONSUMER: Main thread handles GPU operations
    int read_index = 0;

    while (true) {
        size_t bytes_read;

        // Wait for any filled buffer
        {
            std::unique_lock<std::mutex> lock(mtx);

            int found = -1;

            cv.wait(lock, [&]() {
                found = -1;

                for (int k = 0; k < BUFFER_COUNT; k++) {
                    int i = (read_index + k) % BUFFER_COUNT;

                    if (ready[i]) {
                        found = i;
                        break;
                    }
                }

                return found != -1 || readers_done == BUFFER_COUNT;
            });

            // Stop once all readers are done and no buffer is left
            if (found == -1) {
                break;
            }

            read_index = found;
            bytes_read = bytes_in_buffer[read_index];
        }

        // CPU memory -> GPU memory
        CUDA_CHECK(cudaEventRecord(start));

        CUDA_CHECK(cudaMemcpy(
            device_buffer,
            host_buffers[read_index],
            bytes_read,
            cudaMemcpyHostToDevice
        ));

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float elapsed;

        CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));

        copy_time += elapsed;

        // Preserve input before releasing the host buffer
        if (verify) {
            size_t count = bytes_read / sizeof(uint32_t);

            original.assign(
                host_buffers[read_index],
                host_buffers[read_index] + count
            );
        }

        // Host buffer can be reused after copy finishes
        {
            std::lock_guard<std::mutex> lock(mtx);
            ready[read_index] = false;
        }

        cv.notify_all();

        // GPU computation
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
                    original.data(),
                    device_buffer,
                    n,
                    iterations
                );
            }
        }

        total_bytes += bytes_read;

        // Move to the next host buffer
        read_index = (read_index + 1) % BUFFER_COUNT;
    }

    // Wait for the reader threads to finish
    for (int i = 0; i < BUFFER_COUNT; i++) {
        readers[i].join();
    }

    auto total_end = Clock::now();

    double total_time = std::chrono::duration<double>(
        total_end - total_start
    ).count();

    double throughput = total_bytes / total_time / 1e9;

    // Print results
    if (!read_error) {
        std::cout << "Strategy: Prefetch\n";
        std::cout << "Chunk size: " << chunk_size << " bytes\n";
        std::cout << "Iterations: " << iterations << "\n";
        std::cout << "Buffer count: " << BUFFER_COUNT << "\n";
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
    for (int i = 0; i < BUFFER_COUNT; i++) {
        CUDA_CHECK(cudaFreeHost(host_buffers[i]));
    }

    CUDA_CHECK(cudaFree(device_buffer));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return read_error ? 1 : 0;
}
