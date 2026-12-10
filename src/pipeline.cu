#include <iostream>
#include <fstream>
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

    const bool verify = std::getenv("VERIFY") != nullptr;

    if (chunk_size == 0 || chunk_size % sizeof(uint32_t) != 0 ||
        iterations < 1 || BUFFER_COUNT < 1) {
        std::cerr << "Invalid chunk size, iterations, or buffer count\n";
        return 1;
    }

    // Open the dataset
    std::ifstream file(filename, std::ios::binary);

    if (!file) {
        std::cerr << "Failed to open dataset\n";
        return 1;
    }

    // Allocate CPU and GPU buffers
    std::vector<uint32_t*> host_buffers(BUFFER_COUNT);
    std::vector<uint32_t*> device_buffers(BUFFER_COUNT);

    // Create CUDA streams
    std::vector<cudaStream_t> streams(BUFFER_COUNT);

    // CUDA timing events for each stream
    std::vector<cudaEvent_t> copy_start(BUFFER_COUNT);
    std::vector<cudaEvent_t> copy_stop(BUFFER_COUNT);
    std::vector<cudaEvent_t> compute_start(BUFFER_COUNT);
    std::vector<cudaEvent_t> compute_stop(BUFFER_COUNT);

    for (int i = 0; i < BUFFER_COUNT; i++) {
        CUDA_CHECK(cudaMallocHost(&host_buffers[i], chunk_size));
        CUDA_CHECK(cudaMalloc(&device_buffers[i], chunk_size));

        CUDA_CHECK(cudaStreamCreate(&streams[i]));

        CUDA_CHECK(cudaEventCreate(&copy_start[i]));
        CUDA_CHECK(cudaEventCreate(&copy_stop[i]));
        CUDA_CHECK(cudaEventCreate(&compute_start[i]));
        CUDA_CHECK(cudaEventCreate(&compute_stop[i]));
    }

    // Host buffer state
    std::vector<int> ready(BUFFER_COUNT, 0);
    std::vector<size_t> bytes_in_buffer(BUFFER_COUNT, 0);

    // GPU buffer state
    std::vector<int> in_flight(BUFFER_COUNT, 0);

    // Preserve original input for each GPU buffer
    std::vector<std::vector<uint32_t>> original(BUFFER_COUNT);

    bool finished = false;
    bool read_error = false;

    // Thread synchronization
    std::mutex mtx;
    std::condition_variable cv;

    double read_time = 0;
    double copy_time = 0;
    double compute_time = 0;
    size_t total_bytes = 0;

    // Collect completed GPU operations before reusing a buffer
    auto collectTiming = [&](int index) {
        if (!in_flight[index]) {
            return;
        }

        // Wait for computation to finish
        CUDA_CHECK(cudaEventSynchronize(compute_stop[index]));

        float elapsed;

        CUDA_CHECK(cudaEventElapsedTime(
            &elapsed,
            copy_start[index],
            copy_stop[index]
        ));

        copy_time += elapsed;

        CUDA_CHECK(cudaEventElapsedTime(
            &elapsed,
            compute_start[index],
            compute_stop[index]
        ));

        compute_time += elapsed;

        // Verify GPU output before overwriting the device buffer
        if (verify) {
            verifyResults(
                original[index].data(),
                device_buffers[index],
                original[index].size(),
                iterations
            );
        }

        in_flight[index] = false;
    };

    auto total_start = Clock::now();

    // PRODUCER THREAD: Read upcoming chunks
    std::thread producer([&]() {
        int write_index = 0;

        while (true) {
            // Wait until a host buffer is available
            {
                std::unique_lock<std::mutex> lock(mtx);

                cv.wait(lock, [&]() {
                    return !ready[write_index];
                });
            }

            // Storage -> CPU memory
            auto read_start = Clock::now();

            file.read(
                reinterpret_cast<char*>(host_buffers[write_index]),
                chunk_size
            );

            size_t bytes_read = file.gcount();

            auto read_end = Clock::now();

            read_time += std::chrono::duration<double, std::milli>(
                read_end - read_start
            ).count();

            // Check for errors or incomplete integers
            bool failed = file.bad() ||
                          (file.fail() && !file.eof()) ||
                          bytes_read % sizeof(uint32_t) != 0;

            if (failed || bytes_read == 0) {
                {
                    std::lock_guard<std::mutex> lock(mtx);

                    finished = true;
                    read_error = failed;
                }

                cv.notify_all();
                break;
            }

            // Mark the host buffer as ready
            {
                std::lock_guard<std::mutex> lock(mtx);

                bytes_in_buffer[write_index] = bytes_read;
                ready[write_index] = true;
            }

            cv.notify_all();

            // Move to the next host buffer
            write_index = (write_index + 1) % BUFFER_COUNT;
        }
    });

    // CONSUMER: Main thread handles GPU operations
    int read_index = 0;

    while (true) {
        size_t bytes_read;

        // Wait for the next host buffer
        {
            std::unique_lock<std::mutex> lock(mtx);

            cv.wait(lock, [&]() {
                return ready[read_index] || finished;
            });

            if (!ready[read_index] && finished) {
                break;
            }

            bytes_read = bytes_in_buffer[read_index];
        }

        // Finish previous GPU operations using this buffer
        collectTiming(read_index);

        size_t n = bytes_read / sizeof(uint32_t);

        // Save the original input before the host buffer is reused
        if (verify) {
            original[read_index].assign(
                host_buffers[read_index],
                host_buffers[read_index] + n
            );
        }

        // Stage 2: Asynchronous CPU -> GPU transfer
        CUDA_CHECK(cudaEventRecord(
            copy_start[read_index],
            streams[read_index]
        ));

        CUDA_CHECK(cudaMemcpyAsync(
            device_buffers[read_index],
            host_buffers[read_index],
            bytes_read,
            cudaMemcpyHostToDevice,
            streams[read_index]
        ));

        CUDA_CHECK(cudaEventRecord(
            copy_stop[read_index],
            streams[read_index]
        ));

        // Stage 3: Asynchronous GPU computation
        int threads = 256;
        int blocks = (n + threads - 1) / threads;

        CUDA_CHECK(cudaEventRecord(
            compute_start[read_index],
            streams[read_index]
        ));

        compute<<<blocks, threads, 0, streams[read_index]>>>(
            device_buffers[read_index],
            n,
            iterations
        );

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(
            compute_stop[read_index],
            streams[read_index]
        ));

        in_flight[read_index] = true;

        // Wait only for the copy, not the computation
        CUDA_CHECK(cudaEventSynchronize(copy_stop[read_index]));

        // The producer can now reuse this host buffer
        {
            std::lock_guard<std::mutex> lock(mtx);

            ready[read_index] = false;
        }

        cv.notify_all();

        total_bytes += bytes_read;

        // Move to the next buffer and CUDA stream
        read_index = (read_index + 1) % BUFFER_COUNT;
    }

    // Wait for the producer thread
    producer.join();

    // Finish and verify all remaining GPU operations
    for (int i = 0; i < BUFFER_COUNT; i++) {
        collectTiming(i);
    }

    auto total_end = Clock::now();

    double total_time = std::chrono::duration<double>(
        total_end - total_start
    ).count();

    double throughput = total_bytes / total_time / 1e9;

    // Print results
    if (!read_error) {
        std::cout << "Strategy: Pipeline\n";
        std::cout << "Chunk size: " << chunk_size << " bytes\n";
        std::cout << "Iterations: " << iterations << "\n";
        std::cout << "Buffer count: " << BUFFER_COUNT << "\n";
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
        CUDA_CHECK(cudaFree(device_buffers[i]));

        CUDA_CHECK(cudaEventDestroy(copy_start[i]));
        CUDA_CHECK(cudaEventDestroy(copy_stop[i]));
        CUDA_CHECK(cudaEventDestroy(compute_start[i]));
        CUDA_CHECK(cudaEventDestroy(compute_stop[i]));

        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }

    return read_error ? 1 : 0;
}
