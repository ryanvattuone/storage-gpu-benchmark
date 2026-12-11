
# Storage-to-GPU Benchmark

CSEN 180 — Santa Clara University

## Overview

This project evaluates data movement from storage through
host memory to GPU memory. It compares three execution
strategies:

- Sequential execution
- Buffered prefetching
- Asynchronous GPU pipelining

The benchmark investigates the effects of chunk size,
computational intensity, buffer count, storage access
pattern, and I/O mode on end-to-end performance.

## Requirements

- Linux or WSL2
- NVIDIA CUDA-compatible GPU
- CUDA Toolkit
- C++ compiler with pthread support
- Python 3
- pandas, numpy, and matplotlib for graph generation

## Building

Run:

    make

The default CUDA architecture is sm_89. For other GPUs,
specify the appropriate architecture using ARCH:

    make clean
    make ARCH=sm_89

Replace sm_89 as appropriate for your GPU.

## Dataset Generation

Generate a reproducible 1 GiB dataset:

    python3 scripts/generate_dataset.py 1GiB 42 data/dataset.bin

## Running Benchmarks

Arguments:

    ./PROGRAM DATASET CHUNK_SIZE ITERATIONS BUFFERS ACCESS IO_MODE

Example commands:

    ./sequential data/dataset.bin 4194304 35000 1 sequential buffered
    ./prefetch data/dataset.bin 4194304 35000 2 sequential buffered
    ./pipeline data/dataset.bin 4194304 35000 2 sequential buffered

Access patterns:

- sequential
- random

I/O modes:

- buffered
- direct

Direct I/O requires appropriate filesystem support and
buffer, offset, and request-size alignment.

## Correctness Verification

Enable CPU reference verification using VERIFY:

    VERIFY=1 ./pipeline data/dataset.bin 4194304 10 2 sequential buffered

Verification should be disabled during performance measurements.

## Automated Experiments

    env -u VERIFY python3 scripts/run_experiments.py

The script performs 171 benchmark runs and saves the
results to results/results.csv. An existing output file
must be moved before starting another experiment.

## Generating Graphs

    pip install pandas numpy matplotlib
    python3 scripts/plot_results.py

Graphs and aggregated statistics are saved to results/plots/.

## Experimental Environments

- NVIDIA RTX 4060 Laptop
- AWS G4dn Metal
- AWS G6 4xlarge
- Wave GH200

The laptop experiments used a 1 GiB dataset. The other
three environments used 8 GiB datasets, as inferred from
their reported throughput and execution times.

Each environment contains 171 benchmark runs, for a total
of 684 final benchmark runs.

## Results

- results/final/: Raw final experimental data
- results/plots/: Performance graphs and aggregated statistics
- results/correctness_tests.txt: Original correctness tests
- results/integration_tests.txt: Integrated correctness tests

Reported throughput is end-to-end throughput, not isolated
physical SSD bandwidth. Individual stage times may overlap,
and read times may be accumulated across multiple threads.

Graphs report means and standard deviations across three
repetitions.