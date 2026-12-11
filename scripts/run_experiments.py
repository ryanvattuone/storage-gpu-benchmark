import csv
import os
import subprocess
import sys

DATASET = "data/dataset.bin"
OUTPUT = "results/results.csv"
RUNS = 3
TIMEOUT = 600

KIB = 1024
MIB = 1024 * 1024

BASE_CHUNK = 4 * MIB
BASE_ITERATIONS = 35000
BASE_BUFFERS = 2
BASE_ACCESS = "sequential"
BASE_IO = "buffered"

CHUNK_SIZES = [64 * KIB, 1 * MIB, 4 * MIB, 16 * MIB, 64 * MIB]
ITERATIONS = [1, 10, 100, 1000, 10000, 35000, 100000]
BUFFER_COUNTS = [1, 2, 4, 8]
ACCESS_PATTERNS = ["sequential", "random"]
IO_MODES = ["buffered", "direct"]

PROGRAMS = ["sequential", "prefetch", "pipeline"]

COLUMNS = ["strategy", "chunk_size", "iterations", "buffers", "access", "io_mode", "run",
           "read_ms", "copy_ms", "compute_ms", "total_s", "throughput_gbps"]


def clear_cache():
    subprocess.run(["sync"])
    if os.access("/proc/sys/vm/drop_caches", os.W_OK):
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("3\n")
    else:
        fd = os.open(DATASET, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def run_program(program, chunk, iterations, buffers, access, io_mode):
    command = ["./" + program, DATASET, str(chunk), str(iterations), str(buffers), access, io_mode]

    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        print("  timed out:", " ".join(command))
        return None

    if result.returncode != 0:
        print("  failed:", " ".join(command))
        print("  " + result.stderr.strip())
        return None

    values = {}
    for line in result.stdout.splitlines():
        if ":" in line:
            name, value = line.split(":", 1)
            name = name.strip()
            words = value.split()
            if len(words) > 0:
                values[name] = words[0]

    needed = ["Read time", "Copy time", "Compute time", "Total time", "Throughput", "Total bytes"]
    for name in needed:
        if name not in values:
            print("  missing", name, "in output of:", " ".join(command))
            return None

    expected_bytes = os.path.getsize(DATASET)

    if values["Total bytes"] != str(expected_bytes):
        print("Incorrect byte count:", values["Total bytes"])
        print("Expected:", expected_bytes)
        return None

    return values


settings = []
for access in ACCESS_PATTERNS:
    for chunk in CHUNK_SIZES:
        settings.append((chunk, BASE_ITERATIONS, BASE_BUFFERS, access, BASE_IO))
for iterations in ITERATIONS:
    settings.append((BASE_CHUNK, iterations, BASE_BUFFERS, BASE_ACCESS, BASE_IO))
for buffers in BUFFER_COUNTS:
    settings.append((BASE_CHUNK, BASE_ITERATIONS, buffers, BASE_ACCESS, BASE_IO))
for io_mode in IO_MODES:
    settings.append((BASE_CHUNK, BASE_ITERATIONS, BASE_BUFFERS, BASE_ACCESS, io_mode))

unique_settings = []
for setting in settings:
    if setting not in unique_settings:
        unique_settings.append(setting)

if os.path.exists(OUTPUT):
    print(OUTPUT, "already exists, move or delete it first")
    sys.exit(1)

os.makedirs("results", exist_ok=True)

with open(OUTPUT, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=COLUMNS)
    writer.writeheader()

    for chunk, iterations, buffers, access, io_mode in unique_settings:
        for program in PROGRAMS:
            if program == "sequential" and buffers != BASE_BUFFERS:
                continue

            program_buffers = buffers
            if program == "sequential":
                program_buffers = 1

            for run in range(1, RUNS + 1):
                print(program, "chunk", chunk, "iterations", iterations, "buffers", program_buffers,
                      access, io_mode, "run", run)

                clear_cache()
                values = run_program(program, chunk, iterations, program_buffers, access, io_mode)
                if values is None:
                    sys.exit("Benchmark failed. Stopping experiments.")

                row = {
                    "strategy": program,
                    "chunk_size": chunk,
                    "iterations": iterations,
                    "buffers": program_buffers,
                    "access": access,
                    "io_mode": io_mode,
                    "run": run,
                    "read_ms": values["Read time"],
                    "copy_ms": values["Copy time"],
                    "compute_ms": values["Compute time"],
                    "total_s": values["Total time"],
                    "throughput_gbps": values["Throughput"],
                }

                writer.writerow(row)
                f.flush()

print("done, results in", OUTPUT)
