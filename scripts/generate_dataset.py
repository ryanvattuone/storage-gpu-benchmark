import os
import random
import sys

MIB = 1024 * 1024
GIB = 1024 * MIB
BLOCK_SIZE = 64 * MIB

if len(sys.argv) < 2:
    print("usage: python3 generate_dataset.py SIZE [SEED] [OUTPUT]")
    print("example: python3 generate_dataset.py 4GiB 42 data/dataset.bin")
    sys.exit(1)

size_text = sys.argv[1]

if size_text.endswith("GiB"):
    total_size = int(size_text[:-3]) * GIB
elif size_text.endswith("MiB"):
    total_size = int(size_text[:-3]) * MIB
else:
    print("size must end with GiB or MiB, like 4GiB or 100MiB")
    sys.exit(1)

if total_size <= 0:
    print("size must be greater than 0")
    sys.exit(1)

seed = 42
if len(sys.argv) > 2:
    seed = int(sys.argv[2])

output = "data/dataset.bin"
if len(sys.argv) > 3:
    output = sys.argv[3]

folder = os.path.dirname(output)
if folder != "":
    os.makedirs(folder, exist_ok=True)

rng = random.Random(seed)
written = 0

with open(output, "wb") as f:
    while written < total_size:
        size = min(BLOCK_SIZE, total_size - written)
        f.write(rng.randbytes(size))
        written += size
        print(written // MIB, "/", total_size // MIB, "MiB written")

    f.flush()
    os.fsync(f.fileno())

print(output, total_size, "bytes, seed", seed)
