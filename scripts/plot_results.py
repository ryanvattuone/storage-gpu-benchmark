
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

INPUT = Path("results/final")
OUTPUT = Path("results/plots")
OUTPUT.mkdir(parents=True, exist_ok=True)

MIB = 1024 * 1024

FILES = {
    "RTX 4060 Laptop": "rtx4060-laptop.csv",
    "AWS G4dn Metal": "aws-g4dn-metal.csv",
    "AWS G6 4xlarge": "aws-g6-4xlarge.csv",
    "Wave GH200": "wave-gh200.csv",
}

STRATEGIES = ["sequential", "prefetch", "pipeline"]

COLORS = {
    "sequential": "#64748b",
    "prefetch": "#2563eb",
    "pipeline": "#16a34a",
}

CHUNKS = [65536, MIB, 4*MIB, 16*MIB, 64*MIB]
CHUNK_LABELS = ["64 KiB", "1 MiB", "4 MiB", "16 MiB", "64 MiB"]
ITERATIONS = [1, 10, 100, 1000, 10000, 35000, 100000]

BASE_CHUNK = 4 * MIB
BASE_ITERATIONS = 35000

# Load and validate all datasets
frames = []

keys = [
    "strategy", "chunk_size", "iterations",
    "buffers", "access", "io_mode"
]

for environment, filename in FILES.items():
    df = pd.read_csv(INPUT / filename)

    assert len(df) == 171, filename
    assert not df.isna().any().any(), filename
    assert not df.duplicated(keys + ["run"]).any(), filename

    counts = df.groupby(keys).size()
    assert len(counts) == 57, filename
    assert (counts == 3).all(), filename

    df["environment"] = environment
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# Calculate means and standard deviations
metrics = [
    "read_ms", "copy_ms", "compute_ms",
    "total_s", "throughput_gbps"
]

summary = data.groupby(
    ["environment"] + keys
)[metrics].agg(["mean", "std"])

summary.columns = [
    "_".join(col) for col in summary.columns
]

summary.reset_index().to_csv(
    OUTPUT / "summary.csv", index=False
)

print("Loaded", len(data), "benchmark runs")


def standard_buffers(df):
    return df[
        ((df.strategy == "sequential") & (df.buffers == 1))
        | ((df.strategy != "sequential") & (df.buffers == 2))
    ]


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Created", filename)


def sweep_plot(df, column, values, labels,
               xlabel, title, filename,
               strategies=STRATEGIES):

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(title, fontsize=16)

    for ax, environment in zip(axes.flat, FILES):
        subset = df[df.environment == environment]

        for strategy in strategies:
            group = (
                subset[subset.strategy == strategy]
                .groupby(column)["throughput_gbps"]
                .agg(["mean", "std"])
                .reindex(values)
            )

            ax.errorbar(
                range(len(values)),
                group["mean"],
                yerr=group["std"],
                label=strategy.capitalize(),
                color=COLORS[strategy],
                marker="o",
                capsize=3,
                linewidth=2
            )

        ax.set_title(environment)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Throughput (GB/s)")
        ax.set_xticks(range(len(values)), labels)
        ax.tick_params(axis="x", labelrotation=25)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend()

    save(fig, filename)


# 1. Sequential access: chunk size
chunk_data = standard_buffers(data[
    (data.iterations == BASE_ITERATIONS)
    & (data.io_mode == "buffered")
])

sweep_plot(
    chunk_data[chunk_data.access == "sequential"],
    "chunk_size", CHUNKS, CHUNK_LABELS,
    "Chunk size",
    "Sequential Access: Throughput vs. Chunk Size",
    "01_sequential_chunk_size.png"
)

# 2. Random access: chunk size
sweep_plot(
    chunk_data[chunk_data.access == "random"],
    "chunk_size", CHUNKS, CHUNK_LABELS,
    "Chunk size",
    "Random Access: Throughput vs. Chunk Size",
    "02_random_chunk_size.png"
)

# 3. Computational intensity
compute_data = standard_buffers(data[
    (data.chunk_size == BASE_CHUNK)
    & (data.access == "sequential")
    & (data.io_mode == "buffered")
])

sweep_plot(
    compute_data,
    "iterations", ITERATIONS,
    [str(x) for x in ITERATIONS],
    "Computation iterations",
    "Throughput vs. Computational Intensity",
    "03_compute_intensity.png"
)

# 4. Buffer count
buffer_data = data[
    (data.chunk_size == BASE_CHUNK)
    & (data.iterations == BASE_ITERATIONS)
    & (data.access == "sequential")
    & (data.io_mode == "buffered")
]

sweep_plot(
    buffer_data,
    "buffers", [1, 2, 4, 8],
    ["1", "2", "4", "8"],
    "Buffer count",
    "Throughput vs. Buffer Count",
    "04_buffer_count.png",
    strategies=["prefetch", "pipeline"]
)

# 5. Buffered vs. direct I/O
io_data = standard_buffers(data[
    (data.chunk_size == BASE_CHUNK)
    & (data.iterations == BASE_ITERATIONS)
    & (data.access == "sequential")
])

sweep_plot(
    io_data,
    "io_mode", ["buffered", "direct"],
    ["Buffered", "Direct"],
    "I/O mode",
    "Buffered vs. Direct I/O",
    "05_io_mode.png"
)

# Baseline configuration
baseline = io_data[io_data.io_mode == "buffered"]

# 6. Stage timings
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Baseline Execution Stage Timings", fontsize=16)

stage_names = ["read_ms", "copy_ms", "compute_ms"]
stage_labels = ["Read", "Copy", "Compute"]

x = np.arange(len(stage_names))
width = 0.25

for ax, environment in zip(axes.flat, FILES):
    subset = baseline[baseline.environment == environment]

    for i, strategy in enumerate(STRATEGIES):
        group = subset[subset.strategy == strategy]

        means = group[stage_names].mean() / 1000
        stds = group[stage_names].std() / 1000

        ax.bar(
            x + (i - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            color=COLORS[strategy],
            label=strategy.capitalize()
        )

    ax.set_title(environment)
    ax.set_xticks(x, stage_labels)
    ax.set_ylabel("Accumulated stage time (s)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

save(fig, "06_stage_timings.png")

# 7. Cross-environment baseline throughput
fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(FILES))

for i, strategy in enumerate(STRATEGIES):
    subset = baseline[baseline.strategy == strategy]

    group = (
        subset.groupby("environment")["throughput_gbps"]
        .agg(["mean", "std"])
        .reindex(list(FILES))
    )

    ax.bar(
        x + (i - 1) * width,
        group["mean"],
        width,
        yerr=group["std"],
        capsize=3,
        color=COLORS[strategy],
        label=strategy.capitalize()
    )

ax.set_xticks(x, list(FILES))
ax.set_ylabel("Throughput (GB/s)")
ax.set_title("Baseline Throughput Across Environments")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.text(
    0.5, 0.01,
    "Laptop dataset: 1 GiB; other environments: 8 GiB",
    ha="center", fontsize=10
)

fig.tight_layout(rect=[0, 0.04, 1, 1])
save(fig, "07_environment_comparison.png")

print("All graphs saved to", OUTPUT)