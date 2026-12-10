
import csv
import os
import re
import statistics
import subprocess
from pathlib import Path

PROGRAMS = {
    "factor1": "./cuda3_factor1",
    "factor2": "./cuda3",
}

DATASETS = ["64k", "128k", "256k", "512k"]
BLOCK_SIZES = [128, 256, 512, 1024]
REPEATS = 5
ITERATIONS = 3

OUT = Path("logs/cuda3_benchmarks")
OUT.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["CUDA_VISIBLE_DEVICES"] = "1"

rows = []

for dataset in DATASETS:
    for block in BLOCK_SIZES:
        for name, executable in PROGRAMS.items():
            for trial in range(1, REPEATS + 1):
                command = [
                    executable,
                    f"kmeans/datasets/{dataset}.bin",
                    str(ITERATIONS),
                    str(block),
                    "--benchmark",
                ]

                print(
                    f"{name}: {dataset}, "
                    f"{block} threads, trial {trial}/{REPEATS}",
                    flush=True
                )

                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    env=env,
                )

                log_file = OUT / (
                    f"{name}_{dataset}_{block}_trial{trial}.log"
                )
                log_file.write_text(
                    result.stdout + result.stderr
                )

                if result.returncode != 0:
                    raise RuntimeError(
                        f"Benchmark failed: {log_file}"
                    )

                times = {}
                for metric in ["transfer", "kernel", "total"]:
                    match = re.search(
                        rf"GPU T_{metric}:\s*([\d.]+)",
                        result.stdout,
                    )
                    if not match:
                        raise RuntimeError(
                            f"Missing {metric}: {log_file}"
                        )
                    times[metric] = float(match.group(1))

                if "BENCHMARK (CPU verification skipped)" not in result.stdout:
                    raise RuntimeError(
                        f"Unexpected output: {log_file}"
                    )

                rows.append({
                    "implementation": name,
                    "dataset": dataset,
                    "threads": block,
                    "trial": trial,
                    "transfer_ms": times["transfer"],
                    "kernel_ms": times["kernel"],
                    "total_ms": times["total"],
                })

                # Save progress after every successful run.
                with (OUT / "raw_results.csv").open(
                    "w", newline=""
                ) as file:
                    writer = csv.DictWriter(
                        file, fieldnames=rows[0].keys()
                    )
                    writer.writeheader()
                    writer.writerows(rows)

summary = []

for dataset in DATASETS:
    for block in BLOCK_SIZES:
        for name in PROGRAMS:
            selected = [
                row for row in rows
                if row["dataset"] == dataset
                and row["threads"] == block
                and row["implementation"] == name
            ]

            summary.append({
                "implementation": name,
                "dataset": dataset,
                "threads": block,
                "median_transfer_ms": statistics.median(
                    row["transfer_ms"] for row in selected
                ),
                "median_kernel_ms": statistics.median(
                    row["kernel_ms"] for row in selected
                ),
                "median_total_ms": statistics.median(
                    row["total_ms"] for row in selected
                ),
            })

with (OUT / "summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(
        file, fieldnames=summary[0].keys()
    )
    writer.writeheader()
    writer.writerows(summary)

print("\nBenchmark complete!")
print(f"Raw results: {OUT / 'raw_results.csv'}")
print(f"Summary: {OUT / 'summary.csv'}")


