#!/usr/bin/env python3
"""Benchmark CUDA 1 block sizes; keep raw logs, CSV and plot.
Run from repository directory with ./cuda1_timed already compiled.
"""
import csv
import re
import subprocess
import statistics
from pathlib import Path

N = 100000
BLOCK_SIZES = (128, 256, 512, 1024)
REPEATS = 5
EXECUTABLE = './cuda1_timed'
OUT_DIR = Path('cuda1_benchmarks')
OUT_DIR.mkdir(exist_ok=True)

rows = []
for block in BLOCK_SIZES:
    for trial in range(1, REPEATS + 1):
        cmd = [EXECUTABLE, str(N), str(block)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        log = '$ ' + ' '.join(cmd) + '\n' + result.stdout + result.stderr
        (OUT_DIR / f'cuda1_n{N}_b{block}_trial{trial}.log').write_text(log)
        if result.returncode != 0 or not re.search(r'^PASS\s*$', result.stdout, re.M):
            raise RuntimeError(f'Failed: block={block}, trial={trial}. See log.')
        def get_time(name):
            match = re.search(rf'^GPU T_{name}: ([\d.]+) ms$', result.stdout, re.M)
            if not match:
                raise RuntimeError(f'Missing {name} timing in run b={block}, t={trial}')
            return float(match.group(1))
        row = {'N': N, 'threads_per_block': block, 'trial': trial,
               'transfer_ms': get_time('transfer'), 'kernel_ms': get_time('kernel'),
               'total_ms': get_time('total'), 'status': 'PASS'}
        rows.append(row)
        print(f"block={block:4d} trial={trial} kernel={row['kernel_ms']:.3f} ms total={row['total_ms']:.3f} ms PASS", flush=True)

with (OUT_DIR / 'cuda1_raw.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

summary = []
for block in BLOCK_SIZES:
    group = [r for r in rows if r['threads_per_block'] == block]
    summary.append({'N': N, 'threads_per_block': block,
                    'median_transfer_ms': statistics.median(r['transfer_ms'] for r in group),
                    'median_kernel_ms': statistics.median(r['kernel_ms'] for r in group),
                    'median_total_ms': statistics.median(r['total_ms'] for r in group)})
with (OUT_DIR / 'cuda1_summary.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(BLOCK_SIZES, [r['median_total_ms'] for r in summary], marker='o', label='CUDA 1 total (transfers + kernels)')
    ax.plot(BLOCK_SIZES, [r['median_kernel_ms'] for r in summary], marker='s', label='CUDA 1 kernels only')
    ax.set_xticks(BLOCK_SIZES)
    ax.set_xlabel('Threads per block')
    ax.set_ylabel('Execution time (ms)')
    ax.set_title('CUDA 1 K-Means | N=100,000; D=64; K=64 | NVIDIA A100-PCIE-40GB\n5 runs/configuration; median; CPU: insert group CPU model')
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'cuda1_threads_plot.png', dpi=180)
    plt.close(fig)
    print('Saved plot:', OUT_DIR / 'cuda1_threads_plot.png')
except ImportError:
    print('matplotlib not available: CSV/logs saved; plot not generated.')
print('Saved logs and CSVs in', OUT_DIR)
