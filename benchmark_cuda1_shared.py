#!/usr/bin/env python3
"""Repeatable shared-dataset CUDA 1 block-size benchmark.

Run from repository root after compiling cuda1_shared:
    python3 benchmark_cuda1_shared.py
Optionally pass a different dataset:
    python3 benchmark_cuda1_shared.py kmeans/datasets/64k.bin

Each result is checked for PASS. CPU reference verification is performed by the
CUDA executable, but only its reported GPU transfer/kernel intervals are graphed.
"""
import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path

DATASET = sys.argv[1] if len(sys.argv) > 1 else 'kmeans/datasets/64k.bin'
ITERATIONS = 10
BLOCK_SIZES = (128, 256, 512, 1024)
REPEATS = 5
EXECUTABLE = './cuda1_shared'
OUT = Path('cuda1_shared_benchmarks')
OUT.mkdir(exist_ok=True)

if not Path(DATASET).is_file():
    sys.exit(f'Dataset not found: {DATASET} (run from repository root)')
if not Path(EXECUTABLE).is_file():
    sys.exit(f'Executable not found: {EXECUTABLE}. Compile cuda1_shared first.')


def run_capture(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def field(output, name):
    m = re.search(r'^GPU T_' + name + r':\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s*$', output, re.M)
    if not m:
        raise ValueError('Missing GPU T_' + name + ' in program output')
    return float(m.group(1))


cpu_model = 'unknown CPU'
code, out, _ = run_capture(['lscpu'])
if code == 0:
    for line in out.splitlines():
        if line.startswith('Model name:'):
            cpu_model = line.split(':', 1)[1].strip()
            break
code, out, _ = run_capture(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'])
gpu_model = out.strip().splitlines()[0] if code == 0 and out.strip() else 'unknown GPU'
(OUT / 'hardware.txt').write_text(f'GPU: {gpu_model}\nCPU: {cpu_model}\nDataset: {DATASET}\nIterations: {ITERATIONS}\nBlocks: {BLOCK_SIZES}\nTrials per block: {REPEATS}\nCompiler flag: --fmad=false (confirm in your build command)\n')

rows = []
for block in BLOCK_SIZES:
    for trial in range(1, REPEATS + 1):
        cmd = [EXECUTABLE, DATASET, str(ITERATIONS), str(block)]
        code, stdout, stderr = run_capture(cmd)
        log_path = OUT / f'cuda1_shared_b{block}_trial{trial}.log'
        log_path.write_text('$ ' + ' '.join(cmd) + '\n' + stdout + stderr)
        if code != 0 or not re.search(r'^PASS\s*$', stdout, re.M):
            sys.exit(f'FAILED for block={block}, trial={trial}. Inspect {log_path}')
        try:
            transfer = field(stdout, 'transfer')
            kernel = field(stdout, 'kernel')
            total = field(stdout, 'total')
        except ValueError as exc:
            sys.exit(f'{exc}; inspect {log_path}')
        rows.append({'dataset': DATASET, 'iterations': ITERATIONS,
                     'threads_per_block': block, 'trial': trial,
                     'transfer_ms': transfer, 'kernel_ms': kernel,
                     'total_ms': total, 'status': 'PASS'})
        print(f'block={block:4d} trial={trial} transfer={transfer:.3f} ms '
              f'kernel={kernel:.3f} ms total={total:.3f} ms PASS', flush=True)

with (OUT / 'cuda1_shared_raw.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

summary = []
for block in BLOCK_SIZES:
    sample = [r for r in rows if r['threads_per_block'] == block]
    summary.append({'dataset': DATASET, 'iterations': ITERATIONS, 'threads_per_block': block,
                    'median_transfer_ms': statistics.median(x['transfer_ms'] for x in sample),
                    'median_kernel_ms': statistics.median(x['kernel_ms'] for x in sample),
                    'median_total_ms': statistics.median(x['total_ms'] for x in sample)})
with (OUT / 'cuda1_shared_summary.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=summary[0].keys())
    w.writeheader()
    w.writerows(summary)

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(BLOCK_SIZES, [x['median_total_ms'] for x in summary], marker='o', label='CUDA 1 total (transfers + kernels)')
    ax.plot(BLOCK_SIZES, [x['median_kernel_ms'] for x in summary], marker='s', label='CUDA 1 kernels only')
    ax.set_xticks(BLOCK_SIZES)
    ax.set_xlabel('Threads per block')
    ax.set_ylabel('Median execution time (ms)')
    ax.set_title(f'CUDA 1 shared dataset: {Path(DATASET).name} | {gpu_model}\n'
                 f'CPU: {cpu_model} | {ITERATIONS} iterations | {REPEATS} trials/configuration')
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'cuda1_shared_threads_plot.png', dpi=180)
    plt.close(fig)
    print('Saved plot:', OUT / 'cuda1_shared_threads_plot.png')
except ImportError:
    print('Matplotlib missing; CSV and logs saved, but plot not generated.')

print('Saved results to:', OUT)

