import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path

DATASET = sys.argv[1] if len(sys.argv) > 1 else 'kmeans/datasets/64k.bin'
ITERATIONS = 10
BLOCK_SIZES = (128, 256, 512, 1024)
TRIALS = 5
EXECUTABLE = './cuda2'
OUTPUT_FOLDER = Path('logs/cuda2_benchmarks')
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

if not Path(DATASET).is_file():
    sys.exit('Dataset not found: ' + DATASET)
if not Path(EXECUTABLE).is_file():
    sys.exit('Program not found: ' + EXECUTABLE)


def run(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True)
        return result.returncode, result.stdout, result.stderr
    except FileNotFoundError:
        return 1, '', ''


def read_time(output, name):
    match = re.search(r'^GPU T_' + name + r':\s*([0-9.eE+-]+)\s*ms', output, re.M)
    if not match:
        raise ValueError('Missing GPU T_' + name)
    return float(match.group(1))


cpu_model = 'unknown CPU'
code, output, _ = run(['lscpu'])
for line in output.splitlines():
    if line.startswith('Model name:'):
        cpu_model = line.split(':', 1)[1].strip()
        break
code, output, _ = run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'])
gpu_model = output.strip().splitlines()[0] if output.strip() else 'unknown GPU'
(OUTPUT_FOLDER / 'hardware.txt').write_text(
    f'GPU: {gpu_model}\nCPU: {cpu_model}\nDataset: {DATASET}\nIterations: {ITERATIONS}\n'
    f'Threads per block: {BLOCK_SIZES}\nTrials per setting: {TRIALS}\n')

rows = []
for block_size in BLOCK_SIZES:
    for trial in range(1, TRIALS + 1):
        command = [EXECUTABLE, DATASET, str(ITERATIONS), str(block_size)]
        code, stdout, stderr = run(command)
        log_file = OUTPUT_FOLDER / f'cuda2_b{block_size}_trial{trial}.log'
        log_file.write_text('$ ' + ' '.join(command) + '\n' + stdout + stderr)
        if code != 0 or not re.search(r'^PASS\s*$', stdout, re.M):
            sys.exit(f'FAILED for threads={block_size}, trial={trial}. See {log_file}')
        row = {'dataset': DATASET, 'iterations': ITERATIONS, 'threads_per_block': block_size,
               'trial': trial, 'transfer_ms': read_time(stdout, 'transfer'),
               'kernel_ms': read_time(stdout, 'kernel'), 'total_ms': read_time(stdout, 'total'),
               'status': 'PASS'}
        rows.append(row)
        print(f"threads={block_size:4d} trial={trial} transfer={row['transfer_ms']:.3f} ms "
              f"kernel={row['kernel_ms']:.3f} ms total={row['total_ms']:.3f} ms PASS", flush=True)

with (OUTPUT_FOLDER / 'cuda2_raw.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

summary = []
for block_size in BLOCK_SIZES:
    sample = [row for row in rows if row['threads_per_block'] == block_size]
    summary.append({'dataset': DATASET, 'iterations': ITERATIONS, 'threads_per_block': block_size,
                    'median_transfer_ms': statistics.median(row['transfer_ms'] for row in sample),
                    'median_kernel_ms': statistics.median(row['kernel_ms'] for row in sample),
                    'median_total_ms': statistics.median(row['total_ms'] for row in sample)})
with (OUTPUT_FOLDER / 'cuda2_summary.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print()
for line in summary:
    print(f"threads={line['threads_per_block']:4d} median transfer={line['median_transfer_ms']:.3f} ms "
          f"kernel={line['median_kernel_ms']:.3f} ms total={line['median_total_ms']:.3f} ms")

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(figsize=(11, 5.5))
    axes.plot(BLOCK_SIZES, [line['median_total_ms'] for line in summary], marker='o',
              label='CUDA 2 total (transfers + kernels)')
    axes.plot(BLOCK_SIZES, [line['median_kernel_ms'] for line in summary], marker='s',
              label='CUDA 2 kernels only')
    axes.set_xticks(BLOCK_SIZES)
    axes.set_xlabel('Threads per block')
    axes.set_ylabel('Median execution time (ms)')
    axes.set_title(f'CUDA 2 shared memory: {Path(DATASET).name} | {gpu_model}\n'
                   f'CPU: {cpu_model} | {ITERATIONS} iterations | {TRIALS} trials/configuration')
    axes.grid(alpha=0.25)
    axes.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_FOLDER / 'cuda2_threads_plot.png', dpi=180)
    print('Saved plot:', OUTPUT_FOLDER / 'cuda2_threads_plot.png')
except ImportError:
    print('Matplotlib is missing. Logs and CSV files are saved, but no plot was made.')

print('Saved results to:', OUTPUT_FOLDER)
