#!/usr/bin/env python3
"""Compare the *same* CUDA1 multi-GPU implementation in 1-GPU vs 2-GPU mode.
LLM-generated helper; run only on an Akka node with both GPUs available.
Usage: python3 benchmark_cuda1_2gpu.py --trials 3
       python3 benchmark_cuda1_2gpu.py --datasets 64k 128k 256k --trials 5
"""
import argparse
import csv
import pathlib
import re
import statistics
import subprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['64k', '128k', '256k'])
    ap.add_argument('--trials', type=int, default=3)
    ap.add_argument('--iterations', type=int, default=10)
    ap.add_argument('--threads', type=int, default=128)
    ap.add_argument('--verify', action='store_true', help='slow: run serial CPU verification on every trial')
    args = ap.parse_args()
    if args.trials < 1:
        ap.error('--trials must be positive')
    out = pathlib.Path('cuda1_2gpu_benchmarks')
    out.mkdir(exist_ok=True)
    with (out / 'hardware.txt').open('w') as f:
        f.write(subprocess.run(['nvidia-smi', '-L'], text=True, capture_output=True).stdout)
        f.write('\nGPU model details:\n')
        f.write(subprocess.run(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv'], text=True, capture_output=True).stdout)
    rows = []
    for name in args.datasets:
        path = pathlib.Path('kmeans/datasets') / f'{name}.bin'
        if not path.exists():
            raise SystemExit(f'Missing {path}. Generate it using ./generate_dataset {name} from kmeans/')
        for gpus in (1, 2):
            for trial in range(1, args.trials + 1):
                cmd = ['./cuda1_2gpu', str(path), str(args.iterations), str(args.threads), str(gpus)]
                if not args.verify:
                    cmd.append('--skip-verify')
                p = subprocess.run(cmd, text=True, capture_output=True)
                log = out / f'{name}_{gpus}gpu_trial{trial}.log'
                log.write_text('$ ' + ' '.join(cmd) + '\n' + p.stdout + p.stderr)
                if p.returncode != 0 or ('PASS' not in p.stdout if args.verify else 'Verification: SKIPPED' not in p.stdout):
                    raise SystemExit(f'Failed {cmd}. See {log}')
                match = re.search(r'End-to-end timed work:\s*([\d.]+)\s*ms', p.stdout)
                if not match:
                    raise SystemExit(f'Missing timing in {log}')
                t = float(match.group(1))
                rows.append({'dataset': name, 'gpus': gpus, 'trial': trial, 'total_ms': t,
                             'iterations': args.iterations, 'threads': args.threads,
                             'verification': 'PASS' if args.verify else 'SKIPPED; validate separately'})
                print(f'{name:>4s} | GPU(s)={gpus} trial={trial} | {t:.3f} ms | {rows[-1]["verification"]}', flush=True)
    with (out / 'raw.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    summary = []
    for name in args.datasets:
        medians = {}
        for gpus in (1, 2):
            medians[gpus] = statistics.median(r['total_ms'] for r in rows if r['dataset'] == name and r['gpus'] == gpus)
        summary.append({'dataset': name, 'one_gpu_ms': medians[1], 'two_gpu_ms': medians[2],
                        'speedup_1gpu_over_2gpu': medians[1] / medians[2]})
    with (out / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys()); w.writeheader(); w.writerows(summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = [r['dataset'] for r in summary]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(labels, [r['one_gpu_ms'] for r in summary], marker='o', label='1 NVIDIA A100')
    ax.plot(labels, [r['two_gpu_ms'] for r in summary], marker='s', label='2 NVIDIA A100s')
    ax.set(xlabel='Dataset size', ylabel='Median end-to-end execution time (ms)',
           title=f'CUDA1 K-Means: 1 GPU vs 2 GPUs | {args.iterations} iterations | {args.threads} threads/block\n'
                 f'{args.trials} trials/configuration; same code and dataset')
    ax.legend(); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(out / 'one_vs_two_gpus.png', dpi=170)
    print('\nSaved logs, hardware.txt, raw.csv, summary.csv, one_vs_two_gpus.png to', out)
    for r in summary:
        print(f'{r["dataset"]}: 1 GPU {r["one_gpu_ms"]:.3f} ms, 2 GPUs {r["two_gpu_ms"]:.3f} ms, speedup {r["speedup_1gpu_over_2gpu"]:.3f}x')


if __name__ == '__main__':
    main()

