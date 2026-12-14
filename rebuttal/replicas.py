"""Ten replicas of every global-model experiment of the paper, in a tree of their own.

The design is the paper's main grid -- every global model x distribution head x data set x
seed 0-9 -- re-run with the current code into `trained_models_replicas/`, never into
`trained_models/`. Ablations (the context-length study, the sensitivity study) are not
part of it.

Each cell is launched exactly as the paper's runs were:

* deep models (GPU):  global.py -log --dataset_name D --model M --distribution_head H
                      --scaling mean-demand --seed S
* lightgbm (CPU):     global.py -log --dataset_name D --model lightgbm
                      --distribution_head H --seed S --cpu True --num_epochs 100

and every forecast is saved at all the quantile levels the paper and rebuttal report:
`global.py` already writes `measures.dataset_qlevels`, i.e. the five paper levels
everywhere plus the nine M5-competition levels on M5.

**LightGBM** is replicated with the two selection bugs of the paper's runs fixed (see
`global.py --lgbm_legacy`): configurations are scored by the correct validation NLL and
the selected booster is the one saved. A lightgbm cell counts as done only if its run
records lgbm_legacy: false.

**Sample budget.** The one-shot models (patchTST, tide, feedforward, dlinear) draw 50000
paths straight from the distribution head (`global.py --one_shot_samples 50000`; the
paper used 10000), which makes the Monte Carlo error of their quantiles negligible -- the
closed form is not available for the Tweedie head. lightgbm draws 10000, as in the paper.
The autoregressive ones (deepAR, transformer, informer, autoformer) draw 2000 paths
(`global.py --ar_samples 2000`, the default), decoded 100 / 200 at a time so that M5 fits
in GPU memory. A cell of an autoregressive model counts as done only if its run records
num_parallel_samples 2000.

**Queues are frozen at deploy time** (`--write_queue`), one per array, and task i runs
entry i. A queue recomputed at each task's start would shift under the tasks as runs
finish, which is how a previous array left cells unassigned. A task still re-checks the
tree before doing anything, so resubmitting an array skips what has finished.

    python rebuttal/replicas.py --list
    python rebuttal/replicas.py --models lightgbm --write_queue rebuttal/replicas_cpu.json
    python rebuttal/replicas.py --queue_file rebuttal/replicas_cpu.json --index 0 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.path.join(REPO, "trained_models_replicas")

DEEP = ['deepAR', 'transformer', 'informer', 'autoformer',
        'patchTST', 'tide', 'feedforward', 'dlinear']
MODELS = DEEP + ['lightgbm']
AUTOREGRESSIVE = ['deepAR', 'transformer', 'informer', 'autoformer']
ONE_SHOT = ['patchTST', 'tide', 'feedforward', 'dlinear']
ONE_SHOT_SAMPLES = 50000
DATASETS = ['Auto', 'carparts', 'RAF', 'UCI', 'M5']
# M5 aggregated to item x state (L11) and item (L10), data/m5_levels.py. Not in the
# default grid: they are run on request, into a tree of their own.
M5_LEVELS = ['M5_L11', 'M5_L10']
HEADS = ['negbin', 'hsnb', 'tweedie']
SEEDS = list(range(10))
SAMPLES = 2000

# Median wall-clock in minutes of the paper's runs (trained_models/*/log.txt), only used to
# order and size the queues. M5 adds the 2000-path draw for the autoregressive models.
COST = {'M5': {'autoformer': 381 + 40, 'deepAR': 352 + 10, 'dlinear': 306,
               'feedforward': 346, 'informer': 343 + 115, 'patchTST': 302, 'tide': 293,
               'transformer': 393 + 115, 'lightgbm': 514}}
# The aggregated M5 levels: the replicas' measured M5 times (train + 2000-path draw, after the
# forecasting-loop fix), scaled down for the fewer series -- 0.3 / 0.1 for lightgbm, whose
# tabular set is 20 windows per series, ~0.5 / 0.35 for the deep models, whose training
# is mostly a fixed number of batches. Only used to order and size the queues.
_M5_MEASURED = {'autoformer': 114, 'deepAR': 49, 'dlinear': 37, 'feedforward': 58,
                'informer': 198, 'patchTST': 60, 'tide': 47, 'transformer': 224}
for _d, _deep, _lgbm in (('M5_L11', 0.5, 0.3), ('M5_L10', 0.35, 0.1)):
    COST[_d] = {m: round(t * _deep) for m, t in _M5_MEASURED.items()}
    COST[_d]['lightgbm'] = round(514 * _lgbm)


def cost(model, dataset):
    if dataset in COST and model in COST[dataset]:
        return COST[dataset][model]
    return 45.0 if model == 'lightgbm' else 8.0


def key_of(c):
    return (c['model'], c['dataset'], c['head'], c['seed'])


def scan(root):
    """Every run folder under `root`, grouped by cell.

    Returns {cell: [(folder, done), ...]}, where `done` means global.py finished
    (metrics.json, written last) with the sample budget and fixes of the design.
    """
    out = {}
    if not os.path.isdir(root):
        return out
    for folder in os.listdir(root):
        exp = os.path.join(root, folder, "experiment.json")
        if not os.path.exists(exp):
            continue
        try:
            with open(exp) as f:
                info = json.load(f)
        except (OSError, ValueError):
            continue
        cell = (info.get('model'), info.get('dataset'), info.get('distribution_head'),
                info.get('seed'))
        trained = os.path.exists(os.path.join(root, folder, "metrics.json"))
        if info.get('model') in ONE_SHOT:
            # a one-shot run only counts if it was drawn at the replica budget
            trained = trained and info.get('one_shot_samples') == ONE_SHOT_SAMPLES
        if info.get('model') == 'lightgbm':
            # only runs with the LightGBM fixes count (selection by the correct NLL, the
            # selected booster saved); runs from the paper's code lack the field
            trained = trained and info.get('lgbm_legacy') is False
        if info.get('model') in AUTOREGRESSIVE:
            # drawn at SAMPLES paths (global.py records the total as num_parallel_samples)
            trained = trained and info.get('num_parallel_samples') == SAMPLES
        out.setdefault(cell, []).append((folder, trained))
    return out


def status(cell, runs):
    """'done' or 'train' for one cell, given scan()'s entry."""
    return 'done' if any(done for _, done in runs) else 'train'


def grid(models, datasets, heads, seeds):
    for m in models:
        for d in datasets:
            for h in heads:
                for s in seeds:
                    yield {'model': m, 'dataset': d, 'head': h, 'seed': s,
                           'cost': cost(m, d)}


def train_cmd(c, out_root):
    cmd = [sys.executable, os.path.join("src", "global.py"), '-log',
           '--dataset_name', c['dataset'], '--model', c['model'],
           '--distribution_head', c['head'], '--seed', str(c['seed']),
           '--out_root', out_root]
    if c['model'] == 'lightgbm':
        # as in the paper: CPU, no scaling (LightGBMLSS rejects it), 100 sampled configs
        cmd += ['--cpu', 'True', '--num_epochs', '100']
    else:
        # GPU, picked up automatically. Never pass --cpu here: it is type=bool, so even
        # "--cpu False" would switch CPU mode on.
        cmd += ['--scaling', 'mean-demand']
        if c['model'] in ONE_SHOT:
            cmd += ['--one_shot_samples', str(ONE_SHOT_SAMPLES)]
        if c['model'] in AUTOREGRESSIVE:
            cmd += ['--ar_samples', str(SAMPLES)]
    return cmd


def run_cell(c, args):
    label = f"{c['model']}/{c['dataset']}/{c['head']}/seed={c['seed']}"
    state = status(key_of(c), scan(args.out_root).get(key_of(c), []))
    if state == 'done':
        print(f"{label}: already done", flush=True)
        return True

    for attempt in range(1, args.retries + 1):
        t0 = time.time()
        cmd = train_cmd(c, args.out_root)
        if args.dry_run:
            print(f"{label}: would run\n    {' '.join(cmd)}")
            return True
        rc = subprocess.run(cmd, cwd=REPO).returncode
        minutes = (time.time() - t0) / 60
        if rc == 0:
            print(f"{label}: trained in {minutes:.1f} min (attempt {attempt})", flush=True)
            break
        print(f"{label}: attempt {attempt}/{args.retries} FAILED (exit {rc}) after "
              f"{minutes:.1f} min", flush=True)
    else:
        print(f"{label}: FAILED on all {args.retries} attempts", flush=True)
        return False
    return status(key_of(c), scan(args.out_root).get(key_of(c), [])) == 'done'


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out_root', default=DEFAULT_ROOT)
    p.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    p.add_argument('--datasets', nargs='+', default=DATASETS, choices=DATASETS + M5_LEVELS)
    p.add_argument('--heads', nargs='+', default=HEADS, choices=HEADS)
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--retries', type=int, default=3,
                   help='training attempts per cell; a run that diverges to NaN fails fast')
    p.add_argument('--list', action='store_true', help='print what is pending and its cost')
    p.add_argument('--write_queue', metavar='PATH',
                   help='write the pending cells to a frozen queue file and exit')
    p.add_argument('--queue_file', metavar='PATH', help='run entry --index of this queue '
                   '(or, with --n_tasks, every N_TASKS-th entry from --index)')
    p.add_argument('--index', type=int, default=None)
    p.add_argument('--n_tasks', type=int, default=None,
                   help='with --queue_file: task INDEX of N_TASKS runs entries INDEX, '
                        'INDEX+N_TASKS, ... one after the other. The gpu QoS caps a user at '
                        '150 submitted jobs and mps=200 at once, so the 1200 GPU cells run '
                        'as a few long tasks rather than one task per cell.')
    p.add_argument('--dry-run', dest='dry_run', action='store_true')
    args = p.parse_args()

    if args.queue_file:
        with open(args.queue_file) as f:
            frozen = json.load(f)
        if args.index is None or not 0 <= args.index < len(frozen):
            raise SystemExit(f"--index must be in 0..{len(frozen) - 1}")
        os.makedirs(args.out_root, exist_ok=True)
        if args.n_tasks:
            mine = frozen[args.index::args.n_tasks]
            print(f"task {args.index + 1}/{args.n_tasks}: {len(mine)} cell(s), "
                  f"~{sum(c['cost'] for c in mine)/60:.0f} h estimated", flush=True)
            failed = []
            for k, c in enumerate(mine, 1):
                print(f"[{k}/{len(mine)}] {c['model']}/{c['dataset']}/{c['head']}/"
                      f"seed={c['seed']} (~{c['cost']:.0f} min)", flush=True)
                if not run_cell(c, args):                # keep the task going
                    failed.append(f"{c['model']}/{c['dataset']}/{c['head']}/seed={c['seed']}")
            print(f"\ntask {args.index + 1}/{args.n_tasks} finished: "
                  f"{len(mine) - len(failed)} done, {len(failed)} failed")
            for f in failed:
                print(f"  FAILED {f}")
            sys.exit(0)
        c = frozen[args.index]
        print(f"entry {args.index + 1}/{len(frozen)}: {c['model']}/{c['dataset']}/"
              f"{c['head']}/seed={c['seed']} (~{c['cost']:.0f} min)", flush=True)
        sys.exit(0 if run_cell(c, args) else 1)

    runs = scan(args.out_root)
    cells = list(grid(args.models, args.datasets, args.heads, args.seeds))
    pending = [c for c in cells if status(key_of(c), runs.get(key_of(c), [])) != 'done']
    pending.sort(key=lambda c: (-c['cost'], c['model'], c['dataset'], c['head'], c['seed']))

    if args.write_queue:
        with open(args.write_queue, "w") as f:
            json.dump(pending, f, indent=1)
        print(f"wrote {len(pending)} cell(s) to {args.write_queue}")
        return

    print(f"tree: {args.out_root}")
    print(f"{len(cells)} cell(s) in the design, {len(cells) - len(pending)} done, "
          f"{len(pending)} pending, ~{sum(c['cost'] for c in pending)/60:.0f} h serially\n")
    by = {}
    for c in pending:
        k = (c['dataset'], c['model'])
        by.setdefault(k, [0, 0.0])
        by[k][0] += 1
        by[k][1] += c['cost']
    print(f"{'dataset':<9}{'model':<12}{'pending':>8}{'hours':>8}")
    for (d, m), (n, h) in sorted(by.items()):
        print(f"{d:<9}{m:<12}{n:>8}{h/60:>8.1f}")


if __name__ == "__main__":
    main()
