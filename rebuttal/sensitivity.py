"""One-factor-at-a-time sensitivity of the paper's conclusions to the hyperparameters.

The question this answers is not "what is the best configuration for each model" -- an
exhaustive search is what the paper says it could not afford, and tuning every
architecture to its own optimum would answer a different question anyway.  It is the
narrower one a reviewer actually needs settled:

    does the ranking of the architectures survive perturbations of the hyperparameters
    that were fixed by convention, and is the variation those perturbations induce
    larger or smaller than the between-seed variation the paper already reports?

So every factor is moved *one at a time* around the paper's defaults, the same grid is
applied to every architecture, and the default cell is re-run inside this study rather
than borrowed from ``trained_models/`` -- so that every number compared here was produced
by the same code path, with the same sample budget, on the same seeds.

Factors
-------
``base``      the paper's configuration, re-run here as the OFAT centre point.
``context``   context length: h (short), the paper's h*w, and min(2*h*w, train length).
``width``     every hidden dimension halved and doubled.
``depth``     number of layers halved and doubled (DLinear has none: it is linear).
``lr``        AdamW learning rate 2e-4 / 6e-4 / 2e-3.
``batch``     mini-batch size 64 / 128 / 256.
``dropout``   0.0 / 0.1 / 0.3 (DLinear and the FNN have no dropout).

Two hyperparameters the referee named are deliberately *not* in the grid, because they
are not free parameters of this protocol:

* **number of training epochs** -- training runs to a cap of 1e4 epochs and stops on the
  validation loss (patience 20, min delta 1e-3), restoring the best checkpoint.  The
  epoch count is therefore selected per run, not chosen by us; ``--factors patience``
  perturbs the stopping rule itself if you want that shown.
* **number of Monte Carlo sample paths** -- settled exactly, not empirically, in
  ``rebuttal/sample_size.py``.

Usage
-----
    python rebuttal/sensitivity.py --list                      # queue and cost estimate
    python rebuttal/sensitivity.py --datasets carparts --models tide --seeds 0
    python rebuttal/sensitivity.py --shard 0 --n_shards 24     # one cluster shard

The paper's study is ``--preset full`` with seeds 0-2 on the four small data sets
(``cluster/jobs/sensitivity.slurm``) and seed 0 on M5 (``cluster/jobs/sensitivity_m5.slurm``);
``rebuttal/sensitivity_report.py`` then reads the tree.

Runs land in ``trained_models_sensitivity/`` -- a sibling of ``trained_models/``, never
inside it, because ``results.ipynb`` and ``model_comparison.run_table`` aggregate every
folder carrying a ``metrics.json`` under their root and would otherwise average this
study in with the paper's runs.

Resumable: a cell whose output folder already holds a ``metrics.json`` is skipped, so
resubmitting an array continues where it stopped and re-running a finished array is free.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT_ROOT = os.path.join(REPO, "trained_models_sensitivity")

# The five architectures the paper's Table 3 compares (model_comparison.PAPER_ARCHITECTURES).
MODELS = ['tide', 'dlinear', 'feedforward', 'deepAR', 'patchTST']

DATASETS = ['Auto', 'carparts', 'RAF', 'UCI', 'M5']

# M5 costs ~100x what the others do and runs as its own array, at one seed per cell --
# see cluster/jobs/sensitivity_m5.slurm.
SMALL_DATASETS = ['Auto', 'carparts', 'RAF', 'UCI']

FACTORS = ['base', 'context', 'width', 'depth', 'lr', 'batch', 'dropout', 'patience']
CORE_FACTORS = ['base', 'context', 'width', 'lr']

# Median wall-clock in minutes of the paper's own runs, read off the timestamps in
# trained_models/*/log.txt, split as (training, forecasting+metrics).
#
# The split matters. On the four small data sets training dominates, so a knob that makes
# training 2x longer makes the run 2x longer. On M5 it is the reverse: drawing the
# forecasts and computing the M5 competition measures is ~75-90% of the run and barely
# depends on the model's size, so the same knob costs far less than 2x. Estimating the
# cost as train * multiplier + predict, rather than total * multiplier, is what keeps the
# M5 array from being sized three times too large.
COST = {
    ('tide', 'Auto'): (2.0, 0.6), ('dlinear', 'Auto'): (2.5, 0.7),
    ('feedforward', 'Auto'): (2.8, 0.8), ('deepAR', 'Auto'): (2.8, 0.8),
    ('patchTST', 'Auto'): (2.5, 0.5),

    ('tide', 'carparts'): (2.0, 0.4), ('dlinear', 'carparts'): (2.2, 0.5),
    ('feedforward', 'carparts'): (2.9, 0.6), ('deepAR', 'carparts'): (6.1, 0.5),
    ('patchTST', 'carparts'): (3.3, 0.5),

    ('tide', 'RAF'): (2.1, 1.7), ('dlinear', 'RAF'): (2.9, 2.1),
    ('feedforward', 'RAF'): (3.3, 2.1), ('deepAR', 'RAF'): (11.7, 1.9),
    ('patchTST', 'RAF'): (5.5, 1.8),

    ('tide', 'UCI'): (1.8, 0.2), ('dlinear', 'UCI'): (2.3, 0.2),
    ('feedforward', 'UCI'): (2.0, 0.2), ('deepAR', 'UCI'): (5.0, 0.2),
    ('patchTST', 'UCI'): (2.9, 0.2),

    ('tide', 'M5'): (68., 225.), ('dlinear', 'M5'): (36., 270.),
    ('feedforward', 'M5'): (88., 257.), ('deepAR', 'M5'): (96., 256.),
    ('patchTST', 'M5'): (73., 229.),
}


def cost_minutes(model, dataset, multiplier):
    """Estimated wall-clock for one run: the knob scales training, not forecasting."""
    train, predict = COST.get((model, dataset), (5.0, 1.0))
    return train * multiplier + predict


# --------------------------------------------------------------------------------
# Data set geometry, read out of dataloader.py so the context grid cannot drift
# --------------------------------------------------------------------------------

def dataset_metadata():
    """``DATASETS_METADATA`` from ``src/dataloader.py``, without importing it.

    Importing the module would pull in torch, gluonts and transformers; this script
    only launches subprocesses, and ``--list`` should stay instant.
    """
    src = open(os.path.join(REPO, "src", "dataloader.py"), encoding="utf-8").read()
    for node in ast.parse(src).body:
        if (isinstance(node, ast.Assign) and
                any(getattr(t, 'id', None) == 'DATASETS_METADATA' for t in node.targets)):
            return ast.literal_eval(node.value)
    raise RuntimeError("DATASETS_METADATA not found in src/dataloader.py")


META = dataset_metadata()


def train_length(dataset):
    """Length of the training split: ``create_datasets`` holds out 2h for valid+test."""
    m = META[dataset]
    return m['len'] - 2 * m['h']


def context_levels(dataset):
    """Short / paper / long context, in time steps, with the long arm capped.

    The cap is the training-split length. Beyond it the instance splitter pads with
    zeros, so a "longer" context would add no information and the comparison would be
    measuring padding. On Auto the paper's context (h*w = 12) already equals the whole
    training split, so only the short arm exists and the long one is reported as dropped.
    """
    m = META[dataset]
    default = m['h'] * m['w']
    long = min(2 * default, train_length(dataset))
    levels = {'short': m['h'], 'paper': default, 'long': long}
    return {k: v for k, v in levels.items() if v <= train_length(dataset)}


# --------------------------------------------------------------------------------
# The grid: parameter overrides per (factor, level, model)
# --------------------------------------------------------------------------------

# Every hidden dimension of each architecture, with the paper's value. `width` scales
# all of them by the same factor so that "capacity" moves as one knob rather than as a
# dozen partly-redundant ones.
WIDTHS = {
    'tide': {'encoder_hidden_dim': 32, 'decoder_hidden_dim': 32, 'temporal_hidden_dim': 32,
             'distr_hidden_dim': 32, 'decoder_output_dim': 16, 'feat_proj_hidden_dim': 4},
    'patchTST': {'d_model': 32, 'dim_feedforward': 32},
    'dlinear': {'hidden_dimension': 32},
    'deepAR': {'hidden_size': 40},
    # the FNN's width is the value repeated along its 5 layers; handled in `width_params`
    'feedforward': {'_hidden': 32},
}

DEPTHS = {
    'tide': {'num_layers_encoder': 2, 'num_layers_decoder': 2},
    'patchTST': {'num_encoder_layers': 2},
    'deepAR': {'num_layers': 2},
    'feedforward': {'_n_layers': 5},
    # DLinear has no layer count: it is a linear map on a decomposed series.
    'dlinear': {},
}

DROPOUTS = {'tide': 'dropout_rate', 'deepAR': 'dropout_rate', 'patchTST': 'dropout'}

WIDTH_SCALES = {'narrow': 0.5, 'paper': 1.0, 'wide': 2.0}
DEPTH_SCALES = {'shallow': 0.5, 'paper': 1.0, 'deep': 2.0}
LR_LEVELS = {'low': 2e-4, 'paper': 6e-4, 'high': 2e-3}
BATCH_LEVELS = {'small': 64, 'paper': 128, 'large': 256}
DROPOUT_LEVELS = {'none': 0.0, 'paper': 0.1, 'heavy': 0.3}
PATIENCE_LEVELS = {'impatient': 10, 'paper': 20, 'patient': 40}


def width_params(model, scale):
    if model == 'feedforward':
        n = DEPTHS['feedforward']['_n_layers']              # the paper's 5 layers
        return {'hidden_dimensions': [max(4, int(round(32 * scale)))] * n}
    return {k: max(1, int(round(v * scale))) for k, v in WIDTHS[model].items()}


def depth_params(model, scale):
    if model == 'feedforward':
        n = max(1, int(round(5 * scale)))
        return {'hidden_dimensions': [32] * n}
    return {k: max(1, int(round(v * scale))) for k, v in DEPTHS[model].items()}


def cells(model, dataset, factors):
    """Every (factor, level) cell for one architecture on one data set.

    Each cell carries the model_params overrides, the CLI overrides, and a cost
    multiplier relative to the measured default run. The ``paper`` level of each factor
    is the same configuration for all factors, so it is emitted once, as ``base``.
    """
    out = []
    if 'base' in factors:
        out.append(('base', 'paper', {}, {}, 1.0))

    if 'context' in factors:
        default = META[dataset]['h'] * META[dataset]['w']
        for level, value in context_levels(dataset).items():
            if value == default:
                continue
            out.append(('context', level, {'context_length': value}, {}, value / default))

    if 'width' in factors:
        for level, scale in WIDTH_SCALES.items():
            if scale == 1.0:
                continue
            out.append(('width', level, width_params(model, scale), {}, scale))

    if 'depth' in factors and DEPTHS[model]:
        for level, scale in DEPTH_SCALES.items():
            if scale == 1.0:
                continue
            out.append(('depth', level, depth_params(model, scale), {}, scale))

    if 'lr' in factors:
        for level, value in LR_LEVELS.items():
            if level == 'paper':
                continue
            # a low LR converges more slowly, so early stopping fires later
            out.append(('lr', level, {}, {'--lr': repr(value)}, 1.5 if level == 'low' else 1.0))

    if 'batch' in factors:
        for level, value in BATCH_LEVELS.items():
            if level == 'paper':
                continue
            # an epoch is a fixed 100 mini-batches (dataloader.create_dataloaders), so
            # the batch size scales the data seen per epoch and the cost of one
            out.append(('batch', level, {}, {'--batch_size': str(value)}, value / 128))

    if 'dropout' in factors and model in DROPOUTS:
        for level, value in DROPOUT_LEVELS.items():
            if level == 'paper':
                continue
            out.append(('dropout', level, {DROPOUTS[model]: value}, {}, 1.0))

    if 'patience' in factors:
        for level, value in PATIENCE_LEVELS.items():
            if level == 'paper':
                continue
            out.append(('patience', level, {}, {'--patience': str(value)}, value / 20))

    return out


def tag_of(factor, level):
    return f"sens-{factor}-{level}"


# --------------------------------------------------------------------------------
# Queue
# --------------------------------------------------------------------------------

def already_done(out_root, model, dataset, head, scaling, factor, level, seed):
    """True if this cell finished. Identified by the tag in the folder name + the seed.

    ``metrics.json`` is the last file global.py writes, so its presence means the run
    completed; a folder without it is a crashed or in-flight run and is re-run.
    """
    tag = tag_of(factor, level)
    prefix = f"{model}__{dataset}__{head}__{scaling or 'none'}__{tag}__"
    if not os.path.isdir(out_root):
        return False
    for folder in os.listdir(out_root):
        if not folder.startswith(prefix):
            continue
        run = os.path.join(out_root, folder)
        if not os.path.exists(os.path.join(run, "metrics.json")):
            continue
        try:
            with open(os.path.join(run, "experiment.json")) as f:
                if json.load(f).get('seed') == seed:
                    return True
        except (OSError, ValueError):
            continue
    return False


def build_queue(args):
    queue = []
    for dataset in args.datasets:
        for model in args.models:
            for factor, level, params, cli, mult in cells(model, dataset, args.factors):
                for seed in args.seeds:
                    queue.append({
                        'model': model, 'dataset': dataset, 'head': args.head,
                        'scaling': args.scaling, 'factor': factor, 'level': level,
                        'seed': seed, 'params': params, 'cli': cli,
                        'cost': cost_minutes(model, dataset, mult),
                    })
    # most expensive first, so the shards finish at roughly the same time
    queue.sort(key=lambda r: -r['cost'])
    return queue


def describe(queue, args):
    total = sum(r['cost'] for r in queue)
    print(f"{len(queue)} run(s), ~{total/60:.1f} h serially "
          f"(~{total/60/max(args.n_shards,1):.1f} h per shard at {args.n_shards} shards)\n")
    def tally(keyfn, header):
        by = {}
        for r in queue:
            key = keyfn(r)
            by.setdefault(key, [0, 0.0])
            by[key][0] += 1
            by[key][1] += r['cost']
        width = max([len(str(k)) for k in by] + [len(header)])
        print(f"{header:<{width}} {'runs':>5} {'hours':>7} {'longest run':>12}")
        for key in sorted(by, key=lambda k: -by[k][1]):
            n, cost = by[key]
            longest = max(r['cost'] for r in queue if keyfn(r) == key)
            print(f"{str(key):<{width}} {n:>5} {cost/60:>7.1f} {longest/60:>11.1f}h")
        print()

    tally(lambda r: r['dataset'], 'data set')
    tally(lambda r: f"{r['factor']}/{r['level']}", 'factor/level')
    print("\ncontext grid (time steps, capped at the training-split length):")
    for dataset in args.datasets:
        m = META[dataset]
        levels = context_levels(dataset)
        default = m['h'] * m['w']
        note = ('' if levels.get('long', 0) > default else
                '   [no long arm: the paper context already spans the training split]')
        shown = {k: v for k, v in levels.items() if k == 'paper' or v != default}
        print(f"  {dataset:<9} h={m['h']:<3} train_len={train_length(dataset):<5} "
              f"{shown}{note}")


# --------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------

def launch(run, args, params_dir):
    cmd = [sys.executable, os.path.join("src", "global.py"),
           '--dataset_name', run['dataset'],
           '--model', run['model'],
           '--distribution_head', run['head'],
           '--seed', str(run['seed']),
           '--out_root', args.out_root,
           '--tag', tag_of(run['factor'], run['level']),
           '--log']
    if run['scaling']:
        cmd += ['--scaling', run['scaling']]
    if args.silent:
        cmd += ['-s']
    # global.py declares --cpu with type=bool, so *any* value is truthy -- pass it only
    # when it is actually wanted, never as '--cpu False'.
    if args.cpu:
        cmd += ['--cpu', 'True']

    if run['params']:
        path = os.path.join(params_dir,
                            f"{run['model']}_{run['factor']}_{run['level']}_{run['seed']}.json")
        with open(path, "w") as f:
            json.dump(run['params'], f)
        cmd += ['--model_params', path]

    for flag, value in run['cli'].items():
        cmd += [flag, value]
    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="OFAT hyperparameter sensitivity around the paper's defaults",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--datasets', nargs='+', default=SMALL_DATASETS,
                        choices=DATASETS,
                        help='M5 is not in the default: it runs as its own array at one '
                             'seed per cell, see cluster/jobs/sensitivity_m5.slurm')
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--factors', nargs='+', default=CORE_FACTORS, choices=FACTORS,
                        help="default is the core set; pass 'all' via --preset full")
    parser.add_argument('--preset', choices=['core', 'full'], default=None,
                        help="'core' = base/context/width/lr; 'full' = every factor")
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2],
                        help='seeds per cell; the paper reports 10, 3 is enough to put an '
                             'error bar on a cell and keeps the grid affordable')
    parser.add_argument('--head', default='negbin',
                        choices=['negbin', 'hsnb', 'tweedie'],
                        help='one distribution head is held fixed: the grid asks about '
                             'hyperparameters, and the head is compared in the paper')
    parser.add_argument('--scaling', default='mean-demand',
                        help="the paper's scaling; pass '' for none")
    parser.add_argument('--out_root', default=DEFAULT_OUT_ROOT)
    parser.add_argument('--shard', type=int, default=0, help='index of this shard, 0-based')
    parser.add_argument('--n_shards', type=int, default=1)
    parser.add_argument('--cpu', action='store_true',
                        help='force CPU; needed on Apple silicon for some heads')
    parser.add_argument('--silent', action='store_true')
    parser.add_argument('--list', action='store_true', help='print the queue and exit')
    parser.add_argument('--dry-run', dest='dry_run', action='store_true',
                        help='print the commands this shard would run, and exit')
    parser.add_argument('--overwrite', action='store_true',
                        help='re-run cells that already finished')
    args = parser.parse_args()

    if args.preset == 'full':
        args.factors = FACTORS
    elif args.preset == 'core':
        args.factors = CORE_FACTORS
    if not args.scaling:
        args.scaling = None

    queue = build_queue(args)

    # Mark what is already on disk before anything else, so --list doubles as a progress
    # check on a running array.
    for run in queue:
        run['done'] = (not args.overwrite) and already_done(
            args.out_root, run['model'], run['dataset'], run['head'], run['scaling'],
            run['factor'], run['level'], run['seed'])
    finished = sum(r['done'] for r in queue)

    if args.list:
        describe(queue, args)
        print(f"{finished} of {len(queue)} cell(s) already finished in {args.out_root}"
              f" -- {len(queue) - finished} pending")
        return

    print(f"{finished} of {len(queue)} cell(s) already finished")
    # Cut the shard from the whole grid, and only then drop the finished cells. Cutting it
    # from the pending cells instead would hand a task that starts after others have
    # finished runs a shorter list, whose indices point at other cells than intended:
    # some cells would run twice and others never.
    queue = [r for r in queue[args.shard::args.n_shards] if not r['done']]
    print(f"shard {args.shard + 1}/{args.n_shards}: {len(queue)} run(s), "
          f"~{sum(r['cost'] for r in queue)/60:.1f} h estimated", flush=True)

    os.makedirs(args.out_root, exist_ok=True)
    params_dir = tempfile.mkdtemp(prefix="sens_params_")
    failures = []
    for i, run in enumerate(queue, 1):
        cmd = launch(run, args, params_dir)
        label = (f"{run['model']}/{run['dataset']}/{run['factor']}={run['level']}"
                 f"/seed={run['seed']}")
        if args.dry_run:
            print(f"[{i}/{len(queue)}] {label}\n    {' '.join(cmd)}")
            continue
        print(f"[{i}/{len(queue)}] {label} (~{run['cost']:.0f} min)", flush=True)
        t0 = time.time()
        result = subprocess.run(cmd, cwd=REPO)
        if result.returncode != 0:                        # keep the shard going
            failures.append(label)
            print(f"    FAILED (exit {result.returncode})", flush=True)
        else:
            print(f"    done in {(time.time()-t0)/60:.1f} min", flush=True)

    if failures:
        print(f"\n{len(failures)} run(s) failed:")
        for label in failures:
            print(f"  {label}")


if __name__ == "__main__":
    main()
