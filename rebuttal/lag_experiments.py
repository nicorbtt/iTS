"""The TiDE context-length study (`lag_experiments/`).

One TiDE run per (data set, context length, distribution head, seed), written by
`src/global.py` into a tree of its own. The grid is `CONTEXTS` x `HEADS` x `SEEDS` below:
90 context lengths (12 on Auto, 20 on carparts, 22 on RAF, 15 on UCI, 21 on M5), the
three heads and seeds 0-9, i.e. 2700 runs. The script runs the cells of that grid that
are not finished, so the same command starts the study and resumes it.

A cell counts as done only if its folder holds a `metrics.json`, which `global.py` writes
last. Folders killed mid-training therefore do not count, and are listed by `--list` so
they can be cleaned up separately -- this script never deletes anything.

HSNB on M5 at the longer contexts diverges to NaN on most attempts. `--retries` retries
a cell inside the same task; the cells still missing after the array can be frozen with
`--write_queue` and attempted in turn until a deadline with `--cycle`.

    python rebuttal/lag_experiments.py --list
    python rebuttal/lag_experiments.py --dry-run
    python rebuttal/lag_experiments.py --shard 0 --n_shards 64      # one cluster task

On the cluster: `cluster/jobs/lag_experiments_small.slurm` and
`cluster/jobs/lag_experiments_m5.slurm`; `rebuttal/lag_curves.py` draws the figures.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.path.join(REPO, "lag_experiments")
SEEDS = list(range(10))
HEADS = ['negbin', 'hsnb', 'tweedie']

# Context lengths per data set. Every grid runs well past the training-split length
# (`len - 2h`), beyond which the instance splitter pads with zeros; lag_curves.py marks
# that point on the figure.
CONTEXTS = {
    'Auto': [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72],
    'carparts': [6, 12, 18, 24, 30, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 162, 180,
                 198, 216, 234],
    'RAF': [12, 24, 36, 48, 60, 72, 96, 120, 144, 168, 192, 216, 240, 264, 288, 324, 360,
            432, 504, 576, 648, 720],
    'UCI': [14, 28, 42, 56, 70, 84, 98, 140, 196, 294, 392, 490, 630, 840, 1064],
    'M5': [28, 56, 84, 112, 196, 392, 588, 784, 980, 1260, 1680, 2100, 2520, 3360, 4200,
           5040, 5880, 6720, 7560, 8400, 10220],
}

# Median wall-clock in minutes of the completed M5 runs, read off their log.txt. Used only
# to order the queue and size the array; the other data sets are minutes by comparison.
def cost_minutes(dataset, context):
    if dataset != "M5":
        return 10.0
    return 280.0 + 0.008 * float(context)          # 280 min at short, ~360 at 10220


def scan(root, model=None):
    """Every run folder, with the context length and seed it was run at.

    Returns (done, dead): completed runs keyed by cell, and folders without a
    `metrics.json` -- runs that were killed before they finished. With `model`, runs of
    other models in the same tree are ignored.
    """
    done, dead = {}, []
    if not os.path.isdir(root):
        return done, dead
    for folder in sorted(os.listdir(root)):
        run = os.path.join(root, folder)
        if not os.path.isdir(run):
            continue
        exp = os.path.join(run, "experiment.json")
        par = os.path.join(run, "model_params.json")
        if not os.path.exists(exp):
            dead.append(folder)
            continue
        try:
            with open(exp) as f:
                info = json.load(f)
            context = None
            if os.path.exists(par):
                with open(par) as f:
                    context = json.load(f).get("context_length")
        except (OSError, ValueError):
            dead.append(folder)
            continue
        if not os.path.exists(os.path.join(run, "metrics.json")):
            dead.append(folder)
            continue
        if model is not None and info.get('model') != model:
            continue
        key = (info.get('dataset'), context, info.get('distribution_head'),
               info.get('seed'))
        done[key] = folder
    return done, dead


def grid(datasets=None, heads=None):
    """Context lengths per data set, and the heads, restricted to --datasets / --heads."""
    contexts = {d: c for d, c in CONTEXTS.items() if datasets is None or d in datasets}
    return contexts, [h for h in HEADS if heads is None or h in heads]


def build_queue(root, datasets, heads, seeds, model, scaling):
    """Every cell of the grid, longest first, each marked done or not."""
    done, dead = scan(root, model)
    contexts, heads = grid(datasets, heads)
    queue = []
    for dataset in sorted(contexts):
        for context in contexts[dataset]:
            for head in heads:
                for seed in seeds:
                    queue.append({'dataset': dataset, 'context_length': context,
                                  'head': head, 'seed': seed, 'model': model,
                                  'scaling': scaling,
                                  'cost': cost_minutes(dataset, context),
                                  'done': (dataset, context, head, seed) in done})
    queue.sort(key=lambda r: -r['cost'])          # longest first: shards finish together
    return queue, done, dead, contexts, heads


def launch(run, args, params_dir):
    path = os.path.join(params_dir, f"ctx_{run['dataset']}_{run['context_length']}"
                                    f"_{run['head']}_{run['seed']}.json")
    with open(path, "w") as f:
        json.dump({'context_length': int(run['context_length'])}, f)
    cmd = [sys.executable, os.path.join("src", "global.py"), '-log',
           '--dataset_name', run['dataset'],
           '--model', run['model'],
           '--distribution_head', run['head'],
           '--seed', str(run['seed']),
           '--model_params', path,
           '--out_root', args.out_root]
    if run['scaling']:
        cmd += ['--scaling', run['scaling']]
    # global.py declares --cpu as type=bool, so any value is truthy: pass it only when
    # CPU is actually wanted, never as "--cpu False".
    if args.cpu:
        cmd += ['--cpu', 'True']
    return cmd


def cycle(args):
    """Attempt this task's cells round-robin until all succeed or the deadline passes."""
    if not (args.queue_file and args.n_tasks and args.index is not None and args.deadline):
        raise SystemExit("--cycle needs --queue_file, --index, --n_tasks and --deadline")
    with open(args.queue_file) as f:
        frozen = json.load(f)
    mine = frozen[args.index::args.n_tasks]
    key = lambda c: (c['dataset'], c['context_length'], c['head'], c['seed'])
    label = lambda c: f"{c['dataset']}/ctx={c['context_length']}/{c['head']}/seed={c['seed']}"
    stamp = lambda t: time.strftime('%Y-%m-%d %H:%M', time.localtime(t))
    attempts = {key(c): 0 for c in mine}
    outcome = {}
    print(f"task {args.index + 1}/{args.n_tasks}: {len(mine)} cell(s), attempting until "
          f"{stamp(args.deadline)}", flush=True)
    for c in mine:
        print(f"  {label(c)}", flush=True)
    os.makedirs(args.out_root, exist_ok=True)
    params_dir = tempfile.mkdtemp(prefix="lag_params_")

    sweep = 0
    while time.time() < args.deadline:
        done, _ = scan(args.out_root, args.model)   # re-read: a cell may have finished elsewhere
        pending = [c for c in mine if key(c) not in done and key(c) not in outcome]
        for c in mine:
            if key(c) in done and key(c) not in outcome:
                outcome[key(c)] = 'already done'
        if not pending:
            break
        sweep += 1
        print(f"[sweep {sweep}, {stamp(time.time())}] {len(pending)} cell(s) pending", flush=True)
        for c in pending:
            if time.time() >= args.deadline:
                break
            attempts[key(c)] += 1
            t0 = time.time()
            result = subprocess.run(launch(c, args, params_dir), cwd=REPO)
            minutes = (time.time() - t0) / 60
            if result.returncode == 0:
                outcome[key(c)] = f"done on attempt {attempts[key(c)]}"
                print(f"    {label(c)}: done in {minutes:.1f} min "
                      f"(attempt {attempts[key(c)]})", flush=True)
            else:
                # crashed folders are left in place -- see the note in main()
                print(f"    {label(c)}: attempt {attempts[key(c)]} FAILED "
                      f"(exit {result.returncode}) after {minutes:.1f} min", flush=True)

    print(f"\nsummary, task {args.index + 1}/{args.n_tasks}, {stamp(time.time())}:")
    for c in mine:
        o = outcome.get(key(c), f"still failing after {attempts[key(c)]} attempt(s)")
        print(f"  {label(c):<28} {o}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out_root', default=DEFAULT_ROOT,
                   help='the lag_experiments tree; finished cells in it are skipped')
    p.add_argument('--datasets', nargs='+', default=None)
    p.add_argument('--heads', nargs='+', default=None)
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--model', default='tide')
    p.add_argument('--scaling', default='mean-demand')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shards', type=int, default=1)
    p.add_argument('--write_queue', default=None, metavar='PATH',
                   help='write the missing cells, in queue order, to a JSON file and exit. '
                        'Ship it with the code snapshot and run with --queue_file/--index.')
    p.add_argument('--queue_file', default=None, metavar='PATH',
                   help='run from a queue frozen with --write_queue (e.g. the cells still '
                        'missing after the array) instead of the whole grid: one entry per '
                        'array task with --index, or shared among tasks with --cycle. '
                        'Freezing it keeps the entry an index points at fixed while other '
                        'tasks finish cells.')
    p.add_argument('--index', type=int, default=None,
                   help='with --queue_file: the entry this task runs (SLURM_ARRAY_TASK_ID)')
    p.add_argument('--retries', type=int, default=1, metavar='N',
                   help='attempts per cell. HSNB at long M5 contexts diverges to NaN on '
                        'roughly 4 attempts in 5, but a diverging run dies within ~25 min '
                        'while a good one takes hours, so retrying in the same task is far '
                        'cheaper than launching parallel copies -- and it never produces a '
                        'second successful run of the same cell to discard. Seeds are fixed; '
                        'attempts differ only through GPU non-determinism (deterministic '
                        'algorithms are enabled on CPU only).')
    p.add_argument('--cycle', action='store_true',
                   help='persistent mode, with --queue_file: task INDEX of N_TASKS takes cells '
                        'INDEX, INDEX+N_TASKS, ... and attempts them in turn, round and round, '
                        'until each has succeeded or --deadline passes. Few tasks thus share '
                        'many cells fairly instead of each occupying a GPU slot for days.')
    p.add_argument('--n_tasks', type=int, default=None,
                   help='with --cycle: number of tasks the queue is split across')
    p.add_argument('--deadline', type=float, default=None, metavar='EPOCH',
                   help='with --cycle: unix time after which no new attempt is started. An '
                        'attempt already running is allowed to finish, so give the job '
                        '--time = window + the longest successful run.')
    p.add_argument('--max_runs', type=int, default=None,
                   help='stop after this many runs. With --array=0-0 the task count is 1, '
                        'so the single task would otherwise take the WHOLE queue and be '
                        'killed on --time partway through its second run; --max_runs 1 '
                        'makes a smoke test do exactly one run and exit.')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--list', action='store_true', help='print the grid and what is missing')
    p.add_argument('--dry-run', dest='dry_run', action='store_true')
    args = p.parse_args()

    queue, done, dead, contexts, heads = build_queue(
        args.out_root, args.datasets, args.heads, args.seeds, args.model, args.scaling)
    missing = [r for r in queue if not r['done']]

    if args.list:
        print(f"tree: {args.out_root}")
        print(f"{len(done)} completed run(s), {len(dead)} folder(s) without metrics.json\n")
        print(f"grid (heads: {', '.join(heads)}, seeds {args.seeds[0]}-{args.seeds[-1]})")
        for dataset in sorted(contexts):
            c = contexts[dataset]
            expect = len(c) * len(heads) * len(args.seeds)
            have = sum(1 for r in queue if r['dataset'] == dataset and r['done'])
            print(f"  {dataset:<9} {len(c):>3} context lengths  {have:>5}/{expect} runs"
                  f"   {c[0]} .. {c[-1]}")
        print(f"\n{len(missing)} run(s) missing, "
              f"~{sum(r['cost'] for r in missing)/60:.0f} h serially")
        if missing:
            by = {}
            for r in missing:
                k = (r['dataset'], r['head'], r['context_length'])
                by[k] = by.get(k, 0) + 1
            print(f"\n{'dataset':<9}{'head':<9}{'context':>9}{'missing':>9}")
            for k in sorted(by):
                print(f"{k[0]:<9}{k[1]:<9}{k[2]:>9}{by[k]:>9}")
        if dead:
            print(f"\n{len(dead)} folder(s) killed before finishing (not deleted by this "
                  f"script); first few:")
            for f in dead[:5]:
                print(f"  {f}")
        return

    if args.write_queue:
        cells = [{k: r[k] for k in ('dataset', 'context_length', 'head', 'seed', 'model',
                                    'scaling', 'cost')} for r in missing]
        with open(args.write_queue, "w") as f:
            json.dump(cells, f, indent=1)
        print(f"wrote {len(cells)} cell(s) to {args.write_queue}")
        return

    if args.cycle:
        return cycle(args)

    if args.queue_file:
        with open(args.queue_file) as f:
            frozen = json.load(f)
        if args.index is None or not 0 <= args.index < len(frozen):
            raise SystemExit(f"--index must be in 0..{len(frozen) - 1}")
        cell = frozen[args.index]
        key = (cell['dataset'], cell['context_length'], cell['head'], cell['seed'])
        # still check the tree: a resubmission must skip a cell that has since finished
        queue = [] if key in done else [cell]
        args.shard, args.n_shards = args.index, len(frozen)
    else:
        # Cut the shard from the whole grid, and only then drop the finished cells:
        # cutting it from the missing cells would hand a task that starts after others
        # have finished runs a shorter list, whose indices point at other cells.
        queue = [r for r in queue[args.shard::args.n_shards] if not r['done']]
    if args.max_runs is not None:
        queue = queue[:args.max_runs]
    print(f"shard {args.shard + 1}/{args.n_shards}: {len(queue)} run(s), "
          f"~{sum(r['cost'] for r in queue)/60:.1f} h estimated", flush=True)

    os.makedirs(args.out_root, exist_ok=True)
    params_dir = tempfile.mkdtemp(prefix="lag_params_")
    failures = []
    for i, run in enumerate(queue, 1):
        cmd = launch(run, args, params_dir)
        label = (f"{run['dataset']}/ctx={run['context_length']}/{run['head']}"
                 f"/seed={run['seed']}")
        if args.dry_run:
            print(f"[{i}/{len(queue)}] {label}\n    {' '.join(cmd)}")
            continue
        print(f"[{i}/{len(queue)}] {label} (~{run['cost']:.0f} min)", flush=True)
        for attempt in range(1, args.retries + 1):
            t0 = time.time()
            result = subprocess.run(cmd, cwd=REPO)
            minutes = (time.time() - t0) / 60
            if result.returncode == 0:
                print(f"    done in {minutes:.1f} min (attempt {attempt}/{args.retries})",
                      flush=True)
                break
            # A failed attempt leaves a folder without metrics.json. It is NOT removed here:
            # other tasks write into the same tree concurrently, and their in-flight folders
            # look exactly like a crashed one. Clean up after the array, when nothing runs.
            print(f"    attempt {attempt}/{args.retries} FAILED (exit {result.returncode}) "
                  f"after {minutes:.1f} min", flush=True)
        else:
            failures.append(label)
            print(f"    FAILED on all {args.retries} attempts", flush=True)

    if failures:
        print(f"\n{len(failures)} run(s) failed:")
        for label in failures:
            print(f"  {label}")


if __name__ == "__main__":
    main()
