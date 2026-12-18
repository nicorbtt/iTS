"""Global models trained on size-varying subsets of M5, against the local models.

How does the gap between global and local models change with the number of series the
global model is trained on? DeepAR-NegBin and TiDE-Tweedie are trained on random subsets of
the 30,490 M5 series (Level 12), and each trained model is scored twice:

* on its OWN subset -- the series it was trained on: "if my data set had N series";
* on the ENTIRE M5 -- including the series it never saw (cross-learning / transfer).

Design:

* sizes 100, 1000, 3000, 10000; the full 30,490 is the replica runs (no new run)
* 10 draws per size; subsets of the same draw are nested (`dataloader.subset_rows`: the first
  N entries of one fixed permutation), and the run's seed is its draw
* the paper's protocol, unchanged: same hyper-parameters, early stopping, mean-demand
  scaling; TiDE draws 50000 paths, DeepAR 2000 (models.predict_autoregressive, 500 at a time)
* the series id embedding is kept (the paper's model). On the entire M5, the series of the
  subset keep their trained id, and every other series gets ONE extra id whose embedding
  is the mean of the trained ones -- so a single fixed id that depends on no particular
  series. The own-subset scores are the subset rows of that same forecast.
* the local models (TweedieGP, iETS) are per-series, so their score on a subset is their
  existing Level-12 score restricted to its rows: no new runs (see the analysis).

Per cell: `global.py --subset_size N --subset_draw r` trains (and writes its usual
metrics.json, on the subset); then this script forecasts the entire M5 and writes, in the
run folder,

    forecasts_full.npz       mean and quantiles for all 30,490 series (float32)
    metrics_full.json        the global.py metrics (incl. wRMSSE / wSPL) on the entire M5
    metrics_subset.json      the same on the subset only (M5 weights renormalised on it)
    metrics_unseen.json      the same on the series NOT in the subset

and records `subset_eval` in experiment.json. Resumable: a cell is done once its run has
metrics_full.json; a cell trained but not evaluated is evaluated without retraining.

The queue is frozen before deploying, and task i of N runs entries i, i+N, ... of it
(cluster/jobs/subsets_m5.slurm):

    python rebuttal/subsets.py --list
    python rebuttal/subsets.py --write_queue rebuttal/subsets_queue.json
    python rebuttal/subsets.py --queue_file rebuttal/subsets_queue.json --index 0 --n_tasks 4
    python rebuttal/subsets.py --eval <run folder>          # one evaluation, e.g. to test
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

DEFAULT_ROOT = os.path.join(REPO, "trained_models_subsets")
DATASET = 'M5'
MODELS = [('deepAR', 'negbin'), ('tide', 'tweedie')]
SIZES = [100, 1000, 3000, 10000]
DRAWS = list(range(10))
SAMPLES = {'deepAR': 2000, 'tide': 50000}
CHUNK = {'deepAR': 500, 'tide': 10000}
# minutes per cell (train + full-M5 forecast), from the M5 replicas: only used for the queue
COST = {'deepAR': 45, 'tide': 50}


def key_of(c):
    return (c['model'], c['head'], c['size'], c['draw'])


def scan(root):
    """{cell: [(folder, trained, evaluated), ...]} for every subset run under root."""
    out = {}
    if not os.path.isdir(root):
        return out
    for folder in sorted(os.listdir(root)):
        try:
            with open(os.path.join(root, folder, "experiment.json")) as f:
                info = json.load(f)
        except (OSError, ValueError):
            continue
        if not info.get('subset_size') or info.get('dataset') != DATASET:
            continue
        cell = (info['model'], info['distribution_head'], info['subset_size'], info['subset_draw'])
        trained = os.path.exists(os.path.join(root, folder, "metrics.json"))
        evaluated = os.path.exists(os.path.join(root, folder, "metrics_full.json"))
        out.setdefault(cell, []).append((folder, trained, evaluated))
    return out


def status(runs):
    """'done', ('eval', folder) or 'train'."""
    if any(r[2] for r in runs):
        return 'done'
    trained = [r[0] for r in runs if r[1]]
    return ('eval', trained[-1]) if trained else 'train'


def grid():
    for m, h in MODELS:
        for n in SIZES:
            for r in DRAWS:
                yield {'model': m, 'head': h, 'size': n, 'draw': r, 'cost': COST[m]}


def train_cmd(c, out_root):
    cmd = [sys.executable, os.path.join("src", "global.py"), '-log',
           '--dataset_name', DATASET, '--model', c['model'], '--distribution_head', c['head'],
           '--scaling', 'mean-demand', '--seed', str(c['draw']),
           '--subset_size', str(c['size']), '--subset_draw', str(c['draw']),
           '--out_root', out_root]
    # GPU picked up automatically; never --cpu (type=bool: even "--cpu False" is True)
    if c['model'] == 'tide':
        cmd += ['--one_shot_samples', str(SAMPLES['tide'])]
    return cmd


# ---------------------------------------------------------------- evaluation on all of M5

class FullM5:
    """The entire M5 as global.py scores it: the data, the test actuals, the in-sample
    history and the series masks of metrics.json."""

    def __init__(self):
        from dataloader import load_raw, create_datasets
        from measures import compute_intermittent_indicators, dataset_qlevels
        self.data_path = os.path.join(REPO, "data")
        self.data_raw, self.data_info = load_raw(dataset_name=DATASET,
                                                 datasets_folder_path=self.data_path)
        h = self.data_info['h']
        adi, cv2 = compute_intermittent_indicators(self.data_raw, h)
        test = create_datasets(self.data_raw, self.data_info)['test']   # sets data_info['N']
        self.actuals = np.array([x["target"][-h:] for x in test])
        self.insample = np.array([x["target"][:-h] for x in test])
        self.qlevels = dataset_qlevels(DATASET)        # the paper's five + the nine M5 levels
        self.masks = {
            'all': np.ones(len(adi), dtype=bool),
            'intermittent': np.logical_and(adi >= 1.32, cv2 < .49),
            'intermittent_and_lumpy': adi >= 1.32,
            'non-smooth': adi > 1.,
        }


_CTX = None


def full_context():
    """The entire M5, built once per process."""
    global _CTX
    if _CTX is None:
        _CTX = FullM5()
    return _CTX


def score(ctx, mean_f, quant_f, rows=None):
    """The metrics dict global.py writes to metrics.json, on the series `rows` (all if None).

    The measures are defined on QLEVELS and index the last axis positionally, so they get
    the first len(QLEVELS) levels; wRMSSE / wSPL get all of them, with the M5 weights
    renormalised on `rows`.
    """
    from measures import (quantile_loss, quantile_loss_scaled_in_sample, quantile_loss_scaled_mae,
                          rmsse, m5_competition_metrics, QLEVELS)
    a, ins, masks = ctx.actuals, ctx.insample, ctx.masks
    if rows is not None:
        mean_f, quant_f, a, ins = mean_f[rows], quant_f[rows], a[rows], ins[rows]
        masks = {k: m[rows] for k, m in masks.items()}
    q = quant_f[:, :, :len(QLEVELS)]
    metrics = {
        'quantile_loss': {k: quantile_loss(a[m], q[m]) for k, m in masks.items()},
        'quantile_loss_scaled_in_sample': {
            k: quantile_loss_scaled_in_sample(a[m], q[m], ins[m]) for k, m in masks.items()},
        'quantile_loss_scaled_mae': {
            k: quantile_loss_scaled_mae(a[m], q[m], ins[m]) for k, m in masks.items()},
        'rmsse': {k: rmsse(a[m], mean_f[m], ins[m]) for k, m in masks.items()},
    }
    metrics.update(m5_competition_metrics(
        mean_f, quant_f, subsets=masks, qlevels=ctx.qlevels,
        data_folder=os.path.join(ctx.data_path, DATASET), h=ctx.data_info['h'],
        data=ctx.data_raw.values, rows=rows))
    return metrics


def evaluate(folder, cpu=False, batch_size=128, samples=None):
    """Forecast the entire M5 with the subset model of `folder`, and score it."""
    import torch
    from accelerate import Accelerator
    from dataloader import create_datasets, create_dataloaders
    from models import ModelConfigBuilder, predict, predict_autoregressive

    with open(os.path.join(folder, "experiment.json")) as f:
        info = json.load(f)
    with open(os.path.join(folder, "model_params.json")) as f:
        model_params = json.load(f)
    rows = np.load(os.path.join(folder, "subset_rows.npy"))
    model_name = info['model']
    one_shot = model_name != 'deepAR'
    samples = samples or SAMPLES[model_name]           # override only to test
    chunk = min(CHUNK[model_name], samples)
    torch.manual_seed(info['seed'])
    np.random.seed(info['seed'])
    t0 = time.time()

    ctx = full_context()
    n_all, n_sub = len(ctx.data_raw), len(rows)
    # ids: the subset's series keep their trained id (their position in the subset), every
    # other series gets the extra id n_sub
    ids = np.full(n_all, n_sub, dtype=int)
    ids[rows] = np.arange(n_sub)
    data_info = dict(ctx.data_info)
    datasets = create_datasets(ctx.data_raw, data_info, ids=ids)
    assert len(datasets['valid']) == n_all, "a series was dropped: the ids would not line up"
    data_info['N'] = n_sub + 1                          # cardinality: trained ids + 1

    model_params = dict(model_params)
    if not one_shot:
        model_params['num_parallel_samples'] = chunk
    builder = ModelConfigBuilder(model=model_name, distribution_head=info['distribution_head'],
                                 scaling=info['scaling'])
    builder.build(data_info, **model_params)
    config = builder.params
    model = builder.get_model()
    state = torch.load(os.path.join(folder, "model_state.model"), map_location='cpu')
    key = 'embedder._embedders.0.weight'
    assert state[key].shape[0] == n_sub, f"{key} is {tuple(state[key].shape)}, expected {n_sub} ids"
    state[key] = torch.cat([state[key], state[key].mean(dim=0, keepdim=True)])
    model.load_state_dict(state)
    model.eval()
    device = Accelerator(cpu=cpu).device
    model.to(device)

    _, _, test_dataloader = create_dataloaders(config, datasets, data_info, batch_size=batch_size)
    means, quants = [], []
    with torch.no_grad():
        for batch in test_dataloader:
            if one_shot:
                # as global.py draws them (models.predict), `chunk` paths at a time
                s = np.concatenate([predict(model, batch, device, config,
                                            n_samples=min(chunk, samples - k))
                                    for k in range(0, samples, chunk)], axis=1)
            else:
                # `chunk` paths per decoding pass (config['num_parallel_samples'])
                s = predict_autoregressive(model, batch, device, config, samples)
            means.append(s.mean(axis=1))
            quants.append(np.quantile(s, ctx.qlevels, axis=1).transpose(1, 2, 0))
    mean_f, quant_f = np.vstack(means), np.vstack(quants)
    assert mean_f.shape == ctx.actuals.shape

    unseen = np.setdiff1d(np.arange(n_all), rows)
    scores = {name: score(ctx, mean_f, quant_f, rows=r)
              for name, r in (('subset', rows), ('unseen', unseen), ('full', None))}
    np.savez_compressed(os.path.join(folder, "forecasts_full.npz"),
                        mean=mean_f.astype(np.float32), quantiles=quant_f.astype(np.float32),
                        qlevels=np.asarray(ctx.qlevels), rows=rows)
    info['subset_eval'] = {'samples': samples, 'unseen_id': 'mean of the trained embeddings',
                           'date': time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(folder, "experiment.json"), 'w') as f:
        json.dump(info, f, indent=4)
    # metrics_full.json marks the cell done, so it is written last
    for name, metrics in scores.items():
        with open(os.path.join(folder, f"metrics_{name}.json"), 'w') as f:
            json.dump(metrics, f, indent=4)
    print(f"{os.path.basename(folder)}: entire M5 at {samples} paths in "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- driver

def run_cell(c, args):
    label = f"{c['model']}-{c['head']}/N={c['size']}/draw={c['draw']}"
    state = status(scan(args.out_root).get(key_of(c), []))
    if state == 'done':
        print(f"{label}: already done", flush=True)
        return True
    if state == 'train':
        for attempt in range(1, args.retries + 1):
            cmd = train_cmd(c, args.out_root)
            if args.dry_run:
                print(f"{label}: would run\n    {' '.join(cmd)}\n    then evaluate on all of M5")
                return True
            t0 = time.time()
            rc = subprocess.run(cmd, cwd=REPO).returncode
            print(f"{label}: training {'done' if rc == 0 else f'FAILED (exit {rc})'} in "
                  f"{(time.time() - t0) / 60:.1f} min (attempt {attempt})", flush=True)
            if rc == 0:
                break
        else:
            return False
        state = status(scan(args.out_root).get(key_of(c), []))
    if isinstance(state, tuple):
        folder = os.path.join(args.out_root, state[1])
        if args.dry_run:
            print(f"{label}: would evaluate {state[1]} on all of M5")
            return True
        try:
            evaluate(folder)
        except Exception as e:                        # keep the task going
            print(f"{label}: evaluation FAILED: {type(e).__name__}: {e}", flush=True)
            return False
    return status(scan(args.out_root).get(key_of(c), [])) == 'done'


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out_root', default=DEFAULT_ROOT)
    p.add_argument('--retries', type=int, default=2)
    p.add_argument('--list', action='store_true')
    p.add_argument('--write_queue', metavar='PATH')
    p.add_argument('--queue_file', metavar='PATH')
    p.add_argument('--index', type=int, default=None)
    p.add_argument('--n_tasks', type=int, default=None,
                   help='with --queue_file: task INDEX runs entries INDEX, INDEX+N_TASKS, ...')
    p.add_argument('--eval', metavar='FOLDER', help='evaluate one trained run on all of M5')
    p.add_argument('--cpu', action='store_true', help='with --eval: run on CPU')
    p.add_argument('--samples', type=int, default=None, help='with --eval: override the sample budget (tests only)')
    p.add_argument('--dry-run', dest='dry_run', action='store_true')
    args = p.parse_args()

    if args.eval:
        evaluate(args.eval, cpu=args.cpu, samples=args.samples)
        return

    if args.queue_file:
        with open(args.queue_file) as f:
            frozen = json.load(f)
        os.makedirs(args.out_root, exist_ok=True)
        mine = frozen[args.index::args.n_tasks] if args.n_tasks else [frozen[args.index]]
        print(f"task {args.index + 1}/{args.n_tasks or 1}: {len(mine)} cell(s), "
              f"~{sum(c['cost'] for c in mine) / 60:.0f} h estimated", flush=True)
        failed = [c for c in mine if not run_cell(c, args)]
        print(f"\nfinished: {len(mine) - len(failed)} done, {len(failed)} failed")
        for c in failed:
            print(f"  FAILED {c['model']}/N={c['size']}/draw={c['draw']}")
        return

    runs = scan(args.out_root)
    cells = list(grid())
    pending = [c for c in cells if status(runs.get(key_of(c), [])) != 'done']
    # largest subsets first: they take longest to train
    pending.sort(key=lambda c: (-c['size'], c['model'], c['draw']))
    if args.write_queue:
        with open(args.write_queue, "w") as f:
            json.dump(pending, f, indent=1)
        print(f"wrote {len(pending)} cell(s) to {args.write_queue}")
        return
    print(f"tree: {args.out_root}\n{len(cells)} cells, {len(cells) - len(pending)} done, "
          f"{len(pending)} pending, ~{sum(c['cost'] for c in pending) / 60:.0f} h serially")


if __name__ == "__main__":
    main()
