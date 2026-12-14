"""Symlink tree pooling the paper runs and the replicas, for the MCS of the global models
over 20 training runs (10 paper seeds + 10 replica seeds) instead of 10.

For each (data set, architecture, head, seed) and each source tree, the oldest finished
post-fix run is kept: one forecast from a context that ends before the test period, i.e.
made by the current global.py (`test_context: valid` in experiment.json) or re-forecast
after the fix (`metrics_leaky.json`). A run's training date is not enough, as a job
deployed before the fix keeps running the old code. Local runs are taken from the paper
tree as they are. Every global run linked
must have its per-series scores in `cache/per_series/` (the replicas' are built on the
cluster by cluster/jobs/per_series_cache_replicas.slurm and fetched there).

    python rebuttal/pooled_tree.py --out /tmp/pooled
    python rebuttal/quantile_curves.py --root /tmp/pooled --out figures/quantile_curves_20
    python rebuttal/local_global_curves.py --root /tmp/pooled --out figures/quantile_curves_20
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(REPO, "cache", "per_series")
ARCHS = ['feedforward', 'dlinear', 'tide', 'deepAR', 'patchTST']
DATASETS = ['M5', 'UCI', 'Auto', 'carparts', 'RAF']
HEADS = ['negbin', 'hsnb', 'tweedie']
LOCAL = ['ISQ', 'iETS', 'gasNB', 'tweedieGP', 'MW', 'MW-s7']


def runs(root):
    for folder in sorted(os.listdir(root)):
        p = os.path.join(root, folder)
        try:
            info = json.load(open(os.path.join(p, "experiment.json")))
        except (OSError, ValueError):
            continue
        if os.path.exists(os.path.join(p, "metrics.json")):
            yield folder, p, info


def post_fix(path, info):
    return (os.path.exists(os.path.join(path, "metrics_leaky.json")) or bool(info.get('reforecast'))
            or info.get('test_context') == 'valid')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--roots', nargs='+', default=[os.path.join(REPO, "trained_models"),
                                                   os.path.join(REPO, "trained_models_replicas")])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    shutil.rmtree(args.out, ignore_errors=True)
    os.makedirs(args.out)
    chosen, missing_cache = {}, []
    for i, root in enumerate(args.roots):
        for folder, path, info in runs(root):
            m = info.get('model')
            if i == 0 and m in LOCAL and info.get('dataset') in DATASETS:
                os.symlink(path, os.path.join(args.out, folder))
                continue
            if (m not in ARCHS or info.get('dataset') not in DATASETS
                    or info.get('distribution_head') not in HEADS or not post_fix(path, info)):
                continue
            key = (i, info['dataset'], m, info['distribution_head'], info.get('seed'))
            if key not in chosen:                     # folders are sorted: oldest first
                chosen[key] = (folder, path)
    for (i, d, m, h, s), (folder, path) in sorted(chosen.items(), key=str):
        if not os.path.exists(os.path.join(CACHE, folder + ".npz")):
            missing_cache.append(folder)
        os.symlink(path, os.path.join(args.out, folder))

    count = Counter((d, m, h) for (_, d, m, h, _) in chosen)
    short = {k: v for k, v in count.items() if v != 10 * len(args.roots)}
    print(f"{len(chosen)} global runs linked into {args.out}; "
          f"{len(count)} cells, {len(short)} without {10 * len(args.roots)} runs")
    for k, v in sorted(short.items()):
        print(f"  {k}: {v}")
    if missing_cache:
        print(f"{len(missing_cache)} run(s) have no per-series cache in {CACHE}, e.g. {missing_cache[:3]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
