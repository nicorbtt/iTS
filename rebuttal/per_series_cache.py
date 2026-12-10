"""Build the per-series score cache (`cache/per_series/`) on the cluster, next to the runs.

`model_comparison.build_per_series_cache` reads every run's forecasts; for M5 that is
~40 MB a run, too much to pull over the VPN after every batch of runs. This builds the
same `.npz` files where the forecasts live, so only the cache (kilobytes a run) has to be
fetched. Each file is checked against the run's metrics.json, as `rebuttal.ipynb` does.

    python rebuttal/per_series_cache.py --root /opt/trained_models --out /opt/per_series \\
        --models feedforward dlinear tide deepAR patchTST
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import model_comparison as mc  # noqa: E402

DATASETS = ["M5", "UCI", "Auto", "carparts", "RAF"]
HEADS = ["negbin", "hsnb", "tweedie"]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    mc.cache_path = lambda: args.out                 # build_per_series_cache writes here
    os.chdir(os.path.join(REPO, "src"))              # data_path() is ../data from src/

    folders, datasets_of, expected = [], {}, {}
    for folder in sorted(os.listdir(args.root)):
        try:
            with open(os.path.join(args.root, folder, "experiment.json")) as f:
                info = json.load(f)
            with open(os.path.join(args.root, folder, "metrics.json")) as f:
                metrics = json.load(f)
        except (OSError, ValueError):
            continue
        if (info.get('model') not in args.models or info.get('dataset') not in args.datasets
                or info.get('distribution_head') not in HEADS):
            continue
        folders.append(folder)
        datasets_of[folder] = info['dataset']
        expected[folder] = {'RMSSE': metrics['rmsse']['non-smooth'],
                            **{f"sQL_{k}": v for k, v in
                               metrics['quantile_loss_scaled_in_sample']['non-smooth'].items()}}
    # one data set at a time, so each context is built once
    folders.sort(key=lambda f: (datasets_of[f], f))
    print(f"{len(folders)} run(s) under {args.root}", flush=True)
    mc.build_per_series_cache(folders, datasets_of, path=args.root)

    bad = 0
    for folder in folders:
        with np.load(os.path.join(args.out, folder + ".npz")) as data:
            for key, value in expected[folder].items():
                if key in data and not np.isclose(data[key].mean(), value):
                    bad += 1
                    print(f"  MISMATCH {folder} {key}: {data[key].mean()} vs {value}")
    print(f"check: {bad} mismatch(es) against metrics.json over {len(folders)} run(s)")


if __name__ == "__main__":
    main()
