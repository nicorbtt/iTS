"""Fig. 2: training and prediction times of the global models, per data set.

A port of cells 19-21 of `src/results.ipynb`, with the manuscript's plot style. The timings
come from the dedicated runs in `trained_models/computational_times/` (all on the same
laptop, sequentially): the time of one epoch (one configuration for LightGBM) times the mean
number of epochs (configurations) of the NegBin runs in `trained_models/`, and the wall-clock
time of the forecast. The test-context fix does not change any of these.

    python rebuttal/global_times.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ['feedforward', 'dlinear', 'tide', 'deepAR', 'autoformer', 'patchTST', 'lightgbm']
DATASETS = ['M5', 'UCI', 'Auto', 'carparts', 'RAF']
NAMES = {'feedforward': 'FNN', 'dlinear': 'DLinear', 'deepAR': 'DeepAR', 'autoformer': 'Autoformer',
         'tide': 'TiDE', 'patchTST': 'PatchTST', 'lightgbm': 'LightGBM'}
STAMP = r"^(\d{2}-[A-Za-z]{3}-\d{2} \d{2}:\d{2}:\d{2})"
LGBM_DISCOUNT = 2 * 2.          # as in the notebook


def epoch_table(root):
    rows = []
    for folder in os.listdir(root):
        try:
            info = json.load(open(os.path.join(root, folder, "experiment.json")))
        except (OSError, ValueError):
            continue
        if os.path.exists(os.path.join(root, folder, "metrics.json")) and info.get('distribution_head') == 'negbin':
            rows.append({'dataset': info['dataset'], 'model': info['model'], 'epoch': info.get('epoch')})
    e = pd.DataFrame(rows).groupby(['dataset', 'model'])['epoch'].agg(['mean', 'std'])
    e.columns = ['epoch_mean', 'epoch_std']
    return e


def stamps(lines, pattern):
    rx = re.compile(STAMP + pattern)
    return [datetime.strptime(m.group(1), "%d-%b-%y %H:%M:%S") for l in lines if (m := rx.match(l))]


def comp_times(times_root, epochs):
    rows = []
    for folder in os.listdir(times_root):
        try:
            info = json.load(open(os.path.join(times_root, folder, "experiment.json")))
            lines = open(os.path.join(times_root, folder, "log.txt")).readlines()
        except (OSError, ValueError):
            continue
        model, dataset = info['model'], info['dataset']
        if model not in MODELS or (dataset, model) not in epochs.index:
            continue
        step = r".*Iter (\d+)" if model == 'lightgbm' else r".*Epoch (\d+)"
        t = stamps(lines, step)
        durations = np.diff([x.timestamp() for x in t])
        f0, f1 = stamps(lines, r".*Generating forecasts"), stamps(lines, r".*End\. Find results")
        pred = (f1[0] - f0[0]).total_seconds() / 60 if f0 and f1 else np.nan
        e = epochs.loc[(dataset, model)]
        if model == 'lightgbm':
            mean = np.mean(durations) * e['epoch_mean'] / (60 * LGBM_DISCOUNT)
            std = np.std(durations) * e['epoch_mean'] / (60 * LGBM_DISCOUNT)
        else:
            mean = np.mean(durations) * e['epoch_mean'] / 60
            std = np.mean(durations) * e['epoch_std'] / 60
        rows.append({'dataset': dataset, 'model': model, 'train': mean, 'train_sd': std, 'pred': pred})
    return pd.DataFrame(rows)


def plot(ct, out):
    FS = plot_style.apply()
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(16, 5.5))
    for ax, dataset in zip(axes, DATASETS):
        sub = ct[ct['dataset'] == dataset].dropna(subset=['pred']).set_index('model')
        sub = sub.reindex([m for m in MODELS if m in sub.index])
        x = np.arange(len(sub))
        ax.bar(x, sub['train'], width=0.65, color='0.45', edgecolor='k', linewidth=1.2,
               yerr=sub['train_sd'].fillna(0), error_kw={'ecolor': 'k', 'capsize': 4},
               label='Training time', zorder=2)
        ax.bar(x, sub['pred'], width=0.65, bottom=sub['train'], color='0.82', edgecolor='k',
               linewidth=1.2, label='Prediction time', zorder=2)
        ax.set_title({'carparts': 'Carparts'}.get(dataset, dataset), fontsize=FS['title'])
        ax.set_xticks(x)
        ax.set_xticklabels([NAMES[m] for m in sub.index], rotation=60, ha='right',
                           rotation_mode='anchor')
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Time (min)', fontsize=FS['label'])
    fig.suptitle('Computational cost', fontsize=FS['suptitle'])
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 0.0),
               frameon=True, fontsize=FS['legend'])
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=os.path.join(REPO, "trained_models"))
    ap.add_argument('--out', default=os.path.join(REPO, "figures", "global_times.pdf"))
    args = ap.parse_args()
    ct = comp_times(os.path.join(args.root, "computational_times"), epoch_table(args.root))
    print(ct.round(1).sort_values(['dataset', 'model']).to_string(index=False))
    plot(ct, args.out)


if __name__ == "__main__":
    main()
