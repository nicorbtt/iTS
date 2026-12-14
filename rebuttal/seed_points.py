"""Every training run as a point, NegBin head only: replaces the violin plots of the paper.

With ten seeds per architecture a kernel density is mostly bandwidth, so the violins of
the submitted version (former Fig. 3 and Appendix C, `src/results.ipynb`) drew shapes the
data cannot support. Here each seed is one hollow marker, jittered horizontally, in the
style of the paper's earlier scatter figures. Only the NegBin head is shown: the other
heads tell the same story about Autoformer and LightGBM, and the head comparison has its
own figure (`rebuttal/quantile_curves.py`).

* `figures/seed_points/negbin_sQL0.9.pdf` -- former Fig. 3: sQL 0.9, one panel per data set.
* `figures/seed_points/<dataset>_negbin.pdf` -- former Appendix C: RMSSE and the five sQL,
  one figure per data set.

    python rebuttal/seed_points.py
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style  # noqa: E402
FS = plot_style.sizes()


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.path.join(REPO, "trained_models")
DEFAULT_OUT = os.path.join(REPO, "figures", "seed_points")

DATASETS = ["M5", "UCI", "Auto", "carparts", "RAF"]
# The order of the paper's violin figures.
MODELS = ['feedforward', 'dlinear', 'tide', 'deepAR', 'autoformer', 'patchTST', 'lightgbm']
HEAD = 'negbin'
QUANTILES = [0.5, 0.8, 0.9, 0.95, 0.99]
SUBSET = "non-smooth"
SCORES = ['RMSSE'] + [f'sQL {q}' for q in QUANTILES]

COLOUR = 'C0'                  # NegBin, as in the paper's figures
SPACING, JITTER = 0.4, 0.08    # as in src/results.ipynb
NAMES = {'feedforward': 'FNN', 'dlinear': 'DLinear', 'deepAR': 'DeepAR', 'tide': 'TiDE',
         'autoformer': 'Autoformer', 'patchTST': 'PatchTST', 'lightgbm': 'LightGBM'}


def load(root):
    """One row per NegBin run: data set, model, RMSSE and the five sQL."""
    rows = []
    for folder in sorted(os.listdir(root)):
        exp = os.path.join(root, folder, "experiment.json")
        met = os.path.join(root, folder, "metrics.json")
        if not (os.path.exists(exp) and os.path.exists(met)):
            continue
        with open(exp) as f:
            info = json.load(f)
        if (info.get('model') not in MODELS or info.get('distribution_head') != HEAD
                or info.get('dataset') not in DATASETS):
            continue
        with open(met) as f:
            metrics = json.load(f)
        ql = metrics['quantile_loss_scaled_in_sample'][SUBSET]
        rows.append({'dataset': info['dataset'], 'model': info['model'],
                     'RMSSE': metrics['rmsse'][SUBSET],
                     **{f'sQL {q}': ql[f"q{q}"] for q in QUANTILES}})
    return pd.DataFrame(rows)


def draw_points(ax, runs, score, rng, jitter=JITTER):
    """The seeds of each architecture as jittered hollow circles."""
    for j, model in enumerate(MODELS):
        values = runs.loc[runs['model'] == model, score].dropna().values
        offsets = rng.permutation(np.linspace(-jitter, jitter, len(values)))
        ax.scatter(SPACING * j + offsets, values, s=75, facecolor='none',
                   edgecolors=COLOUR, linewidth=2)
    ax.set_xticks(SPACING * np.arange(len(MODELS)))
    ax.set_xticklabels([NAMES[m] for m in MODELS], rotation=45)
    ax.tick_params(axis="x", labelsize=FS['tick'])
    ax.tick_params(axis="y", labelsize=FS['tick'])


def plot_summary(runs, score, rng, jitter=JITTER):
    """Former Fig. 3: one score, one panel per data set, 2 on top and 3 below."""
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 6)
    axes = [fig.add_subplot(gs[0, 1:3]), fig.add_subplot(gs[0, 3:5]),
            fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[1, 4:6])]
    for ax, dataset in zip(axes, DATASETS):
        draw_points(ax, runs[runs['dataset'] == dataset], score, rng, jitter)
        ax.set_title(dataset, fontsize=FS['title'])
    fig.suptitle(f"{score}, NegBin head", fontsize=FS['suptitle'])
    fig.tight_layout()
    return fig


def plot_dataset(runs, dataset, rng, jitter=JITTER):
    """Former Appendix C: every score for one data set."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10.5))
    for ax, score in zip(axes.flat, SCORES):
        draw_points(ax, runs[runs['dataset'] == dataset], score, rng, jitter)
        ax.set_title(score, fontsize=FS['title'])
    fig.suptitle(f"{dataset}, NegBin head", fontsize=FS['suptitle'])
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--summary-score", default="sQL 0.9", choices=SCORES)
    p.add_argument("--jitter", type=float, default=JITTER,
                   help="half-width of the horizontal spread of the seeds; 0 stacks them")
    args = p.parse_args()

    plot_style.apply()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)     # fixed jitter, so reruns give identical figures

    runs = load(args.root)
    print(runs.groupby(['dataset', 'model']).size().unstack().reindex(index=DATASETS, columns=MODELS))

    figures = {f"negbin_{args.summary_score.replace(' ', '')}.pdf": plot_summary(runs, args.summary_score, rng, args.jitter)}
    for dataset in DATASETS:
        figures[f"{dataset}_negbin.pdf"] = plot_dataset(runs, dataset, rng, args.jitter)
    for name, fig in figures.items():
        path = os.path.join(args.out, name)
        fig.savefig(path, bbox_inches='tight')
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
