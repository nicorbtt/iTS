"""Loss inflation against the number of sample paths, the figure version of the sample-budget
table: one panel per quantile level, the mean (solid) and the maximum (dashed) over the nine
test distributions of rebuttal/sample_size.py, read from rebuttal/results/sample_size.json.

The inflation is the % increase of the expected pinball loss when the quantile is estimated
from S draws instead of being known. It is plotted on a log scale, floored at FLOOR (values of
zero or below, i.e. no measurable inflation, sit on the floor).

    python rebuttal/sample_size_figure.py --out figures/overleaf/images/sample_size.pdf
"""
import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import plot_style

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUANTILES = ['0.5', '0.8', '0.9', '0.95', '0.99']
BUDGET = 2000          # the sample paths used in the paper
FLOOR = 0.01           # % ; log axis


def curves(path):
    """S, and the mean and max inflation over the distributions, per quantile level."""
    with open(path) as f:
        heads = json.load(f)
    out = {}
    for q in QUANTILES:
        S = heads[next(iter(heads))]['levels'][q]['curve']['S']
        infl = np.array([h['levels'][q]['curve']['infl'] for h in heads.values()])
        out[q] = (np.array(S), infl.mean(axis=0), infl.max(axis=0))
    return out, len(heads)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", default=os.path.join(REPO, "rebuttal", "results", "sample_size.json"))
    p.add_argument("--out", default=os.path.join(REPO, "figures", "sample_size.pdf"))
    args = p.parse_args()

    fs = plot_style.apply()
    data, n_heads = curves(args.json)
    fig, axes = plt.subplots(1, len(QUANTILES), figsize=(plot_style.BASE_WIDTH, 4.6), sharey=True)
    for ax, q in zip(axes, QUANTILES):
        S, mean, mx = data[q]
        ax.axhline(1.0, color='0.45', linewidth=1.2, linestyle=':', zorder=1)
        ax.axvline(BUDGET, color='0.75', linewidth=6, alpha=0.5, zorder=0)
        ax.plot(S, np.maximum(mx, FLOOR), color='C0', linewidth=2, linestyle='--', label='maximum')
        ax.plot(S, np.maximum(mean, FLOOR), color='C0', linewidth=2.5, label='mean')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(FLOOR * 0.8, 60)
        ax.set_xticks([1e2, 1e3, 1e4, 1e5])
        ax.set_title(f"$q={q}$", fontsize=fs['title'])
        ax.set_xlabel("sample paths $S$")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    axes[0].set_ylabel("loss inflation")
    axes[0].text(BUDGET * 1.15, 25, f"$S$={BUDGET:,}", fontsize=fs['annot'], color='0.35')
    axes[-1].text(60, 1.15, "1%", fontsize=fs['annot'], color='0.35')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], [f"{l} over {n_heads} distributions" for l in labels[::-1]],
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, bbox_inches='tight')
    print("wrote", args.out)


if __name__ == "__main__":
    main()
