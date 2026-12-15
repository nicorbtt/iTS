"""Scores against context length for the TiDE lag study (`lag_experiments/`).

Rebuilds the figure drafted in `src/results.ipynb` ("Dlinear lag") from the current
tree: for each data set and distribution head, the band is the min-max envelope over
the 10 seeds, the dotted line their mean, and the solid line the seed selected by the
lowest `validation_best` -- i.e. the run a practitioner would actually have picked,
which is the only one of the three that is a forecast rather than an oracle summary.

Two departures from the draft, both deliberate:

* **Log x-axis.** The grids span 28 to 10,220 on M5 and 6 to 234 on carparts; on a
  linear axis every panel collapses into its first few points.
* **The vertical rule at the training-split length.** `create_datasets` holds out `2h`
  for validation and test, so a model only ever sees `len - 2h` observations of
  history. Past that the gluonts instance splitter pads with zeros, so a longer
  context adds no information and the curve is measuring padding, not memory. A large
  part of every grid here sits past that line, which is what the flat right-hand tails
  are.

    python rebuttal/lag_curves.py
    python rebuttal/lag_curves.py --metric rmsse --subset all
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style  # noqa: E402
FS = plot_style.sizes()


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.path.join(REPO, "lag_experiments")

# The order the draft lays the panels out in.
DATASETS = ["M5", "UCI", "Auto", "carparts", "RAF"]
HEADS = ["negbin", "hsnb", "tweedie"]

# From src/model_comparison.py: chosen so the three heads stay distinguishable under
# protanopia, where matplotlib's default C1/C2 pair collapses. Keep the two in step.
HEAD_COLOURS = {'negbin': 'C0', 'tweedie': 'C1', 'hsnb': 'C2'}   # as in every other figure
NAMES = {'negbin': 'NegBin', 'hsnb': 'HSNB', 'tweedie': 'Tweedie'}

# src/dataloader.py DATASETS_METADATA; `len - 2h` is what a model can actually see.
GEOMETRY = {'Auto': (24, 6), 'RAF': (84, 12), 'carparts': (51, 6),
            'UCI': (90, 14), 'M5': (1969, 28)}


def train_length(dataset):
    n, h = GEOMETRY[dataset]
    return n - 2 * h


def load(root=None):
    """One row per run: identity, context length, validation loss and every score."""
    root = root or DEFAULT_ROOT
    rows = []
    for folder in sorted(os.listdir(root)):
        run = os.path.join(root, folder)
        exp = os.path.join(run, "experiment.json")
        met = os.path.join(run, "metrics.json")
        par = os.path.join(run, "model_params.json")
        if not (os.path.exists(exp) and os.path.exists(met)):
            continue                                   # killed mid-training
        with open(exp) as f:
            info = json.load(f)
        with open(met) as f:
            metrics = json.load(f)
        context = None
        if os.path.exists(par):
            with open(par) as f:
                context = json.load(f).get("context_length")
        row = {'folder': folder, 'dataset': info['dataset'], 'model': info['model'],
               'head': info['distribution_head'], 'scaling': info.get('scaling'),
               'seed': info.get('seed'), 'lag': info.get('lag'),
               'context_length': context,
               'validation_best': info.get('validation_best')}
        for subset in metrics['quantile_loss_scaled_in_sample']:
            for q, v in metrics['quantile_loss_scaled_in_sample'][subset].items():
                row[f"{subset}__{q}"] = v
            row[f"{subset}__rmsse"] = metrics['rmsse'][subset]
        rows.append(row)
    if not rows:
        raise SystemExit(f"no finished runs under {root}")
    return pd.DataFrame(rows)


def curves(runs, key):
    """Per (data set, head, context): seed min/mean/max, and the best-validation seed."""
    g = runs.groupby(['dataset', 'head', 'context_length'])
    out = g[key].agg(['min', 'mean', 'max', 'count'])
    # the run a practitioner would have selected, by validation loss alone
    pick = runs.loc[g['validation_best'].idxmin()]
    out['best_valid'] = pick.set_index(['dataset', 'head', 'context_length'])[key]
    return out.reset_index()


def plot(tab, key, metric_label, out_path, model='TiDE'):
    plot_style.apply()
    # same panel size as the quantile-curve figures (plot_style.LINES)
    xlabel_space, note = 1.05, 0.9
    bottom = xlabel_space + plot_style.legend_height(len(HEADS), 3) + note
    L = plot_style.panel_layout(plot_style.TWO_THREE, rowgap=1.5, top=1.3, bottom=bottom,
                                **plot_style.LINES)
    fig, axes = L.fig, L.panels

    for ax, dataset in zip(axes, DATASETS):
        d = tab[tab['dataset'] == dataset]
        if d.empty:
            ax.set_visible(False)
            continue
        for head in HEADS:
            h = d[d['head'] == head].sort_values('context_length')
            if h.empty:
                continue
            x = h['context_length'].values
            colour = HEAD_COLOURS[head]
            ax.fill_between(x, h['min'], h['max'], color=colour, alpha=0.20, linewidth=0)
            ax.plot(x, h['mean'], color=colour, linestyle='dotted', linewidth=1.8)
            ax.plot(x, h['best_valid'], color=colour, linewidth=2.2,
                    label=NAMES[head], marker='o', markersize=3)

        cut = train_length(dataset)
        if d['context_length'].max() > cut:
            ax.axvline(cut, color='0.35', linestyle='--', linewidth=1.2)
            # inside the axes and rotated: above the frame it collided with the titles
            ax.annotate('history exhausted', xy=(cut, 0.97), xycoords=('data', 'axes fraction'),
                        xytext=(-4, 0), textcoords='offset points', rotation=90,
                        ha='right', va='top', fontsize=FS['annot'], color='0.35')

        ax.set_xscale('log')
        ax.set_xlabel('Context length', fontsize=FS['label'])
        ax.set_title({'carparts': 'Carparts'}.get(dataset, dataset), fontsize=FS['title'])
        ax.tick_params(labelsize=FS['tick'])

    axes[0].set_ylabel(metric_label, fontsize=FS['label'])
    axes[2].set_ylabel(metric_label, fontsize=FS['label'])

    fig.suptitle(f"Context length vs {metric_label}, {model}", fontsize=FS['suptitle'],
                 y=L.y(L.H - 0.15), va='top')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(0.5, L.y(bottom - xlabel_space)),
               frameon=True, fontsize=FS['legend'])
    fig.text(0.5, L.y(note - 0.1),
             "band: min-max over 10 seeds;  dotted: seed mean;  solid: seed chosen by lowest validation loss\n"
             "dashed rule: the context exceeds the training history",
             ha='center', va='top', fontsize=FS['annot'], color='0.35')
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    print(f"written {out_path}")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=DEFAULT_ROOT)
    p.add_argument('--metric', default='q0.9',
                   help="q0.5 q0.8 q0.9 q0.95 q0.99 or rmsse")
    p.add_argument('--subset', default='non-smooth',
                   choices=['all', 'intermittent', 'intermittent_and_lumpy', 'non-smooth'])
    p.add_argument('--out', default=None)
    args = p.parse_args()

    runs = load(args.root)
    key = f"{args.subset}__{args.metric}"
    if key not in runs.columns:
        raise SystemExit(f"{key} not in the runs; have e.g. {[c for c in runs.columns if '__' in c][:6]}")

    print(f"{len(runs)} finished runs   models={sorted(runs['model'].unique())}   "
          f"heads={sorted(runs['head'].unique())}")
    print(runs.groupby(['dataset', 'head'])['context_length'].nunique()
          .unstack().to_string(), "\n")

    tab = curves(runs, key)
    short = tab[tab['count'] < 10]
    if not short.empty:
        print(f"{len(short)} (data set, head, context) cells with fewer than 10 seeds:")
        print(short[['dataset', 'head', 'context_length', 'count']].to_string(index=False), "\n")

    label = "RMSSE" if args.metric == 'rmsse' else args.metric.replace('q', 'sQL q')
    out = args.out or os.path.join(REPO, "figures",
                                   f"lag_curves_{args.subset}_{args.metric}.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plot(tab, key, label, out)
    tab.to_csv(os.path.splitext(out)[0] + ".csv", index=False)


if __name__ == "__main__":
    main()
