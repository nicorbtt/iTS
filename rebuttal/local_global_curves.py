"""Scaled quantile loss against the quantile level for the local models, and for the best
local and global methods together, in the layout of `quantile_curves.py`.

* `local_models.pdf` -- the five local models, one panel per data set. Each is a single
  deterministic run, so the points carry no whiskers.
* `best_local_global.pdf` -- the best local models (dashed) and the best global
  pipelines (solid, mean over the ten seeds with min-max whiskers) in one figure.

**Selection.** Within each group the MCS (alpha 0.05, bootstrap over series) is run on
every data set and quantile -- over the five local models, and over the fifteen global
pipelines (architecture x head) with per-series scores averaged over the seeds. Methods
are ranked by how many of the 25 (data set x quantile) sets they enter, ties broken by
the mean loss relative to the best of the group. The top `--min-local`/`--min-global`
(3 each) are kept, extended up to `--max-local`/`--max-global` only to avoid splitting a
tie in the count.

**MCS markers.** Filled circle: in the MCS of the methods drawn in that panel, at that
quantile; cross: eliminated. In the combined figure that is the MCS over the selected
local and global methods together.

Global runs are used only if their test forecasts come from a context that ends before
the test period: `test_context: valid` in `experiment.json` (every run of the current
`global.py`), or `metrics_leaky.json` beside it (older runs re-forecast after the fix).
Local heights come from `metrics.json`, the corrected Markov Walk (`MW-s7`) replacing
`MW` where it exists.

    python rebuttal/local_global_curves.py --out figures/quantile_curves
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "rebuttal"))
import model_comparison as mc  # noqa: E402
from quantile_curves import (DATASETS, QKEYS, IN_MCS, OUT_MCS, MODEL_COLOURS,  # noqa: E402
                             dodge, style_axis, dataset_name)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style  # noqa: E402
FS = plot_style.sizes()


CACHE = os.path.join(REPO, "cache", "per_series")
QCOLS = [f"sQL_{q}" for q in QKEYS]
LOCAL_DASH = (0, (5, 2))


def post_fix(root, folder):
    """Forecast from a context that ends before the test period (see the docstring)."""
    if os.path.exists(os.path.join(root, folder, "metrics_leaky.json")):
        return True
    with open(os.path.join(root, folder, "experiment.json")) as f:
        return json.load(f).get('test_context') == 'valid'


def load(root):
    runs = mc.run_table(path=root)
    local = mc.local_run_table(runs)
    post_fix_ = runs['folder'].map(lambda f: post_fix(root, f))
    glob_ = runs[runs['model'].isin(mc.PAPER_ARCHITECTURES) & post_fix_].copy()
    return local, glob_


def per_series(folders, col):
    return np.mean([np.load(os.path.join(CACHE, f + ".npz"))[col] for f in folders], axis=0)


def method_scores(local, glob_, col, dataset):
    """{label: per-series score} -- local runs as they are, global pipelines seed-averaged."""
    out = {mc.label(r.model): per_series([r.folder], col)
           for r in local[local['dataset'] == dataset].itertuples()}
    for (m, h), g in glob_[glob_['dataset'] == dataset].groupby(['model', 'distribution_head']):
        out[mc.label(m, h)] = per_series(g['folder'], col)
    return out


def membership(scores_by_cell, names, B, alpha=0.05):
    """{(dataset, col): set of `names` in the MCS of `names`}."""
    out = {}
    for cell, scores in scores_by_cell.items():
        res = mc.bootstrap_mcs(pd.DataFrame({k: scores[k] for k in names}), alpha=alpha, B=B)
        out[cell] = (set(res['mcs']), res['mean_loss'])
    return out


def select(cells, names, lo, hi):
    """Rank `names` by MCS count over `cells`, then mean relative loss; keep the top `lo`, plus ties."""
    count = {n: sum(n in mcs for mcs, _ in cells.values()) for n in names}
    rel = {n: np.mean([means[n] / means.min() for _, means in cells.values()]) for n in names}
    ranked = sorted(names, key=lambda n: (-count[n], rel[n]))
    k = lo
    while k < hi and count[ranked[k]] == count[ranked[k - 1]]:
        k += 1                                   # never split a tie
    table = pd.DataFrame({'in_mcs': count, 'mean_rel_loss': rel}).loc[ranked]
    return ranked[:k], table


def summary(local, glob_):
    """{label: DataFrame(index=QCOLS, columns=mean/min/max)} per data set."""
    out = {}
    for _, r in local.iterrows():
        v = r[['RMSSE'] + QCOLS].astype(float)
        out[(r['dataset'], mc.label(r['model']))] = pd.DataFrame({'mean': v, 'min': v, 'max': v})
    for (d, m, h), g in glob_.groupby(['dataset', 'model', 'distribution_head']):
        out[(d, mc.label(m, h))] = g[['RMSSE'] + QCOLS].agg(['mean', 'min', 'max']).T
    return out


def draw(ax, stats, in_mcs, colour, offset, dashed, line=True):
    x = np.arange(len(stats)) + offset
    mean = stats['mean'].values
    if line:
        ax.plot(x, mean, color=colour, linewidth=2, linestyle=LOCAL_DASH if dashed else '-', zorder=3)
    if (stats['max'] > stats['min']).any():
        err = np.clip(np.vstack([mean - stats['min'].values, stats['max'].values - mean]), 0, None)
        ax.errorbar(x, mean, yerr=err, color=colour, linewidth=0, elinewidth=1.5,
                    capsize=4, zorder=3)
    member = np.asarray(in_mcs, dtype=bool)
    ax.scatter(x[member], mean[member], marker=IN_MCS, s=70, color=colour,
               edgecolors=colour, zorder=4)
    ax.scatter(x[~member], mean[~member], marker=OUT_MCS, s=90, color=colour,
               edgecolors='white', linewidths=0.6, zorder=4)


def plot(stats, mcs, lines, colours, local_lines, title, rmsse=True):
    """One panel per data set, 2 on top and 3 below, as `quantile_curves.plot_by_dataset`.

    With `rmsse`, each panel has a narrow RMSSE axis on its right, with its own (log) scale
    and ticks, next to the quantile axis.
    """
    from quantile_curves import rmsse_axis, five_panels, scaled
    L, y_legend = five_panels(title, len(lines) + 2, 4, rmsse)
    fig = L.fig
    offsets = dodge(len(lines), width=0.16 if len(lines) <= 3 else 0.24)
    for k, ((ax, axr), dataset) in enumerate(zip(L.panels, DATASETS)):
        for line, off in zip(lines, offsets):
            in_mcs = [line in mcs[(dataset, c)][0] for c in QCOLS]
            draw(ax, stats[(dataset, line)].reindex(QCOLS), in_mcs, colours[line], off,
                 line in local_lines)
            if rmsse:
                draw(axr, stats[(dataset, line)].reindex(['RMSSE']),
                     [line in mcs[(dataset, 'RMSSE')][0]], colours[line], off,
                     line in local_lines, line=False)
        style_axis(ax, dataset_name(dataset))
        if rmsse:
            rmsse_axis(axr)
        if k in (0, 2):
            ax.set_ylabel(scaled("sQL"), fontsize=FS['label'])
    handles = [Line2D([0], [0], color=colours[k], linewidth=3,
                      linestyle=LOCAL_DASH if k in local_lines else '-') for k in lines]
    labels = list(lines)
    handles += [Line2D([0], [0], marker=IN_MCS, color='k', linestyle='', markersize=9),
                Line2D([0], [0], marker=OUT_MCS, color='k', linestyle='', markersize=10)]
    labels += ["in MCS", "not in MCS"]
    fig.legend(handles, labels, loc="upper center", borderaxespad=0, ncol=4,
               bbox_to_anchor=(0.5, y_legend), frameon=True, fontsize=FS['legend'])
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.path.join(REPO, "trained_models"))
    p.add_argument("--out", default=os.path.join(REPO, "figures", "quantile_curves"))
    p.add_argument("--min-local", type=int, default=3)
    p.add_argument("--max-local", type=int, default=4)
    p.add_argument("--min-global", type=int, default=3)
    p.add_argument("--max-global", type=int, default=4)
    p.add_argument("--local", nargs="+", help="override the selection, e.g. TweedieGP iETS")
    p.add_argument("--global", dest="global_", nargs="+", help="e.g. TiDE-Tweedie DeepAR-NegBin")
    p.add_argument("--B", type=int, default=5000)
    p.add_argument("--yscale", choices=['log', 'log1p', 'linear'], default='log')
    args = p.parse_args()
    import quantile_curves
    quantile_curves.YSCALE = args.yscale

    plot_style.apply()
    os.makedirs(args.out, exist_ok=True)
    local, glob_ = load(args.root)
    sizes = glob_.groupby(['dataset', 'model', 'distribution_head']).size()
    print(f"{len(local)} local runs; {len(sizes)} global pipelines, "
          f"{sizes.min()}-{sizes.max()} post-fix seeds each")
    scores = {(d, c): method_scores(local, glob_, c, d) for d in DATASETS for c in QCOLS}
    scores_rmsse = {(d, 'RMSSE'): method_scores(local, glob_, 'RMSSE', d) for d in DATASETS}
    local_names = [mc.label(m) for m in mc.LOCAL_MODELS]
    global_names = sorted({mc.label(m, h) for m, h in
                           glob_[['model', 'distribution_head']].drop_duplicates().values})
    stats = summary(local, glob_)

    # 1. local models alone
    local_mcs = membership(scores, local_names, args.B)          # selection: quantiles only
    local_mcs_all = {**local_mcs, **membership(scores_rmsse, local_names, args.B)}
    colours = {mc.label(m): c for m, c in mc.LOCAL_COLOURS.items()}
    fig = plot(stats, local_mcs_all, local_names, colours, set(local_names), "Local models")
    fig.savefig(os.path.join(args.out, "local_models.pdf"), bbox_inches='tight')
    plt.close(fig)

    # 2. selection within each group
    best_local, tab_l = select(local_mcs, local_names, args.min_local, args.max_local)
    best_global, tab_g = select(membership(scores, global_names, args.B), global_names,
                                args.min_global, args.max_global)
    best_local, best_global = args.local or best_local, args.global_ or best_global
    for name, tab in (("local", tab_l), ("global", tab_g)):
        tab.to_csv(os.path.join(args.out, f"selection_{name}.csv"))
        print(f"\n{name} (in MCS of {len(tab)} {name} methods, of {len(scores)} cells)\n"
              f"{tab.round(3).to_string()}")
    print("\nselected:", best_local, best_global)

    # 3. the selection together, MCS over all of it
    lines = best_local + best_global
    joint = membership(scores, lines, args.B)
    joint_all = {**joint, **membership(scores_rmsse, lines, args.B)}
    pd.DataFrame([{'dataset': d, 'metric': c, 'method': n, 'in_mcs': n in joint_all[(d, c)][0],
                   'mean_score': joint_all[(d, c)][1][n]} for (d, c) in joint_all for n in lines]
                 ).to_csv(os.path.join(args.out, "best_local_global_mcs.csv"), index=False)
    # globals take the colour of their head, locals keep theirs; a second pipeline with
    # the same head takes the colour of its architecture in quantile_curves' figures
    parts = {mc.label(m, h): (m, h) for m, h in glob_[['model', 'distribution_head']].drop_duplicates().values}
    taken = set()
    for n in best_global:
        model, head = parts[n]
        c = mc.HEAD_COLOURS[head]
        colours[n] = c if c not in taken else MODEL_COLOURS[model]
        taken.add(colours[n])
    fig = plot(stats, joint_all, lines, colours, set(best_local),
               "Global vs local models")
    fig.savefig(os.path.join(args.out, "best_local_global.pdf"), bbox_inches='tight')
    plt.close(fig)
    print("wrote local_models.pdf, best_local_global.pdf to", args.out)


if __name__ == "__main__":
    main()
