"""Scaled quantile loss against the quantile level, replacing Tables 3 and 4 of the paper.

The layout follows the per-quantile pinball-loss plot of Ziel (2022, IJF 38, M5
uncertainty): one line per method, the quantile level on the x-axis. Every point is the
mean over the seeds and its whiskers span min-max, as in the local-vs-global bars of
`src/results.ipynb`.

* **Table 3** (architecture x head) -> one figure, a row per data set and a column per
  head, one line per architecture: `figures/quantile_curves/architectures.pdf`. Each cell
  carries RMSSE in a narrow axis of its own to the right of the quantiles, as every
  figure with RMSSE (`rmsse_axis`): a different loss on a different scale, so no segment
  joins it to the curve. Within a row
  the three heads share both y-axes. The single-head figures
  `<head>_architectures.pdf` are still written.
* **Table 4** (heads, one architecture) -> one page, one panel per data set, one line per
  head: `figures/quantile_curves/<model>_heads.pdf`, for DLinear and TiDE.

**MCS markers.** The point is filled if the method is in the Model Confidence Set of the
methods drawn in the same panel, at that quantile, and a cross otherwise. The MCS is
`model_comparison.bootstrap_mcs` (alpha 0.05, bootstrap over series) on a per-series
score that is the average over the ten seeds -- so it asks which *architectures* (or
heads) are indistinguishable from the best, not which single training run. The per-series
scores are read from `cache/per_series/`, built by `model_comparison.build_per_series_cache`
(or `rebuttal/per_series_cache.py` on the cluster).

The single-head and Table 4 figures have 2 panels on top and 3 below, the data sets
having scales too different for a shared y-axis; each panel has the same RMSSE axis.

    python rebuttal/quantile_curves.py
    python rebuttal/quantile_curves.py --head-models dlinear tide feedforward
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
from model_comparison import bootstrap_mcs, mcs_from_bootstrap  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style  # noqa: E402
FS = plot_style.sizes()


DEFAULT_ROOT = os.path.join(REPO, "trained_models")
DEFAULT_OUT = os.path.join(REPO, "figures", "quantile_curves")
CACHE = os.path.join(REPO, "cache", "per_series")

DATASETS = ["M5", "UCI", "Auto", "carparts", "RAF"]
# The architectures of the submitted Table 3, in the order of the paper's figures.
MODELS = ['feedforward', 'dlinear', 'tide', 'deepAR', 'patchTST']
HEADS = ["negbin", "hsnb", "tweedie"]
QUANTILES = [0.5, 0.8, 0.9, 0.95, 0.99]
QKEYS = [f"q{q}" for q in QUANTILES]
METRICS = ['RMSSE'] + QKEYS
SUBSET = "non-smooth"          # the subset the per-series cache is built on

# The heads keep the colours of the paper's figures (src/results.ipynb); the
# architectures get a disjoint set, so a colour never means both a head and a model.
HEAD_COLOURS = {'negbin': 'C0', 'tweedie': 'C1', 'hsnb': 'C2'}
MODEL_COLOURS = dict(zip(MODELS, ['k', 'C3', 'C4', 'C5', 'C9']))
IN_MCS, OUT_MCS = 'o', 'X'
NAMES = {'feedforward': 'FNN', 'dlinear': 'DLinear', 'deepAR': 'DeepAR', 'tide': 'TiDE',
         'patchTST': 'PatchTST', 'negbin': 'NegBin', 'hsnb': 'HSNB', 'tweedie': 'Tweedie'}
DATASET_NAMES = {'carparts': 'Carparts'}          # anything else is shown as named
QLABELS = [str(q) for q in QUANTILES]             # the axis says sQL; ticks give the level
XLABEL = "sQL at quantile level"


def dataset_name(dataset):
    return DATASET_NAMES.get(dataset, dataset)


def load(root, subset=SUBSET, ql_type="quantile_loss_scaled_in_sample"):
    """One row per run: folder, data set, model, head, RMSSE and the sQL at every quantile."""
    rows = []
    for folder in sorted(os.listdir(root)):
        exp = os.path.join(root, folder, "experiment.json")
        met = os.path.join(root, folder, "metrics.json")
        if not (os.path.exists(exp) and os.path.exists(met)):
            continue
        with open(exp) as f:
            info = json.load(f)
        if (info.get('model') not in MODELS or info.get('distribution_head') not in HEADS
                or info.get('dataset') not in DATASETS):
            continue
        with open(met) as f:
            metrics = json.load(f)
        rows.append({'folder': folder, 'dataset': info['dataset'], 'model': info['model'],
                     'head': info['distribution_head'], 'seed': info.get('seed'), 'RMSSE': metrics['rmsse'][subset],
                     **{k: metrics[ql_type][subset][k] for k in QKEYS}})
    return pd.DataFrame(rows)


def summary(runs):
    """Mean, min and max over seeds, long format: one row per (dataset, model, head, metric)."""
    long = runs.melt(id_vars=['dataset', 'model', 'head'], value_vars=METRICS,
                     var_name='metric', value_name='value')
    return long.groupby(['dataset', 'model', 'head', 'metric'])['value'].agg(['mean', 'min', 'max', 'count'])


# --------------------------------------------------------------------------------
# Model Confidence Set on seed-averaged per-series scores
# --------------------------------------------------------------------------------

def seed_averaged(runs, metric):
    """{(dataset, model, head): per-series score, averaged over the seeds}."""
    cache_key = metric if metric == 'RMSSE' else f"sQL_{metric}"
    out = {}
    for key, group in runs.groupby(['dataset', 'model', 'head']):
        series = [np.load(os.path.join(CACHE, f + ".npz"))[cache_key] for f in group['folder']]
        out[key] = np.mean(series, axis=0)
    return out


def mcs_membership(runs, head_models, alpha=0.05, B=5000, seed=0):
    """In/out of the MCS for every point drawn, one row per (figure, panel, line, metric).

    `figure` is 'architectures' (the MCS is over the five architectures of one head) or
    'heads' (over the three heads of one architecture).
    """
    rows = []
    for metric in METRICS:
        scores = seed_averaged(runs, metric)
        for dataset in DATASETS:
            sets = [('architectures', head, {m: scores[(dataset, m, head)] for m in MODELS})
                    for head in HEADS]
            sets += [('heads', model, {h: scores[(dataset, model, h)] for h in HEADS})
                     for model in head_models]
            for figure, panel, columns in sets:
                result = bootstrap_mcs(pd.DataFrame(columns), alpha=alpha, B=B, seed=seed)
                for line in columns:
                    rows.append({'figure': figure, 'dataset': dataset, 'panel': panel,
                                 'line': line, 'metric': metric, 'in_mcs': line in result['mcs'],
                                 'mean_score': result['mean_loss'][line]})
            print(f"  MCS {metric} {dataset} done", flush=True)
    return pd.DataFrame(rows).set_index(['figure', 'dataset', 'panel', 'line', 'metric'])['in_mcs'].sort_index()


# --------------------------------------------------------------------------------
# Three ways of letting the training runs into the MCS (architecture figure only)
# --------------------------------------------------------------------------------
# * series -- the per-series score averaged over the runs, bootstrap over series (above).
# * runs   -- one score per run (its data set mean, the number the whiskers span), a
#             runs x models matrix bootstrapped over runs. Runs are paired by seed
#             number, which carries no real dependence across architectures; with ten
#             rows the test has little power.
# * twoway -- the full runs x series x models array. Series and runs are resampled
#             independently and the loss averaged over the resampled grid, so both the
#             series and the seed variability enter the standard errors. Stacking the
#             array into runs*series independent rows instead would count each series
#             ten times and shrink the standard errors by about sqrt(10).

def per_run_series(runs, metric):
    """{(dataset, model, head): (n_runs x n_series) scores, rows ordered by seed}."""
    cache_key = metric if metric == 'RMSSE' else f"sQL_{metric}"
    out = {}
    for key, group in runs.groupby(['dataset', 'model', 'head']):
        group = group.sort_values(['seed', 'folder'])
        out[key] = np.stack([np.load(os.path.join(CACHE, f + ".npz"))[cache_key]
                             for f in group['folder']])
    return out


def twoway_bootstrap_means(X, B, seed, chunk=250):
    """(B x M) means of X (runs x series x models) over independently resampled runs and series."""
    R, n, M = X.shape
    rng = np.random.default_rng(seed)
    flat = X.transpose(1, 0, 2).reshape(n, R * M)          # series x (runs, models)
    out = np.empty((B, M))
    for start in range(0, B, chunk):
        size = min(chunk, B - start)
        series_idx = rng.integers(0, n, size=(size, n)) + np.arange(size)[:, None] * n
        series_w = np.bincount(series_idx.ravel(), minlength=size * n).reshape(size, n)
        run_idx = rng.integers(0, R, size=(size, R)) + np.arange(size)[:, None] * R
        run_w = np.bincount(run_idx.ravel(), minlength=size * R).reshape(size, R)
        per_run = (series_w @ flat).reshape(size, R, M)       # resampled series, each run
        out[start:start + size] = np.einsum('br,brm->bm', run_w, per_run) / (R * n)
    return out


def mcs_variants(runs, alpha=0.05, B=5000, seed=0):
    """In/out of the three MCS for every (dataset, head, model, metric) of the grid figure."""
    rows = []
    for metric in METRICS:
        scores = per_run_series(runs, metric)
        for dataset in DATASETS:
            for head in HEADS:
                X = np.stack([scores[(dataset, m, head)] for m in MODELS], axis=-1)
                sets = {
                    'series': bootstrap_mcs(pd.DataFrame(X.mean(axis=0), columns=MODELS),
                                            alpha=alpha, B=B, seed=seed)['mcs'],
                    'runs': bootstrap_mcs(pd.DataFrame(X.mean(axis=1), columns=MODELS),
                                          alpha=alpha, B=B, seed=seed)['mcs'],
                    'twoway': mcs_from_bootstrap(X.mean(axis=(0, 1)),
                                                 twoway_bootstrap_means(X, B, seed),
                                                 MODELS, alpha=alpha)['mcs'],
                }
                for model in MODELS:
                    rows.append({'dataset': dataset, 'head': head, 'model': model,
                                 'metric': metric, **{k: model in v for k, v in sets.items()}})
        print(f"  MCS variants {metric} done", flush=True)
    return pd.DataFrame(rows).set_index(['dataset', 'head', 'model', 'metric']).sort_index()



# --------------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------------

def draw_line(ax, stats, in_mcs, colour, offset, x=None, line=True, capsize=4):
    """Mean over seeds joined across quantiles, min-max whiskers, MCS-coded markers."""
    x = (np.arange(len(QUANTILES)) if x is None else np.asarray(x, dtype=float)) + offset
    mean = stats['mean'].values
    err = np.vstack([mean - stats['min'].values, stats['max'].values - mean])
    ax.errorbar(x, mean, yerr=err, color=colour, linewidth=2 if line else 0,
                elinewidth=1.5, capsize=capsize, zorder=3)
    member = np.asarray(in_mcs, dtype=bool)
    ax.scatter(x[member], mean[member], marker=IN_MCS, s=70, color=colour,
               edgecolors=colour, zorder=4)
    ax.scatter(x[~member], mean[~member], marker=OUT_MCS, s=90, color=colour,
               edgecolors='white', linewidths=0.6, zorder=4)


DOTTED = (0, (1, 1.2))    # dense dots, so short whiskers still read as dotted


def draw_variant(ax, stats, marks, colour, offset, x, line, style):
    """Like draw_line, with the run-level information encoded according to `style`.

    * 'series'     -- marker shape: series MCS (circle in, cross out).
    * 'fill_shape' -- fill: series MCS (filled in, hollow out); shape: runs MCS
                      (circle in, cross out).
    * 'whisker'    -- marker shape: series MCS; whisker: runs MCS (solid in, dotted out;
                      both capped).
    * 'twoway'     -- marker shape: two-way MCS.
    * 'runs'       -- marker shape: runs MCS only (one score per run, bootstrap over runs).
    """
    x = np.asarray(x, dtype=float) + offset
    mean, lo, hi = stats['mean'].values, stats['min'].values, stats['max'].values
    if line:
        ax.plot(x, mean, color=colour, linewidth=2, zorder=3)
    cap = 0.035
    for xi, m, l, h, (_, mk) in zip(x, mean, lo, hi, marks.iterrows()):
        solid = style != 'whisker' or mk['runs']
        ls, lw = ('-', 1.5) if solid else (DOTTED, 2.2)
        ax.plot([xi, xi], [l, h], color=colour, linestyle=ls, linewidth=lw, zorder=3)
        ax.plot([xi - cap, xi + cap], [l, l], color=colour, linewidth=1.5, zorder=3)
        ax.plot([xi - cap, xi + cap], [h, h], color=colour, linewidth=1.5, zorder=3)
        if style == 'fill_shape':
            marker, filled = (IN_MCS if mk['runs'] else OUT_MCS), mk['series']
        else:
            column = style if style in ('twoway', 'runs') else 'series'
            marker, filled = (IN_MCS if mk[column] else OUT_MCS), True
        if filled:
            ax.scatter([xi], [m], marker=marker, s=70 if marker == IN_MCS else 90,
                       color=colour, edgecolors=colour if marker == IN_MCS else 'white',
                       linewidths=0.6, zorder=4)
        else:
            ax.scatter([xi], [m], marker=marker, s=70 if marker == IN_MCS else 90,
                       facecolors='white', edgecolors=colour, linewidths=1.5, zorder=4)


def variant_ncol(style):
    return 4 if style in ('runs', 'series') else 5        # long labels / 8 entries


def variant_legend(fig, style, y, fontsize=FS['legend']):
    """Model colours, then what the marks mean under `style`."""
    handles = [Line2D([0], [0], color=MODEL_COLOURS[k], linewidth=3) for k in MODELS]
    labels = [NAMES[k] for k in MODELS]

    def mark(marker, filled=True, ls='', lw=0):
        return Line2D([0], [0], marker=marker, color='k', linestyle=ls, linewidth=lw,
                      markersize=9 if marker == IN_MCS else 10,
                      markerfacecolor='k' if filled else 'white', markeredgecolor='k')

    if style == 'fill_shape':
        handles += [mark(IN_MCS), mark(IN_MCS, filled=False), mark(OUT_MCS), mark(OUT_MCS, filled=False)]
        labels += ["in both", "in runs MCS only", "in series MCS only", "in neither"]
    elif style == 'whisker':
        handles += [mark(IN_MCS), mark(OUT_MCS),
                    Line2D([0], [0], color='k', linewidth=1.5),
                    Line2D([0], [0], color='k', linewidth=2.2, linestyle=DOTTED)]
        labels += ["in series MCS", "not in series MCS", "in runs MCS", "not in runs MCS"]
    elif style == 'series':
        # an empty errorbar, so the legend draws a capped vertical whisker
        whisker = fig.axes[0].errorbar([np.nan], [np.nan], yerr=[[np.nan], [np.nan]], color='k',
                                       linestyle='', elinewidth=1.5, capsize=4)
        handles += [mark(IN_MCS), mark(OUT_MCS), whisker]
        labels += ["in MCS", "not in MCS", "min-max over runs"]
    else:
        handles += [mark(IN_MCS), mark(OUT_MCS)]
        labels += {
                   'twoway': ["in two-way MCS", "not in two-way MCS"],
                   'runs': ["in MCS over the 10 runs", "not in MCS over the 10 runs"]}[style]
    fig.legend(handles, labels, loc="upper center", borderaxespad=0,
               ncol=variant_ncol(style), bbox_to_anchor=(0.5, y), frameon=True,
               fontsize=fontsize)


YSCALE = 'log'         # 'log' (default: sQL and RMSSE are ratios), 'log1p' or 'linear'


def apply_yscale(ax, scale=None):
    scale = scale or YSCALE
    if scale == 'linear':
        return
    if scale == 'log':
        ax.set_yscale('log')
    elif scale == 'log1p':
        ax.set_yscale('function', functions=(np.log1p, np.expm1))
    if scale:
        from matplotlib.ticker import ScalarFormatter, MaxNLocator
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(plt.NullFormatter())


def style_axis(ax, title):
    apply_yscale(ax)
    ax.set_xticks(np.arange(len(QUANTILES)))
    ax.set_xticklabels(QLABELS)
    ax.tick_params(axis="x", labelsize=FS['tick'])
    ax.tick_params(axis="y", labelsize=FS['tick'])
    ax.set_xlabel(XLABEL, fontsize=FS['label'])
    ax.set_title(title, fontsize=FS['title'])


def dodge(n, width=0.24):
    """Horizontal offsets that keep n sets of whiskers from overlapping."""
    return np.linspace(-width / 2, width / 2, n) if n > 1 else np.zeros(1)


def legend(fig, keys, colours, y, fontsize=FS['legend']):
    handles = [Line2D([0], [0], color=colours[k], linewidth=3) for k in keys]
    labels = [NAMES[k] for k in keys]
    handles += [Line2D([0], [0], marker=IN_MCS, color='k', linestyle='', markersize=9),
                Line2D([0], [0], marker=OUT_MCS, color='k', linestyle='', markersize=10)]
    labels += ["in MCS", "not in MCS"]
    fig.legend(handles, labels, loc="upper center", borderaxespad=0,
               ncol=len(handles) if len(handles) <= 5 else 4, bbox_to_anchor=(0.5, y), frameon=True,
               fontsize=fontsize)


def rmsse_axis(axr, F=None):
    """The narrow RMSSE axis to the right of a quantile panel: own log scale, ticks on the right.
    Every figure with RMSSE uses it, so they all look the same."""
    from matplotlib.ticker import MaxNLocator
    F = F or FS
    apply_yscale(axr)
    axr.yaxis.set_major_locator(MaxNLocator(3))
    axr.yaxis.tick_right()
    axr.set_xlim(-0.5, 0.5)
    axr.set_xticks([0])
    axr.set_xticklabels([''])
    axr.set_title(scaled('RMSSE', short=True), fontsize=F['tick'])
    axr.tick_params(axis='both', labelsize=F['tick'])


# below the bottom row of panels: tick labels and x label, then the legend
XLABEL_SPACE = 1.05


def scaled(name, short=False):
    """An axis name with the scale of the axis when it is not linear: 'sQL (log scale)',
    or 'RMSSE (log)' with `short` (the narrow RMSSE axis has room for little)."""
    tag = {'log': "log", 'log1p': "log(1+x)"}.get(YSCALE)
    if not tag:
        return name
    return f"{name} ({tag})" if short else f"{name} ({tag} scale)"


def five_panels(title, n_legend, ncol, rmsse=True):
    """Five panels, 2 on top and 3 below, each with a narrow RMSSE axis on its right; the
    panels have the fixed size of plot_style.LINES, the same in every figure. Returns the
    layout and the figure fraction at which the legend hangs (loc='upper center')."""
    bottom = XLABEL_SPACE + plot_style.legend_height(n_legend, ncol)
    L = plot_style.panel_layout(plot_style.TWO_THREE, rowgap=1.5, top=1.3, bottom=bottom,
                                split=([len(QKEYS), 1.1], 0.1) if rmsse else None,
                                **plot_style.LINES)
    L.panels = [p if rmsse else (p, None) for p in L.panels]
    L.fig.suptitle(title, fontsize=FS['suptitle'], y=L.y(L.H - 0.15), va='top')
    return L, L.y(bottom - XLABEL_SPACE)


def plot_by_dataset(tab, mcs, lines, colours, key, figure, panel, title, rmsse=True):
    """One panel per data set, 2 on top and 3 below; `key(dataset, line)` indexes `tab`.
    With `rmsse`, each panel carries a narrow RMSSE axis on its right."""
    ncol = len(lines) + 2 if len(lines) + 2 <= 5 else 4
    L, y_legend = five_panels(title, len(lines) + 2, ncol, rmsse)
    fig = L.fig
    offsets = dodge(len(lines), width=0.16 if len(lines) <= 3 else 0.24)
    for k, ((ax, axr), dataset) in enumerate(zip(L.panels, DATASETS)):
        for line, off in zip(lines, offsets):
            stats = tab.loc[key(dataset, line)]
            marks = mcs.loc[(figure, dataset, panel, line)]
            draw_line(ax, stats.reindex(QKEYS), marks.reindex(QKEYS), colours[line], off)
            if rmsse:
                draw_line(axr, stats.reindex(['RMSSE']), marks.reindex(['RMSSE']),
                          colours[line], off, x=[0], line=False)
        style_axis(ax, dataset_name(dataset))
        if rmsse:
            rmsse_axis(axr)
        if k in (0, 2):
            ax.set_ylabel(scaled("sQL"), fontsize=FS['label'])
    legend(fig, lines, colours, y=y_legend)
    return fig


def plot_architectures(tab, mcs, head):
    """Table 3: one figure per head, one line per architecture."""
    return plot_by_dataset(tab, mcs, MODELS, MODEL_COLOURS, lambda d, m: (d, m, head),
                           'architectures', head, f"{NAMES[head]} head")


def plot_architecture_grid(tab, marks, style="series", rmsse="separate"):
    """Table 3 in one figure: a row per data set, a column per head.

    rmsse='separate': each cell is the quantile axis and a narrow RMSSE axis on its right,
    as in the five-panel figures. rmsse='shared': RMSSE is the first
    point of the same (log) axis as the sQL, set apart by a rule; on a log axis the same
    vertical distance is the same relative gap for both measures. Within a row the three
    heads share the y-ranges, so the heads can be compared along the row.
    """
    F = FS
    shared = rmsse == "shared"
    n_leg = len(MODELS) + {'fill_shape': 4, 'whisker': 4, 'series': 3}.get(style, 2)
    bottom = XLABEL_SPACE + plot_style.legend_height(n_leg, variant_ncol(style))
    top = 1.75
    # room on the left for the data set name and, inside it, the y label of the sQL axis
    L = plot_style.panel_layout([[0, 1, 2]] * len(DATASETS), rowgap=0.7, top=top, bottom=bottom,
                                split=None if shared else ([len(QKEYS), 1.1], 0.1),
                                **dict(plot_style.LINES, left=plot_style.LINES['left'] + 0.6))
    fig = L.fig
    offsets = dodge(len(MODELS))
    xq = np.arange(len(QKEYS)) + (1.2 if shared else 0)
    for i, dataset in enumerate(DATASETS):
        row = []
        for j, head in enumerate(HEADS):
            cell = L.panels[i * len(HEADS) + j]
            axq, axr = (cell, cell) if shared else cell
            for model, off in zip(MODELS, offsets):
                stats = tab.loc[(dataset, model, head)]
                mk = marks.loc[(dataset, head, model)]
                draw_variant(axr, stats.reindex(['RMSSE']), mk.reindex(['RMSSE']),
                             MODEL_COLOURS[model], off, [0], False, style)
                draw_variant(axq, stats.reindex(QKEYS), mk.reindex(QKEYS),
                             MODEL_COLOURS[model], off, xq, True, style)
            if shared:
                axq.axvline(0.6, color='0.6', linewidth=1.2)
                axq.set_xticks(np.r_[0, xq])
                axq.set_xticklabels(['RMSSE'] + QLABELS)
                axq.get_xticklabels()[0].set_rotation(45)
                axq.get_xticklabels()[0].set_ha('right')
            else:
                axq.set_xticks(np.arange(len(QKEYS)))
                axq.set_xticklabels(QLABELS)
                rmsse_axis(axr, F)
            apply_yscale(axq)
            axq.tick_params(axis="both", labelsize=F['tick'])
            if i == 0:                            # centred over the cell, above 'RMSSE'
                x0 = axq.get_position().x0
                x1 = axr.get_position().x1
                fig.text((x0 + x1) / 2, L.y(L.H - top + 0.5), f"{NAMES[head]} head",
                         ha='center', va='bottom', fontsize=F['title'])
            if i == len(DATASETS) - 1:
                axq.set_xlabel("RMSSE and sQL at quantile level" if shared else XLABEL,
                               fontsize=F['label'])
            if j == 0:
                axq.set_ylabel(scaled("sQL"), fontsize=F['label'])
                pos = axq.get_position()
                fig.text(0.3 / fig.get_figwidth(), (pos.y0 + pos.y1) / 2, dataset_name(dataset),
                         rotation=90, ha='left', va='center', fontsize=F['title'])
            row.append((axq, axr))
        for k in ((0,) if shared else (0, 1)):    # share the y-range along the row
            lims = np.array([pair[k].get_ylim() for pair in row])
            for pair in row:
                pair[k].set_ylim(lims[:, 0].min(), lims[:, 1].max())
    fig.suptitle('Neural architectures per data set and head', fontsize=F['suptitle'],
                 y=L.y(L.H - 0.15), va='top')
    variant_legend(fig, style, y=L.y(bottom - XLABEL_SPACE), fontsize=F['legend'])
    return fig


def plot_heads(tab, mcs, model):
    """Table 4: one figure per architecture, one line per head."""
    return plot_by_dataset(tab, mcs, HEADS, HEAD_COLOURS, lambda d, h: (d, model, h),
                           'heads', model, f"Distribution heads on {NAMES[model]}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--head-models", nargs="+", default=["dlinear", "tide"],
                   help="architectures whose heads are compared (Table 4)")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--B", type=int, default=5000, help="MCS bootstrap replicates")
    p.add_argument("--yscale", choices=['log', 'log1p', 'linear'], default='log')
    p.add_argument("--variants", action="store_true",
                   help="also draw the run-level MCS variants (mcs_variants/, slow)")
    args = p.parse_args()
    global YSCALE
    YSCALE = args.yscale

    plot_style.apply()
    os.makedirs(args.out, exist_ok=True)

    runs = load(args.root)
    tab = summary(runs)
    print(tab['count'].groupby(['dataset']).agg(['min', 'max']).rename(
        columns={'min': 'min seeds', 'max': 'max seeds'}))
    tab.drop(columns='count').to_csv(os.path.join(args.out, f"quantile_curves_{SUBSET}.csv"))

    mcs = mcs_membership(runs, args.head_models, alpha=args.alpha, B=args.B)
    mcs.to_csv(os.path.join(args.out, f"quantile_curves_mcs_{SUBSET}.csv"))

    # Table 3: every head and data set in one figure, then one PDF per head. The markers
    # are the series MCS (seed-averaged per-series scores); the run-to-run variability is
    # only shown by the whiskers. --variants adds the run-level MCS examples.
    series = mcs.xs('architectures').reorder_levels(['dataset', 'panel', 'line', 'metric'])
    series.index = series.index.set_names(['dataset', 'head', 'model', 'metric'])
    marks = series.to_frame('series') if isinstance(series, pd.Series) else series.rename(
        columns={series.columns[0]: 'series'})[['series']]
    if args.variants:
        variants = mcs_variants(runs, alpha=args.alpha, B=args.B)
        variants.to_csv(os.path.join(args.out, f"architectures_mcs_variants_{SUBSET}.csv"))
        assert (variants['series'] == marks['series'].reindex(variants.index)).all(), \
            "series MCS of mcs_variants differs from mcs_membership"
    path = os.path.join(args.out, "architectures.pdf")
    fig = plot_architecture_grid(tab, marks, style="series")
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print("wrote", path)
    # Examples: the run-level MCS shown alongside the series one, three ways, and alone
    for i, style in enumerate(["fill_shape", "whisker", "twoway", "runs"] if args.variants else [], 1):
        os.makedirs(os.path.join(args.out, "mcs_variants"), exist_ok=True)
        path = os.path.join(args.out, "mcs_variants", f"architectures_{i}_{style}.pdf")
        fig = plot_architecture_grid(tab, variants, style=style)
        fig.savefig(path, bbox_inches='tight')
        plt.close(fig)
        print("wrote", path)
    for head in HEADS:
        path = os.path.join(args.out, f"{head}_architectures.pdf")
        fig = plot_architectures(tab, mcs, head)
        fig.savefig(path, bbox_inches='tight')
        plt.close(fig)
        print("wrote", path)
    # Table 4: one PDF per architecture
    for model in args.head_models:
        path = os.path.join(args.out, f"{model}_heads.pdf")
        fig = plot_heads(tab, mcs, model)
        fig.savefig(path, bbox_inches='tight')
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
