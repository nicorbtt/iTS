"""Rebuild every figure of the revised manuscript into one folder, ready for Overleaf.

The output mirrors the manuscript's `images/` folder, so it can be uploaded as is:

    figures/overleaf/images/
        distributions_comparison.pdf          Fig. 1 (and *_params.pdf, the variant
                                              with the parameters written in each panel)
        global_times.pdf                      Fig. 2 (copied: timings are not affected by
                                              the test-context fix)
        quantile_loss_scaled_in_sample.non-smooth.q0.9_non-smooth.pdf   Fig. 3
        architectures.pdf                     Fig. 4 (+ negbin/hsnb/tweedie_architectures.pdf)
        tide_heads.pdf, dlinear_heads.pdf     Figs. 5-6 (+ deepAR_heads.pdf)
        local_vs_global_comparison.pdf        Fig. 7
        lag_curves_non-smooth_{rmsse,q0.5,q0.9,q0.99}.pdf   context-length study (App. B)
        all_results/<dataset>_violins.pdf     Figs. 8-12 (App. C)
        seed_points/                          alternative to the violins (one marker per seed)
        mcs_variants/                         alternative MCS marker styles for Fig. 4

**Only post-fix runs are used.** A global run counts if it was forecast from a context
that ends before the test period (commit 2a609a0): `test_context: valid` in its
experiment.json (every run of the current global.py), or `metrics_leaky.json` beside it
(older runs re-forecast after the fix). Runs scored with the old context are left out, and every model dropped for that reason is listed at the end, so a
figure is never silently mixed. Pass `--allow-leaky` only to preview layouts.

The violins and the local-vs-global bars reproduce cells 5, 6 and 16 of `src/results.ipynb`;
the other figures call the scripts that already produce them.

    python rebuttal/overleaf_figures.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style  # noqa: E402
FS = plot_style.sizes()


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "figures", "overleaf", "images")

NAMES = {
    'feedforward': 'FNN', 'dlinear': 'DLinear', 'deepAR': 'DeepAR', 'tide': 'TiDE',
    'autoformer': 'Autoformer', 'patchTST': 'PatchTST', 'lightgbm': 'LightGBM',
    'negbin': 'NegBin', 'tweedie': 'Tweedie', 'hsnb': 'HSNB',
    'tweedieGP': 'TweedieGP', 'gasNB': 'GAS-NB', 'ISQ': 'ISQ', 'iETS': 'iETS',
}
LOCAL = ['ISQ', 'iETS', 'gasNB', 'tweedieGP', 'MW']
VIOLIN_MODELS = ['feedforward', 'dlinear', 'tide', 'deepAR', 'autoformer', 'patchTST', 'lightgbm']
HEADS = ['negbin', 'hsnb', 'tweedie']
COLORS = {'negbin': 'C0', 'tweedie': 'C1', 'hsnb': 'C2'}
DATASETS = ['M5', 'UCI', 'Auto', 'carparts', 'RAF']
SUBSET = "non-smooth"
QL = "scaled_in_sample"
QS = [0.5, 0.8, 0.9, 0.95, 0.99]
SCORES = [f"rmsse.{SUBSET}"] + [f"quantile_loss_{QL}.{SUBSET}.q{q}" for q in QS]


def title_of(dataset):
    return dataset[0].upper() + dataset[1:]


def score_name(score):
    return "RMSSE" if score.startswith("rmsse") else f"sQL {score.rsplit('.q', 1)[1]}"


def post_fix(d, info):
    """Forecast from a context that excludes the test period: re-forecast after the fix
    (metrics_leaky.json / 'reforecast'), or trained with the fixed code ('test_context')."""
    return (os.path.exists(d + "metrics_leaky.json") or bool(info.get("reforecast"))
            or info.get("test_context") == "valid")


def load_runs(roots, allow_leaky, clean_root):
    """Read the runs of the paper tree and of the replicas (20 per pipeline: 10 seeds each),
    and mirror the usable ones as symlinks under `clean_root`, so that the sub-scripts,
    which read a whole tree, see exactly the same runs as this one.

    Global runs must be post-fix (`post_fix`); LightGBM runs must also come from the
    bug-fixed LightGBMLSS pipeline (lgbm_legacy False), which is what the paper tree holds.
    Within each tree, one run per (data set, model, head, seed): the oldest. Local runs come
    from the paper tree only."""
    rows, dropped, seen = [], {}, set()
    shutil.rmtree(clean_root, ignore_errors=True)
    os.makedirs(clean_root)
    for i, root in enumerate(roots):
        for d in sorted(glob.glob(os.path.join(root, "*", ""))):     # oldest first
            if not (os.path.exists(d + "metrics.json") and os.path.exists(d + "experiment.json")):
                continue
            info = json.load(open(d + "experiment.json"))
            model = info.get("model")
            is_global = model not in LOCAL
            if not is_global and i > 0:
                continue
            if is_global and not allow_leaky and not post_fix(d, info):
                key = (info.get("dataset"), model)
                dropped[key] = dropped.get(key, 0) + 1
                continue
            if model == "lightgbm" and info.get("lgbm_legacy") is not False:
                continue
            key = (i, info.get("dataset"), model, info.get("distribution_head"), info.get("seed"))
            if is_global and key in seen:
                continue
            seen.add(key)
            rows.append(pd.json_normalize(info | json.load(open(d + "metrics.json"))))
            link = os.path.join(clean_root, os.path.basename(d.rstrip("/")))
            if not os.path.exists(link):
                os.symlink(os.path.abspath(d.rstrip("/")), link)
    return pd.concat(rows, ignore_index=True), dropped


def violins(ax, df, models, score):
    for j, model in enumerate(models):
        for head in HEADS:
            vals = df.loc[(df.model == model) & (df.distribution_head == head), score].dropna().values
            if len(vals) < 2:
                continue
            vp = ax.violinplot(vals, positions=[0.4 * j], widths=0.25, showmeans=False,
                               showmedians=False, showextrema=False, bw_method=.3)
            for body in vp['bodies']:
                body.set_facecolor('none')
                body.set_edgecolor(COLORS[head])
                body.set_linewidth(2)
                body.set_alpha(1.0)
    ax.set_xticks(0.4 * np.arange(len(models)))
    ax.set_xticklabels([NAMES[m] for m in models], rotation=45)
    ax.tick_params(axis="x", labelsize=FS['tick'])
    ax.tick_params(axis="y", labelsize=FS['tick'])
    ax.set_ylim(ax.get_ylim() + np.array([-1e-02, 1e-02]))


def head_legend(fig, y, fontsize):
    handles = [Patch(facecolor='none', edgecolor=COLORS[h], linewidth=2, label=NAMES[h]) for h in HEADS]
    fig.legend(handles, [NAMES[h] for h in HEADS], loc="upper center", borderaxespad=0,
               ncol=3, bbox_to_anchor=(0.5, y), frameon=True, fontsize=FS['legend'])


def models_present(df, dataset):
    have = set(df.loc[df.dataset == dataset, 'model'])
    return [m for m in VIOLIN_MODELS if m in have]


VIOLIN_XLABELS = 1.2      # inches under a violin panel taken by the rotated model names


def violin_layout(rows):
    """Violin panels of the fixed size plot_style.VIOLINS, the same in Fig. 3 and Appendix C;
    returns the layout and the figure fraction at which the head legend hangs."""
    bottom = VIOLIN_XLABELS + plot_style.legend_height(len(HEADS), 3)
    L = plot_style.panel_layout(rows, rowgap=VIOLIN_XLABELS + 0.5, top=1.3, bottom=bottom,
                                **plot_style.VIOLINS)
    return L, L.y(bottom - VIOLIN_XLABELS)


def fig3_sql09(df, out):
    """Cell 6: sQL 0.9, two panels on top and three below."""
    score = SCORES[3]
    L, y_legend = violin_layout(plot_style.TWO_THREE)
    fig, axes = L.fig, L.panels
    # one model list for all panels, so the x positions line up across data sets
    models = [m for m in VIOLIN_MODELS if m in set(df.model)]
    for ax, dataset in zip(axes, DATASETS):
        violins(ax, df[df.dataset == dataset], models, score)
        ax.set_title(title_of(dataset), fontsize=FS['title'])
    fig.suptitle(score_name(score), fontsize=FS['suptitle'], y=L.y(L.H - 0.15), va='top')
    head_legend(fig, y_legend, FS['legend'])
    fig.savefig(os.path.join(out, f"quantile_loss_{QL}.{SUBSET}.q0.9_{SUBSET}.pdf"), bbox_inches='tight')
    plt.close(fig)


def appendix_violins(df, out):
    """Cell 5: one figure per data set, RMSSE and the five sQL."""
    os.makedirs(os.path.join(out, "all_results"), exist_ok=True)
    for dataset in DATASETS:
        sub = df[df.dataset == dataset]
        models = models_present(df, dataset)
        L, y_legend = violin_layout([[0, 1, 2], [0, 1, 2]])
        fig = L.fig
        for i, score in enumerate(SCORES):
            ax = L.panels[i]
            violins(ax, sub, models, score)
            ax.set_title(score_name(score), fontsize=FS['title'])
        fig.suptitle(title_of(dataset), fontsize=FS['suptitle'], y=L.y(L.H - 0.15), va='top')
        head_legend(fig, y_legend, FS['legend'])
        fig.savefig(os.path.join(out, "all_results", f"{dataset}_violins.pdf"), bbox_inches='tight')
        plt.close(fig)


def fig7_local_vs_global(df, out):
    """Cell 16: local models against DLinear-NegBin and TiDE-Tweedie."""
    local_models = ['ISQ', 'iETS', 'tweedieGP']
    pairs = [('dlinear', 'negbin'), ('tide', 'tweedie')]
    local_colors, global_colors = ['#bdbdbd', '#7f7f7f', '#4d4d4d'], ['C0', 'C1']
    fig, axes = plt.subplots(len(SCORES), len(DATASETS), figsize=(16, 3 * len(SCORES)))
    for i, score in enumerate(SCORES):
        for j, dataset in enumerate(DATASETS):
            ax = axes[i, j]
            sub = df[df.dataset == dataset]
            lvals = [sub.loc[sub.model == m, score].mean() for m in local_models]
            gmean, gerr = [], []
            for m, h in pairs:
                v = sub.loc[(sub.model == m) & (sub.distribution_head == h), score].dropna()
                mu = v.mean() if len(v) else np.nan
                gmean.append(mu)
                gerr.append([max(mu - v.min(), 0.0), max(v.max() - mu, 0.0)] if len(v) else [0, 0])
            ax.bar(np.arange(3), lvals, color=local_colors, edgecolor='black', zorder=2)
            ax.bar(np.arange(3, 5), gmean, color=global_colors, edgecolor='black', zorder=2,
                   yerr=np.array(gerr).T, error_kw={'ecolor': 'black', 'capsize': 4, 'elinewidth': 1.5})
            ax.set_xticks(np.arange(5))
            ax.set_xticklabels([''] * 5)
            if j == 0:
                ax.set_ylabel(score_name(score), fontsize=FS['label'])
            if i == 0:
                ax.set_title(title_of(dataset), fontsize=FS['title'])
            ax.tick_params(axis='y', labelsize=FS['tick'])
            ax.set_ylim([0.0, ax.get_ylim()[1]])
    handles = [Patch(facecolor=c, edgecolor='black', label=NAMES[m]) for c, m in zip(local_colors, local_models)]
    handles += [Patch(facecolor=c, edgecolor='black', label=f"{NAMES[m]} (with {NAMES[h]} head)")
                for c, (m, h) in zip(global_colors, pairs)]
    fig.tight_layout()
    fig.legend(handles, [h.get_label() for h in handles], loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 0.0), frameon=True, fontsize=FS['legend'])
    fig.savefig(os.path.join(out, "local_vs_global_comparison.pdf"), bbox_inches='tight')
    plt.close(fig)


def run(cmd):
    print("$", " ".join(cmd))
    return subprocess.run(cmd, cwd=REPO).returncode == 0


def lag_study_is_fixed(root):
    runs = [os.path.dirname(m) + os.sep for m in glob.glob(os.path.join(root, "*", "metrics.json"))]
    fixed = [d for d in runs if post_fix(d, json.load(open(d + "experiment.json")))]
    return len(runs) > 0 and len(fixed) == len(runs), len(fixed), len(runs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(REPO, "trained_models"))
    ap.add_argument("--lag_root", default=os.path.join(REPO, "lag_experiments"),
                    help="the context-length runs (rebuttal/lag_experiments.py)")
    ap.add_argument("--replicas", default=os.path.join(REPO, "trained_models_replicas"),
                    help="replica tree: Figs. 4-8 average the per-series scores over the 10 paper "
                         "runs and the 10 replicas (rebuttal/pooled_tree.py)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--allow-leaky", action="store_true",
                    help="include global runs not yet re-forecast (layout preview only)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plot_style.apply()
    py = sys.executable
    report = []

    # Fig. 1 (torch and matplotlib segfault together on macOS without KMP_DUPLICATE_LIB_OK)
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    if subprocess.run([py, "rebuttal/distributions_figure.py"], cwd=REPO, env=env).returncode == 0:
        for name in ["distributions_comparison.pdf", "distributions_comparison_params.pdf"]:
            shutil.copy(os.path.join(REPO, "figures", "distributions_comparison_params.pdf"),
                        os.path.join(args.out, name))
    # Fig. 2: wall-clock timings (unchanged by the fix)
    if run([py, "rebuttal/global_times.py", "--root", args.root]):
        shutil.copy(os.path.join(REPO, "figures", "global_times.pdf"), args.out)

    clean_root = os.path.join(os.path.dirname(args.out), "_runs")
    df, dropped = load_runs([args.root, args.replicas], args.allow_leaky, clean_root)
    fig3_sql09(df, args.out)
    appendix_violins(df, args.out)
    fig7_local_vs_global(df, args.out)

    # Figs. 4-8 pool the paper runs and the replicas: 20 runs per pipeline
    pooled = os.path.join(os.path.dirname(args.out), "_pooled")
    if not run([py, "rebuttal/pooled_tree.py", "--roots", args.root, args.replicas, "--out", pooled]):
        sys.exit("pooled tree incomplete (fetch the replicas' per-series cache)")

    # Figs. 4-6: MCS curves, from the per-series cache
    qc_out = os.path.join(args.out, "_quantile_curves")
    if run([py, "rebuttal/quantile_curves.py", "--root", pooled, "--out", qc_out,
            "--head-models", "dlinear", "tide", "deepAR"]):
        for f in glob.glob(os.path.join(qc_out, "*.pdf")):
            shutil.copy(f, args.out)
        shutil.rmtree(os.path.join(args.out, "mcs_variants"), ignore_errors=True)  # dropped
    shutil.rmtree(qc_out, ignore_errors=True)

    # local models alone, and the best local and global methods together, same layout
    lg_out = os.path.join(args.out, "_local_global")
    # Fig. 8: the top two of each group in the MCS-count ranking of Fig. 7
    if run([py, "rebuttal/local_global_curves.py", "--root", pooled, "--out", lg_out,
            "--local", "TweedieGP", "iETS", "--global", "DeepAR-NegBin", "TiDE-Tweedie"]):
        for f in glob.glob(os.path.join(lg_out, "*.pdf")):
            shutil.copy(f, args.out)
    shutil.rmtree(lg_out, ignore_errors=True)

    # alternative to the violins
    run([py, "rebuttal/seed_points.py", "--root", clean_root, "--out", os.path.join(args.out, "seed_points")])

    # context-length study
    ok, nfix, nrun = lag_study_is_fixed(args.lag_root)
    if ok or args.allow_leaky:
        for metric in ["rmsse", "q0.5", "q0.9", "q0.99"]:
            run([py, "rebuttal/lag_curves.py", "--root", args.lag_root, "--metric", metric,
                 "--out", os.path.join(args.out, f"lag_curves_{SUBSET}_{metric}.pdf")])
    else:
        report.append(f"lag curves NOT built: {nfix} of {nrun} lag runs forecast from a context "
                      "that ends before the test period")

    shutil.rmtree(clean_root, ignore_errors=True)
    shutil.rmtree(pooled, ignore_errors=True)
    print("\nwritten to", args.out)
    if dropped:
        report.append("global runs left out (not re-forecast yet): " +
                      ", ".join(f"{m} on {d} ({n})" for (d, m), n in sorted(dropped.items(), key=str)))
    for line in report:
        print("WARNING:", line)


if __name__ == "__main__":
    main()
