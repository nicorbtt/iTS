"""Scores against the number of M5 series the global models are trained on (2 x 3 panels).

Reads the M5-subset experiment (rebuttal/subsets.py, trained_models_subsets/): DeepAR-NegBin
and TiDE-Tweedie trained on nested random subsets of 100, 1,000, 3,000 and 10,000 of the
30,490 M5 series, 10 draws per size. The last point (30,490) is the full-M5 runs of the
pooled 20-run tree.

* solid   -- a global model scored on its OWN subset (the series it was trained on)
* dotted  -- the same model scored on the ENTIRE M5 (unseen series get the mean embedding)
* dashed  -- a local model scored on the same subsets: its per-series Level-12 scores
             (cache/per_series/) restricted to the subset's rows, so it needs no new run

Points: mean over the draws (20 runs at 30,490), whiskers min-max. Metrics on the
non-smooth subset (= every M5 series), as everywhere else in the paper.

    python rebuttal/subsets_curves.py --pooled <pooled tree>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "rebuttal"))
import model_comparison as mc  # noqa: E402
import plot_style  # noqa: E402
from dataloader import subset_rows  # noqa: E402
from quantile_curves import MODEL_COLOURS, apply_yscale  # noqa: E402
from local_global_curves import LOCAL_DASH  # noqa: E402

SUBSET = 'non-smooth'
QLEVELS = [0.5, 0.8, 0.9, 0.95, 0.99]
METRICS = ['RMSSE'] + [f'sQL_q{q}' for q in QLEVELS]
TITLES = {'RMSSE': 'RMSSE', **{f'sQL_q{q}': f'sQL at {q}' for q in QLEVELS}}
GLOBALS = [('deepAR', 'negbin'), ('tide', 'tweedie')]
N_M5 = 30490


def scores(m):
    q = m['quantile_loss_scaled_in_sample'][SUBSET]
    return {'RMSSE': m['rmsse'][SUBSET], **{f'sQL_q{l}': q[f'q{l}'] for l in QLEVELS}}


def global_rows(root, pooled):
    rows = []
    for d in glob.glob(os.path.join(root, "*")):
        if not os.path.exists(os.path.join(d, "metrics_full.json")):
            continue                                        # failed or unevaluated cell
        e = json.load(open(os.path.join(d, "experiment.json")))
        for where in ['subset', 'full']:
            m = json.load(open(os.path.join(d, f"metrics_{where}.json")))
            rows.append({'model': e['model'], 'head': e['distribution_head'], 'size': e['subset_size'],
                         'draw': e['subset_draw'], 'eval': where, **scores(m)})
    runs = mc.run_table(path=pooled)
    for model, head in GLOBALS:
        g = runs[(runs.dataset == 'M5') & (runs.model == model) & (runs.distribution_head == head)]
        for r in g.itertuples():
            m = json.load(open(os.path.join(pooled, r.folder, "metrics.json")))
            for where in ['subset', 'full']:                # own subset = entire M5 here
                rows.append({'model': model, 'head': head, 'size': N_M5, 'draw': r.seed,
                             'eval': where, **scores(m)})
    return pd.DataFrame(rows)


def local_rows(pooled, sizes, draws):
    runs = mc.run_table(path=pooled)
    loc = mc.local_run_table(runs)
    rows = []
    for r in loc[loc.dataset == 'M5'].itertuples():
        z = np.load(os.path.join(mc.cache_path(), r.folder + ".npz"))
        for size in sizes:
            for draw in (draws if size < N_M5 else [0]):
                idx = subset_rows(N_M5, int(size), int(draw)) if size < N_M5 else slice(None)
                rows.append({'model': r.model, 'size': size, 'draw': draw,
                             **{k: float(z[k][idx].mean()) for k in METRICS}})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.path.join(REPO, "trained_models_subsets"))
    p.add_argument("--pooled", required=True)
    p.add_argument("--out", default=os.path.join(REPO, "figures", "subsets"))
    args = p.parse_args()
    F = plot_style.apply()
    os.makedirs(args.out, exist_ok=True)

    g = global_rows(args.root, args.pooled)
    sizes = sorted(g['size'].unique())
    os.chdir(os.path.join(REPO, "src"))
    l = local_rows(args.pooled, sizes, sorted(g.loc[g['size'] < N_M5, 'draw'].unique()))
    os.chdir(REPO)
    print("cells per (model, size):")
    print(g[g['eval'] == 'subset'].groupby(['model', 'size']).size().unstack())

    REF = 'tweedieGP'
    ref_sub = l[l.model == REF].set_index(['size', 'draw'])[METRICS]
    ref_full = ref_sub.loc[(N_M5, 0)]

    def paired(df, own):
        """Divide by TweedieGP on the same series: the same subset and draw (own subset, local
        models) or the entire M5 (global models scored on all of it)."""
        out = df.copy()
        for i, r in df.iterrows():
            if not own:
                ref = ref_full
            elif r['size'] == N_M5:
                ref = ref_full
            else:
                ref = ref_sub.loc[(r['size'], r['draw'])]
            out.loc[i, METRICS] = r[METRICS].astype(float).values / ref.values
        return out

    g_rel = pd.concat([paired(g[g['eval'] == 'subset'], True), paired(g[g['eval'] == 'full'], False)])
    l_rel = paired(l, True)
    for rel, gg, ll in [(False, g, l), (True, g_rel, l_rel)]:
        gs = gg.groupby(['model', 'eval', 'size'])[METRICS].agg(['mean', 'min', 'max'])
        ls = ll.groupby(['model', 'size'])[METRICS].agg(['mean', 'min', 'max'])
        tag = "_vs_tweediegp" if rel else ""
        gs.to_csv(os.path.join(args.out, f"subsets_global{tag}.csv"))
        ls.to_csv(os.path.join(args.out, f"subsets_local{tag}.csv"))
        models = [m for m in mc.LOCAL_MODELS if not (rel and m == REF)]
        lines = [(mc.label(m), ls.loc[m], mc.LOCAL_COLOURS[m], LOCAL_DASH, 'o') for m in models]
        for model, head in GLOBALS:
            c = MODEL_COLOURS[model]
            lines.append((f"{mc.label(model, head)} (own subset)", gs.loc[(model, 'subset')], c, '-', 'o'))
            lines.append((f"{mc.label(model, head)} (entire M5)", gs.loc[(model, 'full')], c, ':', 's'))
        figure(lines, sizes, rel, F, os.path.join(args.out, f"subsets{tag}.pdf"))
        pd.set_option('display.width', 220)
        for metric in ['RMSSE', 'sQL_q0.5', 'sQL_q0.9', 'sQL_q0.99']:
            t = pd.concat({n: s.reindex(sizes)[(metric, 'mean')] for n, s, *_ in lines}, axis=1).T
            print(f"\n{metric}{' / TweedieGP' if rel else ''} (mean over draws)\n{t.round(3).to_string()}")


def figure(lines, sizes, rel, F, out):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10.5), sharex=True)
    x = np.array(sizes, dtype=float)
    shift = np.exp(np.linspace(-0.09, 0.09, len(lines)))     # dodge on the log x-axis
    for ax, metric in zip(axes.flat, METRICS):
        for (name, s, colour, ls_, mk), k in zip(lines, shift):
            s = s.reindex(sizes)
            mean, lo, hi = (s[(metric, a)].values for a in ['mean', 'min', 'max'])
            ax.plot(x * k, mean, color=colour, linestyle=ls_, linewidth=2, marker=mk, markersize=5, zorder=3)
            err = np.clip(np.vstack([mean - lo, hi - mean]), 0, None)
            ax.errorbar(x * k, mean, yerr=err, color=colour, linewidth=0, elinewidth=1.2, capsize=3, zorder=3)
        if rel:
            ax.axhline(1, color='0.3', linewidth=1.2, zorder=2)
        ax.set_xscale('log')
        apply_yscale(ax)
        ax.set_xlim(x[0] / 1.6, x[-1] * 1.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n / 1000:g}k" if n >= 1000 else f"{int(n)}" for n in sizes[:-1]] + ["all"])
        ax.minorticks_off()
        ax.set_title(TITLES[metric], fontsize=F['title'])
        ax.tick_params(labelsize=F['tick'])
    for ax in axes[:, 0]:
        ax.set_ylabel("score / TweedieGP" if rel else "score", fontsize=F['label'])
    for ax in axes[1]:
        ax.set_xlabel("M5 series in the training set", fontsize=F['label'])
    handles = [Line2D([0], [0], color=c, linestyle=s_, linewidth=3) for _, _, c, s_, _ in lines]
    fig.legend(handles, [n for n, *_ in lines], loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 0.0), frameon=True, fontsize=F['legend'])
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
