"""Best local and global models on the three levels of the M5 hierarchy (Appendix D).

The figure version of rebuttal/m5_levels_table.py, in the style of the best-local/global
figure of rebuttal/local_global_curves.py: one panel per level (Level 12, 11 and 10), the
scaled quantile loss at the five quantile levels and the RMSSE, on the non-smooth series.
Global models are the mean over their seeds with min-max whiskers; local models have one
run. The runs are selected as in m5_levels_table.py, from metrics.json alone.

    python rebuttal/m5_levels_curves.py          # figures/quantile_curves/m5_levels_best_local_global.{png,pdf}
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, 'src'), os.path.join(REPO, 'rebuttal')]
import model_comparison as mc  # noqa: E402
import plot_style  # noqa: E402
import quantile_curves as qc  # noqa: E402
FS = plot_style.sizes()

LEVELS = [('M5', 'L12: 30,490 series'), ('M5_L11', 'L11: 9,147 series'),
          ('M5_L10', 'L10: 3,049 series')]
LOCALS = ['tweedieGP', 'iETS', 'MW']
GLOBALS = [('tide', 'tweedie'), ('deepAR', 'negbin')]
Q = qc.QKEYS
SUB = 'non-smooth'
AR = {'deepAR', 'transformer', 'informer', 'autoformer'}


def scores(m):
    s = m['quantile_loss_scaled_in_sample'][SUB]
    return [m['rmsse'][SUB]] + [s[q] for q in Q]


def ok(info):
    if info.get('test_context') != 'valid':
        return False
    if info['model'] in AR:
        return info.get('num_parallel_samples') == 2000
    return info.get('one_shot_samples') == 50000


def collect(replicas, m5levels, locals_l12):
    """{(dataset, label): [score vector of each run]}."""
    runs = {}
    for root, ds in ((replicas, {'M5'}), (m5levels, {'M5_L11', 'M5_L10'})):
        seen = {}                                 # newest run per seed: sorted, newest last
        for d in sorted(glob.glob(f'{root}/*')):
            try:
                info = json.load(open(f'{d}/experiment.json'))
                m = json.load(open(f'{d}/metrics.json'))
            except (OSError, ValueError):
                continue
            key = (info.get('model'), info.get('distribution_head'))
            if info.get('dataset') in ds and key in GLOBALS and ok(info):
                seen[(info['dataset'], key, info['seed'])] = scores(m)
        for (dset, (mod, h), _), v in seen.items():
            runs.setdefault((dset, mc.label(mod, h)), []).append(v)
    for dset in ('M5', 'M5_L11', 'M5_L10'):
        root = locals_l12 if dset == 'M5' else m5levels
        for mod in LOCALS:
            # the newest run, by the date that ends the folder name
            f = sorted((d for d in glob.glob(f'{root}/{mod}__{dset}__*')
                        if os.path.exists(f'{d}/metrics.json')),
                       key=lambda d: os.path.basename(d).rsplit('__', 1)[-1])
            if not f:
                raise SystemExit(f"no {mod} run on {dset} under {root}")
            runs[(dset, mc.label(mod))] = [scores(json.load(open(f'{f[-1]}/metrics.json')))]
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--replicas', default=os.path.join(REPO, "trained_models_replicas"),
                   help='the global runs on Level 12')
    p.add_argument('--m5levels', default=os.path.join(REPO, "trained_models_m5levels"),
                   help='the global and local runs on Levels 11 and 10')
    p.add_argument('--locals_l12', default=os.path.join(REPO, "trained_models"),
                   help='the local runs on Level 12')
    p.add_argument('--out', default=os.path.join(REPO, 'figures', 'quantile_curves',
                                                 'm5_levels_best_local_global.png'))
    args = p.parse_args()
    runs = collect(args.replicas, args.m5levels, args.locals_l12)
    OUT = args.out
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)

    lines = [mc.label(m) for m in LOCALS] + [mc.label(m, h) for m, h in GLOBALS]
    colours = {mc.label(m): mc.LOCAL_COLOURS[m] for m in LOCALS}
    colours.update({mc.label(m, h): mc.HEAD_COLOURS[h] for m, h in GLOBALS})
    local = {mc.label(m) for m in LOCALS}

    plot_style.apply()
    fig = plt.figure(figsize=(18, 5.6))
    gs = fig.add_gridspec(1, 3, wspace=0.38)
    offsets = qc.dodge(len(lines), width=0.3)
    for k, (dset, title) in enumerate(LEVELS):
        sub = gs[k].subgridspec(1, 2, width_ratios=[len(Q), 1.1], wspace=0.06)
        ax, axr = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        for line, off in zip(lines, offsets):
            v = np.array(runs[(dset, line)])
            mean, lo, hi = v.mean(0), v.min(0), v.max(0)
            dash = (0, (5, 2)) if line in local else '-'
            x = np.arange(len(Q)) + off
            ax.plot(x, mean[1:], color=colours[line], linewidth=2, linestyle=dash, zorder=3)
            ax.scatter(x, mean[1:], color=colours[line], s=40, zorder=4)
            axr.scatter([off], [mean[0]], color=colours[line], s=40, zorder=4)
            if len(v) > 1:
                for a, xx, mm, l, h in ((ax, x, mean[1:], lo[1:], hi[1:]), (axr, [off], mean[:1], lo[:1], hi[:1])):
                    a.errorbar(xx, mm, yerr=np.clip(np.vstack([mm - l, h - mm]), 0, None),
                               color=colours[line], linewidth=0, elinewidth=1.5, capsize=4, zorder=3)
        qc.style_axis(ax, title)
        qc.rmsse_axis(axr)
        if k == 0:
            ax.set_ylabel('sQL', fontsize=FS['label'])
    handles = [Line2D([0], [0], color=colours[l], linewidth=3,
                      linestyle=(0, (5, 2)) if l in local else '-') for l in lines]
    fig.legend(handles, lines, loc='upper center', ncol=len(lines), bbox_to_anchor=(0.5, -0.02),
               frameon=True, fontsize=FS['legend'])
    fig.suptitle('Best local (dashed) and global (solid) methods on the M5 hierarchy',
                 fontsize=FS['suptitle'], y=1.04)
    fig.savefig(OUT, bbox_inches='tight', dpi=110)
    fig.savefig(OUT.replace('.png', '.pdf'), bbox_inches='tight')
    for dset, _ in LEVELS:
        print(dset, {l: (len(runs[(dset, l)]), np.round(np.mean(runs[(dset, l)], 0), 3).tolist()) for l in lines})


if __name__ == "__main__":
    main()
