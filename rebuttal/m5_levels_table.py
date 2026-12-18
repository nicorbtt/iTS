"""The M5 competition table (wRMSSE, wSPL) at three levels of the M5 hierarchy (Appendix D).

One super-column per level: Level 12 (item x store, 30,490 series), Level 11 (item x
state, 9,147) and Level 10 (item, 3,049); see data/m5_levels.py for the aggregation and
the weights of each level.

Sources -- global runs count only if they forecast from a context that ends before the
test period (`test_context: valid`) and were run with the protocol of rebuttal/replicas.py:
one-shot models at 50000 paths, autoregressive ones at 2000, LightGBM without
--lgbm_legacy.

* global models, Level 12:     `--replicas` (rebuttal/replicas.py, cluster/jobs/replicas_*_m5.slurm)
* global models, Levels 11-10: `--m5levels` (cluster/jobs/m5levels_{gpu,lgbm,lgbm_tweedie}.slurm);
                                a cell with fewer than ten usable runs (failed or NaN seeds)
                                is topped up to ten from `--m5levels_replicas`, lowest seeds
                                first, if that tree exists
* local models, Level 12:      `--locals_l12`, the newest run of each model (src/local.py)
* local models, Levels 11-10:  `--m5levels` (cluster/jobs/m5levels_local.slurm)

local.py's MW is the weekly-season one at every level. A global cell is the mean over the
seeds available, with the number of seeds as a superscript when it is not ten; a cell with
no usable run is a dash. wSPL is the mean over the nine quantile levels of the M5
uncertainty track. In each column the best local and the best global value are in bold,
and every global value better than the best local one is underlined. Transformer and
Informer are left out.

Only experiment.json and metrics*.json are read, so fetching those is enough, e.g.

    cluster/fetch.sh trained_models_m5levels '*M5*'
    cluster/fetch.sh trained_models_replicas '*M5*'
    python rebuttal/m5_levels_table.py --lightgbm      # writes rebuttal/m5_levels_table.tex
"""
import argparse
import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEVELS = [('M5', 'Level~12', '30,490'), ('M5_L11', 'Level~11', '9,147'),
          ('M5_L10', 'Level~10', '3,049')]
LOCALS = [('ISQ', 'ISQ'), ('iETS', 'iETS'), ('gasNB', 'GAS-NB'), ('tweedieGP', 'TweedieGP'),
          ('MW', 'MW')]
GLOBALS = [('feedforward', 'FNN'), ('dlinear', 'DLinear'), ('tide', 'TiDE'),
           ('deepAR', 'DeepAR'), ('patchTST', 'PatchTST'), ('autoformer', 'Autoformer')]
LGBM = [('lightgbm', 'LightGBM')]
HEADS = [('negbin', 'NegBin'), ('hsnb', 'HSNB'), ('tweedie', 'Tweedie')]
AR = {'deepAR', 'transformer', 'informer', 'autoformer'}
ONE_SHOT = {'patchTST', 'tide', 'feedforward', 'dlinear'}
METRICS = [('wrmsse', 'wRMSSE'), ('wspl_m5_mean', 'wSPL')]
N_SEEDS = 10


def load(folder):
    """experiment.json and the metrics (metrics_m5w.json filling what metrics.json lacks)."""
    try:
        with open(os.path.join(folder, "experiment.json")) as f:
            info = json.load(f)
        with open(os.path.join(folder, "metrics.json")) as f:
            m = json.load(f)
    except (OSError, ValueError):
        return None, None
    m5w = os.path.join(folder, "metrics_m5w.json")
    if os.path.exists(m5w):
        with open(m5w) as f:
            for k, v in json.load(f).items():
                m.setdefault(k, v)
    return info, m


def usable_global(info):
    """Scored without the test actuals in the context, and run with the replica protocol."""
    if info.get('test_context') != 'valid':
        return False
    model = info.get('model')
    if model in AR:
        return info.get('num_parallel_samples') == 2000
    if model in ONE_SHOT:
        return info.get('one_shot_samples') == 50000
    if model == 'lightgbm':
        return info.get('lgbm_legacy') is False
    return False


def scores(m):
    return {k: m.get(k, {}).get('all', np.nan) for k, _ in METRICS}


def collect(args):
    """{(dataset, model, head): [scores of each seed]}; head is None for local models."""
    out = {}
    # global models: newest usable run per (dataset, model, head, seed)
    seen = {}
    for root, datasets in ((args.replicas, {'M5'}), (args.m5levels, {'M5_L11', 'M5_L10'})):
        for folder in sorted(glob.glob(os.path.join(root, "*"))):     # sorted: newest last
            info, m = load(folder)
            if info is None or info.get('dataset') not in datasets or not usable_global(info):
                continue
            key = (info['dataset'], info['model'], info['distribution_head'], info.get('seed'))
            seen[key] = scores(m)
    for (d, mod, head, _), s in seen.items():
        if all(np.isfinite(v) for v in s.values()):
            out.setdefault((d, mod, head), []).append(s)
    # a level cell with fewer than N_SEEDS usable first-round runs (failed or NaN seeds) is
    # topped up from the replica tree, lowest seeds first
    extra = {}
    for folder in sorted(glob.glob(os.path.join(args.m5levels_replicas, "*"))):
        info, m = load(folder)
        if info is None or info.get('dataset') not in {'M5_L11', 'M5_L10'} or not usable_global(info):
            continue
        s = scores(m)
        if all(np.isfinite(v) for v in s.values()):
            key = (info['dataset'], info['model'], info['distribution_head'])
            extra.setdefault(key, {})[info.get('seed')] = s
    for key, by_seed in extra.items():
        runs = out.setdefault(key, [])
        for seed in sorted(by_seed):
            if len(runs) >= N_SEEDS:
                break
            runs.append(by_seed[seed])
    out = {k: v for k, v in out.items() if v}
    # local models: one deterministic run per data set, the newest (by the date that ends
    # the folder name: sorting the names would put MW__ after the weekly MW-s7__ of older
    # trees, which is the run the paper reports)
    for root, datasets in ((args.locals_l12, {'M5'}), (args.m5levels, {'M5_L11', 'M5_L10'})):
        for model, _ in LOCALS:
            tags = [model, 'MW-s7'] if model == 'MW' else [model]
            for d in datasets:
                folders = sorted((f for t in tags for f in glob.glob(os.path.join(root, f"{t}__{d}__*"))),
                                 key=lambda f: os.path.basename(f).rsplit('__', 1)[-1])
                for folder in reversed(folders):
                    info, m = load(folder)
                    if info is not None:
                        out[(d, model, None)] = [scores(m)]
                        break
    return out


def cell(runs, metric):
    v = np.array([r[metric] for r in runs or []], dtype=float)
    v = v[~np.isnan(v)]
    return v


def fmt(v, bold, local, under=False):
    if v.size == 0:
        return '--'
    mean = f"{v.mean():.3f}"
    if under:
        mean = rf"\underline{{{mean}}}"
    if bold:
        mean = rf"\textbf{{{mean}}}"
    if local or v.size == N_SEEDS:
        return mean
    # the mean only; the number of seeds as a superscript when it is not ten
    return mean + rf"$^{{{v.size}}}$"


def table(data, with_lgbm):
    globals_ = GLOBALS + (LGBM if with_lgbm else [])
    # (model, head, model label, head label, local?)
    rows = [(m, None, name, None, True) for m, name in LOCALS]
    rows += [(m, h, name, hname, False) for m, name in globals_ for h, hname in HEADS]
    cols = [(d, k) for d, _, _ in LEVELS for k, _ in METRICS]
    n_cols = 3 + len(cols)

    # best (lowest) mean per column among the locals and among the globals, on the rounded
    # value so that ties are all bold
    best = {}
    for c in cols:
        for group in (True, False):
            means = [round(cell(data.get((c[0], m, h)), c[1]).mean(), 3)
                     for m, h, _, _, loc in rows
                     if loc == group and cell(data.get((c[0], m, h)), c[1]).size]
            best[c, group] = min(means) if means else None

    n_loc, n_glob = len(LOCALS), len(rows) - len(LOCALS)
    lines = [
        r"\begin{table*}[tb]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Measures of the M5 competition at three levels of the M5 hierarchy: "
        r"Level~12 (item $\times$ store, 30,490 series), Level~11 (item $\times$ state, "
        r"9,147 series) and Level~10 (item, 3,049 series). Each level is scored with its own "
        r"competition weights. wRMSSE: weighted RMSSE of the mean forecast; wSPL: weighted "
        r"scaled pinball loss over the nine quantile levels of the uncertainty track. For "
        r"global models, mean over ten seeds (a superscript gives the number of seeds when "
        r"it is not ten). In each column the best local and the best "
        r"global value are in bold, and the global values better than the best local one "
        r"are underlined; lower is better.}",
        r"\label{tab:m5-competition-levels}",
        # group | model (over its heads, for the global models) | head | measures
        r"\begin{tabular}{cll" + "rr" * len(LEVELS) + "}",
        r"\toprule",
        "& & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{name}}}" for _, name, _ in LEVELS) + r" \\",
        " ".join(rf"\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(LEVELS))),
        r"& \multicolumn{2}{l}{Model} & " + " & ".join(lab for _ in LEVELS for _, lab in METRICS) + r" \\",
        r"\midrule",
        rf"\multirow{{{n_loc}}}{{*}}{{\rotatebox[origin=c]{{90}}{{\emph{{Local}}}}}}",
    ]
    for i, (m, h, name, hname, local) in enumerate(rows):
        if i == n_loc:
            lines += [r"\midrule",
                      rf"\multirow{{{n_glob}}}{{*}}{{\rotatebox[origin=c]{{90}}{{\emph{{Global}}}}}}"]
        first_head = not local and h == HEADS[0][0]
        if first_head and i > n_loc:
            lines.append(rf"\cmidrule(l){{2-{n_cols}}}")
        if local:
            label = rf"\multicolumn{{2}}{{l}}{{{name}}}"
        elif first_head:
            label = rf"\multirow{{{len(HEADS)}}}{{*}}{{{name}}} & {hname}"
        else:
            label = f"& {hname}"
        vals = []
        for c in cols:
            v = cell(data.get((c[0], m, h)), c[1])
            r = round(v.mean(), 3) if v.size else None
            bold = r is not None and r == best[c, local]
            under = (not local and r is not None and best[c, True] is not None
                     and r < best[c, True])
            vals.append(fmt(v, bold, local, under))
        lines.append(f"  & {label} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def coverage(data, with_lgbm):
    """How many seeds each global cell has, per level: what is still missing."""
    globals_ = GLOBALS + (LGBM if with_lgbm else [])
    out = []
    for d, name, _ in LEVELS:
        n = {f"{m}/{h}": len(data.get((d, m, h), [])) for m, _ in globals_ for h, _ in HEADS}
        missing = {k: v for k, v in n.items() if v < N_SEEDS}
        loc = [m for m, _ in LOCALS if (d, m, None) not in data]
        out.append(f"{d}: {sum(n.values())}/{N_SEEDS * len(n)} global runs"
                   + (f"; incomplete: {', '.join(f'{k}={v}' for k, v in missing.items())}" if missing else "")
                   + (f"; local missing: {', '.join(loc)}" if loc else ""))
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--replicas', default=os.path.join(REPO, "trained_models_replicas"))
    p.add_argument('--m5levels', default=os.path.join(REPO, "trained_models_m5levels"))
    p.add_argument('--m5levels_replicas', default=os.path.join(REPO, "trained_models_m5levels_replicas"),
                   help='tops up level cells with fewer than ten usable first-round runs')
    p.add_argument('--locals_l12', default=os.path.join(REPO, "trained_models"),
                   help='the Level-12 runs of the local models (src/local.py --dataset_name M5)')
    p.add_argument('--lightgbm', action='store_true', help='add the LightGBM rows')
    p.add_argument('--out', default=os.path.join(REPO, "rebuttal", "m5_levels_table.tex"))
    args = p.parse_args()

    data = collect(args)
    cov = coverage(data, args.lightgbm)
    print(cov)
    header = ("% Generated by rebuttal/m5_levels_table.py. Requires \\usepackage{booktabs,multirow,graphicx}.\n"
              "% Coverage when generated:\n" + "\n".join("%   " + l for l in cov.splitlines()) + "\n\n")
    with open(args.out, "w") as f:
        f.write(header + table(data, args.lightgbm) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
