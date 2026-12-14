"""Are the replicated deep-model runs consistent with the paper's?

Both trees hold the same design -- 8 deep global models x 3 distribution heads x 5 data
sets x seeds 0-9 -- run with the same protocol. What differs, by construction:

* GPU non-determinism: the same seed does not reproduce the same run, so runs are not
  compared one by one; each cell is compared as two samples of 10 seeds.
* One-shot models (patchTST, tide, feedforward, dlinear) draw 50000 paths in the replicas
  against 10000 in the paper. That lowers the Monte Carlo error of the quantiles, mostly
  at q0.99, and can only move their losses down slightly. These rows are flagged.
* Autoregressive models draw 2000 paths in both (global.py --ar_samples); this is
  checked, not assumed.

For each (data set, model, head, metric) the report gives both means and standard
deviations, the difference in % and in units of the pooled seed sd, and Welch's t-test
with Holm's correction within each (data set, metric) block. It then asks whether the
paper's conclusions survive: the ranking of the model x head combinations per data set
and metric (Kendall's tau), the winner, and the top three.

The metric is the one behind the paper's tables: the in-sample-scaled quantile loss and
the RMSSE on the non-smooth subset; on M5 also wRMSSE and wSPL.

    python rebuttal/replica_consistency.py --paper_root trained_models \\
        --replica_root trained_models_replicas --out rebuttal/results/replica_consistency
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np

DL = ['tide', 'dlinear', 'feedforward', 'deepAR', 'patchTST',
      'autoformer', 'transformer', 'informer']
ONE_SHOT = {'patchTST', 'tide', 'feedforward', 'dlinear'}
AUTOREGRESSIVE = {'deepAR', 'transformer', 'informer', 'autoformer'}
DATASETS = ['Auto', 'carparts', 'RAF', 'UCI', 'M5']
HEADS = ['negbin', 'hsnb', 'tweedie']
QLEVELS = ['q0.5', 'q0.8', 'q0.9', 'q0.95', 'q0.99']
SUBSET = 'non-smooth'
NAMES = {'feedforward': 'FNN', 'dlinear': 'DLinear', 'deepAR': 'DeepAR', 'tide': 'TiDE',
         'patchTST': 'PatchTST', 'autoformer': 'Autoformer', 'transformer': 'Transformer',
         'informer': 'Informer', 'negbin': 'NegBin', 'hsnb': 'HSNB', 'tweedie': 'Tweedie'}


# --------------------------------------------------------------------------------
# Student-t tail without scipy (scipy does not load in every environment we use)
# --------------------------------------------------------------------------------

def _betacf(a, b, x, itmax=300, eps=3e-14):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def welch(x, y):
    """Two-sided Welch t-test p-value."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(y) < 2:
        return float('nan')
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    if vx + vy == 0:
        return 1.0 if x.mean() == y.mean() else 0.0
    t = (x.mean() - y.mean()) / math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    return _betainc(df / 2, 0.5, df / (df + t * t))


def holm(ps):
    ps = np.asarray(ps, float); out = np.full(len(ps), np.nan)
    ok = ~np.isnan(ps); idx = np.argsort(np.where(ok, ps, np.inf)); m = int(ok.sum())
    running = 0.0
    for rank, i in enumerate(idx[:m]):
        running = max(running, min(1.0, (m - rank) * ps[i])); out[i] = running
    return out


def kendall_tau(a, b):
    n = len(a); conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            conc += s > 0; disc += s < 0
    return (conc - disc) / max(conc + disc, 1)


# --------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------

def m5_weighted(metrics, extra):
    """wRMSSE and wSPL (mean over the paper's levels) on the subset, wherever stored."""
    out = {}
    for src in (metrics, extra or {}):
        if 'wrmsse' in src and SUBSET in src['wrmsse']:
            out.setdefault('wRMSSE', src['wrmsse'][SUBSET])
        for key in ('wspl_mean', 'wspl'):
            if key in src and SUBSET in src[key]:
                v = src[key][SUBSET]
                out.setdefault('wSPL', float(np.mean(list(v.values()))) if isinstance(v, dict) else v)
    return out


def load(root):
    runs, budget = [], defaultdict(set)
    for folder in sorted(os.listdir(root)):
        p = os.path.join(root, folder)
        if not os.path.exists(os.path.join(p, 'metrics.json')):
            continue
        try:
            e = json.load(open(os.path.join(p, 'experiment.json')))
            m = json.load(open(os.path.join(p, 'metrics.json')))
        except (OSError, ValueError):
            continue
        if e.get('model') not in DL or e.get('dataset') not in DATASETS or e.get('tag'):
            continue
        row = {'dataset': e['dataset'], 'model': e['model'], 'head': e['distribution_head'],
               'seed': e.get('seed')}
        try:
            sq = m['quantile_loss_scaled_in_sample'][SUBSET]
            for q in QLEVELS:
                row[f'sQL {q}'] = sq[q]
            row['sQL mean'] = float(np.mean([sq[q] for q in QLEVELS]))
            row['RMSSE'] = m['rmsse'][SUBSET]
        except KeyError:
            continue
        if e['dataset'] == 'M5':
            extra = None
            if os.path.exists(os.path.join(p, 'metrics_m5w.json')):
                extra = json.load(open(os.path.join(p, 'metrics_m5w.json')))
            row.update(m5_weighted(m, extra))
        if e['model'] in AUTOREGRESSIVE:
            budget[e['model']].add(e.get('num_parallel_samples'))
        else:
            budget[e['model']].add(e.get('one_shot_samples') or 10000)
        runs.append(row)
    return runs, budget


# --------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--paper_root', default='trained_models')
    ap.add_argument('--replica_root', default='trained_models_replicas')
    ap.add_argument('--out', default='rebuttal/results/replica_consistency')
    ap.add_argument('--alpha', type=float, default=0.05)
    args = ap.parse_args()

    paper, b_paper = load(args.paper_root)
    rep, b_rep = load(args.replica_root)
    print("sample budget per model -- paper:", {k: sorted(v, key=str) for k, v in b_paper.items()})
    print("                         replicas:", {k: sorted(v, key=str) for k, v in b_rep.items()})

    metrics = ['sQL ' + q for q in QLEVELS] + ['sQL mean', 'RMSSE', 'wRMSSE', 'wSPL']
    group = lambda runs: {k: v for k, v in _group(runs).items()}

    def _group(runs):
        g = defaultdict(lambda: defaultdict(list))
        for r in runs:
            for met in metrics:
                if met in r and r[met] is not None and np.isfinite(r[met]):
                    g[(r['dataset'], r['model'], r['head'])][met].append(r[met])
        return g

    gp, gr = _group(paper), _group(rep)
    rows = []
    for cell in sorted(set(gp) | set(gr)):
        for met in metrics:
            x, y = gp.get(cell, {}).get(met, []), gr.get(cell, {}).get(met, [])
            if not x or not y:
                continue
            x, y = np.asarray(x), np.asarray(y)
            sd = math.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2) if len(x) > 1 and len(y) > 1 else float('nan')
            d = y.mean() - x.mean()
            rows.append({'dataset': cell[0], 'model': cell[1], 'head': cell[2], 'metric': met,
                         'n_paper': len(x), 'n_rep': len(y),
                         'paper_mean': x.mean(), 'paper_sd': x.std(ddof=1) if len(x) > 1 else float('nan'),
                         'rep_mean': y.mean(), 'rep_sd': y.std(ddof=1) if len(y) > 1 else float('nan'),
                         'diff_pct': 100 * d / x.mean() if x.mean() else float('nan'),
                         'diff_sd': d / sd if sd and np.isfinite(sd) and sd > 0 else float('nan'),
                         'p': welch(x, y), 'one_shot': cell[1] in ONE_SHOT})
    # Holm within each (dataset, metric) block
    blocks = defaultdict(list)
    for i, r in enumerate(rows):
        blocks[(r['dataset'], r['metric'])].append(i)
    for idx in blocks.values():
        for i, ph in zip(idx, holm([rows[i]['p'] for i in idx])):
            rows[i]['p_holm'] = ph
            rows[i]['significant'] = bool(ph < args.alpha)

    os.makedirs(args.out, exist_ok=True)
    cols = ['dataset', 'model', 'head', 'metric', 'n_paper', 'n_rep', 'paper_mean', 'paper_sd',
            'rep_mean', 'rep_sd', 'diff_pct', 'diff_sd', 'p', 'p_holm', 'significant', 'one_shot']
    with open(os.path.join(args.out, 'cells.csv'), 'w') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join(str(r.get(c, '')) for c in cols) + '\n')

    # ---- ranking agreement per (dataset, metric) over complete combos ----
    rank_rows = []
    for ds in DATASETS:
        for met in metrics:
            combos = [(m, h) for m in DL for h in HEADS
                      if gp.get((ds, m, h), {}).get(met) and gr.get((ds, m, h), {}).get(met)]
            if len(combos) < 3:
                continue
            a = [np.mean(gp[(ds,) + c][met]) for c in combos]
            b = [np.mean(gr[(ds,) + c][met]) for c in combos]
            ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
            top_a = [combos[i] for i in np.argsort(a)[:3]]; top_b = [combos[i] for i in np.argsort(b)[:3]]
            rank_rows.append({'dataset': ds, 'metric': met, 'n_combos': len(combos),
                              'tau': kendall_tau(list(ra), list(rb)),
                              'best_paper': top_a[0], 'best_rep': top_b[0],
                              'same_best': top_a[0] == top_b[0],
                              'top3_overlap': len(set(top_a) & set(top_b))})

    # ---- report ----
    lab = lambda m, h: f"{NAMES[m]}-{NAMES[h]}"
    lines = ["# Replicas vs paper: deep global models", "",
             f"paper runs: {len(paper)}, replica runs: {len(rep)}, compared cells x metrics: {len(rows)}", ""]
    lines += ["## Sample budgets", "",
              "| model | paper | replicas |", "|---|---|---|"]
    for m in DL:
        lines.append(f"| {NAMES[m]} | {sorted(b_paper.get(m, []), key=str)} | {sorted(b_rep.get(m, []), key=str)} |")
    lines += ["", "## Differences (replica - paper), by data set and metric", "",
              "Median |difference| in % and in seed sds; cells significant after Holm (alpha "
              f"{args.alpha}) out of compared.", "",
              "| data set | metric | median abs diff % | median abs diff (sd) | significant |", "|---|---|---|---|---|"]
    for (ds, met), idx in sorted(blocks.items(), key=lambda k: (DATASETS.index(k[0][0]), metrics.index(k[0][1]))):
        dp = [abs(rows[i]['diff_pct']) for i in idx if np.isfinite(rows[i]['diff_pct'])]
        dz = [abs(rows[i]['diff_sd']) for i in idx if np.isfinite(rows[i]['diff_sd'])]
        ns = sum(rows[i]['significant'] for i in idx)
        lines.append(f"| {ds} | {met} | {np.median(dp):.2f} | {np.median(dz):.2f} | {ns}/{len(idx)} |")
    lines += ["", "## Ranking of model x head combinations", "",
              "| data set | metric | combos | Kendall tau | best (paper) | best (replicas) | top-3 overlap |",
              "|---|---|---|---|---|---|---|"]
    for r in rank_rows:
        lines.append(f"| {r['dataset']} | {r['metric']} | {r['n_combos']} | {r['tau']:.2f} | "
                     f"{lab(*r['best_paper'])} | {lab(*r['best_rep'])} | {r['top3_overlap']}/3 |")
    sig = sorted((r for r in rows if r['significant']), key=lambda r: -abs(r['diff_sd']))
    lines += ["", f"## Significant cells ({len(sig)})", "",
              "| data set | model | head | metric | paper | replicas | diff % | diff (sd) | one-shot |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in sig[:60]:
        lines.append(f"| {r['dataset']} | {NAMES[r['model']]} | {NAMES[r['head']]} | {r['metric']} | "
                     f"{r['paper_mean']:.4f} ± {r['paper_sd']:.4f} | {r['rep_mean']:.4f} ± {r['rep_sd']:.4f} | "
                     f"{r['diff_pct']:+.2f} | {r['diff_sd']:+.2f} | {'yes' if r['one_shot'] else ''} |")
    open(os.path.join(args.out, 'report.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines[:60]))
    print(f"\nwritten {args.out}/report.md and cells.csv")


if __name__ == "__main__":
    main()
