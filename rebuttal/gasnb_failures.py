"""How much of GAS-NB's score comes from series where its forecast explodes, and what the
MCS of the local models looks like under three treatments of those series.

GAS-NB forecasts by autoregressive sampling; on some series the latent level diverges along
the horizon and the sampled paths grow by orders of magnitude (on M5 a series with sales of
at most 5 gets a mean forecast of 4e5). A series is flagged as FAILED if the mean forecast
exceeds FACTOR times the largest value of its training history (and is above FLOOR).

Treatments, applied to GAS-NB only (the other local models are left as they are):

    original   the forecasts as they are
    zero       a failed series gets the all-zero forecast (every quantile and the mean = 0)
    isq        a failed series gets the in-sample-quantile forecast (a principled fallback)
    clip       GAS-NB's loss on every series is capped at the loss of the all-zero forecast on
               that series (UNFAIR, shown only to bound the effect: the other models are not
               capped, and the zero forecast beats every model on many intermittent series)
    winsor     the losses of ALL five local models are capped at the same value, the 99.9th
               percentile of the five models' per-series losses in that cell (a fair clip)

GAS-NB is read from `--gasnb_root`, a tree of GAS-NB runs made with
`src/local.py --model gasNB --keep_failed` (without it, local.py already applies the zero
treatment); the other local models from `--root`.

    python src/local.py --dataset_name M5 --model gasNB --keep_failed --out_root trained_models_gasnb_original
    python rebuttal/gasnb_failures.py
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import model_comparison as mc  # noqa: E402
from measures import rmsse  # noqa: E402

DATASETS = ['M5', 'UCI', 'Auto', 'carparts', 'RAF']
LOCALS = ['ISQ', 'iETS', 'gasNB', 'tweedieGP', 'MW']
QLEVELS = [0.5, 0.8, 0.9, 0.95, 0.99]
METRICS = ['RMSSE'] + [f'sQL_q{q}' for q in QLEVELS]
FACTOR, FLOOR = 10.0, 10.0


def run_dir(model, dataset, root):
    def hits(name):
        return sorted(d for d in glob.glob(os.path.join(root, f"{name}__{dataset}__*"))
                      if os.path.isdir(os.path.join(d, "forecasts")))
    # the corrected Markov Walk of the paper's runs is tagged MW-s7; use it where it exists
    if model == 'MW' and hits('MW-s7'):
        return hits('MW-s7')[0]
    return hits(model)[0]


def load_fc(d, mask):
    f = os.path.join(d, "forecasts")
    q = np.stack([np.load(os.path.join(f, f"q{l}.npy"))[mask] for l in QLEVELS], axis=2)
    return np.load(os.path.join(f, "mean_forecasts.npy"))[mask], q


def scores(actuals, insample, mean, q):
    s = {'RMSSE': rmsse(actuals, mean, insample, avg=False)}
    pin = mc.SCALERS['in_sample'](actuals, q, insample, avg=False)
    for l in QLEVELS:
        s[f'sQL_q{l}'] = np.asarray(pin[f'q{l}']).mean(axis=1)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=os.path.join(REPO, "trained_models"))
    ap.add_argument('--gasnb_root', default=os.path.join(REPO, "trained_models_gasnb_original"))
    args = ap.parse_args()
    args.root, args.gasnb_root = os.path.abspath(args.root), os.path.abspath(args.gasnb_root)
    os.chdir(os.path.join(REPO, "src"))
    summary, mcs_rows, summary_w = [], [], []
    for ds in DATASETS:
        ctx = mc.dataset_context(ds)
        mask = ctx['mask']
        act, ins = ctx['actuals'][mask], ctx['insample'][mask]
        fcs = {m: load_fc(run_dir(m, ds, args.gasnb_root if m == 'gasNB' else args.root), mask)
               for m in LOCALS}
        g_mean, g_q = fcs['gasNB']
        cap = np.maximum(ins.max(axis=1) * FACTOR, FLOOR)
        failed = g_mean.max(axis=1) > cap
        base = {m: scores(act, ins, *fcs[m]) for m in LOCALS}

        zero_mean, zero_q = np.zeros_like(g_mean), np.zeros_like(g_q)
        zero = scores(act, ins, zero_mean, zero_q)
        variants = {'original': base['gasNB']}
        m2, q2 = g_mean.copy(), g_q.copy(); m2[failed], q2[failed] = 0, 0
        variants['zero'] = scores(act, ins, m2, q2)
        m3, q3 = g_mean.copy(), g_q.copy(); m3[failed], q3[failed] = fcs['ISQ'][0][failed], fcs['ISQ'][1][failed]
        variants['isq'] = scores(act, ins, m3, q3)
        variants['clip'] = {k: np.minimum(v, zero[k]) for k, v in base['gasNB'].items()}

        n = len(act)
        print(f"\n== {ds}: {failed.sum()} of {n} series flagged as failed ({100 * failed.mean():.2f}%)")
        for k in METRICS:
            contrib = base['gasNB'][k][failed].sum() / n
            summary.append({'dataset': ds, 'metric': k, 'failed': int(failed.sum()), 'n': n,
                            'share_of_mean_from_failed': contrib / base['gasNB'][k].mean(),
                            **{v: variants[v][k].mean() for v in variants},
                            'best_other_local': min(base[m][k].mean() for m in LOCALS if m != 'gasNB')})
        for v, gs in list(variants.items()) + [('winsor', None)]:
            for k in METRICS:
                if v == 'winsor':
                    c = np.percentile(np.concatenate([base[m][k] for m in LOCALS]), 99.9)
                    cols = {mc.label(m): np.minimum(base[m][k], c) for m in LOCALS}
                    summary_w.append({'dataset': ds, 'metric': k, 'cap': c,
                                      **{mc.label(m): cols[mc.label(m)].mean() for m in LOCALS}})
                else:
                    cols = {mc.label(m): (gs[k] if m == 'gasNB' else base[m][k]) for m in LOCALS}
                res = mc.bootstrap_mcs(pd.DataFrame(cols), alpha=0.05, B=5000)
                mcs_rows.append({'dataset': ds, 'metric': k, 'variant': v,
                                 'gas_in_mcs': 'GAS-NB' in res['mcs'],
                                 'gas_rank': list(res['mean_loss'].sort_values().index).index('GAS-NB') + 1,
                                 'mcs': ', '.join(sorted(res['mcs'], key=lambda x: res['mean_loss'][x]))})
    s = pd.DataFrame(summary)
    r = pd.DataFrame(mcs_rows)
    out = os.path.join(REPO, "rebuttal", "results", "gasnb_failures")
    os.makedirs(out, exist_ok=True)
    s.to_csv(os.path.join(out, "means.csv"), index=False)
    r.to_csv(os.path.join(out, "mcs.csv"), index=False)
    pd.set_option('display.width', 200)
    print("\nMEAN LOSS OF GAS-NB under each treatment (and the best other local model)")
    print(s.round(3).to_string(index=False))
    print("\nGAS-NB in the MCS of the five local models (quantiles only, out of 5 per data set)")
    q = r[r.metric != 'RMSSE']
    print(q.pivot_table(index='dataset', columns='variant', values='gas_in_mcs', aggfunc='sum')
          .reindex(DATASETS)[['original', 'zero', 'isq', 'clip', 'winsor']].to_string())
    w = pd.DataFrame(summary_w)
    w.to_csv(os.path.join(out, "winsor_means.csv"), index=False)
    print("\nWINSORISED MEANS (all five models capped at the cell's pooled 99.9th percentile)")
    print(w.round(3).to_string(index=False))
    print("\nfull MCS, per cell")
    print(r.pivot_table(index=['dataset', 'metric'], columns='variant', values='mcs', aggfunc='first')
          [['original', 'zero', 'isq', 'winsor']].to_string())


if __name__ == "__main__":
    main()
