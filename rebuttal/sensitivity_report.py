"""Reads the OFAT study of ``rebuttal/sensitivity.py`` and answers the referee's question.

The question is *not* "which configuration scores best".  It is whether the paper's
comparison between architectures is an artefact of the hyperparameters that were fixed by
convention.  That is a question about three spreads, measured in the same units on the
same runs:

``architecture``  how far apart the architectures are at the paper's configuration.
                  This is the effect the paper claims.
``hyperparameter``how far one architecture moves when a hyperparameter is perturbed,
                  averaged over architectures.  This is the effect the referee worries
                  about.
``seed``          how far one architecture moves between training seeds at a fixed
                  configuration.  This is the noise the paper already reports.

The conclusion is safe exactly when ``architecture`` is large against the other two, and
it is *reported as* safe only if the ranking itself holds: hence the second table, which
re-ranks the architectures inside every perturbed setting and asks how often the paper's
ordering survives.  A spread comparison alone would not settle it -- two architectures can
move a lot and in parallel, leaving the ranking intact, or barely move and still cross.

The criterion is the mean scaled score on the ``non-smooth`` subset, the number behind the
paper's tables (see ``src/model_comparison.py`` for why the mean and not a rank).

    python rebuttal/sensitivity_report.py
    python rebuttal/sensitivity_report.py --metric sQL_q0.95 --csv out.csv
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.path.join(REPO, "trained_models_sensitivity")

QLEVELS = [0.5, 0.8, 0.9, 0.95, 0.99]
METRICS = ['RMSSE'] + [f'sQL_q{q}' for q in QLEVELS]
# global.py computes these inline on M5 only; absent elsewhere, and dropped when absent
M5_METRICS = ['wRMSSE', 'wSPL']
SUBSET = 'non-smooth'                       # ADI > 1, the paper's intermittency criterion
NAMES = {'feedforward': 'FNN', 'dlinear': 'DLinear', 'deepAR': 'DeepAR',
         'tide': 'TiDE', 'patchTST': 'PatchTST'}


# --------------------------------------------------------------------------------
# Load
# --------------------------------------------------------------------------------

def load(root=None):
    """One row per run of the sensitivity tree, with the scores the paper reports."""
    root = root or DEFAULT_ROOT
    if not os.path.isdir(root):
        raise SystemExit(f"no sensitivity tree at {root} -- run rebuttal/sensitivity.py first")
    rows = []
    for folder in sorted(os.listdir(root)):
        exp = os.path.join(root, folder, "experiment.json")
        met = os.path.join(root, folder, "metrics.json")
        if not (os.path.exists(exp) and os.path.exists(met)):
            continue                                   # crashed or still running
        with open(exp) as f:
            info = json.load(f)
        with open(met) as f:
            metrics = json.load(f)
        tag = (info.get('tag') or '')
        if not tag.startswith('sens-'):
            continue
        _, factor, level = tag.split('-', 2)
        row = {'folder': folder, 'dataset': info['dataset'], 'model': info['model'],
               'head': info.get('distribution_head'), 'factor': factor, 'level': level,
               'seed': info.get('seed'), 'epoch': info.get('epoch'),
               'early_stop': info.get('early_stop'),
               'validation_best': info.get('validation_best'),
               'RMSSE': metrics['rmsse'][SUBSET]}
        for q in QLEVELS:
            row[f'sQL_q{q}'] = metrics['quantile_loss_scaled_in_sample'][SUBSET][f'q{q}']
        if 'wrmsse' in metrics:                    # M5 only
            row['wRMSSE'] = metrics['wrmsse'][SUBSET]
            row['wSPL'] = metrics.get('wspl_mean', {}).get(SUBSET)
        rows.append(row)
    if not rows:
        raise SystemExit(f"{root} holds no finished sensitivity run")
    return pd.DataFrame(rows)


def load_paper(root=None, head='negbin', datasets=None, models=None):
    """The paper's own runs at the default configuration, as the seed-noise floor.

    On M5 the study is affordable at one seed per cell, which leaves it unable to measure
    its own seed noise -- so it borrows the 10-seed spread the paper already reports for
    the same (data set, architecture, head).  Runs carrying a ``tag`` are skipped: those
    are other studies written into the same tree, not the paper's configuration.
    """
    root = root or os.path.join(REPO, "trained_models")
    if not os.path.isdir(root):
        return pd.DataFrame()
    rows = []
    for folder in sorted(os.listdir(root)):
        exp = os.path.join(root, folder, "experiment.json")
        met = os.path.join(root, folder, "metrics.json")
        if not (os.path.exists(exp) and os.path.exists(met)):
            continue
        try:
            with open(exp) as f:
                info = json.load(f)
            if info.get('tag'):
                continue                            # a tagged study, not a paper run
            if info.get('distribution_head') != head:
                continue
            if datasets and info.get('dataset') not in datasets:
                continue
            if models and info.get('model') not in models:
                continue
            with open(met) as f:
                metrics = json.load(f)
            row = {'dataset': info['dataset'], 'model': info['model'],
                   'seed': info.get('seed'), 'RMSSE': metrics['rmsse'][SUBSET]}
            for q in QLEVELS:
                row[f'sQL_q{q}'] = metrics['quantile_loss_scaled_in_sample'][SUBSET][f'q{q}']
        except (OSError, ValueError, KeyError):
            continue                                # incomplete or foreign run
        rows.append(row)
    return pd.DataFrame(rows)


def paper_seed_sd(paper):
    """Pooled between-seed SD per (data set, metric), from the paper's runs."""
    if paper.empty:
        return {}
    long = paper.melt(id_vars=['dataset', 'model', 'seed'], value_vars=METRICS,
                      var_name='metric', value_name='value')
    per_cell = long.groupby(['dataset', 'metric', 'model'])['value'].agg(['std', 'count'])
    per_cell = per_cell[per_cell['count'] >= 2]
    if per_cell.empty:
        return {}
    pooled = (per_cell.groupby(['dataset', 'metric'])['std']
              .apply(lambda s: float(np.sqrt(np.nanmean(s ** 2)))))
    return pooled.to_dict()


def to_long(runs):
    present = [m for m in METRICS + M5_METRICS if m in runs.columns]
    long = runs.melt(
        id_vars=['dataset', 'model', 'factor', 'level', 'seed'],
        value_vars=present, var_name='metric', value_name='value')
    return long.dropna(subset=['value'])


def with_base(long):
    """Attach the ``base`` cell mean to every row, as the OFAT centre to compare against.

    Each factor's own ``paper`` level *is* the base cell -- it is run once, under the
    ``base`` factor, rather than once per factor, so it has to be joined back on.
    """
    base = (long[long['factor'] == 'base']
            .groupby(['dataset', 'model', 'metric'])['value'].mean()
            .rename('base_value'))
    return long.merge(base, on=['dataset', 'model', 'metric'], how='left')


# --------------------------------------------------------------------------------
# 1. The three spreads
# --------------------------------------------------------------------------------

def spreads(long, metric=None, paper_sd=None):
    """Architecture effect vs hyperparameter effect vs seed noise, per data set.

    All three are half-ranges of the *cell means* in the metric's own units, so they are
    directly comparable, and each is also reported relative to the architecture effect.
    """
    d = long if metric is None else long[long['metric'] == metric]
    cell = (d.groupby(['dataset', 'metric', 'model', 'factor', 'level'])['value']
            .agg(['mean', 'std', 'count']).reset_index())

    out = []
    for (dataset, met), g in cell.groupby(['dataset', 'metric']):
        base = g[g['factor'] == 'base']
        if base.empty:
            continue
        # architecture: how far apart the five architectures sit at the paper's config
        arch = base['mean'].max() - base['mean'].min()
        # seed: within-cell sd at the paper's config, pooled over architectures
        seed = np.sqrt(np.nanmean(base['std'] ** 2)) if base['std'].notna().any() else np.nan

        for factor, gf in g[g['factor'] != 'base'].groupby('factor'):
            # per architecture, the range swept by this factor -- the base cell counts as
            # one of its levels, since it is the factor's 'paper' level
            ranges = []
            for model, gm in gf.groupby('model'):
                b = base[base['model'] == model]['mean']
                values = np.concatenate([gm['mean'].values, b.values])
                ranges.append(values.max() - values.min())
            out.append({'dataset': dataset, 'metric': met, 'factor': factor,
                        'architecture': arch, 'seed': seed,
                        'seed_paper': (paper_sd or {}).get((dataset, met), np.nan),
                        'hyperparameter': float(np.mean(ranges)),
                        'hyper_max': float(np.max(ranges)), 'n_models': len(ranges)})
    res = pd.DataFrame(out)
    if res.empty:
        return res
    res['hyper/arch'] = res['hyperparameter'] / res['architecture']
    # the study's own seed SD where it has one (>=2 seeds per cell), the paper's 10-seed
    # spread otherwise -- which is the case on M5, run at one seed per cell
    res['seed'] = res['seed'].fillna(res['seed_paper'])
    res['seed/arch'] = res['seed'] / res['architecture']
    return res.sort_values(['metric', 'dataset', 'hyper/arch'], ascending=[True, True, False])


# --------------------------------------------------------------------------------
# 2. Does the ranking hold inside every perturbed setting?
# --------------------------------------------------------------------------------

def rank_stability(long, metric=None):
    """Re-rank the architectures inside each setting and compare with the paper's.

    One row per (data set, metric, factor, level).  ``tau`` is Kendall's tau against the
    ranking at the paper's configuration; ``top`` is the winner in that setting.  Only
    settings holding every architecture are scored, so the rankings are comparable.
    """
    from scipy import stats

    d = long if metric is None else long[long['metric'] == metric]
    cell = (d.groupby(['dataset', 'metric', 'factor', 'level', 'model'])['value']
            .mean().reset_index())

    rows = []
    for (dataset, met), g in cell.groupby(['dataset', 'metric']):
        base = g[g['factor'] == 'base'].set_index('model')['value']
        if base.empty:
            continue
        reference = base.sort_values()
        models = set(reference.index)
        for (factor, level), gl in g[g['factor'] != 'base'].groupby(['factor', 'level']):
            values = gl.set_index('model')['value']
            if set(values.index) != models:
                continue                   # incomplete setting: not comparable, skipped
            tau = stats.kendalltau(reference.values,
                                   values.reindex(reference.index).values).statistic
            rows.append({'dataset': dataset, 'metric': met, 'factor': factor,
                         'level': level, 'tau': tau,
                         'top': values.idxmin(), 'top_paper': reference.index[0],
                         'top_held': values.idxmin() == reference.index[0]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------
# 3. Per-architecture sensitivity: who moves most when a knob is turned?
# --------------------------------------------------------------------------------

def per_model(long, metric=None):
    """Mean relative change from the paper's configuration, by architecture and factor.

    Reported as a percentage of the architecture's own base score, so that architectures
    on different score levels are comparable.  A large number means an architecture whose
    reported result depends on the convention; the referee's concern, made quantitative.
    """
    d = with_base(long if metric is None else long[long['metric'] == metric])
    d = d[(d['factor'] != 'base') & d['base_value'].notna() & (d['base_value'] != 0)]
    d = d.assign(rel=100 * (d['value'] - d['base_value']) / d['base_value'])
    table = (d.groupby(['model', 'factor'])['rel']
             .agg(mean_pct='mean', worst_pct=lambda s: s.abs().max(), n='size')
             .reset_index())
    return table.pivot(index='model', columns='factor', values='worst_pct').rename(index=NAMES)


# --------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=DEFAULT_ROOT)
    parser.add_argument('--paper_root', default=os.path.join(REPO, "trained_models"),
                        help="the paper's runs, used for the between-seed noise floor "
                             "where the study itself has fewer than 2 seeds per cell "
                             "(M5). Pass '' to skip.")
    parser.add_argument('--head', default='negbin',
                        help='the head the study was run with; selects the paper runs '
                             'used as the noise floor')
    parser.add_argument('--metric', default='sQL_q0.9',
                        choices=METRICS + M5_METRICS + ['all'],
                        help="'all' pools every metric in the spread tables")
    parser.add_argument('--csv', default=None, help='write the three tables next to this path')
    args = parser.parse_args()

    runs = load(args.root)
    long = to_long(runs)
    metric = None if args.metric == 'all' else args.metric

    paper_sd = {}
    if args.paper_root:
        paper = load_paper(args.paper_root, head=args.head,
                           datasets=sorted(runs['dataset'].unique()),
                           models=sorted(runs['model'].unique()))
        paper_sd = paper_seed_sd(paper)
        print(f"noise floor from {len(paper)} paper run(s) in {args.paper_root}")

    print(f"{len(runs)} finished run(s) in {args.root}")
    print(runs.groupby(['factor', 'level']).size().rename('runs').to_string(), "\n")

    # Seed count is compared *within* a data set: M5 is deliberately run at one seed per
    # cell (it costs ~100x the others), so comparing it against the small data sets'
    # three would flag every M5 cell as incomplete.
    seeds = (runs.groupby(['dataset', 'model', 'factor', 'level'])['seed']
             .nunique().rename('seeds').reset_index())
    seeds['target'] = seeds.groupby('dataset')['seeds'].transform('max')
    short = seeds[seeds['seeds'] < seeds['target']]
    print("seeds per cell, by data set: " + ", ".join(
        f"{d}={int(g['target'].iloc[0])}" for d, g in seeds.groupby('dataset')))
    if not short.empty:
        print("\nincomplete cells (fewer seeds than the rest of their data set):")
        print(short.to_string(index=False), "\n")
    else:
        print()

    print("=" * 78)
    print(f"1. THE THREE SPREADS  (metric = {args.metric}, half-range of cell means)")
    print("=" * 78)
    sp = spreads(long, metric, paper_sd)
    if not sp.empty:
        show = sp[['dataset', 'factor', 'architecture', 'hyperparameter', 'hyper_max',
                   'seed', 'hyper/arch', 'seed/arch']]
        print(show.to_string(index=False, float_format=lambda v: f"{v:8.4f}"))
        print(f"\n  median hyper/arch = {sp['hyper/arch'].median():.2f}, "
              f"median seed/arch = {sp['seed/arch'].median():.2f}")
        print("  < 1 means the factor moves a model less than the architectures differ.")

    print("\n" + "=" * 78)
    print(f"2. RANK STABILITY  (metric = {args.metric})")
    print("=" * 78)
    rs = rank_stability(long, metric)
    if not rs.empty:
        print(rs.groupby('factor')
              .agg(settings=('tau', 'size'), mean_tau=('tau', 'mean'),
                   min_tau=('tau', 'min'), top_held=('top_held', 'mean'))
              .to_string(float_format=lambda v: f"{v:6.3f}"))
        print(f"\n  paper's winner holds in {100*rs['top_held'].mean():.0f}% "
              f"of {len(rs)} perturbed settings")
        flipped = rs[~rs['top_held']]
        if not flipped.empty:
            print("  settings where it does not:")
            print(flipped[['dataset', 'factor', 'level', 'top_paper', 'top']]
                  .to_string(index=False))

    print("\n" + "=" * 78)
    print(f"3. WORST-CASE MOVE PER ARCHITECTURE, % of its own base score "
          f"(metric = {args.metric})")
    print("=" * 78)
    pm = per_model(long, metric)
    print(pm.to_string(float_format=lambda v: f"{v:6.1f}"))

    if args.csv:
        stem = os.path.splitext(args.csv)[0]
        sp.to_csv(f"{stem}_spreads.csv", index=False)
        rs.to_csv(f"{stem}_ranks.csv", index=False)
        pm.to_csv(f"{stem}_per_model.csv")
        print(f"\nwritten: {stem}_{{spreads,ranks,per_model}}.csv")


if __name__ == "__main__":
    main()
