"""Machinery for the statistical comparison of the models (see rebuttal.ipynb).

Two questions are asked separately, because one instrument cannot answer both.

*Does the architecture or the distribution head matter more than the random seed?*
    The unit of observation is a training run and the response is the data set mean
    scaled score, exactly the number reported in the paper.  The only variability such
    a design sees is the seed, so this is all it is asked.  One model is fitted per
    (data set, metric) so that no variance is pooled across metrics whose spreads
    differ by orders of magnitude, and so that no additivity between model and metric
    is assumed.

*Which models are indistinguishable from the most accurate one?*
    The unit of observation is a time series and the instrument is the Model
    Confidence Set of Hansen, Lunde and Nason (2011), ported from
    ``benchmarking_intermittent/src/mcs.R``: the bootstrap resamples series, since
    here they are the independent units.

The criterion throughout is the **mean scaled score**.  Rank-based procedures (MCB,
Friedman-Nemenyi, the Wilcoxon signed-rank test), the median score and the win rate
are deliberately not used: only the mean scaled score estimates the expected value of
the score, and hence targets the model that a proper scoring rule deems optimal
(Corani, Damato, Azzimonti and Zambon 2026).  At the highest quantiles the score
differences are strongly skewed -- the better model loses on most points by a little
and wins on a few by a lot -- so a criterion that discards the magnitude of the rare
event points at the wrong model.  The skewness is a reason to bootstrap the mean, not
to replace it.

Paths are relative to the repository root, so run from ``src/`` as the other
notebooks do.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from measures import (QLEVELS, M5_UNCERTAINTY_QLEVELS, M5Weighting,
                      compute_intermittent_indicators, m5_competition_metrics,
                      quantile_loss_scaled_in_sample, quantile_loss_scaled_mae, rmsse)

# --------------------------------------------------------------------------------
# Experiment layout
# --------------------------------------------------------------------------------

DATASETS = ['M5', 'UCI', 'Auto', 'carparts', 'RAF']

# Every global architecture that was run.  The paper's Table 3 compares the first
# five; Autoformer and LightGBM were dropped in Sec. 4 and are kept here so that the
# Model Confidence Set can be asked whether that exclusion is supported.
ARCHITECTURES = ['feedforward', 'dlinear', 'tide', 'deepAR', 'patchTST',
                 'autoformer', 'lightgbm']
PAPER_ARCHITECTURES = ['tide', 'dlinear', 'feedforward', 'deepAR', 'patchTST']
HEADS = ['negbin', 'hsnb', 'tweedie']
LOCAL_MODELS = ['ISQ', 'iETS', 'gasNB', 'tweedieGP', 'MW']

METRICS = ['RMSSE'] + [f'sQL_q{q}' for q in QLEVELS]
SUBSET = 'non-smooth'          # ADI > 1, the paper's intermittency criterion

# Which denominator the quantile losses are scaled by.  The paper reports
# `in_sample` -- each series' own in-sample pinball loss at the same level, so the
# scale is level-specific.  `mae` is the MASE denominator, the naive one-step MAE,
# which is one number per series shared by every level.  RMSSE is unaffected: it is
# the only stored metric built from the mean forecast, so it is the left-hand column
# of both figures.
SCALINGS = {'in_sample': 'quantile_loss_scaled_in_sample',
            'mae': 'quantile_loss_scaled_mae'}
SCALING_LABELS = {'in_sample': 'sQL', 'mae': 'sQL (naive MAE)'}
SCALERS = {'in_sample': quantile_loss_scaled_in_sample,
           'mae': quantile_loss_scaled_mae}


def _check_scaling(scaling):
    if scaling not in SCALINGS:
        raise ValueError(f"scaling must be one of {sorted(SCALINGS)}, got {scaling!r}")
    return scaling


def cache_suffix(scaling='in_sample'):
    """Per-series cache files are suffixed by scaling, so the two can coexist."""
    return '' if _check_scaling(scaling) == 'in_sample' else f'__{scaling}'

# The M5 competition measures, on M5 only.  `wSPL` averages the nine levels the
# uncertainty track scored; `wSPL_paper` averages the five this project forecasts, and
# exists only so that wSPL can be read against the sQL columns on a common level set.
M5_WEIGHTED_METRICS = (['wRMSSE', 'wSPL', 'wSPL_paper']
                       + [f'wSPL_q{q}' for q in M5_UNCERTAINTY_QLEVELS])

# Matplotlib's default cycle puts C1 (orange) and C2 (green) at a CVD separation of
# dE 0.7 under protanopia -- a red-blind reader cannot tell the Tweedie and HSNB violins
# of Figs. 3 and 5-9 apart, though normal vision separates them at dE 28.6.  This trio
# passes the colour-vision and contrast checks and keeps NegBin's blue.
HEAD_COLOURS = {'negbin': '#1f77b4', 'hsnb': '#7570b3', 'tweedie': '#d95f02'}

# The local models carry no distribution head, so they need their own palette; it is kept
# clear of HEAD_COLOURS (closest pair dE 39.1) so that a local-model figure is never read
# as a head figure. Checked the same way as the trio above: the smallest separation within
# the set is dE 21.0, under tritanopia, against dE 24.4 (deuteranopia) and 25.9
# (protanopia) -- which is what lets colour alone carry the model, as it does for the
# heads in the wSPL figures. The marker is theirs: a circle throughout, same as those
# figures, so that filling it is free to mean something else (MCS membership).
LOCAL_COLOURS = {'ISQ': '#117733', 'iETS': '#44AA99', 'gasNB': '#882255',
                 'tweedieGP': '#999933', 'MW': '#332288'}
LOCAL_MARKER = 'o'

# The corrected Markov Walk was saved under its own model tag rather than overwriting
# `MW`, so it has to be opted into explicitly; see `local_run_table`.
MW_FIXED = ('MW-s7',)

NAMES = {'feedforward': 'FNN', 'dlinear': 'DLinear', 'deepAR': 'DeepAR',
         'autoformer': 'Autoformer', 'tide': 'TiDE', 'patchTST': 'PatchTST',
         'lightgbm': 'LightGBM', 'negbin': 'NegBin', 'tweedie': 'Tweedie',
         'hsnb': 'HSNB', 'tweedieGP': 'TweedieGP', 'gasNB': 'GAS-NB',
         'ISQ': 'ISQ', 'iETS': 'iETS', 'MW': 'MW'}


def label(model, head=None):
    """Display label for a model, e.g. ``TiDE-Tweedie`` or ``ISQ``."""
    base = NAMES.get(model, model)
    if head is None or (isinstance(head, float) and np.isnan(head)):
        return base
    return f"{base}-{NAMES.get(head, head)}"


def models_path():
    return os.path.join(os.getcwd(), os.pardir, "trained_models")


def data_path():
    return os.path.join(os.getcwd(), os.pardir, "data")


def cache_path():
    path = os.path.join(os.getcwd(), os.pardir, "cache", "per_series")
    os.makedirs(path, exist_ok=True)
    return path


# --------------------------------------------------------------------------------
# Run-level table: one row per training run, the scores the paper reports
# --------------------------------------------------------------------------------

def run_table(datasets=None, path=None, scaling='in_sample'):
    """One row per experiment folder, with the ``non-smooth`` scores it achieved.

    These are the numbers behind Figs. 3-9 and Tables 3-6: a data set mean scaled
    score per run.  ``validation_best`` and ``seed`` come from ``experiment.json``.
    """
    path = path or models_path()
    datasets = datasets or DATASETS
    key = SCALINGS[_check_scaling(scaling)]
    rows = []
    for folder in sorted(os.listdir(path)):
        exp = os.path.join(path, folder, "experiment.json")
        met = os.path.join(path, folder, "metrics.json")
        if not (os.path.exists(exp) and os.path.exists(met)):
            continue
        with open(exp) as f:
            info = json.load(f)
        if info.get('dataset') not in datasets:
            continue
        with open(met) as f:
            metrics = json.load(f)
        row = {'folder': folder,
               'dataset': info['dataset'],
               'model': info['model'],
               'distribution_head': info.get('distribution_head'),
               'seed': info.get('seed'),
               'validation_best': info.get('validation_best'),
               'RMSSE': metrics['rmsse'][SUBSET]}
        for q in QLEVELS:
            row[f'sQL_q{q}'] = metrics[key][SUBSET][f'q{q}']
        rows.append(row)
    out = pd.DataFrame(rows)
    out['is_global'] = ~out['model'].isin(LOCAL_MODELS)
    out['label'] = [label(m, h) for m, h in zip(out['model'], out['distribution_head'])]
    return out


def runs_long(runs):
    """Melt :func:`run_table` to one row per (run, metric)."""
    return runs.melt(
        id_vars=[c for c in runs.columns if c not in METRICS],
        value_vars=METRICS, var_name='metric', value_name='value')


def selected_runs(runs):
    """The validation-best seed for each (data set, model, head), plus local models.

    This is the run a practitioner would actually deploy, and it keeps the comparison
    with the single-fit local models like for like.  Averaging the per-series scores
    over the ten seeds instead would shrink the global models' variance relative to
    the local ones and would estimate something nobody ever runs.
    """
    glob_runs = runs[runs['is_global'] & runs['validation_best'].notna()]
    idx = glob_runs.groupby(['dataset', 'model', 'distribution_head'],
                            dropna=False)['validation_best'].idxmin()
    return pd.concat([runs.loc[idx], runs[~runs['is_global']]]).reset_index(drop=True)


# --------------------------------------------------------------------------------
# Per-series scores
# --------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def dataset_context(name):
    """Actuals, in-sample history and the ADI > 1 mask, exactly as ``global.py``.

    ``global.py`` and ``local.py`` both score ``datasets['test']``: the last h points
    are the target and everything before them is the history used by the scaling
    factor.  The intermittency mask comes from the raw data, before the split.
    """
    from dataloader import load_raw, create_datasets   # heavy: only to build the cache
    raw, info = load_raw(name, data_path())
    adi, _ = compute_intermittent_indicators(raw, info['h'])
    target = np.array([np.asarray(x["target"]) for x in create_datasets(raw, info)['test']])
    h = info['h']
    return {'h': h, 'actuals': target[:, -h:], 'insample': target[:, :-h],
            'mask': adi > 1.}


def per_series_scores(folder, ctx, path=None, scaling='in_sample'):
    """The six scores of one run, per series, on the ``non-smooth`` subset.

    Averaging the returned vectors reproduces ``metrics.json`` exactly -- these are
    the paper's numbers disaggregated, not a different metric.
    """
    path = path or models_path()
    fdir = os.path.join(path, folder, "forecasts")
    mask = ctx['mask']
    actuals, insample = ctx['actuals'][mask], ctx['insample'][mask]

    quantiles = np.stack(
        [np.load(os.path.join(fdir, f"q{q}.npy"))[mask] for q in QLEVELS], axis=2)
    mean_forecasts = np.load(os.path.join(fdir, "mean_forecasts.npy"))[mask]

    scaler = SCALERS[_check_scaling(scaling)]
    scores = {'RMSSE': rmsse(actuals, mean_forecasts, insample, avg=False)}
    pinball = scaler(actuals, quantiles, insample, avg=False)
    for q in QLEVELS:
        scores[f'sQL_q{q}'] = np.asarray(pinball[f'q{q}']).mean(axis=1)
    return scores


def build_per_series_cache(folders, datasets_of, path=None, verbose=True,
                           scaling='in_sample'):
    """Cache the per-series scores of ``folders`` as one ``.npz`` each.

    Runs already cached are skipped, so the cell can be re-run cheaply and extended
    to more runs later.  ``datasets_of`` maps folder -> data set name.
    """
    path = path or models_path()
    out_dir = cache_path()
    built = 0
    suffix = cache_suffix(scaling)
    for i, folder in enumerate(folders, 1):
        target = os.path.join(out_dir, folder + suffix + ".npz")
        if os.path.exists(target):
            continue
        ctx = dataset_context(datasets_of[folder])
        np.savez_compressed(target, **per_series_scores(folder, ctx, path, scaling))
        built += 1
        if verbose and built % 10 == 0:
            print(f"  cached {built} (at {i}/{len(folders)})", flush=True)
    if verbose:
        print(f"cache: {built} run(s) built, {len(folders) - built} already present")
    return out_dir


def load_loss_matrix(runs, metric, scaling='in_sample'):
    """An (n_series x n_models) loss matrix, lower is better, from the cache.

    ``runs`` is a slice of :func:`run_table` for a single data set: one column per
    row, named by its label.  Column order follows ``runs``.
    """
    out_dir = cache_path()
    suffix = cache_suffix(scaling)
    columns = {}
    for _, row in runs.iterrows():
        with np.load(os.path.join(out_dir, row['folder'] + suffix + ".npz")) as data:
            columns[row['label']] = data[metric]
    return pd.DataFrame(columns)


def attach_cached_scores(runs, scaling, metrics=None):
    """Replace the sQL columns of ``runs`` with per-series means from the cache.

    This reproduces the scores stored in ``metrics.json`` to machine precision, so it
    is interchangeable with ``run_table(scaling=...)``, and it also works for runs whose
    metrics were computed before a change of measure.  RMSSE is left alone, since it
    does not depend on the quantile scaling.

    Build the cache first with ``build_per_series_cache(..., scaling=scaling)``.
    """
    metrics = metrics or [m for m in METRICS if m != 'RMSSE']
    suffix = cache_suffix(scaling)
    out = runs.copy()
    for folder, row in zip(out['folder'], out.index):
        path = os.path.join(cache_path(), folder + suffix + ".npz")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"no {scaling} cache for {folder}; run build_per_series_cache("
                f"..., scaling={scaling!r}) first")
        with np.load(path) as data:
            for metric in metrics:
                out.loc[row, metric] = float(np.nanmean(data[metric]))
    return out


# --------------------------------------------------------------------------------
# Model Confidence Set (Hansen, Lunde and Nason 2011)
# --------------------------------------------------------------------------------
# Ported from benchmarking_intermittent/src/mcs.R.  Identical algorithm: the range
# statistic t_i = d_i / se_i on the loss of model i relative to the rest of the
# current set, with se_i and the null distribution of max_i t_i obtained by
# resampling series (rows) with replacement -- case resampling, since series are
# independent units here, rather than the block bootstrap of the original paper.
#
# The one change is bookkeeping, not statistics: the bootstrapped column means are
# computed once for the full set of models and reused at every elimination step.
# The resamples are shared across models either way (that is what preserves the
# pairing), and a subset's bootstrapped means are just the corresponding columns, so
# this is exactly the same computation with the redundant work removed.  Without it
# the M5 loss matrix would be resampled 5000 times per elimination step.

def _bootstrap_means(mat, B, seed, chunk=500):
    """(B x m) bootstrapped column means, resampling rows jointly across columns."""
    n = mat.shape[0]
    rng = np.random.default_rng(seed)
    out = np.empty((B, mat.shape[1]))
    for start in range(0, B, chunk):
        size = min(chunk, B - start)
        idx = rng.integers(0, n, size=(size, n))
        # one bincount over the flattened, offset indices gives all `size` count
        # vectors at once; counts @ mat is then the same as averaging the resampled
        # rows, but without materialising them.
        offset = idx + np.arange(size)[:, None] * n
        counts = np.bincount(offset.ravel(), minlength=size * n).reshape(size, n)
        out[start:start + size] = counts @ mat / n
    return out


def _relative_loss(means, m):
    """d_i: mean loss of model i relative to the rest of the set."""
    return (m * means - means.sum(axis=-1, keepdims=True)) / (m - 1)


def bootstrap_mcs(loss_matrix, alpha=0.05, B=5000, seed=0):
    """The Model Confidence Set at level ``alpha`` for a per-series loss matrix.

    Returns the surviving models and the elimination trace (which model left, and at
    what p-value).  Rows with any missing value are dropped, so that every model is
    compared on the same series.
    """
    mat = np.asarray(loss_matrix, dtype=float)
    names = list(loss_matrix.columns)
    keep = np.isfinite(mat).all(axis=1)
    if not keep.all():
        print(f"bootstrap_mcs: dropping {(~keep).sum()}/{len(keep)} rows with missing values")
    mat = mat[keep]

    boot = _bootstrap_means(mat, B, seed)          # (B, M), computed once
    means = mat.mean(axis=0)                       # (M,)
    out = mcs_from_bootstrap(means, boot, names, alpha=alpha)
    out['n_series'] = int(keep.sum())
    return out


def mcs_from_bootstrap(means, boot, names, alpha=0.05):
    """The MCS elimination loop, given the means and their (B x M) bootstrap replicates.

    Split out of :func:`bootstrap_mcs` so that a different resampling scheme (e.g. a
    two-way bootstrap over series and training runs) can reuse the same test.
    """
    means = np.asarray(means, dtype=float)
    current = list(range(len(names)))
    trace = []
    while len(current) > 1:
        m = len(current)
        d_i = _relative_loss(means[current], m)
        d_boot = _relative_loss(boot[:, current], m)
        se = d_boot.std(axis=0, ddof=1)
        se[se == 0] = np.finfo(float).eps          # guard a degenerate model
        t_i = d_i / se
        t_boot = (d_boot - d_i) / se               # recentre at 0 under H0
        p_value = float(np.mean(t_boot.max(axis=1) >= t_i.max()))
        worst = current[int(np.argmax(t_i))]
        trace.append({'n_models': m, 'p_value': p_value,
                      'eliminated': names[worst] if p_value <= alpha else None})
        if p_value > alpha:
            break
        current.remove(worst)

    return {'mcs': [names[i] for i in current],
            'trace': pd.DataFrame(trace),
            'mean_loss': pd.Series(means, index=names).sort_values()}


def mcs_table(runs, metrics=None, alpha=0.05, B=5000, seed=0, verbose=True,
              scaling='in_sample'):
    """Run :func:`bootstrap_mcs` for every (data set, metric) and tidy the result."""
    metrics = metrics or METRICS
    rows = []
    for dataset in sorted(runs['dataset'].unique(), key=DATASETS.index):
        subset = runs[runs['dataset'] == dataset]
        for metric in metrics:
            loss = load_loss_matrix(subset, metric, scaling)
            result = bootstrap_mcs(loss, alpha=alpha, B=B, seed=seed)
            for name, mean in result['mean_loss'].items():
                rows.append({'dataset': dataset, 'metric': metric, 'model': name,
                             'mean_score': mean, 'in_mcs': name in result['mcs'],
                             'rank': None})
            if verbose:
                print(f"  {dataset:9s} {metric:10s} n={result['n_series']:6d}  "
                      f"MCS ({len(result['mcs'])}/{len(loss.columns)}): "
                      f"{', '.join(result['mcs'])}", flush=True)
    out = pd.DataFrame(rows)
    out['rank'] = out.groupby(['dataset', 'metric'])['mean_score'].rank().astype(int)
    return out


# --------------------------------------------------------------------------------
# Diagnostics for the run-level analysis of the submitted version
# --------------------------------------------------------------------------------

def within_cell_sd(long, group_cols=('model', 'distribution_head')):
    """Residual SD within each (model, head) cell, by data set and metric.

    The submitted ANOVA pools one sigma^2 across metrics; this is what it pools.
    """
    out = {}
    for (dataset, metric), d in long.groupby(['dataset', 'metric']):
        resid = d['value'] - d.groupby(list(group_cols))['value'].transform('mean')
        dof = len(d) - d.groupby(list(group_cols)).ngroups
        out[(dataset, metric)] = np.sqrt((resid ** 2).sum() / dof) if dof > 0 else np.nan
    sd = pd.Series(out).unstack()
    return sd.reindex(index=DATASETS, columns=METRICS)


def variance_ratio(long, **kwargs):
    """Max/min residual variance across metrics, per data set."""
    sd = within_cell_sd(long, **kwargs)
    return pd.DataFrame({'sd_min': sd.min(axis=1), 'sd_max': sd.max(axis=1),
                         'var_ratio': (sd.max(axis=1) / sd.min(axis=1)) ** 2})


def brown_forsythe_across_metrics(long, group_cols=('model', 'distribution_head')):
    """Test equal residual variance across metrics, per data set."""
    from scipy import stats
    rows = []
    for dataset, d in long.groupby('dataset'):
        groups = []
        for _, g in d.groupby('metric'):
            groups.append((g['value'] - g.groupby(list(group_cols))['value']
                           .transform('mean')).values)
        stat, p = stats.levene(*groups, center='median')
        rows.append({'dataset': dataset, 'W': stat, 'p_value': p})
    return pd.DataFrame(rows).set_index('dataset').reindex(DATASETS)


def interaction_test(long, factor='model'):
    """F-test for the ``factor x metric`` interaction the submitted ANOVA omits."""
    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm
    rows = []
    for (dataset, head), d in long.groupby(['dataset', 'distribution_head']):
        d = d.rename(columns={factor: 'f'})
        additive = ols("value ~ C(f) + C(metric)", data=d).fit()
        full = ols("value ~ C(f) * C(metric)", data=d).fit()
        table = anova_lm(additive, full)
        rows.append({'dataset': dataset, 'head': head,
                     'F': table['F'].iloc[1], 'p_value': table['Pr(>F)'].iloc[1],
                     'R2_additive': additive.rsquared, 'R2_full': full.rsquared})
    return pd.DataFrame(rows)


def sign_reversals(long, factor='model', control='tide'):
    """Per-metric gaps to ``control`` whose sign is not constant across metrics.

    A single additive coefficient averages these, so a non-constant sign means the
    reported number describes no metric in particular.
    """
    rows = []
    for (dataset, head), d in long.groupby(['dataset', 'distribution_head']):
        cell = d.pivot_table(index=factor, columns='metric', values='value')
        if control not in cell.index:
            continue
        gap = (cell - cell.loc[control]).drop(control).reindex(columns=METRICS)
        for name, values in gap.iterrows():
            v = values.values[np.abs(values.values) > 1e-4]
            rows.append({'dataset': dataset, 'head': head, factor: name,
                         'gap_min': values.min(), 'gap_max': values.max(),
                         'reverses': bool(len(v) > 1 and (v > 0).any() and (v < 0).any())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------
# Run-level contrasts: Welch + Holm, one metric at a time
# --------------------------------------------------------------------------------

def contrast_table(long, factor, control, within=(), alpha=0.05):
    """Compare every level of ``factor`` against ``control``, one metric at a time.

    Welch's t-test rather than a pooled-variance ANOVA or Dunnett: the seed variance
    differs across architectures by orders of magnitude (that instability is itself
    one of the paper's findings), so a common sigma^2 is not available even within a
    single metric.  Holm controls the family-wise error over all contrasts sharing a
    (data set, ``within``) block.

    Returns one row per contrast with the difference in mean scaled score, its Welch
    confidence interval, and raw and adjusted p-values.  A positive difference means
    a higher loss than ``control``.
    """
    from scipy import stats
    from statsmodels.stats.multitest import multipletests

    keys = ['dataset', *within, 'metric']
    rows = []
    for key, d in long.groupby(keys, dropna=False):
        reference = d[d[factor] == control]['value'].values
        if len(reference) == 0:
            continue
        for level, g in d[d[factor] != control].groupby(factor, dropna=False):
            x = g['value'].values
            diff = x.mean() - reference.mean()
            if len(x) < 2 or len(reference) < 2:
                stat, p, lo, hi = np.nan, np.nan, np.nan, np.nan
            elif x.var(ddof=1) == 0 and reference.var(ddof=1) == 0:
                # both degenerate: no evidence of a difference either way
                stat, p, lo, hi = np.nan, 1.0, diff, diff
            else:
                result = stats.ttest_ind(x, reference, equal_var=False)
                stat, p = float(result.statistic), float(result.pvalue)
                lo, hi = result.confidence_interval(1 - alpha)
            rows.append(dict(zip(keys, key)) |
                        {factor: level, 'n': len(x), 'diff': diff,
                         'ci_low': lo, 'ci_high': hi, 't': stat, 'p_raw': p})

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    block = ['dataset', *within]
    out['p_holm'] = (out.groupby(block, dropna=False)['p_raw']
                     .transform(lambda s: multipletests(s.fillna(1.0), method='holm')[1]))
    out['significant'] = out['p_holm'] < alpha
    out['better'] = np.where(out['significant'], np.sign(out['diff']) < 0, np.nan)
    return out


def contrast_matrix(contrasts, factor, value='diff', stars=True):
    """Lay a :func:`contrast_table` out as data set x metric blocks for reading."""
    out = contrasts.copy()
    if stars:
        out['cell'] = [f"{v:+.3f}" + ("*" if s else " ")
                       for v, s in zip(out[value], out['significant'])]
    else:
        out['cell'] = out[value].round(3)
    index = [c for c in ('dataset', 'distribution_head', 'model') if c in out.columns
             and c != 'metric']
    return out.pivot_table(index=index, columns='metric', values='cell',
                           aggfunc='first').reindex(columns=METRICS)


# --------------------------------------------------------------------------------
# Seed stability
# --------------------------------------------------------------------------------

def seed_stability(long, models=None, n_boot=2000, seed=0, alpha=0.05):
    """Across-seed SD of each model's score, with a bootstrap interval.

    Formalises the claim that the larger architectures give unstable results: the
    paper argues it from the width of the violins in Figs. 3 and 5-9.
    """
    rng = np.random.default_rng(seed)
    rows = []
    subset = long if models is None else long[long['model'].isin(models)]
    for (dataset, metric, model, head), d in subset.groupby(
            ['dataset', 'metric', 'model', 'distribution_head'], dropna=False):
        x = d['value'].values
        if len(x) < 3:
            continue
        boot = np.array([rng.choice(x, len(x), replace=True).std(ddof=1)
                         for _ in range(n_boot)])
        rows.append({'dataset': dataset, 'metric': metric, 'model': model,
                     'distribution_head': head, 'n': len(x), 'mean': x.mean(),
                     'sd': x.std(ddof=1), 'range': np.ptp(x),
                     'sd_low': np.quantile(boot, alpha / 2),
                     'sd_high': np.quantile(boot, 1 - alpha / 2)})
    return pd.DataFrame(rows)


def stability_test(long, models=None):
    """Brown-Forsythe test of equal across-seed variance between architectures."""
    from scipy import stats
    subset = long if models is None else long[long['model'].isin(models)]
    rows = []
    for (dataset, metric, head), d in subset.groupby(
            ['dataset', 'metric', 'distribution_head'], dropna=False):
        groups = [g['value'].values for _, g in d.groupby('model')
                  if len(g) > 2 and np.ptp(g['value'].values) > 0]
        if len(groups) < 2:
            continue
        stat, p = stats.levene(*groups, center='median')
        sds = np.array([g.std(ddof=1) for g in groups])
        rows.append({'dataset': dataset, 'metric': metric, 'distribution_head': head,
                     'W': stat, 'p_value': p, 'sd_ratio': sds.max() / sds.min()})
    return pd.DataFrame(rows)


def within_run_correlation(long, dataset, model, group_cols=('distribution_head',)):
    """Correlation of the six scores across metrics, within the same training run.

    The submitted analysis melts the runs and treats each (run, metric) pair as an
    independent observation.  These correlations say how far that is from true.
    """
    d = long[(long['dataset'] == dataset) & (long['model'] == model)]
    wide = d.pivot_table(index='folder', columns='metric', values='value')
    groups = d.drop_duplicates('folder').set_index('folder')[list(group_cols)]
    wide = wide.join(groups)
    resid = wide[METRICS] - wide.groupby(list(group_cols))[METRICS].transform('mean')
    return resid.corr()


def mcs_by_seed(runs, dataset, metric, seeds=range(10), alpha=0.05, B=2000,
                boot_seed=0, verbose=False):
    """Repeat the MCS ten times, once per training seed, and count membership.

    The headline MCS uses the validation-best run of each model, which is what one
    would deploy but is still a single draw.  This asks how much of the membership is
    the architecture and how much is the seed: the local models, having no seed, enter
    every repetition unchanged.
    """
    subset = runs[runs['dataset'] == dataset]
    local = subset[~subset['is_global']]
    counts, sizes = {}, []
    for s in seeds:
        rows = pd.concat([subset[subset['is_global'] & (subset['seed'] == s)], local])
        if rows['is_global'].sum() == 0:
            continue
        result = bootstrap_mcs(load_loss_matrix(rows, metric), alpha=alpha, B=B,
                               seed=boot_seed)
        sizes.append(len(result['mcs']))
        for name in rows['label']:
            counts.setdefault(name, 0)
        for name in result['mcs']:
            counts[name] += 1
        if verbose:
            print(f"  seed {s}: {', '.join(result['mcs'])}", flush=True)
    out = (pd.Series(counts, name='times_in_mcs').sort_values(ascending=False)
           .to_frame().assign(n_repetitions=len(sizes)))
    out['frequency'] = out['times_in_mcs'] / len(sizes)
    return out, sizes


# --------------------------------------------------------------------------------
# The submitted specification, for side-by-side comparison
# --------------------------------------------------------------------------------

def submitted_head_contrasts(long, model):
    """Reproduce Tables 4 and 6: one pooled sigma^2 over all six metrics.

    ``C(head):C(metric)`` with an implicit intercept gives, in patsy, exactly the
    head-minus-NegBin simple effect within each metric -- the point estimates are the
    ones printed in the paper.  What is pooled is the residual variance, and hence
    every standard error and every p-value.
    """
    from statsmodels.formula.api import ols
    rows = []
    for dataset, d in long[long['model'] == model].groupby('dataset'):
        fit = ols("value ~ C(distribution_head, Treatment(reference='negbin'))"
                  ":C(metric, Treatment(reference='RMSSE'))", data=d).fit()
        for name, coef, p in zip(fit.params.index, fit.params, fit.pvalues):
            if 'distribution_head' not in name:
                continue
            rows.append({'dataset': dataset,
                         'distribution_head': name.split('[T.')[1].split(']')[0],
                         'metric': name.rsplit('[', 1)[1].rstrip(']'),
                         'diff': coef, 'p_pooled': p})
    return pd.DataFrame(rows)


def compare_specifications(refitted, submitted, alpha=0.05):
    """Line up the refitted and submitted decisions and flag the ones that change."""
    keys = ['dataset', 'distribution_head', 'metric']
    out = (submitted.merge(refitted[keys + ['p_raw', 'p_holm', 'diff']],
                           on=keys, suffixes=('_submitted', '_refitted')))
    out['sig_submitted'] = out['p_pooled'] < alpha
    out['sig_refitted_raw'] = out['p_raw'] < alpha
    out['sig_refitted_holm'] = out['p_holm'] < alpha
    out['flips'] = out['sig_submitted'] != out['sig_refitted_raw']
    return out


# --------------------------------------------------------------------------------
# Presentation
# --------------------------------------------------------------------------------

def mcs_matrix(table, value='mean_score'):
    """Data set x metric layout of the MCS: members marked with a dagger."""
    out = table.copy()
    out['cell'] = [f"{v:.3f}" + ("*" if m else " ")
                   for v, m in zip(out[value], out['in_mcs'])]
    return out.pivot_table(index=['dataset', 'model'], columns='metric',
                           values='cell', aggfunc='first').reindex(columns=METRICS)


def mcs_membership(table):
    """Which models are in the MCS, and how often, across data sets and metrics."""
    counts = (table.groupby('model')
              .agg(in_mcs=('in_mcs', 'sum'), cells=('in_mcs', 'size'),
                   mean_rank=('rank', 'mean'))
              .sort_values(['in_mcs', 'mean_rank'], ascending=[False, True]))
    counts['share'] = (counts['in_mcs'] / counts['cells']).round(2)
    return counts


def plot_contrasts(contrasts, factor, control, heads=None, figsize=(15, 11)):
    """Difference from ``control`` with its Welch interval, by metric.

    This is the figure that replaces Table 3: the whole point is that the gap depends
    on the quantile, which a single additive coefficient per model cannot show.
    """
    import matplotlib.pyplot as plt

    heads = heads or HEADS
    datasets = [d for d in DATASETS if d in set(contrasts['dataset'])]
    levels = [l for l in contrasts[factor].unique()]
    colours = {l: f"C{i}" for i, l in enumerate(levels)}

    fig, axes = plt.subplots(len(datasets), len(heads), figsize=figsize,
                             sharex=True, squeeze=False)
    x = np.arange(len(METRICS))
    for i, dataset in enumerate(datasets):
        for j, head in enumerate(heads):
            ax = axes[i][j]
            d = contrasts[(contrasts['dataset'] == dataset) &
                          (contrasts['distribution_head'] == head)]
            for k, level in enumerate(levels):
                g = d[d[factor] == level].set_index('metric').reindex(METRICS)
                offset = (k - (len(levels) - 1) / 2) * 0.13
                ax.errorbar(x + offset, g['diff'],
                            yerr=[g['diff'] - g['ci_low'], g['ci_high'] - g['diff']],
                            fmt='o', ms=4, lw=1.2, capsize=2,
                            color=colours[level], label=NAMES.get(level, level))
            ax.axhline(0, color='k', lw=1, ls='--', alpha=.6)
            ax.set_xticks(x)
            ax.set_xticklabels(['RMSSE'] + [str(q) for q in QLEVELS], rotation=45)
            if i == 0:
                ax.set_title(NAMES.get(head, head), fontsize=13)
            if j == 0:
                ax.set_ylabel(dataset, fontsize=13)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(levels),
               bbox_to_anchor=(0.5, -0.01), frameon=True, fontsize=12)
    fig.suptitle(f"Difference in mean scaled score from {NAMES.get(control, control)}"
                 " (95% Welch interval); above 0 = worse", fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


def local_run_table(runs, prefer_mw=True):
    """The local-model rows of :func:`run_table`, with the fixed Markov Walk preferred.

    ``MW`` was re-run after two corrections to its R implementation -- the guard on
    non-estimable seasonal factors and the ``4 * steps`` window threshold (commit
    e6f3aad, 2026-05-04), and the weekly rather than yearly deseasonalisation on daily
    data (commit 0aa9213, 2026-09-16).  The re-run is tagged ``MW-s7`` in
    ``experiment.json``, which ``LOCAL_MODELS`` does not list, so it is invisible to
    every other analysis here.  This picks it up where it exists and renames it to
    ``MW``; :func:`stale_mw_runs` reports the data sets where it does not.
    """
    out = runs[runs['model'].isin(LOCAL_MODELS + list(MW_FIXED))].copy()
    if prefer_mw:
        superseded = [i for _, g in out.groupby('dataset')
                      for i in g.index[g['model'] == 'MW']
                      if g['model'].isin(MW_FIXED).any()]
        out = out.drop(index=superseded)
    out['model'] = out['model'].replace({v: 'MW' for v in MW_FIXED})
    out['label'] = [label(m, h) for m, h in zip(out['model'], out['distribution_head'])]
    return out.reset_index(drop=True)


def stale_mw_runs(runs):
    """Data sets whose only Markov Walk run predates the deseasonalisation fixes."""
    fixed = set(runs.loc[runs['model'].isin(MW_FIXED), 'dataset'])
    return sorted(set(runs.loc[runs['model'] == 'MW', 'dataset']) - fixed)


def _padded_ylim(values, min_rel_span=0.10, pad=0.15):
    """Axis limits that keep near-ties looking like near-ties.

    Autoscaling a column of five almost identical scores magnifies a 0.5% spread into
    the full height of the panel.  The span is therefore floored at ``min_rel_span``
    of its own midpoint before padding.
    """
    lo, hi = float(np.min(values)), float(np.max(values))
    mid = 0.5 * (lo + hi)
    span = max(hi - lo, min_rel_span * abs(mid))
    return mid - span * (0.5 + pad), mid + span * (0.5 + pad)


def plot_local_by_quantile(runs, mcs=None, datasets=None, models=None,
                           figsize=(15, 8.5), dodge=0.08, suptitle=None,
                           scaling='in_sample', use_mcs_scores=False):
    """RMSSE and sQL level by level for the local models, one panel per data set.

    The local-model counterpart of the wSPL-by-level figures: same conventions --
    equally spaced levels, one line per model, markers at every level, the same
    horizontal dodge as :func:`plot_contrasts` -- in the local palette rather than
    the head palette.

    RMSSE sits to the left of q0.5 in its own narrow axes, with its own scale and no
    segment joining it to the quantile curve: it is a different loss on a different
    scale, and a line between the two would assert a continuity that does not exist.

    ``mcs`` is a :func:`mcs_table` result.  Where it is given, a filled marker means
    the model is in the Model Confidence Set for that (data set, metric) and a hollow
    one means it was eliminated; points it does not cover are drawn hollow with a
    dotted edge, so an uncomputed cell never reads as an eliminated one.

    Heights come from ``metrics.json``, so the figure plots the same numbers as the
    paper's tables.  They are the per-series means behind the MCS to machine precision
    on every run but one: GAS-NB on M5, whose stored RMSSE does not reconcile with its
    own forecasts (see the section on it below).  That point is therefore drawn at the
    stored 3.07 while its MCS membership was decided at the recomputed 7.07 -- it is in
    the MCS either way, so the dot is unaffected.  Pass ``use_mcs_scores=True`` to plot
    the recomputed means instead and tie the two together.

    ``scaling`` selects which denominator the quantile losses carry and must match the
    ``run_table``/``mcs_table`` the arguments came from; it only sets the labels here.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.lines import Line2D

    datasets = datasets or [d for d in DATASETS if d in set(runs['dataset'])]
    models = models or [m for m in LOCAL_MODELS if m in set(runs['model'])]
    member, scored = {}, {}
    if mcs is not None:
        for _, r in mcs.iterrows():
            member[(r['dataset'], r['metric'], r['model'])] = bool(r['in_mcs'])
            scored[(r['dataset'], r['metric'], r['model'])] = float(r['mean_score'])
    qcols = [f'sQL_q{q}' for q in QLEVELS]

    qlabel = SCALING_LABELS[_check_scaling(scaling)]

    def _value(dataset, model, row, metric):
        if use_mcs_scores:
            hit = scored.get((dataset, metric, NAMES.get(model, model)))
            if hit is not None:
                return hit
        return float(row[metric])

    def _draw(ax, xs, ys, m, dataset, metrics, line):
        colour = LOCAL_COLOURS[m]
        if line:
            ax.plot(xs, ys, color=colour, linewidth=2, zorder=2)
        for x, y, metric in zip(xs, ys, metrics):
            state = member.get((dataset, metric, NAMES.get(m, m)))
            ax.plot([x], [y], marker=LOCAL_MARKER, markersize=6, zorder=3,
                    color=colour, markeredgecolor=colour, markeredgewidth=1.4,
                    markerfacecolor=colour if state else 'none',
                    linestyle='none' if state is not None else 'none',
                    fillstyle='full' if state else 'none')
            if state is None:
                ax.plot([x], [y], marker=LOCAL_MARKER, markersize=9, zorder=3,
                        color=colour, markerfacecolor='none', markeredgewidth=0.8,
                        linestyle='none', alpha=0.5)

    sns.set_style("darkgrid")                  # the style of the paper's figures
    ncol = 3
    nrow = int(np.ceil((len(datasets) + 1) / ncol))
    fig = plt.figure(figsize=figsize)
    sfigs = fig.subfigures(nrow, ncol, wspace=0.05, hspace=0.18).ravel()

    for sf, dataset in zip(sfigs, datasets):
        axr, axq = sf.subplots(1, 2, width_ratios=[1, len(qcols)],
                               gridspec_kw={'wspace': 0.07})
        d = runs[runs['dataset'] == dataset].set_index('model')
        present = [m for m in models if m in d.index]
        rmsse_values = []
        for k, m in enumerate(present):
            row = d.loc[m]
            off = (k - (len(present) - 1) / 2) * dodge
            rmsse_values.append(_value(dataset, m, row, 'RMSSE'))
            _draw(axr, [off], [rmsse_values[-1]], m, dataset, ['RMSSE'], line=False)
            _draw(axq, np.arange(len(qcols)) + off,
                  [_value(dataset, m, row, c) for c in qcols], m, dataset, qcols,
                  line=True)
        axr.set_ylim(*_padded_ylim(rmsse_values))
        axr.set_xlim(-0.7, 0.7)
        axr.set_xticks([0])
        axr.set_xticklabels(['RMSSE'], rotation=45, fontsize=9, ha='right')
        axq.set_xticks(np.arange(len(qcols)))
        axq.set_xticklabels([str(q) for q in QLEVELS], rotation=45, fontsize=9)
        axq.yaxis.tick_right()
        axq.yaxis.set_label_position('right')
        axr.tick_params(axis='y', labelsize=9)
        axq.tick_params(axis='y', labelsize=9)
        axq.set_xlabel('quantile level', fontsize=10)
        axr.set_ylabel('RMSSE', fontsize=10)
        axq.set_ylabel(qlabel, fontsize=10, rotation=-90, labelpad=14)
        sf.suptitle(dataset, fontsize=14, y=1.0)

    for sf in sfigs[len(datasets):]:
        sf.subplots().axis('off')
    handles = [Line2D([0], [0], color=LOCAL_COLOURS[m], linewidth=2,
                      marker=LOCAL_MARKER, markersize=6, label=NAMES.get(m, m))
               for m in models]
    if mcs is not None:
        handles += [Line2D([], [], linestyle='none', label=''),
                    Line2D([0], [0], color='0.3', marker='o', markersize=6,
                           linestyle='none', label='in the MCS'),
                    Line2D([0], [0], color='0.3', marker='o', markersize=6,
                           markerfacecolor='none', linestyle='none',
                           label='eliminated')]
    sfigs[len(datasets)].legend(handles=handles, loc='center', frameon=True, fontsize=12)
    scaled_by = {'in_sample': 'its own in-sample pinball loss',
                 'mae': 'the naive one-step MAE'}[scaling]
    fig.suptitle(suptitle or (f'Local models: RMSSE and quantile loss by level, '
                              f'{SUBSET} series (scaled by {scaled_by})'),
                 fontsize=17, y=1.04)
    return fig


# --------------------------------------------------------------------------------
# M5 competition measures
# --------------------------------------------------------------------------------

def m5_weighted_table(path=None, rebuild=False, verbose=True):
    """One row per M5 run with wRMSSE and wSPL, cached beside the experiments.

    Reads the M5 runs under ``trained_models/``, whose forecasts carry all thirteen
    quantile levels: this project's five plus the nine of the M5 uncertainty track
    (``measures.dataset_qlevels``).  Runs missing any of them are skipped.

    The result is cached to ``m5_summary.csv`` in that folder; pass ``rebuild=True`` to
    recompute, which takes a couple of minutes.
    """
    root = path or models_path()
    cache = os.path.join(root, 'm5_summary.csv')
    if os.path.exists(cache) and not rebuild:
        return pd.read_csv(cache)

    levels = list(QLEVELS) + [q for q in M5_UNCERTAINTY_QLEVELS if q not in QLEVELS]
    from dataloader import load_raw
    data_raw, _ = load_raw(dataset_name='M5', datasets_folder_path=data_path())
    m5w = M5Weighting(os.path.join(data_path(), 'M5'), data=data_raw.values)
    adi, cv2 = compute_intermittent_indicators(data_raw, m5w.h)
    subsets = {SUBSET: adi > 1.}

    rows = []
    for folder in sorted(os.listdir(root)):
        fdir = os.path.join(root, folder, 'forecasts')
        exp = os.path.join(root, folder, 'experiment.json')
        if not os.path.exists(exp) or not os.path.isdir(fdir):
            continue
        with open(exp) as f:
            info = json.load(f)
        if info.get('dataset') != 'M5':
            continue
        if any(not os.path.exists(os.path.join(fdir, f'q{q}.npy')) for q in levels):
            if verbose:
                print(f"  skipping {folder}: incomplete quantile levels")
            continue

        mean_f = np.load(os.path.join(fdir, 'mean_forecasts.npy')).astype(float)
        qf = np.stack([np.load(os.path.join(fdir, f'q{q}.npy')).astype(float)
                       for q in levels], axis=-1)
        m = m5_competition_metrics(mean_f, qf, subsets, qlevels=levels, m5=m5w)

        row = {'folder': folder, 'dataset': 'M5', 'model': info['model'],
               'distribution_head': info.get('distribution_head'),
               'seed': info.get('seed'), 'validation_best': info.get('validation_best'),
               'wRMSSE': m['wrmsse'][SUBSET],
               'wSPL': m['wspl_m5_mean'][SUBSET],
               'wSPL_paper': m['wspl_mean'][SUBSET]}
        row.update({f'wSPL_q{q}': m['wspl_m5'][SUBSET][f'q{q}']
                    for q in M5_UNCERTAINTY_QLEVELS})

        met = os.path.join(root, folder, 'metrics.json')
        if os.path.exists(met):                      # the repo measures, for comparison
            with open(met) as f:
                rm = json.load(f)
            row['RMSSE'] = rm['rmsse'][SUBSET]
            for q in QLEVELS:
                row[f'sQL_q{q}'] = rm['quantile_loss_scaled_in_sample'][SUBSET][f'q{q}']
        else:                                        # re-run local models carry no metrics.json
            ns = subsets[SUBSET]
            row['RMSSE'] = rmsse(m5w.actuals[ns], mean_f[ns], m5w.insample[ns])
            sq = quantile_loss_scaled_in_sample(
                m5w.actuals[ns], qf[ns][:, :, :len(QLEVELS)], m5w.insample[ns])
            for q in QLEVELS:
                row[f'sQL_q{q}'] = sq[f'q{q}']
        rows.append(row)
        if verbose and len(rows) % 40 == 0:
            print(f"  {len(rows)} runs scored", flush=True)

    out = pd.DataFrame(rows)
    out['is_global'] = ~out['model'].isin(LOCAL_MODELS)
    out['label'] = [label(m, h) for m, h in zip(out['model'], out['distribution_head'])]
    out.to_csv(cache, index=False)
    if verbose:
        print(f"wrote {len(out)} rows to {cache}")
    return out
