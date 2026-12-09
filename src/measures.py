import os

import numpy as np
import pandas as pd
from scipy.stats import ecdf



def compute_adi_cv2(data):
    adi = 1 / np.mean(data != 0, axis=1)
    nan_data = np.where(data != 0, data, np.nan)
    cv2 = (np.nanstd(nan_data, axis = 1) / np.nanmean(nan_data, axis = 1)) ** 2
    return adi, cv2

def compute_intermittent_indicators_v2(data):
    # TODO add NaN ts filter
    if (isinstance(data, pd.DataFrame)):
        data = data.values
    assert isinstance(data, np.ndarray) and data.ndim == 2

    zero_ts = np.all(data == 0, axis=1)
    if np.any(zero_ts):
        L = data.shape[0]
        adi, cv2 = np.empty(L), np.empty(L)
        adi[zero_ts], cv2[zero_ts]  = np.nan, np.nan
        adi[~zero_ts], cv2[~zero_ts] = compute_adi_cv2(data[~zero_ts,:])
    else:
        adi, cv2 = compute_adi_cv2(data)
    return adi, cv2

def compute_intermittent_indicators(data, h, na_rm = True, zero_rm=True):
    if (isinstance(data, pd.DataFrame)):
        data = data.values
    assert isinstance(data, np.ndarray) and data.ndim == 2

    if na_rm:
        data = data[~np.any(np.isnan(data), axis=1),:]

    if zero_rm:
        data = data[~np.all(data[:,:-h*2] == 0, axis=1)]
    
    adi, cv2 = np.empty(len(data)), np.empty(len(data))
    idx = np.arange(data.shape[1])
    for i, ts in enumerate(data):
        demand_idx = np.concatenate(([0], idx[ts > 0]+1))
        demand = ts[ts > 0]
        if len(demand) == 0:
            adi[i], cv2[i] = np.nan, np.nan
        else: adi[i], cv2[i] = np.mean(demand_idx[1:]-demand_idx[:-1]), (np.std(demand)/np.mean(demand))**2
    return adi, cv2

def label_intermittent(adi, cv2, f):
    assert f in ["intermittent", "lumpy"]

    if (f == "intermittent"):
        return np.logical_and(adi >= 1.32, cv2 < .49)
    if (f == "lumpy"):
        return np.logical_and(adi >= 1.32, cv2 >= .49)
    
def dataset_stats(data, to_pandas = True):
    assert isinstance(data, np.ndarray) and data.ndim == 2
    idx = np.arange(data.shape[1])
    demand_intervals_mean, demand_intervals_std = np.empty(len(data)), np.empty(len(data))
    demand_sizes_mean, demand_sizes_std = np.empty(len(data)), np.empty(len(data))
    demand_per_period_mean, demand_per_period_std = np.empty(len(data)), np.empty(len(data))
    for i, ts in enumerate(data):
        demand_idx = np.concatenate(([0], idx[ts > 0]+1))
        demand_intervals = demand_idx[1:] - demand_idx[:-1]
        demand_sizes = ts[ts > 0]
        demand_per_period = demand_sizes/demand_intervals
        assert len(demand_intervals) == len(demand_sizes)
        demand_intervals_mean[i], demand_intervals_std[i] = np.mean(demand_intervals), np.std(demand_intervals)
        demand_sizes_mean[i], demand_sizes_std[i] = np.mean(demand_sizes), np.std(demand_sizes)
        demand_per_period_mean[i], demand_per_period_std[i] = np.mean(demand_per_period), np.mean(demand_per_period)
    stats = {'demand intervals' : {'mean' : demand_intervals_mean,
                                   'std' : demand_intervals_std},
             'demand sizes' : {'mean' : demand_sizes_mean,
                               'std' : demand_sizes_std},
             'demand per period' : {'mean' : demand_per_period_mean,
                                    'std' : demand_per_period_std}}
    if to_pandas:
        df_dict = {}
        for k in stats.keys():
            for s in ['mean', 'std']:
               v = stats[k][s]
               if np.any(np.isnan(v)):
                   v = v[~np.isnan(v)]
               df_dict[k + ' (' + s + ')'] = [np.min(v), np.quantile(v, .25), np.median(v), np.quantile(v, .75), np.max(v)]
        df = pd.DataFrame(df_dict, index=['min', '25%ile', 'median', '75%ile', 'max'])
        df.columns = pd.MultiIndex.from_product([('demand intervals', 'demand sizes', 'demand per period'), ('mean', 'std')])
        return df
    else:
        return stats

### Metrics
# Discrete RPS
def drps(actual, samples, lower=None, upper=None):
    assert len(actual) == len(samples)
    if lower is None:
        lower = int(np.floor(np.nanmin([np.min(samples), np.min(actual)])))
    if upper is None:
        upper = int(np.ceil(np.nanmax([np.max(samples), np.max(actual)])))
    return np.array([np.sum((ecdf(samples[i]).cdf.evaluate(np.arange(lower, upper+1)) - 
                            (np.arange(lower, upper+1) >= actual[i]).astype(float))**2)
                             for i in range(len(actual))])

# Quantile loss
def quantile_loss_(target: np.ndarray, forecast: np.ndarray, q: float, avg=True) -> float:
    if avg:
        return 2 * np.mean(np.abs((forecast - target) * ((target <= forecast) - q)))
    else:
        return 2 * np.abs((forecast - target) * ((target <= forecast) - q))

def quantile_loss(target: np.ndarray, forecast: np.ndarray, quantiles = [0.5, 0.8, 0.9, 0.95, 0.99], avg=True):
    res = {}
    for j in range(len(quantiles)):
        res['q'+str(quantiles[j])] = quantile_loss_(target, np.round(forecast[:,:,j]), quantiles[j], avg)
    return(res)

def quantile_loss_S(target: np.ndarray, forecast: np.ndarray, quantiles = [0.5, 0.8, 0.9, 0.95, 0.99], avg=True):
    forecast = np.swapaxes(forecast, 1, 2)
    tmp = np.empty(shape=(forecast.shape[0], forecast.shape[1], len(quantiles)))
    for i in range(tmp.shape[0]):
        for j in range(len(quantiles)):
            tmp[i,:,j] = np.round(np.quantile(forecast[i], axis=1, q=quantiles[j]))
    return(quantile_loss(target, tmp, quantiles, avg))

def quantile_loss_scaled_in_sample(target: np.ndarray, forecast: np.ndarray, insample: np.ndarray, quantiles = [0.5, 0.8, 0.9, 0.95, 0.99], avg=True):
    res = {}
    for j in range(len(quantiles)):
        scaling = np.mean(quantile_loss_(insample, np.tile(np.quantile(insample, quantiles[j], axis=1)[:, None], (1, insample.shape[1])), quantiles[j], avg=False), axis=1)[:, None]
        res['q'+str(quantiles[j])] = quantile_loss_(target/scaling, np.round(forecast[:,:,j])/scaling, quantiles[j], avg = avg)
    return(res)

def quantile_loss_scaled_in_sample_S(target: np.ndarray, forecast: np.ndarray, insample: np.ndarray, quantiles = [0.5, 0.8, 0.9, 0.95, 0.99], avg=True):
    forecast = np.swapaxes(forecast, 1, 2)
    tmp = np.empty(shape=(forecast.shape[0], forecast.shape[1], len(quantiles)))
    for i in range(tmp.shape[0]):
        for j in range(len(quantiles)):
            tmp[i,:,j] = np.round(np.quantile(forecast[i], axis=1, q=quantiles[j]))
    return(quantile_loss_scaled_in_sample(target, tmp, insample, quantiles, avg))

def quantile_loss_scaled_mae(target: np.ndarray, forecast: np.ndarray, insample: np.ndarray, quantiles = [0.5, 0.8, 0.9, 0.95, 0.99], avg=True):
    res = {}
    scaling = np.mean(np.abs(insample[:, 1:] - insample[:, :-1]), axis=1)[:, None]
    for j in range(len(quantiles)):
        res['q'+str(quantiles[j])] = quantile_loss_(target/scaling, np.round(forecast[:,:,j])/scaling, quantiles[j], avg = avg)
    return(res)

def quantile_loss_scaled_mae_S(target: np.ndarray, forecast: np.ndarray, insample: np.ndarray, quantiles = [0.5, 0.8, 0.9, 0.95, 0.99], avg=True):
    forecast = np.swapaxes(forecast, 1, 2)
    tmp = np.empty(shape=(forecast.shape[0], forecast.shape[1], len(quantiles)))
    for i in range(tmp.shape[0]):
        for j in range(len(quantiles)):
            tmp[i,:,j] = np.round(np.quantile(forecast[i], axis=1, q=quantiles[j]))
    return(quantile_loss_scaled_mae(target, tmp, insample, quantiles, avg))


def rmsse(target: np.ndarray, forecast: np.ndarray, insample: np.ndarray, avg=True):
    denom = np.mean((insample[:,1:] - insample[:,:-1])**2, axis=1)
    num = np.mean((target - forecast)**2, axis=1)
    if avg:
        return np.mean(np.sqrt(num/denom))
    else:
        return np.sqrt(num/denom)

def rmsse_S(target: np.ndarray, forecast: np.ndarray, insample: np.ndarray, avg=True):
    tmp = np.mean(forecast, axis=1)
    return(rmsse(target, tmp, insample, avg))



def brier_score(target: np.ndarray, forecast: np.ndarray, avg=True) -> float: #forecast = prob(0)
    if avg:
        return float(np.mean((forecast - (target==0))**2))
    else:
        return (forecast - (target==0))**2


def rho_risk_(target: np.ndarray, forecast: np.ndarray, q: float, zero_denom: float) -> float:
    quantile_loss = 2 * np.sum(np.abs((forecast - target) * ((target <= forecast) - q)), axis=1)
    actual_sum = np.sum(target, axis= 1, dtype=np.float32)
    actual_sum[actual_sum == 0] = zero_denom
    return np.nanmean(quantile_loss/actual_sum)

def rho_risk(target: np.ndarray, forecast: np.ndarray, quantiles = [0.25, 0.5, 0.8, 0.9, 0.95, 0.99], zero_denom= np.nan):
    res = {}
    for q in range(len(quantiles)):
        res['q'+str(quantiles[q])] = rho_risk_(target, np.round(forecast[:,:,q]), q=quantiles[q], zero_denom = zero_denom)
    return(res)

def rho_risk_sample(target: np.ndarray, forecast: np.ndarray, quantiles = [0.25, 0.5, 0.8, 0.9, 0.95, 0.99], zero_denom = np.nan):
    tmp = np.transpose(np.round(np.quantile(forecast, quantiles, axis=1)), (1,2,0))
    return (rho_risk(target, tmp, quantiles, zero_denom))


    

# Mase
def mase(actual, pred, in_sample_data):
    return np.mean(np.abs(actual - pred), axis=1)/np.mean(np.abs(in_sample_data[:,1:] - in_sample_data[:,:-1]), axis=1)

# Proportion in stock
def pis(actual, pred):
    return -np.sum(np.cumsum(actual - pred, axis=1), axis=1)

### M5 competition measures: wRMSSE and wSPL
#
# The M5 competition ranked submissions with the *weighted* RMSSE (accuracy track) and
# the *weighted* scaled pinball loss scaled by the in-sample MAE of the naive forecast
# (uncertainty track). Only the bottom level of the M5 hierarchy is scored here -- the
# 30,490 item-store series this project forecasts -- so the level-12 weights are used and
# nothing is aggregated. For series i, with n_i the length of its training window and s_i
# the index of its first non-zero observation:
#
#     MSE scale_i = 1/(n_i - s_i - 1) * sum_{t=s_i+1}^{n} (Y_t - Y_{t-1})^2
#     MAE scale_i = 1/(n_i - s_i - 1) * sum_{t=s_i+1}^{n} |Y_t - Y_{t-1}|
#
#     RMSSE_i  = sqrt( mean_h (Y - Yhat)^2 / MSE scale_i )
#     SPL_i(u) = mean_h [ (Y-Q_u)u 1{Y>=Q_u} + (Q_u-Y)(1-u) 1{Y<Q_u} ] / MAE scale_i
#
#     wRMSSE = sum_i w_i RMSSE_i          wSPL(u) = sum_i w_i SPL_i(u)
#
# Dropping the leading zeros (a product is not on sale before its first sale) is part of
# the *M5* definition, so it applies to wRMSSE and wSPL only: `rmsse` and
# `quantile_loss_scaled_*` above scale over the whole training window and are deliberately
# left as they are. `rmsse` and `wrmsse` are therefore not the same measure re-weighted.
#
# The weights w_i are each series' share of cumulative dollar sales over the last 28 days
# of the training window, read from `data/M5/WeightsM5.csv`
# (https://github.com/giacsbrana/M5_dataset). That file stores all 42,840 weights of the
# M5 hierarchy bottom-up, so the level-12 weights are simply its first 30,490 rows; the
# rest are ignored.
#
# Quantile forecasts are truncated at zero (sales are non-negative) and are not rounded,
# and the pinball loss carries no factor 2 -- unlike `quantile_loss_` above, which is twice
# the M5 pinball loss.
#
# The aggregated data sets M5_L11 (item x state) and M5_L10 (item), built by
# data/m5_levels.py, are scored the same way with the weights of their own level: their
# data/<name>/WeightsM5.csv holds only that level's block of the M5 file, so at every level
# the weights are the first N rows of WeightsM5.csv.
#
# Validated against published reference values at the bottom level. Sbrana (2025),
# "Markov Walk and Walmart sales prediction", JORS,
# doi:10.1080/01605682.2025.2569661, Tables 1-2, L12 column: naive 1.253 and seasonal
# naive 1.176 (we get 1.2534 and 1.1764), Markov Walk 0.8957 with SPL 0.277 (we get 0.8954
# and 0.2770 over the nine M5 uncertainty levels).

M5_H = 28
M5_N_BOTTOM = 30490
# The M5 data sets (hierarchy level -> number of series): scored with wRMSSE / wSPL and
# forecast at the M5 uncertainty levels too.
M5_DATASETS = {'M5': M5_N_BOTTOM, 'M5_L11': 9147, 'M5_L10': 3049}
# The quantile levels this project forecasts, and the nine of the M5 uncertainty
# track. `local.py` / `global.py` forecast the union of the two on M5, so that the
# sQL tables and the M5 wSPL can both be computed from the same run.
QLEVELS = [0.5, 0.8, 0.9, 0.95, 0.99]
M5_UNCERTAINTY_QLEVELS = [0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995]


def is_m5(dataset_name):
    """Whether `dataset_name` is M5 or one of its aggregated levels."""
    return dataset_name in M5_DATASETS


def dataset_qlevels(dataset_name, qlevels=QLEVELS):
    """Quantile levels to forecast: the M5 extras appended to `qlevels` on M5.

    The first `len(qlevels)` entries are always `qlevels` itself, so an array
    built in this order can be sliced with `[:, :, :len(qlevels)]` and handed
    unchanged to `quantile_loss` and friends, which index positionally.
    """
    if not is_m5(dataset_name):
        return list(qlevels)
    return list(qlevels) + [q for q in M5_UNCERTAINTY_QLEVELS if q not in qlevels]


def m5_scales(insample):
    """M5 scaling denominators, dropping the leading zeros of each series.

    Returns (mse_scale, mae_scale), both of shape (n_series,).
    """
    insample = np.asarray(insample, dtype=np.float64)
    n = insample.shape[0]
    mse_scale, mae_scale = np.empty(n), np.empty(n)
    nonzero = insample != 0
    first_nz = np.where(nonzero.any(axis=1), nonzero.argmax(axis=1), 0)
    for i in range(n):
        d = np.diff(insample[i, first_nz[i]:])
        if d.size == 0:
            mse_scale[i], mae_scale[i] = np.nan, np.nan
        else:
            mse_scale[i], mae_scale[i] = np.mean(d ** 2), np.mean(np.abs(d))
    return mse_scale, mae_scale


class M5Weighting:
    """M5 weights and scaling denominators, at the level of `data_folder`.

    `data` may be passed to avoid re-reading the 120 MB `data.csv`; it must be the
    *unfiltered* (N, 1969) matrix, in the row order of that file. Series that
    `dataloader.create_datasets` drops (any NaN, or all-zero over the training window) are
    dropped here too, so the arrays line up with the forecasts written by `local.py` /
    `global.py`, and the weights are renormalised over what is left.
    """

    def __init__(self, data_folder=os.path.join("data", "M5"), h=M5_H, data=None, rows=None):
        self.h = h
        if data is None:
            data = pd.read_csv(os.path.join(data_folder, "data.csv")).values
        data = np.asarray(data, dtype=np.float64)
        n = data.shape[0]
        assert n in M5_DATASETS.values(), f"{n} series is not an M5 level"
        # data/M5/WeightsM5.csv holds the whole hierarchy bottom-up, so level 12 is its
        # first block; the aggregated levels' files hold only their own block
        weights = pd.read_csv(os.path.join(data_folder, "WeightsM5.csv"))["weight"].values
        assert len(weights) >= n, f"{data_folder}/WeightsM5.csv has {len(weights)} rows, need {n}"
        w_bottom = weights[:n]

        # sanity check: the weights file must line up with the rows of data.csv, i.e.
        # zero weight <=> zero units over the 28 days the weights are built from
        zero_sales = data[:, -2 * h:-h].sum(axis=1) == 0
        assert np.array_equal(zero_sales, w_bottom == 0), \
            f"WeightsM5.csv is not aligned with {data_folder}/data.csv"

        # same row filter as dataloader.create_datasets
        self.keep = ~np.any(np.isnan(data), axis=1) & ~np.all(data[:, :-2 * h] == 0, axis=1)
        # `rows`: score only these rows of `data` (a subset of the series); the weights are
        # renormalised over them by `weighted`
        if rows is not None:
            only = np.zeros(n, dtype=bool)
            only[rows] = True
            self.keep &= only
        self.insample = data[self.keep, :-h]
        self.actuals = data[self.keep, -h:]
        self.w_bottom = w_bottom[self.keep]
        self.mse_scale, self.mae_scale = m5_scales(self.insample)

    def rmsse(self, forecast):
        """Per-series RMSSE (M5 scaling)."""
        forecast = np.asarray(forecast, dtype=np.float64)
        return np.sqrt(np.mean((self.actuals - forecast) ** 2, axis=1) / self.mse_scale)

    def spl(self, quantile_forecast, q):
        """Per-series scaled pinball loss at level u = `q` (M5 scaling by MAE)."""
        f = np.maximum(np.asarray(quantile_forecast, dtype=np.float64), 0.0)
        y = self.actuals
        loss = np.where(y >= f, (y - f) * q, (f - y) * (1 - q))
        return np.mean(loss, axis=1) / self.mae_scale

    def weighted(self, per_series, mask=None):
        """Weighted mean of a per-series score (weights renormalised on `mask`)."""
        w = self.w_bottom if mask is None else self.w_bottom[mask]
        v = per_series if mask is None else per_series[mask]
        return float(np.sum(w * v) / np.sum(w))


def m5_competition_metrics(mean_forecast, quantile_forecasts, subsets,
                           qlevels=QLEVELS, data_folder=os.path.join("data", "M5"),
                           h=M5_H, data=None, m5=None, rows=None):
    """wRMSSE and wSPL at the bottom level, in the shape used by `metrics.json`.

    `mean_forecast` is (n, h), `quantile_forecasts` is (n, h, len(qlevels)) with its last
    axis ordered as `qlevels`, and `subsets` maps a subset name to a boolean mask over the
    n forecast rows -- the same masks used for the other measures in `local.py` /
    `global.py`.

    Pass the union of `QLEVELS` and `M5_UNCERTAINTY_QLEVELS` (what `dataset_qlevels`
    returns on M5) to get both `wspl` and `wspl_m5`; whichever level set the forecasts do
    not cover is simply omitted.
    """
    if m5 is None:
        m5 = M5Weighting(data_folder, h=h, data=data, rows=rows)
    mean_forecast = np.asarray(mean_forecast, dtype=np.float64)
    quantile_forecasts = np.asarray(quantile_forecasts, dtype=np.float64)
    assert mean_forecast.shape == m5.actuals.shape, \
        f"forecasts are {mean_forecast.shape}, M5 actuals are {m5.actuals.shape}"
    assert quantile_forecasts.shape == (*m5.actuals.shape, len(qlevels))

    rmsse_ = m5.rmsse(mean_forecast)
    spl = {q: m5.spl(quantile_forecasts[:, :, k], q) for k, q in enumerate(qlevels)}

    metrics = {'wrmsse': {name: m5.weighted(rmsse_, mask) for name, mask in subsets.items()}}

    # wSPL is reported over each level set the forecasts cover: `wspl` over this
    # project's levels, comparable with the `quantile_loss_scaled_*` tables, and
    # `wspl_m5` over the nine levels the M5 uncertainty track actually scored.
    metrics['wspl_qlevels'] = {}
    for key, levels in (('wspl', QLEVELS), ('wspl_m5', M5_UNCERTAINTY_QLEVELS)):
        if not set(levels).issubset(qlevels):
            continue
        metrics[key] = {
            name: {f"q{q}": m5.weighted(spl[q], mask) for q in levels}
            for name, mask in subsets.items()
        }
        metrics[f"{key}_mean"] = {
            name: float(np.mean(list(metrics[key][name].values()))) for name in subsets
        }
        metrics['wspl_qlevels'][key] = list(levels)
    return metrics
