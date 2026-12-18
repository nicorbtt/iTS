"""
How many Monte-Carlo draws are needed to estimate a demand quantile correctly?

Static distributions only -- no models, no re-inference. For iid X_1..X_S ~ F the
empirical quantile is the order statistic X_(k), k = ceil(S*q), so its law is
known exactly for any F:

    P(qhat <= x) = P(Bin(S, F(x)) >= k).

The paper's metrics round the quantile forecast to an integer (measures.py
rounds inside quantile_loss / quantile_loss_scaled_*), and demand is integer, so
the quantity that matters is round(qhat). Evaluating the CDF above at the
half-integer boundaries gives its exact pmf, and hence:

  * hit rate  P(round(qhat) == true quantile)
  * MC sd of the estimate, in units of demand
  * inflation of the expected pinball loss vs scoring the true quantile

The required-S tables invert these: the smallest budget on the grid that meets
each accuracy target.

Covers the three predictive distributions used in the paper: negative binomial,
Tweedie, hurdle-shifted negative binomial. Parameters are calibrated to
intermittent demand (mean 0.4-2 units/period, 60-85% zeros).

The tables are printed, and every number (with the curves over the whole budget grid)
is saved to rebuttal/results/sample_size.json, which rebuttal/sample_size_figure.py plots:

    python rebuttal/sample_size.py
    python rebuttal/sample_size_figure.py
"""
import json
import os
import numpy as np
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "rebuttal", "results", "sample_size.json")

QLEVELS = [0.5, 0.8, 0.9, 0.95, 0.99]
S_GRID = [50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000,
          5000, 7500, 10000, 20000, 50000, 100000]
GRID = np.arange(0, 801)                        # integer support
EDGES = np.concatenate([[-0.5], GRID + 0.5])    # rounding boundaries

HIT_TARGET = 0.90      # P(round(qhat) == true quantile)
LOSS_TARGET = 1.0      # % inflation of the expected pinball loss


class Head:
    def __init__(self, family, label, cdf, zero_frac=None, mean=None):
        self.family, self.label, self._cdf = family, label, cdf
        self.zero_frac = zero_frac if zero_frac is not None else float(cdf(np.array([0.0]))[0])
        self.mean = mean

    def cdf(self, x):
        return self._cdf(np.asarray(x, dtype=float))

    def int_pmf(self):
        return np.diff(self.cdf(EDGES))

    def true_q(self, q):
        """Generalised inverse, then rounded to the integer the metric scores."""
        x = np.linspace(0, GRID[-1], 400_001)
        i = np.searchsorted(self.cdf(x), q)
        return int(round(float(x[min(i, len(x) - 1)])))

    def at_boundary(self, q, tol=2e-3):
        """True when F sits within tol of q at the true quantile: the quantile is
        then effectively ambiguous and no budget resolves it."""
        return abs(float(self.cdf(np.array([self.true_q(q)]))[0]) - q) < tol


def negbin(mu, k):
    d = stats.nbinom(k, k / (k + mu))
    return Head("negbin", f"NB  mu={mu} k={k}", lambda x: d.cdf(np.floor(x)), mean=mu)


def hsnb(p0, mu, k):
    d = stats.nbinom(k, k / (k + mu))
    def cdf(x):
        y = np.floor(x)
        return np.clip(np.where(y < 0, 0.0, p0 + (1 - p0) * d.cdf(np.maximum(y - 1, -1))), 0, 1)
    return Head("hsnb", f"HSNB  p0={p0} mu={mu}", cdf, zero_frac=p0,
                mean=(1 - p0) * (1 + mu))


def tweedie(mu, phi, rho, n=6_000_000, seed=0):
    """Compound Poisson-Gamma: atom at 0, continuous on (0, inf)."""
    rng = np.random.default_rng(seed)
    lam = mu ** (2 - rho) / (phi * (2 - rho))
    shape = (2 - rho) / (rho - 1)
    rate = 1.0 / (phi * (rho - 1) * mu ** (rho - 1))
    N = rng.poisson(lam, n)
    y = np.zeros(n)
    nz = N > 0
    y[nz] = rng.gamma(shape * N[nz], 1.0 / rate)
    ys = np.sort(y)
    cdf = lambda x: np.searchsorted(ys, np.asarray(x, dtype=float), side="right") / n
    return Head("tweedie", f"Tweedie  mu={mu} rho={rho}", cdf,
                zero_frac=float(np.exp(-lam)), mean=mu)


def rounded_pmf(head, S, q):
    """Exact pmf of round(qhat) on GRID."""
    k = int(np.ceil(S * q))
    return np.diff(stats.binom.sf(k - 1, S, head.cdf(EDGES)))


def stats_at(head, S, q, py, base_loss, tq):
    pmf = rounded_pmf(head, S, q)
    hit = float(pmf[GRID == tq].sum())
    mean = float((GRID * pmf).sum())
    sd = float(np.sqrt(((GRID - mean) ** 2 * pmf).sum()))
    nz = pmf > 1e-13
    loss = float(np.sum(pmf[nz] * np.array(
        [np.sum(py * 2 * np.abs((f - GRID) * ((GRID <= f) - q))) for f in GRID[nz]])))
    return hit, sd, 100 * (loss - base_loss) / base_loss


def required_S(head, q, py, base_loss, tq):
    """Smallest budget from which the target holds *and keeps holding*.

    Neither criterion is monotone in S: on a discrete support the hit rate dips
    wherever an order statistic straddles two integers, so "first S that passes"
    can report a fluke. Scanning down from the largest grid point and stopping at
    the first failure gives the budget you can actually rely on."""
    met = [stats_at(head, S, q, py, base_loss, tq) for S in S_GRID]
    need_hit = need_loss = None
    for i in range(len(S_GRID) - 1, -1, -1):
        hit, sd, infl = met[i]
        if hit >= HIT_TARGET:
            need_hit = S_GRID[i]
        else:
            break
    for i in range(len(S_GRID) - 1, -1, -1):
        hit, sd, infl = met[i]
        if infl <= LOSS_TARGET:
            need_loss = S_GRID[i]
        else:
            break
    return need_hit, need_loss


HEADS = [
    negbin(0.4, 0.5), negbin(1.0, 0.5), negbin(2.0, 1.0),
    tweedie(0.4, 1.5, 1.6), tweedie(1.0, 1.5, 1.6), tweedie(2.0, 1.5, 1.6),
    hsnb(0.80, 1.2, 1.0), hsnb(0.70, 2.0, 1.0), hsnb(0.85, 2.5, 1.0),
]

fmt = lambda v: (f"{v:,}" if v else "not reached")
report = {}

print("=" * 96)
print("DRAWS REQUIRED".center(96))
print(f"smallest S with hit rate >= {HIT_TARGET:.0%}  /  loss inflation <= {LOSS_TARGET:.0f}%".center(96))
print("=" * 96)
print(f"\n{'distribution':>28} {'zeros':>6} " +
      "  ".join(f"{'q'+str(q):>18}" for q in QLEVELS))
print(f"{'':>28} {'':>6} " + "  ".join(f"{'hit / loss':>18}" for q in QLEVELS))
for head in HEADS:
    py = head.int_pmf()
    row = f"{head.label:>28} {head.zero_frac:>5.0%} "
    entry = {}
    for q in QLEVELS:
        tq = head.true_q(q)
        base = float(np.sum(py * 2 * np.abs((tq - GRID) * ((GRID <= tq) - q))))
        nh, nl = required_S(head, q, py, base, tq)
        amb = head.at_boundary(q)
        entry[str(q)] = {"true_q": tq, "need_hit": nh, "need_loss": nl, "ambiguous": amb}
        cell = f"{fmt(nh) if not amb else 'ambiguous':>8} /{fmt(nl):>9}"
        row += f"  {cell:>18}"
    report[head.label] = {"family": head.family, "zero_frac": head.zero_frac, "levels": entry}
    print(row)

print("\n\n" + "=" * 96)
print("ACCURACY AT THE BUDGETS IN QUESTION".center(96))
print("=" * 96)
for S in [100, 200, 1000, 10000]:
    print(f"\n--- S = {S} draws " + "-" * (78 - len(str(S))))
    print(f"{'distribution':>28} " + "  ".join(f"{'q'+str(q)+' hit/sd':>16}" for q in QLEVELS))
    for head in HEADS:
        py = head.int_pmf()
        row = f"{head.label:>28} "
        for q in QLEVELS:
            tq = head.true_q(q)
            base = float(np.sum(py * 2 * np.abs((tq - GRID) * ((GRID <= tq) - q))))
            hit, sd, infl = stats_at(head, S, q, py, base, tq)
            row += f"  {hit:>6.0%} {sd:>8.2f}"
            report[head.label]["levels"][str(q)].setdefault("at_S", {})[str(S)] = {
                "hit": round(hit, 4), "sd": round(sd, 3), "infl": round(infl, 3)}
        print(row)

# full curves over the whole budget grid, for the figures
for head in HEADS:
    py = head.int_pmf()
    for q in QLEVELS:
        tq = head.true_q(q)
        base = float(np.sum(py * 2 * np.abs((tq - GRID) * ((GRID <= tq) - q))))
        curve = {"S": S_GRID, "hit": [], "sd": [], "infl": []}
        for S in S_GRID:
            hit, sd, infl = stats_at(head, S, q, py, base, tq)
            curve["hit"].append(round(100 * hit, 2))
            curve["sd"].append(round(sd, 3))
            curve["infl"].append(round(infl, 3))
        report[head.label]["levels"][str(q)]["curve"] = curve

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(report, f, indent=2)
print(f"\n\nsaved {OUT}")
