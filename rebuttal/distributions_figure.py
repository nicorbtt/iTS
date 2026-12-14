"""The three output distributions, with their parameters written in each panel.

Same figure as the "plot distr" cell of `src/results.ipynb`
(`figures/distributions_comparison.pdf`), same parameters, plus a legend in the corner of
each panel naming the distribution drawn in each shade. All five have mean 3 and
variance about 15; the two HSNB are refitted to match exactly (`hsnb_from_moments`).

The legends give the parameter values only, in the notation of the paper (Sec. 2.4),
not torch's:

* NegBin(r, p): mean r (1-p) / p, variance mean / p. Torch's
  `NegativeBinomial(total_count=r, probs=q)` is the same distribution with q = 1 - p.
* HSNB(pi, r, p): P(Y = 0) = 1 - pi, P(Y = y) = pi NegBin(y - 1; r, p) for y >= 1. The
  gluonts class takes (r, logit, pi_0) with pi_0 = P(Y = 0) = 1 - pi and logit = log(q/(1-q)).
* Tw(mu, phi, rho): mean mu, variance phi mu^rho, 1 < rho < 2.

The code below builds the distributions in torch's parametrisation; only the labels
are converted.

    python rebuttal/distributions_figure.py
"""
from __future__ import annotations

import math
import os
import sys

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from torch.distributions import NegativeBinomial

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "packages", "gluon-ts", "src"))
from gluonts.torch.distributions import Tweedie, HurdleShiftedNegativeBinomial  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style  # noqa: E402
FS = plot_style.sizes()


OUT = os.path.join(REPO, "figures", "distributions_comparison_params.pdf")

# The parameters of the notebook cell, except HSNB (see below).
NEGBIN = (.75, .8)
TWEEDIE, TWEEDIE_ALT = (3., 4.5, 1.1), (3., 2.9, 1.5)


def hsnb_from_moments(mean, var, pi0):
    """(r, logit, pi_0) of the HSNB with the given mean, variance and mass at zero.

    Y = 0 w.p. pi_0, else 1 + X with X ~ NegBin(r, p), E[X] = m = r p / (1-p) and
    Var[X] = m / (1-p). Matching E[Y] and E[Y^2] gives m and Var[X], hence p and r.
    The three moments fix the distribution, so there is one HSNB per (mean, var, pi_0).
    """
    m = mean / (1 - pi0) - 1
    var_x = (var + mean ** 2) / (1 - pi0) - (1 + m) ** 2
    p = 1 - m / var_x
    return m * (1 - p) / p, math.log(p / (1 - p)), pi0


# Same mean and variance as the NegBin and the Tweedies; mass at zero as the two Tweedies.
HSNB, HSNB_ALT = hsnb_from_moments(3., 15., .5), hsnb_from_moments(3., 15., .3)

BW, X_MAX = 0.35, 15
SHIFT = BW / 2


def label(params):
    """The parameters only (the panel title names the distribution), two decimals."""
    return ", ".join(f"${sym}={val:.2f}$" for sym, val in params)


def negbin_label(r, q):
    """torch's (total_count, probs) -> the paper's NegBin(r, p), p = 1 - probs."""
    return label([("r", r), ("p", 1 - q)])


def hsnb_label(r, logit, pi0):
    """gluonts' (r, logit, pi_0) -> the paper's HSNB(pi, r, p)."""
    q = 1 / (1 + math.exp(-logit))
    return label([(r"\pi", 1 - pi0), ("r", r), ("p", 1 - q)])


def tweedie_label(mu, phi, rho):
    """The paper's Tw(mu, phi, rho)."""
    return label([(r"\mu", mu), (r"\phi", phi), (r"\rho", rho)])


def corner_legend(ax, entries, density=False):
    """(colour, label) pairs, below the panel (inside, they hide the mass at zero).

    With `density`, each entry shows the bar of the mass at zero and the line of the
    density on the positive values, as drawn in the Tweedie panel.
    """
    handles = [Patch(facecolor=c, edgecolor='black') for c, _ in entries]
    if density:
        handles = [(h, Line2D([], [], color=c, linewidth=2)) for h, (c, _) in zip(handles, entries)]
    leg = ax.legend(handles=handles, labels=[l for _, l in entries],
                    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
                    loc='upper center', bbox_to_anchor=(0.5, -0.25), fontsize=FS['legend'],
                    frameon=True, handlelength=2.6 if density else 1.2, labelspacing=0.8)
    leg.set_in_layout(False)        # tight_layout keeps the panels; savefig adds the legends


def main():
    plot_style.apply()
    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(16, 4.8), sharey=True)

    x_int = torch.arange(0, X_MAX + 1)
    x_cont = torch.linspace(.01, X_MAX, 200)

    axes[0].bar(x_int, NegativeBinomial(*NEGBIN).log_prob(x_int).exp(), width=BW,
                color='gray', edgecolor='black')
    corner_legend(axes[0], [('gray', negbin_label(*NEGBIN))])

    axes[1].bar(x_int + SHIFT, HurdleShiftedNegativeBinomial(*HSNB_ALT).log_prob(x_int).exp(),
                width=BW, color='gray', edgecolor='black')
    axes[1].bar(x_int - SHIFT, HurdleShiftedNegativeBinomial(*HSNB).log_prob(x_int).exp(),
                width=BW, color='lightgray', edgecolor='black')
    corner_legend(axes[1], [('lightgray', hsnb_label(*HSNB)), ('gray', hsnb_label(*HSNB_ALT))])

    axes[2].plot(x_cont + SHIFT, Tweedie(*TWEEDIE_ALT).log_prob(x_cont).exp(), color="gray", linewidth=2)
    axes[2].bar([0. + SHIFT], Tweedie(*TWEEDIE_ALT).log_prob(torch.tensor([0.])).exp(), width=BW,
                color='gray', edgecolor='black')
    axes[2].plot(x_cont + SHIFT, Tweedie(*TWEEDIE).log_prob(x_cont).exp(), color="lightgray", linewidth=2)
    axes[2].bar([0. - SHIFT], Tweedie(*TWEEDIE).log_prob(torch.tensor([0.])).exp(), width=BW,
                color='lightgray', edgecolor='black')
    corner_legend(axes[2], [('lightgray', tweedie_label(*TWEEDIE)),
                            ('gray', tweedie_label(*TWEEDIE_ALT))], density=True)

    for ax in axes:
        ax.tick_params(axis='both', which='major', labelsize=FS['tick'])
        ax.set_xlabel('y', fontsize=FS['label'])
        ax.set_xlim(0 - 1.5 * BW, X_MAX + 1.5 * BW)
    axes[0].set_ylabel('p(y)', fontsize=FS['label'])
    axes[0].set_title('Negative binomial', fontsize=FS['title'])
    axes[1].set_title('HSNB', fontsize=FS['title'])
    axes[2].set_title('Tweedie', fontsize=FS['title'])

    title = fig.suptitle('Distribution heads', fontsize=FS['suptitle'])
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches='tight', 
                bbox_extra_artists=[title] + [ax.get_legend() for ax in axes])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
