"""One look for every figure of the manuscript: seaborn's white background with grid, and a
single set of font sizes.

Every figure is drawn BASE_WIDTH inches wide and included at text width, so a font size here
maps to the same printed size in every figure. At 16 in printed on a ~6.3 in text width the
scale is ~0.39: tick labels of 19 pt print at ~7.5 pt, titles of 23 pt at ~9 pt. A figure
drawn wider calls `sizes(width)`, which scales the fonts so that they print the same.

    import plot_style
    FS = plot_style.apply()            # sets the style and the rcParams, returns the sizes
    ax.set_title("M5", fontsize=FS['title'])
"""
import matplotlib.pyplot as plt
import seaborn as sns

BASE_WIDTH = 16
SIZES = {'tick': 19, 'label': 21, 'title': 23, 'suptitle': 26, 'legend': 20, 'annot': 16}


def sizes(width=BASE_WIDTH):
    """Font sizes for a figure `width` inches wide, printing as the BASE_WIDTH ones do."""
    return {k: round(v * width / BASE_WIDTH, 1) for k, v in SIZES.items()}


def apply(width=BASE_WIDTH):
    """White grid (keeps matplotlib's colour cycle, so C0/C1/C2 keep meaning the heads)."""
    s = sizes(width)
    sns.set_style("whitegrid")
    plt.rcParams.update({
        'font.size': s['tick'],
        'xtick.labelsize': s['tick'], 'ytick.labelsize': s['tick'],
        'axes.labelsize': s['label'], 'axes.titlesize': s['title'],
        'legend.fontsize': s['legend'], 'legend.title_fontsize': s['legend'],
        'figure.titlesize': s['suptitle'],
        'axes.edgecolor': '0.3', 'axes.linewidth': 1.0,
        'grid.color': '0.88', 'grid.linewidth': 1.0,
        'pdf.fonttype': 42,
    })
    return s


# --- panels of a fixed printed size -------------------------------------------------------
# All figures are BASE_WIDTH wide and printed at text width, so a panel that is the same
# number of inches in two figures prints at the same size in both. `panel_layout` places the
# axes at fixed positions in inches (no gridspec, no tight_layout, which would resize them
# depending on the labels), and pins `bbox_inches='tight'` to the full figure, so cropping
# cannot rescale one figure relative to another.

# line plots of scores per quantile level (quantile curves, local vs global, context length);
# a cell is the quantile axis plus the narrow RMSSE axis on its right
LINES = dict(height=3.3, left=1.35, right=1.0, colgap=1.35)
# violin plots of the scores of the runs (Fig. 3, Appendix C)
VIOLINS = dict(height=3.6, left=1.25, right=0.6, colgap=0.9)
TWO_THREE = [[0.5, 1.5], [0, 1, 2]]          # two panels on top, three below


class Layout:
    def __init__(self, fig, panels, height, width):
        self.fig, self.panels, self.H, self.W = fig, panels, height, width

    def y(self, inches):
        """Figure fraction of a height given in inches from the bottom."""
        return inches / self.H


def panel_layout(rows, height, left, right, colgap, rowgap, top, bottom, ncols=3,
                 split=None, width=BASE_WIDTH):
    """A figure whose panels have a fixed size in inches.

    rows   -- per row, the column positions of its panels (0.5 centres a panel between the
              first two columns, as in the two-on-top-three-below layout)
    split  -- (ratios, gap): each panel is split into side-by-side axes, e.g. the quantile
              axis and the RMSSE axis
    top, bottom, rowgap -- inches above the panels (titles), below them (labels, legend) and
              between rows. Only the figure height depends on them, never the panel size.
    """
    from matplotlib.patches import Rectangle
    pw = (width - left - right - (ncols - 1) * colgap) / ncols
    H = top + bottom + len(rows) * height + (len(rows) - 1) * rowgap
    fig = plt.figure(figsize=(width, H))
    # an invisible frame over the whole figure: the tight bounding box is then the figure
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, fill=False,
                             linewidth=0, zorder=-100))
    panels = []
    for r, cols in enumerate(rows):
        y = H - top - (r + 1) * height - r * rowgap
        for c in cols:
            x = left + c * (pw + colgap)
            if split is None:
                panels.append(fig.add_axes([x / width, y / H, pw / width, height / H]))
                continue
            ratios, gap = split
            avail = pw - gap * (len(ratios) - 1)
            axs = []
            for k in ratios:
                w = avail * k / sum(ratios)
                axs.append(fig.add_axes([x / width, y / H, w / width, height / H]))
                x += w + gap
            panels.append(tuple(axs))
    return Layout(fig, panels, H, width)


def legend_rows(n, ncol):
    return -(-n // ncol)


def legend_height(n, ncol):
    """Inches taken by a framed legend of n entries in ncol columns."""
    return legend_rows(n, ncol) * 0.42 + 0.3
