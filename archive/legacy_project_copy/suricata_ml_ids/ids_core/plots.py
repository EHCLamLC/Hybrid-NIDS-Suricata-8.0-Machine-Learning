"""Plot helpers (matplotlib only). Figures are saved as PNG under outputs/figures/.

Colours: a colour-blind-checked categorical order (blue, orange, aqua, yellow, magenta)
in fixed class order, one-hue blue ramp for magnitudes, blue-grey-red for correlations.
Text always uses ink colours; colour is never the only way to tell series apart
(legends, axis labels or direct labels are always present).
"""
from __future__ import annotations

import sys

import matplotlib

if "ipykernel" not in sys.modules:      # scripts: render off-screen; notebooks keep inline display
    matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib.colors import LinearSegmentedColormap   # noqa: E402

from . import config as C                # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CLASS_COLORS = dict(zip(C.CLASSES, PALETTE))
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", [SURFACE, "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#b8302f"])

_READY = False


def setup() -> None:
    global _READY
    if _READY:
        return
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK, "axes.labelcolor": INK_2, "axes.labelsize": 10,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })
    _READY = True


def figure(ncols: int = 1, nrows: int = 1, width: float = 7.0, height: float = 4.0, **kw):
    setup()
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), **kw)
    return fig, axes


def save(fig, name: str):
    C.ensure_dirs()
    path = C.FIG_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _fmt(value, fmt: str) -> str:
    return fmt.format(value) if np.isfinite(value) else "n/a"


def hbar(ax, labels, values, color=PALETTE[0], fmt="{:,.0f}", title=None, xlabel=None, log=False):
    """Horizontal bars, largest at the top, value at the bar tip."""
    labels, values = list(labels), np.asarray(values, dtype=float)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.62, color=color)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    if log:
        ax.set_xscale("log")
    vmax = np.nanmax(values) if len(values) else 1
    for yi, v in zip(y, values):
        if np.isfinite(v):
            ax.text(v * (1.05 if log else 1) + (0 if log else vmax * 0.01), yi, _fmt(v, fmt),
                    va="center", ha="left", fontsize=8.5, color=INK_2,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6))
    if not log:
        ax.set_xlim(0, vmax * 1.18 if vmax > 0 else 1)
    finish(ax, title=title, xlabel=xlabel)


def grouped_bars(ax, groups, series: dict, colors=None, fmt="{:,.0f}", log=False,
                 title=None, ylabel=None, label_values=True, legend=True, legend_loc="best"):
    """Vertical grouped bars: one group per category, one bar per series (legend always shown)."""
    groups = list(groups)
    k = len(series)
    width = 0.8 / k
    x = np.arange(len(groups))
    colors = colors or PALETTE
    for i, (name, vals) in enumerate(series.items()):
        vals = np.asarray(vals, dtype=float)
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, vals, width=width * 0.9, color=colors[i], label=name)
        if label_values:
            for xi, v in zip(pos, vals):
                if np.isfinite(v) and v > 0:
                    ax.text(xi, v * (1.08 if log else 1.0), _fmt(v, fmt), ha="center", va="bottom",
                            fontsize=7.5, color=INK_2, rotation=0)
    ax.set_xticks(x, groups)
    ax.grid(axis="x", visible=False)
    if log:
        ax.set_yscale("log")
    finish(ax, title=title, ylabel=ylabel, legend=legend, legend_loc=legend_loc)


def legend_below(fig, ax, ncol: int = 4):
    """One legend for a multi-panel figure, under the panels (never on top of the data)."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.04))


def heatmap(ax, matrix, row_labels, col_labels, cmap=SEQ, vmin=None, vmax=None, fmt="{:,.0f}",
            annotate=True, title=None, xlabel=None, ylabel=None, colorbar_label=None, fontsize=8):
    m = np.asarray(matrix, dtype=float)
    im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=45 if len(col_labels) > 6 else 0,
                  ha="right" if len(col_labels) > 6 else "center")
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if annotate:
        lo = np.nanmin(m) if vmin is None else vmin
        hi = np.nanmax(m) if vmax is None else vmax
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                if not np.isfinite(v):
                    continue
                rgba = cmap((v - lo) / (hi - lo) if hi > lo else 0.0)
                lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                ax.text(j, i, _fmt(v, fmt), ha="center", va="center", fontsize=fontsize,
                        color="white" if lum < 0.5 else INK)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8)
    if colorbar_label:
        cb.set_label(colorbar_label, color=INK_2)
    finish(ax, title=title, xlabel=xlabel, ylabel=ylabel)


def finish(ax, title=None, xlabel=None, ylabel=None, legend=False, legend_loc="best"):
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if legend:
        ax.legend(loc=legend_loc)


def vline(ax, x, text, color=INK_2, y_text=0.04, ha="left"):
    """A labelled vertical marker (e.g. a chosen threshold)."""
    ax.axvline(x, color=color, linewidth=1.2)
    ax.text(x, y_text, f" {text}", transform=ax.get_xaxis_transform(), color=INK, fontsize=8,
            ha=ha, va="bottom", rotation=90)
