"""The figures of the statistics notebooks (00 to 05), in the style of SkewerJAX-core
(``skewerjax.utils.plotting``: ``use_style``, the palette, the colour maps, the labels, the panel letters), and the
architecture of this repository (``plot_dag``: ``dag.STATS_DAG``).

Import the style from ``skewerjax.utils.plotting`` and the figures from here; the theme's colours (``FG``, ``BG``,
``DIM``) follow ``use_style`` in both modules."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerBase
from skewerjax.utils import plotting as _style
from skewerjax.utils.plotting import (  # noqa: F401
    CMAPS,
    ENTITY_COLORS,
    FONT_MIN,
    LABELS,
    LEGEND_ZORDER,
    LINE_COLOR_ORDER,
    LINE_STYLES,
    NEON_COLORS,
    PALETTE,
    PALETTE_CYCLE,
    _check_option,
    _density_norm,
    _halo,
    _legend,
    _register_tol_cmaps,
    dark_axes,
    neon_legend,
    neon_line,
    residual_band,
    species_name,
    ten_power_formatter,
    use_style,
    velocity_arrow_scale,
    velocity_key_speed,
)

from skewerjax_stats.binning import bin_centres, bin_index, hybrid_k_edges  # noqa: F401 (hybrid_k_edges: re-exported)
from skewerjax_stats.grid3d import MU_WEDGES  # noqa: F401 (MU_WEDGES: re-exported)
from skewerjax_stats.line_lags import fold_periodic  # noqa: F401 (re-exported)
from skewerjax_stats.orders import ZERO_ORDER_KEY
from skewerjax_stats.theory import integral_constraint, pair_imprint

# The theme's colours (FG, BG, DIM, THEME) are rebound by ``use_style``: it updates this module too.
BG = DIM = FG = None
_style.register_themed(__name__)

_MARKER_CYCLE = ("o", "s", "^", "v", "D", "P", "X", "<", ">")
_LS_CYCLE = ("-", "--", "-.", ":", (0, (5, 1.5, 1, 1.5)), (0, (1, 1)))
# Characteristic scales, one style in every figure (``scale_style``): the BAO (the maxima in k, the r_BAO line, the ring of
# the maps, its periodic images) grey, dotted and broad; a pair of lines (``PAIR_COLORS``) thinner, in its own colour: the
# spot (its separation itself) solid, its echoes dashed (+) and dotted (-). Nothing else is dotted grey; grey is left out of
# the pairs' colours for that reason.
SCALE_STYLES = {
    "bao": dict(ls=":", lw=2.2),
    "spot": dict(ls="-", lw=1.4),
    "plus": dict(ls="--", lw=1.4),
    "minus": dict(ls=":", lw=1.4),
}
PAIR_COLOR_ORDER = ("blue", "red", "green", "yellow", "cyan", "purple")  # further pairs of a bundle, in this order
PAIR_COLORS = {  # the pairs of the default lines; a pair keeps its colour whatever the other lines of the bundle
    ("HI-LyA", "SiIII-1206"): "blue",
    ("HI-LyA", "SiII-1193"): "red",
    ("HI-LyA", "SiII-1190"): "green",
    ("SiIII-1206", "SiII-1193"): "yellow",
    ("SiIII-1206", "SiII-1190"): "cyan",
    ("SiII-1193", "SiII-1190"): "purple",
}
_MARK = dict(ls="-.", lw=1.4)  # the other labelled vertical lines (bin transitions, trusted ranges): ``_mark_lines``


def figure_saver(folder, *, fmt: str = "png", dpi: float | None = None):
    """``save(name, figs=None)``, which writes figures to ``folder`` (created at the first one; relative to the working
    directory, ``notebooks/`` in the notebooks): the current figure as ``folder/name.fmt``, or the figures ``figs`` under as
    many names. A file of the same name is replaced. Call it before ``plt.show()``, which closes the figure. Returns the
    path (the list of paths for several names).

    fmt : any format of ``savefig`` ("png", "pdf", ...). dpi : default that of the style (``savefig.dpi``)."""
    folder = Path(folder)

    def save(name, figs=None):
        single = isinstance(name, str)
        names = [name] if single else list(name)
        figs = [plt.gcf() if figs is None else figs] if single else list(figs)
        paths = [folder / f"{n}.{fmt}" for n in names]
        for path, fig in zip(paths, figs, strict=True):
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=dpi, bbox_inches="tight")  # cropped as the notebook shows it
        return paths[0] if single else paths

    return save


def scale_style(kind: str, color=None) -> dict:
    """The line style of a characteristic scale (``SCALE_STYLES``): kind "bao" (grey, following the theme: ``DIM``) or, in
    the colour of a pair (``color``: ``line_pairs``), "spot", "plus" or "minus"."""
    if kind not in SCALE_STYLES:
        raise ValueError(f"kind must be one of {tuple(SCALE_STYLES)}, got {kind!r}.")
    return dict(SCALE_STYLES[kind], color=DIM if kind == "bao" else (FG if color is None else color))


# --------------------------------------------------------------------------- 1D statistics by order and term (notebook 02)
ORDER_COLORS = [PALETTE[k] for k in ("grey", "purple", "blue", "green", "yellow", "cyan", "red")]  # by order n (cycled)
ORDER_MARKERS = ("o", "o", "o", "s", "^", "v", "D", "P", "X")  # by order n: a new shape past the colours (N lines: 2N + 1 orders)
ORDER_MARKERS_ONE = ("X", "D", "o", "s", "^", "v", "P", "*", "h")  # by order n when the colours are the wedges' (one panel)


def _as_ensemble(stats):
    """An ``OverfluxStatistics1D`` (one set of skewers: no error) or a ``skewerjax_stats.ensemble_1d`` result, as the latter."""
    if hasattr(stats, "summary"):
        from skewerjax_stats import ensemble_1d

        return ensemble_1d([stats.summary()])
    return stats


def _labels_1d(unit: str) -> dict:
    """The axis labels of the 1D statistics along the line of sight: in velocity units (``unit="km/s"``, the overflux,
    ``LABELS``) or in comoving units (``"cMpc"``, the density along the skewers, notebook 02, Part C)."""
    _check_option("unit", unit, ("km/s", "cMpc"))
    if unit == "km/s":
        return dict(P=LABELS["P1D"], k=LABELS["k"], lag=LABELS["lag"])
    return dict(
        P=r"$P_{\rm 1D}\ [\mathrm{cMpc}]$", k=r"$k_\parallel\ [\mathrm{cMpc^{-1}}]$", lag=r"$\Delta x_\parallel\ [\mathrm{cMpc}]$"
    )


def _display_axis(ens, kind: str, max_lag, lag_bin: int, k_edges=None):
    """The display bins of P1D (``k_edges`` if given, e.g. ``skewerjax_stats.set_k_edges`` along the line of sight; else
    None: the native modes, ``_display_binned``) or xi1D (lags 0 .. max_lag in bins of ``lag_bin`` pixels; 1: every
    lag): (x, edges)."""
    if kind == "P":
        k = np.asarray(ens["k"])
        return k, None if k_edges is None else np.asarray(k_edges, dtype=float)
    lags = np.abs(np.asarray(ens["lags"]))  # |lag|: the symmetric curves, and the lag v_per / 2 stored at -v_per / 2
    d = float(lags[-1] - lags[-2])
    top = 0.5 * (lags.size * d) if max_lag is None else float(max_lag)
    return lags, np.arange(-0.5 * d, top + d, lag_bin * d)


def _binned(x, each, edges, *, per_box: bool = False, x_bin: str = "weighted"):
    """Mean over the realisations (n_real, ..., N) of the means in the bins of x: (centres, mean, error of the mean) and,
    with ``per_box``, the binned values of every realisation (n_real, ..., n_bins). The centres: ``x_bin`` "weighted"
    (default: the mean of the x in each bin, the modes or lags it holds), "linear" or "log" (``bin_centres``)."""
    j = bin_index(x, edges)
    nb = edges.size - 1
    ok = j >= 0
    cnt = np.bincount(j[ok], minlength=nb).astype(float)
    xc = bin_centres(edges, x_bin, np.bincount(j[ok], weights=x[ok], minlength=nb) / np.maximum(cnt, 1))
    flat = np.asarray(each)[..., ok].reshape(-1, int(ok.sum()))
    b = np.stack([np.bincount(j[ok], weights=f, minlength=nb) for f in flat]) / np.maximum(cnt, 1)
    b = b.reshape(np.shape(each)[:-1] + (nb,))
    n = b.shape[0]
    err = b.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full(b.shape[1:], np.nan)
    keep = cnt > 0
    if per_box:
        return xc[keep], b.mean(0)[..., keep], err[..., keep], b[..., keep]
    return xc[keep], b.mean(0)[..., keep], err[..., keep]


def _native_modes(k, each, *, per_box: bool = False):
    """As ``_binned`` on the native DFT modes, one point per mode k_m = 2 pi m / v_per, m = 1 .. N_pix / 2 (k = 0, the
    mean, left out; no averaging): (k, mean over the realisations, std(ddof=1) / sqrt(n_real)) and, with ``per_box``,
    every realisation (n_real, ..., n_modes)."""
    k = np.asarray(k, dtype=float)
    keep = k > 0
    b = np.asarray(each)[..., keep]
    n = b.shape[0]
    err = b.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full(b.shape[1:], np.nan)
    if per_box:
        return k[keep], b.mean(0), err, b
    return k[keep], b.mean(0), err


def _display_binned(x, each, edges, *, per_box: bool = False, x_bin: str = "weighted"):
    """``_binned`` in ``edges``, or with ``edges`` None the native modes (``_native_modes``: P1D's default)."""
    if edges is None:
        return _native_modes(x, each, per_box=per_box)
    return _binned(x, each, edges, per_box=per_box, x_bin=x_bin)


_DENSE_MODES = 200  # more points than this on a P1D panel (the native modes up to pi / dv): smaller markers, thinner lines
_MS_DENSE = 2.0


EACH_LABEL = "each box ({n})"  # the legend of the faint lines of every realisation ({n}: their number); e.g. notebook 04:
# "each line of sight ({n}, not independent)"


def _each_label(each_label, n: int) -> str:
    """The legend of the faint lines of every realisation: ``each_label`` (default ``EACH_LABEL``) with {n} = n."""
    return (EACH_LABEL if each_label is None else each_label).format(n=n)


def _with_errors(ax, x, y, e, color, kind: str, label=None, each=None, marker: str = "o", **kw):
    """The mean with its error as points (``marker``) with error bars, joined by a thin line of the same colour, above
    every realisation ``each`` (n, N) as a thin faint line and above the order totals; smaller points for xi (dense
    lags) and for P on more than ``_DENSE_MODES`` modes (the native modes)."""
    if each is not None:
        for yy in each:
            ax.plot(x, yy, color=color, **_EACH)
    e = None if np.all(~np.isfinite(e)) else e
    size = dict(ms=_MS_SMALL, capsize=2.5, elinewidth=1.6) if kind == "P" else dict(ms=3.5, capsize=1.5, elinewidth=1.2)
    lw = 1.0
    if kind == "P" and np.size(x) > _DENSE_MODES:
        size, lw = dict(ms=_MS_DENSE, capsize=0.0, elinewidth=0.6), 0.6
    ax.errorbar(x, y, e, color=color, fmt=marker + "-", lw=lw, label=label, zorder=5, **size, **kw)


def _symlog_decades(ax, linthresh: float):
    """A symmetric-log y axis with ticks at 0 and at +/- the decades above the linear threshold only (the labels of
    +/- linthresh and 0 would overlap), labelled 10^n."""
    ax.set_yscale("symlog", linthresh=linthresh)
    lo, hi = ax.get_ylim()
    top = max(abs(lo), abs(hi), linthresh)
    first = np.ceil(np.log10(linthresh))
    exps = np.arange(first + 1, np.floor(np.log10(top)) + 1)
    if exps.size == 0:
        exps = np.array([first])
    ticks = [0.0] + [sg * 10.0**e for e in exps for sg in (1.0, -1.0) if lo <= sg * 10.0**e <= hi]
    ax.set_yticks(sorted(ticks))
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(ten_power_formatter))
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())


def plot_orders_superimposed(
    stats,
    kind: str = "P",
    *,
    max_lag=None,
    delta_v_list=None,
    linthresh=None,
    lag_bin: int = 4,
    k_edges=None,
    x_bin: str = "weighted",
    each: bool = True,
    unit: str = "km/s",
    k_scale: str = "log",
    each_label: str | None = None,
    quantity: str = "xi",
    y_scale: str = "linear",
    kms_per_cMpc: float | None = None,
    line_ids=None,
    axes=None,
    figsize=(12, 9),
):
    """P1D or xi1D of a composite overflux split by order |A| + |B|, all orders on one panel; the sum of the orders over
    the total, and (sum - total) / max |total| below (rounding error only).

    stats : ``skewerjax_stats.ensemble_1d`` of many realisations (the mean, with the error of the mean: points with error
    bars, joined by thin lines; every realisation faint with ``each``) or one ``OverfluxStatistics1D``. The total and
    the sum of the orders, the reference the orders add up to, are lines. P: symlog y against log k, on the native
    modes k_m = 2 pi m / v_per, m = 1 .. N_pix / 2 (default, no rebinning; small points beyond ``_DENSE_MODES``), or
    binned for display in ``k_edges`` (opt-in, e.g. ``set_k_edges`` of the line of sight); xi: linear, lags 0 .. max_lag (default half the period) in bins of ``lag_bin`` pixels
    (1: every lag). x_bin : where each bin is drawn ("weighted" default: the mean of its modes or lags; "linear", "log";
    ``skewerjax_stats.bin_centres``). delta_v_list : line offsets [the unit of the lags] of the lines ``line_ids`` (default
    the first lines of ``simulations.LINE_IDS``): for xi, solid lines in the pairs' colours at every separation folded into
    half the period, each named by its line (``_separation_lines``). quantity : of xi, "xi" (default) or "r2xi", r^2 xi with r = lag / u
    (``kms_per_cMpc`` = u; the lag itself without it); y_scale : of xi, "linear" (default) or "symlog" (``linthresh``). unit : "km/s" (the overflux) or "cMpc" (the density along
    the skewers): the axis labels (``_labels_1d``); k_scale : "log" (default) or "linear", the k axis of P; each_label :
    the legend of the faint realisations (``EACH_LABEL``, "{n}" their number). Returns (fig, (main, residual)).
    """
    if kind not in ("P", "xi"):
        raise ValueError(f"kind must be 'P' or 'xi', got {kind!r}.")
    _check_option("k_scale", k_scale, ("log", "linear"))
    ens = _as_ensemble(stats)
    x, edges = _display_axis(ens, kind, max_lag, lag_bin, k_edges)
    xc, tot, tot_e = _display_binned(x, ens[f"{kind}_total_each"], edges, x_bin=x_bin)
    _, orders, orders_e, orders_b = _display_binned(x, ens[f"{kind}_order_each"], edges, per_box=True, x_bin=x_bin)
    show_each = each and orders_b.shape[0] > 1
    scale = float(np.max(np.abs(tot))) or 1.0
    wt = _xi1d_weight(xc, kind, quantity, kms_per_cMpc)
    tot, orders, orders_e = wt * tot, wt * orders, wt * orders_e
    orders_b = wt * orders_b
    scale_w = float(np.max(np.abs(tot))) or 1.0
    if axes is None:
        fig, axes = plt.subplots(
            2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [3, 1.2]}, layout="constrained"
        )
    ax0, ax1 = axes
    for n, (y, e) in enumerate(zip(orders, orders_e)):
        if np.max(np.abs(y)) > 1e-12 * scale_w:
            c = ORDER_COLORS[n % len(ORDER_COLORS)]
            mk = ORDER_MARKERS[n % len(ORDER_MARKERS)]
            _with_errors(
                ax0,
                xc,
                y,
                e,
                c,
                kind,
                label=rf"$\mathcal{{O}}({n})$",
                each=orders_b[:, n] if show_each else None,
                marker=mk,
                mfc=c if n < len(ORDER_COLORS) else "none",
            )
    ax0.plot(xc, tot, lw=3.0, color=FG, alpha=0.6, label="total", zorder=3)
    ax0.plot(xc, orders.sum(0), lw=1.5, ls="--", color=PALETTE["red"], label=r"$\sum$ orders", zorder=4)
    total_sum = np.asarray(ens[f"{kind}_order"]).sum(0)
    full = np.asarray(ens[f"{kind}_total"])
    top = x[-1] if edges is None else edges[-1]
    sel = (x > 0) & (x <= top) if kind == "P" else (x >= 0) & (x <= top)
    ax1.plot(x[sel], ((total_sum - full) / scale)[sel], lw=1.2, color=PALETTE["red"])
    ax1.axhline(0.0, color=FG, lw=1.0, ls=":")
    lab = _labels_1d(unit)
    if kind == "P":
        ax0.set_xscale(k_scale)
        _symlog_decades(ax0, 1e-3 * scale if linthresh is None else linthresh)
        ax0.set_ylabel(lab["P"])
        ax1.set_xlabel(lab["k"])
    else:
        ax0.set_ylabel(_xi1d_label(quantity, kms_per_cMpc, unit))
        ax1.set_xlabel(lab["lag"])
        ax0.set_xlim(0.0, 0.5 * x.size * abs(float(x[1] - x[0])) if max_lag is None else float(max_lag))  # up to half the period
        _xi1d_y_scale(ax0, y_scale, orders, linthresh)
        if delta_v_list is not None:
            _separation_lines((ax0, ax1), ens, delta_v_list, line_ids)
    ax0.axhline(0.0, color=DIM, lw=0.8)
    ax1.set_ylabel(r"$\Delta / \max|{\rm tot}|$")
    if show_each:
        ax0.plot([], [], color=DIM, lw=1.2, alpha=0.5, label=_each_label(each_label, orders_b.shape[0]))
    if kind == "xi" and delta_v_list is not None:  # above the panel: the names of the pairs stay free
        top = 1.13 if kms_per_cMpc is not None else 1.01
        _legend(ax0, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, top), fontsize=FONT_MIN["legend"])
    else:
        _legend(ax0, frameon=False, ncol=2, fontsize=FONT_MIN["legend"])
    return ax0.figure, np.array([ax0, ax1])


def _xi1d_weight(x, kind: str, quantity: str, kms_per_cMpc):
    """The weight of xi1D at the lags x: 1, or r^2 with r = x / u (``quantity="r2xi"``; u = ``kms_per_cMpc``, or the lag
    itself on an axis without it); 1 for P."""
    _check_option("quantity", quantity, tuple(_MAP_QUANTITY))
    if kind != "xi" or quantity == "xi":
        return 1.0
    return (np.asarray(x, dtype=float) / (1.0 if kms_per_cMpc is None else float(kms_per_cMpc))) ** 2


def _xi1d_label(quantity: str, kms_per_cMpc, unit: str) -> str:
    """The y label of xi1D: xi, or r^2 xi in cMpc^2 (r in the unit of the lags without u, on an axis in km/s)."""
    if quantity == "xi":
        return LABELS["xi"]
    return (
        r"$r^2\xi_{\rm 1D}$ [cMpc$^2$]" if kms_per_cMpc is not None or unit == "cMpc" else r"$r^2\xi_{\rm 1D}$ [km$^2$ s$^{-2}$]"
    )


def _xi1d_y_scale(ax, y_scale: str, values, linthresh=None):
    """The y scale of a panel of xi1D (``_y_scale``): "linear" or "symlog"."""
    _check_option("y_scale", y_scale, ("linear", "symlog"))
    if y_scale != "linear":
        _y_scale(ax, y_scale, values, linthresh=linthresh)


_PAIR_LABEL_SIZE = FONT_MIN["annotation"] + 2  # the names of the pairs on the 1D figures


def _pair_labels(ax, items, *, y: float = 0.97, gap: float = 0.032, drop: float = 0.3):
    """The names of the pairs by their lines: ``items`` [(x, pair of ``line_pairs``)], each text vertical at the top of
    ``ax``, in the pair's colour with a halo (no "Delta v"); those closer than ``gap`` (axes fraction: about the height of
    the text) are stacked downwards by ``drop``, at most three levels."""
    to_frac = lambda x: ax.transAxes.inverted().transform(ax.transData.transform((x, 0.0)))[0]  # noqa: E731
    last = {}
    for x, pr in sorted(items, key=lambda it: it[0]):
        f = to_frac(x)
        free = [lv for lv in range(3) if f - last.get(lv, -np.inf) >= gap]
        level = free[0] if free else min(last, key=last.get)  # all taken: the level whose last label lies furthest back
        last[level] = f
        ax.text(
            x,
            y - drop * level,
            pr["text"],
            transform=ax.get_xaxis_transform(),
            rotation=90,
            ha="right",
            va="top",
            color=pr["color"],
            fontsize=_PAIR_LABEL_SIZE,
            path_effects=_halo(),
            zorder=11,
        )


def _separation_lines(axes, ens, delta_v_list, line_ids=None):
    """The spot of every pair in xi1D: a solid vertical line in the pair's colour (``scale_style``, ``line_pairs``) at every
    separation of the line offsets ``delta_v_list`` of the lines ``line_ids``, folded into half the period of the lags of
    ``ens`` (the cross term of two lines puts a peak of xi1D there), named on the first axes (``_pair_labels``)."""
    period = float(len(ens["lags"]) * (ens["lags"][1] - ens["lags"][0]))
    ids, offs = _pair_inputs(delta_v_list, line_ids)
    prs = [p for p in line_pairs(ids, offs, period) if p["fold"] > 0]
    axes = np.atleast_1d(axes)
    for pr in prs:
        for a in axes:
            a.axvline(pr["fold"], zorder=2, **scale_style("spot", pr["color"]))
    _pair_labels(axes[0], [(pr["fold"], pr) for pr in prs])


def _imprint_lines(axes, prs, kind: str, *, n_harmonics=None) -> dict:
    """The Fourier imprint of the pairs ``prs`` (``line_pairs``, their ``fold`` in the inverse unit of the k axis): solid
    vertical lines in each pair's colour at ``skewerjax_stats.pair_imprint`` (``kind`` "p1d" or "iso", ``n_harmonics``),
    inside the drawn range of ``axes[0]`` only; a key names them (``_pair_key``, ``_pair_key_below``: the first maxima of
    several pairs bunch up at low k, too close to be labelled one by one). Returns {pair text: k drawn}. The limits of the
    axes do not change."""
    axes = np.atleast_1d(axes)
    lo, hi = sorted(axes[0].get_xlim())
    drawn = {}
    for pr in prs:
        k = pair_imprint(pr["fold"], hi, kind=kind, k_min=lo, n_harmonics=n_harmonics)
        drawn[pr["text"]] = k
        for x in k:
            for a in axes:
                a.axvline(x, zorder=2, **scale_style("spot", pr["color"]))
    return drawn


def _pair_key_below(ax, prs):
    """A key below the axes ``ax`` (kept in the layout, past its x label) naming the pairs ``prs`` in their colours, at the size of
    the labels of the pairs. Returns the legend."""
    h = [mpl.lines.Line2D([], [], color=p["color"], lw=3.0) for p in prs]
    leg = _legend(
        ax,
        h,
        [p["text"] for p in prs],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        borderaxespad=3.4,
        ncol=3,
        fontsize=_PAIR_LABEL_SIZE,
    )
    for t, p in zip(leg.get_texts(), prs):
        t.set_color(p["color"])
    return leg


def _pair_key(ax, prs, *, loc: str = "upper right", marker=None, extra=()):
    """A legend of one column naming the pairs ``prs`` (``line_pairs``) in their colours: their line, or ``marker``; ``extra``
    (handles, labels) entries above them, in the foreground colour. Returns the legend."""
    h, lab = (list(x) for x in extra) if extra else ([], [])
    n0 = len(h)
    for p in prs:
        kw = dict(ls="none", marker=marker, ms=10, mfc="none", mec=p["color"], mew=2.0) if marker else dict(lw=3.0)
        h.append(mpl.lines.Line2D([], [], color=p["color"], **kw))
        lab.append(p["text"])
    leg = _legend(ax, h, lab, loc=loc, ncol=1, fontsize=FONT_MIN["annotation"], handler_map={tuple: _handler_tuple()})
    for t, p in zip(leg.get_texts()[n0:], prs):
        t.set_color(p["color"])
    return leg


def _handler_tuple():
    from matplotlib.legend_handler import HandlerTuple

    return HandlerTuple(ndivide=1)


def _axis_pairs(delta_v, line_ids, k, *, unit: str = "km/s", kms_per_cMpc=None, pairs="all") -> list:
    """The pairs of the lines ``line_ids`` with offsets ``delta_v`` [km/s], in the units of a 1D axis: its modes ``k`` give
    the period, 2 pi / k[1], and with ``unit="cMpc"`` the offsets are divided by u = ``kms_per_cMpc``."""
    ids, offs = _pair_inputs(delta_v, line_ids)
    if unit == "cMpc":
        if kms_per_cMpc is None:
            raise ValueError("the imprint of the pairs on a comoving axis needs kms_per_cMpc (u).")
        offs = offs / float(kms_per_cMpc)
    return [p for p in line_pairs(ids, offs, 2.0 * np.pi / float(np.asarray(k)[1]), pairs) if p["fold"] > 0]


def _pair_label(pair):
    a, b = (r"$\mathcal{C}$" if t == ZERO_ORDER_KEY else t for t in pair)
    return f"{a}–{b}"


def _term_groups(ens, kind: str) -> dict:
    """The pairs of subset terms of ``ens`` (``ensemble_1d``) by order: {n: {(A, B): [indices of (A, B) and (B, A)]}},
    the two orderings of a pair summed into one real curve "A–B"."""
    pairs = [tuple(p) for p in np.asarray(ens["pairs"])]
    keys = list(dict.fromkeys(a for a, _ in pairs))  # the term keys in their order (order-0 term first)
    po = np.asarray(ens["pair_orders"])
    groups = {}
    for i, (a, b) in enumerate(pairs):
        key = tuple(sorted((a, b), key=keys.index))
        groups.setdefault(int(po[i]), {}).setdefault(key, []).append(i)
    return groups


_O2_MARKERS = ("v", "^", "D", "P", "X", "<", ">", "h")  # the order-2 terms of the figures by order
_O2_COLORS = ("#EE7733", "#EE3377", "#009988", "#33BBEE", "#CC3311", "#0077BB")  # Tol's vibrant: apart from the orders' (bright)


def _o2_terms(pairs, pair_orders, line_ids=None, used_colors=()) -> list:
    """The order-2 terms between single lines of a decomposition (``pairs`` (n, 2) of term keys, ``pair_orders``; the
    1D ensembles keep both orderings of a pair, the 3D records one): every auto (A, A), then every cross (A, B), in the
    order of the lines. Returns [dict(label, rows: the pair rows summed into the term, color, marker)]: labels
    "O(2): Lyα auto", "O(2): Lyα × Si III" (the names of ``line_ids``; else the term keys), colours of ``_O2_COLORS``
    (Tol's vibrant, apart from the orders' bright colours; the same term the same colour in every figure) not in
    ``used_colors``."""
    pairs = [tuple(str(t) for t in p) for p in np.asarray(pairs)]
    po = np.asarray(pair_orders)
    order = {b: int(o) for (a, b), o in zip(pairs, po) if a == ZERO_ORDER_KEY}  # the order of every term key
    singles = [k for k, o in order.items() if o == 1]  # the lines, in their order
    names = line_names(line_ids) if line_ids is not None and len(line_ids) == len(singles) else singles
    rows = {}
    for i, (a, b) in enumerate(pairs):
        if a in singles and b in singles:
            rows.setdefault(tuple(sorted((a, b), key=singles.index)), []).append(i)
    keys = sorted(rows, key=lambda p: (p[0] != p[1], singles.index(p[0]), singles.index(p[1])))
    colors = [c for c in _O2_COLORS if c not in set(used_colors)] or list(_O2_COLORS)
    out = []
    for i, (a, b) in enumerate(keys):
        na, nb = names[singles.index(a)], names[singles.index(b)]
        text = f"{na} auto" if a == b else f"{na} × {nb}"
        out.append(
            dict(
                label=rf"$\mathcal{{O}}(2)$: {text}",
                rows=rows[(a, b)],
                color=colors[i % len(colors)],
                marker=_O2_MARKERS[i % len(_O2_MARKERS)],
            )
        )
    return out


def _order_terms(
    ens, kind: str, groups: dict, n: int, x, edges, x_bin: str, scale: float, max_terms, terms, floor: float = 1e-12
):
    """The terms of order ``n`` (``_term_groups``) in the display bins (``_display_binned``): (shown, rest), each a list
    of (key, indices, mean, error, every realisation), the non-zero terms only (above ``floor`` times ``scale``). ``terms`` (labels
    "A–B", ``_pair_label``; None: by size) picks those shown, else the ``max_terms`` largest by max |mean| (None: all);
    ``shown`` keeps the order of the pairs."""
    terms_each = np.asarray(ens[f"{kind}_terms_each"])
    curves = []
    for key, idx in groups.get(n, {}).items():
        _, y, e, b = _display_binned(x, terms_each[:, idx].sum(1), edges, per_box=True, x_bin=x_bin)
        if np.max(np.abs(y)) > floor * scale:
            curves.append((key, idx, y, e, b))
    if terms is not None:
        wanted = {t.replace(ZERO_ORDER_KEY, r"$\mathcal{C}$") for t in terms}
        picked = [c for c in curves if _pair_label(c[0]) in wanted]
    else:
        ranked = sorted(curves, key=lambda c: -float(np.max(np.abs(c[2]))))
        picked = ranked if max_terms is None else ranked[: int(max_terms)]
    shown = [c for c in curves if any(c is t for t in picked)]
    rest = [c for c in curves if all(c is not t for t in picked)]
    return shown, rest


def plot_terms_by_order(
    stats,
    kind: str = "P",
    *,
    orders=None,
    max_lag=None,
    linthresh=None,
    lag_bin: int = 4,
    k_edges=None,
    x_bin: str = "weighted",
    each: bool = True,
    legend: str = "inside",
    unit: str = "km/s",
    k_scale: str = "log",
    max_terms: int | None = 6,
    terms=None,
    line_ids=None,
    quantity: str = "xi",
    y_scale: str = "linear",
    kms_per_cMpc: float | None = None,
    axs=None,
    figsize=None,
):
    """P1D or xi1D of the total overflux split by order and, within each order, into its terms.

    One panel per order n (default every order with a non-zero contribution where it is drawn: for xi the order-0
    normalisation term too, for P not, as it lives at k = 0 only; no titles: the order is the thick total's legend
    entry), each on its own scale (P: symmetric log, linear
    within 1 % of the panel's order total); the terms (A, B) and (B, A) are drawn as one curve "A–B" (their sum, real), the order total thick. stats :
    ``skewerjax_stats.ensemble_1d`` (mean and error of the mean: points with error bars joined by thin lines; every
    realisation faint with ``each``) or one ``OverfluxStatistics1D``. P: symlog y against log k (as
    ``plot_orders_superimposed``: the native modes, or the display bins ``k_edges``); xi: linear, lags 0 .. max_lag in bins of
    ``lag_bin`` pixels; ``x_bin``: where each bin is drawn (``plot_orders_superimposed``). ``axs``: draw into these axes (one per order); ``legend``: "inside" each panel (default), "below"
    it or on its "right"; ``unit``: "km/s" or "cMpc" (the axis labels, ``_labels_1d``); ``k_scale``: "log" or "linear".
    With N lines an order holds many terms (N = 4: up to 28): ``max_terms`` (default 6; None: all) keeps the largest of
    each order (by max |value| where drawn) and sums the others into one grey dashed curve, "other terms (n)"; ``terms``
    (a list of labels "A–B", e.g. "1–2", "𝒞–123") draws those only, the others summed alike. ``line_ids``: the lines
    numbered 1 .. N in the term keys, written in the first panel of P ("1 = Lyα, ..."). ``quantity``, ``y_scale``,
    ``kms_per_cMpc``: of xi, as ``plot_orders_superimposed``. Returns (fig, axs).
    """
    if kind not in ("P", "xi"):
        raise ValueError(f"kind must be 'P' or 'xi', got {kind!r}.")
    _check_option("k_scale", k_scale, ("log", "linear"))
    ens = _as_ensemble(stats)
    x, edges = _display_axis(ens, kind, max_lag, lag_bin, k_edges)
    terms_each = np.asarray(ens[f"{kind}_terms_each"])
    groups = _term_groups(ens, kind)
    xc, by_order, by_order_e = _display_binned(x, ens[f"{kind}_order_each"], edges, x_bin=x_bin)
    scale = float(np.max(np.abs(by_order))) or 1.0
    wt = _xi1d_weight(xc, kind, quantity, kms_per_cMpc)
    if orders is None:  # those drawn (P: k > 0, so not the order-0 term); an order that vanishes is rounding (eps)
        from skewerjax.config import eps

        orders = [n for n in range(by_order.shape[0]) if np.max(np.abs(by_order[n])) > max(1e-12, eps()) * scale]
    if axs is None:
        fig, axs = plt.subplots(1, len(orders), figsize=figsize or (6.5 * len(orders), 6.5), layout="constrained")
    axs = np.atleast_1d(axs)
    for ax, n in zip(axs, orders):
        shown, rest = _order_terms(ens, kind, groups, n, x, edges, x_bin, scale, max_terms, terms)
        for i, (key, _idx, y, e, b) in enumerate(shown):
            c = PALETTE_CYCLE[i % len(PALETTE_CYCLE)]
            mk = _MARKER_CYCLE[(i // len(PALETTE_CYCLE)) % len(_MARKER_CYCLE)]
            _with_errors(
                ax,
                xc,
                wt * y,
                wt * e,
                c,
                kind,
                label=_pair_label(key),
                each=wt * b if each and b.shape[0] > 1 else None,
                marker=mk,
            )
        if rest:
            idx = [j for c in rest for j in c[1]]
            _, y, e = _display_binned(x, terms_each[:, idx].sum(1), edges, x_bin=x_bin)
            ax.plot(xc, wt * y, color=PALETTE["grey"], ls="--", lw=2.0, zorder=4, label=f"other terms ({len(rest)})")
        ax.plot(xc, wt * by_order[n], color=FG, lw=3.0, alpha=0.6, label=rf"$\mathcal{{O}}({n})$ total", zorder=1)
        if kind == "P":
            ax.set_xscale(k_scale)
            _symlog_decades(ax, 1e-2 * float(np.max(np.abs(by_order[n]))) if linthresh is None else linthresh)
            ax.set_xlabel(_labels_1d(unit)["k"])
        else:
            ax.set_xlabel(_labels_1d(unit)["lag"])
            ax.set_xlim(
                0.0, 0.5 * x.size * abs(float(x[1] - x[0])) if max_lag is None else float(max_lag)
            )  # up to half the period
            _xi1d_y_scale(ax, y_scale, wt * by_order[n])
        ax.axhline(0, color=DIM, lw=0.8)
        if legend == "inside":
            _legend(ax, fontsize=FONT_MIN["legend"], loc="best", ncol=2, framealpha=0.9)
        elif legend == "right":
            _legend(ax, fontsize=FONT_MIN["legend"], loc="center left", bbox_to_anchor=(1.01, 0.5))
        else:
            _legend(
                ax, fontsize=FONT_MIN["legend"], ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2)
            )  # the panels are dense
    axs[0].set_ylabel(_labels_1d(unit)["P"] if kind == "P" else _xi1d_label(quantity, kms_per_cMpc, unit))
    if (
        kind == "P" and line_ids is not None and axs[0].get_legend() is not None
    ):  # the numbering of the lines, in the first legend
        key = ", ".join(f"{j + 1} = {nm}" for j, nm in enumerate(line_names(line_ids)))
        axs[0].get_legend().set_title("lines: " + key, prop=dict(size=FONT_MIN["legend"]))
    return axs[0].figure, axs


def _comoving_1d(ax, kind: str, kms_per_cMpc: float | None, unit: str = "km/s"):
    """The reference top axis of a 1D axis along the line of sight, through u = ``kms_per_cMpc``: in comoving units on
    an axis in velocity units (``unit="km/s"``, ``comoving_axis``: k_par [cMpc^-1] for P1D, the separation [cMpc] for
    xi1D), or in velocity units on an axis in comoving units (``"cMpc"``, ``velocity_axis``)."""
    if kms_per_cMpc is not None:
        add = comoving_axis if unit == "km/s" else velocity_axis
        lab = _labels_1d("cMpc" if unit == "km/s" else "km/s")
        add(ax, kms_per_cMpc, "k" if kind == "P" else "r", label=lab["k" if kind == "P" else "lag"])


def _k_range(axes, k_limits, k_scale: str, labels: bool = True):
    """The P1D axes from k_min to k_max (``k_limits``: 2 pi / v_per and pi / dv), shaded outside (``_shade_outside``)."""
    if k_limits is None:
        return
    lo, hi = (float(x) for x in k_limits)
    for i, ax in enumerate(np.atleast_1d(axes)):
        _shade_outside(
            ax,
            lo,
            hi,
            log=k_scale == "log",
            pad=0.04,
            labels=(r"$k_{\min} = 2\pi/v_{\rm per}$", r"$k_{\max} = \pi/dv$") if labels and i == 0 else None,
        )


def _orders_figure(stats, kind, kms_per_cMpc, unit, figsize, **kw):
    fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [3, 1.2]}, layout="constrained")
    plot_orders_superimposed(stats, kind, axes=axs, unit=unit, kms_per_cMpc=kms_per_cMpc, **kw)
    _comoving_1d(axs[0], kind, kms_per_cMpc, unit)
    return fig, axs


def plot_p1d_orders(
    stats,
    *,
    k_edges=None,
    k_limits=None,
    x_bin: str = "weighted",
    each: bool = True,
    k_scale: str = "log",
    linthresh=None,
    kms_per_cMpc: float | None = None,
    unit: str = "km/s",
    each_label: str | None = None,
    delta_v_list=None,
    line_ids=None,
    n_harmonics: int | None = None,
    figsize=(12, 10),
):
    """P1D of a composite overflux split by order |A| + |B| (``plot_orders_superimposed``, kind "P"; notebook 02, E1):
    every order on one panel (symmetric-log y, ``linthresh``), the total and the sum of the orders, and (sum - total) /
    max |total| below. stats : ``skewerjax_stats.ensemble_1d`` (or one ``OverfluxStatistics1D``); k_edges : None (default:
    the native modes k_m = 2 pi m / v_per, one point per mode, k = 0 left out) or display bins (opt-in, e.g.
    ``set_k_edges`` along the line of sight); k_limits : (k_min, k_max) = (2 pi / v_per, pi / dv), the range
    drawn, shaded outside; x_bin : where each bin is drawn; each : every realisation faint; k_scale : "log" or
    "linear"; kms_per_cMpc : the reference top axis in the other unit (``_comoving_1d``); unit : "km/s" or "cMpc";
    each_label : the legend of the faint realisations (``EACH_LABEL``). delta_v_list : the offsets [km/s] of the lines
    ``line_ids``: the imprint of every pair, k_par = 2 pi n / Delta v_ij,fold (``_imprint_lines``, ``n_harmonics``), solid in
    the pair's colour, named in a key below the panels. Small markers, the legend inside the panel, on top. Returns (fig, axs (2,))."""
    fig, axs = _orders_figure(
        stats,
        "P",
        kms_per_cMpc,
        unit,
        figsize,
        k_edges=k_edges,
        x_bin=x_bin,
        each=each,
        k_scale=k_scale,
        linthresh=linthresh,
        each_label=each_label,
    )
    _k_range(axs, k_limits, k_scale)
    if delta_v_list is not None:
        prs = _axis_pairs(delta_v_list, line_ids, _as_ensemble(stats)["k"], unit=unit, kms_per_cMpc=kms_per_cMpc)
        _imprint_lines(axs, prs, "p1d", n_harmonics=n_harmonics)
        _pair_key_below(axs[-1], prs)
    return fig, axs


def plot_xi1d_orders(
    stats,
    *,
    lag_bin: int = 1,
    max_lag=None,
    delta_v_list=None,
    x_bin: str = "weighted",
    each: bool = True,
    kms_per_cMpc: float | None = None,
    unit: str = "km/s",
    each_label: str | None = None,
    quantity: str = "xi",
    y_scale: str = "linear",
    linthresh=None,
    line_ids=None,
    figsize=(12, 10),
):
    """xi1D of a composite overflux split by order (``plot_orders_superimposed``, kind "xi"; notebook 02, E1): every
    lag from 0 to half the period (``lag_bin`` = 1; ``max_lag``), the line separations ``delta_v_list`` of the lines
    ``line_ids`` folded into half the period as solid lines in the pairs' colours, each named by its line; quantity : "xi" or "r2xi" (r = lag /
    u); y_scale : "linear" or "symlog" (``linthresh``); options as ``plot_p1d_orders``. Returns (fig, axs (2,))."""
    return _orders_figure(
        stats,
        "xi",
        kms_per_cMpc,
        unit,
        figsize,
        lag_bin=lag_bin,
        max_lag=max_lag,
        delta_v_list=delta_v_list,
        x_bin=x_bin,
        each=each,
        each_label=each_label,
        quantity=quantity,
        y_scale=y_scale,
        linthresh=linthresh,
        line_ids=line_ids,
    )


def _terms_figure(stats, kind, orders, kms_per_cMpc, unit, figsize, **kw):
    ens = _as_ensemble(stats)
    if orders is None:  # those with a non-zero contribution, without order 0 (P1D: k = 0 only; xi1D: a constant)
        o = np.abs(np.asarray(ens[f"{kind}_order"]))
        o = o[:, 1:] if kind == "P" else o
        from skewerjax.config import eps

        orders = [n for n in range(1, o.shape[0]) if o[n].max() > max(1e-12, eps()) * o.max()]  # zero to rounding
    fig, axs = plt.subplots(
        len(orders), 1, figsize=figsize or (16, 5.5 * len(orders)), sharex=True, layout="constrained", squeeze=False
    )
    axs = axs[:, 0]
    plot_terms_by_order(ens, kind, orders=orders, axs=axs, unit=unit, kms_per_cMpc=kms_per_cMpc, **kw)
    ylab = _labels_1d(unit)["P"] if kind == "P" else _xi1d_label(kw.get("quantity", "xi"), kms_per_cMpc, unit)
    for r, ax in enumerate(axs):
        ax.set_ylabel(ylab)
        if r < len(orders) - 1:
            ax.set_xlabel("")
    _comoving_1d(axs[0], kind, kms_per_cMpc, unit)
    return fig, axs, ens


def plot_p1d_terms(
    stats,
    *,
    orders=None,
    k_edges=None,
    k_limits=None,
    x_bin: str = "weighted",
    each: bool = True,
    k_scale: str = "log",
    linthresh=None,
    kms_per_cMpc: float | None = None,
    unit: str = "km/s",
    max_terms: int | None = 6,
    terms=None,
    line_ids=None,
    delta_v_list=None,
    n_harmonics: int | None = None,
    figsize=None,
):
    """P1D of the total overflux, each order term by term (``plot_terms_by_order``, kind "P"; notebook 02, E2):
    one row per order (default those with a non-zero contribution, without order 0, which lives at k = 0), sharing the k
    axis; the pairs of terms A–B on its order's total (``max_terms``, ``terms``: the selection of ``plot_terms_by_order``;
    ``line_ids``: the numbering of the lines); ``delta_v_list``, ``n_harmonics``: the imprint of every pair on every panel,
    named in a key below them, and the other options as ``plot_p1d_orders``; the legend inside every panel, on top. Returns (fig,
    axs (n_orders,))."""
    fig, axs, _ = _terms_figure(
        stats,
        "P",
        orders,
        kms_per_cMpc,
        unit,
        figsize,
        k_edges=k_edges,
        x_bin=x_bin,
        each=each,
        k_scale=k_scale,
        linthresh=linthresh,
        max_terms=max_terms,
        terms=terms,
        line_ids=line_ids,
    )
    _k_range(axs, k_limits, k_scale)
    if delta_v_list is not None:
        prs = _axis_pairs(delta_v_list, line_ids, _as_ensemble(stats)["k"], unit=unit, kms_per_cMpc=kms_per_cMpc)
        _imprint_lines(axs, prs, "p1d", n_harmonics=n_harmonics)
        _pair_key_below(axs[-1], prs)
    return fig, axs


def plot_xi1d_terms(
    stats,
    *,
    orders=None,
    lag_bin: int = 1,
    max_lag=None,
    delta_v_list=None,
    x_bin: str = "weighted",
    each: bool = True,
    kms_per_cMpc: float | None = None,
    unit: str = "km/s",
    max_terms: int | None = 6,
    terms=None,
    line_ids=None,
    quantity: str = "xi",
    y_scale: str = "linear",
    figsize=None,
):
    """xi1D of the total overflux, each order term by term (``plot_terms_by_order``, kind "xi"; notebooks 02 and 04,
    E2): one row per order, every lag from 0 to half the period, the line separations ``delta_v_list`` of the lines
    ``line_ids`` folded as solid lines in the pairs' colours, each named by its line on the first panel; ``max_terms``, ``terms`` as
    ``plot_p1d_terms``; quantity, y_scale and the other options as ``plot_xi1d_orders``. Returns (fig, axs (n_orders,))."""
    fig, axs, ens = _terms_figure(
        stats,
        "xi",
        orders,
        kms_per_cMpc,
        unit,
        figsize,
        lag_bin=lag_bin,
        max_lag=max_lag,
        x_bin=x_bin,
        each=each,
        max_terms=max_terms,
        terms=terms,
        line_ids=line_ids,
        quantity=quantity,
        y_scale=y_scale,
    )
    if delta_v_list is not None:
        _separation_lines(axs, ens, delta_v_list, line_ids)
        axs[0].get_legend().set_loc("center right")  # the names of the pairs at the top of the first panel stay free
    return fig, axs


_GRID = dict(color=PALETTE["grey"], lw=0.35, alpha=0.7, zorder=0)  # the sampling grid of plot_toy_skewer, very thin


def _grid_or_inset(ax, positions, draw, window, *, min_gap_in: float = 0.05, label: str = ""):
    """Very thin vertical lines at ``positions`` on ``ax``: over the whole panel when two neighbours are at least
    ``min_gap_in`` inches apart, otherwise only in a zoomed inset over ``window`` (x0, x1), in which ``draw(ax)`` redraws
    the data, with the zoomed range marked on the panel. Returns "panel" or "inset"."""
    pos = np.asarray(positions, dtype=float)
    x0, x1 = ax.get_xlim()
    width_in = ax.get_position().width * ax.figure.get_size_inches()[0]
    gap = float(np.median(np.diff(pos))) / (x1 - x0) * width_in if pos.size > 1 else np.inf
    if gap >= min_gap_in:
        ax.vlines(pos[(pos >= x0) & (pos <= x1)], 0, 1, transform=ax.get_xaxis_transform(), **_GRID)
        return "panel"
    ins = ax.inset_axes([0.06, 0.50, 0.26, 0.46])
    draw(ins)
    ins.set_xlim(*window)
    sel = (pos >= window[0]) & (pos <= window[1])
    ins.vlines(pos[sel], 0, 1, transform=ins.get_xaxis_transform(), **dict(_GRID, lw=0.6, alpha=0.9))
    ins.set_yscale(ax.get_yscale())
    ins.relim()
    ins.autoscale_view(scalex=False)
    ins.tick_params(labelsize=FONT_MIN["floor"])
    ins.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ins.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    ins.set_facecolor(BG)
    ins.text(
        0.98,
        0.04,
        label,
        transform=ins.transAxes,
        ha="right",
        va="bottom",
        fontsize=FONT_MIN["floor"],
        color=FG,
        path_effects=_halo(),
    )
    ax.indicate_inset_zoom(ins, edgecolor=FG, alpha=0.8)
    return "inset"


def plot_toy_skewer(
    L: float,
    n: dict,
    v,
    tau,
    *,
    mean_transmission,
    line_ids=None,
    points_per_cell: int | None = None,
    zoom_cells: float = 2.0,
    zoom_pixels: int = 12,
    figsize=None,
):
    """One skewer of a toy box or of a simulation, from the gas to the overflux (notebooks 02 and 04, B1). Five rows
    (three, (c)-(e), with ``n=None``: the flux alone, e.g. from a store of skewers that keeps no density):

    (a) n of each species against the comoving position y along the skewer (the cell values, as steps); (b) the
    overdensities n / <n> - 1 (<.> along this skewer); (c) the transmission T = exp(-tau) of each line and the total
    T = prod_j T_j, on the Lya axis (every line evaluated there: Si III at v + delta_v, wrapped into the period); (d) the
    mean transmission T_bar that normalises this skewer, of each line and of the total, ``mean_transmission``
    (n_lines + 1, N_pix): whatever the mode of the mean (``skewerjax_stats.ensemble_mean_transmissions``), T_bar(z) of the
    ensemble at each pixel with ``mean="redshift"``, one number with "global", the box's with "box", this skewer's with
    "skewer"; (e) the overfluxes delta = T / T_bar - 1 on the same axis.

    The grids, as very thin grey vertical lines: in (a) and (b) the points of the path, y_j = j L / (N p) with p =
    ``points_per_cell`` (None: not drawn), in (c), (d) and (e) the pixel centres v, where tau is evaluated. When the
    lines of a panel would lie closer than about 0.05 inch, they are drawn only in a zoomed inset (``zoom_cells`` cells
    from y = L / 2, or ``zoom_pixels`` pixels from the middle of the axis), marked on the panel.

    L : box side [cMpc]; n : {species: (N,)} the cells along y, centred on j L / N (or the values at the N points of a
    simulation skewer, each the mean over its dual segment, the end point dropped: notebook 04), or None (no gas rows);
    figsize : default (22, 24) with the gas, (22, 15) without; v : (N_pix,) the Lya
    axis [km/s]; tau : (n_lines, N_pix) on it, of the lines ``line_ids`` (default the first n_lines of
    ``simulations.LINE_IDS``; the first is the reference). Any number of species and lines, each in its style
    (``line_style``) and named after the line table (``line_names``, ``species_name``). Returns (fig, axs (5,) or (3,), info
    {"points": "panel" | "inset" | None, "pixels": "panel" | "inset"}).
    """
    from skewerjax.simulations.toy_boxes import LINE_IDS

    rows = [0, 1, 2, 3, 4] if n is not None else [2, 3, 4]
    sp = list(n) if n is not None else []
    N = len(n[sp[0]]) if n is not None else 1
    dx = L / N
    edges = (np.arange(N + 2) - 0.5) * dx  # cell j centred on j dx, and cell 0 again at the far end (periodic)
    wrap = lambda a: np.append(a, a[0])
    figsize = figsize or ((22, 24) if n is not None else (22, 15))
    fig, axs_rows = plt.subplots(len(rows), 1, figsize=figsize, layout="constrained")
    axs = dict(zip(rows, axs_rows))
    v = np.asarray(v)
    F = np.exp(-np.asarray(tau))
    Ft = F.prod(0)
    line_ids = list(LINE_IDS[: F.shape[0]] if line_ids is None else line_ids)
    if len(line_ids) != F.shape[0]:
        raise ValueError(f"tau holds {F.shape[0]} lines, line_ids {len(line_ids)}.")
    T_bar = np.broadcast_to(np.asarray(mean_transmission, dtype=float), (len(line_ids) + 1, v.size))
    lnames = line_names(line_ids)

    def gas(row):
        def draw(ax):
            for j, s in enumerate(sp):
                st = line_style(s, j)
                y = n[s] if row == 0 else n[s] / np.mean(n[s]) - 1
                nm = species_name(s)
                lab = nm if row == 0 else rf"$\delta_{{\rm {nm.replace(' ', '')}}}$"
                ax.stairs(wrap(y), edges, baseline=None, color=st["color"], ls=st["ls"], lw=2.4 if j == 0 else 2.0, label=lab)

        return draw

    def flux(row):  # 2: T, 3: T_bar, 4: delta
        def draw(ax):
            for j, lid in enumerate(line_ids):
                st = line_style(lid, j)
                lab = lnames[j] + ("" if j == 0 else f" (on the {lnames[0]} axis)")
                y = {2: F[j], 3: T_bar[j], 4: F[j] / T_bar[j] - 1}[row]
                ax.plot(v, y, color=st["color"], ls=st["ls"], lw=2.4 if j == 0 else 2.0, label=lab)
            y = {2: Ft, 3: T_bar[-1], 4: Ft / T_bar[-1] - 1}[row]
            ax.plot(v, y, color=FG, lw=1.4, label="total", zorder=5)

        return draw

    draws = [gas(0), gas(1), flux(2), flux(3), flux(4)]
    pos = "position along the skewer, y [cMpc]"
    v_end = float(v[-1] + 0.5 * (v[1] - v[0]))
    labels = (
        (r"$n\ [\mathrm{cm^{-3}}]$", pos),
        (r"$\delta = n/\langle n\rangle - 1$", pos),
        (LABELS["transmission"], LABELS["v_ref"]),
        (r"mean transmission $\bar T$", LABELS["v_ref"]),
        (r"$\delta = T/\bar T - 1$", LABELS["v_ref"]),
    )
    for i in rows:
        ylab, xlab = labels[i]
        draws[i](axs[i])
        axs[i].set(ylabel=ylab, xlabel=xlab)
        axs[i].set_xlim(0, L if xlab == pos else v_end)
        _legend(
            axs[i],
            fontsize=FONT_MIN["legend"],
            ncol=3 if len(line_ids) < 3 else 2,
            loc="center right" if i == 3 else "upper right",
        )
    if n is not None:
        axs[0].set_yscale("log")
    for i in (1, 4):
        if i in axs:
            axs[i].axhline(0, color=DIM, lw=0.8)
    fig.canvas.draw()  # the axes positions, for the spacing of the grid lines
    info = {"points": None}
    if points_per_cell and n is not None:
        y_pts = np.arange(N * int(points_per_cell) + 1) * dx / int(points_per_cell)
        w0 = 0.5 * L
        for i in (0, 1):
            info["points"] = _grid_or_inset(
                axs[i], y_pts, draws[i], (w0, w0 + zoom_cells * dx), label=f"points of the path, {int(points_per_cell)} per cell"
            )
    dv = float(v[1] - v[0])
    w0 = float(v[v.size // 2]) - 0.5 * dv
    for i in (2, 3, 4):
        info["pixels"] = _grid_or_inset(axs[i], v, draws[i], (w0, w0 + zoom_pixels * dv), label="pixel centres")
    return fig, np.array([axs[i] for i in rows]), info


def plot_overflux_p1d_xi(v, overflux, stats, k, P_tot, P_ll, fit, *, skewer: int, period: float, delta_v: float, figsize=(24, 7)):
    """Overflux, P1D with the Si III model and the Lya x Si III correlation (notebook 00): (a) the overflux of
    each line and the total along ``skewer`` (``DeltaFieldBuilder``); (b) k P / pi of Lya alone, the total and the
    McDonald model with ``fit["a"]`` (k <= 0.1 s/km); (c) the cross correlation for lags in [0, P/2], dotted at
    |delta_v| modulo the ``period``. Returns (fig, axs)."""
    from skewerjax_stats import mcdonald_factor

    P, dV = float(period), float(delta_v)
    fig, axs = plt.subplots(1, 3, figsize=figsize, layout="constrained")
    dark_axes(axs, fig)
    for lab, key, c in (("Lya", "Lya", NEON_COLORS["HI-LyA"]), ("Si III", "SiIII", NEON_COLORS["SiIII-1206"])):
        neon_line(axs[0], v, overflux.delta_terms[key][skewer], c, label=rf"$\delta_{{\rm {lab}}}$", lw=1.2)
    neon_line(axs[0], v, overflux.total[skewer], NEON_COLORS["total"], label=r"$\delta_{\rm tot}$", lw=1.0)
    axs[0].set(xlabel=LABELS["v_ref"], ylabel=LABELS["delta"], title=f"overflux of skewer {skewer}")
    neon_line(axs[1], k, k * P_ll / np.pi, NEON_COLORS["HI-LyA"], label=r"Ly$\alpha$ alone")
    neon_line(axs[1], k, k * P_tot / np.pi, NEON_COLORS["total"], label="total", lw=1.2)
    neon_line(
        axs[1],
        k,
        k * P_ll * mcdonald_factor(k, fit["a"], dV) / np.pi,
        NEON_COLORS["SiIII-1206"],
        label=f"McDonald, a = {fit['a']:.3f}",
        lw=1.0,
    )
    kp = k * P_tot / np.pi
    inr = k <= 0.1
    axs[1].set(
        xscale="log",
        yscale="log",
        xlim=(k[0], 0.1),
        ylim=(kp[inr].min() / 3, kp[inr].max() * 3),
        xlabel=LABELS["k"],
        ylabel=LABELS["kP"],
        title=f"P1D, {np.shape(overflux.total)[0]} skewers",
    )
    lags = np.asarray(stats.lags)
    xc = np.asarray(stats.xi_pair[("Lya", "SiIII")]).real
    sel = (lags >= 0) & (lags <= P / 2)
    neon_line(axs[2], lags[sel], xc[sel], NEON_COLORS["SiIII-1206"], label=r"$\xi_{\rm Ly\alpha \times SiIII}$")
    axs[2].axvline(abs(np.mod(dV + P / 2, P) - P / 2), color=FG, ls=":", lw=1.5)
    axs[2].set(xlabel=LABELS["lag"], ylabel=LABELS["xi"], title="cross term (dotted: |Δv| mod P)")
    for ax in axs:
        neon_legend(ax, loc="best")
    dark_axes(axs, fig)
    return fig, axs


# ----------------------------------------------------------------------- the fields and their 3D statistics, the skewers (notebooks 01 to 04)
# the discrete colours of the wedges (PALETTE keys; grey marks the styles)
MU_COLORS = ("blue", "cyan", "green", "red", "yellow", "purple")


def mu_colors(n: int) -> list:
    """One colour per wedge of mu, by index, the same in every figure of a statistic (the curves of
    ``plot_xi_mu_wedges`` and ``plot_pk_mu_wedges``, the sectors of the maps): up to ``len(MU_COLORS)`` wedges the bright
    colours of ``MU_COLORS`` in order (every colour of the palette but grey, which marks the styles in the legends);
    more wedges: ``n`` colours sampled evenly over the whole theme's line colour map (``CMAPS["line"]``), ordered in mu,
    so that no colour repeats."""
    n = int(n)
    if n <= len(MU_COLORS):
        return [PALETTE[c] for c in MU_COLORS[:n]]
    _register_tol_cmaps()  # also before use_style
    cmap = plt.get_cmap(CMAPS["line"])
    return [mpl.colors.to_hex(cmap(x)) for x in np.linspace(0.0, 1.0, n)]


_EACH = dict(lw=0.8, alpha=0.12)  # one realisation, faint, in the background
_MEAN = dict(fmt="o-", lw=1.0, ms=7, capsize=4, elinewidth=2.2, capthick=2.0, mew=1.5, zorder=6)  # the mean and its error, joined


def _shown(x, err):
    """The bins drawn as means: a finite value with a positive error, or with no error at all (NaN: one realisation,
    ``binning.ensemble_mean``); a zero error is still left out."""
    return np.isfinite(x) & ~(err <= 0)


def _yerr(err):
    """The error bars of ``errorbar``: None when no error is finite (one realisation: the points without bars)."""
    err = np.asarray(err, dtype=float)
    return np.where(np.isfinite(err), err, 0.0) if np.isfinite(err).any() else None


_MS_SMALL = 4.5  # the small markers of several series on one panel (shape and colour tell them apart; notebook 02, D3, D4)
_BAND = dict(color=PALETTE["green"], alpha=0.28)  # the uncertainty band of a measured iso-contour
_LEGEND_SIZE = FONT_MIN["legend"] + 2  # the custom legends of the wedge figures
_CBAR = dict(pad=0.16, width=0.3, room=1.3)  # the colour bar of a panel [inches]: gap, width, room for its ticks and label


def _map_figure(figsize, ratio: float, *, left: float = 1.3, bottom: float = 1.0, top: float = 0.3, right: float = 0.15):
    """One panel with its colour bar at fixed places, so that the bar cannot deform the panel: (fig, ax, cax).

    ratio : the height / width of the panel (``Axes.set_box_aspect``): y span / x span in comoving units gives equal
    comoving spans equal lengths on the page, whatever the units of the ticks. The panel is the largest of that shape in
    ``figsize`` [inches], the figure is trimmed to it, and the bar is exactly as tall as the panel. left, bottom, top, right :
    the margins of the panel [inches] for its labels; ``right`` lies between the panel and the bar (a reference axis)."""
    W, H = (float(x) for x in figsize)
    room = _CBAR["pad"] + _CBAR["width"] + _CBAR["room"]
    w = min(W - left - right - room, (H - bottom - top) / float(ratio))
    h = w * float(ratio)
    FW, FH = left + w + right + room, bottom + h + top
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([left / FW, bottom / FH, w / FW, h / FH])
    ax.set_box_aspect(float(ratio))
    cax = fig.add_axes([(left + w + right + _CBAR["pad"]) / FW, bottom / FH, _CBAR["width"] / FW, h / FH])
    return fig, ax, cax


def _tick_text_len(t) -> int:
    """The number of characters a tick label shows (mathtext markup left out)."""
    return len(re.sub(r"\\mathdefault|\\times|[\$\\{}^\s]", "", t.get_text()))


def _tilt_long_ticks(axis, side: str, angle: float, *, min_chars: int = 5):
    """Tilt the tick labels of a horizontal ``axis`` by ``angle`` [deg] when they are long (``min_chars`` or more shown) or
    touch, all rising to the right: on top (``side`` "top") starting at their tick, below ending at it. Needs a drawn
    figure. Returns whether they were tilted."""
    r = axis.figure.canvas.get_renderer()
    labels = [t for t in axis.get_ticklabels(which="major") if t.get_visible() and t.get_text()]
    if not labels or not angle:
        return False
    boxes = sorted((t.get_window_extent(r) for t in labels), key=lambda b: b.x0)
    touch = any(b0.x1 + 2.0 > b1.x0 for b0, b1 in zip(boxes, boxes[1:]))
    if max(_tick_text_len(t) for t in labels) < min_chars and not touch:
        return False
    axis.set_tick_params(which="major", labelrotation=angle)
    _anchor_ticks(axis, side)
    return True


def _map_text_sizes(
    fig, ax, cax, *, label: float, tick: float, legend: float, annotation: float, rotate: float = 30.0, figsize=None
):
    """The text of a single-panel map (``_map_figure``) at the given sizes [pt], for slides: the axis labels (``label``)
    and tick labels (``tick``) of the panel, of its reference axes (``ax.child_axes`` with a label) and of the colour bar;
    the text of every legend in the panel (``legend``); the texts on the panel (mu, the BAO ring, the contour levels,
    marks) scaled by ``annotation`` / ``FONT_MIN["annotation"]``, keeping their relative sizes. The long tick numbers of
    the horizontal axes are tilted by ``rotate`` [deg] (``_tilt_long_ticks``; 0: never). Then the margins are set from
    the extents of the text (``_fit_map_figure``, inside ``figsize``): the panel keeps its shape."""
    tilted = _axes_text_sizes(ax, label=label, tick=tick, legend=legend, annotation=annotation, rotate=rotate, extra=(cax,))
    _fit_map_figure(fig, ax, cax, figsize=figsize)
    fig.canvas.draw()  # the ticks of the final size: anchored as the first ones
    for axis, side in tilted:
        _anchor_ticks(axis, side)


def _axes_text_sizes(ax, *, label: float, tick: float, legend: float, annotation: float, rotate: float = 30.0, extra=()):
    """The text of one panel at the given sizes [pt], for slides: the axis labels (``label``) and tick labels (``tick``)
    of ``ax``, of its reference axes (``ax.child_axes`` with a label) and of the ``extra`` axes (a colour bar); the text
    and title of every legend of the panel and of the figure (``legend``); the texts on the panel (marks, the labels of the shaded bands,
    mu, contour levels) scaled by ``annotation`` / ``FONT_MIN["annotation"]``, keeping their relative sizes. Then draws
    the figure and tilts the long tick numbers of the horizontal axes by ``rotate`` [deg] (``_tilt_long_ticks``; 0:
    never). Returns the tilted axes [(axis, side)], to anchor again after a change of layout (``_anchor_ticks``)."""
    from matplotlib.legend import Legend

    refs = [c for c in ax.child_axes if c.get_xlabel() or c.get_ylabel()]
    for a in (ax, *extra, *refs):
        a.xaxis.label.set_size(label)
        a.yaxis.label.set_size(label)
        a.tick_params(axis="both", which="both", labelsize=tick)
        if a.xaxis.get_label_position() == "top":  # above its numbers (anchored at the baseline, its descenders reach them)
            a.xaxis.label.set_va("bottom")
    f = float(annotation) / FONT_MIN["annotation"]
    for t in ax.texts:
        t.set_fontsize(t.get_fontsize() * f)
    for leg in [*ax.findobj(Legend), *ax.figure.legends]:
        for t in leg.get_texts():
            t.set_fontsize(legend)
        leg.get_title().set_fontsize(legend)
    horiz = [(ax.xaxis, "bottom")] + [(c.xaxis, "top") for c in refs if c.get_xlabel()]
    ax.figure.canvas.draw()  # the tick labels, their texts and extents
    return [(axis, side) for axis, side in horiz if _tilt_long_ticks(axis, side, rotate)]


def _anchor_ticks(axis, side: str):
    """The tilted tick labels of a horizontal axis anchored at their tick (``_tilt_long_ticks``)."""
    ha, va = ("left", "bottom") if side == "top" else ("right", "top")
    for tk in axis.get_major_ticks():
        for tl in (tk.label1, tk.label2):
            tl.set(ha=ha, va=va, rotation_mode="anchor")


def _fit_map_figure(fig, ax, cax, *, figsize=None, pad: float = 0.12):
    """The margins of a ``_map_figure`` from the extents of its text [inches, ``pad`` of room]: the colour bar clear of
    the labels of the panel (its reference axis on the right), every label inside the figure. The panel keeps its shape
    and is the largest that fits ``figsize`` (default the current size); the figure is trimmed to it, the bar as tall as
    the panel."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = (float(x) for x in fig.get_size_inches())
    Wmax, Hmax = (W, H) if figsize is None else (float(x) for x in figsize)
    dpi = fig.dpi
    pa = np.array(ax.get_position().bounds) * [W, H, W, H]  # x0, y0, w, h [in]
    pc = np.array(cax.get_position().bounds) * [W, H, W, H]
    ta = np.array(ax.get_tightbbox(r).bounds) / dpi  # x0, y0, w, h of the panel with its text
    tc = np.array(cax.get_tightbbox(r).bounds) / dpi
    ratio = pa[3] / pa[2]
    left = pa[0] - min(ta[0], tc[0]) + pad  # the text beyond the panel's edges
    bottom = max(pa[1] - ta[1], pc[1] - tc[1]) + pad
    top = max(ta[1] + ta[3] - (pa[1] + pa[3]), tc[1] + tc[3] - (pc[1] + pc[3])) + pad
    gap = max(pc[0] - (pa[0] + pa[2]), ta[0] + ta[2] - (pa[0] + pa[2]) + pad)  # panel to bar
    right = gap + pc[2] + max(0.0, tc[0] + tc[2] - (pc[0] + pc[2])) + pad  # the bar and its labels
    w = min(Wmax - left - right, (Hmax - bottom - top) / ratio)
    h = w * ratio
    FW, FH = left + w + right, bottom + h + top
    fig.set_size_inches(FW, FH)
    ax.set_position([left / FW, bottom / FH, w / FW, h / FH])
    cax.set_position([(left + w + gap) / FW, bottom / FH, pc[2] / FW, h / FH])


def _square_grid(nrows: int, ncols: int, figsize=None, *, left: float = 1.15, bottom: float = 0.95, gap: float = 0.15):
    """A grid of true squares of one size, each with its colour bar at a fixed place: (fig, axs (nrows, ncols), caxs). The
    side is the largest that fits ``figsize`` [inches] (default 22 wide), and the figure is trimmed to the grid."""
    cell = _CBAR["pad"] + _CBAR["width"] + _CBAR["room"]
    W, H = (22.0, np.inf) if figsize is None else (float(x) for x in figsize)
    side = min((W - left - (ncols - 1) * gap) / ncols - cell, (H - bottom - 0.15 - (nrows - 1) * gap) / nrows)
    FW, FH = left + ncols * (side + cell) + (ncols - 1) * gap, bottom + nrows * side + (nrows - 1) * gap + 0.15
    fig = plt.figure(figsize=(FW, FH))
    axs, caxs = np.empty((nrows, ncols), dtype=object), np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        y = bottom + (nrows - 1 - r) * (side + gap)
        for c in range(ncols):
            x = left + c * (side + cell + gap)
            axs[r, c] = fig.add_axes([x / FW, y / FH, side / FW, side / FH])
            axs[r, c].set_box_aspect(1.0)
            caxs[r, c] = fig.add_axes([(x + side + _CBAR["pad"]) / FW, y / FH, _CBAR["width"] / FW, side / FH])
    return fig, axs, caxs


def _velocity_key_box(ax, v_key: float, scale: float, *, pad: float = 0.016):
    """The reference arrow of a 2D panel in an opaque text box inside its upper-right corner: ``v_key`` km/s at ``scale``
    [cMpc per km/s], to the scale of the panel, over its speed. The box hides what lies beneath, so nothing overlaps it."""
    from matplotlib import patheffects as pe

    x0, x1 = ax.get_xlim()
    length = v_key * scale / abs(x1 - x0)  # the arrow in axes fractions
    txt = ax.text(
        0.5,
        0.5,
        f"{v_key:g} km/s",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        zorder=13,
        fontsize=FONT_MIN["annotation"],
        color=FG,
    )
    bb = txt.get_window_extent(ax.figure.canvas.get_renderer()).transformed(ax.transAxes.inverted())
    w, h = max(length, bb.width) + 2.0 * pad, bb.height + 4.0 * pad
    left, low = 1.0 - pad - w, 1.0 - pad - h
    ax.add_patch(mpl.patches.Rectangle((left, low), w, h, transform=ax.transAxes, facecolor=BG, edgecolor=DIM, lw=1.0, zorder=12))
    mid = left + 0.5 * w
    txt.set_position((mid, low + 0.5 * pad))
    ax.annotate(
        "",
        (mid + 0.5 * length, low + h - 1.5 * pad),
        (mid - 0.5 * length, low + h - 1.5 * pad),
        xycoords=ax.transAxes,
        zorder=13,
        arrowprops=dict(arrowstyle="-|>", color=FG, lw=2.4, mutation_scale=14, shrinkA=0, shrinkB=0, path_effects=[pe.Normal()]),
    )


def _slice_image(ax, fields, L: float, *, species: str = "HI", z_index: int = 0, colorbar: bool = True, cmap=None, cax=None):
    """The log number density of one species in the plane z = z_index dx (x across, y upwards), as panel (a1) of
    ``plot_toy_fields`` (``cmap``: default ``CMAPS["density"]``); returns the image. ``fields`` the toy fields (dict), or
    a map (n_x, n_y) of the density in the plane, pixel i centred on (i + 1/2) L / n (e.g. ``simulations.voronoi_slice``).
    The box of the panel is a square; cax : the axes of the colour bar (``_map_figure``, ``_square_grid``)."""
    if isinstance(fields, dict):
        N = fields["v"].shape[0]
        dx = L / N
        ext = (-dx / 2, L - dx / 2, -dx / 2, L - dx / 2)  # cell j is centred on j dx
        ln = np.log10(np.asarray(fields["n"][species])[:, :, z_index].T)  # (y, x): imshow rows are y
    else:
        ext = (0.0, L, 0.0, L)
        ln = np.log10(np.asarray(fields, dtype=float).T)
    im = ax.imshow(
        ln,
        origin="lower",
        extent=ext,
        cmap=cmap or CMAPS["density"],
        norm=_density_norm(ln),
        interpolation="nearest",
        aspect="auto",
    )
    if colorbar:
        ax.figure.colorbar(
            im, cax=cax, ax=None if cax is not None else ax, label=rf"$\log_{{10}} n_{{\rm {species}}}\ [\mathrm{{cm^{{-3}}}}]$"
        )
    ax.set_box_aspect(1.0)
    ax.set(xlabel=LABELS["x"], ylabel="y [cMpc] (line of sight)")
    return im


def plot_toy_fields(
    fields,
    L: float,
    *,
    z_index: int = 0,
    species=None,
    arrow_every: int = 8,
    centres: str = "nodes",
    cmap=None,
    velocity_cmap=None,
    figsize=None,
):
    """The gas of one toy box in the plane of the cell layer ``z_index`` of the third axis (notebook 01, A2): rows number
    density (log, ``cmap``, default ``CMAPS["density"]``) and peculiar velocity (colour: v_y, the component along the
    skewers, ``velocity_cmap``, default ``CMAPS["diverging"]``; arrows: (v_x, v_y) in the plane, every
    ``arrow_every``-th cell, one scale for the figure from ``velocity_arrow_scale``, with a reference arrow; when every
    velocity is zero, the row says so and has no arrows, in a text box inside the panel); one column per species
    (``species``, default every species of ``fields["n"]``), named by the colour-bar labels (no titles). Every slice is a true
    square of one size, its colour bar at a fixed place (``_square_grid``, the largest that fits ``figsize``), with the axis
    labels and numbers on the outer panels only. The temperature of the toy boxes is a function of the density (T = T0 (1 + delta)^(gamma - 1)), so it is
    not drawn.

    fields : ``ToyBoxes.fields`` (n {species: (N, N, N)}, v (N, N, N, 3)); L : box side [cMpc]. x is horizontal and
    y, the line of sight of the skewers, vertical. ``centres``: "nodes" (cell j centred on j L / N, the toy grid) or
    "pixels" (pixel j centred on (j + 1/2) L / N: maps of a plane with one layer, e.g. ``simulations.voronoi_slice`` of
    each species, n (N, N, 1) and v (N, N, 1, 3), notebook 03). Returns (fig, axs (2, n_species), info {arrow_scale,
    key_kms}).
    """
    _check_option("centres", centres, ("nodes", "pixels"))
    N = fields["v"].shape[0]
    dx = L / N
    ext = (-dx / 2, L - dx / 2, -dx / 2, L - dx / 2) if centres == "nodes" else (0.0, L, 0.0, L)
    sl = lambda a: np.asarray(a)[:, :, z_index].T  # (y, x): imshow rows are y
    species = list(fields["n"]) if species is None else list(species)
    fig, axs, caxs = _square_grid(2, len(species), figsize)
    vy = sl(fields["v"][..., 1])
    v_lim = float(np.percentile(np.abs(vy), 99.5))
    still = v_lim == 0.0
    norm_v = mpl.colors.Normalize(-v_lim, v_lim) if not still else mpl.colors.Normalize(-1.0, 1.0)
    s = slice(arrow_every // 2, N, arrow_every)
    xa = (np.arange(N)[s] + (0.5 if centres == "pixels" else 0.0)) * dx
    X, Y = np.meshgrid(xa, xa, indexing="xy")
    vx_a, vy_a = sl(fields["v"][..., 0])[s, s], vy[s, s]
    scale = key = 0.0
    if not still:
        scale = velocity_arrow_scale(np.stack([vx_a.ravel(), vy_a.ravel()], -1), np.full(vx_a.size, arrow_every * dx))
        key = velocity_key_speed(np.stack([vx_a.ravel(), vy_a.ravel()], -1))
    for c, sp in enumerate(species):
        src = fields if centres == "nodes" else np.asarray(fields["n"][sp])[:, :, z_index]
        _slice_image(axs[0, c], src, L, species=sp, z_index=z_index, cmap=cmap, cax=caxs[0, c])
        ax = axs[1, c]
        im = ax.imshow(
            vy,
            origin="lower",
            extent=ext,
            cmap=velocity_cmap or CMAPS["diverging"],
            norm=norm_v,
            interpolation="nearest",
            aspect="auto",
        )
        fig.colorbar(im, cax=caxs[1, c], label=r"$v_y$ (along the skewers) [km s$^{-1}$]")
        ax.set(xlabel=LABELS["x"], ylabel="y [cMpc] (line of sight)", xlim=ext[:2], ylim=ext[2:])
        if still:
            ax.text(
                0.5,
                0.5,
                "no peculiar velocities: v = 0",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=FG,
                fontsize=FONT_MIN["annotation"] + 3,
                path_effects=_halo(),
            )
        else:
            ax.quiver(
                X, Y, vx_a * scale, vy_a * scale, angles="xy", scale_units="xy", scale=1.0, color=FG, width=0.0025, zorder=5
            )
            _velocity_key_box(ax, key, scale)
    for r, c in np.ndindex(axs.shape):  # one set of axis labels and numbers: the outer panels
        if c > 0:
            axs[r, c].set_ylabel("")
            axs[r, c].tick_params(labelleft=False)
        if r < axs.shape[0] - 1:
            axs[r, c].set_xlabel("")
            axs[r, c].tick_params(labelbottom=False)
    return fig, axs, dict(arrow_scale=scale, key_kms=key)


class _ArrowHandle(mpl.lines.Line2D):
    """The legend entry of a path drawn with arrows along it (``_ArrowHandler``): its colour and line width."""

    def __init__(self, **kw):
        super().__init__([], [], **kw)


class _ArrowHandler(HandlerBase):
    """Draws an ``_ArrowHandle`` as a line across the legend handle with its arrowhead at the end, along the line."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        y = 0.5 * height - ydescent
        arrow = mpl.patches.FancyArrowPatch(
            (-xdescent, y),
            (-xdescent + width, y),
            arrowstyle="-|>",
            mutation_scale=0.9 * fontsize,
            color=orig_handle.get_color(),
            lw=orig_handle.get_linewidth(),
            shrinkA=0,
            shrinkB=0,
            transform=trans,
        )
        return [arrow]


def _spacing_mark(ax, x0: float, x1: float, y: float, text: str):
    """The spacing of two neighbouring skewers on ``ax``: a double arrow from x0 to x1 at height ``y`` (data units) with
    ``text`` centred above it, both outlined in the background colour so that they read over any colour map."""
    ann = ax.annotate(
        "",
        xy=(x1, y),
        xytext=(x0, y),
        xycoords="data",
        annotation_clip=False,
        arrowprops=dict(arrowstyle="<->", color=FG, lw=1.6, shrinkA=0, shrinkB=0),
        zorder=8,
    )
    ann.arrow_patch.set_path_effects(_halo(4.0))
    ax.annotate(
        text,
        xy=(0.5 * (x0 + x1), y),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color=FG,
        fontsize=FONT_MIN["annotation"],
        path_effects=_halo(),
        annotation_clip=False,
        zorder=8,
    )


def plot_skewer_slice(
    fields,
    L: float,
    columns,
    *,
    z_index: int = 0,
    species: str = "HI",
    highlight=None,
    n_arrows: int = 4,
    cmap=None,
    spacing: float | None = None,
    kms_per_cMpc: float | None = None,
    zoom: bool | None = None,
    min_gap_in: float = 0.35,
    figsize=(12, 10.5),
):
    """Where the skewers run (notebook 02, B1): the number density of ``species`` in the plane of the cell layer
    ``z_index`` of the third axis (as panel (a1) of ``plot_toy_fields``; ``cmap``, default ``CMAPS["density"]``), a plane
    that contains the line of sight (y) and the row of skewers with i_z = z_index; those skewers as thin black lines
    along y, each with ``n_arrows`` tiny arrows along its tangent (+y, the direction of the photons' path), and the
    spacing of two neighbours marked near the top of the panel. The legend, inside the panel, draws a skewer as a line
    with its arrowhead along it (``_ArrowHandler``). Equal comoving spans look equal and the colour bar does not deform
    the panel (``_map_figure``).

    fields : the toy fields of one box (dict: the cell layer ``z_index``), or a map (n_x, n_y) of the density in the
    plane of the row of skewers (e.g. ``simulations.voronoi_slice`` of a snapshot; notebook 04), pixel i centred on
    (i + 1/2) L / n. columns : (N_sk, 2) the node indices (i_x, i_z) of the skewers (``core.lattice_columns``), at
    x = i_x dx with dx the cell size of the fields, or ``spacing`` [cMpc] with a map. highlight : ignored (kept so that
    older calls run). kms_per_cMpc : u [km/s per cMpc]; given, the top and right axes in km/s (v = u x, u y) and the
    spacing in both units. zoom : the spacing drawn in a zoomed inset (upper left, its range marked on the panel): None
    (default) when the two neighbours are less than ``min_gap_in`` inches apart on the page, True always, False never.
    Returns (fig, ax, info {n_row, spacing_cMpc, spacing_mark: "panel", "inset" or None})."""
    if isinstance(fields, dict):
        dx = L / fields["v"].shape[0]
        lo = -dx / 2  # cell j centred on j dx
    elif spacing is None:
        raise ValueError("plot_skewer_slice with a density map needs spacing, the distance of neighbouring columns [cMpc].")
    else:
        dx, lo = float(spacing), 0.0
    cols = np.atleast_2d(np.asarray(columns))
    row = np.sort(cols[cols[:, 1] == z_index, 0])
    if row.size == 0:
        raise ValueError(f"no skewer in the layer i_z = {z_index}.")
    vel = kms_per_cMpc is not None
    fig, ax, cax = _map_figure(figsize, 1.0, top=1.45 if vel else 0.3, right=1.55 if vel else 0.15)
    im = _slice_image(ax, fields, L, species=species, z_index=z_index, cmap=cmap, cax=cax)
    x = row * dx
    y0, y1 = lo, lo + L
    ax.vlines(x, y0, y1, colors="black", lw=0.6, zorder=5)
    ya = (np.arange(n_arrows) + 0.5) / n_arrows * L
    Xa, Ya = np.meshgrid(x, ya)
    ax.quiver(
        Xa,
        Ya,
        np.zeros_like(Xa),
        np.full_like(Ya, 0.025 * L),
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="black",
        width=0.0022,
        headwidth=4.5,
        headlength=5,
        headaxislength=4.5,
        zorder=6,
    )
    # the key in the foreground colour of the theme (white with use_style("dark")): legible on its frame
    handles = [_ArrowHandle(color=FG, lw=1.6, label=f"skewers of this layer ({row.size}), along +y")]
    ax.set(xlim=(y0, y1), ylim=(y0, y1))
    spacing = float(np.median(np.diff(x))) if row.size > 1 else float(L)
    mark = None
    if row.size > 1:
        j = min(row.size // 2, row.size - 2)
        s = float(x[j + 1] - x[j])
        text = f"{s:.3g} cMpc" + (f"\n({s * float(kms_per_cMpc):.3g} km/s)" if vel else "")
        gap_in = s / L * ax.get_position().width * fig.get_size_inches()[0]
        if (gap_in < min_gap_in) if zoom is None else bool(zoom):
            ins = ax.inset_axes([0.04, 0.58, 0.36, 0.36], zorder=9)  # above the skewers and their arrows
            ins.imshow(
                im.get_array(),
                origin="lower",
                extent=im.get_extent(),
                cmap=im.get_cmap(),
                norm=im.norm,
                interpolation="nearest",
                aspect="auto",
            )
            c, hw = 0.5 * (x[j] + x[j + 1]), 1.25 * s  # a square window, 2.5 spacings wide, at the top of the panel
            wx, wy = (c - hw, c + hw), (y1 - 2 * hw, y1)
            ins.vlines(x[(x >= wx[0]) & (x <= wx[1])], *wy, colors="black", lw=1.4, zorder=5)
            ins.set(xlim=wx, ylim=wy, xticks=[], yticks=[])
            ins.set_box_aspect(1.0)
            for sp in ins.spines.values():
                sp.set(color=FG, lw=1.3)
            _spacing_mark(ins, x[j], x[j + 1], wy[0] + 0.4 * (wy[1] - wy[0]), text)
            ax.indicate_inset_zoom(ins, edgecolor=FG, alpha=0.9)
            mark = "inset"
        else:
            _spacing_mark(ax, x[j], x[j + 1], y0 + (0.9 if vel else 0.94) * L, text)
            mark = "panel"
    if vel:
        lab = dict(fontsize=ax.xaxis.label.get_size())
        top = velocity_axis(ax, kms_per_cMpc, "r", side="top", label="x [km/s]")
        right = velocity_axis(ax, kms_per_cMpc, "r", side="right", label="y [km/s] (line of sight)")
        top.xaxis.label.set(**lab)
        right.yaxis.label.set(**lab)
        top.xaxis.set_major_locator(mpl.ticker.MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
        right.yaxis.set_major_locator(mpl.ticker.MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
        top.xaxis.set_tick_params(rotation=30, pad=2)  # the long km/s numbers: tilted, so that they do not touch
        for t in top.xaxis.get_major_ticks():
            for tl in (t.label1, t.label2):
                tl.set(ha="left", va="bottom", rotation_mode="anchor")
    _legend(
        ax,
        handles=handles,
        loc="lower right",
        ncol=1,
        fontsize=FONT_MIN["legend"],
        handler_map={_ArrowHandle: _ArrowHandler()},
        handlelength=3.0,
        framealpha=0.9,
    )
    return fig, ax, dict(n_row=int(row.size), spacing_cMpc=spacing, spacing_mark=mark)


def _ensemble_xy(res, key, theory=True):
    """(mean, error, each, theory) of one statistic of a ``skewerjax_stats.field_statistics`` result."""
    return res[key], res[key + "_err"], res[key + "_each"], (res["theory"][key] if theory else None)


_SHADE = dict(color=PALETTE["grey"], alpha=0.22, lw=0)  # outside the full-coverage range of a grid or lattice


def _check_edges(axes: dict, key: str, edges, name: str):
    """The bin edges ``edges`` given to a figure function must be those the statistics were measured with
    (``axes[key]``): the binning is done by the measurement, the figure only draws it. Returns the edges."""
    e = np.asarray(axes[key], dtype=float)
    if edges is not None:
        g = np.asarray(edges, dtype=float)
        if g.shape != e.shape or not np.allclose(g, e, rtol=1e-12, atol=0.0):
            raise ValueError(
                f"{name}: the statistics were measured with other {key} ({e.size} edges, {e[0]:.4g}-{e[-1]:.4g}); measure "
                f"them with these edges ({g.size}, {g[0]:.4g}-{g[-1]:.4g}) first."
            )
    return e


def _mark_lines(ax, marks, *, color=None, ls=_MARK["ls"], lw=_MARK["lw"], labels: bool = True, y: float = 0.97):
    """Labelled vertical lines at ``marks`` {label: x}, those inside the current x range of ``ax`` only; the labels
    vertical, at the top. Dash-dot by default: dotted grey is the BAO's alone (``_bao_mark``). Returns {label: x} of the
    lines drawn."""
    lo, hi = sorted(ax.get_xlim())
    drawn = {}
    for lbl, x in (marks or {}).items():
        if x is None or not lo <= float(x) <= hi:
            continue
        ax.axvline(float(x), color=color or DIM, ls=ls, lw=lw, zorder=3)
        if labels:
            ax.text(
                float(x),
                y,
                lbl + " ",
                transform=ax.get_xaxis_transform(),
                rotation=90,
                ha="right",
                va="top",
                color=FG,
                fontsize=FONT_MIN["annotation"],
                path_effects=_halo(),
                zorder=10,
            )
        drawn[lbl] = float(x)
    return drawn


def _shade_outside(ax, lo: float, hi: float, *, log: bool = False, pad: float = 0.08, labels=None, span=None, include=None):
    """Shade an x axis outside [lo, hi] (``_SHADE``) and set the limits to the range with a margin on each side
    (``pad``: a fraction of the range, or of the decades with ``log``; from 0 on a linear axis whose lo is > 0), widened
    to hold every x of ``include`` (points drawn beyond [lo, hi], a reference) with a margin, or to ``span`` (x0, x1) if
    given (a band beyond hi only when x1 > hi). ``labels`` (left, right): the names of the two limits, written vertically
    inside their grey bands."""
    if span is not None:
        x0, x1 = (float(x) for x in span)
    elif log:
        f = (hi / lo) ** pad
        x0, x1 = lo / f, hi * f
    else:
        x0, x1 = 0.0, hi + pad * (hi - 0.0)
    xs = np.asarray([] if include is None or span is not None else include, dtype=float).ravel()
    xs = xs[np.isfinite(xs) & (xs > 0)] if log else xs[np.isfinite(xs)]
    if xs.size:  # the same margin beyond the extreme points: 4 % of a decade, or pad of the range
        if log:
            x0, x1 = min(x0, xs.min() / 10**0.04), max(x1, xs.max() * 10**0.04)
        else:
            x0, x1 = min(x0, xs.min() - pad * (xs.max() - x0)), max(x1, xs.max() + pad * (xs.max() - x0))
    for a_, b_ in ((x0, lo), (hi, x1)):
        if b_ > a_:
            ax.axvspan(a_, b_, **_SHADE)
    ax.set_xlim(x0, x1)
    if labels:
        mid = (lambda a, b: np.sqrt(a * b)) if log else (lambda a, b: 0.5 * (a + b))
        frac = (lambda a, b: np.log(b / a) / np.log(x1 / x0)) if log else (lambda a, b: (b - a) / (x1 - x0))
        for side, ((a, b), txt) in enumerate(zip(((x0, lo), (hi, x1)), labels)):
            if txt and b > a:
                narrow = frac(a, b) < 0.03  # too narrow for the text: beside the band, on the side of the data
                ax.text(
                    (b if side == 0 else a) if narrow else mid(a, b),
                    0.5,
                    txt,
                    transform=ax.get_xaxis_transform(),
                    rotation=90,
                    ha=("left" if side == 0 else "right") if narrow else "center",
                    va="center",
                    color=FG,
                    fontsize=FONT_MIN["annotation"],
                    zorder=10,
                )


def _limit_labels(kind: str, lo: float, hi: float, unit: str = "cMpc"):
    """The labels of ``_shade_outside`` for the full-coverage limits of k ("k": k_min, k_max [unit^-1]) or r ("r")."""
    u = rf"\ \mathrm{{{unit}}}^{{-1}}" if kind == "k" else rf"\ \mathrm{{{unit}}}"
    return (rf"${kind}_{{\min}} = {lo:.3g}{u}$", rf"${kind}_{{\max}} = {hi:.3g}{u}$")


def _y_scale(ax, y_scale: str, values, *, linthresh=None, linthresh_frac: float = 1e-2, linscale: float = 1.0):
    """Set the y scale of ``ax``: "linear", "log" or "symlog" (linear within +- ``linthresh``, default
    ``linthresh_frac`` times the largest |value|, ``linscale`` decades wide)."""
    _check_option("y_scale", y_scale, ("linear", "log", "symlog"))
    if y_scale == "symlog":
        v = np.abs(np.asarray(values, dtype=float))
        top = float(np.nanmax(v[np.isfinite(v)])) if np.any(np.isfinite(v)) else 1.0
        lt = float(linthresh) if linthresh is not None else float(linthresh_frac) * (top or 1.0)
        ax.set_yscale("symlog", linthresh=lt, linscale=linscale)
    else:
        ax.set_yscale(y_scale)


_ANALYTIC = dict(color=PALETTE["purple"], lw=2.0, zorder=9)  # the continuous (infinite-volume) P(k) and xi(r) of notebook 01, A3


def _bao_lines(ax, bao_k, label: str | None = "BAO maxima") -> int:
    """Vertical lines in the BAO style (``scale_style``) at the positions ``bao_k`` (``skewerjax_stats.bao_maxima``, in the units
    of the x axis), those inside the drawn range only, with one legend entry ``label`` (None: none). Returns the number of
    lines drawn."""
    if bao_k is None:
        return 0
    lo, hi = sorted(ax.get_xlim())
    inside = [float(x) for x in np.ravel(bao_k) if lo <= x <= hi]
    for i, x in enumerate(inside):
        ax.axvline(x, label=label if i == 0 else None, zorder=1, **scale_style("bao"))
    return len(inside)


LINEAR_PK_LABEL = r"linear $P(k)$, CLASS"  # the legend of the linear matter power spectrum (``linear_pk``)
_LINEAR_PK_STYLE = dict(color=FG, ls=(0, (7, 2, 1.5, 2)), lw=2.2, zorder=11, gid="linear_pk")  # dash-dot, foreground colour


def _linear_pk_curve(linear_pk, k_lo: float, k_hi: float):
    """The reference P_lin(k) of a figure (``linear_pk``: dict(k [cMpc^-1], P [cMpc^3]) as
    ``skewerjax_stats.linear_theory.linear_power`` returns, or a pair (k, P); "label" optional) inside the drawn range
    [k_lo, k_hi] of |k|: (k, P, label), or None without ``linear_pk``. The values are drawn as given (no bias, no
    redshift-space distortion, no binning)."""
    if linear_pk is None:
        return None
    if isinstance(linear_pk, Mapping):
        k, P, label = linear_pk["k"], linear_pk["P"], linear_pk.get("label", LINEAR_PK_LABEL)
    else:
        (k, P), label = linear_pk, LINEAR_PK_LABEL
    k, P = np.asarray(k, dtype=float), np.asarray(P, dtype=float)
    ok = (k >= k_lo) & (k <= k_hi) & np.isfinite(P) & (P > 0)
    return k[ok], P[ok], label


# the y label of the wedges divided by the linear P (``ratio_to``)
RATIO_PK_LABEL = r"$P_{\rm 3D}(k, \mu) \, / \, P_{\rm lin}(k)$"


def _ratio_wedges(ratio_to, shape, name: str) -> np.ndarray:
    """The divisor of the wedges of P (``ratio_to``: the linear P binned in the same cells,
    ``skewerjax_stats.linear_theory.linear_power_on_grid``, or its "P_mu" array (n_mu, n_kmu)), NaN where it is not
    positive (an empty cell)."""
    R = np.asarray(ratio_to["P_mu"] if isinstance(ratio_to, Mapping) else ratio_to, dtype=float)
    if R.shape != tuple(shape):
        raise ValueError(f"{name}: ratio_to must have the shape of the wedges of P {tuple(shape)}, got {R.shape}.")
    return np.where(np.isfinite(R) & (R > 0), R, np.nan)


def _ratio_unity(axs) -> mpl.lines.Line2D:
    """The linear P divided by itself, 1, in every panel of a ratio figure (the style of ``linear_pk``); its legend handle."""
    for ax in axs:
        ax.axhline(1.0, **_LINEAR_PK_STYLE)
    return mpl.lines.Line2D([], [], label=LINEAR_PK_LABEL + r": $P_{\rm lin} / P_{\rm lin} = 1$", **_LINEAR_PK_STYLE)


_RATIO_REFERENCE_STYLE = dict(marker="D", ms=6.5, mfc="none", mew=1.6, ls=":", lw=2.0, zorder=8)  # open diamonds, dotted


def _ratio_reference(axs_of, reference, mu, panels: bool):
    """A reference P_3D(k, mu) / P_lin(k) in its own mu wedges (``ratio_reference``: dict(mu_edges (m + 1,), k and ratio,
    one array per wedge, k [cMpc^-1]; "label" optional), as ``reference_data.P3D_PLIN_FORESTFLOW``) on a ratio figure of
    the wedges ``mu`` (the edges of the measurement): open diamonds on a dotted line, every point (the x range of the
    figure widens to hold them, ``_reference_k``). ``axs_of``
    {w: Axes} the panel of each of our wedges drawn. One panel (``panels`` False): every reference wedge, in the colour of
    our wedge that holds its mid mu (``mu_colors``); one panel per wedge: in the panel of wedge w, in its colour, the
    reference wedge that holds w's mid mu. Returns (legend handles, the values drawn)."""
    mu = np.asarray(mu, dtype=float)
    mr = np.asarray(reference["mu_edges"], dtype=float)
    if mr.size != len(reference["k"]) + 1 or len(reference["k"]) != len(reference["ratio"]):
        raise ValueError("ratio_reference: mu_edges must bound the wedges of k and ratio (one array each per wedge).")
    cols = mu_colors(mu.size - 1)

    def holder(edges, m):  # the wedge of ``edges`` that holds mu = m (half-open, the last closed)
        return int(np.clip(np.searchsorted(edges, m, side="right") - 1, 0, edges.size - 2))

    def curve(i):
        k, r = np.asarray(reference["k"][i], dtype=float), np.asarray(reference["ratio"][i], dtype=float)
        ok = np.isfinite(k) & np.isfinite(r)
        return k[ok], r[ok]

    label = reference.get("label", "reference")
    vals, handles = [], []
    if panels:
        for w, ax in axs_of.items():
            k, r = curve(holder(mr, 0.5 * (mu[w] + mu[w + 1])))
            ax.plot(k, r, color=cols[w], **_RATIO_REFERENCE_STYLE)
            vals.append(r)
        lbl = label + r" (each panel: the wedge holding its mid $\mu$)"
        handles.append(mpl.lines.Line2D([], [], color=PALETTE["grey"], label=lbl, **_RATIO_REFERENCE_STYLE))
        return handles, vals
    ax = next(iter(axs_of.values()))
    handles.append(mpl.lines.Line2D([], [], color=PALETTE["grey"], label=label, **_RATIO_REFERENCE_STYLE))
    last = mr.size - 2
    for i in range(mr.size - 1):
        k, r = curve(i)
        c = cols[holder(mu, 0.5 * (mr[i] + mr[i + 1]))]
        ax.plot(k, r, color=c, **_RATIO_REFERENCE_STYLE)
        vals.append(r)
        hi = r"\leq" if i == last else "<"
        handles.append(
            mpl.lines.Line2D([], [], color=c, label=rf"  ${mr[i]:g} \leq \mu {hi} {mr[i + 1]:g}$", **_RATIO_REFERENCE_STYLE)
        )
    return handles, vals


def _reference_k(reference):
    """Every k of a ``ratio_reference`` (None: None): the x values the range of a figure must hold."""
    if reference is None:
        return None
    return np.concatenate([np.ravel(np.asarray(k, dtype=float)) for k in reference["k"]])


def _ratio_ylim(ax, values, *, unity: bool):
    """The linear y range of a ratio figure: the values drawn (the means, their errors, a reference) with a margin, the
    line 1 inside only when ``unity`` (else it may lie above the data, as the ratio of a biased tracer). Returns whether
    1 is inside the range."""
    v = np.concatenate([np.ravel(np.asarray(x, dtype=float)) for x in values]) if values else np.zeros(1)
    v = v[np.isfinite(v)]
    if unity:
        v = np.append(v, 1.0)
    if not v.size:
        return False
    lo, hi = float(v.min()), float(v.max())
    pad = 0.06 * (hi - lo) if hi > lo else 0.1 * (abs(hi) or 1.0)
    ax.set_ylim(lo - pad, hi + pad)
    return lo - pad <= 1.0 <= hi + pad


def _bao_mark(ax, r_bao, box: float, *, labels: bool = True) -> dict:
    """The BAO scale ``r_bao`` on an axis of separations up to ``box`` / 2, in the BAO style (``scale_style``): a labelled
    vertical line, folded into [0, box / 2] (``fold_periodic``: a scale beyond half the box enters through its image
    |r_BAO - n L|, so labelled). Nothing without ``r_bao``. Returns {label: x} of the line drawn."""
    if r_bao is None:
        return {}
    name = r"$r_{\rm BAO}$" if float(r_bao) <= 0.5 * float(box) else r"$|r_{\rm BAO} - nL|$"
    return _mark_lines(ax, {name: float(fold_periodic(float(r_bao), float(box)))}, labels=labels, **scale_style("bao"))


def plot_isotropic_recovery(
    res,
    *,
    quantity: str = "r2xi",
    r_bao: float | None = None,
    grf=None,
    k_edges=None,
    r_edges=None,
    k_marks=None,
    k_scale: str = "log",
    r_scale: str = "linear",
    y_scale: str | None = None,
    linthresh: float | None = None,
    linthresh_frac: float = 1e-2,
    linscale: float = 1.0,
    n_curve: int = 600,
    x_bin: str = "weighted",
    r_marks=None,
    each_label: str = "per realisation",
    show_analytic: bool = False,
    bao_k=None,
    figsize=(22, 12),
):
    """P(|k|) and xi(|r|) of many realisations of a 3D field against their exact expectation (notebook 01, A3), or, with
    no expectation in ``res`` (a simulation, notebook 03), the measurement alone (one row, no residuals).

    res : ``skewerjax_stats.field_statistics`` (the mean over the realisations, its error, every realisation, the
    expectation ``theory`` binned like the measurement, the ``axes``, the full-coverage ``limits``). Columns: (a) P(|k|)
    (k the mode-weighted centre of each bin, for the measurement and the expectation alike) and (b) xi(|r|); rows: the
    statistic (every realisation faint, the mean with the error of the mean, the expectation on top) and its residual:
    measured / expected - 1 for P, (measured - expected) / error for xi. No titles. Outside the full-coverage range of
    the grid, k < k_min = 2 pi / L and k > k_max = pi / dx, r < r_min = dx and r > r_max = L / 2, the axes are shaded,
    with the limits written inside the grey bands (``res["limits"]``).

    quantity : "r2xi" (r^2 xi, the standard BAO view) or "xi" in panel (b); y_scale : of panel (b), "linear" or "symlog"
    (default: linear for r2xi, symlog for xi; ``linthresh``, ``linthresh_frac``, ``linscale``: ``_y_scale``).
    k_scale, r_scale : "log" or "linear" (defaults: log k, linear r). r_bao : a labelled line at the BAO scale [cMpc], in
    the BAO style (``_bao_mark``: folded when it lies beyond L / 2, e.g. TNG50-4), in (b) and its residual panel. grf : the ``PowerLawGRF`` of the realisations: its continuous P(k) (``power``) and xi(r) (``correlation``,
    the closed form) as a purple line, at ``n_curve`` points across the full-coverage range, and, where the closed form
    holds (-2 < n_s < 0), xi(r) - xi_bar_V (``skewerjax_stats.integral_constraint``: the mean of xi over the box, the term of
    the k = 0 mode) as a dashed purple line, in (b) and in units of the error in its residual panel. bao_k : the BAO maxima
    (``skewerjax_stats.bao_maxima``) [cMpc^-1], lines in the BAO style in (a) and its residual panel, without a legend entry. x_bin : where each bin is
    drawn, "weighted" (default: the mode- or separation-weighted mean |k| or |r| of the measurement), "linear" (the
    midpoint of its edges) or "log" (their geometric mean) (``skewerjax_stats.bin_centres``; the values do not move). k_marks : {label: k}
    labelled vertical lines in (a) (``_mark_lines``; e.g. the transitions k_1, k_2 of the |k| bins), each drawn only inside the
    axis range (which does not extend to them). ``k_edges``, ``r_edges``: the |k| and |r| bins, checked against those of
    the measurement (``_check_edges``). r_marks : {label: r} further labelled lines in (b); each_label : the
    legend of the faint realisations ("{n}": their number). Returns (fig, axs (2, 2), or (1, 2) without an expectation,
    summary dict: chi2/dof of P, max |P / P_th - 1|, mean pull and chi2/dof of xi (diagonal; with an expectation),
    n_real, xi_curve_r: the r range of the continuous xi [cMpc], xi_bar_V: the integral constraint, with ``grf``)."""
    _check_option("quantity", quantity, ("r2xi", "xi"))
    _check_option("k_scale", k_scale, ("log", "linear"))
    _check_option("r_scale", r_scale, ("log", "linear"))
    y_scale = y_scale or ("linear" if quantity == "r2xi" else "symlog")
    a = res["axes"]
    _check_edges(a, "k_edges", k_edges, "plot_isotropic_recovery")
    _check_edges(a, "r_edges", r_edges, "plot_isotropic_recovery")
    lim = res["limits"]
    has_th = "theory" in res
    if has_th:
        fig, axs = plt.subplots(
            2, 2, figsize=figsize, sharex="col", gridspec_kw={"height_ratios": [2.0, 1.0]}, layout="constrained"
        )
    else:  # a measurement without an expectation (a simulation): the statistic only, no residual row
        fig, axs = plt.subplots(1, 2, figsize=(figsize[0], 0.6 * figsize[1]), layout="constrained", squeeze=False)
    col, n = ENTITY_COLORS["density"], res["n_real"]
    k = bin_centres(a["k_edges"], x_bin, a["k_iso"])  # where the bins are drawn
    P, Pe, Peach, Pth = _ensemble_xy(res, "P_iso", theory=has_th)
    ok = np.isfinite(P) & (np.isfinite(Pth) if has_th else True)
    for y in Peach:
        axs[0, 0].plot(k[ok], y[ok], color=col, **_EACH)
    axs[0, 0].plot([], [], color=col, lw=1.2, alpha=0.5, label=each_label.format(n=n))
    if has_th:
        axs[0, 0].plot(k[ok], Pth[ok], color=FG, lw=2.2, zorder=8, label="expectation")
    if grf is not None:
        kc = np.geomspace(lim["k_min"], lim["k_max"], int(n_curve))
        if show_analytic:
            axs[0, 0].plot(kc, np.asarray(grf.power(kc)), label="analytic input", **_ANALYTIC)
    axs[0, 0].errorbar(k[ok], P[ok], Pe[ok], color=col, label=r"mean $\pm$ error", **_MEAN)
    if has_th:
        rel, rel_e = P[ok] / Pth[ok] - 1, Pe[ok] / Pth[ok]
        axs[1, 0].errorbar(k[ok], rel, rel_e, color=col, **_MEAN)
        residual_band(axs[1, 0], 0.02)
        ylim = max(0.03, 1.2 * float(np.max(np.abs(rel) + np.nan_to_num(rel_e))))
    for i, ax in enumerate(axs[:, 0]):
        _shade_outside(
            ax,
            lim["k_min"],
            lim["k_max"],
            log=k_scale == "log",
            labels=None if i else _limit_labels("k", lim["k_min"], lim["k_max"]),
        )
    axs[0, 0].set(xscale=k_scale, yscale="log", ylabel=r"$P(k)$ [cMpc$^3$]")
    axs[-1, 0].set(xscale=k_scale, xlabel=r"$|k|$ [cMpc$^{-1}$]")
    if has_th:
        axs[1, 0].set(ylabel="measured / expected − 1", ylim=(-ylim, ylim))
    _mark_lines(axs[0, 0], k_marks)
    if has_th:
        _mark_lines(axs[1, 0], k_marks, labels=False)
    _bao_lines(axs[0, 0], bao_k, label=None)
    if has_th:
        _bao_lines(axs[1, 0], bao_k, label=None)
    _legend(axs[0, 0], fontsize=FONT_MIN["legend"], loc="lower left")

    r = a["r_iso"]  # the separation-weighted |r| of each bin: the weight r^2 of r^2 xi
    rx = bin_centres(a["r_edges"], x_bin, r)  # where the bins are drawn
    X, Xe, Xeach, Xth = _ensemble_xy(res, "xi_iso", theory=has_th)
    okr = np.isfinite(X) & (r > 0)
    w = r**2 if quantity == "r2xi" else np.ones_like(r)
    for y in Xeach:
        axs[0, 1].plot(rx[okr], (w * y)[okr], color=col, **_EACH)
    axs[0, 1].errorbar(rx[okr], (w * X)[okr], (w * Xe)[okr], color=col, **_MEAN)
    if has_th:
        axs[0, 1].plot(rx[okr], (w * Xth)[okr], color=FG, lw=2.2, zorder=8)
    rc = np.linspace(lim["r_min"], lim["r_max"], int(n_curve))
    xi_bar = None
    if grf is not None:
        wc = rc**2 if quantity == "r2xi" else 1.0
        xi_c = np.asarray(grf.correlation(rc), dtype=float)
        if show_analytic:
            axs[0, 1].plot(rc, wc * xi_c, label=r"$\xi$ (continuous)", **_ANALYTIC)
        if -2.0 < float(grf.n_s) < 0.0:  # the closed form of xi, integrable over the cube (a numerical transform otherwise)
            xi_bar = integral_constraint(lambda x: np.asarray(grf.correlation(x), dtype=float), 2.0 * lim["r_max"])
            if show_analytic:
                axs[0, 1].plot(rc, wc * (xi_c - xi_bar), ls="--", label=r"$\xi - \bar\xi_V$ (integral constraint)", **_ANALYTIC)
    yv = np.concatenate(
        [(w * (X - np.nan_to_num(Xe)))[okr], (w * (X + np.nan_to_num(Xe)))[okr]] + ([(w * Xth)[okr]] if has_th else [])
    )
    _y_scale(axs[0, 1], y_scale, yv, linthresh=linthresh, linthresh_frac=linthresh_frac, linscale=linscale)
    if y_scale == "linear" and grf is not None:  # the axis follows the measurement; the continuum may leave it (no k = 0 mode)
        lo, hi = float(np.nanmin(yv)), float(np.nanmax(yv))
        axs[0, 1].set_ylim(lo - 0.1 * (hi - lo), hi + 0.15 * (hi - lo))
    for i, ax in enumerate(axs[:, 1]):
        _shade_outside(
            ax,
            lim["r_min"],
            lim["r_max"],
            log=r_scale == "log",
            labels=None if i else _limit_labels("r", lim["r_min"], lim["r_max"]),
        )
        ax.set_xscale(r_scale)
    axs[0, 1].set(ylabel=r"$r^2 \xi(r)$ [cMpc$^2$]" if quantity == "r2xi" else r"$\xi(r)$")
    axs[0, 1].axhline(0.0, color=DIM, lw=0.8)
    axs[-1, 1].set(xlabel=r"$|r|$ [cMpc]")
    box = 2.0 * float(lim["r_max"])
    _bao_mark(axs[0, 1], r_bao, box)
    _mark_lines(axs[0, 1], r_marks)
    if axs[0, 1].get_legend_handles_labels()[0]:  # the analytic curves, when drawn
        _legend(axs[0, 1], fontsize=FONT_MIN["legend"], loc="lower left")
    summary = dict(n_real=int(n), xi_curve_r=(float(rc[0]), float(rc[-1])), xi_bar_V=xi_bar)
    if has_th:
        pull = (X - Xth)[okr] / Xe[okr]
        axs[1, 1].errorbar(rx[okr], pull, np.ones_like(pull), color=col, **_MEAN)
        axs[1, 1].axhline(0.0, color=FG, lw=1.0)
        axs[1, 1].axhspan(-2, 2, color=DIM, alpha=0.15, lw=0)
        axs[1, 1].set(ylabel=r"$(\hat\xi - \xi_{\rm th})/\sigma$", ylim=(-5, 5))
        _bao_mark(axs[1, 1], r_bao, box, labels=False)
        _mark_lines(axs[1, 1], r_marks, labels=False)
        if xi_bar is not None:  # the continuum minus the constraint against the exact expectation, in the same units
            xi_r = np.asarray(grf.correlation(r[okr]), dtype=float)
            axs[1, 1].plot(rx[okr], (xi_r - xi_bar - Xth[okr]) / Xe[okr], ls="--", **_ANALYTIC)
        summary.update(
            P_chi2_dof=float(np.mean(((P[ok] - Pth[ok]) / Pe[ok]) ** 2)),
            P_max_rel=float(np.max(np.abs(rel))),
            xi_mean_pull=float(np.mean(pull)),
            xi_chi2_dof=float(np.mean(pull**2)),
        )
    return fig, axs, summary


def _nice(x: float) -> float:
    """x rounded to one significant figure."""
    return float(f"{x:.1g}") if x != 0 else 0.0


def _three_levels(vmin: float, vmax: float, *, log: bool = False) -> np.ndarray:
    """Three iso-contour levels, rounded to one significant figure: at 1/4, 1/2 and 3/4 of the decades between ``vmin``
    and ``vmax`` (``log``: P), or at 1/4, 1/2 and 3/4 of ``vmax`` (r^2 xi: the positive side, where the correlation and
    the BAO ring are)."""
    if log:
        lo, hi = np.log10(vmin), np.log10(vmax)
        lv = [_nice(10.0 ** (lo + f * (hi - lo))) for f in (0.25, 0.5, 0.75)]
    else:
        lv = [_nice(f * vmax) for f in (0.25, 0.5, 0.75)]
    return np.unique(lv)


def _contour_band(ax, x, y, M, E, levels, n_sigma: float = 1.0, **kw):
    """The uncertainty of measured iso-contours: for each level, the region where the level lies within M +- n_sigma E
    (the values M and their errors E on the bin centres x (columns) and y (rows), M[y, x]); nothing on a map smaller
    than 2 x 2 bins."""
    if min(np.shape(M)) < 2:
        return
    for lv in levels:
        Z = (np.asarray(M) - lv) / np.where(np.asarray(E) > 0, E, np.nan)
        ax.contourf(
            x,
            y,
            np.ma.masked_invalid(Z),
            levels=[-float(n_sigma), float(n_sigma)],
            colors=[_BAND["color"]],
            alpha=_BAND["alpha"],
            zorder=4,
            **kw,
        )


def _contours(ax, x, y, M, levels, fmt, **kw):
    """Iso-contours of M[y, x] on the bin centres, labelled with their value (None on a map smaller than 2 x 2 bins)."""
    if min(np.shape(M)) < 2:
        return None
    ci = ax.contour(x, y, np.ma.masked_invalid(M), levels=levels, **kw)
    ax.clabel(ci, fmt=fmt, fontsize=FONT_MIN["floor"], inline=False)
    return ci


# the cell positions of a map: small, neutral, under the contours
_DOTS = dict(ls="none", marker="o", ms=2.6, mew=0, color=FG, alpha=0.55, zorder=1.5)


def _cell_dots(ax, x, y, ok) -> dict:
    """A small neutral dot (``_DOTS``) at (x, y) of every cell of a map where ``ok`` (the mode- or pair-weighted mean
    position of the cell, where its value is computed), under the contours and the rays. Returns dict(x, y) of the dots."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.asarray(ok, dtype=bool) & np.isfinite(x) & np.isfinite(y)
    ax.plot(x[keep], y[keep], **_DOTS)
    return dict(x=x[keep], y=y[keep])


def _axis_mode_strips(ax, src, a, eq, ep, ys, colormap, norm, *, column: bool, row: bool, dots: bool) -> dict:
    """The two axis planes of P that the map's bins leave out (``GridStatistics3D``: ``P_kperp0``, ``P_kpar0``), drawn in
    the strips between the axes and the first edges, with the map's ``colormap`` and ``norm``: the column [0, eq[0]) holds
    k_perp = 0 (the transverse mean of delta, mu = 1) per k_par row, the row [0, ep[0]) holds k_par = 0 (each skewer's
    line-of-sight mean, mu = 0) per k_perp bin; the corner (0, 0), the box mean, stays empty. ``dots``: one at (0, k_par)
    and at (mode-weighted k_perp, 0) of every strip cell with modes (``_cell_dots``). ``src``: the dict drawn (the
    measurement or the expectation); a missing key draws nothing. Returns dict(column, row) of the values drawn."""
    out = {}
    for key, on in (("P_kperp0", column), ("P_kpar0", row)):
        if not on or key not in src:
            continue
        v = np.asarray(src[key], dtype=float)
        v = np.where(np.isfinite(v) & (v > 0), v, np.nan)
        if key == "P_kperp0":
            ax.pcolormesh([0.0, eq[0]], ys * ep, np.ma.masked_invalid(v[:, None]), cmap=colormap, norm=norm, shading="flat")
            if dots:
                y = np.asarray(a.get("kpar_kperp0", a["kpar"]), dtype=float)
                _cell_dots(ax, np.zeros_like(y), ys * y, np.isfinite(v))
            out["column"] = v
        else:
            ax.pcolormesh(eq, [0.0, ys * ep[0]], np.ma.masked_invalid(v[None, :]), cmap=colormap, norm=norm, shading="flat")
            if dots:
                x = np.asarray(a.get("kperp_kpar0", a["kperp"]), dtype=float)
                _cell_dots(ax, x, np.zeros_like(x), np.isfinite(v))
            out["row"] = v
    return out


def _map_legend_entries(*, expected: bool, measured: bool, n_sigma: float, empty: str | None, sym: str, dots: str | None = None):
    """The entries of the legend of a map (``plot_kpar_kperp_maps``, ``plot_rpar_rperp_maps``), (handles, labels): "expected
    iso-contours" (dashed), one entry for the measured contours with their band (the line over the shaded patch,
    ``HandlerTuple``, in ``_pair_key``), the empty bins only when the drawn range holds one (``empty``: their label, or
    None), and the dots of the cell positions (``dots``: their label, or None)."""
    h, lab = [], []
    if expected:
        h.append(mpl.lines.Line2D([], [], color=FG, ls="--", lw=1.4))
        lab.append(f"expected iso-{sym} contours")
    if measured:
        h.append((mpl.patches.Patch(**_BAND), mpl.lines.Line2D([], [], color=PALETTE["green"], lw=1.8)))
        lab.append(rf"measured iso-{sym} contours $\pm\,{float(n_sigma):g}\sigma$")
    if empty:
        h.append(mpl.patches.Patch(facecolor=mpl.colors.to_rgba(DIM, 0.3)))
        lab.append(empty)
    if dots:
        h.append(mpl.lines.Line2D([], [], **{**_DOTS, "ms": 6, "alpha": 0.8}))
        lab.append(dots)
    return h, lab


def _fmt_r2xi(x):
    return f"{x:g}".replace("-", "−")


def plot_kpar_kperp_maps(
    res,
    *,
    kperp_edges=None,
    n_sigma: float = 1.0,
    levels=None,
    cmap=None,
    kpar_scale: str = "log",
    kperp_scale: str = "log",
    k_marks=None,
    kms_per_cMpc: float | None = None,
    mu_edges=None,
    show_mu: bool = True,
    show_contours: bool = True,
    show_modes: bool = False,
    show_axis_modes: bool = True,
    figsize=(14, 12.5),
):
    """P(k_perp, k_par) of many realisations on the grid's own modes (notebook 01, A3), as two figures with exactly the
    format of ``plot_overflux_kpar_kperp`` (the shared single-panel map; ``unit="cMpc"``): the expectation, then the
    mean measured, on ONE logarithmic colour scale (the expectation's limits; ``cmap``, default ``CMAPS["diverging"]``)
    and with the same iso-P contour ``levels`` (default three, ``_three_levels``): the expectation's dashed in both, the
    measured ones green in the second with the band where the level lies within the mean +- ``n_sigma`` times its error.
    k_perp across and k_par = |k_y| along the line of sight, both in cMpc^-1, logarithmic by default (``kpar_scale``,
    ``kperp_scale``: "log" or "linear"). Rows: one per mode of the grid along the line of sight, k_par = 2 pi m / L, m =
    1 .. N / 2, each centred on it; columns: the k_perp bins ``kperp_edges`` (default those of the measurement; checked);
    a column with no mode is light grey. ``k_marks`` {label: k}: labelled vertical lines, each within [k_min, k_max]
    (``res["limits"]``). ``kms_per_cMpc``: reference axes in s/km (e.g. the boxes' aH; None: none). The wedges of the P
    wedges (``mu_edges``, default those of the measurement, ``axes["pk_mu_edges"]``) as white rays (``_mu_rays``). The legend
    (``_map_legend_entries``): the expected contours, the measured contours with their band, and the empty bins when there are
    some. ``show_mu``, ``show_contours``, ``show_modes`` (the dots at the mode-weighted mean (k_perp, k_par) of every
    cell), ``show_axis_modes`` (the k_perp = 0 column and the k_par = 0 row): ``plot_overflux_kpar_kperp``'s, in both figures; on linear axes both start at the origin. res :
    ``skewerjax_stats.field_statistics``; without an expectation (a simulation, notebook 03) the measured figure only, on the
    measurement's colour scale. Returns (figs (2,): expected, measured, or (1,): measured; axs; chi2/dof of (measured -
    expected) / error per bin, or None)."""
    has_th = "theory" in res
    Pm = res["P_map"]
    Pth = res["theory"]["P_map"] if has_th else Pm
    good = np.isfinite(Pm) & np.isfinite(Pth) & (Pm > 0) & (Pth > 0)
    norm = mpl.colors.LogNorm(np.nanmin(Pth[good]), np.nanmax(Pth[good]))
    levels = _three_levels(norm.vmin, norm.vmax, log=True) if levels is None else np.sort(np.asarray(levels, dtype=float))
    lim = res.get("limits") or {}
    marks = {k: v for k, v in (k_marks or {}).items() if lim.get("k_min", -np.inf) <= v <= lim.get("k_max", np.inf)}
    out = [
        plot_overflux_kpar_kperp(
            res,
            kms_per_cMpc=kms_per_cMpc,
            kperp_edges=kperp_edges,
            n_sigma=n_sigma,
            levels=levels,
            cmap=cmap,
            kpar_scale=kpar_scale,
            kperp_scale=kperp_scale,
            k_marks=marks,
            unit="cMpc",
            mu_edges=mu_edges,
            theory=res.get("theory"),
            show=show,
            norm=norm,
            legend=True,
            show_mu=show_mu,
            show_contours=show_contours,
            show_modes=show_modes,
            show_axis_modes=show_axis_modes,
            figsize=figsize,
        )
        for show in (("expected", "measured") if has_th else ("measured",))
    ]
    return np.array([o[0] for o in out], dtype=object), np.array([o[1] for o in out], dtype=object), out[-1][2]


def _mu_rays(
    ax,
    mu_edges,
    r_max,
    *,
    labels: bool = True,
    sector: float | None = 0.14,
    y_scale: float = 1.0,
    kind: str = "r",
    log: bool = False,
):
    """The wedges of mu = r_par / r (or k_par / k) in the (perp, par) plane, perp horizontal and par vertical: one white
    dash-dot ray from the origin to the edge of the drawn region per inner edge of ``mu_edges`` (mu = 0 and 1 are the
    axes), labelled with its mu, and near the origin a small transparent sector per wedge in its colour of
    ``plot_xi_mu_wedges`` and ``plot_pk_mu_wedges`` (``mu_colors``; radius ``sector`` times the side; None: none). The
    edges of the statistic drawn: the xi wedges' (``axes["mu_edges"]``) on the (r_perp, r_par) maps, the P wedges'
    (``axes["pk_mu_edges"]``) on the (k_perp, k_par) maps. ``r_max``: the side of the square [0, r_max]^2, or (x_max,
    y_max) the rectangle the rays run to; mu and the sides are in comoving units on both axes; ``y_scale`` converts the
    comoving r_par (or k_par) to the units of the y axis (u for r_par in km/s, 1 / u for k_par in s/km; the rays and
    sectors are drawn in those units). ``log``: a logarithmic axis (the rays sampled along their length; no sectors, the
    origin is not on the axes). ``kind``: "r" or "k" (the legend label). Returns the legend handle of the rays."""
    from matplotlib import patheffects as pe

    edge = [pe.withStroke(linewidth=3.2, foreground=(0, 0, 0, 0.55))]
    mu = np.asarray(mu_edges, dtype=float)
    ys = float(y_scale)
    xm, ym = (float(r_max),) * 2 if np.ndim(r_max) == 0 else (float(x) for x in r_max)
    for m in mu[1:-1]:
        d = np.array([np.sqrt(1.0 - m * m), m])  # (perp, par)
        t_end = min(xm / d[0], ym / d[1])  # = r_max / max(d) on the square
        end = t_end * d * np.array([1.0, ys])
        if log:
            t = np.geomspace(1e-4 * t_end, t_end, 128)
            ax.plot(t * d[0], ys * t * d[1], color="white", ls="-.", lw=1.6, zorder=7, path_effects=edge)
        else:
            ax.plot([0.0, end[0]], [0.0, end[1]], color="white", ls="-.", lw=1.6, zorder=7, path_effects=edge)
        if labels:
            ax.text(
                *((0.6 if log else 0.86) * end),
                rf"$\mu = {m:g}$",
                color="white",
                fontsize=FONT_MIN["annotation"],
                ha="left",
                va="top",
                zorder=9,
                path_effects=[pe.withStroke(linewidth=3, foreground="black")],
            )
    if sector and not log:
        cols = mu_colors(mu.size - 1)
        for w in range(mu.size - 1):
            th = np.linspace(np.arcsin(mu[w]), np.arcsin(mu[w + 1]), 40)
            rho = sector * min(xm, ym)
            xy = np.vstack([[0.0, 0.0], np.column_stack([rho * np.cos(th), ys * rho * np.sin(th)])])
            ax.add_patch(
                mpl.patches.Polygon(
                    xy,
                    closed=True,
                    facecolor=cols[w],
                    alpha=0.8,
                    edgecolor="white",
                    lw=1.0,
                    zorder=8,
                )
            )
    what = r"$\mu = r_\parallel / r$" if kind == "r" else r"$\mu = k_\parallel / k$"
    return mpl.lines.Line2D(
        [], [], color="white", ls="-.", lw=1.6, path_effects=edge, label=f"wedges of {what} (sectors: their colours)"
    )


def _r2xi_scale(values):
    """The linear, diverging colour scale of r^2 xi centred on 0, from minus to plus the largest positive value (the BAO
    ring, or the strongest correlation), so that the large negative r^2 xi towards the corners of the box (r^2 grows)
    saturates instead of compressing the ring; its three iso-contour levels (``_three_levels``) and the colour bar's
    ``extend``."""
    v = np.asarray(values, dtype=float)
    top = float(np.nanmax(v))
    vmax = top if top > 0 else float(np.nanmax(np.abs(v)))
    extend = "min" if float(np.nanmin(v)) < -vmax else "neither"
    return mpl.colors.Normalize(-vmax, vmax), _three_levels(-vmax, vmax), extend


def _map_scale(values, *, levels=None, color_scale: str = "linear", linthresh=None, linthresh_frac: float = 1e-2, linscale=1.0):
    """The diverging colour scale of a map of r^2 xi or xi centred on 0, and its contour ``levels`` (default three,
    ``_three_levels``; they do not depend on the colour scale): ``color_scale="linear"``, from minus to plus the largest
    positive value (``_r2xi_scale``); ``"symlog"``, symmetric limits +- max |values| (linear within +- ``linthresh``, default
    ``linthresh_frac`` times the colour limit, ``linscale`` decades wide on the colour bar). Returns (norm, levels, extend)."""
    _check_option("color_scale", color_scale, ("linear", "symlog"))
    norm, auto, extend = _r2xi_scale(values)
    if color_scale == "symlog":
        vlim = float(np.nanmax(np.abs(np.asarray(values, dtype=float)))) or 1.0
        lt = float(linthresh) if linthresh is not None else float(linthresh_frac) * vlim
        if not lt > 0:
            raise ValueError(f"linthresh must be > 0, got {lt}.")
        norm, extend = mpl.colors.SymLogNorm(linthresh=lt, linscale=linscale, vmin=-vlim, vmax=vlim, base=10), "neither"
    return norm, (auto if levels is None else np.sort(np.asarray(levels, dtype=float))), extend


_MAP_QUANTITY = {  # the weight of xi in the maps and wedges, and its label
    "r2xi": (lambda r2: r2, r"$r^2\xi$", r"[cMpc$^2$]"),
    "xi": (lambda r2: np.ones_like(r2), r"$\xi$", ""),
}


def _circle_label(ax, r: float, text: str, *, y_scale: float = 1.0, angle_deg: float = 15.0):
    """A label on the circle of radius r (comoving) at ``angle_deg`` from the r_perp axis, in the style of the mu
    labels of ``_mu_rays`` (white with a dark outline); ``y_scale`` converts r_par to the units of the y axis."""
    from matplotlib import patheffects as pe

    t = np.deg2rad(angle_deg)
    ax.text(
        1.02 * r * np.cos(t),
        1.02 * y_scale * r * np.sin(t),
        text,
        color="white",
        fontsize=FONT_MIN["annotation"],
        ha="left",
        va="bottom",
        zorder=9,
        path_effects=[pe.withStroke(linewidth=3, foreground="black")],
    )


def plot_rpar_rperp_maps(
    res,
    *,
    rperp_edges=None,
    r_bao: float | None = None,
    mu_edges=None,
    n_sigma: float = 1.0,
    levels=None,
    quantity: str = "r2xi",
    color_scale: str = "linear",
    linthresh: float | None = None,
    linthresh_frac: float = 1e-2,
    linscale: float = 1.0,
    cmap=None,
    kms_per_cMpc: float | None = None,
    show_mu: bool = True,
    show_contours: bool = True,
    show_pairs: bool = False,
    figsize=(14, 12.5),
):
    """r^2 xi(r_perp, r_par) (``quantity="r2xi"``) or xi (``"xi"``) of many realisations on the grid's own separations
    (notebook 01, A3), the real-space analogue of ``plot_kpar_kperp_maps``: two figures with exactly the format of
    ``plot_overflux_rpar_rperp`` (the shared single-panel map; ``unit="cMpc"``), the expectation then the mean measured,
    on ONE diverging colour scale centred on 0 from the expectation (``_map_scale``: ``color_scale`` "linear" or
    "symlog", ``linthresh``, ``linthresh_frac``, ``linscale``; ``cmap``) and with the same contour ``levels``: the
    expectation's dashed in both, the measured ones green with the band of +- ``n_sigma`` errors in the second; the
    wedges of mu as white rays with coloured sectors (``mu_edges``, default those of the measurement); ``r_bao``: the
    circle in the BAO style, labelled. Rows: one per separation of the grid along the line of sight, r_par = j dx; columns: the
    r_perp bins ``rperp_edges`` (checked against the measurement). ``kms_per_cMpc``: reference axes in km/s (None: none).
    The legend (``_map_legend_entries``). ``show_mu``, ``show_contours``, ``show_pairs`` (the dots at the pair-weighted
    mean (r_perp, r_par) of every cell): ``plot_overflux_rpar_rperp``'s, in both figures, which start at the origin.
    res : ``skewerjax_stats.field_statistics``; without an expectation (a simulation,
    notebook 03) the measured figure only, on the measurement's colour scale; ``r_bao`` beyond L / 2: the arcs of its
    periodic images (``plot_overflux_rpar_rperp``). Returns (figs (2,): expected, measured, or (1,); axs; chi2/dof of
    (measured - expected) / error of xi per bin, or None)."""
    _check_option("quantity", quantity, tuple(_MAP_QUANTITY))
    weight = _MAP_QUANTITY[quantity][0]
    a = res["axes"]
    has_th = "theory" in res
    Xm, Xe = res["xi_map"], res["xi_map_err"]
    Xth = res["theory"]["xi_map"] if has_th else Xm
    good = np.isfinite(Xm) & np.isfinite(Xth)
    w = weight(np.nan_to_num(a["rpar_map"]) ** 2 + np.nan_to_num(a["rperp_map"]) ** 2)
    norm, levels, _ = _map_scale(
        (w * Xth)[good],
        levels=levels,
        color_scale=color_scale,
        linthresh=linthresh,
        linthresh_frac=linthresh_frac,
        linscale=linscale,
    )
    out = [
        plot_overflux_rpar_rperp(
            res,
            kms_per_cMpc=kms_per_cMpc,
            rperp_edges=rperp_edges,
            r_bao=r_bao,
            mu_edges=mu_edges,
            n_sigma=n_sigma,
            levels=levels,
            quantity=quantity,
            cmap=cmap,
            unit="cMpc",
            theory=res.get("theory"),
            show=show,
            norm=norm,
            legend=True,
            show_mu=show_mu,
            show_contours=show_contours,
            show_pairs=show_pairs,
            figsize=figsize,
        )
        for show in (("expected", "measured") if has_th else ("measured",))
    ]
    chi2 = float(np.mean(((Xm - Xth)[good] / Xe[good]) ** 2)) if has_th else None
    return np.array([o[0] for o in out], dtype=object), np.array([o[1] for o in out], dtype=object), chi2


def _wedge_labels(mu) -> list:
    """The legend label of every wedge of the edges ``mu``, with the fewest decimals (two to four) that keep the edges
    distinct (the narrow wedges near mu = 1 of edges even in angle need three)."""
    mu = np.asarray(mu, dtype=float)
    d = next((d for d in (2, 3) if np.all(np.diff(np.round(mu, d)) > 0)), 4)
    return [rf"${lo:.{d}f} < \mu < {hi:.{d}f}$" for lo, hi in zip(mu[:-1], mu[1:])]


def _wedge_x(edges, x_bin: str, counts, centres) -> np.ndarray:
    """Where the bins of the mu wedges are drawn, one position per bin shared by every wedge (the points of all the wedges
    sit at the bins of ``edges``): the ``x_bin`` rule of the other figures (``skewerjax_stats.bin_centres``) on the mean of
    ``centres`` (n_mu, n_bins: the mode- or separation-weighted mean |k| or |r| of every cell) over every wedge, weighted
    by ``counts`` (its modes or separations): the weighted centre of all the modes (k > 0) or separations (r > 0) of the
    bin, the k_iso of ``plot_overflux_3d`` when the bins are those of P(|k|). A bin empty in every wedge: its middle."""
    n = np.nan_to_num(np.asarray(counts, dtype=float))
    c = np.where(n > 0, np.nan_to_num(np.asarray(centres, dtype=float)), 0.0)
    tot = n.sum(0)
    w = np.where(tot > 0, (c * n).sum(0) / np.where(tot > 0, tot, 1.0), bin_centres(edges, "linear"))
    return bin_centres(edges, x_bin, w)


def _empty_cells(axes: dict, key: str, values) -> np.ndarray:
    """The cells (n_mu, n_bins) of the wedges that hold no mode or separation (``axes[key]`` = 0), whose values are NaN;
    without the counts, the non-finite values."""
    n = axes.get(key)
    return (np.asarray(n) == 0) if n is not None else ~np.isfinite(np.asarray(values, dtype=float))


def _open_gaps(ax, x, y, computed, empty, color, *, ms: float = 6, zorder: float = 6.5) -> np.ndarray:
    """Open (unfilled) markers at the empty bins between two computed ones of one wedge (``empty``, inside the range of
    ``computed``), on the straight line drawn between their computed neighbours: interpolated in the coordinates of the
    axes' scales (log, symlog or linear), so the line passes through each marker; no marker beyond the first and last
    computed bins (no extrapolation). Call after the scales are set. Returns the indices of the bins marked."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    comp = np.flatnonzero(np.asarray(computed, dtype=bool))
    if comp.size < 2:
        return np.empty(0, dtype=int)
    gap = np.flatnonzero(np.asarray(empty, dtype=bool))
    gap = gap[(gap > comp[0]) & (gap < comp[-1])]
    if gap.size == 0:
        return gap
    tr = ax.transScale  # the scales of both axes, before the limits: straight lines on the page are straight here
    pts = tr.transform(np.column_stack([x[comp], y[comp]]))
    xg = tr.transform(np.column_stack([x[gap], np.full(gap.size, y[comp][0])]))[:, 0]
    yv = tr.inverted().transform(np.column_stack([xg, np.interp(xg, pts[:, 0], pts[:, 1])]))[:, 1]
    ax.plot(x[gap], yv, ls="none", marker="o", ms=ms, color=color, mfc="none", mec=color, mew=1.5, zorder=zorder)
    return gap


_UNITS = {  # the r and k labels of the 3D statistics: comoving (the fields, and every isotropic quantity) or velocity
    "cMpc": dict(
        r=r"$r$ [cMpc]",
        r2=r"$r^2 \xi(r)$ [cMpc$^2$]",
        k=r"$|k|$ [cMpc$^{-1}$]",
        P=r"$P(k)$ [cMpc$^3$]",
    ),
    "km/s": dict(
        r=r"$r$ [km s$^{-1}$]",
        r2=r"$r^2 \xi(r)$ [(km s$^{-1}$)$^2$]",
        k=r"$|k|$ [s km$^{-1}$]",
        P=r"$P(k)$ [(km s$^{-1}$)$^3$]",
    ),
}


def _units(unit: str) -> dict:
    if unit not in _UNITS:
        raise ValueError(f"unit must be one of {tuple(_UNITS)}, got {unit!r}.")
    return _UNITS[unit]


class _LogPlainFormatter(mpl.ticker.Formatter):
    """The labels of a secondary log axis with ticks at 1, 2 and 5 per decade: plain numbers (0.002, 0.005, 0.01; powers
    of ten outside 1e-4 to 1e5), the 2 and 5 left unlabelled on a range wider than 2.5 decades. Matplotlib's default
    labels only the decades, one or none on the short ranges of a converted axis."""

    def __call__(self, x, pos=None):
        if not x > 0:
            return ""
        e = int(np.floor(np.log10(x) + 1e-9))
        m = round(x / 10.0**e, 6)
        lo, hi = sorted(self.axis.get_view_interval())
        if m != 1 and lo > 0 and np.log10(hi / lo) > 2.5:
            return ""
        if 1e-4 <= x < 1e5:
            return f"{x:g}"
        return rf"$10^{{{e}}}$" if m == 1 else rf"${m:g}\times10^{{{e}}}$"


def _secondary(ax, functions, side: str, label: str):
    """A secondary x (``side`` "top") or y ("right") axis with the conversion ``functions`` (forward, inverse). It alone
    draws the ticks of its side: the primary axis's ticks on that side (the style's in-ticks on all four sides), which
    would duplicate those of the opposite side in the other unit, are switched off. On a log axis (the parent's scale
    when the secondary axis is made: set it first) the ticks are at 1, 2 and 5 per decade, written as plain numbers
    (``_LogPlainFormatter``)."""
    if side == "top":
        sec = ax.secondary_xaxis("top", functions=functions)
        sec.set_xlabel(label)
        ax.tick_params(axis="x", which="both", top=False, labeltop=False)
        axis = sec.xaxis
    elif side == "right":
        sec = ax.secondary_yaxis("right", functions=functions)
        sec.set_ylabel(label)
        ax.tick_params(axis="y", which="both", right=False, labelright=False)
        axis = sec.yaxis
    else:
        raise ValueError(f"side must be 'top' or 'right', got {side!r}.")
    if axis.get_scale() == "functionlog":
        axis.set_major_locator(mpl.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(_LogPlainFormatter())
        axis.set_minor_formatter(mpl.ticker.NullFormatter())
    return sec


_GREEK = {"α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta"}


def line_style(key: str, index: int = 0) -> dict:
    """The style of a line (a ``core.lines`` id), a species ("HI", "SiIII", ...), the total gas ("gas") or the total
    (``LINE_STYLES``, ``ENTITY_COLORS``): dict(color, marker, ls), the same in every figure. A key not in the registry
    takes the colour, marker and line style of position ``index`` of the cycles (``LINE_COLOR_ORDER``,
    ``_MARKER_CYCLE``, ``_LS_CYCLE``)."""
    colour = ENTITY_COLORS.get(key, PALETTE[LINE_COLOR_ORDER[index % len(LINE_COLOR_ORDER)]])
    marker, ls = LINE_STYLES.get(key, (_MARKER_CYCLE[index % len(_MARKER_CYCLE)], _LS_CYCLE[index % len(_LS_CYCLE)]))
    return dict(color=FG if key in ("total", "gas") else colour, marker=marker, ls=ls)


def _line_words(line_id: str):
    """(name, wavelength) of a line of ``core.lines``: ("Ly\alpha" mathtext, None) for H I Lyman lines, else the species
    words ("Si III") and the wavelength ("1206")."""
    from skewerjax.core import get_line

    name = get_line(line_id).name
    if name.startswith("Lyman-"):
        return "Ly" + _GREEK.get(name[len("Lyman-") :], name[len("Lyman-") :]), None
    words = name.split()
    wave = [w for w in words if w.replace(".", "").isdigit()]
    return " ".join(w for w in words if not w.replace(".", "").isdigit()), (wave[0] if wave else None)


def line_names(line_ids, *, math: bool = False) -> list:
    """The short names of the lines of a bundle, from their ``core.lines`` names: "Lyα" for H I Lyman-alpha, the species
    of a metal line ("Si III"), with its wavelength when another line of ``line_ids`` has the same species ("Si II
    1193", "Si II 1190"). ``math``: mathtext inside \rm (no dollars), for labels built around them."""
    words = [_line_words(i) for i in line_ids]
    count = {}
    for w, _ in words:
        count[w] = count.get(w, 0) + 1
    out = []
    for w, wave in words:
        txt = w + (" " + wave if count[w] > 1 and wave else "")
        if math:
            out.append(txt.replace(" ", r"\ "))
        else:
            out.append(txt.replace(r"Ly\alpha", "Lyα").replace(r"Ly\beta", "Lyβ"))
    return out


def field_names(keys, line_ids=None) -> dict:
    """{key: legend label} of the fields of a figure: lines by ``line_names`` (with every line of ``line_ids`` for the
    disambiguation), species by ``species_name``, "total" and "gas" as they are."""
    from skewerjax.core import LINES

    ids = [k for k in (line_ids or keys) if k in LINES]
    names = dict(zip(ids, line_names(ids)))
    return {k: names.get(k, species_name(k)) for k in keys}


def line_pair_label(line_ids=("HI-LyA", "SiIII-1206"), *, comoving: bool = False, math: bool = True, all_ids=None) -> str:
    """The label of the separation of two lines of a ``LineBundle`` (the first the reference of the pair), from their
    names (``line_names`` over ``all_ids``, default the pair: "Si II 1193" when two Si II lines are in the set):
    Delta v_{Lya-Si III} (``comoving``: Delta v_{Lya-Si III} / u, the separation in cMpc); ``math=False`` gives the pair
    alone, "Lya–Si III" (mathtext, for a text label)."""
    ids = list(all_ids) if all_ids is not None else list(line_ids[:2])
    names = dict(zip(ids, line_names(ids, math=True)))
    pair = r"{\rm " + names[line_ids[0]] + "–" + names[line_ids[1]] + "}"
    if not math:
        return "$" + pair + "$"
    return r"$\Delta v_{" + pair + "}" + ("/u" if comoving else "") + "$"


PAIR_MODES = ("all", "reference")


def pair_color(ids, index: int = 0) -> str:
    """The colour of a pair of lines ``ids`` (i, j), the same in every figure (``PAIR_COLORS``, either order); a pair not in the
    registry takes position ``index`` of ``PAIR_COLOR_ORDER``. Never grey (the BAO's)."""
    name = PAIR_COLORS.get(tuple(ids)) or PAIR_COLORS.get(tuple(ids)[::-1]) or PAIR_COLOR_ORDER[index % len(PAIR_COLOR_ORDER)]
    return PALETTE[name]


def line_pairs(line_ids, delta_v, period: float, pairs="all") -> list:
    """The pairs (i, j), i < j, of the lines of a bundle and their separations along the line of sight, folded into
    [0, period / 2] (``fold_periodic``: the separation of two lines on a periodic axis is that of their nearest images).

    line_ids : the N lines; delta_v : their offsets from the reference line (``LineBundle.delta_v``) [the unit of
    ``period``]; pairs : "all" (every pair, N (N - 1) / 2), "reference" (the pairs with the first line) or a list of
    pairs, each (i, j) indices or (id_i, id_j). Returns [dict(i, j, ids, dv (|dv_j - dv_i|), fold (folded), label
    (``line_pair_label``: Delta v_{i–j}), text (the name of the pair alone, what the figures write), color (``pair_color``:
    the same pair keeps it whatever the selection and the bundle))]; the styles of its spot and echoes: ``scale_style``."""
    ids = list(line_ids)
    dv = np.asarray(delta_v, dtype=float).ravel()
    if dv.size != len(ids):
        raise ValueError(f"delta_v holds {dv.size} offsets for {len(ids)} lines.")
    if isinstance(pairs, str):
        _check_option("pairs", pairs, PAIR_MODES)
        sel = [(i, j) for i in range(len(ids)) for j in range(i + 1, len(ids)) if pairs == "all" or i == 0]
    else:
        sel = [tuple(ids.index(x) if isinstance(x, str) else int(x) for x in pr) for pr in pairs]
        sel = [(min(i, j), max(i, j)) for i, j in sel]
    every = [(a, b) for a in range(len(ids)) for b in range(a + 1, len(ids))]
    out = []
    for i, j in sel:
        d = abs(float(dv[j] - dv[i]))
        out.append(
            dict(
                i=i,
                j=j,
                ids=(ids[i], ids[j]),
                dv=d,
                fold=float(fold_periodic(d, period)),
                label=line_pair_label((ids[i], ids[j]), all_ids=ids),
                text=line_pair_label((ids[i], ids[j]), all_ids=ids, math=False),
                color=pair_color((ids[i], ids[j]), every.index((i, j))),
            )
        )
    return out


# --------------------------------------------------------------------------- pairs at their true separation (notebook 05)
def _lag_note(ax, check, *, loc=(0.985, 0.03), wrap: bool = False):
    """The warnings of ``check_line_separations`` on a figure: a box, bottom right, one line or three (``wrap``); none without
    a warning."""
    if check and check.get("note"):
        note = "! " + check["note"]
        ax.text(
            *loc,
            note.replace(": ", "\n").replace("; ", "\n") if wrap else note,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=FONT_MIN["annotation"],
            color=FG,
            bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=PALETTE["red"], lw=2.0, alpha=0.9),
            zorder=20,
        )


def _true_pairs(res) -> list:
    """The pairs of a ``line_xi1d`` / ``line_xi3d`` result in the order of its ``check``: [dict(ids, separation, folded, color, text)]."""
    ids = res["line_ids"]
    return [
        dict(p, color=pair_color(p["ids"], k), text=line_pair_label(p["ids"], all_ids=ids, math=False))
        for k, p in enumerate(res["check"]["pairs"])
    ]


def _symlog_xi(ax, linthresh: float, values, room: float = 2.0):
    """A symmetric logarithmic y axis, linear below ``linthresh``, from just below the least to ``room`` times the largest of
    ``values``."""
    v = np.concatenate([np.ravel(x) for x in values])
    v = v[np.isfinite(v)]
    ax.set_yscale("symlog", linthresh=linthresh, linscale=0.6)
    ax.set_ylim(min(-1.5 * linthresh, 1.5 * float(v.min())), room * max(float(v.max()), linthresh))
    ax.axhline(0.0, color=DIM, lw=1.0, zorder=1)


def plot_xi1d_line_lags(res, *, linthresh_frac: float = 0.02, max_lag: float | None = None, figsize=(20, 13)):
    """xi1D of the total on the lags of the box and of every pair of lines on its own lags (``line_xi1d``; notebook 05).

    (a) The total from 0 to the period (line), its order 2 (autos and crosses, folded; dashed) and what they leave out (dotted), the
    range up to half the period shaded: what an ordinary figure shows; solid vertical lines at the folded separation of
    every pair. (b) The cross of every pair, one order, on the period of lags centred on its true separation (vertical
    lines); its error band if the result has one. Symmetric logarithmic axes, linear below ``linthresh_frac`` of the
    largest cross. max_lag : the right end of (b) (default 1.15 times the largest separation, at least half the period).
    The warnings of the box are written on (a). Returns (fig, axs)."""
    prs, P = _true_pairs(res), res["period"]
    n, dv = res["lags"].size, res["lags"][1] - res["lags"][0]
    roll = lambda x: np.roll(x, -(n // 2))  # centred -> lags 0 .. P
    top = float(np.max(res["crosses"])) if len(prs) else float(np.max(res["total"]))
    fig, axs = plt.subplots(2, 1, figsize=figsize, constrained_layout=True)
    x = dv * np.arange(n)
    axs[0].axvspan(0.0, 0.5 * P, color=DIM, alpha=0.16, lw=0, zorder=0)
    axs[0].plot(x, roll(res["total"]), color=FG, lw=2.2, label="total")
    axs[0].plot(x, roll(res["total"] - res["rest"]), color=PALETTE["cyan"], lw=1.8, ls="--", label="order 2: autos + crosses")
    axs[0].plot(x, roll(res["rest"]), color=PALETTE["yellow"], lw=1.6, ls=":", label="total − order 2")
    for p in prs:
        axs[0].axvline(p["folded"], zorder=2, **scale_style("spot", p["color"]))
    axs[0].set(xlim=(0.0, P), xlabel=LABELS["lag"] + " in the box", ylabel=LABELS["xi"])
    _symlog_xi(axs[0], linthresh_frac * top, [res["total"], res["rest"]], room=6.0)
    _legend(axs[0], loc="upper right", fontsize=FONT_MIN["legend"])
    _lag_note(axs[0], res["check"])

    for k, p in enumerate(prs):
        axs[1].plot(res["pair_lags"][k], res["crosses"][k], color=p["color"], lw=2.0, label=p["text"])
        if "crosses_err" in res:
            y, e = res["crosses"][k], res["crosses_err"][k]
            axs[1].fill_between(res["pair_lags"][k], y - e, y + e, color=p["color"], alpha=0.25, lw=0)
        axs[1].axvline(p["separation"], zorder=2, **scale_style("plus", p["color"]))
    far = max([p["separation"] for p in prs], default=0.0)
    axs[1].set(
        xlim=(0.0, max_lag or max(1.15 * far, 0.5 * P)), xlabel=LABELS["lag"] + " (true)", ylabel=r"$\xi_{\rm 1D}$, each pair"
    )
    if prs:
        _symlog_xi(axs[1], linthresh_frac * top, [res["crosses"]], room=12.0)
        _legend(axs[1], loc="upper right", fontsize=FONT_MIN["legend"], ncol=3)
    return fig, axs


def plot_xi_map_line_lags(res, periodic, grid, *, linthresh_frac: float = 0.02, max_rpar: float | None = None, figsize=(17, 14)):
    """The (r_perp, r_par) plane: xi of the total on the separations of the box, and its order 2 on the true ones (notebook 05).

    res : ``line_xi3d``; periodic : (n_par, n_perp) the ordinary map of the total (``measure_lattice(...)["xi_map"]``) on ``grid``.
    One symmetric logarithmic colour scale, linear below ``linthresh_frac`` of the largest cross at r_perp = 0. The
    marks on the left edge: the folded (left) and the true (right) separation of each pair, in its colour. Both panels have
    one scale of r_par; the box ends at the dash-dotted line, and what it does not cover is left blank. The warnings of the box are written on the left panel. Returns (fig, axs)."""
    prs, u = _true_pairs(res), res["kms_per_cMpc"]
    L_half = 0.5 * res["period"] / u
    n_auto = len(res["line_ids"])
    top = float(np.nanmax(res["xi_map"][n_auto:, :, 0])) if prs else float(np.nanmax(res["xi_map"][:, 1:, 0]))
    far = max([p["separation"] / u for p in prs], default=0.0)
    y1 = float(max_rpar or max(1.12 * far, L_half))
    norm = mpl.colors.SymLogNorm(linthresh_frac * top, linscale=0.6, vmin=-top, vmax=top)
    cmap = plt.get_cmap(CMAPS["diverging"])
    fig, axs = plt.subplots(1, 2, figsize=figsize, sharey=True, constrained_layout=True)
    dy = res["rpar"][1] - res["rpar"][0]
    edges = np.r_[0.0, res["rpar"][:-1] + 0.5 * dy, res["rpar"][-1]]
    axs[0].pcolormesh(grid.rperp_edges, grid.rpar_edges, np.ma.masked_invalid(periodic), norm=norm, cmap=cmap, rasterized=True)
    im = axs[1].pcolormesh(
        res["rperp_edges"], edges, np.ma.masked_invalid(res["xi_map_order2"]), norm=norm, cmap=cmap, rasterized=True
    )
    for a, key in zip(axs, ("folded", "separation")):
        x1 = float(res["rperp_edges"][-1])
        a.set(xlim=(0.0, x1), ylim=(0.0, y1), xlabel=r"$r_\perp$ [cMpc]")
        for p in prs:
            a.plot([0.0, 0.1 * x1], [p[key] / u] * 2, color=p["color"], lw=3.5, zorder=5, path_effects=_halo())
    axs[0].axhline(L_half, color=DIM, lw=1.4, ls="-.")
    axs[0].set_ylabel(r"$r_\parallel$ [cMpc]")
    axs[0].set_title("the total, separations of the box")
    axs[1].set_title("order 2, true separations")
    if prs:
        h = [mpl.lines.Line2D([], [], color=p["color"], lw=3.5) for p in prs]
        _legend(axs[0], h, [p["text"] for p in prs], loc="upper right", fontsize=FONT_MIN["legend"])
    above = y1 > 1.3 * L_half  # room for the note over the last separation of the box
    _lag_note(axs[0], res["check"], loc=(0.97, 1.05 * L_half / y1) if above else (0.97, 0.03), wrap=True)
    fig.colorbar(im, ax=axs, label=r"$\xi(r_\perp, r_\parallel)$", extend="max")
    return fig, axs


def plot_xi_wedges_line_lags(
    res, periodic=None, grid=None, *, linthresh_frac: float = 0.02, r_bao: float | None = None, figsize=None
):
    """xi in the wedges of mu of every pair of lines, r and mu of the true separation (``line_xi3d``; notebook 05): one panel per
    wedge, the pairs in their colours (what each adds to the total, both orders), their order 2 with the autos in the
    foreground colour, and dashed vertical lines at the true separations (r_perp = 0) in the last wedge. A curve stops where the
    box no longer covers its bins. periodic, grid : optionally the ordinary ``xi_mu`` of the total (``measure_lattice``) and its
    grid, grey dots. r_bao [cMpc] : dotted lines at |D - r_bao| and D + r_bao too, for r_bao up to half the box. Returns (fig, axs)."""
    prs, u, e = _true_pairs(res), res["kms_per_cMpc"], res["mu_edges"]
    n_auto, n_mu = len(res["line_ids"]), e.size - 1
    fig, axs = plt.subplots(n_mu, 1, figsize=figsize or (20, 5.2 * n_mu), sharex=True, constrained_layout=True, squeeze=False)
    axs = axs[:, 0]
    crosses = res["xi_mu"][n_auto:]
    far = max([p["separation"] / u for p in prs], default=0.0)
    top = float(np.nanmax(crosses[:, -1])) if prs else float(np.nanmax(res["xi_mu"][:, -1, 1:]))  # one linear range for all
    for w, ax in enumerate(axs):
        r = res["r_mu"][w]
        if periodic is not None:
            ax.plot(
                grid.r_mu[w],
                periodic[w],
                ls="none",
                marker="o",
                ms=5,
                color=PALETTE["grey"],
                label="total, separations of the box",
            )
        ax.plot(r, res["xi_mu_order2"][w], color=FG, lw=2.6, alpha=0.8, label="order 2, true separations")
        for k, p in enumerate(prs):
            ax.plot(r, crosses[k, w], color=p["color"], lw=2.0, label=p["text"])
            if w == n_mu - 1:
                ax.axvline(p["separation"] / u, zorder=2, **scale_style("plus", p["color"]))
                if r_bao is not None and r_bao <= 0.5 * res["period"] / u:
                    for x in (abs(p["separation"] / u - r_bao), p["separation"] / u + r_bao):
                        ax.axvline(x, zorder=2, **scale_style("minus", p["color"]))
        ax.set_title(
            rf"${e[w]:.2g} \leq \mu < {e[w + 1]:.2g}$" if w < n_mu - 1 else rf"${e[w]:.2g} \leq \mu \leq {e[w + 1]:.2g}$"
        )
        ax.set(ylabel=r"$\xi(r, \mu)$", xlim=(0.0, max(1.12 * far, 0.5 * res["period"] / u)))
        _symlog_xi(ax, linthresh_frac * top, [res["xi_mu_order2"][w], crosses[:, w]])
    axs[-1].set_xlabel(r"$r$ [cMpc]")
    _legend(axs[0], loc="upper right", fontsize=FONT_MIN["legend"], ncol=2)
    _lag_note(axs[-1], res["check"])
    return fig, axs


def comoving_axis(ax, kms_per_cMpc: float, kind: str = "r", *, side: str = "top", label: str | None = None):
    """A secondary axis in comoving units on an axis in velocity units (notebook 02, Part D), with one conversion
    factor, v = u x and k_v = k_x / u: u = ``kms_per_cMpc`` [km/s per cMpc] (u = period / L = (1/L) int_0^L aH dy, the
    mean aH along a skewer, from ``core.velocity_span``).

    kind : "r" (km/s below, cMpc on the new axis) or "k" (s/km below, cMpc^-1); side : "top" (on the x axis) or "right"
    (on the y axis); label : default the comoving label of ``_UNITS``. Returns the secondary axis."""
    u = float(kms_per_cMpc)
    if kind not in ("r", "k"):
        raise ValueError(f"kind must be 'r' or 'k', got {kind!r}.")
    functions = (lambda v: v / u, lambda x: x * u) if kind == "r" else (lambda k: k * u, lambda k: k / u)
    return _secondary(ax, functions, side, label or _units("cMpc")[kind])


def velocity_axis(ax, kms_per_cMpc: float, kind: str = "r", *, side: str = "top", label: str | None = None):
    """The reverse of ``comoving_axis``: a secondary axis in velocity units on an axis in comoving units, v = u x and
    k_v = k_x / u (kind "r": cMpc below, km/s on the new axis; "k": cMpc^-1 below, s/km). Returns the secondary axis."""
    u = float(kms_per_cMpc)
    if kind not in ("r", "k"):
        raise ValueError(f"kind must be 'r' or 'k', got {kind!r}.")
    functions = (lambda x: x * u, lambda v: v / u) if kind == "r" else (lambda k: k / u, lambda k: k * u)
    return _secondary(ax, functions, side, label or _units("km/s")[kind])


def los_scales(r_bao, line_ids, delta, box: float, pairs="all") -> dict:
    """The characteristic separations on the line of sight (r_perp = 0, mu = 1) of the overflux of several lines in a
    periodic box of period ``box``: xi_box(r) = sum_n xi(|r + n L|), so every position is folded into [0, L / 2]
    (``fold_periodic``; notebooks 02 and 04, D3).

    r_bao : the BAO scale (None: no echoes), any value (r_BAO > L / 2 enters through its images |r_BAO - n L|); line_ids, delta :
    the lines and their offsets from the reference, in the units of ``box`` (``LineBundle.delta_v`` / u); pairs : as
    ``line_pairs``. Returns dict(ring (r_BAO folded, or None), pairs [dict of ``line_pairs`` with spot (Delta_ij folded), plus
    (|r_BAO + Delta_ij| folded), minus (|r_BAO - Delta_ij| folded); None without r_bao]), the Delta_ij unfolded inside the
    folds, so that a separation beyond L / 2 keeps its sign."""
    L = float(box)
    ring = None if r_bao is None else float(fold_periodic(float(r_bao), L))
    out = []
    for pr in line_pairs(line_ids, delta, L, pairs):
        plus = None if r_bao is None else float(fold_periodic(abs(float(r_bao) + pr["dv"]), L))
        minus = None if r_bao is None else float(fold_periodic(abs(float(r_bao) - pr["dv"]), L))
        out.append(dict(pr, spot=pr["fold"], plus=plus, minus=minus))
    return dict(ring=ring, pairs=out)


def _pair_inputs(delta_v, line_ids):
    """(line ids, offsets) of the line pairs of a figure: ``delta_v`` the offsets of the lines (``LineBundle.delta_v``,
    one per line of ``line_ids``; default ids: the first lines of ``simulations.LINE_IDS``) or one number, the separation
    of the two lines of ``line_ids`` (default Lya and Si III 1206)."""
    from skewerjax.simulations.toy_boxes import LINE_IDS

    dv = np.atleast_1d(np.asarray(delta_v, dtype=float))
    if dv.size == 1:
        ids = list(line_ids or LINE_IDS[:2])[:2]
        return ids, np.array([0.0, abs(float(dv[0]))])
    ids = list(line_ids or LINE_IDS[: dv.size])
    if len(ids) != dv.size:
        raise ValueError(f"delta_v holds {dv.size} offsets for {len(ids)} lines.")
    return ids, dv


def plot_xi_mu_wedges(
    res,
    *,
    r_edges=None,
    r_bao: float | None = None,
    r_marks=None,
    delta_v=None,
    box: float | None = None,
    line_ids=None,
    pairs="all",
    limits=None,
    unit: str = "cMpc",
    kms_per_cMpc: float | None = None,
    quantity: str = "r2xi",
    x_bin: str = "weighted",
    y_scale: str = "linear",
    linthresh: float | None = None,
    linthresh_frac: float = 1e-2,
    linscale: float = 1.0,
    each_label: str = "per realisation",
    figsize=None,
):
    """xi(r) in wedges of mu = r_par / r (``MU_WEDGES``) of many realisations, as DESI DR2 shows the Lya auto-correlation
    (arXiv:2503.14739, Fig. 3, top): r^2 xi(r) (``quantity="r2xi"``) or xi (``"xi"``) against r, one colour per wedge
    (``mu_colors``), every realisation as a faint line, the mean with the error of the mean as points joined by thin
    lines (notebook 01, A3; notebook 02, D3). With an expectation (``res["theory"]``: ``skewerjax_stats.field_statistics``, or the
    density of ``skewer_density_statistics`` with its ``lattice_density_theory``): the expectation of each wedge as a dashed line in the
    wedge's colour and, below, (measured - expected) / error. Without (the overflux on the lattice, ``res`` = one
    entry of its ``flux3d`` with ``res["axes"]`` = its ``axes3d``): one panel, the measurement only. The wedges are
    offset by a few per cent of a bin in r so that every point shows. Legends inside the main panel: the wedges
    (colour: mu interval; upper right) and the styles (measured, expected, per realisation; lower left); below the
    figure, the line-of-sight positions of the spots and echoes (the legend of the last panel). No titles.

    r_edges : the |r| bins of the wedges: a wedge is the average over the separations with |r| in a bin and mu in the
    wedge (default those of the measurement, ``res["axes"]["r_mu_edges"]``; checked against them, ``_check_edges``).
    limits : dict(r_min, r_max) [cMpc], default ``res.get("limits")`` (``field_statistics``): the axis shaded outside, with
    the limits written inside the grey bands, exactly as panel (b) of ``plot_isotropic_recovery`` and the xi panel of
    ``plot_overflux_3d`` (the same values: ``skewerjax_stats.coverage_limits`` of the grid or lattice that bins the
    statistics, ``GridStatistics3D.limits()``, ``lattice_limits``, ``grid_limits``); none: no shading.

    Only line-of-sight (r_perp = 0, mu = 1) scales are drawn, as vertical lines through every panel, each folded into
    [0, box / 2] (``los_scales``), in the styles of ``scale_style``: r_bao, the BAO scale, one labelled line (grey, dotted; for
    r_BAO > box / 2 its folded image |r_BAO - n L|); r_marks : {label: r} further labelled lines, each drawn only inside the
    plotted range. delta_v
    [km/s] (with ``kms_per_cMpc`` = u): the offsets of the lines ``line_ids`` from the reference (``LineBundle.delta_v``, any
    number of lines, the first the reference; or one number, the separation of the two lines of ``line_ids``): for every pair
    of ``pairs`` ("all" (default), "reference" or a list of pairs; ``line_pairs``), in the pair's colour: the spot of its
    cross term at Delta_ij = |delta_v_j - delta_v_i| / u (solid) and with r_bao the crossings of its echoes,
    |r_BAO + Delta_ij| (dashed) and |r_BAO - Delta_ij| (dotted); a compact legend below the figure names them. ``box``: the
    period of the line of sight [cMpc], default twice the last |r| edge. unit : "cMpc" or "km/s" (the
    axis labels); kms_per_cMpc : a secondary top axis in the other unit (``comoving_axis`` / ``velocity_axis``).
    x_bin : where each bin is drawn, one position per |r| bin shared by every wedge (the points of all the wedges sit
    at the bins of ``r_edges``; ``_wedge_x``): "weighted" (default: the separation-weighted mean |r| of all the separations
    of the bin, r > 0), "linear", "log" (``skewerjax_stats.bin_centres``); r^2 xi is weighted at the separation-weighted
    |r| of each cell (``axes["r_mu"]``). A cell that holds no separation (``axes["n_lags_xi_mu"]`` = 0, e.g. a wedge
    narrower than the angles between the few separations of a bin at small r) is NaN: between two computed bins of its
    wedge it is drawn as an open marker on the line joining them (interpolated, ``_open_gaps``), at either end it is not
    drawn (no extrapolation). y_scale : "linear" or "symlog" (``linthresh``, ``linthresh_frac``, ``linscale``: ``_y_scale``).
    each_label : the legend of the faint realisations ("{n}": their number). Returns (fig, axs
    (2,) with an expectation, (1,) without, chi2/dof per wedge against the expectation (diagonal), or None)."""
    _check_option("quantity", quantity, tuple(_MAP_QUANTITY))
    _check_option("y_scale", y_scale, ("linear", "symlog"))
    lab = _units(unit)
    a = res["axes"]
    _check_edges(a, "r_mu_edges", r_edges, "plot_xi_mu_wedges")
    mu, r = a["mu_edges"], a["r_mu"]
    rx = np.broadcast_to(_wedge_x(a["r_mu_edges"], x_bin, a.get("n_lags_xi_mu", np.isfinite(r)), r), r.shape)  # shared
    empty = _empty_cells(a, "n_lags_xi_mu", res["xi_mu"])  # the cells without a separation: NaN
    X, Xe = res["xi_mu"], res["xi_mu_err"]
    each = res.get("xi_mu_each")
    theory = "theory" in res
    Xth = res["theory"]["xi_mu"] if theory else None
    nm = len(mu) - 1
    cols = mu_colors(nm)
    dr = float(np.diff(a["r_mu_edges"]).mean())
    off = 0.08 * dr * (np.arange(nm) - (nm - 1) / 2)
    weight = _MAP_QUANTITY[quantity][0]
    if theory:
        fig, axs = plt.subplots(
            2, 1, figsize=figsize or (12, 12), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]}, layout="constrained"
        )
    else:
        fig, ax = plt.subplots(figsize=figsize or (12, 9), layout="constrained")
        axs = np.array([ax])
    out = [] if theory else None
    gaps = []  # the interior empty bins of every wedge, drawn once the scales are set
    for w in range(nm):
        top = _shown(X[w], Xe[w])
        if theory:
            top &= np.isfinite(Xth[w])
            x, wt = rx[w][top], weight(r[w][top] ** 2)
            pull = (X[w][top] - Xth[w][top]) / Xe[w][top]  # NaN without errors (one realisation): no pull drawn
            out.append(float(np.nanmean(pull**2)) if np.isfinite(pull).any() else np.nan)
            axs[0].plot(x, wt * Xth[w][top], color=cols[w], ls="--", lw=2.0, zorder=7)
            axs[1].errorbar(x + off[w], pull, np.ones_like(pull), color=cols[w], **dict(_MEAN, ms=6))
        xt, wt = rx[w][top], weight(r[w][top] ** 2)  # drawn at x_bin, weighted at the separation-weighted |r|
        if each is not None:
            for y in each[:, w]:
                axs[0].plot(xt + off[w], wt * y[top], color=cols[w], **_EACH)
        axs[0].errorbar(xt + off[w], wt * X[w][top], _yerr(wt * Xe[w][top]), color=cols[w], **dict(_MEAN, ms=6))
        gaps.append((axs[0], rx[w] + off[w], weight(r[w] ** 2) * X[w], top, empty[w], cols[w]))
    grey = PALETTE["grey"]
    styles = [mpl.lines.Line2D([], [], color=grey, marker="o", ms=6, lw=1.0, label="measured")]
    if theory:
        styles.append(mpl.lines.Line2D([], [], color=grey, ls="--", lw=2.0, label="expected"))
        axs[1].set(ylabel=r"$(\hat\xi - \xi_{\rm th})/\sigma$", ylim=(-5, 5))
        axs[1].axhline(0.0, color=FG, lw=1.0)
        axs[1].axhspan(-2, 2, color=DIM, alpha=0.15, lw=0)
    if each is not None:
        styles.append(mpl.lines.Line2D([], [], color=grey, lw=1.2, alpha=0.5, label=each_label.format(n=len(each))))
    wr, Xe0 = weight(r**2), np.where(np.isfinite(Xe), Xe, 0.0)  # the limits: the means alone where there is no error
    y = [(wr * (X - Xe0)).ravel(), (wr * (X + Xe0)).ravel()] + ([(wr * Xth).ravel()] if theory else [])
    yy = np.concatenate(y)
    if each is not None and y_scale == "linear":  # the limits of the means and their errors
        lo, hi = float(np.nanmin(yy)), float(np.nanmax(yy))
        axs[0].set_ylim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
    _y_scale(axs[0], y_scale, yy, linthresh=linthresh, linthresh_frac=linthresh_frac, linscale=linscale)
    axs[0].axhline(0.0, color=DIM, lw=0.8)
    axs[0].set(ylabel=lab["r2"] if quantity == "r2xi" else r"$\xi(r)$")
    axs[-1].set(xlabel=lab["r"])
    L = 2.0 * float(a["r_mu_edges"][-1]) if box is None else float(box)
    lim = res.get("limits") if limits is None else limits
    if lim:  # outside the full-coverage range: as panel (b) of plot_isotropic_recovery
        for i, ax in enumerate(axs):
            _shade_outside(ax, lim["r_min"], lim["r_max"], labels=None if i else _limit_labels("r", lim["r_min"], lim["r_max"]))
    if sum(_open_gaps(*g).size for g in gaps):  # the empty bins inside each wedge's range: open markers on its line
        styles.append(
            mpl.lines.Line2D(
                [], [], color=grey, marker="o", ms=6, mfc="none", mew=1.5, ls="none", label="no separation (interpolated)"
            )
        )
    for i, ax in enumerate(axs):
        _bao_mark(ax, r_bao, L, labels=i == 0)
        _mark_lines(ax, r_marks, labels=i == 0)
    lo, hi = sorted(axs[0].get_xlim())
    pairs_leg = None
    if delta_v is not None:
        if kms_per_cMpc is None:
            raise ValueError("delta_v needs kms_per_cMpc (u) to convert the separations to cMpc.")
        u = float(kms_per_cMpc)
        ids, offs = _pair_inputs(delta_v, line_ids)
        scales = los_scales(r_bao, ids, offs / u, L, pairs)
        pair_h = []
        for pr in scales["pairs"]:
            for key in ("spot", "plus", "minus"):
                x = pr[key]
                if x is not None and lo <= x <= hi:
                    for ax in axs:
                        ax.axvline(x, zorder=4, **scale_style(key, pr["color"]))
            pair_h.append(mpl.lines.Line2D([], [], color=pr["color"], ls="-", lw=3.0, label=pr["text"]))
        n_named = len(pair_h)
        pair_h.append(mpl.lines.Line2D([], [], label=r"spot $\Delta_{ij}$", **scale_style("spot")))
        if r_bao is not None:
            pair_h.append(mpl.lines.Line2D([], [], label=r"echo $|r_{\rm BAO} + \Delta_{ij}|$", **scale_style("plus")))
            pair_h.append(mpl.lines.Line2D([], [], label=r"echo $|r_{\rm BAO} - \Delta_{ij}|$", **scale_style("minus")))
        # below the panels, the legend of the last axes (kept in the layout)
        pairs_leg = dict(
            handles=pair_h,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.13),
            ncol=3,
            fontsize=FONT_MIN["annotation"],
            title=r"line-of-sight ($\mu = 1$) positions, folded into $[0, L/2]$; $\Delta_{ij} = \Delta v_{ij}/u$",
            title_fontsize=FONT_MIN["annotation"],
        )
    if kms_per_cMpc is not None:
        (velocity_axis if unit == "cMpc" else comoving_axis)(axs[0], kms_per_cMpc, "r")
    wedges_h = [mpl.lines.Line2D([], [], color=c, marker="o", ms=7, lw=2.0, label=lbl) for c, lbl in zip(cols, _wedge_labels(mu))]
    leg = _legend(axs[0], handles=wedges_h, loc="upper right", ncol=1, fontsize=_LEGEND_SIZE, framealpha=0.9)
    axs[0].add_artist(leg)
    leg = _legend(axs[0], handles=styles, loc="lower left", ncol=1, fontsize=_LEGEND_SIZE - 1, framealpha=0.9)
    if pairs_leg is not None:
        axs[0].add_artist(leg)
        below = _legend(axs[-1], **pairs_leg)
        for t, h in zip(below.get_texts()[:n_named], pair_h):  # the names of the pairs in their colours
            t.set_color(h.get_color())
    return fig, axs, out


_PK_QUANTITY = {  # the weight of P in the wedges of P, and its label
    "P": (lambda k: np.ones_like(k), r"$P(k, \mu)$ [cMpc$^3$]"),
    "kP": (lambda k: k, r"$k\,P(k, \mu)$ [cMpc$^2$]"),
}


def plot_pk_mu_wedges(
    res,
    *,
    k_edges=None,
    bao_k=None,
    k_marks=None,
    delta_v=None,
    line_ids=None,
    pairs="all",
    box: float | None = None,
    n_harmonics: int | None = None,
    limits=None,
    kms_per_cMpc: float | None = None,
    quantity: str = "P",
    x_bin: str = "weighted",
    k_scale: str = "linear",
    y_scale: str | None = None,
    linthresh: float | None = None,
    linthresh_frac: float = 1e-2,
    linscale: float = 1.0,
    each_label: str = "per realisation",
    panels: bool = False,
    linear_pk=None,
    ratio_to=None,
    ratio_reference=None,
    xlim=None,
    ylim=None,
    show_bao: bool = True,
    show_imprints: bool = True,
    figsize=None,
):
    """P(k) in wedges of mu = k_par / |k| of many realisations, the Fourier counterpart of ``plot_xi_mu_wedges`` with its
    options and style (notebooks 01 to 04): P(k, mu) (``quantity="P"``) or k P (``"kP"``) against |k|, one colour per
    wedge (``mu_colors``, the colour of the same wedge index in the xi wedges and in the sectors of the maps), every
    realisation as a faint line, the mean with the error of the mean as points joined by thin lines. A wedge is the
    average of P over the modes with |k| in a bin of the |k| edges of the wedges and mu in the wedge
    (``axes["pk_mu_edges"]``, half-open, the last closed; ``GridStatistics3D``). The points of every wedge sit at the
    bins of the |k| edges, one position per bin shared by all the wedges, by the ``x_bin`` rule of the other P figures
    (``_wedge_x``: "weighted", the mode-weighted mean |k| of all the modes of the bin, ``plot_overflux_3d``'s k_iso;
    "linear", "log": ``skewerjax_stats.bin_centres``); k P is weighted at the mode-averaged |k| of each cell
    (``axes["k_mu"]``). A cell that holds no mode (``axes["n_modes_P_mu"]`` = 0) is NaN: between two computed bins of its
    wedge it is drawn as an open marker on the line joining them (interpolated, ``_open_gaps``), at either end of the
    wedge it is not drawn (no extrapolation). With an expectation
    (``res["theory"]``: ``field_statistics``, or the density of ``skewer_density_statistics`` with its
    ``lattice_density_theory``): the expectation of each wedge, P averaged over exactly the modes of each cell, as a
    dashed line in the wedge's colour and, below, (measured - expected) / error; without (the overflux on the lattice, a
    simulation): one panel. The wedges are offset by about 1 % in k so that every point shows. Legends inside the main
    panel, on top of the data: the wedges (upper right) and the styles and marks (lower left). No titles.

    res : the ``ensemble_mean`` of the ``GRID_KEYS`` statistics with ``res["axes"]`` (``field_statistics``; one entry of
    ``measure_lattice``'s ensemble or of ``density3d`` with its axes); k [1/cMpc], P [cMpc^3]. k_edges : the |k| bins of the
    wedges, checked against those of the measurement (``axes["k_mu_edges"]``, ``_check_edges``). limits : dict(k_min,
    k_max) [1/cMpc], default ``res.get("limits")``: the axis shaded outside, the limits written inside the grey bands, as
    the other P figures (``plot_isotropic_recovery``, ``plot_overflux_3d``; ``skewerjax_stats.coverage_limits`` of the grid
    or lattice); none: no shading. k_scale : "linear" (default) or "log"; y_scale : "log"
    (default for P), "linear" (default for kP) or "symlog" (``linthresh``, ``linthresh_frac``, ``linscale``: ``_y_scale``).

    Marks, vertical lines through every panel, only those within the drawn k range (``scale_style``): bao_k, the BAO
    maxima in k (``skewerjax_stats.bao_maxima``: the model's W(k) for a toy, j_0(k r_d) for a simulation) [cMpc^-1], grey,
    dotted and wider; k_marks {label: k}: labelled lines (``_mark_lines``); delta_v [km/s, with ``kms_per_cMpc`` = u]:
    the offsets of the lines ``line_ids`` (``LineBundle.delta_v``, or one number, ``_pair_inputs``): for every pair of
    ``pairs`` (``line_pairs``), solid in the pair's colour, the line-of-sight (mu = 1) Fourier imprint of its cross term,
    the maxima of cos(k Delta_ij) at k = 2 pi n / Delta_ij, Delta_ij = Delta v_ij,fold / u folded with the period ``box``
    [cMpc] (default 2 pi over the first k_par row, L; ``skewerjax_stats.pair_imprint`` kind "p1d", ``n_harmonics``; the
    helper of the other figures, ``_imprint_lines``); in a wedge of mean mu the same imprint sits at k = 2 pi n /
    (mu Delta_ij), so the drawn lines belong to the mu = 1 limit. kms_per_cMpc : a secondary top axis in s/km (its own
    ticks only, ``velocity_axis``). show_bao, show_imprints : False: the BAO maxima (``bao_k``), the imprints of the pairs
    (``delta_v``) not drawn, and not in the legend (default True: drawn when given). each_label : the legend of the faint
    realisations ("{n}": their number); None: no entry. With one realisation the faint line is the mean itself: neither it
    nor its entry is drawn.

    panels : False (default), every wedge on one panel; True, one panel per wedge, stacked in one column (wedge 0 on
    top), without the pulls (the chi2 is still returned): the same k axis and the same y range on every panel (the
    limits of every wedge's values), the wedge named inside each, no offset in k; the styles and marks in one legend
    below the panels, the velocity axis above the first.

    linear_pk : the linear matter power spectrum of the cosmology of a simulation (dict(k [cMpc^-1], P [cMpc^3]),
    ``skewerjax_stats.linear_theory.linear_power``, or a pair (k, P); optional "label"), drawn as given, the same curve in
    every wedge (no bias, no redshift-space distortion: real space, isotropic), dash-dot in the foreground colour
    (``LINEAR_PK_LABEL``), inside the |k| range of the bins only; it enters the y range of the panels. None (default): none.

    ratio_to : the linear P binned in the cells of the wedges (``skewerjax_stats.linear_theory.linear_power_on_grid``,
    or its "P_mu" (n_mu, n_kmu)): every wedge is drawn divided by it cell by cell, P(k, mu) / P_lin(k) (``RATIO_PK_LABEL``;
    the realisations, the mean and its error, the expectation alike, the pulls unchanged; ``quantity`` is moot, k
    cancels), and the linear P as the line 1 (``linear_pk`` is then not drawn). None (default): P itself. The ratio takes
    ``y_scale`` too: "log" (default) or "linear", whose range is that of the values drawn (the line 1 and its legend entry
    only when inside it).

    ratio_reference : with ``ratio_to``, a reference P_3D(k, mu) / P_lin(k) in its own mu wedges, drawn for comparison
    (``skewerjax_stats.reference_data.P3D_PLIN_FORESTFLOW``: dict(mu_edges, k and ratio per wedge [k in cMpc^-1], label)):
    open diamonds on a dotted line, every point (the default x range widens to hold them); on one panel every reference
    wedge in the colour of the wedge of ``res`` that holds its mid mu, each named in the legend; with ``panels``, in the
    panel of every wedge the reference wedge that holds its mid mu. It enters the y range; on one panel the legend of the
    styles stays inside it, in two columns. None (default): none.

    xlim, ylim : the x range [cMpc^-1] (with ``limits``: the shading within it) and the y range of the main panels, in
    place of those set from the data (None, default); e.g. those of the reference's figure,
    ``P3D_PLIN_FORESTFLOW["xlim_figure"]`` and ``["ylim_figure"]``. With ``ratio_to``, the line 1 and its legend entry
    only when inside ``ylim``.

    Returns (fig, axs (2,) with an expectation, (1,) without; with ``panels``: (n_wedges,), one per wedge; chi2/dof per wedge against the expectation over every bin
    drawn (diagonal: the mean of the squared pulls), or None)."""
    _check_option("quantity", quantity, tuple(_PK_QUANTITY))
    _check_option("k_scale", k_scale, ("log", "linear"))
    y_scale = y_scale or ("log" if quantity == "P" else "linear")
    _check_option("y_scale", y_scale, ("log", "linear", "symlog"))
    if ratio_reference is not None and ratio_to is None:
        raise ValueError("plot_pk_mu_wedges: ratio_reference is a ratio to the linear P: it needs ratio_to.")
    a = res["axes"]
    _check_edges(a, "k_mu_edges", k_edges, "plot_pk_mu_wedges")
    mu, k = a["pk_mu_edges"], a["k_mu"]
    kx = np.broadcast_to(_wedge_x(a["k_mu_edges"], x_bin, a.get("n_modes_P_mu", np.isfinite(k)), k), k.shape)  # shared
    empty = _empty_cells(a, "n_modes_P_mu", res["P_mu"])  # the cells without a mode: NaN
    X, Xe = res["P_mu"], res["P_mu_err"]
    each = res.get("P_mu_each")
    if each is not None and np.shape(each)[0] < 2:  # one realisation: its line is the mean itself
        each = None
    theory = "theory" in res
    Xth = res["theory"]["P_mu"] if theory else None
    weight, ylabel = _PK_QUANTITY[quantity]
    bao_k = bao_k if show_bao else None
    delta_v = delta_v if show_imprints else None
    if ratio_to is not None:  # P(k, mu) / P_lin, cell by cell
        R = _ratio_wedges(ratio_to, np.shape(X), "plot_pk_mu_wedges")
        X, Xe = np.asarray(X) / R, np.asarray(Xe) / R
        each = None if each is None else np.asarray(each) / R
        Xth = None if Xth is None else np.asarray(Xth) / R
        weight, ylabel = (lambda kk: np.ones_like(kk)), RATIO_PK_LABEL
    nm = len(mu) - 1
    cols = mu_colors(nm)
    off = np.ones(nm) if panels else 1.0 + 0.036 * (np.arange(nm) / max(nm - 1, 1) - 0.5)  # a shift per wedge, 3.6 % in all
    if panels:
        fig, axs = plt.subplots(
            nm, 1, figsize=figsize or (11, 1.2 + 5.1 * nm), sharex=True, sharey=True, squeeze=False, layout="constrained"
        )
        axs = axs[:, 0]
        main, pulls, bottom = list(axs), [], [axs[-1]]
    else:
        if theory:
            fig, axs = plt.subplots(
                2, 1, figsize=figsize or (12, 12), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]}, layout="constrained"
            )
        else:
            fig, ax = plt.subplots(figsize=figsize or (12, 9), layout="constrained")
            axs = np.array([ax])
        main, pulls = [axs[0]] * nm, [axs[1]] * nm if theory else []
        bottom = [axs[-1]]
    first = main[0]
    every = list(dict.fromkeys(main + pulls))  # each Axes once
    mains = list(dict.fromkeys(main))
    out = [] if theory else None
    yv = [[] for _ in range(nm)]
    gaps = []  # the interior empty bins of every wedge, drawn once the scales are set
    for w in range(nm):
        top = _shown(X[w], Xe[w]) & np.isfinite(k[w])
        if y_scale == "log":
            top &= X[w] > 0
        if theory:
            top &= np.isfinite(Xth[w])
            pull = (X[w][top] - Xth[w][top]) / Xe[w][top]  # NaN without errors (one realisation): no pull drawn
            out.append(float(np.nanmean(pull**2)) if np.isfinite(pull).any() else np.nan)
            main[w].plot(kx[w][top], weight(k[w][top]) * Xth[w][top], color=cols[w], ls="--", lw=2.0, zorder=7)
            if pulls:
                pulls[w].errorbar(kx[w][top] * off[w], pull, np.ones_like(pull), color=cols[w], **dict(_MEAN, ms=6))
            yv[w].append(weight(k[w][top]) * Xth[w][top])
        xt, wt = kx[w][top], weight(k[w][top])  # drawn at x_bin, weighted at the mode-averaged |k|
        if each is not None:
            for y in each[:, w]:
                main[w].plot(xt * off[w], wt * y[top], color=cols[w], **_EACH)
        main[w].errorbar(xt * off[w], wt * X[w][top], _yerr(wt * Xe[w][top]), color=cols[w], **dict(_MEAN, ms=6))
        gaps.append((main[w], kx[w] * off[w], weight(k[w]) * X[w], top, empty[w], cols[w]))
        e0 = np.where(np.isfinite(Xe[w][top]), Xe[w][top], 0.0)  # the limits: the means alone where there is no error
        yv[w] += [wt * (X[w][top] - e0), wt * (X[w][top] + e0)]
    grey = PALETTE["grey"]
    styles = [mpl.lines.Line2D([], [], color=grey, marker="o", ms=6, lw=1.0, label="measured")]
    if theory:
        styles.append(mpl.lines.Line2D([], [], color=grey, ls="--", lw=2.0, label="expected"))
        for ax in dict.fromkeys(pulls):
            ax.set(ylim=(-5, 5))
            ax.axhline(0.0, color=FG, lw=1.0)
            ax.axhspan(-2, 2, color=DIM, alpha=0.15, lw=0)
            ax.set(ylabel=r"$(\hat P - P_{\rm th})/\sigma$")
    if each is not None and each_label is not None:
        styles.append(mpl.lines.Line2D([], [], color=grey, lw=1.2, alpha=0.5, label=each_label.format(n=len(each))))
    lin = None if ratio_to is not None else _linear_pk_curve(linear_pk, float(a["k_mu_edges"][0]), float(a["k_mu_edges"][-1]))
    unity_h, ref_wedges_h = None, None
    if ratio_to is not None:  # the linear P over itself, and a reference ratio
        unity_h = _ratio_unity(mains)
        styles.append(unity_h)
        if y_scale != "linear":  # linear: the range of the values (_ratio_ylim)
            yv[0].append(np.ones(1))
        if ratio_reference is not None:
            ref_axs = {w: main[w] for w in range(nm)} if panels else {0: first}
            ref_h, ref_v = _ratio_reference(ref_axs, ratio_reference, mu, panels)
            if not panels:  # one panel: the reference's wedges in a legend of their own, its name with the measured points
                ref_wedges_h = ref_h[1:]
                for h in ref_wedges_h:
                    h.set_label(h.get_label().strip())
                ref_h = ref_h[:1]
                ref_h[0].set_label(re.sub(r"\s*\([^()]*et al\.?\)\s*$", "", ref_h[0].get_label()))  # no citation
            styles += ref_h
            yv[0] += ref_v
    if lin is not None:  # the linear P(k) of the cosmology, the same in every wedge (real space)
        for ax in mains:
            ax.plot(lin[0], weight(lin[0]) * lin[1], **_LINEAR_PK_STYLE)
        yv[0].append(weight(lin[0]) * lin[1])
        styles.append(mpl.lines.Line2D([], [], label=lin[2], **_LINEAR_PK_STYLE))
    yy = np.concatenate([v for w in range(nm) for v in yv[w]]) if nm else np.zeros(1)
    for ax in mains:  # the values of every wedge: one panel, or the panels sharing one y range
        if y_scale == "log":
            ax.set_yscale("log")
        else:
            if ratio_to is not None and y_scale == "linear":  # the ratio: the range of the values drawn
                _ratio_ylim(ax, [yy], unity=False)
            elif each is not None and y_scale == "linear":  # the limits of the means and their errors
                lo, hi = float(np.nanmin(yy)), float(np.nanmax(yy))
                ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
            _y_scale(ax, y_scale, yy, linthresh=linthresh, linthresh_frac=linthresh_frac, linscale=linscale)
            ax.axhline(0.0, color=DIM, lw=0.8)
    if panels:  # one y range, fixed: that of every wedge's values, with a margin
        fin = yy[np.isfinite(yy) & (yy > 0)] if y_scale == "log" else yy[np.isfinite(yy)]
        if fin.size:
            lo, hi = float(fin.min()), float(fin.max())
            if y_scale == "log":
                pad = 0.06 * np.log10(hi / lo) if hi > lo else 0.1
                axs[0].set_ylim(lo / 10**pad, hi * 10**pad)
            else:
                pad = 0.06 * (hi - lo) if hi > lo else 0.1 * (abs(hi) or 1.0)
                axs[0].set_ylim(lo - pad, hi + pad)
        fig.supylabel(ylabel)
    else:
        for ax in mains:
            ax.set(ylabel=ylabel)
    if ylim is not None:  # a given y range, in place of the data's
        for ax in mains:
            ax.set_ylim(*ylim)
    for ax in bottom:
        ax.set(xlabel=_units("cMpc")["k"])
        ax.xaxis.set_tick_params(labelbottom=True)
    for ax in every:
        ax.set_xscale(k_scale)
    lim = res.get("limits") if limits is None else limits
    if lim:  # outside the full-coverage range: as the other P figures
        for ax in every:
            _shade_outside(
                ax,
                lim["k_min"],
                lim["k_max"],
                log=k_scale == "log",
                labels=_limit_labels("k", lim["k_min"], lim["k_max"]) if ax is first else None,
                span=xlim,
                include=_reference_k(ratio_reference),
            )
            ax.set_xscale(k_scale)
    elif xlim is not None:
        for ax in every:
            ax.set_xlim(*xlim)
    n_gap = sum(_open_gaps(*g).size for g in gaps)  # the empty bins inside each wedge's range: open markers on its line
    if n_gap and ref_wedges_h is None:  # not with a reference on one panel: a legend of the measured and reference points
        styles.append(
            mpl.lines.Line2D([], [], color=grey, marker="o", ms=6, mfc="none", mew=1.5, ls="none", label="no mode (interpolated)")
        )
    n_bao = 0
    for ax in every:  # the marks, inside the drawn range only
        n = _bao_lines(ax, bao_k, label=None)
        n_bao = n if ax is first else n_bao
        _mark_lines(ax, k_marks, labels=ax is first)
    if n_bao:
        styles.append(mpl.lines.Line2D([], [], label="BAO maxima", **scale_style("bao")))
    prs = []
    if delta_v is not None:
        if kms_per_cMpc is None:
            raise ValueError("delta_v needs kms_per_cMpc (u) to convert the separations to cMpc.")
        L = 2.0 * np.pi / float(a["kpar"][0]) if box is None else float(box)
        ids, offs = _pair_inputs(delta_v, line_ids)
        prs = [p for p in line_pairs(ids, offs / float(kms_per_cMpc), L, pairs) if p["fold"] > 0]
        _imprint_lines(every, prs, "p1d", n_harmonics=n_harmonics)
        if prs:
            styles.append(
                mpl.lines.Line2D([], [], label=r"pair imprint, $\mu = 1$: $k = 2\pi n/\Delta_{ij}$", **scale_style("spot"))
            )
            styles += [mpl.lines.Line2D([], [], color=p["color"], lw=3.0, label=p["text"]) for p in prs]
    if kms_per_cMpc is not None:
        velocity_axis(first, kms_per_cMpc, "k")
    if unity_h is not None and not min(first.get_ylim()) <= 1.0 <= max(first.get_ylim()):
        styles.remove(unity_h)  # the line 1 above the range of a linear ratio: no legend entry
    wedges_h = [mpl.lines.Line2D([], [], color=c, marker="o", ms=7, lw=2.0, label=lbl) for c, lbl in zip(cols, _wedge_labels(mu))]
    if panels:  # each panel names its wedge
        for w in range(nm):
            main[w].add_artist(_legend(main[w], handles=[wedges_h[w]], loc="upper right", ncol=1, fontsize=_LEGEND_SIZE - 1))
    else:
        first.add_artist(_legend(first, handles=wedges_h, loc="upper right", ncol=1, fontsize=_LEGEND_SIZE))
    if panels:  # below the grid, out of the data
        leg = _legend(fig, handles=styles, loc="outside lower center", ncol=min(len(styles), 4), fontsize=_LEGEND_SIZE - 1)
    elif ref_wedges_h is not None:  # the reference's wedges in their own legend; measured and reference points in another
        first.add_artist(
            _legend(
                first,
                handles=ref_wedges_h,
                loc="upper center",
                ncol=1,
                fontsize=_LEGEND_SIZE - 2,
                framealpha=0.85,
                title="ForestFlow wedges",
                title_fontsize=_LEGEND_SIZE - 2,
            )
        )
        leg = _legend(first, handles=styles, loc="lower left", ncol=1, fontsize=_LEGEND_SIZE - 2, framealpha=0.85)
    else:
        leg = _legend(first, handles=styles, loc="lower left", ncol=1, fontsize=_LEGEND_SIZE - 1)
    for t, h in zip(leg.get_texts()[len(styles) - len(prs) :], styles[len(styles) - len(prs) :]):
        t.set_color(h.get_color())  # the names of the pairs in their colours
    return fig, axs, out


# --------------------------------------------------------------------------- the mu wedges by order and term (notebooks 02, 04, F)
_WEDGE_KIND = {  # the wedges of P and xi: the reduction of a decomposition record and the keys of GridStatistics3D.axes()
    "P": dict(R="P_mu", mu="pk_mu_edges", x="k_mu", edges="k_mu_edges", counts="n_modes_P_mu", y=r"$P(k, \mu)$ [cMpc$^3$]"),
    "xi": dict(R="xi_mu", mu="mu_edges", x="r_mu", edges="r_mu_edges", counts="n_lags_xi_mu", y=r"$\xi(r, \mu)$"),
}


def _wedge_setup(dec, kind: str, axes, edges, wedges, x_bin: str, name: str):
    """The wedges of ``kind`` ("P" or "xi") of a decomposition record: (spec, axes, mu edges, x of every bin (n_bins,),
    the wedges drawn). The bins are those of the measurement (``_check_edges``), drawn at the ``x_bin`` rule of the other
    wedge figures (``_wedge_x``, one position per bin shared by every wedge)."""
    _check_option("kind", kind, tuple(_WEDGE_KIND))
    spec = _WEDGE_KIND[kind]
    a = dec.get("axes") if axes is None else axes
    if a is None:
        raise ValueError(f"{name} needs the bins of the grid: axes=GRID.axes() (or the record's 'axes').")
    _check_edges(a, spec["edges"], edges, name)
    if f"{spec['R']}_order" not in dec and f"{spec['R']}_pair" not in dec:
        raise ValueError(f"{name}: the record has no {spec['R']!r} terms (decompose with that reduction).")
    mu, x = np.asarray(a[spec["mu"]], dtype=float), np.asarray(a[spec["x"]], dtype=float)
    xpos = _wedge_x(a[spec["edges"]], x_bin, a.get(spec["counts"], np.isfinite(x)), x)
    nm = mu.size - 1
    ws = list(range(nm)) if wedges is None else [int(w) for w in wedges]
    if not ws or min(ws) < 0 or max(ws) >= nm:
        raise ValueError(f"{name}: wedges must be indices in 0 .. {nm - 1}, got {wedges!r}.")
    return spec, a, mu, xpos, ws


def _wedge_grid(n_w: int, ncols: int, n_blocks: int, residual: bool, figsize):
    """The panels of a wedge figure: ``n_blocks`` blocks (one per order, or one) of the ``n_w`` wedges wrapped in
    ``ncols`` columns, each wedge with a residual panel below it (``residual``). Shared x everywhere, shared y within a
    block (the residuals share theirs); tick labels on the left column and the bottom row only. Returns (fig, main
    (n_blocks, n_w), residual (n_w,) or None, ncols)."""
    ncols = max(1, min(int(ncols), n_w))
    nr = -(-n_w // ncols)  # rows of wedges per block
    per = ((4.2, 1.5) if residual else (4.3,)) if nr * n_blocks > 1 else ((5.2, 1.6) if residual else (5.2,))
    ratios = list(per) * (nr * n_blocks)
    fig = plt.figure(figsize=figsize or (22, 1.6 + sum(ratios)), layout="constrained")
    gs = fig.add_gridspec(len(ratios), ncols, height_ratios=ratios)
    main = np.empty((n_blocks, n_w), dtype=object)
    res = np.empty(n_w, dtype=object) if residual else None
    for b in range(n_blocks):
        for w in range(n_w):
            r, c = divmod(w, ncols)
            row = (b * nr + r) * len(per)
            main[b, w] = fig.add_subplot(gs[row, c])
            if residual:
                res[w] = fig.add_subplot(gs[row + 1, c])
    every = [ax for ax in main.ravel()] + ([] if res is None else list(res))
    for ax in every[1:]:
        ax.sharex(every[0])
    for b in range(n_blocks):
        for ax in main[b, 1:]:
            ax.sharey(main[b, 0])
    if residual:
        for ax in res[1:]:
            ax.sharey(res[0])
    last_row = {}  # the lowest panel of every column carries the x tick labels
    for w in range(n_w):
        last_row[w % ncols] = res[w] if residual else main[-1, w]
    for ax in every:
        ax._wedge_bottom = any(ax is v for v in last_row.values())  # the x label goes there (_wedge_frame)
        ax.tick_params(labelleft=ax.get_subplotspec().colspan.start == 0, labelbottom=ax._wedge_bottom)
    return fig, main, res, ncols


def _wedge_symlog(ax, linthresh: float):
    """``_symlog_decades`` with the zero tick tested exactly (``ten_power_formatter`` takes |y| < 1e-8 for 0, the decade
    ticks of xi of order 4 among them)."""
    _symlog_decades(ax, linthresh)

    def fmt(y, pos):
        if y == 0.0:
            return "0"
        e = int(np.round(np.log10(abs(y))))
        return rf"${'-' if y < 0 else ''}10^{{{e}}}$" if np.isclose(abs(y), 10.0**e, rtol=1e-6, atol=0.0) else ""

    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt))


def _wedge_tag(ax, text: str, color):
    """The name of a wedge inside its panel (upper right), framed in the wedge's colour (``mu_colors``)."""
    ax.text(
        0.985,
        0.965,
        text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=FONT_MIN["legend"] + 1,
        color=FG,
        zorder=LEGEND_ZORDER,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor=color, lw=2.5),
    )


def _wedge_frame(
    fig,
    axs,
    kind: str,
    spec,
    a,
    mu,
    ws,
    *,
    limits,
    delta_v,
    line_ids,
    box,
    n_harmonics,
    kms_per_cMpc,
    x_scale,
    cols,
    top_axis,
    tags: bool = True,
    span=None,
    include=None,
):
    """What every wedge figure by order or term shares, once the curves and the y scales are drawn: the x scale, the
    full-coverage shading (unlabelled), the wedge names, the marks of the pairs (P: the
    line-of-sight imprint k = 2 pi n / Delta_ij, ``_imprint_lines``; xi: the spot Delta_ij, both on mu = 1, as
    ``plot_pk_mu_wedges`` and ``plot_xi_mu_wedges``), the velocity axis above the top row (``top_axis``) and the x labels. Returns the
    legend handles of the marks. tags : the name of each wedge in its panel (False: every wedge on one panel, named in the
    legend). span : the x range (None: from ``limits``, or the data's); include : x values the range holds
    (``_shade_outside``). For P, ``n_harmonics`` = 0 draws no imprint (nor its legend entries)."""
    every = list(axs)
    first = every[0]
    for ax in every:
        ax.set_xscale(x_scale)
    lim = limits
    if lim:
        lo, hi = (lim["k_min"], lim["k_max"]) if kind == "P" else (lim["r_min"], lim["r_max"])
        for ax in every:
            _shade_outside(ax, lo, hi, log=x_scale == "log", span=span, include=include)  # no labels: those of D3
            ax.set_xscale(x_scale)
    elif span is not None:
        for ax in every:
            ax.set_xlim(*span)
    labels = _wedge_labels(mu)
    n_main = len(ws)
    for j, w in enumerate(ws if tags else []):
        _wedge_tag(every[j], labels[w], cols[w])
    handles = []
    if kind == "P" and n_harmonics is not None and int(n_harmonics) == 0:
        delta_v = None  # no harmonic: no imprint lines and no entries of the pairs in the legend
    if delta_v is not None:
        if kms_per_cMpc is None:
            raise ValueError("delta_v needs kms_per_cMpc (u) to convert the separations to cMpc.")
        L = (
            (2.0 * np.pi / float(a["kpar"][0]) if kind == "P" else 2.0 * float(a["r_mu_edges"][-1]))
            if box is None
            else float(box)
        )
        ids, offs = _pair_inputs(delta_v, line_ids)
        prs = [p for p in line_pairs(ids, offs / float(kms_per_cMpc), L) if p["fold"] > 0]
        if kind == "P":
            _imprint_lines(every, prs, "p1d", n_harmonics=n_harmonics)
            text = r"pair imprint, $\mu = 1$: $k = 2\pi n/\Delta_{ij}$"
        else:
            x0, x1 = sorted(first.get_xlim())
            for p in prs:
                if x0 <= p["fold"] <= x1:
                    for ax in every:
                        ax.axvline(p["fold"], zorder=2, **scale_style("spot", p["color"]))
            text = r"pair spot, $\mu = 1$: $r = \Delta_{ij}$"
        if prs:
            handles.append(mpl.lines.Line2D([], [], label=text, **scale_style("spot")))
            handles += [mpl.lines.Line2D([], [], color=p["color"], lw=3.0, label=p["text"]) for p in prs]
    if kms_per_cMpc is not None and top_axis:  # above the top row of the first block
        ncols = sum(1 for ax in every[:n_main] if ax.get_subplotspec().rowspan.start == 0)
        for ax in every[:ncols]:
            velocity_axis(ax, kms_per_cMpc, "k" if kind == "P" else "r")
    xl = _units("cMpc")["k" if kind == "P" else "r"]
    for ax in every:
        if getattr(ax, "_wedge_bottom", False):
            ax.set_xlabel(xl)
    return handles


def _wedge_legend(fig, handles, pair_from: int):
    """The legend of a wedge figure below its panels (kept in the layout), the names of the pairs in their colours
    (``handles[pair_from:]``)."""
    leg = _legend(fig, handles=handles, loc="outside lower center", ncol=min(len(handles), 5), fontsize=FONT_MIN["legend"] + 1)
    for t, h in zip(leg.get_texts()[pair_from:], handles[pair_from:]):
        if h.get_linestyle() == "-" and h.get_linewidth() == 3.0:
            t.set_color(h.get_color())
    return leg


def _mu_wedge_orders(
    dec,
    kind: str,
    *,
    axes=None,
    edges=None,
    wedges=None,
    ncols: int = 4,
    limits=None,
    delta_v=None,
    line_ids=None,
    box=None,
    n_harmonics=None,
    kms_per_cMpc=None,
    x_bin: str = "weighted",
    x_scale: str = "linear",
    linthresh=None,
    top_axis: bool = False,
    name: str = "",
    linear_pk=None,
    ratio_to=None,
    ratio_reference=None,
    y_scale: str = "symlog",
    panels: bool = True,
    xlim=None,
    ylim=None,
    figsize=None,
    order2_terms: bool = False,
    show_sum: bool = True,
    residuals: bool = True,
    text_sizes=None,
):
    """The figure of ``plot_pk_mu_orders`` and ``plot_xi_mu_orders`` (kind "P" or "xi"; ``linear_pk``, ``ratio_to``,
    ``ratio_reference``: P only). panels : one panel per wedge (True), or every wedge on one panel with one residual panel
    below (False: the colour of the wedge, the marker of the order). y_scale : "symlog" (default) or "linear" (with
    ``ratio_to``: the range of the values drawn, ``_ratio_ylim``). xlim, ylim : the x and y ranges of the main panels in
    place of the data's (None). order2_terms : also every order-2 auto and cross between the lines, each on its own
    (``_o2_terms``: the pair rows ``R_pair``, decompose with group "pair" or "both"). show_sum : the sum of the orders
    (dashed red, one panel per wedge); residuals : the panels of (sum - total) below (False: none, ``residual`` None).
    text_sizes : dict(label, tick, legend, annotation, rotate) for ``_axes_text_sizes`` of every main panel (None:
    the style's sizes)."""
    from skewerjax_stats.decomposition import wedge_sum_rule

    _check_option("y_scale", y_scale, ("symlog", "linear"))
    if ratio_reference is not None and ratio_to is None:
        raise ValueError(f"{name}: ratio_reference is a ratio to the linear P: it needs ratio_to.")
    spec, a, mu, xpos, ws = _wedge_setup(dec, kind, axes, edges, wedges, x_bin, name)
    R = spec["R"]
    if f"{R}_order" not in dec or f"{R}_total" not in dec:
        raise ValueError(f"{name}: the record needs {R}_order and {R}_total (decompose with a total, group 'order' or 'both').")
    O = np.asarray(dec[f"{R}_order"], dtype=float)
    Oe = np.asarray(dec.get(f"{R}_order_err", np.full(O.shape, np.nan)), dtype=float)
    T = np.asarray(dec[f"{R}_total"], dtype=float)
    if ratio_to is not None:  # every order and the total over P_lin, cell by cell
        if kind != "P":
            raise ValueError(f"{name}: ratio_to divides the wedges of P only.")
        Rl = _ratio_wedges(ratio_to, T.shape, name)
        O, Oe, T = O / Rl, Oe / Rl, T / Rl
    S = O.sum(0)
    o2 = []
    if order2_terms:  # the autos and crosses of order 2 from the pair rows
        if f"{R}_pair" not in dec:
            raise ValueError(f"{name}: order2_terms needs the pair rows {R}_pair (decompose with group 'pair' or 'both').")
        Pr = np.asarray(dec[f"{R}_pair"], dtype=float)
        Pre = np.asarray(dec.get(f"{R}_pair_err", np.full(Pr.shape, np.nan)), dtype=float)
        used = [ORDER_COLORS[n % len(ORDER_COLORS)] for n in range(O.shape[0])]  # the colours of every order
        for t in _o2_terms(dec["pairs"], dec["pair_orders"], line_ids, used):
            y, e = Pr[t["rows"]].sum(0), np.sqrt(np.sum(Pre[t["rows"]] ** 2, axis=0))  # one row each in 3D
            if ratio_to is not None:
                y, e = y / Rl, e / Rl
            o2.append(dict(t, y=y, e=e))
    cols = mu_colors(mu.size - 1)
    scale_all = float(np.nanmax(np.abs(T[ws]))) or 1.0
    shown = [n for n in range(O.shape[0]) if np.nanmax(np.abs(O[n][ws])) > 1e-12 * scale_all]
    if panels:
        fig, main, res, nc = _wedge_grid(len(ws), ncols, 1, residuals, figsize)
        main = main[0]
    elif residuals:  # every wedge on one panel, the residuals of all on one below
        fig, (ax0, rx0) = plt.subplots(
            2, 1, figsize=figsize or (14, 12), sharex=True, gridspec_kw={"height_ratios": [3.2, 1.0]}, layout="constrained"
        )
        ax0._wedge_bottom, rx0._wedge_bottom = False, True
        main, res = np.array([ax0], dtype=object), np.array([rx0], dtype=object)
    else:  # every wedge on one panel
        fig, ax0 = plt.subplots(figsize=figsize or (14, 10), layout="constrained")
        ax0._wedge_bottom = True
        main, res = np.array([ax0], dtype=object), None
    for j, w in enumerate(ws):
        ax = main[j] if panels else main[0]
        rx = None if res is None else (res[j] if panels else res[0])
        ok = np.isfinite(T[w]) & np.isfinite(xpos)  # the cells with a mode or a separation
        x = xpos[ok]
        for n in shown:
            c, mk = ORDER_COLORS[n % len(ORDER_COLORS)], ORDER_MARKERS[n % len(ORDER_MARKERS)]
            if not panels:  # one panel: the colour of the wedge, a shape per order
                c, mk = cols[w], ORDER_MARKERS_ONE[n % len(ORDER_MARKERS_ONE)]
            _with_errors(ax, x, O[n, w][ok], Oe[n, w][ok], c, kind, marker=mk, mfc=c if n < len(ORDER_COLORS) else "none")
        for t in o2:  # the order-2 terms: their colours and markers (on one panel too: the wedges by colour are the orders')
            _with_errors(ax, x, t["y"][w][ok], t["e"][w][ok], t["color"], kind, marker=t["marker"], mfc="none")
        ax.plot(x, T[w][ok], lw=3.0, color=FG if panels else cols[w], alpha=0.6 if panels else 0.45, zorder=3)
        if panels and show_sum:  # one panel: the residuals below show the sum rule
            ax.plot(x, S[w][ok], lw=1.5, ls="--", color=PALETTE["red"], zorder=4)
        ax.axhline(0.0, color=DIM, lw=0.8)
        if rx is not None:
            sc = max(float(np.nanmax(np.abs(T[w]))), float(np.nanmax(np.abs(O[:, w])))) or 1.0
            rx.plot(x, (S[w] - T[w])[ok] / sc, lw=1.2, color=PALETTE["red"] if panels else cols[w])
            rx.axhline(0.0, color=FG, lw=1.0, ls=":")
    draw_lin = kind == "P" and ratio_to is None
    lin = _linear_pk_curve(linear_pk, float(a[spec["edges"]][0]), float(a[spec["edges"]][-1])) if draw_lin else None
    if lin is not None:  # the linear P(k) of the cosmology, the same in every wedge
        for ax in main:
            ax.plot(lin[0], lin[1], **_LINEAR_PK_STYLE)
    unity = _ratio_unity(main) if ratio_to is not None else None  # P_lin / P_lin
    ref_h, ref_v = [], []
    if ratio_reference is not None:  # a reference ratio in its own wedges
        axs_of = {w: main[j] for j, w in enumerate(ws)} if panels else {ws[0]: main[0]}
        ref_h, ref_v = _ratio_reference(axs_of, ratio_reference, mu, panels)
    if y_scale == "symlog":
        _wedge_symlog(main[0], 1e-4 * scale_all if linthresh is None else linthresh)  # ticks at 0 and the decades above
        if unity is not None:  # the line 1 inside the panels (shared y), not on their top edge
            lo, hi = main[0].get_ylim()
            main[0].set_ylim(lo, max(hi, 3.0))
    elif ratio_to is not None:  # linear: the range of every order and the total (with their errors) and the reference
        vals = [T[ws]] + [O[n][ws] + sg * np.nan_to_num(Oe[n][ws]) for n in shown for sg in (-1.0, 1.0)] + ref_v
        vals += [t["y"][ws] for t in o2]
        _ratio_ylim(main[0], vals, unity=False)
    if ylim is not None:  # a given y range, in place of the data's
        for ax in main:
            ax.set_ylim(*ylim)
    if unity is not None and not min(main[0].get_ylim()) <= 1.0 <= max(main[0].get_ylim()):
        unity = None  # the line 1 outside the range: no legend entry
    for j, ax in enumerate(main):
        if ax.get_subplotspec().colspan.start == 0:
            tag = ", symlog" if y_scale == "symlog" and text_sizes is None else ""  # on slides: the ticks say it
            ax.set_ylabel((RATIO_PK_LABEL if ratio_to is not None else spec["y"]) + tag)
            if res is not None:
                res[j].set_ylabel(r"$\Delta / \max|{\rm tot}|$")
    marks = _wedge_frame(
        fig,
        list(main) + ([] if res is None else list(res)),
        kind,
        spec,
        a,
        mu,
        ws,
        limits=limits,
        delta_v=delta_v,
        line_ids=line_ids,
        box=box,
        n_harmonics=n_harmonics,
        kms_per_cMpc=kms_per_cMpc,
        x_scale=x_scale,
        cols=cols,
        top_axis=top_axis,
        tags=panels,
        span=xlim,
        include=_reference_k(ratio_reference),
    )
    ms = _MS_SMALL if kind == "P" else 3.5
    grey = PALETTE["grey"]

    def order_colour(n):  # the legend: the colours of the orders, or grey on one panel (the colours are the wedges')
        return ORDER_COLORS[n % len(ORDER_COLORS)] if panels else grey

    handles = [
        mpl.lines.Line2D(
            [],
            [],
            color=order_colour(n),
            marker=ORDER_MARKERS[n % len(ORDER_MARKERS)] if panels else ORDER_MARKERS_ONE[n % len(ORDER_MARKERS_ONE)],
            mfc=order_colour(n) if n < len(ORDER_COLORS) else "none",
            ms=ms + 2,
            lw=1.0,
            label=rf"$\mathcal{{O}}({n})$",
        )
        for n in shown
    ]
    handles += [
        mpl.lines.Line2D([], [], color=t["color"], marker=t["marker"], mfc="none", ms=ms + 2, lw=1.0, label=t["label"])
        for t in o2
    ]
    if panels:
        handles.append(mpl.lines.Line2D([], [], lw=3.0, color=FG, alpha=0.6, label="total"))
        if show_sum:
            handles.append(mpl.lines.Line2D([], [], lw=1.5, ls="--", color=PALETTE["red"], label=r"$\sum$ orders"))
    else:
        tl = "total (residual below: sum - total)" if residuals else "total"
        handles.append(mpl.lines.Line2D([], [], lw=3.0, color=grey, alpha=0.45, label=tl))
        handles += [mpl.lines.Line2D([], [], color=cols[w], lw=3.0, label=_wedge_labels(mu)[w]) for w in ws]
    if lin is not None:
        handles.append(mpl.lines.Line2D([], [], label=lin[2], **_LINEAR_PK_STYLE))
    if unity is not None:
        handles.append(unity)
    handles += ref_h
    _wedge_legend(fig, handles + marks, len(handles))
    if text_sizes is not None:  # for slides: every main panel, the wedge names and the legend below
        for ax in main:
            _axes_text_sizes(ax, **text_sizes)
        if res is not None:
            for rx in res:
                _axes_text_sizes(rx, **text_sizes)
    rule = wedge_sum_rule(dec, R, "order")
    return fig, main, dict(residual=res, sum_rule=rule[ws], wedges=np.asarray(ws), orders=np.asarray(shown))


def _mu_wedge_terms(
    dec,
    kind: str,
    *,
    orders=None,
    max_terms: int | None = 6,
    terms=None,
    axes=None,
    edges=None,
    wedges=None,
    ncols: int = 4,
    limits=None,
    delta_v=None,
    line_ids=None,
    box=None,
    n_harmonics=None,
    kms_per_cMpc=None,
    x_bin: str = "weighted",
    x_scale: str = "linear",
    linthresh=None,
    top_axis: bool = False,
    name: str = "",
    figsize=None,
):
    """The figure of ``plot_pk_mu_terms`` and ``plot_xi_mu_terms`` (kind "P" or "xi")."""
    from skewerjax.config import eps

    spec, a, mu, xpos, ws = _wedge_setup(dec, kind, axes, edges, wedges, x_bin, name)
    R = spec["R"]
    if f"{R}_pair" not in dec:
        raise ValueError(f"{name}: the record needs the pairs, {R}_pair (decompose with group 'pair' or 'both').")
    Pp = np.asarray(dec[f"{R}_pair"], dtype=float)  # (n_pairs, n_mu, n_bins)
    Ppe = np.asarray(dec.get(f"{R}_pair_err", np.full(Pp.shape, np.nan)), dtype=float)
    pairs = [tuple(p) for p in np.asarray(dec["pairs"])]
    po = np.asarray(dec["pair_orders"])
    n_ord = int(po.max()) + 1
    by_order = np.stack([Pp[po == n].sum(0) for n in range(n_ord)])
    scale = float(np.nanmax(np.abs(by_order[:, ws]))) or 1.0
    if orders is None:  # those with a non-zero contribution, without order 0 (as plot_p1d_terms); zero to rounding: left out
        orders = [n for n in range(1, n_ord) if np.nanmax(np.abs(by_order[n][ws])) > max(1e-12, eps()) * scale]
    orders = [int(n) for n in orders]
    cols = mu_colors(mu.size - 1)
    fig, main, _, nc = _wedge_grid(len(ws), ncols, len(orders), False, figsize)
    wanted = None if terms is None else {t.replace(ZERO_ORDER_KEY, r"$\mathcal{C}$") for t in terms}
    drawn = {}
    for b, n in enumerate(orders):
        idx = [int(i) for i in np.flatnonzero(po == n)]  # every term, in the order of the pairs: a term that vanishes (the
        # 𝒞 terms of a constant 𝒞, which live at k = 0) keeps its place, its colour and a flat line
        if wanted is not None:
            show = [i for i in idx if _pair_label(pairs[i]) in wanted]
        else:
            ranked = sorted(idx, key=lambda i: -float(np.nanmax(np.abs(Pp[i][ws]))))
            show = ranked if max_terms is None else ranked[: int(max_terms)]
        show = [i for i in idx if i in show]  # the colours in the order of the pairs (as plot_terms_by_order)
        rest = [i for i in idx if i not in show]
        drawn[n] = [_pair_label(pairs[i]) for i in show]
        handles = []
        for j, w in enumerate(ws):
            ax = main[b, j]
            ok = np.isfinite(by_order[n, w]) & np.isfinite(xpos)
            x = xpos[ok]
            for k, i in enumerate(show):
                c = PALETTE_CYCLE[k % len(PALETTE_CYCLE)]
                mk = _MARKER_CYCLE[(k // len(PALETTE_CYCLE)) % len(_MARKER_CYCLE)]
                _with_errors(ax, x, Pp[i, w][ok], Ppe[i, w][ok], c, kind, marker=mk)
                if j == 0:
                    handles.append(mpl.lines.Line2D([], [], color=c, marker=mk, ms=6, lw=1.0, label=_pair_label(pairs[i])))
            if rest:
                ax.plot(x, Pp[rest, w].sum(0)[ok], color=PALETTE["grey"], ls="--", lw=2.0, zorder=4)
            ax.plot(x, by_order[n, w][ok], color=FG, lw=3.0, alpha=0.6, zorder=1)
            ax.axhline(0.0, color=DIM, lw=0.8)
        if rest:
            handles.append(mpl.lines.Line2D([], [], color=PALETTE["grey"], ls="--", lw=2.0, label=f"other terms ({len(rest)})"))
        handles.insert(0, mpl.lines.Line2D([], [], color=FG, lw=3.0, alpha=0.6, label=rf"$\mathcal{{O}}({n})$ total"))
        top = float(np.nanmax(np.abs(by_order[n][ws]))) or 1.0
        _wedge_symlog(main[b, 0], 1e-3 * top if linthresh is None else linthresh)
        for ax in main[b]:
            if ax.get_subplotspec().colspan.start == 0:
                ax.set_ylabel(spec["y"] + ", symlog")
        right = main[b, min(nc, len(ws)) - 1]  # the legend of the order, right of the first row of its block
        leg = _legend(right, handles=handles, loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=FONT_MIN["legend"])
        if b == 0 and line_ids is not None:
            key = ", ".join(f"{j + 1} = {nm}" for j, nm in enumerate(line_names(line_ids)))
            leg.set_title("lines: " + key, prop=dict(size=FONT_MIN["legend"]))
    marks = _wedge_frame(
        fig,
        list(main.ravel()),
        kind,
        spec,
        a,
        mu,
        ws,
        limits=limits,
        delta_v=delta_v,
        line_ids=line_ids,
        box=box,
        n_harmonics=n_harmonics,
        kms_per_cMpc=kms_per_cMpc,
        x_scale=x_scale,
        cols=cols,
        top_axis=top_axis,
    )
    for b in range(1, len(orders)):  # every block names its wedges
        for j, w in enumerate(ws):
            _wedge_tag(main[b, j], _wedge_labels(mu)[w], cols[w])
    if marks:
        _wedge_legend(fig, marks, 1)
    return fig, main, dict(orders=np.asarray(orders), terms=drawn, wedges=np.asarray(ws))


def plot_pk_mu_orders(
    dec,
    *,
    axes=None,
    k_edges=None,
    wedges=None,
    ncols: int = 4,
    limits=None,
    delta_v=None,
    line_ids=None,
    box=None,
    n_harmonics=None,
    kms_per_cMpc=None,
    top_axis: bool = False,
    x_bin: str = "weighted",
    k_scale: str = "linear",
    linthresh=None,
    linear_pk=None,
    ratio_to=None,
    ratio_reference=None,
    y_scale: str = "symlog",
    panels: bool = True,
    xlim=None,
    ylim=None,
    figsize=None,
    order2_terms: bool = False,
    show_sum: bool = True,
    residuals: bool = True,
    label_fontsize: float = 26,
    tick_fontsize: float = 21,
    legend_fontsize: float = 20,
    annotation_fontsize: float = 20,
    rotate_ticks: float = 30.0,
):
    """P(k, mu) of the total overflux in the mu wedges, split by order |A| + |B| (``skewerjax_stats.decompose`` and its wedge
    reduction "P_mu": the bins, mu edges and limits of ``measure_lattice`` / ``GridStatistics3D``): the analogue of
    ``plot_p1d_orders`` for the 3D statistics (notebooks 02 and 04, F1).

    One panel per mu wedge (wrapped in ``ncols`` columns; shared axes; each named by its mu range, framed in the wedge's
    colour, ``mu_colors``), with every order in the colours and markers of ``plot_p1d_orders`` (``ORDER_COLORS``,
    ``ORDER_MARKERS``: the mean with its error of the mean, joined), the total (thick grey) and the sum of the orders (red
    dashed); below each wedge, (sum - total) / max(|total|, |orders|) in that wedge (rounding only). The y axis (``y_scale``) is a
    symmetric log (the orders change sign), linear within 1e-4 of the largest |total| (``linthresh``), ticks at 0 and
    the decades. An order that vanishes everywhere (to 1e-12 of the total) is not drawn; a cell without a mode (NaN) is
    skipped. The legend below the panels.

    dec : an ``ensemble_decomposition`` (or one record) with ``P_mu_order``, ``P_mu_total`` (``group`` "order" or
    "both"); axes : the bins of the grid (``GRID.axes()``; default ``dec["axes"]``); k_edges : checked against them;
    wedges : the indices of the wedges drawn (default all); limits : dict(k_min, k_max) [1/cMpc], the full-coverage range
    (``lattice_limits``), shaded outside (no labels: those of D3); delta_v, line_ids [km/s, with ``kms_per_cMpc`` = u]:
    the line-of-sight imprint of every pair, k = 2 pi n / Delta_ij (``n_harmonics``; 0: no vertical lines and no entries
    of the pairs in the legend), as ``plot_pk_mu_wedges``; box : the period of the line of sight [cMpc]; top_axis : a velocity axis above the top row (``kms_per_cMpc``); x_bin : where
    each bin is drawn (``_wedge_x``); k_scale : "linear" (default) or "log"; linear_pk : the linear matter P(k) of the
    cosmology, as given, the same in every wedge (``plot_pk_mu_wedges``; None: none); ratio_to : the linear P binned in
    the cells of the wedges (``linear_power_on_grid``): every order, its error and the total divided by it cell by cell,
    P(k, mu) / P_lin(k), the linear P as the line 1 (``plot_pk_mu_wedges``; the residuals and the sum rule unchanged).
    ratio_reference : with ``ratio_to``, a reference P_3D / P_lin in its own mu wedges
    (``reference_data.P3D_PLIN_FORESTFLOW``), drawn as in ``plot_pk_mu_wedges``. y_scale : "symlog" (default, as above)
    or "linear": with ``ratio_to``, the range of the values drawn (every order with its error, the total, the reference),
    the line 1 and its legend entry only when inside it; the tiny orders then sit on 0.
    panels : True (default), one panel per wedge as above; False, every wedge on one panel, each order in the colour of
    its wedge (``mu_colors``) with the marker of its order, the total a thick translucent line in the same colour, no
    "sum of the orders" line, and the residuals of every wedge on one panel below (``axs`` (1,), ``residual`` (1,)).
    xlim, ylim : the x range [cMpc^-1] (with ``limits``: the shading within it) and the y range of the main panels in
    place of those set from the data (None, default), as ``plot_pk_mu_wedges``: e.g. the reference's figure,
    ``P3D_PLIN_FORESTFLOW["xlim_figure"]``, ``["ylim_figure"]`` (the line 1 then only when inside).

    order2_terms : also the terms of order 2 between the lines, each on its own: every auto, A x A (e.g. Lyα auto,
    Si III auto), and every cross, A x B (Lyα × Si III), named by ``line_ids``, open markers in colours no order uses
    (``_o2_terms``; needs the pair rows: decompose with group "pair" or "both"). Order 2 is their sum and the term of
    the mean, 𝒞 x A B (not drawn). show_sum : the dashed red sum of the orders (default True); residuals : the panels
    of (sum - total) / max below the wedges (default True; False: none, ``residual`` None; the sum rule is still
    returned). Text, sized for slides [pt]: ``label_fontsize`` the axis labels, ``tick_fontsize`` their numbers,
    ``legend_fontsize`` the legend below the panels, ``annotation_fontsize`` the names of the wedges in their panels;
    long tick numbers of the horizontal axes tilted by ``rotate_ticks`` [deg] (0: never; ``_axes_text_sizes``).

    Returns (fig, axs (n_wedges,) the main panels, dict(residual (n_wedges,) axes or None, sum_rule (n_wedges,):
    ``wedge_sum_rule``, wedges, orders drawn))."""
    _check_option("k_scale", k_scale, ("log", "linear"))
    return _mu_wedge_orders(
        dec,
        "P",
        axes=axes,
        edges=k_edges,
        wedges=wedges,
        ncols=ncols,
        limits=limits,
        delta_v=delta_v,
        line_ids=line_ids,
        box=box,
        n_harmonics=n_harmonics,
        kms_per_cMpc=kms_per_cMpc,
        top_axis=top_axis,
        x_bin=x_bin,
        x_scale=k_scale,
        linthresh=linthresh,
        linear_pk=linear_pk,
        ratio_to=ratio_to,
        ratio_reference=ratio_reference,
        y_scale=y_scale,
        panels=panels,
        xlim=xlim,
        ylim=ylim,
        name="plot_pk_mu_orders",
        figsize=figsize,
        order2_terms=order2_terms,
        show_sum=show_sum,
        residuals=residuals,
        text_sizes=dict(
            label=label_fontsize, tick=tick_fontsize, legend=legend_fontsize, annotation=annotation_fontsize, rotate=rotate_ticks
        ),
    )


def plot_xi_mu_orders(
    dec,
    *,
    axes=None,
    r_edges=None,
    wedges=None,
    ncols: int = 4,
    limits=None,
    delta_v=None,
    line_ids=None,
    box=None,
    kms_per_cMpc=None,
    top_axis: bool = False,
    x_bin: str = "weighted",
    linthresh=None,
    figsize=None,
):
    """xi(r, mu) of the total overflux in the mu wedges, split by order (the wedge reduction "xi_mu" of
    ``skewerjax_stats.decompose``): the analogue of ``plot_xi1d_orders`` for the 3D statistics (notebooks 02 and 04, F1),
    with the layout and options of ``plot_pk_mu_orders``. limits : dict(r_min, r_max) [cMpc]; delta_v : the
    line-of-sight spot of every pair, r = Delta_ij folded into [0, L / 2], as ``plot_xi_mu_wedges``. Returns as
    ``plot_pk_mu_orders``."""
    return _mu_wedge_orders(
        dec,
        "xi",
        axes=axes,
        edges=r_edges,
        wedges=wedges,
        ncols=ncols,
        limits=limits,
        delta_v=delta_v,
        line_ids=line_ids,
        box=box,
        kms_per_cMpc=kms_per_cMpc,
        top_axis=top_axis,
        x_bin=x_bin,
        linthresh=linthresh,
        name="plot_xi_mu_orders",
        figsize=figsize,
    )


def plot_pk_mu_terms(
    dec,
    *,
    orders=None,
    max_terms: int | None = 6,
    terms=None,
    axes=None,
    k_edges=None,
    wedges=None,
    ncols: int = 4,
    limits=None,
    delta_v=None,
    line_ids=None,
    box=None,
    n_harmonics=None,
    kms_per_cMpc=None,
    top_axis: bool = False,
    x_bin: str = "weighted",
    k_scale: str = "linear",
    linthresh=None,
    figsize=None,
):
    """P(k, mu) of the total overflux in the mu wedges, each order term by term (``skewerjax_stats.decompose`` with the
    pairs, ``group`` "pair" or "both"): the analogue of ``plot_p1d_terms`` for the 3D statistics (notebooks 02 and 04, F2).

    One block of panels per order (default every order with a non-zero contribution, without order 0, as
    ``plot_p1d_terms``; ``orders`` selects), one panel per mu wedge in each block (wrapped in ``ncols`` columns; shared x,
    y shared within a block; each named by its mu range). The terms of an order are the symmetric pair sums A–B of the
    record (real), in the colours and markers of ``plot_terms_by_order`` (``PALETTE_CYCLE`` in the order of the pairs; the
    largest ``max_terms`` of the order over the wedges drawn, or the labels ``terms``, e.g. "1–2", "𝒞–12"; the others
    summed, grey dashed; a term that vanishes keeps its colour, drawn flat at 0), on the order's total (thick). With two lines order 2 holds the autos 1–1, 2–2, the cross 1–2
    and 𝒞–12; the cross oscillates as cos(k_par Delta_12) = cos(k mu Delta_12), so its period in |k| changes from wedge to
    wedge. Symmetric-log y per block, linear within 1e-3 of the order's largest |total| (``linthresh``). The legend of
    each order right of its first row (``line_ids``: the numbering of the lines, as ``plot_p1d_terms``), the marks below.
    Other options as ``plot_pk_mu_orders``. Returns (fig, axs (n_orders, n_wedges), dict(orders, terms {order: labels
    drawn}, wedges))."""
    _check_option("k_scale", k_scale, ("log", "linear"))
    return _mu_wedge_terms(
        dec,
        "P",
        orders=orders,
        max_terms=max_terms,
        terms=terms,
        axes=axes,
        edges=k_edges,
        wedges=wedges,
        ncols=ncols,
        limits=limits,
        delta_v=delta_v,
        line_ids=line_ids,
        box=box,
        n_harmonics=n_harmonics,
        kms_per_cMpc=kms_per_cMpc,
        top_axis=top_axis,
        x_bin=x_bin,
        x_scale=k_scale,
        linthresh=linthresh,
        name="plot_pk_mu_terms",
        figsize=figsize,
    )


def plot_xi_mu_terms(
    dec,
    *,
    orders=None,
    max_terms: int | None = 6,
    terms=None,
    axes=None,
    r_edges=None,
    wedges=None,
    ncols: int = 4,
    limits=None,
    delta_v=None,
    line_ids=None,
    box=None,
    kms_per_cMpc=None,
    top_axis: bool = False,
    x_bin: str = "weighted",
    linthresh=None,
    figsize=None,
):
    """xi(r, mu) of the total overflux in the mu wedges, each order term by term: the analogue of ``plot_xi1d_terms`` for
    the 3D statistics (notebooks 02 and 04, F2), with the layout and options of ``plot_pk_mu_terms`` and the marks of
    ``plot_xi_mu_orders`` (the cross term of a line offset by Delta peaks at r_par = Delta, r_perp = 0: in the wedge
    nearest mu = 1). Returns as ``plot_pk_mu_terms``."""
    return _mu_wedge_terms(
        dec,
        "xi",
        orders=orders,
        max_terms=max_terms,
        terms=terms,
        axes=axes,
        edges=r_edges,
        wedges=wedges,
        ncols=ncols,
        limits=limits,
        delta_v=delta_v,
        line_ids=line_ids,
        box=box,
        kms_per_cMpc=kms_per_cMpc,
        top_axis=top_axis,
        x_bin=x_bin,
        linthresh=linthresh,
        name="plot_xi_mu_terms",
        figsize=figsize,
    )


def plot_overflux_3d(
    flux3d: dict,
    axes: dict,
    *,
    kms_per_cMpc: float | None = None,
    r_bao: float | None = None,
    r_marks=None,
    names=None,
    each: str | None = "all",
    k_edges=None,
    r_edges=None,
    limits=None,
    theory=None,
    quantity: str = "r2xi",
    k_scale: str = "log",
    r_scale: str = "linear",
    y_scale: str | None = None,
    linthresh: float | None = None,
    linthresh_frac: float = 1e-2,
    linscale: float = 1.0,
    x_bin: str = "weighted",
    theory_label: str = "expectation (exact, this lattice)",
    each_label: str | None = None,
    bao_k=None,
    delta_v=None,
    line_ids=None,
    pairs="all",
    box: float | None = None,
    n_harmonics: int | None = None,
    linear_pk=None,
    figsize=(22, 9),
    species_legend: bool = True,
    species_legend_loc="lower left",
    other_legend: bool = True,
    other_legend_loc="lower center",
    legend_fontsize: float = 20,
    label_fontsize: float = 26,
    tick_fontsize: float = 21,
):
    """P(|k|) and r^2 xi(|r|) (``quantity="r2xi"``) or xi (``"xi"``) of the overflux of each line and of the total on
    the lattice of skewers, in comoving units (notebook 02, D3; the line of sight converted with u = period / L,
    ``skewerjax_stats.lattice_grid``), or of the density of each species and of their sum at the points of the skewers (Part C): the
    lattice counterpart of ``plot_isotropic_recovery``, with its estimators (every mode of the lattice inside the sphere
    of its smallest Nyquist frequency in |k| bins, every pair of points up to half the box in |r| bins), its options and
    styles (every box faint, the mean over the boxes with the error of the mean as points joined by thin lines; every
    line, species and the total in its style, ``line_style``: one colour and one small marker shape each, open after
    the first, so that coinciding curves show); no residual row; no titles.

    flux3d : {field: ``ensemble_mean`` of the ``GRID_KEYS`` statistics} and axes : the bins (the ``ensemble_mean`` of
    ``measure_lattice`` and ``lattice_grid(...).axes()``, or ``skewer_density_statistics``'s ``density3d`` and ``density_axes3d``; k [1/cMpc], r [cMpc]); the last field is the total. names :
    {field: legend label} (default ``field_names``). each : the boxes drawn faint, "all" (every field), "total" (the total only) or None.
    kms_per_cMpc : top axes in s/km and km/s for reference (``velocity_axis``). limits : dict(k_min, k_max, r_min,
    r_max) [1/cMpc], [cMpc]: shaded outside, the limits written inside the grey bands; give those of the lattice that
    bins the points, ``skewerjax_stats.coverage_limits`` (``lattice_limits``, ``GridStatistics3D.limits()``): k_min = 2 pi /
    L, k_max = the smallest Nyquist frequency, r_min = the smallest non-zero separation (the smaller of d_perp and the
    line-of-sight spacing), r_max = L / 2, so that with the bins of ``binning.set_r_edges`` no point lies below r_min. theory : the exact expectation
    (``GRID_KEYS`` dict, e.g. ``lattice_density_theory``) as a dashed ``FG`` line, or one reference per field ({field:
    dict with "P_iso", "xi_iso" in the same bins}, e.g. the full-box density through a mesh, ``field_statistics``) as
    dashed lines in the fields' colours; ``theory_label`` its legend. each_label : the legend of the faint realisations
    (``EACH_LABEL``). ``r_bao`` [cMpc]: a labelled line in the xi panel in the BAO style (``_bao_mark``, folded with the period
    ``box``, default twice the last |r| edge); ``r_marks`` {label: r}: labelled lines there (only inside its range). ``k_edges``, ``r_edges``: the isotropic
    bins, checked against those of the measurement (``_check_edges``). k_scale, r_scale : "log" or "linear"; y_scale :
    of the xi panel (default linear for r2xi, symlog for xi; ``_y_scale``). P on a log y axis. x_bin : where each bin
    is drawn ("weighted" default, "linear", "log"; ``skewerjax_stats.bin_centres``). bao_k : the BAO maxima
    (``skewerjax_stats.bao_maxima``) [cMpc^-1], lines in the BAO style in the P panel with one legend entry. delta_v [km/s, with
    ``kms_per_cMpc`` = u]: the offsets of the lines ``line_ids`` (``LineBundle.delta_v``), for the pairs ``pairs``
    (``line_pairs``, folded with ``box``), solid in the pairs' colours: in the P panel the imprint of each pair, the maxima of
    j_0(k Delta_ij) (``skewerjax_stats.pair_imprint``, ``n_harmonics``), named in a key in the pairs' colours; in the xi panel its
    spot at Delta_ij, named by its line. linear_pk : the linear matter power spectrum of the cosmology (dict(k [cMpc^-1],
    P [cMpc^3]), ``skewerjax_stats.linear_theory.linear_power``, or a pair (k, P); optional "label"), drawn as given in
    the P panel, dash-dot in the foreground colour, inside the |k| bins only (``LINEAR_PK_LABEL``; None: none).
    species_legend, other_legend : draw, in the P panel, the legend of the fields (each line, species and the total)
    and that of the rest (theory, linear P(k), the faint boxes, the BAO maxima), each only when it has entries;
    species_legend_loc, other_legend_loc : where, a matplotlib ``loc`` string (e.g. "upper right") or a dict of
    legend keywords (e.g. dict(loc="upper left", bbox_to_anchor=(1.01, 1.0), ncol=2)). The key of the pairs
    (``delta_v``) stays in the upper right. legend_fontsize : the text of every legend (the key of the pairs too; a
    "fontsize" in a ``*_legend_loc`` dict wins); label_fontsize, tick_fontsize : the axis labels and the tick labels of
    both panels, the km/s axes included [pt]. Returns (fig, axs dict(P, xi))."""
    _check_option("quantity", quantity, tuple(_MAP_QUANTITY))
    _check_option("k_scale", k_scale, ("log", "linear"))
    _check_option("r_scale", r_scale, ("log", "linear"))
    y_scale = y_scale or ("linear" if quantity == "r2xi" else "symlog")
    lab = _units("cMpc")
    fields = list(flux3d)
    names = {**field_names(fields), **(names or {})}
    total = fields[-1]
    _check_edges(axes, "k_edges", k_edges, "plot_overflux_3d")
    _check_edges(axes, "r_edges", r_edges, "plot_overflux_3d")
    fig, (axP, axX) = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    k, r = axes["k_iso"], axes["r_iso"]
    wr = _MAP_QUANTITY[quantity][0](r**2)  # the weight at the separation-weighted |r|
    k = bin_centres(axes["k_edges"], x_bin, k)  # where the bins are drawn
    rx = bin_centres(axes["r_edges"], x_bin, r)
    n = flux3d[total]["n_real"]
    yv = []
    sp_h, sp_l = [], []  # the entries of the legend of the fields
    for j, f in enumerate(fields):
        st = line_style("total" if f == total else f, j)
        c = st["color"]
        e = flux3d[f]
        faint = each == "all" or (each == "total" and f == total)
        ok = np.isfinite(e["P_iso"]) & (e["P_iso"] > 0)
        okr = np.isfinite(e["xi_iso"]) & (r > 0)
        lbl = names.get(f, f)
        if faint:
            for y in e["P_iso_each"]:
                axP.plot(k[ok], y[ok], color=c, **_EACH)
            for y in e["xi_iso_each"]:
                axX.plot(rx[okr], (wr * y)[okr], color=c, **_EACH)
        style = dict(_MEAN, ms=_MS_SMALL, mew=1.3, fmt=st["marker"] + "-", mfc=c if j == 0 else "none", zorder=6 + j)
        h = axP.errorbar(k[ok], e["P_iso"][ok], e["P_iso_err"][ok], color=c, label=lbl, **style)
        sp_h.append(h)
        sp_l.append(lbl)
        axX.errorbar(rx[okr], (wr * e["xi_iso"])[okr], (wr * e["xi_iso_err"])[okr], color=c, **style)
        yv += [(wr * (e["xi_iso"] - e["xi_iso_err"]))[okr], (wr * (e["xi_iso"] + e["xi_iso_err"]))[okr]]
    if theory is not None:
        per_field = "P_iso" not in theory
        for j, f in enumerate(fields if per_field else [None]):
            th = theory[f] if per_field else theory
            if th is None:
                continue
            c = FG if f in (None, total) else line_style(f, j)["color"]
            okt = np.isfinite(th["P_iso"]) & (th["P_iso"] > 0)
            lt = theory_label if j == 0 else None
            axP.plot(k[okt], th["P_iso"][okt], color=c, ls="--", lw=2.2, zorder=12, label=lt)
            okt = np.isfinite(th["xi_iso"]) & (r > 0)
            axX.plot(rx[okt], (wr * th["xi_iso"])[okt], color=c, ls="--", lw=2.2, zorder=12)
    lin = _linear_pk_curve(linear_pk, float(axes["k_edges"][0]), float(axes["k_edges"][-1]))
    if lin is not None:  # the linear P(k) of the cosmology, as given
        axP.plot(lin[0], lin[1], label=lin[2], **_LINEAR_PK_STYLE)
    if each:
        axP.plot([], [], color=DIM, lw=1.2, alpha=0.5, label=_each_label(each_label, n))
    axP.set(xscale=k_scale, yscale="log", xlabel=lab["k"], ylabel=lab["P"])
    _y_scale(axX, y_scale, np.concatenate(yv), linthresh=linthresh, linthresh_frac=linthresh_frac, linscale=linscale)
    axX.axhline(0.0, color=DIM, lw=0.8)
    axX.set(xscale=r_scale, xlabel=lab["r"], ylabel=lab["r2"] if quantity == "r2xi" else r"$\xi(r)$")
    if limits is not None:
        _shade_outside(
            axP,
            limits["k_min"],
            limits["k_max"],
            log=k_scale == "log",
            labels=_limit_labels("k", limits["k_min"], limits["k_max"]),
        )
        _shade_outside(
            axX,
            limits["r_min"],
            limits["r_max"],
            log=r_scale == "log",
            labels=_limit_labels("r", limits["r_min"], limits["r_max"]),
        )
        axP.set_xscale(k_scale)
        axX.set_xscale(r_scale)
    L = 2.0 * float(axes["r_edges"][-1]) if box is None else float(box)
    _bao_mark(axX, r_bao, L)
    _mark_lines(axX, r_marks)
    _bao_lines(axP, bao_k)
    prs = None
    if delta_v is not None:
        if kms_per_cMpc is None:
            raise ValueError("delta_v needs kms_per_cMpc (u) to convert the separations to cMpc.")
        ids, offs = _pair_inputs(delta_v, line_ids)
        prs = [p for p in line_pairs(ids, offs / float(kms_per_cMpc), L, pairs) if p["fold"] > 0]
        _imprint_lines(axP, prs, "iso", n_harmonics=n_harmonics)
        lo, hi = sorted(axX.get_xlim())
        inside = [p for p in prs if lo <= p["fold"] <= hi]
        for p in inside:
            axX.axvline(p["fold"], zorder=2, **scale_style("spot", p["color"]))
        _pair_labels(axX, [(p["fold"], p) for p in inside])
    secs = []
    if kms_per_cMpc is not None:
        secs = [velocity_axis(axP, kms_per_cMpc, "k"), velocity_axis(axX, kms_per_cMpc, "r")]
    for a in [axP, axX, *secs]:
        a.xaxis.label.set_size(label_fontsize)
        a.yaxis.label.set_size(label_fontsize)
        a.tick_params(axis="both", which="both", labelsize=tick_fontsize)

    def _where(loc):  # a loc string, or a dict of legend keywords
        return dict(loc) if isinstance(loc, Mapping) else dict(loc=loc)

    legs = []  # the species last but the pairs' key: ``axP.get_legend()`` is the fields' legend (or the key)
    if other_legend:
        is_sp = {id(h) for h in sp_h}
        oth = [(h, lb) for h, lb in zip(*axP.get_legend_handles_labels()) if id(h) not in is_sp]
        if oth:
            hs, ls = (list(x) for x in zip(*oth))
            legs.append(_legend(axP, hs, ls, **{"fontsize": legend_fontsize, **_where(other_legend_loc)}))
    if species_legend and sp_h:
        legs.append(_legend(axP, sp_h, sp_l, **{"fontsize": legend_fontsize, **_where(species_legend_loc)}))
    if prs:
        legs.append(_pair_key(axP, prs, loc="upper right"))
        for t in legs[-1].get_texts():
            t.set_fontsize(legend_fontsize)
    for leg in legs[:-1]:  # the axes keep only the last legend: add the others as artists
        axP.add_artist(leg)
    return fig, dict(P=axP, xi=axX)


def _native_map_axes(ax, u: float, kind: str, x_max: float, y_max: float, y_min: float = 0.0, unit: str = "km/s"):
    """The axes of the (perp, par) maps of the overflux and of the density (notebook 02, D2 and C1): perpendicular across
    in comoving units, parallel upwards in its native unit (``unit``: "km/s" for the overflux, "cMpc" for the density
    along the skewers), the origin at the bottom-left corner (equal comoving lengths: the box of ``_map_figure``), and the
    reference axes in km/s through u: the perpendicular on top, and the parallel on the right in the other unit. kind "r": cMpc and km/s;
    "k": cMpc^-1 and s/km. x_max, y_min, y_max: the axis limits in the units of the axes (y_min < 0 shows the whole first
    row of a map whose rows are centred on the separations, from 0). u None (comoving units on both axes only): no
    reference axes."""
    _check_option("unit", unit, ("km/s", "cMpc"))
    if u is None:
        if unit != "cMpc":
            raise ValueError("a line of sight in km/s needs kms_per_cMpc (u).")
        sym = "r" if kind == "r" else "k"
        un = "[cMpc]" if kind == "r" else "[cMpc$^{-1}$]"
        ax.set(xlabel=rf"${sym}_\perp$ {un}", ylabel=rf"${sym}_\parallel$ (line of sight) {un}")
        ax.set(xlim=(0.0, x_max), ylim=(y_min, y_max))
        return
    if kind == "r":
        par = r"$r_\parallel$ (line of sight) "
        if unit == "km/s":
            ax.set(xlabel=r"$r_\perp$ [cMpc]", ylabel=par + r"[km s$^{-1}$]")
            _secondary(ax, (lambda v: v / u, lambda x: x * u), "right", r"$r_\parallel$ [cMpc]")
        else:
            ax.set(xlabel=r"$r_\perp$ [cMpc]", ylabel=par + "[cMpc]")
            _secondary(ax, (lambda x: x * u, lambda v: v / u), "right", r"$r_\parallel$ [km s$^{-1}$]")
        _secondary(ax, (lambda x: x * u, lambda v: v / u), "top", r"$r_\perp$ [km s$^{-1}$]")
    else:
        ax.set(xlabel=r"$k_\perp$ [cMpc$^{-1}$]", ylabel=r"$k_\parallel$ (line of sight) [s km$^{-1}$]")
        _secondary(ax, (lambda k: k / u, lambda k: k * u), "top", r"$k_\perp$ [s km$^{-1}$]")
        _secondary(ax, (lambda k: k * u, lambda k: k / u), "right", r"$k_\parallel$ [cMpc$^{-1}$]")
    ax.set(xlim=(0.0, x_max), ylim=(y_min, y_max))


def _map_curve(ax, x, y, **style):
    """A curve on a colour map, in its own colour over a thin solid ribbon of the background colour: it stays visible on any
    part of the map, and the ribbon is too narrow to hide its colour or its dashes. ``style``: ``scale_style``."""
    ax.plot(x, y, color=BG, ls="-", lw=style["lw"] + 1.2, alpha=0.7, zorder=9.5)
    ax.plot(x, y, zorder=10, **style)


def echo_curves(r_bao: float, delta: float, box: float, *, n: int = 400) -> dict:
    """The BAO ring and its two echoes in the (r_perp, r_par) plane of the overflux of two lines Delta apart along the line
    of sight (notebooks 02 and 04, D2), comoving [the units of the inputs], for r_perp <= min(r_bao, box / 2), in a periodic
    box: xi_box(r) = sum_n xi(|r + n L|). The cross term copies the correlation shifted by -+ Delta along the line of
    sight; with r_par -> |r_par| (xi is even) both copies lie on the ring re-centred on (0, Delta), r_perp^2 +
    (r_par - Delta)^2 = r_bao^2, with the two branches

        r_par^+- (r_perp) = | sqrt(r_bao^2 - r_perp^2) +- Delta |,

    from r_bao +- Delta at r_perp = 0 to their meeting point (r_bao, Delta). Every r_par is folded into [0, L / 2] with
    the period of the line of sight, ``fold_periodic(r_par, box)``: the folded branches are exactly the arcs of the
    images with n_perp = 0, the rings about (0, n L) and (0, n L +- Delta) clipped to the domain,
    for any r_bao (also > L / 2: then only image arcs remain); as is the ring itself, r_par = sqrt(r_bao^2 - r_perp^2)
    folded. The images across the line of sight (n_perp != 0) are smeared by the azimuthal average in r_perp and are not
    drawn. Returns dict(r_perp, ring, plus, minus) (arrays of n points)."""
    r0, d, L = float(r_bao), float(delta), float(box)
    rp = np.linspace(0.0, min(r0, 0.5 * L), int(n))
    s = np.sqrt(np.maximum(r0**2 - rp**2, 0.0))
    return dict(r_perp=rp, ring=fold_periodic(s, L), plus=fold_periodic(np.abs(s + d), L), minus=fold_periodic(np.abs(s - d), L))


def _curve_label(ax, x, y, text, *, color, at: float = 0.5):
    """A label on a curve (x, y), at the fraction ``at`` of its points, in the curve's colour with a halo."""
    i = int(np.clip(at * (len(x) - 1), 0, len(x) - 1))
    ax.text(
        x[i],
        y[i],
        " " + text,
        color=color,
        fontsize=FONT_MIN["annotation"],
        ha="left",
        va="bottom",
        zorder=12,
        path_effects=_halo(),
    )


def plot_overflux_rpar_rperp(
    res,
    *,
    kms_per_cMpc: float | None = None,
    rperp_edges=None,
    r_bao: float | None = None,
    delta_v=None,
    line_ids=None,
    pairs="reference",
    box: float | None = None,
    mu_edges=None,
    n_sigma: float = 1.0,
    levels=None,
    quantity: str = "r2xi",
    color_scale: str = "linear",
    linthresh: float | None = None,
    linthresh_frac: float = 1e-2,
    linscale: float = 1.0,
    cmap=None,
    unit: str = "km/s",
    theory=None,
    show: str = "measured",
    norm=None,
    legend: bool = False,
    show_mu: bool = True,
    show_contours: bool = True,
    show_pairs: bool = False,
    figsize=(14, 12.5),
    label_fontsize: float = 26,
    tick_fontsize: float = 21,
    legend_fontsize: float = 19,
    annotation_fontsize: float = 19,
    rotate_ticks: float = 30.0,
):
    """r^2 xi(r_perp, r_par) (``quantity="r2xi"``) or xi (``"xi"``) of one overflux on the exact lattice of skewers
    (notebook 02, D2), or of the density at the points of the skewers (C1, ``unit="cMpc"``): the measured panel of
    ``plot_rpar_rperp_maps``, with its options: a diverging colour scale centred on 0 (``cmap``, default
    ``CMAPS["diverging"]``; ``color_scale`` "linear" or "symlog" with ``linthresh``, ``linthresh_frac``, ``linscale``:
    ``_map_scale``: symmetric limits), contours at ``levels`` (default three) in green with the band where
    the level lies within the mean +- ``n_sigma`` times its error (the error of the mean over the boxes), the
    boundaries of the wedges of mu as white rays labelled with their mu, with a coloured sector per wedge near the
    origin; ``theory`` (a ``GRID_KEYS`` dict, e.g. ``lattice_density_theory``): the expected contours, dashed;
    no title. ``show``: "measured" (default) or "expected" (the map of ``theory``, with its dashed contours only: the
    expected panel of ``plot_rpar_rperp_maps``, which shares one ``norm`` and ``levels`` between the two); ``norm``: a
    colour norm to use instead of ``_map_scale``'s; ``legend``: the legend of ``_map_legend_entries`` (default none: the curves
    are labelled on the panel). The single-panel map of every (r_perp, r_par) figure of notebook 02.

    Axes: r_perp across in cMpc and r_par upwards in its native unit (``unit``: km/s for the overflux, cMpc for the
    density), the origin at the bottom-left corner, equal comoving spans at equal lengths (r_par through u; the box of
    ``_map_figure``, not deformed by the colour bar); reference axes in km/s through u =
    ``kms_per_cMpc`` (r_perp on top; r_par on the right, in the other unit; None: none, comoving units only). Rows: one per separation of the lattice
    along the line of sight (r_par = j dv for the overflux, j L / n_los for the density), up to half the period, each
    centred on it. Columns: every pair of lattice points has r_perp = sqrt(dx^2 + dz^2) (minimum-image separations) and
    is averaged into the r_perp bin that contains it, ``rperp_edges`` (default those of the measurement; checked
    against them, ``_check_edges``), up to L / 2; with bins of the skewer spacing from 0, the first holds the pairs on the
    same skewer. r^2 [cMpc^2] and mu combine both axes in comoving units, r^2 at the separation-weighted centre of each
    cell. res : the ``ensemble_mean`` of ``measure_lattice`` of one field (or one entry of ``density3d``) with
    ``res["axes"]`` = the bins of its ``lattice_grid`` (``density_axes3d``). The panel starts at the origin, (r_perp,
    r_par) = (0, 0) (the first row, centred on r_par = 0, half shown), and ends at the last r_perp edge and the top of the
    last row (half the period).

    Options of what is drawn: ``show_mu`` (default True) the rays and sectors of the wedges; ``show_contours`` (default
    True) the iso-contours (measured with their band, expected); ``show_pairs`` (default False) a small neutral dot in
    every cell at the pair-weighted mean (r_perp, r_par) of its separations, where its value is computed
    (``axes["rperp_map"]``, ``axes["rpar_map"]``: r_par is the row's own separation j dv, r_perp the mean over the pairs
    of the column), under the contours.

    Curves, every line-of-sight separation folded with the period ``box`` [cMpc] (default: twice the last row, L), so
    each curve is the set of arcs of the periodic images with n_perp = 0 (rings about (0, n L), clipped to the domain;
    the images across the line of sight are smeared by the average over r_perp and are not drawn), nothing beyond
    r_perp = L / 2 (``echo_curves``; any r_bao, also > L / 2), in the styles of ``scale_style``: ``r_bao`` [cMpc], the BAO ring
    (grey, dotted, labelled on the curve); with ``delta_v`` [km/s], the offsets of the lines ``line_ids`` from the reference
    (``LineBundle.delta_v``, any number of lines; or one number, the separation of the two lines of ``line_ids``): a diamond for
    the cross term of every pair (i, j) on the line of sight at r_par = Delta_ij = |delta_v_j - delta_v_i| / u folded into
    [0, L / 2] (``line_pairs``), in the pair's colour, and with ``r_bao`` the two echo branches of the ring, r_par^+- =
    |sqrt(r_bao^2 - r_perp^2) +- Delta_ij|, + dashed and - dotted in the same colour, for the pairs ``pairs`` ("reference":
    those with the reference line (default), "all", or a list of pairs). One legend, inside the panel at the top right in one
    column, names the pairs in their colours. Without ``delta_v`` (the density): the ring alone. Returns (fig, ax, drawn {"ring", "spots" [dict(pair, r_perp, r_par)],
    "echoes" {pair text: dict(r_perp, plus, minus)}, and for the first pair "spot", "echo +", "echo -": dict(r_perp,
    r_par)} of the curves and diamonds drawn, r_par in the units of the y axis; with ``show_pairs``, "pairs": dict(x, y)
    the dots).

    Text, sized for slides [pt]: ``label_fontsize`` the axis labels (the reference axes and the colour bar too),
    ``tick_fontsize`` their numbers, ``legend_fontsize`` the legend, ``annotation_fontsize`` the texts on the panel (mu,
    r_BAO, contour levels; their relative sizes kept); tick numbers of the horizontal axes that are long (5 characters or
    more) or touch are tilted by ``rotate_ticks`` [deg] (0: never). The figure grows where the text needs room; the panel
    keeps its size and shape (``_map_text_sizes``)."""
    _check_option("quantity", quantity, tuple(_MAP_QUANTITY))
    _check_option("unit", unit, ("km/s", "cMpc"))
    _check_option("show", show, ("measured", "expected"))
    if show == "expected" and theory is None:
        raise ValueError('show="expected" needs theory.')
    weight, sym, sym_unit = _MAP_QUANTITY[quantity]
    u = None if kms_per_cMpc is None else float(kms_per_cMpc)
    if u is None and (unit == "km/s" or delta_v is not None):
        raise ValueError("kms_per_cMpc (u) is needed for a line of sight in km/s and for delta_v.")
    ys = u if unit == "km/s" else 1.0  # comoving r_par -> the units of the y axis
    a = res["axes"]
    ep = a["rpar_edges"]
    eq = _check_edges(a, "rperp_edges", rperp_edges, "plot_overflux_rpar_rperp")
    X, Xe = res["xi_map"], res["xi_map_err"]
    rcp, rcq = a["rpar"], a["rperp"]
    L = 2.0 * float(rcp[-1]) if box is None else float(box)
    w = weight(np.nan_to_num(a["rpar_map"]) ** 2 + np.nan_to_num(a["rperp_map"]) ** 2)
    M = w * (X if show == "measured" else np.where(np.isfinite(X), theory["xi_map"], np.nan))
    finite = M[np.isfinite(M)]
    if norm is None:
        norm, levels, extend = _map_scale(
            finite, levels=levels, color_scale=color_scale, linthresh=linthresh, linthresh_frac=linthresh_frac, linscale=linscale
        )
    else:
        extend = "min" if float(np.min(finite)) < norm.vmin else "neither"
        levels = _three_levels(norm.vmin, norm.vmax) if levels is None else np.sort(np.asarray(levels, dtype=float))
    margins = dict(top=0.95, right=1.15) if u is not None else {}
    x0 = min(0.0, float(eq[0]))  # the panel starts at the origin
    fig, ax, cax = _map_figure(figsize, float(ep[-1]) / float(eq[-1] - x0), **margins)  # comoving spans: equal lengths
    im = ax.pcolormesh(eq, ys * ep, np.ma.masked_invalid(M), cmap=cmap or CMAPS["diverging"], norm=norm, shading="flat")
    drawn = {}
    if show_pairs:  # where the value of every cell is computed: the pair-weighted mean (r_perp, r_par)
        drawn["pairs"] = _cell_dots(ax, a["rperp_map"], ys * np.asarray(a["rpar_map"]), np.isfinite(X))
    if show_contours and show == "measured":
        _contour_band(ax, rcq, ys * rcp, M, w * Xe, levels, n_sigma)
        _contours(ax, rcq, ys * rcp, M, levels, _fmt_r2xi, colors=PALETTE["green"], linewidths=1.8)
    if show_contours and theory is not None:
        _contours(ax, rcq, ys * rcp, w * theory["xi_map"], levels, _fmt_r2xi, colors=FG, linewidths=1.4, linestyles="--")
    r_max = min(float(rcp[-1]), float(eq[-1]))  # the last row is centred on half the box
    if show_mu:
        _mu_rays(ax, a["mu_edges"] if mu_edges is None else mu_edges, r_max, y_scale=ys)
    _native_map_axes(ax, u, "r", eq[-1], ys * ep[-1], y_min=0.0, unit=unit)
    ax.set_xlim(x0, eq[-1])
    if r_bao is not None:
        c = echo_curves(r_bao, 0.0, L)
        _map_curve(ax, c["r_perp"], ys * c["ring"], **scale_style("bao"))
        if float(r_bao) <= 0.5 * L:
            _circle_label(ax, r_bao, r"$r_{\rm BAO}$", y_scale=ys)
        else:  # only the arcs of the images: the label on the curve
            _curve_label(ax, c["r_perp"], ys * c["ring"], r"$r_{\rm BAO}$ ($nL$ images)", color=FG, at=0.6)
        drawn["ring"] = dict(r_perp=c["r_perp"], r_par=ys * c["ring"])
    if delta_v is not None:
        ids, offs = _pair_inputs(delta_v, line_ids)
        prs = line_pairs(ids, offs / u, L, "all")
        drawn["spots"] = []
        for pr in prs:
            yd = ys * pr["fold"]
            ax.plot(
                [0.0],
                [yd],
                marker="D",
                ms=14,
                mfc="none",
                mec=pr["color"],
                mew=2.4,
                zorder=11,
                clip_on=False,
                ls="none",
                path_effects=_halo(5.0),
            )
            drawn["spots"].append(dict(pair=pr["text"], r_perp=np.array([0.0]), r_par=np.array([yd])))
        first = sorted(prs, key=lambda q: (q["i"], q["j"]))[0]
        drawn["spot"] = dict(r_perp=np.array([0.0]), r_par=np.array([ys * first["fold"]]))
        if r_bao is not None:
            sel = line_pairs(ids, offs / u, L, pairs)
            drawn["echoes"] = {}
            for q, pr in enumerate(sel):
                e = echo_curves(r_bao, pr["dv"], L)
                for key, sign in (("plus", "+"), ("minus", "-")):
                    _map_curve(ax, e["r_perp"], ys * e[key], **scale_style(key, pr["color"]))
                    if q == 0:
                        drawn["echo " + sign] = dict(r_perp=e["r_perp"], r_par=ys * e[key])
                drawn["echoes"][pr["text"]] = dict(r_perp=e["r_perp"], plus=ys * e["plus"], minus=ys * e["minus"])
    fig.colorbar(im, cax=cax, label=rf"{sym}$(r_\perp, r_\parallel)$ {sym_unit}".rstrip(), extend=extend)
    entries = None
    if legend:
        empty = bool(np.any(np.all(~np.isfinite(X), axis=0)))
        entries = _map_legend_entries(
            expected=show_contours and theory is not None,
            measured=show_contours and show == "measured",
            n_sigma=n_sigma,
            empty=r"no separation in the $r_\perp$ bin" if empty else None,
            sym=sym,
            dots="pair-weighted mean of each cell" if show_pairs else None,
        )
    elif show_pairs:  # the dots are named even without the legend of the contours
        entries = _map_legend_entries(
            expected=False, measured=False, n_sigma=n_sigma, empty=None, sym=sym, dots="pair-weighted mean of each cell"
        )
    if delta_v is not None:
        _pair_key(ax, prs, loc="upper right", marker="D", extra=entries or ())
    elif entries:
        _pair_key(ax, [], loc="upper right", extra=entries)
    _map_text_sizes(
        fig,
        ax,
        cax,
        label=label_fontsize,
        tick=tick_fontsize,
        legend=legend_fontsize,
        annotation=annotation_fontsize,
        rotate=rotate_ticks,
        figsize=figsize,
    )
    return fig, ax, drawn


def plot_overflux_kpar_kperp(
    res,
    *,
    kms_per_cMpc: float | None = None,
    kperp_edges=None,
    n_sigma: float = 1.0,
    levels=None,
    cmap=None,
    kpar_scale: str = "linear",
    kperp_scale: str = "linear",
    k_marks=None,
    kpar_max: float | None = None,
    unit: str = "km/s",
    mu_edges=None,
    theory=None,
    show: str = "measured",
    norm=None,
    legend: bool = False,
    show_mu: bool = True,
    show_contours: bool = True,
    show_modes: bool = False,
    show_axis_modes: bool = True,
    figsize=(14, 12.5),
    label_fontsize: float = 26,
    tick_fontsize: float = 21,
    legend_fontsize: float = 19,
    annotation_fontsize: float = 19,
    rotate_ticks: float = 30.0,
):
    """P(k_perp, k_par) of one overflux on the exact lattice of skewers (notebook 02, D2), or of the density at the
    points of the skewers (C1, ``unit="cMpc"``): the measured panel of ``plot_kpar_kperp_maps``, derived from it as
    ``plot_overflux_rpar_rperp`` from ``plot_rpar_rperp_maps``, with its options: P (not k P) on a logarithmic colour
    scale (``cmap``, default ``CMAPS["diverging"]``; the limits of the expectation with ``theory``, else of the
    measurement), iso-P contours at ``levels`` (default three, ``_three_levels``) in green with the band where the
    level lies within the mean +- ``n_sigma`` times its error (the error of the mean over the boxes); ``theory`` (a
    ``GRID_KEYS`` dict, e.g. ``lattice_density_theory``): the expected contours, dashed; a column of the
    k_perp bins that holds no mode is left empty, in light grey; ``k_marks`` {label: k_perp [cMpc^-1]}: labelled
    vertical lines; the boundaries of the wedges of P (``mu_edges``, default those of the measurement,
    ``axes["pk_mu_edges"]``: the wedges of ``plot_pk_mu_wedges``) as white rays labelled with their mu, with a coloured
    sector per wedge near the origin on linear axes (``_mu_rays``; mu = k_par / |k| in comoving units). No title. ``show``: "measured" (default) or "expected" (the map of ``theory`` with its dashed
    contours only: the expected panel of ``plot_kpar_kperp_maps``, which shares one ``norm`` and ``levels`` between the
    two); ``norm``: a colour norm instead of the default; ``legend``: the legend of ``_map_legend_entries`` (default none). The
    single-panel map of every (k_perp, k_par) figure of notebook 02.

    Axes in native units: k_perp across in cMpc^-1 and k_par upwards in s/km (``unit="km/s"``, the overflux: k_par =
    k_x / u) or in cMpc^-1 (``"cMpc"``, the density along the skewers); reference axes through u = ``kms_per_cMpc``
    (k_perp in s/km on top, k_par in the other unit on the right; None: none), equal comoving spans at equal lengths with
    linear axes and a square box with a logarithmic one (``kpar_scale``, ``kperp_scale``: "linear" or "log"; ``_map_figure``,
    not deformed by the colour bar). P is in comoving units, [cMpc^3] (the isotropic convention of
    Part C). Rows: one per mode of the lattice along the line of sight, k_par = 2 pi m / L (2 pi m / v_per in s/km), m =
    1 .. n_los / 2, each centred on it, shown up to ``kpar_max`` [cMpc^-1] (default all; e.g. the transverse Nyquist
    frequency for the fine lattice of the density points); columns: the k_perp bins, ``kperp_edges`` (default those of
    the measurement; checked against them, ``_check_edges``). res : the ``ensemble_mean`` of ``measure_lattice`` of one field (or one entry of ``density3d``) with
    ``res["axes"]`` = the bins of its ``lattice_grid`` (``density_axes3d``). On linear axes the panel starts at the
    origin, (k_perp, k_par) = (0, 0), and the strips below the first edges (k_f / 2) hold the modes no bin of the map
    takes (``show_axis_modes``, default True; ``_axis_mode_strips``, the map's colours): **the left column is the
    transverse mean of delta (k_perp = 0, mu = 1) per k_par row, the bottom row each skewer's line-of-sight mean (k_par
    = 0, mu = 0) per k_perp bin; these modes are in the mu wedges**; the corner (0, 0), the box mean, stays empty. A
    logarithmic axis starts at its first edge (no strip on it).

    Options of what is drawn: ``show_mu`` (default True) the rays (and sectors) of the wedges; ``show_contours`` (default
    True) the iso-P contours (measured with their band, expected); ``show_modes`` (default False) a small neutral dot in
    every cell that holds modes, at the mode-weighted mean (k_perp, k_par) of its modes, where its value is computed
    (``axes["kperp_map"]``, ``axes["kpar_map"]``: k_par is the row's single mode, k_perp the mean over the column's
    modes), under the contours; with the strips, also at (0, k_par) and at (mode-weighted k_perp, 0). Returns (fig, ax, chi2/dof of (measured - expected) / error per bin with ``theory``, else
    None).

    Text, sized for slides [pt]: ``label_fontsize`` the axis labels (the reference axes and the colour bar too),
    ``tick_fontsize`` their numbers, ``legend_fontsize`` the legend, ``annotation_fontsize`` the texts on the panel (mu,
    r_BAO, contour levels; their relative sizes kept); tick numbers of the horizontal axes that are long (5 characters or
    more) or touch are tilted by ``rotate_ticks`` [deg] (0: never). The figure grows where the text needs room; the panel
    keeps its size and shape (``_map_text_sizes``)."""
    _check_option("kpar_scale", kpar_scale, ("log", "linear"))
    _check_option("kperp_scale", kperp_scale, ("log", "linear"))
    _check_option("unit", unit, ("km/s", "cMpc"))
    _check_option("show", show, ("measured", "expected"))
    if show == "expected" and theory is None:
        raise ValueError('show="expected" needs theory.')
    u = None if kms_per_cMpc is None else float(kms_per_cMpc)
    if u is None and unit == "km/s":
        raise ValueError("a line of sight in s/km needs kms_per_cMpc (u).")
    ys = 1.0 / u if unit == "km/s" else 1.0  # comoving k_par -> the units of the y axis
    a = res["axes"]
    ep = a["kpar_edges"]
    eq = _check_edges(a, "kperp_edges", kperp_edges, "plot_overflux_kpar_kperp")
    Pm, Pe = res["P_map"], res["P_map_err"]
    Pth = None if theory is None else theory["P_map"]
    good = np.isfinite(Pm) & (Pm > 0)
    ref = Pm if Pth is None else Pth
    okr = good & np.isfinite(ref) & (ref > 0)
    shown = okr & (a["kpar"][:, None] <= (np.inf if kpar_max is None else float(kpar_max)))  # the colour scale of the rows shown
    if norm is None:
        norm = mpl.colors.LogNorm(np.nanmin(ref[shown]), np.nanmax(ref[shown]))
    cmap_ = plt.get_cmap(cmap or CMAPS["diverging"]).copy()
    cmap_.set_bad((0, 0, 0, 0))
    levels = _three_levels(norm.vmin, norm.vmax, log=True) if levels is None else np.sort(np.asarray(levels, dtype=float))
    kcp, kcq = a["kpar"], a["kperp"]
    y_top = ep[-1] if kpar_max is None else min(float(ep[-1]), float(kpar_max))
    linear = kpar_scale == "linear" and kperp_scale == "linear"
    x0 = 0.0 if kperp_scale == "linear" else float(eq[0])  # the panel starts at the origin on a linear axis
    y0 = 0.0 if kpar_scale == "linear" else float(ep[0])
    margins = dict(top=0.95, right=1.15) if u is not None else {}
    fig, ax, cax = _map_figure(figsize, float(y_top - y0) / float(eq[-1] - x0) if linear else 1.0, **margins)
    ax.set_facecolor(mpl.colors.to_rgba(DIM, 0.3))  # the cells without a mode
    Z = np.where(good, Pm, np.nan) if show == "measured" else np.where(okr, Pth, np.nan)
    im = ax.pcolormesh(eq, ys * ep, np.ma.masked_invalid(Z), cmap=cmap_, norm=norm, shading="flat")
    if show_axis_modes:  # k_perp = 0 and k_par = 0, in the strips of a linear axis
        src = res if show == "measured" else theory
        _axis_mode_strips(
            ax, src, a, eq, ep, ys, cmap_, norm, column=kperp_scale == "linear", row=kpar_scale == "linear", dots=show_modes
        )
    if show_modes:  # where the value of every cell is computed: the mode-weighted mean (k_perp, k_par)
        rows = (a["kpar"] <= y_top)[:, None]
        _cell_dots(ax, a["kperp_map"], ys * np.asarray(a["kpar_map"]), np.isfinite(Pm) & rows)
    if show_contours and show == "measured":
        _contour_band(ax, kcq, ys * kcp, np.where(good, Pm, np.nan), Pe, levels, n_sigma)
        _contours(ax, kcq, ys * kcp, np.where(good, Pm, np.nan), levels, _fmt_r2xi, colors=PALETTE["green"], linewidths=1.8)
    if show_contours and Pth is not None:
        _contours(ax, kcq, ys * kcp, np.where(okr, Pth, np.nan), levels, _fmt_r2xi, colors=FG, linewidths=1.4, linestyles="--")
    if unit == "km/s" or u is None:
        _native_map_axes(ax, u, "k", eq[-1], ys * ep[-1], y_min=ys * y0, unit=unit)
    else:
        ax.set(xlabel=r"$k_\perp$ [cMpc$^{-1}$]", ylabel=r"$k_\parallel$ (line of sight) [cMpc$^{-1}$]")
        _secondary(ax, (lambda k: k / u, lambda k: k * u), "top", r"$k_\perp$ [s km$^{-1}$]")
        _secondary(ax, (lambda k: k / u, lambda k: k * u), "right", r"$k_\parallel$ [s km$^{-1}$]")
    ax.set(xscale=kperp_scale, yscale=kpar_scale, xlim=(x0, eq[-1]), ylim=(ys * y0, ys * y_top))
    if show_mu:
        _mu_rays(
            ax, a["pk_mu_edges"] if mu_edges is None else mu_edges, (eq[-1], y_top), y_scale=ys, kind="k", log=not linear
        )  # the wedges of P, to the edges of the drawn map
    ax.set(xlim=(x0, eq[-1]), ylim=(ys * y0, ys * y_top))
    for c in ax.child_axes:  # the reference axes: a few ticks (their numbers are long)
        (c.xaxis if c.get_xlabel() else c.yaxis).set_major_locator(mpl.ticker.MaxNLocator(4))
    _mark_lines(ax, {k: v for k, v in (k_marks or {}).items() if eq[0] <= v <= eq[-1]}, color=FG)
    fig.colorbar(im, cax=cax, label=r"$P(k_\perp, k_\parallel)$ [cMpc$^3$]")
    if legend:
        lo, hi = sorted(ax.get_xlim())
        drawn = (a["kperp"] >= lo) & (a["kperp"] <= hi)
        empty = bool(np.any(np.all(~np.isfinite(Pm), axis=0)[drawn]))
        entries = _map_legend_entries(
            expected=show_contours and Pth is not None,
            measured=show_contours and show == "measured",
            n_sigma=n_sigma,
            empty=r"no mode in the $k_\perp$ bin" if empty else None,
            sym="$P$",
            dots="mode-weighted mean of each cell" if show_modes else None,
        )
        _pair_key(ax, [], loc="upper right", extra=entries)
    elif show_modes:  # the dots are named even without the legend of the contours
        dots = _map_legend_entries(
            expected=False, measured=False, n_sigma=n_sigma, empty=None, sym="$P$", dots="mode-weighted mean of each cell"
        )
        _pair_key(ax, [], loc="upper right", extra=dots)
    _map_text_sizes(
        fig,
        ax,
        cax,
        label=label_fontsize,
        tick=tick_fontsize,
        legend=legend_fontsize,
        annotation=annotation_fontsize,
        rotate=rotate_ticks,
        figsize=figsize,
    )
    if Pth is None:
        return fig, ax, None
    pull = (Pm - Pth)[okr] / Pe[okr]
    return fig, ax, float(np.mean(pull**2))


def _binned_ensemble(k, each, edges, *, per_box: bool = False, x_bin: str = "weighted"):
    """Mean over the realisations of the means of ``each`` (n, N_k) in the bins of k: (centres, mean, error of the mean)
    and, with ``per_box``, the binned values of every realisation (n, n_bins); ``edges`` None: the native modes k > 0
    (``_native_modes``)."""
    edges = None if edges is None else np.asarray(edges, dtype=float)
    return _display_binned(np.asarray(k, dtype=float), np.asarray(each), edges, per_box=per_box, x_bin=x_bin)


def _draw_p1d_reference(ax, reference: dict, *, kms_per_cMpc=None, unit: str = "km/s", quantity: str = "kP_pi", cbar_ax=None):
    """A reference P1D (``reference_data``: dict(k [s/km], kP_pi = k P / pi, label), with its error bars where it
    has ``kP_pi_err``) on ``ax``: one measurement as small grey squares; several, {z: measurement}
    (``reference_data.P1D_DESI_DR1``), every redshift alike, small squares joined by a thin line, one colour per z from
    ``CMAPS["line"]``, with a compact colour key that names the reference once (beside ``cbar_ax``, default ``ax``).
    unit : the k of the axis, "km/s" or "cMpc" (k -> u k, u = ``kms_per_cMpc``); quantity : "kP_pi" (dimensionless) or
    "P" (P = pi kP_pi / k, in the units of 1 / k; the errors alike). Returns the drawn artist of one measurement (with
    its label, for a legend), None for several."""
    _check_option("unit", unit, ("km/s", "cMpc"))
    _check_option("quantity", quantity, ("kP_pi", "P"))
    if unit == "cMpc" and kms_per_cMpc is None:
        raise ValueError("unit='cMpc' needs kms_per_cMpc (u) to draw the reference.")
    ku = float(kms_per_cMpc) if unit == "cMpc" else 1.0  # reference k [s/km] -> the units of the axis

    def on_axis(rf, y):
        k = ku * np.asarray(rf["k"], dtype=float)
        y = np.asarray(y, dtype=float)
        return k, y if quantity == "kP_pi" else np.pi * y / k

    if "k" not in reference:  # {z: measurement}
        by_z = reference
        z_all = np.array(sorted(by_z), dtype=float)
        cmap = plt.get_cmap(CMAPS["line"])
        mid = 0.5 * (z_all[1:] + z_all[:-1])
        bounds = np.concatenate([[2 * z_all[0] - mid[0]], mid, [2 * z_all[-1] - mid[-1]]])
        z_norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
        for zz, rf in by_z.items():
            ax.plot(*on_axis(rf, rf["kP_pi"]), "s-", ms=3.2, mew=0, lw=0.7, color=cmap(z_norm(zz)), zorder=3)
        name = by_z[sorted(by_z)[0]]["label"].rsplit(",", 1)[0]
        ax.figure.colorbar(
            mpl.cm.ScalarMappable(z_norm, cmap),
            ax=ax if cbar_ax is None else cbar_ax,
            ticks=z_all,
            spacing="proportional",
            shrink=0.75,
            pad=0.02,
            aspect=30,
            label=f"$z$: {name}",
        )
        return None
    k_ref, y_ref = on_axis(reference, reference["kP_pi"])
    ref_style = dict(color=ENTITY_COLORS["reference"], ms=_MS_SMALL, mec=FG, mew=0.6, label=reference["label"], zorder=7)
    if reference.get("kP_pi_err") is None:
        return ax.plot(k_ref, y_ref, "s", **ref_style)[0]
    _, e_ref = on_axis(reference, reference["kP_pi_err"])
    return ax.errorbar(k_ref, y_ref, e_ref, fmt="s", capsize=2, elinewidth=1.0, ecolor=FG, **ref_style)


def plot_p1d_reference(
    p1d: dict,
    reference: dict,
    *,
    names=None,
    fields=None,
    k_max: float | None = None,
    k_edges=None,
    k_limits=None,
    x_bin: str = "weighted",
    each: bool = True,
    kms_per_cMpc: float | None = None,
    unit: str = "km/s",
    each_label: str | None = None,
    bao_k=None,
    bao_label: str = "BAO maxima (3D, reference)",
    delta_v=None,
    line_ids=None,
    n_harmonics: int | None = None,
    show_bao: bool = True,
    show_imprints: bool = True,
    ylim=None,
    figsize=(12, 10),
):
    """k P1D(k) / pi against k, linear k and logarithmic P, the convention of Fig. 1 of the reference (Chaves-Montero et
    al., DESI DR1 P1D; notebook 02, D4): the P1D of each overflux of the toy boxes (the ``ensemble_mean`` of ``skewer_p1d``, k in
    s/km, ``unit="km/s"``) or of each density along the skewers (``skewer_density_statistics``'s ``density_p1d``, k in cMpc^-1, ``unit="cMpc"``), on
    its native modes k_m = 2 pi m / v_per (one point per mode, k = 0 left out; or in the opt-in bins ``k_edges``): every box faint (``each``), the mean over the boxes with the error of the mean as small points joined by thin
    lines (one colour and one marker shape per field, open after the first; the total ``FG``); with ``p1d["theory"]``
    (the exact expectation on the lattice, ``lattice_density_theory(p1d=True)``), a dashed line. The reference
    measurement (``reference_data``: dict(k [s/km], kP_pi, label), with its error bars where it has
    ``kP_pi_err``) as small grey squares (``_draw_p1d_reference``); k P / pi is dimensionless, so with ``unit="cMpc"`` only its k becomes u k
    [cMpc^-1]. The legend inside the panel; ``each_label`` the legend of the faint realisations (``EACH_LABEL``).

    fields : the rows of ``p1d["p1d"]`` (default the first lines of ``simulations.LINE_IDS``, as many as the rows but
    one, and "total"); names : {field: legend label} (default ``field_names``); k_max : the right end of the k axis, in the units of the axis (default 1.6 times the largest reference k);
    k_edges : None (default: the native modes, no rebinning) or the k bins, in the units of the axis (opt-in); the
    mean over the boxes per mode or bin, with std(ddof=1) / sqrt(n) as its error; k_limits : (k_min, k_max) of the line of sight (2 pi / v_per and pi / dv), shaded outside and labelled inside
    the grey bands; x_bin : where each bin is drawn ("weighted" default: the mean of its modes; "linear", "log";
    ``skewerjax_stats.bin_centres``); kms_per_cMpc : u, the one reference top axis, in the other unit (``comoving_axis`` /
    ``velocity_axis``; needed for ``unit="cMpc"``). No title.

    reference : one measurement, or several {z: measurement} (``reference_data.P1D_DESI_DR1``): then every redshift alike, small
    points joined by a thin line, one colour per z from a sequential colour map with a compact colour key that names the
    reference once. bao_k : the BAO maxima of the 3D spectrum in the units of the axis, k_par = k / u
    (``skewerjax_stats.bao_maxima``), lines in the BAO style with one legend entry ``bao_label``: reference positions only, P1D
    integrates over k_perp and damps them. delta_v : the offsets [km/s] of the lines ``line_ids``: the imprint of every pair,
    k_par = 2 pi n / Delta v_ij,fold (``_imprint_lines``, ``n_harmonics``), solid in the pair's colour, named in a key below the axis.
    show_bao, show_imprints : False: the BAO maxima (``bao_k``) or the imprints of the pairs (``delta_v``) not drawn, and
    neither their legend entry nor the key of the pairs (default True: drawn when given). ylim : the y range (None: from
    the data), e.g. that of ``plot_p1d_orders_reference`` to compare the figures.
    Returns (fig, ax)."""
    from skewerjax.simulations.toy_boxes import LINE_IDS

    _check_option("unit", unit, ("km/s", "cMpc"))
    if unit == "cMpc" and kms_per_cMpc is None:
        raise ValueError("unit='cMpc' needs kms_per_cMpc (u) to draw the reference.")
    bao_k = bao_k if show_bao else None
    delta_v = delta_v if show_imprints else None
    n_rows = np.shape(p1d["p1d"])[0]
    fields = list(fields or (*LINE_IDS[: n_rows - 1], "total"))
    names = {**field_names(fields), **(names or {})}
    ku = float(kms_per_cMpc) if unit == "cMpc" else 1.0  # reference k [s/km] -> the units of the axis
    by_z = None if "k" in reference else reference
    k_max = float(k_max or 1.6 * max(ku * np.max(rf["k"]) for rf in (by_z or {0: reference}).values()))
    k = np.asarray(p1d["k"])
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    for j, f in enumerate(fields):
        kc, m, e, b = _binned_ensemble(k, np.asarray(p1d["p1d_each"])[:, j], k_edges, per_box=True, x_bin=x_bin)
        st = line_style("total" if f == fields[-1] else f, j)
        c = st["color"]
        if each:
            for y in b:
                ax.plot(kc, kc * y / np.pi, color=c, **_EACH)
        style = dict(_MEAN, ms=_MS_SMALL, mew=1.3, capsize=3, fmt=st["marker"] + "-", mfc=c if j == 0 else "none", zorder=6 + j)
        if kc.size > _DENSE_MODES:  # the native modes: small points, thin lines
            style.update(ms=_MS_DENSE, mew=0.8, capsize=0, lw=0.6, elinewidth=0.6)
        ax.errorbar(kc, kc * m / np.pi, kc * e / np.pi, color=c, label=names.get(f, f), **style)
    if p1d.get("theory") is not None:
        sel = (k > 0) & (k <= k_max)
        ax.plot(
            k[sel],
            k[sel] * np.asarray(p1d["theory"])[sel] / np.pi,
            color=FG,
            ls="--",
            lw=2.2,
            zorder=12,
            label="expectation (exact, this lattice)",
        )
    if each:
        ax.plot([], [], color=DIM, lw=1.2, alpha=0.5, label=_each_label(each_label, np.shape(p1d["p1d_each"])[0]))
    _draw_p1d_reference(ax, reference, kms_per_cMpc=kms_per_cMpc, unit=unit)
    prs = _kp1d_frame(
        ax,
        k_max=k_max,
        unit=unit,
        k=k,
        k_limits=k_limits,
        ylim=ylim,
        bao_k=bao_k,
        bao_label=bao_label,
        delta_v=delta_v,
        line_ids=line_ids,
        n_harmonics=n_harmonics,
        kms_per_cMpc=kms_per_cMpc,
    )
    leg = _legend(ax, loc="lower right", ncol=2 if by_z is not None else 1, fontsize=FONT_MIN["legend"], framealpha=0.9)
    if prs is not None:
        ax.add_artist(leg)
        _pair_key_below(ax, prs)
    return fig, ax


# --------------------------------------------------------------------------- k P1D / pi by order and term (notebook 04, E1, E2)
def _kp1d_frame(
    ax,
    *,
    k_max: float,
    unit: str,
    k,
    k_limits=None,
    ylim=None,
    bao_k=None,
    bao_label: str | None = None,
    delta_v=None,
    line_ids=None,
    n_harmonics: int | None = None,
    kms_per_cMpc: float | None = None,
    y_scale: str = "log",
    linthresh: float | None = None,
):
    """The axes of a k P1D / pi figure (``plot_p1d_reference`` and the figures by order and term): linear k from 0 to
    ``k_max``, logarithmic y (``ylim``: its range, None: matplotlib's; ``y_scale="symlog"``: symmetric logarithmic,
    linear within +- ``linthresh``, with a line at 0), the labels, the range of the line of sight shaded
    outside (``k_limits``), the BAO maxima (``bao_k``, one legend entry ``bao_label``), the imprint of every pair of the
    lines ``line_ids`` with offsets ``delta_v`` [km/s] (the modes ``k`` give the period) and the top axis in the other
    unit (``kms_per_cMpc``). Returns the pairs drawn (for ``_pair_key_below``), or None without ``delta_v``."""
    ax.set(
        xlim=(0.0, k_max),
        xlabel=r"$k_\parallel$ [s km$^{-1}$]" if unit == "km/s" else r"$k_\parallel$ [cMpc$^{-1}$]",
        ylabel=r"$k_\parallel P_{\rm 1D}(k_\parallel) / \pi$",
    )
    _check_option("y_scale", y_scale, ("log", "symlog"))
    if y_scale == "symlog":
        lt = float(linthresh)
        ax.set_yscale("symlog", linthresh=lt, linscale=1.0)
        ax.axhline(0.0, color=DIM, lw=0.8, zorder=1)
        fmt = ax.yaxis.get_major_formatter()  # the numbers at +- linthresh would crowd the 0: left out
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y, pos: "" if 0 < abs(y) <= 1.01 * lt else fmt(y, pos)))
    else:
        ax.set_yscale("log")
    if ylim is not None:
        ax.set_ylim(*ylim)
    if k_limits is not None:
        lo, hi = (float(x) for x in k_limits)
        _shade_outside(ax, lo, hi, span=(0.0, k_max), labels=(r"$k_{\min} = 2\pi/v_{\rm per}$", r"$k_{\max} = \pi/dv$"))
    _bao_lines(ax, bao_k, bao_label)
    prs = None
    if delta_v is not None:
        prs = _axis_pairs(delta_v, line_ids, k, unit=unit, kms_per_cMpc=kms_per_cMpc)
        _imprint_lines(ax, prs, "p1d", n_harmonics=n_harmonics)
    if kms_per_cMpc is not None:
        if unit == "km/s":
            comoving_axis(ax, kms_per_cMpc, "k", label=r"$k_\parallel$ [cMpc$^{-1}$]")
        else:
            velocity_axis(ax, kms_per_cMpc, "k", label=r"$k_\parallel$ [s km$^{-1}$]")
    return prs


def _zero_floor() -> float:
    """The relative size below which an order or a term is zero to rounding: max(1e-12, the precision's eps)."""
    from skewerjax.config import eps

    return max(1e-12, float(eps()))


def _signed_kp1d(ax, x, y, e, color, *, marker: str = "o", each=None, zorder: float = 5, signed: bool = False):
    """A curve that may change sign on a logarithmic axis: |y| as a thin line through every point, the points filled
    where y > 0 and open where y < 0, with the error bars ``e`` (none if all NaN), every realisation ``each`` (n, N) as
    a faint line of |y|; small points on more than ``_DENSE_MODES`` points (the native modes). ``signed`` (a symlog
    axis): y itself, every point filled. Returns a legend handle."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    a = y if signed else np.abs(y)
    dense = x.size > _DENSE_MODES
    if each is not None:
        for yy in each:
            ax.plot(x, yy if signed else np.abs(yy), color=color, **_EACH)
    ax.plot(x, a, color=color, lw=0.6 if dense else 1.0, zorder=zorder)
    e = None if e is None or np.all(~np.isfinite(e)) else np.asarray(e, dtype=float)
    size = (
        dict(ms=_MS_DENSE, mew=0.8, capsize=0.0, elinewidth=0.6)
        if dense
        else dict(ms=_MS_SMALL, mew=1.2, capsize=2.0, elinewidth=1.2)
    )
    groups = ((np.isfinite(y), color),) if signed else ((y > 0, color), (y < 0, "none"))
    for sel, mfc in groups:
        if sel.any():
            ax.errorbar(
                x[sel],
                a[sel],
                None if e is None else e[sel],
                fmt=marker,
                ls="none",
                color=color,
                mec=color,
                mfc=mfc,
                zorder=zorder + 0.5,
                **size,
            )
    return mpl.lines.Line2D([], [], color=color, marker=marker, ms=6, lw=1.0)


def _signed_total(ax, x, y, *, signed: bool = False, **kw):
    """A total that may change sign on a logarithmic axis: |y|, solid where y > 0, dashed where y < 0; ``signed`` (a
    symlog axis): y itself, solid."""
    y = np.asarray(y, dtype=float)
    if signed:
        ax.plot(x, y, **kw)
        return
    ax.plot(x, np.where(y > 0, y, np.nan), **kw)
    ax.plot(x, np.where(y < 0, -y, np.nan), **{**kw, "ls": "--"})


def _kp1d_ylim(values, x, k_max: float, reference=None, ku: float = 1.0, decades: float = 5.0):
    """The y range of k P1D / pi figures: every |value| (arrays on the points ``x``) with 0 < x <= ``k_max`` and the
    reference (``P1D_DESI_DR1`` or one measurement, k -> ``ku`` k), at most ``decades`` below the largest, with a margin."""
    x = np.asarray(x, dtype=float)
    sel = (x > 0) & (x <= k_max)
    v = [np.abs(np.asarray(y, dtype=float))[..., sel].ravel() for y in values]
    if reference is not None:
        for rf in reference.values() if "k" not in reference else [reference]:
            k = ku * np.asarray(rf["k"], dtype=float)
            v.append(np.asarray(rf["kP_pi"], dtype=float)[k <= k_max])
    v = np.concatenate(v) if v else np.ones(1)
    v = v[np.isfinite(v) & (v > 0)]
    if not v.size:
        return None
    hi = float(v.max())
    lo = max(float(v.min()), hi * 10.0 ** (-float(decades)))
    return lo / 1.5, hi * 1.5


def _kp1d_symlog(values, x, k_max: float, reference=None, ku: float = 1.0, *, ylim=None, linthresh=None, frac: float = 1e-5):
    """The y range and the linear threshold of a symlog k P1D / pi figure: the range of every signed value (arrays on
    the points ``x``, 0 < x <= ``k_max``) and of the reference (k -> ``ku`` k) with a margin, 0 included, or ``ylim``;
    ``linthresh`` default ``frac`` times the largest |y| of the range (so that figures with one ``ylim`` share it; 1e-5:
    the five decades of the logarithmic figures). Returns (ylim, linthresh)."""
    if ylim is None:
        x = np.asarray(x, dtype=float)
        sel = (x > 0) & (x <= k_max)
        v = [np.asarray(y, dtype=float)[..., sel].ravel() for y in values]
        if reference is not None:
            for rf in reference.values() if "k" not in reference else [reference]:
                k = ku * np.asarray(rf["k"], dtype=float)
                v.append(np.asarray(rf["kP_pi"], dtype=float)[k <= k_max])
        v = np.concatenate(v) if v else np.ones(1)
        v = v[np.isfinite(v)]
        lo, hi = (float(v.min()), float(v.max())) if v.size else (0.0, 1.0)
        ylim = (min(0.0, 2.0 * lo), max(0.0, 2.0 * hi))  # a factor 2: a third of a decade of margin
    top = max(abs(float(ylim[0])), abs(float(ylim[1]))) or 1.0
    return tuple(float(y) for y in ylim), float(linthresh) if linthresh is not None else float(frac) * top


def _kp1d_legend(ax, handles, loc: str, fontsize: float = FONT_MIN["legend"]):
    """The legend of a k P1D / pi figure by order or term at ``fontsize`` [pt]: inside the panel at ``loc`` in two
    columns, or "outside", a legend of the figure below the panel (and the key of the pairs), the constrained layout
    making room for it: in three columns, or fewer when they would be wider than the figure."""
    if loc != "outside":
        return _legend(ax, handles=handles, loc=loc, ncol=2, fontsize=fontsize, framealpha=0.9)
    fig = ax.figure
    r = fig.canvas.get_renderer()
    for ncol in (3, 2, 1):
        leg = _legend(fig, handles=handles, loc="outside lower center", ncol=ncol, fontsize=fontsize)
        if ncol == 1 or leg.get_window_extent(r).width <= 0.98 * fig.bbox.width:
            return leg
        leg.remove()


_SIGN_LABEL = r"open, dashed: $< 0$ ($|\,\cdot\,|$ drawn)"


def _kp1d_setup(stats, reference, k_max, k_limits, kms_per_cMpc, unit):
    """The ensemble, the factor u of the reference's k (1 on an axis in s/km) and the right end of the k axis (default
    1.6 times the largest reference k, else k_max of ``k_limits``, else the last mode) of the figures by order and term."""
    _check_option("unit", unit, ("km/s", "cMpc"))
    if unit == "cMpc" and kms_per_cMpc is None and reference is not None:
        raise ValueError("unit='cMpc' needs kms_per_cMpc (u) to draw the reference.")
    ens = _as_ensemble(stats)
    ku = float(kms_per_cMpc) if unit == "cMpc" else 1.0
    if k_max is None:
        if reference is not None:
            k_max = 1.6 * max(ku * np.max(rf["k"]) for rf in (reference.values() if "k" not in reference else [reference]))
        elif k_limits is not None:
            k_max = float(k_limits[1])
        else:
            k_max = float(np.max(ens["k"]))
    return ens, ku, float(k_max)


def plot_p1d_orders_reference(
    stats,
    reference=None,
    *,
    orders=None,
    k_max: float | None = None,
    k_edges=None,
    k_limits=None,
    x_bin: str = "weighted",
    each: bool = True,
    kms_per_cMpc: float | None = None,
    unit: str = "km/s",
    each_label: str | None = None,
    bao_k=None,
    bao_label: str = "BAO maxima (3D, reference)",
    show_bao: bool = True,
    delta_v=None,
    line_ids=None,
    n_harmonics: int | None = None,
    show_imprints: bool = True,
    ylim=None,
    decades: float = 5.0,
    figsize=(12, 10),
    y_scale: str = "log",
    linthresh: float | None = None,
    linthresh_frac: float | None = None,
    legend_loc: str | None = None,
    label_fontsize: float = 26,
    tick_fontsize: float = 21,
    legend_fontsize: float = 18,
    annotation_fontsize: float = 18,
    rotate_ticks: float = 30.0,
    order2_terms: bool = False,
):
    """P1D of a composite overflux split by order |A| + |B| in the format of ``plot_p1d_reference`` (notebook 04, E1):
    k P1D(k) / pi against linear k from 0 to ``k_max``, logarithmic y, one panel. Every order (default those that do not
    vanish to rounding at k > 0, without order 0, which lives at k = 0) in its colour and marker (``ORDER_COLORS``, ``ORDER_MARKERS``), the mean
    over the realisations with the error of the mean as points joined by a thin line, every realisation faint
    (``each``, when there are several); an order may be negative (the cross terms): |k P / pi| is drawn, the points
    filled where it is positive and open where negative. The total, thick, in the foreground colour. The reference
    (optional, ``reference``: one measurement or {z: measurement}, ``reference_data.P1D_DESI_DR1``) as in
    ``plot_p1d_reference``.

    stats : ``skewerjax_stats.ensemble_1d`` (or one ``OverfluxStatistics1D``); k_edges : None (the native modes, default)
    or display bins; k_limits, x_bin, kms_per_cMpc, unit, each_label, bao_k, bao_label, delta_v, line_ids,
    n_harmonics, show_bao, show_imprints : as ``plot_p1d_reference``. k_max : default 1.6 times the largest reference k
    (without a reference: k_max of ``k_limits``). ylim : the y range (e.g. that of another figure, to compare them;
    None: every value drawn, at most ``decades`` below the largest, ``_kp1d_ylim``).

    y_scale : "log" (default: |k P / pi|, the negative values as open points and dashed totals) or "symlog" (the signed
    values themselves, every point filled, a line at 0: for orders and terms that are negative), linear within +-
    ``linthresh`` (default ``linthresh_frac`` times the largest |y| of the y range, ``linthresh_frac`` default
    10^-``decades``: the depth of the logarithmic figure; with one ``ylim`` the figures share it; ``_kp1d_symlog``).
    legend_loc : where the legend goes, a matplotlib ``loc`` or "outside" (below the panel, three columns;
    default "lower right" on a log axis, "outside" on a symlog one, whose values fill the panel on both sides of 0).
    Text, sized for slides [pt]: ``label_fontsize`` the axis labels, ``tick_fontsize`` their
    numbers, ``legend_fontsize`` the legends (their titles and the key of the pairs too), ``annotation_fontsize`` the
    texts on the panel (the labels of the shaded bands); long tick numbers of the horizontal axes tilted by
    ``rotate_ticks`` [deg] (0: never; ``_axes_text_sizes``).

    order2_terms : also the terms of order 2 between the lines, each on its own (``_o2_terms``): every auto, A x A
    (e.g. Lyα auto, Si III auto), and every cross, A x B (Lyα × Si III), named by ``line_ids``, as the orders (mean,
    error, signed as ``y_scale``), in colours the orders drawn do not use, with their own markers. Order 2 is their sum
    and the term of the mean, 𝒞 x A B (not drawn).
    Returns (fig, ax)."""
    _check_option("y_scale", y_scale, ("log", "symlog"))
    sym = y_scale == "symlog"
    ens, ku, k_max = _kp1d_setup(stats, reference, k_max, k_limits, kms_per_cMpc, unit)
    bao_k = bao_k if show_bao else None
    delta_v = delta_v if show_imprints else None
    x, edges = _display_axis(ens, "P", None, 1, k_edges)
    xc, tot, _ = _display_binned(x, ens["P_total_each"], edges, x_bin=x_bin)
    _, by_order, by_order_e, by_order_b = _display_binned(x, ens["P_order_each"], edges, per_box=True, x_bin=x_bin)
    w = xc / np.pi
    scale = float(np.max(np.abs(tot))) or 1.0
    if orders is None:  # without order 0 (k = 0 only) and the orders that vanish to rounding
        orders = [n for n in range(1, by_order.shape[0]) if np.max(np.abs(by_order[n])) > _zero_floor() * scale]
    show_each = each and by_order_b.shape[0] > 1
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    handles = []
    for n in orders:
        c = ORDER_COLORS[n % len(ORDER_COLORS)]
        mk = ORDER_MARKERS[n % len(ORDER_MARKERS)]
        h = _signed_kp1d(
            ax, xc, w * by_order[n], w * by_order_e[n], c, marker=mk, each=w * by_order_b[:, n] if show_each else None, signed=sym
        )
        h.set_label(rf"$\mathcal{{O}}({n})$")
        handles.append(h)
    o2_vals = []
    if order2_terms:  # the autos and crosses of order 2, each on its own
        terms_each = np.asarray(ens["P_terms_each"])
        used = [ORDER_COLORS[n % len(ORDER_COLORS)] for n in orders]
        for t in _o2_terms(ens["pairs"], ens["pair_orders"], line_ids, used):
            _, y, e, _b = _display_binned(x, terms_each[:, t["rows"]].sum(1), edges, per_box=True, x_bin=x_bin)
            h = _signed_kp1d(ax, xc, w * y, w * e, t["color"], marker=t["marker"], signed=sym, zorder=5.5)
            h.set_label(t["label"])
            handles.append(h)
            o2_vals.append(w * y)
    ax.plot(xc, w * tot, color=FG, lw=3.0, alpha=0.6, zorder=3)
    handles.append(mpl.lines.Line2D([], [], color=FG, lw=3.0, alpha=0.6, label="total"))
    if not sym:  # on a symlog axis the sign is the side of 0
        handles.append(
            mpl.lines.Line2D([], [], color=PALETTE["grey"], marker="o", mfc="none", ls="--", lw=1.0, label=_SIGN_LABEL)
        )
    if show_each:
        handles.append(mpl.lines.Line2D([], [], color=DIM, lw=1.2, alpha=0.5, label=_each_label(each_label, by_order_b.shape[0])))
    if reference is not None:
        h = _draw_p1d_reference(ax, reference, kms_per_cMpc=kms_per_cMpc, unit=unit)
        if h is not None:
            handles.append(h)
    if sym:
        ylim, linthresh = _kp1d_symlog(
            [w * by_order[orders], w * tot, *o2_vals],
            xc,
            k_max,
            reference,
            ku,
            ylim=ylim,
            linthresh=linthresh,
            frac=10.0 ** -float(decades) if linthresh_frac is None else linthresh_frac,
        )
    elif ylim is None:
        ylim = _kp1d_ylim([w * by_order[orders], w * tot, *o2_vals], xc, k_max, reference, ku, decades)
    prs = _kp1d_frame(
        ax,
        k_max=k_max,
        unit=unit,
        k=ens["k"],
        k_limits=k_limits,
        ylim=ylim,
        bao_k=bao_k,
        bao_label=bao_label,
        delta_v=delta_v,
        line_ids=line_ids,
        n_harmonics=n_harmonics,
        kms_per_cMpc=kms_per_cMpc,
        y_scale=y_scale,
        linthresh=linthresh,
    )
    handles += [h for h in ax.get_lines() if h.get_label() == bao_label][:1]
    leg = _kp1d_legend(ax, handles, legend_loc or ("outside" if sym else "lower right"), legend_fontsize)
    if prs is not None:
        if leg.axes is ax:  # kept beside the key of the pairs, the axes' legend from now on
            ax.add_artist(leg)
        _pair_key_below(ax, prs)
    _axes_text_sizes(
        ax,
        label=label_fontsize,
        tick=tick_fontsize,
        legend=legend_fontsize,
        annotation=annotation_fontsize,
        rotate=rotate_ticks,
    )
    return fig, ax


def plot_p1d_terms_reference(
    stats,
    reference=None,
    *,
    orders=None,
    max_terms: int | None = 6,
    terms=None,
    line_ids=None,
    k_max: float | None = None,
    k_edges=None,
    k_limits=None,
    x_bin: str = "weighted",
    each: bool = True,
    kms_per_cMpc: float | None = None,
    unit: str = "km/s",
    each_label: str | None = None,
    bao_k=None,
    bao_label: str = "BAO maxima (3D, reference)",
    show_bao: bool = True,
    delta_v=None,
    n_harmonics: int | None = None,
    show_imprints: bool = True,
    ylim=None,
    decades: float = 5.0,
    figsize=(12, 10),
    y_scale: str = "log",
    linthresh: float | None = None,
    linthresh_frac: float | None = None,
    legend_loc: str | None = None,
    label_fontsize: float = 26,
    tick_fontsize: float = 21,
    legend_fontsize: float = 18,
    annotation_fontsize: float = 18,
    rotate_ticks: float = 30.0,
):
    """P1D of the total overflux, each order term by term, in the format of ``plot_p1d_reference`` and
    ``plot_p1d_orders_reference`` (notebook 04, E2): one figure per order (default those that do not vanish at k > 0,
    without order 0), each a single panel of k P1D(k) / pi against linear k, logarithmic y, all of the same size
    (``figsize``), k range (0, ``k_max``) and y range (``ylim``; None: the same for every figure, from every term and
    total of every order drawn, at most ``decades`` below the largest), so that they compare at a glance. In each, the
    pairs of terms A–B of the order (``max_terms``, ``terms``: the selection of ``plot_terms_by_order``; the others summed
    into one grey curve, "other terms (n)"), signed as in ``plot_p1d_orders_reference`` (filled > 0, open < 0), and the
    order's total, thick (solid > 0, dashed < 0); the numbering of the lines ``line_ids`` as the legend's title. The
    reference (optional), the BAO maxima and the imprints of the pairs as ``plot_p1d_orders_reference``.

    y_scale : "log" (default: |k P / pi|, the negative values as open points and dashed totals) or "symlog" (the signed
    values themselves, every point filled, a line at 0: for orders and terms that are negative), linear within +-
    ``linthresh`` (default ``linthresh_frac`` times the largest |y| of the y range, ``linthresh_frac`` default
    10^-``decades``: the depth of the logarithmic figure; with one ``ylim`` the figures share it; ``_kp1d_symlog``).
    legend_loc : where the legend goes, a matplotlib ``loc`` or "outside" (below the panel, three columns;
    default "lower right" on a log axis, "outside" on a symlog one, whose values fill the panel on both sides of 0).
    Text, sized for slides [pt]: ``label_fontsize`` the axis labels, ``tick_fontsize`` their
    numbers, ``legend_fontsize`` the legends (their titles and the key of the pairs too), ``annotation_fontsize`` the
    texts on the panel (the labels of the shaded bands); long tick numbers of the horizontal axes tilted by
    ``rotate_ticks`` [deg] (0: never; ``_axes_text_sizes``).

    Returns (figs, axs): lists, one figure (its label, ``fig.get_label()``: "order2", ...) and one Axes per order."""
    _check_option("y_scale", y_scale, ("log", "symlog"))
    sym = y_scale == "symlog"
    ens, ku, k_max = _kp1d_setup(stats, reference, k_max, k_limits, kms_per_cMpc, unit)
    bao_k = bao_k if show_bao else None
    delta_v = delta_v if show_imprints else None
    x, edges = _display_axis(ens, "P", None, 1, k_edges)
    xc, by_order, _ = _display_binned(x, ens["P_order_each"], edges, x_bin=x_bin)
    w = xc / np.pi
    scale = float(np.max(np.abs(by_order))) or 1.0
    if orders is None:  # those with a non-zero contribution, without order 0 (k = 0 only)
        orders = [n for n in range(1, by_order.shape[0]) if np.max(np.abs(by_order[n])) > _zero_floor() * scale]
    groups = _term_groups(ens, "P")
    terms_each = np.asarray(ens["P_terms_each"])
    drawn = {}
    for n in orders:
        shown, rest = _order_terms(ens, "P", groups, n, x, edges, x_bin, scale, max_terms, terms, floor=_zero_floor())
        other = None
        if rest:
            idx = [j for c in rest for j in c[1]]
            _, y, e, b = _display_binned(x, terms_each[:, idx].sum(1), edges, per_box=True, x_bin=x_bin)
            other = (y, e, b, len(rest))
        drawn[n] = (shown, other)
    vals = [w * by_order[orders]] + [w * c[2] for n in orders for c in drawn[n][0]]
    vals += [w * drawn[n][1][0] for n in orders if drawn[n][1] is not None]
    if sym:  # one range and one threshold for every figure
        ylim, linthresh = _kp1d_symlog(
            vals,
            xc,
            k_max,
            reference,
            ku,
            ylim=ylim,
            linthresh=linthresh,
            frac=10.0 ** -float(decades) if linthresh_frac is None else linthresh_frac,
        )
    elif ylim is None:  # one range for every figure
        ylim = _kp1d_ylim(vals, xc, k_max, reference, ku, decades)
    title = None if line_ids is None else "lines: " + ", ".join(f"{j + 1} = {nm}" for j, nm in enumerate(line_names(line_ids)))
    figs, axs = [], []
    for n in orders:
        shown, other = drawn[n]
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        fig.set_label(f"order{n}")
        handles = []
        for i, (key, _idx, y, e, b) in enumerate(shown):
            c = PALETTE_CYCLE[i % len(PALETTE_CYCLE)]
            mk = _MARKER_CYCLE[(i // len(PALETTE_CYCLE)) % len(_MARKER_CYCLE)]
            h = _signed_kp1d(ax, xc, w * y, w * e, c, marker=mk, each=w * b if each and b.shape[0] > 1 else None, signed=sym)
            h.set_label(_pair_label(key))
            handles.append(h)
        if other is not None:
            y, e, b, n_rest = other
            h = _signed_kp1d(ax, xc, w * y, w * e, PALETTE["grey"], marker="s", zorder=4, signed=sym)
            h.set_label(f"other terms ({n_rest})")
            handles.append(h)
        style = dict(color=FG, lw=3.0, alpha=0.6, zorder=3)
        _signed_total(ax, xc, w * by_order[n], signed=sym, **style)
        handles.append(mpl.lines.Line2D([], [], label=rf"$\mathcal{{O}}({n})$ total", **style))
        if not sym:  # on a symlog axis the sign is the side of 0
            handles.append(
                mpl.lines.Line2D([], [], color=PALETTE["grey"], marker="o", mfc="none", ls="--", lw=1.0, label=_SIGN_LABEL)
            )
        if each and np.shape(ens["P_order_each"])[0] > 1:
            handles.append(
                mpl.lines.Line2D(
                    [], [], color=DIM, lw=1.2, alpha=0.5, label=_each_label(each_label, np.shape(ens["P_order_each"])[0])
                )
            )
        if reference is not None:
            h = _draw_p1d_reference(ax, reference, kms_per_cMpc=kms_per_cMpc, unit=unit)
            if h is not None:
                handles.append(h)
        prs = _kp1d_frame(
            ax,
            k_max=k_max,
            unit=unit,
            k=ens["k"],
            k_limits=k_limits,
            ylim=ylim,
            bao_k=bao_k,
            bao_label=bao_label,
            delta_v=delta_v,
            line_ids=line_ids,
            n_harmonics=n_harmonics,
            kms_per_cMpc=kms_per_cMpc,
            y_scale=y_scale,
            linthresh=linthresh,
        )
        handles += [h for h in ax.get_lines() if h.get_label() == bao_label][:1]
        leg = _kp1d_legend(ax, handles, legend_loc or ("outside" if sym else "lower right"), legend_fontsize)
        if title is not None:
            leg.set_title(title, prop=dict(size=FONT_MIN["legend"]))
        if prs is not None:
            if leg.axes is ax:  # kept beside the key of the pairs, the axes' legend from now on
                ax.add_artist(leg)
            _pair_key_below(ax, prs)
        _axes_text_sizes(
            ax,
            label=label_fontsize,
            tick=tick_fontsize,
            legend=legend_fontsize,
            annotation=annotation_fontsize,
            rotate=rotate_ticks,
        )
        figs.append(fig)
        axs.append(ax)
    return figs, axs


def plot_dag(highlight=(), **kw):
    """The dependency graph of this repository's ingredients on top of SkewerJAX-core's (``dag.STATS_DAG``; the keys of
    ``highlight`` are those of ``STATS_DAG.nodes``): ``skewerjax.utils.plotting.plot_dag`` with that specification."""
    from skewerjax.utils.plotting import plot_dag as _plot_dag

    from skewerjax_stats.dag import STATS_DAG

    return _plot_dag(highlight, spec=kw.pop("spec", STATS_DAG), **kw)
