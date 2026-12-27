r"""The correlation functions of pairs of lines at their true separation in a periodic box, and the check of where the box
puts them (opt-in; ``docs/line_lags.md``, notebook 05).

**The problem.** On a skewer of period V a separation is defined modulo V only, and xi of one field obeys xi(r) = xi(-r) =
xi(V - r). Two lines whose offsets differ by D = Delta_j - Delta_i therefore give *two* peaks in xi of the total, at D mod V
and at its mirror, and a lag axis that stops at V / 2 shows the folded one alone, |D - V round(D / V)| (``fold_periodic``):
the wrong separation for D > V / 2. No other shift of tau avoids it: two points of a circle of length V are never more
than V / 2 apart.

**The solution.** tau, the offsets of the lines and the spectra stay as they are. The cross-correlation of two lines with
*signed* lags has one peak per period, at D mod V, so each pair is read on its own period of lags, centred on its true
separation,

    r in [D - V / 2, D + V / 2),      xi_true(r) = xi(r mod V):

only the periodic image of each native lag is chosen (``true_lags``); nothing is interpolated, and ``folded_lags`` gives
the periodic array back exactly. It works for any D, also beyond V. In 3D the same holds along the line of sight, with
r = sqrt(r_perp^2 + r_par^2) and mu = |r_par| / r of the *true* r_par, the transverse separations being those of the
nearest image. What lies farther than V / 2 from the peak of a pair is not measurable in the box, and is left out.

**The sign.** xi_AB(r) = <A(x) B(x + r)> (``fourier``) and every line j is evaluated at v + Delta_j on the axis of the
reference line (core's ``line_frame="reference"``): the gas at v absorbs in line j at v - Delta_j, so xi_AB peaks at
r = Delta_A - Delta_B. Here the pairs are (i, j), i before j in the bundle, as <j(x) i(x + r)>, at D = Delta_j - Delta_i
(the two exchanged where that is negative, so that D >= 0).

**The total.** The autos and the crosses, each on its own lags, add up to the *order 2* of the total overflux (F_j = delta_j
/ (1 + C), ``decomposition``), on lags that reach past V / 2. It is not the total: the terms of order n > 2 involve
several separations at once and have no period of their own; they stay on the periodic lags (``rest``), and in a
simulation they are not negligible (``docs/line_lags.md``).

**The power spectra** do not change: at the modes of the box, k = 2 pi m / V, exp(i k D) = exp(i k (D mod V)). Only what is
read against a separation does.
"""

from __future__ import annotations

import warnings
from itertools import combinations

import jax.numpy as jnp
import numpy as np

from skewerjax_stats.binning import bin_index
from skewerjax_stats.decomposition import _lattice_fft
from skewerjax_stats.grid3d import GridStatistics3D
from skewerjax_stats.mesh import lattice_only
from skewerjax_stats.orders import _C_rows

LAG_MODES = ("folded", "true")  # the lags of a pair of lines: the nearest periodic image, or its own period
MIN_GAP = 300.0  # [km/s] two peaks of the total closer than this overlap (``check_line_separations``)


class LineSeparationWarning(UserWarning):
    """The periodic box shows a pair of lines at a separation that is not its own (``check_line_separations``)."""


def fold_periodic(x, period: float):
    """Separations folded into [0, period / 2]: x -> min(x mod P, P - x mod P), P = ``period`` (a separation and its
    periodic images are one separation: a line-of-sight lag beyond half the period re-enters closer to 0)."""
    m = np.mod(np.asarray(x, dtype=float), float(period))
    return np.minimum(m, float(period) - m)


# --------------------------------------------------------------------------- one signed cross on its own period of lags
def pair_window(separation: float, dv: float, n: int):
    """The native lags of the period centred on ``separation`` (the unit of ``dv``; any sign, any size): the integers j of
    the lags j dv, (n,), from round(D / dv) - n // 2, and the index of each in a centred periodic array of n lags."""
    j = int(round(float(separation) / float(dv))) + np.arange(n) - n // 2
    return j, (j + n // 2) % n


def true_lags(xi, separation: float, dv: float):
    """A signed periodic cross-correlation on the period of lags centred on the true separation of its two lines.

    xi : (..., n) on the centred lags (j - n // 2) dv (``lag_axis``: the ``xi_terms`` of ``decompose_1d``, the last axis of
    ``OverfluxStatistics3D.xi3d_pair``); separation : Delta_A - Delta_B of xi_AB. Returns (lags (n,), xi (..., n)): the same
    values, each at the periodic image of its lag inside [D - V / 2, D + V / 2)."""
    xi = np.asarray(xi)
    j, idx = pair_window(separation, dv, xi.shape[-1])
    return j * float(dv), xi[..., idx]


def folded_lags(xi, separation: float, dv: float) -> np.ndarray:
    """The inverse of ``true_lags``: the periodic array on the centred lags."""
    xi = np.asarray(xi)
    out = np.empty_like(xi)
    out[..., pair_window(separation, dv, xi.shape[-1])[1]] = xi
    return out


# --------------------------------------------------------------------------- where the box puts the pairs of a bundle
def _offsets(delta_v, n_lines: int) -> np.ndarray:
    d = np.asarray(delta_v, dtype=float).ravel()
    if d.size != n_lines:
        raise ValueError(f"delta_v holds {d.size} offsets for {n_lines} lines.")
    return d


def _pairs(offsets) -> list:
    """[(i, j, D)], D = Delta_j - Delta_i >= 0 (i and j exchanged where it is negative), over the pairs of lines."""
    out = []
    for i, j in combinations(range(len(offsets)), 2):
        D = float(offsets[j] - offsets[i])
        out.append((i, j, D) if D >= 0 else (j, i, -D))
    return out


def check_line_separations(line_ids, delta_v, period: float, *, min_gap: float = MIN_GAP, unit: str = "km/s", warn=True) -> dict:
    """Where a periodic box of period ``period`` shows the peaks of the pairs of lines in xi of the total, and a
    ``LineSeparationWarning`` for each of these, naming the pairs:

    * "folded": a separation D > period / 2; up to half the period the total has that peak at the folded position;
    * "mixed": such pairs together with pairs of D < period / 2; no single range of lags of the total is right for all;
    * "beyond": D > period; the peak is not at D even on lags up to the period;
    * "overlap": two folded positions, or one and r = 0, closer than ``min_gap``, because of the folding (at least one of the
      pairs is folded): the peaks overlap in the total, and lines that are far apart absorb together, which also enters
      the higher orders of P1D and P3D of the total.

    line_ids : the N lines; delta_v : their offsets from the reference (``LineBundle.delta_v``); period, min_gap : in the
    unit of delta_v (``unit``: of the messages). warn=False: the result only. Returns dict(pairs [dict(i, j, ids, separation,
    folded, wraps (separation > period / 2))], flags (tuple of the names above), messages (list of str), note (one line for a
    figure, "" without flags), table (str))."""
    ids, P = [str(x) for x in line_ids], float(period)
    prs = [
        dict(i=i, j=j, ids=(ids[i], ids[j]), separation=D, folded=float(fold_periodic(D, P)), wraps=D > 0.5 * P)
        for i, j, D in _pairs(_offsets(delta_v, len(ids)))
    ]
    name = lambda p: f"{p['ids'][0]} x {p['ids'][1]}"
    wraps, inside = [p for p in prs if p["wraps"]], [p for p in prs if not p["wraps"]]
    found = {}
    if wraps:
        rows = "; ".join(f"{name(p)}: {p['separation']:.0f} {unit}, shown at {p['folded']:.0f}" for p in wraps)
        found["folded"] = (
            f"separations beyond half the period of the box ({0.5 * P:.0f} {unit}): in xi of the total their peaks are NOT at "
            f"the separation of the lines on lags up to half the period. {rows}."
        )
        if inside:
            found["mixed"] = (
                f"pairs on both sides of half the period: no single range of lags of xi of the total is right for all of them. "
                f"Below: {', '.join(map(name, inside))}; beyond: {', '.join(map(name, wraps))}."
            )
    far = [p for p in prs if p["separation"] > P]
    if far:
        rows = "; ".join(f"{name(p)}: {p['separation']:.0f} {unit}" for p in far)
        found["beyond"] = (
            f"separations beyond the whole period ({P:.0f} {unit}): xi of the total has no peak at them on any lag up to the "
            f"period. {rows}."
        )
    close = [f"{name(p)} and r = 0 ({p['folded']:.0f} {unit} apart)" for p in wraps if p["folded"] < min_gap]
    for p, q in combinations(prs, 2):
        gap = abs(p["folded"] - q["folded"])
        if (p["wraps"] or q["wraps"]) and gap < min_gap:
            close.append(f"{name(p)} and {name(q)} ({gap:.0f} {unit} apart)")
    if close:
        found["overlap"] = (
            f"peaks closer than {min_gap:.0f} {unit} in xi of the total because of the folding: {'; '.join(close)}. The peaks overlap, "
            "and lines that are far apart absorb together, which also enters the higher orders of P1D and P3D of the total."
        )
    messages = [f"[{k}] {m}" for k, m in found.items()]
    if warn:
        for m in messages:
            warnings.warn(m, LineSeparationWarning, stacklevel=2)
    w = max([len(name(p)) for p in prs] + [4])
    table = [f"{'pair':<{w}}  {f'true [{unit}]':>12}  {f'folded [{unit}]':>14}"]
    table += [f"{name(p):<{w}}  {p['separation']:12.1f}  {p['folded']:14.1f}{'  <- folded' if p['wraps'] else ''}" for p in prs]
    note = f"period {P:.0f} {unit}: {len(wraps)} of {len(prs)} pairs folded in the total" if wraps else ""
    note += "; peaks overlap" if close else ""
    return dict(pairs=prs, flags=tuple(found), messages=messages, note=note, table="\n".join(table))


# --------------------------------------------------------------------------- 1D
def line_xi1d(summary, delta_v, *, line_ids=None, min_gap: float = MIN_GAP, warn: bool = True) -> dict:
    """xi1D of every line and of every pair of lines at its true separation (module docstring), from the terms of the total
    overflux: no new transform, the values of ``summary`` on other lags.

    summary : ``decompose_1d`` (one set of skewers) or ``ensemble_1d``; delta_v : the offsets of its lines (``LineBundle.delta_v``)
    [km/s], in their order; line_ids : their names (default the labels of the summary), for ``check_line_separations``
    (``min_gap``, ``warn``). Returns dict of

    * ``lags`` (N,), ``autos`` (L, N): the autos (j, j) on the centred lags; ``total`` (N,): of the summary, on the same;
    * ``pairs`` [(i, j)], ``separations`` (n_pairs,) D >= 0, ``pair_lags`` (n_pairs, N), ``crosses`` (n_pairs, N): xi of each pair, one
      order, <j(v) i(v + r)>, on [D - V / 2, D + V / 2); ``crosses_err`` (n_pairs, N) for an ensemble;
    * ``order2_lags`` (M,), ``order2`` (M,): autos + both orders of every pair, each on its own lags (0 where a term is
      farther than V / 2 from its peak); symmetric in the lag;
    * ``rest`` (N,): the total minus those terms, on the periodic centred lags;
    * ``period``, ``line_ids``, ``check`` (``check_line_separations``)."""
    lags, terms = np.asarray(summary["lags"], dtype=float), np.asarray(summary["xi_terms"])
    prs, po = [tuple(p) for p in np.asarray(summary["pairs"]).tolist()], np.asarray(summary["pair_orders"])
    labels = [a for (a, b), n in zip(prs, po) if a == b and n == 2]  # the single lines, in their order
    row = {p: m for m, p in enumerate(prs)}
    n, dv = lags.size, float(lags[1] - lags[0])
    off = _offsets(delta_v, len(labels))
    ids = labels if line_ids is None else [str(x) for x in line_ids]
    check = check_line_separations(ids, off, n * dv, min_gap=min_gap, warn=warn)
    autos = np.stack([terms[row[(a, a)]] for a in labels])
    geometry = _pairs(off)
    err = np.asarray(summary["xi_terms_err"]) if "xi_terms_err" in summary else None

    shifted, crosses, errs, both = [], [], [], np.zeros(n)
    for i, j, D in geometry:
        r = row[(labels[j], labels[i])]
        x, y = true_lags(terms[r], D, dv)
        shifted.append(x)
        crosses.append(y)
        both += terms[r] + terms[row[(labels[i], labels[j])]]
        if err is not None:
            errs.append(true_lags(err[r], D, dv)[1])
    reach = n // 2 + max([int(round(D / dv)) for *_, D in geometry], default=0)
    order2 = np.zeros(2 * reach + 1)
    order2[reach - n // 2 : reach - n // 2 + n] += autos.sum(0)
    for (_, _, D), y in zip(geometry, crosses):
        j0 = pair_window(D, dv, n)[0]
        order2[reach + j0] += y
        order2[reach - j0] += y  # the other order, <i(v) j(v + r)> = the mirror image
    out = dict(
        lags=lags,
        autos=autos,
        total=np.asarray(summary["xi_total"]),
        pairs=[(i, j) for i, j, _ in geometry],
        separations=np.array([D for *_, D in geometry]),
        pair_lags=np.array(shifted).reshape(-1, n),
        crosses=np.array(crosses).reshape(-1, n),
        order2_lags=dv * np.arange(-reach, reach + 1),
        order2=order2,
        rest=np.asarray(summary["xi_total"]) - autos.sum(0) - both,
        period=n * dv,
        line_ids=ids,
        check=check,
    )
    if err is not None:
        out["crosses_err"] = np.array(errs).reshape(-1, n)
    return out


# --------------------------------------------------------------------------- 3D
def _transverse_groups(grid: GridStatistics3D):
    """The transverse separations (nearest image) of the lattice: (order (N_sk,), the skewer separations sorted by r_perp;
    starts, of each group of equal r_perp; r_perp (G,); multiplicity (G,))."""
    off = [d * np.minimum(np.arange(m), m - np.arange(m)) for m, d in ((grid.shape[0], grid.dx[0]), (grid.shape[2], grid.dx[2]))]
    r = np.hypot(off[0][:, None], off[1][None, :]).ravel()
    order = np.argsort(r, kind="stable")
    s = r[order]
    starts = np.flatnonzero(np.r_[True, np.diff(s) > 1e-9 * max(float(s[-1]), 1e-300)])
    return order, starts, s[starts], np.diff(np.r_[starts, s.size]).astype(float)


def continued_edges(edges, r_max: float) -> np.ndarray:
    """Bin edges continued with their last step until they reach ``r_max``."""
    e = np.asarray(edges, dtype=float)
    step = float(e[-1] - e[-2])
    m = max(0, int(np.ceil((float(r_max) - e[-1]) / step - 1e-9)))
    return np.r_[e, e[-1] + step * np.arange(1, m + 1)]


@lattice_only
def line_xi3d(
    delta_lines,
    C,
    grid: GridStatistics3D,
    dv: float,
    delta_v,
    *,
    line_ids=None,
    total=None,
    r_edges=None,
    min_gap: float = MIN_GAP,
    warn: bool = True,
) -> dict:
    """xi in 3D of every line and of every pair of lines at its true separation (module docstring), on a lattice of
    skewers: the (r_par, r_perp) map, xi in |r| and in the wedges of mu, with r and mu of the true r_par.

    Parameters
    ----------
    delta_lines : (L, N_sk, n_los) the overflux of every line, x-major; C : the correlator of the mean mode; grid : the
        ``GridStatistics3D`` of the lattice (``lattice_grid``); dv [km/s]: as ``decomposition.decompose_fields``.
    delta_v : the offsets of the lines (``LineBundle.delta_v``) [km/s]; line_ids : their names (default "1" .. "L").
    total : (N_sk, n_los), optional, the total overflux: gives the ``rest``.
    r_edges : the |r| bins of ``xi_iso`` and ``xi_mu`` [cMpc] (default those of the wedges of ``grid``, continued with their last
        step to the largest separation plus L / 2). The r_perp columns and the wedges are those of ``grid``; the r_par rows
        the native separations.
    min_gap, warn : of ``check_line_separations``.

    Returns
    -------
    dict of NumPy arrays; a term is an auto (j, j) or a pair (i, j), both orders added, averaged over the separations of
    a bin and over the two directions of the line of sight, i.e. what the term adds to xi of the total (as the terms of
    ``decompose_fields``: with every D = 0 the two agree):

    * ``terms`` [(i, j)], the L autos then the pairs, ``separations`` (n_terms,) [cMpc] (0 for the autos), ``separations_kms``;
    * ``rpar`` (n_rows,) = j L / n_los from 0, ``rperp`` (n_perp,), ``r_mu`` (n_mu, n_r), ``r_iso`` (n_r,): the mean over the
      separations of each bin; ``r_edges``, ``mu_edges``, ``rperp_edges``;
    * ``xi_map`` (n_terms, n_rows, n_perp), ``xi_mu`` (n_terms, n_mu, n_r), ``xi_iso`` (n_terms, n_r): NaN in every bin that is not
      covered completely, i.e. with separations farther than L / 2 from the peak of the term along the line of sight,
      or, for the wedges and ``xi_iso``, with r_perp beyond half the box (r (1 - mu_min^2)^(1/2) > L_perp / 2);
    * ``xi_map_order2`` (n_rows, n_perp), ``xi_mu_order2`` (n_mu, n_r), ``xi_iso_order2`` (n_r,): the sum of the terms, 0 for the
      separations farther than L / 2 from the peak of a term; NaN beyond the transverse coverage;
    * with ``total``: ``xi_map_rest``, ``xi_mu_rest``, ``xi_iso_rest``: the total minus those terms, in the ordinary periodic bins of
      ``grid`` (``GridStatistics3D.measure``);
    * ``kms_per_cMpc``, ``period`` [km/s], ``line_ids``, ``check``.

    Without the k = 0 mode, as every 3D statistic of ``grid``. Memory: L + 1 transforms of the lattice and a few real grids."""
    d = jnp.asarray(delta_lines)
    if not isinstance(grid, GridStatistics3D) or grid.los_axis != 1:
        raise ValueError("grid must be the GridStatistics3D of the lattice (lattice_grid: the line of sight along axis 1).")
    n_x, n_los, n_z = grid.shape
    if d.ndim != 3 or d.shape[1:] != (n_x * n_z, n_los):
        raise ValueError(f"delta_lines must be (N_lines, {n_x * n_z}, {n_los}) on this grid, got {d.shape}.")
    n_lines, n_sk = d.shape[:2]
    if not bool(jnp.all(jnp.isfinite(d))):
        raise ValueError("delta_lines has non-finite values: the lattice needs every skewer (drop or fix them first).")
    off = _offsets(delta_v, n_lines)
    ids = [str(m + 1) for m in range(n_lines)] if line_ids is None else [str(x) for x in line_ids]
    period, dy = n_los * float(dv), float(grid.dx[1])
    u = float(dv) / dy  # [km/s per cMpc]
    check = check_line_separations(ids, off, period, min_gap=min_gap, warn=warn)
    w = 1.0 / (1.0 + _C_rows(C, (n_sk, n_los), d.dtype))
    F = [_lattice_fft(w * x, n_x, n_z) for x in d]
    pref = grid.dV / grid.N
    geometry = [(j, j, 0.0) for j in range(n_lines)] + _pairs(off)

    # ---- the bins, over the groups of equal r_perp and the rows m = |r_par| / dy = 0, 1, ...
    order, starts, rp, mult = _transverse_groups(grid)
    centre = [int(round(D / float(dv))) for *_, D in geometry]
    half = n_los // 2
    reach = max(centre) + half
    e_r = continued_edges(grid.r_mu_edges, reach * dy) if r_edges is None else np.asarray(r_edges, dtype=float)
    e_mu, e_p = grid.xi_mu_edges, grid.rperp_edges
    n_mu, n_r, n_p = e_mu.size - 1, e_r.size - 1, e_p.size - 1
    n_rows = max(reach, int(np.ceil(e_r[-1] / dy))) + 1
    m = np.arange(n_rows)
    rpar = m * dy
    R = np.hypot(rp[:, None], rpar[None])
    M = np.divide(rpar[None], R, out=np.zeros_like(R), where=R > 0)
    b_r, b_mu, b_p = bin_index(R, e_r), bin_index(M, e_mu), bin_index(rp, e_p)
    idx = {
        "map": np.where(b_p[:, None] >= 0, b_p[:, None] + n_p * m[None], -1),
        "mu": np.where((R > 0) & (b_r >= 0) & (b_mu >= 0), b_r + n_r * b_mu, -1),
        "iso": b_r,
    }
    shapes = {"map": (n_rows, n_p), "mu": (n_mu, n_r), "iso": (n_r,)}
    sides = np.where(m > 0, 2.0, 1.0)  # +r_par and -r_par; one plane r_par = 0
    W = mult[:, None] * sides[None]  # the separations of each (r_perp, |r_par|)

    def binned(x, key):
        q = idx[key] >= 0
        return np.bincount(idx[key][q], weights=x[q], minlength=int(np.prod(shapes[key]))).reshape(shapes[key])

    n_all = {k: binned(W, k) for k in shapes}
    L_perp = 0.5 * float(min(grid.L[0], grid.L[2])) * (1 + 1e-9)
    across = {  # the r_perp a bin needs lie inside half the box
        "map": np.broadcast_to(e_p[1:] <= L_perp, shapes["map"]),
        "mu": e_r[None, 1:] * np.sqrt(1.0 - e_mu[:-1, None] ** 2) <= L_perp,
        "iso": e_r[1:] <= L_perp,
    }

    def summed(a, b):  # sum over the skewer separations of each group of xi_ab(r_perp, r_par) (raw order of the lags)
        P = (pref * a * jnp.conj(b)).at[0, 0, 0].set(0.0)
        xi = np.asarray(jnp.fft.irfftn(jnp.conj(P), s=grid.shape) / grid.dV)
        return np.add.reduceat(xi.swapaxes(1, 2).reshape(n_sk, n_los)[order], starts, axis=0, dtype=np.float64)

    out: dict = {f"xi_{k}": [] for k in shapes}
    for (i, j, _), c in zip(geometry, centre):
        x = summed(F[j], F[i])  # <j(x) i(x + r)>: its peak at + D
        inside = lambda s: np.abs(s * m - c) <= half  # noqa: B023 (both ends of an even period: one value, two images)
        num = np.where(inside(1), x[:, m % n_los], 0.0)
        num[:, 1:] += np.where(inside(-1), x[:, (-m) % n_los], 0.0)[:, 1:]
        if i != j:
            num = 2.0 * num  # both orders of the pair, over both directions
        for k in shapes:
            seen = binned(W * inside(1)[None], k)
            v = np.divide(binned(num, k), n_all[k], out=np.full(shapes[k], np.nan), where=n_all[k] > 0)
            v = np.where(across[k], v, np.nan)
            out[f"xi_{k}_order2"] = out.get(f"xi_{k}_order2", 0.0) + v
            out[f"xi_{k}"].append(np.where(seen == n_all[k], v, np.nan))
    out = {k: np.stack(v) if isinstance(v, list) else v for k, v in out.items()}
    if total is not None:
        t = jnp.asarray(total, d.dtype)
        if t.shape != (n_sk, n_los):
            raise ValueError(f"total must be (N_sk, n_los) = {(n_sk, n_los)}, got {t.shape}.")
        P = pref * (jnp.abs(_lattice_fft(t, n_x, n_z)) ** 2 - jnp.abs(sum(F)) ** 2)  # |sum_j F_j|^2: autos and crosses
        rest = jnp.fft.irfftn(P.at[0, 0, 0].set(0.0), s=grid.shape) / grid.dV
        out.update({f"{k}_rest": np.asarray(v) for k, v in grid._bin(None, rest, keys=["xi_map", "xi_mu", "xi_iso"]).items()})
    centres = lambda x, k: np.divide(binned(W * x, k), n_all[k], out=np.full(shapes[k], np.nan), where=n_all[k] > 0)
    return dict(
        out,
        terms=[(i, j) for i, j, _ in geometry],
        separations=np.array([D for *_, D in geometry]) / u,
        separations_kms=np.array([D for *_, D in geometry]),
        rpar=rpar,
        rperp=grid.rperp,
        r_mu=centres(R, "mu"),
        r_iso=centres(R, "iso"),
        r_edges=e_r,
        mu_edges=e_mu,
        rperp_edges=e_p,
        kms_per_cMpc=u,
        period=period,
        line_ids=ids,
        check=check,
    )
