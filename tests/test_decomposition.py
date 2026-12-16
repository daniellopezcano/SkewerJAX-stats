"""The decomposition of the total overflux statistics on the lattice of skewers (any number of lines, by order, pair
and term, the sum rules per wedge), and the density on a lattice of skewers against its exact expectation."""

from itertools import combinations

import numpy as np
import pytest
from skewerjax.config import real_dtype
from skewerjax.simulations import ToyBoxes

from skewerjax_stats import (
    GRID_KEYS,
    DeltaFieldBuilder,
    OverfluxStatistics1D,
    decompose,
    decompose_fields,
    ensemble_decomposition,
    ensemble_mean,
    lattice_density_theory,
    lattice_grid,
    measure_lattice,
    notes_orders,
    on_points,
    set_k_edges,
    skewer_density_statistics,
    skewer_p1d,
)
from skewerjax_stats import decomposition as D
from skewerjax_stats.density import _lattice_power

from helpers import float64_only, raises, rel, tol

# ----------------------------------------------------------------------------------------------------
# The general decomposition of the total overflux statistics (``skewerjax_stats.decomposition``): the sum rule for every
NX, NZ, NL, LBOX, DV = 6, 6, 24, 60.0, 2.5  # the lattice of skewers: 6 x 6 skewers of 24 pixels; dv [km/s]
ALL = GRID_KEYS + ("P1D", "xi1D")


def _grid():
    return lattice_grid(NX, NZ, NL, LBOX, LBOX / NX, k_edges=np.linspace(2 * np.pi / LBOX, np.pi * NX / LBOX, 4))


def _tau(n_lines, seed=0):
    """Correlated optical depths (N_lines, NX NZ, NL), x-major skewers, each line a shifted, scaled copy plus noise."""
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(NX, NZ, NL))
    return np.stack(
        [
            (0.6 / (j + 1)) * np.exp(0.4 * (np.roll(g, 2 * j, axis=-1) + 0.4 * rng.normal(size=g.shape))).reshape(NX * NZ, NL)
            for j in range(n_lines)
        ]
    )


def _built(tau, mean="redshift", Tb=None):
    return DeltaFieldBuilder(tau, dtype=real_dtype(), mean=mean, mean_transmission=Tb).build()


def _fields(ov):
    """delta_lines and C of a built overflux."""
    return np.stack([np.asarray(ov.delta_terms[k]) for k in ov.labels]), ov.C_per_pixel


@pytest.mark.parametrize("mean", ["global", "redshift"])
@pytest.mark.parametrize("n_lines", [1, 2, 3, 4])
def test_sum_rule_every_reduction(n_lines, mean):
    """sum_{A,B} S[F_A, F_B] = S[delta_tot, delta_tot] for every reduction (P and xi: isotropic, maps, wedges, the axis
    planes, P1D, xi1D), the total by the existing estimators (``measure_lattice``), by order and, for L <= 3, by pair;
    the pairs regroup into the same orders, 𝒞 terms and split of order 2."""
    grid, ov = _grid(), _built(_tau(n_lines), mean)
    d, C = _fields(ov)
    r = decompose_fields(d, C, grid, DV, total=ov.total)
    assert r["P1D_order"].shape == (2 * n_lines + 1, NL // 2 + 1) and r["xi1D_order"].shape == (2 * n_lines + 1, NL)
    for k in GRID_KEYS:
        assert r[f"{k}_order"].shape[1:] == r[f"{k}_total"].shape
    assert set(r["sum_rule"]) == set(ALL)
    assert max(r["sum_rule"].values()) < tol(1e-12, 5e-6), r["sum_rule"]
    ref = measure_lattice(np.asarray(ov.total), grid)
    for k in GRID_KEYS:
        np.testing.assert_array_equal(r[f"{k}_total"], ref[k], err_msg=f"{k}: the total is the existing estimator")
    if n_lines <= 3:
        b = decompose_fields(d, C, grid, DV, total=ov.total, group="both")
        assert b["pairs"].shape == (2 ** (n_lines - 1) * (2**n_lines + 1), 2)
        assert max(b["sum_rule"].values()) < tol(1e-12, 5e-6), b["sum_rule"]
        for k in ALL:
            for g in ("order", "C", "o2"):
                sc = max(np.nanmax(np.abs(r[f"{k}_{g}"])), 1e-30)  # a normal floor: a denormal may be flushed to zero
                assert np.nanmax(np.abs(b[f"{k}_{g}"] - r[f"{k}_{g}"])) <= tol(1e-12, 5e-6) * sc, (k, g)
        np.testing.assert_allclose(b["pair_orders"], [len(a.replace("𝒞", "")) + len(c.replace("𝒞", "")) for a, c in b["pairs"]])


def test_commuting_diagram_term_by_term():
    """Every pair term: P1D = L_perp^-2 sum_{k_perp} P3D (on the full fftn grid) = the mean over the skewers of its
    per-sightline cross spectrum, and xi1D = the r_perp = 0 slice of its xi3D (notes, Eqs. Pk3D_P1D_from_P3D,
    xi3D_sample_zero_lag, Pk3D_diagram), from fields built here; and in the record itself, the r_perp = 0 column of the
    binned (r_par, r_perp) map + P(k = 0) / V (the box mean the 3D statistics drop) = xi1D."""
    grid, ov = _grid(), _built(_tau(2))
    d, C = _fields(ov)
    r = decompose_fields(d, C, grid, DV, group="pair", reductions=("P1D", "xi1D", "xi_map"))
    assert r["diagram_xi1D"] < tol(1e-12, 1e-6)
    assert grid.rperp_edges[1] <= LBOX / NX and r["xi_map_pair"].shape[1] == NL // 2 + 1, "column 0: r_perp = 0 alone"
    keys, members, _ = D.subset_terms(ov.labels)
    C = np.broadcast_to(np.asarray(C, dtype=float), d[0].shape)
    F = [-C / (1 + C)] + [np.prod(d[list(m)].astype(float), axis=0) / (1 + C) for m in members[1:]]
    lat = lambda f: f.reshape(NX, NZ, NL).swapaxes(-1, -2)
    dV, N, V, u = grid.dV, grid.N, grid.V, DV / (LBOX / NL)
    t = tol(1e-10, 1e-5)
    sP, sx = np.abs(r["P1D_pair"]).max(), np.abs(r["xi1D_pair"]).max()  # the scale of the terms (CS_1 is zero to rounding)
    err = lambda x, y, sc: float(np.max(np.abs(np.asarray(x) - np.asarray(y))) / sc)
    for i, (a, b) in enumerate(r["pairs"]):
        fa, fb = F[keys.index(a)], F[keys.index(b)]
        sym = 2.0 if a != b else 1.0
        p1 = sym * (DV / NL) * np.mean((np.fft.rfft(fa) * np.conj(np.fft.rfft(fb))).real, axis=0)  # per sightline
        assert err(r["P1D_pair"][i], p1, sP) < t, (a, b)
        p3 = sym * (dV / N) * (np.fft.fftn(lat(fa)) * np.conj(np.fft.fftn(lat(fb)))).real  # the full grid
        kperp_sum = p3.sum(axis=(0, 2))[: NL // 2 + 1] / (LBOX * LBOX) * u
        assert err(r["P1D_pair"][i], kperp_sum, sP) < t, (a, b)
        xi3 = np.fft.ifftn(p3).real * N / (N * dV)  # (1/N) sum_x a(x) b(x + r) summed both ways, k = 0 kept
        assert err(r["xi1D_pair"][i], np.fft.fftshift(xi3[0, :, 0]), sx) < t, (a, b)
        col = r["xi_map_pair"][i][:, 0] + sym * (dV / N) * fa.sum() * fb.sum() / V
        x1 = r["xi1D_pair"][i][(NL // 2 + np.arange(NL // 2 + 1)) % NL]  # lags j dv, j = 0 .. NL / 2
        assert err(col, x1, sx) < t, (a, b)


@pytest.mark.parametrize("mean", ["redshift", "global", "skewer"])
@pytest.mark.parametrize("n_lines", [2, 3])
def test_recovers_decompose_1d(n_lines, mean):
    """The 1D orders and totals of the general decomposition equal those of the dedicated 1D path (``decompose_1d``'s
    ``OverfluxStatistics1D.summary``: per-skewer FFTs) to rounding, k = 0 included."""
    tau = _tau(n_lines, seed=3)
    old = OverfluxStatistics1D(_built(tau, mean), DV).summary()
    new = decompose(tau, DV, grid=_grid(), mean=mean, dtype=real_dtype(), reductions=("P1D", "xi1D"))
    for a, b in (("P_order", "P1D_order"), ("xi_order", "xi1D_order"), ("P_total", "P1D_total"), ("xi_total", "xi1D_total")):
        assert old[a].shape == new[b].shape, (a, b)
        assert rel(new[b], old[a]) < tol(1e-12, 2e-6), (a, rel(new[b], old[a]))
    np.testing.assert_allclose(new["k_par"], old["k"])
    np.testing.assert_allclose(new["lags"], old["lags"])
    if real_dtype() == np.float64:  # the same as decompose_1d itself (dtype float)
        from skewerjax_stats import decompose_1d

        o1 = decompose_1d(tau, DV, mean=mean)
        assert rel(new["P1D_order"], o1["P_order"]) < 1e-12 and rel(new["xi1D_order"], o1["xi_order"]) < 1e-12


def test_symmetries_and_the_phase_of_an_offset():
    """Pk3D_cross_symmetry, xi3D_cross_symmetry: the autos and every symmetric sum are even in the lag; a second line that
    is the first shifted by Delta_0 = s dv gives P_12 = e^{+i k_par Delta_0} P_11 (1D: Re and Im; 3D: every cell of the
    (k_par, k_perp) map, whose rows share |k_par|) and xi_12 - xi_21 = xi_11(Delta - Delta_0) - xi_11(Delta + Delta_0)."""
    grid, s = _grid(), 5
    d1 = np.asarray(_built(_tau(1)).delta_terms["1"], dtype=real_dtype())
    d = np.stack([d1, np.roll(d1, s, axis=-1)])  # delta_2(v) = delta_1(v - s dv)
    r = decompose_fields(d, 0.0, grid, DV, group="pair", reductions=("P1D", "xi1D", "P_map"))
    pairs = [tuple(p) for p in r["pairs"]]
    i11, i22, i12 = pairs.index(("1", "1")), pairs.index(("2", "2")), pairs.index(("1", "2"))
    t = tol(1e-12, 2e-6)
    for i in range(len(pairs)):  # every stored (symmetric) term is even in the lag
        x = r["xi1D_pair"][i]
        assert np.max(np.abs(x[1:] - x[1:][::-1])) <= t * max(np.abs(x).max(), 1e-30), pairs[i]
    k = r["k_par"]
    P11 = r["P1D_pair"][i11]
    assert rel(r["P1D_pair"][i22], P11) < t, "a shifted copy has the same auto spectrum"
    assert rel(r["P1D_pair"][i12], 2 * np.cos(k * s * DV) * P11) < t
    ia = [tuple(p) for p in r["anti_pairs"]].index(("1", "2"))
    assert rel(r["P1D_imag"][ia], np.sin(k * s * DV) * P11) < t
    x11 = r["xi1D_pair"][i11]
    assert rel(r["xi1D_anti"][ia], np.roll(x11, s) - np.roll(x11, -s)) < t
    m = np.round(grid.kpar * LBOX / (2 * np.pi)).astype(int)  # the rows of the map: k_par = 2 pi m / L
    np.testing.assert_allclose(
        r["P_map_pair"][i12], 2 * np.cos(2 * np.pi * m * s / NL)[:, None] * r["P_map_pair"][i11], rtol=t, atol=t * np.nanmax(P11)
    )


def test_one_line():
    """L = 1: 𝒞 = 0, so F_{} = 0, the orders are 0, 1, 2 (only order 2 non-zero) and the total is the line's own
    statistic, in 3D (``measure_lattice``) and in 1D (``skewer_p1d``)."""
    grid, ov = _grid(), _built(_tau(1))
    d, C = _fields(ov)
    assert np.all(np.asarray(C) == 0.0)
    r = decompose_fields(d, C, grid, DV, total=ov.total)
    assert r["orders"].tolist() == [0, 1, 2] and r["C_rows"].tolist() == ["CC", "CS1"]
    for k in ALL:
        assert np.nanmax(np.abs(r[f"{k}_order"][:2])) == 0.0, k
    ref = measure_lattice(d[0], grid)
    for k in GRID_KEYS:
        assert rel(np.nan_to_num(r[f"{k}_order"][2]), np.nan_to_num(ref[k])) < tol(1e-12, 2e-6), k
    _, p1 = skewer_p1d(d[0], DV)
    assert rel(r["P1D_order"][2], p1) < tol(1e-12, 2e-6)


def test_the_C_terms():
    """The 𝒞 terms (notes, Eqs. xi1D_general_L_step1, xi1D_general_L_decomposition). With the means of this realisation
    ("redshift"), CS_1 = 0 (sum_{x_perp} delta_j = 0 at every pixel) and sum_{n>=2} CS_n = -2 CC, so the notes' collected
    order 0 is -CC; with the means of a larger ensemble CS_1 is not zero (it vanishes only on average). ``notes_orders``
    regroups the orders with the same sum."""
    grid, tau = _grid(), _tau(3, seed=7)
    r = decompose(tau, DV, grid=grid, dtype=real_dtype())
    for k in ("P1D", "xi1D", "xi_map"):
        Cs = r[f"{k}_C"]
        sc = np.nanmax(np.abs(Cs[0]))
        assert np.nanmax(np.abs(Cs[1])) < tol(1e-10, 2e-5) * sc, k
        assert np.nanmax(np.abs(Cs[2:].sum(0) + 2 * Cs[0])) < tol(1e-10, 2e-5) * sc, k
        no = notes_orders(r, k)
        assert np.nanmax(np.abs(no[1])) < tol(1e-10, 2e-5) * sc
        assert np.nanmax(np.abs(no[0] + Cs[0])) < tol(1e-10, 2e-5) * sc, "the collected order 0: -CC"
        np.testing.assert_allclose(np.nansum(no, 0), np.nansum(r[f"{k}_order"], 0), rtol=1e-6, atol=1e-6 * sc)
    other = np.exp(-_tau(3, seed=8))  # the means of a larger ensemble: these skewers and others
    T = np.concatenate([np.exp(-tau), other], axis=1)
    Tb = np.concatenate([T, T.prod(0)[None]]).mean(axis=1)
    r2 = decompose(tau, DV, Tb, grid=grid, dtype=real_dtype())
    assert np.abs(r2["xi1D_C"][1]).max() > 1e-3 * np.abs(r2["xi1D_C"][0]).max(), "CS_1 is not zero for one realisation"
    assert max(r2["sum_rule"].values()) < tol(1e-12, 5e-6)


def test_memory_guard_and_errors(monkeypatch):
    """The estimate grows as 2^L; a decomposition beyond the available memory raises ``MemoryError``; bad inputs raise."""
    grid = _grid()
    m = [D.decomposition_memory(grid, n) for n in (1, 2, 3, 4)]
    assert all(b > a for a, b in zip(m, m[1:]))
    tau = _tau(2)
    monkeypatch.setattr(D, "_available_memory", lambda: 1000)
    raises(MemoryError, "GiB available", decompose, tau, DV, grid=grid)
    monkeypatch.setattr(D, "_available_memory", lambda: None)
    ov = _built(tau)
    d, C = _fields(ov)
    raises(ValueError, "group must be", decompose_fields, d, C, grid, DV, group="orders")
    raises(ValueError, "unknown reductions", decompose_fields, d, C, grid, DV, reductions=("P3D",))
    raises(ValueError, "does not hold", decompose_fields, d[:, :30], C, grid, DV)
    raises(ValueError, "no mass assignment", decompose_fields, d, C, grid, DV, mas="cic")


def test_ensemble_and_selected_reductions():
    """``ensemble_decomposition`` averages the records (mean, error, every realisation); ``reductions`` limits the work to
    the keys asked; ``GridStatistics3D._bin(keys=...)`` gives the same arrays as the full binning."""
    grid = _grid()
    recs = [decompose(_tau(2, seed=s), DV, grid=grid, dtype=real_dtype(), reductions=("P_iso", "P1D")) for s in (1, 2, 3)]
    assert {k for k in recs[0] if k.endswith("_order")} == {"P_iso_order", "P1D_order"}
    e = ensemble_decomposition(recs)
    assert e["n_real"] == 3 and e["P1D_order_each"].shape == (3,) + recs[0]["P1D_order"].shape
    np.testing.assert_allclose(e["P1D_order"], np.mean([r["P1D_order"] for r in recs], axis=0), rtol=1e-6)
    assert np.all(np.isfinite(e["P1D_order_err"])) and e["sum_rule"]["P1D"] == max(r["sum_rule"]["P1D"] for r in recs)
    d = np.random.default_rng(0).normal(size=grid.shape)
    full = grid.measure(d)
    import jax.numpy as jnp

    f2 = (jnp.abs(jnp.fft.rfftn(jnp.asarray(d))) ** 2).at[0, 0, 0].set(0.0)
    part = grid._bin((grid.dV / grid.N) * f2, None, keys=("P_mu", "P_kpar0"))
    assert set(part) == {"P_mu", "P_kpar0"}
    for k in part:
        np.testing.assert_array_equal(part[k], full[k])


def test_subset_terms_order():
    """The terms follow ``DeltaFieldBuilder.subset_keys`` after the 𝒞 term."""
    keys, members, orders = D.subset_terms(["a", "b", "c"], "+")
    ov = _built(_tau(3))
    assert keys[1:] == ["+".join(x) for r in (1, 2, 3) for x in combinations("abc", r)]
    assert [k.replace("+", "") for k in keys[1:]] == [
        k.replace("1", "a").replace("2", "b").replace("3", "c") for k in ov.subset_keys
    ]
    assert orders == [0, 1, 1, 1, 2, 2, 2, 3] and members[0] == ()


@pytest.mark.parametrize("n_lines", [2, 3])
def test_the_wedge_sum_rule(n_lines):
    """The mu wedges of P and xi (the edges of ``lattice_grid``, separate for P and xi): the sum of the orders, and of the
    pairs, equals the total in every wedge and every bin (``wedge_sum_rule``, one value per wedge, the largest over the
    realisations of an ensemble); the total is the wedge of ``measure_lattice``; the wedges hold the separate edges."""
    mu_p, mu_x = np.sin(np.linspace(0.0, np.pi / 2, 7)), (0.0, 0.5, 0.8, 0.95, 1.0)
    grid = lattice_grid(
        NX,
        NZ,
        NL,
        LBOX,
        LBOX / NX,
        k_edges=np.linspace(2 * np.pi / LBOX, np.pi * NX / LBOX, 4),
        pk_mu_edges=mu_p,
        xi_mu_edges=mu_x,
    )
    recs = [
        decompose(_tau(n_lines, seed=s), DV, grid=grid, dtype=real_dtype(), group="both", reductions=D.WEDGE_REDUCTIONS)
        for s in (4, 5)
    ]
    for r, s in zip(recs, (4, 5)):
        ov = _built(_tau(n_lines, seed=s))
        assert r["P_mu_order"].shape[1] == len(mu_p) - 1 and r["xi_mu_order"].shape[1] == len(mu_x) - 1
        ref = measure_lattice(np.asarray(ov.total), grid)
        for R in D.WEDGE_REDUCTIONS:
            np.testing.assert_array_equal(r[f"{R}_total"], ref[R])
            for g in ("order", "pair"):
                w = D.wedge_sum_rule(r, R, g)
                assert w.shape == (r[f"{R}_total"].shape[0],) and np.all(w < tol(1e-12, 5e-6)), (R, g, w)
                diff = np.abs(r[f"{R}_{g}"].sum(0) - r[f"{R}_total"])  # by hand, wedge by wedge
                sc = np.maximum(np.nanmax(np.abs(r[f"{R}_total"]), -1), np.nanmax(np.abs(r[f"{R}_{g}"]), (0, -1)))
                np.testing.assert_allclose(w, np.nanmax(diff, -1) / sc, rtol=1e-12, atol=0)
    e = ensemble_decomposition(recs)
    for R in D.WEDGE_REDUCTIONS:
        np.testing.assert_array_equal(D.wedge_sum_rule(e, R), np.maximum(*(D.wedge_sum_rule(r, R) for r in recs)))
    raises(ValueError, "reduction must be", D.wedge_sum_rule, recs[0], "P_iso")
    raises(ValueError, "has no", D.wedge_sum_rule, {"P_mu_order": recs[0]["P_mu_order"]}, "P_mu")


# ----------------------------------------------------------------------------------------------------
# The density on a lattice of skewers (``skewerjax_stats.density``): the 3D estimator of the overflux (``lattice_grid``,
BOXES = ToyBoxes(box_cMpc=64.0, n_cells=32, n_real=48, r_bao=20.0, sigma_bao=2.0, bao_ratio=0.01)
STRIDE, P = (2, 2), 4


def _grid_2(b, stride, n_los):
    """``lattice_grid`` of the lattice with ``stride`` and n_los points along y, |k| up to its smallest Nyquist frequency."""
    L = float(b.box_cMpc)
    d_perp = np.array(stride, dtype=float) * b.dx
    k_f = 2 * np.pi / L
    k_edges = set_k_edges(k_f, k_1=3.5 * k_f, k_2=3.0 / b.sigma_bao, k_max=float(min(np.pi * n_los / L, *(np.pi / d_perp))))
    return lattice_grid(b.n_cells // stride[0], b.n_cells // stride[1], n_los, L, d_perp, k_edges=k_edges)


def _mean_pull2(e, th, key):
    ok = np.isfinite(e[key]) & np.isfinite(th[key]) & (e[key + "_err"] > 0)
    return np.mean(((e[key] - th[key])[ok] / e[key + "_err"][ok]) ** 2)


def test_lattice_estimator_recovers_the_density():
    b, g = BOXES, BOXES.grf()
    nw = lambda k: g.power(k, bao=False)
    gs = _grid_2(b, STRIDE, b.n_cells)
    e = ensemble_mean([gs.measure(b.delta(i)[::2, :, ::2]) for i in range(b.n_real)], GRID_KEYS)
    th, th_nw = lattice_density_theory(g.power, gs, b.n_cells, STRIDE), lattice_density_theory(nw, gs, b.n_cells, STRIDE)
    for key in GRID_KEYS:
        assert _mean_pull2(e, th, key) < 2.0, key
    r = gs.r_iso
    near = np.abs(r - b.r_bao) <= 2 * b.sigma_bao  # the BAO peak: the measurement follows it, not its absence
    chi = lambda m: float(np.sum(((e["xi_iso"] - m["xi_iso"])[near] / e["xi_iso_err"][near]) ** 2))
    assert chi(th) < 0.5 * chi(th_nw) and np.all((th["xi_iso"] - th_nw["xi_iso"])[near] > 0)
    # at the points of the skewers (p per cell): the expectation, exactly, of the piecewise-constant columns
    gp = _grid_2(b, STRIDE, b.n_cells * P)
    ep = ensemble_mean([gp.measure(on_points(b.delta(i)[::2, :, ::2], P)) for i in range(16)], GRID_KEYS)
    thp, P1 = lattice_density_theory(g.power, gp, b.n_cells, STRIDE, points_per_cell=P, p1d=True)
    for key in GRID_KEYS:
        assert _mean_pull2(ep, thp, key) < 2.0, key
    xi_pts = np.fft.irfftn(_lattice_power(g.power, b.n_cells, b.box_cMpc, STRIDE, P), s=gp.shape) / gp.dV
    xi_cells = np.fft.irfftn(_lattice_power(g.power, b.n_cells, b.box_cMpc, STRIDE), s=gs.shape) / gs.dV
    np.testing.assert_allclose(xi_pts[:, ::P, :], xi_cells, rtol=1e-10, atol=1e-14)  # on the cells: the cell lattice
    d0 = on_points(b.delta(0)[::2, :, ::2], P)
    assert d0.shape == (16, b.n_cells * P, 16) and np.array_equal(d0[:, ::P, :][:, 1:], b.delta(0)[::2, 1:, ::2])
    assert np.array_equal(d0[:, P // 2 : P // 2 + P, :], np.repeat(b.delta(0)[::2, 1:2, ::2], P, axis=1)), "p points per cell"
    assert P1.shape == (b.n_cells * P // 2 + 1,) and np.all(P1[1:] > -1e-12 * P1.max())
    # the piecewise-constant columns have no power at the harmonics of the cell frequency, k_par = q 2 pi / dx
    assert np.all(np.abs(P1[b.n_cells :: b.n_cells]) < 1e-12 * P1.max()) and np.all(P1[1 : b.n_cells] > 0)
    with pytest.raises(ValueError, match="lattice"):
        lattice_density_theory(g.power, gs, b.n_cells, STRIDE, points_per_cell=P)  # gs is the lattice of the cells


def test_aliasing_sum():
    """The expectation on the lattice = the input spectrum folded over the aliases of the transverse lattice: lattice
    mode a in x holds the grid modes i = a (mod N / s_x), and likewise in z."""
    small, st = ToyBoxes(box_cMpc=8.0, n_cells=8, bao_ratio=1e-3), (2, 4)
    g = small.grf()
    Pg = np.asarray(g.power_grid(real=False))  # (8, 8, 8), fftn layout
    alias = Pg.reshape(2, 4, 8, 4, 2).sum(axis=(0, 3))  # (4, 8, 2): x folded twice, z four times
    gl = _grid_2(small, st, small.n_cells)
    xi_lat = np.fft.irfftn(np.asarray(g.power_grid()), s=(8, 8, 8))[::2, :, ::4] / g.cell_volume
    np.testing.assert_allclose(np.fft.rfftn(xi_lat).real * gl.dV, alias, rtol=1e-10, atol=1e-12 * alias.max())
    np.testing.assert_allclose(
        lattice_density_theory(g.power, gl, small.n_cells, st)["P_map"], gl.theory(alias)["P_map"], rtol=1e-10
    )


@float64_only
def test_skewer_density_statistics_against_the_lattice_expectation():
    """``skewer_density_statistics`` on the cells the lattice crosses (three species, n_X = r_X n_HI): the four
    overdensities identical, the 3D statistics = ``measure`` of n / <n> - 1 at the points, the exact decomposition of the
    1D statistics, and the estimator against its exact expectation on the lattice of the points
    (``lattice_density_theory`` with ``scale = density_scale``: the global-mean normalisation), P and xi, BAO included."""
    b, g = BOXES, BOXES.grf()
    n_real = 16
    gp = _grid_2(b, STRIDE, b.n_cells * P)
    fields = [b.fields(i) for i in range(n_real)]
    cols = [{sp: n[::2, :, ::2] for sp, n in f["n"].items()} for f in fields]
    ds = skewer_density_statistics(cols, P, gp, b.box_cMpc, n_bar=b.n_bar)
    assert list(ds["density3d"]) == ["HI", "SiIII", "SiII", "total"] and ds["density_axes3d"]["k_edges"].size == gp.k_edges.size
    assert np.all(ds["density_identity"] < 1e-13), "n_X = r_X n_HI: the overdensities are identical"
    m = b.n_bar_HI * ds["density_mean"]["HI"]
    np.testing.assert_allclose(ds["density_means"]["HI"], m, rtol=1e-14)
    one = gp.measure(on_points(cols[1]["HI"], P) / m - 1)["xi_map"]
    np.testing.assert_allclose(ds["density3d"]["HI"]["xi_map_each"][1], one, rtol=1e-10)
    for kind in ("P", "xi"):
        e1 = ds["density_flux"]
        assert np.max(np.abs(e1[f"{kind}_order"].sum(0) - e1[f"{kind}_total"])) < 1e-12 * np.max(np.abs(e1[f"{kind}_total"]))
    pk = ds["density_p1d"]
    assert pk["p1d"].shape == (4, gp.shape[1] // 2 + 1) and pk["k"].shape == (gp.shape[1] // 2 + 1,)
    assert ds["density_scale"] == pytest.approx((1 / ds["density_mean"]["total"]) ** 2, rel=1e-14)
    th = lattice_density_theory(g.power, gp, b.n_cells, STRIDE, points_per_cell=P, scale=ds["density_scale"])
    for key in GRID_KEYS:
        assert _mean_pull2(ds["density3d"]["total"], th, key) < 2.0, key
    one = skewer_density_statistics([{"HI": c["HI"]} for c in cols[:2]], P, gp, b.box_cMpc)  # any number of species
    assert list(one["density3d"]) == ["HI", "total"] and one["density_identity"][1] < 1e-13
    with pytest.raises(ValueError, match="at least one species"):
        skewer_density_statistics([{}], P, gp, b.box_cMpc)
