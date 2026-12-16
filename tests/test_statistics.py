"""The overflux and its statistics: P1D / xi1D / P3D recovery of Gaussian random fields, the exact decomposition by
order and pair, contamination fits, the 3D grid statistics, the r bins and the full-coverage limits, the theory (the
integral constraint, the BAO maxima, the imprint of a pair of lines), and the toy boxes along a lattice of skewers."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import erf, spherical_jn
from skewerjax.core import (
    SkewerBundle,
    lattice_columns,
    lattice_points,
    velocity_span,
)
from skewerjax.simulations import LINE_IDS, PowerLawGRF, ToyBoxes

from skewerjax_stats import (
    DeltaFieldBuilder,
    OverfluxStatistics1D,
    OverfluxStatistics3D,
    bao_maxima,
    binning,
    box_grid,
    coverage_limits,
    equivalent_width_kms,
    fit_ma_model_profiled,
    fit_mcdonald_a,
    fourier,
    grid_limits,
    integral_constraint,
    lattice_grid,
    lattice_limits,
    mcdonald_factor,
    overflux_terms,
    pair_imprint,
    set_k_edges,
    set_r_edges,
    set_rperp_edges,
    sphere_area_in_cube,
    xi_from_power,
)
from skewerjax_stats import contaminants as cm
from skewerjax_stats.binning import hybrid_k_edges

from helpers import float64_only, is_float32, tol, toy_lattice_statistics, toy_tau


def pk_sigma(P_input, n_modes, n_real: int = 1):
    """Gaussian error of a binned power spectrum, P sqrt(2 / (n_modes n_real)) (n_modes counts +k and -k)."""
    n = np.asarray(n_modes, dtype=float)
    return np.asarray(P_input, dtype=float) * np.sqrt(2.0 / (np.where(n > 0, n, np.nan) * n_real))


# ----------------------------------------------------------------------------------------------------
# Summary statistics: P1D / xi1D / P3D recovery of Gaussian random fields, the exact decomposition by order and line
def statistics_checks(n_s_, n3):
    """Every check of the module docstring for ``n_s_`` GRF skewers and a ``n3``^3 3D grid: [(name, value, tolerance, expect)]."""
    checks = []

    def check(name, value, tol, expect=False, detail=""):
        checks.append((name, float(value), tol, expect))

    Npix, L = 1000, 100.0
    dv = L / Npix
    shift = Npix // 10  # second line at dv12 = L / 10
    k_0, n_s = 2 * np.pi / 10.0, 0.5
    A_s = 1.0 / float(PowerLawGRF(1.0, k_0, n_s, L=L, N=Npix).variance())  # sigma_delta = 1
    grf = PowerLawGRF(A_s, k_0, n_s, L=L, N=Npix)
    keys = jax.random.split(jax.random.PRNGKey(137), n_s_)
    delta = jax.vmap(grf.sample)(keys)
    single = lambda d: SimpleNamespace(subset_keys=["a"], delta_terms={"a": d}, C_per_pixel=jnp.zeros((1, d.shape[1])), total=d)
    edges = hybrid_k_edges(2 * np.pi / L, grf.k_max[0])

    def pulls(binned, expect):
        P_b, _, _, n_b = (np.asarray(x) for x in binned)
        s = pk_sigma(expect, n_b)
        ok = np.isfinite(P_b) & (n_b > 0) & np.isfinite(s)
        return (P_b[ok] - np.asarray(expect)[ok]) / s[ok]

    # GRF level
    st_g = OverfluxStatistics1D(single(delta), dv).compute_xi1d()
    p = pulls(st_g.bin_p1d(edges), st_g.bin_p1d(edges, Pk=grf.power(st_g.k))[0])
    check(
        f"GRF, {n_s_} skewers: binned P1D = input (chi2 / dof)", np.mean(p**2), 2.0, detail=f"max |pull| {np.max(np.abs(p)):.1f}"
    )
    xi_in = np.fft.fftshift(np.asarray(xi_from_power(grf.power(st_g.k), Npix, dv)))
    xs = np.asarray(st_g.xi_total_per_sample)
    xi_err = xs.std(0, ddof=1) / np.sqrt(xs.shape[0])
    near = np.abs(np.asarray(st_g.lags)) <= 0.2 * L
    check(
        "GRF: xi1D = discrete inverse transform of the input (fraction of lags beyond 2 sigma, |dv| < L/5)",
        np.mean(np.abs(np.asarray(st_g.xi_total) - xi_in)[near] > 2 * xi_err[near]),
        0.25,
    )
    # composite field: two lines, the second shifted by dv12
    tau = jnp.stack([jnp.exp(delta), jnp.exp(jnp.roll(delta, shift, axis=-1))])
    st = OverfluxStatistics1D(DeltaFieldBuilder(tau).build(), dv).compute_p1d().compute_xi1d()
    sc = float(np.max(np.abs(np.asarray(st.Pk_total))))
    check(
        "decomposition, P1D: sum of the orders = total (max |diff| / max |P|)",
        np.max(np.abs(sum(np.asarray(v) for v in st.Pk_total_by_order.values()) - np.asarray(st.Pk_total))) / sc,
        1e-10,
    )
    check(
        "decomposition, xi1D: sum of the orders = total (max |diff| / max |xi|)",
        np.max(np.abs(sum(np.asarray(v) for v in st.xi_total_by_order.values()) - np.asarray(st.xi_total)))
        / float(np.max(np.abs(np.asarray(st.xi_total)))),
        1e-10,
    )
    k = np.asarray(st.k)
    P11, P12 = np.asarray(st.Pk_pair_complex[("1", "1")]), np.asarray(st.Pk_pair_complex[("1", "2")])
    check(
        "shift signature: P_12 = P_11 exp(+i k dv12) (max |diff| / max |P_11|)",
        np.max(np.abs(P12 - P11 * np.exp(1j * k * shift * dv))) / np.max(np.abs(P11)),
        1e-10,
    )
    xi12 = np.asarray(st.xi_pair[("1", "2")])
    check("shift signature: xi_12 peaks at +dv12 [km/s]", abs(np.argmax(xi12) * dv - shift * dv), dv)
    # linear flux regime (sigma_delta = 0.01): P_tot -> tau0^2 (1 + a^2 + 2 a cos k dv12) P_in (McDonald form)
    a_lin = 0.5
    g_lin = PowerLawGRF(1e-4 * A_s, k_0, n_s, L=L, N=Npix)
    d_lin = jax.vmap(g_lin.sample)(keys)
    st_l = OverfluxStatistics1D(
        DeltaFieldBuilder(jnp.stack([jnp.exp(d_lin), a_lin * jnp.exp(jnp.roll(d_lin, shift, -1))])).build(), dv
    ).compute_p1d()
    k_l = np.asarray(st_l.k)
    P_exp = mcdonald_factor(k_l, a_lin, delta_v=shift * dv) * np.asarray(g_lin.power(k_l))
    e1 = hybrid_k_edges(2 * np.pi / L, grf.k_max[0], n_lin=Npix // 2, n_log=1)
    p = pulls(st_l.bin_p1d(e1), st_l.bin_p1d(e1, Pk=P_exp)[0])
    check("linear flux, two lines: P_tot = tau0^2 [1 + a^2 + 2a cos(k dv)] P_in (chi2 / dof)", np.mean(p**2), 2.0)
    fit = fit_mcdonald_a(
        k_l[1:], np.asarray(st_l.Pk_total)[1:], np.asarray(st_l.Pk_pair[("1", "1")])[1:], delta_v=shift * dv, k_range=(0.0, 1.0)
    )
    check("McDonald fit recovers the input a (relative error)", abs(fit["a"] / a_lin - 1), 0.02)
    fit_ma = fit_ma_model_profiled(
        k_l[1:],
        np.asarray(st_l.Pk_total)[1:],
        np.asarray(st_l.Pk_pair[("1", "1")])[1:],
        delta_v=shift * dv,
        k_range=(0.0, 1.0),
        run_global=False,
    )
    check("Ma et al. chi2 <= McDonald chi2 (nested model; ratio - 1)", fit_ma["chi2"] / fit["chi2"] - 1, 1e-9)
    # 3D GRF: P3D(|k|) recovery on an isotropic grid

    g3 = PowerLawGRF(1.0, 1.0, -1.0, L=(20.0,) * 3, N=(n3,) * 3)
    d3 = g3.sample(jax.random.PRNGKey(3))
    st3 = OverfluxStatistics3D(single(d3.reshape(n3 * n3, n3)), 20.0 / n3, 20.0 / n3).compute_p3d()
    b3 = st3.bin_p3d_kmod(n_bins=10)
    p = pulls(
        b3,
        st3.bin_p3d_kmod(
            k_edges=b3[2], Pk3d_input=g3.power(jnp.sqrt(st3.k_perp_2d[:, :, None] ** 2 + st3.k_par[None, None, :] ** 2))
        )[0],
    )
    check(f"GRF 3D ({n3}^3): binned P3D(|k|) = input (chi2 / dof)", np.mean(p**2), 2.0)
    return checks


def _assert_all(checks):
    bad = [(n, v, t) for n, v, t, expect in checks if not (v > t if expect else v <= t)]
    assert not bad, bad


def test_statistics():
    _assert_all(statistics_checks(100, 16))


@float64_only
def test_statistics_full():
    _assert_all(statistics_checks(500, 32))


# ---------------------------------------------------------------------------------------------- 3D fields on their grid
def _brute_xi_iso(d, L, edges):
    """xi(|r|) by brute force: (1/N) sum_x d(x) d(x + r) for every minimum-image lag vector r (np.roll), averaged in bins."""
    n = d.shape[0]
    dx = L / n
    off = lambda j: dx * (j if j <= n // 2 else j - n)
    sums, cnt = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                r = np.sqrt(off(i) ** 2 + off(j) ** 2 + off(k) ** 2)
                b = np.searchsorted(edges, r, side="right") - 1
                if 0 <= b < len(edges) - 1:
                    sums[b] += np.mean(d * np.roll(d, (-i, -j, -k), axis=(0, 1, 2)))
                    cnt[b] += 1
    return sums / np.maximum(cnt, 1)


@float64_only
def test_grid_statistics_conventions():
    """``GridStatistics3D``: xi is the brute-force periodic correlation (the FFT pair and the minimum-image binning), the
    rfft half-space weights give the mean over every full-grid mode of a bin, and the expectation of xi at r = 0 is the
    variance of the field."""
    from skewerjax_stats import GridStatistics3D

    n, L = 6, 6.0
    g = PowerLawGRF(A_s=1.0, k_0=1.0, n_s=-1.0, L=(L,) * 3, N=(n,) * 3)
    d = np.asarray(g.sample(jax.random.PRNGKey(4)))
    r_edges = np.array([0.0, 0.5, 1.5, 2.2, 3.1])
    gs = GridStatistics3D(d.shape, L, los_axis=1, r_edges=r_edges)
    m = gs.measure(d)
    np.testing.assert_allclose(m["xi_iso"], _brute_xi_iso(d, L, r_edges), rtol=1e-10, atol=1e-14)
    # P(|k|) from the full fftn: every mode of the bin with weight 1
    kk = 2 * np.pi * np.fft.fftfreq(n, L / n)
    kmod = np.sqrt(sum(k**2 for k in np.meshgrid(kk, kk, kk, indexing="ij")))
    P_full = np.abs(np.fft.fftn(d)) ** 2 * (L / n) ** 3 / n**3
    from skewerjax_stats.binning import bin_index

    j = bin_index(kmod.ravel(), gs.k_edges).reshape(kmod.shape)
    ok = (kmod > 0) & (j >= 0)
    nb = gs.k_edges.size - 1
    ref = np.bincount(j[ok], weights=P_full[ok], minlength=nb) / np.maximum(np.bincount(j[ok], minlength=nb), 1)
    good = np.isfinite(m["P_iso"])
    np.testing.assert_allclose(m["P_iso"][good], ref[good], rtol=1e-10)
    th = gs.theory(g.power_grid())
    assert np.isclose(th["xi_iso"][0], float(g.variance()), rtol=1e-10), "xi_in(0) = sigma^2 (the only lag of bin 0)"


@pytest.mark.parametrize("n_real", [400])
def test_grid_statistics_recover_an_isotropic_field(n_real):
    """An isotropic GRF (power law + BAO, as the toy boxes of notebook 01, Part A): the mean over many realisations of P and xi,
    isotropic, in the (par, perp) plane and in wedges of mu, agrees with ``theory`` within the error of the mean."""
    from skewerjax_stats import GRID_KEYS, GridStatistics3D, ensemble_mean

    g = PowerLawGRF(A_s=0.02, k_0=2.0, n_s=-1.25, L=(12.0,) * 3, N=(16,) * 3, A_bao=3e-4, r_bao=4.0, sigma_bao=0.8, los_axis=1)
    gs = GridStatistics3D(g.shape, g.L, los_axis=1)
    th = gs.theory(g.power_grid())
    keys = jax.random.split(jax.random.PRNGKey(11), n_real)
    e = ensemble_mean([gs.measure(g.sample(k)) for k in keys], GRID_KEYS)
    for key in GRID_KEYS:
        ok = np.isfinite(e[key]) & (e[key + "_err"] > 0)
        pull = (e[key][ok] - th[key][ok]) / e[key + "_err"][ok]
        assert np.mean(pull**2) < 2.0, (key, np.mean(pull**2))


def test_grid_xi_covariance():
    """``GridStatistics3D.xi_iso_covariance``: equal to the brute-force sum 2 sum_k P(k)^2 c_a(k) c_b(k) / V^2 (c_a the
    mean of cos(k.r) over the separations of bin a) on a small anisotropic grid, and to the scatter of many draws."""
    from skewerjax_stats import GridStatistics3D
    from skewerjax_stats.binning import bin_index

    n, L = (6, 8, 5), (6.0, 8.0, 7.0)
    g = PowerLawGRF(1.0, 1.0, -1.0, L=L, N=n, A_bao=0.02, r_bao=2.0, sigma_bao=0.6, los_axis=1)
    gs = GridStatistics3D(n, L, los_axis=1, r_edges=np.arange(0.0, 4.6, 0.9))
    C = gs.xi_iso_covariance(g.power_grid())
    dx = np.array(L) / np.array(n)
    K = np.stack(np.meshgrid(*[2 * np.pi * np.fft.fftfreq(m, d) for m, d in zip(n, dx)], indexing="ij"), -1).reshape(-1, 3)
    off = [d * np.where(np.arange(m) <= m // 2, np.arange(m), np.arange(m) - m) for m, d in zip(n, dx)]
    R = np.stack(np.meshgrid(*off, indexing="ij"), -1).reshape(-1, 3)
    idx = bin_index(np.linalg.norm(R, axis=1), gs.r_edges)
    cos = np.cos(R @ K.T)
    M = np.stack([cos[idx == b].mean(0) for b in range(gs.r_edges.size - 1)]) / np.prod(L)
    P = np.asarray(g.power_at(K[:, 0], K[:, 1], K[:, 2]))
    np.testing.assert_allclose(C, 2 * (M * P**2) @ M.T, rtol=1e-10, atol=1e-14 * np.abs(C).max())
    xs = np.stack([gs.measure(d)["xi_iso"] for d in jax.vmap(g.sample)(jax.random.split(jax.random.PRNGKey(0), 4000))])
    np.testing.assert_allclose(np.diag(np.cov(xs.T)), np.diag(C), rtol=0.08)


def test_grid_xi_multipoles():
    """``GridStatistics3D(multipoles=True)``: the Legendre fit returns xi_0, xi_2, xi_4 of xi = sum_l c_l L_l(mu) exactly
    in every |r| bin that spans enough values of mu (NaN in the others), on a lattice coarse across the line of sight."""
    from skewerjax_stats import GridStatistics3D

    gs = GridStatistics3D((4, 32, 4), (32.0, 32.0, 32.0), los_axis=1, r_edges=np.arange(0.0, 17.0, 2.0), multipoles=True)
    off = [d * np.where(np.arange(n) <= n // 2, np.arange(n), np.arange(n) - n) for n, d in zip(gs.shape, gs.dx)]
    R = np.stack(np.meshgrid(*off, indexing="ij"), -1).reshape(-1, 3)
    r = np.linalg.norm(R, axis=1)
    mu = np.abs(R[:, 1]) / np.where(r > 0, r, 1.0)
    c = np.array([2.0, 3.0, -0.5])
    xi = c[0] + c[1] * 0.5 * (3 * mu**2 - 1) + c[2] * (35 * mu**4 - 30 * mu**2 + 3) / 8
    ell = gs._bin(np.zeros(gs._rfft_shape), xi)["xi_ell"]
    ok = np.all(np.isfinite(ell), axis=0)
    assert ok.sum() >= 3 and not ok[0], "the first bins hold line-of-sight separations only: no fit"
    np.testing.assert_allclose(ell[:, ok], np.broadcast_to(c[:, None], (3, ok.sum())), rtol=1e-9, atol=1e-9)


@float64_only
def test_summary_and_ensemble():
    """``OverfluxStatistics1D.summary``: the terms and the orders add up to the total; ``ensemble_1d`` of identical
    records has no scatter."""
    from skewerjax_stats import ensemble_1d

    grf = PowerLawGRF(0.1, 1.0, -0.5, L=200.0, N=256)
    d = jax.vmap(grf.sample)(jax.random.split(jax.random.PRNGKey(2), 20))
    f = jnp.stack([1.0 + 0.3 * d, 0.2 * (1.0 + 0.3 * jnp.roll(d, 30, axis=-1))])
    assert np.all(np.asarray(f) > 0)
    a = DeltaFieldBuilder(-jnp.log(f), labels=["1", "2"], mean="global").build()
    np.testing.assert_allclose(  # every line against its mean over every pixel of every sample (mean="global")
        np.asarray(a.delta_terms["12"]),
        np.asarray(f[0] / f[0].mean() - 1) * np.asarray(f[1] / f[1].mean() - 1),
        rtol=1e-10,
        atol=1e-14,
    )
    s = OverfluxStatistics1D(a, 200.0 / 256).summary()
    for kind in ("P", "xi"):
        sc = np.max(np.abs(s[f"{kind}_total"]))
        assert np.max(np.abs(s[f"{kind}_order"].sum(0) - s[f"{kind}_total"])) < 1e-10 * sc
        assert np.max(np.abs(s[f"{kind}_terms"].sum(0) - s[f"{kind}_total"])) < 1e-10 * sc
    e = ensemble_1d([s, s])
    assert e["n_real"] == 2 and np.allclose(e["P_total"], s["P_total"]) and np.all(e["xi_order_err"] == 0)


# the axes of the set of pixels of each mean mode, on (samples, pixels)
MEAN_AXES = {"redshift": 0, "global": (0, 1), "box": (0, 1), "skewer": 1}


@pytest.mark.parametrize("mean", list(MEAN_AXES))
def test_ensemble_normalisation(mean):
    """``DeltaFieldBuilder`` in every ``MEAN_MODES`` mode, on synthetic transmissions with a mean that grows along v:
    delta_j = T_j / T_bar_j - 1 with T_bar over the set of the mode (the samples at each pixel, "redshift"; every pixel
    of every sample, "global" = "box" on one array; the pixels of each sample, "skewer"), from the samples or
    ``mean_transmission`` (an ensemble split over several arrays), so <delta> = 0 over that set; "redshift" equals the
    per-pixel ensemble mean on a shared grid, and mismatched grids raise; the total uses T_bar = <prod_j T_j> != prod_j
    T_bar_j; C = T_bar / prod_j T_bar_j - 1 = <delta_1 delta_2> over the same set; the decomposition delta_tot =
    [sum_A delta_A - C] / (1 + C) is exact at every pixel, and the order-1 terms of P1D and xi1D vanish."""
    from skewerjax_stats import MEAN_MODES, check_shared_grid, mean_transmissions

    assert set(MEAN_MODES) == set(MEAN_AXES)
    rng = np.random.default_rng(5)
    N_s, N_v = 40, 64
    trend = np.linspace(0.0, 0.3, N_v)  # a mean optical depth that grows along v
    tau = np.stack([trend + 0.4 * rng.gamma(2.0, 0.5, (N_s, N_v)), 0.5 * trend + 0.2 * rng.gamma(2.0, 0.5, (N_s, N_v))])
    tau[1] = 0.7 * tau[0] + 0.3 * tau[1]  # correlated lines
    tau += rng.normal(0.0, 0.2, (1, N_s, 1)) ** 2  # a different mean per sample
    T = np.exp(-tau)
    axes = MEAN_AXES[mean]
    a_pix = 0.25 * np.exp(-np.arange(N_v) * 1e-3)  # the scale factor of the pixels, shared by every sample
    ov = DeltaFieldBuilder(tau, labels=["1", "2"], mean=mean, grid=np.tile(a_pix, (N_s, 1))).build()
    T_bar = np.asarray(mean_transmissions(jnp.asarray(T), mean))
    np.testing.assert_allclose(np.asarray(ov.mean_transmission), T_bar, rtol=1e-14)
    known = np.broadcast_to(np.mean(T[0] * T[1], axis=axes, keepdims=True), (N_s, N_v))  # the known mean of the total
    np.testing.assert_allclose(np.broadcast_to(T_bar[-1], (N_s, N_v)), known, rtol=1e-14)
    if mean == "redshift":  # the per-pixel ensemble mean
        np.testing.assert_allclose(T_bar[:2], T.mean(axis=1), rtol=1e-14)
    assert np.max(np.abs(T_bar[-1] / (T_bar[0] * T_bar[1]) - 1)) > 1e-3, "<T_1 T_2> != <T_1><T_2>"
    for d in (ov.delta_terms["1"], ov.delta_terms["2"], ov.total):
        assert np.max(np.abs(np.asarray(d).mean(axes))) < 1e-15, "<delta> = 0 over the set of the mode"
    shared = np.max(np.abs(np.asarray(ov.total).mean(0)))  # the pattern shared by the samples
    assert (shared < 1e-15) if mean == "redshift" else (shared > 1e-2), "only 'redshift' removes the drift along v"
    along = np.max(np.abs(np.asarray(ov.total).mean(1)))  # the mean along one sample
    assert (along < 1e-15) if mean == "skewer" else (along > 1e-2), "only 'skewer' removes the k_par = 0 mode"
    C = np.asarray(ov.C_per_pixel)
    assert C.shape == ((N_s, N_v) if mean == "skewer" else (1, N_v))
    d12 = np.asarray(ov.delta_terms["12"])
    np.testing.assert_allclose(
        np.broadcast_to(C, (N_s, N_v)), np.broadcast_to(d12.mean(axes, keepdims=True), (N_s, N_v)), rtol=1e-12, atol=1e-16
    )
    recon = (sum(np.asarray(v) for v in ov.delta_terms.values()) - C) / (1 + C)
    assert np.max(np.abs(recon - np.asarray(ov.total))) < 1e-15
    st = OverfluxStatistics1D(ov, 2.0).compute_xi1d()
    for tot, orders in ((st.Pk_total, st.Pk_total_by_order), (st.xi_total, st.xi_total_by_order)):
        sc = float(np.max(np.abs(np.asarray(tot))))
        assert np.max(np.abs(sum(np.asarray(v) for v in orders.values()) - np.asarray(tot))) < 1e-13 * sc
        assert np.max(np.abs(np.asarray(orders[1]))) < 1e-13 * sc, "order 1 vanishes"
    st3 = OverfluxStatistics3D(ov, 2.0, 1.0, grid_shape=(5, 8)).compute_p3d()  # the samples as a 5 x 8 lattice
    sc = float(np.max(np.asarray(st3.Pk3d_total)))
    assert np.max(np.abs(np.asarray(st3.Pk3d_total_from_terms) - np.asarray(st3.Pk3d_total))) < 1e-12 * sc
    assert np.max(np.abs(np.asarray(st3.Pk3d_total_by_order[1]))) < 1e-12 * sc, "order 1 vanishes in 3D"
    # an ensemble split in two: the same overflux with the mean of the whole ensemble
    halves = [
        DeltaFieldBuilder(
            tau[:, h], labels=["1", "2"], mean=mean, mean_transmission=T_bar[:, h] if mean == "skewer" else T_bar
        ).build()
        for h in (slice(0, 25), slice(25, None))
    ]
    np.testing.assert_allclose(
        np.concatenate([np.asarray(h.total) for h in halves]), np.asarray(ov.total), rtol=1e-13, atol=1e-15
    )
    with pytest.raises(ValueError, match="mean_transmission"):
        DeltaFieldBuilder(tau, mean_transmission=T_bar[:2])
    with pytest.raises(ValueError, match="mean must be"):
        DeltaFieldBuilder(tau, mean="per_pixel")  # the old name, removed
    bad = np.tile(a_pix, (N_s, 1))
    bad[3] *= 1.0 + 1e-6  # one sample on another redshift grid
    with pytest.raises(ValueError, match="shared"):
        DeltaFieldBuilder(tau, mean="redshift", grid=bad)
    with pytest.raises(ValueError, match="shared"):
        mean_transmissions(jnp.asarray(T), "redshift", grid=bad)
    np.testing.assert_array_equal(check_shared_grid(bad[:3] * (1 + 1e-14)), bad[0] * (1 + 1e-14))  # rounding passes


@pytest.mark.parametrize("mean", ["redshift", "global", "box", "skewer"])
def test_an_external_mean_flux(mean):
    """``mean_flux`` (``overflux.set_mean_flux``): an external mean flux in place of the measured T_bar, in every
    ``MEAN_MODES`` mode. A number sets the mean of the total (the observed flux; the lines keep theirs), and of the line
    too with one line; a list sets each line and the total (None: measured); an array per pixel broadcasts. The same
    through ``ensemble_mean_transmissions``, ``mean_transmissions`` (NumPy and JAX) and ``DeltaFieldBuilder``; delta =
    T / F_bar - 1; the decomposition stays exact at every pixel and in P1D (by order), though <delta> != 0; P1D at k != 0
    is the measured one times (T_bar / F_bar)^2 with one global mean; bad values raise."""
    from skewerjax_stats import decompose_1d, ensemble_mean_transmissions, mean_transmissions, overflux_check, p1d_from_tau

    rng = np.random.default_rng(11)
    n, N_s, N_v = 2, 12, 32
    tau = rng.gamma(2.0, 0.3, (n, 2, N_s, N_v))
    tau[:, 1] *= 0.1
    T = np.exp(-tau)
    ref = ensemble_mean_transmissions(T, mean)
    one = ensemble_mean_transmissions(T, mean, mean_flux=0.7)
    assert one.shape == ref.shape and np.all(one[:, -1] == 0.7)
    np.testing.assert_array_equal(one[:, :2], ref[:, :2])
    rows = ensemble_mean_transmissions(T, mean, mean_flux=[None, 0.95, 0.6])
    np.testing.assert_array_equal(rows[:, 0], ref[:, 0])
    assert np.all(rows[:, 1] == 0.95) and np.all(rows[:, 2] == 0.6)
    per_pixel = np.linspace(0.6, 0.8, N_v)
    np.testing.assert_array_equal(
        ensemble_mean_transmissions(T, mean, mean_flux=per_pixel)[:, -1], np.broadcast_to(per_pixel, (n, N_s, N_v))
    )
    assert np.all(ensemble_mean_transmissions(T[:, :1], mean, mean_flux=0.7) == 0.7), "one line: the line is the total"
    for x in (T[0], jnp.asarray(T[0])):
        m = mean_transmissions(x, mean, mean_flux=0.7)
        assert type(m) is type(mean_transmissions(x, mean)) and np.allclose(np.asarray(m)[-1], 0.7)
    delta = np.concatenate([T, T.prod(axis=1, keepdims=True)], axis=1) / one - 1
    check = overflux_check(delta, one, mean=mean)
    assert check["decomposition_error"] < 1e-14 and check["mean_delta_level"][-1] > 1e-3, "exact, but <delta_tot> != 0"
    ov = DeltaFieldBuilder(tau[0], labels=["1", "2"], mean=mean, mean_flux=0.7).build()
    np.testing.assert_allclose(np.asarray(ov.total), T[0].prod(0) / 0.7 - 1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(ov.delta_terms["1"]),
        np.asarray(DeltaFieldBuilder(tau[0], labels=["1", "2"], mean=mean).build().delta_terms["1"]),
    )
    C = np.asarray(ov.C_per_pixel)
    recon = (sum(np.asarray(v) for v in ov.delta_terms.values()) - C) / (1 + C)
    assert np.max(np.abs(recon - np.asarray(ov.total))) < 1e-6
    rec = decompose_1d(tau[0], 2.0, mean=mean, mean_flux=0.7)
    sc = float(np.max(np.abs(rec["P_total"])))
    assert np.max(np.abs(np.asarray(rec["P_order"]).sum(0) - np.asarray(rec["P_total"]))) < 1e-5 * sc
    _, p_ext = p1d_from_tau(tau[0, 0], 2.0, "global", mean_flux=0.5)
    _, p_ref = p1d_from_tau(tau[0, 0], 2.0, "global")
    np.testing.assert_allclose(np.real(p_ext), np.real(p_ref) * (T[0, 0].mean() / 0.5) ** 2, rtol=1e-4)
    for bad, match in ((-0.1, "positive"), (np.nan, "positive"), ([0.7, 0.7], "N_lines \\+ 1")):
        with pytest.raises(ValueError, match=match):
            ensemble_mean_transmissions(T, mean, mean_flux=bad)
        with pytest.raises(ValueError, match=match):
            DeltaFieldBuilder(tau[0], mean=mean, mean_flux=bad)


def test_the_desi_dr1_mean_flux():
    """``reference_data.mean_flux_desi_dr1``: the table's Lya F_bar at its redshifts, linear between them; f_SiIII the
    two nodes at z = 2.2 and 4.2 and a power law in 1 + z between them; A = f / (1 - F_bar) and the Si III mean
    F_bar ** A (an optically thin Si III, tau = A tau_Lya, in the mean field), the total their product; outside 2.2 to
    4.2 an error. The means enter ``ensemble_mean_transmissions`` as a list (notebook 04)."""
    from skewerjax_stats import ensemble_mean_transmissions
    from skewerjax_stats.reference_data import MEAN_FLUX_DESI_DR1 as R
    from skewerjax_stats.reference_data import mean_flux_desi_dr1

    assert R["z"].shape == R["F"].shape == R["F_err"][0].shape == R["F_err"][1].shape
    assert np.all(np.diff(R["F"]) < 0) and np.all((R["F"] > 0) & (R["F"] < 1))
    for z, F in zip(R["z"], R["F"]):
        assert mean_flux_desi_dr1(z)["lya"] == pytest.approx(F)
    for z, f in zip(R["f_SiIII"]["z"], R["f_SiIII"]["f"]):
        assert mean_flux_desi_dr1(z)["f_siiii"] == pytest.approx(f)
    m = mean_flux_desi_dr1(3.008)
    assert m["lya"] == pytest.approx(0.6851 + 0.008 * (0.6347 - 0.6851) / 0.2)
    p = np.log(0.0183 / 0.0152) / np.log(5.2 / 3.2)
    assert m["f_siiii"] == pytest.approx(0.0152 * (4.008 / 3.2) ** p)
    assert m["A_siiii"] == pytest.approx(m["f_siiii"] / (1 - m["lya"]))
    assert m["siiii"] == pytest.approx(np.exp(-m["A_siiii"] * -np.log(m["lya"]))) and 0.97 < m["siiii"] < 0.99
    assert m["total"] == pytest.approx(m["lya"] * m["siiii"])
    for z in (2.0, 4.5):
        with pytest.raises(ValueError, match="outside"):
            mean_flux_desi_dr1(z)
    T = np.exp(-np.random.default_rng(3).gamma(2.0, 0.3, (1, 2, 4, 8)))
    Tb = ensemble_mean_transmissions(T, "global", mean_flux=[m["lya"], m["siiii"], m["total"]])
    assert np.allclose(Tb[0, :, 0, 0], [m["lya"], m["siiii"], m["total"]])


def test_rescaling_tau_to_a_target_mean_flux():
    """``rescale_optical_depth``: one factor per line (along ``axis``) brings the mean transmission over every other axis
    to its target, also far from the measured one (x40, as Si III to the DESI DR1 mean); None keeps a line; rescaling
    again is the identity; a number for one line; bad targets, a line without absorption and a wrong count raise."""
    from skewerjax_stats import rescale_optical_depth

    rng = np.random.default_rng(5)
    tau = rng.gamma(0.6, 1.2, (1, 3, 16, 64))
    tau[:, 1] *= 1e-3  # a weak line: <T> = 0.9993
    tau[:, 2] *= 0.1
    targets = [0.68, 0.98, None]
    out, A = rescale_optical_depth(tau, targets, axis=1)
    assert out.shape == tau.shape and out.dtype == np.float64 and A[2] == 1.0 and A[1] > 20
    for j, F in enumerate(targets[:2]):
        assert np.exp(-out[:, j]).mean() == pytest.approx(F, rel=1e-10)
        np.testing.assert_allclose(out[:, j], A[j] * tau[:, j])
    np.testing.assert_array_equal(out[:, 2], tau[:, 2])
    again, A2 = rescale_optical_depth(out, targets, axis=1)
    np.testing.assert_allclose(A2, 1.0, rtol=1e-9)
    np.testing.assert_allclose(again, out, rtol=1e-9)
    one, (a,) = rescale_optical_depth(tau[0, :1], 0.5)
    assert np.exp(-one).mean() == pytest.approx(0.5, rel=1e-10) and a > 0
    for bad, match in (([1.2, None, None], r"\(0, 1\)"), ([0.0, None, None], r"\(0, 1\)"), ([0.7, 0.7], "target")):
        with pytest.raises(ValueError, match=match):
            rescale_optical_depth(tau, bad, axis=1)
    with pytest.raises(ValueError, match="tau = 0 everywhere"):
        rescale_optical_depth(np.zeros((1, 4)), [0.7])


def test_the_linear_power_spectrum_of_class():
    """``linear_power``: CLASS's P_lin(k, z) for a cosmology dict (TNG's), with the sigma_8 asked for, positive, the
    growth between two redshifts the same at every k on large scales (linear theory), in cMpc; ``class_parameters``
    maps the dict (flat by default, Omega_k from Omega_Lambda) and refuses one without an amplitude."""
    pytest.importorskip("classy")
    from skewerjax_stats import class_parameters, linear_power

    cosmo = {"Omega_Lambda": 0.6911, "Omega_m": 0.3089, "Omega_b": 0.0486, "h": 0.6774, "sigma_8": 0.8159, "n_s": 0.9667}
    k = np.geomspace(1e-3, 1e-2, 5)
    p3, p0 = linear_power(3.0, cosmo, k), linear_power(0.0, cosmo, k)
    assert abs(p3["sigma8"] - 0.8159) < 1e-3 and np.all(p3["P"] > 0) and p3["k"] is not None
    growth = p3["P"] / p0["P"]
    assert np.ptp(growth) < 1e-3 * growth.mean() and 0.05 < growth.mean() < 0.2, growth
    assert "Omega_k" not in class_parameters(cosmo, 3.0, 1.0)
    assert np.isclose(class_parameters({**cosmo, "Omega_Lambda": 0.68}, 3.0, 1.0)["Omega_k"], 1 - 0.3089 - 0.68)
    with pytest.raises(ValueError, match="sigma_8 or A_s"):
        class_parameters({key: v for key, v in cosmo.items() if key != "sigma_8"}, 3.0, 1.0)


def test_the_linear_power_spectrum_on_a_grid():
    """``linear_power_on_grid``: P_lin of CLASS averaged over the modes of every bin of a grid with their half-space
    weights, like a measurement (``GridStatistics3D.theory`` with P keys only, ``mode_k``): the same as a direct weighted
    mean of P_lin at every mode's |k|, isotropic (the wedges of one |k| bin differ only through their modes), NaN where
    the measurement is empty; xi keys are refused."""
    pytest.importorskip("classy")
    from skewerjax_stats import GridStatistics3D, linear_power, linear_power_on_grid
    from skewerjax_stats.binning import bin_index

    cosmo = {"Omega_Lambda": 0.6911, "Omega_m": 0.3089, "Omega_b": 0.0486, "h": 0.6774, "sigma_8": 0.8159, "n_s": 0.9667}
    shape, L = (6, 10, 6), np.array([60.0, 50.0, 60.0])
    grid = GridStatistics3D(shape, L, los_axis=1, pk_mu_edges=np.linspace(0.0, 1.0, 5), k_mu_edges=np.geomspace(0.1, 0.7, 5))
    out = linear_power_on_grid(grid, 2.0, cosmo, keys=("P_iso", "P_mu"))
    assert set(out) >= {"P_iso", "P_mu", "k", "P", "sigma8"} and "xi_mu" not in out
    km = grid.mode_k()
    assert km.shape == (6, 10, 4) and km[0, 0, 0] == 0.0
    # direct: P_lin at every mode (CLASS at the exact |k|), weighted by the rfft half-space weights
    kv = np.meshgrid(
        *[2 * np.pi * np.fft.fftfreq(n, d) for n, d in zip(shape[:2], L[:2] / shape[:2])],
        2 * np.pi * np.fft.rfftfreq(shape[2], L[2] / shape[2]),
        indexing="ij",
    )
    kpar = np.abs(kv[1]).ravel()
    k, live = km.ravel(), km.ravel() > 0
    Pk = np.zeros_like(k)
    Pk[live] = linear_power(2.0, cosmo, k[live])["P"]
    w = np.ones(km.shape)
    w[..., 1:-1] = 2.0  # the rfft modes standing for their conjugates (n_z even: the Nyquist plane once)
    w = w.ravel()
    mu = np.where(live, kpar / np.where(live, k, 1.0), 0.0)
    im, ik = bin_index(mu, grid.pk_mu_edges), bin_index(k, grid.k_mu_edges)
    for a in range(4):
        for b in range(4):
            sel = live & (im == a) & (ik == b)
            if sel.any():
                assert np.isclose(out["P_mu"][a, b], np.sum(w[sel] * Pk[sel]) / np.sum(w[sel]), rtol=1e-6)
            else:
                assert np.isnan(out["P_mu"][a, b]) and grid.n_modes["P_mu"][a, b] == 0
    with pytest.raises(ValueError, match="P only"):
        linear_power_on_grid(grid, 2.0, cosmo, keys=("xi_mu",))


def test_grid_statistics_on_an_anisotropic_lattice():
    """``GridStatistics3D`` on a lattice of skewers (a coarse transverse spacing, a fine one along the line of sight,
    sides of different lengths): xi in the isotropic, (r_par, r_perp) and mu bins equals a direct pair sum over the
    points' coordinates with minimum-image separations, without the k = 0 mode (the field minus its mean); P and xi are
    one Fourier pair (Parseval: xi(0) = sum_{k != 0} P / V)."""
    from skewerjax_stats import GridStatistics3D
    from skewerjax_stats.binning import bin_index

    shape, L = (4, 12, 3), np.array([8.0, 9.0, 7.5])
    rng = np.random.default_rng(11)
    d = 0.3 + rng.normal(size=shape)  # a non-zero mean: left out like the k = 0 mode
    edges = np.array([0.0, 1.0, 2.1, 3.3, 4.6])
    gs = GridStatistics3D(
        shape, L, los_axis=1, r_edges=edges, r_mu_edges=edges, rpar_edges=edges, rperp_edges=np.array([0.0, 1.5, 3.0, 4.6])
    )
    m = gs.measure(d)
    dx = L / np.asarray(shape)
    pos = np.stack(np.meshgrid(*[np.arange(n) * h for n, h in zip(shape, dx)], indexing="ij"), -1).reshape(-1, 3)
    val = (d - d.mean()).ravel()
    sep = pos[None, :, :] - pos[:, None, :]
    sep = (sep + L / 2) % L - L / 2  # minimum image (a separation of L / 2 is its own image)
    prod = (val[:, None] * val[None, :]).ravel()
    r = np.sqrt((sep**2).sum(-1)).ravel()
    rpar, rperp = np.abs(sep[..., 1]).ravel(), np.hypot(sep[..., 0], sep[..., 2]).ravel()
    mu = np.where(r > 0, rpar / np.where(r > 0, r, 1.0), 0.0)

    def pair_mean(*idx_shape):
        idx = np.ravel_multi_index([np.where(i >= 0, i, 0) for i, _ in idx_shape], [n for _, n in idx_shape])
        ok = np.all([i >= 0 for i, _ in idx_shape], axis=0)
        n = int(np.prod([n for _, n in idx_shape]))
        c = np.bincount(idx[ok], minlength=n)
        return (np.bincount(idx[ok], prod[ok], minlength=n) / np.where(c > 0, c, np.nan)).reshape([n for _, n in idx_shape])

    nb = edges.size - 1
    np.testing.assert_allclose(m["xi_iso"], pair_mean((bin_index(r, edges), nb)), rtol=1e-12)
    np.testing.assert_allclose(
        m["xi_map"], pair_mean((bin_index(rpar, edges), nb), (bin_index(rperp, gs.rperp_edges), 3)), rtol=1e-12
    )
    imu = np.where(r > 0, bin_index(mu, gs.xi_mu_edges), -1)
    np.testing.assert_allclose(
        m["xi_mu"], pair_mean((imu, gs.xi_mu_edges.size - 1), (bin_index(r, edges), nb)), rtol=1e-12, equal_nan=True
    )
    f2 = np.abs(np.fft.fftn(d)) ** 2
    f2[0, 0, 0] = 0.0
    assert np.mean(val**2) == pytest.approx((gs.dV / gs.N * f2).sum() / gs.V, rel=1e-12), "xi(0) = sum_k P / V, k != 0"


def test_skewer_and_lattice_statistics():
    """``skewerjax_stats.lattice``: P1D and xi1D by one 1D FFT per skewer, an exact Fourier pair (xi1D(0) the variance,
    Parseval); on the lattice, P1D(k_par) = (1 / (L_x L_z)) sum_{k_perp} P3D(k_perp, k_par) exactly (the discrete form of
    int d^2k_perp / (2 pi)^2 P3D), and ``measure_lattice`` = ``GridStatistics3D.measure`` of the x-major skewers."""
    from skewerjax_stats import (
        lattice_grid,
        measure_lattice,
        on_lattice,
        skewer_p1d,
        skewer_xi1d,
    )
    from skewerjax_stats.fourier import rfft_multiplicity

    rng = np.random.default_rng(3)
    n_x, n_z, n, dv = 4, 6, 32, 2.5
    d = rng.normal(size=(n_x * n_z, n))
    k, P = skewer_p1d(d, dv)
    lags, xi = skewer_xi1d(d, dv)
    np.testing.assert_allclose(k, 2 * np.pi * np.fft.rfftfreq(n, dv)) and np.testing.assert_allclose(
        lags, dv * np.arange(n // 2 + 1)
    )
    np.testing.assert_allclose(xi[0], np.mean(d**2), rtol=1e-12)  # the variance
    np.testing.assert_allclose(xi[3], np.mean(d * np.roll(d, -3, axis=1)), rtol=1e-12)  # one lag, every skewer
    np.testing.assert_allclose(np.sum(rfft_multiplicity(n) * P) / (n * dv), np.mean(d**2), rtol=1e-12)  # Parseval
    L, d_perp = n * dv, (1.5, 2.0)  # comoving sides: the line of sight L, across n d_perp
    g = on_lattice(d, n_x, n_z)
    assert g.shape == (n_x, n, n_z) and np.array_equal(g[1, :, 2], d[1 * n_z + 2])
    F = np.fft.fftn(g)  # every mode: the lattice spectrum P3D = dV / N |F|^2 of this realisation
    dV = d_perp[0] * dv * d_perp[1]
    P3 = dV / g.size * np.abs(F) ** 2
    P1 = P3.sum(axis=(0, 2))[: n // 2 + 1] / (n_x * d_perp[0] * n_z * d_perp[1])
    np.testing.assert_allclose(P1, P, rtol=1e-12)
    gs = lattice_grid(n_x, n_z, n, L, d_perp, k_edges=np.linspace(0.1, 0.9, 5))
    assert gs.shape == (n_x, n, n_z) and np.allclose(gs.L, (n_x * 1.5, L, n_z * 2.0))
    np.testing.assert_array_equal(measure_lattice(d, gs)["P_iso"], gs.measure(g)["P_iso"])


def test_bin_centres():
    """``bin_centres``: the arithmetic midpoint ("linear"), the geometric mean ("log", the midpoint where the lower edge
    is 0), or the weighted centres of the measurement ("weighted", returned as given); a bad mode raises."""
    from skewerjax_stats import X_BIN_MODES, bin_centres

    e = np.array([0.0, 1.0, 4.0, 16.0])
    np.testing.assert_allclose(bin_centres(e, "linear"), [0.5, 2.5, 10.0])
    np.testing.assert_allclose(bin_centres(e, "log"), [0.5, 2.0, 8.0])  # sqrt(1 x 4), sqrt(4 x 16); edge 0: linear
    w = np.array([0.7, 2.2, 9.1])
    np.testing.assert_array_equal(bin_centres(e, "weighted", w), w)
    assert X_BIN_MODES == ("weighted", "linear", "log")
    with pytest.raises(ValueError, match="x_bin"):
        bin_centres(e, "middle")
    with pytest.raises(ValueError, match="weighted"):
        bin_centres(e, "weighted")


def test_redshift_mean_groups_the_pixels_by_scale_factor():
    """``mean="redshift"`` is the mean over the pixels at the same scale factor (``redshift_groups``): on a grid of
    distinct scale factors the mean at each pixel, exactly as without a grid; on one snapshot (every pixel at the same a)
    the global mean; on a grid with repeated values the mean over each group. ``overflux_check`` with the same grid finds
    <delta> = 0 over each group."""
    from skewerjax_stats import (
        ensemble_mean_transmissions,
        mean_transmissions,
        overflux_check,
        redshift_groups,
    )

    rng = np.random.default_rng(11)
    tau = rng.gamma(2.0, 0.3, (3, 2, 20, 16))  # (n_real, N_lines, N_samples, N_pix)
    T = np.exp(-tau)
    distinct, snapshot = 0.25 * np.exp(-np.arange(16) * 1e-3), np.full(16, 0.2495)
    mixed = np.repeat([0.25, 0.24, 0.23, 0.22], 4)
    assert redshift_groups(distinct) is None and np.all(redshift_groups(snapshot) == 0)
    assert np.array_equal(redshift_groups(mixed[::-1]), np.repeat([3, 2, 1, 0], 4)[::-1])
    for grid in (None, distinct):  # bit for bit as before
        assert np.array_equal(ensemble_mean_transmissions(T, "redshift", grid=grid), ensemble_mean_transmissions(T, "redshift"))
        assert np.array_equal(np.asarray(mean_transmissions(T[0], "redshift", grid=grid)), np.asarray(mean_transmissions(T[0])))
    glob = ensemble_mean_transmissions(T, "global")
    np.testing.assert_allclose(ensemble_mean_transmissions(T, "redshift", grid=snapshot), glob, rtol=1e-14)
    np.testing.assert_allclose(
        np.asarray(mean_transmissions(T[0], "redshift", grid=snapshot)),
        np.asarray(mean_transmissions(T[0], "global")),
        rtol=1e-14,
    )
    Tb = ensemble_mean_transmissions(T, "redshift", grid=mixed)
    full = np.concatenate([T, T.prod(1, keepdims=True)], 1)
    for g in range(4):
        sl = slice(4 * g, 4 * g + 4)
        np.testing.assert_allclose(Tb[0, :, 0, sl], full[..., sl].mean(axis=(0, 2, 3))[:, None].repeat(4, 1), rtol=1e-14)
    delta = full / Tb - 1
    chk = overflux_check(delta, Tb, "redshift", grid=mixed)
    assert chk["mean_delta_level"].max() < 1e-15 and chk["C_error"] < 1e-15
    assert overflux_check(delta, Tb, "redshift")["mean_delta_level"].max() > 1e-3, "per pixel: not the set of this grid"
    ov = DeltaFieldBuilder(tau[0], mean="redshift", grid=snapshot).build()
    np.testing.assert_allclose(np.asarray(ov.mean_transmission), np.asarray(mean_transmissions(T[0], "global")), rtol=1e-14)


@pytest.mark.parametrize("n_lines", [3, 4])
@pytest.mark.parametrize("mean", ["redshift", "skewer"])
def test_decomposition_of_n_lines(n_lines, mean):
    """Any number of lines (``DeltaFieldBuilder`` with the default labels "1" .. "N"): every non-empty subset of lines is
    a term (2^N - 1), the correlator C = T_bar / prod_j T_bar_j - 1 equals sum_{|A| >= 2} <delta_A> over the set of the
    mode, the decomposition delta_tot = [sum_A delta_A - C] / (1 + C) is exact at every pixel, and P1D, xi1D (and P3D)
    of the total split into the orders 0 .. 2N, which add up to the total to rounding, with order 1 zero; the same
    through ``decompose_1d`` and ``overflux_check``."""
    from itertools import combinations

    from skewerjax_stats import decompose_1d, overflux_check

    rng = np.random.default_rng(10 + n_lines)
    N_s, N_v = 30, 48
    base = 0.3 * rng.gamma(2.0, 0.5, (N_s, N_v))
    tau = np.stack([(0.4 + 0.2 * j) * base + 0.15 * rng.gamma(2.0, 0.5, (N_s, N_v)) for j in range(n_lines)])
    ov = DeltaFieldBuilder(tau, mean=mean).build()
    assert ov.labels == [str(j + 1) for j in range(n_lines)] and len(ov.subset_keys) == 2**n_lines - 1
    axes = MEAN_AXES[mean]
    corr = sum(
        np.asarray(ov.delta_terms["".join(A)]).mean(axes, keepdims=True)
        for r in range(2, n_lines + 1)
        for A in combinations(ov.labels, r)
    )
    C = np.asarray(ov.C_per_pixel)
    np.testing.assert_allclose(np.broadcast_to(C, (N_s, N_v)), np.broadcast_to(corr, (N_s, N_v)), rtol=1e-12, atol=1e-16)
    recon = (sum(np.asarray(v) for v in ov.delta_terms.values()) - C) / (1 + C)
    assert np.max(np.abs(recon - np.asarray(ov.total))) < 1e-14
    st = OverfluxStatistics1D(ov, 2.0).compute_xi1d()
    assert sorted(st.Pk_total_by_order) == list(range(2 * n_lines + 1))
    for tot, orders in ((st.Pk_total, st.Pk_total_by_order), (st.xi_total, st.xi_total_by_order)):
        sc = float(np.max(np.abs(np.asarray(tot))))
        assert np.max(np.abs(sum(np.asarray(v) for v in orders.values()) - np.asarray(tot))) < 1e-12 * sc
        assert np.max(np.abs(np.asarray(orders[1]))) < 1e-12 * sc, "order 1 vanishes"
        assert np.max(np.abs(np.asarray(orders[2 * n_lines]))) > 0, "the highest order is there"
    st3 = OverfluxStatistics3D(ov, 2.0, 1.0, grid_shape=(5, 6)).compute_p3d()
    sc = float(np.max(np.asarray(st3.Pk3d_total)))
    assert np.max(np.abs(np.asarray(st3.Pk3d_total_from_terms) - np.asarray(st3.Pk3d_total))) < 1e-12 * sc
    s = decompose_1d(tau, 2.0, mean=mean)
    assert s["P_order"].shape[0] == 2 * n_lines + 1
    np.testing.assert_allclose(s["P_total"], np.asarray(st.Pk_total), rtol=1e-12)
    T = np.exp(-tau)
    Tb = np.asarray(ov.mean_transmission)
    Tb = Tb if Tb.ndim == 3 else np.broadcast_to(Tb[:, None], (n_lines + 1, N_s, N_v))
    delta = np.concatenate([T, T.prod(0)[None]]) / Tb - 1
    chk = overflux_check(delta[None], Tb[None], mean)
    assert chk["C_error"] < 1e-14 and chk["decomposition_error"] < 1e-14 and np.max(chk["mean_delta_level"]) < 1e-14


def test_periodic_ranges_of_the_statistics():
    """The periodicity audit of the statistics: the 3D maps and wedges stop at L / 2 (minimum-image separations of
    ``GridStatistics3D``, the rows of ``lattice_grid`` up to half the period, bins beyond cut by ``full_coverage``); the
    1D lags of ``skewer_xi1d`` and ``OverfluxStatistics1D`` run up to v_per / 2 (the separation of the nearest images);
    the mesh wraps every deposit (``test_fields.py::test_mass_conservation_and_periodic_wrap``)."""
    from skewerjax_stats import GridStatistics3D, lattice_grid, skewer_p1d, skewer_xi1d

    L, n = 12.0, 8
    gs = GridStatistics3D((n,) * 3, L)
    assert gs.r_edges[-1] <= L / 2 + 1e-12 and gs.r_mu_edges[-1] <= L / 2 + 1e-12
    assert np.nanmax(gs.rpar) <= L / 2 + 1e-12 and np.nanmax(gs.rpar_map) <= L / 2 + 1e-12, (
        "the rows of the map: |r_par| <= L / 2"
    )
    lat = lattice_grid(4, 4, 16, L, 3.0, k_edges=np.linspace(0.5, 1.0, 3), log=None)
    assert np.isclose(lat.rpar[-1], L / 2) and lat.rpar.size == 16 // 2 + 1, "one row per separation j dv, j = 0 .. N / 2"
    assert lat.r_edges[-1] <= L / 2 + 1e-12
    rng = np.random.default_rng(0)
    d, dv = rng.normal(size=(5, 64)), 2.5
    lags, _ = skewer_xi1d(d, dv)
    k, _ = skewer_p1d(d, dv)
    assert lags[-1] == pytest.approx(64 * dv / 2) and k[-1] == pytest.approx(np.pi / dv), "lags to v_per / 2, k to pi / dv"
    ov = DeltaFieldBuilder(rng.uniform(0.1, 1.0, (1, 5, 64))).build()
    st = OverfluxStatistics1D(ov, dv).compute_xi1d()
    assert np.max(np.abs(np.asarray(st.lags))) == pytest.approx(64 * dv / 2), "centred lags within +- v_per / 2"


def test_the_line_cross_term_C_is_resolved_in_any_precision():
    """C = T_bar / prod_j T_bar_j - 1 of a strong and a weak, correlated line is ~1e-6: below the rounding of float32
    means. ``DeltaFieldBuilder`` and ``ensemble_mean_transmissions`` form the means and C in float64 on the host, so C
    equals its float64 value and C = sum_{|A| >= 2} <delta_A> holds far below C, whatever the precision of the fields."""
    from skewerjax.config import real_dtype

    from skewerjax_stats import mean_transmissions, overflux_check

    rng = np.random.default_rng(11)
    g = rng.normal(size=(64, 512))
    tau = np.stack([0.3 * np.exp(0.8 * g), 2e-3 * np.exp(0.8 * np.roll(g, 3, axis=1))])  # Lya-like, a weak metal
    T64 = np.exp(-tau)
    Tb64 = mean_transmissions(T64, "global")
    C64 = Tb64[-1, 0] / np.prod(Tb64[:-1, 0]) - 1.0
    ov = DeltaFieldBuilder(jnp.asarray(tau, real_dtype()), labels=["a", "b"], mean="global").build()
    assert ov.C_per_pixel.dtype == np.float64 and 1e-7 < abs(C64) < 1e-5
    np.testing.assert_allclose(ov.C_per_pixel, C64, rtol=1e-3)  # the float32 rounding of tau only
    pair = float(np.mean(np.asarray(ov.delta_terms["ab"], dtype=np.float64)))
    assert abs(pair - float(ov.C_per_pixel[0, 0])) < 1e-2 * abs(C64)
    T32 = T64.astype(np.float32)  # float32 transmissions, as a float32 run gives them
    Tb = np.broadcast_to(mean_transmissions(T32, "global")[None, :, None, :], (1, 3) + T32.shape[1:])
    delta = np.concatenate([T32, T32.prod(0, keepdims=True)])[None] / Tb - 1.0
    chk = overflux_check(delta, Tb, "global")
    assert abs(chk["C"] - C64) < 1e-3 * abs(C64) and chk["C_error"] < 1e-3 * abs(C64)


def test_binned_mean_in_blocks(monkeypatch):
    """binned_mean holds at most _BIN_BLOCK partial sums (chunks x bins): with fewer, longer chunks it gives the result
    of the chunks of _BIN_CHUNK to rounding, and the float64 sums of numpy, for scalar and trailing-axis values (the
    memory and time bound of 256^2 TNG50 lattices: chunks of 4096 would make ~1.6e10 partial sums per call)."""
    from skewerjax_stats import binning

    rng = np.random.default_rng(5)
    M, nb = 100_003, 37
    idx = rng.integers(-1, nb, M)
    for shape in ((M,), (M, 3)):
        v = rng.normal(1.0, 0.3, shape).astype(np.float32)
        w = rng.uniform(0.5, 1.5, shape).astype(np.float32)
        ok = idx >= 0
        wf = np.where(ok.reshape((-1,) + (1,) * (v.ndim - 1)), w, 0.0).astype(np.float64)
        W_ref = np.stack([wf[idx == b].sum(0) for b in range(nb)])
        S_ref = np.stack([(wf * v)[idx == b].sum(0) for b in range(nb)])
        one = [np.asarray(x) for x in binning.binned_mean(jnp.asarray(v), jnp.asarray(idx), jnp.asarray(w), nb)]
        monkeypatch.setattr(binning, "_BIN_BLOCK", 3 * nb * int(np.prod(shape[1:])))  # 3 chunks of ~33,000 (not 25 of 4096)
        jax.clear_caches()
        many = [np.asarray(x) for x in binning.binned_mean(jnp.asarray(v), jnp.asarray(idx), jnp.asarray(w), nb)]
        monkeypatch.undo()
        jax.clear_caches()
        tol = 1e-12 if v.dtype == np.float64 and jax.config.jax_enable_x64 else 2e-6
        np.testing.assert_allclose(many[1], W_ref, rtol=tol)
        np.testing.assert_allclose(many[0], S_ref / W_ref, rtol=tol)
        np.testing.assert_allclose(many[0], one[0], rtol=tol)


# ----------------------------------------------------------------------------------------------------
# The r bins of the 3D statistics (``binning.set_r_edges``, ``set_rperp_edges``) and the full-coverage limits of every
L_R, N_SK_R, N_PIX_R = 32.0, 8, 16  # a small lattice of skewers: d_perp = 4, the line of sight 2 cMpc (d_los < d_perp)
D_PERP_R, D_LOS_R = L_R / N_SK_R, L_R / N_PIX_R


def _lattice(r_edges, rperp_edges, n_los=N_PIX_R):
    k_f = 2 * np.pi / L_R
    k_nyq = min(np.pi / D_PERP_R, np.pi * n_los / L_R)
    k = set_k_edges(k_f, k_1=1.5 * k_f, k_2=k_nyq, k_max=k_nyq, dk_factor=1.0)
    return lattice_grid(N_SK_R, N_SK_R, n_los, L_R, D_PERP_R, k_edges=k, r_edges=r_edges, rperp_edges=rperp_edges)


def test_the_occupancy_is_the_grid_counts():
    """``info["n_lags"]`` (the separation vectors per bin) equals ``GridStatistics3D``'s counts on the same lattice, and
    ``info["r_mean"]`` its separation-weighted centres; the r_perp occupancy times n_los is the map summed over its rows."""
    e, inf = set_r_edges(D_PERP_R, D_LOS_R, L=L_R, r_1=2 * D_PERP_R, r_2=L_R / 2, dr_factor=1.0, info=True)
    q, iq = set_rperp_edges(D_PERP_R, L=L_R, r_1=2 * D_PERP_R, r_2=L_R / 2, dr_factor=0.5, info=True)
    g = _lattice(e, q)
    np.testing.assert_array_equal(np.asarray(g.n_lags["xi_iso"]), inf["n_lags"])
    np.testing.assert_allclose(g.r_iso, inf["r_mean"], rtol=1e-5)
    np.testing.assert_array_equal(np.asarray(g.n_lags["xi_map"]).sum(axis=0), iq["n_lags"] * N_PIX_R)
    assert inf["n_lags"].sum() == np.sum(np.asarray(g.n_lags["xi_iso"])) and np.all(inf["n_lags"] > 0)
    # the first range: one distinct separation per bin, edges halfway between them (d_los = 2, d_perp = 4: 2, 4, 4.47, 5.66, 6, ...)
    assert np.all(inf["n_distinct"][: inf["n_sep"]] == 1) and inf["n_sep"] >= 4
    np.testing.assert_allclose(g.r_iso[:3], [2.0, 4.0, np.sqrt(20.0)], rtol=1e-6)
    # a cubic grid (d_perp = d_los): box_grid counts alike
    gb = box_grid(
        16, 16.0, k_edges=np.array([0.3, 1.0, 3.0]), r_edges=(eb := set_r_edges(1.0, 1.0, L=16.0, r_1=3.0, r_2=8.0)), log=None
    )
    np.testing.assert_array_equal(
        np.asarray(gb.n_lags["xi_iso"]), set_r_edges(1.0, 1.0, L=16.0, r_1=3.0, r_2=8.0, info=True)[1]["n_lags"]
    )
    assert eb[0] == 0.5 and gb.r_iso[0] == 1.0  # the first bin: r = dx alone (6 vectors)


def test_the_first_bins():
    """r_perp: the first bin, [0, d_perp / 2), holds r_perp = 0 alone (the same skewer); |r|: the zero lag (the variance)
    is in no bin, the first bin holds the smallest separation alone."""
    q = set_rperp_edges(D_PERP_R, L=L_R, r_1=3 * D_PERP_R, r_2=L_R / 2)
    e = set_r_edges(D_PERP_R, D_LOS_R, L=L_R, r_1=2 * D_PERP_R, r_2=L_R / 2)
    assert q[0] == 0.0 and q[1] == 0.5 * D_PERP_R and e[0] == 0.5 * D_LOS_R
    g = _lattice(e, q)
    assert g.rperp[0] == 0.0 and np.all(np.asarray(g.rperp_map)[:, 0] == 0.0)
    np.testing.assert_array_equal(np.asarray(g.n_lags["xi_map"])[:, 0].sum(), N_PIX_R)  # one skewer: its own N_PIX_R offsets
    assert np.asarray(g.n_lags["xi_iso"])[0] == 2 and np.isclose(g.r_iso[0], D_LOS_R)  # +- d_los, no zero lag
    lim = g.limits()
    assert lim["r_min"] == D_LOS_R and g.r_iso[0] >= lim["r_min"] * (1 - 1e-6)  # no point below the shaded r_min


@pytest.mark.parametrize("n_log", [0, 4])
def test_the_edges_reach_r_max(n_log):
    """Steps of dr_factor x the spacing to r_2 (the last one ending exactly there), then n_log log bins to r_max (default
    L_R / 2); r_2 >= r_max: steps to r_max; r_2 < r_max needs n_log >= 1."""
    r_2 = 0.5 * L_R if n_log == 0 else 8.0
    e, inf = set_r_edges(D_PERP_R, D_LOS_R, L=L_R, r_1=D_PERP_R, r_2=r_2, dr_factor=0.5, n_log=n_log, info=True)
    assert e[-1] == 0.5 * L_R and inf["r_max"] == 0.5 * L_R and np.all(np.diff(e) > 0)
    assert inf["r_2"] == r_2 and r_2 in e and inf["n_log"] == n_log
    q, iq = set_rperp_edges(D_PERP_R, L=L_R, r_1=D_PERP_R, r_2=r_2, r_max=12.0, n_log=n_log, info=True)
    assert q[-1] == min(12.0, 0.5 * L_R) and np.all(iq["n_lags"] > 0)
    if n_log:
        np.testing.assert_allclose(e[-n_log - 1 :], np.geomspace(r_2, 0.5 * L_R, n_log + 1))
    with pytest.raises(ValueError, match="n_log"):
        set_r_edges(D_PERP_R, D_LOS_R, L=L_R, r_1=D_PERP_R, r_2=8.0, n_log=0)
    with pytest.raises(ValueError, match="divide"):
        set_r_edges(3.0, D_LOS_R, L=L_R, r_1=D_PERP_R, r_2=L_R / 2)


def test_no_empty_bins():
    """Steps finer than the spacing between the distinct separations leave empty bins: merged into the next one by
    default (``n_merged``), kept and counted with ``merge_empty=False``."""
    kw = dict(L=L_R, r_1=0.0, r_2=L_R / 2, dr_factor=0.1)
    e, inf = set_rperp_edges(D_PERP_R, info=True, **kw)
    k, ink = set_rperp_edges(D_PERP_R, merge_empty=False, info=True, **kw)
    assert inf["n_empty"] == 0 and np.all(inf["n_lags"] > 0) and inf["n_merged"] > 0
    assert ink["n_empty"] == inf["n_merged"] and k.size - e.size == inf["n_merged"] and e[-1] == k[-1] == L_R / 2
    assert inf["n_lags"].sum() == ink["n_lags"].sum()


def test_coverage_limits():
    """One rule for every figure that shades: k_min = 2 pi / L_R, k_max = the smallest Nyquist frequency, r_min = the
    smallest spacing, r_max = L_R / 2; ``lattice_limits`` and ``grid_limits`` equal the ``limits()`` of the grids they
    describe."""
    keys = ("k_min", "k_max", "r_min", "r_max")
    g = _lattice(None, None)
    ll = lattice_limits(L_R, D_PERP_R, N_PIX_R, 1000.0)
    assert {k: ll[k] for k in keys} == g.limits() == coverage_limits(L_R, (D_PERP_R, D_LOS_R, D_PERP_R))
    assert ll["r_min"] == D_LOS_R and ll["k_max"] == np.pi / D_PERP_R and ll["dr_iso"] == D_PERP_R
    gb = box_grid(16, 16.0, k_edges=np.array([0.3, 1.0, 3.0]), r_edges=np.arange(0, 8.5, 1.0), log=None)
    assert grid_limits(16, 16.0) == gb.limits() == dict(k_min=2 * np.pi / 16.0, k_max=np.pi, r_min=1.0, r_max=8.0)


# ----------------------------------------------------------------------------------------------------
# ``skewerjax_stats.theory``: the integral constraint against a brute-force 3D quadrature and closed forms, finite for the red
def _brute(xi, L, n=256):
    x = (np.arange(n) + 0.5) / n * L - L / 2
    r = np.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2)
    return float(np.mean(xi(r)))


def test_area_of_the_sphere_inside_the_cube():
    L = 2.0
    rng = np.random.default_rng(0)
    u = rng.normal(size=(1_000_000, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    for r in (0.5, 1.0, 1.2, np.sqrt(2.0), 1.5, 1.65, 1.72):
        frac = np.mean(np.all(np.abs(u * r) <= 1.0, axis=1))
        got = float(sphere_area_in_cube(np.array([r]), L)[0]) / (4 * np.pi * r**2)
        assert got == pytest.approx(frac, abs=2e-3), r
    assert float(sphere_area_in_cube(np.array([1.8]), L)[0]) == 0.0
    a, b = sphere_area_in_cube(np.array([np.sqrt(2.0) * (1 - 1e-9), np.sqrt(2.0) * (1 + 1e-9)]), L)
    assert a == pytest.approx(b, rel=1e-6), "continuous across the first overlap of the caps"
    r = np.linspace(0, np.sqrt(3.0) * L / 2, 400001)
    assert np.trapz(sphere_area_in_cube(r, L), r) == pytest.approx(L**3, rel=1e-6), "the area integrates to the volume"


def test_integral_constraint_against_closed_forms_and_a_3d_quadrature():
    L = 150.0
    assert integral_constraint(lambda r: np.ones_like(r), L) == pytest.approx(1.0, rel=1e-10)
    for s in (20.0, 100.0):
        exact = (2 * np.pi * s**2) ** 1.5 / L**3 * erf(L / (2 * np.sqrt(2) * s)) ** 3
        assert integral_constraint(lambda r: np.exp(-(r**2) / (2 * s**2)), L) == pytest.approx(exact, rel=1e-10)
    xi = lambda r: r**-1.6
    assert integral_constraint(xi, L) == pytest.approx(_brute(xi, L), rel=2e-3), "the brute-force 3D quadrature"


def test_integral_constraint_of_the_red_toy_spectrum_is_finite():
    b = ToyBoxes(box_cMpc=150.0, n_s=-0.4, n_cells=128, n_real=1, bao_ratio=0.003, sigma_bao=1.0, r_bao=40.0)
    g = b.grf()
    xi = lambda r: np.asarray(g.correlation(r), dtype=float)
    bar = integral_constraint(xi, b.box_cMpc)
    assert np.isfinite(bar) and bar > 0
    assert bar == pytest.approx(_brute(xi, b.box_cMpc, 256), rel=5e-3)
    assert bar == pytest.approx(integral_constraint(xi, b.box_cMpc, n_panels=8192, nodes=12), rel=1e-5), "converged (narrow bump)"


def test_bao_maxima():
    r_d = 147.3
    k = bao_maxima(0.5, r_bao=r_d)
    np.testing.assert_allclose(k[:3] * r_d, [7.725, 14.066, 20.371], atol=1e-3)
    assert np.all(spherical_jn(0, k * r_d) > 0) and np.all(np.abs(spherical_jn(1, k * r_d)) < 1e-9)
    assert k[-1] <= 0.5 and np.all(np.diff(k) > 0)
    np.testing.assert_allclose(bao_maxima(0.5, r_bao=r_d, kms_per_cMpc=80.0), k / 80.0)
    assert bao_maxima(0.5, r_bao=r_d, k_min=0.12)[0] > 0.12
    b = ToyBoxes(box_cMpc=150.0, n_s=-0.4, n_cells=128, n_real=1, bao_ratio=0.003, sigma_bao=1.0, r_bao=40.0)
    g = b.grf()
    km = bao_maxima(np.pi / b.dx, window=g.bao_window, r_bao=b.r_bao)
    W = np.asarray(g.bao_window(km), dtype=float)
    h = 1e-3
    assert np.all(W > 0) and np.all(np.asarray(g.bao_window(km + h)) < W) and np.all(np.asarray(g.bao_window(km - h)) < W)
    assert np.mean(np.diff(km)) == pytest.approx(2 * np.pi / b.r_bao, rel=0.02), "one maximum per BAO period"
    np.testing.assert_allclose(km, bao_maxima(np.pi / b.dx, window=g.bao_window), atol=2e-5)
    with pytest.raises(ValueError, match="window"):
        bao_maxima(1.0)


def test_pair_imprint_along_the_line_of_sight():
    """P1D: the cross term goes as cos(k Delta), maxima at k = 2 pi n / Delta."""
    d = 2271.0
    k = pair_imprint(d, 0.03)
    np.testing.assert_allclose(k, 2 * np.pi * np.arange(1, k.size + 1) / d)
    assert k[-1] <= 0.03 < k[-1] + 2 * np.pi / d, "every maximum within the range"
    np.testing.assert_allclose(np.cos(k * d), 1.0)
    np.testing.assert_allclose(pair_imprint(d, 0.03, n_harmonics=2), k[:2])
    assert pair_imprint(d, 0.03, k_min=k[2]).tolist() == k[3:].tolist(), "k_min excluded"
    assert pair_imprint(d, 2 * np.pi / d).size == 1 and pair_imprint(d, 0.99 * 2 * np.pi / d).size == 0
    assert pair_imprint(0.0, 1.0).size == 0, "no separation, no imprint"
    assert pair_imprint(d, 0.03, n_harmonics=1000).size == k.size


def test_pair_imprint_folds_with_the_period():
    """On the modes k = 2 pi m / P of a periodic box a separation and its nearest image are the same: cos(k Delta) =
    cos(k Delta_fold), so the imprint is that of the folded separation."""
    P = 3961.5
    d = 2271.0
    fold = P - d
    assert fold < P / 2 < d
    np.testing.assert_allclose(pair_imprint(d, 0.03, period=P), pair_imprint(fold, 0.03))
    np.testing.assert_allclose(pair_imprint(d + 2 * P, 0.03, period=P), pair_imprint(fold, 0.03))
    modes = 2 * np.pi * np.arange(1, 64) / P
    np.testing.assert_allclose(np.cos(modes * d), np.cos(modes * fold), atol=1e-9)
    assert pair_imprint(P, 1.0, period=P).size == 0, "a separation of a whole period: no imprint"
    np.testing.assert_allclose(pair_imprint(32.0, 1.0, kind="iso", period=51.67), pair_imprint(51.67 - 32.0, 1.0, kind="iso"))


def test_pair_imprint_in_the_isotropic_spectrum():
    """P(|k|): the average of cos(k mu Delta) over the directions is j_0(k Delta), and its maxima are those of ``bao_maxima``
    for a shell of radius Delta; compared with the direction average computed by brute force."""
    d = 32.0
    k = pair_imprint(d, 1.3, kind="iso")
    np.testing.assert_allclose(k * d, [7.725, 14.066, 20.371, 26.666, 32.956, 39.244], atol=2e-3)
    np.testing.assert_allclose(k, bao_maxima(1.3, r_bao=d))
    mu = (np.arange(4000) + 0.5) / 4000
    average = lambda q: np.mean(np.cos(q * d * mu))
    np.testing.assert_allclose([average(q) for q in k], spherical_jn(0, k * d), atol=1e-6)
    for q in k:
        assert average(q) > average(q - 1e-3) and average(q) > average(q + 1e-3), "a maximum of the direction average"
        assert average(q) > 0
    np.testing.assert_allclose(pair_imprint(d, 1.3, kind="iso", n_harmonics=3), k[:3])
    with pytest.raises(ValueError, match="kind"):
        pair_imprint(d, 1.3, kind="3d")
    with pytest.raises(ValueError, match="n_harmonics"):
        pair_imprint(d, 1.3, n_harmonics=0)


# ----------------------------------------------------------------------------------------------------
# The lattice of skewers through a periodic box (``skewerjax.core.skewers``): the columns (every stride-th, through the cell
BOXES = ToyBoxes(box_cMpc=8.0, n_cells=16, n_real=3, bao_ratio=1e-3)
STRIDE, P, N_PIX = (4, 4), 80, 64


def _bundle(cols, p=P, boxes=BOXES):
    pts = lattice_points(cols, boxes.dx, boxes.box_cMpc, boxes.n_cells, p)
    return SkewerBundle(
        spatial_points=jnp.asarray(pts), cosmologies=boxes.cosmology(), a0=1 / (1 + boxes.z), x0=0.0, ICs_defined_at_index=0
    )


def test_the_3d_grid_of_the_lattice():
    """The 3D statistics on the lattice of skewers in comoving units: a cube of side L, a pixel dv spanning dv / u, the
    (k_par, k_perp) rows the lattice's own modes, the (r_par, r_perp) rows one per pixel separation, every bin inside
    the full-coverage limits (the smallest Nyquist frequency, half the box)."""
    L = BOXES.box_cMpc
    period = float(velocity_span(_bundle([[0, 0]]), "exact")[0])
    u, dv = period / L, period / N_PIX
    d_perp = np.array(STRIDE, dtype=float) * BOXES.dx
    k_f = 2 * np.pi / L
    k_nyq = min(np.pi / dv * u, *(np.pi / d_perp))  # the sphere where every direction is available
    gs = lattice_grid(4, 4, N_PIX, L, d_perp, k_edges=set_k_edges(k_f, k_1=3.5 * k_f, k_2=3.0 / BOXES.sigma_bao, k_max=k_nyq))
    assert gs.shape == (4, N_PIX, 4) and np.allclose(gs.L, L) and gs.los_axis == 1
    assert gs.dx[1] == pytest.approx(dv / u), "a pixel spans dv / u cMpc"
    lim = lattice_limits(L, d_perp, N_PIX, period)
    assert lim["k_nyq"] == pytest.approx(k_nyq) and gs.k_edges[-1] == pytest.approx(k_nyq) and np.nanmax(gs.k_iso) <= k_nyq
    np.testing.assert_allclose(gs.kpar, k_f * np.arange(1, N_PIX // 2 + 1))  # the map: one row per mode k_par = 2 pi m / L
    half = L / 2  # xi of a periodic field: nothing beyond half the box
    for e in (gs.r_edges, gs.r_mu_edges, gs.rperp_edges):
        assert e[-1] <= half * (1 + 1e-9)
    # the (r_par, r_perp) map: one row per pixel separation j dv, j = 0 .. n_pix / 2, centred on it; r_perp columns of
    # the transverse spacing, the first holding the pairs on the same skewer (r_perp = 0)
    np.testing.assert_allclose(gs.rpar, np.arange(N_PIX // 2 + 1) * L / N_PIX, atol=1e-12)
    np.testing.assert_allclose(np.diff(gs.rperp_edges), d_perp.min())
    assert gs.rperp[0] == 0.0 and np.diff(gs.r_edges)[0] == pytest.approx(max(d_perp.max(), dv / u))
    assert lim["r_max"] == pytest.approx(half) and lim["r_perp_min"] == pytest.approx(d_perp.min())
    assert lim["k_par_max_skm"] == pytest.approx(np.pi / dv) and lim["k_par_min_skm"] == pytest.approx(2 * np.pi / period)
    np.testing.assert_allclose(lim["k_nyq_perp"], np.pi / d_perp)
    assert lim["dr_iso"] == pytest.approx(np.diff(gs.r_edges)[0])
    # explicit bins: used as given, every bin beyond the full-coverage limits cut (and reported)
    logs = []
    e = dict(
        k_edges=np.linspace(0.5 * k_f, 2 * k_nyq, 9),
        r_edges=np.arange(0.0, 0.75 * L + 2.0, 2.0),
        rperp_edges=np.arange(0.0, half + 2, 1.0),
    )
    ge = lattice_grid(4, 4, N_PIX, L, d_perp, **e, log=logs.append)
    assert ge.k_edges[-1] <= k_nyq and ge.r_edges[-1] <= half and ge.rperp_edges[-1] <= half and len(logs) == 3
    np.testing.assert_array_equal(ge.r_edges, e["r_edges"][e["r_edges"] <= half])
    assert lattice_grid(4, 4, BOXES.n_cells, L, d_perp, k_edges=e["k_edges"]).shape == (4, BOXES.n_cells, 4)


# ----------------------------------------------------------------------------------------------------
# The toy boxes of notebooks 01 and 02 (``simulations.ToyBoxes``) on a small grid: realisations regenerated from their
BOXES_2 = ToyBoxes(box_cMpc=8.0, n_cells=16, n_real=3, bao_ratio=1e-3)  # below R_max of this grid
STRIDE, P, N_PIX = (4, 4), 80, 64  # 16 skewers; cells of 40 km/s: pieces of W = 0.5 km/s


def _uniform(boxes):
    """The gas of realisation 0 made uniform: n = n_bar, T = T0, v = 0."""
    f = boxes.fields(0)
    n_bar = boxes.n_bar
    return dict(
        delta=np.zeros_like(f["delta"]),
        n={sp: np.full_like(f["delta"], n) for sp, n in n_bar.items()},
        T=np.full_like(f["T"], boxes.T0),
        v=np.zeros_like(f["v"]),
    )


@float64_only
def test_one_box_along_its_skewers():
    """One realisation along its lattice of skewers, normalised by the mean of its own skewers at each pixel (the
    default mean="redshift"): tau, the resolution check, the exact decomposition by order, Parseval for P1D, and the 3D
    statistics of each overflux on the lattice."""
    from skewerjax.core import velocity_span

    r = toy_lattice_statistics(BOXES_2, [0], STRIDE, P, N_PIX, decompose=True)  # the order-by-order decomposition: opt-in
    n_sk = lattice_columns(BOXES_2.n_cells, STRIDE).shape[0]
    m = len(LINE_IDS)
    assert m == 4 and r["tau"].shape == (1, m, n_sk, N_PIX)
    # the pieces are the cells' crossings, wide in velocity, integrated exactly: no warning (the report only informs)
    assert r["warnings"] == [[]] and np.all(r["resolution"][..., 0] > 0), "no resolution warning with the integrated profile"
    F = r["T"][0]
    assert 0 < F.prod(0).mean() < F.mean(axis=(1, 2)).min() < 1
    s = r["flux"]
    assert np.max(np.abs(s["P_order"].sum(0) - s["P_total"])) < 1e-10 * np.max(np.abs(s["P_total"]))
    sb = toy_tau(BOXES_2, 0, [[0, 0]], P, N_PIX)["bundle"]
    assert r["period"] == pytest.approx(float(velocity_span(sb, "exact")[0]), rel=1e-12)
    assert set(r["flux3d"]) == {*LINE_IDS, "total"} and r["p1d"]["p1d"].shape == (m + 1, N_PIX // 2 + 1)
    assert s["P_order"].shape[0] == 2 * m + 1, "orders 0 .. 2 N_lines"
    delta = F.prod(0) / F.prod(0).mean(axis=0) - 1
    np.testing.assert_allclose(r["delta"][0, -1], delta, atol=1e-12)
    assert abs(delta.mean()) < 1e-14 and r["check"]["decomposition_error"] < 1e-14
    w = np.r_[1.0, np.full(N_PIX // 2 - 1, 2.0), 1.0]  # rfft modes -> full grid
    assert np.sum(w * r["p1d"]["p1d"][-1]) / (N_PIX * r["dv"]) == pytest.approx(np.mean(delta**2), rel=1e-10)
    xi = r["flux3d"]["total"]["xi_iso"]
    assert np.isfinite(xi[0]) and xi[0] <= np.mean(delta**2) * (1 + 1e-12)  # bin 0 holds lag 0 and its neighbours


@pytest.mark.parametrize("mean", ["redshift", "global", "box", "skewer"])
@float64_only
def test_ensemble_normalisation_of_the_overflux(mean):
    """The explicit pipeline of notebook 02 in every mode of the mean transmission: T_bar over the pixels at the same
    redshift of every skewer of every box ("redshift", the default: the per-pixel ensemble mean on the shared grid of the
    lattice), over every pixel of every skewer of every box ("global"), of each box ("box") or along each skewer
    ("skewer"), so <delta> = 0 over the sets of the mode (``mean_delta_level``); C = T_bar / prod_j T_bar_j - 1 =
    sum_{|A| >= 2} <delta_A> over the same sets (``C_error``), the decomposition delta_tot = [sum_A delta_A - C] / (1 + C) is
    exact and order 1 vanishes; only "redshift" removes the pattern shared by every skewer (``mean_delta``)."""
    r = toy_lattice_statistics(BOXES_2, [0, 1, 2], STRIDE, P, N_PIX, mean=mean, decompose=True)
    T = np.moveaxis(r["T"], 1, 0)  # (N_lines, 3 boxes, N_sk, n_pix)
    T = np.concatenate([T, T.prod(0)[None]])  # the lines and the total
    axes = {"redshift": (1, 2), "global": (1, 2, 3), "box": (2, 3), "skewer": 3}[mean]
    T_bar = np.broadcast_to(T.mean(axis=axes, keepdims=True), T.shape)  # the known means of the mode
    np.testing.assert_allclose(np.moveaxis(r["T_bar"], 1, 0), T_bar, rtol=1e-13)
    assert np.all(np.diff(r["a_pix"]) < 0) and r["a_pix"][0] < 1 / (1 + BOXES_2.z), "a decreases with v"
    delta = T / T_bar - 1
    chk = r["check"]
    np.testing.assert_allclose(chk["mean_delta"], delta.mean(axis=(1, 2)), atol=1e-14)
    assert np.max(chk["mean_delta_level"]) < 1e-14, "<delta> = 0 over the sets of the mode"
    assert np.max(np.abs(delta.mean(axis=axes))) < 1e-14
    shared = np.max(np.abs(chk["mean_delta"]))
    assert (shared < 1e-14) if mean == "redshift" else (shared > 1e-4), "only 'redshift' removes the shared pattern"
    assert chk["C_error"] < 1e-14 and chk["decomposition_error"] < 1e-14, "C = sum <delta_A>, the decomposition exact"
    C = T_bar[-1] / np.prod(T_bar[:-1], axis=0) - 1
    assert chk["C"] == pytest.approx(C.mean(), rel=1e-10)
    e = r["flux"]
    for kind in ("P", "xi"):
        sc = np.max(np.abs(e[f"{kind}_total"]))
        assert np.max(np.abs(e[f"{kind}_order"].sum(0) - e[f"{kind}_total"])) < 1e-12 * sc
        assert np.max(np.abs(e[f"{kind}_order"][1])) < 1e-12 * sc, "order 1 vanishes over the sets of the mode"


# ----------------------------------------------------------------------------------------------------
# JAX-readiness of the statistics: every public numerical function of skewerjax_stats gives the eager result under
TOL = 1e-12
CASES = []  # (kind, name, fn -> (got, eager)), filled below


def rel(a, b):
    """max |a - b| / max |b| over the leaves of two pytrees (inf if shapes or finiteness differ)."""
    m = 0.0
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        dt = lambda z: np.complex128 if np.iscomplexobj(z) else np.float64
        x, y = np.asarray(x, dtype=dt(x)), np.asarray(y, dtype=dt(y))
        if x.shape != y.shape:
            return np.inf
        fin = np.isfinite(y)
        if not np.array_equal(np.isfinite(x), fin):
            return np.inf
        sc = max(float(np.max(np.abs(y[fin]), initial=0.0)), 1e-300)
        m = max(m, float(np.max(np.abs(x[fin] - y[fin]), initial=0.0)) / sc)
    return m


def check(name, kind, fn):
    CASES.append((kind, name, fn))


def jit_check(name, f, *args, static=()):
    check(name, "jit", lambda: (jax.jit(f, static_argnums=static)(*args), f(*args)))


def vmap_check(name, f, batch, in_axes=0):
    def run():
        got = jax.vmap(f, in_axes=in_axes)(*batch)
        n = jax.tree_util.tree_leaves(batch[0] if in_axes == 0 or in_axes[0] == 0 else batch[1])[0].shape[0]
        ax = in_axes if isinstance(in_axes, tuple) else (in_axes,) * len(batch)
        ref = [f(*[jax.tree_util.tree_map(lambda x: x[i], b) if a == 0 else b for b, a in zip(batch, ax)]) for i in range(n)]
        return got, jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *ref)

    check(name, "vmap", run)


rng = np.random.default_rng(11)
tau_b = jnp.asarray(rng.uniform(0, 2, size=(3, 4, 64)))
# flux, overflux, statistics, models
Fx = jnp.exp(-tau_b)
check(
    "overflux_terms",
    "jit",
    lambda: (jax.jit(overflux_terms, static_argnums=(1,))(Fx, ("a", "b", "c")), overflux_terms(Fx, ("a", "b", "c"))),
)
jit_check("equivalent_width_kms", lambda t: equivalent_width_kms(t, 2.0), tau_b)
vmap_check("equivalent_width_kms (skewers)", lambda t: equivalent_width_kms(t, 2.0), (jnp.moveaxis(tau_b, 1, 0),))
jit_check("xi_from_power", lambda P: fourier.xi_from_power(P, 64, 2.0), jnp.asarray(rng.normal(size=(4, 33))))
vmap_check("xi_from_power (skewers)", lambda P: fourier.xi_from_power(P, 64, 2.0), (jnp.asarray(rng.normal(size=(4, 33))),))
jit_check(
    "binned_mean",
    lambda v, i, w: binning.binned_mean(v, i, w, 5),
    jnp.asarray(rng.normal(size=50)),
    jnp.asarray(rng.integers(-1, 5, 50)),
    jnp.ones(50),
)
kk = jnp.linspace(1e-3, 0.08, 40)
jit_check("mcdonald_factor", lambda k, a: cm.mcdonald_factor(k, a), kk, 0.05)
vmap_check("mcdonald_factor (a batch)", lambda a: cm.mcdonald_factor(kk, a), (jnp.array([0.01, 0.05, -0.02]),))
jit_check("ma_factor", lambda k, a: cm.ma_factor(k, a, 0.1, 0.05, -0.02), kk, 0.01)
vmap_check(
    "ma_factor (k_auto batch, incl. inf)", lambda ka: cm.ma_factor(kk, 0.01, 0.1, ka, -0.02), (jnp.array([0.05, 0.1, jnp.inf]),)
)


@pytest.mark.parametrize("case", CASES, ids=[f"{k} {n}" for k, n, _ in CASES])
def test_jit_and_vmap_give_the_eager_result(case):
    kind, name, fn = case
    got, ref = fn()
    f64 = all(
        np.asarray(x).dtype in (np.float64, np.complex128)
        for x in jax.tree_util.tree_leaves((got, ref))
        if np.iscomplexobj(x) or np.issubdtype(np.asarray(x).dtype, np.floating)
    )
    # float64 results: the eager value to 1e-12; any float32 result (two routes, or float32 against a float64 reference):
    # float32 rounding
    assert rel(got, ref) <= (TOL if f64 else 2e-6), (kind, name, rel(got, ref))


# ----------------------------------------------------------------------------------------------------
# The remaining public functions: xi3D as the exact Fourier pair of P3D, its binnings, and P1D straight from tau
def test_xi3d_its_binnings_and_p1d_from_tau():
    from skewerjax_stats import DeltaFieldBuilder, OverfluxStatistics3D
    from skewerjax_stats.fourier import xi3d_from_power
    from skewerjax_stats.stats_1d import p1d_from_tau

    rng = np.random.default_rng(5)
    tau = rng.uniform(0.0, 1.0, (1, 6 * 6, 16))
    ov = DeltaFieldBuilder(tau, labels=["a"], mean="global").build()
    st3 = OverfluxStatistics3D(ov, 2.0, 1.0, grid_shape=(6, 6)).compute_p3d().compute_xi3d()
    d = np.asarray(ov.total).reshape(6, 6, 16)
    xi0 = np.asarray(st3.xi3d_total).real[3, 3, 8]  # the centred zero lag: the variance of the field
    assert np.isclose(xi0, np.mean(d**2), rtol=1e-4)
    xi = np.asarray(xi3d_from_power(jnp.asarray(st3.Pk3d_total), (6, 6, 16), 1.0 * 1.0 * 2.0)).real  # the pair, dV = dx dy dv
    np.testing.assert_allclose(xi, np.asarray(st3.xi3d_total).real, rtol=1e-5, atol=1e-8)
    assert st3.bin_p3d_kperp(n_kperp_bins=3) is not None and st3.bin_xi3d_rperp(n_rperp_bins=3) is not None
    k, p = p1d_from_tau(tau[0], 2.0)
    assert k.size == p.size == 8 and np.all(np.isfinite(p)) and k[0] > 0


# ----------------------------------------------------------------------------------------------------
# The GPU (JAX_PLATFORMS=cuda,cpu): the same numbers as the CPU
@pytest.mark.gpu
def test_the_gpu_gives_the_numbers_of_the_cpu():
    """The means per redshift, P1D and its orders, P and xi in 3D and the mesh, on either device, to the rounding of the
    precision (float32 products must not be TF32 ones, the default of recent GPUs: errors of 1e-4)."""
    from skewerjax_stats import (
        DeltaFieldBuilder,
        OverfluxStatistics1D,
        decompose,
        ensemble_mean_transmissions,
        lattice_grid,
        measure_lattice,
    )
    from skewerjax_stats.mesh import paint

    rng = np.random.default_rng(3)
    n, n_pix, L, dv = 12, 96, 30.0, 25.0
    tau = rng.lognormal(-1.0, 1.0, (2, n * n, n_pix))
    grid = lattice_grid(n, n, n_pix, L, L / n, k_edges=2 * np.pi / L * np.arange(0.5, n / 2 + 1))
    x, w = rng.uniform(0.0, L, (5000, 3)), rng.uniform(0.0, 2.0, 5000)

    dtype = np.float32 if is_float32() else np.float64  # the suite enables x64: the default would be float64

    def run():
        T = np.exp(-tau)[None]
        st = OverfluxStatistics1D(DeltaFieldBuilder(tau, labels=["1", "2"], mean="redshift", dtype=dtype).build(), dv)
        d1, d3 = st.compute_p1d().compute_xi1d().summary(), decompose(tau, dv, grid=grid, dtype=dtype)
        out = {"T_bar": ensemble_mean_transmissions(T, mean="redshift", grid=np.repeat(np.arange(n_pix // 2), 2))}
        out |= {f"1D {k}": d1[k] for k in ("P_order", "P_total", "xi_order")}
        out |= {f"3D {k}": d3[k] for k in ("P_iso_order", "P_iso_total", "xi_iso_total")}
        out |= {f"lattice {k}": v for k, v in measure_lattice(tau[0] - tau[0].mean(), grid).items() if k in ("P_iso", "xi_iso")}
        return {k: np.asarray(v) for k, v in (out | {"mesh": paint(x, w, (32,) * 3, L)}).items()}

    res = {}
    for platform in ("cpu", "gpu"):
        with jax.default_device(jax.devices(platform)[0]):
            res[platform] = run()
    bad = {k: rel(np.nan_to_num(v), np.nan_to_num(res["cpu"][k])) for k, v in res["gpu"].items()}
    assert all(e < tol(1e-12, 1e-5) for e in bad.values()), bad
