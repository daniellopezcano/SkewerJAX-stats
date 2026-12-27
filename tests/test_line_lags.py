"""xi of pairs of lines at their true separation in a periodic box (``line_lags``): the peaks, that nothing but the lags
changes, the bins in 3D against the existing estimators, the order 2 and what it leaves out, and every warning."""

import warnings

import numpy as np
import pytest

from skewerjax_stats import (
    DeltaFieldBuilder,
    LineSeparationWarning,
    OverfluxStatistics3D,
    check_line_separations,
    decompose_1d,
    decompose_fields,
    folded_lags,
    lattice_grid,
    line_xi1d,
    line_xi3d,
    skewer_p1d,
    skewer_xi1d,
    true_lags,
)

from helpers import tol

N, DV, NX = 64, 10.0, 8  # pixels of 10 km/s: a period of 640 km/s; 8 x 8 skewers
V, L = N * DV, 16.0  # [km/s], [cMpc]: u = 40 km/s per cMpc, pixels of 0.25 cMpc
IDS = ("ref", "inside", "wraps", "far", "blue")  # D < V / 2, V / 2 < D < V, D > V, D < 0
OFFSETS = np.array([0.0, 150.0, 430.0, 1500.0, -210.0])


def _tau(offsets=OFFSETS, seed=0):
    """tau (N_lines, N_sk, N) of one smooth periodic gas on the lattice, line j evaluated at v + offset_j (modulo V)."""
    rng = np.random.default_rng(seed)
    k = [2 * np.pi * np.fft.fftfreq(n, d) for n, d in ((NX, L / NX), (NX, L / NX), (N, L / N))]
    k2 = k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None] ** 2
    g = np.fft.ifftn(np.fft.fftn(rng.normal(size=(NX, NX, N))) * np.exp(-0.5 * k2 * 0.4**2)).real
    gas = np.exp(1.2 * g / g.std()).reshape(NX * NX, N)
    return np.stack([a * np.roll(gas, -int(round(q / DV)), axis=-1) for a, q in zip((0.4, 0.2, 0.15, 0.1, 0.12), offsets)])


def _grid(**kw):
    kw = dict(k_edges=np.linspace(0.3, 1.5, 5), r_edges=np.arange(0.0, L / 2 + 0.1, 1.0)) | kw
    return lattice_grid(NX, NX, N, L, L / NX, **kw)


def _fields(tau):
    ov = DeltaFieldBuilder(tau, labels=[str(i + 1) for i in range(len(tau))], mean="global").build()
    return np.stack([np.asarray(ov.delta_terms[k]) for k in ov.labels]), ov.C_per_pixel, np.asarray(ov.total), ov


def test_true_lags_only_relabels():
    xi = np.random.default_rng(1).normal(size=(3, N))
    centred = (np.arange(N) - N // 2) * DV
    for D in (0.0, 150.0, 433.0, 1500.0, -210.0):
        lags, y = true_lags(xi, D, DV)
        assert np.abs(lags - D).max() <= V / 2 + DV and np.all(np.diff(lags) == DV)
        assert np.array_equal(folded_lags(y, D, DV), xi)
        back = np.mod(lags + V / 2, V) - V / 2  # the periodic lag of each true one
        assert np.array_equal(y, xi[:, np.searchsorted(centred, back)])
    assert np.array_equal(true_lags(xi, 0.0, DV)[1], xi)


@pytest.mark.parametrize("odd", [False, True])
def test_xi1d_peaks_at_the_true_separations(odd):
    tau = _tau()[..., : N - 1] if odd else _tau()
    if odd:  # an odd number of pixels: the same gas, rolled on its own period
        tau = np.stack([a * np.roll(tau[0] / 0.4, -int(round(q / DV)), -1) for a, q in zip((0.4, 0.2, 0.15, 0.1, 0.12), OFFSETS)])
    s = decompose_1d(tau, DV, mean="global")
    r = line_xi1d(s, OFFSETS, line_ids=IDS, warn=False)
    assert len(r["pairs"]) == 10 and np.all(r["separations"] >= 0)
    for (i, j), D, x, y in zip(r["pairs"], r["separations"], r["pair_lags"], r["crosses"]):
        assert D == pytest.approx(OFFSETS[j] - OFFSETS[i])
        assert abs(x[np.argmax(y)] - D) <= DV, (i, j)
    n = tau.shape[-1]  # the order 2 folded into one period + the rest = the total, and it is even in the lag
    fold = np.zeros(n)
    np.add.at(fold, (np.round(r["order2_lags"] / DV).astype(int) + n // 2) % n, r["order2"])
    np.testing.assert_allclose(fold + r["rest"], r["total"], atol=tol(1e-12, 1e-6) * np.abs(r["total"]).max())
    if odd:  # (an even period has one end only: the lag - V / 2)
        np.testing.assert_allclose(r["order2"], r["order2"][::-1], atol=tol(1e-12, 1e-6) * r["order2"].max())


def test_the_defaults_and_the_folded_view_are_those_of_before():
    """With every separation below half the period and no window moved, the terms are those of ``decompose_1d``; and the
    plain xi1D of the total has the pair at the folded separation, not at the true one."""
    tau = _tau()[[0, 2]]  # D = 430 > V / 2 = 320: folded at 210
    T = np.exp(-tau.astype(float)).prod(0)
    lags, xi = skewer_xi1d(T / T.mean() - 1, DV)
    assert lags[5 + np.argmax(xi[5:])] == pytest.approx(210.0, abs=DV)
    s = decompose_1d(tau, DV, mean="global")
    same = line_xi1d(s, [0.0, 0.0], warn=False)
    k = [tuple(p) for p in s["pairs"]].index(("2", "1"))
    assert np.array_equal(same["crosses"][0], s["xi_terms"][k]) and np.array_equal(same["pair_lags"][0], s["lags"])


def test_the_sign_of_the_3d_pairs():
    """``OverfluxStatistics3D.xi3d_pair`` (a, b) peaks at Delta_a - Delta_b modulo the period, as the pairs of 1D."""
    *_, ov = _fields(_tau()[:3])
    st = OverfluxStatistics3D(ov, DV, L / NX).compute_xi3d()
    lags, y = true_lags(np.asarray(st.xi3d_pair[("3", "1")]), 430.0, DV)
    ix, iy, iv = np.unravel_index(np.argmax(y), y.shape)
    assert (ix, iy) == (NX // 2, NX // 2) and lags[iv] == pytest.approx(430.0)


def test_xi3d_with_no_offsets_is_the_decomposition():
    """At D = 0 the bins, the averages and the normalisation are those of ``decompose_fields``."""
    d, C, total, _ = _fields(_tau()[:3])
    g = _grid()
    r = line_xi3d(d, C, g, DV, [0.0, 0.0, 0.0], total=total, r_edges=g.r_mu_edges, warn=False)
    rec = decompose_fields(d, C, g, DV, total=total, group="both")
    row = {tuple(p): k for k, p in enumerate(rec["pairs"].tolist())}
    t = tol(1e-10, 2e-5)
    for k, (i, j) in enumerate(r["terms"]):
        q = row[(str(i + 1), str(j + 1))]
        m = np.isfinite(r["xi_map"][k]) & np.isfinite(rec["xi_map_pair"][q])[: len(r["rpar"])]
        assert m.sum() > 0.9 * rec["xi_map_pair"][q].size
        scale = np.nanmax(np.abs(rec["xi_map_pair"][q]))
        np.testing.assert_allclose(r["xi_map"][k][m], rec["xi_map_pair"][q][m], atol=t * scale)
        for key in ("xi_mu", "xi_iso"):  # but the last bin: the lag L / 2 counts on both sides here, once there
            a, b = r[key][k][..., :-1], rec[f"{key}_pair"][q][..., :-1]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            np.testing.assert_allclose(a, b, atol=t * np.nanmax(np.abs(b)))
    np.testing.assert_allclose(r["r_mu"][:, :-1], g.r_mu[:, :-1], rtol=1e-6)
    o2 = rec["xi_map_o2"][:2].sum(0)
    np.testing.assert_allclose(r["xi_map_rest"], rec["xi_map_total"] - o2, atol=t * np.nanmax(np.abs(o2)))


def test_xi3d_peaks_at_the_true_separations():
    d, C, total, ov = _fields(_tau())
    g = _grid()
    r = line_xi3d(d, C, g, DV, OFFSETS, line_ids=IDS, total=total, warn=False)
    x1 = line_xi1d(decompose_1d(_tau(), DV, mean="global"), OFFSETS, warn=False)
    assert r["terms"][5:] == x1["pairs"]
    u = r["kms_per_cMpc"]
    assert u == pytest.approx(40.0)
    seen = 0
    for k, D in enumerate(r["separations_kms"]):
        if k < 5:
            continue
        col = r["xi_map"][k][:, 0]
        assert abs(r["rpar"][np.nanargmax(col)] * u - D) <= DV
        # the r_perp = 0 column is xi1D, up to its k = 0 mode; with both signs of the lag where the window crosses 0
        if D > V / 2 + DV:
            at = np.round(x1["pair_lags"][k - 5] / DV).astype(int)
            a, b = col[at], x1["crosses"][k - 5]
            np.testing.assert_allclose(a - a.mean(), b - b.mean(), atol=tol(1e-10, 1e-5) * b.max())
        w = r["xi_mu"][k][-1]  # the wedge along the line of sight, where the box covers it
        b = np.searchsorted(r["r_edges"], D / u, side="right") - 1
        if np.isfinite(w[b]):
            seen += 1
            assert abs(np.nanargmax(np.where(np.arange(w.size) > 0, w, np.nan)) - b) <= 1
    assert seen >= 5
    # folded back, the map of a pair beyond half the period is the ordinary periodic one: all its separations, once
    k = r["terms"].index((0, 3))
    m = np.flatnonzero(np.isfinite(r["xi_map"][k][:, 0]))
    assert m.size == N + 1 and m[0] == 150 - N // 2
    np.testing.assert_allclose(r["xi_map"][k][m[0]], r["xi_map"][k][m[-1]])  # the two ends: one value


def test_xi3d_leaves_out_what_the_box_does_not_cover():
    d, C, *_ = _fields(_tau()[[0, 2]])
    r = line_xi3d(d, C, _grid(), DV, OFFSETS[[0, 2]], warn=False)
    mu, e = r["mu_edges"], r["r_edges"]
    wide = e[None, 1:] * np.sqrt(1 - mu[:-1, None] ** 2) > L / 2 * (1 + 1e-6)
    assert np.all(np.isnan(r["xi_mu"][:, wide])) and np.all(np.isnan(r["xi_mu_order2"][wide]))
    lo, hi = (430.0 - V / 2) / r["kms_per_cMpc"], (430.0 + V / 2) / r["kms_per_cMpc"]
    cross = r["xi_map"][2][:, 0]
    out = (r["rpar"] < lo - 0.13) | (r["rpar"] > hi + 0.13)
    assert np.all(np.isnan(cross[out])) and np.all(np.isfinite(cross[~out]))
    np.testing.assert_allclose(r["xi_map_order2"][:, 0], np.nansum(r["xi_map"][:, :, 0], axis=0), atol=1e-12)
    assert "xi_map_rest" not in r
    with pytest.raises(ValueError, match="offsets for 2 lines"):
        line_xi3d(d, C, _grid(), DV, [0.0], warn=False)


def test_the_power_spectra_do_not_know_the_period():
    """exp(i k D) = exp(i k (D mod V)) at the modes of the box: a line displaced by D, D - V or D + V has one spectrum."""
    gas = np.random.default_rng(3).normal(size=(5, N))
    k = 2 * np.pi * np.fft.rfftfreq(N, DV)
    shifted = lambda D: np.fft.irfft(np.fft.rfft(gas) * np.exp(1j * k * D) * (k < k[-1]), n=N)
    P = [skewer_p1d(gas + 0.3 * shifted(433.7 + m * V), DV)[1] for m in (0, -1, 1)]
    np.testing.assert_allclose(P[1], P[0], rtol=1e-9)
    np.testing.assert_allclose(P[2], P[0], rtol=1e-9)


@pytest.mark.parametrize(
    "offsets, period, flags",
    [
        ([0.0, 2270.0], 8489.0, ()),  # Lya, Si III in TNG100-3
        ([0.0, 2270.0, 3000.0], 8489.0, ()),
        ([0.0, 100.0], 8489.0, ()),  # close lines, no folding: their own blend, not the box's
        ([0.0, 2270.0], 3961.5, ("folded",)),
        ([0.0, 2270.0, 3200.0], 5000.0, ("folded", "mixed")),
        ([0.0, 5570.6], 3961.5, ("folded", "beyond")),
        ([0.0, 3900.0], 3961.5, ("folded", "overlap")),
        ([0.0, 2270.0, 5570.6, 6293.5], 3961.5, ("folded", "mixed", "beyond", "overlap")),  # TNG50-2
    ],
)
def test_the_warnings(offsets, period, flags):
    ids = [f"line{i}" for i in range(len(offsets))]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        c = check_line_separations(ids, offsets, period)
    assert c["flags"] == flags and len(w) == len(flags) and all(x.category is LineSeparationWarning for x in w)
    assert bool(c["note"]) == bool(flags) and c["table"].count("\n") == len(c["pairs"])
    for k, x in zip(flags, w):
        assert str(x.message).startswith(f"[{k}]") and "line" in str(x.message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_line_separations(ids, offsets, period, warn=False)["flags"] == flags


def test_the_numbers_of_tng50():
    c = check_line_separations(["Lya", "SiIII", "SiII-1193", "SiII-1190"], [0.0, 2270.0, 5570.6, 6293.5], 3961.5, warn=False)
    got = {p["ids"]: (round(p["separation"], 1), round(p["folded"], 1)) for p in c["pairs"]}
    assert got[("Lya", "SiIII")] == (2270.0, 1691.5) and got[("Lya", "SiII-1190")] == (6293.5, 1629.5)
    assert got[("SiIII", "SiII-1190")] == (4023.5, 62.0) and got[("SiII-1193", "SiII-1190")] == (722.9, 722.9)


def test_the_new_functions_warn_and_the_old_ones_do_not():
    tau = _tau()[[0, 2]]
    with warnings.catch_warnings():
        warnings.simplefilter("error", LineSeparationWarning)
        s = decompose_1d(tau, DV, mean="global")
    with pytest.warns(LineSeparationWarning) as w1:
        line_xi1d(s, OFFSETS[[0, 2]])
    d, C, *_ = _fields(tau)
    with pytest.warns(LineSeparationWarning) as w3:
        line_xi3d(d, C, _grid(), DV, OFFSETS[[0, 2]])
    assert [str(w.message)[:8] for w in w1] == [str(w.message)[:8] for w in w3] == ["[folded]", "[overlap"]
