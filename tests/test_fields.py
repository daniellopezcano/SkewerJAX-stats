"""The statistics of 3D fields: points on a periodic mesh (mass assignment, interlacing), P and xi of the density of gas
cells through the mesh against P(k), the one path of the field statistics for every source of cells, and the mu wedges
of P."""

import inspect
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from skewerjax.core import cells_from_values
from skewerjax.simulations import PowerLawGRF, ToyBoxes, grf_cells

from skewerjax_stats import (
    MU_WEDGES,
    GridStatistics3D,
    aliased_power,
    bao_height,
    box_grid,
    cell_weights,
    decompose_1d,
    field_statistics,
    fourier_mesh,
    grid_limits,
    grid_power,
    lattice_density_theory,
    lattice_grid,
    measure_lattice,
    node_transfer,
    on_lattice,
    on_points,
    paint,
    set_k_edges,
    skewer_density_statistics,
    skewer_p1d,
    skewer_xi1d,
    xi_chi2,
    xi_corner,
    xi_subset_offsets,
)
from skewerjax_stats import grid3d as G3
from skewerjax_stats import mesh as M
from skewerjax_stats.binning import bin_index
from skewerjax_stats.fourier import rfft_multiplicity
from skewerjax_stats.mesh import MAS_ORDERS, MAS_SCHEMES, mas_window, mesh_k_axes

from helpers import float64_only, raises, tol


# ----------------------------------------------------------------------------------------------------
# Points on a periodic mesh (``skewerjax_stats.mesh``; Sefusatti et al. 2016, "S16"): mass assignment, interlacing and
@pytest.mark.parametrize("D", [1, 2, 3])
def test_mass_conservation_and_periodic_wrap(D):
    rng = np.random.default_rng(D)
    n, L = (8, 6, 4)[:D], (10.0, 7.5, 4.0)[:D]
    x = rng.uniform(-L[0], 2 * L[0], (400, D))  # many points outside the box
    w = rng.normal(size=400)
    for mas in MAS_SCHEMES:
        m = np.asarray(paint(x, w, n, L, mas))
        assert m.shape == n
        assert abs(m.sum() - w.sum()) <= 1e-13 * np.abs(w).sum(), mas
        shifted = np.asarray(paint(x + np.asarray(L) * rng.integers(-2, 3, (400, D)), w, n, L, mas))
        np.testing.assert_allclose(shifted, m, rtol=0, atol=1e-12 * np.abs(w).sum())  # the box is periodic
    # the box edges: a point just below L goes (CIC) to the first node; one at 0 (TSC) also to the last
    pos = np.zeros((1, D))
    pos[0, 0] = L[0] * (1 - 1e-9)
    edge = np.asarray(paint(pos, 1.0, n, L, "cic")).reshape(n[0], -1)
    assert edge[0].sum() > 0.999 and edge.sum() == pytest.approx(1.0, abs=1e-15)
    zero = np.asarray(paint(np.zeros((1, D)), 1.0, n, L, "tsc")).reshape(n[0], -1)
    assert zero[0].sum() == pytest.approx(0.75) and zero[-1].sum() == pytest.approx(0.125)
    raises(ValueError, "mas must be one of", paint, x, w, n, L, "sph")
    raises(ValueError, "n_mesh", paint, x, w, (8,) * (D + 1), 1.0, "cic")


@pytest.mark.parametrize("D", [1, 2, 3])
def test_ngp_on_the_nodes_is_the_fft_of_the_grid(D):
    rng = np.random.default_rng(10 + D)
    n, L = (16, 8, 12)[:D], (3.0, 2.0, 5.0)[:D]
    field = rng.normal(size=n)
    H = np.asarray(L) / np.asarray(n)
    nodes = np.stack(np.meshgrid(*[np.arange(m) * h for m, h in zip(n, H)], indexing="ij"), -1).reshape(-1, D)
    F, meta = fourier_mesh(nodes, field.ravel(), n, L, mas="ngp", interlace=False, deconvolve=False)
    G = jnp.fft.rfftn(jnp.asarray(field))  # the exact FFT of the grid: the reference
    assert np.array_equal(np.asarray(F), np.asarray(G)), "bit for bit"
    assert np.array_equal(np.asarray(paint(nodes, field.ravel(), n, L, "ngp")), field)
    assert meta["mas"] == "ngp" and not meta["interlace"]
    np.testing.assert_allclose(meta["k_nyq"], np.pi / H)


def _point_window(k, D, n, L, mas, m_sub):
    """The mean over m_sub^D sub-cell positions x of F_x(k) e^{i k.x}, F_x the rfft of one point at x (unit weight): by
    linearity, two paints with the weights cos(k.x) and sin(k.x)."""
    H = L / n
    g = (np.arange(m_sub) + 0.5) * H / m_sub + 2 * H
    x = np.stack(np.meshgrid(*[g] * D, indexing="ij"), -1).reshape(-1, D)
    idx = tuple(int(round(k_i * L / (2 * np.pi))) % n for k_i in k)
    ph = x @ np.asarray(k)
    Fc, _ = fourier_mesh(x, np.cos(ph), n, L, mas=mas, interlace=False, deconvolve=False)
    Fs, _ = fourier_mesh(x, np.sin(ph), n, L, mas=mas, interlace=False, deconvolve=False)
    return complex(Fc[idx] + 1j * Fs[idx]) / x.shape[0]


def test_measured_window_of_one_point():
    n, L = 16, 4.0
    kf = 2 * np.pi / L
    for mas in MAS_SCHEMES:
        for j in (1, 3, 6, 8):  # up to the Nyquist mode
            got = _point_window((j * kf,), 1, n, L, mas, 512)
            assert abs(got - float(mas_window(np.array([[j * kf]]), L / n, mas)[0])) < 2e-6, (mas, j)
        k = np.array([3, 5, 7]) * kf  # 3D: the separable product
        got = _point_window(k, 3, n, L, mas, 24)
        tol = 1e-3 if MAS_ORDERS[mas] <= 2 else 1e-6  # the midpoint rule over 24^3 positions: O(m^-2) for kinked kernels
        assert abs(got - float(mas_window(k[None], L / n, mas)[0])) < tol, mas
    axes = mesh_k_axes((8, 6), (2.0, 3.0))
    Wg = np.asarray(mas_window(axes, (0.25, 0.5), "pcs"))
    assert Wg.shape == (8, 4) and Wg[0, 0] == 1.0
    assert Wg[2, 3] == pytest.approx(float(mas_window(np.array([[float(axes[0][2]), float(axes[1][3])]]), (0.25, 0.5), "pcs")[0]))


@pytest.mark.parametrize("D", [2, 3])
def test_plane_wave_below_nyquist(D):
    rng = np.random.default_rng(20 + D)
    n, L, q = (32, 16)[D - 2], 10.0, (8, 4)[D - 2]
    g = np.arange(n * q) * L / (n * q)
    grid = np.stack(np.meshgrid(*[g] * D, indexing="ij"), -1).reshape(-1, D)
    x = grid + rng.uniform(0, L / (n * q), grid.shape)  # one random point in every sub-cell (jittered)
    kk = (11, 7, 3)[:D] if D == 2 else (5, 3, 2)
    k0 = 2 * np.pi * np.asarray(kk) / L
    w = np.cos(x @ k0 + 0.3)
    per_node = x.shape[0] / n**D
    for mas in MAS_SCHEMES:
        for interlace in (False, True):
            F, _ = fourier_mesh(x, w, n, L, mas=mas, interlace=interlace)
            amp = complex(F[kk]) / per_node / (n**D / 2) * np.exp(-0.3j)
            assert abs(amp - 1) < 5e-3, (mas, interlace, amp)
            if not interlace:
                raw, _ = fourier_mesh(x, w, n, L, mas=mas, interlace=False, deconvolve=False)
                Wk = float(mas_window(k0[None], L / n, mas)[0])
                assert abs(complex(raw[kk]) / per_node / (n**D / 2) * np.exp(-0.3j) - Wk) < 5e-3  # the window itself


def test_plane_wave_above_nyquist_aliases_and_interlacing_cancels_it():
    n, L, m = 64, 1.0, 42  # k = 42 k_f = 1.31 k_Nyq; its image k_s - k = 22 k_f
    x = (np.arange(64 * n) + 0.37) * L / (64 * n)  # a fine regular set of points (no sampling noise)
    w = np.cos(2 * np.pi * m * x / L)
    for mas in MAS_SCHEMES:
        p = MAS_ORDERS[mas]
        pred = (np.sinc(m / n) / np.sinc((n - m) / n)) ** p  # |w_1(k_s - k)| = W(k) / W(k_s - k)
        amp = {}
        for interlace in (False, True):
            F, _ = fourier_mesh(x, w, n, L, mas=mas, interlace=interlace)
            amp[interlace] = abs(complex(F[n - m])) / (x.size / n) / (n / 2)
        assert amp[False] == pytest.approx(pred, rel=2e-3), mas
        assert amp[True] < 1e-12, (mas, amp[True])


def test_interlacing_phase_sign():
    n, L = 32, 1.0
    x = (np.arange(4096) + 0.3) * L / 4096
    xs = jnp.asarray(x)[:, None]
    for j in (5, 12, 15):
        k = 2 * np.pi * j / L
        w = np.cos(k * x + 0.4)
        ws = jnp.asarray(w)
        direct = np.sum(w * np.exp(-1j * k * x)) / (x.size / n)  # the alias-free coefficient
        for mas in ("cic", "tsc", "pcs"):
            good = M._fourier_mesh(xs, ws, (n,), jnp.asarray([L]), mas, True, True, 1.0)
            bad = M._fourier_mesh(xs, ws, (n,), jnp.asarray([L]), mas, True, True, -1.0)
            assert abs(complex(good[j]) / (x.size / n) - direct) < 1e-4 * abs(direct), (mas, j)  # CIC: the 4096-point images
            assert abs(complex(bad[j]) / (x.size / n) - direct) > 0.4 * abs(direct), "a wrong sign must fail"
        F, _ = fourier_mesh(x, w, n, L, mas="tsc")
        np.testing.assert_allclose(complex(F[j]) / (x.size / n), direct, rtol=1e-6)


def test_jit_and_gradients():
    rng = np.random.default_rng(5)
    n, L = (8, 8, 8), 5.0
    x = rng.uniform(0, L, (300, 3))
    w = rng.normal(size=300)
    fourier_mesh(x, w, n, L, mas="tsc")
    sizes = (M._paint._cache_size(), M._finish._cache_size())
    for s in range(3):  # new positions, weights and box side: no new compilation
        fourier_mesh(rng.uniform(0, L, (300, 3)), rng.normal(size=300), n, L + s, mas="tsc")
    assert (M._paint._cache_size(), M._finish._cache_size()) == sizes

    def loss(weights, pos):
        F, _ = fourier_mesh(pos, weights, n, L, mas="pcs", interlace=True)
        return jnp.sum(jnp.abs(F[1:3, 1:3, 1:3]) ** 2)

    g = np.asarray(jax.grad(loss)(jnp.asarray(w), jnp.asarray(x)))
    for i in (0, 7, 123):
        e = np.zeros_like(w)
        e[i] = 1e-6
        fd = (float(loss(jnp.asarray(w + e), x)) - float(loss(jnp.asarray(w - e), x))) / 2e-6
        assert g[i] == pytest.approx(fd, rel=1e-6, abs=1e-9)
    gx = np.asarray(jax.grad(loss, argnums=1)(jnp.asarray(w), jnp.asarray(x)))  # the positions: PCS is C^2
    e = np.zeros_like(x)
    e[4, 1] = 1e-6
    fd = (float(loss(w, x + e)) - float(loss(w, x - e))) / 2e-6
    assert gx[4, 1] == pytest.approx(fd, rel=1e-5, abs=1e-8)


def test_aliased_power():
    """``aliased_power`` = sum_n theta_n |W(k - n k_s) / W(k)|^2 P(|k - n k_s|): 1 at low k for a steep spectrum, the
    interlaced sum closer to P than the plain one, and a white spectrum folded exactly like the window."""
    n, L = 16, 8.0
    steep = lambda k: k**-3.0
    for mas in ("cic", "pcs"):
        Pa = np.asarray(aliased_power(steep, (n,) * 3, L, mas=mas, interlace=False))
        Pi = np.asarray(aliased_power(steep, (n,) * 3, L, mas=mas, interlace=True))
        kv = M._outer(mesh_k_axes((n,) * 3, L))
        kmod = np.sqrt(sum(np.asarray(c) ** 2 for c in kv))
        live = kmod > 0
        r_a, r_i = Pa[live] / steep(kmod[live]), Pi[live] / steep(kmod[live])
        assert np.all(r_a >= 1 - 1e-12) and np.all(r_i >= 1 - 1e-12), "images only add power"
        assert np.all(r_i <= r_a + 1e-12) and r_i.max() < r_a.max()
        low = kmod[live] < 0.25 * np.pi * n / L
        assert np.max(r_a[low] - 1) < 2e-3 and np.max(r_i[low] - 1) < 1e-5
    # 1D white noise: sum_n |W(k - n k_s)|^2 / |W(k)|^2 with NGP = 1 / sinc^2 (C09, footnote to eq. 28)
    P1 = np.asarray(aliased_power(lambda k: jnp.ones_like(k), 32, 1.0, mas="ngp", interlace=False, n_images=2000))
    k = np.asarray(mesh_k_axes(32, 1.0, 1)[0])
    np.testing.assert_allclose(P1[1:], 1 / np.sinc(k[1:] / (2 * np.pi * 32)) ** 2, rtol=1e-3)


def test_chunked_deposit_and_node_transfer():
    """``chunk``: the mesh accumulated over chunks equals the mesh of one call (to rounding; bit for bit when the chunk
    holds every point); ``node_transfer``: the deposit of a grid field given at the mesh nodes is the field times the
    transfer on every mode (one point at a node: |F|^2 = T), T = 1 for NGP without interlacing, T -> 1 at k << k_Nyq."""
    rng = np.random.default_rng(7)
    x, w = rng.uniform(0, 10.0, (5000, 3)), rng.normal(size=5000)
    whole = np.asarray(paint(x, w, 12, 10.0, "pcs", chunk=None))
    np.testing.assert_array_equal(np.asarray(paint(x, w, 12, 10.0, "pcs", chunk=5000)), whole)
    np.testing.assert_allclose(np.asarray(paint(x, w, 12, 10.0, "pcs", chunk=777)), whole, rtol=0, atol=1e-12)
    F1, _ = fourier_mesh(x, w, 12, 10.0, chunk=None)
    F2, _ = fourier_mesh(x, w, 12, 10.0, chunk=1000)
    np.testing.assert_allclose(np.asarray(F2), np.asarray(F1), rtol=0, atol=1e-10)
    W = np.asarray(mas_window(mesh_k_axes(8, 4.0, 3), 4.0 / 8, "ngp"))  # NGP at a node: K = 1, so T = 1 / W^2
    np.testing.assert_allclose(np.asarray(node_transfer(8, 4.0, mas="ngp", interlace=False)) * W**2, 1.0, rtol=1e-12)
    T = np.asarray(node_transfer(32, 32.0))
    k = np.sqrt(sum(a**2 for a in np.meshgrid(*[np.asarray(v) for v in mesh_k_axes(32, 32.0, 3)], indexing="ij")))
    low, half = (k > 0) & (k < 0.1 * np.pi), (k > 0) & (k < 0.5 * np.pi)
    assert np.max(np.abs(T[low] - 1)) < 2e-6 and np.max(np.abs(T[half] - 1)) < 2e-3 and np.max(np.abs(T[half] - 1)) > 1e-4


# ----------------------------------------------------------------------------------------------------
# P and xi of the density of gas cells through a mesh (``skewerjax_stats.field_stats``), with an expectation P(k):
BOXES = ToyBoxes(box_cMpc=8.0, n_cells=16, n_real=3, bao_ratio=1e-3)  # below R_max of this grid


def _stats(b, k_edges, r_edges, **kw):
    g = b.grf()
    gs = box_grid(b.n_cells, b.box_cMpc, k_edges=k_edges, r_edges=r_edges, log=kw.pop("log", None))
    cells = (b.cells(i) for i in range(b.n_real))
    return field_statistics(cells, gs, species="HI", power=g.power, power_nw=lambda k: g.power(k, bao=False), log=None), gs


def test_grid_power_is_the_spectrum_on_the_modes():
    for b in (BOXES, ToyBoxes(box_cMpc=150, n_s=-0.4, n_cells=32, bao_ratio=0.003, sigma_bao=1.0, r_bao=40)):
        g = b.grf()
        for bao in (True, False):
            P = grid_power(lambda k: g.power(k, bao=bao), (b.n_cells,) * 3, b.box_cMpc)
            assert np.array_equal(np.asarray(P), np.asarray(g.power_grid(bao=bao))), "bit for bit"


def test_bins_of_the_fields():
    """``set_k_edges``: one bin per mode up to k_1, steps of dk_factor k_f (default 1/4) up to k_2, set by hand (where
    the log bins start; the last step ends exactly there), n_log log bins to k_max; ``grid_limits``; ``box_grid``: the map rows on the grid's own modes and separations,
    every bin beyond the full-coverage limits cut; ``field_statistics`` with them."""
    k_f = 1.0
    e, inf = set_k_edges(k_f, k_1=3.5, k_2=20.0, k_max=100.0, info=True)
    np.testing.assert_allclose(e[:4], [0.5, 1.5, 2.5, 3.5])
    assert inf["k_1"] == 3.5 and inf["k_2"] == 20.0 and inf["n_mode"] == 3 and inf["n_log"] == 12 and inf["dk"] == 0.25
    assert inf["n_step"] == (20.0 - 3.5) / 0.25
    q = e[3 : 4 + inf["n_step"]]
    np.testing.assert_allclose(np.diff(q), 0.25)
    assert q[-1] == 20.0  # the quarter bins end where the log bins start
    np.testing.assert_allclose(e[-13:], np.geomspace(20.0, 100.0, 13))
    e1, inf1 = set_k_edges(k_f, k_1=3.5, k_2=20.1, k_max=100.0, info=True)  # k_2 kept as given: the last step 0.35
    assert inf1["k_2"] == 20.1 and 20.1 in e1 and np.isclose(np.diff(e1[3 : 4 + inf1["n_step"]])[-1], 0.35)
    e2, inf2 = set_k_edges(k_f, k_1=6.0, k_2=20.0, k_max=100.0, n_log=5, info=True)
    assert inf2["k_1"] == 5.5 and inf2["n_mode"] == 5 and inf2["n_log"] == 5 and e2[-1] == 100.0
    e3, inf3 = set_k_edges(k_f, k_1=3.5, k_2=20.0, k_max=10.0, info=True)  # k_2 past k_max: quarter bins to k_max, no log
    assert inf3["n_log"] == 0 and e3[-1] == 10.0 and inf3["k_2"] == 10.0
    e5, inf5 = set_k_edges(k_f, k_1=3.5, k_2=3.5, k_max=100.0, n_log=4, info=True)  # k_2 = k_1: no steps
    assert inf5["n_step"] == 0 and inf5["k_2"] == 3.5 and inf5["n_log"] == 4 and np.all(np.diff(e5) > 0)
    e4, inf4 = set_k_edges(k_f, k_1=3.5, k_2=20.0, k_max=100.0, dk_factor=0.5, info=True)
    kf2 = 2 * np.pi / 110.7  # k_1 = 3.5 k_f is kept whatever the rounding of 3.5 k_f / k_f
    assert set_k_edges(kf2, k_1=3.5 * kf2, k_2=1.0, k_max=2.0, info=True)[1]["n_mode"] == 3
    assert inf4["k_2"] == 20.0 and inf4["n_step"] == (20.0 - 3.5) / 0.5 and inf4["dk"] == 0.5
    np.testing.assert_allclose(np.diff(e4[3 : 4 + inf4["n_step"]]), 0.5)
    with pytest.raises(ValueError, match="dk_factor"):
        set_k_edges(k_f, k_1=3.5, k_2=20.0, k_max=100.0, dk_factor=0.0)
    b = BOXES
    lim = grid_limits(b.n_cells, b.box_cMpc)
    assert lim == dict(k_min=2 * np.pi / b.box_cMpc, k_max=np.pi / b.dx, r_min=b.dx, r_max=b.box_cMpc / 2)
    logs = []
    gs = box_grid(
        b.n_cells,
        b.box_cMpc,
        k_edges=np.linspace(0.1, 2 * lim["k_max"], 11),
        r_edges=np.arange(0, b.box_cMpc, b.dx),
        log=logs.append,
    )
    assert len(logs) == 2 and gs.k_edges[-1] <= lim["k_max"] and gs.r_edges[-1] <= lim["r_max"] * (1 + 1e-12)
    k_edges = set_k_edges(lim["k_min"], k_1=3.5 * lim["k_min"], k_2=3.0 / b.sigma_bao, k_max=lim["k_max"])
    r_edges = np.arange(0, b.box_cMpc / 2 + b.dx, b.dx)
    res, _ = _stats(b, k_edges, r_edges)
    a = res["axes"]
    np.testing.assert_allclose(a["kpar"], lim["k_min"] * np.arange(1, b.n_cells // 2 + 1))  # one row per mode
    np.testing.assert_allclose(a["rpar"], b.dx * np.arange(b.n_cells // 2 + 1), atol=1e-12)  # one row per separation
    assert a["rperp"][0] == 0.0 and np.all(a["n_lags_xi_map"][:, 0] > 0), "the first r_perp column: r_perp = 0 only"
    np.testing.assert_array_equal(a["kperp_edges"], a["k_edges"]) and res["limits"] == lim
    assert np.all(np.isfinite(res["cov_xi_iso"][1:, 1:])) and res["axes"]["r_iso"][0] == 0.0


@float64_only
def test_field_statistics_and_the_chi2_of_xi():
    """``field_statistics`` streams the fields of an iterable (nothing stored; recomputed identically), with the
    expectation, the expectation without the bump, the covariance of xi and the limits; ``xi_chi2`` and
    ``xi_subset_offsets`` from its result; without ``power``, the measurement alone."""
    b = BOXES
    lim = grid_limits(b.n_cells, b.box_cMpc)
    k_edges, r_edges = (
        set_k_edges(lim["k_min"], k_1=3.5 * lim["k_min"], k_2=3.0, k_max=lim["k_max"]),
        np.arange(0, b.box_cMpc / 2 + b.dx, b.dx),
    )
    res, gs = _stats(b, k_edges, r_edges)
    assert res["n_real"] == 3 and np.all(res["min_one_plus_delta"] > 0) and res["limits"] == lim
    want = [(1 + b.delta(i).min()) / (1 + b.delta(i).mean()) for i in range(3)]  # n / n_bar, n_bar the mean of the cells
    np.testing.assert_allclose(res["min_one_plus_delta"], want, rtol=1e-12)
    nr = res["axes"]["r_iso"].size
    assert res["cov_xi_iso"].shape == (nr, nr) and set(res["theory_nw"]) == set(res["theory"])
    c = xi_chi2(res)
    assert c["dof"] == np.sum(res["axes"]["r_iso"] > 0) and 0 < c["p_full"] < 1 and c["chi2_each"].shape == (3,)
    offs = xi_subset_offsets(res, sizes=(1, 3))
    assert [o["size"] for o in offs] == [1, 3] and offs[0]["offsets"].size == 3
    assert offs[1]["offsets"][0] == pytest.approx(offs[0]["offsets"].mean(), rel=1e-10)
    assert offs[1]["sigma"] == pytest.approx(offs[0]["sigma"] / np.sqrt(3))
    again, _ = _stats(b, k_edges, r_edges)
    np.testing.assert_array_equal(again["P_iso_each"], res["P_iso_each"])  # recomputed, identical
    bare = field_statistics([b.cells(0), b.cells(1)], gs, species="HI", log=None)
    assert bare["n_real"] == 2 and "theory" not in bare and "cov_xi_iso" not in bare
    np.testing.assert_array_equal(bare["P_iso_each"], res["P_iso_each"][:2])
    edges = np.geomspace(0.5, 6.0, 9)
    other = field_statistics(
        (b.cells(i) for i in range(3)), GridStatistics3D((16,) * 3, 8.0, los_axis=1, k_edges=edges), species="HI", log=None
    )
    np.testing.assert_array_equal(other["axes"]["k_edges"], edges)


def test_bao_height():
    x = np.linspace(0.0, 50.0, 501)  # a bump of height 2 on a straight line
    b = bao_height(x, 1.0 + 0.1 * x + 2.0 * np.exp(-0.5 * ((x - 25.0) / 1.0) ** 2), 25.0, 1.0, err=np.full(x.size, 0.1))
    assert b["height"] == pytest.approx(2.0, abs=1e-3) and b["r"] == 25.0 and 0.1 < b["height_err"] < 0.15
    assert np.isnan(bao_height(x, x, 25.0, 1.0)["height_err"]), "no errors given"
    assert np.isnan(bao_height(np.array([0.0, 50.0]), np.array([1.0, 1.0]), 10.0, 0.5)["height"]), "no sidebands"


# ----------------------------------------------------------------------------------------------------
# The one path of the field statistics: the gas of every source (``core.Cells``: toy grids through ``grf_cells``,
BOXES_2 = ToyBoxes(box_cMpc=64.0, n_cells=64, n_real=4, r_bao=20.0, sigma_bao=2.0, bao_ratio=0.01)
SMALL = ToyBoxes(box_cMpc=32.0, n_cells=32, n_real=3, r_bao=10.0, sigma_bao=2.0, bao_ratio=0.01)


def _grid(n=16, L=64.0):
    lim = grid_limits(n, L)
    return box_grid(
        n, L, k_edges=np.linspace(0.5 * lim["k_min"], lim["k_max"], 9), r_edges=np.arange(0, L / 2 + 0.1, 4.0), log=None
    )


def _voronoi_like(n=4000, L=32.0, seed=3):
    """Cells at random generating points with random volumes (a stand-in for a snapshot's cells): two species."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, L, (n, 3))
    vol = rng.uniform(0.5, 1.5, n) * L**3 / n
    nh = rng.lognormal(0.0, 0.5, n)
    v = rng.normal(0, 100.0, (n, 3))
    return cells_from_values(x, L, {"HI": nh, "SiIII": 0.1 * nh}, temperature=1e4, velocity=v, volumes=vol)


def test_the_mesh_path_defaults_to_interlaced_pcs():
    for fn in (paint, fourier_mesh, field_statistics, GridStatistics3D.measure_points, node_transfer):
        par = inspect.signature(fn).parameters
        assert par["mas"].default == "pcs", fn.__name__
        assert "interlace" not in par or par["interlace"].default is True, fn.__name__


def test_the_skewer_statistics_refuse_mass_assignment():
    """The statistics of skewer samples take neither mas nor interlace, whatever the value, and say why."""
    gs = _grid()
    d = np.random.default_rng(0).normal(size=gs.shape)
    lat = lattice_grid(4, 4, 32, 64.0, 16.0, k_edges=np.linspace(0.05, 0.2, 4))
    cols = [{"HI": np.ones((4, 16, 4)), "SiIII": np.ones((4, 16, 4))}]
    tau = np.full((2, 3, 16), 0.1)
    calls = (
        (gs.measure, (d,)),
        (measure_lattice, (d.transpose(0, 2, 1).reshape(-1, 16), gs)),
        (skewer_density_statistics, (cols, 2, lat, 64.0)),
        (skewer_p1d, (tau, 1.0)),
        (skewer_xi1d, (tau, 1.0)),
        (decompose_1d, (tau, 1.0)),
    )
    for fn, args in calls:
        for option in (
            dict(mas="tsc"),
            dict(mas=None),
            dict(interlace=True),
            dict(interlace=False),
            dict(mas="pcs", interlace=True),
        ):
            raises(ValueError, "no mass assignment", fn, *args, **option)
        par = inspect.signature(fn).parameters
        assert "mas" not in par and "interlace" not in par, fn.__name__


def test_the_skewer_path_never_calls_the_mesh():
    """Every statistic of notebooks 02 and 04 on skewer samples, with the mesh replaced by a spy: nothing is deposited. The
    positive control shows that the spy does catch the mesh path. The line-of-sight sizes: n_cells points_per_cell points (the
    density, the periodic end point dropped) and N_pix pixels (the overflux); across, the skewer spacing."""
    N, p, s, n_pix, L = 16, 4, 2, 32, 64.0
    n_t, d_perp = N // s, s * L / N
    rng = np.random.default_rng(5)
    n_hi = np.exp(0.3 * rng.normal(size=(n_t, N, n_t)))
    cols = [{"HI": n_hi, "SiIII": 0.1 * n_hi}]
    k_edges = np.linspace(2 * np.pi / L, np.pi / d_perp, 5)
    g_dens, g_flux = (lattice_grid(n_t, n_t, n, L, d_perp, k_edges=k_edges) for n in (N * p, n_pix))
    tau = rng.uniform(0.01, 1.0, (2, n_t * n_t, n_pix))
    delta = np.exp(-tau) / np.exp(-tau).mean(axis=-1, keepdims=True) - 1.0

    calls = []

    def spy(*args, **kwargs):
        calls.append(args)
        raise AssertionError("the mesh was called")

    names = ("paint", "fourier_mesh", "_paint", "_paint_chunked", "_fourier_mesh", "_finish", "mas_window")
    with patch.multiple(M, **{n: spy for n in names}), patch.object(G3, "fourier_mesh", spy):
        dens = skewer_density_statistics(cols, p, g_dens, L)
        flux = measure_lattice(delta[0], g_flux)
        skewer_p1d(delta, 1.0)
        skewer_xi1d(delta, 1.0)
        decompose_1d(tau, 1.0)
        assert not calls, "the skewer path never calls the mesh"
        raises(AssertionError, "the mesh was called", g_flux.measure_points, np.zeros((4, 3)), np.ones(4))
        assert calls, "the control: the spy catches the mesh path"

    assert on_points(n_hi, p).shape == (n_t, N * p, n_t), "n_cells x points_per_cell points, the end point dropped"
    assert g_dens.shape == (n_t, N * p, n_t) and g_flux.shape == (n_t, n_pix, n_t)
    for grid, n_los in ((g_dens, N * p), (g_flux, n_pix)):
        np.testing.assert_allclose(np.asarray(grid.dx), [d_perp, L / n_los, d_perp], err_msg="the spacings of the lattice")
        rows = grid.axes()["rpar"]
        assert rows.size == n_los // 2 + 1, "one row per separation"
        np.testing.assert_allclose(np.diff(rows), L / n_los)
    assert dens["density_p1d"]["k"].size == N * p // 2 + 1
    # the samples themselves, with no window: the line-of-sight column of xi is the plain pair average
    d = on_lattice(delta[0], n_t, n_t)
    d = d - d.mean()
    for j in (1, 5, n_pix // 2):
        assert flux["xi_map"][j, 0] == pytest.approx(np.mean(d * np.roll(d, -j, axis=1)), rel=1e-10), j
    assert flux["xi_iso"].shape == g_flux.axes()["r_iso"].shape


def test_the_fields_enter_as_cells():
    gs = _grid()
    d = np.random.default_rng(0).normal(size=gs.shape)
    raises(ValueError, "mas must be one of", gs.measure_points, np.zeros((5, 3)), np.ones(5), mas="sph")
    raises(ValueError, "(N, 3)", gs.measure_points, np.zeros((5, 2)), np.ones(5))
    raises(TypeError, "core.Cells", field_statistics, d, gs, species="HI")
    raises(ValueError, "not in the cells", field_statistics, SMALL.cells(0), _grid(16, 32.0), species="CIV", log=None)
    raises(ValueError, "box", field_statistics, SMALL.cells(0), _grid(16, 64.0), species="HI", log=None)
    assert not hasattr(M, "fourier_grid"), "the exact grid FFT is a test reference only"


def test_toy_and_simulation_cells_take_the_same_calls():
    """One path, no branch on the source: the same functions, with the same options, for the toy grid cells and for
    Voronoi-like cells; the grid-native estimator is never called."""
    calls = []
    real_mp, real_fm, real_m = G3.GridStatistics3D.measure_points, G3.fourier_mesh, G3.GridStatistics3D.measure

    def spy_mp(self, x, v, **kw):
        calls.append(("measure_points", tuple(sorted(kw.items()))))
        return real_mp(self, x, v, **kw)

    def spy_fm(x, w, n, L, **kw):
        calls.append(("fourier_mesh", tuple(sorted(kw.items()))))
        return real_fm(x, w, n, L, **kw)

    def spy_m(self, *a, **kw):
        calls.append(("measure",))
        return real_m(self, *a, **kw)

    G3.GridStatistics3D.measure_points, G3.fourier_mesh, G3.GridStatistics3D.measure = spy_mp, spy_fm, spy_m
    try:
        gs = _grid(16, 32.0)
        toy = field_statistics(SMALL.cells(0), gs, species=["HI", "SiIII"], log=None)
        toy_calls, calls[:] = list(calls), []
        sim = field_statistics(_voronoi_like(), gs, species=["HI", "SiIII"], log=None)
    finally:
        G3.GridStatistics3D.measure_points, G3.fourier_mesh, G3.GridStatistics3D.measure = real_mp, real_fm, real_m
    assert toy_calls == calls and len(calls) == 4 and ("measure",) not in calls
    assert set(toy) == set(sim) == {"HI", "SiIII"} and toy["HI"]["mas"] == "pcs" and toy["HI"]["interlace"] is True
    np.testing.assert_allclose(toy["HI"]["P_iso"], toy["SiIII"]["P_iso"], rtol=1e-13)  # n_SiIII = r n_HI: one delta


def test_the_mesh_path_converges_to_the_exact_grid_fft():
    """Toy cells at the nodes of a grid of the mesh's shape: on every mode, |F_mesh|^2 = node_transfer x |F_grid|^2
    (the exact FFT of the grid, the validation reference); binned, |P_mesh / P_grid - 1| < 2e-3 below k_Nyq / 2 and
    < 3e-2 below k_Nyq (interlaced PCS), larger without interlacing; the field statistics carry the same."""
    b, gs = SMALL, _grid(32, 32.0)
    T = np.asarray(node_transfer(32, 32.0, mas="pcs", interlace=True))
    c, d = b.cells(0), b.delta(0)
    F, _ = fourier_mesh(np.asarray(c.positions), cell_weights(c, "HI"), 32, 32.0)
    G = np.fft.rfftn(d / (1 + d.mean()))  # the mesh holds n / mean(n) = (1 + delta) / (1 + mean(delta))
    live = np.ones(G.shape, bool)
    live[0, 0, 0] = False
    np.testing.assert_allclose(np.abs(np.asarray(F)[live]) ** 2, T[live] * np.abs(G[live]) ** 2, rtol=1e-9)
    exact = gs.measure(d / (1 + d.mean()))  # reference (the lattice estimator on the grid's own nodes)
    mesh = field_statistics(c, gs, species="HI", log=None)
    k = mesh["axes"]["k_iso"]
    r = mesh["P_iso"] / exact["P_iso"] - 1
    knyq = np.pi / b.dx
    assert np.all(np.abs(r[k < knyq / 2]) < 2e-3) and np.all(np.abs(r[k < knyq]) < 3e-2), r
    assert np.max(np.abs(r[k < knyq / 2])) > 1e-7, "a bias, not an identity: the mesh differs from the grid"
    plain = gs.measure_points(np.asarray(c.positions), cell_weights(c, "HI"), interlace=False)
    assert np.nanmax(np.abs(plain["P_iso"] / exact["P_iso"] - 1)[k < knyq]) > np.nanmax(np.abs(r[k < knyq])), "interlacing helps"
    th = gs.theory(grid_power(b.grf().power, gs.shape, gs.L))  # the expectation the statistics carry
    res = field_statistics((b.cells(i) for i in range(b.n_real)), gs, species="HI", power=b.grf().power, log=None)
    np.testing.assert_array_equal(res["theory"]["P_iso"], th["P_iso"])
    assert res["n_real"] == 3 and res["n_mesh"] == (32,) * 3 and res["k_nyq"] == pytest.approx(knyq)


def test_mass_conservation_of_the_deposit():
    """The mesh holds every particle: sum(paint(n V)) = sum(n V), for the toy cells and for Voronoi-like cells, with
    every scheme, chunked or not; the deposit of each cell is n V over its mean."""
    for c in (SMALL.cells(1), _voronoi_like()):
        nV = np.asarray(c.species["HI"]["number_density"]) * np.asarray(c.volumes)
        w = cell_weights(c, "HI")
        assert w.mean() == pytest.approx(1.0, rel=1e-14) and np.allclose(w * nV.mean(), nV, rtol=1e-14)
        for mas in M.MAS_SCHEMES:
            for chunk in (None, 997):
                m = np.asarray(paint(np.asarray(c.positions), nV, 16, c.box, mas, chunk=chunk))
                assert abs(m.sum() / nV.sum() - 1) < 1e-13, (mas, chunk)


def test_a_plane_wave_through_the_mesh_and_the_shot_noise():
    """A plane wave sampled by jittered random points, measured through the mesh, equals its measurement on the grid's
    nodes (1 %, the sampling noise) in the bins that hold it; ``shot_noise`` lowers every P bin by exactly its value."""
    gs, rng = _grid(), np.random.default_rng(1)
    q, n, L = 4, 16, 64.0
    g = np.arange(n * q) * L / (n * q)
    X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    X = X + rng.uniform(0, L / (n * q), X.shape)  # one random point in every sub-cell (jittered)
    k0 = 2 * np.pi * np.array([2, 3, 1]) / L
    on_nodes = np.cos(np.stack(np.meshgrid(*[np.arange(n) * L / n] * 3, indexing="ij"), -1) @ k0 + 0.2)
    ref = gs.measure(on_nodes)
    j = int(np.nanargmax(ref["P_iso"]))
    for mas in ("cic", "tsc", "pcs"):
        got = gs.measure_points(X, np.cos(X @ k0 + 0.2), mas=mas, interlace=True)
        assert got["P_iso"][j] == pytest.approx(ref["P_iso"][j], rel=1e-2), mas
        np.testing.assert_allclose(got["xi_iso"], ref["xi_iso"], atol=5e-3)  # xi = cos(k0.r) / 2 averaged
        less = gs.measure_points(X, np.cos(X @ k0 + 0.2), mas=mas, interlace=True, shot_noise=0.75)
        for key in ("P_iso", "P_map", "P_mu"):
            ok = np.isfinite(got[key])
            np.testing.assert_allclose(less[key][ok], got[key][ok] - 0.75, rtol=0, atol=1e-9 * np.nanmax(np.abs(got[key])))


def test_points_against_the_aliased_expectation():
    """Fields of a toy GRF known at the 64^3 nodes of their grid, measured through a 16^3 mesh: with every scheme and
    with or without interlacing, P(|k|) follows the alias-sum expectation within its errors (|pull| < 3.5 in every
    bin for TSC and PCS, below k_Nyq / 2 for NGP and CIC), while the same fields decimated to the 16^3 nodes (no
    assignment) carry the aliased power."""
    b, g = BOXES_2, BOXES_2.grf()
    gs = _grid()
    x1 = np.arange(b.n_cells) * b.dx
    X = np.stack(np.meshgrid(x1, x1, x1, indexing="ij"), -1).reshape(-1, 3)
    th = {}
    for mas in ("ngp", "cic", "tsc", "pcs"):
        for interlace in (False, True):
            P = np.stack(
                [gs.measure_points(X, b.delta(i).ravel(), mas=mas, interlace=interlace)["P_iso"] for i in range(b.n_real)]
            )
            m, e = P.mean(0), P.std(0, ddof=1) / np.sqrt(b.n_real)
            th = gs.theory(aliased_power(g.power, gs.shape, gs.L, mas=mas, interlace=interlace))["P_iso"]
            pull = (m - th) / e
            # The points sit at 4 fixed offsets in every node's cell: their kernel is W aliased at 4 k_s, W(k) +
            # W(k -+ 4 k_s) + ..., a few % above W near k_Nyq for the kinked NGP and CIC (|W(k_Nyq - 4 k_s) / W(k_Nyq)|
            # = 1/7 per order), < 0.5 % for TSC and PCS: NGP and CIC are checked below k_Nyq / 2 only
            low = gs.k_iso < (np.inf if mas in ("tsc", "pcs") else 0.5 * np.pi / gs.dx[0])
            assert np.all(np.abs(pull[low]) < 3.5), (mas, interlace, pull)
    dec = np.stack([gs.measure(b.delta(i)[::4, ::4, ::4])["P_iso"] for i in range(b.n_real)])
    th = gs.theory(grid_power(g.power, gs.shape, gs.L))["P_iso"]
    assert np.max(np.abs(dec.mean(0) - th) / (dec.std(0, ddof=1) / np.sqrt(b.n_real))) > 5, "decimation aliases"


def test_the_row_at_half_the_box_is_counted_once():
    """r_par = L / 2 (the separations +- N / 2 are one): one row of half the lags, in the measurement and the expectation
    alike, the pair count and the direct sum over the modes agreeing with the inverse transform (notebook 01, the corner)."""
    n, L = 16, 64.0
    grid = _grid(n, L)
    d = np.random.default_rng(1).normal(size=(n, n, n))
    d -= d.mean()
    F2 = np.abs(np.fft.rfftn(d)) ** 2
    F2[0, 0, 0] = 0.0
    xi = np.fft.irfftn(F2, s=(n, n, n)) / n**3
    assert xi[0, n // 2, 0] == pytest.approx(np.mean(d * np.roll(d, -n // 2, axis=1)), rel=1e-12), (
        "the lag (0, N / 2, 0): the pairs"
    )
    mult = np.broadcast_to(rfft_multiplicity(n), F2.shape)
    my = (-1.0) ** np.arange(n)
    direct = np.sum(mult * F2 * my[None, :, None]) / n**6
    assert xi[0, n // 2, 0] == pytest.approx(direct, rel=1e-12), "(1 / V) sum_k P(k) (-1)^m_y"
    idx = np.asarray(grid._idx_r["map"])
    a = box_grid(n, L, k_edges=grid.k_edges, r_edges=grid.r_edges, log=None)
    rows = np.bincount(idx[idx >= 0] // (a.rperp_edges.size - 1), minlength=a.rpar_edges.size - 1)
    assert rows[-1] * 2 == rows[-2] and a.rpar[-1] == pytest.approx(L / 2), "the last row holds half the lags of the others"
    assert np.asarray(grid.axes()["n_lags_xi_map"])[-1, 0] * 2 == np.asarray(grid.axes()["n_lags_xi_map"])[-2, 0]


def test_the_exact_sigma_of_the_map_cells():
    """``xi_map_sigma`` against the covariance of the isotropic bins and a Monte Carlo; a lag at L / 2 has twice the
    variance of a generic lag (2 r = 0 modulo L)."""
    n, L = 16, 64.0
    k_edges = np.linspace(2 * np.pi / L * 0.5, np.pi * n / L, 9)
    grid = box_grid(n, L, k_edges=k_edges, r_edges=np.arange(0, L / 2 + L / n, L / n), log=None)
    power = lambda k: 500.0 * np.maximum(k, 1e-3) ** -1.4
    P = np.asarray(grid_power(power, grid.shape, grid.L)).copy()
    P[0, 0, 0] = 0.0
    nr, nc = grid.rpar_edges.size - 1, grid.rperp_edges.size - 1

    def cell(jr, ic):
        w = np.zeros((nr, nc))
        w[jr, ic] = 1.0
        return grid.xi_map_sigma(P, w)

    assert cell(nr - 1, 0) ** 2 == pytest.approx(2.0 * np.sum(np.broadcast_to(rfft_multiplicity(n), P.shape) * P**2) / grid.V**2)
    rng = np.random.default_rng(5)
    samples = []
    for _ in range(600):
        f = np.fft.rfftn(rng.normal(size=grid.shape)) * np.sqrt(P / grid.dV)
        samples.append(np.fft.irfftn(np.abs(f) ** 2, s=grid.shape) * grid.dV / grid.N / grid.dV)
    mc = np.array(samples)
    idx = np.asarray(grid._idx_r["map"]).reshape(grid.shape)
    for jr, ic in ((nr - 1, 0), (nr - 3, 2), (nr // 2, 1)):
        vals = mc[:, idx == jr * nc + ic].mean(axis=1)
        assert vals.std(ddof=1) == pytest.approx(cell(jr, ic), rel=0.12), (jr, ic)
    with pytest.raises(ValueError, match="shape of the map"):
        grid.xi_map_sigma(P, np.zeros(3))


def test_the_corner_of_the_map_is_read_the_same_for_toy_and_simulation():
    """``xi_corner``: the offset against the expectation, its error and its exact sigma; through the mesh at the nodes the
    (-1)^j term of the column r_perp = 0 is the one of ``node_transfer``; without an expectation the value itself."""
    box = SMALL
    grid = box_grid(box.n_cells, box.box_cMpc, k_edges=np.linspace(0.3, 2.9, 9), r_edges=np.arange(0, 16.5, 1.0), log=None)
    g = box.grf()
    res = field_statistics((box.cells(i) for i in range(3)), grid, species="HI", power=g.power, log=None)
    c = xi_corner(res, grid=grid, power=g.power)
    assert c["offset"] == pytest.approx(c["value"] - c["expected"], rel=1e-9) and c["each"].shape == (3,)
    assert c["offset"] == pytest.approx(c["each"].mean()) and c["sigma"] > 0 and c["error"] > 0
    assert c["rows"][-1] == pytest.approx(16.0) and np.all(c["columns"] < 32.0 / 15.0)
    no_th = {k: v for k, v in res.items() if k != "theory"}
    d = xi_corner(no_th)
    assert np.isnan(d["expected"]) and np.isnan(d["sigma"]) and d["offset"] == pytest.approx(d["value"])


def test_interlacing_at_the_nyquist_mode():
    """numpy keeps only k = -pi / H, where the phase of the interlaced mesh is -i (S16 eq. 36 with the odd image +pi / H).
    A wave cos(pi x / H + phi) sampled by points off the nodes gives the amplitude of the k = -pi / H component, a / 2
    e^{-i phi}, whatever phi; the mesh alone sees only cos(phi). On the nodes the shifted PCS mesh vanishes there (K = 0),
    and the mode is the unshifted one over two."""
    n, L = 32, 32.0
    H = L / n
    rng = np.random.default_rng(3)
    x = rng.uniform(0, L, 2_000_000)
    k_ny = -np.pi / H
    a = 0.1
    for phi in (0.0, 0.7, np.pi / 2):
        w = 1.0 + a * np.cos(k_ny * x + phi)
        F, _ = fourier_mesh(x, w, n, L, mas="pcs", interlace=True)
        got = complex(F[n // 2]) / x.size
        assert abs(got - 0.5 * a * np.exp(-1j * phi)) < 3e-3, phi
        F0, _ = fourier_mesh(x, w, n, L, mas="pcs", interlace=False)
        assert abs(abs(complex(F0[n // 2]) / x.size) - a * abs(np.cos(phi))) < 3e-3, phi
    nodes = np.arange(n) * H
    F1 = np.fft.rfft(np.asarray(paint(nodes, (-1.0) ** np.arange(n), n, L, mas="pcs", shift=0.5)))
    assert abs(F1[n // 2]) < 1e-12 * n, "the PCS kernel on half nodes vanishes at the Nyquist mode"


def test_the_kernel_of_the_nodes_alternates_and_zeroing_the_nyquist_planes_does_not_help():
    """Through the mesh at the nodes, xi - xi_exact = (1/V) sum_k (T - 1) P cos(k.r) alternates as (-1)^j along r_perp = 0
    (the kink of T across k_y = pi / H), small next to the expectation; removing the Nyquist planes adds a far larger
    (-1)^j term to the expectation itself (the sum of P over the plane), so it is not a remedy."""
    n, L = 64, 150.0
    box = ToyBoxes(box_cMpc=L, n_s=-0.4, n_cells=n, n_real=1, r_bao=40.0, sigma_bao=1.0, bao_ratio=0.001)
    P = np.asarray(grid_power(box.grf().power, (n, n, n), L)).copy()
    P[0, 0, 0] = 0.0
    T = np.asarray(node_transfer(n, L, mas="pcs", interlace=True))
    dV = (L / n) ** 3
    col = lambda Q: np.fft.irfftn(Q, s=(n, n, n))[0, : n // 2 + 1, 0] / dV
    d = col((T - 1) * P)
    tail = d[n // 2 - 8 :]
    assert np.all(np.sign(tail) == (-1.0) ** np.arange(n // 2 - 8, n // 2 + 1) * np.sign(tail[-1])), "(-1)^j"
    Z = P.copy()
    Z[:, n // 2, :] = 0.0
    z = col(Z) - col(P)
    assert np.abs(z[-8:]).min() > 5 * np.abs(tail).max(), "the plane removed: a larger alternating term"


# ----------------------------------------------------------------------------------------------------
# The mu wedges of P (``GridStatistics3D``, ``box_grid``, ``lattice_grid``, ``field_statistics``,
N, L = 32, 64.0
PK_EDGES = (0.0, 0.3, 0.6, 1.0)  # mu = 0.6 = 3 / 5 is the mu of the modes (4, 3, 0) k_f: on an inner edge
XI_EDGES = (0.0, 0.5, 1.0)


def _full_modes(n, side, los_axis=1):
    """|k| and mu = |k_los| / |k| of every mode of the full FFT grid (each counted once), k = 0 dropped."""
    f = 2 * np.pi * np.fft.fftfreq(n, side / n)
    kv = np.meshgrid(f, f, f, indexing="ij")
    k = np.sqrt(sum(x**2 for x in kv)).ravel()
    mu = np.abs(kv[los_axis]).ravel() / np.where(k > 0, k, 1.0)
    return k[k > 0], mu[k > 0], [x.ravel()[k > 0] for x in kv]


def _grid_2(**kw):
    lim = grid_limits(N, L)
    k_edges = np.linspace(0.5 * lim["k_min"], lim["k_max"], 13)
    return box_grid(N, L, k_edges=k_edges, r_edges=np.arange(0, L / 2 + 4.0, 4.0), log=None, **kw)


def test_the_wedges_of_p_and_xi_take_separate_edges():
    """``pk_mu_edges`` bins the wedges of P, ``xi_mu_edges`` those of xi; each output depends on its own edges only (bit
    for bit against a grid with both edges equal), and the axes hold "mu_edges" (xi, as before) and "pk_mu_edges"."""
    gs = _grid_2(xi_mu_edges=XI_EDGES, pk_mu_edges=PK_EDGES)
    a = gs.axes()
    np.testing.assert_array_equal(a["mu_edges"], XI_EDGES)
    np.testing.assert_array_equal(a["pk_mu_edges"], PK_EDGES)
    np.testing.assert_array_equal(a["k_mu_edges"], a["k_edges"])  # the |k| bins of the wedges: those of P(|k|)
    assert a["k_mu"].shape == a["n_modes_P_mu"].shape == (len(PK_EDGES) - 1, a["k_edges"].size - 1)
    assert a["r_mu"].shape == (len(XI_EDGES) - 1, a["r_mu_edges"].size - 1)
    d = np.asarray(PowerLawGRF(1.0, 0.1, -1.0, L=(L,) * 3, N=(N,) * 3, los_axis=1).sample(jax.random.PRNGKey(0)))
    m = gs.measure(d)
    assert m["P_mu"].shape[0] == len(PK_EDGES) - 1 and m["xi_mu"].shape[0] == len(XI_EDGES) - 1
    only_xi, only_pk = _grid_2(xi_mu_edges=XI_EDGES, pk_mu_edges=XI_EDGES), _grid_2(xi_mu_edges=PK_EDGES, pk_mu_edges=PK_EDGES)
    np.testing.assert_array_equal(m["xi_mu"], only_xi.measure(d)["xi_mu"])
    np.testing.assert_array_equal(m["P_mu"], only_pk.measure(d)["P_mu"])
    for key in ("P_iso", "P_map", "xi_iso", "xi_map"):  # the other binnings do not see the wedges
        np.testing.assert_array_equal(m[key], _grid_2().measure(d)[key])
    default = _grid_2()  # the defaults: both MU_WEDGES, as the single edges were
    np.testing.assert_array_equal(default.axes()["mu_edges"], MU_WEDGES)
    np.testing.assert_array_equal(default.axes()["pk_mu_edges"], MU_WEDGES)
    lat = lattice_grid(4, 4, 32, L, L / 4, k_edges=np.linspace(0.05, 0.3, 6), xi_mu_edges=XI_EDGES, pk_mu_edges=PK_EDGES)
    np.testing.assert_array_equal(lat.axes()["pk_mu_edges"], PK_EDGES)
    np.testing.assert_array_equal(lat.axes()["mu_edges"], XI_EDGES)
    for bad in ((0.0,), (0.0, 0.5, 0.5, 1.0), (-0.1, 1.0), (0.0, 1.2)):
        raises(ValueError, "pk_mu_edges", GridStatistics3D, (8, 8, 8), 8.0, pk_mu_edges=bad)


def test_every_mode_lies_in_one_wedge():
    """The edge rule: half-open bins [mu_i, mu_i+1), the last closed. The counts of every (wedge, |k|) cell equal a direct
    count over the full FFT grid (modes on the inner edge mu = 0.6 in the upper wedge, mu = 1 in the last, mu = 0 in the
    first), and the counts of the wedges add up to those of |k|, on the mesh and on a lattice of skewers."""
    gs = _grid_2(pk_mu_edges=PK_EDGES)
    a = gs.axes()
    k, mu, _ = _full_modes(N, L)
    assert np.any(np.isclose(mu, 0.6, rtol=0, atol=1e-12)), "modes on the inner edge exist"
    iw, ik = bin_index(mu, np.asarray(PK_EDGES)), bin_index(k, a["k_mu_edges"])
    ok = (iw >= 0) & (ik >= 0)
    direct = np.zeros(a["n_modes_P_mu"].shape)
    np.add.at(direct, (iw[ok], ik[ok]), 1.0)
    np.testing.assert_array_equal(np.asarray(a["n_modes_P_mu"]), direct)
    on_edge = np.isclose(mu, 0.6, rtol=0, atol=1e-12)
    assert np.all(iw[on_edge] == 2) and np.all(iw[np.isclose(mu, 1.0)] == 2) and np.all(iw[mu == 0] == 0)
    np.testing.assert_array_equal(np.sum(a["n_modes_P_mu"], axis=0), a["n_modes_P_iso"])
    lat = lattice_grid(4, 4, 64, L, L / 4, k_edges=np.linspace(0.05, 0.35, 7), pk_mu_edges=PK_EDGES)
    la = lat.axes()
    np.testing.assert_array_equal(np.sum(la["n_modes_P_mu"], axis=0), la["n_modes_P_iso"])


def _kaiser_case(beta, n_real=8):
    """``field_statistics`` of ``n_real`` toy fields of a power law with the Kaiser factor (1 + beta mu^2)^2 along y
    (none for beta None), as cells through the mesh, against the exact expectation on the modes (``power_mu``)."""
    g1 = PowerLawGRF(1.0, 0.1, -1.0, L=(L,) * 3, N=(N,) * 3, beta=beta, los_axis=1)
    g = PowerLawGRF(
        0.01 / float(g1.variance()), 0.1, -1.0, L=(L,) * 3, N=(N,) * 3, beta=beta, los_axis=1
    )  # sigma = 0.1: 1 + delta > 0
    gs = _grid_2(pk_mu_edges=PK_EDGES)
    cells = (grf_cells(g.sample(jax.random.PRNGKey(i)), g, {"HI": 1.0}) for i in range(n_real))
    power = g.power if beta is not None else (lambda k, mu: g.power(k))
    return g, gs, field_statistics(cells, gs, species="HI", power=power, power_mu=True, log=None)


def test_the_expectation_is_exact_on_the_modes_of_each_cell():
    """The expectation of P_mu is P(k, mu) of the Kaiser model averaged over exactly the modes of every (wedge, |k|) cell
    (a direct mean over the full FFT grid); ``grid_power(los_axis=)`` is ``PowerLawGRF.power_grid`` bit for bit; with
    ``power_mu`` an isotropic callable gives the isotropic expectation, on the mesh and on the lattice of skewers."""
    g = PowerLawGRF(2.0, 0.1, -1.0, L=(L,) * 3, N=(N,) * 3, beta=0.8, sigma_fog=3.0, los_axis=1)
    P = grid_power(g.power, (N,) * 3, L, los_axis=1)
    assert np.array_equal(np.asarray(P), np.asarray(g.power_grid())), "bit for bit"
    gs = _grid_2(pk_mu_edges=PK_EDGES)
    th = gs.theory(P)["P_mu"]
    k, mu, kv = _full_modes(N, L)
    Pk = np.asarray(g.power_at(*kv), dtype=np.float64)
    iw, ik = bin_index(mu, np.asarray(PK_EDGES)), bin_index(k, gs.k_mu_edges)
    ok = (iw >= 0) & (ik >= 0)
    s, c = np.zeros(th.shape), np.zeros(th.shape)
    np.add.at(s, (iw[ok], ik[ok]), Pk[ok])
    np.add.at(c, (iw[ok], ik[ok]), 1.0)
    np.testing.assert_allclose(th, np.where(c > 0, s / np.where(c > 0, c, 1), np.nan), rtol=tol(1e-12, 2e-6), equal_nan=True)
    iso = PowerLawGRF(2.0, 0.1, -1.0, L=(L,) * 3, N=(N,) * 3)
    a = grid_power(iso.power, (N,) * 3, L)
    b = grid_power(lambda kk, m: iso.power(kk), (N,) * 3, L, los_axis=1)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    box = ToyBoxes(box_cMpc=32.0, n_cells=16, n_real=1, r_bao=10.0, sigma_bao=2.0, bao_ratio=0.01)
    lat = lattice_grid(8, 8, 16, 32.0, 4.0, k_edges=np.linspace(0.1, 0.78, 5), pk_mu_edges=PK_EDGES)
    gb = box.grf()
    one = lattice_density_theory(gb.power, lat, 16, (2, 2))
    two = lattice_density_theory(lambda kk, m: gb.power(kk), lat, 16, (2, 2), power_mu=True)
    for key in one:
        np.testing.assert_array_equal(one[key], two[key])


@pytest.mark.parametrize("beta", [None, 1.0])
def test_the_wedges_recover_the_kaiser_factor(beta):
    """Through the mesh (k < k_Nyq / 2, the trusted range): every wedge follows its exact expectation (the mean squared
    diagonal pull over every cell < 2.5, no pull beyond 4). Divided by the isotropic expectation on the same modes (the power law alone), each wedge
    gives the Kaiser factor of its modes: 1 in every wedge for an isotropic field (equal wedges), and for a Kaiser one
    the wedge average of (1 + beta mu^2)^2, within 5 % of the continuous average in the expectation and within 10 % of
    the expectation in the measurement."""
    g, gs, res = _kaiser_case(beta)
    a = res["axes"]
    sel = np.all(np.isfinite(res["P_mu"]), axis=0) & np.all(a["k_mu"] < 0.5 * res["k_nyq"], axis=0)
    sel &= np.all(a["n_modes_P_mu"] >= 20, axis=0)
    assert sel.sum() >= 4
    pull = (res["P_mu"] - res["theory"]["P_mu"])[:, sel] / res["P_mu_err"][:, sel]
    # 8 realisations: each pull follows Student's t with 7 dof, <pull^2> = 7 / 5; the joint mean over every cell, and no outlier
    assert np.mean(pull**2) < 2.5 and np.max(np.abs(pull)) < 4.0, pull
    iso = gs.theory(grid_power(PowerLawGRF(g.A_s, g.k_0, g.n_s, L=(L,) * 3, N=(N,) * 3).power, gs.shape, gs.L))["P_mu"][:, sel]
    K = lambda m: (1.0 + (beta or 0.0) * m**2) ** 2
    expect = np.array([np.mean(K(np.linspace(lo, hi, 20001))) for lo, hi in zip(PK_EDGES[:-1], PK_EDGES[1:])])
    f_th = res["theory"]["P_mu"][:, sel].sum(1) / iso.sum(1)
    f_meas = res["P_mu"][:, sel].sum(1) / iso.sum(1)
    np.testing.assert_allclose(f_th, expect, rtol=0.05)
    np.testing.assert_allclose(f_meas, f_th, rtol=0.1)
    if beta is None:
        np.testing.assert_allclose(f_th, 1.0, rtol=tol(1e-12, 1e-6))
    else:
        assert f_th[-1] / f_th[0] > 2.0, "the Kaiser factor separates the wedges"
