"""The figures of the notebooks draw from small inputs (Agg) and show the numbers they are given: the fields, the skewers,
the isotropic statistics, the maps, the wedges, the decomposition by order and term, the references next to them, and
the folding of the BAO and line-pair scales in a periodic box. The checks are on the data drawn, not on the styling."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import QuadMesh
from matplotlib.legend import Legend
from skewerjax.core import LineBundle, lattice_columns
from skewerjax.simulations import LINE_IDS, PowerLawGRF, ToyBoxes
from skewerjax.utils import plotting as core_pl

from skewerjax_stats import decompose, ensemble_decomposition, lattice_grid, pair_imprint
from skewerjax_stats import plotting as pl
from skewerjax_stats.reference_data import P1D_DESI_DR1, P3D_PLIN_FORESTFLOW, nearest_reference

from helpers import toy_lattice_statistics

matplotlib.use("Agg")

IDS = list(LINE_IDS)  # four lines: H I, Si III, and the doublet of Si II
DV = np.asarray(LineBundle(IDS, ref_line_id=IDS[0]).delta_v)
L, N_CELLS, N_PIX, N_P_WEDGES = 8.0, 16, 64, 4


def setup_module():
    core_pl.use_style()


def teardown_function():
    plt.close("all")


@pytest.fixture(scope="module")
def field():
    """P and xi of two toy boxes through the mesh, with their exact expectation: (boxes, results)."""
    from skewerjax_stats import box_grid, field_statistics, grid_limits, set_k_edges

    b = ToyBoxes(box_cMpc=L, n_cells=N_CELLS, n_real=2, r_bao=2.5, sigma_bao=0.5, bao_ratio=1e-4, n_s=-0.4)
    lim = grid_limits(N_CELLS, L)
    k = set_k_edges(lim["k_min"], k_1=3.5 * lim["k_min"], k_2=lim["k_max"], k_max=lim["k_max"], dk_factor=0.5)
    r = np.arange(0, L / 2 + L / N_CELLS, L / N_CELLS)
    grid = box_grid(N_CELLS, L, k_edges=k, r_edges=r, pk_mu_edges=np.linspace(0, 1, N_P_WEDGES + 1), log=None)
    cells = (b.cells(i) for i in range(b.n_real))
    return b, field_statistics(cells, grid, species="HI", power=b.grf().power, log=None)


@pytest.fixture(scope="module")
def skewers():
    """The statistics of four lines on 4 x 4 skewers through two toy boxes: (boxes, results, km/s per cMpc)."""
    b = ToyBoxes(box_cMpc=L, n_cells=N_CELLS, n_real=2, bao_ratio=1e-3)
    run = toy_lattice_statistics(b, range(b.n_real), (4, 4), 40, N_PIX, decompose=True)
    return b, run, float(run["period"]) / L


@pytest.fixture(scope="module")
def wedges():
    """A decomposition of two lines by order and by pair, in the wedges of P and xi: (decomposition, grid, km/s per cMpc)."""
    nx, nl, box, dv = 6, 24, 60.0, 10.0
    grid = lattice_grid(
        nx, nx, nl, box, box / nx, k_edges=np.linspace(2 * np.pi / box, np.pi * nx / box, 5), pk_mu_edges=np.linspace(0, 1, 4)
    )
    recs = []
    for s in (0, 1):
        g = np.random.default_rng(s).normal(size=(nx, nx, nl))
        tau = np.stack([(0.6 / (j + 1)) * np.exp(0.4 * np.roll(g, 3 * j, axis=-1)).reshape(nx * nx, nl) for j in range(2)])
        recs.append(decompose(tau, dv, grid=grid, group="both", reductions=("P_mu", "xi_mu")))
    return ensemble_decomposition(recs), grid, nl * dv / box


def draw(fig):
    """Render the figure (mathtext, ticks, layout)."""
    fig.canvas.draw()
    return fig


def legend_texts(fig) -> list:
    return [t.get_text() for leg in fig.findobj(Legend) for t in leg.get_texts()]


def drawn(ax, x=None, y=None, rtol=1e-6) -> bool:
    """A curve of ``ax`` holds these values (its finite points)."""
    for ln in ax.lines:
        ok = True
        for got, want in ((ln.get_xdata(), x), (ln.get_ydata(), y)):
            if want is not None:
                got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
                got, want = got[np.isfinite(got)], want[np.isfinite(want)]
                ok &= got.shape == want.shape and np.allclose(got, want, rtol=rtol, atol=0)
        if ok:
            return True
    return False


def verticals(ax, color) -> list:
    """The positions of the vertical marks of ``ax`` in one colour."""
    xs = [ln.get_xdata() for ln in ax.lines if matplotlib.colors.same_color(ln.get_color(), color)]
    return sorted(float(x[0]) for x in xs if len(x) == 2 and x[0] == x[1])


# ------------------------------------------------------------------------------------- the style, the lines, the folding


def test_the_theme_follows_use_style():
    """``use_style`` rebinds the theme's colours in this repository's figure module too."""
    core_pl.use_style("dark")
    assert pl.FG == "white" and pl.BG == "black"
    core_pl.use_style()
    assert pl.FG == "black" and pl.BG == "white" and pl.DIM == core_pl.DIM


def test_comoving_axis():
    """v = aH x and k_v = k_x / (aH) on the secondary axes."""
    u = 80.0  # km/s per cMpc
    fig, (a, b) = plt.subplots(1, 2)
    a.set_xlim(0.0, 800.0)
    b.set(xscale="log", xlim=(1e-3, 1e-1))
    r, k = pl.comoving_axis(a, u, "r"), pl.comoving_axis(b, u, "k")
    draw(fig)
    np.testing.assert_allclose(r.get_xlim(), (0.0, 10.0))  # 800 km/s = 10 cMpc
    np.testing.assert_allclose(k.get_xlim(), (0.08, 8.0))  # 0.001 s/km = 0.08 cMpc^-1
    with pytest.raises(ValueError):
        pl.comoving_axis(a, u, "v")


def test_the_lines_and_their_pairs():
    """One style per line, names with the wavelength when a species repeats, and every pair with its separation folded into
    half the period, in a colour that does not depend on the selection."""
    period = 3961.5
    st = [pl.line_style(i, j) for j, i in enumerate(IDS)]
    assert len({s["color"] for s in st}) == len({s["marker"] for s in st}) == 4
    assert pl.line_names(IDS) == ["Lyα", "Si III", "Si II 1193", "Si II 1190"]
    assert pl.line_names(["HI-LyA", "SiII-1193"]) == ["Lyα", "Si II"]
    pairs = pl.line_pairs(IDS, DV, period)
    assert [(p["i"], p["j"]) for p in pairs] == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for p in pairs:
        assert p["fold"] == pytest.approx(pl.fold_periodic(DV[p["j"]] - DV[p["i"]], period)) and 0 <= p["fold"] <= period / 2
    assert len({p["color"] for p in pairs}) == 6
    assert [(p["i"], p["j"]) for p in pl.line_pairs(IDS, DV, period, "reference")] == [(0, 1), (0, 2), (0, 3)]
    assert pl.line_pairs(IDS, DV, period, [("SiII-1190", "SiII-1193")])[0]["color"] == pairs[5]["color"]
    with pytest.raises(ValueError, match="pairs"):
        pl.line_pairs(IDS, DV, period, "some")


def test_bao_images_in_a_periodic_box():
    """xi_box(r) = sum_n xi(|r + n L|): every point of the folded curves of ``echo_curves`` (any r_BAO, also > L / 2) lies on
    an image of the ring or of its echoes, and on the line of sight (``los_scales``) the ring is at |r_BAO - n L| and the
    echoes at |r_BAO +- Delta - n L|, folded into [0, L / 2]."""
    box, r0, d = 51.7, 147.0, 21.0  # TNG50-like: r_BAO ~ 2.8 L
    c = pl.echo_curves(r0, d, box)
    n = np.arange(-6, 7)[:, None] * box
    for key, shift in (("plus", d), ("minus", -d)):
        s = np.sqrt(r0**2 - c["r_perp"] ** 2) + shift
        dist = np.min(np.minimum(np.abs(c[key] - (s + n)), np.abs(c[key] - (-s + n))), axis=0)
        np.testing.assert_allclose(dist, 0.0, atol=1e-9)
        assert np.all((c[key] >= 0) & (c[key] <= box / 2))
    sc = pl.los_scales(r0, IDS[:2], np.array([0.0, d]), box)
    (pr,) = sc["pairs"]
    images = np.arange(0, 7) * box
    assert sc["ring"] == pytest.approx(np.min(np.abs(r0 - images))) and pr["spot"] == pytest.approx(d)
    assert pr["plus"] == pytest.approx(np.min(np.abs(r0 + d - images)))
    assert pr["minus"] == pytest.approx(np.min(np.abs(r0 - d - images)))


# ----------------------------------------------------------------------------------------------- the fields and skewers


def test_the_fields_and_the_skewers(field, skewers):
    """``plot_toy_fields``, ``plot_skewer_slice``, ``plot_toy_skewer`` (T_bar and delta as given)."""
    b, run, _ = skewers
    fl = b.fields(0)
    fig, axs, info = pl.plot_toy_fields(fl, L, arrow_every=4)
    assert axs.shape == (2, len(b.species)) and core_pl.check_fonts(draw(fig)) == []
    columns = lattice_columns(N_CELLS, (4, 4))
    ix, iz = columns[0]
    fig, _, info = pl.plot_skewer_slice(fl, L, columns, highlight=(ix, iz))
    assert info["n_row"] == 4 and info["spacing_cMpc"] == pytest.approx(4 * b.dx)
    draw(fig)
    tau, T_bar = run["tau"][0][:, 0], run["mean_transmission"]
    n = {sp: fl["n"][sp][ix, :, iz] for sp in b.species}
    for gas in (n, None):  # notebook 04 has no gas rows
        fig, axs, _ = pl.plot_toy_skewer(L, gas, run["v"], tau, mean_transmission=T_bar, points_per_cell=40, line_ids=IDS)
        draw(fig)
        assert drawn(axs[-2], run["v"], T_bar[0]) and drawn(axs[-1], run["v"], np.exp(-tau[0]) / T_bar[0] - 1)


def test_the_quickstart_figure(skewers):
    """``plot_overflux_p1d_xi`` of notebook 00: the overflux, P1D with the Si III model, the cross-correlation."""
    from skewerjax_stats import DeltaFieldBuilder, OverfluxStatistics1D, fit_mcdonald_a

    _, run, _ = skewers
    ov = DeltaFieldBuilder(run["tau"][0][:2], labels=["Lya", "SiIII"], key_joiner="+").build()
    st = OverfluxStatistics1D(ov, run["dv"]).compute_p1d().compute_xi1d()
    k = np.asarray(st.k)[1:]
    P_tot, P_ll = np.asarray(st.Pk_total)[1:].real, np.asarray(st.Pk_pair[("Lya", "Lya")])[1:].real
    fit = fit_mcdonald_a(k, P_tot, P_ll, delta_v=float(DV[1]), k_range=(0.0, 0.1))
    fig, axs = pl.plot_overflux_p1d_xi(
        run["v"], ov, st, k, P_tot, P_ll, fit, skewer=1, period=float(run["period"]), delta_v=float(DV[1])
    )
    draw(fig)
    assert drawn(axs[0], run["v"], ov.total[1], rtol=1e-5) and drawn(axs[1], k, k * P_tot / np.pi, rtol=1e-5)


# ------------------------------------------------------------------------------------------------- isotropic statistics


def test_the_isotropic_statistics_of_a_field(field):
    b, res = field
    a, lim = res["axes"], res["limits"]
    fig, axs, out = pl.plot_isotropic_recovery(res, r_bao=2.5, grf=b.grf(), show_analytic=True, bao_k=np.array([1.0, 2.0]))
    draw(fig)
    assert drawn(axs[0, 0], a["k_iso"], res["P_iso"]) and drawn(axs[0, 0], a["k_iso"], res["theory"]["P_iso"])
    assert out["P_chi2_dof"] > 0 and out["xi_chi2_dof"] > 0
    np.testing.assert_allclose(out["xi_curve_r"], (lim["r_min"], lim["r_max"]))
    bare = {k: v for k, v in res.items() if k != "theory"}  # a simulation: no expectation, no residuals
    fig, axs, _ = pl.plot_isotropic_recovery(bare, r_bao=13.0)
    assert verticals(axs[0, 1], pl.scale_style("bao")["color"]) == [pytest.approx(3.0)], "r_BAO > L / 2: its folded image"
    with pytest.raises(ValueError, match="other k_edges"):
        pl.plot_isotropic_recovery(res, k_edges=a["k_edges"][:-1])
    with pytest.raises(ValueError, match="quantity"):
        pl.plot_isotropic_recovery(res, quantity="r2")


def test_the_isotropic_statistics_of_the_overfluxes(skewers):
    """``plot_overflux_3d``: every field with its name, the imprints of the pairs, the linear P(k), an expectation, and the
    two legends on or off."""
    _, run, u = skewers
    a, f3 = run["axes3d"], run["flux3d"]
    kl = np.geomspace(1e-3, 100, 300)
    lin = dict(k=kl, P=1.0 / kl)
    kw = dict(kms_per_cMpc=u, r_bao=2.0, delta_v=DV, line_ids=IDS, box=L, bao_k=[1.2], linear_pk=lin)
    fig, axs = pl.plot_overflux_3d(f3, a, **kw)
    draw(fig)
    assert drawn(axs["P"], a["k_iso"], f3["total"]["P_iso"]) and drawn(axs["xi"], y=a["r_iso"] ** 2 * f3["total"]["xi_iso"])
    (line,) = [ln for ln in axs["P"].lines if ln.get_gid() == "linear_pk"]
    np.testing.assert_allclose(line.get_ydata(), 1.0 / line.get_xdata(), rtol=1e-3)
    lo, hi = axs["P"].get_xlim()
    for p in pl.line_pairs(IDS, DV / u, L):
        np.testing.assert_allclose(verticals(axs["P"], p["color"]), pair_imprint(p["fold"], hi, kind="iso", k_min=lo))
        r0, r1 = axs["xi"].get_xlim()
        assert verticals(axs["xi"], p["color"]) == ([pytest.approx(p["fold"])] if r0 <= p["fold"] <= r1 else [])
    fields, other = {"Lyα", "Si III", "Si II 1193", "Si II 1190", "total"}, {"BAO maxima", pl.LINEAR_PK_LABEL}
    assert fields | other <= set(legend_texts(fig))
    assert not other & set(legend_texts(pl.plot_overflux_3d(f3, a, other_legend=False, **kw)[0]))
    assert not fields & set(legend_texts(pl.plot_overflux_3d(f3, a, species_legend=False, **kw)[0]))
    th = run["density_theory"]  # the density at the points of the skewers, with its exact expectation
    fig, axs = pl.plot_overflux_3d(run["density3d"], run["density_axes3d"], kms_per_cMpc=u, theory=th)
    assert drawn(axs["P"], run["density_axes3d"]["k_iso"], th["P_iso"])


# -------------------------------------------------------------------------------------------------------------- the maps


def test_the_maps_of_a_field(field):
    """``plot_kpar_kperp_maps``, ``plot_rpar_rperp_maps``: the expected and the measured figure, on one colour norm."""
    _, res = field
    for f, key in ((pl.plot_kpar_kperp_maps, "P_map"), (pl.plot_rpar_rperp_maps, "xi_map")):
        figs, axs, _ = f(res, n_sigma=2, quantity="xi", color_scale="symlog", r_bao=2.5) if key == "xi_map" else f(res)
        for fig in figs:
            draw(fig)
        m0, m1 = axs[0].collections[0], axs[1].collections[0]
        assert len(figs) == 2 and (m0.norm.vmin, m0.norm.vmax) == (m1.norm.vmin, m1.norm.vmax)
        shown, want = np.ma.filled(m1.get_array(), np.nan).ravel(), np.asarray(res[key]).ravel()
        np.testing.assert_allclose(shown[np.isfinite(shown)], want[np.isfinite(want)], rtol=1e-6)


def test_the_maps_of_the_overflux(skewers):
    """``plot_overflux_rpar_rperp``: a spot per pair of lines and the echoes of the ring, folded with the period, in km/s;
    ``plot_overflux_kpar_kperp``; both for the density too, in comoving units against its expectation."""
    _, run, u = skewers
    tot = dict(run["flux3d"]["total"], axes=run["axes3d"])
    fig, _, marks = pl.plot_overflux_rpar_rperp(tot, kms_per_cMpc=u, r_bao=2.0, delta_v=DV, pairs="all", line_ids=IDS)
    draw(fig)
    pairs = pl.line_pairs(IDS, DV / u, L)
    np.testing.assert_allclose(sorted(s["r_par"][0] for s in marks["spots"]), sorted(u * p["fold"] for p in pairs))
    for p in pairs:
        e = marks["echoes"][p["text"]]
        np.testing.assert_allclose(e["plus"], u * pl.fold_periodic(np.sqrt(2.0**2 - e["r_perp"] ** 2) + p["dv"], L))
    fig, _, chi2 = pl.plot_overflux_kpar_kperp(tot, kms_per_cMpc=u)
    draw(fig)
    assert chi2 is None
    dens = dict(run["density3d"]["total"], axes=run["density_axes3d"])
    kw = dict(kms_per_cMpc=u, unit="cMpc", theory=run["density_theory"])
    draw(pl.plot_overflux_rpar_rperp(dens, r_bao=2.0, **kw)[0])
    assert pl.plot_overflux_kpar_kperp(dens, **kw)[2] > 0


def test_axis_mode_strips():
    """The two axis planes the (k_perp, k_par) map leaves out (``GridStatistics3D``: ``P_kperp0`` per k_par row,
    ``P_kpar0`` per k_perp bin) equal the FFT's modes there, and the k map draws them in the strips [0, k_f / 2)."""
    import jax

    from skewerjax_stats import GRID_KEYS, GridStatistics3D, ensemble_mean
    from skewerjax_stats.binning import native_edges

    n, box = 16, 12.0
    k_f = 2 * np.pi / box
    g = PowerLawGRF(A_s=0.02, k_0=2.0, n_s=-1.25, L=(box,) * 3, N=(n,) * 3, los_axis=1)
    edges = native_edges(k_f, n // 2, start=1)  # one row and one column per mode, from k_f / 2
    gs = GridStatistics3D(g.shape, g.L, los_axis=1, kpar_edges=edges, kperp_edges=edges)
    fields = [np.asarray(g.sample(jax.random.PRNGKey(i)), dtype=float) for i in range(2)]
    one, a = gs.measure(fields[0]), gs.axes()
    P = gs.dV / gs.N * np.abs(np.fft.fftn(fields[0])) ** 2
    want = [0.5 * (P[0, m, 0] + P[0, -m, 0]) if m < n // 2 else P[0, m, 0] for m in range(1, n // 2 + 1)]  # +-m: one row
    np.testing.assert_allclose(one["P_kperp0"], want, rtol=2e-5)
    i = np.fft.fftfreq(n, 1.0 / n)
    kp = k_f * np.sqrt(i[:, None] ** 2 + i[None, :] ** 2)  # the k_par = 0 plane (k_x, 0, k_z)
    j = np.where(kp > 0, np.digitize(kp, edges) - 1, -1)
    want0 = [P[:, 0, :][j == b].mean() if np.any(j == b) else np.nan for b in range(edges.size - 1)]
    np.testing.assert_allclose(one["P_kpar0"], want0, rtol=2e-5)
    assert a["n_modes_P_kperp0"].sum() == n - 1, "every mode of the axis"
    assert a["n_modes_P_kpar0"].sum() == np.sum((j >= 0) & (j < edges.size - 1)), "every mode of the plane inside the bins"
    res = dict(ensemble_mean([gs.measure(f) for f in fields], GRID_KEYS), axes=a)
    _, ax, _ = pl.plot_overflux_kpar_kperp(res, unit="cMpc")
    _, col, row = [c for c in ax.collections if isinstance(c, QuadMesh)]  # the map, k_perp = 0, k_par = 0
    np.testing.assert_allclose(np.ma.filled(col.get_array(), np.nan).ravel(), res["P_kperp0"])
    np.testing.assert_allclose(np.ma.filled(row.get_array(), np.nan).ravel(), res["P_kpar0"])
    _, ax, _ = pl.plot_overflux_kpar_kperp(res, unit="cMpc", show_axis_modes=False)
    assert len([c for c in ax.collections if isinstance(c, QuadMesh)]) == 1


# ------------------------------------------------------------------------------------------------------------ the wedges


@pytest.mark.parametrize("panels", [False, True])
def test_the_wedges_of_p(field, panels):
    """``plot_pk_mu_wedges``: every wedge as measured, or divided by the linear P cell by cell (``ratio_to``: the linear P is
    the line 1), and the points of a reference in its own wedges (``ratio_reference``), as given."""
    _, res = field
    a, P = res["axes"], res["P_mu"]
    fig, axs, chi2 = pl.plot_pk_mu_wedges(res, panels=panels, bao_k=[2.0], delta_v=[0.0, 300.0], kms_per_cMpc=100.0)
    draw(fig)
    assert len(chi2) == N_P_WEDGES and np.all(np.isfinite(chi2))
    for w in range(N_P_WEDGES):
        ok = np.isfinite(P[w])
        assert drawn(axs[w if panels else 0], a["k_iso"][ok] if panels else None, P[w][ok]), w  # one panel: offset in k
    R = 1e3 * np.nanmax(P) * (1.0 + np.arange(P.size).reshape(P.shape) / P.size)  # a different divisor in every cell
    ref = P3D_PLIN_FORESTFLOW
    kw = dict(panels=panels, ratio_to={"P_mu": R}, ratio_reference=ref, y_scale="linear", k_scale="log")
    bare = {k: v for k, v in res.items() if k != "theory"}
    fig, axs, _ = pl.plot_pk_mu_wedges(bare, linear_pk=(a["k_iso"], a["k_iso"]), **kw)
    draw(fig)
    for w in range(N_P_WEDGES):
        ok = np.isfinite(P[w])
        assert drawn(axs[w if panels else 0], y=(P[w] / R[w])[ok]), w
        assert drawn(axs[w if panels else 0], ref["k"][w], ref["ratio"][w]), "the four reference wedges, the same edges"
    with pytest.raises(ValueError, match="other k_mu_edges"):
        pl.plot_pk_mu_wedges(res, k_edges=a["k_mu_edges"][:-1])
    with pytest.raises(ValueError, match="shape of the wedges"):
        pl.plot_pk_mu_wedges(res, ratio_to=R[:, :-1])
    with pytest.raises(ValueError, match="needs ratio_to"):
        pl.plot_pk_mu_wedges(res, ratio_reference=ref)


def test_the_wedges_of_xi(field, skewers):
    """``plot_xi_mu_wedges``: against the expectation, and with the scales of every pair of lines on the line of sight."""
    _, res = field
    fig, axs, chi2 = pl.plot_xi_mu_wedges(res, quantity="xi", y_scale="symlog")
    draw(fig)
    assert len(axs) == 2 and len(chi2) == len(pl.MU_WEDGES) - 1
    assert drawn(axs[0], y=res["xi_mu"][0][np.isfinite(res["xi_mu"][0])])
    _, run, u = skewers
    tot = dict(run["flux3d"]["total"], axes=run["axes3d"])
    fig, axs, chi2 = pl.plot_xi_mu_wedges(tot, kms_per_cMpc=u, r_bao=2.0, delta_v=DV, box=L, line_ids=IDS)
    lo, hi = axs[0].get_xlim()
    assert chi2 is None
    for p in pl.los_scales(2.0, IDS, DV / u, L)["pairs"]:
        want = {round(p[k], 6) for k in ("spot", "plus", "minus") if lo <= p[k] <= hi}
        assert {round(x, 6) for x in verticals(axs[0], p["color"])} == want, p["text"]


def test_empty_wedge_cells():
    """A (wedge, bin) cell with no mode or separation is NaN (measurement, error, expectation, centre), never a number; an
    empty bin between two computed ones is drawn as an open marker, and nothing beyond the first and last computed."""
    from skewerjax_stats import box_grid, field_statistics, grid_limits, set_k_edges, set_r_edges

    b = ToyBoxes(box_cMpc=L, n_cells=N_CELLS, n_real=2, bao_ratio=1e-4)
    lim, dx = grid_limits(N_CELLS, L), L / N_CELLS
    k = set_k_edges(lim["k_min"], k_1=3.5 * lim["k_min"], k_2=lim["k_max"], k_max=lim["k_max"], dk_factor=0.5)
    mu = np.sin(np.linspace(0.0, np.pi / 2, 9))  # narrow wedges near mu = 1: empty cells at small k and r
    r = set_r_edges(dx, dx, L=L, r_1=3 * dx, r_2=L / 2)
    grid = box_grid(N_CELLS, L, k_edges=k, r_edges=r, pk_mu_edges=mu, xi_mu_edges=mu, log=None)
    res = field_statistics((b.cells(i) for i in range(2)), grid, species="HI", power=b.grf().power, log=None)
    a = res["axes"]
    for key, count, centre in (("P_mu", "n_modes_P_mu", "k_mu"), ("xi_mu", "n_lags_xi_mu", "r_mu")):
        empty = np.asarray(a[count]) == 0
        assert empty.any() and np.all(np.isfinite(res[key][~empty]))
        for arr in (res[key], res[key + "_err"], res["theory"][key], a[centre]):
            assert np.all(np.isnan(np.asarray(arr)[empty]))
    _, axs, _ = pl.plot_pk_mu_wedges(res, panels=True)
    n_open = 0
    for w, ax in enumerate(axs):
        computed = np.flatnonzero(np.asarray(a["n_modes_P_mu"])[w] > 0)
        inner = computed[-1] - computed[0] + 1 - computed.size
        xs = [ln.get_xdata() for ln in ax.lines if ln.get_marker() == "o" and ln.get_markerfacecolor() == "none"]
        assert sum(map(len, xs)) == inner, w
        n_open += inner
    assert n_open > 0


# --------------------------------------------------------------------------------------- P1D, xi1D, the orders and terms


def test_p1d_next_to_a_reference(skewers):
    """``plot_p1d_reference``: k P1D / pi at every native mode, next to one redshift or all of them, with the BAO maxima and
    the imprints of the pairs at 2 pi n / Delta v, or without them."""
    _, run, u = skewers
    one = nearest_reference(P1D_DESI_DR1, 3.008)
    assert one["z"] == 3.0
    k = np.asarray(run["p1d"]["k"])[1:]
    y = k * np.asarray(run["p1d"]["p1d"])[0, 1:] / np.pi
    kw = dict(kms_per_cMpc=u, delta_v=DV, line_ids=IDS, bao_k=[0.01], bao_label="BAO", k_max=1.1 * k[-1])
    for ref in (one, P1D_DESI_DR1):
        fig, ax = pl.plot_p1d_reference(run["p1d"], ref, **kw)
        draw(fig)
        assert drawn(ax, k, y)
    lo, hi = ax.get_xlim()
    pairs = pl.line_pairs(IDS, DV, float(run["period"]))
    for p in pairs:
        np.testing.assert_allclose(verticals(ax, p["color"]), pair_imprint(p["fold"], hi, k_min=lo))
    fig, ax = pl.plot_p1d_reference(run["p1d"], one, show_bao=False, show_imprints=False, **kw)
    assert "BAO" not in legend_texts(fig) and not any(verticals(ax, p["color"]) for p in pairs)


def test_the_1d_orders_and_terms(skewers):
    """P1D and xi1D of four lines by order and by term: the mean over the boxes of every order, at every mode or lag."""
    _, run, u = skewers
    ens = run["flux"]
    k = np.asarray(ens["k"])[1:]
    order2 = np.asarray(ens["P_order_each"])[:, 2, 1:].mean(0)
    kw = dict(kms_per_cMpc=u, line_ids=IDS, delta_v_list=DV)
    fig, axs = pl.plot_p1d_orders(ens, **kw)
    draw(fig)
    assert drawn(axs[0], k, order2)
    draw(pl.plot_xi1d_orders(ens, quantity="r2xi", y_scale="symlog", **kw)[0])
    fig, axs = pl.plot_p1d_terms(ens, orders=[2], terms=["1–2", "1–3"])  # the lines by their number
    names = [t.get_text() for t in axs[0].get_legend().get_texts()]
    assert {"1–2", "1–3"} <= set(names) and "1–1" not in names and any(x.startswith("other") for x in names)
    draw(pl.plot_xi1d_terms(ens, max_terms=4, **kw)[0])
    with pytest.raises(ValueError, match="quantity"):
        pl.plot_xi1d_orders(ens, quantity="r3")
    # in the format of plot_p1d_reference (notebook 04): k P1D / pi, |.| on the logarithmic axis
    kw = dict(kms_per_cMpc=u, line_ids=IDS, delta_v=DV)
    for y_scale, value in (("log", np.abs(order2)), ("symlog", order2)):
        fig, ax = pl.plot_p1d_orders_reference(ens, P1D_DESI_DR1[2.2], y_scale=y_scale, **kw)
        draw(fig)
        assert ax.get_yscale() == y_scale and drawn(ax, k, k * value / np.pi)
    n = len(legend_texts(fig))
    fig, _ = pl.plot_p1d_orders_reference(ens, P1D_DESI_DR1[2.2], order2_terms=True, **kw)
    assert len(legend_texts(fig)) == n + 4 + 6 + 1, "the autos and crosses of order 2, each on its own"
    figs, axs = pl.plot_p1d_terms_reference(ens, None, orders=[2, 3], **kw)
    for f in figs:
        draw(f)
    assert len(figs) == 2 and axs[0].get_ylim() == axs[1].get_ylim(), "one figure per order, the same range"


def test_the_wedges_by_order_and_term(wedges):
    """``plot_pk_mu_orders``, ``plot_xi_mu_orders``, ``plot_pk_mu_terms``, ``plot_xi_mu_terms``: the total and the orders of
    every wedge, the sum rule at rounding level, the ratio to the linear P, and the options of notebook 04."""
    dec, grid, u = wedges
    a = grid.axes()
    kw = dict(axes=a, limits=grid.limits(), delta_v=DV[:2], line_ids=IDS[:2], kms_per_cMpc=u)
    P = np.asarray(dec["P_mu_total"])
    fig, axs, info = pl.plot_pk_mu_orders(dec, k_edges=a["k_mu_edges"], **kw)
    draw(fig)
    assert axs.shape == info["residual"].shape == info["sum_rule"].shape == (3,) and np.all(info["sum_rule"] < 5e-6)
    assert all(drawn(axs[w], y=P[w]) for w in range(3))
    fig, axs, info = pl.plot_xi_mu_orders(dec, wedges=[1, 3], **kw)
    draw(fig)
    assert info["wedges"].tolist() == [1, 3] and np.all(info["sum_rule"] < 5e-6)
    fig, _, info = pl.plot_pk_mu_terms(dec, orders=(2,), **kw)
    draw(fig)
    assert info["terms"][2] == ["$\\mathcal{C}$–12", "1–1", "1–2", "2–2"]
    draw(pl.plot_xi_mu_terms(dec, **kw)[0])
    # P(k, mu) / P_lin on one panel, with the autos and crosses of order 2, without the sum and the residuals
    R = 2.0 + np.arange(P.size, dtype=float).reshape(P.shape)
    plain, _, _ = pl.plot_pk_mu_orders(dec, ratio_to=R, panels=False, **kw)
    opts = dict(order2_terms=True, show_sum=False, residuals=False, ratio_reference=P3D_PLIN_FORESTFLOW)
    fig, axs, info = pl.plot_pk_mu_orders(dec, ratio_to=R, panels=False, **opts, **kw)
    draw(fig)
    assert len(fig.axes) < len(plain.axes) and info["residual"] is None, "no panel of residuals"
    assert all(drawn(axs[0], y=P[w] / R[w]) for w in range(3))
    assert any("auto" in t for t in legend_texts(fig)) and not any("sum" in t for t in legend_texts(fig))
    with pytest.raises(ValueError, match="measured with other"):
        pl.plot_pk_mu_orders(dec, axes=a, k_edges=a["k_mu_edges"][:-1])
    no_pairs = {k: v for k, v in dec.items() if "_pair" not in k}
    with pytest.raises(ValueError, match="needs the pairs"):
        pl.plot_xi_mu_terms(no_pairs, axes=a)
    with pytest.raises(ValueError, match="order2_terms needs"):
        pl.plot_pk_mu_orders(no_pairs, axes=a, order2_terms=True)


def test_the_forestflow_reference():
    """The digitised P_3D / P_lin: one curve per wedge, increasing k, inside the frame of the published figure."""
    ref = P3D_PLIN_FORESTFLOW
    (x0, x1), (y0, y1) = ref["xlim_figure"], ref["ylim_figure"]
    assert np.allclose(ref["mu_edges"], np.linspace(0, 1, 5)) and len(ref["k"]) == len(ref["ratio"]) == 4
    for k, r in zip(ref["k"], ref["ratio"]):
        assert k.shape == r.shape and np.all(np.diff(k) > 0) and np.all((k > x0) & (k < x1) & (r > y0) & (r < y1))


def test_figure_saver(tmp_path):
    """The current figure under one name, given figures under as many names, the format; a second run replaces the files."""
    save = pl.figure_saver(tmp_path / "figures" / "nb")
    figs = [plt.figure(figsize=(2, n)) for n in (1, 2)]
    for _ in range(2):
        assert save("last") == tmp_path / "figures" / "nb" / "last.png"
        save(("a", "b"), figs)
    assert sorted(f.name for f in (tmp_path / "figures" / "nb").iterdir()) == ["a.png", "b.png", "last.png"]
    assert pl.figure_saver(tmp_path, fmt="pdf")("c").read_bytes().startswith(b"%PDF")
    with pytest.raises(ValueError):
        save(("a", "b"), figs[:1])


# ------------------------------------------------------------------------------------- pairs at their true separation


@pytest.fixture(scope="module")
def line_lags():
    """Two lines, D = 170 km/s in a period of 240 km/s: (line_xi1d, line_xi3d, the ordinary statistics of the total, the grid)."""
    from skewerjax_stats import DeltaFieldBuilder, decompose_1d, line_xi1d, line_xi3d, measure_lattice

    nx, nl, box, dv, D = 6, 24, 24.0, 10.0, [0.0, 170.0]
    grid = lattice_grid(nx, nx, nl, box, box / nx, k_edges=np.linspace(0.3, 0.7, 3), r_edges=np.arange(0, 13.0, 2.0))
    g = np.exp(np.random.default_rng(0).normal(size=(nx * nx, nl)))
    tau = np.stack([0.3 * g, 0.2 * np.roll(g, -17, axis=-1)])
    ov = DeltaFieldBuilder(tau, labels=["a", "b"], mean="global").build()
    kw = dict(line_ids=IDS[:2], warn=False)
    one = line_xi1d(decompose_1d(tau, dv, mean="global"), D, **kw)
    d = np.stack([np.asarray(ov.delta_terms[k]) for k in ("a", "b")])
    three = line_xi3d(d, ov.C_per_pixel, grid, dv, D, total=ov.total, **kw)
    return one, three, measure_lattice(np.asarray(ov.total), grid), grid


PAIR = pl.pair_color(IDS[:2])


def _texts(ax) -> str:
    return " ".join(t.get_text() for t in ax.texts).replace("\n", " ")


def test_xi1d_line_lags(line_lags):
    one, *_ = line_lags
    fig, axs = pl.plot_xi1d_line_lags(one)
    draw(fig)
    total = axs[0].get_lines()[0]
    np.testing.assert_allclose(total.get_ydata(), np.roll(one["total"], -12))
    cross = axs[1].get_lines()[0]
    np.testing.assert_allclose(cross.get_ydata(), one["crosses"][0])
    assert cross.get_xdata()[np.argmax(cross.get_ydata())] == 170.0
    assert 70.0 in np.round(verticals(axs[0], PAIR), 6) and 170.0 in np.round(verticals(axs[1], PAIR), 6)  # folded, true
    assert "1 of 1 pairs folded" in _texts(axs[0])
    ens = dict(one, crosses_err=0.1 * np.abs(one["crosses"]))
    assert pl.plot_xi1d_line_lags(ens)[1][1].collections
    fig, axs = pl.plot_xi1d_line_lags(dict(one, check=dict(one["check"], note="")))  # nothing to warn of: no note
    assert "folded" not in _texts(axs[0])


def test_xi3d_line_lags(line_lags):
    _, three, box, grid = line_lags
    fig, axs = pl.plot_xi_map_line_lags(three, box["xi_map"], grid)
    draw(fig)
    left, right = (next(c for c in a.collections if isinstance(c, QuadMesh)) for a in axs)
    np.testing.assert_allclose(np.ma.filled(left.get_array(), np.nan).ravel(), box["xi_map"].ravel())
    np.testing.assert_allclose(np.ma.filled(right.get_array(), np.nan).ravel(), three["xi_map_order2"].ravel())
    assert axs[1].get_ylim()[1] > 17.0 and "folded" in _texts(axs[0])
    fig, axs = pl.plot_xi_wedges_line_lags(three, box["xi_mu"], grid, r_bao=5.0)
    draw(fig)
    assert len(axs) == 4 and {17.0, 12.0, 22.0} <= set(np.round(verticals(axs[-1], PAIR), 6))
    np.testing.assert_allclose(axs[-1].get_lines()[2].get_ydata(), three["xi_mu"][2, -1])
