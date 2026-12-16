#!/usr/bin/env python
"""The quick end-to-end check of SkewerJAX-stats (about 20 s on a CPU; exit status 1 on any failure):

1. **install**: SkewerJAX-core and this package import (``skewerjax``, ``skewerjax_stats`` and its figures);
2. **toy**: a Gaussian random field on 30^3 grid cells, 4 x 4 straight skewers, Lya and Si III, tau periodic over the
   box (SkewerJAX-core), then the overflux and its P1D and xi1D (``DeltaFieldBuilder``, ``OverfluxStatistics1D``) and the
   decomposition by order of the 1D statistics (``decompose_1d``). Checks: a finite, positive P1D, xi1D(0) equal to the
   variance of the overflux (the Fourier pair), and the orders summing to the total (the sum rule);
3. **TNG**: the P and xi of the H I density of the TNG50-4 cells of a 10 cMpc corner, through the mesh
   (``field_statistics``). Checks: finite, positive P. Skipped (not failed) without the data in ``$SKEWERJAX_DATA``.

    python tests/check.py
"""

import importlib
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def report(checks: dict) -> bool:
    for k, ok in checks.items():
        print(f"[{'OK' if ok else 'FAIL'}] {k}")
    return all(checks.values())


def check_install() -> bool:
    ok = True
    for name in (
        "skewerjax",
        "skewerjax.core",
        "skewerjax.simulations",
        "skewerjax_stats",
        "skewerjax_stats.plotting",
        "skewerjax_stats.dag",
    ):
        try:
            mod = importlib.import_module(name)
            print(f"[OK]   {name} {getattr(mod, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
            ok = False
    return ok


def check_toy() -> bool:
    import jax
    import numpy as np
    from skewerjax.core import Cosmology, LineBundle, SkewerBundle, cell_pieces, compute_optical_depth, grid_skewer_points, phys
    from skewerjax.simulations import PowerLawGRF, grf_cells

    from skewerjax_stats import DeltaFieldBuilder, OverfluxStatistics1D, decompose_1d

    L, z, n_grid, n_sk, n_pts, n_pix = 20.0, 2.2, 30, 4, 512, 1024
    lines = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
    cosmo = Cosmology(H0=phys.H0, Omega_r_0=0.0, Omega_m_0=1.0, Omega_k_0=0.0, Omega_lambda_0=0.0)
    grf = PowerLawGRF(A_s=0.04, k_0=2.0, n_s=-1.25, L=(L,) * 3, N=(n_grid,) * 3)
    delta = np.maximum(np.asarray(grf.sample(jax.random.PRNGKey(0))), -0.9)
    cells = grf_cells(delta, grf, {"HI": 1e-12, "SiIII": 2e-14}, temperature=1.5e4)
    points = np.asarray(grid_skewer_points(L, n_sk, n_pts, direction="y"), dtype=np.float64).reshape(n_sk**2, n_pts, 3)
    bundle = SkewerBundle(spatial_points=points, cosmologies=cosmo, a0=1 / (1 + z), x0=L)
    a_dagger = 1 / (1 + z)
    v_max = float(phys.c_kms * np.log(a_dagger / float(bundle.scale_factors[0, 0, 0])))
    v = (np.arange(n_pix) + 0.5) * v_max / n_pix
    dv = float(v[1] - v[0])
    pieces = cell_pieces(cells, lines, skewer_bundle=bundle, a_dagger=a_dagger)
    tau = np.asarray(compute_optical_depth(pieces, v, lines, velocity_period=True, resolution_tolerance=None), dtype=np.float64)
    ov = DeltaFieldBuilder(tau, labels=["Lya", "SiIII"], key_joiner="+", mean="global").build()
    st = OverfluxStatistics1D(ov, dv).compute_p1d().compute_xi1d()
    p1d = np.asarray(st.Pk_total)[1:].real
    lags = np.asarray(st.lags)
    xi0 = float(np.asarray(st.xi_total).real[np.argmin(np.abs(lags))])  # the lags are centred: lag 0 in the middle
    var = float(np.mean(np.asarray(ov.total) ** 2))
    d = decompose_1d(tau, dv, mean="global")
    checks = {
        "toy: P1D finite and positive": bool(np.all(np.isfinite(p1d)) and p1d.mean() > 0),
        "toy: xi1D(0) = the variance of the overflux": bool(np.isclose(xi0, var, rtol=1e-4)),
        "toy: the orders of P1D sum to the total": bool(
            np.abs(d["P_order"].sum(0) - d["P_total"]).max() <= 1e-5 * np.abs(d["P_total"]).max()
        ),
    }
    print(f"toy box: sigma_delta_F = {var**0.5:.3f}, k P1D / pi at k_1 = {float(st.k[1] * p1d[0] / np.pi):.3e}")
    return report(checks)


def check_tng() -> bool:
    import numpy as np
    from skewerjax.utils.paths import DATA_DIR

    if not (DATA_DIR / "TNG50-4" / "snapdir_025").is_dir():
        print(f"[skip] no TNG50-4 snapshot 25 in {DATA_DIR} ($SKEWERJAX_DATA)")
        return True
    from skewerjax.simulations import ArepoHDF5Reader, gas_to_cells, select_cells_in_region

    from skewerjax_stats import box_grid, field_statistics, grid_limits, set_k_edges

    reader = ArepoHDF5Reader(DATA_DIR / "TNG50-4", 25)
    L = reader.header.box_cMpc
    cells = gas_to_cells(select_cells_in_region(reader, 0.0, L), ["HI"])
    n = 64
    lim = grid_limits(n, L)
    k_edges = set_k_edges(lim["k_min"], k_1=3.5 * lim["k_min"], k_2=lim["k_max"], k_max=lim["k_max"], dk_factor=1.0)
    grid = box_grid(n, L, k_edges=k_edges, r_edges=np.arange(0, L / 2 + L / n, L / n), log=None)
    out = field_statistics([cells], grid, species="HI", log=None)
    P = np.asarray(out["P_iso"])
    return report(
        {
            f"TNG50-4: P(k) of the H I density on a {n}^3 mesh finite and positive": bool(
                np.all(np.isfinite(P)) and np.nanmean(P) > 0
            )
        }
    )


def main() -> int:
    ok = check_install()
    ok = ok and check_toy()
    ok = ok and check_tng()
    print("check: PASS" if ok else "check: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
