"""The linear matter power spectrum of a cosmology from the Boltzmann solver CLASS (``classy``), as a reference line in the
figures of the statistics of a simulation with a known cosmology (notebook 04: ``plot_overflux_3d``, ``plot_pk_mu_wedges``,
``plot_pk_mu_orders``, their ``linear_pk``).

``linear_power`` returns P_lin(k, z) as CLASS gives it (``Class.pk_lin``), with no bias, redshift-space distortion,
window or binning: k in comoving Mpc^-1 and P in comoving Mpc^3, the units of the statistics of this package (cMpc, not
h^-1 Mpc). CLASS is optional: its Python wrapper comes from PyPI (``pip install classy``; ``environment.yml`` has it) and is
imported only when ``linear_power`` is called. ``linear_power_on_grid`` bins P_lin over the modes of a grid exactly like
a measurement, to divide the measured P by it bin by bin (P(k, mu) / P_lin, ``ratio_to`` of the wedge figures).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

# the keys of a cosmology dict (e.g. ``skewerjax.simulations.TNG_COSMOLOGY``) and the CLASS parameter each one sets
_KEYS = ("h", "Omega_m", "Omega_b", "n_s")
K_MAX_SIGMA8 = 10.0  # [Mpc^-1]: the smallest k_max of CLASS's table, so that sigma_8 is normalised right whatever k is asked


def class_parameters(cosmology: Mapping, z_max: float, k_max: float, extra: Mapping | None = None) -> dict:
    """The CLASS input of ``cosmology`` (a dict with ``h``, ``Omega_m``, ``Omega_b``, ``n_s`` and the amplitude,
    ``sigma_8`` or ``A_s``; optional ``Omega_Lambda``, ``Omega_k``, ``m_ncdm`` [eV, one massive species]): the matter
    power spectrum up to ``k_max`` [Mpc^-1] and ``z_max``. Omega_cdm = Omega_m - Omega_b (- Omega_ncdm); flat unless
    ``Omega_k`` is given or ``Omega_m + Omega_Lambda`` differs from 1 (then Omega_k = 1 - Omega_m - Omega_Lambda, with
    the radiation of CLASS in the closure). ``extra``: more CLASS parameters, which take precedence."""
    missing = [k for k in _KEYS if k not in cosmology]
    if missing or not ("sigma_8" in cosmology or "A_s" in cosmology):
        raise ValueError(f"cosmology needs {_KEYS} and sigma_8 or A_s; missing {missing or ['sigma_8 / A_s']}.")
    h, om, ob = float(cosmology["h"]), float(cosmology["Omega_m"]), float(cosmology["Omega_b"])
    p = {
        "output": "mPk",
        "P_k_max_1/Mpc": float(k_max),
        "z_max_pk": float(z_max),
        "h": h,
        "Omega_b": ob,
        "n_s": float(cosmology["n_s"]),
    }
    o_nu = 0.0
    if cosmology.get("m_ncdm"):
        p.update(N_ncdm=1, m_ncdm=float(cosmology["m_ncdm"]), N_ur=2.0328)
        o_nu = float(cosmology["m_ncdm"]) / (93.14 * h**2)
    p["Omega_cdm"] = om - ob - o_nu
    if "sigma_8" in cosmology:
        p["sigma8"] = float(cosmology["sigma_8"])
    else:
        p["A_s"] = float(cosmology["A_s"])
    if "Omega_k" in cosmology:
        p["Omega_k"] = float(cosmology["Omega_k"])
    elif "Omega_Lambda" in cosmology and abs(om + float(cosmology["Omega_Lambda"]) - 1.0) > 1e-6:
        p["Omega_k"] = 1.0 - om - float(cosmology["Omega_Lambda"])
    p.update(extra or {})
    return p


def linear_power(
    z: float, cosmology: Mapping, k=None, *, k_min: float = 1e-3, k_max: float = 20.0, n_k: int = 512, extra=None
) -> dict:
    """The linear matter power spectrum P_lin(k, z) of ``cosmology`` from CLASS (module docstring).

    z : the redshift (e.g. the snapshot's); cosmology : a dict as ``class_parameters`` (``TNG_COSMOLOGY`` of
    SkewerJAX-core, with the header's h and Omega_m if they differ); k : the wavenumbers [comoving Mpc^-1] (default
    ``n_k`` log-spaced from ``k_min`` to ``k_max``); extra : more CLASS parameters (``class_parameters``).

    Returns dict(k [Mpc^-1], P [Mpc^3]: CLASS's ``pk_lin`` at every k, unmodified, z, sigma8 (at z = 0, from CLASS),
    params: the CLASS input)."""
    try:
        from classy import Class
    except ImportError as err:  # optional (pyproject.toml: the extra ``class``)
        raise ImportError(
            "linear_power needs CLASS's Python wrapper classy: pip install classy==3.4.3.0 (README, Installation)."
        ) from err
    k = np.geomspace(k_min, k_max, int(n_k)) if k is None else np.asarray(k, dtype=float)
    # P(k) tabulated to K_MAX_SIGMA8 at least: sigma_8 (an input, through A_s) integrates P to k ~ 1 h / Mpc and beyond
    params = class_parameters(cosmology, max(float(z), 0.0) + 0.1, max(1.05 * float(np.max(k)), K_MAX_SIGMA8), extra)
    cl = Class()
    try:
        cl.set(params)
        cl.compute()
        P = np.array([cl.pk_lin(float(ki), float(z)) for ki in k])
        s8 = float(cl.sigma8())
    finally:
        cl.struct_cleanup()
        cl.empty()
    return dict(k=k, P=P, z=float(z), sigma8=s8, params=params)


def linear_power_on_grid(grid, z: float, cosmology: Mapping, *, keys=("P_iso", "P_mu"), n_k: int = 4096, extra=None) -> dict:
    """P_lin(k, z) of ``cosmology`` (``linear_power``) binned exactly like a measurement of ``grid`` (a
    ``GridStatistics3D``): averaged over the modes of every bin with their weights (``grid.theory``), so that it divides
    the measured bins mode by mode alike, e.g. P(k, mu) / P_lin in every wedge (``plot_pk_mu_wedges``,
    ``plot_pk_mu_orders``: ``ratio_to``). P_lin is isotropic, so its wedges differ only through the modes each cell holds.

    CLASS is tabulated at ``n_k`` log-spaced |k| from the smallest to the largest non-zero mode of the grid and
    interpolated in log P against log k at every mode (|k| from ``grid.mode_k()``; the k = 0 mode is not binned).

    keys : the bins of P to return (``GRID_KEYS`` of P: "P_iso", "P_map", "P_mu", "P_kperp0", "P_kpar0").
    Returns dict(the binned P_lin [cMpc^3] of every key (NaN in the empty bins, as the measurement), k, P: the table of
    CLASS, z, sigma8, params)."""
    keys = tuple(keys)
    bad = [k for k in keys if not str(k).startswith("P_")]
    if bad:
        raise ValueError(f"linear_power_on_grid bins P only, got {bad}.")
    km = np.asarray(grid.mode_k(), dtype=float)
    live = km > 0
    lo, hi = float(km[live].min()), float(km.max())
    lin = linear_power(z, cosmology, np.geomspace(lo, hi, int(n_k)), extra=extra)
    if np.any(lin["P"] <= 0):
        raise ValueError("CLASS returned P_lin <= 0 on the grid's range of |k|.")
    lk = np.log(np.where(live, km, lo))
    P = np.where(live, np.exp(np.interp(lk, np.log(lin["k"]), np.log(lin["P"]))), 0.0)
    out = grid.theory(P, keys=keys)
    out.update(lin)
    return out


__all__ = ["class_parameters", "linear_power", "linear_power_on_grid"]
