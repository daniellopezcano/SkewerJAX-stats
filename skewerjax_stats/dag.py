"""The pipeline of SkewerJAX-stats as data: SkewerJAX-core's specification (``skewerjax.utils.dag.CORE_DAG``: the gas,
the skewers, the deposition and tau) extended with the statistics: the mean transmission, the overflux, the 1D and 3D
statistics on the lattice of skewers, and the statistics of the cells' density through a mesh. ``plotting.plot_dag``
draws it; the README's diagram is ``readme_blocks()`` (``tests/test_package.py`` checks both)."""

from __future__ import annotations

from pathlib import Path

from skewerjax.utils.dag import CORE_DAG, DagEdge, DagNode
from skewerjax.utils.dag import readme_blocks as _readme_blocks

PACKAGE = Path(__file__).resolve().parent  # skewerjax_stats/

N, E = DagNode, DagEdge
STATS_NODES = {
    "normalisation": N(
        "mean transmission",
        r"$\bar T = \langle T\rangle$",
        "T̄ = ⟨T⟩ over a set of pixels",
        "skewerjax_stats.overflux",
        "summary_stats",
        "ensemble_mean_transmissions, mean_transmissions, rescale_optical_depth",
    ),
    "overflux": N(
        "overflux",
        r"$\delta = T/\bar T - 1$",
        "δ = T/T̄ − 1, per line and total",
        "skewerjax_stats.overflux",
        "summary_stats",
        "DeltaFieldBuilder, overflux_check",
    ),
    "stats_1d": N(
        "1D statistics",
        "P1D, ξ1D, by order",
        "P1D, ξ1D (by order and term)",
        "skewerjax_stats.lattice, skewerjax_stats.stats_1d",
        "summary_stats",
        "skewer_p1d, skewer_xi1d, decompose_1d",
    ),
    "stats_3d": N(
        "3D statistics",
        "P3D, ξ3D on the lattice",
        "P3D, ξ3D on the lattice of skewers",
        "skewerjax_stats.lattice, skewerjax_stats.grid3d",
        "summary_stats",
        "lattice_grid, measure_lattice, GridStatistics3D",
    ),
    "field_stats": N(
        "field statistics",
        "P, ξ of the cells (mesh)",
        "P, ξ of the cells' density: mesh (MAS + interlacing)",
        "skewerjax_stats.field_stats, skewerjax_stats.mesh",
        "summary_stats",
        "field_statistics, cell_weights, fourier_mesh",
    ),
}
STATS_EDGES = (
    E("tau", "normalisation", "solid", None, ("skewerjax_stats.overflux:ensemble_mean_transmissions",), "τ (N_lines, N_sk, N_v)"),
    E("normalisation", "overflux", "solid", None, ("skewerjax_stats.overflux:DeltaFieldBuilder",), "T̄ (N_lines + 1, N_sk, N_v)"),
    E(
        "overflux",
        "stats_1d",
        "solid",
        None,
        ("skewerjax_stats.lattice:skewer_p1d", "skewerjax_stats.lattice:skewer_xi1d", "skewerjax_stats.stats_1d:decompose_1d"),
        "δ (N_lines + 1, N_sk, N_v)",
    ),
    E("overflux", "stats_3d", "solid", None, ("skewerjax_stats.lattice:measure_lattice",), "δ on (n_x, N_v, n_z)"),
    E(
        "fields",
        "field_stats",
        "solid",
        r"$n_X V$ at the generators",
        ("skewerjax_stats.field_stats:cell_weights", "skewerjax_stats.mesh:fourier_mesh"),
        "n_X V (N_cells) → mesh (N_mesh³)",
    ),
)
STATS_DAG = CORE_DAG.extend(
    nodes=STATS_NODES,
    edges=STATS_EDGES,
    notebooks={  # the notebooks of this repository that use each ingredient (replaces SkewerJAX-core's)
        "lines": "00, 01, 02, 03, 04, 05",
        "cosmology": "00, 05",
        "skewers": "00, 02, 04, 05",
        "samplers": "01, 02, 05",
        "simulation": "00, 03, 04",
        "fields": "01, 02, 03, 04, 05",
        "deposition": "00, 02, 04, 05",
        "profiles": "00, 02, 04, 05",
        "tau": "00, 02, 04, 05",
        "normalisation": "00, 02, 04",
        "overflux": "00, 02, 04, 05",
        "stats_1d": "00, 02, 04, 05",
        "stats_3d": "00, 02, 04, 05",
        "field_stats": "01, 03",
    },
    realms={"summary_stats": ("skewerjax_stats", "blue")},
    grid={"normalisation": (5, 0), "overflux": (6, 0), "stats_1d": (7, 1), "stats_3d": (7, -1), "field_stats": (7, -3)},
    routes={("fields", "field_stats"): "drop"},
    ports={("fields", "field_stats"): (1, 0)},
    legend=((5, 6), -2),
)


def readme_blocks() -> dict:
    """The generated blocks of this README: the pipeline (Mermaid) and the module tree."""
    return _readme_blocks(STATS_DAG, PACKAGE)
