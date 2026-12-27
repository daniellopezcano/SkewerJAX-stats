# SkewerJAX-stats

SkewerJAX-stats measures the summary statistics of absorption spectra along skewers: the transmission of each line
around its mean (the overflux δ = T/T̄ − 1 of every line and of their product), its one-dimensional statistics (P1D and
ξ1D) and, on a lattice of skewers through a periodic box, its three-dimensional ones (P and ξ isotropic, in the plane
(k⊥, k∥) or (r⊥, r∥), in wedges of μ, and in the axis planes the maps leave out). Every statistic of the total is
decomposed exactly into the orders and terms of the subset fields of any number of lines (Lyα, Si III, Si II, …), with
sum rules per bin and per wedge. Where the box is too short to show two lines at their separation, it says so, and
can read each pair at the true one. The same estimators measure the 3D statistics of the density of gas cells (toy fields
and simulation snapshots alike) through a mesh with mass assignment and interlacing, against an exact expectation when
the spectrum is known.

It builds on SkewerJAX-core, which computes τ(v) and F along the skewers from the gas of toy fields
and of hydrodynamical snapshots. This package takes arrays, geometry and `skewerjax.core.Cells` only: it imports
nothing of SkewerJAX-core's gas sources (`tests/test_package.py` checks it). It is written in JAX and NumPy: the
estimators are FFTs and jitted segment sums, float32 by default and float64 on request, on the CPU or a GPU.

## Quick start

After installing (below), run **`notebooks/00_quickstart_statistics.ipynb`** first: the statistics on one page, in
about 17 s on a CPU. It starts where SkewerJAX-core's `00_quickstart` ends, a 16 × 16 lattice of straight skewers
through TNG50-4 at z = 3 with Lyα and Si III 1206 in one call of the stream pipeline, and takes the statistics one step
at a time: the overflux, P1D and ξ1D with the Si III model, the decomposition by order, and P and ξ on the lattice of
skewers with the wedges of μ. It needs snapshot 25 of TNG50-4 in `$SKEWERJAX_DATA/TNG50-4/snapdir_025/` (*Data and
paths*); without it, it says so and runs on a small synthetic snapshot instead. The calls at its heart:

```python
from skewerjax_stats import DeltaFieldBuilder, OverfluxStatistics1D, decompose_1d, lattice_grid, measure_lattice, set_k_edges

ov = DeltaFieldBuilder(tau, labels=["Lya", "SiIII"], mean="global").build()  # tau (lines, skewers, pixels) -> delta
st = OverfluxStatistics1D(ov, dv).compute_p1d().compute_xi1d()  # P1D, xi1D of every pair of terms
orders = decompose_1d(tau, dv, mean="global")  # the same split by order |A| + |B|
grid = lattice_grid(16, 16, n_pix, L, L / 16, k_edges=set_k_edges(...))  # the bins on the lattice of skewers
p3d = measure_lattice(ov.total, grid)  # P and xi: |k|, maps, wedges of mu
```

## Installation

Linux, Python 3.11, conda, and a C compiler with make (`gcc`, `make`; for CLASS, below). SkewerJAX-core is cloned next
to this repository, and the environment installs both, editable:

```bash
git clone https://github.com/daniellopezcano/SkewerJAX-core.git
git clone https://github.com/daniellopezcano/SkewerJAX-stats.git
cd SkewerJAX-stats
conda env create -f environment.yml        # the environment sjx-stats, with SkewerJAX-core, this repository and CLASS
conda activate sjx-stats
python -m ipykernel install --user --name sjx-stats --display-name sjx-stats  # the notebooks' kernel
python tests/check.py                      # the installation works: the last line is "check: PASS"
jupyter lab notebooks/00_quickstart_statistics.ipynb
```

`environment.yml` pins the validated versions (JAX 0.6.2 with the CUDA 12 plugin, NumPy 1.26; about 7 GB on disk). A
GPU is optional: the notebooks, the tests and `check.py` run JAX on the CPU unless `JAX_PLATFORMS=cuda,cpu` is set. The
simulation snapshots are optional too: set `SKEWERJAX_DATA` to their folder (*Data and paths*); without them notebooks
00, 01, 02 and 05 run, and `check.py` and the tests skip what needs them. After a `git pull` of either repository nothing
needs reinstalling (editable).

**Without conda**, in a Python 3.11 environment, from this folder:

```bash
pip install -e ../SkewerJAX-core -e ".[dev,notebooks,class]"     # "../SkewerJAX-core[gpu]" for the CUDA 12 build of JAX
```

**CLASS** gives the linear matter power spectrum of the simulation's cosmology in the P figures of notebook 04
(`skewerjax_stats.linear_power`), and nothing else uses it. Its Python wrapper, `classy`, is on PyPI as source code: pip
compiles it in under a minute with `gcc` and `make`. Where that fails, delete its line from `environment.yml` (or leave
out the extra `class`) and everything but notebook 04 works; `pip install classy==3.4.3.0` adds it later.

## How to verify

`tests/check.py`, a smoke test of the install and the whole chain, and the pytest suite (`tests/test_*.py`, 174 tests),
which checks every estimator against exact discrete identities (Parseval, the Wiener–Khinchin pair, the sum rules of
the decomposition), exact Gaussian expectations and covariances, and brute-force references, in float32 and float64.

```bash
python tests/check.py                       # ~20 s: the imports, a toy box through tau to P1D, xi1D and the orders, the P(k) of TNG50-4 cells (skipped without the data)
pytest                                      # ~2 min: every test
SKEWERJAX_PRECISION=float64 pytest          # the same in float64
JAX_PLATFORMS=cuda,cpu pytest -m gpu        # on a GPU: the numbers of the CPU (check.py runs there too); skipped without one
```

No test needs the snapshots, and only the one marked `gpu` needs a GPU. The test files, by topic:

| file | what it checks |
|---|---|
| `tests/check.py` | install, toy chain (τ → overflux → P1D, ξ1D, orders), TNG50-4 cells through the mesh |
| `tests/test_statistics.py` | the overflux and its means, P1D, ξ1D, P3D, the bins, the theory helpers, the toy boxes on a lattice, `jit` and `vmap`, the GPU |
| `tests/test_decomposition.py` | the decomposition by order and term in 1D and 3D, its sum rules, the density on a lattice |
| `tests/test_line_lags.py` | pairs of lines at their true separation: the peaks in 1D and 3D, that only the lags change, every warning |
| `tests/test_fields.py` | the mesh (assignment, interlacing, window, alias sum), the field statistics, the wedges of P, the lattice path |
| `tests/test_plotting.py` | every figure of the notebooks draws the numbers it is given, from small inputs; the folding of the BAO and line-pair scales |
| `tests/test_package.py` | the import graph, the pipeline (`dag.STATS_DAG`) against the code and this README, the notebooks (their names in the documentation, clean, their math) |

**Continuous integration.** On every push and pull request, GitHub Actions (`.github/workflows/ci.yml`) runs, on a
clean runner without data or GPU, two jobs of a few minutes each: the pre-commit hooks on every file; and `check.py` and
the suite in float32 and in float64, with SkewerJAX-core cloned next to this repository, as above. What needs
the TNG snapshots or a GPU (`check.py` with both, the GPU test, optionally every notebook) is in
`.github/workflows/full.yml`, started by hand (Actions > *full checks* > Run workflow) on a self-hosted runner with the
data and a GPU; pull requests never trigger it. The same checks locally:

```bash
pre-commit install                                     # once per clone: the hooks then run on every commit
pre-commit run --all-files                             # the lint job
python tests/check.py && pytest                        # the tests job (and again with SKEWERJAX_PRECISION=float64)
```

## Documentation

| document | what it holds |
|---|---|
| `docs/decomposition.md` | the exact decomposition of the total overflux and of its two-point statistics into orders and terms, the mean modes, the sum rules |
| `docs/line_lags.md` | pairs of lines in a periodic box: the folded separations and their warnings, ξ at the true ones, what the box cannot give |
| `CHANGELOG.md` | the changes; `NOTICE`: the third-party data (the DESI DR1 P1D and mean flux, ForestFlow's P_3D / P_lin) and the optional CLASS; `LICENSE`: MIT |

## Notebooks

Run from `notebooks/` with the kernel `sjx-stats`, starting with `00_quickstart_statistics`. Each opens with what it
shows and its parts, keeps its configuration in one or two cells near the top (the names are shared: `LINE_IDS`, `N_SK`,
`N_PIX`, `MEAN`, `MEAN_FLUX`, `MU_EDGES_P`, …), and explains its main figures in a **Reading**. Runtimes and peak memory
measured headless on an i9-13900KF (32 threads, 125 GB), CPU, with the configurations as committed.

Every figure is also written to `notebooks/figures/<notebook>/` (not in git), as `<section>_<what it shows>.png`: e.g.
`02_skewer_statistics_toy/D3_overflux_pk_mu_wedges.png`, the wedges of μ of P(k) of the overflux, section D3 of notebook
02 (`pk`, `xi`: the 3D P and ξ; `p1d`, `xi1d`: those along the skewers). A run replaces the figures of the previous one.
`figure_saver` (`skewerjax_stats.plotting`), in the first cell of each notebook, sets the folder and the format
(`fmt="pdf"`).

| notebook | what it demonstrates | runtime | memory | data | was |
|---|---|---:|---:|---|---|
| `00_quickstart_statistics` | the statistics on one page: 16 × 16 TNG50-4 skewers (stream pipeline), the overflux, P1D, ξ1D and the Si III model, the decomposition by order, P and ξ on the lattice and the wedges of μ | 17 s | 2.5 GB | TNG50-4 (else a synthetic snapshot) | 00 |
| `01_field_statistics_toy` | P and ξ of a Gaussian random field (512³ cells) through the mesh against the exact expectation: the isotropic statistics, the integral constraint, the trusted range of the mesh, the (⊥, ∥) maps, the wedges of ξ and P, the exact χ² | 9 min | 29 GB | — | 08 |
| `02_skewer_statistics_toy` | 64² skewers through a toy box, step by step: τ, the normalisation and the overflux, the density on the skewers against its exact expectation, P1D, ξ1D, P and ξ in 3D, the maps and wedges, DESI DR1, the decomposition by order and term in 1D and in the wedges | 2 min | 26 GB | — | 10 |
| `03_field_statistics_tng` | the statistics of 01 of the gas cells of TNG50-4 (H I, Si III, the gas), real and redshift space, the BAO images of a small box | 2 min | 8 GB | TNG50-4 | 09 |
| `04_skewer_statistics_tng` | the statistics of 02 on 220² skewers through TNG50-2 (one line of sight; τ only, rescaled to the DESI DR1 mean flux; Part C, the density, is 02's only), with the linear P(k) of CLASS, P(k, μ) / P_lin beside ForestFlow's | 3.5 min | 38 GB | TNG50-2 | 11 |
| `05_line_lags_periodic_box` | the shifts of the lines in a periodic box, compared on one toy box: each line on its own axis, on the reference axis without and with the wrap; ξ1D, the map and the wedges on the folded separations and, opt-in, on the true ones, with the warnings; what P1D and P(k, μ) do not notice | 1 min | 5 GB | — | — |

On a smaller machine: `n_cells=256` in 01 and 02 (1 min each, 5 and 7 GB), and `TNG50-4` with a smaller `N_SK` in 04 (their configuration cells).

## Pipeline

The ingredients of SkewerJAX-core (the core and simulations bands) and the statistics of this repository
(`skewerjax_stats`); `skewerjax_stats.plotting.plot_dag` draws the same graph, and `dag.readme_blocks()` writes this
block and the tree below (`tests/test_package.py` checks that they are up to date):

<!-- BEGIN pipeline -->
```mermaid
flowchart LR
    subgraph core_band["core"]
        lines["<b>lines</b><br/>LineBundle<br/><code>skewerjax.core.lines</code>"]
        cosmology["<b>cosmology</b><br/>Cosmology, a(x)<br/><code>skewerjax.core.cosmology</code>"]
        skewers["<b>skewers</b><br/>SkewerBundle; lattice of paths<br/><code>skewerjax.core.skewers</code>"]
        fields["<b>gas cells</b><br/>Cells: n, T, v<br/><code>skewerjax.core.cells</code>"]
        deposition["<b>deposition</b><br/>cells → pieces<br/><code>skewerjax.core.absorbers, skewerjax.core.deposition</code>"]
        profiles["<b>line profiles</b><br/>Voigt φ_j(v) per piece<br/><code>skewerjax.core.line_profiles</code>"]
        tau["<b>optical depth</b><br/>τ(v), T = e^−τ<br/><code>skewerjax.core.optical_depth</code>"]
    end
    subgraph simulations_band["simulations"]
        samplers["<b>toy fields</b><br/>PowerLawGRF → cells<br/><code>skewerjax.simulations.grf, skewerjax.simulations.toy_cells</code>"]
        simulation["<b>simulation outputs</b><br/>TNG snapshot → cells<br/><code>skewerjax.simulations.snapshot_cells</code>"]
    end
    subgraph summary_stats_band["skewerjax_stats"]
        normalisation["<b>mean transmission</b><br/>T̄ = ⟨T⟩ over a set of pixels<br/><code>skewerjax_stats.overflux</code>"]
        overflux["<b>overflux</b><br/>δ = T/T̄ − 1, per line and total<br/><code>skewerjax_stats.overflux</code>"]
        stats_1d["<b>1D statistics</b><br/>P1D, ξ1D (by order and term)<br/><code>skewerjax_stats.lattice, skewerjax_stats.stats_1d</code>"]
        stats_3d["<b>3D statistics</b><br/>P3D, ξ3D on the lattice of skewers<br/><code>skewerjax_stats.lattice, skewerjax_stats.grid3d</code>"]
        field_stats["<b>field statistics</b><br/>P, ξ of the cells' density: mesh (MAS + interlacing)<br/><code>skewerjax_stats.field_stats, skewerjax_stats.mesh</code>"]
    end
    cosmology -.->|"SkewerBundle<br/>a(x)"| skewers
    lines -.->|"Ion, get_mass_amu"| simulation
    samplers -->|"grf_cells<br/>Cells (N³)"| fields
    simulation -->|"snapshot_cells<br/>Cells (N_cells)"| fields
    fields -->|"cell_pieces, voronoi_segments"| deposition
    skewers -->|"bundle_frame, lattice_points<br/>points (N_sk, N_pt, 3)"| deposition
    deposition -->|"optical_depth_kernel"| profiles
    deposition -->|"compute_optical_depth<br/>Pieces (N_lines, N_sk, N_p)"| tau
    lines -->|"voigt_widths_GHz"| profiles
    lines -->|"frequency_offset_GHz, wrap_to_ref_line"| tau
    profiles -->|"line_profiles"| tau
    tau -->|"ensemble_mean_transmissions<br/>τ (N_lines, N_sk, N_v)"| normalisation
    normalisation -->|"DeltaFieldBuilder<br/>T̄ (N_lines + 1, N_sk, N_v)"| overflux
    overflux -->|"skewer_p1d, skewer_xi1d, decompose_1d<br/>δ (N_lines + 1, N_sk, N_v)"| stats_1d
    overflux -->|"measure_lattice<br/>δ on (n_x, N_v, n_z)"| stats_3d
    fields -->|"cell_weights, fourier_mesh<br/>n_X V (N_cells) → mesh (N_mesh³)"| field_stats
```
<!-- END pipeline -->

## Repository layout

```
SkewerJAX-stats/
  skewerjax_stats/    the package (below)
  notebooks/          the notebooks 00-05 (outputs cleared; the table above); figures/: the figures they write (not in git)
  tests/              check.py, the pytest suite and its helpers (helpers.py, markdown_math.py)
  docs/               decomposition.md, line_lags.md
  .github/workflows/  ci.yml: the hooks, check.py and the tests (float32, float64) on every push; full.yml: with the
                      data and a GPU, and the notebooks, on demand on a self-hosted runner
  environment.yml     the conda environment sjx-stats;  pyproject.toml: the package, its extras, ruff and pytest
  .pre-commit-config.yaml   ruff, nbstripout and file checks before every commit (pre-commit install)
```

<!-- BEGIN tree -->
```
skewerjax_stats/              # SkewerJAX-stats: the summary statistics of the flux: the overflux of each line and …
├── binning.py                # Binning of the two-point statistics: bin indices, jitted weighted bin means, bin …
├── contaminants.py           # P1D metal-contamination models (McDonald et al. 2006; Ma et al.) and their fits to …
├── dag.py                    # The pipeline of SkewerJAX-stats as data: SkewerJAX-core's specification …
├── decomposition.py          # The order-by-order decomposition of the two-point statistics of the total …
├── density.py                # The density sampled along a lattice of periodic skewers (notebook 02, Part C) …
├── field_stats.py            # P and xi of the density of gas cells in a periodic box, over an ensemble of …
├── fourier.py                # The Fourier conventions of the two-point statistics: lag and mode axes, and the …
├── grid3d.py                 # Two-point statistics of a periodic 3D field on a grid, and their exact …
├── lattice.py                # Two-point statistics of an ensemble of periodic skewers, from arrays and geometry …
├── line_lags.py              # The correlation functions of pairs of lines at their true separation in a periodic …
├── linear_theory.py          # The linear matter power spectrum of a cosmology from the Boltzmann solver CLASS …
├── mesh.py                   # Points on a periodic mesh: mass assignment, interlacing and the window correction …
├── orders.py                 # The order-by-order decomposition of the total overflux into its subset terms
├── overflux.py               # The transmission T = exp(-tau) and the overflux (flux-contrast) fields delta of …
├── plotting.py               # The figures of the statistics notebooks (00 to 05), in the style of SkewerJAX-core
├── reference_data.py         # Reference measurements for visual comparisons in the notebooks, and an observed …
├── stats_1d.py               # P1D and xi1D of overflux fields: total, per line pair and per order …
├── stats_3d.py               # P3D and xi3D of overflux fields on a regular grid of skewers …
└── theory.py                 # Theory helpers of the statistics of a periodic box: what an isotropic xi(r) or …
```
<!-- END tree -->

## Sibling repositories

| repository | package | content | depends on |
|---|---|---|---|
| SkewerJAX-core | `skewerjax` | τ and F from fields: lines, cosmology, skewers, cells, deposition, profiles, the engine, the streaming route; the figure style | — |
| **SkewerJAX-stats** (this one) | `skewerjax_stats` | the summary statistics | core |
| SkewerJAX-fake_spectra | `skewerjax_fs` | the comparison with fake_spectra | core + fake_spectra |
| SkewerJAX-convergence | `skewerjax_convergence` | production runs and the convergence studies (uses these statistics) | core + stats |

The figure style is SkewerJAX-core's (`skewerjax.utils.plotting`: `use_style`, the palette, the colour maps, the
labels), and so is the architecture specification that `dag.STATS_DAG` extends (`skewerjax.utils.dag`);
`skewerjax_stats.plotting` holds the figures of these notebooks.

## Data and paths

| variable | default | what |
|---|---|---|
| `SKEWERJAX_DATA` | `/home/STORAGE` | the simulation snapshots, read only: `TNG50-4/snapdir_025/` (notebooks 00, 03; `check.py`), `TNG50-2/snapdir_025/` (notebook 04; `TNG50-4` the small alternative) |
| `SKEWERJAX_PRECISION` | `float32` | the precision policy of SkewerJAX-core |
| `JAX_PLATFORMS` | `cpu` in the notebooks and tests | `cuda,cpu` to use a GPU |

The TNG snapshots come from the IllustrisTNG public data release (https://www.tng-project.org/data/).

## References

The notation, conventions and equations follow the author's review notes (*SkewerJAX: review and equations*, a separate
document; the docstrings cite their equation labels, e.g. `xi1D_ensemble_L2_decomposition`). The P1D of DESI DR1
(`reference_data.P1D_DESI_DR1`) is that of Chaves-Montero et al., "Cosmological analysis of the DESI DR1 Lyman-α 1D
power spectrum", Fig. 1 (NOTICE); the reference P_3D(k, μ) / P_lin(k) (`reference_data.P3D_PLIN_FORESTFLOW`) that of
Chaves-Montero et al., "ForestFlow: predicting the Lyman-α forest clustering from linear to nonlinear scales"
(arXiv:2409.05682), Fig. 1 (NOTICE); the mean flux of notebook 04 (`reference_data.mean_flux_desi_dr1`) the fit of
Chaves-Montero et al. to the DESI DR1 P1D (arXiv:2601.21432; NOTICE); the mesh follows Sefusatti et al. 2016; the metal models McDonald et al. 2006 and Ma
et al.; the BAO scale the fit of Aubourg et al. 2015.

## Provenance

Version 0.1.0 starts this repository from SkewerJAX at commit `92a5196` (2026-11-23): its `summary_stats`
subpackage (except the convergence statistics), `utils/reference_data.py`, the figures of its notebooks 08–11, those
notebooks (here 01–04) and the statistics steps of its two quickstarts (CHANGELOG.md).

## License

MIT (LICENSE); the DESI DR1 P1D and mean flux and the ForestFlow P_3D / P_lin values are third-party data (NOTICE).
