# Changelog

## Unreleased

- **Pairs of lines at their true separation in a periodic box**, opt-in (`line_lags`; `docs/line_lags.md`; notebook 05): xi1D
  (`line_xi1d`) and xi in 3D, map, |r| and wedges of mu (`line_xi3d`), each pair on the period of signed lags centred on the
  separation D of its lines, in place of the folded |D - V round(D / V)|, also for D beyond the period V; `true_lags`, `folded_lags`
  for any signed cross. `check_line_separations` lists where the box puts each pair and warns (`LineSeparationWarning`) of
  pairs folded, on both sides of V / 2, beyond V, or brought together by the folding. Figures: `plot_xi1d_line_lags`,
  `plot_xi_map_line_lags`, `plot_xi_wedges_line_lags`. No existing function, default or number changes; tau, P1D and P3D
  neither. `fold_periodic` now lives in `line_lags` (still importable from `plotting`).
- Notebook 05, `05_line_lags_periodic_box`: the ways of placing the lines (own axes; the reference axis, without and with the wrap)
  and of reading their correlations, compared on one toy box. Notebooks 02 and 04 point to it.
- The notebooks write every figure to `notebooks/figures/<notebook>/<section>_<what it shows>.png` (ignored by git):
  `plotting.figure_saver`, called before each `plt.show()`. The figures of `plot_p1d_terms_reference` are labelled by
  their order (`fig.get_label()`: "order2").
- Notebooks, configuration: 01 one realisation of 512³ cells (`N_REAL = 1`: no error bars, the χ² with the exact
  covariance only); 02 one box of 512³ cells, 64² skewers, Lyα and Si III; 04 TNG50-2, 220² skewers along y; 4 wedges of P
  in 02 and 04 (Δμ = 1/4, those of ForestFlow), 16 in 01 and 03. The prose quotes the outputs of these configurations.
- Notebook 02, fix: the frame of the skewers put z at the last point, y = L, against its text, its pixel scale factors
  (`A_PIX`) and the tests, which have it at y = 0 (`x0=0.0, ICs_defined_at_index=0` now). (aH)_ref, and with it u and
  v_per, were 2.9 % too high. `SPACING_KMS` is described as what it is: the sampling of the density in Part C, since
  τ is summed over the exact crossings of the cells, whatever the points of the path.
- Figures: `plot_pk_mu_orders` and `plot_p1d_orders_reference` take `order2_terms` (the autos and the cross of order 2),
  the first also `show_sum` and `residuals`, the second `y_scale="symlog"`; `plot_overflux_3d` takes `species_legend`,
  `other_legend` and their places. `plot_isotropic_recovery` draws no empty legend. Notebook 04: the y range shared by the
  figures of E2 is positive (E1 has a symmetric-log axis, whose negative limit a log axis cannot take).
- CLASS from PyPI: `classy` in `environment.yml` and in the new extra `class` of `pyproject.toml`, in place of a build
  from `external/class_public`.
- Fix, GPU: the products behind P1D by pair and by order ask for full precision; in float32, recent NVIDIA GPUs (TF32)
  gave them with relative errors of 1e-4, against 2e-7 on the CPU. `test_the_gpu_gives_the_numbers_of_the_cpu` (the one
  `gpu` test) compares the two devices. The markers `slow` and `tng`, which next to no test used, are gone.
- Tests: `test_plotting.py` checks the data the figures draw with 19 tests in place of one per option; a new test keeps
  the notebook names, titles and table of the README in step with `notebooks/`; JAX's caches are cleared after each test
  file (memory). CI clones the public SkewerJAX-core: no secret needed.
- P1D by order and by term in the format of `plot_p1d_reference`: `plot_p1d_orders_reference` (one panel, every order)
  and `plot_p1d_terms_reference` (one figure per order, its largest terms and its total), k P1D / pi against linear k,
  logarithmic y, an optional reference (`reference_data.P1D_DESI_DR1`), the BAO maxima and the pair imprints with
  `show_bao`, `show_imprints`. A negative order or term is drawn as its absolute value, open points (dashed for a
  total). Every figure of the terms has the same size, k range and y range (`ylim`, default one range for all of them);
  `plot_p1d_reference` takes `ylim` too. Notebook 04, E1 and E2 use them (`SHOW_P1D_REFERENCE`, default True; one y
  range, `YLIM_KP1D`, on every figure of E2); the xi1D figures are unchanged.
- The wedges of P have their own |k| bins: `k_mu_edges` of `lattice_grid` and `box_grid` (default None: `k_edges`, as
  before), cut at the full-coverage limit as `k_edges`. `plot_pk_mu_wedges` and `plot_p1d_reference` take `show_bao` and
  `show_imprints` (default True): False leaves out the BAO maxima or the line-pair imprints and their legend entries (the
  key of the pairs below the P1D axis too). `plot_pk_mu_wedges`: with `ratio_reference` on one panel the legend of the
  styles stays inside the panel (two columns), and with one realisation the faint line and its legend entry
  (`each_label`, now also None for no entry) are not drawn. Notebook 04: `MU_EDGES_P_KBINS`, the |k| bins of the wedges
  of P, equal steps of `DLOGK_P_MU` = 0.1225 in log10 k (the spacing of ForestFlow's points), used by D3 and F1;
  `SHOW_BAO_LINES` and `SHOW_PAIR_LINES` (False) drive D4 (P1D) as well, through the new switches.
- A reference for P(k, μ) / P_lin: `reference_data.P3D_PLIN_FORESTFLOW`, the "Simulation" points of Fig. 1 of
  Chaves-Montero et al. (ForestFlow, arXiv:2409.05682; the central simulation at z = 3, four μ wedges), read from the
  vector paths of the figure (NOTICE). `ratio_reference` of `plot_pk_mu_wedges` and `plot_pk_mu_orders` draws it on the
  ratio figures (open diamonds on dotted lines, each reference wedge in the colour of the measured wedge holding its mid
  μ; per panel with `panels=True`); `plot_pk_mu_orders` takes `y_scale` ("symlog", default, or "linear"), and a linear
  ratio axis (both figures) spans the values drawn, the line 1 and its legend entry only when inside. Every point of the
  reference is drawn, also beyond the |k| bins (the x range widens to hold them, shaded or not). `xlim`, `ylim` of both
  figures replace the ranges of the data, e.g. those of the reference's figure (`P3D_PLIN_FORESTFLOW["xlim_figure"]`,
  `["ylim_figure"]`, from its frame). Notebook 04: `RATIO_Y_SCALE` (default "linear"), `SHOW_P3D_REFERENCE` (default
  True) and `P3D_FIGURE_LIMITS` (default False) for the ratio of D3; F1 has the s/km axis on top too.
- An observed mean flux: `reference_data.MEAN_FLUX_DESI_DR1`, the Lyα F̄(z) at z = 2.2–4.2 and the Lyα–Si III
  amplitude f_SiIII at z = 2.2 and 4.2 of the baseline fit to the DESI DR1 P1D (Chaves-Montero et al., arXiv:2601.21432;
  NOTICE), and `mean_flux_desi_dr1(z)`: F̄ linear in z, f_SiIII a power law in 1 + z, and a Si III mean the paper does not
  report, derived as F̄^A with A = f_SiIII / (1 − F̄) (an optically thin Si III, τ_SiIII = A τ_Lyα, in the mean field).
  `rescale_optical_depth` (overflux): every line's τ multiplied by the one factor that brings its mean transmission to a
  target (Newton's method on ln⟨e^{−Aτ}⟩, monotone from A = 0), the usual alternative to an external mean flux.
  Notebook 04: `TARGET_MEAN_FLUX = "DESI DR1"` (default) rescales τ of Lyα and Si III to them at the snapshot's z (Si
  III to the derived mean, 0.980, against 0.998 in TNG50-2), before T and δ (`TAU_SIM` keeps τ as computed);
  `MEAN_FLUX` (None) stays the other route. Part B, B1: one skewer from τ to δ (`plot_toy_skewer` without the gas rows);
  the slice map, the slab of cells and the density along the skewer are gone, with `SPACING_KMS`.
- A secondary axis on a log axis (`velocity_axis`, `comoving_axis`, the top axes of the P figures) has ticks at 1, 2 and
  5 per decade written as plain numbers (0.002, 0.005, 0.01): matplotlib's default labelled only the decades, one or
  none on the short ranges of a converted axis.
- Notebook 04, Part A: the skewers by SkewerJAX-core's streaming route, as the production runs of SkewerJAX-convergence
  (`box_skewers`, `tile_skewers`, one threaded `stream_cells` pass over the snapshot that keeps the cells within reach of
  the skewers, `tiles_optical_depth` over tiles of neighbours with the exact crossings of the cells, in the snapshot
  frame), in place of reading every cell and sampling the paths in batches. `TILE`, `THREADS`, `DEVICES` replace
  `BATCH`; a slab of cells is read only for the slice and the one skewer's density of C1. TNG50-4, 64 x 64 skewers, 517
  pixels: 14 s (the pass 5 s, the tiles 9 s; 32 threads) against 128 s; on 256 skewers the transmission of the two
  routes agrees to 2.4e-5 (Lyα) and 2.5e-4 (Si III: the old route sampled the paths, at 0.25 km/s), the P1D to 1e-4.
- Notebooks renumbered 00–04 and their text made consistent with their code: `00_quickstart_statistics` (rewritten:
  SkewerJAX-core's new quickstart lattice, 16 × 16 TNG50-4 skewers by the stream pipeline, then the overflux, P1D and
  ξ1D with the Si III model, the decomposition by order, and P and ξ on the lattice of skewers with the wedges of μ;
  a synthetic snapshot without the data), `01_field_statistics_toy` (was 08), `02_skewer_statistics_toy` (10),
  `03_field_statistics_tng` (09), `04_skewer_statistics_tng` (11). Titles "NN · Title", parts "Part X · ...", every
  cross-reference and the `dag.STATS_DAG` notebook map (now every ingredient each notebook uses) follow the new numbers; the prose quotes the outputs of the
  default configurations (realisations, lines, wedges) instead of those of earlier ones. 01 computes again the χ² of
  ξ with the exact covariance and the offsets of disjoint subsets (`xi_chi2`, `xi_subset_offsets`) that its text
  describes, and its corner check works for any number of realisations.
- Code: one rfft multiplicity (`fourier.rfft_multiplicity`; `grid3d._rfft_weights` removed), one window
  (`mesh._window`, used by `mas_window` and `aliased_power`), one wavenumber axis per mesh (`mesh_k_axes` calls the
  jit-safe `_mesh_axes`), and `GridStatistics3D._k_axes` shared by the constructor and `mode_k`. Results unchanged.
  The typing of the package follows ruff's `UP` rules (the per-file exemption is gone); the docstrings cite the new
  notebook numbers and test files.
- Tests: the unused helpers `SKEWER_SETS`, `uniform_skewer`, `ramp_pieces` removed; `test_redshift_space_cells` removed
  (it tested SkewerJAX-core's `redshift_space_cells`, which core's `tests/test_simulations.py` covers).
- Repository: CI as in SkewerJAX-core (`ci.yml`: the pre-commit hooks, and `check.py` with the suite in float32
  and float64, next to a clone of SkewerJAX-core;
  `full.yml`: with the TNG data and a GPU, and the notebooks, on demand on a self-hosted runner); pre-commit with
  SkewerJAX-core's file checks and ruff v0.17.3; a fuller `.gitignore`; `NOTICE` (the DESI DR1 P1D, CLASS); the ruff
  exemptions of `pyproject.toml` explained, `external/` excluded from ruff; `LICENSE` not executable and
  `tests/check.py` executable. README rewritten (Quick start, Installation, How to verify, Continuous integration,
  Notebooks, Pipeline, Repository layout).
- The wedges of P in notebooks 01–04 are linear in μ (`MU_EDGES_P = np.linspace(0, 1, n + 1)`; they were evenly spaced in
  the angle to the line of sight). The wedges of ξ are unchanged (`MU_WEDGES`, DESI DR2).
- An external mean flux: `mean_flux` of `mean_transmissions`, `ensemble_mean_transmissions`, `DeltaFieldBuilder`,
  `decompose_1d`, `decompose`, `p1d_from_tau`, and `set_mean_flux` (a number or an array per pixel for the total, and
  the line with one line; or one entry per line and the total). δ = T / F̄ − 1; the decomposition stays exact.
  Notebooks 00, 02, 04: `MEAN_FLUX` (None: measured).
- `skewerjax_stats.linear_theory` (`linear_power`, `class_parameters`): the linear matter P(k, z) of a cosmology from CLASS
  (`classy`, optional). `linear_pk` of `plot_overflux_3d`,
  `plot_pk_mu_wedges`, `plot_pk_mu_orders` draws it as given; notebook 04 draws TNG's in D3 and F1.
- P(k, μ) / P_lin: `linear_power_on_grid` bins P_lin over the modes of every cell of a grid like a measurement
  (`GridStatistics3D.mode_k`, `theory(..., keys=)` without the ξ transform), and `ratio_to` of `plot_pk_mu_wedges`,
  `plot_pk_mu_orders` divides every wedge by it cell by cell (the linear P is the line 1). Notebook 04 draws the ratio
  below the wedges of D3, every wedge on one panel (`panels=False`; new in `plot_pk_mu_orders`: the colour of
  the wedge, a marker per order, one residual panel).

## 0.1.0 — 2026-11-23

First version of SkewerJAX-stats, split from SkewerJAX at commit `92a5196` (2026-11-23), the single repository that held
the core, the summary statistics, the comparison with fake_spectra and the production runs.

**From SkewerJAX:**

- `skewerjax/summary_stats/` (14 modules: binning, contaminants, decomposition, density, field_stats, fourier, grid3d,
  lattice, mesh, orders, overflux, stats_1d, stats_3d, theory) → the package `skewerjax_stats`, unchanged but for the
  import paths; `summary_stats/convergence.py` moved to SkewerJAX-convergence.
- `skewerjax/utils/reference_data.py` → `skewerjax_stats.reference_data` (the DESI DR1 P1D; the ξ wedges, which no figure
  drew, were dropped).
- `skewerjax/utils/plotting.py`: the figures of notebooks 08–11 and of the quickstart's statistics →
  `skewerjax_stats.plotting`, on SkewerJAX-core's style; `plot_dag` draws `dag.STATS_DAG` (SkewerJAX-core's pipeline
  extended with the statistics).
- Notebooks 08, 09, 10, 11 (09's default is TNG50-4: TNG50-2 needs more than the 125 GB of RAM of the reference machine;
  `SIM = "TNG50-2"` is the option), and `00_quickstart_statistics`, new: the statistics step of `00_quickstart` (step 5)
  and of `00_quickstart_step_by_step` (§6–7), with the inputs they need recomputed.
- Tests: the summary-statistics tests, `tests/test_mesh.py`, the statistics cases of the JAX-transformation test, the toy
  boxes along a lattice of skewers and the 3D grid of the lattice, and the figures of these notebooks, merged into five
  modules by topic; `tests/check.py`, the import graph, the README diagram and the notebooks' markdown math. The
  regression references (stored arrays) were not carried over.
- Docs: `docs/decomposition.md`.
