# Pairs of lines at their true separation in a periodic box

`skewerjax_stats.line_lags`; the example is notebook `05_line_lags_periodic_box`. Opt-in: no existing function, default
or number changes.

## 1. The problem

On the axis of the reference line, line j is evaluated at v + Δ_j (SkewerJAX-core: `line_frame="reference"`,
`velocity_period=V`), so two lines of the same gas are D = Δ_j − Δ_i apart. A periodic skewer is a circle of length V, on
which a separation is defined modulo V only, and the correlation function of one field obeys ξ(r) = ξ(−r) = ξ(V − r). The
pair therefore gives **two** peaks in ξ of the total, at D mod V and at its mirror, and on lags up to V / 2 the only one is

    r_folded = |D − V round(D / V)|          (fold_periodic)

which is not the separation of the lines when D > V / 2. No other shift of τ avoids it: two points of a circle are never more
than V / 2 apart, and a shift s gives peaks at s and V − s.

## 2. The solution

The cross-correlation of two lines with **signed** lags, ξ_ji(r) = ⟨δ_j(v) δ_i(v + r)⟩, has one peak per period, at D mod V. Each
pair is read on its own period of lags, centred on its true separation:

    r ∈ [D − V / 2, D + V / 2),     ξ_true(r) = ξ(r mod V)

τ, the offsets of the lines and the FFTs are the same; only the periodic image of each native lag is chosen, without
interpolation (`true_lags`; `folded_lags` is its exact inverse). D may exceed V.

In 3D (`line_xi3d`) the same holds for r∥, with r = (r⊥² + r∥²)^½ and μ = |r∥| / r of the true r∥, and the transverse
separations of the nearest image.

**The sign.** ξ_AB(r) = ⟨A(x) B(x + r)⟩ (`fourier`) peaks at Δ_A − Δ_B: the convention of the ordered pairs of `decompose_1d` and of
`OverfluxStatistics3D.xi3d_pair`.

## 3. The functions

| function | what it gives |
|---|---|
| `check_line_separations(line_ids, delta_v, period)` | the true and the folded separation of every pair, and the warnings of section 4 |
| `line_xi1d(decompose_1d(...), delta_v)` | ξ1D of every line and pair on its own lags, their sum (the order 2) and the rest of the total |
| `line_xi3d(delta_lines, C, grid, dv, delta_v, total=)` | the same in 3D: the (r∥, r⊥) map, ξ(r) and the wedges of μ |
| `true_lags(xi, separation, dv)` | any signed periodic cross (last axis: the centred lags) on its true lags |
| `plotting.plot_xi1d_line_lags`, `plot_xi_map_line_lags`, `plot_xi_wedges_line_lags` | the figures, with the warnings written on them |

## 4. The warnings

`LineSeparationWarning`, one per kind, naming the pairs. The new functions give them (`warn=False` silences them; they stay in
the result, under `check`); the existing ones do not.

| kind | when | what it means |
|---|---|---|
| `folded` | D > V / 2 | ξ of the total up to V / 2 shows the pair at the folded separation |
| `mixed` | some D > V / 2, others below | no single range of lags of the total is right for every pair |
| `beyond` | D > V | the total has no peak at D even on lags up to V |
| `overlap` | because of the folding, two peaks, or one and r = 0, are closer than `min_gap` (300 km/s) | the peaks overlap in the total, and lines that are far apart absorb in the same pixels, which also enters the orders above 2 of P1D and P3D |

For example, in TNG50 at z = 3 (V = 3961.5 km/s) Si III 1206 and Si II 1190, 4023.5 km/s apart, fold to 62 km/s: the four
warnings apply. In TNG100 (V = 8489 km/s) Lyα and Si III, 2270 km/s apart, give none.

## 5. What the box cannot give

- **Beyond V / 2 from its peak** the correlation of a pair is not measurable: the lags of each pair end there. In a sum of pairs what
  lies outside the lags of a pair counts as 0, which leaves faint steps.
- **The sum of the autos and the crosses is the order 2, not the total.** The terms of three or more overfluxes
  (`docs/decomposition.md`) involve several separations at once and have no lags of their own. They are returned as `rest`, on the
  periodic lags. In weak absorption they are negligible; in TNG50-2 with Lyα, Si III and the Si II doublet their rms at lags of 300 km/s to V / 2
  is 14 % of that of the total with every line at its DESI DR1 mean flux, 3 % with metals as strong as the DR1 crosses (3 × 1024²
  skewers; with few skewers a handful of strong absorbers makes it much larger). The sum is labelled "order 2" everywhere, never "total".
- **In 3D the bins are whole or empty.** A pair has no value (NaN) in a bin that its lags do not cover completely, and no term has one
  where the box does not cover it across the line of sight, r (1 − μ_min²)^½ > L⊥ / 2: the wedges far from the line of sight
  end soon, and ξ(r) at L⊥ / 2, as in the ordinary statistics.
- The absorption itself stays folded: where two lines overlap in τ, no choice of lags separates them. A box with V > 2 D does.

## 6. The power spectra

P1D and P3D do not change. At the modes of the box, k = 2π m / V, exp(i k D) = exp(i k (D mod V)): the separation and its images are
one phase, so the oscillation of a pair in the power is that of its true separation, sampled at those modes.
