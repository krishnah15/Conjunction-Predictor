# Algorithm

How the screening works, why it cannot miss a conjunction, and why each constant is safe. Code references are to `src/conjunction/`. Every number here is derived or was measured, and the measurements are in `docs/VALIDATION.md` and `docs/BENCHMARKS.md`.

## 1. Pipeline

```
CelesTrak GP CSV ──► catalog.py: dedupe by NORAD ID (newest epoch), Satrec per object
                         │
                         ▼
time grid t_k = t0 + k·step ──► propagate.py: SatrecArray, blocks of steps (+1 halo step per side)
                         │        invalid states (error code ≠ 0, non-finite) masked out
                         ▼
screening.py, per step: cKDTree over valid positions, query_pairs(R)
                         │   → apogee/perigee filter → pair-specific bound → co-orbit filter
                         ▼
screening.py, per pair: sampled local minima of distance (absent neighbour = +inf)
                         │
                         ▼
pipeline.py: linear-motion pre-check → refine.py: bounded minimization over ±1 step
                         │   keep miss ≤ d and |v_rel| ≥ min speed; TCA inside the horizon
                         ▼
filters.py: dedupe per pair → Encounter (RTN, altitudes, epoch ages, optional Pc) → CSV
```

Blocks are independent, so they can run in worker processes (`--workers`). The event set does not depend on the block size or the worker count (`tests/test_performance_regression.py`).

## 2. Units, time and frames

- **Units:** km, km/s and seconds throughout, with unit suffixes in names. Positions are `float64`.
- **Time:** every SGP4 call takes a Julian date as a `(jd, fr)` pair (`timegrid.TimeGrid`). A single float JD has only about 40 µs resolution near 2.46 million days. All datetimes are timezone-aware UTC, and outputs end in `Z`.
- **Frame:** SGP4's TEME frame. Distances and relative speeds are frame-independent. Only the RTN components (Section 7) depend on the primary's state.

## 3. Why sampling cannot miss an event

Let `rho(t)` be the relative position of a pair, and `t_ca` a true closest approach with `|rho(t_ca)| <= d`. Let `t_s` be the grid sample nearest to `t_ca`, so `|t_s - t_ca| <= h = step/2`.

The relative velocity changes by at most `A_REL_MAX * |u - t_s|` between `t_s` and any time `u`. So `|rho'(u)| <= |v_s| + A_REL_MAX * |u - t_s|`, where `v_s = rho'(t_s)`. Integrating from `t_ca` to `t_s`:

```
|rho(t_s)| <= |rho(t_ca)| + |v_s| * h + 0.5 * A_REL_MAX * h^2
           <= d + |v_s| * h + 0.5 * A_REL_MAX * h^2
```

This gives two tests:

- **Global KD-tree radius:** `R = d + V_MAX*h + 0.5*A_REL_MAX*h^2 + PAD`. Any pair that can have an event within `h` of a sample is within `R` at that sample, provided `|v_s| <= V_MAX` (see Section 4). With the defaults `d = 5`, `V_MAX = 20`, `A = 0.02` and `PAD = 2`, `R` is 107.25 km at a 10 s step and 208.0 km at 20 s (`ScreenParams.screening_radius_km`).
- **Pair-specific bound:** the same inequality with the pair's own sampled `|v_s|`, `dist_k <= d + |v_s|*h + 0.5*A*h^2 + PAD`. It is applied after the KD-tree query. Slow pairs get a much smaller bound, which removes most KD-tree pairs.

Both are necessary conditions for an event near the sample, so discarding pairs that fail them cannot lose an event.

**Locating the event.** A pair that passes at the sample nearest `t_ca` has a run of consecutive candidate steps around `t_ca`. Its sampled distance has a local minimum in that run (a missing neighbour counts as `+inf`, spec 5.4). Over a few steps, relative motion is almost linear: the deviation from a straight line is at most `0.5*A*step^2` (1 km at 10 s, 4 km at 20 s). `|rho0 + v*t|` is convex, so the smallest sample lies within one step of the true minimum, and the refinement window `[t_k - step, t_k + step]` contains `t_ca`. This is an argument rather than a proof for very slow, curved relative motion. Such pairs are mostly removed by the co-orbit filter, and the brute-force comparison below tests the claim directly.

**Measured** (`docs/VALIDATION.md`):
- Against an exhaustive all-pairs search with 1 s steps, the pipeline found the same 28 events, with 100% recall and 100% precision, at every step from 5 to 30 s.
- A deliberately undersized radius (`V_MAX = 2`, `PAD = 0`) missed 13 of the 28, so the test can fail.
- On the full catalog (19,643 objects), 5, 10, 20 and 30 s steps gave the same 1,702 events over 1 h, and 10, 20 and 30 s gave the same 10,384 over 6 h (`docs/BENCHMARKS.md`).

## 4. Constants, and why each is safe

| Constant | Default | Why |
|---|---|---|
| `d` | 5 km | The screening threshold (`--threshold`). |
| `V_MAX` | 20 km/s | **Upper bound on relative speed.** A circular LEO orbit is about 7.8 km/s, and a bound object cannot reach escape speed (11.1 km/s at 100 km altitude). A prograde, highly eccentric object at perigee (10 to 11 km/s) meeting a retrograde LEO object head-on reaches at most about 19 km/s. The strict worst case, two near-escape objects head-on at perigee, would be about 22 km/s, so 20 km/s is a realistic bound, not a strict one. In practice the fastest of SOCRATES's 999 fastest conjunctions of the week (2026-12-10 to 12-16) was 16.97 km/s. It is configurable as `ScreenParams.v_max_kms`. |
| `A_REL_MAX` | 0.02 km/s² | **Upper bound on relative acceleration.** Each object's acceleration is at most surface gravity, 0.0098 km/s² (less at altitude; J2 and drag are far smaller). The difference of two is at most 0.0196 km/s². |
| `PAD_KM` | 2 km | **Safety margin** for floating point, for array vs scalar SGP4 evaluation, and for the linear pre-check. It costs about 2 km of radius. |
| `min_rel_speed` | 0.05 km/s | **Co-orbit filter.** Docked or formation-flying objects (the ISS and its visiting vehicles, fresh launch clusters) stay close for hours without a meaningful closest approach. Their pairs are counted (`n_slow_pairs_screened_out`), not silently dropped; on the 40-object fixture this is 6 ISS-stack pairs. `--min-rel-speed 0` disables the filter. |
| `AP_PAD_KM` | 30 km | Margin of the apogee/perigee filter (Section 9), widened per block to measured radii. |
| step | 20 s (CLI) | Events do not depend on it (Section 3). 20 s was the fastest after optimization (`docs/BENCHMARKS.md`). |

## 5. Local minima over time, and block boundaries

For each pair, the candidate steps are sorted by `(key = i*N + j, k)`. A step `k` is a minimum if `d[k] < d[k-1]` and `d[k] <= d[k+1]`, where a neighbour that is not a candidate (out of bounds, or an object invalid) counts as `+inf` (`screening.screen_block`).

The test at `k` needs only `k-1`, `k` and `k+1`. Each block is therefore computed with one halo step on each side and reports minima only for the steps it owns. Every owned step sees both its neighbours, and nothing is reported twice. At the global start and end, the missing neighbour is `+inf`. Removing the halo, tried as a manual mutation in Phase 4, makes the block-invariance test in `tests/test_screening.py` fail.

## 6. Refinement and output filters

- **Refinement** (`refine.refine_pair`): `minimize_scalar(method="bounded", xatol=1e-3 s)` on the squared distance over `[t_k - step, t_k + step]`, clipped to `[0, horizon]`, with scalar `Satrec.sgp4` calls. The candidate is aborted if either object returns an error. On real orbits, at steps of 5 to 30 s, the TCA agrees with a 1 s brute-force oracle to within 2e-4 s, and the miss distance to within 5e-7 km (`docs/VALIDATION.md`).
- **Horizon edge:** a minimum found at a clipped window edge may belong to a closest approach outside the window. If the refined TCA is within 10 ms of 0 or of the horizon and the linear estimate `t* = tca - (rho . v)/|v|^2` lies beyond that edge, the candidate is discarded (`n_refine_discarded`).
- **Kept** if `miss <= d` and `|v_rel| >= min_rel_speed`.
- **Dedupe** (`filters.dedupe_events`): adjacent sampled minima of one pair can refine to the same closest approach. Same-pair events with TCAs less than one step apart are merged, keeping the smaller miss.
- **Epoch age:** GP elements lose accuracy away from their epoch. Each event reports both objects' epoch ages, and `--max-epoch-age-days` (default 30) drops stale objects before screening.

## 7. RTN frame

With the primary A (the smaller NORAD ID) at state `(r, v)`: `R = r/|r|`, `N = (r x v)/|r x v|`, `T = N x R`. The components of `r_B - r_A` along `R`, `T` and `N` are the radial, in-track and cross-track distances (`refine.rtn_components`).

## 8. Refinement pre-check: linear-motion window bound (Phase 9)

**What it does.** Refinement (spec 5.5) minimizes the distance over the window `[t_k - step, t_k + step]`, clipped to the horizon. It keeps the result only if `miss <= d`. The pre-check skips candidates for which that outcome is impossible.

**Bound.** Let `rho` and `v` be the sampled relative position and velocity at `t_k`, and let `tau` be any offset in the window. By Taylor expansion, with the spec's relative-acceleration bound `A_REL_MAX`:

```
|rho(t_k + tau)| >= |rho + v*tau| - 0.5 * A_REL_MAX * tau^2
                 >= min_window |rho + v*tau| - 0.5 * A_REL_MAX * tau_max^2
```

- `|rho + v*tau|^2` is a convex quadratic in `tau`, so its minimum over the window is at the linear closest-approach time `-(rho . v) / |v|^2`, clipped to the window.
- If the right-hand side is greater than `d + PAD_KM`, then no instant of the window is within `d`. The bounded minimizer can only return a point of the window, so it would return `miss > d` and the candidate would be rejected anyway. The pre-check therefore cannot change the event set; it only avoids the work.

**Code and tests**
- Implemented in `screening.linear_prefilter_mask` and used in `pipeline._process_block`. It can be turned off with `run_screening(..., linear_prefilter=False)`.
- `tests/test_performance_regression.py` checks the bound on 5,000 random accelerated relative motions: it never rejects one whose true window minimum is `<= d`.
- The same file also checks that the events are identical with the pre-check on and off on real debris.

**Effect.** On the full catalog it removes about 96% of the candidates before refinement. See `docs/BENCHMARKS.md`.

This is an addition to spec Section 5.5, made because the Phase 9 profile showed refinement taking 89% of the run time. It relies only on the spec's own `A_REL_MAX` bound.

## 9. Apogee/perigee pair filter (Phase 9)

**Spec rule.** From the OMM mean motion `n` (converted to rad/s) and eccentricity `e`:

- `a = (mu / n^2)^(1/3)` with `mu = 398600.4418 km^3/s^2`;
- `perigee = a(1 - e)` and `apogee = a(1 + e)`.

A KD-tree pair is rejected if `perigee_j - apogee_i > d + AP_PAD_KM` or `perigee_i - apogee_j > d + AP_PAD_KM`, with `AP_PAD_KM = 30` (`filters.ap_compatible`, vectorized over the candidate pairs). Because a pair is rejected at every step or at none, removing it cannot create or move a local minimum of another pair.

**Measured problem.** Mean elements do not bound the propagated radius for every object. Over 24 h of SGP4 (`bench.py apcheck`), 32 of 19,643 objects left their mean band by more than 30 km:
- **Fast decay:** low objects (mean perigee altitude 174 to 369 km) decaying under drag went up to 274 km below their mean perigee.
- **Negative BSTAR:** objects climbed up to 36 km above their mean apogee.
- **High eccentricity:** objects deviated by up to 119 km.

With the spec's rule alone, conjunctions involving those objects could be filtered out.

**Fix.** In every time block, each object's band is widened to the radii it was actually sampled at: `perigee_eff = min(perigee, min sampled r)` and `apogee_eff = max(apogee, max sampled r)` (`filters.widen_with_sampled_radii`).
- Within a step, the true radius extreme is at a point where `dr/dt = 0`, and the nearest sample is at most `h` away. So the sampled extreme misses it by at most `0.5 * |r''|_max * h^2`. With `|r''| <= |accel| + v^2/r <= about 0.03 km/s^2`, that is about 0.4 km at a 10 s step and 3.4 km at 30 s, well inside the 30 km pad.
- Every candidate's closest approach lies within one step of a sample of the same block, so each pair is checked against bands that contain both objects' radii at that time.

**Tests.** `tests/test_ap_filter.py` covers the formulas and the widening. `tests/test_performance_regression.py` checks that events are identical with the filter on and off.

## 10. Illustrative probability of collision (Pc)

> **ILLUSTRATIVE ONLY.** Public GP data has no covariance, so the uncertainty used here is an assumed number, not a measured one. Do not use this Pc for operational decisions.

**Model** (`src/conjunction/probability.py`, spec Section 5.7)

- At TCA the relative position is perpendicular to the relative velocity. So the miss vector lies in the *encounter plane*, and the problem becomes two-dimensional.
- The combined position uncertainty of both objects in that plane is an **isotropic** Gaussian with standard deviation `sigma_km`. The default is 1 km (`--sigma-km`).
- Both bodies together are a sphere of combined **hard-body radius** `hbr_km`. The default is 10 m (`--hbr-m 10`).
- Pc is the Gaussian's probability mass inside the hard-body disk.

**Formula.** Put the Gaussian's centre at the miss vector (length `d`) and the disk at the origin. For a 2D Gaussian with mean offset `d` and variance `sigma^2` per axis, `|X|^2 / sigma^2` is non-central chi-square with 2 degrees of freedom and non-centrality `(d / sigma)^2`. Therefore:

```
Pc = P(|X| <= hbr) = ncx2.cdf((hbr / sigma)^2, df=2, nc=(d / sigma)^2)
```

**Checks** (`tests/test_probability.py`, all passing)
- **Special cases:** at `d = 0`, Pc equals `1 - exp(-hbr^2 / (2 sigma^2))` (relative tolerance 1e-12). For `hbr / sigma <= 0.01`, it matches the small-radius approximation `(hbr^2 / (2 sigma^2)) * exp(-d^2 / (2 sigma^2))` within 1% for `d` up to 10 sigma.
- **Monte Carlo:** 2,000,000 samples with a fixed seed (`sigma = 1`, `hbr = 0.5`, `d = 1`) agree within 3 standard errors.
- **Properties:** Pc stays in [0, 1], decreases strictly with `d`, increases strictly with `hbr`, and is unchanged when `d`, `sigma` and `hbr` are all scaled by the same factor.
- **Mutation check:** replacing `nc` by `d / sigma`, `df` by 3, or the CDF argument by `hbr / sigma` makes 10 to 24 tests fail.

**Numerical floor.** With scipy 1.17.1, `ncx2.cdf` is accurate down to about 1e-47 (at a miss of 14 sigma with `hbr / sigma = 0.01`). It returns exactly 0 from 15 sigma, where the true value is about 7e-54. Values that small do not matter here.

**Pc depends strongly on the assumed sigma.** The closest event of the 300-object debris fixture (24 h from 2026-12-11T06:00Z) has a miss of 1.119 km. With `hbr = 10 m`:

| Assumed sigma (km) | 0.1 | 0.2 | 0.5 | 0.791 | 1.0 | 2.0 | 5.0 |
|---|---|---|---|---|---|---|---|
| Pc | 3.6e-30 | 2.0e-10 | 1.6e-05 | **2.9e-05** | 2.7e-05 | 1.1e-05 | 2.0e-06 |

The same encounter spans 25 orders of magnitude depending on an assumption. For a small radius, Pc peaks at `sigma = d / sqrt(2)`, where `Pc_max ≈ hbr^2 / (e d^2)` (here 2.94e-05, matching the table). This is why an operational Pc needs real covariance.

**What a real Pc would need:**
- per-object covariance, propagated to TCA and anisotropic (RTN-aligned, usually much larger in-track than radially);
- projection of that covariance onto the encounter plane;
- 2D integration over the disk (Foster or Alfano methods).

The last two are implemented in Section 12 (`--sigma-rtn-km`). The first is not: the per-axis sigmas are still assumed, because GP data has no covariance.

**Where the caveat appears**
- the `--pc` CLI help;
- the run output (a printed disclaimer line, and the `PC (illus.)` column header);
- this file.

The events CSV carries no comment line, so it stays a plain CSV for pandas and the plots. Its `pc` column is blank unless `--pc` is given.

## 11. Manoeuvre what-if (Phase 12)

> **ILLUSTRATIVE ONLY.** No covariance, an instantaneous burn and a simplified force model. Do not use it for real collision avoidance.

**Question.** One object of an event fires an impulsive burn `dv`, given in its own RTN frame (Section 7) at the burn time `t_b = TCA - lead`. What is the new closest approach? (`src/conjunction/maneuver.py`, `conjunction whatif`)

**Model.** SGP4 propagates mean elements and cannot take an impulse, so the burn is a correction to the SGP4 trajectory:

```
r_burned(t) = r_sgp4(t) + delta_r(t)
delta_r'' = a(r_ref + delta_r) - a(r_ref),   delta_r(t_b) = 0,   delta_r'(t_b) = dv
```

- `r_ref` is integrated from the SGP4 state at `t_b` with two-body gravity plus J2 (`J2 = 1.08262668e-3`), in the same `solve_ivp` call as the offset (DOP853, `rtol = 1e-10`, offset `atol = 1e-9 km`).
- The offset is integrated directly, not as the difference of two ~7,000 km trajectories, so metre-level offsets keep their precision. A zero burn gives exactly zero offset.
- Errors of the force model in `r_ref` (drag, higher harmonics, the difference from SGP4's theory) act on both the burned and the unburned path, so they largely cancel in `delta_r`.
- **Not modelled:** the burn's own duration, the change in drag it causes, and uncertainty.

**New closest approach.** Separation is sampled every 1 s over nominal TCA ± `--window` (default 600 s), and the smallest sample is refined with the same bounded minimizer as Section 6. If the minimum sits on the window edge, the result is flagged (CLI warning): the real approach lies outside, and the miss shown is an upper bound.

**Checks** (`tests/test_maneuver.py`)
- **Against Clohessy-Wiltshire:** for a circular 7,000 km two-body orbit over 3 orbits, the integrated offset matches the analytic CW solution.

  | Burn | 0.001 m/s | 0.1 m/s | 1 m/s |
  |---|---|---|---|
  | Largest gap / largest offset | ≤ 4.0e-6 | ≤ 3.7e-4 | ≤ 3.7e-3 |

  The gap grows with the square of the burn, which is the second-order effect CW leaves out.
- **Zero burn:** reproduces an independent brute-force SGP4 search (1 µs sampling) of a real event to 3e-7 km.
- **Burn exactly at TCA:** leaves the miss unchanged.
- **Hand recomputation:** applying the offset explicitly to the burning object reproduces the result to 1e-9 km for either burner.
- **Linearity:** doubling a 0.01 m/s burn doubles the offset to within 0.1%.
- **Mutation tests:** removing the gravity-gradient term (6 tests fail), flipping the in-track axis (2 fail), and moving the wrong object (2 fail) are all detected.

**Example** (event 1 of the debris fixture, COSMOS 2251 DEB 34613 × 36453, nominal miss 1.119 km, object 34613 burning 6 h before TCA):

| Burn | +0.1 m/s radial | +0.1 m/s in-track | +0.1 m/s cross-track |
|---|---|---|---|
| New miss (km) | 1.034 | 2.284 | 1.133 |

In-track burns dominate because they change the orbital period. Along-track drift then grows roughly as `3 * dv * t` (CW), about 6.5 km after 6 h for 0.1 m/s. Radial and cross-track burns only cause oscillations with amplitudes of order `dv / n` to `2 dv / n` (0.10 to 0.19 km here: both objects are at 745 km, where `n` is about 1.05e-3 rad/s), and only part of that shows up in the miss distance. For the 0.1 m/s in-track burn, the new miss first exceeds 5 km when the burn is 15 h before TCA (the plot samples lead times hourly).

## 12. Anisotropic RTN Pc, Foster's method (Phase 12)

> **ILLUSTRATIVE ONLY.** The per-axis sigmas are assumptions: GP data has no covariance. This section makes the geometry of a real Pc calculation right; it does not make the inputs real.

**Model** (`pc_rtn` and `pc_2d` in `src/conjunction/probability.py`; `conjunction run --pc --sigma-rtn-km R T N`)
1. Each object's position error is a Gaussian that is diagonal in its **own** RTN frame (Section 7), with 1-sigma `R`, `T`, `N` (km). The CLI applies the same three values to every object.
2. Each covariance is rotated to TEME, `C = M^T diag(R^2, T^2, N^2) M` (rows of `M` are the RTN axes). The two objects are independent, so `C_rel = C_A + C_B`.
3. **Encounter plane:** perpendicular to the relative velocity `v_B - v_A`. Its `x` axis is the part of the relative position perpendicular to the velocity, and `y = v_hat × x`. The 2D covariance is `P C_rel P^T`, and the 2D mean is the projected miss vector.
4. **Foster integral:** the Gaussian's mass inside the hard-body disk at the origin. The 2D Gaussian is rotated to its principal axes (the disk does not change), where it factorises. With `x = hbr sin(theta)`:

   ```
   Pc = ∫ phi(x; m1, s1) · [Phi((hbr cos θ - m2)/s2) - Phi((-hbr cos θ - m2)/s2)] · hbr cos θ dθ
   ```

   This is a smooth 1D integral, evaluated with `scipy.integrate.quad` (`epsrel = 1e-10`, `epsabs = 0`).
5. **Assumptions:** straight-line relative motion near TCA (as in Section 10), and Gaussian errors fixed during the encounter.

**Numerical details**
- **Integration range:** the `theta` range is cut to where both factors exceed `exp(-40^2/2)` of their peak (below the smallest double), and the peak `x = m1` is a `quad` break point. Without this, a disk much larger than the sigmas (radius 1000 sigma) returned 8e-64 instead of 1, because `quad`'s samples missed the narrow peak. A test now covers it.
- **Tail:** `Phi(hi) - Phi(lo)` uses the upper tails when both arguments are positive, so it does not cancel. Pc stays accurate far into the tail (6.95e-92 at 20 sigma), where `ncx2` already returns 0.
- **Failure:** if `quad` reports non-convergence, `pc_2d` raises instead of returning a wrong value. 5,000 random cases (sigmas 1e-4 to 1e3 km, offsets 1e-3 to 1e3, radii 1e-3 to 1e2 km) raised none.
- **Speed:** about 0.7 ms per Pc on average (3.3 ms worst over the 2,046-case isotropic sweep). On the debris fixture (11 events) the run time did not change measurably.

**Checks** (`tests/test_probability_rtn.py`, `tests/test_pipeline.py`)
- **Reduces to Section 10:** with equal sigmas on every axis, Foster equals `ncx2`. Worst gap 3.4e-12 relative over 2,046 cases: `hbr / sigma` from 1e-4 to 1e4, miss up to 14 sigma, several directions. Per-object sigmas `s_A` and `s_B` add in quadrature.
- **Independent integral:** a Cartesian `dblquad` of the full correlated `multivariate_normal` pdf over the disk, for 12 random rotated covariances. Worst gap 8e-15 relative.
- **Monte Carlo** (2,000,000 samples, within 3 standard errors):
  - 2D, with aspect ratios up to 1000:1;
  - 3D: each object's RTN error is sampled separately, and passes whose straight-line closest approach is inside the radius are counted. This checks the frames and the projection without using them.
- **Geometry by hand:** in a head-on crossing along A's in-track axis, the in-track sigma has no effect, and radial and cross-track map onto the plane's axes. A swapped mapping changes Pc by more than 10%.
- **Limits:**
  - a disk much larger than the Gaussian gives 1;
  - a Gaussian centred on the disk edge gives `0.5 - phi(0) s / (2 hbr)` (the curvature term);
  - far tails match the small-radius approximation with its disk-average factor `2 I1(k hbr) / (k hbr)` to 1e-4.
- **Properties:** Pc is in [0, 1], unchanged by rotating mean and covariance together, symmetric in A and B, decreases with miss and increases with radius. Validation rejects asymmetric, non-positive-definite and singular covariances.
- **Pipeline:** the miss is projected onto the encounter plane, so it drops the along-velocity part left by the 1 ms TCA tolerance. That part is at most 3.1 m on the fixtures, and it changes the miss by at most 0.065 mm and Pc by at most 2.1e-7 relative compared with the isotropic path. Pc never changes any other event field.
- **Mutation tests:** swapping the R and T axes (4 tests fail), dropping B's covariance (15), not squaring the sigmas (15), a sign error in the upper-tail difference (16), removing the integration-range cut (3), and not projecting out the relative velocity (2) are all detected.
  - One mutant is equivalent here: `eigvecs @ m` instead of `eigvecs.T @ m`. numpy's `eigh` returned an exactly symmetric eigenvector matrix in 20,000 of 20,000 random 2×2 cases.

**Example: the axes matter, not just the size.** Event 1 of the debris fixture (COSMOS 2251 DEB 34613 × 36453, miss 1.119 km, 14.09 km/s, hbr 10 m):
- The miss is mostly radial: R / T / N = −1.029 / −0.156 / +0.411 km.
- The relative velocity lies mostly along each object's in-track axis (direction cosine 0.94).

| Per-object sigma R / T / N (km) | Encounter-plane sigmas (km) | Pc |
|---|---|---|
| 0.707 / 0.707 / 0.707 (= isotropic 1 km) | 1.000 × 1.000 | 2.7e-05 |
| 1.0 / 0.1 / 0.1 | 0.141 × 1.414 | 1.5e-06 |
| 0.1 / 1.0 / 0.1 | 0.142 × 0.496 | 1.8e-15 |
| 0.1 / 0.1 / 1.0 | 0.141 × 1.332 | 8.3e-16 |
| 0.2 / 2.0 / 0.2 | 0.284 × 0.991 | 2.2e-07 |

An in-track sigma of 1 km barely spreads this encounter: in-track errors move each object mostly along the line of flight, which the encounter plane removes. A radial sigma of 1 km points along the miss vector, so it gives a Pc almost a billion times larger (8.5e8). The cross-track case is small for a different reason: its spread is mostly perpendicular to the miss. An isotropic assumption hides all of this. These rows are assumptions, not estimates of the real errors.

