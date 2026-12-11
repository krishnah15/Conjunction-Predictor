# Algorithm notes

This file holds the derivations behind the tool. Phase 11 completes it with the screening derivation (why sampling cannot miss an event), the constants, and why each choice is safe. The Pc section was added in Phase 8, and the two filter sections in Phase 9.

## Illustrative probability of collision (Pc)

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

**What a real Pc would need (not implemented):**
- per-object covariance, propagated to TCA and anisotropic (RTN-aligned, usually much larger in-track than radially);
- projection of that covariance onto the encounter plane;
- 2D integration over the disk (Foster or Alfano methods), as listed in the spec's Phase 12 stretch goals.

**Where the caveat appears**
- the `--pc` CLI help;
- the run output (a printed disclaimer line, and the `PC (illus.)` column header);
- this file.

The events CSV carries no comment line, so it stays a plain CSV for pandas and the plots. Its `pc` column is blank unless `--pc` is given.

## Refinement pre-check: linear-motion window bound (Phase 9)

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

## Apogee/perigee pair filter (Phase 9)

**Spec rule.** From the OMM mean motion `n` (converted to rad/s) and eccentricity `e`:

- `a = (mu / n^2)^(1/3)` with `mu = 398600.4418 km^3/s^2`;
- `perigee = a(1 - e)` and `apogee = a(1 + e)`.

A KD-tree pair is rejected if `perigee_j - apogee_i > d + AP_PAD_KM` or `perigee_i - apogee_j > d + AP_PAD_KM`, with `AP_PAD_KM = 30` (`filters.ap_compatible`, vectorized over the candidate pairs). Because a pair is rejected at every step or at none, removing it cannot create or move a local minimum of another pair.

**Measured problem.** Mean elements do not bound the propagated radius for every object. Over 24 h of SGP4 (`bench.py apcheck`), 32 of 19,643 objects left their mean band by more than 30 km:
- **Fast decay:** low objects (mean perigee 174 to 322 km) decaying under drag went up to 274 km below their mean perigee.
- **Negative BSTAR:** objects climbed up to 36 km above their mean apogee.
- **High eccentricity:** objects deviated by up to 119 km.

With the spec's rule alone, conjunctions involving those objects could be filtered out.

**Fix.** In every time block, each object's band is widened to the radii it was actually sampled at: `perigee_eff = min(perigee, min sampled r)` and `apogee_eff = max(apogee, max sampled r)` (`filters.widen_with_sampled_radii`).
- Within a step, the true radius extreme is at a point where `dr/dt = 0`, and the nearest sample is at most `h` away. So the sampled extreme misses it by at most `0.5 * |r''|_max * h^2`. With `|r''| <= |accel| + v^2/r <= about 0.03 km/s^2`, that is about 0.4 km at a 10 s step and 3.4 km at 30 s, well inside the 30 km pad.
- Every candidate's closest approach lies within one step of a sample of the same block, so each pair is checked against bands that contain both objects' radii at that time.

**Tests.** `tests/test_ap_filter.py` covers the formulas and the widening. `tests/test_performance_regression.py` checks that events are identical with the filter on and off.
