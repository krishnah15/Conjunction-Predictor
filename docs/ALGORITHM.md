# Algorithm notes

This file holds the derivations behind the tool. Phase 11 completes it with the screening derivation (why sampling cannot miss an event), the constants, and why each choice is safe. The section below was added in Phase 8.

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
