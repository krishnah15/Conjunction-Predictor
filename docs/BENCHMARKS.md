# Benchmarks

Every number below was measured on the machine described here with `benchmarks/bench.py` (offline, on cached data). Raw results are written to `outputs/bench/*.md` and `*.json`. Runs were sequential, on a laptop, with no other heavy load. Repeat runs of the same configuration differed by up to about 2 s (10%) at the full-catalog scale.

## Machine and data

| | |
|---|---|
| CPU | AMD Ryzen 5 5500U with Radeon Graphics (6 cores, 12 threads) |
| RAM | 15.3 GB |
| OS | Windows 11 Home (platform string `Windows-10-10.0.26300-SP0`) |
| Python / numpy / scipy / sgp4 / pandas | 3.11.9 / 2.4.6 / 1.17.1 / 2.27 / 3.1.2 |
| Catalog | CelesTrak `active` plus 4 debris groups, fetched 2026-12-11: **19,643 objects** after deduplication |
| Window | starts 2026-12-12T00:00:00Z, threshold 5 km |

## KD-tree vs brute force (final code, 1 h window, 10 s step, 1 worker)

Subsets are random with seed 0. "BF screen" is the brute-force oracle's all-pairs local-minimum scan (`bruteforce.scan_local_minima`) on the same grid, excluding propagation. "KD screen" is the KD-tree screening stage. Brute-force refinement was not run.

| Objects | KD propagation (s) | KD screen (s) | KD refine (s) | KD wall (s) | Candidates | Events | BF screen (s) | Screening speed-up |
|---|---|---|---|---|---|---|---|---|
| 500 | 0.074 | 0.211 | 0.002 | 0.288 | 157 | 2 | 0.481 | 2.3× |
| 1,000 | 0.155 | 0.417 | 0.009 | 0.584 | 649 | 5 | 2.176 | 5.2× |
| 2,000 | 0.295 | 0.779 | 0.032 | 1.112 | 2,463 | 12 | 8.630 | 11.1× |
| 4,000 | 0.726 | 1.995 | 0.185 | 2.929 | 9,561 | 63 | 35.443 | 17.8× |
| 19,643 | 3.546 | 10.970 | 3.437 | 18.646 | 223,101 | 1,702 | not run | |

- **Brute force grows about 4× per doubling of N** (quadratic). KD screening grows about 2 to 2.5×.
- **Brute force was not run at 19,643 objects.** By arithmetic, not measurement: one step's condensed distance array holds 192.9 million float64 values (1.54 GB), and the scan keeps a 3-step window, so it needs about 4.6 GB plus temporaries.

## Optimization steps (full catalog, 1 h, 10 s step, 1 worker)

Measured in the order the spec gives. Every row found the same 1,702 events.

| Configuration | Propagation (s) | Screening (s) | Refinement (s) | Wall (s) | Candidates refined |
|---|---|---|---|---|---|
| Phase 8 code (before Phase 9), first measurement | 3.034 | 9.003 | 96.375 | 108.453 | 233,034 |
| No AP filter, no pre-check (same algorithm as Phase 8), re-measured | 3.141 | 9.140 | 98.293 | 111.216 | 233,034 |
| + apogee/perigee filter | 3.156 | 9.034 | 92.940 | 105.874 | 223,101 |
| Linear pre-check only (no AP filter) | 2.508 | 9.882 | 3.193 | 16.163 | 7,492 of 233,034 |
| AP filter + pre-check (final), ladder run | 3.546 | 10.970 | 3.437 | 18.646 | 7,492 of 223,101 |
| AP filter + pre-check (final), step-sweep run | 2.546 | 10.174 | 3.190 | 16.523 | 7,492 of 223,101 |

What the measurements show:
- **Profile before the pre-check:** refinement was 89% of the wall time. `refine_pair` → `minimize_scalar` → scalar SGP4 calls, about 0.4 ms per candidate, and over 99% of refined candidates produced no event (231,332 of 233,034).
- **Linear pre-check** (`docs/ALGORITHM.md`): skips candidates whose refinement window provably cannot hold a miss within 5 km. It cut refinement from 98 s to 3.2 s, and the whole run is **6.7× faster** (111 s → 16.5 s).
- **AP filter:** removed 4% of candidates and saved 5% of the time on its own. With the pre-check on, it gives no measurable gain. Over 24 h it took 120.0 s off vs 121.9 s on (6 workers), which is within run-to-run noise.
- **Profile after both** (`outputs/bench/profile_final.txt`): screening is now the largest stage (KD-tree build and query, pair bounds, local minima: 9.2 s), then refinement (5.1 s, including profiler overhead) and SGP4 propagation (3.1 s). No single hot spot is left, so optimization stopped here. The optional numba extra was not needed.

## Step-size sweep (full catalog, final code, 1 worker)

| Window | Step (s) | Screening radius (km) | Propagation (s) | Screening (s) | Refinement (s) | Wall (s) | Candidates | Events | Same events as reference |
|---|---|---|---|---|---|---|---|---|---|
| 1 h | 5 | 57.06 | 5.606 | 18.561 | 1.743 | 26.286 | 98,543 | 1,702 | reference |
| 1 h | 10 | 107.25 | 2.546 | 10.174 | 3.190 | 16.523 | 223,101 | 1,702 | 1,702 matched, 0 unmatched |
| 1 h | **20** | 208.00 | 1.578 | 6.485 | 5.276 | **13.872** | 490,870 | 1,702 | 1,702 matched, 0 unmatched |
| 1 h | 30 | 309.25 | 1.003 | 5.983 | 12.153 | 19.755 | 766,243 | 1,702 | 1,702 matched, 0 unmatched |
| 6 h | 10 | 107.25 | 18.615 | 59.931 | 16.300 | 98.274 | 1,343,288 | 10,384 | reference |
| 6 h | **20** | 208.00 | 9.355 | 40.197 | 32.597 | **85.994** | 2,950,265 | 10,384 | 10,384 matched, 0 unmatched |
| 6 h | 30 | 309.25 | 6.298 | 35.008 | 66.485 | 111.457 | 4,598,141 | 10,384 | 10,384 matched, 0 unmatched |

Matching is one-to-one per pair, with |ΔTCA| ≤ 0.5 s and |Δmiss| ≤ 0.01 km.

**Default chosen: 20 s** (CLI `--step`). It was fastest in both windows: 16% faster than 10 s over 1 h and 12.5% faster over 6 h. Larger steps propagate less, but the radius grows and candidates grow about 2.2× per step doubling, so at 30 s refinement dominates again.

For reference, before the pre-check (Phase 8 code, 1 h) 5 s was fastest: 64 s at 5 s, 107 s at 10 s, 254 s at 20 s and 454 s at 30 s. The same 1,702 events were found at every step.

## Worker processes (full catalog, final code, 10 s step)

Process pool with the `spawn` start method. Each worker rebuilds its Satrecs from the raw OMM records. The stage columns add up time across all workers.

**6 h window, about 4 blocks per worker:**

| Workers | Wall (s) | Propagation (s) | Screening (s) | Refinement (s) | Events | Identical to 1 worker |
|---|---|---|---|---|---|---|
| 1 | 98.630 | 18.929 | 58.418 | 17.641 | 10,384 | yes |
| 2 | 63.219 | 19.594 | 60.281 | 19.636 | 10,384 | yes |
| 4 | 43.760 | 22.935 | 69.777 | 22.220 | 10,384 | yes |
| 6 | 42.769 | 25.200 | 72.982 | 26.247 | 10,384 | yes |

**1 h window, without the pre-check (step 4 of the spec order):**

| Workers | Wall (s) | Events | Identical |
|---|---|---|---|
| 1 | 103.187 | 1,702 | yes |
| 2 | 64.411 | 1,702 | yes |
| 4 | 69.559 | 1,702 | yes |
| 6 | 47.977 | 1,702 | yes |

What these show:
- **Speed-up:** up to 2.3× with 6 workers. The summed stage time grows with the worker count (about 95 s → 124 s for 6 h), and 4 and 6 workers are close. One 1 h run with 4 workers was slower than with 2; this laptop's clock speed varies under sustained all-core load.
- **Candidate counts vary with block size** (1,343,288 with 1 worker vs 1,312,883 with 6) because the AP band is widened per block. The events are identical.
- **Small jobs:** workers cost time. On the 300-object fixture over 24 h, the CLI took 5.2 s with 1 worker and 12.4 s with 2, because each worker starts Python and rebuilds its Satrecs. The default stays `--workers 1`.

## Apogee/perigee filter: margin check and safety

`bench.py apcheck`: every object propagated for 24 h at 60 s steps from 2026-12-12T00:00Z, sampled radius compared with its mean-element perigee and apogee radius. 19,643 objects had valid samples.

| Quantity (km; positive = outside the mean band) | Max | 99.9th percentile | 99th percentile | Median | Worst object |
|---|---|---|---|---|---|
| mean perigee − min sampled radius | 274.5 | 23.1 | 16.5 | 6.7 | 30106 FENGYUN 1C DEB |
| max sampled radius − mean apogee | 60.0 | 30.1 | 7.5 | 4.5 | 62454 ASTRANIS UTILITYSAT |

**Objects outside the band by more than a given margin (24 h):**

| Margin | Below perigee | Above apogee |
|---|---|---|
| 10 km | 417 | 55 |
| 20 km | 46 | 45 |
| 30 km | 15 | 20 |
| 50 km | 10 | 1 |
| 100 km | 5 | 0 |

The spec's `AP_PAD_KM = 30` is therefore not enough for every object. The 32 exceptions (3 of them in both columns) are decaying low objects, objects with strongly negative BSTAR, and highly eccentric orbits. The filter now widens each object's band to its sampled radii in every block (`docs/ALGORITHM.md`).

**Full catalog, 24 h, 10 s step, 6 workers, pre-check on:**

| AP filter | Events | Candidates | Wall (s) |
|---|---|---|---|
| off | 48,260 | 5,648,178 | 120.0 |
| on (widened) | 48,260 | 5,379,734 | 121.9 |

Both runs found the same 48,260 events (0 only with the filter off, 0 only with it on). The Phase 7a brute-force equivalence test also passes with the filter and the pre-check on.

## Reproduce

```powershell
python benchmarks/bench.py ladder --hours 1
```
```powershell
python benchmarks/bench.py steps --hours 6 --steps 10 20 30
```
```powershell
python benchmarks/bench.py workers --hours 6 --counts 1 2 4 6
```
```powershell
python benchmarks/bench.py apcheck --hours 24 --step 60
```

Add `--no-ap-filter` or `--no-linear-prefilter` to measure without either optimization.
