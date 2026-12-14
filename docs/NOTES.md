# Implementation Notes

Running log of environment facts and any differences between the spec (`skill.md`) and the installed library APIs.

## Phase 0: environment (recorded 2026-12-11)

**Machine:** Windows 11 (platform string `Windows-10-10.0.26300-SP0`), Python 3.11.9.

**Installed versions**

| Package | Version |
|---|---|
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| sgp4 | 2.27 (C extension active: `sgp4.api.accelerated == True`) |
| pandas | 3.1.2 |
| requests | 2.34.2 |
| plotly | 7.2.0 |
| pytest | 9.2.0 |
| ruff | 0.17.7 |

**API checks:** all present, no substitutes needed.

| Symbol | Present | Notes |
|---|---|---|
| `sgp4.api.Satrec` | yes | |
| `sgp4.api.SatrecArray` | yes | `sgp4(jd, fr)` returns `(e, r, v)` |
| `sgp4.api.jday` | yes | |
| `sgp4.omm.parse_csv` | yes | signature `parse_csv(file)` (takes an open file object) |
| `sgp4.omm.initialize` | yes | signature `initialize(sat, fields, gravconst=1)` |
| `Satrec.jdsatepoch` | yes | |
| `Satrec.jdsatepochF` | yes | |
| `scipy.spatial.cKDTree.query_pairs` | yes | `query_pairs(r, p=2.0, eps=0.0, output_type='set')`; `output_type='ndarray'` supported |

## Deviations / observations

- **pandas 3.x is installed** (the spec only requires `>=2.0`). pandas 3 enables copy-on-write and a default string dtype. Code must not rely on chained assignment or on string columns being `object` dtype.
- **SSL on this machine:** pip 24.0 (bundled with the venv) failed with `CERTIFICATE_VERIFY_FAILED` against PyPI, probably because local software intercepts HTTPS. Running `pip install --use-feature=truststore -U pip` once (which uses the Windows certificate store) fixed it, and newer pip uses the OS store by default. `requests` uses `certifi`, not the OS store, so the CelesTrak download in Phase 1 may hit the same error. This will be handled when Phase 1 is implemented, without disabling certificate verification.

## Phase 1: catalog ingestion (recorded 2026-12-11)

**Deviations from the spec (user-approved where noted)**

- **New dependency `truststore` (approved by the user).** The CelesTrak download failed with `CERTIFICATE_VERIFY_FAILED`. The certificate presented for celestrak.org was issued by `Avast Web/Mail Shield Root` (Avast antivirus HTTPS scanning), which is trusted in the Windows store but not in `certifi`. `fetch_group` calls `truststore.inject_into_ssl()` right before a real download, so verification uses the OS trust store. Certificate verification is never disabled. Tests patch this call out.
- **`build_satrecs` returns `(df, satrecs)`** instead of only `list[Satrec]`. Dropping objects that fail to initialize while keeping the DataFrame and list index-aligned requires returning the filtered DataFrame too.
- **Catalog row order:** after deduplication, rows are sorted by `NORAD_CAT_ID`. The global object index is therefore deterministic regardless of the order of group files, and `i < j` implies `norad_i < norad_j`.
- **Raw OMM strings** are kept per row in the `omm_fields` column (dicts from `omm.parse_csv`). Satrecs are initialized only from these, so they stay index-aligned through dedupe and filtering, and later worker processes can rebuild satrecs from them (Phase 9).
- **Network guard:** `tests/conftest.py` makes any socket connection inside a test raise, which enforces the offline-tests rule.
- **The CLI accepts `--group` more than once** (for example `--group active --group cosmos-2251-debris`).

**Observations from the first real download (2026-12-11)**

- All five spec groups returned valid CSV: `active`, `cosmos-2251-debris`, `iridium-33-debris`, `fengyun-1c-debris`, `cosmos-1408-debris`.
- Combined: 19,643 rows and 19,643 unique objects. These five groups currently share no objects, but dedupe is still applied and tested.
- `cosmos-1408-debris` contains only 2 objects (most of the debris has re-entered).
- 1,188 objects have catalog numbers above 99999 (max 101642). All initialized with `satrec.error == 0`, so the CSV/OMM path handles large catalog numbers.
- `epoch_age_days` in the CLI is signed (now minus epoch). One object, CXO (25867), has an epoch about 1.1 days in the future, as published by CelesTrak. Phase 5 uses the absolute age, per the spec.

**Fixture `tests/fixtures/sample_gp.csv`** (40 rows, copied byte-for-byte from the 2026-12-11 download):
- ISS (25544), plus the co-orbiting ISS (NAUKA) 49044, SOYUZ-MS 29 (100057, above 99999) and CREW DRAGON 13 (100882), useful later for the co-orbit filter.
- 16 from `cosmos-2251-debris` (includes the COSMOS 2251 parent body), 12 from `iridium-33-debris` (includes IRIDIUM 33), 6 from `fengyun-1c-debris` and 2 from `cosmos-1408-debris`.
- Selection: within each group, rows sorted by NORAD ID and taken at an even stride.

## Phase 2: time grid and propagation (recorded 2026-12-11)

**API confirmed by introspection (sgp4 2.27)**
- `jday(year, mon, day, hr, minute, sec)` takes `sec` as a float. `TimeGrid` passes `second + microsecond/1e6`. Leap seconds are not modeled (standard SGP4 practice).
- `SatrecArray.sgp4(jd, fr)` returns `(e, r, v)` with shapes `(N, T)`, `(N, T, 3)` and `(N, T, 3)`. `e` is `uint8`; `r` and `v` are `float64`. This matches the spec.
- **`SatrecArray` cannot be pickled** (`cannot pickle SatrecArray objects`). This confirms the Phase 9 plan: workers rebuild it from the raw `omm_fields` dicts.

**Additions beyond the spec (no algorithm change)**
- `TimeGrid.jd_fr_at_offsets(offsets_s)`: `(jd, fr)` for arbitrary offsets. `jd_fr(k0, k1)` uses it, and refinement will too.
- `TimeGrid.last_offset_s`: offset of the final sample, `(K-1) * step_s`.
- `TimeGrid.from_horizon` computes `floor(horizon_s / step_s)` with a 1e-9 relative tolerance so float division artifacts don't lose a step (`0.3 / 0.1 = 2.9999999999999996` gives 3).
- Step ranges outside `[0, n_steps]` raise `IndexError`.
- A start in a non-UTC timezone is converted to UTC; a naive start raises `ValueError`.
- `block_steps_for_budget` counts halo steps as part of the block's step budget.
- `python -m conjunction.propagate --group ... --steps 10` is the Phase 2 acceptance script.

**Acceptance run (2026-12-11, start 11:33 UTC, 10 steps of 10 s)**
- `active`: 16,961 objects, 0 invalid entries of 169,610.
- All five groups: 19,643 objects, 0 invalid entries of 196,430.
- With fresh element sets, no object returned an SGP4 error at the current time. The invalid-entry path (error codes, NaN and inf values set to NaN and excluded) is covered by synthetic tests in `tests/test_propagate.py`.

## Phase 3: brute-force oracle (recorded 2026-12-11)

**Status: complete. The placeholder refinement described below was replaced in Phase 5** (see the Phase 5 section). Per the spec, Phases 3 and 5 are committed together.

- `src/conjunction/refine.py` currently contains:
  - the shared interface: `StateFn`, `RefinedState`, `RefineFn`;
  - the SGP4-backed state provider `satrec_state_fn`;
  - a placeholder `refine_pair` that evaluates the pair at `t_center_s` only (no minimization).

  Phase 5 replaces the body of `refine_pair` with spec Section 5.5 and adds the RTN frame and `Encounter`.
- **Refinement signature:** `refine_pair(state_fn, i, j, t_center_s, horizon_s, step_s)`. The spec's `refine_pair(sat_i, sat_j, grid, ...)` together with the "accepts a `state_fn`" requirement is satisfied by passing a `StateFn` (wrapping `Satrec.sgp4` via `satrec_state_fn`) plus the two global indices. The same function serves synthetic tests and real data.
- **`brute_force_events` returns `list[RefinedState]`** for now. Conversion to `Encounter` (which needs catalog names and NORAD IDs) and deduplication are wired in Phase 5.
- **Local-minimum semantics match spec Section 5.4:**
  - neighbors before the first and after the last step count as +inf;
  - a pair with an invalid object at a step has distance +inf at that step;
  - `pdist` returns NaN for such pairs, which `pair_distances` converts to +inf.
- **`pdist` condensed order** was verified to equal `np.triu_indices(N, 1)` order (so `i < j` always holds).
- **Refinement horizon:** the oracle passes `grid.last_offset_s` (time of the last sample) as `horizon_s`. Phase 5 will finalize the horizon handling for both pipelines identically.
- **Fixture smoke check (measured):** 40 objects, 600 s at a 1 s step. At a 500 km threshold there are 11 events (placeholder refinement); at 200 km there are none.

## Phase 4: KD-tree screening (recorded 2026-12-11)

**API confirmed by introspection (scipy 1.17.1):** `cKDTree.query_pairs(r, p=2.0, eps=0.0, output_type='set')`. With `output_type="ndarray"` it returns an `int64` array of shape `(M, 2)` with `i < j` (documented and checked). An empty or single-point tree returns shape `(0, 2)`.

**Implementation, as specified (no algorithm change)**
- `ScreenParams.screening_radius_km` is the spec 5.2 formula, computed as `pair_bound_km(v_max_kms)` so the two formulas cannot drift apart. Defaults: d = 5 km, step 10 s, giving R = 5 + 20*5 + 0.5*0.02*25 + 2 = 107.25 km.
- `candidates_at_step` builds the KD-tree from valid rows only, so NaN never enters it. It maps local indices back to global ones (valid indices are increasing, so `i < j` is preserved). It then applies the pair-specific bound and the co-orbit speed filter, and sorts by `(i, j)` for determinism.
- `screen_block` uses `key = i*N + j` (int64), sorts by `(key, k)`, and compares each row with its shifted neighbors; a neighbor counts only if it has the same key and `k` differs by exactly 1, otherwise it is +inf. Only steps in `[own_lo, own_hi)` are reported. It computes candidates only for owned steps plus one neighbor on each side.

**Additions beyond the spec**
- `block_ranges(n_steps, own_steps)` and `BlockRange`: the halo-block iterator (one halo step per side, none beyond the global start or end). Phase 6 will use it in the pipeline; it is defined here so the chunk-invariance tests exercise exactly the production block layout.
- `ScreenParams` validates its inputs (`threshold_km > 0`, `step_s > 0`, `min_rel_speed_kms >= 0`).

**Tests (`tests/test_screening.py`, synthetic straight-line motion)**
- **Spec head-on scenario:** TCA exactly midway between samples, for steps of 1, 10 and 30 s, with miss = d - 0.01 km. The event is found, and the reported step is within one step of TCA (the refinement window).
- **Superset property, random:** 300 isolated pairs per step size (5, 10, 20, 30 s), with random miss distances, relative speeds from 0.06 to 19.5 km/s, and half the TCAs exactly midway between samples. Every true event is reported within one step of its TCA.
- **Co-orbit filter:** a pair 1 km apart moving at 0.001 km/s relative speed is excluded by default and included with `min_rel_speed_kms=0`.
- **NaN rows:** no crash, and no candidate involving an object at its invalid steps.
- **Chunk invariance:** a busy random scene plus events exactly at steps 6 and 7 (the edges of a 7-step block). Results are identical for block sizes 7, 50 and all steps, and each boundary event is found exactly once.
- **Invariants:** `i < j` (no self-pairs), no duplicate `(i, j, k)` rows, and `k` always inside the owned range.

**Mutation checks (to confirm the tests can fail)**
- Removing the `|v_rel| * h` term from the pair bound fails 9 tests: the head-on and random tests miss events.
- Removing the halo steps fails the chunk-invariance test. The first version of that test missed this bug: its boundary pairs were fast, so they were candidates at a single step only, and a missing halo could not create a spurious minimum. The boundary pairs were changed to 1 km/s, and the test now asserts that they are candidates on both sides of the minimum, a precondition for detecting halo bugs.

## Phase 5: refinement, RTN frame, filters (recorded 2026-12-11)

**Implementation (spec 5.5 and 5.6, no algorithm change)**
- `refine_pair(state_fn, i, j, t_center_s, horizon_s, step_s)` minimizes `|r_j - r_i|^2` with `minimize_scalar(method="bounded", options={"xatol": 1e-3})` over `[t_center - step, t_center + step]` clipped to `[0, horizon_s]`. If any state evaluation fails, the candidate is aborted and the function returns `None`.
- `rtn_components` follows spec 5.6 exactly. `make_encounter` builds the spec's `Encounter`. Object A, which is the RTN origin, is always the smaller NORAD ID. If the catalog index order disagrees with NORAD order, the pair is swapped; a test covers this with an unsorted catalog.
- `filters.dedupe_events` merges same-pair events whose TCAs differ by **less than** `step_s` (wording from Phase 5 step 4). Clusters are chained: an event joins if it is within `step_s` of the previous event of that pair. Each cluster keeps the smallest miss distance. Real repeat conjunctions of one pair are roughly half an orbit apart (more than 40 minutes), so the choice of `<` versus `<=` cannot merge distinct real events.
- `filters.epoch_age_days(sat, jd, fr) = |(jd - jdsatepoch) + (fr - jdsatepochF)|`. `jdsatepochF` exists in sgp4 2.27, so no fallback was needed.
- The brute-force oracle now uses the real `refine_pair` and deduplicates its output.

**Decisions and deviations**
- **"Minimum lies outside the horizon" rule.** The bounded minimizer can only return points inside `[0, horizon_s]`, so a TCA outside the horizon shows up as a minimum clipped to an edge. When the result lies within 10 ms of an edge, the linear estimate `t* = tca - (rho . v_rel) / |v_rel|^2` is computed. The event is discarded only if `t*` is outside the horizon. A real TCA just inside the edge (tested at 0.5 ms from each edge) is kept, and a pair still separating at the start or still closing at the end is discarded.
- **Horizon used for refinement:** `grid.last_offset_s`, which is `(K-1) * step_s`, the last sampled time. Both the oracle and the pipeline use the same value.
- **`RefinedState`** now stores both full states (`r_i, v_i, r_j, v_j`). `rel_pos_km` is a derived property. This lets `make_encounter` swap the primary without re-propagating.
- **`brute_force_events` returns deduplicated `RefinedState`s**, not `Encounter`s. Building an `Encounter` needs catalog names and NORAD IDs, which the spec's oracle signature does not take; callers convert with `make_encounter`. Phase 7 compares pair, TCA and miss distance, which `RefinedState` carries.
- **Altitude** is `|r| - 6378.137 km` (spherical Earth, WGS-84 equatorial radius), as an illustrative figure.

**Measured precision on real orbits (fixture, 30 min at 1 s step, 500 km threshold, 30 events)**
- Each refined TCA was compared with a dense scan of the separation at 0.1 ms resolution (plus or minus 50 ms around the TCA). The largest TCA difference was 1.0e-4 s, which is one scan cell. The refined miss distance exceeded the dense-scan minimum by at most 9.0e-11 km.

## Phase 6: pipeline and CLI (recorded 2026-12-11)

**Implementation**
- `pipeline.run_screening` runs these stages in order:
  - build the `SatrecArray` once;
  - loop over halo blocks from `screening.block_ranges`, calling `propagate_block` and then `screen_block`;
  - map local steps to global ones and refine every candidate;
  - filter by threshold and speed, dedupe, then build an `Encounter` for each event;
  - sort by `miss_km`, breaking ties by NORAD IDs and then TCA, so the output is deterministic.
- `RunStats` records counts and timings for each stage. The CLI prints the top-10 table and the stats.
- The CSV has the spec's columns in the spec's order. `event_id` is the 1-based rank by miss distance. `tca_utc` is formatted `YYYY-MM-DDTHH:MM:SS.ffffffZ`. `pc` is blank unless computed.

**Deviations and decisions**
- **`run_screening` returns `(events, stats)`** rather than only `list[Encounter]`, because the spec also requires a `RunStats` object and returning both is the simplest correct way.
- **`block_steps` means owned steps per block;** the halo steps are added on top. When it is not given, it is the memory-budget block length minus the 2 halo steps.
- **Co-orbit pairs are counted, not silently dropped (pitfalls checklist).** `candidates_at_step` and `screen_block` accept an optional `slow_keys` collector. The pipeline reports `n_slow_pairs_screened_out`, the number of distinct pairs removed by the speed filter at screening level. Refinement-level speed rejections are counted separately as `n_rejected_speed`.
- **`workers > 1` raises `NotImplementedError`** until Phase 9. **`--pc` exits with a message** until Phase 8, but `--sigma-km` and `--hbr-m` are already accepted.
- **`conjunction plot` is not registered yet.** It is added in Phase 10, the phase that implements it.
- **Extra CLI options:** `--cache-dir`; `-v` for debug logging; a hidden `--block-steps` for testing.
- **`--start` parsing:** `Z` and explicit offsets are honored; a time without a timezone is taken as UTC. The default is the current UTC time truncated to the second.
- **`--max-epoch-age-days` uses the signed age** (start minus epoch). Objects whose epoch lies after the start are never dropped. The number dropped is always printed.
- **Caveat about the spec's fixture acceptance command:** it uses the default start, which is now. The fixture epochs are from 2026-12-10/11, so from about 2027-01-10 the default 30-day epoch filter drops every fixture object and the command exits with "fewer than 2 objects". Use `--start 2026-12-11T00:00:00Z` (or a larger `--max-epoch-age-days`) to reproduce it later. The tests use a fixed start and are not affected.

**Early cross-check against the oracle (informal, before Phase 7)**
- Fixture, start 2026-12-11T00:00Z, 2 h, 200 km threshold. Pipeline at a 10 s step versus brute force at a 1 s step: 28 events from each.
- Every oracle event matched a pipeline event (same pair, TCA within 0.5 s, miss within 0.01 km), and vice versa.

**Acceptance runs**
- Fixture, `--hours 2 --step 10 --threshold 200`, default start 2026-12-11T12:58:55Z: 40 objects, 721 steps, 30 candidates, 16 events, 6 co-orbiting pairs counted (the ISS stack), total 0.139 s.
- `active` catalog, `--hours 6 --step 10 --threshold 5`, start 2026-12-11T12:59:12Z, cached data downloaded 2026-12-11. Single process, version before the Phase 9 optimizations.
  - **Machine:** AMD Ryzen 5 5500U (6 cores, 12 threads), 15.3 GB RAM, Windows 11, Python 3.11.9, numpy 2.4.6, scipy 1.17.1, sgp4 2.27.
  - **Counts:**
    - 16,961 objects, 2,161 steps in 2 blocks (the memory budget allows about 1,840 steps per block).
    - 1,314,303 candidates. 1,304,203 were rejected after refinement (miss > 5 km) and 659 were discarded by refinement.
    - 128 co-orbiting pairs were counted and screened out.
    - Result: **9,441 events**.
  - **Timings:** propagation 18.7 s, screening 53.1 s, **refinement 553.6 s**, total 625.4 s.
  - **Observation for Phase 9:** refinement takes 89% of the run time, and 99.2% of refined candidates end up beyond the threshold. Most are pairs in dense Starlink shells, which the apogee/perigee filter cannot separate because their altitude ranges overlap. Speeding this up is Phase 9's job. Any change that drops candidates before refinement is an algorithm change and must be discussed first (spec rule 8).
- **Renamed `n_refine_failed` to `n_refine_discarded`**, because `refine_pair` returns `None` both for propagation failures and for a TCA outside the window. The two causes are not counted separately.
- CLI output redirected to a file is buffered by Python, so the summary only appears at the end of the run.

## Phase 7: validation (recorded 2026-12-11)

- **Slow marker:** `slow` is registered in `pyproject.toml`, and `addopts = ["-m", "not slow"]` makes a plain `pytest -q` skip slow tests (105 regular tests, about 4 s). `pytest -q -m slow` runs them, because a later `-m` overrides the one in `addopts` (verified).
- **7a (complete):** `tests/test_equivalence.py` on `tests/fixtures/debris_300.csv` (300 real debris objects, 2 h, 30 km threshold). The fast pipeline at 10 s and the oracle at 1 s agree on all 28 events, with 100% recall in both directions. Step sizes of 5, 10, 20 and 30 s all give the identical set. With an undersized radius (`V_MAX` 2, `PAD` 0) 13 events are missed, so the test can fail. Details are in `docs/VALIDATION.md`.
- **7b (complete; results in `docs/VALIDATION.md`):** `src/conjunction/socrates.py` fetches, caches and parses SOCRATES Plus `table-socrates.php` reports and classifies each event. It has offline tests in `tests/test_socrates.py` and `tests/fixtures/socrates_sample.html`, a 4 KB excerpt of a real report page.
  - **No raw CSV link:** the format docs mention one, but no link to it could be found. The documented HTML query interface is used instead.
  - **Parser bug found and fixed:** the run-information box at the top of the page also uses `<tr align=center>`. Parsing is now restricted to the conjunction table.
  - **The top 999 by minimum range are all docked pairs** (5 m or less, near-zero speed), so they are useless for comparing crossing conjunctions. Ordering by relative speed is the planned query.
- **CelesTrak reset the connection** on 2026-12-11 around 13:20 UTC (`ConnectionResetError 10054`) after about 8 page requests in roughly 15 minutes while exploring SOCRATES. That is most likely rate limiting. No further requests were made. `python -m conjunction.socrates` has `--max-age-hours`, so the comparison can run entirely from the cache (`--max-age-hours 1000`).
- **Spec test wording "found-set is a superset":** this applies to Phase 4. Phase 7 requires exact equality in both directions, which holds.
- **7b result:** after waiting one hour (user-approved), exactly one more request was made: `ORDER=RELSPEED&MAX=999`. It succeeded. `python -m conjunction.socrates` now defaults to `--order RELSPEED`.
  - **Window** 2026-12-12 00:00 UTC + 24 h: 148 SOCRATES events, 26 of them comparable. 17 were found within 5 km, 7 were the same encounter at 5.7 to 12.5 km, and 2 were not found; for those 2, an independent 0.1 s scan gives 73.7 km and 118 km with our element sets.
  - **Explanation:** 25 of the 29 objects involved have newer element sets in our snapshot. Matched TCAs agree within 7.7 s and relative speeds within 0.0006 km/s.

## Phase 8: Illustrative collision probability

- **API check:** scipy 1.17.1 `ncx2` has shapes `df, nc`, and `ncx2.cdf(x, df, nc)` works at `nc = 0`. It returns NaN, not an error, for invalid inputs (NaN `x`, negative `nc`). `pc_isotropic` therefore validates its own arguments and raises `ValueError`.
- **Numerical floor (measured):** with `hbr / sigma = 0.01`, `ncx2.cdf` agrees with the small-radius approximation to 0.24% at 14 sigma (1.4e-47). It returns exactly 0 from 15 sigma (true value about 7e-54). This is documented, not worked around.
- **Defaults:** `--sigma-km 1`, `--hbr-m 10` (spec: `hbr_km = 0.01`). The CLI takes metres; `PcParams` holds kilometres.
- **Wiring:** `run_screening(..., pc_params=PcParams(...))` fills `Encounter.pc`; without it `pc` stays None and the CSV column is blank (unchanged behaviour). Pc is computed from the refined miss distance, after dedupe.
- **Deviation:** the spec allows the caveat in "the CSV header comment (or docs)". I put it in the docs, the CLI help and the run output instead of a `#` comment line in the CSV, so the CSV stays readable by plain CSV readers (Phase 10 plots read it).
- **New file:** `docs/ALGORITHM.md`, which starts with the Pc section. Phase 11 completes it.
- **Measured run** (debris_300 fixture, 24 h from 2026-12-11T06:00Z, 5 km, `--pc` defaults): 11 events. Pc ranges from 2.67e-05 (miss 1.119 km) to 3.29e-09 (miss 4.388 km) over the top 10. Total time 4.47 s.

## Phase 9: performance (recorded 2026-12-12)

All measurements are in `docs/BENCHMARKS.md`, with raw output under `outputs/bench/` (gitignored).

- **Benchmark harness:** `benchmarks/bench.py`, subcommands `ladder`, `steps`, `workers`, `apcheck` and `profile`. It reads cached CSVs only.
- **Baseline** (Phase 8 code, full catalog of 19,643 objects, 1 h, 10 s): 108.5 s; refinement was 96.4 s (89%).
- **Step sweep before optimizing:** 5 s was fastest (64 s), and every step size gave the same 1,702 events.
- **Apogee/perigee filter:** formula as in the spec, vectorized on KD-tree pairs.
  - **Deviation:** `apcheck` measured 32 objects leaving their mean band by more than `AP_PAD_KM = 30` within 24 h (worst: 274 km below the mean perigee, a decaying FENGYUN 1C fragment). Each object's band is now widened per block to its sampled radii (`filters.widen_with_sampled_radii`), so the filter cannot drop their conjunctions.
  - **Measured effect:** on its own, 5% faster. Combined with the pre-check below, no measurable gain. It stays enabled because the spec includes it and it is safe; `ap_filter=False` turns it off.
- **Multiprocessing:** `ProcessPoolExecutor` with `spawn`. The workers are initialized once with the raw OMM dicts (`catalog.satrec_from_omm`; `Satrec` is never pickled).
  - Each block is propagated, screened, pre-checked and refined inside the worker; deduplication and sorting happen in the parent.
  - The memory budget is split across workers. By default each worker gets about 4 blocks.
  - Full catalog, 6 h: 98.6 s with 1 worker vs 42.8 s with 6 (2.3×). Events are identical for every worker count, and the CSV is byte-identical between 1 and 2 workers through both `conjunction.exe` and `python -m conjunction.cli`.
  - The first `--workers 2` run through `conjunction.exe` took 62 s of wall time for 8.2 s of internal time. Three later runs did not reproduce this (12.3 to 12.4 s). The cause is unknown; this is recorded as observed.
- **Profile-driven optimization** (an addition to spec 5.5; the user was told in the Phase 9 summary): the linear-motion window bound (`screening.linear_prefilter_mask`, derivation in `docs/ALGORITHM.md`).
  - Refinement can only produce events that the window could contain. The bound uses only the spec's `A_REL_MAX`.
  - It removes 96.8% of candidates before refinement, and the full catalog over 1 h takes 16.5 s instead of 111 s. Events are identical with it on and off (tests, plus the 24 h full-catalog run).
- **Default step changed from 10 s to 20 s** (CLI `--step`), because it was fastest after optimization: 13.9 s vs 16.5 s over 1 h, 86.0 s vs 98.3 s over 6 h. The `ScreenParams` API has no default step, and `socrates.compare` keeps its own 10 s.
- **API changes:**
  - `run_screening(..., workers, pc_params, ap_filter=True, linear_prefilter=True)`.
  - New fields in `RunStats`: `workers`, `n_ap_filtered_pair_steps`, `n_linear_prefiltered`. Stage times are summed over blocks and workers; `t_total_s` is wall time.
  - `ScreenParams.ap_pad_km = 30`.
  - `--workers` is validated to be >= 1.
- **Regression tests:** `tests/test_performance_regression.py` checks that events are identical for workers 1 vs 2, AP filter on/off, pre-check on/off, everything off, and block sizes 1, 2, 64 and 5000. It also checks that the pre-check never rejects a reachable miss (5,000 random accelerated motions). `tests/test_ap_filter.py` covers the formulas and widening.
- **Not done:** numba (the profile no longer has a single hot spot).

## Phase 10: visualization (recorded 2026-12-12)

- **API check (plotly 7.2.0):**
  - `make_subplots(specs=[[{"type": "scene"}, {"type": "xy"}]])` mixes 3D and 2D panels, and `add_vline(row=1, col=2)` targets the 2D panel.
  - `write_html(include_plotlyjs=True, full_html=True)` embeds plotly.js (about 5 MB per file) with no external `<script src>`. The one `cdn.plot.ly` string inside plotly.js is a map-tile default this tool does not use.
  - `Satrec.sgp4_array(jd, fr)` (sgp4 2.27) propagates the plot samples. `Satrec.satnum` equals `NORAD_CAT_ID` for every fixture object, including 6-digit IDs.
- **Sampling:** the 1 s samples are centred on the TCA (`TCA + k s`). A grid starting at `TCA - window` would put the TCA between samples, and at 15 km/s the plotted minimum would then be up to about 7 km above the miss distance. The spec's 0.01 km test needs the TCA itself to be a sample. A mutation that shifts the grid by 0.5 s fails 6 tests.
- **Objects A and B** are matched to `event.i` and `event.j` by `satnum`, because `Encounter` keeps `i < j` while A is the smaller NORAD ID.
- **`conjunction plot` / `plot-all`:**
  - Each event is rebuilt from its CSV row: a one-sample grid at the CSV TCA, re-propagated from the same `--group`/`--csv` source.
  - `--max-age-hours` defaults to infinity, so the plot reuses the cached element sets the run used instead of re-downloading.
  - If the separation re-propagated at the CSV TCA differs from the CSV miss by more than 0.01 km, the command prints a warning (the catalog changed since the run) and still plots.
- **Colours:** the reference palette's categorical slots 1 and 2 (blue `#257de0` for A, orange `#f47230` for B), validated with the dataviz skill's script: colour-blind ΔE 26.6, normal-vision ΔE 35.2, all checks pass. Orange is below 3:1 contrast on white, so both TCA markers carry text labels in dark ink, in addition to the legend.
- **Visual acceptance:** opened `outputs/event1.html` (rank 1 of the debris fixture, 24 h from 2026-12-11T06:00Z) and `event2.html` in the browser pane.
  - The pane cannot open files over 2 MB from disk, so `outputs/` was served on localhost via `.claude/launch.json` (config `plots`).
  - In both plots the two paths cross at the TCA markers, and the separation curve's minimum sits on the TCA line at the miss distance. Hover tooltips work.
  - Fixed after looking: overlapping TCA labels, the TCA line label colliding with the panel title, and the Earth's lighting seam and label occlusion (the Earth is now flat-shaded at 45% opacity).
- **Font (user request, 2026-12-12):** the plots use Montserrat from Google Fonts. The user's three `<link>` tags go in each page's `<head>`, with font stack `Montserrat, Arial, sans-serif`. plotly.js stays embedded.
  - **First attempt (failed):** redraw with `Plotly.redraw` once `document.fonts.ready` resolved. In the browser pane this crashed the page, which then reloaded about every 20 s (blank page; the server log showed repeated GETs). Without the redraw the page loaded normally, but the 3D scene's labels, drawn once on its WebGL canvas, stayed in the fallback font.
  - **Final approach:** `viz.figure_page` builds the page itself (`plotly.offline.get_plotlyjs()` plus the figure JSON). The first `Plotly.newPlot` runs only once `document.fonts.load("400 12px Montserrat")` settles, or after `FONT_WAIT_MS = 3000`, whichever comes first.
  - **Checked in the browser pane:** the page loads once. The Montserrat variable face (100–900) loads, and the title, legend, axes and 3D labels render in it.
  - **Simulated offline** (font URLs pointed at a closed local port, so the request failed in 8 ms): the plot drew in Arial.
  - **Limitation:** a font request that hangs rather than fails (for example behind a captive portal) blocks the page like any page with a render-blocking stylesheet, until the browser gives up on it.

## Phase 12: manoeuvre what-if (recorded 2026-12-13, at the user's request)

- **API check (scipy 1.17.1):** `solve_ivp(method="DOP853", dense_output=True)` returns `sol.sol`, an `OdeSolution` callable at any time in the span, which evaluates the offset at the search samples and inside the minimizer. `atol` accepts a per-component array: the reference state uses 1e-6 km, the offset 1e-9 km.
- **Design:** the burn is a two-body + J2 offset added to SGP4 (see `docs/ALGORITHM.md` Section 11). It was chosen over re-fitting elements, which would be needed to stay inside SGP4, and over plain CW (circular orbits only). Plain CW is used as the test oracle instead.
- **Measured speed:** one what-if takes about 60 ms on average. The default plot sweep (3 directions × 21 burn sizes, plus 25 lead times) took 5.2 s on the fixture event.
- **Plot:** palette slots 1 to 3 (blue, orange, aqua) for radial, in-track and cross-track, validated with the dataviz script. Worst adjacent pair: colour-blind ΔE 12.6, normal-vision ΔE 28.1. Orange and aqua are below 3:1 contrast on white, so each curve also has a dash pattern and a direct label (nudged apart when the ends are close), plus the legend.
- **Fixed after looking at the plot:** `add_hline(annotation_text=None)` on the second panel drew Plotly's default "new text" label, and the radial and cross-track end labels overlapped.
- **Browser pane loading (environment, not the page):** pages served on `localhost:8765` sometimes stalled for about 19 s and then arrived truncated, ending with `ERR_CONNECTION_RESET`; the pane then retried, which looks like a reload loop. `curl` showed the same: `event1.html` via `localhost` took 19.0 s and arrived 3,749 bytes short, while `127.0.0.1` returned the full file in 0.09 s. Opening `http://127.0.0.1:8765/...` loads the plots reliably. The Phase 10 "reload loop" blamed on `Plotly.redraw` may have had this same cause; the delayed first draw used since then works either way, so nothing was changed.

## Phase 12: anisotropic RTN Pc (recorded 2026-12-14, at the user's request)

- **API check (scipy 1.17.1, numpy 2.4.6):**
  - `scipy.integrate.quad(func, a, b, epsabs, epsrel, limit, points)` warns with `scipy.integrate.IntegrationWarning` on non-convergence. `pc_2d` turns that warning into a `RuntimeError`.
  - `scipy.special.ndtr(-38.5)` is exactly 0 (no subnormals); `ndtr(-37.5)` is 4.6e-308.
  - `np.linalg.eigh` on 2×2 matrices returned symmetric eigenvector matrices (determinant +1 or −1) in 20,000 random cases. So one mutation test (`eigvecs` vs `eigvecs.T`) is equivalent and cannot fail.
- **Design:** `--sigma-rtn-km R T N` switches `--pc` to the Foster model with these per-object sigmas, applied to every object. Both objects get the same sigmas, so the result does not depend on which is A.
  - **No default sigmas:** there is no measured source for them in this project, so choosing them is left to the user. The isotropic `--sigma-km` keeps its spec default.
  - `--sigma-km` and `--sigma-rtn-km` both need `--pc` and cannot be combined (exit 2, before loading data).
  - The CLI now also rejects `inf`/`nan` for `--sigma-km` and `--hbr-m` (an argparse error). Before, `inf` passed the parser and failed later with a traceback.
- **Bug found while testing:** the first version integrated over the full `theta` range. With a disk 1000× the sigma it returned 8e-64 instead of 1, because `quad` never sampled the narrow peak. Fixed by cutting the range to the Gaussian's support and adding the peak as a break point (`docs/ALGORITHM.md` Section 12).
- **Tolerance chosen from a measurement:** the RTN path projects the miss onto the encounter plane, which drops the along-velocity part left by the 1 ms TCA tolerance. At most 3.1 m on the fixtures, it changes Pc by at most 2.1e-7 relative versus the isotropic path, so the pipeline tests compare at `rel = 1e-7`.
- **Not done:** covariance growth with element age, per-object sigmas from the CLI, Alfano/Chan series methods (Foster is checked against an independent 2D integral and Monte Carlo instead).

