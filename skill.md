# Conjunction Predictor: Satellite & Debris Close-Approach Screening

A Python tool that downloads public orbit data, propagates tens of thousands of satellites and debris objects forward in time, and finds every pair that comes dangerously close (a **conjunction**), using spatial indexing instead of brute force.

This file is a **build spec for Claude Code**. Follow it phase by phase. Every phase has exact steps and acceptance checks.

---

## 0. How to use this file (for the human)

1. Create an empty folder, e.g. `conjunction-predictor/`, and save this file in it as `README.md`.
2. Open a terminal in that folder and run `git init`.
3. Start Claude Code in that folder (`claude`).
4. Paste this as your first message:

   > Read README.md completely before doing anything. Follow the "Rules for Claude Code" section exactly. Implement Phase 0 only, run its acceptance checks, show me the output, commit, then stop and wait for me to say "continue".

5. After each phase: read the output, run the acceptance commands yourself, then say `continue`.
6. If something fails, tell Claude Code: "Phase N acceptance check X fails, here is the output. Fix it without changing the spec's algorithm."

---

## 1. Rules for Claude Code

1. **One phase at a time.** Finish a phase, run its acceptance checks, commit with message `Phase N: <title>`, then stop and wait for the user to say "continue".
2. **Never guess library APIs.** Before using `sgp4`, `scipy`, or `pandas` functions described here, introspect the installed version (`python -c "import sgp4.api as a; help(a.SatrecArray)"`, read docstrings). If the installed API differs from this spec, use the installed API and note the difference in `docs/NOTES.md`.
3. **Tests never touch the network.** Use the committed fixture files in `tests/fixtures/`. Only the `fetch` code and the explicit CLI commands may download data.
4. **Units everywhere:** distances in **km**, speeds in **km/s**, time offsets in **seconds**, angles in radians internally. Name variables with unit suffixes (`miss_km`, `rel_speed_kms`, `step_s`). All datetimes are **timezone-aware UTC**.
5. **Frame:** SGP4 outputs are in the **TEME** frame. Both objects in a pair share that frame, so distances are valid without conversion. Do not convert to other frames unless a phase says so.
6. **Do not invent numbers.** Never write performance figures or "expected results" into docs unless you measured them on this machine. Record the machine specs next to benchmark results.
7. **Keep functions small, typed, and documented** (type hints and a docstring with units).
8. **Do not change the algorithm** in Section 5 without telling the user and explaining why. Correctness (not missing real events) beats speed.
9. **Never commit** credentials, `.venv/`, downloaded data caches, or output files.
10. At the end of every phase, print a short summary: files created, tests passed, anything that deviated from the spec.

---

## 2. Goal and scope

**Input:** public orbital element sets (CelesTrak GP data) for satellites and debris.
**Output:** a list of predicted close approaches within a time window, each with the pair, time of closest approach (TCA), miss distance, relative speed, relative position in the RTN frame, and (optionally) an illustrative collision probability.

**Non-goals:** this is an educational/portfolio project. It is **not** an operational collision-avoidance system. TLE/GP accuracy is limited (roughly kilometer-level, growing with time from the element epoch), and no real covariance data is used.

### Glossary
- **TLE / OMM / GP data:** formats for orbital element sets. We use the **CSV** form of CelesTrak GP data (OMM fields) because classic TLEs cannot represent catalog numbers above 99999.
- **SGP4:** the standard model that turns an element set into position and velocity at a given time.
- **TCA:** time of closest approach. **Miss distance:** separation at TCA.
- **Conjunction:** two objects predicted to pass within a chosen threshold (default 5 km).
- **Kessler syndrome:** cascading debris-generating collisions making orbits unusable. This is the motivation.
- **TEME:** True Equator Mean Equinox, the inertial-ish frame SGP4 uses.
- **RTN:** Radial / Transverse (in-track) / Normal (cross-track) frame centered on the primary object.

---

## 3. Tech stack and decisions

| Item | Choice | Reason |
|---|---|---|
| Language | Python 3.10+ | numpy/scipy ecosystem |
| Propagation | `sgp4` package (`SatrecArray`, vectorized C) | Fast, validated, handles thousands of objects x many times at once |
| Spatial index | `scipy.spatial.cKDTree` | `query_pairs` finds all pairs within a radius quickly |
| Refinement | `scipy.optimize.minimize_scalar` | Precise TCA |
| Data | `pandas`, `requests` | Parsing, HTTP |
| Probability | `scipy.stats.ncx2` | Exact isotropic 2D Gaussian-in-disk probability |
| Tests | `pytest` | |
| Viz | `plotly` (optional extra) | Self-contained HTML output |

Writing your own SGP4 is a **stretch goal** (Phase 12), validated against the library. The main pipeline uses the library so correctness of the search algorithm is the focus.

---

## 4. Repository layout (final)

```
conjunction-predictor/
├── README.md                  # becomes docs/SPEC.md in Phase 11; a new README replaces it
├── pyproject.toml
├── .gitignore
├── src/conjunction/
│   ├── __init__.py
│   ├── catalog.py             # download, cache, parse, dedupe, build Satrec objects
│   ├── timegrid.py            # TimeGrid dataclass (jd/fr arithmetic)
│   ├── propagate.py           # chunked SatrecArray propagation + validity masks
│   ├── bruteforce.py          # O(N^2) oracle used for tests and benchmarks
│   ├── screening.py           # KD-tree screening + sample-level local minima
│   ├── refine.py              # TCA refinement, RTN frame, Encounter dataclass
│   ├── filters.py             # apogee/perigee filter, co-orbit filter, dedupe
│   ├── probability.py         # illustrative Pc
│   ├── pipeline.py            # orchestration, chunking, multiprocessing
│   ├── cli.py                 # `conjunction` command
│   └── viz.py                 # Plotly HTML output
├── tests/
│   ├── fixtures/              # small committed sample data (offline tests)
│   └── test_*.py
├── benchmarks/bench.py
├── docs/                      # NOTES.md, ALGORITHM.md, BENCHMARKS.md
├── data/cache/                # downloaded CSVs (gitignored)
└── outputs/                   # generated events/plots (gitignored)
```

---

## 5. Core algorithm specification (correctness-critical)

### 5.1 Definitions
- Objects `i = 0..N-1`. Time grid `t_k = t0 + k * step_s`, `k = 0..K-1`, where `K = floor(horizon_s / step_s) + 1`.
- `d` = screening threshold in km (default **5.0**).
- `h = step_s / 2`.
- Constants (configurable, with these defaults):
  - `V_MAX = 20.0` km/s: upper bound on relative speed of any two Earth-orbiting objects.
  - `A_REL_MAX = 0.02` km/s^2: upper bound on relative acceleration (about twice surface gravity).
  - `PAD_KM = 2.0`: safety margin.

### 5.2 Why sampling cannot miss an event (derivation Claude Code should keep in `docs/ALGORITHM.md`)
Let `rho(t)` be the relative position of two objects and `t_ca` the true TCA with `|rho(t_ca)| <= d`. Let `t_s` be the grid time nearest to `t_ca`, so `|t_s - t_ca| <= h`. Then:

```
|rho(t_s)| <= |rho(t_ca)| + integral of |rho'(u)| du over [t_ca, t_s]
           <= d + |v_s| * h + 0.5 * A_REL_MAX * h^2
```
where `v_s = rho'(t_s)` is the relative velocity at the sample. Therefore:

- **Global screening radius** (used for the KD-tree query):
  `R = d + V_MAX * h + 0.5 * A_REL_MAX * h^2 + PAD_KM`
- **Pair-specific bound** (applied to each candidate pair after the KD-tree, using that pair's own relative speed):
  keep the pair at step `k` only if `dist_k <= d + |v_rel_k| * h + 0.5 * A_REL_MAX * h^2 + PAD_KM`

The pair-specific bound removes most candidates (slow relative motion means a much smaller bound), which is essential for performance.

### 5.3 Per-step screening
For each step `k`:
1. Get positions of **valid** objects only (propagation error code 0 and all-finite position/velocity). **NaNs must never reach the KD-tree.**
2. Build `cKDTree` on valid positions; call `query_pairs(r=R, output_type="ndarray")`. This returns index pairs with `i < j` (local indices); map back to global object indices.
3. For each pair compute `dist_k`, `v_rel_k`, apply the pair-specific bound, and the co-orbit filter `|v_rel_k| >= min_rel_speed` (default **0.05 km/s**; set 0 to disable).

### 5.4 Local minima over time (streaming, chunk-safe)
A pair gets a **candidate event** at step `k` if its sampled distance has a local minimum there:
`dist[k] < dist[k-1]` and `dist[k] <= dist[k+1]`, where a neighbor that is absent from the candidate list (pair not within bounds or object invalid at that step) counts as `+infinity`.

Chunking rule: time is processed in blocks of steps. Each block is computed with **one halo step on each side** (except at the global start/end, where the missing neighbor counts as `+infinity`). A block only **reports** minima for the steps it owns. This guarantees no event is dropped or duplicated at chunk boundaries.

Implementation hint: encode pairs as `key = i * N + j` in `int64`, sort rows by `(key, k)`, and use shifted arrays to compare with neighbors, treating a neighbor as present only if its `k` differs by exactly 1.

### 5.5 Refinement
For each candidate `(i, j, k)`:
1. Window = `[t_k - step_s, t_k + step_s]` clipped to `[0, horizon_s]`.
2. Minimize squared distance `f(tau) = |r_i(tau) - r_j(tau)|^2` using `minimize_scalar(method="bounded", options={"xatol": 1e-3})` (seconds), calling the scalar `Satrec.sgp4(jd, fr)` for both objects. Abort the candidate if either returns a nonzero error code.
3. Result: `tca_s`, `miss_km`, `rel_speed_kms`, relative position in RTN of object A (smaller NORAD ID) at TCA.
4. Keep only events with `miss_km <= d` and `rel_speed_kms >= min_rel_speed`.
5. **Dedupe:** for the same pair, merge events whose TCAs are within `step_s` of each other (keep the smaller miss distance).

### 5.6 RTN frame
With primary `A` state `(r, v)`: `R = r/|r|`, `N = (r x v)/|r x v|`, `T = N x R`. Components of `(r_B - r_A)` along `R`, `T`, `N` are radial, in-track, cross-track.

### 5.7 Illustrative probability of collision
At TCA, the miss vector lies in the plane perpendicular to the relative velocity. Assume an isotropic Gaussian with combined standard deviation `sigma_km` and a combined hard-body radius `hbr_km`. With `d = miss_km`:

```
Pc = scipy.stats.ncx2.cdf((hbr_km / sigma_km)**2, df=2, nc=(d / sigma_km)**2)
```
Defaults: `sigma_km = 1.0`, `hbr_km = 0.01`. State clearly in the output and docs that this is **illustrative only**.

---

## 6. Phases

### Phase 0: Project setup

**Steps**
1. Check prerequisites: `python3 --version` (must be 3.10 or newer), `git --version`.
2. Create the structure:
   ```bash
   mkdir -p src/conjunction tests/fixtures benchmarks docs data/cache outputs
   touch src/conjunction/__init__.py
   ```
3. Create `pyproject.toml` with exactly this content:
   ```toml
   [build-system]
   requires = ["setuptools>=68"]
   build-backend = "setuptools.build_meta"

   [project]
   name = "conjunction"
   version = "0.1.0"
   description = "Satellite and debris conjunction screening with spatial indexing"
   requires-python = ">=3.10"
   dependencies = [
     "numpy>=1.24",
     "scipy>=1.10",
     "sgp4>=2.22",
     "pandas>=2.0",
     "requests>=2.31",
   ]

   [project.optional-dependencies]
   dev = ["pytest>=7", "ruff"]
   viz = ["plotly>=5.18"]

   [project.scripts]
   conjunction = "conjunction.cli:main"

   [tool.setuptools.packages.find]
   where = ["src"]

   [tool.pytest.ini_options]
   testpaths = ["tests"]
   ```
4. Create `.gitignore` containing: `.venv/`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `.ruff_cache/`, `data/cache/`, `outputs/`, `.DS_Store`.
5. Create the environment and install:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
   python -m pip install -U pip
   pip install -e ".[dev,viz]"
   ```
6. Create `tests/test_smoke.py` that imports `conjunction`, `numpy`, `scipy`, `sgp4`, `pandas`, `requests` and asserts the import succeeds.
7. Introspect and record in `docs/NOTES.md` the installed versions and confirm these exist: `sgp4.api.Satrec`, `sgp4.api.SatrecArray`, `sgp4.api.jday`, `sgp4.omm.parse_csv`, `sgp4.omm.initialize`, `Satrec.jdsatepoch`, `Satrec.jdsatepochF`, `scipy.spatial.cKDTree.query_pairs`. If any is missing, note the substitute.
8. `git add -A && git commit -m "Phase 0: project setup"`.

**Acceptance**
```bash
pytest -q
python -c "from sgp4.api import SatrecArray, Satrec, jday; from sgp4 import omm; from scipy.spatial import cKDTree; print('ok')"
```
Both succeed.

---

### Phase 1: Catalog ingestion (`catalog.py`)

**Data source:** `https://celestrak.org/NORAD/elements/gp.php?GROUP=<group>&FORMAT=csv`

Groups to support (verify each name still works by fetching it; the current list is on CelesTrak's "Current GP Element Sets" page): `active`, `cosmos-2251-debris`, `iridium-33-debris`, `fengyun-1c-debris`, `cosmos-1408-debris`. Together these give a catalog of well over ten thousand objects, enough to make the search non-trivial.

**Steps**
1. `fetch_group(group, cache_dir, max_age_hours=2.0) -> Path`:
   - If a cached file for the group exists and is younger than `max_age_hours`, return it **without any network call**. CelesTrak updates data only every few hours and blocks clients that download too often.
   - Otherwise download with `requests.get(url, timeout=30, headers={"User-Agent": "conjunction-predictor/0.1 (portfolio project)"})`, call `raise_for_status()`.
   - **Validate the body:** CelesTrak returns plain-text error messages with HTTP 200 for bad queries. Require the first line to start with `OBJECT_NAME,OBJECT_ID,EPOCH`; otherwise raise a clear error that includes the first 200 characters of the response and do **not** overwrite the cache.
   - Write atomically (write to a temp file, then rename).
2. `load_catalog(paths) -> pandas.DataFrame`: read all CSVs, concatenate, **deduplicate on `NORAD_CAT_ID` keeping the row with the newest `EPOCH`**, parse `EPOCH` as UTC datetimes, reset the index. The row order of this DataFrame defines the global object index used everywhere else.
3. `build_satrecs(df) -> list[Satrec]`: for each row create `Satrec()` and call `omm.initialize(sat, fields)` where `fields` is the row's dict of **strings** as produced by `omm.parse_csv`. Simplest correct approach: keep the raw `omm.parse_csv` dicts alongside the DataFrame and initialize from those. Objects that fail to initialize are dropped **with a logged count**, and the DataFrame and satrec list must stay index-aligned.
4. Add `python -m conjunction.catalog --group active` that prints object count and the min/median/max epoch age in days.
5. Create `tests/fixtures/sample_gp.csv`: download once (via your own `fetch_group`), then keep a small subset of about 40 rows, including the ISS (`NORAD_CAT_ID` 25544) and several debris objects from the Cosmos 2251 / Iridium 33 groups. Commit it.

**Tests (`tests/test_catalog.py`, offline)**
- Loads the fixture; NORAD IDs unique; length matches expectation.
- Loading the same file twice yields no duplicates.
- `build_satrecs` count equals DataFrame length; every `satrec.error == 0`.
- `fetch_group` with a mocked `requests.get`: (a) good body is cached, (b) error body raises and does not overwrite the cache, (c) a fresh cache triggers **zero** calls.

**Acceptance:** `pytest -q tests/test_catalog.py` passes, and `python -m conjunction.catalog --group active` prints a plausible count (thousands) and epoch ages.

---

### Phase 2: Time grid and propagation (`timegrid.py`, `propagate.py`)

**Steps**
1. `TimeGrid` frozen dataclass: `start: datetime` (tz-aware UTC), `step_s: float`, `n_steps: int`. Derive `jd0, fr0` once with `sgp4.api.jday(y, m, d, H, M, S)` (seconds as float, including microseconds). Methods:
   - `offsets_s(k0, k1) -> np.ndarray` (float64 seconds from start).
   - `jd_fr(k0, k1) -> (jd, fr)`: `jd = np.full(n, jd0)`, `fr = fr0 + offsets/86400.0`.
   - `datetime_at(offset_s) -> datetime` (UTC).
   - `from_horizon(start, horizon_s, step_s)` computing `K = floor(horizon_s/step_s) + 1`.
2. `propagate_block(sat_array, grid, k0, k1) -> (pos, vel, valid)` using `SatrecArray.sgp4(jd, fr)`:
   - `pos`, `vel` shape `(N, T, 3)` float64 (km, km/s), `valid` shape `(N, T)` bool.
   - `valid = (err == 0) & isfinite(pos).all(-1) & isfinite(vel).all(-1)`. Set invalid positions/velocities to `NaN` explicitly so they can never be mistaken for real data.
3. Memory guard: choose block length so `N * T * 3 * 8 * 2` bytes stays under a configurable budget (default 1.5 GB), minimum 8 steps per block.
4. Never use `float32` for positions.

**Tests (`tests/test_propagate.py`)**
- ISS at its epoch: altitude between 300 and 500 km, speed between 7.5 and 7.8 km/s.
- For all fixture objects in LEO at epoch: radius >= 6378 km.
- **Block consistency:** propagating steps 0..9 in one block equals two blocks (0..4, 5..9) exactly.
- **Scalar vs array:** `Satrec.sgp4` for one object/time equals the array result within 1e-9 km.
- Validity-mask helper marks nonzero error codes and NaNs as invalid (unit-test with synthetic arrays).
- `TimeGrid.jd_fr` offsets agree with `datetime_at` to within 1 microsecond.

**Acceptance:** tests pass; a short script propagating the whole `active` catalog for 10 steps reports no crash and a count of invalid entries.

---

### Phase 3: Brute-force oracle (`bruteforce.py`)

Purpose: an independent, obviously correct (slow) implementation used to prove the fast one doesn't miss events.

**Steps**
1. `brute_force_events(satrecs, grid, threshold_km, min_rel_speed_kms) -> list[Encounter]`:
   - For every step, compute **all-pairs** distances for all valid objects (`scipy.spatial.distance.pdist`, condensed form). Keep a rolling window of 3 steps.
   - Flag pairs where the middle step is a local minimum (`d_cur < d_prev` and `d_cur <= d_next`) and `d_cur <= threshold_km + V_MAX * step_s` (loose, intentionally simpler than the production bound).
   - Refine each flagged pair with the shared refinement function (Phase 5; for now write the interface and a simple placeholder, finalize after Phase 5), then apply `miss <= threshold` and the speed filter.
2. Intended use: N up to about 500, fine step (1 s), short horizon (1 to 2 hours).

**Acceptance:** module imports, and a quick test with 3 synthetic linear-motion objects (use a small fake "state provider" interface, or arrays directly) returns the analytically known event. Full real-data comparison happens in Phase 7.

> Note: Phase 3 and Phase 5 share the refine function. Build Phase 3's scanning logic now, and finish wiring it after Phase 5. Commit both when Phase 5 completes.

---

### Phase 4: Spatial-index screening (`screening.py`)

**Steps**
1. `ScreenParams` frozen dataclass: `threshold_km`, `step_s`, `v_max_kms=20.0`, `a_rel_max_kms2=0.02`, `pad_km=2.0`, `min_rel_speed_kms=0.05`. Properties: `h_s`, `screening_radius_km` (Section 5.2), and a function `pair_bound_km(v_rel)`.
2. `candidates_at_step(pos_k, vel_k, valid_k, params) -> (i, j, dist, vrel)` implementing Section 5.3 exactly. If fewer than 2 valid objects, return empty arrays with the right dtypes.
3. `screen_block(pos, vel, valid, params, own_lo, own_hi) -> structured array/DataFrame (i, j, k_local, dist_km)` implementing Section 5.4. The caller supplies `pos/vel/valid` for the block **including halo steps**; only minima at steps in `[own_lo, own_hi)` are returned.
4. Keep this module free of SGP4 so it can be tested with synthetic motion.

**Tests (`tests/test_screening.py`, synthetic straight-line motion)**
- Known encounter: A at origin moving along +x at 7 km/s, B moving along -x at 8 km/s offset by `m` km in y; sample times such that the TCA falls **exactly midway between two samples** (worst case). With `m = threshold - 0.01`, the event **is found**; with `m = threshold + 5` it is not reported after refinement-level filtering (screening may report it; assert only that the found-set is a superset of the true-set).
- Slow co-moving pair (relative speed 0.001 km/s, 1 km apart) is excluded by the co-orbit filter; with `min_rel_speed=0` it is included.
- An object with NaN rows at some steps does not crash and produces no candidates involving invalid steps.
- **Chunk invariance:** the full set of `(i, j, k_global)` minima is identical for block sizes 7, 50, and "all at once", including an event placed exactly on a block boundary (found once, not twice).
- No self-pairs, `i < j` always, no duplicate `(i, j, k)` rows.

**Acceptance:** `pytest -q tests/test_screening.py` passes.

---

### Phase 5: Refinement, RTN, filters (`refine.py`, `filters.py`)

**Steps**
1. `Encounter` frozen dataclass: `i, j` (global indices, `i < j`), `norad_a, norad_b`, `name_a, name_b`, `tca_offset_s`, `tca_utc`, `miss_km`, `rel_speed_kms`, `radial_km, intrack_km, crosstrack_km`, `alt_a_km, alt_b_km`, `epoch_age_a_days, epoch_age_b_days`, `pc: float | None`.
2. `refine_pair(sat_i, sat_j, grid, t_center_s, horizon_s, step_s) -> RefinedState | None` implementing Section 5.5 and 5.6. Return `None` if propagation fails or the minimum lies outside the horizon.
3. A state-provider abstraction so refinement can run on synthetic motion in tests: `refine_pair` accepts a callable `state_fn(obj_index, t_offset_s) -> (r, v) | None`. The SGP4-backed implementation wraps `Satrec.sgp4`.
4. `filters.py`:
   - `dedupe_events(events, step_s)`: merge same-pair events whose TCAs differ by less than `step_s`.
   - Epoch-age computation: `abs(tca_jd - (sat.jdsatepoch + sat.jdsatepochF))` in days. (If `jdsatepochF` is absent in the installed version, use `jdsatepoch` alone and note this.)
5. Finish wiring Phase 3 (`brute_force_events`) to this function.

**Tests (`tests/test_refine.py`)**
- Synthetic linear motion with an analytic TCA and miss distance: refined TCA within 1e-3 s and miss within 1e-6 km.
- RTN: for a circular synthetic orbit, an object placed directly above the primary has `radial > 0`, `intrack ~ 0`, `crosstrack ~ 0`.
- Pair ordering: output always has `norad_a < norad_b`.
- Dedupe: two events 5 s apart (step 10 s) merge to the smaller miss distance; events 100 s apart do not.
- Failure path: a state provider returning `None` yields `None`, no exception.

**Acceptance:** tests pass.

---

### Phase 6: Pipeline and CLI (`pipeline.py`, `cli.py`)

**Steps**
1. `run_screening(satrecs, catalog_df, grid, params, block_steps=None, workers=1) -> list[Encounter]`:
   - Build `SatrecArray` once.
   - Loop over blocks (with halo steps per Section 5.4), calling `propagate_block`, `screen_block`, mapping local to global step indices.
   - Collect candidates, refine each, filter by threshold and speed, dedupe, sort by `miss_km` ascending.
   - Record stage timings (propagation, screening, refinement) and counts (objects, steps, candidates, events) in a `RunStats` object.
2. CLI via `argparse` with subcommands:
   - `conjunction fetch --group active --group cosmos-2251-debris ...`
   - `conjunction run --group ... [--csv path ...] [--start 2026-12-12T00:00:00Z] [--hours 24] [--step 10] [--threshold 5.0] [--min-rel-speed 0.05] [--max-epoch-age-days 30] [--pc] [--sigma-km 1.0] [--hbr-m 10] [--out outputs/events.csv] [--workers 1]`
   - `conjunction plot --events outputs/events.csv --rank 1 --out outputs/event1.html` (Phase 10)
   - Default `--start` is the current time in UTC, truncated to the second.
   - `--max-epoch-age-days` drops objects whose element epoch is older than that **relative to the start time**; report how many were dropped.
3. Output CSV columns (in this order): `event_id, norad_a, name_a, norad_b, name_b, tca_utc, miss_km, rel_speed_kms, radial_km, intrack_km, crosstrack_km, alt_a_km, alt_b_km, epoch_age_a_days, epoch_age_b_days, pc`. `tca_utc` is ISO 8601 ending in `Z`. `pc` is blank unless `--pc` is given.
4. Print a summary table of the top 10 events and the `RunStats`.

**Tests (`tests/test_pipeline.py`, fixture data only)**
- End-to-end run on the fixture for 2 hours with a large threshold (e.g. 200 km) completes and returns sorted events.
- CSV has exactly the specified columns and parses back with pandas.
- Same inputs run twice give identical output (determinism).
- Block size does not change the result (compare `block_steps` of 10 vs 1000).

**Acceptance**
```bash
pytest -q
conjunction run --csv tests/fixtures/sample_gp.csv --hours 2 --step 10 --threshold 200 --out outputs/fixture_events.csv
conjunction run --group active --hours 6 --step 10 --threshold 5 --out outputs/events_6h.csv
```
Both CLI runs finish and print a summary (the second needs internet).

---

### Phase 7: Validation (the credibility phase)

**7a. Brute-force equivalence (mandatory)**
1. Write `tests/test_equivalence.py` (marked `@pytest.mark.slow`; register the marker in `pyproject.toml`).
2. Use a dense subset from the committed fixture or a second committed fixture of about 300 debris objects (e.g. from the Cosmos 2251 / Iridium 33 groups) and a window of 1 to 2 hours. Pick a threshold (e.g. 20 to 50 km) that produces at least 5 events.
3. Run the **fast pipeline at step 10 s** and the **oracle at step 1 s**.
4. Assert: every oracle event has a matching fast-pipeline event (same pair, TCA within 0.5 s, miss within 0.01 km), **and vice versa**. Recall must be **100%**. If it is not, do not loosen tolerances: investigate (a bug, or `PAD_KM` too small) and report.

**7b. Independent catalog comparison (strongly recommended)**
- CelesTrak publishes SOCRATES conjunction reports. Check that the service is still available. Fetch a current report, then run this tool on the same time window with the same groups and compare: which of SOCRATES's top events were found, differences in TCA and miss distance.
- Differences are expected (different element-set snapshot, slightly different object set). **Report the real overlap honestly** in `docs/VALIDATION.md`. Do not tune parameters to force agreement.

**7c. Optional historical check:** the 2009 Iridium 33 / Cosmos 2251 collision (10 Feb 2009, about 16:56 UTC, roughly 790 km altitude). This needs historical element sets from Space-Track (free account, follow their API usage policy, never commit credentials; read them from `SPACETRACK_USER` / `SPACETRACK_PASS` environment variables). Show that a pre-collision element set already puts the pair at a very small predicted miss distance.

**Acceptance:** `pytest -q -m slow` passes (7a), and `docs/VALIDATION.md` exists with real, measured results.

---

### Phase 8: Illustrative collision probability (`probability.py`)

**Steps**
1. `pc_isotropic(miss_km, sigma_km, hbr_km) -> float` using the formula in Section 5.7.
2. Wire `--pc` into the pipeline; fill `pc` in each `Encounter`.
3. Document assumptions prominently in the CLI help, the CSV header comment (or docs), and `docs/ALGORITHM.md`.

**Tests**
- `pc_isotropic` is in `[0, 1]`, decreases as miss distance grows, and increases with hard-body radius.
- Matches the small-radius approximation `(R^2 / (2 sigma^2)) * exp(-d^2 / (2 sigma^2))` within 1% when `R / sigma <= 0.01`.
- Matches a Monte Carlo estimate (fixed seed, 2 million samples, `sigma=1`, `R=0.5`, `d=1`) within 3 standard errors.
- At `d = 0` it equals `1 - exp(-R^2 / (2 sigma^2))`.

**Acceptance:** tests pass.

---

### Phase 9: Performance (`filters.py`, `pipeline.py`, `benchmarks/bench.py`)

Do these in order and **measure before and after each one**.

1. **Benchmark harness** (`benchmarks/bench.py`): for `N` in a ladder (e.g. 500, 1000, 2000, 4000, then the full catalog), measure wall-clock time per stage for the KD-tree pipeline vs the brute-force oracle's all-pairs screening on the same grid. Print a table and write `docs/BENCHMARKS.md` including the machine (CPU model, cores, RAM, OS, Python/numpy/scipy/sgp4 versions). **Only measured numbers.**
2. **Step-size sweep:** run steps of 5, 10, 20, 30 s on the same data. Larger steps mean fewer propagations but a larger radius `R` (more candidates, roughly cubic growth). Record the timing split and pick the best default. Confirm event sets are identical across step sizes (they must be, per Section 5.2).
3. **Apogee/perigee filter** (`filters.py`): from `MEAN_MOTION` (rev/day) and `ECCENTRICITY`, compute `a = (mu / n^2)^(1/3)` with `mu = 398600.4418 km^3/s^2` and `n` in rad/s; `perigee_r = a(1-e)`, `apogee_r = a(1+e)`. Reject a pair if `perigee_j - apogee_i > d + AP_PAD_KM` or `perigee_i - apogee_j > d + AP_PAD_KM`, with `AP_PAD_KM = 30` by default (covers differences between mean and osculating radius). Apply it **vectorized to the candidate pairs** (not as a precomputed N x N matrix). Re-run Phase 7a: recall must remain 100%. If it drops, increase `AP_PAD_KM`.
4. **Multiprocessing across time blocks:** use `concurrent.futures.ProcessPoolExecutor` with the `spawn` start method. Do **not** pickle `Satrec` objects; each worker rebuilds its `SatrecArray` from the catalog's raw OMM dicts. Blocks carry halo steps, so results are identical for any worker count.
5. **Profile** (`cProfile` or `py-spy`) and optimize only what the profile shows. Optional: `numba` for hot loops (add as an optional extra, never required).
6. **Regression checks:** event sets identical for `workers=1` vs `workers=N`, filter on vs off, any block size. Add these as tests.

**Acceptance:** `docs/BENCHMARKS.md` contains measured tables; all regression tests and the Phase 7a test pass.

---

### Phase 10: Visualization (`viz.py`)

**Steps**
1. `plot_event(event, grid, satrecs, window_s=600, out_path)` writes a **self-contained HTML** file with Plotly containing:
   - 3D view (TEME, km): a static Earth sphere (radius 6378.137 km), both trajectories from `tca - window_s` to `tca + window_s` sampled every 1 s, a marker at TCA positions, and a legend with names/NORAD IDs.
   - A second panel: separation distance vs time over the same window, with a vertical line at TCA.
   - A title with miss distance, relative speed, and TCA UTC.
2. `conjunction plot --events <csv> --rank N --out <html>` reconstructs the event from the CSV (re-propagating from the catalog) and plots it.
3. Add `conjunction plot-all --events <csv> --top 10 --outdir outputs/plots` (optional).

**Tests:** plotting writes a non-empty HTML file for a fixture event; the plotted minimum separation equals `miss_km` within 0.01 km.

**Acceptance:** open one generated HTML in a browser and visually confirm the two paths cross near the marked TCA.

---

### Phase 11: Polish for the portfolio

1. `git mv README.md docs/SPEC.md`, then write a **new `README.md`** with: one-paragraph pitch, a screenshot/GIF of a plot, install and usage (exact commands), how it works (diagram of the pipeline stages), the correctness argument (Section 5.2 in plain language), validation results, **measured** benchmark highlights, limitations and disclaimer, and future work.
2. Write `docs/ALGORITHM.md` (derivations, constants, why each choice is safe).
3. Add `LICENSE` (MIT) and credit data sources (CelesTrak; Space-Track if used).
4. Add `.github/workflows/ci.yml`: Python 3.10, 3.11, 3.12; `pip install -e ".[dev]"`; `ruff check .`; `pytest -q` (excluding network and slow-marked tests unless fast enough).
5. Run `ruff check .` and fix issues. Make sure a fresh clone installs and passes tests following only the README.
6. Write a short blog-style post in `docs/WRITEUP.md` about one real problem you hit (e.g. a missed event caused by a boundary bug, or the candidate explosion before the pair-specific bound) and how you fixed it.

**Acceptance:** fresh clone to green tests using only README commands.

---

### Phase 12: Stretch goals (only if the user asks)

- Implement SGP4 yourself and validate against the `sgp4` package to sub-meter agreement over several days, then swap it in as an alternate backend.
- Full catalog via Space-Track (credentials via environment variables, respect the API rate rules).
- GPU propagation and neighbor search (CuPy/Numba CUDA).
- A live web app: 3D globe of all objects with conjunction list.
- Realistic covariance handling (RTN-aligned anisotropic uncertainty) and 2D Foster-style Pc integration.
- Maneuver what-if: apply a small delta-v to one object and show how miss distance changes.

---

## 7. Pitfalls checklist (verify before declaring any phase done)

- [ ] Duplicate NORAD IDs removed before building the index (the same object appears in several CelesTrak groups).
- [ ] CelesTrak error text (HTTP 200 with a message) is detected, never parsed as data or cached.
- [ ] Cache honored: no repeated downloads within 2 hours.
- [ ] Using CSV/OMM, not 3-line TLE files, so large catalog numbers work.
- [ ] Propagation errors (nonzero code) and non-finite values masked; **no NaN ever enters `cKDTree`**.
- [ ] Positions kept in `float64`.
- [ ] Time handled as `jd` + `fr` pair (not a single float) for precision.
- [ ] All datetimes tz-aware UTC; `Z` suffix in outputs.
- [ ] KD-tree radius uses Section 5.2's formula, not a hand-picked number.
- [ ] Halo steps used at every internal block boundary; edge handling at the global start/end.
- [ ] Pairs ordered `i < j` and by NORAD ID in outputs; self-pairs impossible.
- [ ] Co-orbiting objects (ISS plus docked vehicles, freshly launched clusters) are handled by the relative-speed filter and counted in the summary, not silently dropped.
- [ ] Refinement minimum must lie inside the horizon; events outside are discarded.
- [ ] Elements far from their epoch are less accurate: epoch age reported per event, and `--max-epoch-age-days` available.
- [ ] No test uses the network; no secrets in git; `data/cache/` and `outputs/` ignored.
- [ ] Every number in docs is measured or derived, never made up.

---

## 8. Definition of done

- `pytest -q` and `pytest -q -m slow` both pass.
- `conjunction run --group active --group cosmos-2251-debris --group iridium-33-debris --group fengyun-1c-debris --group cosmos-1408-debris --hours 24 --step 10 --threshold 5` completes, writes `outputs/events.csv`, and prints stats.
- Brute-force equivalence shows 100% recall.
- `docs/VALIDATION.md` and `docs/BENCHMARKS.md` contain real measurements.
- At least one generated interactive plot opens correctly.
- New `README.md` is written and CI is green.

---

## 9. Disclaimer and credits

This project is for education and portfolio purposes. Results are derived from public general-perturbations element sets and a simplified uncertainty model, and **must not** be used for real collision-avoidance decisions. Orbit data courtesy of CelesTrak (celestrak.org) and, optionally, Space-Track (space-track.org). Propagation by the `sgp4` Python package by Brandon Rhodes.
