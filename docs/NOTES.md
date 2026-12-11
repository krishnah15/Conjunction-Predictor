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
