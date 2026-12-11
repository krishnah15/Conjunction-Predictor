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
