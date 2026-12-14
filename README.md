# Conjunction Predictor

A Python tool that downloads public satellite and debris orbit data from CelesTrak, propagates every object with SGP4, and finds the pairs that pass within a few kilometres of each other (conjunctions). Instead of comparing all pairs, it screens each time step with a KD-tree spatial index. A sampling bound guarantees that no close approach between samples is missed. It screens the 19,643 objects of CelesTrak's active-satellite and debris groups in about 14 s per simulated hour on a laptop, and it is validated against brute force and against CelesTrak's SOCRATES service.

> **Educational and portfolio project.** Results come from public element sets and a simplified uncertainty model. Do **not** use them for real collision-avoidance decisions.

![Interactive plot of a predicted conjunction: two debris trajectories crossing above the Earth, and their separation dropping to 1.119 km at closest approach](docs/images/event_plot.jpg)

## Install

Requires Python 3.10+ and git.

```bash
git clone https://github.com/krishnah15/Conjunction-Predictor.git
cd Conjunction-Predictor
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

Install and run the tests:

```bash
python -m pip install -U pip
pip install -e ".[dev,viz]"
pytest -q
```

If `pip` fails with `CERTIFICATE_VERIFY_FAILED` (an antivirus or proxy that inspects HTTPS), run `python -m pip install --use-feature=truststore -U pip` first. The tool itself uses the operating system's certificate store.

## Usage

**Try it offline** on the bundled sample of 300 real debris objects:

```bash
conjunction run --csv tests/fixtures/debris_300.csv --start 2026-12-11T06:00:00Z --hours 24 --threshold 5
conjunction plot --csv tests/fixtures/debris_300.csv --rank 1
```

This prints the 10 closest events and run statistics, writes `outputs/events.csv` (11 events), and writes `outputs/event1.html`, an interactive 3D plot like the one above.

**Screen the live catalog** (downloads are cached for 2 hours in `data/cache/`):

```bash
conjunction run --group active --group cosmos-2251-debris --group iridium-33-debris --group fengyun-1c-debris --group cosmos-1408-debris --hours 24 --threshold 5 --workers 4
conjunction plot-all --group active --group cosmos-2251-debris --group iridium-33-debris --group fengyun-1c-debris --group cosmos-1408-debris --top 10
```

Useful options for `run`:

| Option | Default | What it does |
|---|---|---|
| `--start` | now | Window start, ISO 8601 UTC, e.g. `2026-12-12T00:00:00Z` |
| `--hours` | 24 | Window length |
| `--threshold` | 5 | Report approaches closer than this (km) |
| `--step` | 20 | Sample spacing (s). Events do not depend on it; only speed does |
| `--min-rel-speed` | 0.05 | Ignore co-orbiting pairs slower than this (km/s); they are counted in the stats |
| `--max-epoch-age-days` | 30 | Drop objects whose elements are older than this |
| `--pc` | off | Add an **illustrative** collision probability (assumed 1 km sigma, 10 m radius) |
| `--sigma-rtn-km R T N` | none | With `--pc`: assume this radial / in-track / cross-track uncertainty (km) for each object instead, and integrate Foster's 2D Pc |
| `--workers` | 1 | Worker processes; worth it for large catalogs |

Run `conjunction run --help` for all options. The CSV columns include the pair, TCA (UTC), miss distance, relative speed, the RTN components of the miss vector, both altitudes and both element-set ages.

**Manoeuvre what-if:** what happens if one object of an event fires a small burn beforehand?

```bash
conjunction whatif --csv tests/fixtures/debris_300.csv --rank 1 --direction intrack --dv-mps 0.1 --lead-hours 6
```

This prints the new closest approach and writes `outputs/whatif1.html`, which plots the miss distance against burn size in each direction and against how early the burn happens. For event 1 of the sample, a 0.1 m/s in-track burn six hours early moves the miss from 1.119 km to 2.284 km. The same burn in the radial or cross-track direction changes it by less than 0.09 km. An in-track burn changes the orbital period, so its effect grows steadily with time, so an early burn can be much smaller than a late one. The burn is modelled as a two-body + J2 correction on top of SGP4 ([docs/ALGORITHM.md](docs/ALGORITHM.md)). It is illustrative, like the Pc.

## How it works

```mermaid
flowchart LR
  A[CelesTrak GP data] --> B[Catalog: dedupe by NORAD ID, init SGP4]
  B --> C[Propagate in time blocks]
  C --> D[KD-tree neighbour search per step]
  D --> E[Pair filters: speed bound, orbit shells, co-orbit]
  E --> F[Local minima of distance over time]
  F --> G[Refine TCA and miss distance]
  G --> H[Dedupe and write events.csv]
  H --> I[HTML plots]
```

**Why sampling cannot miss an event.** Objects are only checked every few seconds, so a fast close approach can happen between two samples. But two objects cannot drift apart faster than their relative speed allows. If they come within 5 km at some moment, then at the nearest sample (at most half a step away) they can be at most `5 km + speed × half-step + a small acceleration term` apart. The KD-tree searches that whole radius at every sample, so every real encounter shows up near its true time. A precise one-dimensional minimization then finds the exact time and distance. The derivation and the constants are in [docs/ALGORITHM.md](docs/ALGORITHM.md).

## Validation

Details are in [docs/VALIDATION.md](docs/VALIDATION.md).

- **Brute force:** on 300 real debris objects, an exhaustive all-pairs search with 1 s steps and the fast pipeline found the same 28 events (100% recall and precision) at every step from 5 to 30 s. TCAs agree to within 0.0002 s. As a negative control, a deliberately undersized search radius misses 13 of the 28.
- **CelesTrak SOCRATES:** over 24 h of SOCRATES's fastest conjunctions, 26 involved two objects in our catalog. We found 17 within 5 km and 24 as the same encounter. Matched TCAs agree to within 7.7 s (median 2.7 s), and relative speeds to within 0.0006 km/s. The differences trace back to element sets: 25 of the 29 objects involved had a newer one in our snapshot, by 0.8 to 3.4 days.

## Performance

Measured on an AMD Ryzen 5 5500U (6 cores) with 15 GB RAM and the 19,643-object catalog. Details are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Run | Time |
|---|---|
| 1 h window, 20 s step, 1 worker | 13.9 s |
| 6 h window, 20 s step, 1 worker | 86.0 s |
| 6 h window, 10 s step, 6 workers | 42.8 s |
| 24 h window, 10 s step, 6 workers (48,260 events within 5 km) | 122 s |
| Screening stage vs brute force, 4,000 objects | 17.8× faster |

A pre-check that proves when a candidate cannot come within the threshold cut the full-catalog 1 h run from 111 s to 16.5 s without changing a single result. [docs/WRITEUP.md](docs/WRITEUP.md) describes a filter that passed every test but still rested on a false assumption, and how measuring it caught the problem.

## Limitations

- **Orbit accuracy:** public GP elements with SGP4 are accurate to roughly kilometres, and accuracy degrades as elements age. Manoeuvres after the element epoch are unknown.
- **The collision probability is illustrative.** GP data has no covariance, so `--pc` assumes the uncertainty: isotropic by default, or per-axis RTN sigmas with `--sigma-rtn-km`. The result changes by orders of magnitude with that assumption, including which axis carries the error.
- **Catalog coverage:** the catalog is CelesTrak's active satellites plus four debris groups, not the full public catalog.
- **Speed bound:** the 20 km/s relative-speed bound covers realistic encounters (the fastest SOCRATES conjunction of the week was 17.0 km/s), but it is not a strict physical limit.

## Future work

- Real covariance (for example from CDMs) for the Foster Pc, in place of assumed sigmas.
- The full catalog via Space-Track.
- GPU propagation and neighbour search.
- A web globe of live conjunctions.

## Credits and licence

- **Orbit data:** courtesy of [CelesTrak](https://celestrak.org).
- **Propagation:** the [`sgp4`](https://pypi.org/project/sgp4/) package by Brandon Rhodes.
- **Plots:** use Plotly and the Montserrat font from Google Fonts.
- **Licence:** MIT, see [LICENSE](LICENSE).
