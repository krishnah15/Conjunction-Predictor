# Validation

All numbers below were measured on this machine (AMD Ryzen 5 5500U, 6 cores / 12 threads, 15.3 GB RAM, Windows 11, Python 3.11.9, numpy 2.4.6, scipy 1.17.1, sgp4 2.27). Nothing here is estimated.

## 7a. Brute-force equivalence (mandatory)

**Question:** does the fast KD-tree pipeline miss any conjunction that an exhaustive all-pairs search finds, or report any that it does not?

**Setup** (`tests/test_equivalence.py`, run with `pytest -m slow`)
- **Objects:** `tests/fixtures/debris_300.csv`, 300 real debris objects downloaded from CelesTrak on 2026-12-11. These are all 108 objects of the `iridium-33-debris` group plus 192 of the `cosmos-2251-debris` group, taken at an even stride by NORAD ID. Both parent bodies are included. Every line is byte-identical to the download.
- **Window:** 2026-12-11 06:00:00 UTC + 2 h. **Threshold:** 30 km. **Minimum relative speed:** 0.05 km/s.
- **Fast pipeline:** 10 s step, default bounds (`V_MAX` 20 km/s, `A_REL_MAX` 0.02 km/s^2, `PAD` 2 km).
- **Oracle:** `brute_force_events`, which computes all 44,850 pairwise distances at every 1 s step and refines each sampled local minimum with the same refinement function.
- **Matching rule:** same pair, TCA within 0.5 s, and miss distance within 0.01 km. Matching is one-to-one and is checked in both directions.

**Result:** 28 oracle events and 28 fast-pipeline events. **Recall 100% and precision 100%**: every oracle event has a match, and every fast event has a match. The test suite runs in about 10 s.

**Step-size sweep** (same data and oracle; the fast pipeline only changes its step):

| Fast step | Fast events | Missed oracle events | Extra events | Max \|ΔTCA\| | Max \|Δmiss\| | Candidates refined |
|---|---|---|---|---|---|---|
| 5 s | 28 | 0 | 0 | 1.6e-05 s | 5.3e-10 km | 121 |
| 10 s | 28 | 0 | 0 | 8.8e-05 s | 6.1e-09 km | 246 |
| 20 s | 28 | 0 | 0 | 1.9e-04 s | 4.6e-07 km | 593 |
| 30 s | 28 | 0 | 0 | 2.0e-04 s | 4.6e-07 km | 968 |

The event sets are identical across step sizes, as Section 5.2 of the spec requires. Larger steps refine more candidates because the screening radius grows.

**Can this test fail?** As a deliberate negative control, the fast pipeline was rerun with an undersized radius (`V_MAX` = 2 km/s, `PAD` = 0, 10 s step). It then found only 15 of the 28 events and **missed 13**. The equivalence test detects missed events.

**Earlier check (Phase 6):** on `tests/fixtures/sample_gp.csv` (start 2026-12-11 00:00 UTC, 2 h, 200 km), the fast pipeline (10 s) and the oracle (1 s) also gave identical sets of 28 events.

## 7b. Independent comparison with CelesTrak SOCRATES Plus (strongly recommended)

**Summary.** We took the 148 SOCRATES events in a 24-hour window (from a query of its 999 fastest conjunctions). Of these, 26 involve two objects that are both in our 5-group catalog. With our newer element sets:
- **17 are predicted within 5 km** (65%);
- **7 are predicted at 5.7 to 12.5 km** (the same encounter, but just beyond the threshold);
- **2 are not predicted at all.** For those 2, an independent 0.1 s scan finds the pairs no closer than 73.7 km and 118 km.

For the 24 matched events:
- TCA agrees within 7.7 s (median 2.7 s);
- miss distance agrees with a median absolute difference of 1.2 km;
- relative speed agrees within 0.0006 km/s.

The remaining 122 events involve objects outside our 5 groups. These differences are explained by the newer element-set snapshot, not by missed detections, as detailed below.

**The service is available (checked 2026-12-11).** SOCRATES Plus is published at <https://celestrak.org/SOCRATES/>. Its documented query interface, `table-socrates.php`, returns an HTML table of up to 1,000 rows. The methodology page describes the run:
- STK/CAT with SGP4 (STK 12.2), a 5 km threshold, and a 7-day interval;
- all active payloads screened against the full public GP catalog, including analyst objects;
- docked objects and constellations are handled as groups.

**Report fetched on 2026-12-11** (cached locally, not committed):
- Data current as of 2026-12-10 00:13:59 UTC; computation interval 2026-12-10 00:00 to 2026-12-17 00:00 UTC.
- 16,926 primaries and 32,997 secondaries, giving 195,350 conjunctions; 13 objects had SGP4 propagation errors.

**Differences expected by construction**
- **Element-set snapshot:** SOCRATES used data as of 2026-12-10 00:14 UTC; our catalog was downloaded on 2026-12-11.
- **Object set:** SOCRATES screens payloads against the full catalog (about 33,000 objects). We screen everything against everything, but only within our 5 groups (19,643 objects).
- **Pairs we include that SOCRATES does not:** we screen debris against debris and intra-constellation pairs (for example Starlink against Starlink).
- **Co-orbiting pairs:** our co-orbit filter removes pairs slower than 0.05 km/s relative to each other.

**Finding 1: the top of the minimum-range list is all docked objects.**
- We fetched the top 999 events ordered by minimum range (`ORDER=MINRANGE&MAX=999`). **All 999** have a minimum range of 5 m or less and a relative speed below 0.05 km/s. They are modules and vehicles docked to the ISS and to China's space station (for example CSS (WENTIAN) with SHENZHOU-24), repeated every orbit for the 7 days.
- In the comparison window 2026-12-12 00:00 to 2026-12-13 00:00 UTC, all 156 of these events are classified `co_orbit`. Our co-orbit filter excludes them by design, and our pipeline counts such pairs in `n_slow_pairs_screened_out`.
- That query therefore says nothing about crossing conjunctions, which are the events this tool targets.

**Finding 2: comparison on real crossing conjunctions (`ORDER=RELSPEED&MAX=999`).**

The report was fetched once on 2026-12-11, about an hour after the first fetch, because CelesTrak had reset the connection after our earlier exploratory requests. It holds 999 events with relative speeds of 15.24 to 16.97 km/s and TCAs from 2026-12-10 00:17 to 2026-12-16 23:57 UTC. This is a sample biased toward the fastest encounters, not a random one.

The command (our GP data comes from the 2026-12-11 cache):

```powershell
python -m conjunction.socrates --start 2026-12-12T00:00:00Z --hours 24 --order RELSPEED --max-age-hours 1000
```

**Window 2026-12-12 00:00 to 2026-12-13 00:00 UTC: 148 SOCRATES events.**

| Status | Events | Meaning |
|---|---|---|
| `not_in_catalog` | 122 | At least one object is outside our 5 groups. There are 41 such objects, mostly rocket bodies and debris of other breakups and old payloads (e.g. COSMOS 1975, COSMOS 1953, SL-14). |
| `found` | 17 | Same pair, our miss at most 5 km (our misses: 0.39 to 4.67 km) |
| `found_beyond_threshold` | 7 | Same encounter, but our miss is 5.72 to 12.46 km (SOCRATES: 2.42 to 4.94 km) |
| `not_found` | 2 | No event of that pair within 50 km near the SOCRATES TCA |
| `co_orbit`, `stale_elements` | 0 | |

**Comparable events (both objects in our catalog):** 26. Of these, 17 (65%) are reproduced within the 5 km threshold, and 24 (92%) are reproduced as the same encounter within 50 km.

**Agreement on the 24 matched encounters**
- **TCA:** |ΔTCA| median 2.74 s, maximum 7.72 s. Our TCA is later in 21 of the 24 (signed range -0.24 to +7.72 s).
- **Miss distance:** |Δmiss| median 1.18 km, 90th percentile 3.49 km, maximum 10.04 km. The signed median is +0.28 km (ours slightly larger).
- **Relative speed:** agrees within 0.0006 km/s. The encounter geometry is the same; what differs is the predicted along-track timing and positions.

**Why they differ: different element sets.** SOCRATES reports "days since epoch" with 3 decimals, which gives the epoch it used to about ±43 s. Comparing with our epochs for the 29 distinct objects in comparable events:
- only 4 (all debris) used the **same** element set in both;
- the other 25 had a **newer** element set in our snapshot, by 0.78 to 3.42 days.

**The 2 `not_found` events, checked independently.** Each pair was propagated every 0.1 s for ±30 minutes around the SOCRATES TCA. All states were valid. The closest approach was then refined.

| Pair | SOCRATES miss | Our closest approach | Element sets |
|---|---|---|---|
| KOSAR (61769) / STARLINK-38467 (101244) | 2.205 km | 73.66 km at +37.4 s | Both newer in ours (1.66 d and 1.72 d) |
| STARLINK-3109 (49143) / FENGYUN 1C DEB (31021) | 3.437 km | 118.00 km at +73.6 s | **Same** debris element set; Starlink newer by 1.42 d |

In the second case the debris element set is identical, so the whole disagreement comes from the Starlink's newer element set. That is consistent with a maneuver after SOCRATES's data cut-off, but this data cannot prove one. Neither case is a detection failure of our pipeline: our own data places the pairs far beyond the threshold.

**Largest matched difference:** ALICE (39467) / STARLINK-35619 (66256). SOCRATES gives 2.42 km; we give 12.46 km, with TCA 7.7 s later. Both element sets are newer in ours (by 1.46 d and 0.98 d).

**Not tested by this comparison**
- Our events that SOCRATES does not list. SOCRATES screens payloads against the full catalog and excludes intra-constellation pairs, while we screen everything against everything within our 5 groups. A like-for-like check in that direction would need the same object set and the same element-set snapshot.
- Accuracy against truth. Both tools use the same kind of public GP data, whose errors are of the order of kilometres. Agreement shows consistency, not correctness of either prediction.

No parameters were changed to improve agreement. Everything ran with the defaults: 10 s step, 5 km threshold, 0.05 km/s co-orbit filter, 30-day epoch filter.

**Method (`src/conjunction/socrates.py`)**
- **Selection:** SOCRATES events with TCA inside the window are classified as follows:
  - `not_in_catalog`: at least one object is not in our 5 groups;
  - `stale_elements`: an element set is older than 30 days at the start;
  - `co_orbit`: SOCRATES relative speed below 0.05 km/s;
  - otherwise, compared with our prediction.
- **Our run:** the pipeline runs only on the objects involved, with a 50 km threshold and otherwise default parameters. Every pipeline stage is pairwise, so the result for each pair is identical to a full-catalog run. The 50 km threshold makes our predicted miss *measured* when it is slightly above 5 km in our snapshot, instead of counting such an event as simply missing. Nothing is tuned to force agreement.
- **Match:** same pair, |ΔTCA| at most 300 s. The status is `found` if our miss is 5 km or less, `found_beyond_threshold` if it is larger, and `not_found` if there is no matching event within 50 km.

## 7c. Historical check (optional)

Not done. It requires historical element sets from Space-Track (a free account; credentials from `SPACETRACK_USER` and `SPACETRACK_PASS`, never committed).
