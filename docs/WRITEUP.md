# The filter that passed every test and was still wrong

*A short write-up of one real problem from building this conjunction screener.*

## The idea

Screening 19,643 objects for close approaches means repeatedly asking "which pairs are near each other right now?" A KD-tree answers that quickly. Even so, the spec for this project suggested a cheap extra filter based on orbit shape.

Every orbit has a lowest point (perigee) and a highest point (apogee). They can be computed from two numbers in the public element set, the mean motion and the eccentricity. If one object never gets lower than 700 km and the other never gets higher than 600 km, they cannot come within 5 km of each other. That pair can be dropped without propagating anything. The spec added a 30 km margin, because "mean" elements are smoothed and the real (osculating) radius wobbles around them.

I implemented it as specified: one vectorized comparison per candidate pair. Then I checked it against the evidence.

## Every test passed

- **Brute force:** the exhaustive all-pairs comparison on 300 real debris objects still found 28 of 28 events.
- **Filter on vs off:** a full-catalog run over 24 hours found the same 48,260 events either way.
- **Unit tests:** passed.

By the spec's own acceptance rule ("re-run the brute-force test; if recall drops, increase the pad"), the filter was done.

## Measuring the assumption instead of the outcome

Those tests measure *outcomes* on particular data. The filter rests on an *assumption*: no object's radius leaves its mean perigee–apogee band by more than 30 km. That assumption can be measured directly, so I did.

I propagated every object for 24 hours, recorded its smallest and largest radius, and compared them with its mean perigee and apogee (`python benchmarks/bench.py apcheck`).

| Outside the mean band by more than | Below perigee | Above apogee |
|---|---|---|
| 10 km | 417 | 55 |
| 30 km | 15 | 20 |
| 100 km | 5 | 0 |

**32 objects broke the assumption.** The worst was a FENGYUN 1C fragment that went 274 km below its mean perigee within the day. There were three distinct causes:

1. **Decay.** Low objects with high drag (mean perigee altitude 174 to 369 km, including several low Starlinks) lose altitude fast, and SGP4 models that.
2. **Negative BSTAR.** Some element sets carry a negative drag term. That is how the element fit absorbs forces the model does not include, such as thrust. SGP4 then makes the object climb, by up to 36 km in a day.
3. **High eccentricity.** For orbits such as Chandra's (eccentricity 0.76), the gap between mean and actual radius is simply larger than 30 km.

So the filter could drop a real conjunction involving any of those 32 objects. It hadn't happened in my test windows, but nothing guaranteed that it wouldn't.

## Why the tests could not see it

The brute-force test uses 300 debris objects over 2 hours, and none of the 32 were among them. The full-catalog comparison does contain them, but an event needs one of those objects to pass close to something else during the window. Thirty-two objects out of 19,643 rarely do that within one day. The tests were correct; they just could not reach the case. "No failures observed" was being read as "cannot fail".

## The fix

The pipeline already holds what it needs. It propagates every object anyway, in time blocks, before screening. So in each block, each object's band is widened to include the radii it actually reached:

```python
perigee_eff = min(mean_perigee, min sampled radius in this block)
apogee_eff  = max(mean_apogee,  max sampled radius in this block)
```

Between two samples, the radius can go beyond the sampled extremes only near a turning point, where its rate of change is zero. There the overshoot is bounded by `0.5 * |r''| * h^2`: about 0.4 km at a 10 s step, far inside the 30 km pad. This costs one vectorized norm per block. With it, the filter is safe by construction rather than by luck.

The same full-catalog 24-hour comparison still gives identical events (48,260 both ways), and a unit test now covers an object that decays out of its band.

## The honest postscript

Once I measured the filter's benefit carefully, it turned out to be small. On its own it removed 4% of candidates and saved 5% of run time. The real speed-up came from a different place the profile pointed to: a pre-check that skips refinement when straight-line motion plus the maximum possible acceleration cannot bring the pair within 5 km. That cut a one-hour full-catalog run from 111 s to 16.5 s. With the pre-check on, the apogee/perigee filter gives no measurable gain. It stays in because the spec includes it and because it is now safe.

## Takeaway

When a filter rests on an assumption, test the assumption directly, not only the end-to-end results. Rare objects that break the assumption may never show up in a test window, but they show up immediately when you measure the assumption itself.

*Numbers are from `docs/BENCHMARKS.md`, measured on an AMD Ryzen 5 5500U with CelesTrak data from 2026-12-11.*
