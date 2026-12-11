"""Phase 7a: the fast KD-tree pipeline must find exactly the brute-force oracle's events.

Fast pipeline at a 10 s step versus the O(N^2) oracle at a 1 s step on 300
real debris objects. Recall must be 100% in both directions. Tolerances are
fixed by the spec and must not be loosened: a failure means a bug (or a
PAD_KM that is too small), to be investigated and reported.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from conjunction.bruteforce import brute_force_events
from conjunction.catalog import build_satrecs, load_catalog
from conjunction.pipeline import run_screening
from conjunction.refine import Encounter, make_encounter
from conjunction.screening import ScreenParams
from conjunction.timegrid import TimeGrid

pytestmark = pytest.mark.slow

FIXTURE = Path(__file__).parent / "fixtures" / "debris_300.csv"
START = datetime(2026, 12, 11, 6, 0, 0, tzinfo=timezone.utc)
HORIZON_S = 2 * 3600.0
THRESHOLD_KM = 30.0
MIN_REL_SPEED_KMS = 0.05
TCA_TOL_S = 0.5
MISS_TOL_KM = 0.01
MIN_EVENTS = 5


def _unmatched(events: list[Encounter], others: list[Encounter]) -> list[Encounter]:
    """Events with no one-to-one partner in ``others`` (same pair, TCA and miss within tolerance)."""
    pool: dict[tuple[int, int], list[Encounter]] = {}
    for o in others:
        pool.setdefault((o.norad_a, o.norad_b), []).append(o)
    missing = []
    for ev in sorted(events, key=lambda e: (e.norad_a, e.norad_b, e.tca_offset_s)):
        candidates = pool.get((ev.norad_a, ev.norad_b), [])
        match = next(
            (
                o
                for o in candidates
                if abs(o.tca_offset_s - ev.tca_offset_s) <= TCA_TOL_S
                and abs(o.miss_km - ev.miss_km) <= MISS_TOL_KM
            ),
            None,
        )
        if match is None:
            missing.append(ev)
        else:
            candidates.remove(match)
    return missing


def _describe(events: list[Encounter]) -> str:
    return "\n".join(
        f"  {e.norad_a}-{e.norad_b} tca={e.tca_offset_s:.3f}s miss={e.miss_km:.4f}km" for e in events
    )


@pytest.fixture(scope="module")
def results() -> tuple[list[Encounter], list[Encounter]]:
    df, sats = build_satrecs(load_catalog([FIXTURE]))
    assert len(sats) == 300

    fast_grid = TimeGrid.from_horizon(START, HORIZON_S, 10.0)
    params = ScreenParams(
        threshold_km=THRESHOLD_KM, step_s=10.0, min_rel_speed_kms=MIN_REL_SPEED_KMS
    )
    fast, _ = run_screening(sats, df, fast_grid, params)

    oracle_grid = TimeGrid.from_horizon(START, HORIZON_S, 1.0)
    assert oracle_grid.last_offset_s == fast_grid.last_offset_s  # identical horizon
    states = brute_force_events(sats, oracle_grid, THRESHOLD_KM, MIN_REL_SPEED_KMS)
    oracle = [make_encounter(s, df, sats, oracle_grid) for s in states]
    return fast, oracle


def test_enough_events_to_be_meaningful(results) -> None:
    fast, oracle = results
    assert len(oracle) >= MIN_EVENTS
    assert len(fast) >= MIN_EVENTS


def test_every_oracle_event_found_by_fast_pipeline(results) -> None:
    fast, oracle = results
    missed = _unmatched(oracle, fast)
    assert not missed, f"fast pipeline missed {len(missed)} oracle events:\n{_describe(missed)}"


def test_every_fast_event_confirmed_by_oracle(results) -> None:
    fast, oracle = results
    extra = _unmatched(fast, oracle)
    assert not extra, f"{len(extra)} fast events not in the oracle:\n{_describe(extra)}"


def test_same_event_count(results) -> None:
    fast, oracle = results
    assert len(fast) == len(oracle)
