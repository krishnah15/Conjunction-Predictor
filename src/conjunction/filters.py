"""Event filters: deduplication and element-set epoch age.

(The apogee/perigee pair filter is added in Phase 9.)
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, TypeVar

from sgp4.api import Satrec


class _PairEvent(Protocol):
    i: int
    j: int
    tca_offset_s: float
    miss_km: float


E = TypeVar("E", bound=_PairEvent)


def dedupe_events(events: Iterable[E], step_s: float) -> list[E]:
    """Merge same-pair events whose TCAs differ by less than ``step_s`` seconds.

    Events of one pair are sorted by TCA and chained into clusters (each event
    joins the cluster if it is within ``step_s`` of the previous one); each
    cluster keeps the event with the smallest ``miss_km``. Works on any object
    with ``i``, ``j``, ``tca_offset_s`` and ``miss_km``.

    Returns:
        Kept events sorted by ``(i, j, tca_offset_s)``.
    """
    ordered = sorted(events, key=lambda e: (e.i, e.j, e.tca_offset_s))
    kept: list[E] = []
    prev: E | None = None
    for ev in ordered:
        same_cluster = (
            prev is not None
            and (ev.i, ev.j) == (prev.i, prev.j)
            and ev.tca_offset_s - prev.tca_offset_s < step_s
        )
        if same_cluster:
            if ev.miss_km < kept[-1].miss_km:
                kept[-1] = ev
        else:
            kept.append(ev)
        prev = ev
    return kept


def epoch_age_days(sat: Satrec, jd: float, fr: float) -> float:
    """Absolute time between ``(jd, fr)`` and the satellite's element epoch, in days."""
    return abs((jd - sat.jdsatepoch) + (fr - sat.jdsatepochF))
