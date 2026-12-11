"""Uniform UTC time grid expressed as SGP4 (jd, fr) Julian-date pairs.

Time is always carried as a whole part ``jd`` plus a fractional part ``fr``
(never a single float) to keep sub-millisecond precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
from sgp4.api import jday

SECONDS_PER_DAY = 86400.0

#: Relative tolerance when computing the step count from a horizon, so that
#: e.g. 0.3 / 0.1 = 2.9999999999999996 still counts as 3 whole steps.
_FLOOR_RTOL = 1e-9


def datetime_to_jd_fr(dt: datetime) -> tuple[float, float]:
    """Convert a tz-aware datetime to an SGP4 ``(jd, fr)`` pair (UTC, no leap seconds)."""
    if dt.tzinfo is None:
        raise ValueError("datetime must be timezone-aware")
    u = dt.astimezone(timezone.utc)
    sec = u.second + u.microsecond / 1e6
    return jday(u.year, u.month, u.day, u.hour, u.minute, sec)


@dataclass(frozen=True)
class TimeGrid:
    """Samples ``t_k = start + k * step_s`` for ``k = 0 .. n_steps - 1``.

    Attributes:
        start: Grid origin, timezone-aware (stored converted to UTC).
        step_s: Sample spacing in seconds (> 0).
        n_steps: Number of samples K (>= 1).
        jd0, fr0: SGP4 Julian date pair of ``start`` (derived).
    """

    start: datetime
    step_s: float
    n_steps: int
    jd0: float = field(init=False)
    fr0: float = field(init=False)

    def __post_init__(self) -> None:
        if self.start.tzinfo is None:
            raise ValueError("TimeGrid.start must be timezone-aware (UTC)")
        if not self.step_s > 0:
            raise ValueError(f"step_s must be > 0, got {self.step_s}")
        if self.n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {self.n_steps}")
        start_utc = self.start.astimezone(timezone.utc)
        jd0, fr0 = datetime_to_jd_fr(start_utc)
        object.__setattr__(self, "start", start_utc)
        object.__setattr__(self, "step_s", float(self.step_s))
        object.__setattr__(self, "jd0", jd0)
        object.__setattr__(self, "fr0", fr0)

    @classmethod
    def from_horizon(cls, start: datetime, horizon_s: float, step_s: float) -> TimeGrid:
        """Grid covering ``[0, horizon_s]`` seconds with ``K = floor(horizon_s/step_s) + 1``."""
        if horizon_s < 0:
            raise ValueError(f"horizon_s must be >= 0, got {horizon_s}")
        ratio = horizon_s / step_s
        n_steps = math.floor(ratio * (1.0 + _FLOOR_RTOL)) + 1
        return cls(start=start, step_s=step_s, n_steps=n_steps)

    @property
    def last_offset_s(self) -> float:
        """Offset of the final sample from ``start``, in seconds."""
        return (self.n_steps - 1) * self.step_s

    def _check_range(self, k0: int, k1: int) -> None:
        if not 0 <= k0 <= k1 <= self.n_steps:
            raise IndexError(f"step range [{k0}, {k1}) outside grid of {self.n_steps} steps")

    def offsets_s(self, k0: int, k1: int) -> np.ndarray:
        """Offsets from ``start`` in seconds (float64) for steps ``k0 .. k1-1``."""
        self._check_range(k0, k1)
        return np.arange(k0, k1, dtype=np.float64) * self.step_s

    def jd_fr_at_offsets(self, offsets_s: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """SGP4 ``(jd, fr)`` arrays for arbitrary offsets from ``start`` (seconds)."""
        off = np.atleast_1d(np.asarray(offsets_s, dtype=np.float64))
        jd = np.full(off.shape, self.jd0)
        fr = self.fr0 + off / SECONDS_PER_DAY
        return jd, fr

    def jd_fr(self, k0: int, k1: int) -> tuple[np.ndarray, np.ndarray]:
        """SGP4 ``(jd, fr)`` arrays for steps ``k0 .. k1-1``."""
        return self.jd_fr_at_offsets(self.offsets_s(k0, k1))

    def datetime_at(self, offset_s: float) -> datetime:
        """UTC datetime at ``offset_s`` seconds after ``start`` (microsecond resolution)."""
        return self.start + timedelta(seconds=float(offset_s))
