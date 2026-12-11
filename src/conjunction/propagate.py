"""Chunked SGP4 propagation with validity masks.

Positions and velocities are TEME, km and km/s, always float64. Invalid
entries (SGP4 error code != 0 or any non-finite component) are set to NaN and
flagged False in the validity mask so they can never pass as real data.
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sgp4.api import SatrecArray

from conjunction.catalog import (
    DEFAULT_CACHE_DIR,
    build_satrecs,
    fetch_group,
    load_catalog,
)
from conjunction.timegrid import TimeGrid

logger = logging.getLogger(__name__)

DEFAULT_MEMORY_BUDGET_BYTES = int(1.5e9)
MIN_BLOCK_STEPS = 8
_BYTES_PER_OBJECT_STEP = 3 * 8 * 2  # xyz * float64 * (position + velocity)


def validity_mask(err: np.ndarray, pos_km: np.ndarray, vel_kms: np.ndarray) -> np.ndarray:
    """Valid where SGP4 error code is 0 and position and velocity are all finite.

    Args:
        err: Error codes, shape (N, T).
        pos_km: Positions, shape (N, T, 3).
        vel_kms: Velocities, shape (N, T, 3).

    Returns:
        Boolean array of shape (N, T).
    """
    return (err == 0) & np.isfinite(pos_km).all(axis=-1) & np.isfinite(vel_kms).all(axis=-1)


def propagate_block(
    sat_array: SatrecArray, grid: TimeGrid, k0: int, k1: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate every object at grid steps ``k0 .. k1-1``.

    Returns:
        ``(pos_km, vel_kms, valid)`` with shapes (N, T, 3), (N, T, 3), (N, T),
        where T = k1 - k0. Invalid entries of ``pos_km``/``vel_kms`` are NaN.
    """
    jd, fr = grid.jd_fr(k0, k1)
    err, pos_km, vel_kms = sat_array.sgp4(jd, fr)
    pos_km = np.asarray(pos_km, dtype=np.float64)
    vel_kms = np.asarray(vel_kms, dtype=np.float64)
    valid = validity_mask(err, pos_km, vel_kms)
    pos_km[~valid] = np.nan
    vel_kms[~valid] = np.nan
    return pos_km, vel_kms, valid


def block_steps_for_budget(
    n_objects: int,
    memory_budget_bytes: int = DEFAULT_MEMORY_BUDGET_BYTES,
    min_steps: int = MIN_BLOCK_STEPS,
) -> int:
    """Steps per propagated block so that ``N * T * 3 * 8 * 2`` bytes fits the budget.

    The count includes any halo steps. Never returns fewer than ``min_steps``.
    """
    if n_objects < 1:
        return min_steps
    fit = memory_budget_bytes // (n_objects * _BYTES_PER_OBJECT_STEP)
    return max(min_steps, int(fit))


def main(argv: list[str] | None = None) -> None:
    """CLI smoke check: propagate catalog groups over a few steps and count invalid entries."""
    parser = argparse.ArgumentParser(description="Propagate a catalog for a few steps.")
    parser.add_argument("--group", action="append", required=True, help="CelesTrak group name")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--step", type=float, default=10.0, help="step size in seconds")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    paths = [fetch_group(g, args.cache_dir) for g in args.group]
    df, sats = build_satrecs(load_catalog(paths))
    start = datetime.now(timezone.utc).replace(microsecond=0)
    grid = TimeGrid(start=start, step_s=args.step, n_steps=args.steps)

    t0 = time.perf_counter()
    pos_km, _, valid = propagate_block(SatrecArray(sats), grid, 0, grid.n_steps)
    elapsed_s = time.perf_counter() - t0

    n_invalid = int((~valid).sum())
    bad_objects = np.flatnonzero(~valid.all(axis=1))
    print(f"Start: {start.isoformat().replace('+00:00', 'Z')}")
    print(f"Objects: {len(sats)}, steps: {grid.n_steps}, propagation: {elapsed_s:.3f} s")
    print(f"Invalid entries: {n_invalid} of {valid.size} ({len(bad_objects)} objects affected)")
    for idx in bad_objects[:10]:
        row = df.iloc[idx]
        print(f"  {row['NORAD_CAT_ID']} {row['OBJECT_NAME']}: invalid at {int((~valid[idx]).sum())} steps")
    assert not np.isnan(pos_km[valid]).any()


if __name__ == "__main__":
    main()
