"""Screening pipeline orchestration: propagate, screen, refine, filter, dedupe, sort.

Time is processed in blocks with one halo step per side (spec Section 5.4), so
results do not depend on the block size.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sgp4.api import Satrec, SatrecArray

from conjunction.filters import dedupe_events
from conjunction.probability import PcParams, pc_isotropic
from conjunction.propagate import block_steps_for_budget, propagate_block
from conjunction.refine import (
    Encounter,
    RefinedState,
    make_encounter,
    refine_pair,
    satrec_state_fn,
)
from conjunction.screening import ScreenParams, block_ranges, screen_block
from conjunction.timegrid import TimeGrid

#: Output CSV columns, in order (spec Phase 6).
CSV_COLUMNS = [
    "event_id",
    "norad_a",
    "name_a",
    "norad_b",
    "name_b",
    "tca_utc",
    "miss_km",
    "rel_speed_kms",
    "radial_km",
    "intrack_km",
    "crosstrack_km",
    "alt_a_km",
    "alt_b_km",
    "epoch_age_a_days",
    "epoch_age_b_days",
    "pc",
]


@dataclass
class RunStats:
    """Counts and wall-clock timings (seconds) for one screening run.

    ``n_refine_discarded`` counts candidates for which ``refine_pair`` returned
    None: a propagation failure, or a true TCA outside the screening window
    (e.g. a pair already separating at the first step).
    """

    n_objects: int = 0
    n_steps: int = 0
    step_s: float = 0.0
    n_blocks: int = 0
    n_candidates: int = 0
    n_slow_pairs_screened_out: int = 0
    n_refine_discarded: int = 0
    n_rejected_miss: int = 0
    n_rejected_speed: int = 0
    n_duplicates_merged: int = 0
    n_events: int = 0
    t_propagation_s: float = 0.0
    t_screening_s: float = 0.0
    t_refinement_s: float = 0.0
    t_total_s: float = 0.0

    def lines(self) -> list[str]:
        """Human-readable ``name: value`` lines."""
        out = []
        for f in fields(self):
            value = getattr(self, f.name)
            out.append(f"{f.name}: {value:.3f}" if isinstance(value, float) else f"{f.name}: {value}")
        return out


def _screen_all_blocks(
    satrecs: Sequence[Satrec], grid: TimeGrid, params: ScreenParams, own_steps: int, stats: RunStats
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate and screen every block; return candidate ``(i, j, k_global)`` arrays."""
    sat_array = SatrecArray(list(satrecs))
    parts_i, parts_j, parts_k = [], [], []
    slow_keys: list[np.ndarray] = []
    for br in block_ranges(grid.n_steps, own_steps):
        t0 = time.perf_counter()
        pos, vel, valid = propagate_block(sat_array, grid, br.k0, br.k1)
        t1 = time.perf_counter()
        minima = screen_block(pos, vel, valid, params, br.own_lo, br.own_hi, slow_keys=slow_keys)
        t2 = time.perf_counter()
        stats.t_propagation_s += t1 - t0
        stats.t_screening_s += t2 - t1
        stats.n_blocks += 1
        parts_i.append(minima["i"])
        parts_j.append(minima["j"])
        parts_k.append(minima["k_local"] + br.k0)

    if slow_keys:
        stats.n_slow_pairs_screened_out = int(np.unique(np.concatenate(slow_keys)).size)
    empty = np.empty(0, dtype=np.int64)
    if not parts_i:
        return empty, empty, empty
    return np.concatenate(parts_i), np.concatenate(parts_j), np.concatenate(parts_k)


def _refine_candidates(
    satrecs: Sequence[Satrec],
    grid: TimeGrid,
    params: ScreenParams,
    cand: tuple[np.ndarray, np.ndarray, np.ndarray],
    stats: RunStats,
) -> list[RefinedState]:
    """Refine candidates and keep events with miss <= threshold and speed >= minimum."""
    state_fn = satrec_state_fn(satrecs, grid)
    horizon_s = grid.last_offset_s
    kept: list[RefinedState] = []
    for i, j, k in zip(*(a.tolist() for a in cand)):
        res = refine_pair(state_fn, i, j, k * grid.step_s, horizon_s, grid.step_s)
        if res is None:
            stats.n_refine_discarded += 1
        elif res.miss_km > params.threshold_km:
            stats.n_rejected_miss += 1
        elif res.rel_speed_kms < params.min_rel_speed_kms:
            stats.n_rejected_speed += 1
        else:
            kept.append(res)
    return kept


def _pc_for(state: RefinedState, pc_params: PcParams | None) -> float | None:
    if pc_params is None:
        return None
    return pc_isotropic(state.miss_km, pc_params.sigma_km, pc_params.hbr_km)


def run_screening(
    satrecs: Sequence[Satrec],
    catalog_df: pd.DataFrame,
    grid: TimeGrid,
    params: ScreenParams,
    block_steps: int | None = None,
    workers: int = 1,
    pc_params: PcParams | None = None,
) -> tuple[list[Encounter], RunStats]:
    """Find all conjunctions among ``satrecs`` on ``grid``.

    Args:
        satrecs: Satellites, index-aligned with ``catalog_df``.
        catalog_df: Catalog with ``NORAD_CAT_ID`` and ``OBJECT_NAME`` columns.
        grid: Time grid; its ``step_s`` must equal ``params.step_s``.
        params: Screening parameters.
        block_steps: Owned steps per time block (halo steps are added on top).
            Default: the largest block that fits the memory budget.
        workers: Number of worker processes (only 1 until Phase 9).
        pc_params: If given, fill each event's illustrative ``pc``
            (``probability.pc_isotropic``); otherwise ``pc`` stays None.

    Returns:
        ``(events, stats)``: events sorted by ``miss_km`` ascending (ties by
        NORAD IDs and TCA), and run statistics.
    """
    if workers != 1:
        raise NotImplementedError("workers > 1 is implemented in Phase 9")
    if len(satrecs) != len(catalog_df):
        raise ValueError("satrecs and catalog_df must be index-aligned (same length)")
    if not np.isclose(grid.step_s, params.step_s):
        raise ValueError(f"grid.step_s ({grid.step_s}) != params.step_s ({params.step_s})")

    t_start = time.perf_counter()
    stats = RunStats(n_objects=len(satrecs), n_steps=grid.n_steps, step_s=grid.step_s)
    if block_steps is None:
        block_steps = max(block_steps_for_budget(len(satrecs)) - 2, 1)

    cand = _screen_all_blocks(satrecs, grid, params, block_steps, stats)
    stats.n_candidates = int(cand[0].size)

    t0 = time.perf_counter()
    refined = _refine_candidates(satrecs, grid, params, cand, stats)
    deduped = dedupe_events(refined, grid.step_s)
    stats.n_duplicates_merged = len(refined) - len(deduped)
    events = [
        make_encounter(s, catalog_df, satrecs, grid, pc=_pc_for(s, pc_params))
        for s in deduped
    ]
    events.sort(key=lambda e: (e.miss_km, e.norad_a, e.norad_b, e.tca_offset_s))
    stats.t_refinement_s = time.perf_counter() - t0

    stats.n_events = len(events)
    stats.t_total_s = time.perf_counter() - t_start
    return events, stats


def format_utc(dt: datetime) -> str:
    """ISO 8601 UTC with microseconds and a ``Z`` suffix."""
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def events_to_dataframe(events: Sequence[Encounter]) -> pd.DataFrame:
    """Events as a DataFrame with exactly ``CSV_COLUMNS``; ``event_id`` is 1-based rank."""
    rows = []
    for rank, ev in enumerate(events, start=1):
        row = asdict(ev)
        row["event_id"] = rank
        row["tca_utc"] = format_utc(ev.tca_utc)
        rows.append(row)
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def write_events_csv(events: Sequence[Encounter], path: Path) -> Path:
    """Write events to ``path`` (parent directories created). ``pc`` is blank when None."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    events_to_dataframe(events).to_csv(path, index=False, lineterminator="\n")
    return path


def summary_table(events: Sequence[Encounter], top: int = 10) -> str:
    """Fixed-width text table of the ``top`` closest events.

    A ``PC (illus.)`` column is added only when the events carry a Pc.
    """
    if not events:
        return "No conjunctions found."
    show_pc = any(ev.pc is not None for ev in events)
    header = (
        f"{'#':>3}  {'NORAD A':>7}  {'NAME A':<24}  {'NORAD B':>7}  {'NAME B':<24}  "
        f"{'TCA (UTC)':<24}  {'MISS km':>9}  {'VREL km/s':>9}"
    )
    if show_pc:
        header += f"  {'PC (illus.)':>11}"
    lines = [header, "-" * len(header)]
    for rank, ev in enumerate(events[:top], start=1):
        line = (
            f"{rank:>3}  {ev.norad_a:>7}  {ev.name_a[:24]:<24}  {ev.norad_b:>7}  "
            f"{ev.name_b[:24]:<24}  {format_utc(ev.tca_utc)[:23] + 'Z':<24}  "
            f"{ev.miss_km:>9.3f}  {ev.rel_speed_kms:>9.3f}"
        )
        if show_pc:
            line += f"  {ev.pc:>11.3e}" if ev.pc is not None else f"  {'':>11}"
        lines.append(line)
    return "\n".join(lines)
