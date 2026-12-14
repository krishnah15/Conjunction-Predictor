"""Screening pipeline orchestration: propagate, screen, refine, filter, dedupe, sort.

Time is processed in blocks with one halo step per side (spec Section 5.4), so
results do not depend on the block size. Each block is propagated, screened,
prefiltered and refined on its own, so blocks can run in worker processes
(spawn start method); results do not depend on the worker count either.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sgp4.api import Satrec, SatrecArray

from conjunction.catalog import OMM_FIELDS_COL, satrec_from_omm
from conjunction.filters import (
    dedupe_events,
    perigee_apogee_km,
    widen_with_sampled_radii,
)
from conjunction.probability import PcParams
from conjunction.propagate import (
    DEFAULT_MEMORY_BUDGET_BYTES,
    block_steps_for_budget,
    propagate_block,
)
from conjunction.refine import (
    Encounter,
    RefinedState,
    make_encounter,
    refine_pair,
    satrec_state_fn,
)
from conjunction.screening import (
    BlockRange,
    ScreenParams,
    block_ranges,
    linear_prefilter_mask,
    screen_block,
)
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
    """Counts and timings (seconds) for one screening run.

    Counts, in pipeline order:

    - ``n_ap_filtered_pair_steps``: (pair, step) rows inside the KD-tree radius
      removed by the apogee/perigee filter (owned steps only).
    - ``n_slow_pairs_screened_out``: distinct pairs inside their bound but slower
      than the co-orbit limit.
    - ``n_candidates``: sampled local minima (one per pair and minimum).
    - ``n_linear_prefiltered``: candidates whose refinement window provably
      cannot contain a miss within the threshold (``linear_prefilter_mask``);
      they are not refined.
    - ``n_refine_discarded``: ``refine_pair`` returned None: a propagation
      failure, or a true TCA outside the window (e.g. a pair already separating
      at the first step).
    - ``n_rejected_miss`` / ``n_rejected_speed``: refined, then outside the
      threshold or below the co-orbit limit.

    ``t_propagation_s``, ``t_screening_s`` and ``t_refinement_s`` are summed
    over blocks (with several workers they add up CPU-side time across
    processes); ``t_total_s`` is elapsed wall-clock time.
    """

    n_objects: int = 0
    n_steps: int = 0
    step_s: float = 0.0
    workers: int = 1
    n_blocks: int = 0
    n_ap_filtered_pair_steps: int = 0
    n_slow_pairs_screened_out: int = 0
    n_candidates: int = 0
    n_linear_prefiltered: int = 0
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


@dataclass(frozen=True)
class _RunContext:
    """Everything one block needs; rebuilt inside each worker process."""

    satrecs: Sequence[Satrec]
    sat_array: SatrecArray
    grid: TimeGrid
    params: ScreenParams
    ap_radii: tuple[np.ndarray, np.ndarray] | None
    linear_prefilter: bool


@dataclass
class _BlockResult:
    refined: list[RefinedState]
    slow_keys: np.ndarray
    n_ap_filtered: int = 0
    n_candidates: int = 0
    n_linear_prefiltered: int = 0
    n_refine_discarded: int = 0
    n_rejected_miss: int = 0
    n_rejected_speed: int = 0
    t_prop: float = 0.0
    t_screen: float = 0.0
    t_refine: float = 0.0


def _process_block(ctx: _RunContext, br: BlockRange) -> _BlockResult:
    """Propagate, screen, prefilter and refine one time block (owned steps only)."""
    grid, params = ctx.grid, ctx.params
    t0 = time.perf_counter()
    pos, vel, valid = propagate_block(ctx.sat_array, grid, br.k0, br.k1)
    t1 = time.perf_counter()

    slow: list[np.ndarray] = []
    ap_rej: list[int] = []
    ap_radii = None
    if ctx.ap_radii is not None:  # mean band, widened to this block's sampled radii
        ap_radii = widen_with_sampled_radii(ctx.ap_radii[0], ctx.ap_radii[1], pos, valid)
    minima = screen_block(
        pos, vel, valid, params, br.own_lo, br.own_hi,
        slow_keys=slow, ap_radii=ap_radii, ap_rejected=ap_rej,
    )
    i, j, k_local = minima["i"], minima["j"], minima["k_local"]
    res = _BlockResult(
        refined=[],
        slow_keys=np.unique(np.concatenate(slow)) if slow else np.empty(0, np.int64),
        n_ap_filtered=int(sum(ap_rej)),
        n_candidates=int(i.size),
    )
    horizon_s = grid.last_offset_s
    t_k = (k_local + br.k0) * grid.step_s
    if ctx.linear_prefilter and i.size:
        keep = linear_prefilter_mask(
            pos[j, k_local] - pos[i, k_local],
            vel[j, k_local] - vel[i, k_local],
            np.maximum(-grid.step_s, -t_k),
            np.minimum(grid.step_s, horizon_s - t_k),
            params,
        )
        res.n_linear_prefiltered = int(keep.size - keep.sum())
        i, j, k_local = i[keep], j[keep], k_local[keep]
    del pos, vel, valid
    t2 = time.perf_counter()

    state_fn = satrec_state_fn(ctx.satrecs, grid)
    for ii, jj, kk in zip(i.tolist(), j.tolist(), (k_local + br.k0).tolist()):
        r = refine_pair(state_fn, ii, jj, kk * grid.step_s, horizon_s, grid.step_s)
        if r is None:
            res.n_refine_discarded += 1
        elif r.miss_km > params.threshold_km:
            res.n_rejected_miss += 1
        elif r.rel_speed_kms < params.min_rel_speed_kms:
            res.n_rejected_speed += 1
        else:
            res.refined.append(r)
    t3 = time.perf_counter()
    res.t_prop, res.t_screen, res.t_refine = t1 - t0, t2 - t1, t3 - t2
    return res


# Worker-process state (spawn start method): built once per worker by
# ``_init_worker`` from raw OMM dicts, because Satrec/SatrecArray cannot be pickled.
_WORKER_CTX: _RunContext | None = None


def _init_worker(
    omm_records: list[dict[str, str]],
    grid: TimeGrid,
    params: ScreenParams,
    ap_radii: tuple[np.ndarray, np.ndarray] | None,
    linear_prefilter: bool,
) -> None:
    global _WORKER_CTX
    sats = []
    for fields_ in omm_records:
        sat = satrec_from_omm(fields_)
        if sat is None:  # cannot happen for records the parent initialized
            raise RuntimeError(f"worker failed to rebuild {fields_.get('NORAD_CAT_ID')}")
        sats.append(sat)
    _WORKER_CTX = _RunContext(sats, SatrecArray(sats), grid, params, ap_radii, linear_prefilter)


def _worker_block(br: BlockRange) -> _BlockResult:
    assert _WORKER_CTX is not None, "worker not initialized"
    return _process_block(_WORKER_CTX, br)


def _default_own_steps(n_objects: int, n_steps: int, workers: int) -> int:
    """Owned steps per block: fits the memory budget (shared by all workers);
    with several workers, also small enough for about 4 blocks per worker."""
    budget_steps = block_steps_for_budget(n_objects, DEFAULT_MEMORY_BUDGET_BYTES // workers) - 2
    own = max(budget_steps, 1)
    if workers > 1:
        own = min(own, max(1, math.ceil(n_steps / (4 * workers))))
    return own


def _pc_for(state: RefinedState, pc_params: PcParams | None) -> float | None:
    if pc_params is None:
        return None
    return pc_params.pc_for_states(
        state.r_i_km, state.v_i_kms, state.r_j_km, state.v_j_kms, state.miss_km
    )


def run_screening(
    satrecs: Sequence[Satrec],
    catalog_df: pd.DataFrame,
    grid: TimeGrid,
    params: ScreenParams,
    block_steps: int | None = None,
    workers: int = 1,
    pc_params: PcParams | None = None,
    ap_filter: bool = True,
    linear_prefilter: bool = True,
) -> tuple[list[Encounter], RunStats]:
    """Find all conjunctions among ``satrecs`` on ``grid``.

    Args:
        satrecs: Satellites, index-aligned with ``catalog_df``.
        catalog_df: Catalog with ``NORAD_CAT_ID`` and ``OBJECT_NAME`` columns;
            ``MEAN_MOTION`` and ``ECCENTRICITY`` for the apogee/perigee
            filter; the raw OMM dicts (``omm_fields``) when ``workers > 1``.
        grid: Time grid; its ``step_s`` must equal ``params.step_s``.
        params: Screening parameters.
        block_steps: Owned steps per time block (halo steps are added on top).
            Default: fits the memory budget (and, with several workers, about
            4 blocks per worker). Results do not depend on it.
        workers: Worker processes (spawn). Results do not depend on it.
        pc_params: If given, fill each event's illustrative ``pc``
            (``PcParams.pc_for_states``: isotropic, or anisotropic RTN when
            ``sigma_rtn`` is set); otherwise ``pc`` stays None.
        ap_filter: Apply the apogee/perigee pair filter (``params.ap_pad_km``
            margin; each object's mean band is widened to its sampled radii
            per block, see ``filters.widen_with_sampled_radii``).
        linear_prefilter: Skip refinement of candidates whose window provably
            cannot contain a miss within the threshold. Does not change events.

    Returns:
        ``(events, stats)``: events sorted by ``miss_km`` ascending (ties by
        NORAD IDs and TCA), and run statistics.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if len(satrecs) != len(catalog_df):
        raise ValueError("satrecs and catalog_df must be index-aligned (same length)")
    if not np.isclose(grid.step_s, params.step_s):
        raise ValueError(f"grid.step_s ({grid.step_s}) != params.step_s ({params.step_s})")
    if workers > 1 and OMM_FIELDS_COL not in catalog_df:
        raise ValueError(f"workers > 1 needs the raw OMM dicts in column {OMM_FIELDS_COL!r}")

    t_start = time.perf_counter()
    stats = RunStats(
        n_objects=len(satrecs), n_steps=grid.n_steps, step_s=grid.step_s, workers=workers
    )
    ap_radii = None
    if ap_filter:
        ap_radii = perigee_apogee_km(
            catalog_df["MEAN_MOTION"].to_numpy(dtype=np.float64),
            catalog_df["ECCENTRICITY"].to_numpy(dtype=np.float64),
        )
    if block_steps is None:
        block_steps = _default_own_steps(len(satrecs), grid.n_steps, workers)
    blocks = list(block_ranges(grid.n_steps, block_steps))

    if workers == 1 or len(blocks) == 1:
        sats = list(satrecs)
        ctx = _RunContext(sats, SatrecArray(sats), grid, params, ap_radii, linear_prefilter)
        results = [_process_block(ctx, br) for br in blocks]
    else:
        init_args = (
            list(catalog_df[OMM_FIELDS_COL]), grid, params, ap_radii, linear_prefilter
        )
        with ProcessPoolExecutor(
            max_workers=min(workers, len(blocks)),
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=init_args,
        ) as pool:
            results = list(pool.map(_worker_block, blocks))

    refined: list[RefinedState] = []
    for r in results:
        refined.extend(r.refined)
        stats.n_ap_filtered_pair_steps += r.n_ap_filtered
        stats.n_candidates += r.n_candidates
        stats.n_linear_prefiltered += r.n_linear_prefiltered
        stats.n_refine_discarded += r.n_refine_discarded
        stats.n_rejected_miss += r.n_rejected_miss
        stats.n_rejected_speed += r.n_rejected_speed
        stats.t_propagation_s += r.t_prop
        stats.t_screening_s += r.t_screen
        stats.t_refinement_s += r.t_refine
    stats.n_blocks = len(blocks)
    slow = [r.slow_keys for r in results if r.slow_keys.size]
    stats.n_slow_pairs_screened_out = int(np.unique(np.concatenate(slow)).size) if slow else 0

    deduped = dedupe_events(refined, grid.step_s)
    stats.n_duplicates_merged = len(refined) - len(deduped)
    events = [
        make_encounter(s, catalog_df, satrecs, grid, pc=_pc_for(s, pc_params))
        for s in deduped
    ]
    events.sort(key=lambda e: (e.miss_km, e.norad_a, e.norad_b, e.tca_offset_s))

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
