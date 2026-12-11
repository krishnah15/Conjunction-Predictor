"""The ``conjunction`` command-line interface.

Subcommands:
    fetch  Download (or reuse cached) CelesTrak GP groups.
    run    Screen a catalog for conjunctions and write an events CSV.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from conjunction.catalog import (
    DEFAULT_CACHE_DIR,
    build_satrecs,
    epoch_age_days,
    fetch_group,
    load_catalog,
)
from conjunction.pipeline import run_screening, summary_table, write_events_csv
from conjunction.probability import (
    DEFAULT_HBR_KM,
    DEFAULT_SIGMA_KM,
    PC_DISCLAIMER,
    PcParams,
)
from conjunction.screening import ScreenParams
from conjunction.timegrid import TimeGrid

logger = logging.getLogger("conjunction")


def parse_utc(text: str) -> datetime:
    """Parse an ISO 8601 time; ``Z`` or an offset is honored, a naive time is taken as UTC."""
    value = text.strip()
    if value.endswith(("Z", "z")):
        value = value[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid ISO 8601 time: {text!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {text}")
    return value


def _non_negative_float(text: str) -> float:
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="conjunction",
        description="Satellite and debris conjunction screening (educational, not operational).",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download CelesTrak GP groups into the cache")
    fetch.add_argument("--group", action="append", required=True, help="CelesTrak group (repeatable)")
    fetch.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    fetch.add_argument("--max-age-hours", type=float, default=2.0, help="reuse cache younger than this")

    run = sub.add_parser("run", help="screen a catalog for conjunctions")
    src = run.add_argument_group("catalog source (at least one)")
    src.add_argument("--group", action="append", default=[], help="CelesTrak group (repeatable)")
    src.add_argument("--csv", action="append", type=Path, default=[], help="local GP CSV file (repeatable)")
    run.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    run.add_argument(
        "--start", type=parse_utc, default=None,
        help="window start, ISO 8601 (e.g. 2026-12-12T00:00:00Z); default: now (UTC, whole second)",
    )
    run.add_argument("--hours", type=_positive_float, default=24.0, help="window length in hours")
    run.add_argument(
        "--step", type=_positive_float, default=20.0,
        help="time step in seconds (20 s was fastest in docs/BENCHMARKS.md; events do not depend on it)",
    )
    run.add_argument("--threshold", type=_positive_float, default=5.0, help="miss distance threshold, km")
    run.add_argument(
        "--min-rel-speed", type=_non_negative_float, default=0.05,
        help="co-orbit filter: ignore pairs slower than this, km/s (0 disables)",
    )
    run.add_argument(
        "--max-epoch-age-days", type=_non_negative_float, default=30.0,
        help="drop objects whose element epoch is older than this relative to --start",
    )
    run.add_argument(
        "--pc", action="store_true",
        help="add an ILLUSTRATIVE collision probability (pc column). It assumes an isotropic "
        "2D Gaussian with combined sigma --sigma-km and hard-body radius --hbr-m; GP data has "
        "no covariance, so this is not an operational Pc. See docs/ALGORITHM.md",
    )
    run.add_argument(
        "--sigma-km", type=_positive_float, default=DEFAULT_SIGMA_KM,
        help="Pc: assumed combined isotropic 1-sigma position uncertainty, km (default: %(default)g)",
    )
    run.add_argument(
        "--hbr-m", type=_positive_float, default=DEFAULT_HBR_KM * 1000.0,
        help="Pc: assumed combined hard-body radius, metres (default: %(default)g)",
    )
    run.add_argument("--out", type=Path, default=Path("outputs/events.csv"), help="events CSV path")
    run.add_argument(
        "--workers", type=_positive_int, default=1,
        help="worker processes over time blocks; results are identical for any count "
        "(timings in docs/BENCHMARKS.md)",
    )
    run.add_argument("--block-steps", type=int, default=None, help=argparse.SUPPRESS)
    return parser


def cmd_fetch(args: argparse.Namespace) -> int:
    """Fetch groups and print object counts."""
    for group in args.group:
        path = fetch_group(group, args.cache_dir, args.max_age_hours)
        n_rows = len(pd.read_csv(path, usecols=["NORAD_CAT_ID"]))
        print(f"{group}: {n_rows} objects -> {path}")
    return 0


def _load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, list]:
    paths = [fetch_group(g, args.cache_dir) for g in args.group] + list(args.csv)
    df = load_catalog(paths)
    n_loaded = len(df)
    df, satrecs = build_satrecs(df)
    n_init_failed = n_loaded - len(df)
    print(f"Catalog: {n_loaded} unique objects from {len(paths)} file(s)")
    if n_init_failed:
        print(f"  dropped {n_init_failed} objects that failed SGP4 initialization")
    return df, satrecs


def _apply_epoch_filter(
    df: pd.DataFrame, satrecs: list, start: datetime, max_age_days: float
) -> tuple[pd.DataFrame, list]:
    age = epoch_age_days(df, start)
    keep = (age <= max_age_days).to_numpy()
    n_dropped = int((~keep).sum())
    print(f"  dropped {n_dropped} objects with epoch older than {max_age_days:g} days before start")
    df = df.loc[keep].reset_index(drop=True)
    satrecs = [s for s, k in zip(satrecs, keep) if k]
    return df, satrecs


def cmd_run(args: argparse.Namespace) -> int:
    """Run the screening pipeline and write the events CSV."""
    if not args.group and not args.csv:
        print("error: give at least one --group or --csv", file=sys.stderr)
        return 2
    start = args.start or datetime.now(timezone.utc).replace(microsecond=0)
    df, satrecs = _load_inputs(args)
    df, satrecs = _apply_epoch_filter(df, satrecs, start, args.max_epoch_age_days)
    if len(satrecs) < 2:
        print("error: fewer than 2 objects left to screen", file=sys.stderr)
        return 1

    grid = TimeGrid.from_horizon(start, args.hours * 3600.0, args.step)
    params = ScreenParams(
        threshold_km=args.threshold, step_s=args.step, min_rel_speed_kms=args.min_rel_speed
    )
    print(
        f"Window: {start.isoformat().replace('+00:00', 'Z')} + {args.hours:g} h, "
        f"step {args.step:g} s ({grid.n_steps} steps), threshold {args.threshold:g} km, "
        f"screening radius {params.screening_radius_km:.2f} km"
    )

    pc_params = PcParams(sigma_km=args.sigma_km, hbr_km=args.hbr_m / 1000.0) if args.pc else None
    if pc_params is not None:
        print(
            f"Pc: sigma {pc_params.sigma_km:g} km, hard-body radius {args.hbr_m:g} m. "
            f"{PC_DISCLAIMER}"
        )

    events, stats = run_screening(
        satrecs, df, grid, params,
        block_steps=args.block_steps, workers=args.workers, pc_params=pc_params,
    )
    out = write_events_csv(events, args.out)

    print()
    print(summary_table(events, top=10))
    print()
    print("Run statistics:")
    for line in stats.lines():
        print(f"  {line}")
    print(f"\nWrote {len(events)} events to {out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``conjunction`` command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s"
    )
    handlers = {"fetch": cmd_fetch, "run": cmd_run}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
