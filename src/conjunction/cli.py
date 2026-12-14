"""The ``conjunction`` command-line interface.

Subcommands:
    fetch     Download (or reuse cached) CelesTrak GP groups.
    run       Screen a catalog for conjunctions and write an events CSV.
    plot      Interactive HTML plot of one event from an events CSV.
    plot-all  HTML plots of the top events of an events CSV.
    whatif    Manoeuvre what-if: how one small burn changes an event (illustrative).
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import math
import sys
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from conjunction.catalog import (
    DEFAULT_CACHE_DIR,
    build_satrecs,
    epoch_age_days,
    fetch_group,
    load_catalog,
)
from conjunction.maneuver import (
    DIRECTIONS,
    WHATIF_DISCLAIMER,
    sweep,
    unit_burn_mps,
    what_if,
)
from conjunction.pipeline import (
    format_utc,
    run_screening,
    summary_table,
    write_events_csv,
)
from conjunction.probability import (
    DEFAULT_HBR_KM,
    DEFAULT_SIGMA_KM,
    PC_DISCLAIMER,
    PC_RTN_DISCLAIMER,
    PcParams,
    RtnSigma,
)
from conjunction.screening import ScreenParams
from conjunction.timegrid import TimeGrid
from conjunction.viz import (
    DEFAULT_WINDOW_S,
    ReconstructedEvent,
    build_whatif_figure,
    describe_burn,
    event_from_row,
    plot_event,
    write_figure,
)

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


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text}")
    return value


def _finite_positive_float(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be finite and > 0, got {text}")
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
        help="add an ILLUSTRATIVE collision probability (pc column). By default it assumes "
        "an isotropic 2D Gaussian with combined sigma --sigma-km; with --sigma-rtn-km it uses "
        "anisotropic per-object RTN sigmas and Foster's 2D integral. Hard-body radius --hbr-m. "
        "GP data has no covariance, so the sigmas are assumptions and this is not an "
        "operational Pc. See docs/ALGORITHM.md",
    )
    run.add_argument(
        "--sigma-km", type=_finite_positive_float, default=None,
        help=f"Pc: assumed combined isotropic 1-sigma position uncertainty, km "
        f"(default: {DEFAULT_SIGMA_KM:g})",
    )
    run.add_argument(
        "--sigma-rtn-km", type=_finite_positive_float, nargs=3, metavar=("R", "T", "N"),
        default=None,
        help="Pc: assumed 1-sigma position uncertainty of EACH object in its own radial, "
        "in-track and cross-track directions, km. Uses the anisotropic Foster Pc instead "
        "of --sigma-km. No default: choose values for your data",
    )
    run.add_argument(
        "--hbr-m", type=_finite_positive_float, default=DEFAULT_HBR_KM * 1000.0,
        help="Pc: assumed combined hard-body radius, metres (default: %(default)g)",
    )
    run.add_argument("--out", type=Path, default=Path("outputs/events.csv"), help="events CSV path")
    run.add_argument(
        "--workers", type=_positive_int, default=1,
        help="worker processes over time blocks; results are identical for any count "
        "(timings in docs/BENCHMARKS.md)",
    )
    run.add_argument("--block-steps", type=int, default=None, help=argparse.SUPPRESS)

    plot = sub.add_parser("plot", help="interactive HTML plot of one event from an events CSV")
    _add_plot_source_args(plot)
    plot.add_argument("--rank", type=_positive_int, default=1, help="event_id (rank) to plot")
    plot.add_argument("--out", type=Path, default=None, help="HTML path (default: outputs/event<rank>.html)")

    plot_all = sub.add_parser("plot-all", help="HTML plots of the top events of an events CSV")
    _add_plot_source_args(plot_all)
    plot_all.add_argument("--top", type=_positive_int, default=10, help="number of events")
    plot_all.add_argument("--outdir", type=Path, default=Path("outputs/plots"))

    whatif = sub.add_parser(
        "whatif",
        help="manoeuvre what-if: how one small burn changes an event (ILLUSTRATIVE)",
        description="One object of an event fires an instantaneous burn before TCA; prints the "
        "new closest approach and writes an HTML plot of miss distance vs burn size and burn "
        "time. The burn is modelled as a two-body + J2 offset on the SGP4 trajectory "
        "(docs/ALGORITHM.md). Illustrative only: not for real collision avoidance.",
    )
    _add_plot_source_args(
        whatif, window_help="search the new TCA within nominal TCA +/- this many seconds"
    )
    whatif.add_argument("--rank", type=_positive_int, default=1, help="event_id (rank) to use")
    whatif.add_argument(
        "--burner", choices=("a", "b"), default="a",
        help="object that burns: a (smaller NORAD ID) or b (default: a)",
    )
    whatif.add_argument(
        "--direction", choices=DIRECTIONS, default="intrack",
        help="burn direction in the burner's RTN frame (default: intrack)",
    )
    whatif.add_argument(
        "--dv-mps", type=_finite_float, default=0.1,
        help="burn size in m/s, signed (default: %(default)g)",
    )
    whatif.add_argument(
        "--lead-hours", type=_non_negative_float, default=6.0,
        help="burn this many hours before the nominal TCA (default: %(default)g)",
    )
    whatif.add_argument(
        "--threshold", type=_positive_float, default=5.0,
        help="screening threshold drawn on the plot, km (default: %(default)g)",
    )
    whatif.add_argument(
        "--max-dv-mps", type=_positive_float, default=1.0,
        help="plot: burn sizes from -this to +this m/s (default: %(default)g)",
    )
    whatif.add_argument(
        "--max-lead-hours", type=_positive_float, default=24.0,
        help="plot: burn times from 0 to this many hours before TCA (default: %(default)g)",
    )
    whatif.add_argument("--out", type=Path, default=None, help="HTML path (default: outputs/whatif<rank>.html)")
    whatif.add_argument("--no-plot", action="store_true", help="print the result only")
    return parser


def _add_plot_source_args(
    p: argparse.ArgumentParser, window_help: str = "plot TCA +/- this many seconds (sampled every 1 s)"
) -> None:
    p.add_argument("--events", type=Path, default=Path("outputs/events.csv"), help="events CSV")
    src = p.add_argument_group("catalog source: the same --group/--csv as the run")
    src.add_argument("--group", action="append", default=[], help="CelesTrak group (repeatable)")
    src.add_argument("--csv", action="append", type=Path, default=[], help="local GP CSV file (repeatable)")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument(
        "--max-age-hours", type=float, default=float("inf"),
        help="re-download cached groups older than this (default: always reuse the cache, "
        "so the plot uses the element sets the run used)",
    )
    p.add_argument("--window", type=_positive_float, default=DEFAULT_WINDOW_S, help=window_help)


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
    if not args.pc and (args.sigma_km is not None or args.sigma_rtn_km is not None):
        print("error: --sigma-km and --sigma-rtn-km need --pc", file=sys.stderr)
        return 2
    if args.sigma_km is not None and args.sigma_rtn_km is not None:
        print("error: give either --sigma-km (isotropic) or --sigma-rtn-km (RTN), not both",
              file=sys.stderr)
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

    pc_params = None
    if args.pc:
        if args.sigma_rtn_km is not None:
            sigma_rtn = RtnSigma(*args.sigma_rtn_km)
            pc_params = PcParams(hbr_km=args.hbr_m / 1000.0, sigma_rtn=sigma_rtn)
            print(
                f"Pc: per-object RTN sigma {sigma_rtn.radial_km:g} / {sigma_rtn.intrack_km:g} / "
                f"{sigma_rtn.crosstrack_km:g} km, hard-body radius {args.hbr_m:g} m. "
                f"{PC_RTN_DISCLAIMER}"
            )
        else:
            sigma_km = DEFAULT_SIGMA_KM if args.sigma_km is None else args.sigma_km
            pc_params = PcParams(sigma_km=sigma_km, hbr_km=args.hbr_m / 1000.0)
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


def _satrecs_for_rows(args: argparse.Namespace, rows: pd.DataFrame) -> dict | None:
    """Satrec per NORAD ID for the objects of ``rows``, from the run's catalog source."""
    if not args.group and not args.csv:
        print("error: give the run's catalog source: --group and/or --csv", file=sys.stderr)
        return None
    paths = [fetch_group(g, args.cache_dir, args.max_age_hours) for g in args.group]
    df = load_catalog(paths + list(args.csv))
    needed = set(rows["norad_a"].astype(int)) | set(rows["norad_b"].astype(int))
    df, satrecs = build_satrecs(df[df["NORAD_CAT_ID"].isin(needed)].reset_index(drop=True))
    return {int(n): s for n, s in zip(df["NORAD_CAT_ID"], satrecs)}


def _reconstruct(row: pd.Series, by_norad: dict) -> ReconstructedEvent | None:
    """Rebuild one event; prints an error (returns None) or a mismatch warning."""
    try:
        rec = event_from_row(row, by_norad)
    except KeyError as exc:
        print(f"error: event {row['event_id']}: {exc.args[0]}", file=sys.stderr)
        return None
    if not rec.matches_run:
        print(
            f"warning: event {row['event_id']}: separation at the CSV's TCA is "
            f"{rec.sep_at_tca_km:.3f} km but the CSV says {rec.event.miss_km:.3f} km; "
            "the catalog's element sets are probably not the ones the run used",
            file=sys.stderr,
        )
    return rec


def _plot_events(args: argparse.Namespace, rows: pd.DataFrame, out_paths: list[Path]) -> int:
    """Reconstruct ``rows`` of an events CSV from the catalog and write one HTML each."""
    if importlib.util.find_spec("plotly") is None:  # optional extra
        print('error: plotting needs plotly: pip install -e ".[viz]"', file=sys.stderr)
        return 2
    by_norad = _satrecs_for_rows(args, rows)
    if by_norad is None:
        return 2

    code = 0
    for (_, row), out in zip(rows.iterrows(), out_paths):
        rec = _reconstruct(row, by_norad)
        if rec is None:
            code = 1
            continue
        path = plot_event(rec.event, rec.grid, rec.satrecs, args.window, out)
        ev = rec.event
        print(
            f"event {row['event_id']}: {ev.name_a} ({ev.norad_a}) x {ev.name_b} ({ev.norad_b}), "
            f"miss {ev.miss_km:.3f} km -> {path}"
        )
    return code


def _read_events(path: Path) -> pd.DataFrame | None:
    if not Path(path).is_file():
        print(f"error: events CSV not found: {path}", file=sys.stderr)
        return None
    return pd.read_csv(path).sort_values("event_id").reset_index(drop=True)


def cmd_plot(args: argparse.Namespace) -> int:
    """Plot one event (by rank) from an events CSV."""
    rows = _event_row(args)
    if rows is None:
        return 2
    out = args.out or Path("outputs") / f"event{args.rank}.html"
    return _plot_events(args, rows, [out])


def cmd_plot_all(args: argparse.Namespace) -> int:
    """Plot the ``--top`` events of an events CSV into ``--outdir``."""
    events = _read_events(args.events)
    if events is None:
        return 2
    rows = events.head(args.top)
    outs = [args.outdir / f"event{int(e):03d}.html" for e in rows["event_id"]]
    return _plot_events(args, rows, outs)


def _event_row(args: argparse.Namespace) -> pd.DataFrame | None:
    """The one-row frame for ``--rank`` from ``--events``, or None after printing an error."""
    events = _read_events(args.events)
    if events is None:
        return None
    rows = events[events["event_id"] == args.rank]
    if rows.empty:
        print(f"error: no event_id {args.rank} in {args.events} ({len(events)} events)", file=sys.stderr)
        return None
    return rows


def cmd_whatif(args: argparse.Namespace) -> int:
    """Manoeuvre what-if for one event: print the new closest approach, plot the sweeps."""
    rows = _event_row(args)
    if rows is None:
        return 2
    by_norad = _satrecs_for_rows(args, rows)
    if by_norad is None:
        return 2
    rec = _reconstruct(rows.iloc[0], by_norad)
    if rec is None:
        return 1
    ev = rec.event
    sat_a, sat_b = rec.satrecs
    dv = unit_burn_mps(args.direction, args.dv_mps)
    lead_s = args.lead_hours * 3600.0
    res = what_if(sat_a, sat_b, ev.tca_utc, dv, lead_s, args.burner, args.window)

    label_a = f"{ev.name_a} ({ev.norad_a})"
    label_b = f"{ev.name_b} ({ev.norad_b})"
    burner_label = label_a if args.burner == "a" else label_b
    burn_time = ev.tca_utc - timedelta(seconds=lead_s)
    print(f"Event {args.rank}: {label_a} x {label_b}")
    print(f"  nominal: TCA {format_utc(ev.tca_utc)}, miss {ev.miss_km:.3f} km")
    print(f"  burn:    {burner_label}, {describe_burn(dv)}, {args.lead_hours:g} h before TCA "
          f"({format_utc(burn_time)})")
    print(f"  result:  TCA {format_utc(res.tca_utc)} ({res.tca_shift_s:+.3f} s), "
          f"miss {res.miss_km:.3f} km ({res.miss_km - ev.miss_km:+.3f} km)")
    print(f"           B relative to A (A's RTN): radial {res.radial_km:+.3f}, "
          f"in-track {res.intrack_km:+.3f}, cross-track {res.crosstrack_km:+.3f} km")
    if res.at_window_edge:
        print(f"warning: the closest approach is on the edge of the +/-{args.window:g} s search "
              "window; the true one lies outside it, so the miss shown is an upper bound. "
              "Increase --window.", file=sys.stderr)
    print(WHATIF_DISCLAIMER)

    if args.no_plot:
        return 0
    if importlib.util.find_spec("plotly") is None:
        print('note: no plot written; plotting needs plotly: pip install -e ".[viz]"')
        return 0
    sw = sweep(sat_a, sat_b, ev.tca_utc, args.burner, lead_s, dv,
               max_dv_mps=args.max_dv_mps, max_lead_h=args.max_lead_hours, window_s=args.window)
    if sw.any_at_window_edge:
        print("warning: some plotted burns move the closest approach outside the search window; "
              "those points are upper bounds. Increase --window.", file=sys.stderr)
    fig = build_whatif_figure(ev, burner_label, res, sw, args.threshold)
    out = args.out or Path("outputs") / f"whatif{args.rank}.html"
    path = write_figure(fig, f"What-if: {label_a} x {label_b}", out)
    print(f"Wrote {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``conjunction`` command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s"
    )
    handlers = {
        "fetch": cmd_fetch, "run": cmd_run, "plot": cmd_plot, "plot-all": cmd_plot_all,
        "whatif": cmd_whatif,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
