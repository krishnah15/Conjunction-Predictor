"""Benchmarks for the screening pipeline (spec Phase 9).

Offline: it reads cached GP CSV files (default ``data/cache/*.csv``) and never
downloads. Every number it prints is measured on this machine.

Subcommands:
    ladder   KD-tree pipeline vs brute-force all-pairs screening for growing N.
    steps    Step-size sweep on the same data; checks the event sets agree.
    workers  Wall-clock time for several worker counts; checks identical events.
    apcheck  Measured radius range of every object vs its mean perigee/apogee.
    profile  cProfile of one pipeline run.

Example:
    python benchmarks/bench.py ladder --hours 1 --sizes 500 1000 2000 4000 0
"""

from __future__ import annotations

import argparse
import cProfile
import ctypes
import json
import os
import platform
import pstats
import sys
import time
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sgp4
from sgp4.api import SatrecArray

from conjunction.bruteforce import iter_satrec_steps, scan_local_minima
from conjunction.catalog import build_satrecs, load_catalog
from conjunction.cli import parse_utc
from conjunction.pipeline import run_screening
from conjunction.propagate import propagate_block
from conjunction.screening import ScreenParams
from conjunction.timegrid import TimeGrid

DEFAULT_START = "2026-12-12T00:00:00Z"
OUT_DIR = Path("outputs/bench")


# ---------------------------------------------------------------- machine info


def _cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        )
        return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _ram_gb() -> float:
    if sys.platform == "win32":

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(MemoryStatusEx)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullTotalPhys / 1024**3
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3


def machine_info() -> dict[str, str]:
    """CPU, logical cores, RAM, OS and library versions of this machine."""
    return {
        "cpu": _cpu_name(),
        "logical_cores": str(os.cpu_count()),
        "ram_gb": f"{_ram_gb():.1f}",
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sgp4": sgp4.__version__,
        "pandas": pd.__version__,
    }


# ---------------------------------------------------------------- helpers


def load(csv_paths: Sequence[Path]) -> tuple[pd.DataFrame, list]:
    paths = list(csv_paths) or sorted(Path("data/cache").glob("*.csv"))
    if not paths:
        sys.exit("no CSV files: pass --csv or run `conjunction fetch` first")
    return build_satrecs(load_catalog(paths))


def subset(df: pd.DataFrame, sats: list, n: int, seed: int) -> tuple[pd.DataFrame, list]:
    """Random subset of ``n`` objects (0 or >= len means all), in catalog order."""
    if n <= 0 or n >= len(sats):
        return df, sats
    idx = np.sort(np.random.default_rng(seed).choice(len(sats), size=n, replace=False))
    return df.iloc[idx].reset_index(drop=True), [sats[i] for i in idx]


def event_keys(events) -> list[tuple[int, int, float, float]]:
    return [(e.norad_a, e.norad_b, e.tca_offset_s, e.miss_km) for e in events]


def match_events(a, b, tca_tol_s: float = 0.5, miss_tol_km: float = 0.01) -> tuple[int, int, int]:
    """One-to-one matching per pair. Returns (matched, only_in_a, only_in_b)."""
    pool: dict[tuple[int, int], list] = {}
    for e in b:
        pool.setdefault((e.norad_a, e.norad_b), []).append(e)
    matched = 0
    for e in a:
        cands = pool.get((e.norad_a, e.norad_b), [])
        hit = next(
            (
                c
                for c in cands
                if abs(c.tca_offset_s - e.tca_offset_s) <= tca_tol_s
                and abs(c.miss_km - e.miss_km) <= miss_tol_km
            ),
            None,
        )
        if hit is not None:
            cands.remove(hit)
            matched += 1
    return matched, len(a) - matched, len(b) - matched


def md_table(rows: list[dict], columns: Sequence[str]) -> str:
    def fmt(v) -> str:
        if isinstance(v, float):
            return f"{v:.3f}" if abs(v) < 1e5 else f"{v:.3e}"
        return str(v)

    out = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    out += ["| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join(out)


def save(name: str, header: dict, rows: list[dict], columns: Sequence[str]) -> None:
    """Print the table and save it (Markdown + JSON) under outputs/bench/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(f"- {k}: {v}" for k, v in header.items()) + "\n\n" + md_table(rows, columns)
    print("\n" + text)
    (OUT_DIR / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    payload = {"header": header, "machine": machine_info(), "rows": rows}
    (OUT_DIR / f"{name}.json").write_text(json.dumps(payload, indent=2, default=str), "utf-8")
    print(f"\nsaved {OUT_DIR / name}.md and .json")


def pipeline_row(stats, wall_s: float) -> dict:
    return {
        "n_objects": stats.n_objects,
        "steps": stats.n_steps,
        "candidates": stats.n_candidates,
        "events": stats.n_events,
        "prop_s": stats.t_propagation_s,
        "screen_s": stats.t_screening_s,
        "refine_s": stats.t_refinement_s,
        "wall_s": wall_s,
    }


def run_kwargs(args: argparse.Namespace) -> dict:
    kw: dict = {}
    if getattr(args, "workers", None) is not None:
        kw["workers"] = args.workers
    if getattr(args, "no_ap_filter", False):
        kw["ap_filter"] = False
    if getattr(args, "no_linear_prefilter", False):
        kw["linear_prefilter"] = False
    return kw


# ---------------------------------------------------------------- subcommands


def _timed_steps(sats: list, grid: TimeGrid, acc: list[float]) -> Iterator:
    """Wrap iter_satrec_steps, accumulating time spent propagating into ``acc[0]``."""
    it = iter_satrec_steps(sats, grid)
    while True:
        t0 = time.perf_counter()
        try:
            item = next(it)
        except StopIteration:
            return
        acc[0] += time.perf_counter() - t0
        yield item


def cmd_ladder(args: argparse.Namespace) -> None:
    df, sats = load(args.csv)
    start = parse_utc(args.start)
    rows = []
    for n in args.sizes:
        d, s = subset(df, sats, n, args.seed)
        grid = TimeGrid.from_horizon(start, args.hours * 3600.0, args.step)
        params = ScreenParams(threshold_km=args.threshold, step_s=args.step)
        t0 = time.perf_counter()
        _, stats = run_screening(s, d, grid, params, **run_kwargs(args))
        row = pipeline_row(stats, time.perf_counter() - t0)

        if len(s) <= args.bf_max_n:
            prop = [0.0]
            flag_km = args.threshold + 20.0 * args.step  # oracle flag radius (bruteforce.py)
            t0 = time.perf_counter()
            bi, _, _ = scan_local_minima(_timed_steps(s, grid, prop), len(s), flag_km)
            total = time.perf_counter() - t0
            row["bf_screen_s"] = total - prop[0]
            row["bf_flagged"] = int(bi.size)
            row["screen_speedup"] = row["bf_screen_s"] / max(row["screen_s"], 1e-9)
        else:
            row["bf_screen_s"] = "not run"
        rows.append(row)
        print(f"N={len(s)} done: {row}", flush=True)

    header = {
        "command": "ladder",
        "start": args.start,
        "hours": args.hours,
        "step_s": args.step,
        "threshold_km": args.threshold,
        "subset_seed": args.seed,
        "run_kwargs": run_kwargs(args),
    }
    cols = [
        "n_objects", "steps", "prop_s", "screen_s", "refine_s", "wall_s", "candidates",
        "events", "bf_screen_s", "bf_flagged", "screen_speedup",
    ]
    save(args.name or "ladder", header, rows, cols)


def cmd_steps(args: argparse.Namespace) -> None:
    df, sats = load(args.csv)
    df, sats = subset(df, sats, args.n, args.seed)
    start = parse_utc(args.start)
    rows, results = [], {}
    for step in args.steps:
        grid = TimeGrid.from_horizon(start, args.hours * 3600.0, step)
        params = ScreenParams(threshold_km=args.threshold, step_s=step)
        t0 = time.perf_counter()
        events, stats = run_screening(sats, df, grid, params, **run_kwargs(args))
        row = pipeline_row(stats, time.perf_counter() - t0)
        row["step_s"] = step
        row["radius_km"] = params.screening_radius_km
        results[step] = events
        rows.append(row)
        print(f"step={step} done: {row}", flush=True)
    ref_step = args.steps[0]
    for row in rows:
        m, oa, ob = match_events(results[row["step_s"]], results[ref_step])
        row[f"match_vs_{ref_step:g}s"] = f"{m} matched, {oa}+{ob} unmatched"
    header = {
        "command": "steps", "start": args.start, "hours": args.hours,
        "threshold_km": args.threshold, "n_requested": args.n, "subset_seed": args.seed,
        "run_kwargs": run_kwargs(args),
    }
    cols = [
        "step_s", "radius_km", "n_objects", "steps", "prop_s", "screen_s", "refine_s",
        "wall_s", "candidates", "events", f"match_vs_{ref_step:g}s",
    ]
    save(args.name or "steps", header, rows, cols)


def cmd_workers(args: argparse.Namespace) -> None:
    df, sats = load(args.csv)
    df, sats = subset(df, sats, args.n, args.seed)
    start = parse_utc(args.start)
    grid = TimeGrid.from_horizon(start, args.hours * 3600.0, args.step)
    params = ScreenParams(threshold_km=args.threshold, step_s=args.step)
    rows, ref = [], None
    for w in args.counts:
        t0 = time.perf_counter()
        kw = run_kwargs(args) | {"workers": w}
        events, stats = run_screening(sats, df, grid, params, **kw)
        row = pipeline_row(stats, time.perf_counter() - t0)
        row["workers"] = w
        keys = event_keys(events)
        ref = keys if ref is None else ref
        row["identical_to_first"] = keys == ref
        rows.append(row)
        print(f"workers={w} done: {row}", flush=True)
    header = {
        "command": "workers", "start": args.start, "hours": args.hours, "step_s": args.step,
        "threshold_km": args.threshold, "n_requested": args.n, "subset_seed": args.seed,
        "note": "prop_s/screen_s/refine_s are summed over workers (CPU-side); wall_s is elapsed",
    }
    cols = [
        "workers", "n_objects", "steps", "wall_s", "prop_s", "screen_s", "refine_s",
        "candidates", "events", "identical_to_first",
    ]
    save(args.name or "workers", header, rows, cols)


def cmd_apcheck(args: argparse.Namespace) -> None:
    """Measure how far each object's sampled radius goes outside [perigee, apogee]."""
    from conjunction.filters import perigee_apogee_km

    df, sats = load(args.csv)
    start = parse_utc(args.start)
    grid = TimeGrid.from_horizon(start, args.hours * 3600.0, args.step)
    peri, apo = perigee_apogee_km(df["MEAN_MOTION"].to_numpy(), df["ECCENTRICITY"].to_numpy())
    r_min = np.full(len(sats), np.inf)
    r_max = np.full(len(sats), -np.inf)
    arr = SatrecArray(sats)
    block = 200
    for k0 in range(0, grid.n_steps, block):
        pos, _, valid = propagate_block(arr, grid, k0, min(k0 + block, grid.n_steps))
        r = np.linalg.norm(pos, axis=2)
        r_min = np.minimum(r_min, np.where(valid, r, np.inf).min(axis=1))
        r_max = np.maximum(r_max, np.where(valid, r, -np.inf).max(axis=1))
    ok = np.isfinite(r_min)
    below = (peri - r_min)[ok]  # > 0: object went below its mean perigee radius
    above = (r_max - apo)[ok]  # > 0: object went above its mean apogee radius
    worst_lo = int(np.argmax(below))
    worst_hi = int(np.argmax(above))
    names = df["OBJECT_NAME"].to_numpy()[ok]
    norad = df["NORAD_CAT_ID"].to_numpy()[ok]
    rows = [
        {
            "quantity": "perigee_r - min sampled r (km)",
            "max": float(below.max()),
            "p99.9": float(np.quantile(below, 0.999)),
            "p99": float(np.quantile(below, 0.99)),
            "median": float(np.median(below)),
            "worst_object": f"{norad[worst_lo]} {names[worst_lo]}",
        },
        {
            "quantity": "max sampled r - apogee_r (km)",
            "max": float(above.max()),
            "p99.9": float(np.quantile(above, 0.999)),
            "p99": float(np.quantile(above, 0.99)),
            "median": float(np.median(above)),
            "worst_object": f"{norad[worst_hi]} {names[worst_hi]}",
        },
    ]
    header = {
        "command": "apcheck", "start": args.start, "hours": args.hours, "step_s": args.step,
        "n_objects_with_valid_samples": int(ok.sum()),
        "note": "positive = sampled radius outside the mean [perigee, apogee] band",
    }
    save(args.name or "apcheck", header, rows, ["quantity", "max", "p99.9", "p99", "median",
                                                "worst_object"])


def cmd_profile(args: argparse.Namespace) -> None:
    df, sats = load(args.csv)
    df, sats = subset(df, sats, args.n, args.seed)
    start = parse_utc(args.start)
    grid = TimeGrid.from_horizon(start, args.hours * 3600.0, args.step)
    params = ScreenParams(threshold_km=args.threshold, step_s=args.step)
    prof = cProfile.Profile()
    prof.enable()
    _, stats = run_screening(sats, df, grid, params, **run_kwargs(args))
    prof.disable()
    print("\n".join(stats.lines()))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.name or 'profile'}.txt"
    with out.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(stats.lines()) + "\n\n")
        pstats.Stats(prof, stream=fh).sort_stats("tottime").print_stats(25)
    pstats.Stats(prof).sort_stats("tottime").print_stats(15)
    print(f"saved {out}")


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser, with_n: bool = True) -> None:
        sp.add_argument("--csv", type=Path, action="append", default=[], help="GP CSV file(s)")
        sp.add_argument("--start", default=DEFAULT_START, help="window start (ISO 8601 UTC)")
        sp.add_argument("--hours", type=float, default=1.0)
        sp.add_argument("--threshold", type=float, default=5.0)
        sp.add_argument("--seed", type=int, default=0, help="seed for random subsets")
        sp.add_argument("--name", default=None, help="output file stem under outputs/bench/")
        sp.add_argument("--no-ap-filter", action="store_true")
        sp.add_argument("--no-linear-prefilter", action="store_true")
        if with_n:
            sp.add_argument("--n", type=int, default=0, help="objects (0 = all)")

    sp = sub.add_parser("ladder")
    common(sp, with_n=False)
    sp.add_argument("--step", type=float, default=10.0)
    sp.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 2000, 4000, 0])
    sp.add_argument("--bf-max-n", type=int, default=4000, help="largest N for brute force")
    sp.add_argument("--workers", type=int, default=None)
    sp.set_defaults(func=cmd_ladder)

    sp = sub.add_parser("steps")
    common(sp)
    sp.add_argument("--steps", type=float, nargs="+", default=[5.0, 10.0, 20.0, 30.0])
    sp.add_argument("--workers", type=int, default=None)
    sp.set_defaults(func=cmd_steps)

    sp = sub.add_parser("workers")
    common(sp)
    sp.add_argument("--step", type=float, default=10.0)
    sp.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4, 6])
    sp.set_defaults(func=cmd_workers)

    sp = sub.add_parser("apcheck")
    common(sp, with_n=False)
    sp.add_argument("--step", type=float, default=60.0)
    sp.set_defaults(func=cmd_apcheck)

    sp = sub.add_parser("profile")
    common(sp)
    sp.add_argument("--step", type=float, default=10.0)
    sp.add_argument("--workers", type=int, default=None)
    sp.set_defaults(func=cmd_profile)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    print("machine:", json.dumps(machine_info()), flush=True)
    print("run at:", datetime.now().astimezone().isoformat(timespec="seconds"), flush=True)
    args.func(args)


if __name__ == "__main__":
    main()
