"""Phase 7b: compare our predictions with CelesTrak SOCRATES Plus reports.

SOCRATES Plus screens all active payloads against the full public catalog
with STK/CAT and SGP4 (threshold 5 km, 7-day interval). Its documented query
interface ``table-socrates.php`` returns an HTML table (max 1,000 rows); this
module fetches one such report (cached), parses it, and checks which of its
events our pipeline predicts.

Because screening, local-minimum detection and refinement are all pairwise,
running the pipeline on only the objects that appear in the SOCRATES events
gives exactly the same results for those pairs as a full-catalog run.
"""

from __future__ import annotations

import argparse
import html
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from conjunction.catalog import (
    DEFAULT_CACHE_DIR,
    USER_AGENT,
    _use_os_trust_store,
    _write_atomic,
    build_satrecs,
    epoch_age_days,
    fetch_group,
    load_catalog,
)
from conjunction.cli import parse_utc
from conjunction.pipeline import run_screening
from conjunction.screening import ScreenParams
from conjunction.timegrid import TimeGrid

SOCRATES_URL = "https://celestrak.org/socrates/table-socrates.php?NAME=,&ORDER={order}&MAX={max_rows}"
SOCRATES_CACHE_DIR = DEFAULT_CACHE_DIR / "socrates"
DEFAULT_GROUPS = [
    "active",
    "cosmos-2251-debris",
    "iridium-33-debris",
    "fengyun-1c-debris",
    "cosmos-1408-debris",
]

_TS_FMT = "%Y %b %d %H:%M:%S"
_ROW_RE = re.compile(r"<tr[^>]*align=center[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
_TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class SocratesMeta:
    """Run information printed at the top of a SOCRATES report (all UTC)."""

    data_current_utc: datetime
    start_utc: datetime
    stop_utc: datetime
    threshold_km: float


# ---------------------------------------------------------------------- fetch


def fetch_socrates(
    order: str = "MINRANGE",
    max_rows: int = 999,
    cache_dir: Path = SOCRATES_CACHE_DIR,
    max_age_hours: float = 2.0,
) -> Path:
    """Fetch (or reuse a cached) SOCRATES report table as HTML; return the file path."""
    path = Path(cache_dir) / f"socrates-{order.lower()}-{max_rows}.html"
    if path.is_file() and time.time() - path.stat().st_mtime < max_age_hours * 3600.0:
        return path
    _use_os_trust_store()
    url = SOCRATES_URL.format(order=order, max_rows=max_rows)
    response = requests.get(url, timeout=60, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    if "Computation Interval" not in response.text:
        raise RuntimeError(f"Unexpected SOCRATES response. First 200 characters: {response.text[:200]!r}")
    _write_atomic(path, response.content)
    return path


# ---------------------------------------------------------------------- parse


def _cell_text(cell_html: str) -> str:
    return html.unescape(_TAG_RE.sub("", cell_html)).strip()


def _parse_ts(text: str) -> datetime:
    return datetime.strptime(text.strip(), _TS_FMT).replace(tzinfo=timezone.utc)


def parse_meta(page: str) -> SocratesMeta:
    """Extract data time, computation interval and threshold from a report page."""
    text = re.sub(r"\s+", " ", _TAG_RE.sub(" ", page))
    current = re.search(r"Data current as of (\d{4} \w{3} \d{2} \d{2}:\d{2}:\d{2}) UTC", text)
    interval = re.search(
        r"Start = (\d{4} \w{3} \d{2} \d{2}:\d{2}:\d{2}) UTC, Stop = (\d{4} \w{3} \d{2} \d{2}:\d{2}:\d{2}) UTC",
        text,
    )
    threshold = re.search(r"Computation Threshold: ([\d.]+) km", text)
    if not (current and interval and threshold):
        raise ValueError("SOCRATES page header not recognized")
    return SocratesMeta(
        data_current_utc=_parse_ts(current.group(1)),
        start_utc=_parse_ts(interval.group(1)),
        stop_utc=_parse_ts(interval.group(2)),
        threshold_km=float(threshold.group(1)),
    )


def parse_events(page: str) -> pd.DataFrame:
    """Parse the conjunction table: two ``<tr>`` rows per event.

    Row 1: button, NORAD 1, name 1, days since epoch 1, TCA, min range, rel speed.
    Row 2: button, NORAD 2, name 2, days since epoch 2, max probability, dilution.
    """
    table_at = page.find('class="center outline"')
    if table_at < 0:
        raise ValueError("SOCRATES conjunction table not found")
    table = page[table_at:]
    rows = [[_cell_text(c) for c in _TD_RE.findall(r)] for r in _ROW_RE.findall(table)]
    if len(rows) % 2:
        raise ValueError(f"odd number of SOCRATES table rows ({len(rows)})")
    records = []
    for first, second in zip(rows[0::2], rows[1::2]):
        if len(first) != 7 or len(second) != 6:
            raise ValueError(f"unexpected SOCRATES row layout: {first} / {second}")
        records.append(
            {
                "norad_1": int(first[1]),
                "name_1": first[2],
                "dse_1": float(first[3]),
                "norad_2": int(second[1]),
                "name_2": second[2],
                "dse_2": float(second[3]),
                "tca_utc": datetime.strptime(first[4], "%Y-%m-%d %H:%M:%S.%f").replace(
                    tzinfo=timezone.utc
                ),
                "min_range_km": float(first[5]),
                "rel_speed_kms": float(first[6]),
                "max_prob": float(second[4]),
                "dilution_km": float(second[5]),
            }
        )
    return pd.DataFrame.from_records(records)


# -------------------------------------------------------------------- compare


def compare(
    soc: pd.DataFrame,
    catalog_df: pd.DataFrame,
    satrecs: list,
    start: datetime,
    hours: float,
    step_s: float = 10.0,
    threshold_km: float = 5.0,
    min_rel_speed_kms: float = 0.05,
    max_epoch_age_days: float = 30.0,
    wide_threshold_km: float = 50.0,
    match_tol_s: float = 300.0,
) -> pd.DataFrame:
    """Classify each SOCRATES event inside ``[start, start + hours)`` against our predictions.

    Our pipeline runs with ``wide_threshold_km`` on the involved objects only,
    so that for SOCRATES events we predict slightly beyond ``threshold_km`` the
    difference is measured rather than hidden. Statuses:

    - ``found``: same pair, |dTCA| <= ``match_tol_s``, our miss <= ``threshold_km``.
    - ``found_beyond_threshold``: matched, but our miss is above ``threshold_km``.
    - ``not_found``: both objects screened, no matching event within ``wide_threshold_km``.
    - ``co_orbit``: SOCRATES relative speed below ``min_rel_speed_kms`` (our co-orbit filter).
    - ``not_in_catalog``: at least one object is not in our catalog.
    - ``stale_elements``: dropped by our ``max_epoch_age_days`` filter.
    """
    stop = start + timedelta(hours=hours)
    win = soc[(soc["tca_utc"] >= start) & (soc["tca_utc"] < stop)].copy().reset_index(drop=True)
    norad_to_idx = {int(n): k for k, n in enumerate(catalog_df["NORAD_CAT_ID"])}
    ages = epoch_age_days(catalog_df, start).to_numpy()

    def status_pre(row) -> str | None:
        if row.norad_1 not in norad_to_idx or row.norad_2 not in norad_to_idx:
            return "not_in_catalog"
        if max(ages[norad_to_idx[row.norad_1]], ages[norad_to_idx[row.norad_2]]) > max_epoch_age_days:
            return "stale_elements"
        if row.rel_speed_kms < min_rel_speed_kms:
            return "co_orbit"
        return None

    win["status"] = [status_pre(r) for r in win.itertuples()]
    todo = win[win["status"].isna()]
    involved = sorted({norad_to_idx[n] for n in pd.concat([todo["norad_1"], todo["norad_2"]])})

    ours: dict[tuple[int, int], list] = {}
    if len(involved) >= 2:
        sub_df = catalog_df.iloc[involved].reset_index(drop=True)
        sub_sats = [satrecs[k] for k in involved]
        grid = TimeGrid.from_horizon(start, hours * 3600.0, step_s)
        params = ScreenParams(wide_threshold_km, step_s, min_rel_speed_kms=min_rel_speed_kms)
        events, _ = run_screening(sub_sats, sub_df, grid, params)
        for e in events:
            ours.setdefault((e.norad_a, e.norad_b), []).append(e)

    for col in ("our_tca_utc", "our_miss_km", "our_rel_speed_kms", "dtca_s", "dmiss_km"):
        win[col] = np.nan
    win["our_tca_utc"] = win["our_tca_utc"].astype(object)
    for k, row in todo.iterrows():
        pair = tuple(sorted((int(row.norad_1), int(row.norad_2))))
        best = min(
            ours.get(pair, []),
            key=lambda e: abs((e.tca_utc - row.tca_utc).total_seconds()),
            default=None,
        )
        if best is None or abs((best.tca_utc - row.tca_utc).total_seconds()) > match_tol_s:
            win.at[k, "status"] = "not_found"
            continue
        win.at[k, "status"] = "found" if best.miss_km <= threshold_km else "found_beyond_threshold"
        win.at[k, "our_tca_utc"] = best.tca_utc
        win.at[k, "our_miss_km"] = best.miss_km
        win.at[k, "our_rel_speed_kms"] = best.rel_speed_kms
        win.at[k, "dtca_s"] = (best.tca_utc - row.tca_utc).total_seconds()
        win.at[k, "dmiss_km"] = best.miss_km - row.min_range_km
    return win


def main(argv: list[str] | None = None) -> int:
    """CLI: fetch a SOCRATES report, compare a window, print a summary, write a CSV."""
    parser = argparse.ArgumentParser(description="Compare predictions with CelesTrak SOCRATES Plus.")
    parser.add_argument("--group", action="append", default=None, help="CelesTrak group (repeatable)")
    parser.add_argument("--start", type=parse_utc, required=True, help="window start (ISO 8601)")
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--max-rows", type=int, default=999)
    parser.add_argument(
        "--order", choices=["RELSPEED", "MINRANGE", "MAXPROB", "TCA", "SSC"], default="RELSPEED",
        help="SOCRATES sort order; MINRANGE is dominated by docked objects (see docs/VALIDATION.md)",
    )
    parser.add_argument(
        "--max-age-hours", type=float, default=2.0,
        help="reuse cached SOCRATES and GP files younger than this (use a large value to stay offline)",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/socrates_comparison.csv"))
    args = parser.parse_args(argv)

    page = fetch_socrates(
        order=args.order, max_rows=args.max_rows, max_age_hours=args.max_age_hours
    ).read_text(encoding="utf-8")
    meta = parse_meta(page)
    soc = parse_events(page)
    groups = args.group or DEFAULT_GROUPS
    paths = [fetch_group(g, max_age_hours=args.max_age_hours) for g in groups]
    df, sats = build_satrecs(load_catalog(paths))
    newest_epoch = df["EPOCH"].max()

    result = compare(soc, df, sats, args.start, args.hours)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False, lineterminator="\n")

    print(f"SOCRATES data current as of {meta.data_current_utc:%Y-%m-%d %H:%M:%S} UTC; interval "
          f"{meta.start_utc:%Y-%m-%d %H:%M} to {meta.stop_utc:%Y-%m-%d %H:%M} UTC; "
          f"threshold {meta.threshold_km} km; rows fetched: {len(soc)} (ORDER={args.order})")
    print(f"Our catalog: {len(df)} objects from {', '.join(groups)}; newest epoch {newest_epoch}")
    print(f"Window: {args.start:%Y-%m-%d %H:%M} UTC + {args.hours:g} h -> {len(result)} SOCRATES events")
    print(result["status"].value_counts().to_string())
    matched = result[result["status"].isin(["found", "found_beyond_threshold"])]
    if len(matched):
        print(f"Matched: |dTCA| median {matched['dtca_s'].abs().median():.3f} s, "
              f"max {matched['dtca_s'].abs().max():.3f} s; |dmiss| median "
              f"{matched['dmiss_km'].abs().median():.3f} km, max {matched['dmiss_km'].abs().max():.3f} km")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
