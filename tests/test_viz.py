"""Tests for the HTML event plots (spec Phase 10). Skipped without plotly."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plotly")

from conjunction import cli
from conjunction.catalog import build_satrecs, load_catalog
from conjunction.pipeline import run_screening, write_events_csv
from conjunction.screening import ScreenParams
from conjunction.timegrid import TimeGrid
from conjunction.viz import (
    FONT_LINKS,
    FONT_WAIT_MS,
    build_event_figure,
    event_from_row,
    event_track,
    plot_event,
)

DEBRIS = Path(__file__).parent / "fixtures" / "debris_300.csv"
START = datetime(2026, 12, 11, 6, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def run():
    df, sats = build_satrecs(load_catalog([DEBRIS]))
    grid = TimeGrid.from_horizon(START, 3 * 3600.0, 10.0)
    events, _ = run_screening(sats, df, grid, ScreenParams(threshold_km=30.0, step_s=10.0))
    assert len(events) >= 5
    return df, sats, grid, events


def test_plot_event_writes_self_contained_html(run, tmp_path: Path) -> None:
    _, sats, grid, events = run
    out = plot_event(events[0], grid, sats, window_s=120.0, out_path=tmp_path / "sub" / "e.html")
    html = out.read_text(encoding="utf-8")
    assert out.stat().st_size > 100_000  # plotly.js is embedded
    assert "<script src=" not in html  # no external scripts: opens offline
    assert events[0].name_a in html and f"{events[0].miss_km:.3f} km" in html


def test_plot_uses_montserrat_with_offline_fallback(run, tmp_path: Path) -> None:
    _, sats, grid, events = run
    html = plot_event(events[0], grid, sats, window_s=30.0, out_path=tmp_path / "f.html").read_text(
        encoding="utf-8"
    )
    head = html[: html.index("</head>")]
    assert FONT_LINKS in head  # the user's Google Fonts links, in <head>
    assert '"family":"Montserrat, Arial, sans-serif"' in html  # Plotly layout font
    # First draw waits for the font but is capped, so the plot still appears offline.
    assert 'document.fonts.load("400 12px Montserrat")' in html
    assert f"setTimeout(draw, {FONT_WAIT_MS})" in html
    assert "Plotly.redraw" not in html  # redrawing crashed the page in the browser pane
    assert html.count('id="event-plot"') == 1


@pytest.mark.parametrize("rank", [0, 1, 2, 3, 4])
def test_plotted_minimum_equals_miss(run, rank: int) -> None:
    _, sats, grid, events = run
    ev = events[rank]
    track = event_track(ev, grid, sats, window_s=600.0)
    assert track.t_rel_s.size == 1201 and 0.0 in track.t_rel_s
    assert abs(track.min_sep_km - ev.miss_km) <= 0.01
    # The figure's separation trace carries the same minimum.
    fig = build_event_figure(ev, track)
    sep_trace = next(t for t in fig.data if t.name == "Separation")
    assert abs(np.nanmin(np.asarray(sep_trace.y)) - ev.miss_km) <= 0.01


def test_track_assigns_a_and_b_by_norad(run) -> None:
    df, sats, grid, events = run
    ev = events[0]
    track = event_track(ev, grid, sats, window_s=10.0)
    idx = {int(n): k for k, n in enumerate(df["NORAD_CAT_ID"])}
    jd, fr = grid.jd_fr_at_offsets(ev.tca_offset_s)
    _, r_a, _ = sats[idx[ev.norad_a]].sgp4(float(jd[0]), float(fr[0]))
    i0 = int(np.flatnonzero(track.t_rel_s == 0.0)[0])
    np.testing.assert_allclose(track.r_a_km[i0], r_a, atol=1e-9)


def test_track_rejects_wrong_satrecs(run) -> None:
    _, sats, grid, events = run
    ev = events[0]
    others = [s for k, s in enumerate(sats) if k not in (ev.i, ev.j)]
    with pytest.raises(ValueError, match="NORAD"):
        event_track(ev, grid, others[: max(ev.i, ev.j) + 1], window_s=10.0)


def test_event_from_csv_row_round_trip(run, tmp_path: Path) -> None:
    df, sats, _, events = run
    path = write_events_csv(events, tmp_path / "events.csv")
    rows = pd.read_csv(path)
    by_norad = {int(n): s for n, s in zip(df["NORAD_CAT_ID"], sats)}
    for _, row in rows.head(5).iterrows():
        rec = event_from_row(row, by_norad)
        assert rec.matches_run
        assert abs(rec.sep_at_tca_km - row["miss_km"]) < 1e-3
        track = event_track(rec.event, rec.grid, rec.satrecs, window_s=60.0)
        assert abs(track.min_sep_km - row["miss_km"]) <= 0.01


def _write_events(run, tmp_path: Path) -> Path:
    _, _, _, events = run
    return write_events_csv(events, tmp_path / "events.csv")


def test_cli_plot_and_plot_all(run, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    events_csv = _write_events(run, tmp_path)
    out = tmp_path / "one.html"
    base = ["--events", str(events_csv), "--csv", str(DEBRIS), "--window", "60"]
    assert cli.main(["plot", *base, "--rank", "2", "--out", str(out)]) == 0
    assert out.stat().st_size > 100_000
    outdir = tmp_path / "plots"
    assert cli.main(["plot-all", *base, "--top", "3", "--outdir", str(outdir)]) == 0
    assert sorted(p.name for p in outdir.iterdir()) == [
        "event001.html", "event002.html", "event003.html"
    ]
    text = capsys.readouterr()
    assert "warning" not in text.err
    assert text.out.count("-> ") == 4


def test_cli_plot_warns_when_elements_differ(run, tmp_path: Path, capsys) -> None:
    events_csv = _write_events(run, tmp_path)
    rows = pd.read_csv(events_csv)
    rows.loc[rows["event_id"] == 1, "miss_km"] += 0.5  # as if the catalog had changed
    rows.to_csv(events_csv, index=False)
    out = tmp_path / "w.html"
    code = cli.main([
        "plot", "--events", str(events_csv), "--csv", str(DEBRIS), "--rank", "1",
        "--window", "30", "--out", str(out),
    ])
    assert code == 0 and out.exists()
    assert "element sets are probably not the ones the run used" in capsys.readouterr().err


def test_cli_plot_errors(run, tmp_path: Path, capsys) -> None:
    events_csv = _write_events(run, tmp_path)
    assert cli.main(["plot", "--events", str(events_csv), "--rank", "1"]) == 2  # no source
    assert cli.main(["plot", "--events", str(events_csv), "--csv", str(DEBRIS),
                     "--rank", "9999"]) == 2
    assert cli.main(["plot", "--events", str(tmp_path / "missing.csv"), "--csv",
                     str(DEBRIS)]) == 2
    err = capsys.readouterr().err
    assert "--group and/or --csv" in err and "no event_id 9999" in err and "not found" in err


def test_cli_whatif_writes_plot(tmp_path: Path, capsys) -> None:
    """``whatif`` writes the two-panel what-if page (small sweep to keep the test quick)."""
    df, sats = build_satrecs(load_catalog([DEBRIS]))
    keep = df["NORAD_CAT_ID"].isin([34613, 36453]).to_numpy()
    df = df[keep].reset_index(drop=True)
    sats = [s for s, k in zip(sats, keep) if k]
    tca = datetime(2026, 12, 12, 5, 59, tzinfo=timezone.utc)
    grid = TimeGrid.from_horizon(tca.replace(minute=49), 1200.0, 10.0)
    events, _ = run_screening(sats, df, grid, ScreenParams(threshold_km=5.0, step_s=10.0))
    csv = tmp_path / "events.csv"
    write_events_csv(events, csv)
    out = tmp_path / "w.html"
    code = cli.main([
        "whatif", "--events", str(csv), "--csv", str(DEBRIS), "--out", str(out),
        "--max-dv-mps", "0.2", "--max-lead-hours", "2",
    ])
    assert code == 0 and f"Wrote {out}" in capsys.readouterr().out
    html = out.read_text(encoding="utf-8")
    assert FONT_LINKS in html and "<script src=" not in html
    for text in ("What if COSMOS 2251 DEB (34613) manoeuvres?", "ILLUSTRATIVE",
                 "In-track", "Cross-track", "Radial", "5 km threshold"):
        assert text in html
    fig_json = html[html.rindex("var fig ="):]
    assert "new text" not in fig_json  # no unlabelled default annotation
