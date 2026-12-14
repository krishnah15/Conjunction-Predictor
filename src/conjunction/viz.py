"""Interactive HTML plots of single conjunctions (Plotly, optional ``viz`` extra).

Each plot is one self-contained HTML file (plotly.js embedded, no network
needed to open it) with:

- a 3D view in TEME (km): Earth sphere, both trajectories over
  ``TCA +/- window_s`` sampled every second, and markers at the TCA positions;
- separation distance vs time over the same window, with a line at TCA;
- a title with miss distance, relative speed and TCA (UTC).

The 1 s samples are centred on the TCA, so the TCA itself is a sample and the
plotted minimum separation equals the event's miss distance.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape as html_escape
from pathlib import Path

import numpy as np
from sgp4.api import Satrec

from conjunction.refine import EARTH_RADIUS_KM, Encounter
from conjunction.timegrid import TimeGrid

DEFAULT_WINDOW_S = 600.0
SAMPLE_STEP_S = 1.0

# Reference categorical palette, slots 1-2 (validated: CVD dE 26.6, normal dE 35.2).
# Orange is below 3:1 contrast on white, so both markers carry visible text labels.
COLOR_A = "#257de0"
COLOR_B = "#f47230"
COLOR_C = "#00b894"  # palette slot 3 (aqua), for a third series
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e5e5e5"
EARTH_COLOR = "#c9d6e3"
SEPARATION_COLOR = "#444444"

# Montserrat from Google Fonts. The plot itself stays self-contained (plotly.js is
# embedded); without a network connection the font stack falls back to Arial.
FONT_FAMILY = "Montserrat, Arial, sans-serif"
FONT_LINKS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    '<link href="https://fonts.googleapis.com/css2?family=Montserrat:ital,wght@0,100..900;'
    '1,100..900&display=swap" rel="stylesheet">'
)
# The first draw waits for Montserrat (at most FONT_WAIT_MS), so text drawn once,
# such as the 3D scene's labels on its WebGL canvas, uses the web font. Redrawing
# after the font arrived was tried first: it crashed the page in the browser pane.
FONT_WAIT_MS = 3000


@dataclass(frozen=True)
class EventTrack:
    """Sampled states around one event.

    Attributes:
        t_rel_s: Seconds from TCA (M,), includes 0 exactly.
        r_a_km, r_b_km: TEME positions of objects A and B (M, 3); NaN where SGP4 failed.
        sep_km: Separation |r_b - r_a| (M,); NaN where either failed.
    """

    t_rel_s: np.ndarray
    r_a_km: np.ndarray
    r_b_km: np.ndarray
    sep_km: np.ndarray

    @property
    def min_sep_km(self) -> float:
        """Smallest plotted separation, km."""
        return float(np.nanmin(self.sep_km))


def _ab_indices(event: Encounter, satrecs: Sequence[Satrec]) -> tuple[int, int]:
    """Indices of objects A and B among ``(event.i, event.j)``, matched by NORAD ID."""
    by_norad = {int(satrecs[k].satnum): k for k in (event.i, event.j)}
    try:
        return by_norad[event.norad_a], by_norad[event.norad_b]
    except KeyError as exc:
        raise ValueError(
            f"satrecs[{event.i}], satrecs[{event.j}] are NORAD {sorted(by_norad)}, "
            f"not the event's {event.norad_a} / {event.norad_b}"
        ) from exc


def event_track(
    event: Encounter,
    grid: TimeGrid,
    satrecs: Sequence[Satrec],
    window_s: float = DEFAULT_WINDOW_S,
    step_s: float = SAMPLE_STEP_S,
) -> EventTrack:
    """Propagate both objects every ``step_s`` over ``TCA +/- window_s``.

    Samples are ``TCA + k * step_s`` (k = -n..n), so the TCA is one of them.
    The window may extend beyond the screening horizon; that is fine for plotting.
    """
    if not (window_s > 0 and step_s > 0):
        raise ValueError("window_s and step_s must be > 0")
    ia, ib = _ab_indices(event, satrecs)
    n = int(np.floor(window_s / step_s + 1e-9))
    t_rel = np.arange(-n, n + 1, dtype=np.float64) * step_s
    jd, fr = grid.jd_fr_at_offsets(event.tca_offset_s + t_rel)

    def positions(sat: Satrec) -> np.ndarray:
        err, r, _ = sat.sgp4_array(jd, fr)
        r = np.array(r, dtype=np.float64)
        r[(err != 0) | ~np.isfinite(r).all(axis=1)] = np.nan
        return r

    r_a, r_b = positions(satrecs[ia]), positions(satrecs[ib])
    return EventTrack(t_rel, r_a, r_b, np.linalg.norm(r_b - r_a, axis=1))


def _earth_surface(n_lon: int = 61, n_lat: int = 31):
    import plotly.graph_objects as go

    lon = np.linspace(0.0, 2.0 * np.pi, n_lon)
    lat = np.linspace(-np.pi / 2.0, np.pi / 2.0, n_lat)
    lon_g, lat_g = np.meshgrid(lon, lat)
    return go.Surface(
        x=EARTH_RADIUS_KM * np.cos(lat_g) * np.cos(lon_g),
        y=EARTH_RADIUS_KM * np.cos(lat_g) * np.sin(lon_g),
        z=EARTH_RADIUS_KM * np.sin(lat_g),
        colorscale=[[0.0, EARTH_COLOR], [1.0, EARTH_COLOR]],
        showscale=False,
        opacity=0.45,  # labels and paths behind the Earth stay readable
        hoverinfo="skip",
        name="Earth",
        lighting={"ambient": 1.0, "diffuse": 0.0, "specular": 0.0, "fresnel": 0.0},
    )


def build_event_figure(event: Encounter, track: EventTrack, window_s: float = DEFAULT_WINDOW_S):
    """Plotly figure for one event (3D trajectories + separation vs time)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    label_a = f"{event.name_a} ({event.norad_a})"
    label_b = f"{event.name_b} ({event.norad_b})"
    tca = event.tca_utc.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " UTC"

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        column_widths=[0.58, 0.42],
        horizontal_spacing=0.06,
        subplot_titles=(
            f"Trajectories, TEME frame (km), TCA ± {window_s:g} s",
            "Separation vs time",
        ),
    )
    fig.add_trace(_earth_surface(), row=1, col=1)

    i0 = int(np.flatnonzero(track.t_rel_s == 0.0)[0])
    objects = (
        (track.r_a_km, COLOR_A, label_a, "top center"),
        (track.r_b_km, COLOR_B, label_b, "bottom center"),
    )
    for r, color, label, text_pos in objects:
        fig.add_trace(
            go.Scatter3d(
                x=r[:, 0], y=r[:, 1], z=r[:, 2],
                mode="lines",
                line={"color": color, "width": 4},
                name=label,
                legendgroup=label,
                customdata=track.t_rel_s,
                hovertemplate=(
                    f"{label}<br>t − TCA: %{{customdata:+.0f}} s<br>"
                    "x %{x:.1f}, y %{y:.1f}, z %{z:.1f} km<extra></extra>"
                ),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter3d(
                x=[r[i0, 0]], y=[r[i0, 1]], z=[r[i0, 2]],
                mode="markers+text",
                marker={"color": color, "size": 6, "line": {"color": "#ffffff", "width": 2}},
                text=[label],
                textposition=text_pos,  # A above, B below: the two points are ~miss apart
                textfont={"color": TEXT_PRIMARY, "size": 11, "family": FONT_FAMILY},
                name=f"{label} at TCA",
                legendgroup=label,
                showlegend=False,
                hovertemplate=f"{label} at TCA<br>{tca}<extra></extra>",
            ),
            row=1, col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=track.t_rel_s, y=track.sep_km,
            mode="lines",
            line={"color": SEPARATION_COLOR, "width": 2},
            name="Separation",
            showlegend=False,
            hovertemplate="t − TCA: %{x:+.0f} s<br>separation: %{y:.3f} km<extra></extra>",
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0], y=[track.sep_km[i0]],
            mode="markers+text",
            marker={"color": SEPARATION_COLOR, "size": 8, "line": {"color": "#ffffff", "width": 2}},
            text=[f"TCA, miss {event.miss_km:.3f} km"],
            textposition="top right",
            textfont={"color": TEXT_PRIMARY, "size": 11, "family": FONT_FAMILY},
            showlegend=False,
            hovertemplate=f"TCA {tca}<br>miss {event.miss_km:.3f} km<extra></extra>",
        ),
        row=1, col=2,
    )
    fig.add_vline(  # labelled by the TCA marker's text, not an annotation (avoids the title)
        x=0.0, row=1, col=2, line={"color": TEXT_SECONDARY, "width": 1, "dash": "dash"}
    )

    axis = {
        "gridcolor": GRID_COLOR, "zeroline": False, "color": TEXT_SECONDARY,
        "title_font": {"color": TEXT_SECONDARY},
    }
    fig.update_xaxes(title_text="Time from TCA (s)", row=1, col=2, **axis)
    fig.update_yaxes(title_text="Separation (km)", rangemode="tozero", row=1, col=2, **axis)
    scene_axis = {"backgroundcolor": "#ffffff", "gridcolor": GRID_COLOR, "color": TEXT_SECONDARY}
    fig.update_scenes(
        aspectmode="data",
        xaxis={"title": "x (km)", **scene_axis},
        yaxis={"title": "y (km)", **scene_axis},
        zaxis={"title": "z (km)", **scene_axis},
    )
    pc = f" · Pc {event.pc:.2e} (illustrative)" if event.pc is not None else ""
    fig.update_layout(
        title={
            "text": (
                f"{label_a} × {label_b}<br><sup>miss {event.miss_km:.3f} km · "
                f"relative speed {event.rel_speed_kms:.3f} km/s · TCA {tca}{pc}</sup>"
            ),
            "font": {"color": TEXT_PRIMARY},
        },
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"color": TEXT_PRIMARY, "family": FONT_FAMILY},
        legend={"orientation": "h", "y": -0.05, "x": 0.0},
        margin={"l": 10, "r": 20, "t": 90, "b": 40},
        height=640,
        hovermode="closest",
    )
    return fig


def plot_event(
    event: Encounter,
    grid: TimeGrid,
    satrecs: Sequence[Satrec],
    window_s: float = DEFAULT_WINDOW_S,
    out_path: Path | str = Path("outputs/event.html"),
) -> Path:
    """Write a self-contained interactive HTML plot of ``event`` and return its path.

    Args:
        event: The conjunction; ``event.i``/``event.j`` index into ``satrecs``.
        grid: The time grid the event's ``tca_offset_s`` refers to.
        satrecs: Satellites (at least indices ``event.i`` and ``event.j``).
        window_s: Half-width of the plotted window around TCA, seconds.
        out_path: HTML file to write (parent directories are created).
    """
    track = event_track(event, grid, satrecs, window_s)
    fig = build_event_figure(event, track, window_s)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    title = f"{event.name_a} ({event.norad_a}) x {event.name_b} ({event.norad_b})"
    out.write_text(figure_page(fig, title), encoding="utf-8")
    return out


def figure_page(fig, title: str) -> str:
    """Full HTML page for ``fig``: embedded plotly.js, Montserrat font links, and a
    first draw that waits for the font (up to ``FONT_WAIT_MS``; offline it falls back)."""
    from plotly.offline import get_plotlyjs

    fig_json = fig.to_json().replace("</", "<\\/")  # never end the <script> early
    height = int(fig.layout.height or 640)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html_escape(title)}</title>
{FONT_LINKS}
<style>body {{ margin: 0; font-family: {FONT_FAMILY}; }}</style>
</head>
<body>
<div id="event-plot" style="height:{height}px; width:100%;"></div>
<script>{get_plotlyjs()}</script>
<script>
(function () {{
  var fig = {fig_json};
  var drawn = false;
  function draw() {{
    if (drawn) {{ return; }}
    drawn = true;
    Plotly.newPlot("event-plot", fig.data, fig.layout, {{responsive: true}});
  }}
  var font = document.fonts ? document.fonts.load("400 12px Montserrat") : Promise.resolve();
  font.then(draw, draw);
  setTimeout(draw, {FONT_WAIT_MS});
}})();
</script>
</body>
</html>
"""


# ------------------------------------------------------------ manoeuvre what-if

#: Burn direction -> (label, colour, dash). Palette slots 1-3 in fixed order; the
#: dash and a direct label carry identity too (slots 2 and 3 are below 3:1 contrast).
DIRECTION_STYLE = {
    "radial": ("Radial", COLOR_A, "solid"),
    "intrack": ("In-track", COLOR_B, "dash"),
    "crosstrack": ("Cross-track", COLOR_C, "dot"),
}


def describe_burn(dv_rtn_mps: Sequence[float]) -> str:
    """Human-readable burn, e.g. ``+0.100 m/s in-track``."""
    parts = [
        f"{v:+.3f} m/s {DIRECTION_STYLE[d][0].lower()}"
        for d, v in zip(("radial", "intrack", "crosstrack"), dv_rtn_mps)
        if v != 0.0
    ]
    return ", ".join(parts) if parts else "no burn"


def _spread_labels(y: Sequence[float], min_gap: float) -> list[float]:
    """Label heights near ``y`` that are at least ``min_gap`` apart (order kept)."""
    order = sorted(range(len(y)), key=lambda k: y[k])
    out = list(map(float, y))
    for a, b in itertools.pairwise(order):
        out[b] = max(out[b], out[a] + min_gap)
    return out


def build_whatif_figure(event: Encounter, burner_label: str, chosen, sweep, threshold_km: float):
    """Plotly figure for a manoeuvre what-if.

    Args:
        event: The nominal event.
        burner_label: ``"NAME (NORAD)"`` of the object that burns.
        chosen: ``maneuver.WhatIfResult`` of the requested burn.
        sweep: ``maneuver.WhatIfSweep`` for the two panels.
        threshold_km: Screening threshold, drawn as a reference line.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    label_a = f"{event.name_a} ({event.norad_a})"
    label_b = f"{event.name_b} ({event.norad_b})"
    lead_h = sweep.lead_for_dv_sweep_s / 3600.0
    burn = describe_burn(sweep.dv_lead_sweep_mps)
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.09,
        subplot_titles=(
            f"Miss distance vs burn size (burn {lead_h:g} h before TCA)",
            f"Miss distance vs burn time ({burn})",
        ),
    )
    hover = "%{x:+.2f} m/s → miss %{y:.3f} km<extra>%{fullData.name}</extra>"
    label_y = _spread_labels(
        [float(sweep.miss_by_direction_km[d][-1]) for d in DIRECTION_STYLE],
        min_gap=0.07 * max(float(np.nanmax(v)) for v in sweep.miss_by_direction_km.values()),
    )
    for k, (direction, (name, color, dash)) in enumerate(DIRECTION_STYLE.items()):
        y = sweep.miss_by_direction_km[direction]
        fig.add_trace(
            go.Scatter(
                x=sweep.dv_mps, y=y, mode="lines+markers", name=f"{name} burn",
                line={"color": color, "width": 2, "dash": dash},
                marker={"color": color, "size": 6, "line": {"color": "#ffffff", "width": 1}},
                hovertemplate=hover,
            ),
            row=1, col=1,
        )
        fig.add_annotation(  # direct label at the right end of each curve
            x=float(sweep.dv_mps[-1]), y=label_y[k], text=name, showarrow=False,
            xanchor="left", xshift=8, font={"color": TEXT_PRIMARY, "size": 11},
            row=1, col=1,
        )

    pure = [d for d, v in zip(DIRECTION_STYLE, sweep.dv_lead_sweep_mps) if v != 0.0]
    lead_color = DIRECTION_STYLE[pure[0]][1] if len(pure) == 1 else SEPARATION_COLOR
    lead_dash = DIRECTION_STYLE[pure[0]][2] if len(pure) == 1 else "solid"
    fig.add_trace(
        go.Scatter(
            x=sweep.lead_h, y=sweep.miss_by_lead_km, mode="lines+markers", name=burn,
            line={"color": lead_color, "width": 2, "dash": lead_dash},
            marker={"color": lead_color, "size": 6, "line": {"color": "#ffffff", "width": 1}},
            showlegend=False,
            hovertemplate="burn %{x:.1f} h before TCA → miss %{y:.3f} km<extra></extra>",
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[chosen.lead_s / 3600.0], y=[chosen.miss_km], mode="markers+text",
            marker={"color": TEXT_PRIMARY, "size": 9, "symbol": "diamond",
                    "line": {"color": "#ffffff", "width": 2}},
            text=[f"requested: {chosen.miss_km:.3f} km"], textposition="top left",
            textfont={"color": TEXT_PRIMARY, "size": 11},
            showlegend=False,
            hovertemplate="requested burn<br>miss %{y:.3f} km<extra></extra>",
        ),
        row=1, col=2,
    )
    threshold_line = {"color": TEXT_SECONDARY, "width": 1, "dash": "dash"}
    fig.add_hline(
        y=threshold_km, row=1, col=1, line=threshold_line,
        annotation_text=f"{threshold_km:g} km threshold", annotation_position="top left",
        annotation_font={"color": TEXT_SECONDARY, "size": 10},
    )
    fig.add_hline(y=threshold_km, row=1, col=2, line=threshold_line)

    axis = {
        "gridcolor": GRID_COLOR, "zeroline": False, "color": TEXT_SECONDARY,
        "title_font": {"color": TEXT_SECONDARY},
    }
    fig.update_xaxes(title_text="Burn Δv (m/s, signed)", row=1, col=1, **axis)
    fig.update_xaxes(title_text="Burn time before TCA (hours)", row=1, col=2, **axis)
    fig.update_yaxes(title_text="New miss distance (km)", rangemode="tozero", **axis)
    shift = f"TCA {chosen.tca_shift_s:+.3f} s"
    fig.update_layout(
        title={
            "text": (
                f"What if {burner_label} manoeuvres? {label_a} × {label_b}<br><sup>"
                f"nominal miss {event.miss_km:.3f} km · requested burn "
                f"{describe_burn(chosen.dv_rtn_mps)}, {chosen.lead_s / 3600.0:g} h before TCA "
                f"→ miss {chosen.miss_km:.3f} km ({shift}) · ILLUSTRATIVE: SGP4 + two-body/J2 "
                "burn offset, not for operational use</sup>"
            ),
            "font": {"color": TEXT_PRIMARY},
        },
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font={"color": TEXT_PRIMARY, "family": FONT_FAMILY},
        legend={"orientation": "h", "y": -0.16, "x": 0.0},
        margin={"l": 60, "r": 90, "t": 100, "b": 70},
        height=560,
        hovermode="closest",
    )
    return fig


def write_figure(fig, title: str, out_path: Path | str) -> Path:
    """Write ``fig`` as a self-contained HTML page (see ``figure_page``)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(figure_page(fig, title), encoding="utf-8")
    return out


# ------------------------------------------------------------ events CSV -> plot


#: Tolerance for "the catalog still has the run's element sets", km.
RECONSTRUCT_TOL_KM = 0.01


@dataclass(frozen=True)
class ReconstructedEvent:
    """An event rebuilt from an events-CSV row, ready for ``plot_event``.

    Attributes:
        event: The encounter (``i = 0`` is object A, ``j = 1`` is object B).
        grid: One-sample grid starting at the CSV's TCA (``tca_offset_s = 0``).
        satrecs: ``[sat_a, sat_b]`` from the catalog.
        sep_at_tca_km: Separation re-propagated at the CSV's TCA. It differs
            from ``event.miss_km`` if the catalog's element sets are not the
            ones the run used.
    """

    event: Encounter
    grid: TimeGrid
    satrecs: list[Satrec]
    sep_at_tca_km: float

    @property
    def matches_run(self) -> bool:
        return abs(self.sep_at_tca_km - self.event.miss_km) <= RECONSTRUCT_TOL_KM


def event_from_row(row, satrec_by_norad: dict[int, Satrec]) -> ReconstructedEvent:
    """Rebuild one event from an events-CSV row (a pandas Series).

    Args:
        row: Row with the ``pipeline.CSV_COLUMNS`` fields.
        satrec_by_norad: Satrec per NORAD ID, built from the catalog.

    Raises:
        KeyError: If either object is not in the catalog.
    """
    import pandas as pd

    norad_a, norad_b = int(row["norad_a"]), int(row["norad_b"])
    missing = [n for n in (norad_a, norad_b) if n not in satrec_by_norad]
    if missing:
        raise KeyError(f"NORAD {missing} not in the catalog given to plot")
    tca = pd.Timestamp(row["tca_utc"]).tz_convert("UTC").to_pydatetime()
    pc = row.get("pc")
    event = Encounter(
        i=0, j=1,
        norad_a=norad_a, norad_b=norad_b,
        name_a=str(row["name_a"]), name_b=str(row["name_b"]),
        tca_offset_s=0.0, tca_utc=tca,
        miss_km=float(row["miss_km"]), rel_speed_kms=float(row["rel_speed_kms"]),
        radial_km=float(row["radial_km"]), intrack_km=float(row["intrack_km"]),
        crosstrack_km=float(row["crosstrack_km"]),
        alt_a_km=float(row["alt_a_km"]), alt_b_km=float(row["alt_b_km"]),
        epoch_age_a_days=float(row["epoch_age_a_days"]),
        epoch_age_b_days=float(row["epoch_age_b_days"]),
        pc=None if pc is None or pd.isna(pc) else float(pc),
    )
    grid = TimeGrid(start=tca, step_s=1.0, n_steps=1)
    sats = [satrec_by_norad[norad_a], satrec_by_norad[norad_b]]
    jd, fr = grid.jd_fr_at_offsets(0.0)
    states = [s.sgp4(float(jd[0]), float(fr[0])) for s in sats]
    if any(err != 0 for err, _, _ in states):
        sep = float("nan")
    else:
        sep = float(np.linalg.norm(np.subtract(states[1][1], states[0][1])))
    return ReconstructedEvent(event, grid, sats, sep)
