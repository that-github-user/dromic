"""Generate 4 publication-grade vector figures for the loxodrome-orthodrome paper.

Zero third-party plotting dependencies (Python standard library + ``dromic`` only).
Reads exact experimental metrics directly from ``paper/results.json`` and writes
deterministic, light/dark-mode safe SVG figures under ``docs/assets/`` with
automated bounding-box text-overlap verification:

- ``docs/assets/paper_fig1_multi_root_geometry.svg``
- ``docs/assets/paper_fig2_tangency_bifurcation.svg``
- ``docs/assets/paper_fig3_near_polar_accuracy.svg``
- ``docs/assets/paper_fig4_spiral_and_throughput.svg``

Usage:
    python paper/generate_figures.py
"""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dromic  # noqa: E402

PAPER_DIR = ROOT / "paper"
ASSETS_DIR = ROOT / "docs" / "assets"
RESULTS_PATH = PAPER_DIR / "results.json"

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

# Colorblind-safe publication palette (consistent with scripts/generate_charts.py)
BG = "#ffffff"
PANEL_BG = "#fafbfc"
BORDER = "#cbd5e1"
TEXT = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
SLATE = "#64748b"
BLUE = "#2563eb"
ORANGE = "#ea580c"
GREEN = "#059669"
PURPLE = "#7c3aed"
TEAL = "#0891b2"
AMBER = "#d97706"
CRIMSON = "#dc2626"

_WGS84_F = 1.0 / 298.257223563
_WGS84_E = math.sqrt(_WGS84_F * (2.0 - _WGS84_F))


def _t(
    x: float,
    y: float,
    text: str,
    *,
    size: float = 11.0,
    weight: str = "400",
    fill: str = TEXT,
    anchor: str = "start",
    halo: str | None = None,
    halo_width: float = 3.2,
    role_cls: str | None = None,
    transform: str | None = None,
) -> str:
    extra = ""
    if halo is not None:
        extra += (
            f' paint-order="stroke" stroke="{halo}" '
            f'stroke-width="{halo_width}" stroke-linejoin="round"'
        )
    if role_cls is not None:
        extra += f' class="{role_cls}"'
    if transform is not None:
        extra += f' transform="{transform}"'
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}"{extra}>{escape(text)}</text>'
    )


def _badge(
    x: float,
    y: float,
    text: str,
    *,
    anchor: str = "start",
    fill_bg: str = "#ffffff",
    stroke_bg: str = BORDER,
    fill_text: str = TEXT,
    size: float = 9.2,
) -> list[str]:
    text_w = len(text) * size * 0.56
    pad_x = 5.5
    box_w = text_w + 2.0 * pad_x
    box_h = 15.5
    if anchor == "middle":
        box_x = x - box_w / 2.0
        tx = x
    elif anchor == "end":
        box_x = x - box_w
        tx = box_x + box_w - pad_x
    else:
        box_x = x
        tx = box_x + pad_x
    box_y = y - 11.2
    return [
        f'<rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
        f'rx="3.5" fill="{fill_bg}" stroke="{stroke_bg}" stroke-width="0.9"/>',
        _t(
            tx,
            y,
            text,
            size=size,
            weight="600",
            fill=fill_text,
            anchor=anchor,
            role_cls="panel-label",
        ),
    ]


def _psi_wgs84(lat_deg: float) -> float:
    phi = math.radians(lat_deg)
    s = math.sin(phi)
    return math.asinh(math.tan(phi)) - _WGS84_E * math.atanh(_WGS84_E * s)


def _ortho_project(
    lat_deg: float,
    lon_deg: float,
    lat0_deg: float,
    lon0_deg: float,
    cx: float,
    cy: float,
    radius: float,
) -> tuple[float, float, bool]:
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    phi0 = math.radians(lat0_deg)
    lam0 = math.radians(lon0_deg)
    dl = lam - lam0
    cos_c = math.sin(phi0) * math.sin(phi) + math.cos(phi0) * math.cos(phi) * math.cos(dl)
    x = cx + radius * math.cos(phi) * math.sin(dl)
    y = cy - radius * (
        math.cos(phi0) * math.sin(phi) - math.sin(phi0) * math.cos(phi) * math.cos(dl)
    )
    return x, y, cos_c >= 0.0


def _polyline_segments(
    pts: list[tuple[float, float, bool]],
    stroke: str,
    width: float,
    dash: str = "",
    opacity: float = 1.0,
) -> list[str]:
    out: list[str] = []
    seg: list[tuple[float, float]] = []
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    op = f' stroke-opacity="{opacity:.2f}"' if opacity < 1.0 else ""

    def flush() -> None:
        if len(seg) >= 2:
            d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in seg)
            out.append(
                f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
                f'stroke-linecap="round" stroke-linejoin="round"{extra}{op}/>'
            )

    for x, y, vis in pts:
        if vis:
            seg.append((x, y))
        else:
            flush()
            seg = []
    flush()
    return out


def _sample_geod(
    lat1: float, lon1: float, lat2: float, lon2: float, n: int = 160
) -> list[tuple[float, float]]:
    lats, lons = dromic.geodesic_intermediate(lat1, lon1, lat2, lon2, n_points=n)
    return [(float(lats[i]), float(lons[i])) for i in range(len(lats))]


def _sample_rhumb(
    lat1: float, lon1: float, lat2: float, lon2: float, n: int = 160
) -> list[tuple[float, float]]:
    lats, lons = dromic.rhumb_intermediate(lat1, lon1, lat2, lon2, n_points=n)
    return [(float(lats[i]), float(lons[i])) for i in range(len(lats))]


def _unwrap_lons(pts: list[tuple[float, float]], start_lon: float) -> list[tuple[float, float]]:
    res: list[tuple[float, float]] = []
    prev = start_lon
    for la, lo in pts:
        dl = math.remainder(lo - prev, 360.0)
        cur = prev + dl
        res.append((la, cur))
        prev = cur
    return res


def build_fig1_multi_root_geometry() -> str:
    """Fig 1: Orthographic globe + unwrapped Mercator (Lambda, psi) 0/1/2/3-root geometry."""
    w, h = 960, 470
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        'aria-label="Ellipsoidal loxodrome-orthodrome 0, 1, 2, and 3-root geometry '
        'on globe and Mercator plane">',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" '
        f'fill="{BG}" stroke="{BORDER}"/>',
        _t(
            w / 2,
            26,
            "Figure 1: Ellipsoidal Geodesic Curvature and Multi-Root Geometry (WGS84)",
            size=14.0,
            weight="700",
            anchor="middle",
        ),
        _t(
            w / 2,
            44,
            "Exact WGS84 trajectories: 3-root trans-equatorial S-curve, 2-root northern arch, "
            "and 0-root disjoint parallel (Theorem 2)",
            size=10.2,
            fill=MUTED,
            anchor="middle",
        ),
    ]

    # Sample real WGS84 curves matching Exp 1 cases
    g3_raw = _sample_geod(-45.0, -63.0, 45.0, 97.0, 180)
    r3_raw = _sample_rhumb(-47.0, -53.0, 49.0, 87.0, 180)
    g2_raw = _sample_geod(30.0, 0.0, 30.0, 90.0, 120)
    r2_raw = _sample_rhumb(36.0, 0.0, 36.0, 90.0, 100)
    r0_raw = _sample_rhumb(55.0, 0.0, 55.0, 80.0, 80)

    # Exact intersection hits via dromic
    ix3_la, ix3_lo, _, _ = dromic.geodesic_rhumb_segment_intersections(
        -45.0, -63.0, 45.0, 97.0, -47.0, -53.0, 49.0, 87.0
    )
    ix2_la, ix2_lo, _, _ = dromic.geodesic_rhumb_segment_intersections(
        30.0, 0.0, 30.0, 90.0, 36.0, 0.0, 36.0, 90.0
    )

    # ---------------- LEFT PANEL: ORTHOGRAPHIC GLOBE ----------------
    cx, cy, rad = 216.0, 236.0, 146.0
    lat0, lon0 = 14.0, 22.0
    parts.append(
        f'<rect x="20" y="60" width="396" height="390" rx="8" '
        f'fill="{PANEL_BG}" stroke="{GRID}" stroke-width="1"/>'
    )
    parts.append(
        _t(218, 80, "(a) Orthographic Globe View (WGS84)", size=11.5, weight="700", anchor="middle")
    )
    parts.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" '
        f'fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.3"/>'
    )

    # Graticule parallels & meridians
    for lat_g in (-60, -30, 0, 30, 60):
        gpts = [_ortho_project(lat_g, -180 + 3 * k, lat0, lon0, cx, cy, rad) for k in range(121)]
        is_eq = lat_g == 0
        parts.extend(
            _polyline_segments(
                gpts,
                TEAL if is_eq else "#cbd5e1",
                1.3 if is_eq else 0.75,
                "" if is_eq else "3,3",
                0.75 if is_eq else 0.9,
            )
        )
    for lon_g in range(-150, 181, 30):
        mpts = [_ortho_project(-88 + 2 * k, lon_g, lat0, lon0, cx, cy, rad) for k in range(89)]
        parts.extend(_polyline_segments(mpts, "#cbd5e1", 0.7, "3,3", 0.85))

    # Plot 0-root, 2-root, 3-root curves on globe
    parts.extend(
        _polyline_segments(
            [_ortho_project(la, lo, lat0, lon0, cx, cy, rad) for la, lo in r0_raw],
            SLATE,
            1.6,
            "2,3",
        )
    )
    parts.extend(
        _polyline_segments(
            [_ortho_project(la, lo, lat0, lon0, cx, cy, rad) for la, lo in g2_raw],
            PURPLE,
            2.3,
        )
    )
    parts.extend(
        _polyline_segments(
            [_ortho_project(la, lo, lat0, lon0, cx, cy, rad) for la, lo in r2_raw],
            AMBER,
            2.0,
            "5,3",
        )
    )
    parts.extend(
        _polyline_segments(
            [_ortho_project(la, lo, lat0, lon0, cx, cy, rad) for la, lo in g3_raw],
            BLUE,
            2.5,
        )
    )
    parts.extend(
        _polyline_segments(
            [_ortho_project(la, lo, lat0, lon0, cx, cy, rad) for la, lo in r3_raw],
            ORANGE,
            2.1,
            "6,3",
        )
    )

    # Intersection markers on globe
    for i in range(len(ix3_la)):
        px, py, vis = _ortho_project(float(ix3_la[i]), float(ix3_lo[i]), lat0, lon0, cx, cy, rad)
        if vis:
            parts.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.6" '
                f'fill="{GREEN}" stroke="#ffffff" stroke-width="1.6"/>'
            )
    for i in range(len(ix2_la)):
        px, py, vis = _ortho_project(float(ix2_la[i]), float(ix2_lo[i]), lat0, lon0, cx, cy, rad)
        if vis:
            parts.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.3" '
                f'fill="{PURPLE}" stroke="#ffffff" stroke-width="1.5"/>'
            )

    # Globe equator label & bottom legend
    parts.extend(_badge(78, 286, "Equator", fill_bg="#ecfeff", stroke_bg=TEAL, fill_text=TEAL))
    # Compact legend below globe
    ly1, ly2 = 408.0, 428.0
    parts.append(
        f'<line x1="34" y1="{ly1 - 3.5}" x2="56" y2="{ly1 - 3.5}" '
        f'stroke="{BLUE}" stroke-width="2.5"/>'
    )
    parts.append(_t(61, ly1, "3-root Geodesic", size=9.2, fill=TEXT))
    parts.append(
        f'<line x1="158" y1="{ly1 - 3.5}" x2="180" y2="{ly1 - 3.5}" stroke="{ORANGE}" '
        f'stroke-width="2.1" stroke-dasharray="5,2.5"/>'
    )
    parts.append(_t(185, ly1, "3-root Rhumb", size=9.2, fill=TEXT))
    parts.append(
        f'<circle cx="284" cy="{ly1 - 3.5}" r="4.0" '
        f'fill="{GREEN}" stroke="#fff" stroke-width="1.2"/>'
    )
    parts.append(_t(293, ly1, "3-root hits (n=3)", size=9.2, fill=TEXT))

    parts.append(
        f'<line x1="34" y1="{ly2 - 3.5}" x2="56" y2="{ly2 - 3.5}" '
        f'stroke="{PURPLE}" stroke-width="2.3"/>'
    )
    parts.append(_t(61, ly2, "2-root Arch Geod.", size=9.2, fill=TEXT))
    parts.append(
        f'<line x1="158" y1="{ly2 - 3.5}" x2="180" y2="{ly2 - 3.5}" stroke="{AMBER}" '
        f'stroke-width="2.0" stroke-dasharray="5,2.5"/>'
    )
    parts.append(_t(185, ly2, "Parallel 36 deg N", size=9.2, fill=TEXT))
    parts.append(
        f'<line x1="280" y1="{ly2 - 3.5}" x2="300" y2="{ly2 - 3.5}" stroke="{SLATE}" '
        f'stroke-width="1.6" stroke-dasharray="2,2.5"/>'
    )
    parts.append(_t(305, ly2, "0-root (55 deg N)", size=9.2, fill=MUTED))

    # ---------------- RIGHT PANEL: UNWRAPPED MERCATOR (Lambda, psi) ----------------
    px0, py0, px1, py1 = 492.0, 92.0, 926.0, 388.0
    lam_min, lam_max = -72.0, 108.0
    psi_min, psi_max = -1.18, 1.38

    def mx(lam_deg: float) -> float:
        return px0 + (lam_deg - lam_min) / (lam_max - lam_min) * (px1 - px0)

    def my(psi: float) -> float:
        return py1 - (psi - psi_min) / (psi_max - psi_min) * (py1 - py0)

    parts.append(
        f'<rect x="434" y="60" width="506" height="390" rx="8" '
        f'fill="{PANEL_BG}" stroke="{GRID}" stroke-width="1"/>'
    )
    parts.append(
        _t(
            687,
            80,
            "(b) Unwrapped Mercator Plane: Curvature Sign & Inflection",
            size=11.5,
            weight="700",
            anchor="middle",
        )
    )

    # NH & SH concavity shading
    y_eq = my(0.0)
    parts.append(
        f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{px1 - px0:.1f}" '
        f'height="{y_eq - py0:.1f}" fill="#eff6ff" fill-opacity="0.55"/>'
    )
    parts.append(
        f'<rect x="{px0:.1f}" y="{y_eq:.1f}" width="{px1 - px0:.1f}" '
        f'height="{py1 - y_eq:.1f}" fill="#fff7ed" fill-opacity="0.55"/>'
    )

    # Gridlines (drawn BEFORE labels!)
    for lv in (-60, -30, 0, 30, 60, 90):
        gx = mx(lv)
        parts.append(
            f'<line class="panel-grid" x1="{gx:.1f}" y1="{py0:.1f}" '
            f'x2="{gx:.1f}" y2="{py1:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(gx, py1 + 15, f"{lv}°", size=9.2, fill=MUTED, anchor="middle"))
    for pv in (-1.0, -0.5, 0.0, 0.5, 1.0):
        gy = my(pv)
        col = TEAL if pv == 0.0 else GRID
        sw = 1.4 if pv == 0.0 else 1.0
        parts.append(
            f'<line class="panel-grid" x1="{px0:.1f}" y1="{gy:.1f}" '
            f'x2="{px1:.1f}" y2="{gy:.1f}" stroke="{col}" stroke-width="{sw}"/>'
        )
        parts.append(_t(px0 - 7, gy + 3.5, f"{pv:.1f}", size=9.2, fill=MUTED, anchor="end"))

    parts.append(
        f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{px1 - px0:.1f}" '
        f'height="{py1 - py0:.1f}" fill="none" stroke="{BORDER}" stroke-width="1.1"/>'
    )
    parts.append(
        _t(
            (px0 + px1) / 2,
            py1 + 33,
            "Unwrapped Longitude Lambda (deg)",
            size=10.0,
            weight="600",
            fill=TEXT,
            anchor="middle",
        )
    )
    parts.append(
        _t(
            452,
            (py0 + py1) / 2,
            "Isometric Latitude psi",
            size=10.0,
            weight="600",
            fill=TEXT,
            anchor="middle",
            transform=f"rotate(-90 452 {(py0 + py1) / 2:.1f})",
        )
    )

    # Plot Mercator curves
    g3_u = _unwrap_lons(g3_raw, -63.0)
    r3_u = _unwrap_lons(r3_raw, -53.0)
    g2_u = _unwrap_lons(g2_raw, 0.0)
    r2_u = _unwrap_lons(r2_raw, 0.0)
    r0_u = _unwrap_lons(r0_raw, 0.0)

    def merc_path(pts: list[tuple[float, float]]) -> list[tuple[float, float, bool]]:
        return [(mx(lo), my(_psi_wgs84(la)), True) for la, lo in pts]

    parts.extend(_polyline_segments(merc_path(r0_u), SLATE, 1.7, "2,3"))
    parts.extend(_polyline_segments(merc_path(g2_u), PURPLE, 2.3))
    parts.extend(_polyline_segments(merc_path(r2_u), AMBER, 2.0, "5,3"))
    parts.extend(_polyline_segments(merc_path(g3_u), BLUE, 2.6))
    parts.extend(_polyline_segments(merc_path(r3_u), ORANGE, 2.1, "6,3"))

    # Mark exact intersections in Mercator plane
    for i in range(len(ix3_la)):
        la_i, lo_i = float(ix3_la[i]), float(ix3_lo[i])
        parts.append(
            f'<circle cx="{mx(lo_i):.1f}" cy="{my(_psi_wgs84(la_i)):.1f}" r="4.6" '
            f'fill="{GREEN}" stroke="#ffffff" stroke-width="1.6"/>'
        )
    for i in range(len(ix2_la)):
        la_i, lo_i = float(ix2_la[i]), float(ix2_lo[i])
        parts.append(
            f'<circle cx="{mx(lo_i):.1f}" cy="{my(_psi_wgs84(la_i)):.1f}" r="4.3" '
            f'fill="{PURPLE}" stroke="#ffffff" stroke-width="1.5"/>'
        )

    # Clean non-overlapping annotations inside Mercator panel
    parts.extend(
        _badge(
            px0 + 8,
            py0 + 18,
            "NH (psi > 0): concave down (<= 2 roots)",
            fill_bg="#eff6ff",
            stroke_bg=BLUE,
            fill_text=BLUE,
            size=8.8,
        )
    )
    parts.extend(
        _badge(
            px1 - 8,
            py1 - 10,
            "SH (psi < 0): convex up (inflection at psi = 0)",
            anchor="end",
            fill_bg="#fff7ed",
            stroke_bg=ORANGE,
            fill_text=ORANGE,
            size=8.8,
        )
    )
    parts.extend(
        _badge(
            mx(42.0),
            my(_psi_wgs84(55.0)) - 9,
            "0 roots: 55 deg N",
            anchor="middle",
            fill_bg="#f8fafc",
            stroke_bg=SLATE,
            fill_text=SLATE,
            size=8.6,
        )
    )
    parts.extend(
        _badge(
            mx(90.0),
            my(_psi_wgs84(36.0)) - 22,
            "2 roots (arch)",
            anchor="end",
            fill_bg="#f5f3ff",
            stroke_bg=PURPLE,
            fill_text=PURPLE,
            size=8.6,
        )
    )
    parts.extend(
        _badge(
            mx(-38.0),
            my(-0.18),
            "3-root S-curve",
            anchor="start",
            fill_bg="#ecfdf5",
            stroke_bg=GREEN,
            fill_text=GREEN,
            size=8.8,
        )
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_fig2_tangency_bifurcation(data: dict[str, Any]) -> str:
    """Fig 2: Log-log tangency merger error vs Delta phi (Clairaut-Mercator vs Naive Newton)."""
    w, h = 960, 470
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        'aria-label="Tangency bifurcation error versus offset comparing '
        'Clairaut-Mercator and Naive Newton">',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" '
        f'fill="{BG}" stroke="{BORDER}"/>',
        _t(
            w / 2,
            26,
            "Figure 2: Multiplicity-2 Tangency Bifurcation — Clairaut-Mercator vs. Naive Newton",
            size=13.8,
            weight="700",
            anchor="middle",
        ),
        _t(
            w / 2,
            44,
            "Merging double roots across 12 decades of offset Delta phi "
            "(WGS84, verified against 84-digit ODE oracle)",
            size=10.1,
            fill=MUTED,
            anchor="middle",
        ),
    ]

    lx_min, lx_max = -12.3, 0.3
    ly_min, ly_max = -1.2, 10.9  # 0.06 nanometers to ~80 meters
    x_ticks = [-12, -10, -8, -6, -4, -2, 0]
    y_ticks: list[tuple[float, str]] = [
        (-1.0, "0.1"),
        (0.0, "1"),
        (2.0, "100"),
        (4.0, "1e4"),
        (6.0, "1 mm"),
        (8.0, "10 cm"),
        (10.0, "10 m"),
    ]

    panels = [
        ("parallel", "(a) Parallel Tangency (Vertex Kissing Parallel)", 76.0, 456.0),
        ("oblique_clairaut", "(b) Oblique Clairaut Tangency (azi_r = 45 deg)", 548.0, 928.0),
    ]
    py0, py1 = 88.0, 362.0

    for mode, title, px0, px1 in panels:
        rows = [r for r in data["exp2_tangency"][mode] if r["dphi_deg"] > 0.0]

        def sx(dphi: float, _x0: float = px0, _x1: float = px1) -> float:
            return _x0 + (math.log10(dphi) - lx_min) / (lx_max - lx_min) * (_x1 - _x0)

        def sy(val_nm: float) -> float:
            lv = max(ly_min, min(ly_max, math.log10(max(val_nm, 10.0**ly_min))))
            return py1 - (lv - ly_min) / (ly_max - ly_min) * (py1 - py0)

        parts.append(
            f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{px1 - px0:.1f}" '
            f'height="{py1 - py0:.1f}" fill="{PANEL_BG}" stroke="{BORDER}" stroke-width="1"/>'
        )
        parts.append(_t((px0 + px1) / 2, py0 - 11, title, size=11.0, weight="700", anchor="middle"))

        # Gridlines
        for xt in x_ticks:
            gx = sx(10.0**xt)
            parts.append(
                f'<line class="panel-grid" x1="{gx:.1f}" y1="{py0:.1f}" '
                f'x2="{gx:.1f}" y2="{py1:.1f}" stroke="{GRID}" stroke-width="1"/>'
            )
            lbl = "1" if xt == 0 else f"1e{xt}"
            parts.append(_t(gx, py1 + 15, lbl, size=8.8, fill=MUTED, anchor="middle"))
        for yt, ylbl in y_ticks:
            gy = py1 - (yt - ly_min) / (ly_max - ly_min) * (py1 - py0)
            parts.append(
                f'<line class="panel-grid" x1="{px0:.1f}" y1="{gy:.1f}" '
                f'x2="{px1:.1f}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>'
            )
            parts.append(_t(px0 - 6, gy + 3.2, ylbl, size=8.8, fill=MUTED, anchor="end"))

        # 15-nanometer Karney floor guide
        y15 = sy(15.0)
        parts.append(
            f'<line x1="{px0:.1f}" y1="{y15:.1f}" x2="{px1:.1f}" y2="{y15:.1f}" '
            f'stroke="{TEAL}" stroke-width="1.0" stroke-dasharray="4,3"/>'
        )

        # Wilkinson theoretical slope dphi^(-1/2) reference anchored at dphi=1e-4
        ref_pts: list[tuple[float, float]] = []
        c_wilk = 2.0 if mode == "parallel" else 5.5
        for xt in range(-12, 1):
            dp = 10.0**xt
            ref_pts.append((sx(dp), sy(c_wilk * (dp**-0.5))))
        d_ref = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in ref_pts)
        parts.append(
            f'<path d="{d_ref}" fill="none" stroke="{SLATE}" stroke-width="1.2" '
            f'stroke-dasharray="2,3"/>'
        )

        # Extract series
        n5_pts: list[tuple[float, float]] = []
        n1_pts: list[tuple[float, float]] = []
        rs_pos_pts: list[tuple[float, float]] = []
        rs_gap_pts: list[tuple[float, float]] = []

        for r in rows:
            dp = float(r["dphi_deg"])
            xv = sx(dp)
            n5_err = float(r["naive_newton_5start"]["max_pos_err_nanometers"])
            if math.isfinite(n5_err) and n5_err > 0:
                n5_pts.append((xv, sy(n5_err)))
            n1_err = float(r["naive_newton_1start"]["max_pos_err_nanometers"])
            if math.isfinite(n1_err) and n1_err > 0:
                n1_pts.append((xv, sy(n1_err)))
            rs_pos = float(r["dromic_rust"]["max_pos_err_nanometers"])
            rs_gap = float(r["dromic_rust"]["max_curve_cross_gap_nanometers"])
            rs_pos_pts.append((xv, sy(rs_pos)))
            rs_gap_pts.append((xv, sy(rs_gap)))

        # Draw curves
        for pts, col, sw, dash, mark in [
            (n5_pts, CRIMSON, 1.9, "6,3", "x"),
            (n1_pts, ORANGE, 1.6, "2,2", "tri"),
            (rs_pos_pts, BLUE, 2.2, "", "circ"),
            (rs_gap_pts, GREEN, 2.3, "", "sq"),
        ]:
            if len(pts) >= 2:
                d_s = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
                da = f' stroke-dasharray="{dash}"' if dash else ""
                parts.append(
                    f'<path d="{d_s}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>'
                )
            for x, y in pts:
                if mark == "circ":
                    parts.append(
                        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.1" '
                        f'fill="{col}" stroke="#fff" stroke-width="0.9"/>'
                    )
                elif mark == "sq":
                    parts.append(
                        f'<rect x="{x - 2.6:.1f}" y="{y - 2.6:.1f}" width="5.2" height="5.2" '
                        f'fill="{col}" stroke="#fff" stroke-width="0.8"/>'
                    )
                elif mark == "x":
                    parts.append(
                        f'<path d="M {x - 3:.1f} {y - 3:.1f} L {x + 3:.1f} {y + 3:.1f} '
                        f'M {x + 3:.1f} {y - 3:.1f} L {x - 3:.1f} {y + 3:.1f}" '
                        f'stroke="{col}" stroke-width="1.6"/>'
                    )
                elif mark == "tri":
                    parts.append(
                        f'<polygon points="{x:.1f},{y - 3.3:.1f} {x - 3.0:.1f},{y + 2.6:.1f} '
                        f'{x + 3.0:.1f},{y + 2.6:.1f}" fill="{col}"/>'
                    )

        parts.append(
            _t(
                (px0 + px1) / 2,
                py1 + 32,
                "Transverse Offset Delta phi (deg)",
                size=9.8,
                weight="600",
                anchor="middle",
            )
        )

        # Panel-specific clean badges
        if mode == "parallel":
            parts.extend(
                _badge(
                    px1 - 8,
                    py0 + 38,
                    "Naive 1-start: 0/13 pairs (F'=0 stall)",
                    anchor="end",
                    fill_bg="#fff7ed",
                    stroke_bg=ORANGE,
                    fill_text=ORANGE,
                    size=8.6,
                )
            )
            parts.extend(
                _badge(
                    px0 + 8,
                    py0 + 18,
                    "Naive 5-start: up to 31.6 m (5 bogus)",
                    anchor="start",
                    fill_bg="#fef2f2",
                    stroke_bg=CRIMSON,
                    fill_text=CRIMSON,
                    size=8.6,
                )
            )
            parts.extend(
                _badge(
                    px0 + 8,
                    py1 - 36,
                    "dromic gap: 0.10-1.89 nanometers (2/2)",
                    anchor="start",
                    fill_bg="#ecfdf5",
                    stroke_bg=GREEN,
                    fill_text=GREEN,
                    size=8.6,
                )
            )
        else:
            parts.extend(
                _badge(
                    px0 + 8,
                    py0 + 18,
                    "Naive 5-start: up to 7.07 m (5 bogus)",
                    anchor="start",
                    fill_bg="#fef2f2",
                    stroke_bg=CRIMSON,
                    fill_text=CRIMSON,
                    size=8.6,
                )
            )
            parts.extend(
                _badge(
                    px1 - 8,
                    py0 + 40,
                    "Wilkinson slope ~ Delta phi^(-1/2)",
                    anchor="end",
                    fill_bg="#f8fafc",
                    stroke_bg=SLATE,
                    fill_text=SLATE,
                    size=8.6,
                )
            )
            parts.extend(
                _badge(
                    px0 + 8,
                    py1 - 36,
                    "dromic gap: 0.26-2.06 nanometers (2/2)",
                    anchor="start",
                    fill_bg="#ecfdf5",
                    stroke_bg=GREEN,
                    fill_text=GREEN,
                    size=8.6,
                )
            )

    parts.append(
        _t(
            20,
            (py0 + py1) / 2,
            "Error vs. 84-Digit ODE Oracle (nanometers)",
            size=9.8,
            weight="600",
            anchor="middle",
            transform=f"rotate(-90 20 {(py0 + py1) / 2:.1f})",
        )
    )

    # Shared Legend Row
    ly = 420.0
    items = [
        (52.0, GREEN, "sq", "", "Clairaut-Mercator orthogonal gap (dromic)"),
        (308.0, BLUE, "circ", "", "Clairaut-Mercator pos error (2/2 roots)"),
        (554.0, CRIMSON, "x", "5,2.5", "Naive Newton 5-start"),
        (724.0, ORANGE, "tri", "2,2", "Naive Newton 1-start"),
    ]
    for lx, col, mk, dash, lbl in items:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{lx}" y1="{ly - 3.5}" x2="{lx + 22}" y2="{ly - 3.5}" '
            f'stroke="{col}" stroke-width="2.1"{da}/>'
        )
        if mk == "sq":
            parts.append(
                f'<rect x="{lx + 8.4}" y="{ly - 6.1}" width="5.2" height="5.2" fill="{col}"/>'
            )
        elif mk == "circ":
            parts.append(f'<circle cx="{lx + 11}" cy="{ly - 3.5}" r="3.1" fill="{col}"/>')
        elif mk == "x":
            parts.append(
                f'<path d="M {lx + 8:.1f} {ly - 6.5:.1f} L {lx + 14:.1f} {ly - 0.5:.1f} '
                f'M {lx + 14:.1f} {ly - 6.5:.1f} L {lx + 8:.1f} {ly - 0.5:.1f}" '
                f'stroke="{col}" stroke-width="1.6"/>'
            )
        elif mk == "tri":
            parts.append(
                f'<polygon points="{lx + 11:.1f},{ly - 6.8:.1f} {lx + 8:.1f},{ly - 0.9:.1f} '
                f'{lx + 14:.1f},{ly - 0.9:.1f}" fill="{col}"/>'
            )
        parts.append(_t(lx + 27, ly, lbl, size=9.2, fill=TEXT))

    parts.append(
        _t(
            w / 2,
            446,
            "At genuine 111-nanometer misses (Delta phi = -1e-12 deg), dromic reports "
            "0 false positives (20-nanometer tangency snap) while Naive Newton hallucinates "
            "1-5 roots.",
            size=9.2,
            fill=MUTED,
            anchor="middle",
        )
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_fig3_near_polar_accuracy(data: dict[str, Any]) -> str:
    """Fig 3: Near-polar sweep down to 111 micrometers from North Pole across ellipsoids."""
    w, h = 960, 440
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        'aria-label="Near-polar accuracy down to 111 micrometers from the North Pole '
        'across ellipsoids">',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" '
        f'fill="{BG}" stroke="{BORDER}"/>',
        _t(
            w / 2,
            26,
            "Figure 3: Near-Polar Conditioning Down to 111 Micrometers from the North Pole",
            size=13.8,
            weight="700",
            anchor="middle",
        ),
        _t(
            w / 2,
            44,
            "168/168 evaluations verified against 84-digit ODE oracle (Theorem 4): "
            "max error 1.523 nanometers, zero anomalies",
            size=10.1,
            fill=MUTED,
            anchor="middle",
        ),
    ]

    recs = data["exp3_near_polar"]["records"]

    # ---------------- LEFT PANEL: Delta sweep ----------------
    px0, py0, px1, py1 = 74.0, 86.0, 534.0, 344.0
    lx_min = -9.3
    y_max = 1.8

    def sx(delta: float) -> float:
        # Left = 10^0 (111 km), Right = 10^-9 (111 um) so approaching pole moves left -> right!
        return px0 + (0.3 - math.log10(delta)) / (0.3 - lx_min) * (px1 - px0)

    def sy(err_nm: float) -> float:
        return py1 - (err_nm / y_max) * (py1 - py0)

    parts.append(
        f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{px1 - px0:.1f}" '
        f'height="{py1 - py0:.1f}" fill="{PANEL_BG}" stroke="{BORDER}" stroke-width="1"/>'
    )
    parts.append(
        _t(
            (px0 + px1) / 2,
            py0 - 11,
            "(a) Max Position Error vs. Polar Clearance delta = 90 deg - phi_max",
            size=10.8,
            weight="700",
            anchor="middle",
        )
    )

    for xt in (0, -1, -2, -3, -4, -5, -6, -7, -8, -9):
        gx = sx(10.0**xt)
        parts.append(
            f'<line class="panel-grid" x1="{gx:.1f}" y1="{py0:.1f}" '
            f'x2="{gx:.1f}" y2="{py1:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        if xt in (0, -2, -4, -6, -8, -9):
            lbl = "1" if xt == 0 else f"1e{xt}"
            parts.append(_t(gx, py1 + 15, lbl, size=8.8, fill=MUTED, anchor="middle"))

    for yt in (0.0, 0.4, 0.8, 1.2, 1.6):
        gy = sy(yt)
        parts.append(
            f'<line class="panel-grid" x1="{px0:.1f}" y1="{gy:.1f}" '
            f'x2="{px1:.1f}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(px0 - 6, gy + 3.2, f"{yt:.1f}", size=8.8, fill=MUTED, anchor="end"))

    # Group max pos error per (ellipsoid, backend, delta)
    series_spec = [
        ("WGS84", "rust", BLUE, "", "circ", "WGS84 (Rust)"),
        ("Oblate+0.01", "numpy", GREEN, "5,2.5", "sq", "Oblate f=+0.01"),
        ("Prolate-0.01", "numpy", PURPLE, "2,2", "tri", "Prolate f=-0.01"),
    ]
    deltas = [10.0 ** (-k) for k in range(10)]
    for ell, be, col, dash, mk, _lbl in series_spec:
        pts: list[tuple[float, float]] = []
        for dv in deltas:
            matches = [
                r["pos_err_nanometers"]
                for r in recs
                if r["kind"] == "near_polar_unbounded"
                and r["ellipsoid"] == ell
                and r["backend"] == be
                and abs(r["delta_deg"] - dv) < dv * 1e-6
            ]
            if matches:
                pts.append((sx(dv), sy(max(matches))))
        if len(pts) >= 2:
            d_s = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
            da = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(f'<path d="{d_s}" fill="none" stroke="{col}" stroke-width="2.1"{da}/>')
        for x, y in pts:
            if mk == "circ":
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" '
                    f'fill="{col}" stroke="#fff" stroke-width="0.9"/>'
                )
            elif mk == "sq":
                parts.append(
                    f'<rect x="{x - 2.6:.1f}" y="{y - 2.6:.1f}" width="5.2" height="5.2" '
                    f'fill="{col}" stroke="#fff" stroke-width="0.8"/>'
                )
            else:
                parts.append(
                    f'<polygon points="{x:.1f},{y - 3.3:.1f} {x - 3.0:.1f},{y + 2.6:.1f} '
                    f'{x + 3.0:.1f},{y + 2.6:.1f}" fill="{col}"/>'
                )

    parts.extend(
        _badge(
            px0 + 10,
            py0 + 20,
            "Flat <= 0.81 nanometers across 9 decades (111 km -> 111 um)",
            fill_bg="#ecfdf5",
            stroke_bg=GREEN,
            fill_text=GREEN,
            size=8.8,
        )
    )
    parts.extend(
        _badge(
            px1 - 10,
            py0 + 44,
            "15-nanometer Karney floor is 18.6x above max error",
            anchor="end",
            fill_bg="#eff6ff",
            stroke_bg=BLUE,
            fill_text=BLUE,
            size=8.6,
        )
    )

    parts.append(
        _t(
            (px0 + px1) / 2,
            py1 + 33,
            "Polar Clearance delta = 90 deg - phi_max (deg, approaching pole ->)",
            size=9.6,
            weight="600",
            anchor="middle",
        )
    )
    parts.append(
        _t(
            22,
            (py0 + py1) / 2,
            "Max Surface Error vs. 84-Digit Oracle (nanometers)",
            size=9.6,
            weight="600",
            anchor="middle",
            transform=f"rotate(-90 22 {(py0 + py1) / 2:.1f})",
        )
    )

    # ---------------- RIGHT PANEL: BAR SUMMARY ACROSS POLAR FAMILIES ----------------
    rx0, ry0, rx1, ry1 = 590.0, 86.0, 932.0, 344.0
    parts.append(
        f'<rect x="{rx0:.1f}" y="{ry0:.1f}" width="{rx1 - rx0:.1f}" '
        f'height="{ry1 - ry0:.1f}" fill="{PANEL_BG}" stroke="{BORDER}" stroke-width="1"/>'
    )
    parts.append(
        _t(
            (rx0 + rx1) / 2,
            ry0 - 11,
            "(b) Worst-Case Error by Polar Regime (All 168 Cases)",
            size=10.8,
            weight="700",
            anchor="middle",
        )
    )

    bar_rows: list[tuple[str, float, str]] = [
        (
            "Oblique 35 deg (near-pole)",
            max(r["pos_err_nanometers"] for r in recs if r.get("rhumb_case") == "oblique_35"),
            BLUE,
        ),
        (
            "Oblique 70 deg (near-pole)",
            max(r["pos_err_nanometers"] for r in recs if r.get("rhumb_case") == "oblique_70"),
            TEAL,
        ),
        (
            "Parallel rhumb (near-pole)",
            max(
                r["pos_err_nanometers"]
                for r in recs
                if r.get("rhumb_case") == "parallel_near_vertex"
            ),
            GREEN,
        ),
        (
            "Meridian rhumb (near-pole)",
            max(r["pos_err_nanometers"] for r in recs if r.get("rhumb_case") == "meridian_rhumb"),
            AMBER,
        ),
        (
            "Exact meridian (WGS84)",
            max(
                r["pos_err_nanometers"]
                for r in recs
                if r["kind"] == "exact_meridian_segment" and r["ellipsoid"] == "WGS84"
            ),
            BLUE,
        ),
        (
            "Exact meridian (f=+0.01)",
            max(
                r["pos_err_nanometers"]
                for r in recs
                if r["kind"] == "exact_meridian_segment" and r["ellipsoid"] == "Oblate+0.01"
            ),
            GREEN,
        ),
        (
            "Exact meridian (f=-0.01)",
            max(
                r["pos_err_nanometers"]
                for r in recs
                if r["kind"] == "exact_meridian_segment" and r["ellipsoid"] == "Prolate-0.01"
            ),
            PURPLE,
        ),
    ]

    bar_x0 = 738.0
    bar_x1 = 918.0
    bar_max = 1.9
    for idx, (lbl, val, col) in enumerate(bar_rows):
        by = ry0 + 18.0 + idx * 33.0
        bw = (val / bar_max) * (bar_x1 - bar_x0)
        parts.append(_t(bar_x0 - 8, by + 13, lbl, size=8.9, fill=TEXT, anchor="end"))
        parts.append(
            f'<rect x="{bar_x0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="18" '
            f'rx="3" fill="{col}" fill-opacity="0.88"/>'
        )
        parts.append(_t(bar_x0 + bw + 5, by + 13, f"{val:.3f}", size=8.8, weight="600", fill=TEXT))

    parts.append(
        _t(
            (bar_x0 + bar_x1) / 2,
            ry1 + 16,
            "Max Error (nanometers)",
            size=9.4,
            weight="600",
            anchor="middle",
        )
    )

    # Bottom Legend
    ly = 406.0
    for lx, col, dash, lbl in [
        (90.0, BLUE, "", "WGS84 (Rust = NumPy, 0.000 diff)"),
        (344.0, GREEN, "5,2.5", "Oblate (f = +0.01)"),
        (518.0, PURPLE, "2,2", "Prolate (f = -0.01)"),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{lx}" y1="{ly - 3.5}" x2="{lx + 24}" y2="{ly - 3.5}" '
            f'stroke="{col}" stroke-width="2.2"{da}/>'
        )
        parts.append(_t(lx + 29, ly, lbl, size=9.3, fill=TEXT))

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_fig4_spiral_and_throughput(data: dict[str, Any]) -> str:
    """Fig 4: Left = O(1) tight spiral sheet latency vs O(cot eps); Right = Throughput scaling."""
    w, h = 960, 460
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        'aria-label="O(1) tightly-wound spiral latency versus brute force '
        'and batch throughput scaling">',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" '
        f'fill="{BG}" stroke="{BORDER}"/>',
        _t(
            w / 2,
            26,
            "Figure 4: O(1) Tightly-Wound Spiral Complexity (Theorem 5) "
            "and Batch Throughput Scaling",
            size=13.6,
            weight="700",
            anchor="middle",
        ),
        _t(
            w / 2,
            44,
            "Left: Up to 84,636 wraps (3.133 billion km), 12/12 globally optimal; "
            "Right: AMD64 32-core Rust vs. pure NumPy",
            size=10.1,
            fill=MUTED,
            anchor="middle",
        ),
    ]

    # ---------------- LEFT PANEL: SPIRAL LATENCY ----------------
    px0, py0, px1, py1 = 74.0, 88.0, 456.0, 354.0
    sp_rows = [r for r in data["exp4_spirals"]["records"] if r["regime"] == "out_of_band_spiral"]
    ly0, ly1 = 0.2, 4.8  # ~1.6 us to ~63,000 us

    def sx_sp(eps_deg: float) -> float:
        # Left = 10^0, Right = 10^-5 (tighter spiral left -> right)
        return px0 + (0.3 - math.log10(eps_deg)) / (0.3 - (-5.3)) * (px1 - px0)

    def sy_sp(us: float) -> float:
        return py1 - (math.log10(us) - ly0) / (ly1 - ly0) * (py1 - py0)

    parts.append(
        f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{px1 - px0:.1f}" '
        f'height="{py1 - py0:.1f}" fill="{PANEL_BG}" stroke="{BORDER}" stroke-width="1"/>'
    )
    parts.append(
        _t(
            (px0 + px1) / 2,
            py0 - 11,
            "(a) Spiral Latency: O(1) 4-Anchor vs. Brute-Force O(cot eps)",
            size=10.6,
            weight="700",
            anchor="middle",
        )
    )

    for xt, k_lbl in [
        (0, "k=-1"),
        (-1, "-9"),
        (-2, "-85"),
        (-3, "-847"),
        (-4, "-8.5k"),
        (-5, "-84.6k"),
    ]:
        gx = sx_sp(10.0**xt)
        parts.append(
            f'<line class="panel-grid" x1="{gx:.1f}" y1="{py0:.1f}" '
            f'x2="{gx:.1f}" y2="{py1:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            _t(gx, py1 + 14, "1" if xt == 0 else f"1e{xt}", size=8.6, fill=MUTED, anchor="middle")
        )
        parts.append(_t(gx, py1 + 26, k_lbl, size=8.0, fill=SLATE, anchor="middle"))

    for yt, ylbl in [(1.0, "10 us"), (2.0, "100 us"), (3.0, "1 ms"), (4.0, "10 ms")]:
        gy = py1 - (yt - ly0) / (ly1 - ly0) * (py1 - py0)
        parts.append(
            f'<line class="panel-grid" x1="{px0:.1f}" y1="{gy:.1f}" '
            f'x2="{px1:.1f}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(px0 - 6, gy + 3.2, ylbl, size=8.8, fill=MUTED, anchor="end"))

    bf_pts = [(sx_sp(r["eps_deg"]), sy_sp(r["brute_force_scan_us"])) for r in sp_rows]
    rs_pts = [(sx_sp(r["eps_deg"]), sy_sp(r["rust"]["latency_us"])) for r in sp_rows]
    np_pts = [(sx_sp(r["eps_deg"]), sy_sp(r["numpy"]["latency_us"])) for r in sp_rows]

    for pts, col, sw, dash, mk in [
        (bf_pts, CRIMSON, 2.2, "6,3", "x"),
        (np_pts, TEAL, 2.0, "3,2.5", "sq"),
        (rs_pts, BLUE, 2.4, "", "circ"),
    ]:
        d_s = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{d_s}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for x, y in pts:
            if mk == "circ":
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" '
                    f'fill="{col}" stroke="#fff" stroke-width="1"/>'
                )
            elif mk == "sq":
                parts.append(
                    f'<rect x="{x - 2.8:.1f}" y="{y - 2.8:.1f}" width="5.6" height="5.6" '
                    f'fill="{col}" stroke="#fff" stroke-width="0.9"/>'
                )
            else:
                parts.append(
                    f'<path d="M {x - 3.2:.1f} {y - 3.2:.1f} L {x + 3.2:.1f} {y + 3.2:.1f} '
                    f'M {x + 3.2:.1f} {y - 3.2:.1f} L {x - 3.2:.1f} {y + 3.2:.1f}" '
                    f'stroke="{col}" stroke-width="1.7"/>'
                )

    parts.extend(
        _badge(
            px1 - 8,
            py0 + 18,
            "Brute-force: 31.8 ms (532x slower)",
            anchor="end",
            fill_bg="#fef2f2",
            stroke_bg=CRIMSON,
            fill_text=CRIMSON,
            size=8.6,
        )
    )
    parts.extend(
        _badge(
            px0 + 8,
            py1 - 12,
            "dromic Rust O(1): 24-63 us (0.41 nanometers perp)",
            anchor="start",
            fill_bg="#eff6ff",
            stroke_bg=BLUE,
            fill_text=BLUE,
            size=8.5,
        )
    )

    parts.append(
        _t(
            (px0 + px1) / 2,
            py1 + 42,
            "Bearing Clearance |90 deg - azi_r| (deg) and Wrap Count k*",
            size=9.5,
            weight="600",
            anchor="middle",
        )
    )
    parts.append(
        _t(
            20,
            (py0 + py1) / 2,
            "Single-Call Latency (microseconds)",
            size=9.6,
            weight="600",
            anchor="middle",
            transform=f"rotate(-90 20 {(py0 + py1) / 2:.1f})",
        )
    )

    # ---------------- RIGHT PANEL: THROUGHPUT SCALING ----------------
    rx0, ry0, rx1, ry1 = 548.0, 88.0, 930.0, 354.0
    th_unb = data["exp5_throughput"]["unbounded"]
    th_seg = data["exp5_throughput"]["segment"]
    tly0, tly1 = 3.2, 7.6  # ~1.6k/s to ~40M/s

    def sx_n(n_val: int) -> float:
        return rx0 + (math.log10(n_val) - (-0.3)) / (5.3 - (-0.3)) * (rx1 - rx0)

    def sy_th(pairs_s: float) -> float:
        return ry1 - (math.log10(pairs_s) - tly0) / (tly1 - tly0) * (ry1 - ry0)

    parts.append(
        f'<rect x="{rx0:.1f}" y="{ry0:.1f}" width="{rx1 - rx0:.1f}" '
        f'height="{ry1 - ry0:.1f}" fill="{PANEL_BG}" stroke="{BORDER}" stroke-width="1"/>'
    )
    parts.append(
        _t(
            (rx0 + rx1) / 2,
            ry0 - 11,
            "(b) Batch Throughput Scaling (N = 1 .. 100,000, pairs/s)",
            size=10.6,
            weight="700",
            anchor="middle",
        )
    )

    for nv, nlbl in [
        (1, "1"),
        (10, "10"),
        (100, "100"),
        (1000, "1k"),
        (10000, "10k"),
        (100000, "100k"),
    ]:
        gx = sx_n(nv)
        parts.append(
            f'<line class="panel-grid" x1="{gx:.1f}" y1="{ry0:.1f}" '
            f'x2="{gx:.1f}" y2="{ry1:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(gx, ry1 + 15, nlbl, size=8.8, fill=MUTED, anchor="middle"))

    for yt, ylbl in [(4.0, "10k/s"), (5.0, "100k/s"), (6.0, "1 M/s"), (7.0, "10 M/s")]:
        gy = ry1 - (yt - tly0) / (tly1 - tly0) * (ry1 - ry0)
        parts.append(
            f'<line class="panel-grid" x1="{rx0:.1f}" y1="{gy:.1f}" '
            f'x2="{rx1:.1f}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(rx0 - 6, gy + 3.2, ylbl, size=8.8, fill=MUTED, anchor="end"))

    def th_pts(rows: list[dict[str, Any]], key: str) -> list[tuple[float, float]]:
        return [(sx_n(r["n"]), sy_th(r["n"] / (r[key] * 1e-3))) for r in rows]

    curves = [
        (th_pts(th_seg, "rust_mt_ms"), GREEN, 2.4, "", "circ"),
        (th_pts(th_unb, "rust_mt_ms"), BLUE, 2.3, "", "sq"),
        (th_pts(th_seg, "rust_1t_ms"), TEAL, 1.8, "5,2.5", "circ"),
        (th_pts(th_unb, "rust_1t_ms"), PURPLE, 1.8, "5,2.5", "sq"),
        (th_pts(th_seg, "numpy_1t_ms"), AMBER, 1.7, "2,2", "circ"),
        (th_pts(th_unb, "numpy_1t_ms"), SLATE, 1.7, "2,2", "sq"),
    ]
    for pts, col, sw, dash, mk in curves:
        d_s = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{d_s}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for x, y in pts:
            if mk == "circ":
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.0" '
                    f'fill="{col}" stroke="#fff" stroke-width="0.9"/>'
                )
            else:
                parts.append(
                    f'<rect x="{x - 2.5:.1f}" y="{y - 2.5:.1f}" width="5.0" height="5.0" '
                    f'fill="{col}" stroke="#fff" stroke-width="0.8"/>'
                )

    parts.extend(
        _badge(
            rx1 - 8,
            ry0 + 18,
            "Segment Rust MT: 18.22 M/s (897x)",
            anchor="end",
            fill_bg="#ecfdf5",
            stroke_bg=GREEN,
            fill_text=GREEN,
            size=8.6,
        )
    )
    parts.extend(
        _badge(
            rx0 + 8,
            ry0 + 18,
            "Unbounded Rust MT: 2.72 M/s (678x)",
            anchor="start",
            fill_bg="#eff6ff",
            stroke_bg=BLUE,
            fill_text=BLUE,
            size=8.6,
        )
    )
    parts.append(
        _t(
            (rx0 + rx1) / 2,
            ry1 + 33,
            "Batch Size N (Pairs)",
            size=9.6,
            weight="600",
            anchor="middle",
        )
    )
    parts.append(
        _t(
            494,
            (ry0 + ry1) / 2,
            "Throughput (pairs/s)",
            size=9.6,
            weight="600",
            anchor="middle",
            transform=f"rotate(-90 494 {(ry0 + ry1) / 2:.1f})",
        )
    )

    # Bottom unified legend (2 clean rows)
    ly1, ly2 = 420.0, 440.0
    for lx, col, dash, lbl in [
        (40.0, CRIMSON, "6,3", "Brute-force sheet scan"),
        (206.0, BLUE, "", "Rust MT (O(1) / Unb)"),
        (366.0, GREEN, "", "Rust MT (Segment)"),
        (518.0, TEAL, "5,2.5", "Rust 1T (Seg) / NumPy O(1)"),
        (718.0, PURPLE, "5,2.5", "Rust 1T (Unb)"),
        (830.0, AMBER, "2,2", "NumPy (Seg)"),
    ]:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{lx}" y1="{ly1 - 3.5}" x2="{lx + 18}" y2="{ly1 - 3.5}" '
            f'stroke="{col}" stroke-width="2.1"{da}/>'
        )
        parts.append(_t(lx + 22, ly1, lbl, size=8.9, fill=TEXT))

    parts.append(
        _t(
            w / 2,
            ly2,
            "NumPy 1T Unbounded (slate dotted): 4.0k pairs/s; 12/12 spiral cases achieve "
            "globally optimal |s_g| + |s_r| within 0.01-3.01 ULP (Rust).",
            size=8.9,
            fill=MUTED,
            anchor="middle",
        )
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _assert_no_text_overlaps(svg_xml: str, name: str) -> None:
    """Verify valid SVG XML, zero text bounding-box overlaps, and gridlines under labels."""
    root = ET.fromstring(svg_xml)
    boxes: list[tuple[str, float, float, float, float]] = []
    seen_label_x: list[tuple[float, str]] = []

    for elem in root:
        tag = elem.tag.split("}")[-1]
        cls = elem.attrib.get("class", "")
        if tag == "text":
            if "rotate(" in elem.attrib.get("transform", ""):
                continue
            txt = (elem.text or "").strip()
            if not txt:
                continue
            x = float(elem.attrib["x"])
            y = float(elem.attrib["y"])
            size = float(elem.attrib.get("font-size", "12"))
            anchor = elem.attrib.get("text-anchor", "start")
            est_w = len(txt) * size * 0.56
            if anchor == "middle":
                x0, x1 = x - est_w / 2.0, x + est_w / 2.0
            elif anchor == "end":
                x0, x1 = x - est_w, x
            else:
                x0, x1 = x, x + est_w
            y0, y1 = y - size * 0.9, y + size * 0.2
            boxes.append((txt, x0, y0, x1, y1))
            if cls == "panel-label":
                seen_label_x.append((x, txt))
        elif tag == "line" and cls == "panel-grid":
            lx1 = float(elem.attrib["x1"])
            lx2 = float(elem.attrib["x2"])
            for tx, ttxt in seen_label_x:
                if (lx1 < 480 and tx < 480) or (lx1 >= 480 and tx >= 480):
                    raise AssertionError(
                        f"{name}: gridline ({lx1}-{lx2}) drawn after panel label {ttxt!r}"
                    )

    for i in range(len(boxes)):
        t1, ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, bx0, by0, bx1, by1 = boxes[j]
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                raise AssertionError(
                    f"{name}: text overlap between {t1!r} ({ax0:.1f},{ay0:.1f},{ax1:.1f},{ay1:.1f})"
                    f" and {t2!r} ({bx0:.1f},{by0:.1f},{bx1:.1f},{by1:.1f})"
                )


def main() -> None:
    data: dict[str, Any] = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    outputs = [
        ("paper_fig1_multi_root_geometry.svg", build_fig1_multi_root_geometry()),
        ("paper_fig2_tangency_bifurcation.svg", build_fig2_tangency_bifurcation(data)),
        ("paper_fig3_near_polar_accuracy.svg", build_fig3_near_polar_accuracy(data)),
        ("paper_fig4_spiral_and_throughput.svg", build_fig4_spiral_and_throughput(data)),
    ]

    for fname, svg in outputs:
        _assert_no_text_overlaps(svg, fname)
        out_path = ASSETS_DIR / fname
        out_path.write_text(svg, encoding="utf-8", newline="\n")
        print(f"Wrote and verified {out_path} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
