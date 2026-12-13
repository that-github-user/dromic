"""Generate deterministic SVG benchmark & accuracy comparison charts for dromic.

Pure Python standard library (zero external dependencies). Produces light/dark-mode
compatible SVG charts under `docs/assets/`:
- `docs/assets/batch_speedup_vs_c.svg`
- `docs/assets/rhumb_throughput_comparison.svg`
- `docs/assets/exact_vs_haversine.svg`

Usage:
    python scripts/generate_charts.py
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "docs" / "assets"

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

# Palette
BG = "#ffffff"
BORDER = "#cbd5e1"
TEXT = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
FAST_TINT = "#ecfdf5"
SLOW_TINT = "#f8fafc"
C_BASE = "#64748b"
BLUE = "#2563eb"
ORANGE = "#ea580c"
GREEN = "#059669"
PURPLE = "#7c3aed"
TEAL = "#0891b2"
AMBER = "#d97706"
CRIMSON = "#dc2626"
ROSE = "#9f1239"


def _t(
    x: float,
    y: float,
    text: str,
    *,
    size: float = 12,
    weight: str = "400",
    fill: str = TEXT,
    anchor: str = "start",
    halo: str | None = None,
    halo_width: float = 3.5,
    role_cls: str | None = None,
) -> str:
    extra = ""
    if halo is not None:
        extra += (
            f' paint-order="stroke" stroke="{halo}" '
            f'stroke-width="{halo_width}" stroke-linejoin="round"'
        )
    if role_cls is not None:
        extra += f' class="{role_cls}"'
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
    anchor: str,
    fill_bg: str,
    stroke_bg: str,
    fill_text: str,
    size: float = 9.5,
) -> list[str]:
    """Render an opaque rounded pill badge so gridlines never bleed through."""
    text_w = len(text) * size * 0.56
    pad_x = 6.0
    box_w = text_w + 2.0 * pad_x
    box_h = 16.0
    box_x = x if anchor == "start" else (x - box_w)
    box_y = y - 11.5
    tx = box_x + pad_x if anchor == "start" else box_x + box_w - pad_x
    return [
        f'<rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
        f'rx="4" fill="{fill_bg}" stroke="{stroke_bg}" stroke-width="0.9"/>',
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


def build_batch_speedup_svg() -> str:
    """Two-panel log-log scaling chart: speedup vs raw compiled C pyproj.Geod (= 1.0x)."""
    w, h = 920, 480
    x_labels = ["1", "10", "100", "1k", "10k", "100k", "1M", "10M"]
    n_pts = len(x_labels)

    # Measured AMD64 speedup = (raw_pyproj_geod_ns / dromic_ns), float64 (standard allocating API)
    # Matches docs/accuracy.md AMD64 scaling tables identically at every N = 1..10M.
    inv_np = [0.41, 0.32, 0.46, 2.74, 6.73, 6.89, 6.36, 6.49]
    inv_np_8t: list[float | None] = [None, None, None, None, None, 9.97, 9.51, 9.71]
    inv_nb_par: list[float | None] = [2.12, 3.15, 6.58, 12.18, 44.44, 106.5, 50.27, 88.9]
    inv_rs_1t = [3.01, 11.26, 21.02, 22.80, 24.69, 22.63, 20.11, 23.03]
    inv_rs_par: list[float | None] = [None, None, None, None, 86.63, 182.6, 144.9, 223.8]
    inv_geod_1t = [1.23, 4.23, 5.01, 6.21, 6.32, 5.63, 5.92, 6.31]
    inv_geod_par: list[float | None] = [None, None, None, 7.03, 50.11, 41.58, 56.62, 76.8]

    dir_np = [0.19, 0.19, 0.16, 0.86, 1.79, 1.80, 1.76, 1.82]
    dir_np_8t: list[float | None] = [None, None, None, None, None, 2.92, 2.95, 2.56]
    dir_nb_par: list[float | None] = [1.09, 1.83, 1.89, 5.30, 15.70, 34.09, 18.94, 28.9]
    dir_rs_1t = [1.43, 5.94, 6.89, 6.85, 7.56, 6.57, 6.95, 7.20]
    dir_rs_par: list[float | None] = [None, None, None, None, 35.71, 39.28, 56.22, 74.6]
    dir_geod_1t = [1.18, 4.81, 4.93, 5.73, 5.39, 5.92, 5.39, 5.65]
    dir_geod_par: list[float | None] = [None, None, None, 6.07, 29.85, 40.16, 40.89, 57.7]

    y_min, y_max = 0.08, 480.0
    log_ymin, log_ymax = math.log10(y_min), math.log10(y_max)
    y_ticks = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0, 300.0]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        'aria-label="Speedup of dromic rhumb and geodesic engines versus Baseline pyproj.Geod C">',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" '
        f'fill="{BG}" stroke="{BORDER}"/>',
        _t(
            w / 2,
            27,
            "dromic Speedup vs. Raw Compiled C Baseline (pyproj.Geod 1T = 1.0x)",
            size=14.6,
            weight="700",
            anchor="middle",
        ),
        _t(
            w / 2,
            45,
            "AMD64 (32-core Windows, Python 3.12, NumPy 2.5, pyproj 3.8): "
            "native Rust SIMD/Rayon Karney geodesics & rhumb, Numba, and pure NumPy",
            size=10.5,
            fill=MUTED,
            anchor="middle",
        ),
    ]

    # Two-row centered legend (7 items — every dromic curve prefixed with "dromic")
    leg_y1, leg_y2 = 66, 84
    parts.extend(
        [
            # Row 1: Rust Rhumb Rayon, Rust Geod Rayon, Rust Geod 1T
            f'<line x1="78" y1="{leg_y1}" x2="98" y2="{leg_y1}" '
            f'stroke="{CRIMSON}" stroke-width="2.6"/>',
            f'<polygon points="88,{leg_y1 - 4.4} 92.4,{leg_y1 + 3.4} '
            f'83.6,{leg_y1 + 3.4}" fill="{CRIMSON}"/>',
            _t(104, leg_y1 + 3.5, "dromic rhumb Rust (32c Rayon)", size=9.4, weight="600"),
            f'<line x1="336" y1="{leg_y1}" x2="356" y2="{leg_y1}" '
            f'stroke="{GREEN}" stroke-width="2.5"/>',
            f'<rect x="342.8" y="{leg_y1 - 3.2:.1f}" width="6.4" height="6.4" fill="{GREEN}"/>',
            _t(362, leg_y1 + 3.5, "dromic geod Rust (32c Rayon)", size=9.4, weight="600"),
            f'<line x1="590" y1="{leg_y1}" x2="610" y2="{leg_y1}" '
            f'stroke="{TEAL}" stroke-width="2.2"/>',
            f'<rect x="596.8" y="{leg_y1 - 3.2:.1f}" width="6.4" height="6.4" '
            f'fill="{BG}" stroke="{TEAL}" stroke-width="1.8"/>',
            _t(616, leg_y1 + 3.5, "dromic geod Rust (1T AVX2+FMA)", size=9.4, weight="600"),
            # Row 2: Rust Rhumb 1T, Numba 32c, NumPy 1T/8T, Baseline pyproj.Geod C
            f'<line x1="42" y1="{leg_y2}" x2="62" y2="{leg_y2}" '
            f'stroke="{ROSE}" stroke-width="2.2"/>',
            f'<polygon points="52,{leg_y2 - 3.8} 55.8,{leg_y2} 52,{leg_y2 + 3.8} '
            f'48.2,{leg_y2}" fill="{ROSE}"/>',
            _t(68, leg_y2 + 3.5, "dromic rhumb Rust (1T)", size=9.2, weight="600"),
            f'<line x1="234" y1="{leg_y2}" x2="254" y2="{leg_y2}" '
            f'stroke="{PURPLE}" stroke-width="2.1"/>',
            f'<circle cx="244" cy="{leg_y2}" r="3.2" fill="{PURPLE}"/>',
            _t(260, leg_y2 + 3.5, "dromic numba (32c)", size=9.2, weight="600"),
            f'<line x1="410" y1="{leg_y2}" x2="430" y2="{leg_y2}" '
            f'stroke="{BLUE}" stroke-width="2.1"/>',
            f'<circle cx="420" cy="{leg_y2}" r="3.1" fill="{BLUE}"/>',
            _t(436, leg_y2 + 3.5, "dromic NumPy (1T / 8T)", size=9.2, weight="600"),
            f'<line x1="628" y1="{leg_y2}" x2="648" y2="{leg_y2}" stroke="{C_BASE}" '
            'stroke-width="2" stroke-dasharray="6,4"/>',
            _t(
                654,
                leg_y2 + 3.5,
                "Baseline: pyproj.Geod C (1.0x)",
                size=9.2,
                weight="600",
                fill=MUTED,
            ),
        ]
    )

    panels = [
        (
            "Inverse: dromic vs. Baseline pyproj.Geod.inv (1T C)",
            66.0,
            430.0,
            inv_np,
            inv_np_8t,
            inv_nb_par,
            inv_rs_1t,
            inv_rs_par,
            inv_geod_1t,
            inv_geod_par,
            {
                0: ("0.41x", 8, 14),
                7: ("6.5x (NP 1T)", -2, 16),
            },
            {
                7: ("9.7x (NP 8T)", -2, -9),
            },
            {},
            {
                0: ("3.0x", 8, -9),
                2: ("21.0x", -4, -10),
                7: ("23.0x (Rh 1T)", -2, -9),
            },
            {
                7: ("224x (Rh 32c)", -2, -10),
            },
            {
                1: ("4.2x (Geod 1T)", 6, 15),
                4: ("6.3x (Geod 1T)", 0, -10),
            },
            {
                7: ("77x (Geod 32c)", -2, -10),
            },
        ),
        (
            "Direct: dromic vs. Baseline pyproj.Geod.fwd (1T C)",
            518.0,
            882.0,
            dir_np,
            dir_np_8t,
            dir_nb_par,
            dir_rs_1t,
            dir_rs_par,
            dir_geod_1t,
            dir_geod_par,
            {
                0: ("0.19x", 8, 14),
                7: ("1.8x (NP 1T)", -2, 15),
            },
            {
                7: ("2.6x (NP 8T)", -2, -9),
            },
            {
                7: ("29x (NB 32c)", -2, 15),
            },
            {
                0: ("1.4x", 8, -9),
                7: ("7.2x (Rh 1T)", -2, -10),
            },
            {
                7: ("75x (Rh 32c)", -2, -10),
            },
            {
                2: ("4.9x (Geod 1T)", 4, 15),
                5: ("5.9x (Geod 1T)", -4, 15),
            },
            {
                7: ("58x (Geod 32c)", -2, 15),
            },
        ),
    ]

    py_top, py_bot = 124.0, 378.0

    def map_y(val: float) -> float:
        frac = (math.log10(val) - log_ymin) / (log_ymax - log_ymin)
        return py_bot - frac * (py_bot - py_top)

    y_one = map_y(1.0)

    for (
        title,
        px_left,
        px_right,
        np_vals,
        np_8t,
        nb_par,
        rs_1t,
        rs_par,
        geod_1t,
        geod_par,
        np_ann,
        np8_ann,
        nbp_ann,
        rs1_ann,
        rsp_ann,
        g1_ann,
        gp_ann,
    ) in panels:
        pw = px_right - px_left
        parts.append(
            _t((px_left + px_right) / 2, 112, title, size=12.2, weight="700", anchor="middle")
        )

        # Layer 1: Shaded faster / call-overhead background zones
        parts.append(
            f'<rect x="{px_left:.1f}" y="{py_top:.1f}" width="{pw:.1f}" '
            f'height="{y_one - py_top:.1f}" fill="{FAST_TINT}"/>'
        )
        parts.append(
            f'<rect x="{px_left:.1f}" y="{y_one:.1f}" width="{pw:.1f}" '
            f'height="{py_bot - y_one:.1f}" fill="{SLOW_TINT}"/>'
        )

        # Layer 2: Horizontal & vertical gridlines and outer axis tick labels
        for yt in y_ticks:
            yy = map_y(yt)
            if abs(yt - 1.0) < 1e-9:
                parts.append(
                    f'<line class="panel-grid" x1="{px_left:.1f}" y1="{yy:.1f}" '
                    f'x2="{px_right:.1f}" y2="{yy:.1f}" '
                    f'stroke="{C_BASE}" stroke-width="1.6" stroke-dasharray="6,4"/>'
                )
            else:
                parts.append(
                    f'<line class="panel-grid" x1="{px_left:.1f}" y1="{yy:.1f}" '
                    f'x2="{px_right:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>'
                )
            lbl = f"{yt:g}x" if yt >= 1.0 else f"{yt:.2g}x"
            parts.append(
                _t(
                    px_left - 7,
                    yy + 3.5,
                    lbl,
                    size=9.6,
                    weight="700" if abs(yt - 1.0) < 1e-9 else "400",
                    fill=TEXT if abs(yt - 1.0) < 1e-9 else MUTED,
                    anchor="end",
                )
            )

        xs = [px_left + 12.0 + i * (pw - 24.0) / (n_pts - 1) for i in range(n_pts)]
        for x_pos, xl in zip(xs, x_labels, strict=True):
            parts.append(
                f'<line class="panel-grid" x1="{x_pos:.1f}" y1="{py_top:.1f}" '
                f'x2="{x_pos:.1f}" y2="{py_bot:.1f}" '
                f'stroke="{GRID}" stroke-width="0.8" stroke-opacity="0.7"/>'
            )
            parts.append(_t(x_pos, py_bot + 16, xl, size=10, fill=MUTED, anchor="middle"))

        parts.append(
            _t(
                (px_left + px_right) / 2,
                py_bot + 33,
                "Batch size N (pairs)",
                size=10.4,
                fill=MUTED,
                anchor="middle",
            )
        )

        # Layer 3: Panel border frame
        parts.append(
            f'<rect x="{px_left:.1f}" y="{py_top:.1f}" width="{pw:.1f}" '
            f'height="{py_bot - py_top:.1f}" fill="none" stroke="{BORDER}" stroke-width="1"/>'
        )

        # Layer 4: Data polylines and point markers
        pts_np = " ".join(f"{x:.1f},{map_y(v):.1f}" for x, v in zip(xs, np_vals, strict=True))
        parts.append(
            f'<polyline points="{pts_np}" fill="none" stroke="{BLUE}" stroke-width="2.2" '
            'stroke-linejoin="round"/>'
        )

        np8_pts = [(xs[i], map_y(v)) for i, v in enumerate(np_8t) if v is not None]
        if np8_pts:
            x_nfork, y_nfork = xs[4], map_y(np_vals[4])
            parts.append(
                f'<line x1="{x_nfork:.1f}" y1="{y_nfork:.1f}" '
                f'x2="{np8_pts[0][0]:.1f}" y2="{np8_pts[0][1]:.1f}" '
                f'stroke="{ORANGE}" stroke-width="1.8" stroke-dasharray="4,3"/>'
            )
            pts_np8 = " ".join(f"{x:.1f},{y:.1f}" for x, y in np8_pts)
            parts.append(
                f'<polyline points="{pts_np8}" fill="none" stroke="{ORANGE}" stroke-width="2.2" '
                'stroke-linejoin="round"/>'
            )

        nb_pts = [(xs[i], map_y(v)) for i, v in enumerate(nb_par) if v is not None]
        pts_nb = " ".join(f"{x:.1f},{y:.1f}" for x, y in nb_pts)
        parts.append(
            f'<polyline points="{pts_nb}" fill="none" stroke="{PURPLE}" stroke-width="2.2" '
            'stroke-linejoin="round"/>'
        )

        pts_rs1 = " ".join(f"{x:.1f},{map_y(v):.1f}" for x, v in zip(xs, rs_1t, strict=True))
        parts.append(
            f'<polyline points="{pts_rs1}" fill="none" stroke="{ROSE}" stroke-width="2.3" '
            'stroke-linejoin="round"/>'
        )

        rsp_pts = [(xs[i], map_y(v)) for i, v in enumerate(rs_par) if v is not None]
        if rsp_pts:
            x_rfork, y_rfork = xs[3], map_y(rs_1t[3])
            parts.append(
                f'<line x1="{x_rfork:.1f}" y1="{y_rfork:.1f}" '
                f'x2="{rsp_pts[0][0]:.1f}" y2="{rsp_pts[0][1]:.1f}" '
                f'stroke="{CRIMSON}" stroke-width="1.9" stroke-dasharray="4,3"/>'
            )
            pts_rsp = " ".join(f"{x:.1f},{y:.1f}" for x, y in rsp_pts)
            parts.append(
                f'<polyline points="{pts_rsp}" fill="none" stroke="{CRIMSON}" stroke-width="2.6" '
                'stroke-linejoin="round"/>'
            )

        pts_g1 = " ".join(f"{x:.1f},{map_y(v):.1f}" for x, v in zip(xs, geod_1t, strict=True))
        parts.append(
            f'<polyline points="{pts_g1}" fill="none" stroke="{TEAL}" stroke-width="2.1" '
            'stroke-linejoin="round"/>'
        )

        gp_pts = [(xs[i], map_y(v)) for i, v in enumerate(geod_par) if v is not None]
        if gp_pts:
            x_gfork, y_gfork = xs[2], map_y(geod_1t[2])
            parts.append(
                f'<line x1="{x_gfork:.1f}" y1="{y_gfork:.1f}" '
                f'x2="{gp_pts[0][0]:.1f}" y2="{gp_pts[0][1]:.1f}" '
                f'stroke="{GREEN}" stroke-width="1.9" stroke-dasharray="4,3"/>'
            )
            pts_gp = " ".join(f"{x:.1f},{y:.1f}" for x, y in gp_pts)
            parts.append(
                f'<polyline points="{pts_gp}" fill="none" stroke="{GREEN}" stroke-width="2.5" '
                'stroke-linejoin="round"/>'
            )

        for x_pos, val in zip(xs, np_vals, strict=True):
            yy = map_y(val)
            parts.append(
                f'<circle cx="{x_pos:.1f}" cy="{yy:.1f}" r="3.2" '
                f'fill="{BLUE}" stroke="{BG}" stroke-width="0.9"/>'
            )
        for x_pos, yy in np8_pts:
            parts.append(
                f'<circle cx="{x_pos:.1f}" cy="{yy:.1f}" r="3.4" '
                f'fill="{BG}" stroke="{ORANGE}" stroke-width="2.0"/>'
            )
        for x_pos, yy in nb_pts:
            parts.append(
                f'<circle cx="{x_pos:.1f}" cy="{yy:.1f}" r="3.3" '
                f'fill="{PURPLE}" stroke="{BG}" stroke-width="0.9"/>'
            )
        for x_pos, val in zip(xs, rs_1t, strict=True):
            yy = map_y(val)
            d = 4.0
            parts.append(
                f'<polygon points="{x_pos:.1f},{yy - d:.1f} {x_pos + d:.1f},{yy:.1f} '
                f'{x_pos:.1f},{yy + d:.1f} {x_pos - d:.1f},{yy:.1f}" '
                f'fill="{ROSE}" stroke="{BG}" stroke-width="0.8"/>'
            )
        for x_pos, yy in rsp_pts:
            parts.append(
                f'<polygon points="{x_pos:.1f},{yy - 4.8:.1f} {x_pos + 4.5:.1f},{yy + 3.6:.1f} '
                f'{x_pos - 4.5:.1f},{yy + 3.6:.1f}" '
                f'fill="{CRIMSON}" stroke="{BG}" stroke-width="0.8"/>'
            )
        for x_pos, val in zip(xs, geod_1t, strict=True):
            yy = map_y(val)
            parts.append(
                f'<rect x="{x_pos - 3.0:.1f}" y="{yy - 3.0:.1f}" width="6.0" height="6.0" '
                f'fill="{BG}" stroke="{TEAL}" stroke-width="1.8"/>'
            )
        for x_pos, yy in gp_pts:
            parts.append(
                f'<rect x="{x_pos - 3.3:.1f}" y="{yy - 3.3:.1f}" width="6.6" height="6.6" '
                f'fill="{GREEN}" stroke="{BG}" stroke-width="0.8"/>'
            )

        # Layer 5 (topmost): Opaque pill zone badges & haloed data callout labels
        parts.extend(
            _badge(
                px_left + 8,
                py_top + 18,
                "Faster than C (> 1.0x)",
                anchor="start",
                fill_bg=FAST_TINT,
                stroke_bg="#a7f3d0",
                fill_text="#047857",
            )
        )
        parts.extend(
            _badge(
                px_right - 8,
                py_bot - 9,
                "Call-overhead regime (< 1.0x)",
                anchor="end",
                fill_bg=SLOW_TINT,
                stroke_bg=BORDER,
                fill_text=MUTED,
            )
        )

        def _emit_ann(
            vals: Sequence[float | None],
            ann: Mapping[int, tuple[str, float, float]],
            col: str,
            panel_xs: Sequence[float] = xs,
        ) -> None:
            for idx, val_opt in enumerate(vals):
                if val_opt is not None and idx in ann:
                    yy = map_y(val_opt)
                    txt, dx, dy = ann[idx]
                    anc = "end" if idx == n_pts - 1 else ("start" if idx == 0 else "middle")
                    halo_col = FAST_TINT if (yy + dy) < y_one else SLOW_TINT
                    parts.append(
                        _t(
                            panel_xs[idx] + dx,
                            yy + dy,
                            txt,
                            size=9.1,
                            weight="700",
                            fill=col,
                            anchor=anc,
                            halo=halo_col,
                            role_cls="panel-label",
                        )
                    )

        _emit_ann(np_vals, np_ann, BLUE)
        _emit_ann(np_8t, np8_ann, ORANGE)
        _emit_ann(nb_par, nbp_ann, PURPLE)
        _emit_ann(rs_1t, rs1_ann, ROSE)
        _emit_ann(rs_par, rsp_ann, CRIMSON)
        _emit_ann(geod_1t, g1_ann, TEAL)
        _emit_ann(geod_par, gp_ann, GREEN)

    # Y-axis rotated title on far left
    parts.append(
        f'<text x="19" y="{(py_top + py_bot) / 2:.1f}" font-family="{FONT}" font-size="11" '
        f'fill="{MUTED}" text-anchor="middle" '
        f'transform="rotate(-90 19 {(py_top + py_bot) / 2:.1f})">'
        "Speedup vs. raw pyproj.Geod C (log scale)</text>"
    )

    # Bottom fairness footnotes
    parts.append(
        _t(
            w / 2,
            440,
            "Same-formula Karney (2013) geodesics: Rust SIMD beats raw 1T C pyproj.Geod by "
            "6.3x inv / 5.7x dir on 1 core and 76.8x inv / 57.7x dir on 32 cores "
            "(<= 15 nanometers).",
            size=9.2,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append(
        _t(
            w / 2,
            457,
            "Pure-Python default dromic geod tracks 1.0x in 1T and reaches 6.2x dist / 5.4x inv "
            "(8T pool). With out=, Rust rhumb reaches 375x inv / 482x dist vs. C.",
            size=9.2,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_throughput_comparison_svg() -> str:
    """Two-panel bar chart: Linux x86_64 AVX-512 CI throughput & same-formula PyGeodesy."""
    w, h = 920, 464
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        'aria-label="Linux x86_64 AVX-512 CI throughput and same-formula Karney rhumb speedup">',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" '
        f'fill="{BG}" stroke="{BORDER}"/>',
        _t(
            w / 2,
            28,
            "dromic Throughput: Linux x86_64 CI (AVX-512) & Same-Formula Karney Rhumb",
            size=14.1,
            weight="700",
            anchor="middle",
        ),
        _t(
            w / 2,
            46,
            "Higher is faster — float64; dromic engines (NumPy, Numba, optional Rust SIMD) "
            "vs. external baselines (pyproj.Geod C, PyGeodesy)",
            size=10.6,
            fill=MUTED,
            anchor="middle",
        ),
    ]

    # --- Left panel: Linux x86_64 CI throughput (4-vCPU ubuntu-24.04, AVX-512) ---
    lx_label = 180.0
    lx_left = 188.0
    lx_right = 444.0
    lw = lx_right - lx_left
    max_mp = 150.0

    parts.append(
        _t(
            238,
            75,
            "Linux x86_64 CI (4-vCPU, AVX-512)",
            size=12.0,
            weight="700",
            anchor="middle",
        )
    )

    for tick in [0, 30, 60, 90, 120, 150]:
        xx = lx_left + (tick / max_mp) * lw
        parts.append(
            f'<line class="panel-grid" x1="{xx:.1f}" y1="88" x2="{xx:.1f}" y2="368" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(xx, 384, f"{tick}", size=9.8, fill=MUTED, anchor="middle"))
    parts.append(
        _t(
            (lx_left + lx_right) / 2,
            401,
            "Throughput (Mpairs/s)",
            size=10.4,
            fill=MUTED,
            anchor="middle",
        )
    )

    left_groups = [
        (
            "Inverse (10M pairs, rhumb & geodesic)",
            95.0,
            [
                ("dromic rhumb Rust (4c)", 143.5, "143.5M/s (135x)", CRIMSON),
                ("dromic rhumb Rust (1T)", 50.1, "50.1M/s (47.1x)", ROSE),
                ("dromic geod Rust (4c)", 30.4, "30.4M/s (28.7x)", GREEN),
                ("dromic numba (4c)", 21.1, "21.1M/s (19.8x)", PURPLE),
                ("Baseline: pyproj C (1T)", 1.06, "1.06M/s (1.0x)", C_BASE),
            ],
        ),
        (
            "Direct (10M pairs, rhumb & geodesic)",
            234.0,
            [
                ("dromic rhumb Rust (4c)", 119.3, "119.3M/s (42.1x)", CRIMSON),
                ("dromic geod Rust (4c)", 93.8, "93.8M/s (33.0x)", GREEN),
                ("dromic rhumb Rust (1T)", 44.7, "44.7M/s (15.8x)", ROSE),
                ("dromic geod Rust (1T)", 33.1, "33.1M/s (11.7x)", TEAL),
                ("Baseline: pyproj C (1T)", 2.83, "2.83M/s (1.0x)", C_BASE),
            ],
        ),
    ]

    for grp_title, y0, rows in left_groups:
        parts.append(_t(24, y0, grp_title, size=10.5, weight="700", fill=TEXT))
        for i, (lbl, val, val_txt, col) in enumerate(rows):
            by = y0 + 9.0 + i * 24.0
            bh = 17.5
            bw = max(3.0, (val / max_mp) * lw)
            parts.append(_t(lx_label, by + 12.5, lbl, size=9.3, fill=TEXT, anchor="end"))
            parts.append(
                f'<rect x="{lx_left:.1f}" y="{by:.1f}" width="{bw:.1f}" '
                f'height="{bh:.1f}" rx="3" fill="{col}"/>'
            )
            if bw > 106:
                parts.append(
                    _t(
                        lx_left + bw - 6,
                        by + 12.5,
                        val_txt,
                        size=9.0,
                        weight="700",
                        fill="#ffffff",
                        anchor="end",
                        role_cls="panel-label",
                    )
                )
            else:
                parts.append(
                    _t(
                        lx_left + bw + 6,
                        by + 12.5,
                        val_txt,
                        size=9.0,
                        weight="700",
                        fill=TEXT,
                        halo=BG,
                        halo_width=3.0,
                        role_cls="panel-label",
                    )
                )

    parts.append(f'<line x1="464" y1="68" x2="464" y2="404" stroke="{GRID}" stroke-width="1.2"/>')

    # --- Right panel: Same-formula Karney O(n^6) Rhumb Series vs. PyGeodesy (AMD64) ---
    rx_label = 640.0
    rx_left = 648.0
    rx_right = 890.0
    rw = rx_right - rx_left
    log_min, log_max = 2.0, 9.1  # 100 pairs/s to ~1.25B pairs/s

    parts.append(
        _t(
            694,
            75,
            "Same Karney O(n^6) Rhumb Series: Inverse (AMD64)",
            size=11.6,
            weight="700",
            anchor="middle",
        )
    )

    for exp, lbl in [
        (2, "100"),
        (3, "1k"),
        (4, "10k"),
        (5, "100k"),
        (6, "1M"),
        (7, "10M"),
        (8, "100M"),
        (9, "1B"),
    ]:
        xx = rx_left + ((exp - log_min) / (log_max - log_min)) * rw
        parts.append(
            f'<line class="panel-grid" x1="{xx:.1f}" y1="90" x2="{xx:.1f}" y2="368" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(xx, 384, lbl, size=9.4, fill=MUTED, anchor="middle"))
    parts.append(
        _t(
            (rx_left + rx_right) / 2,
            401,
            "Pairs per second (log10 scale)",
            size=10.4,
            fill=MUTED,
            anchor="middle",
        )
    )

    right_rows = [
        ("dromic Rust (10M, 32c)", 441_800_000.0, "442M/s (546,900x)", CRIMSON),
        ("dromic numba (10M, 32c)", 176_090_000.0, "176M/s (218,000x)", PURPLE),
        ("dromic Rust (10M, 1T)", 45_540_000.0, "45.5M/s (56,380x)", ROSE),
        ("dromic NumPy (10M, 8T)", 19_160_000.0, "19.2M/s (23,720x)", ORANGE),
        ("dromic.rust inv (N = 1)", 8_640_000.0, "8.64M/s (10,690x)", "#e11d48"),
        ("dromic math inv (N = 1)", 574_600.0, "575k/s (711x)", BLUE),
        ("Baseline: PyGeodesy", 807.8, "808/s (1.0x)", AMBER),
    ]

    for i, (lbl, rate, rate_txt, col) in enumerate(right_rows):
        by = 98.0 + i * 37.5
        bh = 20.5
        bw = max(6.0, ((math.log10(rate) - log_min) / (log_max - log_min)) * rw)
        parts.append(_t(rx_label, by + 14.0, lbl, size=9.3, fill=TEXT, anchor="end"))
        parts.append(
            f'<rect x="{rx_left:.1f}" y="{by:.1f}" width="{bw:.1f}" '
            f'height="{bh:.1f}" rx="3" fill="{col}"/>'
        )
        if bw > 118:
            parts.append(
                _t(
                    rx_left + bw - 6,
                    by + 14.0,
                    rate_txt,
                    size=9.0,
                    weight="700",
                    fill="#ffffff",
                    anchor="end",
                    role_cls="panel-label",
                )
            )
        else:
            parts.append(
                _t(
                    rx_left + bw + 6,
                    by + 14.0,
                    rate_txt,
                    size=9.0,
                    weight="700",
                    fill=TEXT,
                    halo=BG,
                    halo_width=3.0,
                    role_cls="panel-label",
                )
            )

    parts.append(
        _t(
            w / 2,
            429,
            "Linux x86_64 CI (4c AVX-512) 1M dist: 185.9M/s rhumb (173x C, 9.6x Hav) | "
            "33.9M/s geod (31.8x C, 1.75x Hav).",
            size=9.3,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append(
        _t(
            w / 2,
            446,
            "Linux aarch64 CI (4c NEON): 65.9M/s rhumb dist (59.5x C, 4.1x Hav) | "
            "14.7M/s geod dist (13.3x C) | 36.0M/s geod dir.",
            size=9.3,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_exact_vs_haversine_svg() -> str:
    """Two-panel baseline showcase: speedup vs pyproj.Geod C & WGS84 error-vs-speed Pareto."""
    w, h = 920, 468
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        'aria-label="dromic speedup vs pyproj.Geod C and exact WGS84 accuracy versus Haversine">',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" '
        f'fill="{BG}" stroke="{BORDER}"/>',
        _t(
            w / 2,
            28,
            "dromic Across Every Regime: Speedup vs. C & Exact WGS84 vs. Spherical Haversine",
            size=13.9,
            weight="700",
            anchor="middle",
        ),
        _t(
            w / 2,
            46,
            "AMD64 (32-core Windows, float64): N = 1 to 10M speedup vs. raw pyproj.Geod C (left) "
            "and 10M-pair speed vs. WGS84 max error (right)",
            size=10.5,
            fill=MUTED,
            anchor="middle",
        ),
    ]

    # --- Left panel: Speedup vs Baseline pyproj.Geod C across regimes (log scale, 1x..700x) ---
    lx_label = 188.0
    lx_left = 196.0
    lx_right = 444.0
    lw = lx_right - lx_left
    l_min, l_max = 0.0, math.log10(700.0)

    parts.append(
        _t(
            238,
            75,
            "Speedup vs. Baseline pyproj.Geod C (1T)",
            size=11.7,
            weight="700",
            anchor="middle",
        )
    )

    for tick, lbl in [
        (1, "1x"),
        (3, "3x"),
        (10, "10x"),
        (30, "30x"),
        (100, "100x"),
        (300, "300x"),
    ]:
        xx = lx_left + ((math.log10(tick) - l_min) / (l_max - l_min)) * lw
        parts.append(
            f'<line class="panel-grid" x1="{xx:.1f}" y1="88" x2="{xx:.1f}" y2="368" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(xx, 384, lbl, size=9.6, fill=MUTED, anchor="middle"))
    parts.append(
        _t(
            (lx_left + lx_right) / 2,
            401,
            "Speedup ratio vs. pyproj.Geod 1T C (log scale)",
            size=10.3,
            fill=MUTED,
            anchor="middle",
        )
    )

    regime_rows = [
        ("rhumb_dist 10M (Rust out=)", 482.5, "482x (952 M/s)", CRIMSON),
        ("rhumb_inv 10M (Rust 32c)", 223.8, "224x (442 M/s)", CRIMSON),
        ("geod_dist 1M (Rust 32c)", 77.3, "77.3x (151 M/s)", GREEN),
        ("geod_inv 10M (Rust 32c)", 76.8, "76.8x (152 M/s)", GREEN),
        ("geod_dir 10M (Rust 32c)", 57.7, "57.7x (306 M/s)", GREEN),
        ("geod_xtd 10k (Rust vs 8T C)", 56.8, "56.8x (3.59 M/s)", TEAL),
        ("geod_nearest (Rust vs C)", 39.8, "39.8x (2.59 ms)", TEAL),
        ("dromic.rust dist (N = 1)", 7.7, "7.7x (91.7 ns)", BLUE),
        ("geod_inv 10M (Rust 1T)", 6.3, "6.3x (12.5 M/s)", "#0284c7"),
    ]

    for i, (lbl, ratio, ratio_txt, col) in enumerate(regime_rows):
        by = 94.0 + i * 30.2
        bh = 19.0
        bw = max(6.0, ((math.log10(ratio) - l_min) / (l_max - l_min)) * lw)
        parts.append(_t(lx_label, by + 13.0, lbl, size=9.1, fill=TEXT, anchor="end"))
        parts.append(
            f'<rect x="{lx_left:.1f}" y="{by:.1f}" width="{bw:.1f}" '
            f'height="{bh:.1f}" rx="3" fill="{col}"/>'
        )
        if bw > 106:
            parts.append(
                _t(
                    lx_left + bw - 6,
                    by + 13.0,
                    ratio_txt,
                    size=8.9,
                    weight="700",
                    fill="#ffffff",
                    anchor="end",
                    role_cls="panel-label",
                )
            )
        else:
            parts.append(
                _t(
                    lx_left + bw + 6,
                    by + 13.0,
                    ratio_txt,
                    size=8.9,
                    weight="700",
                    fill=TEXT,
                    halo=BG,
                    halo_width=3.0,
                    role_cls="panel-label",
                )
            )

    parts.append(f'<line x1="464" y1="68" x2="464" y2="404" stroke="{GRID}" stroke-width="1.2"/>')

    # --- Right panel: 2-D Log-Log Pareto Frontier (WGS84 Max Error vs. Throughput) ---
    rx_left = 516.0
    rx_right = 890.0
    ry_top = 92.0
    ry_bot = 368.0
    rw = rx_right - rx_left
    rh = ry_bot - ry_top

    ex_min, ex_max = -9.0, 5.5
    ey_min, ey_max = math.log10(8.0), math.log10(1600.0)

    def map_rx(err_m: float) -> float:
        return rx_left + ((math.log10(err_m) - ex_min) / (ex_max - ex_min)) * rw

    def map_ry(mp_s: float) -> float:
        return ry_bot - ((math.log10(mp_s) - ey_min) / (ey_max - ey_min)) * rh

    parts.append(
        _t(
            (rx_left + rx_right) / 2,
            75,
            "Throughput vs. WGS84 Error (Top-Left = Best)",
            size=11.6,
            weight="700",
            anchor="middle",
        )
    )

    y_hav = map_ry(21.12)
    x_submm = map_rx(1e-3)
    parts.append(
        f'<rect x="{rx_left:.1f}" y="{ry_top:.1f}" width="{x_submm - rx_left:.1f}" '
        f'height="{y_hav - ry_top:.1f}" fill="{FAST_TINT}"/>'
    )
    parts.append(
        f'<rect x="{rx_left:.1f}" y="{y_hav:.1f}" width="{rw:.1f}" '
        f'height="{ry_bot - y_hav:.1f}" fill="{SLOW_TINT}" fill-opacity="0.5"/>'
    )

    for exp, lbl in [
        (-9, "10^-9"),
        (-6, "1 \u00b5m"),
        (-3, "1 mm"),
        (0, "1 m"),
        (3, "1 km"),
        (5, "100 km"),
    ]:
        xx = map_rx(10.0**exp)
        parts.append(
            f'<line class="panel-grid" x1="{xx:.1f}" y1="{ry_top:.1f}" x2="{xx:.1f}" '
            f'y2="{ry_bot:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(xx, ry_bot + 16, lbl, size=9.2, fill=MUTED, anchor="middle"))

    for ytick in [10.0, 25.0, 100.0, 300.0, 1000.0]:
        yy = map_ry(ytick)
        parts.append(
            f'<line class="panel-grid" x1="{rx_left:.1f}" y1="{yy:.1f}" x2="{rx_right:.1f}" '
            f'y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        lbl_y = "1k" if ytick >= 1000 else f"{int(ytick)}"
        parts.append(_t(rx_left - 6, yy + 3.5, lbl_y, size=9.3, fill=MUTED, anchor="end"))

    parts.append(
        f'<line class="panel-grid" x1="{rx_left:.1f}" y1="{y_hav:.1f}" x2="{rx_right:.1f}" '
        f'y2="{y_hav:.1f}" stroke="{AMBER}" stroke-width="1.4" stroke-dasharray="5,4"/>'
    )
    parts.append(
        f'<rect x="{rx_left:.1f}" y="{ry_top:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
        f'fill="none" stroke="{BORDER}" stroke-width="1"/>'
    )

    parts.append(
        _t(
            (rx_left + rx_right) / 2,
            401,
            "Max Global WGS84 Error in meters (log10; left = exact)",
            size=10.3,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append(
        f'<text x="482" y="{(ry_top + ry_bot) / 2:.1f}" font-family="{FONT}" font-size="10.2" '
        f'fill="{MUTED}" text-anchor="middle" '
        f'transform="rotate(-90 482 {(ry_top + ry_bot) / 2:.1f})">'
        "Throughput (Mpairs/s, log)</text>"
    )

    parts.extend(
        _badge(
            rx_right - 10.0,
            ry_top + 18.0,
            "Faster AND >10^12x lower error",
            anchor="end",
            fill_bg=FAST_TINT,
            stroke_bg="#a7f3d0",
            fill_text="#047857",
            size=9.1,
        )
    )

    scatter_pts = [
        (
            22.35e-9,
            952.3,
            "dromic rhumb Rust 32c (out=): 952 M/s (45x Hav)",
            CRIMSON,
            "tri",
            10.0,
            4.0,
            "start",
        ),
        (
            14.90e-9,
            150.75,
            "dromic geod Rust 32c: 151 M/s (7.1x Hav, Karney)",
            GREEN,
            "sq",
            10.0,
            4.0,
            "start",
        ),
        (
            22.35e-9,
            69.8,
            "dromic rhumb Rust 1T (out=): 69.8 M/s (3.3x Hav)",
            ROSE,
            "dia",
            10.0,
            4.0,
            "start",
        ),
        (
            22.35e-9,
            22.3,
            "dromic NumPy 8T (10M): 22.3 M/s (1.05x Hav)",
            ORANGE,
            "ring",
            10.0,
            -10.0,
            "start",
        ),
        (
            14.90e-9,
            13.78,
            "dromic geod Rust 1T: 13.8 M/s (7.1x vs C)",
            TEAL,
            "sq",
            12.0,
            14.0,
            "start",
        ),
        (
            37_869.2,
            21.12,
            "Haversine (NP 1T): 21.1 M/s, 37.9 km err",
            AMBER,
            "dia",
            14.0,
            16.0,
            "end",
        ),
    ]

    for err_m, mp_s, lbl, col, shape, dx, dy, anc in scatter_pts:
        px = map_rx(err_m)
        py = map_ry(mp_s)
        if shape == "tri":
            parts.append(
                f'<polygon points="{px:.1f},{py - 5.5:.1f} {px + 5.2:.1f},{py + 4.2:.1f} '
                f'{px - 5.2:.1f},{py + 4.2:.1f}" fill="{col}" stroke="{BG}" stroke-width="1"/>'
            )
        elif shape == "ring":
            parts.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.6" fill="{BG}" '
                f'stroke="{col}" stroke-width="2.4"/>'
            )
        elif shape == "sq":
            parts.append(
                f'<rect x="{px - 4.2:.1f}" y="{py - 4.2:.1f}" width="8.4" height="8.4" '
                f'fill="{col}" stroke="{BG}" stroke-width="1"/>'
            )
        else:
            parts.append(
                f'<polygon points="{px:.1f},{py - 5.2:.1f} {px + 5.2:.1f},{py:.1f} '
                f'{px:.1f},{py + 5.2:.1f} {px - 5.2:.1f},{py:.1f}" '
                f'fill="{col}" stroke="{BG}" stroke-width="1"/>'
            )
        halo_col = FAST_TINT if (px + dx) < x_submm and (py + dy) < y_hav else BG
        parts.append(
            _t(
                px + dx,
                py + dy,
                lbl,
                size=8.9,
                weight="700",
                fill=col if col != AMBER else "#b45309",
                anchor=anc,
                halo=halo_col,
                halo_width=3.2,
                role_cls="panel-label",
            )
        )

    parts.append(
        _t(
            w / 2,
            431,
            "Error reduction: dromic achieves <= 25-nanometer max global WGS84 error vs. "
            "Haversine's 12.1 km median / 37.9 km max (555 m even on 0.1-100 km legs).",
            size=9.3,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append(
        _t(
            w / 2,
            448,
            "Core dromic is 100% pure-Python py3-none-any; optional dromic[rust] (dromic-rs) "
            "adds zero-JIT multi-ISA SIMD (AVX-512 / AVX2+FMA / NEON) & Rayon.",
            size=9.3,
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
                if (lx1 < 460 and tx < 460) or (lx1 >= 460 and tx >= 460):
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
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    svg1 = build_batch_speedup_svg()
    svg2 = build_throughput_comparison_svg()
    svg3 = build_exact_vs_haversine_svg()
    _assert_no_text_overlaps(svg1, "batch_speedup_vs_c.svg")
    _assert_no_text_overlaps(svg2, "rhumb_throughput_comparison.svg")
    _assert_no_text_overlaps(svg3, "exact_vs_haversine.svg")

    p1 = ASSETS_DIR / "batch_speedup_vs_c.svg"
    p2 = ASSETS_DIR / "rhumb_throughput_comparison.svg"
    p3 = ASSETS_DIR / "exact_vs_haversine.svg"
    p1.write_text(svg1, encoding="utf-8", newline="\n")
    p2.write_text(svg2, encoding="utf-8", newline="\n")
    p3.write_text(svg3, encoding="utf-8", newline="\n")
    print(f"Wrote and verified {p1}")
    print(f"Wrote and verified {p2}")
    print(f"Wrote and verified {p3}")


if __name__ == "__main__":
    main()
