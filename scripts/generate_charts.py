"""Generate deterministic SVG benchmark & speedup comparison charts for dromic.

Pure Python standard library (zero external dependencies). Produces light/dark-mode
compatible SVG charts under `docs/assets/`:
- `docs/assets/batch_speedup_vs_c.svg`
- `docs/assets/rhumb_throughput_comparison.svg`
- `docs/assets/v04_capabilities_and_haversine.svg`

Usage:
    python scripts/generate_charts.py
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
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
    w, h = 920, 468
    x_labels = ["1", "10", "100", "1k", "10k", "100k", "1M", "10M"]
    n_pts = len(x_labels)

    # Measured AMD64 v0.4.0 speedup = (raw_pyproj_geod_ns / dromic_ns), float64
    # Single-threaded pure-Python math (N<=50/60) + 16K TLS-scratch NumPy
    inv_np = [0.40, 0.33, 0.45, 2.65, 6.44, 6.08, 5.81, 6.06]
    # Multi-threaded pure NumPy via persistent pool (threads=8, active at N >= 32,768)
    inv_np_8t: list[float | None] = [None, None, None, None, None, 10.01, 9.76, 9.89]
    # Single-threaded AVX2 micro-tiled Numba (fastmath=False, parallel=False)
    inv_nb_ser = [2.07, 3.31, 6.81, 8.68, 7.64, 6.98, 7.03, 7.01]
    # Multi-core Numba prange (fastmath=False, 32-core, active at N >= 512)
    inv_nb_par: list[float | None] = [None, None, None, 12.26, 60.88, 61.24, 87.72, 93.60]
    # Multi-threaded GIL-free pyproj.Geod via persistent pool (threads=8, active at N >= 16,384)
    inv_geod_8t: list[float | None] = [None, None, None, None, None, 4.69, 6.74, 6.70]

    dir_np = [0.18, 0.19, 0.16, 0.83, 1.71, 1.73, 1.72, 1.72]
    dir_np_8t: list[float | None] = [None, None, None, None, None, 2.42, 3.20, 3.29]
    dir_nb_ser = [1.03, 1.81, 1.94, 1.98, 1.98, 1.91, 1.95, 1.95]
    dir_nb_par: list[float | None] = [None, None, None, 5.99, 26.89, 17.39, 29.38, 29.77]
    dir_geod_8t: list[float | None] = [None, None, None, None, None, 4.23, 4.79, 5.85]

    y_min, y_max = 0.08, 220.0
    log_ymin, log_ymax = math.log10(y_min), math.log10(y_max)
    y_ticks = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        'aria-label="Speedup of dromic rhumb and geodesic kernels versus Baseline pyproj.Geod C">',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" '
        f'fill="{BG}" stroke="{BORDER}"/>',
        _t(
            w / 2,
            27,
            "dromic v0.4.0 Speedup vs. Raw Compiled C Baseline (pyproj.Geod 1T = 1.0x)",
            size=14.6,
            weight="700",
            anchor="middle",
        ),
        _t(
            w / 2,
            45,
            "AMD64 (32-core Windows, Python 3.12, NumPy 2.5, pyproj 3.8): "
            "all 5 colored curves are dromic engines (1T geod tracks 1.0x)",
            size=10.8,
            fill=MUTED,
            anchor="middle",
        ),
    ]

    # Two-row centered legend (6 items — every dromic curve prefixed with "dromic")
    leg_y1, leg_y2 = 65, 83
    parts.extend(
        [
            # Row 1: NumPy 1T, NumPy 8T (persistent pool), Numba 1T (AVX2 micro-tiled)
            f'<line x1="126" y1="{leg_y1}" x2="146" y2="{leg_y1}" '
            f'stroke="{BLUE}" stroke-width="2.4"/>',
            f'<circle cx="136" cy="{leg_y1}" r="3.4" fill="{BLUE}"/>',
            _t(152, leg_y1 + 3.5, "dromic rhumb NumPy (1T)", size=9.6, weight="600"),
            f'<line x1="354" y1="{leg_y1}" x2="374" y2="{leg_y1}" '
            f'stroke="{ORANGE}" stroke-width="2.4"/>',
            f'<circle cx="364" cy="{leg_y1}" r="3.6" fill="{BG}" '
            f'stroke="{ORANGE}" stroke-width="2.1"/>',
            _t(380, leg_y1 + 3.5, "dromic rhumb NumPy (8T pool)", size=9.6, weight="600"),
            f'<line x1="608" y1="{leg_y1}" x2="628" y2="{leg_y1}" '
            f'stroke="{GREEN}" stroke-width="2.4"/>',
            f'<polygon points="618,{leg_y1 - 4.0} 622,{leg_y1} 618,{leg_y1 + 4.0} '
            f'614,{leg_y1}" fill="{GREEN}"/>',
            _t(634, leg_y1 + 3.5, "dromic rhumb numba (1T AVX2)", size=9.6, weight="600"),
            # Row 2: Numba 32c, Geod 8T, Baseline pyproj.Geod C
            f'<line x1="126" y1="{leg_y2}" x2="146" y2="{leg_y2}" '
            f'stroke="{PURPLE}" stroke-width="2.4"/>',
            f'<polygon points="136,{leg_y2 - 4.2} 140.2,{leg_y2 + 3.4} '
            f'131.8,{leg_y2 + 3.4}" fill="{PURPLE}"/>',
            _t(152, leg_y2 + 3.5, "dromic rhumb numba (32c)", size=9.6, weight="600"),
            f'<line x1="354" y1="{leg_y2}" x2="374" y2="{leg_y2}" '
            f'stroke="{TEAL}" stroke-width="2.4"/>',
            f'<rect x="360.8" y="{leg_y2 - 3.2:.1f}" width="6.4" height="6.4" fill="{TEAL}"/>',
            _t(380, leg_y2 + 3.5, "dromic geod (8T C pool)", size=9.6, weight="600"),
            f'<line x1="608" y1="{leg_y2}" x2="628" y2="{leg_y2}" stroke="{C_BASE}" '
            'stroke-width="2" stroke-dasharray="6,4"/>',
            _t(
                634,
                leg_y2 + 3.5,
                "Baseline: pyproj.Geod C (1.0x)",
                size=9.6,
                weight="600",
                fill=MUTED,
            ),
        ]
    )

    panels = [
        (
            "Inverse: dromic rhumb & geodesic vs. Baseline pyproj.Geod.inv",
            66.0,
            430.0,
            inv_np,
            inv_np_8t,
            inv_nb_ser,
            inv_nb_par,
            inv_geod_8t,
            {
                0: ("0.40x", 8, 15),
                3: ("2.7x", 4, 16),
                7: ("6.1x (1T)", -2, 18),
            },
            {
                7: ("9.9x (8T)", -2, -10),
            },
            {
                0: ("2.1x", 8, -9),
                3: ("8.7x", -4, 15),
            },
            {
                3: ("12.3x", 2, -10),
                7: ("93.6x (32c)", -2, -10),
            },
            {
                5: ("4.7x (8T)", 4, 17),
            },
        ),
        (
            "Direct: dromic rhumb & geodesic vs. Baseline pyproj.Geod.fwd",
            518.0,
            882.0,
            dir_np,
            dir_np_8t,
            dir_nb_ser,
            dir_nb_par,
            dir_geod_8t,
            {
                0: ("0.18x", 8, 15),
                3: ("0.83x", 4, 16),
                7: ("1.72x (1T)", -2, 17),
            },
            {
                7: ("3.3x (8T)", -2, -8),
            },
            {
                0: ("1.03x", 8, -9),
                3: ("2.0x", 0, -10),
            },
            {
                3: ("6.0x", -2, -10),
                7: ("29.8x (32c)", -2, -10),
            },
            {
                7: ("5.9x (8T)", -2, -10),
            },
        ),
    ]

    py_top, py_bot = 122.0, 368.0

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
        nb_ser,
        nb_par,
        geod_8t,
        np_ann,
        np8_ann,
        nbs_ann,
        nbp_ann,
        g8_ann,
    ) in panels:
        pw = px_right - px_left
        parts.append(
            _t((px_left + px_right) / 2, 111, title, size=12.4, weight="700", anchor="middle")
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
                    size=9.8,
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
                size=10.5,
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
            f'<polyline points="{pts_np}" fill="none" stroke="{BLUE}" stroke-width="2.4" '
            'stroke-linejoin="round"/>'
        )
        # NumPy 8T persistent-pool branch: dashed fork from N=10k 1T to N=100k (threshold=32,768)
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
                f'<polyline points="{pts_np8}" fill="none" stroke="{ORANGE}" stroke-width="2.4" '
                'stroke-linejoin="round"/>'
            )

        pts_nbs = " ".join(f"{x:.1f},{map_y(v):.1f}" for x, v in zip(xs, nb_ser, strict=True))
        parts.append(
            f'<polyline points="{pts_nbs}" fill="none" stroke="{GREEN}" stroke-width="2.4" '
            'stroke-linejoin="round"/>'
        )
        # Parallel branch: dashed connector from N=100 serial to N=1k parallel (threshold=512)
        par_pts = [(xs[i], map_y(v)) for i, v in enumerate(nb_par) if v is not None]
        if par_pts:
            x_fork, y_fork = xs[2], map_y(nb_ser[2])
            parts.append(
                f'<line x1="{x_fork:.1f}" y1="{y_fork:.1f}" '
                f'x2="{par_pts[0][0]:.1f}" y2="{par_pts[0][1]:.1f}" '
                f'stroke="{PURPLE}" stroke-width="1.8" stroke-dasharray="4,3"/>'
            )
            pts_nbp = " ".join(f"{x:.1f},{y:.1f}" for x, y in par_pts)
            parts.append(
                f'<polyline points="{pts_nbp}" fill="none" stroke="{PURPLE}" stroke-width="2.4" '
                'stroke-linejoin="round"/>'
            )

        # Geodesic 8T branch: dashed connector from N=10k 1T C parity to N=100k (threshold=16,384)
        g8_pts = [(xs[i], map_y(v)) for i, v in enumerate(geod_8t) if v is not None]
        if g8_pts:
            x_gfork, y_gfork = xs[4], y_one
            parts.append(
                f'<line x1="{x_gfork:.1f}" y1="{y_gfork:.1f}" '
                f'x2="{g8_pts[0][0]:.1f}" y2="{g8_pts[0][1]:.1f}" '
                f'stroke="{TEAL}" stroke-width="1.8" stroke-dasharray="4,3"/>'
            )
            pts_g8 = " ".join(f"{x:.1f},{y:.1f}" for x, y in g8_pts)
            parts.append(
                f'<polyline points="{pts_g8}" fill="none" stroke="{TEAL}" stroke-width="2.4" '
                'stroke-linejoin="round"/>'
            )

        for x_pos, val in zip(xs, np_vals, strict=True):
            yy = map_y(val)
            parts.append(
                f'<circle cx="{x_pos:.1f}" cy="{yy:.1f}" r="3.5" '
                f'fill="{BLUE}" stroke="{BG}" stroke-width="1"/>'
            )
        for x_pos, yy in np8_pts:
            parts.append(
                f'<circle cx="{x_pos:.1f}" cy="{yy:.1f}" r="3.6" '
                f'fill="{BG}" stroke="{ORANGE}" stroke-width="2.1"/>'
            )
        for x_pos, val in zip(xs, nb_ser, strict=True):
            yy = map_y(val)
            d = 4.2
            parts.append(
                f'<polygon points="{x_pos:.1f},{yy - d:.1f} {x_pos + d:.1f},{yy:.1f} '
                f'{x_pos:.1f},{yy + d:.1f} {x_pos - d:.1f},{yy:.1f}" '
                f'fill="{GREEN}" stroke="{BG}" stroke-width="0.8"/>'
            )
        for x_pos, yy in par_pts:
            parts.append(
                f'<polygon points="{x_pos:.1f},{yy - 4.6:.1f} {x_pos + 4.4:.1f},{yy + 3.6:.1f} '
                f'{x_pos - 4.4:.1f},{yy + 3.6:.1f}" '
                f'fill="{PURPLE}" stroke="{BG}" stroke-width="0.8"/>'
            )
        for x_pos, yy in g8_pts:
            parts.append(
                f'<rect x="{x_pos - 3.4:.1f}" y="{yy - 3.4:.1f}" width="6.8" height="6.8" '
                f'fill="{TEAL}" stroke="{BG}" stroke-width="0.8"/>'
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

        for idx, (x_pos, val) in enumerate(zip(xs, np_vals, strict=True)):
            if idx in np_ann:
                yy = map_y(val)
                txt, dx, dy = np_ann[idx]
                anc = "end" if idx == n_pts - 1 else ("start" if idx == 0 else "middle")
                halo_col = FAST_TINT if (yy + dy) < y_one else SLOW_TINT
                parts.append(
                    _t(
                        x_pos + dx,
                        yy + dy,
                        txt,
                        size=9.5,
                        weight="700",
                        fill=BLUE,
                        anchor=anc,
                        halo=halo_col,
                        role_cls="panel-label",
                    )
                )

        for idx, val_opt in enumerate(np_8t):
            if val_opt is not None and idx in np8_ann:
                yy = map_y(val_opt)
                txt, dx, dy = np8_ann[idx]
                anc = "end" if idx == n_pts - 1 else "middle"
                parts.append(
                    _t(
                        xs[idx] + dx,
                        yy + dy,
                        txt,
                        size=9.5,
                        weight="700",
                        fill=ORANGE,
                        anchor=anc,
                        halo=FAST_TINT,
                        role_cls="panel-label",
                    )
                )

        for idx, (x_pos, val) in enumerate(zip(xs, nb_ser, strict=True)):
            if idx in nbs_ann:
                yy = map_y(val)
                txt, dx, dy = nbs_ann[idx]
                anc = "end" if idx == n_pts - 1 else ("start" if idx == 0 else "middle")
                halo_col = FAST_TINT if (yy + dy) < y_one else SLOW_TINT
                parts.append(
                    _t(
                        x_pos + dx,
                        yy + dy,
                        txt,
                        size=9.5,
                        weight="700",
                        fill="#047857",
                        anchor=anc,
                        halo=halo_col,
                        role_cls="panel-label",
                    )
                )

        for idx, val_opt in enumerate(nb_par):
            if val_opt is not None and idx in nbp_ann:
                yy = map_y(val_opt)
                txt, dx, dy = nbp_ann[idx]
                anc = "end" if idx == n_pts - 1 else "middle"
                parts.append(
                    _t(
                        xs[idx] + dx,
                        yy + dy,
                        txt,
                        size=9.5,
                        weight="700",
                        fill=PURPLE,
                        anchor=anc,
                        halo=FAST_TINT,
                        role_cls="panel-label",
                    )
                )

        for idx, val_opt in enumerate(geod_8t):
            if val_opt is not None and idx in g8_ann:
                yy = map_y(val_opt)
                txt, dx, dy = g8_ann[idx]
                anc = "end" if idx == n_pts - 1 else "middle"
                parts.append(
                    _t(
                        xs[idx] + dx,
                        yy + dy,
                        txt,
                        size=9.5,
                        weight="700",
                        fill=TEAL,
                        anchor=anc,
                        halo=FAST_TINT,
                        role_cls="panel-label",
                    )
                )

    # Y-axis rotated title on far left
    parts.append(
        f'<text x="19" y="{(py_top + py_bot) / 2:.1f}" font-family="{FONT}" font-size="11" '
        f'fill="{MUTED}" text-anchor="middle" '
        f'transform="rotate(-90 19 {(py_top + py_bot) / 2:.1f})">'
        "Speedup vs. raw pyproj.Geod C (log scale)</text>"
    )

    # Bottom fairness footnote
    parts.append(
        _t(
            w / 2,
            430,
            "Fairness note: Baseline pyproj.Geod solves ellipsoidal geodesics in 1T C; "
            "dromic geod tracks 1.0x in 1T and reaches 6.7x/5.9x (8T pool, N >= 16k).",
            size=9.5,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append(
        _t(
            w / 2,
            446,
            "Linux CI v0.4.0 (4-vCPU): x86_64 reaches 21.0x/6.2x (rhumb) & 3.0x/2.7x (geod); "
            "aarch64 reaches 24.0x/7.7x & 3.7x/3.6x (inv/dir).",
            size=9.5,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_throughput_comparison_svg() -> str:
    """Two-panel bar chart: Linux x86_64 CI 10M throughput & same-formula PyGeodesy comparison."""
    w, h = 920, 460
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        'aria-label="Linux x86_64 CI rhumb and geodesic throughput and same-formula speedup">',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" '
        f'fill="{BG}" stroke="{BORDER}"/>',
        _t(
            w / 2,
            28,
            "dromic Throughput Comparisons: Linux x86_64 CI & Same-Formula Rhumb",
            size=14.3,
            weight="700",
            anchor="middle",
        ),
        _t(
            w / 2,
            46,
            "Higher is faster — float64; dromic engines (rhumb & geodesic) vs. "
            "external baselines (pyproj.Geod C, PyGeodesy)",
            size=10.8,
            fill=MUTED,
            anchor="middle",
        ),
    ]

    # --- Left panel: Linux x86_64 CI throughput (linear Mpairs/s, ubuntu-24.04 4 CPUs, v0.4.0) ---
    lx_label = 180.0
    lx_left = 188.0
    lx_right = 442.0
    lw = lx_right - lx_left
    max_mp = 30.0

    parts.append(
        _t(
            236,
            75,
            "Linux x86_64 CI (4-vCPU, v0.4.0)",
            size=12.2,
            weight="700",
            anchor="middle",
        )
    )

    # Gridlines drawn first
    for tick in [0, 5, 10, 15, 20, 25, 30]:
        xx = lx_left + (tick / max_mp) * lw
        parts.append(
            f'<line class="panel-grid" x1="{xx:.1f}" y1="88" x2="{xx:.1f}" y2="366" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(xx, 382, f"{tick}", size=10, fill=MUTED, anchor="middle"))
    parts.append(
        _t(
            (lx_left + lx_right) / 2,
            398,
            "Throughput (Mpairs/s)",
            size=10.5,
            fill=MUTED,
            anchor="middle",
        )
    )

    left_groups = [
        (
            "Inverse (10M rhumb / 1M geod)",
            95.0,
            [
                ("dromic rhumb numba (4c)", 27.52, "27.5 M/s (21.0x)", PURPLE),
                ("dromic rhumb NumPy (1T)", 10.12, "10.1 M/s (7.72x)", BLUE),
                ("dromic rhumb numba (1T)", 8.88, "8.88 M/s (6.77x)", GREEN),
                ("dromic geod (4c C)", 3.90, "3.90 M/s (3.01x)", TEAL),
                ("Baseline: pyproj C (1T)", 1.31, "1.31 M/s (1.0x)", C_BASE),
            ],
        ),
        (
            "Direct (10M rhumb / 1M geod)",
            234.0,
            [
                ("dromic rhumb numba (4c)", 22.06, "22.1 M/s (6.20x)", PURPLE),
                ("dromic geod (4c C)", 10.07, "10.1 M/s (2.67x)", TEAL),
                ("dromic rhumb NumPy (1T)", 8.01, "8.01 M/s (2.25x)", BLUE),
                ("dromic rhumb numba (1T)", 7.95, "7.95 M/s (2.23x)", GREEN),
                ("Baseline: pyproj C (1T)", 3.56, "3.56 M/s (1.0x)", C_BASE),
            ],
        ),
    ]

    for grp_title, y0, rows in left_groups:
        parts.append(_t(24, y0, grp_title, size=10.6, weight="700", fill=TEXT))
        for i, (lbl, val, val_txt, col) in enumerate(rows):
            by = y0 + 9.0 + i * 24.0
            bh = 17.5
            bw = (val / max_mp) * lw
            parts.append(_t(lx_label, by + 12.5, lbl, size=9.4, fill=TEXT, anchor="end"))
            parts.append(
                f'<rect x="{lx_left:.1f}" y="{by:.1f}" width="{bw:.1f}" '
                f'height="{bh:.1f}" rx="3" fill="{col}"/>'
            )
            if bw > 108:
                parts.append(
                    _t(
                        lx_left + bw - 6,
                        by + 12.5,
                        val_txt,
                        size=9.2,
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
                        size=9.2,
                        weight="700",
                        fill=TEXT,
                        halo=BG,
                        halo_width=3.0,
                        role_cls="panel-label",
                    )
                )

    # Vertical divider between panels
    parts.append(f'<line x1="464" y1="68" x2="464" y2="400" stroke="{GRID}" stroke-width="1.2"/>')

    # --- Right panel: Same-formula O(n^6) Rhumb Series (log10 pairs/s, AMD64 v0.4.0) ---
    rx_label = 640.0
    rx_left = 648.0
    rx_right = 890.0
    rw = rx_right - rx_left
    log_min, log_max = 2.0, 8.6  # 100 pairs/s to ~400M pairs/s

    parts.append(
        _t(
            694,
            76,
            "Same O(n^6) Rhumb Series: Inverse (AMD64 v0.4.0)",
            size=11.8,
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
    ]:
        xx = rx_left + ((exp - log_min) / (log_max - log_min)) * rw
        parts.append(
            f'<line class="panel-grid" x1="{xx:.1f}" y1="90" x2="{xx:.1f}" y2="366" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(xx, 382, lbl, size=9.6, fill=MUTED, anchor="middle"))
    parts.append(
        _t(
            (rx_left + rx_right) / 2,
            398,
            "Pairs per second (log10 scale)",
            size=10.5,
            fill=MUTED,
            anchor="middle",
        )
    )

    right_rows = [
        ("dromic numba (1M, 32c)", 179_211_470.0, "179M/s (221,850x)", PURPLE),
        ("dromic NumPy (1M, 8T)", 19_960_080.0, "20.0M/s (24,710x)", ORANGE),
        ("dromic numba (1M, 1T)", 14_367_816.0, "14.4M/s (17,790x)", GREEN),
        ("dromic NumPy (1M, 1T)", 11_876_485.0, "11.9M/s (14,700x)", BLUE),
        ("dromic.numba (N = 1)", 5_117_707.0, "5.12M/s (6,335x)", "#10b981"),
        ("dromic math (N = 1)", 577_601.0, "578k/s (715x)", "#60a5fa"),
        ("Baseline: PyGeodesy", 807.8, "808/s (1.0x)", AMBER),
    ]

    for i, (lbl, rate, rate_txt, col) in enumerate(right_rows):
        by = 98.0 + i * 37.5
        bh = 20.5
        bw = max(6.0, ((math.log10(rate) - log_min) / (log_max - log_min)) * rw)
        parts.append(_t(rx_label, by + 14.0, lbl, size=9.4, fill=TEXT, anchor="end"))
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
                    size=9.2,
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
                    size=9.2,
                    weight="700",
                    fill=TEXT,
                    halo=BG,
                    halo_width=3.0,
                    role_cls="panel-label",
                )
            )

    # Bottom fairness footnotes
    parts.append(
        _t(
            w / 2,
            425,
            "Fairness note: Left panel shows Linux x86_64 CI (ubuntu-24.04, 4-vCPU, v0.4.0). "
            "Right panel compares Karney O(n^6) rhumb series vs. scalar PyGeodesy.",
            size=9.5,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append(
        _t(
            w / 2,
            442,
            "Linux x86_64 CI rhumb_distance (1M): 33.7M/s (Numba 4c, 26.0x vs C, "
            "1.72x vs Haversine) | aarch64 CI (4c): 32.0M/s (28.9x vs C, 1.98x vs Haversine).",
            size=9.5,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_v04_highlights_svg() -> str:
    """Two-panel v0.4.0 showcase: speedups over v0.3.0 & WGS84 accuracy-vs-speed Pareto plot."""
    w, h = 920, 464
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        'aria-label="dromic v0.4.0 speedups over v0.3.0 and WGS84 accuracy versus Haversine">',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" '
        f'fill="{BG}" stroke="{BORDER}"/>',
        _t(
            w / 2,
            28,
            "dromic v0.4.0: Speedups Over v0.3.0 & Exact WGS84 vs. Spherical Haversine",
            size=14.2,
            weight="700",
            anchor="middle",
        ),
        _t(
            w / 2,
            46,
            "AMD64 (32-core Windows, float64): v0.4.0 custom-ellipsoid & spatial gains (left) "
            "and 10M-pair speed vs. WGS84 max error (right)",
            size=10.6,
            fill=MUTED,
            anchor="middle",
        ),
    ]

    # --- Left panel: v0.4.0 speedup over v0.3.0 (log10 scale, 1x to 450x) ---
    lx_label = 186.0
    lx_left = 194.0
    lx_right = 442.0
    lw = lx_right - lx_left
    l_min, l_max = 0.0, math.log10(450.0)

    parts.append(
        _t(
            238,
            75,
            "v0.4.0 Speedup Over v0.3.0 (Higher = Faster)",
            size=11.8,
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
            "Speedup ratio vs. dromic v0.3.0 (log scale)",
            size=10.3,
            fill=MUTED,
            anchor="middle",
        )
    )

    v04_rows = [
        ("nearest_on_path (5k legs)", 262.4, "262x (0.35 ms)", PURPLE),
        ("GRS80 rhumb_inv (1M, NB)", 112.0, "112x (5.7 ns/p)", PURPLE),
        ("MARS rhumb_inv (1M, NB)", 110.4, "110x (5.7 ns/p)", "#6d28d9"),
        ("Table within_radius (100k)", 73.1, "73x (0.15 ms NB)", TEAL),
        ("geodesic_intersect (10k)", 41.6, "42x (1.33 \u00b5s/p)", TEAL),
        ("FAI_SPHERE inv (1M, NP 8T)", 16.1, "16.1x (20.7 ns/p)", ORANGE),
        ("rhumb_cross_track (10k)", 11.7, "11.7x (22 ms NP)", ORANGE),
        ("geodesic_intersect (N=1)", 9.2, "9.2x (16.8 \u00b5s)", GREEN),
        ("Array API pdist (500)", 5.2, "5.2x (26.4 ms)", BLUE),
    ]

    for i, (lbl, ratio, ratio_txt, col) in enumerate(v04_rows):
        by = 94.0 + i * 30.2
        bh = 19.0
        bw = max(6.0, ((math.log10(ratio) - l_min) / (l_max - l_min)) * lw)
        parts.append(_t(lx_label, by + 13.0, lbl, size=9.2, fill=TEXT, anchor="end"))
        parts.append(
            f'<rect x="{lx_left:.1f}" y="{by:.1f}" width="{bw:.1f}" '
            f'height="{bh:.1f}" rx="3" fill="{col}"/>'
        )
        if bw > 108:
            parts.append(
                _t(
                    lx_left + bw - 6,
                    by + 13.0,
                    ratio_txt,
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
                    by + 13.0,
                    ratio_txt,
                    size=9.0,
                    weight="700",
                    fill=TEXT,
                    halo=BG,
                    halo_width=3.0,
                    role_cls="panel-label",
                )
            )

    # Vertical divider between panels
    parts.append(f'<line x1="464" y1="68" x2="464" y2="404" stroke="{GRID}" stroke-width="1.2"/>')

    # --- Right panel: 2-D Log-Log Pareto Frontier (WGS84 Max Error vs. 10M Throughput) ---
    rx_left = 516.0
    rx_right = 890.0
    ry_top = 92.0
    ry_bot = 368.0
    rw = rx_right - rx_left
    rh = ry_bot - ry_top

    ex_min, ex_max = -9.0, 5.5
    ey_min, ey_max = math.log10(8.0), math.log10(420.0)

    def map_rx(err_m: float) -> float:
        return rx_left + ((math.log10(err_m) - ex_min) / (ex_max - ex_min)) * rw

    def map_ry(mp_s: float) -> float:
        return ry_bot - ((math.log10(mp_s) - ey_min) / (ey_max - ey_min)) * rh

    parts.append(
        _t(
            (rx_left + rx_right) / 2,
            75,
            "10M-Pair Speed vs. WGS84 Error (Top-Left = Best)",
            size=11.6,
            weight="700",
            anchor="middle",
        )
    )

    y_hav = map_ry(21.45)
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

    for ytick in [10.0, 20.0, 50.0, 100.0, 250.0]:
        yy = map_ry(ytick)
        parts.append(
            f'<line class="panel-grid" x1="{rx_left:.1f}" y1="{yy:.1f}" x2="{rx_right:.1f}" '
            f'y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(_t(rx_left - 6, yy + 3.5, f"{int(ytick)}", size=9.4, fill=MUTED, anchor="end"))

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
            rx_left + 14.0,
            ry_top + 100.0,
            "Faster AND >10^12x lower error",
            anchor="start",
            fill_bg=FAST_TINT,
            stroke_bg="#a7f3d0",
            fill_text="#047857",
            size=9.2,
        )
    )

    scatter_pts = [
        (
            22.35e-9,
            249.4,
            "dromic rhumb NB 32c: 249 M/s (22 nanometers)",
            PURPLE,
            "tri",
            10.0,
            4.0,
            "start",
        ),
        (
            22.35e-9,
            22.8,
            "dromic rhumb NP 8T: 22.8 M/s (0 Numba)",
            ORANGE,
            "ring",
            10.0,
            -18.0,
            "start",
        ),
        (
            22.35e-9,
            18.3,
            "dromic rhumb NB 1T: 18.3 M/s",
            GREEN,
            "dia",
            10.0,
            3.0,
            "start",
        ),
        (
            14.90e-9,
            14.9,
            "dromic geod 8T C: 14.9 M/s (15 nanometers)",
            TEAL,
            "sq",
            12.0,
            16.0,
            "start",
        ),
        (
            37_869.2,
            21.45,
            "Haversine (NP 1T): 21.4 M/s, 37.9 km err",
            AMBER,
            "dia",
            16.0,
            -12.0,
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
                size=9.1,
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
            430,
            "Error reduction: dromic achieves single-digit to 22-nanometer max WGS84 error vs. "
            "Haversine's 12.1 km median / 37.9 km max (555 m even on 0.1-100 km legs).",
            size=9.4,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append(
        _t(
            w / 2,
            446,
            "All v0.4.0 engines are 100% pure-Python py3-none-any + optional fastmath=False Numba "
            "(0 compiled extensions of our own; 0-ULP same-host parity).",
            size=9.4,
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

    # Check z-order per panel: no panel-grid <line> may appear after a panel-label in the same half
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
                # Same horizontal half of the 920px figure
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
    svg3 = build_v04_highlights_svg()
    _assert_no_text_overlaps(svg1, "batch_speedup_vs_c.svg")
    _assert_no_text_overlaps(svg2, "rhumb_throughput_comparison.svg")
    _assert_no_text_overlaps(svg3, "v04_capabilities_and_haversine.svg")

    p1 = ASSETS_DIR / "batch_speedup_vs_c.svg"
    p2 = ASSETS_DIR / "rhumb_throughput_comparison.svg"
    p3 = ASSETS_DIR / "v04_capabilities_and_haversine.svg"
    p1.write_text(svg1, encoding="utf-8", newline="\n")
    p2.write_text(svg2, encoding="utf-8", newline="\n")
    p3.write_text(svg3, encoding="utf-8", newline="\n")
    print(f"Wrote and verified {p1}")
    print(f"Wrote and verified {p2}")
    print(f"Wrote and verified {p3}")


if __name__ == "__main__":
    main()
