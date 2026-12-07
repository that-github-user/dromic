"""Generate deterministic SVG benchmark & speedup comparison charts for dromic.

Pure Python standard library (zero external dependencies). Produces light/dark-mode
compatible SVG charts under `docs/assets/`:
- `docs/assets/batch_speedup_vs_c.svg`
- `docs/assets/rhumb_throughput_comparison.svg`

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
    w, h = 920, 444
    x_labels = ["1", "10", "100", "1k", "10k", "100k", "1M", "10M"]
    n_pts = len(x_labels)

    # Measured AMD64 v0.2.0 speedup = (raw_pyproj_geod_ns / dromic_ns), float64
    # Single-threaded pure-Python math (N<=40) + 16K thread-local scratch NumPy (N>40)
    inv_np = [0.399, 0.336, 0.470, 2.74, 6.44, 6.64, 6.38, 6.41]
    # Single-threaded Numba (fastmath=False, parallel=False)
    inv_nb_ser = [2.24, 2.75, 5.60, 6.88, 6.41, 6.38, 6.13, 6.22]
    # Multi-core Numba prange (fastmath=False, 32-core, active at N >= 512)
    inv_nb_par: list[float | None] = [None, None, None, 16.26, 45.53, 59.63, 85.72, 86.54]
    # Multi-threaded GIL-free pyproj.Geod (threads=8, active at N >= 65,536)
    inv_geod_8t: list[float | None] = [None, None, None, None, None, 5.62, 6.66, 6.62]

    dir_np = [0.180, 0.197, 0.167, 0.870, 1.74, 1.83, 1.78, 1.78]
    dir_nb_ser = [1.12, 1.54, 1.80, 1.95, 1.94, 1.97, 1.94, 1.93]
    dir_nb_par: list[float | None] = [None, None, None, 5.63, 27.21, 33.85, 29.47, 30.16]
    dir_geod_8t: list[float | None] = [None, None, None, None, None, 4.53, 5.75, 5.76]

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
            28,
            "dromic Speedup vs. Raw Compiled C Baseline (pyproj.Geod 1T = 1.0x)",
            size=14.8,
            weight="700",
            anchor="middle",
        ),
        _t(
            w / 2,
            46,
            "AMD64 (32-core Windows, Python 3.12, NumPy 2.5, pyproj 3.8): "
            "all 4 colored curves are dromic engines (1T geod tracks 1.0x)",
            size=11.0,
            fill=MUTED,
            anchor="middle",
        ),
    ]

    # Top centered legend (5 items — every dromic curve prefixed with "dromic")
    leg_y = 68
    parts.extend(
        [
            f'<line x1="34" y1="{leg_y}" x2="54" y2="{leg_y}" stroke="{BLUE}" stroke-width="2.4"/>',
            f'<circle cx="44" cy="{leg_y}" r="3.4" fill="{BLUE}"/>',
            _t(59, leg_y + 3.5, "dromic rhumb NumPy (1T)", size=9.6, weight="600"),
            f'<line x1="202" y1="{leg_y}" x2="222" y2="{leg_y}" '
            f'stroke="{GREEN}" stroke-width="2.4"/>',
            f'<polygon points="212,{leg_y - 4.0} 216,{leg_y} 212,{leg_y + 4.0} '
            f'208,{leg_y}" fill="{GREEN}"/>',
            _t(227, leg_y + 3.5, "dromic rhumb numba (1T)", size=9.6, weight="600"),
            f'<line x1="370" y1="{leg_y}" x2="390" y2="{leg_y}" '
            f'stroke="{PURPLE}" stroke-width="2.4"/>',
            f'<polygon points="380,{leg_y - 4.2} 384.2,{leg_y + 3.4} '
            f'375.8,{leg_y + 3.4}" fill="{PURPLE}"/>',
            _t(395, leg_y + 3.5, "dromic rhumb numba (32c)", size=9.6, weight="600"),
            f'<line x1="544" y1="{leg_y}" x2="564" y2="{leg_y}" '
            f'stroke="{TEAL}" stroke-width="2.4"/>',
            f'<rect x="550.8" y="{leg_y - 3.2:.1f}" width="6.4" height="6.4" fill="{TEAL}"/>',
            _t(569, leg_y + 3.5, "dromic geod (8T C)", size=9.6, weight="600"),
            f'<line x1="684" y1="{leg_y}" x2="704" y2="{leg_y}" stroke="{C_BASE}" '
            'stroke-width="2" stroke-dasharray="6,4"/>',
            _t(
                709,
                leg_y + 3.5,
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
            inv_nb_ser,
            inv_nb_par,
            inv_geod_8t,
            {
                0: ("0.40x", 8, 15),
                3: ("2.7x", 4, 17),
                7: ("6.4x (1T)", -2, -10),
            },
            {
                0: ("2.2x", 8, -9),
                3: ("6.9x", 0, -10),
                7: ("6.2x (1T)", -2, 17),
            },
            {
                3: ("16.3x", -2, -10),
                7: ("86.5x (32c)", -2, -10),
            },
            {
                5: ("5.6x (8T)", 4, 17),
            },
        ),
        (
            "Direct: dromic rhumb & geodesic vs. Baseline pyproj.Geod.fwd",
            518.0,
            882.0,
            dir_np,
            dir_nb_ser,
            dir_nb_par,
            dir_geod_8t,
            {
                0: ("0.18x", 8, 15),
                3: ("0.87x", 4, 16),
                7: ("1.78x (1T)", -2, 17),
            },
            {
                0: ("1.1x", 8, -10),
                3: ("2.0x", 0, -10),
                7: ("1.93x (1T)", -2, -10),
            },
            {
                3: ("5.6x", -2, -10),
                7: ("30.2x (32c)", -2, -10),
            },
            {
                7: ("5.8x (8T)", -2, -10),
            },
        ),
    ]

    py_top, py_bot = 108.0, 350.0

    def map_y(val: float) -> float:
        frac = (math.log10(val) - log_ymin) / (log_ymax - log_ymin)
        return py_bot - frac * (py_bot - py_top)

    y_one = map_y(1.0)

    for (
        title,
        px_left,
        px_right,
        np_vals,
        nb_ser,
        nb_par,
        geod_8t,
        np_ann,
        nbs_ann,
        nbp_ann,
        g8_ann,
    ) in panels:
        pw = px_right - px_left
        parts.append(
            _t((px_left + px_right) / 2, 97, title, size=12.5, weight="700", anchor="middle")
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

        # Geodesic 8T branch: dashed connector from N=10k 1T C parity to N=100k (threshold=65,536)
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
                        size=9.6,
                        weight="700",
                        fill=BLUE,
                        anchor=anc,
                        halo=halo_col,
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
                        size=9.6,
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
                        size=9.6,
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
                        size=9.6,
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
            408,
            "Fairness note: Baseline pyproj.Geod solves ellipsoidal geodesics in 1T C; "
            "dromic geod tracks 1.0x in 1T and reaches 6.7x/5.8x (8T) to 9.9x/7.9x (32T).",
            size=9.6,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append(
        _t(
            w / 2,
            423,
            "Linux CI: 2-vCPU x86_64 reaches 8.99x/2.52x (rhumb numba 2c) & 1.48x/1.47x (geod); "
            "4-vCPU aarch64 reaches 21.2x/6.41x & 3.75x/3.46x (inv/dir).",
            size=9.6,
            fill=MUTED,
            anchor="middle",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_throughput_comparison_svg() -> str:
    """Two-panel bar chart: Linux x86_64 CI 10M throughput & same-formula PyGeodesy comparison."""
    w, h = 920, 444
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

    # --- Left panel: Linux x86_64 CI throughput (linear Mpairs/s, ubuntu-24.04 2 CPUs) ---
    lx_label = 180.0
    lx_left = 188.0
    lx_right = 442.0
    lw = lx_right - lx_left
    max_mp = 10.0

    parts.append(
        _t(
            236,
            75,
            "Linux x86_64 CI (2-vCPU, Batch)",
            size=12.2,
            weight="700",
            anchor="middle",
        )
    )

    # Gridlines drawn first
    for tick in [0, 2, 4, 6, 8, 10]:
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
                ("dromic rhumb numba (2c)", 9.31, "9.31 M/s (8.99x)", PURPLE),
                ("dromic rhumb NumPy (1T)", 7.64, "7.64 M/s (7.38x)", BLUE),
                ("dromic rhumb numba (1T)", 5.88, "5.88 M/s (5.68x)", GREEN),
                ("dromic geod (2c C)", 1.53, "1.53 M/s (1.48x)", TEAL),
                ("Baseline: pyproj C (1T)", 1.04, "1.04 M/s (1.0x)", C_BASE),
            ],
        ),
        (
            "Direct (10M rhumb / 1M geod)",
            234.0,
            [
                ("dromic rhumb numba (2c)", 7.09, "7.09 M/s (2.52x)", PURPLE),
                ("dromic rhumb NumPy (1T)", 5.63, "5.63 M/s (2.00x)", BLUE),
                ("dromic rhumb numba (1T)", 5.27, "5.27 M/s (1.87x)", GREEN),
                ("dromic geod (2c C)", 4.12, "4.12 M/s (1.47x)", TEAL),
                ("Baseline: pyproj C (1T)", 2.81, "2.81 M/s (1.0x)", C_BASE),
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

    # --- Right panel: Same-formula O(n^6) Rhumb Series (log10 pairs/s, AMD64) ---
    rx_label = 640.0
    rx_left = 648.0
    rx_right = 890.0
    rw = rx_right - rx_left
    log_min, log_max = 2.0, 8.6  # 100 pairs/s to ~400M pairs/s

    parts.append(
        _t(
            694,
            76,
            "Same O(n^6) Rhumb Series: Inverse (AMD64, log)",
            size=12.0,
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
        ("dromic numba (1M, 32c)", 177_201_283.0, "177M/s (219,400x)", PURPLE),
        ("dromic NumPy (1M, 1T)", 13_191_690.0, "13.2M/s (16,330x)", BLUE),
        ("dromic numba (1M, 1T)", 12_676_681.0, "12.7M/s (15,693x)", GREEN),
        ("dromic numba (N = 1)", 3_643_916.0, "3.64M/s (4,511x)", "#10b981"),
        ("dromic math (N = 1)", 597_300.0, "597k/s (739x)", "#60a5fa"),
        ("Baseline: PyGeodesy", 807.8, "808/s (1.0x)", AMBER),
    ]

    for i, (lbl, rate, rate_txt, col) in enumerate(right_rows):
        by = 102.0 + i * 43.0
        bh = 22.0
        bw = max(6.0, ((math.log10(rate) - log_min) / (log_max - log_min)) * rw)
        parts.append(_t(rx_label, by + 15.0, lbl, size=9.5, fill=TEXT, anchor="end"))
        parts.append(
            f'<rect x="{rx_left:.1f}" y="{by:.1f}" width="{bw:.1f}" '
            f'height="{bh:.1f}" rx="3" fill="{col}"/>'
        )
        if bw > 118:
            parts.append(
                _t(
                    rx_left + bw - 6,
                    by + 15.0,
                    rate_txt,
                    size=9.4,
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
                    by + 15.0,
                    rate_txt,
                    size=9.4,
                    weight="700",
                    fill=TEXT,
                    halo=BG,
                    halo_width=3.0,
                    role_cls="panel-label",
                )
            )

    # Bottom fairness footnote
    parts.append(
        _t(
            w / 2,
            426,
            "Fairness note: Left panel shows Linux x86_64 CI (ubuntu-24.04, 2-vCPU). "
            "Right panel compares Karney O(n^6) rhumb series vs. scalar PyGeodesy.",
            size=9.6,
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
    _assert_no_text_overlaps(svg1, "batch_speedup_vs_c.svg")
    _assert_no_text_overlaps(svg2, "rhumb_throughput_comparison.svg")

    p1 = ASSETS_DIR / "batch_speedup_vs_c.svg"
    p2 = ASSETS_DIR / "rhumb_throughput_comparison.svg"
    p1.write_text(svg1, encoding="utf-8", newline="\n")
    p2.write_text(svg2, encoding="utf-8", newline="\n")
    print(f"Wrote and verified {p1}")
    print(f"Wrote and verified {p2}")


if __name__ == "__main__":
    main()
