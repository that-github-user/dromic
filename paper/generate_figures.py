"""Generate the LaTeX/PGFPlots vector figures for the loxodrome-orthodrome paper.

Reads exact experimental metrics directly from ``paper/results.json`` and
``paper/geographiclib_comparison.json`` and computes exact WGS84 trajectories via ``dromic``
(zero third-party Python plotting dependencies).
Emits standalone LaTeX/PGFPlots/TikZ sources under ``paper/figures/`` designed at
exact 1:1 manuscript width (``15.86 cm`` / ``6.24 in`` for 11pt A4 with 1-inch margins)
using native Computer Modern typography, compiles publication vector PDFs via
``pdflatex``, and exports dark/light-mode safe vector SVGs under ``docs/assets/`` via
``pdftocairo -svg``:

- ``paper_fig1_multi_root_geometry`` (globe + unwrapped Mercator multi-root geometry)
- ``paper_fig2_tangency_bifurcation`` (multiplicity-2 tangency conditioning vs baselines)
- ``paper_fig3_near_polar_accuracy`` (near-polar conditioning to 111 micrometers)
- ``paper_fig4_spiral_and_throughput`` (time per pair on spirals and batch throughput scaling)
- ``paper_fig5_first_integer_rule`` (sheet coordinate, cost, and the candidates of one pair)
- ``paper_fig6_distance_error`` (proved bound and largest errors of the distance)

Usage:
    python paper/generate_figures.py                # emit .tex, compile .pdf, export .svg
    python paper/generate_figures.py --tex-only     # emit .tex sources only
    python paper/generate_figures.py --postprocess-svg  # add white backdrop & verify SVGs
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper.this_machine import threads  # noqa: E402

import dromic  # noqa: E402

PAPER_DIR = ROOT / "paper"
FIGURES_DIR = PAPER_DIR / "figures"
ASSETS_DIR = ROOT / "docs" / "assets"
RESULTS_PATH = PAPER_DIR / "results.json"
COMPARISON_PATH = PAPER_DIR / "geographiclib_comparison.json"

_WGS84_F = 1.0 / 298.257223563
_WGS84_E = math.sqrt(_WGS84_F * (2.0 - _WGS84_F))

# Shared LaTeX preamble with restrained colorblind-safe publication palette
_COMMON_PREAMBLE = r"""\documentclass[11pt,border=2pt]{standalone}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc,positioning}

% Restrained colorblind-safe academic palette (print & screen legible)
\definecolor{colNavy}{HTML}{004488}
\definecolor{colVermilion}{HTML}{BB3311}
\definecolor{colTeal}{HTML}{007766}
\definecolor{colAmber}{HTML}{CC6600}
\definecolor{colPurple}{HTML}{663399}
\definecolor{colSky}{HTML}{2B7BBA}
\definecolor{colSlate}{HTML}{555555}

\pgfplotsset{
  journal axis/.style={
    axis background/.style={fill=white},
    axis line style={line width=0.55pt, black},
    tick align=inside,
    tick style={line width=0.4pt, black!80},
    major tick length=3.2pt,
    minor tick length=1.8pt,
    tick label style={font=\scriptsize, black},
    label style={font=\footnotesize, black},
    title style={font=\small, black, yshift=2pt},
    major grid style={line width=0.3pt, draw=black!14},
    legend style={
      font=\scriptsize,
      draw=black!35,
      fill=white,
      fill opacity=0.94,
      text opacity=1,
      line width=0.4pt,
      inner sep=2.5pt,
      row sep=0.8pt,
      rounded corners=0pt,
    },
    legend cell align={left},
  },
}
"""

FIGURE_ARIA_LABELS: dict[str, str] = {
    "paper_fig1_multi_root_geometry": (
        "WGS84 loxodrome-orthodrome 0, 2, and 3-root geometry on an orthographic globe "
        "and unwrapped Mercator plane"
    ),
    "paper_fig2_tangency_bifurcation": (
        "Multiplicity-2 tangency bifurcation error in meters versus transverse offset "
        "comparing the proposed Clairaut-Mercator method with fair unpartitioned baselines"
    ),
    "paper_fig3_near_polar_accuracy": (
        "Earth-scale near-polar surface position error down to 111 micrometers from the "
        "North Pole and worst-case error across polar regimes in nanometers"
    ),
    "paper_fig4_spiral_and_throughput": (
        "Time per pair on tightly wound spirals with the first-integer rule and with a complete "
        "enumeration of the search window, and verified batch throughput across batch sizes"
    ),
    "paper_fig5_first_integer_rule": (
        "Sheet coordinate and cost along a geodesic with the division points between which both "
        "are monotone, all crossings, and the single candidate on each piece"
    ),
    "paper_fig6_distance_error": (
        "Proved bound of the error of the compiled distance, and the largest errors of dromic and "
        "GeographicLib for random pairs of points from 1 millimeter to 19,900 kilometers"
    ),
}


def _psi_wgs84(lat_deg: float) -> float:
    phi = math.radians(lat_deg)
    s = math.sin(phi)
    return math.asinh(math.tan(phi)) - _WGS84_E * math.atanh(_WGS84_E * s)


def _ortho_project(
    lat_deg: float,
    lon_deg: float,
    lat0_deg: float,
    lon0_deg: float,
    radius: float,
) -> tuple[float, float, bool]:
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    phi0 = math.radians(lat0_deg)
    lam0 = math.radians(lon0_deg)
    dl = lam - lam0
    cos_c = math.sin(phi0) * math.sin(phi) + math.cos(phi0) * math.cos(phi) * math.cos(dl)
    x = radius * math.cos(phi) * math.sin(dl)
    y = radius * (math.cos(phi0) * math.sin(phi) - math.sin(phi0) * math.cos(phi) * math.cos(dl))
    return x, y, cos_c >= 0.0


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


def _tikz_visible_polylines(pts: list[tuple[float, float, bool]], style: str) -> list[str]:
    """Emit TikZ \\draw commands for visible orthographic globe segments."""
    out: list[str] = []
    seg: list[tuple[float, float]] = []

    def flush() -> None:
        if len(seg) >= 2:
            coords = " -- ".join(f"({x:.4f},{y:.4f})" for x, y in seg)
            out.append(f"  \\draw[{style}] {coords};")

    for x, y, vis in pts:
        if vis:
            seg.append((x, y))
        else:
            flush()
            seg = []
    flush()
    return out


def _pgf_coords(pts: list[tuple[float, float]], fmt_x: str = ".4f", fmt_y: str = ".6g") -> str:
    return " ".join(f"({format(x, fmt_x)},{format(y, fmt_y)})" for x, y in pts)


def _assert_tex_invariants(tex: str, name: str) -> None:
    """Enforce publication invariants on generated LaTeX figure source."""
    if re.search(r"\bnm\b", tex):
        raise AssertionError(f"{name}: forbidden bare 'nm' token found in LaTeX source")
    if "C++ GeographicLib" in tex:
        raise AssertionError(f"{name}: forbidden 'C++ GeographicLib' string found in LaTeX source")


# =============================================================================
# Figure 1: Orthographic Globe + Unwrapped Mercator Multi-Root Geometry
# =============================================================================
def build_fig1_tex() -> str:
    """Fig 1: Orthographic globe + unwrapped Mercator (Lambda, psi) 0/2/3-root geometry."""
    g3_raw = _sample_geod(-45.0, -63.0, 45.0, 97.0, 180)
    r3_raw = _sample_rhumb(-47.0, -53.0, 49.0, 87.0, 180)
    g2_raw = _sample_geod(30.0, 0.0, 30.0, 90.0, 120)
    r2_raw = _sample_rhumb(36.0, 0.0, 36.0, 90.0, 100)
    r0_raw = _sample_rhumb(55.0, 0.0, 55.0, 80.0, 80)

    ix3_la, ix3_lo, _, _ = dromic.geodesic_rhumb_segment_intersections(
        -45.0, -63.0, 45.0, 97.0, -47.0, -53.0, 49.0, 87.0
    )
    ix2_la, ix2_lo, _, _ = dromic.geodesic_rhumb_segment_intersections(
        30.0, 0.0, 30.0, 90.0, 36.0, 0.0, 36.0, 90.0
    )

    # Orthographic projection in cm, centered at (0, 0)
    rad = 2.52
    lat0, lon0 = 14.0, 22.0

    globe_lines: list[str] = []
    # Graticule parallels and meridians
    for lat_g in (-60, -30, 0, 30, 60):
        gpts = [_ortho_project(lat_g, -180 + 3 * k, lat0, lon0, rad) for k in range(121)]
        if lat_g == 0:
            globe_lines.extend(
                _tikz_visible_polylines(gpts, "black!60, densely dashed, line width=0.55pt")
            )
        else:
            globe_lines.extend(_tikz_visible_polylines(gpts, "black!18, dotted, line width=0.45pt"))
    for lon_g in range(-150, 181, 30):
        mpts = [_ortho_project(-88 + 2 * k, lon_g, lat0, lon0, rad) for k in range(89)]
        globe_lines.extend(_tikz_visible_polylines(mpts, "black!18, dotted, line width=0.45pt"))

    # Trajectories on globe
    globe_lines.extend(
        _tikz_visible_polylines(
            [_ortho_project(la, lo, lat0, lon0, rad) for la, lo in r0_raw],
            "colSlate, densely dotted, line width=0.95pt",
        )
    )
    globe_lines.extend(
        _tikz_visible_polylines(
            [_ortho_project(la, lo, lat0, lon0, rad) for la, lo in g2_raw],
            "colPurple, solid, line width=1.0pt",
        )
    )
    globe_lines.extend(
        _tikz_visible_polylines(
            [_ortho_project(la, lo, lat0, lon0, rad) for la, lo in r2_raw],
            "colVermilion, densely dashed, line width=0.9pt",
        )
    )
    globe_lines.extend(
        _tikz_visible_polylines(
            [_ortho_project(la, lo, lat0, lon0, rad) for la, lo in g3_raw],
            "colNavy, solid, line width=1.1pt",
        )
    )
    globe_lines.extend(
        _tikz_visible_polylines(
            [_ortho_project(la, lo, lat0, lon0, rad) for la, lo in r3_raw],
            "colAmber, dash pattern=on 5pt off 1.6pt on 1pt off 1.6pt, line width=0.95pt",
        )
    )

    # Intersection markers on globe
    for i in range(len(ix3_la)):
        px, py, vis = _ortho_project(float(ix3_la[i]), float(ix3_lo[i]), lat0, lon0, rad)
        if vis:
            globe_lines.append(
                f"  \\filldraw[fill=colTeal, draw=white, line width=0.45pt] "
                f"({px:.4f},{py:.4f}) circle (1.85pt);"
            )
    for i in range(len(ix2_la)):
        px, py, vis = _ortho_project(float(ix2_la[i]), float(ix2_lo[i]), lat0, lon0, rad)
        if vis:
            globe_lines.append(
                f"  \\node[diamond, fill=colPurple, draw=white, line width=0.4pt, "
                f"inner sep=1.25pt] at ({px:.4f},{py:.4f}) {{}};"
            )

    # Unwrapped Mercator coordinates
    g3_merc = [(lo, _psi_wgs84(la)) for la, lo in _unwrap_lons(g3_raw, -63.0)]
    r3_merc = [(lo, _psi_wgs84(la)) for la, lo in _unwrap_lons(r3_raw, -53.0)]
    g2_merc = [(lo, _psi_wgs84(la)) for la, lo in _unwrap_lons(g2_raw, 0.0)]
    r2_merc = [(lo, _psi_wgs84(la)) for la, lo in _unwrap_lons(r2_raw, 0.0)]
    r0_merc = [(lo, _psi_wgs84(la)) for la, lo in _unwrap_lons(r0_raw, 0.0)]
    ix3_merc = [(float(ix3_lo[i]), _psi_wgs84(float(ix3_la[i]))) for i in range(len(ix3_la))]
    ix2_merc = [(float(ix2_lo[i]), _psi_wgs84(float(ix2_la[i]))) for i in range(len(ix2_la))]

    # Equator label anchor on globe
    eq_x, eq_y, _ = _ortho_project(0.0, -40.0, lat0, lon0, rad)

    return (
        _COMMON_PREAMBLE
        + r"""\usetikzlibrary{shapes.geometric}
\begin{document}
\begin{tikzpicture}

  % ---- Panel (b): Unwrapped Mercator plane (anchor reference for height) ----
  \begin{axis}[
    name=merc,
    journal axis,
    at={(6.55cm, 0cm)},
    anchor=south west,
    width=8.95cm,
    height=5.65cm,
    scale only axis,
    title={(b) Unwrapped Mercator plane $(\Lambda, \psi)$},
    xmin=-72, xmax=108,
    ymin=-1.18, ymax=1.42,
    xtick={-60,-30,0,30,60,90},
    xticklabels={$-60^\circ$,$-30^\circ$,$0^\circ$,$30^\circ$,$60^\circ$,$90^\circ$},
    ytick={-1.0,-0.5,0.0,0.5,1.0},
    yticklabels={$-1.0$,$-0.5$,$0.0$,$0.5$,$1.0$},
    xlabel={Unwrapped longitude $\Lambda$ (deg)},
    ylabel={Isometric latitude $\psi$},
    xmajorgrids=true,
    ymajorgrids=true,
    legend to name=fig1legend,
    legend columns=3,
    legend style={
      font=\scriptsize,
      draw=black!35,
      fill=white,
      line width=0.4pt,
      inner xsep=5pt,
      inner ysep=2.5pt,
      column sep=8pt,
      row sep=1pt,
      /tikz/every even column/.append style={column sep=10pt},
    },
  ]
    % Equator line
    \addplot[black!60, densely dashed, line width=0.55pt, forget plot]
      coordinates {(-72,0) (108,0)};

    % 3-root geodesic and rhumb
    \addplot[colNavy, solid, line width=1.1pt]
      coordinates {"""
        + _pgf_coords(g3_merc, ".3f", ".4f")
        + r"""};
    \addlegendentry{Geodesic across the equator}

    \addplot[colAmber, dash pattern=on 5pt off 1.6pt on 1pt off 1.6pt, line width=0.95pt]
      coordinates {"""
        + _pgf_coords(r3_merc, ".3f", ".4f")
        + r"""};
    \addlegendentry{Loxodrome, three crossings}

    \addplot[only marks, mark=*, mark size=1.85pt,
             mark options={fill=colTeal, draw=white, line width=0.4pt}]
      coordinates {"""
        + _pgf_coords(ix3_merc, ".3f", ".4f")
        + r"""};
    \addlegendentry{Its crossings}

    % 2-root arch geodesic (solid line; legend icon includes diamond crossing mark)
    \addplot[colPurple, solid, line width=1.0pt, forget plot]
      coordinates {"""
        + _pgf_coords(g2_merc, ".3f", ".4f")
        + r"""};
    \addlegendimage{colPurple, solid, line width=1.0pt, mark=diamond*, mark size=2.1pt,
                    mark options={fill=colPurple, draw=white, line width=0.35pt}}
    \addlegendentry{Geodesic in the north}

    \addplot[colVermilion, densely dashed, line width=0.9pt]
      coordinates {"""
        + _pgf_coords(r2_merc, ".3f", ".4f")
        + r"""};
    \addlegendentry{Parallel $36^\circ\mathrm{N}$, two crossings}

    % 0-root disjoint parallel
    \addplot[colSlate, densely dotted, line width=0.95pt]
      coordinates {"""
        + _pgf_coords(r0_merc, ".3f", ".4f")
        + r"""};
    \addlegendentry{Parallel $55^\circ\mathrm{N}$, none}

    % 2-root intersection markers (plotted over lines)
    \addplot[only marks, mark=diamond*, mark size=2.3pt,
             mark options={fill=colPurple, draw=white, line width=0.4pt}, forget plot]
      coordinates {"""
        + _pgf_coords(ix2_merc, ".3f", ".4f")
        + r"""};

    % Minimalist unboxed curvature regime & direct curve labels
    \node[anchor=west, font=\scriptsize, text=black!72] at (axis cs:-68, 1.24)
      {$\psi > 0$: concave ($\psi''\!<\!0$)};
    \node[anchor=east, font=\scriptsize, text=black!72] at (axis cs:104, -0.98)
      {$\psi < 0$: convex ($\psi''\!>\!0$)};
    \node[anchor=west, font=\scriptsize\itshape, text=black!65] at (axis cs:-68, 0.09)
      {Equator ($\psi = 0$)};
    \node[anchor=south, font=\scriptsize, text=colSlate] at (axis cs:44, 1.18)
      {$55^\circ\mathrm{N}$};
    \node[anchor=south, font=\scriptsize, text=colPurple] at (axis cs:40, 0.78)
      {northern arch};
    \node[anchor=west, font=\scriptsize, text=colNavy] at (axis cs:30, -0.32)
      {S-curve};
    \draw[colNavy!70, line width=0.45pt] (axis cs:29, -0.28) -- (axis cs:7.5, -0.18);
  \end{axis}

  % ---- Panel (a): Orthographic globe (aligned vertically with Mercator axis) ----
  \begin{scope}[shift={(2.65cm, 2.825cm)}]
    % Crisp white globe disk and thin limb
    \fill[white] (0,0) circle (2.52cm);
    \begin{scope}
      \clip (0,0) circle (2.52cm);
"""
        + "\n".join(globe_lines)
        + f"""
      \\node[anchor=south west, font=\\scriptsize\\itshape, text=black!68, inner sep=1pt]
        at ({eq_x - 0.15:.4f},{eq_y + 0.08:.4f}) {{Equator}};
    \\end{{scope}}
    \\draw[black!85, line width=0.6pt] (0,0) circle (2.52cm);
  \\end{{scope}}

  % Panel (a) title aligned to exact baseline of Panel (b) title
  \\node[font=\\small, black, anchor=base] at (2.65cm, 6.07cm)
    {{(a) Orthographic globe (WGS84)}};

  % Centered unified legend below both panels
  \\node[anchor=north] at ($(0.13cm, 0cm)!0.5!(merc.south east) + (0, -0.88cm)$)
    {{\\pgfplotslegendfromname{{fig1legend}}}};

\\end{{tikzpicture}}
\\end{{document}}
"""
    )


# =============================================================================
# Figure 2: Multiplicity-2 Tangency Bifurcation
# =============================================================================
def build_fig2_tex(data: dict[str, Any]) -> str:
    """Fig 2: Log-log tangency bifurcation error in meters vs Delta phi."""
    panels_data: dict[str, dict[str, list[tuple[float, float]]]] = {}
    newton_stalls: dict[str, list[tuple[float, float, int]]] = {}
    for mode in ("parallel", "oblique_clairaut"):
        rows = [r for r in data["exp2_tangency"][mode] if r["dphi_deg"] > 0.0]
        # Sort ascending by dphi_deg for clean PGFPlots lines
        rows.sort(key=lambda r: float(r["dphi_deg"]))
        rs_gap: list[tuple[float, float]] = []
        rs_pos: list[tuple[float, float]] = []
        fn_pos: list[tuple[float, float]] = []
        gb_pos: list[tuple[float, float]] = []
        stalls: list[tuple[float, float, int]] = []
        for r in rows:
            dp = float(r["dphi_deg"])
            rs_gap.append((dp, float(r["dromic_rust"]["max_curve_cross_gap_nanometers"]) * 1e-9))
            rs_pos.append((dp, float(r["dromic_rust"]["max_pos_err_nanometers"]) * 1e-9))
            fn_m = float(r["fair_newton_5start"]["max_pos_err_nanometers"]) * 1e-9
            if math.isfinite(fn_m) and fn_m > 0:
                fn_pos.append((dp, fn_m))
                if int(r["fair_newton_5start"]["n_solver"]) != 2:
                    stalls.append((dp, fn_m, int(r["fair_newton_5start"]["n_solver"])))
            gb_m = float(r["fair_grid_brent_64"]["max_pos_err_nanometers"]) * 1e-9
            if math.isfinite(gb_m) and gb_m > 0:
                gb_pos.append((dp, gb_m))
        panels_data[mode] = {
            "rs_gap": rs_gap,
            "rs_pos": rs_pos,
            "fn_pos": fn_pos,
            "gb_pos": gb_pos,
        }
        newton_stalls[mode] = stalls

    # Conditioning guide: c_ref * dphi^(-1/2)
    ref_par = [(10.0**k, 1.5e-9 * (10.0 ** (-0.5 * k))) for k in range(-12, 1)]
    ref_obl = [(10.0**k, 4.0e-9 * (10.0 ** (-0.5 * k))) for k in range(-12, 1)]

    par = panels_data["parallel"]
    obl = panels_data["oblique_clairaut"]

    # Build tiny crisp unboxed root-count labels for Newton stall points (n != 2)
    def _stall_nodes(stalls: list[tuple[float, float, int]], y_shift_map: dict[float, str]) -> str:
        lines: list[str] = []
        for dp, err_m, n_sol in stalls:
            pos = y_shift_map.get(dp, "above, yshift=1.5pt")
            lines.append(
                f"    \\node[font=\\tiny, text=colVermilion, inner sep=0.5pt, {pos}] "
                f"at (axis cs:{dp:.1e},{err_m:.4e}) {{{n_sol}}};"
            )
        return "\n".join(lines)

    par_stall_tex = _stall_nodes(
        newton_stalls["parallel"],
        {
            1e-12: "above right, xshift=1pt, yshift=1pt",
            1e-11: "above right, xshift=1.5pt, yshift=1.5pt",
            1e-10: "above right, xshift=0.5pt, yshift=2pt",
            1e-9: "above right, xshift=1pt, yshift=1.5pt",
        },
    )
    obl_stall_tex = _stall_nodes(
        newton_stalls["oblique_clairaut"],
        {
            1e-12: "above right, xshift=1pt, yshift=0.5pt",
            1e-11: "above right, xshift=1pt, yshift=1.5pt",
            1e-10: "right, xshift=3.5pt, yshift=0.5pt",
            1e-9: "above right, xshift=1pt, yshift=1.5pt",
        },
    )

    return (
        _COMMON_PREAMBLE
        + r"""\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={
    group size=2 by 1,
    horizontal sep=0.65cm,
    y descriptions at=edge left,
  },
  journal axis,
  width=6.38cm,
  height=4.95cm,
  scale only axis,
  xmode=log,
  ymode=log,
  xmin=3e-13, xmax=3.2,
  ymin=5e-11, ymax=3.5e-2,
  xtick={1e-12,1e-10,1e-8,1e-6,1e-4,1e-2,1e0},
  ytick={1e-10,1e-8,1e-6,1e-4,1e-2},
  minor x tick num=1,
  minor y tick num=1,
  xmajorgrids=true,
  ymajorgrids=true,
  xlabel={Offset from the contact (deg)},
]

  % ---- Panel (a): Parallel vertex tangency ----
  \nextgroupplot[
    title={(a) A parallel at a vertex, $55^\circ\mathrm{N}$},
    ylabel={Gap or error (m)},
    legend to name=fig2legend,
    legend columns=2,
    legend style={
      font=\scriptsize,
      draw=black!35,
      fill=white,
      line width=0.4pt,
      inner xsep=6pt,
      inner ysep=2.5pt,
      column sep=12pt,
      row sep=1.2pt,
    },
  ]
    % 20-nanometer backward-error snap tolerance (2e-8 m)
    \addplot[black!55, densely dashed, line width=0.6pt, forget plot]
      coordinates {(3e-13,2e-8) (3.2,2e-8)};

    % Conditioning slope guide
    \addplot[colSlate, densely dotted, line width=0.75pt, forget plot]
      coordinates {"""
        + _pgf_coords(ref_par, ".1e", ".4e")
        + r"""};

    \addplot[colTeal, solid, line width=1.0pt, mark=square*, mark size=1.45pt,
             mark options={fill=colTeal, draw=white, line width=0.3pt}]
      coordinates {"""
        + _pgf_coords(par["rs_gap"], ".1e", ".4e")
        + r"""};
    \addlegendentry{Our solver, gap to the curves}

    \addplot[colNavy, solid, line width=1.0pt, mark=*, mark size=1.55pt,
             mark options={fill=colNavy, draw=white, line width=0.3pt}]
      coordinates {"""
        + _pgf_coords(par["rs_pos"], ".1e", ".4e")
        + r"""};
    \addlegendentry{Our solver, position error}

    \addplot[colVermilion, dashed, line width=0.9pt, mark=x, mark size=2.1pt,
             mark options={solid, line width=0.75pt}]
      coordinates {"""
        + _pgf_coords(par["fn_pos"], ".1e", ".4e")
        + r"""};
    \addlegendentry{Newton, error (number of points if not $2$)}

    \addplot[colAmber, densely dotted, line width=0.95pt, mark=triangle*, mark size=1.8pt,
             mark options={solid, fill=colAmber}]
      coordinates {"""
        + _pgf_coords(par["gb_pos"], ".1e", ".4e")
        + r"""};
    \addlegendentry{Scan, error}

"""
        + par_stall_tex
        + r"""
    \node[anchor=south west, font=\scriptsize, text=black!72] at (axis cs:6e-13, 2.5e-8)
      {tolerance for contacts};
    \node[anchor=south west, font=\scriptsize, text=colSlate] at (axis cs:2e-5, 1.8e-6)
      {$\propto \mathrm{offset}^{-1/2}$};

  % ---- Panel (b): Oblique Clairaut tangency ----
  \nextgroupplot[
    title={(b) An oblique loxodrome, bearing $45^\circ$},
  ]
    \addplot[black!55, densely dashed, line width=0.6pt, forget plot]
      coordinates {(3e-13,2e-8) (3.2,2e-8)};

    \addplot[colSlate, densely dotted, line width=0.75pt, forget plot]
      coordinates {"""
        + _pgf_coords(ref_obl, ".1e", ".4e")
        + r"""};

    \addplot[colTeal, solid, line width=1.0pt, mark=square*, mark size=1.45pt,
             mark options={fill=colTeal, draw=white, line width=0.3pt}]
      coordinates {"""
        + _pgf_coords(obl["rs_gap"], ".1e", ".4e")
        + r"""};

    \addplot[colNavy, solid, line width=1.0pt, mark=*, mark size=1.55pt,
             mark options={fill=colNavy, draw=white, line width=0.3pt}]
      coordinates {"""
        + _pgf_coords(obl["rs_pos"], ".1e", ".4e")
        + r"""};

    \addplot[colVermilion, dashed, line width=0.9pt, mark=x, mark size=2.1pt,
             mark options={solid, line width=0.75pt}]
      coordinates {"""
        + _pgf_coords(obl["fn_pos"], ".1e", ".4e")
        + r"""};

    \addplot[colAmber, densely dotted, line width=0.95pt, mark=triangle*, mark size=1.8pt,
             mark options={solid, fill=colAmber}]
      coordinates {"""
        + _pgf_coords(obl["gb_pos"], ".1e", ".4e")
        + r"""};

"""
        + obl_stall_tex
        + r"""
    \node[anchor=south west, font=\scriptsize, text=black!72] at (axis cs:6e-13, 2.5e-8)
      {tolerance for contacts};
    \node[anchor=south west, font=\scriptsize, text=colSlate] at (axis cs:2e-5, 4.5e-6)
      {$\propto \mathrm{offset}^{-1/2}$};

\end{groupplot}

  % Centered unified legend below both panels
  \node[anchor=north] at ($(group c1r1.south west)!0.5!(group c2r1.south east) + (0, -0.95cm)$)
    {\pgfplotslegendfromname{fig2legend}};

\end{tikzpicture}
\end{document}
"""
    )


# =============================================================================
# Figure 3: Earth-Scale Near-Polar Conditioning
# =============================================================================
def _linear_axis(largest: float, headroom: float) -> tuple[str, str]:
    """End and ticks of a linear axis that starts at zero and leaves room beyond the data."""
    end = headroom * largest
    step = next(s for s in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0) if end / s <= 8.0)
    return f"{end:.3f}", ",".join(f"{i * step:g}" for i in range(int(end / step) + 1))


def build_fig3_tex(data: dict[str, Any]) -> str:
    """Fig 3: Near-polar position error sweep + worst-case regime summary."""
    recs = data["exp3_near_polar"]["records"]
    ep_recs = [r for r in recs if r["kind"] == "near_polar_earth_scale"]

    deltas = [10.0 ** (-k) for k in range(10)]
    series: dict[str, list[tuple[float, float]]] = {}
    for key, ell, be in [
        ("wgs84", "WGS84", "rust"),
        ("oblate", "Oblate+0.01", "numpy"),
        ("prolate", "Prolate-0.01", "numpy"),
    ]:
        pts: list[tuple[float, float]] = []
        for dv in deltas:
            matches = [
                float(r["pos_err_nanometers"])
                for r in ep_recs
                if r["ellipsoid"] == ell
                and r["backend"] == be
                and abs(float(r["delta_deg"]) - dv) < dv * 1e-6
            ]
            if matches:
                pts.append((dv, max(matches)))
        series[key] = pts

    y_end, y_ticks = _linear_axis(max(y for pts in series.values() for _, y in pts), 1.75)

    # Right panel bars: top 4 = near-polar orthogonal curve gap;
    # bottom 3 = exact-meridian position error (gap between rows 4 and 3)
    def _max_gap(case: str) -> float:
        return max(
            float(r["curve_cross_gap_nanometers"]) for r in ep_recs if r.get("rhumb_case") == case
        )

    def _max_merid_pos(ell: str) -> float:
        return max(
            float(r["pos_err_nanometers"])
            for r in recs
            if r["kind"] == "exact_meridian_segment" and r["ellipsoid"] == ell
        )

    bar_spec: list[tuple[float, str, float, str]] = [
        (
            7.2,
            r"Bearing $35^\circ$",
            _max_gap("oblique_35_from_45N"),
            "colNavy",
        ),
        (
            6.2,
            r"Bearing $70^\circ$",
            _max_gap("oblique_70_from_45N"),
            "colSky",
        ),
        (
            5.2,
            r"Parallel",
            _max_gap("parallel_at_cap_90E_away"),
            "colTeal",
        ),
        (4.2, r"Meridian", _max_gap("meridian_from_45N"), "colAmber"),
        (2.8, r"WGS84", _max_merid_pos("WGS84"), "colNavy!70"),
        (1.8, r"$f = +0.01$", _max_merid_pos("Oblate+0.01"), "colTeal!75"),
        (0.8, r"$f = -0.01$", _max_merid_pos("Prolate-0.01"), "colPurple!80"),
    ]

    bar_draws: list[str] = []
    for y_pos, _lbl, val, col in bar_spec:
        bar_draws.append(
            f"    \\draw[fill={col}, draw=black!50, line width=0.35pt] "
            f"(axis cs:0, {y_pos - 0.30:.2f}) rectangle (axis cs:{val:.4f}, {y_pos + 0.30:.2f});"
        )
        bar_draws.append(
            f"    \\node[anchor=west, font=\\scriptsize, black, inner sep=2.5pt] "
            f"at (axis cs:{val:.4f}, {y_pos:.2f}) {{{val:.2f}}};"
        )

    x_end, x_ticks = _linear_axis(max(val for _, _, val, _ in bar_spec), 1.25)
    yticks_str = ",".join(f"{y:.2f}" for y, _, _, _ in bar_spec)
    yticklabels_str = ",".join("{" + lbl + "}" for _, lbl, _, _ in bar_spec)

    return (
        _COMMON_PREAMBLE
        + r"""\begin{document}
\begin{tikzpicture}

  % ---- Panel (a): Position error vs polar clearance ----
  \begin{axis}[
    name=polar_left,
    journal axis,
    width=6.20cm,
    height=5.00cm,
    scale only axis,
    xmode=log,
    x dir=reverse,
    xmin=4e-10, xmax=2.5,
    ymin=0, ymax="""
        + y_end
        + r""",
    xtick={1e0,1e-3,1e-6,1e-9},
    minor xtick={1e-1,1e-2,1e-4,1e-5,1e-7,1e-8},
    ytick={"""
        + y_ticks
        + r"""},
    xmajorgrids=true,
    ymajorgrids=true,
    axis x line*=bottom,
    xlabel={Distance of the geodesic from the pole (deg)},
    ylabel={Maximum position error (nanometers)},
    legend style={
      at={(0.97,0.96)},
      anchor=north east,
      inner sep=2pt,
      /pgfplots/legend image code/.code={%
        \draw[mark repeat=2, mark phase=2, #1]
          plot coordinates {(0cm,0cm) (0.22cm,0cm) (0.44cm,0cm)};
      },
    },
  ]
    \addplot[colNavy, solid, line width=1.05pt, mark=*, mark size=1.55pt,
             mark options={fill=colNavy, draw=white, line width=0.3pt}]
      coordinates {"""
        + _pgf_coords(series["wgs84"], ".1e", ".4f")
        + r"""};
    \addlegendentry{WGS84}

    \addplot[colTeal, dashed, line width=0.95pt, mark=square*, mark size=1.45pt,
             mark options={solid, fill=colTeal, draw=white, line width=0.3pt}]
      coordinates {"""
        + _pgf_coords(series["oblate"], ".1e", ".4f")
        + r"""};
    \addlegendentry{$f = +0.01$}

    \addplot[colPurple, densely dotted, line width=1.0pt, mark=triangle*, mark size=1.8pt,
             mark options={solid, fill=colPurple}]
      coordinates {"""
        + _pgf_coords(series["prolate"], ".1e", ".4f")
        + r"""};
    \addlegendentry{$f = -0.01$}
  \end{axis}

  % Top physical pole-distance scale for Panel (a) (transparent overlay!)
  \begin{axis}[
    journal axis,
    axis background/.style={fill=none},
    at={(polar_left.south west)},
    anchor=south west,
    width=6.20cm,
    height=5.00cm,
    scale only axis,
    xmode=log,
    x dir=reverse,
    xmin=4e-10, xmax=2.5,
    ymin=0, ymax=1,
    axis x line*=top,
    axis y line=none,
    xtick={1e0,1e-3,1e-6,1e-9},
    xticklabels={$111\,\mathrm{km}$,$111\,\mathrm{m}$,$111\,\mathrm{mm}$,$111\,\mu\mathrm{m}$},
    xticklabel style={font=\scriptsize, yshift=1pt},
    xlabel={Physical distance from pole},
    xlabel style={font=\scriptsize, yshift=-2pt},
  ]
  \end{axis}

  % ---- Panel (b): Worst-case error by polar regime ----
  \begin{axis}[
    name=polar_right,
    journal axis,
    at={(polar_left.south east)},
    anchor=south west,
    xshift=3.55cm,
    width=4.35cm,
    height=5.00cm,
    scale only axis,
    xmin=0, xmax="""
        + x_end
        + r""",
    ymin=0.1, ymax=8.1,
    xtick={"""
        + x_ticks
        + r"""},
    ytick={"""
        + yticks_str
        + r"""},
    yticklabels={"""
        + yticklabels_str
        + r"""},
    ytick style={draw=none},
    yticklabel style={font=\scriptsize, xshift=-2pt},
    xmajorgrids=true,
    xlabel={Largest value (nanometers)},
  ]
"""
        + "\n".join(bar_draws)
        + r"""
    % Honest metric divider: near-polar orthogonal curve gap vs exact-meridian position error
    \draw[black!45, densely dashed, line width=0.5pt]
      ({rel axis cs:0,0}|-{axis cs:0,3.50}) -- ({rel axis cs:1,0}|-{axis cs:0,3.50});
    \node[anchor=south east, align=right, font=\scriptsize\itshape, text=black!65, inner sep=2pt]
      at ({rel axis cs:0.99,0}|-{axis cs:0,3.56}) {gap, near\\the pole};
    \node[anchor=north east, align=right, font=\scriptsize\itshape, text=black!65, inner sep=2pt]
      at ({rel axis cs:0.99,0}|-{axis cs:0,3.44}) {error, exact\\meridians};
  \end{axis}

  % Mathematically baseline-aligned panel titles
  \node[font=\small, black, anchor=base] at ($(polar_left.north) + (0, 1.08cm)$)
    {(a) Error near the pole};
  \node[font=\small, black, anchor=base] at ($(polar_right.north) + (0, 1.08cm)$)
    {(b) Largest gap and error};

\end{tikzpicture}
\end{document}
"""
    )


# =============================================================================
# Figure 4: Directly Timed O(1) Spiral Latency & Verified Batch Throughput
# =============================================================================
def build_fig4_tex(data: dict[str, Any]) -> str:
    """Fig 4: Left = time per pair on tightly wound spirals; Right = batch throughput."""
    records = data["exp4_spirals"]["records"]
    sp_rows = [r for r in records if r["regime"] == "out_of_band_wgs84"]
    sp_rows.sort(key=lambda r: float(r["eps_deg"]), reverse=True)
    tight_rows = [r for r in records if r["regime"] == "ultra_tight_106bit_check"]
    tight_rows.sort(key=lambda r: float(r["eps_deg"]), reverse=True)

    enum_pts = [(float(r["eps_deg"]), float(r["enumeration_us"])) for r in sp_rows]
    np_pts = [(float(r["eps_deg"]), float(r["numpy"]["us_per_pair"])) for r in sp_rows]
    rs_pts = [(float(r["eps_deg"]), float(r["rust"]["us_per_pair"])) for r in sp_rows]
    rs_pts += [(float(r["eps_deg"]), float(r["rust_us_per_pair"])) for r in tight_rows]
    n_enum = int(sp_rows[-1]["n_crossings_window"])

    def _fmt_k(k_val: int) -> str:
        ak = abs(k_val)
        if ak >= 1_000_000:
            return f"${ak / 1e6:.1f}\\mathrm{{M}}$"
        if ak >= 100_000:
            return f"${ak / 1e3:.0f}\\mathrm{{k}}$"
        if ak >= 1000:
            return f"${ak / 1e3:.1f}\\mathrm{{k}}$"
        return f"${ak}$"

    k_ticks = ",".join(f"{float(r['eps_deg']):.1e}" for r in sp_rows + tight_rows)
    k_labels = ",".join(_fmt_k(int(r["oracle_sheet_k"])) for r in sp_rows + tight_rows)

    th_unb = data["exp5_throughput"]["unbounded"]
    th_seg_g = data["exp5_throughput"]["segment_global_random"]
    th_seg_h = data["exp5_throughput"]["segment_high_hit_50pct"]
    pyproj_pps = 1e6 / float(data["exp5_throughput"]["pyproj_brent64_us_per_pair"])

    def _th_pts(rows: list[dict[str, Any]], key: str) -> list[tuple[float, float]]:
        return [(float(r["n"]), float(r["n"]) / (float(r[key]) * 1e-3)) for r in rows]

    # The limits of the axes leave room for faster computers
    shortest = min(0.1, 0.7 * min(t for _, t in rs_pts))
    fastest = max(4.5e7, 1.3 * max(rate for _, rate in _th_pts(th_seg_g, "rust_mt_ms")))
    rate_ticks = ",".join(f"1e{k}" for k in range(3, math.floor(math.log10(fastest)) + 1))
    meta = data["metadata"]
    cores = threads(int(meta["cpu_count"]), meta["physical_cores"])
    cores = re.sub(r"^2 ", "two ", re.sub(r"^4 ", "four ", re.sub(r"^8 ", "eight ", cores)))

    return (
        _COMMON_PREAMBLE
        + r"""\begin{document}
\begin{tikzpicture}

  % ---- Panel (a): Time per pair on tightly wound spirals ----
  \begin{axis}[
    name=spiral_left,
    journal axis,
    width=6.05cm,
    height=4.90cm,
    scale only axis,
    xmode=log,
    ymode=log,
    x dir=reverse,
    xmin=4e-8, xmax=2.5,
    ymin="""
        + f"{shortest:.3g}"
        + r""", ymax=3e6,
    xtick={1e0,1e-1,1e-2,1e-3,1e-4,1e-5,1e-6,1e-7},
    ytick={1e-1,1e0,1e1,1e2,1e3,1e4,1e5,1e6},
    yticklabels={$0.1\,\mu\mathrm{s}$,$1\,\mu\mathrm{s}$,$10\,\mu\mathrm{s}$,$100\,\mu\mathrm{s}$,$1\,\mathrm{ms}$,$10\,\mathrm{ms}$,$100\,\mathrm{ms}$,$1\,\mathrm{s}$},
    minor y tick num=1,
    xmajorgrids=true,
    ymajorgrids=true,
    axis x line*=bottom,
    xlabel={Deviation $\epsilon$ from a parallel (deg)},
    ylabel={Time per pair},
    legend to name=fig4legendA,
    legend columns=1,
    legend style={
      font=\scriptsize,
      draw=black!35,
      fill=white,
      line width=0.4pt,
      inner xsep=4pt,
      inner ysep=2pt,
      row sep=1pt,
    },
  ]
    \addplot[colVermilion, dashed, line width=0.95pt, mark=x, mark size=2.1pt,
             mark options={solid, line width=0.75pt}]
      coordinates {"""
        + _pgf_coords(enum_pts, ".1e", ".3f")
        + r"""};
    \addlegendentry{All crossings (compiled)}

    \addplot[colTeal, densely dotted, line width=0.95pt, mark=square*, mark size=1.45pt,
             mark options={solid, fill=colTeal, draw=white, line width=0.3pt}]
      coordinates {"""
        + _pgf_coords(np_pts, ".1e", ".3f")
        + r"""};
    \addlegendentry{First integer (Python)}

    \addplot[colNavy, solid, line width=1.05pt, mark=*, mark size=1.55pt,
             mark options={fill=colNavy, draw=white, line width=0.3pt}]
      coordinates {"""
        + _pgf_coords(rs_pts, ".1e", ".3f")
        + r"""};
    \addlegendentry{First integer (compiled)}

    % Number of crossings in the search range at the last enumerated bearing
    \node[anchor=north west, font=\scriptsize, text=colVermilion, inner sep=2pt, align=left]
      at (axis cs:6.5e-6, 1.6e6) {$"""
        + f"{n_enum:,}".replace(",", "{,}")
        + r"""$\\crossings};
  \end{axis}

  % Top wrap-count axis for Panel (a) (transparent overlay!)
  \begin{axis}[
    journal axis,
    axis background/.style={fill=none},
    at={(spiral_left.south west)},
    anchor=south west,
    width=6.05cm,
    height=4.90cm,
    scale only axis,
    xmode=log,
    x dir=reverse,
    xmin=4e-8, xmax=2.5,
    ymin=0, ymax=1,
    axis x line*=top,
    axis y line=none,
    xtick={"""
        + k_ticks
        + r"""},
    xticklabels={"""
        + k_labels
        + r"""},
    xticklabel style={font=\scriptsize, yshift=1pt},
    xlabel={Turns of the loxodrome before the closest crossing},
    xlabel style={font=\scriptsize, yshift=-2pt},
  ]
  \end{axis}

  % ---- Panel (b): Verified batch throughput scaling ----
  \begin{axis}[
    name=spiral_right,
    journal axis,
    at={(spiral_left.south east)},
    anchor=south west,
    xshift=1.65cm,
    width=6.05cm,
    height=4.90cm,
    scale only axis,
    xmode=log,
    ymode=log,
    xmin=0.55, xmax=2.0e5,
    ymin=1.0e3, ymax="""
        + f"{fastest:.2e}"
        + r""",
    xtick={1e0,1e1,1e2,1e3,1e4,1e5},
    ytick={"""
        + rate_ticks
        + r"""},
    minor y tick num=1,
    xmajorgrids=true,
    ymajorgrids=true,
    xlabel={Batch size $N$},
    ylabel={Pairs per second},
    legend to name=fig4legendB,
    legend columns=2,
    legend style={
      font=\scriptsize,
      draw=black!35,
      fill=white,
      line width=0.4pt,
      inner xsep=3.5pt,
      inner ysep=2pt,
      column sep=5pt,
      row sep=1pt,
    },
  ]
    \addplot[colTeal, solid, line width=1.0pt, mark=*, mark size=1.5pt,
             mark options={fill=colTeal, draw=white, line width=0.3pt}]
      coordinates {"""
        + _pgf_coords(_th_pts(th_seg_g, "rust_mt_ms"), ".1e", ".4e")
        + r"""};
    \addlegendentry{Anywhere, """
        + cores
        + r"""}

    \addplot[colSky, dashed, line width=0.85pt, mark=triangle, mark size=1.7pt,
             mark options={solid}]
      coordinates {"""
        + _pgf_coords(_th_pts(th_seg_h, "rust_1t_ms"), ".1e", ".4e")
        + r"""};
    \addlegendentry{Overlapping, one core}

    \addplot[colPurple, solid, line width=1.0pt, mark=triangle*, mark size=1.7pt,
             mark options={fill=colPurple}]
      coordinates {"""
        + _pgf_coords(_th_pts(th_seg_h, "rust_mt_ms"), ".1e", ".4e")
        + r"""};
    \addlegendentry{Overlapping, """
        + cores
        + r"""}

    \addplot[colSlate, dashed, line width=0.85pt, mark=square, mark size=1.4pt,
             mark options={solid}]
      coordinates {"""
        + _pgf_coords(_th_pts(th_unb, "rust_1t_ms"), ".1e", ".4e")
        + r"""};
    \addlegendentry{Lines, one core}

    \addplot[colNavy, solid, line width=1.0pt, mark=square*, mark size=1.45pt,
             mark options={fill=colNavy, draw=white, line width=0.3pt}]
      coordinates {"""
        + _pgf_coords(_th_pts(th_unb, "rust_mt_ms"), ".1e", ".4e")
        + r"""};
    \addlegendentry{Lines, """
        + cores
        + r"""}

    \addplot[colAmber, densely dotted, line width=0.95pt, mark=o, mark size=1.5pt,
             mark options={solid}]
      coordinates {"""
        + _pgf_coords(_th_pts(th_seg_h, "python_scalar_1t_ms"), ".1e", ".4e")
        + r"""};
    \addlegendentry{Overlapping, Python}

    \addplot[colVermilion, densely dashed, line width=0.8pt]
      coordinates {(0.55,"""
        + f"{pyproj_pps:.2f}"
        + r""") (2.0e5,"""
        + f"{pyproj_pps:.2f}"
        + r""")};
    \addlegendentry{Overlapping, scan}
  \end{axis}

  % Mathematically baseline-aligned panel titles
  \node[font=\small, black, anchor=base] at ($(spiral_left.north) + (0, 1.12cm)$)
    {(a) Closest crossing on tightly wound spirals};
  \node[font=\small, black, anchor=base] at ($(spiral_right.north) + (0, 1.12cm)$)
    {(b) Batch throughput scaling};

  % Independent, height-matched (4-row) per-panel legends with zero overlap
  \node[anchor=north west] at ($(spiral_left.south west) + (-0.98cm, -0.95cm)$)
    {\pgfplotslegendfromname{fig4legendA}};
  \node[anchor=north east] at ($(spiral_right.south east) + (0.00cm, -0.95cm)$)
    {\pgfplotslegendfromname{fig4legendB}};

\end{tikzpicture}
\end{document}
"""
    )


# =============================================================================
# Figure 5: The First-Integer Rule
# =============================================================================
RULE_LINES = {"alpha_0": 40.0, "lat_g": 15.0, "lat_r": 5.0, "lon_r": 60.0, "alpha_r": 86.0}
"""Geodesic and loxodrome of the figure in degrees. The geodesic starts at the longitude 0."""
RULE_COUNTS = (14, 5)
"""Crossings and candidates in the figure, as its caption states them."""


def _first_integer_example(reach: float) -> dict[str, Any]:
    """Sheet coordinate, cost, and crossings on all whole pieces within ``reach`` meters."""
    line = RULE_LINES
    beta = math.atan((1.0 - _WGS84_F) * math.tan(math.radians(line["lat_g"])))
    azi = math.degrees(math.asin(math.sin(math.radians(line["alpha_0"])) / math.cos(beta)))
    slope = math.tan(math.radians(line["alpha_r"]))
    n = 8000
    rows: list[tuple[float, float, float, float, float]] = []
    for sign in (-1, 1):
        previous = 0.0
        half = []
        for i in range(n + 1):
            s = sign * reach * i / n
            lat, lon, at = dromic.geodesic_direct_scalar(line["lat_g"], 0.0, azi, s)
            previous += math.remainder(lon - previous, 360.0)
            psi = _psi_wgs84(lat) - _psi_wgs84(line["lat_r"])
            sheet = (previous - line["lon_r"] - slope * math.degrees(psi)) / 360.0
            way = dromic.rhumb_distance_scalar(line["lat_r"], 0.0, lat, 0.0)
            cost = abs(s) + way / abs(math.cos(math.radians(line["alpha_r"])))
            excess = abs(1.0 / math.tan(math.radians(at))) - abs(1.0 / slope)
            half.append((s, sheet, cost, lat - line["lat_r"], excess))
        rows = half[:0:-1] if sign < 0 else rows + half
    ends = []  # indices of the samples next to the division points
    for i, (a, b) in enumerate(itertools.pairwise(rows)):
        ends += [i] if a[3] * b[3] < 0 or a[4] * b[4] < 0 else []
        ends += [i + 1] if b[0] == 0.0 else []
    ends = sorted(set(ends))
    crossings, candidates = [], []
    for first, last in itertools.pairwise(ends):
        found = []
        for a, b in zip(rows[first:last], rows[first + 1 : last + 1], strict=True):
            for k in range(math.ceil(min(a[1], b[1])), math.floor(max(a[1], b[1])) + 1):
                t = (k - a[1]) / (b[1] - a[1])
                found.append((a[0] + t * (b[0] - a[0]), float(k), a[2] + t * (b[2] - a[2])))
        crossings += found
        if found:
            candidates.append(min(found, key=lambda hit: hit[2]))
    best = min(candidates, key=lambda hit: hit[2])
    exact = dromic.geodesic_rhumb_intersect(
        line["lat_g"], 0.0, azi, line["lat_r"], line["lon_r"], line["alpha_r"]
    )
    if abs(exact[2] - best[0]) > 1e3 or (len(crossings), len(candidates)) != RULE_COUNTS:
        raise AssertionError(f"figure 5: {exact}, {best}, {len(crossings)}, {len(candidates)}")
    return {
        "rows": [*rows[ends[0] : ends[-1] : 20], rows[ends[-1]]],
        "ends": [rows[i][0] for i in ends],
        "crossings": [hit for hit in crossings if hit not in candidates],
        "candidates": [hit for hit in candidates if hit != best],
        "best": best,
    }


def build_fig5_tex() -> str:
    """Fig 5: Top = sheet coordinate and crossings; bottom = cost on the same pieces."""
    reach = 3.0e7
    data = _first_integer_example(reach)

    def points(hits: list[Any], column: int) -> str:
        scale = 1.0 if column == 1 else 1e-6
        return _pgf_coords([(hit[0] * 1e-6, hit[column] * scale) for hit in hits], ".3f", ".4f")

    line = r"\draw[densely dashed, line width=0.45pt, black!55] (%.3f, %s) -- (%.3f, %s);"
    ends = [rf"\pgfkeysvalueof{{/pgfplots/{name}}}" for name in ("ymin", "ymax")]
    places = [s * 1e-6 for s in data["ends"]]
    dashes = "\n".join("    " + line % (x, ends[0], x, ends[1]) for x in places[1:-1])
    width = f"xmin={places[0]:.3f}, xmax={places[-1]:.3f},"
    low = min(row[1] for row in data["rows"])
    high = max(row[1] for row in data["rows"])
    top = max(row[2] for row in data["rows"]) * 1e-6
    ticks = ",".join(str(k) for k in range(math.ceil(low), math.floor(high) + 1))
    mark = "only marks, mark=*, mark size=%spt, mark options={fill=%s, draw=%s, line width=0.6pt}"
    marks = (
        mark % ("1.7", "white", "colNavy"),
        mark % ("1.9", "colNavy", "colNavy"),
        mark % ("3.1", "colVermilion", "black"),
    )

    def panel(column: int) -> str:
        curve = points(data["rows"], column)
        groups = (data["crossings"], data["candidates"], [data["best"]])
        plots = "\n".join(
            rf"    \addplot[{style}] coordinates {{{points(hits, column)}}};"
            for style, hits in zip(marks, groups, strict=True)
        )
        return (
            rf"    \addplot[no marks, line width=1.0pt, colSlate] coordinates {{{curve}}};"
            + "\n"
            + plots
        )

    return (
        _COMMON_PREAMBLE
        + r"""\begin{document}
\begin{tikzpicture}
  \begin{axis}[
    name=sheets,
    journal axis,
    width=14.2cm,
    height=4.7cm,
    scale only axis,
    """
        + width
        + "\n    ymin="
        + f"{low - 0.25:.3f}, ymax={high + 0.25:.3f},"
        + r"""
    xtick={-20,-10,...,20},
    xticklabels={},
    ytick={"""
        + ticks
        + r"""},
    ymajorgrids=true,
    ylabel={Sheet coordinate $K$},
    title={\textbf{(a)} The crossings are the points at which $K$ is an integer},
    title style={at={(0,1)}, anchor=south west, xshift=-2pt},
  ]
"""
        + dashes
        + "\n"
        + panel(1)
        + r"""
  \end{axis}
  \begin{axis}[
    at={(sheets.south west)},
    anchor=north west,
    yshift=-1.05cm,
    journal axis,
    width=14.2cm,
    height=3.5cm,
    scale only axis,
    """
        + width
        + r"""
    ymin=0, ymax="""
        + f"{1.08 * top:.1f},"
        + r"""
    xtick={-20,-10,...,20},
    ymajorgrids=true,
    xlabel={Length $s_g$ along the geodesic from the given point ($1{,}000$~km)},
    ylabel={Cost $J$ ($1{,}000$~km)},
    title={\textbf{(b)} The cost is monotone on the same pieces},
    title style={at={(0,1)}, anchor=south west, xshift=-2pt},
    legend columns=3,
    legend style={at={(0.5,-0.36)}, anchor=north, draw=none, column sep=6pt},
  ]
"""
        + dashes
        + "\n"
        + r"""    \addlegendimage{"""
        + marks[0]
        + r"""}\addlegendentry{other crossings}
    \addlegendimage{"""
        + marks[1]
        + r"""}\addlegendentry{candidate of a piece}
    \addlegendimage{"""
        + marks[2]
        + r"""}\addlegendentry{closest crossing}
"""
        + panel(2)
        + r"""
  \end{axis}
\end{tikzpicture}
\end{document}
"""
    )


# =============================================================================
# Figure 6: Proved Bound and Largest Errors of the Distance
# =============================================================================
def build_fig6_tex(data: dict[str, Any]) -> str:
    """Fig 6: The bound of the compiled distance, and the largest errors of both libraries."""
    rows = data["by_distance"]
    ours, theirs = (
        _pgf_coords([(r["distance"], r[name]) for r in rows], ".4g", ".3g")
        for name in ("dromic", "geographiclib")
    )
    least, most, half = 5e-4, 4e7, 20_003_931.458625447
    longest, share = 8.5, 2.5e-6  # nanometers, and nanometers per meter
    corner = longest / share
    if any(r["dromic"] >= min(longest, share * r["distance"]) for r in rows):
        raise AssertionError("an error exceeds the proved bound")
    bound = _pgf_coords([(least, share * least), (corner, longest), (half, longest)], ".6g", ".4g")
    return (
        _COMMON_PREAMBLE
        + r"""\begin{document}
\begin{tikzpicture}
  \begin{axis}[
    journal axis,
    width=13.6cm,
    height=5.4cm,
    scale only axis,
    xmode=log,
    ymode=log,
    xmin="""
        + f"{least:g}, xmax={most:g},"
        + r"""
    ymin=1e-10, ymax=1e3,
    xtick={1e-3,1e-2,1e-1,1e0,1e1,1e2,1e3,1e4,1e5,1e6,1e7},
    xticklabels={1 mm,,,1 m,,,1 km,,,$1{,}000$ km,},
    ytick={1e-10,1e-8,1e-6,1e-4,1e-2,1e0,1e2},
    minor tick style={draw=none},
    xmajorgrids=true,
    ymajorgrids=true,
    xlabel={Separation distance},
    ylabel={Distance error (nanometers)},
  ]
    \addplot[no marks, line width=1.1pt, colNavy] coordinates {"""
        + bound
        + r"""};
    \addplot[only marks, mark=*, mark size=1.7pt, mark options={fill=colNavy, draw=colNavy}]
      coordinates {"""
        + ours
        + r"""};
    \addplot[only marks, mark=square*, mark size=1.6pt,
             mark options={fill=white, draw=colVermilion, line width=0.7pt}]
      coordinates {"""
        + theirs
        + r"""};
    \node[anchor=south east, font=\scriptsize, text=colVermilion, inner sep=5pt]
      at (axis cs:1e2, 2e0) {GeographicLib, largest errors};
    \node[anchor=south, font=\scriptsize, text=colNavy, rotate=18.4, inner sep=3pt]
      at (axis cs:3e1, 7.5e-5) {our solver, proved bound for all pairs of points};
    \node[anchor=north west, font=\scriptsize, text=colNavy, inner sep=6pt]
      at (axis cs:1e2, 4e-5) {our solver, largest errors};
  \end{axis}
\end{tikzpicture}
\end{document}
"""
    )


def postprocess_svg(svg_path: Path, aria_label: str) -> None:
    """Insert a clean white background rect (for dark-mode safety) and validate SVG XML."""
    raw = svg_path.read_text(encoding="utf-8")
    if re.search(r"\bnm\b", raw):
        raise AssertionError(f"{svg_path.name}: forbidden bare 'nm' token found in SVG")
    if "C++ GeographicLib" in raw:
        raise AssertionError(f"{svg_path.name}: forbidden 'C++ GeographicLib' found in SVG")

    # Parse and verify valid XML
    ET.fromstring(raw)

    # Extract viewBox or width/height for background rect
    vb_match = re.search(r'viewBox="([^"]+)"', raw)
    if vb_match:
        vx, vy, vw, vh = vb_match.group(1).split()
    else:
        w_m = re.search(r'width="([0-9.]+)', raw)
        h_m = re.search(r'height="([0-9.]+)', raw)
        vx, vy = "0", "0"
        vw = w_m.group(1) if w_m else "100%"
        vh = h_m.group(1) if h_m else "100%"

    # Add role="img" and aria-label to <svg ...> if not already present
    if "aria-label=" not in raw:
        safe_aria = aria_label.replace('"', "&quot;")
        raw = re.sub(
            r"<svg\b",
            f'<svg role="img" aria-label="{safe_aria}"',
            raw,
            count=1,
        )

    # Insert pure white background rect right after <svg ...> opening tag (idempotent)
    bg_tag = f'<rect id="fig-bg" x="{vx}" y="{vy}" width="{vw}" height="{vh}" fill="#ffffff"/>'
    if 'id="fig-bg"' not in raw:
        raw = re.sub(r"(<svg\b[^>]*>)", rf"\1\n{bg_tag}", raw, count=1)

    ET.fromstring(raw)
    svg_path.write_text(raw, encoding="utf-8", newline="\n")


def compile_figure(stem: str) -> None:
    """Compile paper/figures/<stem>.tex -> PDF and export docs/assets/<stem>.svg."""
    tex_path = FIGURES_DIR / f"{stem}.tex"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    svg_path = ASSETS_DIR / f"{stem}.svg"

    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        raise RuntimeError("pdflatex not found on PATH; run with --tex-only or install TeX.")

    # Run two pdflatex passes when external named legends are present
    passes = 2 if "legend to name=" in tex_path.read_text(encoding="utf-8") else 1
    for _ in range(passes):
        proc = subprocess.run(
            [
                pdflatex,
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={FIGURES_DIR}",
                str(tex_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdflatex failed for {stem}:\n{proc.stdout[-2000:]}\n{proc.stderr}")

    # Clean transient auxiliary files
    for ext in (".aux", ".log"):
        aux = FIGURES_DIR / f"{stem}{ext}"
        if aux.exists():
            aux.unlink()

    pdftocairo = shutil.which("pdftocairo")
    if pdftocairo is None:
        raise RuntimeError("pdftocairo not found on PATH for vector SVG export.")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    proc_svg = subprocess.run(
        [pdftocairo, "-svg", str(pdf_path), str(svg_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_svg.returncode != 0:
        raise RuntimeError(f"pdftocairo -svg failed for {stem}:\n{proc_svg.stderr}")

    postprocess_svg(svg_path, FIGURE_ARIA_LABELS[stem])
    pdf_sz = pdf_path.stat().st_size
    svg_sz = svg_path.stat().st_size
    print(f"Compiled {pdf_path.name} ({pdf_sz} B) -> {svg_path.name} ({svg_sz} B)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tex-only",
        action="store_true",
        help="Emit standalone PGFPlots .tex sources under paper/figures/ without running pdflatex.",
    )
    parser.add_argument(
        "--postprocess-svg",
        action="store_true",
        help="Post-process existing docs/assets/paper_fig*.svg (add white backdrop & verify XML).",
    )
    args = parser.parse_args()

    if args.postprocess_svg:
        for stem, aria in FIGURE_ARIA_LABELS.items():
            svg_path = ASSETS_DIR / f"{stem}.svg"
            postprocess_svg(svg_path, aria)
            print(f"Post-processed and verified {svg_path} ({svg_path.stat().st_size} bytes)")
        return

    data: dict[str, Any] = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    comparison: dict[str, Any] = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    sources = [
        ("paper_fig1_multi_root_geometry", build_fig1_tex()),
        ("paper_fig2_tangency_bifurcation", build_fig2_tex(data)),
        ("paper_fig3_near_polar_accuracy", build_fig3_tex(data)),
        ("paper_fig4_spiral_and_throughput", build_fig4_tex(data)),
        ("paper_fig5_first_integer_rule", build_fig5_tex()),
        ("paper_fig6_distance_error", build_fig6_tex(comparison)),
    ]

    for stem, tex in sources:
        _assert_tex_invariants(tex, stem)
        tex_path = FIGURES_DIR / f"{stem}.tex"
        tex_path.write_text(tex, encoding="utf-8", newline="\n")
        print(f"Wrote {tex_path} ({len(tex)} bytes)")

    if not args.tex_only:
        for stem, _ in sources:
            compile_figure(stem)


if __name__ == "__main__":
    main()
