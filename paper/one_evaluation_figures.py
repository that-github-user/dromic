"""Numbers and figures of the paper on crossings from one evaluation.

``main`` reads ``paper/one_evaluation.json`` (``paper/one_evaluation.py``) and
``paper/margin_bound.json`` (``paper/margin_bound.py``) and writes

- the numbers and tables of the paper into ``paper/generated/one_evaluation*.tex``,
- the figures ``paper/figures/one_evaluation_*``, in the style of ``paper/generate_figures.py``.

Run it with ``python paper/one_evaluation.py --figures``.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
import wgs84_accuracy as reference
from generate_figures import _COMMON_PREAMBLE, _pgf_coords, _psi_wgs84

import dromic

PAPER = Path(__file__).resolve().parent
GENERATED = PAPER / "generated"
FIGURES = PAPER / "figures"
RADIUS = 6378137.0

START = r"""\begin{document}
\begin{tikzpicture}
"""
END = r"""\end{tikzpicture}
\end{document}
"""


# ---------------------------------------------------------------------------
# Figure 1: only two crossings can be the closest
# ---------------------------------------------------------------------------

GEODESIC = (20.0, -100.0, 35.0)
LOXODROME = (12.0, -20.0, 84.0)


def candidates() -> str:
    """The crossings within half a revolution on the Mercator map, and their total lengths."""
    lat_g, lon_g, azi_g = GEODESIC
    lat_r, lon_r, azi_r = LOXODROME
    half = 20.0e6
    lat, _, s_g, s_r = dromic.geodesic_rhumb_intersections_within(
        *GEODESIC, *LOXODROME, half, s_geod_min=-half
    )
    order = np.argsort(s_r)
    lat, s_g, s_r = lat[order], s_g[order], s_r[order]

    # The geodesic with its longitude unwrapped
    s = np.linspace(-half, half, 401)
    line_lat, line_lon, _ = dromic.geodesic_direct(lat_g, lon_g, azi_g, s)
    line_lon = np.degrees(np.unwrap(np.radians(line_lon)))
    line_lon += lon_g - np.interp(0.0, s, line_lon)
    left = 5.0 * math.floor(line_lon.min() / 5.0)
    right = left + 360.0
    track = [(float(x), _psi_wgs84(float(y))) for x, y in zip(line_lon, line_lat, strict=True)]

    def on_track(length: float) -> float:
        return float(np.interp(length, s, line_lon))

    # The loxodrome leaves the map on one side and comes back on the other one
    slope = math.radians(1.0) / math.tan(math.radians(azi_r))
    psi_r = _psi_wgs84(lat_r)
    turns = []
    for k in range(-3, 4):
        ends = [(x, psi_r + slope * (x + 360.0 * k - lon_r)) for x in (left, right)]
        if ends[1][1] > -1.45 and ends[0][1] < 1.45:
            turns.append(
                "    \\addplot[colAmber, densely dashed, line width=0.9pt, forget plot] "
                f"coordinates {{{_pgf_coords(ends, '.2f', '.4f')}}};"
            )
    south = int(np.sum(s_r < 0.0))
    names = [i - south if i < south else i - south + 1 for i in range(len(s_r))]
    first = [i for i, name in enumerate(names) if abs(name) == 1]
    total = (np.abs(s_g) + np.abs(s_r)) / 1e6
    closest = int(np.argmin(total))

    def marks(which: list[int], style: str, panel: str) -> str:
        if panel == "map":
            points = [(on_track(s_g[i]), _psi_wgs84(float(lat[i]))) for i in which]
        else:
            points = [(float(s_r[i]) / 1e6, float(total[i])) for i in which]
        return (
            f"    \\addplot[only marks, {style}, forget plot] "
            f"coordinates {{{_pgf_coords(points, '.3f', '.4f')}}};"
        )

    others = [i for i in range(len(names)) if i not in first]
    open_mark = "mark=o, mark size=1.9pt, mark options={colNavy, line width=0.7pt, fill=white}"
    full_mark = "mark=*, mark size=2.2pt, mark options={fill=colNavy, draw=colNavy}"
    best_mark = "mark=o, mark size=4.2pt, mark options={colVermilion, line width=1.0pt}"

    def labels(panel: str) -> str:
        rows = []
        for i, name in enumerate(names):
            if panel == "map":
                x, y = on_track(s_g[i]), _psi_wgs84(float(lat[i]))
                ahead = float(np.interp(s_g[i] + 1e4, s, line_lat))
                rising = ahead > float(np.interp(s_g[i], s, line_lat))
                side = "east" if rising == (name > 0) else "west"
                anchor = f"{'south' if name > 0 else 'north'} {side}"
                if x < left + 40.0:  # away from the frame and from the curve
                    anchor = "south west"
            else:
                x, y = float(s_r[i]) / 1e6, float(total[i])
                anchor = "south west" if name < 0 else "south east"
            text = f"{name:+d}".replace("-", "{-}").replace("+", "{+}")
            rows.append(
                f"    \\node[anchor={anchor}, font=\\scriptsize, inner sep=3.4pt] "
                f"at (axis cs:{x:.3f},{y:.4f}) {{${text}$}};"
            )
        return "\n".join(rows)

    stems = "\n".join(
        f"    \\draw[black!35, line width=0.5pt] (axis cs:{x / 1e6:.3f},0) -- "
        f"(axis cs:{x / 1e6:.3f},{y:.3f});"
        for x, y in zip(s_r, total, strict=True)
    )
    ticks = [x for x in range(-360, 361, 60) if left <= x <= right]
    given = f"({lon_g:.1f},{_psi_wgs84(lat_g):.4f})"
    start = f"({lon_r:.1f},{psi_r:.4f})"
    return (
        _COMMON_PREAMBLE
        + START
        + r"""  \begin{axis}[
    name=map, journal axis, scale only axis, width=8.1cm, height=5.2cm,
    title={(a) Mercator map},
    xmin="""
        + f"{left:.0f}, xmax={right:.0f}, ymin=-1.45, ymax=1.45,\n"
        + f"    xtick={{{','.join(map(str, ticks))}}},\n"
        + "    xticklabels={"
        + ",".join(f"${x}^\\circ$" for x in ticks)
        + r"""},
    xlabel={Unwrapped longitude $\Lambda$},
    ylabel={Isometric latitude $\psi$}, ylabel shift=-3pt,
    ytick={-1,0,1}, xmajorgrids=true, ymajorgrids=true,
  ]
"""
        + "\n".join(turns)
        + r"""
    \addplot[colNavy, line width=1.1pt, forget plot] coordinates {"""
        + _pgf_coords(track, ".2f", ".4f")
        + "};\n"
        + "\n".join(
            [
                marks(others, open_mark, "map"),
                marks(first, full_mark, "map"),
                marks([closest], best_mark, "map"),
                labels("map"),
            ]
        )
        + rf"""
    \addplot[only marks, mark=square*, mark size=2.0pt, mark options={{fill=black}}, forget plot]
      coordinates {{{given} {start}}};
    \node[anchor=north west, font=\scriptsize, inner sep=3pt] at (axis cs:{given[1:-1]}) {{$G$}};
    \node[anchor=north west, font=\scriptsize, inner sep=3pt] at (axis cs:{start[1:-1]}) {{$R$}};
  \end{{axis}}
  \begin{{axis}}[
    at={{($(map.south east)+(1.55cm,0)$)}}, anchor=south west,
    journal axis, scale only axis, width=4.6cm, height=5.2cm,
    title={{(b) Sum of both lengths}},
    xmin=-72, xmax=48, ymin=0, ymax=88,
    xtick={{-60,-30,0,30}}, ytick={{0,20,40,60,80}},
    xlabel={{Length $s_r$ along the loxodrome (1000 km)}},
    ylabel={{Cost $J$ (1000 km)}}, ylabel shift=-3pt, ymajorgrids=true,
  ]
    \draw[black!60, line width=0.55pt] (axis cs:0,0) -- (axis cs:0,88);
"""
        + "\n".join(
            [
                stems,
                marks(others, open_mark, "cost"),
                marks(first, full_mark, "cost"),
                marks([closest], best_mark, "cost"),
                labels("cost"),
            ]
        )
        + r"""
  \end{axis}
"""
        + END
    )


# ---------------------------------------------------------------------------
# Figure 2: the error of one evaluation
# ---------------------------------------------------------------------------


def step_errors(count: int = 60) -> dict[str, list[tuple[float, float]]]:
    """Errors (nanometers) of one step of Newton's method and of the quotient against the step."""
    rng = np.random.default_rng(20261229)
    found: dict[str, list[tuple[float, float]]] = {"newton": [], "quotient": []}
    f = reference.F
    e2 = f * (2 - f)
    while len(found["quotient"]) < 8 * count:
        lat, lat_r = rng.uniform(-75.0, 75.0, 2)
        lon, azi, lon_r, azi_r = rng.uniform(-180.0, 180.0, 4)
        hit = dromic.geodesic_rhumb_intersect(lat, lon, azi, lat_r, lon_r, azi_r)
        geodesic = reference.Geodesic(lat, lon, azi * reference.DEG)
        curve, bearing = geodesic.curve, azi_r * reference.DEG
        s0, c0 = curve.sin0, curve.cos0
        sin_r, cos_r = mp.sin(bearing), mp.cos(bearing)
        center = curve.arc(curve.length(geodesic.start) + mp.mpf(float(hit[2])))
        psi_r = reference.isometric(mp.tan(lat_r * reference.DEG))
        base = curve.longitude(geodesic.start) + (lon_r - lon) * reference.DEG

        def value(
            x: Any,
            curve: Any = curve,
            base: Any = base,
            psi_r: Any = psi_r,
            r: Any = (sin_r, cos_r),
        ) -> tuple[Any, Any]:
            return (
                (curve.longitude(x) - base) * r[1],
                (reference.isometric(curve.tan_phi(x)) - psi_r) * r[0],
            )

        east, north = value(center)
        turns = 2 * mp.pi * cos_r * mp.nint((east - north) / (2 * mp.pi * cos_r))

        def rate(x: Any, s0: Any = s0, c0: Any = c0, r: Any = (sin_r, cos_r)) -> Any:
            d = 1 - (c0 * mp.sin(x)) ** 2
            return mp.sqrt(1 - e2 * d) * (s0 * r[1] - c0 * r[0] * mp.cos(x)) / d

        for _ in range(4):
            east, north = value(center)
            center -= (east - north - turns) / rate(center)
        for exponent in rng.uniform(-8.0, -0.7, 8):
            step = mp.mpf(10.0**exponent) * int(rng.choice([-1, 1]))
            x = center - step
            east, north = value(x)
            e = [east - north - turns]
            e += [c / (j + 1) for j, c in enumerate(mp.taylor(rate, x, 2))]
            # The Taylor coefficients of 1 / E
            c = [1 / e[0]]
            for j in range(1, 4):
                c.append(-mp.fsum(e[i] * c[j - i] for i in range(1, j + 1)) / e[0])
            for name, result in (("newton", -e[0] / e[1]), ("quotient", c[2] / c[3])):
                error = float(abs(result - step)) * RADIUS * 1e9
                found[name].append((float(abs(step)), error))
    return found


def one_step() -> str:
    """The error of the position after one evaluation against the error of the guess."""
    errors = step_errors()
    low, high = 1e-13, 1e13

    def cloud(name: str) -> str:
        points = [(x, y) for x, y in errors[name] if low < y < high]
        return _pgf_coords(points, ".3e", ".3e")

    bound = [(x, x**4 / 1e-3 * RADIUS * 1e9) for x in (10.0**-7.95, 10.0**-1.48)]
    band = json.loads((PAPER / "margin_bound.json").read_text(encoding="utf-8"))
    arc = band["bounds"]["ARC_ERROR"]["used"]
    return (
        _COMMON_PREAMBLE
        + START
        + rf"""  \begin{{axis}}[
    journal axis, scale only axis, width=9.4cm, height=5.6cm,
    xmode=log, ymode=log, xmin=1e-8, xmax=0.3, ymin={low}, ymax={high},
    xlabel={{Error of the guess $|\delta|$ (rad)}},
    ylabel={{Error after one evaluation (nanometers)}},
    xtick={{1e-8,1e-6,1e-4,1e-2}}, ytick={{1e-12,1e-8,1e-4,1,1e4,1e8,1e12}},
    legend pos=outer north east, legend style={{draw=none, font=\footnotesize, row sep=3pt}},
  ]
    \fill[black!9] (axis cs:1e-8,{low}) rectangle (axis cs:{arc:.2g},{high});
    \addplot[only marks, mark=triangle, mark size=1.6pt,
      mark options={{colAmber, line width=0.5pt}}]
      coordinates {{{cloud("newton")}}};
    \addlegendentry{{one Newton step}}
    \addplot[only marks, mark=*, mark size=1.1pt, mark options={{colNavy}}]
      coordinates {{{cloud("quotient")}}};
    \addlegendentry{{quotient $c_2/c_3$}}
    \addplot[black, line width=0.9pt] coordinates {{{_pgf_coords(bound, ".3e", ".3e")}}};
    \addlegendentry{{bound $|\delta|^4/\rho^3$, $\rho = 0.1$}}
    \addplot[black, densely dashed, line width=0.7pt] coordinates {{(1e-8,0.5) (0.3,0.5)}};
    \addlegendentry{{rounding in double precision}}
    \node[anchor=north west, align=left, font=\scriptsize] at (axis cs:1.3e-8,2e12)
      {{typical guesses}};
  \end{{axis}}
"""
        + END
    )


# ---------------------------------------------------------------------------
# Figure 3: a hidden crossing
# ---------------------------------------------------------------------------


def hidden_pair() -> dict[str, Any]:
    """Two curves side by side at the equator, whose sheet coordinate ends close to an integer."""
    behind = 7e-5  # of a turn
    lat, lon, azi = dromic.geodesic_direct_scalar(0.0, 0.0, 88.0, -5e5)
    # The next critical point lies 0.112 rad behind the equator
    bearing = math.degrees(math.atan(math.tan(math.radians(88.0)) / math.cos(0.112)))
    lat_r = -0.16
    pair = Curves((lat, lon, azi), (lat_r, 0.0, bearing))
    end = pair.critical - pair.start
    shift = 360.0 * (float(pair.at(np.array([end]))[0][0]) + behind)
    pair = Curves((lat, lon, azi), (lat_r, shift, bearing))
    slope = abs(math.tan(math.radians(bearing)))
    vertex = _psi_wgs84(float(np.degrees(np.arctan(pair.c0 / pair.s0 / (1.0 - pair.f)))))
    unit = 1.0 + slope * (1.0 + (abs(_psi_wgs84(lat_r)) + vertex) / 8.0)
    proof = json.loads((PAPER / "margin_bound.json").read_text(encoding="utf-8"))
    hit = pair.crossing(0.0, 0.0, end)
    # It is the closest crossing
    found = dromic.geodesic_rhumb_intersect(*pair.geodesic, *pair.loxodrome)
    if abs(abs(found[2]) + abs(found[3]) - hit[2]) > 1.0:
        raise AssertionError(f"figure 3: {found}, {hit}")
    return {
        "pair": pair,
        "end": (end, *(float(v) for v in pair.at(np.array([end]))[:, 0])),
        "hit": hit,
        "error": proof["bounds"]["SHEET_ERROR"]["used"] * unit,
    }


def hidden() -> str:
    """Sheet coordinate and cost next to the end of a piece, with the rounding error."""
    x = hidden_pair()
    pair, end, hit = x["pair"], x["end"], x["hit"]
    arcs = np.linspace(-0.06, end[0] + 0.05, 161)
    curves = pair.at(arcs)
    # Length of a radian of the arc next to the equator, which is the polar radius
    radius = RADIUS * (1.0 - pair.f) / 1e3

    def points(values: Any, scale: float) -> str:
        rows = [(float(a * radius), float(v * scale)) for a, v in zip(arcs, values, strict=True)]
        return _pgf_coords(rows, ".1f", ".4f")

    far, there = end[0] * radius, hit[0] * radius
    band, last = x["error"] * 1e5, end[1] * 1e5
    level, cost = end[2] / 1e6, hit[2] / 1e6
    options = "journal axis, scale only axis, width=6.0cm, height=4.2cm, xmin=-250, xmax=1500"
    options += ", xtick={0,500,1000,1500}, xticklabels={0,500,{1,000},{1,500}}"
    options += ", xlabel={Distance from the start of the geodesic (km)}"

    def ends(low: float, high: float) -> str:
        return "\n".join(
            f"    \\draw[densely dashed, line width=0.45pt, black!50] (axis cs:{v:.1f},{low}) -- "
            f"(axis cs:{v:.1f},{high});"
            for v in (0.0, far)
        )

    circle = "mark=o, mark size=4.2pt, mark options={colVermilion, line width=1.0pt}"
    full = "mark=*, mark size=2.0pt, mark options={fill=colNavy, draw=colNavy}"
    return (
        _COMMON_PREAMBLE
        + START
        + rf"""  \begin{{axis}}[
    name=sheet, {options}, ymin=-11, ymax=11, ytick={{-10,-5,0,5,10}},
    ylabel={{$K - k$ ($10^{{-5}}$ turns)}}, title={{(a) Sheet coordinate}},
  ]
    \fill[black!10] (axis cs:-250,{-band:.3f}) rectangle (axis cs:1500,{band:.3f});
    \draw[black!60, line width=0.55pt] (axis cs:-250,0) -- (axis cs:1500,0);
{ends(-11, 11)}
    \addplot[no marks, line width=1.0pt, colSlate] coordinates {{{points(curves[0], 1e5)}}};
    \addplot[only marks, {full}] coordinates {{({far:.1f},{last:.3f}) ({there:.1f},0)}};
    \addplot[only marks, {circle}] coordinates {{({there:.1f},0)}};
    \addplot[only marks, mark=square, mark size=2.0pt, mark options={{colAmber, line width=0.9pt}}]
      coordinates {{({far:.1f},0.8)}};
    \node[anchor=south, font=\scriptsize, inner sep=2.5pt] at (axis cs:750,{band:.3f})
      {{rounding error in single precision}};
    \node[anchor=south east, font=\scriptsize, inner sep=3.5pt] at (axis cs:{far:.1f},0.8)
      {{computed}};
    \node[anchor=north west, font=\scriptsize, inner sep=3pt] at (axis cs:{far:.1f},{last:.3f})
      {{exact}};
  \end{{axis}}
  \begin{{axis}}[
    at={{($(sheet.south east)+(1.75cm,0)$)}}, anchor=south west,
    {options}, ymin=0, ymax=3, ytick={{0,1,2,3}}, ymajorgrids=true,
    ylabel={{Cost $J$ (1000 km)}}, title={{(b) Cost}},
  ]
{ends(0, 3)}
    \addplot[no marks, line width=1.0pt, colSlate] coordinates {{{points(curves[1], 1e-6)}}};
    \draw[colAmber, line width=1.2pt] (axis cs:{there:.1f},{level:.4f}) --
      (axis cs:{far:.1f},{level:.4f});
    \draw[-{{Stealth[length=5pt]}}, colAmber, line width=0.8pt]
      (axis cs:{there:.1f},{level:.4f}) -- (axis cs:{there:.1f},{cost + 0.13:.4f});
    \addplot[only marks, {full}] coordinates {{({far:.1f},{level:.4f}) ({there:.1f},{cost:.4f})}};
    \addplot[only marks, {circle}] coordinates {{({there:.1f},{cost:.4f})}};
  \end{{axis}}
"""
        + END
    ).replace(r"\begin{document}", "\\usetikzlibrary{arrows.meta}\n\\begin{document}", 1)


# ---------------------------------------------------------------------------
# Figure 4: the stages of the method
# ---------------------------------------------------------------------------


def stages(data: dict[str, Any]) -> str:
    """The way of a batch of pairs through both precisions."""
    share = float(percent(data["shares"]["closest, random"]))
    return (
        (
            _COMMON_PREAMBLE
            + r"""\usetikzlibrary{arrows.meta,fit,backgrounds}
"""
            + START
            + r"""  \tikzset{
    stage/.style={draw=black!70, line width=0.55pt, fill=white, align=center, font=\footnotesize,
      minimum height=1.55cm, text width=2.72cm, inner sep=3pt},
    way/.style={-{Stealth[length=5pt]}, line width=0.8pt},
    share/.style={font=\scriptsize, align=center},
  }
  \node[stage] (pieces) {$K$ and $J$ at the\\ends of eight pieces,\\first integers};
  \node[stage, right=0.6cm of pieces] (guess)
    {positions of the\\remaining crossings\\with their errors};
  \node[stage, right=0.95cm of guess] (evaluate)
    {one evaluation\\of both curves at the\\best position};
  \node[stage, right=0.6cm of evaluate] (decide) {can another\\crossing\\be closer?};
  \begin{scope}[on background layer]
    \node[draw=none, fill=colSky!14, inner sep=6pt, fit=(pieces)(guess)] (single) {};
    \node[draw=none, fill=colAmber!16, inner sep=6pt, fit=(evaluate)(decide)] (double) {};
  \end{scope}
  \node[share, anchor=south] at (single.north) {single precision, 16 pairs at once};
  \node[share, anchor=south] at (double.north) {double precision, 8 pairs at once};
  \draw[way] (pieces) -- (guess);
  \draw[way] (guess) -- (evaluate);
  \draw[way] (evaluate) -- (decide);
  \draw[way] ($(pieces.west)+(-0.85cm,0)$) -- node[share, above, xshift=-3pt] {pairs} (pieces);
  \draw[way] (decide) -- node[share, above, xshift=4pt] {no} node[share, below, xshift=4pt]
    {DECIDED\,\%} ($(decide.east)+(1.0cm,0)$);
  \node[stage, minimum height=0.75cm, text width=5.4cm, below=0.7cm of evaluate, xshift=-3.4cm]
    (rest) {complete solver of the first paper};
  \draw[way] (decide.south) |- node[share, below, pos=0.72] {possibly: OTHERS\,\%} (rest.east);
"""
            + END
        )
        .replace("DECIDED", f"{100 - share:.1f}")
        .replace("OTHERS", f"{share:.1f}")
    )


# ---------------------------------------------------------------------------
# Figure 5: the pieces of the example
# ---------------------------------------------------------------------------


class Curves:
    """Sheet coordinate and cost of a geodesic and a loxodrome on WGS84.

    Both curves are given by latitude, longitude, and azimuth in degrees.
    """

    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    nodes, weights = np.polynomial.legendre.leggauss(12)

    def __init__(self, geodesic: tuple[float, ...], loxodrome: tuple[float, ...]) -> None:
        self.geodesic, self.loxodrome = geodesic, loxodrome
        beta, azi = self.reduced(geodesic[0]), math.radians(geodesic[2])
        self.s0 = math.sin(azi) * math.cos(beta)
        self.c0 = math.sqrt(1.0 - self.s0 * self.s0)
        self.start = math.atan2(math.sin(beta), math.cos(azi) * math.cos(beta))
        self.bearing = math.radians(loxodrome[2])
        self.critical = math.acos(abs(self.s0 / self.c0 / math.tan(self.bearing)))

    def reduced(self, lat: float) -> float:
        return math.atan((1.0 - self.f) * math.tan(math.radians(lat)))

    def meridian(self, lat: Any) -> Any:
        """Length of the meridian from the equator, in meters."""
        x = np.radians(lat)[..., None] * 0.5
        w2 = 1.0 - self.e2 * np.sin(x * (1.0 + self.nodes)) ** 2
        return RADIUS * (1.0 - self.e2) * np.sum(x * self.weights * w2**-1.5, axis=-1)

    def at(self, arcs: Any) -> Any:
        """Sheet coordinate and cost at arcs from the start, in two rows."""
        x = arcs[..., None] * 0.5
        lon, length = np.zeros_like(arcs), np.zeros_like(arcs)
        # Panels that are short enough for twelve nodes
        for i in range(8):
            t = self.start + x * (2.0 * i + 1.0 + self.nodes) / 8.0
            d = 1.0 - (self.c0 * np.sin(t)) ** 2
            w = np.sqrt(1.0 - self.e2 * d)
            lon += np.sum(x / 8.0 * self.weights * w * self.s0 / d, axis=-1)
            length += RADIUS * np.sum(x / 8.0 * self.weights * w, axis=-1)
        sine = self.c0 * np.sin(self.start + arcs)
        lat = np.degrees(np.arctan2(sine, (1.0 - self.f) * np.sqrt(1.0 - sine * sine)))
        psi = np.array([_psi_wgs84(float(v)) for v in np.ravel(lat)]).reshape(lat.shape)
        lat_r, lon_r, _ = self.loxodrome
        turns = lon + math.radians(self.geodesic[1] - lon_r)
        turns -= math.tan(self.bearing) * (psi - _psi_wgs84(lat_r))
        way = (self.meridian(lat) - self.meridian(np.array(lat_r))) / math.cos(self.bearing)
        return np.array([turns / (2.0 * math.pi), np.abs(length) + np.abs(way)])

    def crossing(self, k: float, low: float, high: float) -> tuple[float, float, float]:
        """Arc, sheet, and cost of the crossing on a sheet between two arcs."""
        rising = self.at(np.array([low]))[0][0] < k
        for _ in range(60):
            middle = 0.5 * (low + high)
            value = self.at(np.array([middle]))[0][0]
            low, high = (middle, high) if (value < k) == rising else (low, middle)
        return middle, k, float(self.at(np.array([middle]))[1][0])


def revolution(count: int = 501) -> dict[str, Any]:
    """Sheet coordinate and cost of the example on the revolution around its start.

    ``pieces`` contains for every piece both ends (arc, K, J), the first integer from the cheaper
    end, and the crossing that belongs to it (arc, K, J), or ``None`` without an integer.
    """
    pair = Curves(GEODESIC, LOXODROME)
    level = math.asin(math.sin(pair.reduced(LOXODROME[0])) / pair.c0)
    turn = pair.critical
    ends = [level, math.pi - level, turn, -turn, math.pi - turn, turn - math.pi]
    ends = [math.remainder(x - pair.start, 2.0 * math.pi) for x in ends]
    ends = [-math.pi, *sorted([*ends, 0.0]), math.pi]
    sheet, cost = pair.at(np.array(ends))
    pieces = []
    for i in range(len(ends) - 1):
        cheap = i if cost[i] <= cost[i + 1] else i + 1
        far = 2 * i + 1 - cheap
        rising = sheet[far] > sheet[cheap]
        k = float(math.ceil(sheet[cheap]) if rising else math.floor(sheet[cheap]))
        there = (k <= sheet[far]) if rising else (k >= sheet[far])
        both = [(ends[j], float(sheet[j]), float(cost[j])) for j in (i, i + 1)]
        hit = pair.crossing(k, ends[cheap], ends[far]) if there else None
        pieces.append({"ends": both, "first": hit, "bound": float(cost[cheap])})
    arcs = np.linspace(-math.pi, math.pi, count)
    return {"arcs": arcs, "curves": pair.at(arcs), "pieces": pieces}


def search() -> str:
    """Sheet coordinate and cost of the example with the lower bounds of its pieces."""
    found = revolution()
    pieces = [x for x in found["pieces"] if x["first"]]
    best = min((x["first"] for x in pieces), key=lambda hit: hit[2])
    open_pieces = [x for x in pieces if x["bound"] < best[2]]
    computed = [x["first"] for x in open_pieces]
    others = [x["first"] for x in pieces if x["first"] not in computed]
    ends = [x["ends"][0][0] for x in found["pieces"]][1:]

    def shades(low: float, high: float) -> str:
        return "\n".join(
            f"    \\fill[colSky!16] (axis cs:{x['ends'][0][0]:.4f},{low}) rectangle "
            f"(axis cs:{x['ends'][1][0]:.4f},{high});"
            for x in open_pieces
        )

    def lines(low: float, high: float) -> str:
        return "\n".join(
            f"    \\draw[densely dashed, line width=0.45pt, black!50] (axis cs:{x:.4f},{low}) -- "
            f"(axis cs:{x:.4f},{high});"
            for x in ends
        )

    def marks(column: int) -> str:
        styles = (
            ("mark=o, mark size=1.9pt, mark options={colNavy, line width=0.7pt}", others),
            ("mark=*, mark size=2.2pt, mark options={fill=colNavy, draw=colNavy}", computed),
            ("mark=o, mark size=4.2pt, mark options={colVermilion, line width=1.0pt}", [best]),
        )
        scale = 1.0 if column == 1 else 1e-6
        return "\n".join(
            f"    \\addplot[only marks, {style}] coordinates "
            f"{{{_pgf_coords([(hit[0], hit[column] * scale) for hit in hits], '.4f', '.4f')}}};"
            for style, hits in styles
        )

    curves = [
        _pgf_coords(
            [(float(x), float(y) * scale) for x, y in zip(found["arcs"], curve, strict=True)],
            ".4f",
            ".4f",
        )
        for curve, scale in zip(found["curves"], (1.0, 1e-6), strict=True)
    ]
    bounds = "\n".join(
        f"    \\draw[colAmber, line width=2.2pt] (axis cs:{x['ends'][0][0]:.4f},"
        f"{x['bound'] / 1e6:.3f}) -- (axis cs:{x['ends'][1][0]:.4f},{x['bound'] / 1e6:.3f});"
        for x in pieces
    )
    ticks = r"xtick={-3,-2,-1,0,1,2,3}, xmin=-3.1416, xmax=3.1416"
    return (
        _COMMON_PREAMBLE
        + START
        + rf"""  \begin{{axis}}[
    name=sheets, journal axis, scale only axis, width=13.6cm, height=3.7cm,
    {ticks}, xticklabels={{}}, ymin=-1.95, ymax=2.05, ytick={{-1,0,1}}, ymajorgrids=true,
    ylabel={{Sheet coordinate $K$}},
    title={{(a) The crossings are the points at which $K$ is an integer}},
    title style={{at={{(0,1)}}, anchor=south west, xshift=-2pt}},
  ]
{shades(-1.95, 2.05)}
{lines(-1.95, 2.05)}
    \addplot[no marks, line width=1.0pt, colSlate] coordinates {{{curves[0]}}};
{marks(1)}
  \end{{axis}}
  \begin{{axis}}[
    at={{(sheets.south west)}}, anchor=north west, yshift=-1.05cm,
    journal axis, scale only axis, width=13.6cm, height=4.0cm,
    {ticks}, ymin=0, ymax=96, ytick={{0,20,40,60,80}}, ymajorgrids=true,
    xlabel={{Arc from the start $G$ of the geodesic (rad)}}, ylabel={{Cost $J$ (1000 km)}},
    title={{(b) The lower bounds of the pieces exclude all but two of them}},
    title style={{at={{(0,1)}}, anchor=south west, xshift=-2pt}},
  ]
{shades(0, 96)}
{lines(0, 96)}
    \addplot[no marks, line width=1.0pt, colSlate] coordinates {{{curves[1]}}};
{bounds}
    \draw[colVermilion, densely dotted, line width=1.0pt] (axis cs:-3.1416,{best[2] / 1e6:.3f}) --
      (axis cs:3.1416,{best[2] / 1e6:.3f});
{marks(2)}
  \end{{axis}}
"""
        + END
    )


# ---------------------------------------------------------------------------
# Figure 7: times
# ---------------------------------------------------------------------------

ROWS = [
    ("closest, random", "Closest crossing, random lines"),
    ("closest, geodesic next to a pole", "geodesic near a pole"),
    ("closest, tight loxodrome", "tightly wound loxodrome"),
    (
        "closest, within 0.003 degrees of a parallel",
        r"loxodrome within $0.003^\circ$ of a parallel",
    ),
    ("closest, parallel", "parallel"),
    ("next, random", "Next crossing, random lines"),
    ("next, parallel", "parallel"),
    ("segments, local", "Segments of both kinds, local"),
    ("segments, distant", "distant"),
    ("geodesic segments, local", "Two geodesic segments, local"),
    ("geodesic segments, distant", "distant"),
    ("rhumb segments, local", "Two loxodrome segments, local"),
    ("rhumb segments, distant", "distant"),
]


def times(data: dict[str, Any]) -> str:
    """Nanoseconds per pair for all lists and versions."""
    unit = next(iter(data["times"]))
    table = data["times"][unit]
    series = [
        ("release", "version 0.9.0", "mark=triangle, mark size=2.3pt, mark options={colAmber}"),
        ("before", "complete solver", "mark=square, mark size=1.9pt, mark options={colSky}"),
        ("now", "this paper", "mark=*, mark size=2.2pt, mark options={colNavy}"),
    ]
    plots = []
    for name, label, style in series:
        points = [
            (table[key][name], float(len(ROWS) - i))
            for i, (key, _) in enumerate(ROWS)
            if name in table[key]
        ]
        plots.append(
            f"    \\addplot[only marks, {style}, line width=0.8pt] "
            f"coordinates {{{_pgf_coords(points, '.4g', '.0f')}}};\n    \\addlegendentry{{{label}}}"
        )
    links = "\n".join(
        f"    \\draw[black!30, line width=0.5pt] (axis cs:{min(row):.4g},{len(ROWS) - i}) -- "
        f"(axis cs:{max(row):.4g},{len(ROWS) - i});"
        for i, row in enumerate(list(table[key].values()) for key, _ in ROWS)
    )
    values = "\n".join(
        f"    \\node[anchor=east, font=\\scriptsize, inner sep=4.5pt] "
        f"at (axis cs:{now:.4g},{len(ROWS) - i}) {{{nanoseconds(now)}}};"
        for i, now in enumerate(table[key]["now"] for key, _ in ROWS)
    )
    names = ",".join("{" + label + "}" for _, label in reversed(ROWS))
    return (
        _COMMON_PREAMBLE
        + START
        + rf"""  \begin{{axis}}[
    journal axis, scale only axis, width=9.2cm, height=7.4cm,
    xmode=log, xmin=1, xmax=4e5, ymin=0.4, ymax={len(ROWS) + 0.6},
    ytick={{1,...,{len(ROWS)}}}, yticklabels={{{names}}},
    y tick label style={{font=\footnotesize}}, ytick style={{draw=none}},
    xtick={{10,100,1000,10000,100000}}, xticklabels={{10,100,{{1,000}},{{10,000}},{{100,000}}}},
    xlabel={{Time per pair (nanoseconds)}}, xmajorgrids=true,
    legend style={{at={{(0.985,0.03)}}, anchor=south east}},
  ]
{links}
"""
        + "\n".join(plots)
        + "\n"
        + values
        + r"""
  \end{axis}
"""
        + END
    )


# ---------------------------------------------------------------------------
# Figure 6: errors
# ---------------------------------------------------------------------------


def errors(data: dict[str, Any]) -> str:
    """Shares of the crossings whose position has at most a given error."""
    panels = [
        ("closest, random", "(a) Closest crossing"),
        ("closest, start next to a pole", "(b) Start near a pole"),
        ("segments, local", "(c) Local segments"),
    ]
    share = np.linspace(0.0, 99.9, 112)
    out = []
    for i, (key, title) in enumerate(panels):
        rows = data["errors"][key]
        lines = []
        for name, style in (("before", "colAmber, densely dashed"), ("now", "colNavy")):
            quantiles = rows[name]["position"]["quantiles"]
            points = [(max(x, 0.011), y) for x, y in zip(quantiles, share, strict=True)]
            lines.append(
                f"    \\addplot[{style}, line width=1.0pt] "
                f"coordinates {{{_pgf_coords(points, '.4g', '.2f')}}};"
            )
        legend = r"\legend{complete solver,this paper}" if i == 1 else ""
        options = [
            f"name=p{i}, title={{{title}}}",
            "journal axis, scale only axis, width=4.15cm, height=4.4cm",
            "xmode=log, xmin=0.03, xmax=100, ymin=0, ymax=103",
            "xtick={0.1,1,10,100}, xticklabels={0.1,1,10,100}, ytick={0,25,50,75,100}",
            "xmajorgrids=true, ymajorgrids=true",
            "legend style={at={(0.5,-0.25)}, anchor=north, legend columns=2, draw=none}",
        ]
        if i == 0:
            options.append(r"ylabel={Share of the crossings (\%)}")
        else:
            options.append(rf"yticklabels={{}}, at={{($(p{i - 1}.south east)+(0.42cm,0)$)}}")
            options.append("anchor=south west")
        if i == 1:
            options.append("xlabel={Error of the position (nanometers)}")
        out.append(
            "  \\begin{axis}[\n    "
            + ",\n    ".join(options)
            + ",\n  ]\n"
            + "\n".join(lines)
            + f"\n    {legend}\n  \\end{{axis}}\n"
        )
    return _COMMON_PREAMBLE + START + "".join(out) + END


# ---------------------------------------------------------------------------
# Numbers and tables
# ---------------------------------------------------------------------------


def nanoseconds(x: float) -> str:
    """Two digits below 10, and otherwise whole numbers with separators."""
    return f"{x:.1f}" if x < 9.95 else f"{x:,.0f}".replace(",", "{,}")


def short(x: float) -> str:
    """Two digits below 10, and otherwise whole numbers."""
    return f"{x:.1f}" if x < 9.95 else f"{x:.0f}"


def whole(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def large(n: int) -> str:
    """A number of a million or more in words."""
    return f"{n / 1e9:.1f}~billion" if n >= 1e9 else f"{n / 1e6:.0f}~million"


def percent(x: float) -> str:
    """One digit below one, and otherwise a whole number."""
    return f"{x:.2g}" if x < 0.095 else f"{x:.1f}" if x < 0.95 else f"{x:.0f}"


def power(x: float) -> str:
    """A small number, rounded up to two digits."""
    exponent = math.floor(math.log10(x))
    digits = math.ceil(x / 10.0**exponent * 10.0) / 10.0
    return rf"{digits:.1f}\cdot10^{{{exponent}}}"


def factor(numbers: list[float]) -> str:
    low, high = min(numbers), max(numbers)
    text = [short(low), short(high)]
    return text[0] if text[0] == text[1] else "--".join(text)


def preliminary(found: dict[str, Any]) -> dict[str, Any]:
    """The lists for which version 1.0.0 uses the method: all but those of next crossings.

    Its next crossings come from the complete solver with a tolerance of 1 nanometer. They differ
    from those of today if a crossing lies up to 30 nanometers behind the given position.
    """
    return {name: x for name, x in found.items() if not name.startswith("next")}


def write_numbers(data: dict[str, Any]) -> None:
    """Macros and tables for the paper."""
    units = list(data["times"])
    names = {
        "avx512": "AVX-512",
        "avx2": "AVX2",
        "avx2+fma": "AVX2",
        "neon": "NEON",
        "scalar": "no vector unit",
    }
    first = data["times"][units[0]]
    gain = {key: row["before"] / row["now"] for key, row in first.items() if "before" in row}
    release = {key: row["release"] / row["now"] for key, row in first.items() if "release" in row}
    computer = data["computer"]["processor"].replace("(R)", "").replace("(TM)", "").strip()
    macros = {
        "onProcessor": " ".join(computer.split()),
        "onUnit": names[units[0]],
        "onClosest": nanoseconds(first["closest, random"]["now"]),
        "onClosestBefore": nanoseconds(first["closest, random"]["before"]),
        "onNext": nanoseconds(first["next, random"]["now"]),
        "onNextBefore": nanoseconds(first["next, random"]["before"]),
        "onLocal": nanoseconds(first["segments, local"]["now"]),
        "onLocalBefore": nanoseconds(first["segments, local"]["before"]),
        "onDistant": nanoseconds(first["segments, distant"]["now"]),
        "onDistantBefore": nanoseconds(first["segments, distant"]["before"]),
        "onGainClosest": factor([gain["closest, random"]]),
        "onGainNext": factor([gain["next, random"]]),
        "onGainParallel": factor([gain["closest, parallel"], gain["next, parallel"]]),
        "onGainSegments": factor([gain["segments, local"], gain["segments, distant"]]),
        "onGainGeodesics": factor([gain["geodesic segments, distant"]]),
        "onGainAll": factor(
            [
                row["before"] / row["now"]
                for table in data["times"].values()
                for row in table.values()
                if "before" in row
            ]
        ),
        "onGainRelease": factor([release["closest, random"]]) if release else "",
    }
    closest = data["errors"]["closest, random"]
    macros["onMedian"] = f"{closest['now']['position']['median']:.2f}"
    macros["onMedianBefore"] = f"{closest['before']['position']['median']:.2f}"
    macros["onRounded"] = f"{closest['rounded']['position']['median']:.2f}"
    macros["onErrorCrossings"] = (
        f"{sum(x['crossings'] for x in data['errors'].values()):,}".replace(",", "{,}")
    )
    distant = data["errors"]["segments, distant"]
    macros["onDistantErrorBefore"] = short(distant["before"]["position"]["99 %"])
    macros["onDistantError"] = short(distant["now"]["position"]["99 %"])
    # Percentages of the pairs that go to the complete solver
    shares = {
        "onShareClosest": "closest, random",
        "onShareNext": "next, random",
        "onSharePole": "closest, geodesic next to a pole",
        "onShareStart": "closest, start next to a pole",
        "onShareBeside": "closest, 0.115 to 1 degrees from a parallel",
        "onShareTurnsFew": "closest, up to 1e5 turns",
        "onShareTurnsMany": "closest, 1e5 to 1e7 turns",
        "onShareTurnsMost": "closest, 1e7 to 1e9 turns",
    }
    for macro, key in shares.items():
        macros[macro] = percent(data["shares"][key])
    # The search for lost crossings
    found = data["search"].values()
    compared = sum(x["compared"] for x in found)
    macros["onCompared"] = large(compared)
    macros["onDecisions"] = large(sum(x["decided"] for x in found))
    macros["onBisections"] = large(compared // 24)
    macros["onJumps"] = large(sum(x["jumps"] for x in found))
    macros["onTies"] = whole(sum(x["ties"] for x in found))
    macros["onBeyond"] = large(sum(x["beyond"] for x in found))
    macros["onLost"] = whole(sum(x["lost"]["now"] for x in found))
    macros["onLostPreliminary"] = whole(
        sum(x["lost"].get("preliminary", 0) for x in preliminary(data["search"]).values())
    )
    macros["onExcess"] = f"{max(x['excess'].get('preliminary', 0) for x in found) / 1e3:.0f}"
    if any(x["lost"]["now"] or x["ties lost"] or x["beyond decided"] for x in found):
        raise RuntimeError("The search has found a mistake, so the text of the paper is wrong")
    tests = json.loads((PAPER / "theorem_tests.json").read_text(encoding="utf-8"))
    macros["onDoubleSheet"] = f"${power(tests['double']['K in its unit'])}$"
    macros["onDoubleCost"] = f"${power(tests['double']['J in its unit'])}$"
    macros["onDoubleTurns"] = f"${power(tests['double']['counted turns'])}$"
    lines = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in macros.items()]
    (GENERATED / "one_evaluation_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Times for every vector unit
    versions = ["release", "before", "preliminary", "now"]
    versions = [v for v in versions if v in first["closest, random"]]
    titles = {"release": "0.9.0", "before": r"\cite{first}", "preliminary": "1.0.0", "now": "now"}
    head = " & ".join(rf"\multicolumn{{{len(versions)}}}{{c}}{{{names[u]}}}" for u in units)
    rules = "".join(
        rf"\cmidrule(lr){{{2 + i * len(versions)}-{1 + (i + 1) * len(versions)}}}"
        for i in range(len(units))
    )
    rows = []
    for key, label in ROWS:
        indent = "" if label[0].isupper() else r"\quad "
        cells = [nanoseconds(data["times"][u][key][v]) for u in units for v in versions]
        rows.append(f"{indent}{label} & " + " & ".join(cells) + r" \\")
    table = [
        rf"\begin{{tabular}}{{@{{}}l{'r' * len(units) * len(versions)}@{{}}}}",
        r"\toprule",
        rf" & {head} \\",
        rules,
        " & " + " & ".join(titles[v] for _ in units for v in versions) + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (GENERATED / "one_evaluation_times.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

    # Errors
    kinds = [
        ("closest, random", "Closest, random lines"),
        ("closest, start next to a pole", "Closest, start near a pole"),
        ("next, random", "Next, random lines"),
        ("segments, local", "Segments, local"),
        ("segments, distant", "Segments, distant"),
    ]
    rows = []
    for key, label in kinds:
        cells = []
        for quantity in ("position", "s_geod", "s_rhumb"):
            for version in ("before", "now", "rounded")[: 3 if quantity == "position" else 2]:
                x = data["errors"][key][version][quantity]
                largest = "" if version == "rounded" else f" / {short(x['99 %'])}"
                cells.append(f"{x['median']:.2f}{largest}")
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    table = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{position} & \multicolumn{2}{c}{$s_g$} & \multicolumn{2}{c}{$s_r$}"
        r" \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r" & \cite{first} & now & rounded & \cite{first} & now & \cite{first} & now \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (GENERATED / "one_evaluation_errors.tex").write_text("\n".join(table) + "\n", encoding="utf-8")


SEARCHED = [
    ("closest, any", "Closest crossing", "lines anywhere"),
    ("closest, equator", "", "curves near the equator"),
    ("closest, pole", "", "start near the highest latitude"),
    ("next, any", "Next crossing", "lines anywhere"),
    ("next, equator", "", "curves near the equator"),
    ("next, pole", "", "start near the highest latitude"),
    ("segments, tiny", "Segments of both kinds", "6~m to 6~km long"),
    ("segments, local", "", "6 to 1{,}000~km long"),
    ("segments, long", "", "up to $160^\\circ$ long"),
    ("segments, flat", "", "bearings near $90^\\circ$"),
    ("segments, pole", "", "near a pole"),
    ("segments, end", "", "long, with an end near a pole"),
    ("geodesic segments", "Geodesic segments", "6 to 1{,}000~km, up to $160^\\circ$, near a pole"),
    ("rhumb segments", "Loxodrome segments", "6 to 1{,}000~km, up to $160^\\circ$, near a pole"),
]


def write_search(found: dict[str, Any]) -> None:
    """The numbers of comparisons on the way to jumps of the result."""
    rows = []
    for prefix, query, label in SEARCHED:
        parts = [x for name, x in found.items() if name.startswith(prefix)]
        compared = sum(x["compared"] for x in parts)
        cells = [
            f"{compared / 1e6:.0f}",
            f"{100 * sum(x['decided'] for x in parts) / compared:.0f}",
            whole(round(sum(x["jumps"] for x in parts) / 1000)),
            "--"
            if prefix.startswith("next")
            else whole(sum(x["lost"].get("preliminary", 0) for x in parts)),
            whole(sum(x["lost"]["now"] for x in parts)),
        ]
        rows.append(f"{query} & {label} & " + " & ".join(cells) + r" \\")
    table = [
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r" & & pairs & decided & jumps & \multicolumn{2}{c}{lost} \\",
        r"\cmidrule(l){6-7}",
        r"Query & pairs of curves & ($10^6$) & (\%) & ($10^3$) & 1.0.0 & now \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (GENERATED / "one_evaluation_search.tex").write_text("\n".join(table) + "\n", encoding="utf-8")


def typeset(stem: str, source: str) -> None:
    """Writes the source of a figure and its PDF."""
    path = FIGURES / f"{stem}.tex"
    path.write_text(source, encoding="utf-8", newline="\n")
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error"]
    command += [f"-output-directory={FIGURES}", str(path)]
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    if run.returncode:
        raise RuntimeError(f"pdflatex failed for {stem}:\n{run.stdout[-2000:]}")
    for ending in (".aux", ".log"):
        path.with_suffix(ending).unlink(missing_ok=True)


def main() -> None:
    data = json.loads((PAPER / "one_evaluation.json").read_text(encoding="utf-8"))
    write_numbers(data)
    write_search(data["search"])
    figures = {
        "candidates": candidates(),
        "one_step": one_step(),
        "hidden": hidden(),
        "stages": stages(data),
        "search": search(),
        "times": times(data),
        "errors": errors(data),
    }
    for name, source in figures.items():
        typeset(f"one_evaluation_{name}", source)


if __name__ == "__main__":
    main()
