"""Numbers and figures of the paper on the crossings of two geodesics.

``main`` reads ``paper/two_geodesics.json`` (``paper/two_geodesics.py``) and
``paper/independent_check.json`` (``paper/independent_check.py``) and writes

- the numbers and tables of the paper into ``paper/generated/two_geodesics*.tex``,
- the figures ``paper/figures/two_geodesics_*``, in the style of ``paper/generate_figures.py``.

Run it with ``python paper/two_geodesics.py --figures``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from cut_points import EXAMPLE, STEPS, Field, Prolate
from generate_figures import _COMMON_PREAMBLE, _pgf_coords
from one_evaluation_figures import END, START, nanoseconds, short, typeset, whole
from two_geodesics import PI, SEGMENTS, Array, Curve, beside

PAPER = Path(__file__).resolve().parent
GENERATED = PAPER / "generated"
CHECK_PATH = PAPER / "independent_check.json"

FIRST = "colNavy, line width=1.1pt"
SECOND = "colVermilion, line width=1.1pt, densely dashed"
Point = tuple[float, float]


def line(points: list[Point], style: str, digits: str = ".4f") -> str:
    coordinates = _pgf_coords(points, digits, digits)
    return f"    \\addplot[{style}, forget plot] coordinates {{{coordinates}}};"


def dot(at: Point, name: str, anchor: str, style: str = "fill=black") -> str:
    return (
        f"    \\draw[{style}] (axis cs:{at[0]:.4f},{at[1]:.4f}) circle[radius=1.6pt];\n"
        f"    \\node[anchor={anchor}, font=\\footnotesize, inner sep=3.6pt] "
        f"at (axis cs:{at[0]:.4f},{at[1]:.4f}) {{{name}}};"
    )


def merge(*parts: Array) -> list[Point]:
    x, y = parts
    return [(float(u), float(v)) for u, v in zip(x, y, strict=True)]


# ---------------------------------------------------------------------------
# Figure 1: all crossings in the plane of the two lengths
# ---------------------------------------------------------------------------

LATTICE = {"f": 0.2, "s1": 0.32, "s2": 0.71}
VIEW = (48.0, 22.0)
"""An ellipsoid that is flatter than the Earth, and ``sin(alpha_0)`` of both geodesics."""


def lattice() -> str:
    """Two segments on the ellipsoid, and all crossings of their geodesics."""
    f = LATTICE["f"]
    s1, s2 = np.array([LATTICE["s1"]]), np.array([LATTICE["s2"]])
    one, two = Curve(s1, f), Curve(s2, f)
    offset = 0.45
    places = []
    for branch in range(-3, 5):
        for k in range(-3, 4):
            low, high = np.array([-30.0]), np.array([30.0])
            for _ in range(70):
                arc = 0.5 * (low + high)
                other = beside(one, two, np.array([float(branch)]), arc)
                gap = offset + two.position(arc)[0] - one.position(other)[0] - 2.0 * PI * k
                low, high = np.where(gap < 0.0, arc, low), np.where(gap < 0.0, high, arc)
            arc = 0.5 * (low + high)
            other = beside(one, two, np.array([float(branch)]), arc)
            places.append((other[0], arc[0]))
    places.sort(key=lambda p: abs(p[0]) + abs(p[1]))
    here = places[0]

    def way(curve: Curve, arc: float) -> float:
        return float(curve.position(np.array([arc]))[1][0])

    # Segments through this crossing: parts of half a revolution behind and ahead of it
    ends1 = (here[0] - 0.10 * PI, here[0] + 0.76 * PI)
    ends2 = (here[1] - 0.12 * PI, here[1] + 0.62 * PI)
    unit = PI * (1.0 - f)
    zero1, zero2 = way(one, here[0]), way(two, here[1])
    rect1 = [(way(one, e) - zero1) / unit for e in ends1]
    rect2 = [(way(two, e) - zero2) / unit for e in ends2]
    middle = (0.5 * sum(rect1), 0.5 * sum(rect2))
    dots = [((way(one, p) - zero1) / unit, (way(two, q) - zero2) / unit) for p, q in places]
    dots = [p for p in dots if abs(p[0]) < 3.3 and abs(p[1]) < 3.3]
    near = abs(middle[0]) + abs(middle[1])
    free = float(one.length[0] + two.length[0]) / unit
    others = [p for p in dots if abs(p[0]) + abs(p[1]) > 1e-9]
    closest = min(others, key=lambda p: abs(p[0] - middle[0]) + abs(p[1] - middle[1]))

    # Panel (a): view from a place between both crossings
    other = min(
        places[1:],
        key=lambda p: (
            abs(way(one, p[0]) - zero1 - closest[0] * unit)
            + abs(way(two, p[1]) - zero2 - closest[1] * unit)
        ),
    )
    view_lon = math.degrees(one.position(np.array([here[0]]))[0][0]) + VIEW[0]
    view = math.radians(view_lon), math.radians(VIEW[1])

    def project(curve: Curve, arcs: Array, start: float) -> tuple[Array, Array, Array]:
        lon = curve.position(arcs)[0] + start
        beta = np.arcsin(np.clip(curve.c0 * np.sin(arcs), -1.0, 1.0))
        x, y = np.cos(beta) * np.cos(lon - view[0]), np.cos(beta) * np.sin(lon - view[0])
        z = (1.0 - f) * np.sin(beta)
        # Positive on the side that faces the viewer
        normal = x * math.cos(view[1]) + z / (1.0 - f) ** 2 * math.sin(view[1])
        return y, z * math.cos(view[1]) - x * math.sin(view[1]), normal

    def drawn(curve: Curve, low: float, high: float, start: float, style: str) -> list[str]:
        arcs = np.linspace(low, high, 241)
        u, v, front = project(curve, arcs, start)
        rows, begin = [], 0
        for i in range(1, arcs.size + 1):
            if i == arcs.size or (front[i] >= 0.0) != (front[begin] >= 0.0):
                stop = min(i + 1, arcs.size)
                shown = style if front[begin] >= 0.0 else f"{style}, opacity=0.30"
                rows.append(line(merge(u[begin:stop], v[begin:stop]), shown))
                begin = i
        return rows

    def at(curve: Curve, arc: float, start: float) -> Point:
        u, v, _ = project(curve, np.array([arc]), start)
        return float(u[0]), float(v[0])

    def arc_of(curve: Curve, length: float) -> float:
        low, high = -20.0, 20.0
        for _ in range(60):
            mid = 0.5 * (low + high)
            low, high = (mid, high) if way(curve, mid) < length else (low, mid)
        return 0.5 * (low + high)

    thin1, thin2 = "colNavy, line width=0.5pt", "colVermilion, line width=0.5pt, densely dashed"
    pieces = drawn(one, here[0] - 0.55 * PI, other[0] + 0.12 * PI, 0.0, thin1)
    pieces += drawn(
        two,
        here[1] - 0.75 * PI,
        other[1] + 0.12 * PI if other[1] > here[1] else here[1] + 0.9 * PI,
        offset,
        thin2,
    )
    pieces += drawn(one, *ends1, 0.0, "colNavy, line width=1.6pt")
    pieces += drawn(two, *ends2, offset, "colVermilion, line width=1.6pt, densely dashed")
    tilt = np.linspace(0.0, 2.0 * PI, 181)
    # Outline of an ellipsoid of revolution seen from the latitude view[1]
    height = math.hypot((1.0 - f) * math.cos(view[1]), math.sin(view[1]))
    outline = merge(np.cos(tilt), height * np.sin(tilt))
    equator = np.linspace(-0.5 * PI, 0.5 * PI, 91)
    front = merge(np.sin(equator), -np.cos(equator) * math.sin(view[1]))
    mid1 = arc_of(one, zero1 + middle[0] * unit)
    mid2 = arc_of(two, zero2 + middle[1] * unit)
    globe = "\n".join(
        [
            line(outline, "black!60, line width=0.7pt"),
            line(front, "black!35, line width=0.5pt"),
            *pieces,
            dot(at(one, here[0], 0.0), "$Q$", "north east"),
            dot(at(one, other[0], 0.0), "$R$", "north west", "fill=white, draw=black"),
            dot(at(one, mid1, 0.0), "$M_1$", "north west", "colNavy, fill=colNavy"),
            dot(at(two, mid2, offset), "$M_2$", "north west", "colVermilion, fill=colVermilion"),
        ]
    )

    def diamond(center: Point, radius: float) -> list[Point]:
        x, y = center
        return [(x + radius, y), (x, y + radius), (x - radius, y), (x, y - radius), (x + radius, y)]

    marks = "\n".join(
        f"    \\draw[black, fill=white, line width=0.6pt] (axis cs:{x:.4f},{y:.4f}) "
        "circle[radius=1.7pt];"
        for x, y in others
    )
    box = [(rect1[0], rect2[0]), (rect1[1], rect2[0]), (rect1[1], rect2[1]), (rect1[0], rect2[1])]
    plane = "\n".join(
        [
            line(diamond((0.0, 0.0), free), "black!55, line width=0.7pt, dashed"),
            line(diamond(middle, near), "draw=colSky, fill=colSky!25, line width=0.6pt"),
            line([*box, box[0]], "colTeal, line width=1.0pt"),
            marks,
            dot((0.0, 0.0), "$Q$", "north east"),
            dot(middle, "$M$", "west", "colTeal, fill=colTeal"),
            "    \\node[font=\\scriptsize, black!75] at (axis cs:0.05,-0.82) {no other crossing};",
            f"    \\node[anchor=north west, font=\\footnotesize, inner sep=3pt] "
            f"at (axis cs:{closest[0]:.4f},{closest[1]:.4f}) {{$R$}};",
        ]
    )
    return (
        _COMMON_PREAMBLE
        + START
        + rf"""  \begin{{axis}}[
    name=globe, hide axis, scale only axis, width=6.6cm, height=6.6cm,
    xmin=-1.12, xmax=1.12, ymin=-1.12, ymax=1.12,
  ]
{globe}
  \end{{axis}}
  \begin{{axis}}[
    name=plane, journal axis, scale only axis, width=6.6cm, height=6.6cm,
    at={{($(globe.south east)+(1.5cm,0)$)}}, anchor=south west,
    xmin=-3, xmax=3, ymin=-3, ymax=3, xtick={{-3,...,3}}, ytick={{-3,...,3}},
    xlabel={{$s_1 / (\pi b)$}}, ylabel={{$s_2 / (\pi b)$}}, ylabel shift=-3pt, axis on top,
  ]
{plane}
  \end{{axis}}
  \node[anchor=base, font=\small] at ($(globe.north)+(0,7pt)$)
    {{(a) Two segments and their geodesics}};
  \node[anchor=base, font=\small] at ($(plane.north)+(0,7pt)$)
    {{(b) All crossings in the plane of the lengths}};
"""
        + END
    )


# ---------------------------------------------------------------------------
# Figure 2: the proof for oblate ellipsoids
# ---------------------------------------------------------------------------

PROOF = {"f": 0.4, "lat": 20.0, "azimuths": (155.0, 45.0)}
"""A strongly flattened ellipsoid, the reduced latitude of ``Q``, and both azimuths there."""


def degrees(x: Array) -> Array:
    value: Array = np.degrees(x)
    return value


class Track:
    """A geodesic to the east from the longitude 0, in reduced latitudes and longitudes."""

    def __init__(self, f: float, lat: float, azi: float) -> None:
        beta, alpha = math.radians(lat), math.radians(azi)
        self.curve = Curve(np.array([math.cos(beta) * math.sin(alpha)]), f)
        rise = math.asin(math.sin(beta) / float(self.curve.c0[0]))
        self.start = rise if azi <= 90.0 else PI - rise
        self.zero = float(self.curve.position(np.array([self.start]))[0][0])

    def points(self, low: float, high: float, count: int = 161) -> tuple[Array, Array]:
        """Longitudes and reduced latitudes in degrees for arcs from the start."""
        arcs = self.start + np.linspace(low, high, count)
        curve = Curve(np.full(count, self.curve.s0[0]), 1.0 - math.sqrt(1.0 - self.curve.e2))
        lon = curve.position(arcs)[0] - self.zero
        return degrees(lon), degrees(np.arcsin(np.clip(curve.c0 * np.sin(arcs), -1.0, 1.0)))

    def at(self, arc: float) -> Point:
        lon, lat = self.points(arc, arc, 1)
        return float(lon[0]), float(lat[0])


def proof() -> str:
    """Two geodesics between ``Q`` and ``R`` with the same longitude, and half a revolution."""
    f, lat, azimuths = PROOF["f"], PROOF["lat"], PROOF["azimuths"]
    one, two = (Track(f, lat, azi) for azi in azimuths)  # type: ignore[arg-type, attr-defined]

    def beside_two(arc: float) -> float:
        """The arc where geodesic 1, on its way north, has the latitude of geodesic 2."""
        sine = math.sin(math.radians(two.at(arc)[1])) / float(one.curve.c0[0])
        return 2.0 * PI + math.asin(sine) - one.start

    # The longitude between both geodesics grows at equal latitudes (Lemma 1), from Z_2 to R
    low, high = PI, 2.0 * PI
    for _ in range(60):
        arc2 = 0.5 * (low + high)
        behind = two.at(arc2)[0] < one.at(beside_two(arc2))[0]
        low, high = (arc2, high) if behind else (low, arc2)
    arc1 = beside_two(arc2)
    r, z1, z2 = one.at(arc1), one.at(PI), two.at(PI)
    body = "\n".join(
        [
            line([(-12.0, lat), (170.0, lat)], "black!40, line width=0.5pt"),
            line([(-12.0, -lat), (170.0, -lat)], "black!40, line width=0.5pt"),
            line(merge(*one.points(0.0, arc1)), FIRST),
            line(merge(*one.points(arc1, PI)), "colNavy, line width=2.0pt"),
            line(merge(*two.points(0.0, PI)), SECOND),
            line(merge(*two.points(PI, arc2)), "colVermilion, line width=2.0pt"),
            dot((0.0, float(lat)), "$Q$", "south east"),  # type: ignore[arg-type]
            dot(r, "$R$", "north"),
            dot(z2, "$Z_2$", "north east"),
            dot(z1, "$Z_1$", "south west"),
            "    \\node[anchor=north west, font=\\footnotesize, colNavy] "
            f"at (axis cs:{one.at(0.30 * PI)[0] + 3.0:.2f},{one.at(0.30 * PI)[1] + 3.0:.2f}) "
            "{geodesic 1};",
            "    \\node[anchor=north, font=\\footnotesize, colVermilion] "
            f"at (axis cs:{two.at(0.4 * PI)[0]:.2f},{two.at(0.4 * PI)[1] - 1.5:.2f}) "
            "{geodesic 2};",
        ]
    )
    return (
        _COMMON_PREAMBLE
        + START
        + rf"""  \begin{{axis}}[
    journal axis, scale only axis, width=11.2cm, height=5.6cm,
    xmin=-12, xmax=170, ymin=-78, ymax=52,
    xtick={{0,30,...,150}}, xticklabel={{$\pgfmathprintnumber{{\tick}}^\circ$}},
    ytick={{-{lat},0,{lat}}}, yticklabels={{$-\beta_Q$,$0$,$\beta_Q$}},
    xlabel={{Longitude from $Q$}}, ylabel={{Reduced latitude}},
  ]
{body}
  \end{{axis}}
"""
        + END
    )


# ---------------------------------------------------------------------------
# Figure 5: the proof for surfaces of positive curvature
# ---------------------------------------------------------------------------

HINGES = {"ratio": 1.5, "lat": 28.0, "azimuths": (105.0, 150.0)}
"""The ratio b/a, the reduced latitude of ``Q``, and the azimuths of both geodesics. The first one
is counted to the west."""
SIDE = 1.3
"""The length from ``X_1`` to ``R``, divided by the polar semi-axis."""


def hinges() -> str:
    """Two geodesics between ``Q`` and ``R`` on a map of all longitudes, and their cut points."""
    ratio, lat = HINGES["ratio"], HINGES["lat"]
    beta = math.radians(lat)  # type: ignore[arg-type]

    def bundle(azi: float) -> Prolate:
        return Prolate(np.array([beta]), np.array([math.radians(azi)]), ratio)  # type: ignore[arg-type]

    def place(curve: Prolate, turn: float, west: bool = False) -> Point:
        arc = curve.at(np.array([turn]))
        lon = math.degrees(turn)
        return 360.0 - lon if west else lon, math.degrees(float(curve.lat(arc)[0]))

    def track(curve: Prolate, low: float, high: float, west: bool = False) -> list[Point]:
        return [place(curve, float(t), west) for t in np.linspace(low, high, 121)]

    one, two = (bundle(azi) for azi in HINGES["azimuths"])  # type: ignore[attr-defined]
    ahead = place(two, PI)[1] > place(one, PI)[1]
    low, high = 0.0, PI
    for _ in range(60):
        back = 0.5 * (low + high)
        same = (place(two, PI + back)[1] > place(one, PI - back)[1]) == ahead
        low, high = (back, high) if same else (low, back)
    r, z1, z2 = place(two, PI + back), place(one, PI, True), place(two, PI)

    def behind(curve: Prolate, turn: float, length: float) -> float:
        """The change of longitude where the way to the given place still has this length."""
        end = float(curve.way(curve.at(np.array([turn])))[0]) - length
        low, high = 0.0, turn
        for _ in range(60):
            middle = 0.5 * (low + high)
            before = float(curve.way(curve.at(np.array([middle])))[0]) < end
            low, high = (middle, high) if before else (low, middle)
        return low

    def shortest(start: Point, end: Point) -> list[Point]:
        """The shortest path to a point in the west, less than half a turn away."""
        turn = math.radians(start[0] - end[0])

        def path(azi: float) -> Prolate:
            return Prolate(np.array([math.radians(start[1])]), np.array([azi]), ratio)  # type: ignore[arg-type]

        low, high = 1e-9, PI - 1e-9
        for _ in range(60):
            azi = 0.5 * (low + high)
            low, high = (azi, high) if place(path(azi), turn)[1] > end[1] else (low, azi)
        points = track(path(azi), 1e-6, turn)
        return [(start[0] - x, y) for x, y in points]

    # The ends of both hinges
    p1 = place(one, behind(one, PI - back, SIDE * ratio), True)  # type: ignore[operator]
    p2 = place(two, behind(two, PI + back, (PI - SIDE) * ratio))  # type: ignore[operator]
    dotted = "black, line width=0.8pt, dotted"
    # The angle in R, between both ways to the opposite meridian
    near = math.radians(25.0)
    side1, side2 = place(one, PI - back + near, True), place(two, PI + back - near)
    middle1, middle2 = place(one, PI - 0.55 * back, True), place(two, PI + 0.5 * back)
    names = [
        (place(one, 0.4 * PI, True), "south east", "colNavy", "geodesic 1"),
        (place(two, 0.13 * PI), "south west", "colVermilion", "geodesic 2"),
        (middle1, "south", "colNavy", "$v$"),
        (middle2, "north west", "colVermilion", "$u$"),
    ]
    body = "\n".join(
        [
            "    \\draw[black!45, line width=0.6pt, densely dotted] "
            "(axis cs:180,-90) -- (axis cs:180,90);",
            "    \\node[anchor=west, font=\\footnotesize, inner sep=4pt] "
            "at (axis cs:180,74) {opposite meridian};",
            line(track(one, 1e-6, PI, True), FIRST),
            line(track(two, 1e-6, PI + back), SECOND),
            line(track(one, PI - back, PI, True), "colNavy, line width=2.4pt"),
            line(track(two, PI, PI + back), "colVermilion, line width=2.4pt"),
            line(shortest(p1, z2), dotted),
            line(shortest(z1, p2), dotted),
            f"    \\draw[line width=0.6pt] (axis cs:{side1[0]:.2f},{side1[1]:.2f}) "
            f"to[bend right=28] node[left, font=\\footnotesize, inner sep=2pt] {{$\\chi$}} "
            f"(axis cs:{side2[0]:.2f},{side2[1]:.2f});",
            dot((0.0, float(lat)), "$Q$", "south west"),  # type: ignore[arg-type]
            dot((360.0, float(lat)), "$Q$", "south east"),  # type: ignore[arg-type]
            dot(r, "$R$", "north west"),
            dot(z1, "$Z_1$", "south east"),
            dot(z2, "$Z_2$", "north east"),
            dot(p1, "$X_1$", "south"),
            dot(p2, "$X_2$", "north east"),
            *(
                f"    \\node[anchor={anchor}, font=\\footnotesize, {color}, inner sep=4pt] "
                f"at (axis cs:{at[0]:.2f},{at[1]:.2f}) {{{name}}};"
                for at, anchor, color, name in names
            ),
        ]
    )
    return (
        _COMMON_PREAMBLE
        + START
        + rf"""  \begin{{axis}}[
    journal axis, scale only axis, width=12.4cm, height=5.6cm, clip=false,
    xmin=0, xmax=360, ymin=-90, ymax=90,
    xtick={{0,60,...,360}}, xticklabel={{$\pgfmathprintnumber{{\tick}}^\circ$}},
    ytick={{-90,-45,0,45,90}}, yticklabel={{$\pgfmathprintnumber{{\tick}}^\circ$}},
    xlabel={{Longitude from $Q$}}, ylabel={{Reduced latitude}}, ylabel shift=2pt,
  ]
{body}
  \end{{axis}}
"""
        + END
    )


# ---------------------------------------------------------------------------
# Figure 3: geodesic 2 turns about Q
# ---------------------------------------------------------------------------

TURNING = {"ratio": 1.6, "lat": 10.0, "azimuth": 80.0, "last": 50.0, "between": (70.0, 60.0)}
"""The ratio b/a, the reduced latitude of ``Q``, the azimuth of geodesic 1, counted to the west, the
last azimuth of geodesic 2, and the azimuths between its first and its last position."""


def turning() -> str:
    """Geodesic 2 turns from the mirror image of geodesic 1 into its place, and the excess grows."""
    ratio, lat = float(TURNING["ratio"]), float(TURNING["lat"])  # type: ignore[arg-type]
    first, last = float(TURNING["azimuth"]), float(TURNING["last"])  # type: ignore[arg-type]

    def bundle(azi: float) -> Prolate:
        return Prolate(np.array([math.radians(lat)]), np.array([math.radians(azi)]), ratio)

    def height(curve: Prolate, turn: float) -> float:
        return math.degrees(float(curve.lat(curve.at(np.array([turn])))[0]))

    def way(curve: Prolate, turn: float) -> float:
        return float(curve.way(curve.at(np.array([turn])))[0])

    def track(curve: Prolate, high: float, west: bool = False) -> list[Point]:
        points = [(math.degrees(t), height(curve, float(t))) for t in np.linspace(1e-6, high, 121)]
        return [(360.0 - x, y) for x, y in points] if west else points

    one = bundle(first)

    def crossing(azi: float) -> tuple[float, float]:
        """How far the crossing lies behind the opposite meridian, and the excess."""
        two, low, high = bundle(azi), 0.0, PI
        if azi == first:
            return 0.0, 0.0
        for _ in range(60):
            back = 0.5 * (low + high)
            before = height(two, PI + back) > height(one, PI - back)
            low, high = (back, high) if before else (low, back)
        return back, way(one, PI - back) + way(two, PI + back) - way(one, PI) - way(two, PI)

    def at(azi: float) -> Point:
        back = crossing(azi)[0]
        return 180.0 + math.degrees(back), height(one, PI - back)

    between = tuple(TURNING["between"])  # type: ignore[arg-type]
    back = crossing(last)[0]
    two = bundle(last)
    thin = "colVermilion!60, line width=0.55pt, dash pattern=on 3pt off 1.6pt"
    small = "fill=white, draw=black, line width=0.6pt"
    turns = np.linspace(first, last, 25)
    names = [
        ((290.0, height(one, math.radians(70.0))), "north", "colNavy", "geodesic 1"),
        ((112.0, height(two, math.radians(112.0))), "south", "colVermilion", "geodesic 2"),
    ]
    body = "\n".join(
        [
            "    \\draw[black!45, line width=0.6pt, densely dotted] "
            "(axis cs:180,-30) -- (axis cs:180,60);",
            "    \\node[anchor=south west, font=\\footnotesize, inner sep=4pt] "
            "at (axis cs:180,-30) {opposite meridian};",
            *(line(track(bundle(a), PI + crossing(a)[0]), thin) for a in (first, *between)),
            line(track(one, PI, True), FIRST),
            line(track(two, PI + back), SECOND),
            dot((0.0, lat), "$Q$", "north west"),
            dot((360.0, lat), "$Q$", "south east"),
            *(dot(at(a), "", "south", small) for a in between),
            dot(at(first), "$Z_1$", "north east"),
            dot((180.0, height(two, PI)), "$Z_2$", "south west"),
            dot(at(last), "$R$", "south west"),
            *(
                f"    \\node[anchor={anchor}, font=\\footnotesize, {color}, inner sep=4pt] "
                f"at (axis cs:{x:.2f},{y:.2f}) {{{name}}};"
                for (x, y), anchor, color, name in names
            ),
        ]
    )
    growth = "\n".join(
        [
            line([(first - float(a), crossing(float(a))[1]) for a in turns], FIRST),
            *(dot((first - a, crossing(a)[1]), "", "south", small) for a in between),
            dot((0.0, 0.0), "", "south"),
            dot((first - last, crossing(last)[1]), "", "south"),
        ]
    )
    return (
        _COMMON_PREAMBLE
        + START
        + rf"""  \begin{{axis}}[
    journal axis, scale only axis, width=8.7cm, height=4.2cm, clip=false,
    title={{(a)}}, title style={{at={{(0,1)}}, anchor=south west, font=\footnotesize}},
    xmin=0, xmax=360, ymin=-30, ymax=60,
    xtick={{0,90,...,360}}, xticklabel={{$\pgfmathprintnumber{{\tick}}^\circ$}},
    ytick={{-30,0,30,60}}, yticklabel={{$\pgfmathprintnumber{{\tick}}^\circ$}},
    xlabel={{Longitude from $Q$}}, ylabel={{Reduced latitude}}, ylabel shift=2pt,
  ]
{body}
  \end{{axis}}
  \begin{{axis}}[
    journal axis, scale only axis, width=3.7cm, height=4.2cm, xshift=10.9cm, clip=false,
    title={{(b)}}, title style={{at={{(0,1)}}, anchor=south west, font=\footnotesize}},
    xmin=0, xmax=32, ymin=0, ymax=0.12,
    xtick={{0,10,20,30}}, xticklabel={{$\pgfmathprintnumber{{\tick}}^\circ$}},
    ytick={{0,0.05,0.1}}, yticklabel style={{/pgf/number format/fixed}},
    xlabel={{Angle of the turn}}, ylabel={{Excess$\,/\,a$}}, ylabel shift=1pt,
  ]
{growth}
  \end{{axis}}
"""
        + END
    )


# ---------------------------------------------------------------------------
# Figure 4: the curvature of the circles along many geodesics
# ---------------------------------------------------------------------------

CIRCLES = {"ratio": 2.0, "highest": 2.0}


def circles() -> str:
    """The curvature of the circles around ``Q`` along many geodesics, for ``b = 2a``.

    The values are multiplied by ``S``. The curve of the equator is ``cot(lambda / 2) / 2``."""
    highest = CIRCLES["highest"]
    starts, azimuths = (
        np.radians([-75, -50, -25, 0, 25, 50, 75]),
        np.radians([8, 35, 62, 89, 118, 150]),
    )
    lat, azi = (v.ravel() for v in np.meshgrid(starts, azimuths))
    turn = np.radians(np.concatenate([10.0 ** np.linspace(-1.0, 0.9, 60), np.arange(8.5, 357.0)]))
    body = [
        r"    \fill[black!7] (axis cs:180,-2) rectangle (axis cs:360,2);",
        r"    \draw[black!55, line width=0.5pt] (axis cs:0,0) -- (axis cs:360,0);",
    ]
    for one, two in zip(lat, azi, strict=True):
        field = Field(np.full(turn.size, one), np.full(turn.size, two), CIRCLES["ratio"])
        apart, change = field.neighbors(field.at(turn))
        # Up to the first conjugate point, where the value tends to minus infinity
        last = int(np.argmax(np.append(apart, -1.0) <= 0.0))
        value = field.s0[:last] * change[:last] / apart[:last]
        inside = np.abs(value) <= highest
        if np.any(value - 0.5 / np.tan(0.5 * turn[:last]) > 1e-9):
            raise RuntimeError("a geodesic is worse than the equator")
        track = merge(degrees(turn[:last][inside]), value[inside])
        body.append(line(track[::3] + track[-1:], "colNavy!65, line width=0.35pt", ".3f"))
    low = 2.0 * math.atan(1.0 / (2.0 * highest))
    grid = np.linspace(low, 2.0 * PI - low, 181)
    body.append(line(merge(degrees(grid), 0.5 / np.tan(0.5 * grid)), "black, line width=1.3pt"))
    body += [
        r"    \node[anchor=south west, font=\footnotesize, inner sep=2pt] at (axis cs:44,1.2)"
        r" {equator};",
        r"    \node[anchor=north, font=\footnotesize] at (axis cs:90,-1.62)"
        r" {before the cut point};",
        r"    \node[anchor=north, font=\footnotesize] at (axis cs:270,1.92)"
        r" {behind the cut point};",
    ]
    return (
        _COMMON_PREAMBLE
        + START
        + rf"""  \begin{{axis}}[
    journal axis, scale only axis, width=9.6cm, height=5.0cm, axis on top,
    xmin=0, xmax=360, ymin=-2, ymax=2,
    xtick={{0,60,...,360}}, xticklabel={{$\pgfmathprintnumber{{\tick}}^\circ$}},
    ytick={{-2,-1,0,1,2}},
    xlabel={{Change of longitude $\lambda$}}, ylabel={{$a S\,\kappa$}},
  ]
{chr(10).join(body)}
  \end{{axis}}
"""
        + END
    )


# ---------------------------------------------------------------------------
# Figure 7: the scaled excess, and where the theorem ends, in the appendix
# ---------------------------------------------------------------------------


def limit(data: dict[str, Any]) -> str:
    """The smallest scaled excess of random pairs, and its value close to the equator."""
    rows = data["limit"]["limit"]
    measured = [(row["ratio"], row["smallest"]) for row in rows]
    steep = [(row["ratio"], row["smallest close to a meridian"]) for row in rows]
    steep = [(x, y) for x, y in steep if y < 2.1]
    x = np.linspace(1.146, 2.31, 118)
    equator = merge(x, -1.0 / (x * np.tan(PI / x)))
    body = "\n".join(
        [
            "    \\fill[colSky!24] (axis cs:1,-0.3) rectangle (axis cs:2,2.1);",
            "    \\fill[black!11] (axis cs:2,-0.3) rectangle (axis cs:2.35,2.1);",
            "    \\draw[black!55, line width=0.5pt] (axis cs:1,0) -- (axis cs:2.35,0);",
            f"    \\addplot[black, line width=0.8pt] coordinates "
            f"{{{_pgf_coords(equator, '.4f', '.5f')}}};",
            "    \\addplot[only marks, mark=o, mark size=1.9pt, "
            "mark options={colNavy, line width=0.8pt}] coordinates "
            f"{{{_pgf_coords(measured, '.2f', '.5f')}}};",
            "    \\addplot[only marks, mark=triangle, mark size=2.2pt, "
            "mark options={colVermilion, line width=0.8pt}] coordinates "
            f"{{{_pgf_coords(steep, '.2f', '.5f')}}};",
            r"    \legend{limit at the equator, random pairs, one geodesic close to a meridian}",
            r"    \node[font=\footnotesize, align=center] at (axis cs:1.3,0.42) {true};",
            r"    \node[font=\footnotesize, align=center] at (axis cs:2.175,0.42) {false};",
        ]
    )
    return (
        _COMMON_PREAMBLE
        + START
        + rf"""  \begin{{axis}}[
    journal axis, scale only axis, width=9.6cm, height=5.0cm,
    xmin=1, xmax=2.35, ymin=-0.3, ymax=2.1, axis on top,
    xtick={{1,1.25,1.5,1.75,2,2.25}}, ytick={{0,0.5,1,1.5,2}},
    xlabel={{Ratio $b/a$ of the semi-axes}}, ylabel={{Scaled excess $\mathcal{{E}}$}},
    legend style={{at={{(0.98,0.96)}}, anchor=north east}},
  ]
{body}
  \end{{axis}}
"""
        + END
    )


# ---------------------------------------------------------------------------
# Figure 6: which passes cross
# ---------------------------------------------------------------------------

PASSES = {"f": 0.3, "s1": 0.45, "s2": 0.85}


def passes() -> str:
    """Two passes through the northern hemisphere whose ends interlace or do not."""
    f = PASSES["f"]

    def one_pass(s0: float) -> tuple[list[Point], float]:
        arcs = np.linspace(0.0, PI, 121)
        curve = Curve(np.full(arcs.shape, s0), f)
        lon = curve.position(arcs)[0]
        track = merge(degrees(lon), degrees(np.arcsin(curve.c0 * np.sin(arcs))))
        return track, math.degrees(float(lon[-1]))

    (track1, p1), (track2, p2) = one_pass(PASSES["s1"]), one_pass(PASSES["s2"])
    panels = [
        ("(a) $360^\\circ - P_2 \\le x$", -0.45 * p2),
        ("(b) $x < P_1 - P_2$", 0.5 * (p1 - p2)),
        ("(c) $P_1 - P_2 \\le x < P_1$", 0.62 * p1),
    ]
    out = []
    for i, (title, x) in enumerate(panels):
        second = [(u + x, v) for u, v in track2]
        north1 = np.interp(np.linspace(0.0, p1, 2001), *zip(*track1, strict=True))
        grid = np.linspace(0.0, p1, 2001)
        north2 = np.interp(grid, *zip(*second, strict=True), left=-1.0, right=-1.0)
        change = np.flatnonzero((north1[1:] > north2[1:]) != (north1[:-1] > north2[:-1]))
        change = change[(grid[change] > 1.0) & (grid[change] < p1 - 1.0) & (north2[change] > 1.0)]
        body = [
            "    \\draw[black!55, line width=0.5pt] (axis cs:-110,0) -- (axis cs:300,0);",
            line(track1, FIRST),
            line(second, SECOND),
            *(
                f"    \\draw[black, fill=white, line width=0.7pt] "
                f"(axis cs:{grid[k]:.2f},{north1[k]:.2f}) circle[radius=2.2pt];"
                for k in change
            ),
        ]
        for u, v in ((0.0, "0"), (p1, "P_1")):
            body.append(
                f"    \\node[anchor=north, font=\\scriptsize, colNavy, inner sep=2.5pt] "
                f"at (axis cs:{u:.2f},0) {{${v}$}};"
            )
        body.append(
            f"    \\draw[fill=colVermilion, draw=colVermilion] (axis cs:{x:.2f},0) "
            "circle[radius=1.5pt];"
        )
        options = [
            f"name=p{i}, title={{{title}}}, title style={{font=\\small}}",
            "journal axis, scale only axis, width=4.5cm, height=3.0cm, axis x line=none",
            "xmin=-85, xmax=265, ymin=-14, ymax=70, axis y line=none, clip=false",
        ]
        if i:
            options.append(f"at={{($(p{i - 1}.south east)+(0.45cm,0)$)}}, anchor=south west")
        out.append(
            "  \\begin{axis}[\n    "
            + ",\n    ".join(options)
            + ",\n  ]\n"
            + "\n".join(body)
            + "\n  \\end{axis}\n"
        )
    return _COMMON_PREAMBLE + START + "".join(out) + END


# ---------------------------------------------------------------------------
# Numbers and tables
# ---------------------------------------------------------------------------

STEEP_PAIRS = "pairs close to a meridian"
LEAD = "smallest lead of the crossing at the midpoints"
WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
WRONG = (
    "side of the return",
    "comparison 1",
    "comparison 2",
    "turning",
    "not in the south",
    "bound 1",
    "bound 2",
    "sums that are positive",
    "first variation",
)
"""Numbers of places that contradict a step of the proof for prolate ellipsoids."""
CROSSINGS = 25
"""Crossings of each pair in the test of the theorems."""
UNITS = {"avx512": "AVX-512", "avx2": "AVX2", "avx2+fma": "AVX2", "neon": "NEON"}
LABELS = {
    "closest crossing": "Closest crossing",
    "geodesic_intersect": "Closest crossing",
    "segments": "Two segments",
    "geodesic_segment_intersect": "Two segments",
    "all crossings": "All crossings",
}


def table(name: str, columns: str, head: list[str], rows: list[str]) -> None:
    lines = [rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule", *head, r"\midrule"]
    lines += [*rows, r"\bottomrule", r"\end{tabular}"]
    path = GENERATED / f"two_geodesics_{name}.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def error(x: float) -> str:
    """Two digits below 10, and otherwise whole numbers with separators."""
    if x < 0.0005:
        return "$<$ 0.001"
    if x < 0.05:
        return f"{x:.3f}"
    return short(x) if x < 1000.0 else whole(round(x))


def grouped(rows: list[dict[str, Any]], cells: Any) -> list[str]:
    """Rows of a table. The name of a problem stands only in its first row."""
    out, last = [], ""
    for row in rows:
        label = LABELS[row["problem"]]
        first = label if label != last else ""
        out.append(f"{first} & {row['kind']} & " + " & ".join(cells(row)) + r" \\")
        last = label
    return out


def write_numbers(data: dict[str, Any]) -> None:
    """Macros and tables for the paper."""
    theorems, limit = data["theorems"], data["limit"]
    example, crossings = limit["counterexample"], data["crossings"]
    ways = [r for r in data["times"] if "within" in r]
    problems = [r for r in data["times"] if "within" not in r]
    # The text says that all tests agree
    if any(r["smallest distance"] < 1.0 - 1e-9 or r[LEAD] <= 0.0 for r in theorems):
        raise RuntimeError("a test contradicts the theorem on the distance")
    if any(r["violations"] for r in limit["limit"] if r["ratio"] <= 2.0):
        raise RuntimeError("a random pair contradicts the conjecture")
    if any(r["missing"] or r.get("additional", 0) for r in crossings):
        raise RuntimeError("the comparison with GeographicLib has found a difference")
    check = json.loads(CHECK_PATH.read_text(encoding="utf-8"))["rows"]
    if any(r["missing"] or r["wrong"] for r in check):
        raise RuntimeError("the second program has found a difference")
    if any(len(set(r["crossings"].values())) > 1 for r in ways):
        raise RuntimeError("the times belong to different lists")
    if any(r["longest violation"] >= 1.0 for r in limit["limit"]):
        raise RuntimeError("a random pair contradicts the theorem for other surfaces")
    if any(r["Gamma"] > 1.0 for r in theorems if r["flattening"] >= 0.0):
        raise RuntimeError("a random pair contradicts the bound for small angles")
    # The geodesics close to the equator are the worst case from 1.2 to 2
    for row in limit["limit"]:
        smallest = min(row["smallest"], row["smallest close to a meridian"])
        low = row["equator"] - (1e-9 if row["ratio"] >= 1.2 else 0.005 * row["equator"])
        near = low <= row["smallest"] <= row["equator"] + 0.001
        if not near or (smallest < low and row["ratio"] <= 2.0):
            raise RuntimeError("the smallest value is not the limit at the equator")
    # The steps of the proof hold up to the ratio 2
    for row in limit["steps"]:
        wrong = sum(row[name] for name in WRONG)
        good = wrong == 0 and row["largest sum"] <= 0.0
        if row["shortest path missing"] or good != (row["ratio"] <= 2.0):
            raise RuntimeError("a random geodesic contradicts a step of the proof")
    if min(limit["passages"].values()) < -1e-9:
        raise RuntimeError("an inequality for the way through a cap is wrong")

    sixty = next(r for r in ways if r["within"] == 6e7)["ns"]
    machine, first = data["machine"], problems[0]["ns"]
    computer = machine["processor"].replace("(R)", "").replace("(TM)", "")
    double = next(r for r in limit["limit"] if r["ratio"] == 2.0)
    compared_ways = sum(int(r["pairs"]) for r in theorems) * CROSSINGS * (CROSSINGS - 1)
    lengths: tuple[float, float] = EXAMPLE["lengths"]  # type: ignore[assignment]
    # AVX2 in place of AVX-512
    slower = [
        other["ns"][name] / row["ns"][name]
        for row, other in zip(data["times"], data.get("times with AVX2") or [], strict=False)
        for name in row["ns"]
        if name.startswith("dromic")
    ]
    # A small angle needs another start
    again = max(row["ns"][name] / first[name] for row in problems[1:2] for name in first)
    earth = next(r["Gamma"] for r in theorems if 0.0 < r["flattening"] < 0.01)
    half = [r for r in crossings if r["kind"] == SEGMENTS[2]]
    measured = data["errors"] + data["errors of segments"]
    macros = {
        "tgList": f"{sixty['dromic, single'] / 1000:.1f}",
        "tgListOther": f"{sixty['geographiclib'] / 1000:.0f}",
        "tgClosest": nanoseconds(first["dromic, batch"]),
        "tgClosestOne": nanoseconds(first["dromic, single"]),
        "tgClosestOther": nanoseconds(first["geographiclib"]),
        "tgSlower": f"{again:.1f}",
        "tgSlowerUnit": f"{max(slower, default=1.0):.1f}",
        "tgGamma": f"{math.floor(1000 * earth) / 1000:.3f}",
        "tgLimitPairs": whole(
            min(min(r["pairs"], r[STEEP_PAIRS]) for r in limit["limit"]) // 1000 * 1000
        ),
        "tgSteep": f"{math.floor(100 * double['smallest close to a meridian']) / 100:.2f}",
        "tgRatios": str(len(limit["limit"])),
        "tgRatioFirst": f"{limit['limit'][0]['ratio']:g}",
        "tgRatioLast": f"{limit['limit'][-1]['ratio']:g}",
        "tgStepRatios": WORDS[sum(r["ratio"] <= 2.0 for r in limit["steps"])],
        "tgStepPairs": whole(
            sum(int(r["pairs"]) for r in limit["steps"] if r["ratio"] <= 2.0) // 1000 * 1000
        ),
        "tgStepBeyond": f"{STEPS[-1]:g}",
        "tgCutRatio": f"{math.floor(100 * limit['smallest']['largest ratio']) / 100:.2f}",
        "tgExampleOne": f"{lengths[0]:.2f}",
        "tgExampleTwo": f"{lengths[1]:.2f}",
        "tgExampleStart": f"{example['start']:.3f}",
        "tgExampleOther": f"{example['other']:.3f}",
        "tgExampleLat": f"{example['latitude']:.2f}",
        "tgExampleLon": f"{example['longitude']:.2f}",
        "tgTheoremPairs": whole(min(int(r["pairs"]) for r in theorems)),
        "tgComparisons": f"{compared_ways / 1e6:.0f}~million",
        "tgParallel": str(sum(r.get("same geodesic", 0) for r in crossings)),
        "tgTies": str(sum(r.get("another one with the same distance", 0) for r in crossings)),
        "tgDifference": str(
            math.ceil(max(r["largest difference"] for r in crossings if r["problem"] != "segments"))
        ),
        "tgGap": str(math.ceil(max(r["largest gap"] for r in crossings))),
        "tgSegmentDifference": str(math.ceil(max(r["largest difference"] for r in half) / 1000)),
        "tgLargestError": str(math.ceil(max(max(r["dromic"]) for r in measured))),
        "tgWorstError": str(math.ceil(max(data["largest differences"]["dromic"]))),
        "tgWorstPairs": str(len(data["largest differences"]["dromic"])),
        "tgEnds": str(math.ceil(data["largest differences"]["ends"])),
        "tgRounding": f"{np.median(data['largest differences']['rounding']) / 1000:.1f}",
        "tgOtherWorst": f"{np.median(data['largest differences']['geographiclib']) / 1000:.1f}",
        "tgErrorPairs": whole(min(r["pairs"] for r in data["errors"])),
        "tgCheckPairs": whole(sum(int(r["pairs"]) for r in check)),
        "tgCheckCrossings": whole(sum(int(r["crossings"]) for r in check)),
        "tgVersion": str(data["version"]),
        "tgProcessor": " ".join(computer.split()),
        "tgUnit": UNITS.get(machine["vector_unit"], "no vector unit"),
        "tgGcc": ".".join(machine["c++"].split()[-1].split(".")[:2]),
        "tgRust": ".".join(machine["rust"].split()[1].split(".")[:2]),
    }
    lines = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in macros.items()]
    path = GENERATED / "two_geodesics_numbers.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def compared(row: dict[str, Any]) -> list[str]:
        count = row.get("crossings", row["pairs"])
        wrong = row.get("additional", 0) + row.get("farther than in GeographicLib", 0)
        lost = row["missing"] + row.get("closer than in GeographicLib", 0)
        lost += row.get("same geodesic", 0)
        return [whole(row["pairs"]), whole(count), whole(lost), whole(wrong)]

    head = [r"Problem & Pairs of geodesics & pairs & crossings & missing & wrong \\"]
    table("compare", "llrrrr", head, grouped(crossings, compared))

    def spent(row: dict[str, Any]) -> list[str]:
        names = ("dromic, batch", "dromic, single", "geographiclib")
        return [nanoseconds(row["ns"][name]) for name in names]

    head = [
        r" & & \multicolumn{2}{c}{this paper (\texttt{dromic})} & \\",
        r"\cmidrule(lr){3-4}",
        r"Problem & Pairs of geodesics & batch & single & GeographicLib \\",
    ]
    rows = grouped(problems, spent)
    for i, row in enumerate(ways):
        first = "All crossings" if i == 0 else ""
        cells = [nanoseconds(row["ns"][name]) for name in ("dromic, single", "geographiclib")]
        rows.append(
            f"{first} & anywhere, up to {whole(round(row['within'] / 1000))}~km & -- & "
            + " & ".join(cells)
            + r" \\"
        )
    table("times", "llrrr", head, rows)

    rows = []
    parts = {"All crossings": data["errors"], "Two segments": data["errors of segments"]}
    for problem, part in parts.items():
        rows.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{problem}}}}} \\")
        for row in part:
            better = all(x < y for x, y in zip(row["dromic"], row["geographiclib"], strict=True))
            if not better:
                raise RuntimeError("the text says that the errors of this paper are smaller")
            cells = [whole(row["crossings"])]
            cells += [error(x) for name in ("dromic", "geographiclib") for x in row[name]]
            rows.append(rf"\quad {row['kind']} & " + " & ".join(cells) + r" \\")
    head = [
        r" & & \multicolumn{3}{c}{this paper (\texttt{dromic})}"
        r" & \multicolumn{3}{c}{GeographicLib} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Pairs & crossings" + r" & median & 99\,\% & largest" * 2 + r" \\",
    ]
    table("errors", "lrrrrrrr", head, rows)


def main() -> None:
    data = json.loads((PAPER / "two_geodesics.json").read_text(encoding="utf-8"))
    write_numbers(data)
    figures = {
        "lattice": lattice(),
        "proof": proof(),
        "turning": turning(),
        "circles": circles(),
        "hinges": hinges(),
        "limit": limit(data),
        "passes": passes(),
    }
    for name, source in figures.items():
        typeset(f"two_geodesics_{name}", source)


if __name__ == "__main__":
    main()
