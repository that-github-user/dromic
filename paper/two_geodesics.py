"""Crossings of two geodesics: tests of the theorems, and a comparison with GeographicLib.

The script contains the experiments of the paper ``paper/two_geodesics.tex``. It has five parts:

- ``theorems``: numerical tests of Theorems 24 to 27 (``docs/derivation.md``, Section 6.2.1) for
  random geodesics on ellipsoids with many flattenings. They use only the formulas of the text and
  never call the solver.
- ``limit``: ellipsoids that are longer from pole to pole than across the equator. The part tests
  each step of the proof of Theorem 27 for them, shows where the bound ends (Theorem 28), and
  computes a counterexample to the conjecture of Karney beyond this limit in 30-digit arithmetic.
- ``crossings``: closest crossings, crossings of segments, and all crossings within a given distance
  on WGS84, against the class ``Intersect`` of Karney's GeographicLib. Different crossings are at
  least 39,940 km apart by Theorem 27, so results within 1,000 km belong to the same one. Very small
  angles leave the place of a crossing that uncertain. The largest difference of the lengths is
  therefore multiplied by the sine of the angle.
- ``errors``: true errors of the crossings within a given distance and of the crossings of segments
  in 45-digit arithmetic. They are multiplied by the sine of the angle, because small angles enlarge
  every rounding error. For segments the exact geodesics lead through the given ends.
- ``times``: nanoseconds per problem on one core. Both libraries solve the problems one after the
  other in a compiled loop (``geographiclib_batch.cpp`` and ``single_calls``), and ``dromic`` also
  gets all problems at once. For all crossings of a pair both of them make the same list, the
  crossings with ``|s1| + |s2|`` up to a limit. If the computer has AVX-512, the part repeats all
  measurements with AVX2.

Two kinds of pairs are difficult: geodesics that are almost parallel, and geodesics that run close
to the equator or to a meridian. For segments there is another one, segments of almost half of the
circumference.

Run it with ``python paper/two_geodesics.py --flags="-march=native -I... -L... -lGeographicLib"``.
It needs a C++ compiler, a Rust compiler, ``mpmath``, and GeographicLib 2.3 or later, and it takes
about two hours on two cores. ``--parts theorems`` needs only NumPy, and ``--parts limit`` also
``mpmath``. It writes ``paper/two_geodesics.json``. ``--figures`` makes the figures, tables, and
numbers of the paper from this file.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

OUT_PATH = Path(__file__).resolve().parent / "two_geodesics.json"
SEED = 20261230
PI = np.pi
FLATTENINGS = (0.0, 1 / 298.257223563, 0.05, 0.2, 1 / 3, 0.6)
PROLATE = (-1 / 298.257223563, -0.05, -0.1, -0.25, -0.4, -0.5, -0.6, -0.7, -0.85, -1.0)
KINDS = ("anywhere", "almost parallel", "close to the equator or a meridian")
SEGMENTS = (
    "anywhere",
    "almost parallel",
    "almost half of the circumference",
    "close to the equator or a meridian",
)
WITHIN = 6e7
"""Largest sum of both lengths in meters for the lists of all crossings."""
SAME = 1e6
"""Results within this distance in meters belong to the same crossing."""
PARALLEL = 1e-12
"""``dromic`` treats geodesics with a smaller sine of the angle as the same one."""
Array = NDArray[np.float64]
Columns = tuple[Array, ...]


# ---------------------------------------------------------------------------
# Theorems. The equatorial radius is 1.
# ---------------------------------------------------------------------------


class Curve:
    """Geodesics to the east with ``sin(alpha_0) = s0``. Arcs count from a crossing of the equator
    to the north."""

    def __init__(self, s0: Array, f: float) -> None:
        x, weight = np.polynomial.legendre.leggauss(16 if abs(f) < 0.1 else 40)
        self.nodes, self.weight = 0.5 * (x + 1.0), 0.5 * weight
        self.s0, self.e2 = s0, f * (2.0 - f)
        self.c0 = np.sqrt((1.0 - s0) * (1.0 + s0))
        self.lost, self.length = self.integrals(np.full_like(s0, PI))

    def integrals(self, arc: Array) -> tuple[Array, Array]:
        """The longitude that is lost on the ellipsoid, and the length."""
        sin = np.sin(arc[..., None] * self.nodes)
        w = np.sqrt(1.0 - self.e2 * (1.0 - (self.c0[..., None] * sin) ** 2))
        lost: Array = self.e2 * self.s0 * arc * (self.weight / (1.0 + w)).sum(-1)
        length: Array = arc * (self.weight * w).sum(-1)
        return lost, length

    def on_sphere(self, arc: Array) -> Array:
        """The longitude on the sphere."""
        turns = np.round(arc / PI)
        rest = arc - PI * turns
        value: Array = PI * turns + np.arctan2(self.s0 * np.sin(rest), np.cos(rest))
        return value

    def position(self, arc: Array) -> tuple[Array, Array]:
        """The longitude on the ellipsoid, and the length."""
        passes = np.round(arc / PI)
        lost, length = self.integrals(arc - PI * passes)
        return self.on_sphere(arc) - lost - passes * self.lost, length + passes * self.length


def steepness(rng: np.random.Generator, n: int) -> tuple[Array, Array]:
    """``S_1 < S_2``, many of them close to each other, to 0, or to 1."""
    s2 = rng.uniform(0.0, 1.0, n)
    s2 = np.where(rng.random(n) < 0.3, 1.0 - 10.0 ** rng.uniform(-7.0, 0.0, n), s2)
    s1 = s2 * rng.uniform(0.0, 1.0, n)
    s1 = np.where(rng.random(n) < 0.4, s2 * (1.0 - 10.0 ** rng.uniform(-5.0, 0.0, n)), s1)
    s1 = np.where(rng.random(n) < 0.2, s2 * 10.0 ** rng.uniform(-4.0, 0.0, n), s1)
    return np.maximum(s1, 1e-6), np.maximum(s2, 2e-6)


def beside(one: Curve, two: Curve, branch: Array, arc: Array) -> Array:
    """The arc where the steeper geodesic has the latitude of the other one, on its half revolution
    ``branch`` between two vertices."""
    sin = np.clip(two.c0 * np.sin(arc) / one.c0, -1.0, 1.0)
    value: Array = PI * branch + np.where(branch % 2 == 0, 1.0, -1.0) * np.arcsin(sin)
    return value


def one_pass(s0: float, f: float) -> tuple[Array, Array, float]:
    """Many points of a pass through the northern hemisphere: longitudes and reduced latitudes. The
    third value is the longitude of the whole pass."""
    even = np.linspace(0.0, PI, 800)
    arc = np.sort(np.concatenate([even, np.arctan2(np.sin(even), s0 * np.cos(even))]))
    curve = Curve(np.full(arc.shape, s0), f)
    lon = curve.position(arc)[0]
    return lon, np.arcsin(curve.c0 * np.sin(arc)), float(lon[-1])


def passes_that_cross(rng: np.random.Generator, n: int, f: float) -> dict[str, float]:
    """Theorem 25: compares the latitudes of two passes at many longitudes, without the theorem."""
    wrong = missing = 0
    others = rng.random(n), rng.normal(0.0, 0.02, n), rng.integers(0, 8, n)
    for s1, s2, u, v, case in zip(*steepness(rng, n), *others, strict=True):
        (lon1, lat1, p1), (lon2, lat2, p2) = one_pass(s1, f), one_pass(s2, f)
        limits = (2.0 * PI - p2, p1 - p2, p1, 0.0, 2.0 * PI)
        # Half of the starts lie next to a limit
        x = (limits[case] + v) % (2.0 * PI) if case < 4 else 2.0 * PI * u
        if min(abs(x - limit) for limit in limits) < 1e-3 or s2 - s1 < 1e-3:
            continue
        early, late = x >= limits[0], limits[1] <= x < limits[2]
        found = []
        for start in (x, x - 2.0 * PI):
            low, high = max(0.0, start), min(p1, start + p2)
            if low < high:
                lon = np.concatenate([[low, high], lon1, lon2 + start])
                lon = np.sort(lon[(lon >= low) & (lon <= high)])
                north = np.interp(lon, lon1, lat1) > np.interp(lon - start, lon2, lat2)
                # Whether the crossings lie in the first half of the pass of geodesic 1
                found += [bool(lon[k] < 0.5 * p1) for k in np.flatnonzero(north[1:] != north[:-1])]
        wrong += found != ([bool(early)] if early or late else [])
        if not found:
            for y in ((x + turn * p2) % (2.0 * PI) for turn in (-2.0, 2.0)):
                missing += not (y >= limits[0] - 1e-9 or limits[1] - 1e-9 <= y < limits[2])
    row = {"wrong passes": wrong}
    # The last statement of the theorem holds for f <= 1/3
    return row | {"wrong neighbors": missing} if f <= 1.0 / 3.0 else row


def small_angles(rng: np.random.Generator, n: int, f: float) -> float:
    """Theorem 26: the largest ``|Gamma| / (pi f kappa)``."""
    s1, s2 = steepness(rng, n)
    one, two = Curve(s1, f), Curve(s2, f)
    arc2 = PI * np.where(rng.random(n) < 0.5, rng.random(n), 10.0 ** rng.uniform(-6.0, 0.0, n))
    arc2 = np.where(rng.random(n) < 0.5, arc2, PI - arc2)
    arc1 = beside(one, two, rng.integers(0, 2, n).astype(float), arc2)
    apart = two.on_sphere(arc2) - one.on_sphere(arc1)
    gamma = two.integrals(arc2)[0] - one.integrals(arc1)[0]
    # The sine of the angle between both great circles without cancellation
    product, both, half = s1 * s2, one.c0 * two.c0, np.sin(0.5 * apart) ** 2
    a = (s1 - s2) ** 2 / (1.0 - product + both)
    square = (a + 2.0 * both * half) * (1.0 + product - both + 2.0 * both * (1.0 - half))
    kappa = np.sqrt(square / (1.0 - 0.5 * (s1**2 + s2**2)))
    # Rounding errors hide smaller angles
    clear = kappa > 1e-6
    return float(np.max(np.abs(gamma[clear]) / (PI * f * kappa[clear]))) if f else 0.0


def cut_points(curve: Curve, arc: Array, f: float) -> tuple[Array, Array]:
    """The ways from the places ``arc`` to the cut points behind and ahead. This is half a
    revolution on an oblate ellipsoid, and the way to the opposite meridian on a prolate one."""
    if f >= 0.0:
        return curve.length, curve.length
    lon, length = curve.position(arc)
    ways = []
    for sign in (-1.0, 1.0):
        low, high = np.zeros_like(arc), np.full_like(arc, PI)
        for _ in range(56):
            middle = 0.5 * (low + high)
            before = np.abs(curve.position(arc + sign * middle)[0] - lon) < PI
            low, high = np.where(before, middle, low), np.where(before, high, middle)
        ways.append(np.abs(curve.position(arc + sign * high)[1] - length))
    return ways[0], ways[1]


def shortest_segment(
    rng: np.random.Generator, curve: Curve, arc: Array, f: float
) -> tuple[Array, Array]:
    """The midpoint and the length of a random segment through ``arc`` that is the only shortest
    path between its ends."""
    part = 1.0 - 10.0 ** rng.uniform(-6.0, 0.0, arc.shape)
    before = part * rng.random(arc.shape)
    before = np.where(rng.random(arc.shape) < 0.4, np.where(before < 0.5 * part, 0.0, part), before)
    lon, length = curve.position(arc)
    ends = []
    for sign, share in ((-1.0, before), (1.0, part - before)):
        if f >= 0.0:
            ends.append(length + sign * share * curve.length)
            continue
        low, high = np.zeros_like(arc), np.full_like(arc, PI)
        for _ in range(56):
            middle = 0.5 * (low + high)
            inside = np.abs(curve.position(arc + sign * middle)[0] - lon) < PI * share
            low, high = np.where(inside, middle, low), np.where(inside, high, middle)
        ends.append(curve.position(arc + sign * low)[1])
    return 0.5 * (ends[0] + ends[1]), ends[1] - ends[0]


def between_crossings(rng: np.random.Generator, n: int, f: float) -> dict[str, float]:
    """Theorems 24 and 27: finds the crossing for each half revolution of the steeper geodesic and
    for each integer, and compares the ways between all of them with the ways to the cut points.
    Then it puts two random segments around each crossing and compares their midpoints with all
    other crossings."""
    s1, s2 = steepness(rng, n)
    start = rng.uniform(0.0, 2.0 * PI, n)
    pairs = [(j, k) for j in range(-2, 3) for k in range(-2, 3)]
    count = len(pairs)
    branch, integer = (np.tile(np.array(v, dtype=float), n) for v in zip(*pairs, strict=True))
    one, two = (Curve(np.repeat(s, count), f) for s in (s1, s2))
    offset = np.repeat(start, count)

    def turns(arc: Array) -> Array:
        lon2, lon1 = two.position(arc)[0], one.position(beside(one, two, branch, arc))[0]
        value: Array = (offset + lon2 - lon1) / (2.0 * PI) - integer
        return value

    # The longitude between both geodesics grows, so bisection finds the only zero
    end = 2.0 * PI * (4.0 / (1.0 - max(f, 0.0)) + 1.0)
    low, high = np.full(n * count, -end), np.full(n * count, end)
    rises = np.array([turns(np.full(n * count, v)) for v in np.linspace(-end, end, 60)])
    falls = float(np.max(rises[:-1] - rises[1:]))
    if not (np.all(rises[0] < 0.0) and np.all(rises[-1] > 0.0)):
        raise ArithmeticError("a crossing is farther away than expected")
    for _ in range(56):
        middle = 0.5 * (low + high)
        below = turns(middle) < 0.0
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    arc2 = 0.5 * (low + high)
    arcs = beside(one, two, branch, arc2), arc2
    itself = np.where(np.eye(count, dtype=bool), np.inf, 0.0)
    apart, needed, lead = itself.copy(), np.zeros((count, count)), itself.copy()
    ways = []
    for curve, arc in zip((one, two), arcs, strict=True):
        way = curve.position(arc)[1].reshape(n, count)
        back, ahead = (v.reshape(n, count) for v in cut_points(curve, arc, f))
        difference = way[:, None, :] - way[:, :, None]
        apart = apart + np.abs(difference)
        needed = needed + np.where(difference < 0.0, back[:, :, None], ahead[:, :, None])
        middle = shortest_segment(rng, curve, arc, f)[0].reshape(n, count)
        lead = lead + np.abs(way[:, None, :] - middle[:, :, None])
        lead = lead - np.abs(way - middle)[:, :, None]
        ways.append(np.minimum(back, ahead))
    return {
        "largest fall": max(falls, 0.0),
        "smallest distance": float(np.min(apart / needed)),
        "smallest way to a cut point": float(np.min(ways)),
        "smallest lead of the crossing at the midpoints": float(np.min(lead)),
    }


def theorems(size: float) -> list[dict[str, float]]:
    rows = []
    for number, f in enumerate((*FLATTENINGS, *PROLATE)):
        rng, count = np.random.default_rng([SEED, number]), round(2_000 * size)
        row: dict[str, float] = {"flattening": f, "pairs": count}
        if f >= 0.0:
            row |= passes_that_cross(rng, count, f)
            row["Gamma"] = small_angles(rng, round(1_000_000 * size), f)
        row |= between_crossings(rng, count, f)
        rows.append(row)
        print(", ".join(f"{key} {value:.12g}" for key, value in row.items()), flush=True)
    return rows


# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------


def points(rng: np.random.Generator, n: int) -> Columns:
    return np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))), rng.uniform(-180.0, 180.0, n)


def aside(rng: np.random.Generator, x: Any, size: Array) -> Columns:
    """Points or azimuths, moved by up to ``size`` degrees."""
    lat, *rest = (np.asarray(v) + size * rng.uniform(-1.0, 1.0, len(size)) for v in x)
    return np.where(np.abs(lat) > 90.0, np.copysign(180.0, lat) - lat, lat), *rest


def geodesics(rng: np.random.Generator, n: int, kind: str) -> Columns:
    """Two geodesics, each of them given by a point and an azimuth."""
    import dromic

    first = *points(rng, n), rng.uniform(-180.0, 180.0, n)
    if kind == "almost parallel":
        size = 10.0 ** rng.uniform(-8.0, -1.0, n)
        second = aside(rng, dromic.geodesic_direct(*first, rng.uniform(-2e7, 2e7, n)), size)
        return *first, *second[:2], second[2] + 180.0 * rng.integers(0, 2, n)
    second = *points(rng, n), rng.uniform(-180.0, 180.0, n)
    if kind == "anywhere":
        return *first, *second
    both = []
    for lat, lon, _ in (first, second):
        size = 10.0 ** rng.uniform(-8.0, 0.0, n)
        flat = rng.random(n) < 0.5
        azi = 90.0 * (2 * rng.integers(0, 2, n) - flat) + size * rng.uniform(-1.0, 1.0, n)
        both += [np.where(flat, size * rng.uniform(-1.0, 1.0, n), lat), lon, azi]
    return tuple(both)


def segments(rng: np.random.Generator, n: int, kind: str) -> Columns:
    """Two segments, each of them given by two points."""
    import dromic

    def segment(start: Columns, azi: Array, length: Array) -> Columns:
        return *start, *dromic.geodesic_direct(*start, azi, length)[:2]

    start, azi = points(rng, n), rng.uniform(0.0, 360.0, n)
    if kind == "almost parallel":
        length = 5e6 * 10.0 ** rng.uniform(-3.0, 0.0, n)
        size = length / 1.1e5 * 10.0 ** rng.uniform(-6.0, -1.0, n)
        ends = [
            aside(rng, dromic.geodesic_direct(*start, azi, length * part)[:2], size)
            for part in (rng.uniform(-0.3, 0.3, n), rng.uniform(0.3, 1.3, n))
        ]
        return *segment(start, azi, length), *ends[0], *ends[1]
    if kind == "close to the equator or a meridian":
        # Half of the pairs along the equator cross it at the same point
        flat, node = rng.random(n) < 0.5, rng.random(n) < 0.5
        both = []
        for _ in range(2):
            size = 10.0 ** rng.uniform(-8.0, 0.0, n)
            lat, lon = points(rng, n)
            azi = 90.0 * (2 * rng.integers(0, 2, n) - flat) + size * rng.uniform(-1.0, 1.0, n)
            begin = np.where(flat, size * rng.uniform(-1.0, 1.0, n), lat), lon
            length = 1.9e7 * rng.uniform(0.0, 1.0, n)
            lat, half = size * rng.uniform(-1.0, 1.0, n), rng.uniform(0.0, 80.0, n)
            through = -lat, start[1] - half, lat, start[1] + half
            pairs = zip(through, segment(begin, azi, length), strict=True)
            both += [np.where(flat & node, x, y) for x, y in pairs]
        return tuple(both)
    if kind == "anywhere":
        length = 1.9e7 * rng.uniform(0.0, 1.0, (2, n))
    else:
        length = 1.9995e7 * (1.0 - 0.1 * rng.uniform(0.0, 1.0, (2, n)) ** 2)
    other = segment(points(rng, n), rng.uniform(0.0, 360.0, n), length[1])
    return *segment(start, azi, length[0]), *other


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def largest_gap(x: Columns, hits: Array) -> float:
    """Largest distance between the ends of both geodesics and the computed places in nanometers."""
    import dromic

    lat, lon, s1, s2 = hits
    p, q = dromic.geodesic_direct(*x[:3], s1), dromic.geodesic_direct(*x[3:], s2)
    ends = dromic.geodesic_distance(p[0], p[1], q[0], q[1])
    return float(1e9 * np.nanmax([ends, dromic.geodesic_distance(p[0], p[1], lat, lon)]))


def sines(x: Columns, hits: Array) -> Array:
    """The sines of the angles between both geodesics at the crossings."""
    import dromic

    turn = dromic.geodesic_direct(*x[:3], hits[2])[2] - dromic.geodesic_direct(*x[3:], hits[3])[2]
    value: Array = np.abs(np.sin(np.radians(turn)))
    return value


def lists(x: Columns) -> list[Array]:
    """The crossings with ``|s1| + |s2| <= WITHIN`` of each pair."""
    import dromic

    limits = {"s1_min": -WITHIN, "s2_min": -WITHIN, "sum_max": WITHIN}
    return [
        np.array(dromic.geodesic_intersections_within(*row, WITHIN, WITHIN, **limits))
        for row in np.stack(x, axis=1).tolist()
    ]


def compare(library: Any, n: int) -> list[dict[str, Any]]:
    import dromic

    rows: list[dict[str, Any]] = []
    for number, kind in enumerate(KINDS):
        x = geodesics(np.random.default_rng([SEED, 1, number]), n, kind)
        ours = np.array(dromic.geodesic_intersect(*x))
        theirs = library.solve("geodesic_intersect", x)[0].T
        ways = np.abs(ours[2:]).sum(axis=0) - np.abs(theirs[2:]).sum(axis=0)
        difference = np.abs(ours[2:] - theirs[2:])
        other = difference.sum(axis=0) > SAME
        apart = np.where(other, 0.0, difference.max(axis=0) * sines(x, ours))
        rows.append({"problem": "closest crossing", "kind": kind, "pairs": n})
        same_geodesic = np.isnan(ours[0]) & (sines(x, theirs) < PARALLEL)
        rows[-1] |= {
            "same geodesic": int(np.sum(same_geodesic)),
            "missing": int(np.sum(np.isnan(ours[0]) & ~same_geodesic)),
            "farther than in GeographicLib": int(np.sum(other & (ways > 1e-3))),
            "closer than in GeographicLib": int(np.sum(other & (ways < -1e-3))),
            "another one with the same distance": int(np.sum(other & (np.abs(ways) <= 1e-3))),
            "largest difference": float(1e9 * np.nanmax(apart)),
            "largest gap": largest_gap(x, ours),
        }
        print(rows[-1], flush=True)
    for number, kind in enumerate(SEGMENTS):
        x = segments(np.random.default_rng([SEED, 2, number]), n, kind)
        ours = np.array(dromic.geodesic_segment_intersect(*x))
        theirs = library.solve("geodesic_segment_intersect", x)[0]
        known, cross = np.isfinite(ours[0]), theirs[:, 2] == 0.0
        azimuths = [dromic.geodesic_inverse(*x[i : i + 4])[0] for i in (0, 4)]
        starts = *x[:2], azimuths[0], *x[4:6], azimuths[1]
        apart = np.abs(ours[2:] - theirs[:, :2].T).max(axis=0) * sines(starts, ours)
        lost = np.flatnonzero(cross & ~known)
        angles = sines(
            tuple(v[lost] for v in starts),
            np.array([*np.zeros((2, lost.size)), *theirs[lost, :2].T]),
        )
        rows.append({"problem": "segments", "kind": kind, "pairs": n})
        rows[-1] |= {
            "crossings": int(cross.sum()),
            "same geodesic": int(np.sum(angles < PARALLEL)),
            "missing": int(np.sum(angles >= PARALLEL)),
            "additional": int(np.sum(known & ~cross)),
            "largest difference": float(1e9 * np.max(apart[known & cross])),
            "largest gap": largest_gap(starts, ours),
        }
        print(rows[-1], flush=True)
    for number, kind in enumerate(KINDS):
        few = n // 10
        x = geodesics(np.random.default_rng([SEED, 3, number]), few, kind)
        table = library.solve("geodesic_intersections_within", (*x, np.full(few, WITHIN)))[0]
        crossings = missing = additional = 0
        gap = difference = 0.0
        for i, (ours, row) in enumerate(zip(lists(x), table, strict=True)):
            theirs = row[1 : 1 + 2 * int(row[0])].reshape(-1, 2).T
            crossings += theirs.shape[1]
            between = np.abs(ours[2:, :, None] - theirs[:, None, :])
            apart = between.sum(axis=0)
            missing += int(np.sum(apart.min(axis=0, initial=np.inf) > SAME))
            additional += int(np.sum(apart.min(axis=1, initial=np.inf) > SAME))
            pair = tuple(np.full(ours.shape[1], v[i]) for v in x)
            same = np.where(apart > SAME, 0.0, between.max(axis=0)).max(axis=1, initial=0.0)
            difference = max(difference, float(np.max(same * sines(pair, ours), initial=0.0)))
            gap = max(gap, largest_gap(pair, ours))
        rows.append({"problem": "all crossings", "kind": kind, "pairs": few})
        rows[-1] |= {"crossings": crossings, "missing": missing, "additional": additional}
        rows[-1] |= {"largest difference": 1e9 * difference, "largest gap": gap}
        print(rows[-1], flush=True)
    return rows


def of_list(job: tuple[list[float], list[list[float]]]) -> list[float]:
    """The larger one of the errors of the lengths and of the place in nanometers, times the sine of
    the angle."""
    import geometry_accuracy as geometry

    import dromic

    x, hits = job
    errors = []
    for hit in hits:
        turn = dromic.geodesic_direct(*x[:3], hit[2])[2] - dromic.geodesic_direct(*x[3:], hit[3])[2]
        error = max(geometry.of_crossing(x, hit, False))
        errors.append(error * abs(float(np.sin(np.radians(turn)))))
    return errors


def true_errors(library: Any, n: int, processes: int) -> list[dict[str, Any]]:
    from wgs84_accuracy import summary

    import dromic

    rows = []
    for number, kind in enumerate(KINDS):
        x = geodesics(np.random.default_rng([SEED, 4, number]), n, kind)
        given = np.stack(x, axis=1).tolist()
        table = library.solve("geodesic_intersections_within", (*x, np.full(n, WITHIN)))[0]
        theirs = []
        for pair, row in zip(given, table, strict=True):
            s1, s2 = row[1 : 1 + 2 * int(row[0])].reshape(-1, 2).T
            lat, lon, _ = dromic.geodesic_direct(*pair[:3], s1)
            theirs.append(np.array([lat, lon, s1, s2]).T.tolist())
        both = {"dromic": [hits.T.tolist() for hits in lists(x)], "geographiclib": theirs}
        with Pool(processes) as pool:
            found = {
                name: np.concatenate(pool.map(of_list, zip(given, hits, strict=True), 10))
                for name, hits in both.items()
            }
        rows.append({"kind": kind, "pairs": n, "crossings": len(found["dromic"])})
        rows[-1] |= {name: summary(errors) for name, errors in found.items()}
        print(rows[-1], flush=True)
    return rows


def of_segments(job: tuple[list[float], list[float]]) -> float:
    """The larger one of the errors of both lengths to the crossing of two segments in nanometers,
    times the sine of the angle."""
    import geometry_accuracy as geometry
    import mpmath as mp
    from wgs84_accuracy import Geodesic

    ends, lengths = job
    one, two = Geodesic.between(*ends[:4]), Geodesic.between(*ends[4:])
    p = geometry.on_geodesic(one, mp.mpf(lengths[0]))
    q = geometry.on_geodesic(two, mp.mpf(lengths[1]))
    north, east = geometry.offset(p, q)
    error1 = east * mp.cos(q[2]) - north * mp.sin(q[2])
    error2 = east * mp.cos(p[2]) - north * mp.sin(p[2])
    return float(1e9 * max(abs(error1), abs(error2)))


def segment_errors(library: Any, n: int, processes: int) -> list[dict[str, Any]]:
    from wgs84_accuracy import summary

    import dromic

    rows = []
    for number, kind in enumerate(SEGMENTS):
        # Many pairs do not cross
        x = segments(np.random.default_rng([SEED, 8, number]), 12 * n, kind)
        ours = np.array(dromic.geodesic_segment_intersect(*x))
        theirs = library.solve("geodesic_segment_intersect", x)[0].T
        cross = np.flatnonzero(np.isfinite(ours[0]) & (theirs[2] == 0.0))[:n]
        given = np.stack(x, axis=1)[cross].tolist()
        both = {"dromic": ours[2:, cross].T, "geographiclib": theirs[:2, cross].T}
        with Pool(processes) as pool:
            found = {
                name: np.array(pool.map(of_segments, zip(given, lengths.tolist(), strict=True), 10))
                for name, lengths in both.items()
            }
        rows.append({"kind": kind, "crossings": len(cross)})
        rows[-1] |= {name: summary(errors) for name, errors in found.items()}
        print(rows[-1], flush=True)
    return rows


def rounding(x: Columns, hits: Array) -> Array:
    """How far one unit in the last place of a coordinate moves the crossing of two segments, in
    nanometers times the sine of the angle: the largest value of all coordinates."""
    import dromic

    azi = [dromic.geodesic_inverse(*x[i : i + 4])[0] for i in (0, 4)]
    sine = sines((*x[:2], azi[0], *x[4:6], azi[1]), hits)
    moves = []
    for k in range(8):
        for to in (-np.inf, np.inf):
            y = [np.nextafter(v, to) if i == k else v for i, v in enumerate(x)]
            moved = np.array(dromic.geodesic_segment_intersect(*y))[2:]
            moves.append(1e9 * np.max(np.abs(moved - hits[2:]), axis=0) * sine)
    value: Array = np.nanmax(moves, axis=0)
    return value


def largest_differences(library: Any, n: int, number: int = 100) -> dict[str, Any]:
    """The errors of both libraries for the segments of :func:`compare` whose crossings differ most.
    These are segments of almost half of the circumference.

    ``rounding`` is the result of :func:`rounding` for the same segments, and ``ends`` the largest
    distance between the second point of any of the ``n`` pairs of segments and the end of the
    geodesic that GeographicLib finds for it, both in nanometers."""
    import dromic

    x = segments(np.random.default_rng([SEED, 2, 2]), n, SEGMENTS[2])
    ours = np.array(dromic.geodesic_segment_intersect(*x))
    theirs = library.solve("geodesic_segment_intersect", x)[0].T
    azi = [dromic.geodesic_inverse(*x[i : i + 4])[0] for i in (0, 4)]
    apart = np.max(np.abs(ours[2:] - theirs[:2]), axis=0) * sines(
        (*x[:2], azi[0], *x[4:6], azi[1]), ours
    )
    apart = np.where(np.isfinite(ours[0]) & (theirs[2] == 0.0), apart, 0.0)
    worst = np.argsort(apart)[::-1][:number]
    given = np.stack(x, axis=1)[worst].tolist()
    both = {"dromic": ours[2:, worst].T, "geographiclib": theirs[:2, worst].T}
    row: dict[str, Any] = {
        name: [of_segments(job) for job in zip(given, lengths.tolist(), strict=True)]
        for name, lengths in both.items()
    }
    miss = 0.0
    for i in (0, 4):
        way = library.solve("geodesic_inverse", x[i : i + 4])[0]
        end = library.solve("geodesic_direct", (*x[i : i + 2], way[:, 0], way[:, 2]))[0]
        apart = dromic.geodesic_distance(end[:, 0], end[:, 1], *x[i + 2 : i + 4])
        miss = max(miss, 1e9 * float(np.max(apart)))
    row["ends"] = miss
    row["rounding"] = rounding(tuple(v[worst] for v in x), ours[:, worst]).tolist()
    print("largest differences", row, flush=True)
    return row


def times(libraries: dict[str, Any], n: int) -> list[dict[str, Any]]:
    """Nanoseconds per problem, the best of several rounds in which all methods take turns."""
    import dromic

    rows = []
    jobs: list[tuple[str, str, Columns, float]] = []
    for number, kind in enumerate(KINDS):
        x = geodesics(np.random.default_rng([SEED, 5, number]), n, kind)
        jobs.append(("geodesic_intersect", kind, x, 0.0))
    for number, kind in enumerate(SEGMENTS):
        x = segments(np.random.default_rng([SEED, 6, number]), n, kind)
        jobs.append(("geodesic_segment_intersect", kind, x, 0.0))
    x = geodesics(np.random.default_rng([SEED, 7]), n // 20, "anywhere")
    for within in (2e7, WITHIN, 1.5e8):
        given = *x, np.full(n // 20, within)
        jobs.append(("geodesic_intersections_within", "anywhere", given, within))
    for problem, kind, x, within in jobs:
        best: dict[str, float] = {}
        count: dict[str, float] = {}
        for _ in range(6):
            spent = {}
            if not within:
                start = time.perf_counter_ns()
                getattr(dromic, problem)(*x, threads=1)
                spent["dromic, batch"] = (time.perf_counter_ns() - start) / len(x[0])
            for name, library in libraries.items():
                table, spent[name] = library.solve(problem, x, 2)
                if within:
                    count[name] = float(table[:, 0].mean())
            best = {name: min(best.get(name, np.inf), v) for name, v in spent.items()}
        row: dict[str, Any] = {"problem": problem, "kind": kind, "ns": best}
        if within:
            row |= {"within": within, "crossings": count}
        rows.append(row)
        print(row, flush=True)
    return rows


def times_with(unit: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    """The same measurements with another vector unit, in a process of its own."""
    settings = os.environ | {"DROMIC_SIMD": unit}
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "times.json"
        options = [f"--flags={args.flags}", f"--size={args.size}", f"--out={out}"]
        script = [sys.executable, str(Path(__file__).resolve()), "--parts", "times", *options]
        subprocess.run(script, env=settings, check=True)
        rows: list[dict[str, Any]] = json.loads(out.read_text(encoding="utf-8"))["times"]
    return rows


PARTS = ("theorems", "limit", "crossings", "errors", "times")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--flags", default="-lGeographicLib", help="for the C++ compiler")
    parser.add_argument("--parts", nargs="+", choices=PARTS)
    parser.add_argument("--size", type=float, default=1.0, help="factor for the numbers of tests")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--figures", action="store_true", help="numbers and figures of the paper")
    args = parser.parse_args()
    parts = args.parts or ([] if args.figures else list(PARTS))
    if parts:
        measure(args, parts)
    if args.figures:
        import two_geodesics_figures

        two_geodesics_figures.main()


def measure(args: argparse.Namespace, parts: list[str]) -> None:
    result: dict[str, Any] = {}
    if args.out.exists():
        result = json.loads(args.out.read_text(encoding="utf-8"))
    if "theorems" in parts:
        result["theorems"] = theorems(args.size)
    if "limit" in parts:
        from cut_points import limit

        result["limit"] = limit(args.size, args.processes)
    if not set(parts) <= {"theorems", "limit"}:
        from geographiclib_comparison import Library, SingleCalls
        from this_machine import description

        with tempfile.TemporaryDirectory() as folder:
            library = Library(Path(folder), "geographiclib", args.flags)
            if "crossings" in parts:
                result["crossings"] = compare(library, round(1_000_000 * args.size))
            if "errors" in parts:
                few = round(400 * args.size)
                result["errors"] = true_errors(library, few, args.processes)
                result["errors of segments"] = segment_errors(library, few, args.processes)
                many = round(1_000_000 * args.size)
                result["largest differences"] = largest_differences(library, many)
            if "times" in parts:
                libraries = {"dromic, single": SingleCalls(Path(folder)), "geographiclib": library}
                result["times"] = times(libraries, round(100_000 * args.size))
                result["machine"] = description()
                if result["machine"]["vector_unit"] == "avx512":
                    result["times with AVX2"] = times_with("avx2", args)
            result["version"] = library.version
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
