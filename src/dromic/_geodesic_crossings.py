"""Which crossing of two geodesics of WGS84: the nearest one, that of two segments, or all of them.

Python mirror of ``dromic-core/src/geometry/geodesic_crossings.rs``. All formulas are written once
and serve both single floats (with :mod:`math`) and arrays (with NumPy).

A geodesic passes through the northern and the southern hemisphere in turn. Its pass with the number
``p`` runs from the arc ``p pi`` to the arc ``(p + 1) pi``, counted from a crossing of the equator
to the north. Two facts make the enumeration simple (``docs/derivation.md``, Section 6.2.1).

**Which passes cross.** Two passes through the same hemisphere cross if their ends on the equator
interlace, and then once. Otherwise they do not cross. With both geodesics directed to the east, let
``P_1 >= P_2`` be the longitudes that belong to a pass, and let ``x`` be the longitude between the
starts of both passes, ``0 <= x < 2 pi``. Then the passes cross

- in the first half of the pass of the steeper geodesic 1 for ``x >= 2 pi - P_2``,
- in its second half for ``P_1 - P_2 <= x < P_1``.

Longitudes are integers here, with ``2^64`` for a revolution. The intervals of all passes fit
together without gaps, as long as ``P_1 >= P_2`` (:meth:`Passes.of` takes care of it for almost
equal numbers). If rounding errors move a crossing across the equator, one pair of passes loses it,
and the next one receives it. So they can neither lose a crossing nor find it twice
(``Grid._numbers`` contains all passes that can receive one).

**Where they cross.** Counted from the starts of both passes, the longitudes on the ellipsoid and on
the auxiliary sphere differ by at most ``pi f kappa``, where ``kappa`` measures the angle at the
crossing. Therefore two samples are sufficient, however small the angle is
(:mod:`dromic._geodesic_lines`).

The nearest crossing is one of these, too. The ways between two different crossings on both
geodesics are together at least as long as a pass of each geodesic. Therefore a crossing is the
nearest one if ``|s1| + |s2|`` is less than half of that, which is at least ``pi b``, whatever way
it was found.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from typing import NamedTuple

import numpy as np

from dromic._geodesic_lines import (
    MANY_TURNS,
    PI,
    SERIES,
    Arc,
    BoolArray,
    Line,
    Lines,
    Separation,
    direction,
    from_azimuths,
    from_directions,
    in_blocks,
    same_place,
    wrap,
)
from dromic._inverse_samples import ARRAY, FLOAT, Functions, Point, Real, directions, point
from dromic._types import FloatArray

Crossing4 = tuple[float, float, float, float]
Four = tuple[Real, Real, Real, Real]
Pair = tuple[Real, Real, Real, Real]
"""Two passes through the same hemisphere: the numbers of the crossings of the equator where they
start to the east, ``1`` in the north and ``-1`` in the south, and ``1`` if they cross in the first
half of the steeper pass and ``-1`` if they cross in the second half."""
Range = tuple[float, float]

_NONE: Crossing4 = (math.nan, math.nan, math.nan, math.nan)
_NEAREST: float = 19_970_000.0
"""A crossing with ``|s1| + |s2|`` of at most ``pi b`` is the nearest one (``docs/derivation.md``,
Theorem 27)."""
_PARALLEL: float = 1e-12
"""Geodesics with a smaller sine of the angle between them do not cross."""
_TOLERANCE: float = 1e-6
"""Tolerance in meters at the ends of a segment."""
_MARGIN: float = 5e-4
"""A segment that starts at most this many meters behind the start of a pass also touches the pass
before. It ends in the same pass if it is shorter than a pass by twice this length."""
_LONGEST: float = 19_300_000.0
"""Longest segment in meters for which two samples from the given points are used. It ends well
before the antipode."""
_RANGES: tuple[float, float] = (20_050_000.0, 70_100_000.0)
"""Lengths in meters where the nearest crossing is searched. The first range has sufficed for all
pairs that have been tested, and every pair has a crossing in the second one
(``docs/derivation.md``, Theorem 25)."""
_LONGEST_WAY: float = 1e12
"""Longer ways in meters are not valid. They have rounding errors of more than 0.1 mm."""
_HALF: int = 1 << 63
"""Half a revolution as an integer."""
_TURN: int = 1 << 64
_BATCH: int = 2048


def _parity(h: Real, m: Functions) -> Real:
    """``(-1)^h``."""
    half = 0.5 * h
    return m.where(half == m.rint(half), 1.0, -1.0)


# --------------------------------------------------------------------------------------------------
# Passes through a hemisphere
# --------------------------------------------------------------------------------------------------


class _Node(NamedTuple):
    """The point where a geodesic crosses the equator to the north, and the way from there to the
    given point."""

    line: Line
    sin: Real
    cos: Real
    """Sine and cosine of the difference of the longitudes on the sphere."""
    gamma: Real
    length: Real

    @classmethod
    def of(cls, line: Line, m: Functions) -> _Node:
        cos0 = m.sqrt(line.tilt())
        # The equator starts from the given point
        equator = cos0 == 0.0
        some = m.where(equator, 1.0, cos0)
        arc = Arc.of(line.s / some, m.where(equator, 1.0, line.g / some), 0.0, m)
        # The factor cos(beta) is left out, so that this holds for lines from a pole as well
        y, x = line.sa * line.s, line.ca
        size = m.sqrt(x * x + y * y)
        still = size == 0.0
        some = m.where(still, 1.0, size)
        node = line.on_the_equator(cos0)
        gamma = node.gamma(arc.sigma, line.s, line.g)
        return cls(
            node,
            y / some,
            m.where(still, 1.0, x / some),
            gamma,
            node.meters(arc, line.s, line.g, gamma, 0.0),
        )

    def lost(self) -> Real:
        """``Gamma`` of half a revolution."""
        return self.line.gamma(PI, 0.0, 0.0)

    def half(self) -> Real:
        """Length of half a revolution."""
        return self.line.meters(Arc(1.0, 0.0, PI), 0.0, 0.0, self.lost(), 0.0)


class Passes(NamedTuple):
    """Two geodesics as seen from their crossings of the equator."""

    lines: tuple[Line, Line]
    """Both geodesics from a crossing of the equator to the northeast."""
    angle: Real
    """Sine of the angle between them there."""
    way: tuple[Real, Real]
    """``1`` for a geodesic to the east, ``-1`` for one to the west."""
    steep: Real
    """``1`` if the first geodesic is steeper, ``-1`` if the second one is."""
    apart: tuple[Real, Real]
    """Sine and cosine of the longitude of the second geodesic at its crossing 0 of the equator as
    seen from that of the first one, plus half a revolution if only one of them runs to the west."""
    lost: tuple[Real, Real]
    length: tuple[Real, Real]
    """Longitude that a pass loses on the ellipsoid, and its length. The flatter geodesic loses at
    least as much as the steeper one."""
    start: tuple[Real, Real]
    """Lengths from the crossings 0 of the equator to the given points."""
    point: tuple[Real, Real, Real, Real]
    """Longitude of the first given point in degrees, sine and cosine of its longitude on the sphere
    as seen from the crossing 0 of the equator, and ``Gamma`` between both."""

    @classmethod
    def of(cls, lines: Lines, lon: Real, m: Functions) -> Passes:
        """``lon`` is the longitude of the first given point in degrees."""
        from_, to = _Node.of(lines.a, m), _Node.of(lines.b, m)

        # Difference of the longitudes of the nodes, first on the sphere and without angles
        cosine = 1.0 - lines.versine
        cos = from_.cos * to.cos + from_.sin * to.sin
        sin = from_.sin * to.cos - from_.cos * to.sin
        sin, cos = lines.sin * cos + cosine * sin, cosine * cos - lines.sin * sin
        rest = to.gamma - from_.gamma
        s, c = m.sin(rest), m.cos(rest)
        sin, cos = sin * c + cos * s, cos * c - sin * s

        lost = from_.lost(), to.lost()
        way = m.where(lost[0] < 0.0, -1.0, 1.0), m.where(lost[1] < 0.0, -1.0, 1.0)
        sign = way[0] * way[1]
        a, b = from_.line.eastward(), to.line.eastward()
        # Its sign is right also next to the equator, where both geodesics lose the same longitude
        angle = a.sa * b.ca - a.ca * b.sa
        # The flatter geodesic loses more, and rounding errors must not change this order. Otherwise
        # the passes of two geodesics close to the equator would not fit together
        first = m.logical_not(angle > 0.0)
        most = m.maximum(abs(lost[0]), abs(lost[1]))
        lost = (
            m.where(first, lost[0], m.copysign(most, lost[0])),
            m.where(first, m.copysign(most, lost[1]), lost[1]),
        )
        return cls(
            (a, b),
            angle,
            way,
            m.where(first, 1.0, -1.0),
            (sign * sin, sign * cos),
            lost,
            (from_.half(), to.half()),
            (from_.length, to.length),
            (lon, from_.sin, from_.cos, from_.gamma),
        )

    def between(self, i: Real, j: Real, m: Functions) -> Separation:
        """Longitude of the start of the second pass as seen from the start of the first one."""
        x = i * self.lost[0] - j * self.lost[1]
        s, c = m.sin(x), m.cos(x)
        sin, cos = self.apart
        sin, cos = sin * c + cos * s, cos * c - sin * s
        small = sin * sin / (1.0 + abs(cos))
        return Separation(0.0, sin, m.where(cos > 0.0, small, 1.0 - cos))

    def sign(self, values: Four, rise: Real, m: Functions) -> Real:
        """The sign of the crossing in the hemisphere of the passes, from :meth:`Lines.values`. The
        arc on the steeper geodesic lies within a quarter of a revolution from 45 or 135 degrees."""
        n1, d1, n2, d2 = values
        first = self.steep > 0.0
        n, d = m.where(first, n1, n2), m.where(first, d1, d2)
        return m.copysign(1.0, rise * d + n)

    def crossing(self, pair: Pair, m: Functions) -> tuple[Four, Real]:
        """Latitude, longitude, and both lengths of the crossing of two passes, and the sine of the
        angle there. The sine is 0 if both geodesics are the same."""
        i, j, side, rise = pair
        between = self.between(i, j, m)
        lines = Lines.of(*self.lines, self.angle, between, m)
        sign = self.sign(lines.values(between.sin, between.versine), rise, m)
        hit = lines.crossing(sign, m, passes=True)

        # Back to the given points
        lon, sin, cos, gamma = self.point
        e = side * self.way[0]
        hit = hit._replace(
            x=e * (hit.x * cos + hit.y * sin),
            y=e * (hit.y * cos - hit.x * sin),
            z=hit.z * side,
            gamma=hit.gamma + (i * self.lost[0] - gamma),
        )
        lat, lon = hit.position(lon, m)
        s1 = i * self.length[0] + (self.way[0] * hit.s1 - self.start[0])
        s2 = j * self.length[1] + (self.way[1] * hit.s2 - self.start[1])
        # Two samples are always sufficient here, unless both geodesics are the same up to rounding
        # errors
        return (lat, lon, s1 + 0.0, s2 + 0.0), m.where(hit.regular, hit.sine, 0.0)

    def given(
        self, m: Functions, margin: float = 0.0
    ) -> tuple[tuple[Real, Real], tuple[Real, Real], Real]:
        """The numbers of the passes with the given points, the places there between 0 and 1, and
        whether both passes lie in the same hemisphere. A point up to ``margin`` meters behind the
        start of a pass counts for the pass before."""
        u1, u2 = (
            (start - margin) / length for start, length in zip(self.start, self.length, strict=True)
        )
        p1, p2 = m.rint(u1 - 0.5), m.rint(u2 - 0.5)
        return (p1, p2), (u1 - p1, u2 - p2), _parity(p1 + p2, m) > 0.0

    def pair(self, h1: Real, h2: Real, m: Functions) -> tuple[Pair, Separation]:
        """Two passes through the same hemisphere, and the longitude between their starts."""
        # A pass to the west starts at its other end
        i, j = h1 + (0.5 - 0.5 * self.way[0]), h2 + (0.5 - 0.5 * self.way[1])
        between = self.between(i, j, m)
        # The middle of the flatter pass lies in the west of the middle of the other one, or in the
        # east. Next to a crossing on the equator the starts of both passes do not decide it
        more = 0.5 * (abs(self.lost[1]) - abs(self.lost[0]))
        east = between.sin - more * (1.0 - between.versine)
        rise = m.copysign(1.0, -(east * self.steep))
        return (i, j, _parity(h1, m), rise), between

    def nearest(self, m: Functions) -> tuple[Four, Real]:
        """The nearest crossing if its lengths add up to less than half a pass of each geodesic, and
        whether they do.

        The great circles show which of the neighboring passes have it. Errors of this choice do no
        harm, because every crossing with such lengths is the nearest one."""
        (p1, p2), (u1, u2), same = self.given(m)
        along, across = m.copysign(1.0, u1 + u2 - 1.0), m.copysign(1.0, u1 - u2)
        a, b = self.lines
        best: Pair = (0.0, 0.0, 0.0, 0.0)
        cost: Real = math.inf
        # The same passes and their neighbors, or one pass and a neighbor of the other one
        for d1, d2 in (
            (0.0, m.where(same, 0.0, 1.0)),
            (m.where(same, along, 0.0), m.where(same, along, -1.0)),
            (m.where(same, across, 1.0), m.where(same, -across, 0.0)),
            (m.where(same, 0.0, -1.0), 0.0),
        ):
            pair, between = self.pair(p1 + d1, p2 + d2, m)
            i, j, _, rise = pair
            sin, versine = between.sin, between.versine
            values = (
                b.ca * sin,
                self.angle - a.sa * b.ca * versine,
                a.ca * sin,
                self.angle + a.ca * b.sa * versine,
            )
            sign = self.sign(values, rise, m)
            n1, d1_, n2, d2_ = (sign * x for x in values)
            arc1, arc2 = m.atan2(n1, d1_) / PI, m.atan2(n2, d2_) / PI
            s1 = (i + self.way[0] * arc1) * self.length[0] - self.start[0]
            s2 = (j + self.way[1] * arc2) * self.length[1] - self.start[1]
            total = abs(s1) + abs(s2)
            less = total < cost
            cost = m.where(less, total, cost)
            i0, j0, side0, rise0 = best
            best = (
                m.where(less, i, i0),
                m.where(less, j, j0),
                m.where(less, pair[2], side0),
                m.where(less, rise, rise0),
            )
        hit, sine = self.crossing(best, m)
        # One millimeter is left for rounding errors
        half = 0.5 * (self.length[0] + self.length[1]) - 1e-3
        return hit, (abs(hit[2]) + abs(hit[3]) <= half) & (sine > _PARALLEL)

    def nearest_of_neighbors(self, m: Functions) -> tuple[Four, Real]:
        """The nearest crossing on the passes of the given points and on those before and behind
        them, and whether all other passes are farther away."""
        (p1, p2), (u1, u2), same = self.given(m)
        best: Four = _NONE
        cost: Real = math.inf
        good: Real = True
        # Five pairs if both points lie in the same hemisphere, otherwise four and one of them again
        for d1, d2 in (
            (0.0, m.where(same, 0.0, 1.0)),
            (m.where(same, 1.0, 0.0), m.where(same, 1.0, -1.0)),
            (m.where(same, -1.0, 1.0), m.where(same, -1.0, 0.0)),
            (m.where(same, 1.0, -1.0), m.where(same, -1.0, 0.0)),
            (m.where(same, -1.0, 0.0), 1.0),
        ):
            hit, sine = self.crossing(self.pair(p1 + d1, p2 + d2, m)[0], m)
            good = good & (sine > _PARALLEL)
            total = abs(hit[2]) + abs(hit[3])
            less = total < cost
            cost = m.where(less, total, cost)
            lat, lon, s1, s2 = (m.where(less, x, y) for x, y in zip(hit, best, strict=True))
            best = lat, lon, s1, s2
        # The shortest way that leaves these passes, less one millimeter for rounding errors
        way1 = (1.0 + m.minimum(u1, 1.0 - u1)) * self.length[0]
        way2 = (1.0 + m.minimum(u2, 1.0 - u2)) * self.length[1]
        return best, good & (cost <= m.minimum(way1, way2) - 1e-3)

    def on_segments(self, length1: Real, length2: Real, m: Functions) -> tuple[Four, Real]:
        """The crossing of two segments that start at the given points, or NaN, and whether the
        result is certain. Both segments have to be shorter than a pass by at least one millimeter.

        Then each of them touches at most two passes, so only two pairs of passes through the same
        hemisphere are left. The ways between different crossings are longer than both segments, so
        at most one crossing lies on both. If a segment starts on the equator, its start belongs to
        the passes on both sides. This matters if the other geodesic is the equator, which rounding
        errors can move to either side."""
        (p1, p2), _, same = self.given(m, _MARGIN)
        q1, q2 = p1 + 1.0, p2 + 1.0
        found: Four = _NONE
        good = m.minimum(self.length[0] - length1, self.length[1] - length2) > 2.0 * _MARGIN
        for h1, h2 in ((m.where(same, p1, q1), p2), (m.where(same, q1, p1), q2)):
            hit, sine = self.crossing(self.pair(h1, h2, m)[0], m)
            good = good & (sine > _PARALLEL)
            hit, inside = _on_both(hit, length1, length2, m)
            lat, lon, s1, s2 = (m.where(inside, x, y) for x, y in zip(hit, found, strict=True))
            found = lat, lon, s1, s2
        return found, good


def _on_both(hit: Four, length1: Real, length2: Real, m: Functions) -> tuple[Four, Real]:
    """A crossing with lengths that are clamped to two segments, and whether it lies on both."""
    lat, lon, s1, s2 = hit
    inside = (
        (s1 >= -_TOLERANCE)
        & (s1 <= length1 + _TOLERANCE)
        & (s2 >= -_TOLERANCE)
        & (s2 <= length2 + _TOLERANCE)
    )
    s1, s2 = m.minimum(m.maximum(s1, 0.0), length1), m.minimum(m.maximum(s2, 0.0), length2)
    return (lat + 0.0, lon, s1 + 0.0, s2 + 0.0), inside


# --------------------------------------------------------------------------------------------------
# All pairs of passes
# --------------------------------------------------------------------------------------------------


def _parts(angle: float) -> int:
    """An angle of up to half a revolution as an integer modulo ``2^64``."""
    return int(angle * (_HALF / PI)) % _TURN


class Grid:
    """All pairs of passes of two geodesics."""

    def __init__(self, lines: Lines, lon: float) -> None:
        """``lon`` is the longitude of the first given point in degrees."""
        self.passes = passes = Passes.of(lines, lon, FLOAT)
        sin, cos = passes.apart
        sign = passes.way[0] * passes.way[1]
        self.apart = _parts(math.atan2(sign * sin, sign * cos))
        self.turn = [_HALF - _parts(abs(x)) for x in passes.lost]

    def _blur(self, first: Range, second: Range) -> float:
        """How far rounding errors can move a crossing next to the equator, in meters. The errors of
        the longitudes are below ``2e-15``, and below ``1e-17`` for each pass on the way. An angle
        ``theta`` between the geodesics enlarges them by up to ``1 / sin(theta)``. One pass is
        always sufficient."""
        size, angle = max(map(abs, first + second)), abs(self.passes.angle)
        most = float(min(self.passes.length))
        return min((4e-8 + 1e-17 * size) / angle, most) if angle else most

    def _numbers(self, i: int, limits: Range, blur: float) -> range:
        """The passes that can have a crossing with a length in the range. Behind the ends of the
        range they include every pass whose crossing can lie in the range because of rounding
        errors."""
        # The crossings are compared with the range later
        start, length = self.passes.start[i], self.passes.length[i]
        low, high = limits[0] - 1e-3 - blur, limits[1] + 1e-3 + blur
        return range(round((start + low) / length - 0.5), round((start + high) / length - 0.5) + 1)

    def rows(
        self, first: Range, second: Range, most: float = math.inf
    ) -> Iterator[tuple[float, list[Pair]]]:
        """The pairs that cross for each pass of the first geodesic, together with the earliest
        length on the first geodesic that can come from that pass or a later one. Both lengths
        together are not longer than ``most``."""
        west1, west2 = (int(x < 0.0) for x in self.passes.way)
        turn1, turn2 = self.turn
        first_is_steep = self.passes.steep > 0.0
        steep, flat = (turn1, turn2) if first_is_steep else (turn2, turn1)
        blur = self._blur(first, second)
        others = self._numbers(1, second, blur)
        for h1 in self._numbers(0, first, blur):
            start = h1 * self.passes.length[0] - self.passes.start[0]
            if most < math.inf:
                # What the shortest way to this pass leaves for the second geodesic
                rest = most - max(start, -start - self.passes.length[0], 0.0) + blur
                others = self._numbers(1, (max(second[0], -rest), min(second[1], rest)), blur)
            # A pass to the west starts at its other end
            i = h1 + west1
            row = self.apart + (i * turn1 if west1 else -i * turn1)
            side = -1.0 if h1 & 1 else 1.0
            found: list[Pair] = []
            # Passes through the same hemisphere
            for h2 in range(others.start + ((h1 ^ others.start) & 1), others.stop, 2):
                j = h2 + west2
                x = row + (-j * turn2 if west2 else j * turn2)
                x = (x if first_is_steep else -x) % _TURN
                if x + flat >= _TURN:
                    found.append((float(i), float(j), side, 1.0))
                elif steep - flat <= x < steep:
                    found.append((float(i), float(j), side, -1.0))
            yield start - blur, found

    def best(self, first: Range, second: Range) -> Crossing4 | None:
        """The crossing in two ranges that is nearest to the middles of both, or None if both
        geodesics are the same up to rounding errors."""
        middle1, middle2 = 0.5 * (first[0] + first[1]), 0.5 * (second[0] + second[1])
        cost, result = math.inf, _NONE
        for _, row in self.rows(first, second):
            for pair in row:
                try:
                    hit, sine = self.passes.crossing(pair, FLOAT)
                except ZeroDivisionError:
                    return None
                if sine <= _PARALLEL:
                    return None
                total = abs(hit[2] - middle1) + abs(hit[3] - middle2)
                if total < cost and _within(hit[2], first, hit[3], second):
                    cost, result = total, hit
        return result

    def all(
        self, first: Range, second: Range, most: float, max_hits: int, nearest: Crossing4 | None
    ) -> FloatArray:
        """The crossings with the smallest lengths on the first geodesic in the order of these
        lengths, as an array with four rows.

        ``nearest`` is the nearest crossing, computed from the given points. It is more accurate
        next to them."""
        if max_hits <= 0:
            return np.empty((4, 0), dtype=np.float64)
        kept: FloatArray = np.empty((4, 0), dtype=np.float64)
        pairs: list[Pair] = []

        def solve() -> None:
            nonlocal kept
            i, j, side, rise = np.array(pairs, dtype=np.float64).T
            with np.errstate(all="ignore"):
                hit, sine = self.passes.crossing((i, j, side, rise), ARRAY)
            columns = np.stack(np.broadcast_arrays(*hit))
            if nearest is not None:
                # Different crossings are 40,000 km apart
                same = abs(columns[2] - nearest[2]) + abs(columns[3] - nearest[3]) < 1e6
                columns[:, same] = np.array(nearest)[:, None]
            inside = _within(columns[2], first, columns[3], second)
            inside &= abs(columns[2]) + abs(columns[3]) <= most + _TOLERANCE
            columns = columns[:, (sine > _PARALLEL) & inside]
            if columns.shape[1] == 0:
                return
            merged = columns if kept.shape[1] == 0 else np.concatenate((kept, columns), axis=1)
            order = np.argsort(merged[2], kind="stable")
            kept = merged[:, order[:max_hits]]

        for lower, row in self.rows(first, second, most):
            # The crossings of this pass do not lie before its start, up to rounding errors
            if kept.shape[1] == max_hits and float(kept[2, -1]) <= lower:
                break
            pairs += row
            if len(pairs) >= _BATCH:
                solve()
                pairs = []
        if pairs:
            solve()
        return kept


def _within(s1: Real, first: Range, s2: Real, second: Range) -> Real:
    """Whether both lengths lie in their ranges, with a tolerance."""
    return (
        (s1 >= first[0] - _TOLERANCE)
        & (s1 <= first[1] + _TOLERANCE)
        & (s2 >= second[0] - _TOLERANCE)
        & (s2 <= second[1] + _TOLERANCE)
    )


# --------------------------------------------------------------------------------------------------
# The nearest crossing
# --------------------------------------------------------------------------------------------------


def _nearest(lines: Lines, lat1: Real, lon1: Real, m: Functions) -> tuple[Four, Real]:
    """The nearest crossing from two samples that start at the given points, and whether it is
    complete."""
    c = lines.crossing(lines.nearer(m), m)
    lat, lon = c.position(lon1, m)
    # The first point itself
    still = (c.s1 == 0.0) & c.regular
    lat, lon = m.where(still, lat1, lat), m.where(still, wrap(lon1, m), lon)
    good = c.regular & (abs(c.s1) + abs(c.s2) <= _NEAREST) & (c.sine > _PARALLEL)
    return (lat + 0.0, lon, c.s1 + 0.0, c.s2 + 0.0), good


def _lines(x: Sequence[Real], m: Functions) -> Lines:
    lat1, lon1, azi1, lat2, lon2, azi2 = x
    p, q = point(lat1, lon1, SERIES, m), point(lat2, lon2, SERIES, m)
    return from_azimuths(p, azi1, q, azi2, m)


def _valid(x: Sequence[FloatArray]) -> BoolArray:
    """Whether latitudes and angles can be used as they are."""
    lat1, lon1, azi1, lat2, lon2, azi2 = x
    size = np.maximum(np.maximum(abs(lon1), abs(lon2)), np.maximum(abs(azi1), abs(azi2)))
    good: BoolArray = (abs(lat1) <= 90.0) & (abs(lat2) <= 90.0) & (size <= MANY_TURNS)
    return good


def _nearest_from_points(*x: FloatArray) -> tuple[Four, BoolArray]:
    values, good = _nearest(_lines(x, ARRAY), x[0], x[1], ARRAY)
    return values, good & _valid(x)


def _nearest_from_passes(*x: FloatArray) -> tuple[Four, BoolArray]:
    values, good = Passes.of(_lines(x, ARRAY), x[1], ARRAY).nearest(ARRAY)
    return values, good & _valid(x)


def _nearest_of_neighbors(*x: FloatArray) -> tuple[Four, BoolArray]:
    values, good = Passes.of(_lines(x, ARRAY), x[1], ARRAY).nearest_of_neighbors(ARRAY)
    return values, good & _valid(x)


def _reduced(x: tuple[float, ...]) -> tuple[float, ...] | None:
    """The coordinates and azimuths with angles of a few revolutions, or None if they are not
    valid."""
    lat1, lon1, azi1, lat2, lon2, azi2 = x
    angles = lon1, azi1, lon2, azi2
    if not (abs(lat1) <= 90.0 and abs(lat2) <= 90.0 and all(map(math.isfinite, angles))):
        return None
    if max(map(abs, angles)) > MANY_TURNS:
        lon1, azi1, lon2, azi2 = (math.remainder(angle, 360.0) for angle in angles)
    return lat1, lon1, azi1, lat2, lon2, azi2


def _attempt(solve: Callable[[], tuple[Four, Real]]) -> Crossing4 | None:
    """The result of a method, or None if it is not complete."""
    try:
        values, good = solve()
    except ZeroDivisionError:
        return None
    return values if good else None


def nearest_crossing(
    lat1: float, lon1: float, azi1: float, lat2: float, lon2: float, azi2: float
) -> Crossing4:
    """Latitude, longitude, and both lengths of the nearest crossing of two geodesics, each of them
    given by a point and an azimuth in degrees. All results are NaN if there is none."""
    x = _reduced((lat1, lon1, azi1, lat2, lon2, azi2))
    if x is None:
        return _NONE
    lines, lon = _lines(x, FLOAT), x[1]
    known = _attempt(lambda: _nearest(lines, lat1, lon, FLOAT))
    if known is not None:
        return known
    grid = Grid(lines, lon)
    for method in (grid.passes.nearest, grid.passes.nearest_of_neighbors):
        known = _attempt(partial(method, FLOAT))
        if known is not None:
            return known
    best: Crossing4 | None = _NONE
    for size in _RANGES:
        best = grid.best((-size, size), (-size, size))
        # No crossing outside of a range is nearer than its size
        if best is None or abs(best[2]) + abs(best[3]) <= size:
            break
    return best or _NONE


def nearest_crossings(columns: Sequence[FloatArray], out: Sequence[FloatArray]) -> None:
    """The same for arrays with one dimension."""
    kernels = [_nearest_from_points, _nearest_from_passes, _nearest_of_neighbors]
    in_blocks(kernels, nearest_crossing, columns, out)


def crossings_within(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    first: Range,
    second: Range,
    most: float,
    max_hits: int,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Latitudes, longitudes, and both lengths of all crossings with lengths in two ranges and with
    ``|s1| + |s2| <= most``, in the order of the lengths on the first geodesic."""
    x = _reduced((lat1, lon1, azi1, lat2, lon2, azi2))
    ranges = all(-_LONGEST_WAY <= low <= high <= _LONGEST_WAY for low, high in (first, second))
    if ranges and not math.isnan(most):
        # No length is larger than the sum
        first, second = ((max(low, -most), min(high, most)) for low, high in (first, second))
        ranges = first[0] <= first[1] and second[0] <= second[1]
    if x is None or not ranges or math.isnan(most) or max_hits <= 0:
        hits = np.empty((4, 0), dtype=np.float64)
    else:
        lines, lon = _lines(x, FLOAT), x[1]
        nearest = _attempt(lambda: _nearest(lines, lat1, lon, FLOAT))
        hits = Grid(lines, lon).all(first, second, most, max_hits, nearest)
    lats, lons, s1, s2 = (column.copy() for column in hits)
    return lats, lons, s1, s2


# --------------------------------------------------------------------------------------------------
# Segments
# --------------------------------------------------------------------------------------------------

_Way = tuple[Real, Real, Real]
"""Sine and cosine of the azimuth at the first point, and the length."""


def _between(p: Point, d: _Way, q: Point, e: _Way, m: Functions) -> tuple[Four, Real]:
    """The crossing of two segments from two samples that start at the first points, and whether it
    is complete."""
    (sa1, ca1, length1), (sa2, ca2, length2) = d, e
    lines = from_directions(p, (sa1, ca1), q, (sa2, ca2), m)
    sign = lines.ahead(m)
    c = lines.crossing(sign, m)
    lat, lon = c.position(p.lon, m)
    hit, inside = _on_both((lat, lon, c.s1, c.s2), length1, length2, m)
    lat, lon, s1, s2 = (m.where(inside, x, math.nan) for x in hit)
    good = (
        c.regular
        & lines.only(sign, c.arcs, length1, length2, m)
        & (c.sine > _PARALLEL)
        & (m.maximum(length1, length2) <= _LONGEST)
    )
    return (lat, lon, s1, s2), good


def _between_from_passes(p: Point, d: _Way, q: Point, e: _Way, m: Functions) -> tuple[Four, Real]:
    """The same for segments that are almost parallel, or almost half of the circumference long."""
    (sa1, ca1, length1), (sa2, ca2, length2) = d, e
    lines = from_directions(p, (sa1, ca1), q, (sa2, ca2), m)
    return Passes.of(lines, p.lon, m).on_segments(length1, length2, m)


def _or_common_end(
    hit: Four, x: Sequence[Real], length1: Real, length2: Real, m: Functions
) -> Four:
    """The crossing of two segments whose ends have the coordinates ``x``, or their common end if
    they have exactly one.

    Such an end is the only crossing on both segments (``docs/derivation.md``, Theorem 27). At small
    angles rounding errors could place it outside of them."""
    found, count = hit, 0.0
    for i, s1 in ((0, 0.0), (2, length1)):
        for k, s2 in ((4, 0.0), (6, length2)):
            same = same_place(x[i], x[i + 1], x[k], x[k + 1], m)
            end = x[i] + 0.0, wrap(x[i + 1], m), s1, s2
            lat, lon, way1, way2 = (m.where(same, u, v) for u, v in zip(end, found, strict=True))
            found = lat, lon, way1, way2
            count = count + m.where(same, 1.0, 0.0)
    lat, lon, way1, way2 = (m.where(count == 1.0, u, v) for u, v in zip(found, hit, strict=True))
    return lat, lon, way1, way2


def _segments(solve: Callable[..., tuple[Four, Real]]) -> Callable[..., tuple[Four, BoolArray]]:
    """One of these methods for the coordinates of the ends in arrays."""

    def kernel(*x: FloatArray) -> tuple[Four, BoolArray]:
        points = [point(x[i], x[i + 1], SERIES, ARRAY) for i in (0, 2, 4, 6)]
        p1, p2, p3, p4 = points
        d, e = directions(p1, p2, SERIES), directions(p3, p4, SERIES)
        values, good = solve(p1, d, p3, e, ARRAY)
        if np.any(((x[0] == x[4]) | (x[0] == x[6])) | ((x[2] == x[4]) | (x[2] == x[6]))):
            values = _or_common_end(values, x, d[2], e[2], ARRAY)
        for p in points:
            good = good & (abs(p.lat) <= 90.0) & (abs(p.lon) <= MANY_TURNS)
        return values, good

    return kernel


def segment_crossing(*x: float) -> Crossing4:
    """Latitude, longitude, and the lengths from the first points of the crossing of two segments,
    each of them given by the coordinates of two points."""
    if not (max(map(abs, x[::2])) <= 90.0 and all(map(math.isfinite, x))):
        return _NONE
    if max(map(abs, x[1::2])) > MANY_TURNS:
        x = tuple(math.remainder(v, 360.0) if i % 2 else v for i, v in enumerate(x))
    d, e = direction(*x[:4]), direction(*x[4:])
    if d is None or e is None:
        return _NONE
    p, q = point(x[0], x[1], SERIES, FLOAT), point(x[4], x[5], SERIES, FLOAT)
    hit: Crossing4 | None = None
    for method in (_between, _between_from_passes):
        hit = hit or _attempt(partial(method, p, d, q, e, FLOAT))
    if hit is None:
        grid = Grid(from_directions(p, d[:2], q, e[:2], FLOAT), p.lon)
        hit = grid.best((0.0, d.length), (0.0, e.length))
        if hit is None:
            # Both segments belong to the same geodesic
            return _NONE
        lat, lon, s1, s2 = hit
        hit = lat, lon, min(max(s1, 0.0), d.length), min(max(s2, 0.0), e.length)
    if x[0] in (x[4], x[6]) or x[2] in (x[4], x[6]):
        return _or_common_end(hit, x, d.length, e.length, FLOAT)
    return hit


def segment_crossings(columns: Sequence[FloatArray], out: Sequence[FloatArray]) -> None:
    """The same for arrays with one dimension."""
    kernels = [_segments(_between), _segments(_between_from_passes)]
    in_blocks(kernels, segment_crossing, columns, out)
