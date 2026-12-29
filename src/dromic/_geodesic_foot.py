"""The point of a WGS84 geodesic next to a given point, from two samples and without iteration.

Python mirror of ``dromic-core/src/geometry/geodesic_foot.rs``. All formulas are written once and
serve both single floats (with :mod:`math`) and arrays (with NumPy).

At the foot, the geodesic to the given point is perpendicular to the first one. On the auxiliary
sphere both are great circles that meet at a right angle (:mod:`dromic._geodesic_lines`). Let
``omega`` be the difference of the longitudes of the base point and the given point on the sphere,
measured over the foot. The right triangle is an elementary function of ``omega``, and the
difference of the longitudes on the ellipsoid is::

    lambda(omega) = omega - Gamma(omega)
    Gamma = e^2 (S int d sigma / (1 + w) + S' int d chi / (1 + w))

with the arc ``sigma`` from the base point to the foot, the arc ``chi`` from the foot to the given
point, and ``S = cos(beta) sin(alpha)`` and ``S' = cos(beta) cos(alpha)`` at the foot. The slope has
a closed form as well::

    d lambda / d omega = M w / cos(chi)

with the geodesic scale ``M`` of the way from the foot to the given point and ``w`` at the foot.

- **First sample**, ``omega = lambda_13``. Its value and its slope, and the leading term of the
  curvature, give ``omega_0``.
- **Second sample**, ``omega_0``. The first and the second variation remove the gap
  ``delta = Gamma(omega_0) - (omega_0 - lambda_13)`` that is left. Both distances follow from this
  sample.

The problem is singular if the given point is a focal point of the geodesic, which happens only next
to the poles of its great circle, a quarter of a revolution away. Let ``rho`` be the distance to the
next pole in the Mercator plane of the sphere. A third sample is taken for ``rho < 0.4``. For
``rho < 0.1`` fixed samples of the distance itself replace the formulas (:func:`nearest_on_curve`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial
from typing import NamedTuple, Protocol

import numpy as np

from dromic._constants import WGS84_F
from dromic._geodesic_lines import (
    DEG2RAD,
    MANY_TURNS,
    PI,
    RAD2DEG,
    SERIES,
    Along,
    Arc,
    BoolArray,
    Line,
    arcsin_small,
    coincident,
    direction,
    in_blocks,
    linear,
    separation,
)
from dromic._geodesic_numpy import (
    geodesic_distance_scalar_math,
    geodesic_inverse_full_scalar_math,
)
from dromic._inverse_samples import (
    ARRAY,
    FLOAT,
    ArcIntegral,
    Functions,
    Point,
    Real,
    arc_integral,
    directions,
    distances,
    excess,
    mean_value,
    point,
    rotation,
    taken,
)
from dromic._types import FloatArray

_EP2: float = SERIES.ep2
ROUGH_REDUCED: ArcIntegral = arc_integral(
    [0.0, _EP2, -0.5 * _EP2**2, 0.375 * _EP2**3, 0.0, 0.0, 0.0, 0.0, 0.0], 2
)
"""Integral of ``e'^2 z / (1 + e'^2 z)^(1/2)`` with an error of about ``1e-9``."""
_FAR: float = 0.0256
_NOT_FOCAL: float = 0.0001
"""Two samples are sufficient for a distance of 0.4 from the pole of the geodesic in the Mercator
plane, and three for a distance of 0.1. These are the fourth powers."""
_HALF_WAY: float = 19_800_000.0
"""Farther along the geodesic the foot may lie in the other direction as well."""
_COARSE: int = 42
_FINE: int = 16
"""Samples of the first scan and of the second one."""

Foot2 = tuple[float, float]
_NONE: Foot2 = (math.nan, math.nan)


class Leg(NamedTuple):
    """A segment of a geodesic."""

    p1: Point
    p2: Point
    sa: Real
    ca: Real
    """Sine and cosine of the azimuth at the first point."""
    length: Real

    @classmethod
    def between(cls, lat1: float, lon1: float, lat2: float, lon2: float) -> Leg | None:
        """The segment between two points, or ``None`` if they coincide or are not valid."""
        if not (
            abs(lat1) <= 90.0 and abs(lat2) <= 90.0 and math.isfinite(lon1) and math.isfinite(lon2)
        ):
            return None
        lon1, lon2 = small(lon1), small(lon2)
        d = direction(lat1, lon1, lat2, lon2)
        if d is None:
            return None
        p1, p2 = point(lat1, lon1, SERIES, FLOAT), point(lat2, lon2, SERIES, FLOAT)
        return cls(p1, p2, d.sa, d.ca, d.length)

    def line(self) -> Line:
        return Line.of(self.p1.s, self.p1.c, self.sa, self.ca)

    # The arc on the auxiliary sphere is the parameter of the curve.

    def at(self, t: FloatArray) -> tuple[Point, FloatArray, FloatArray]:
        line, sin, cos = self.line(), np.sin(t), np.cos(t)
        s, g = line.at(sin, cos)
        x, y = line.c * cos - line.s * line.ca * sin, line.sa * sin
        c = np.hypot(x, y)
        gamma = line.gamma(t, s, g)
        lon = self.p1.lon + RAD2DEG * (np.arctan2(y, x) - gamma)
        inv = 1.0 / np.maximum(c, 1e-300)
        return on_sphere(s, c, lon), line.sin0 * inv, g * inv

    def length_to(self, t: float) -> float:
        line, sin, cos = self.line(), math.sin(t), math.cos(t)
        s, g = line.at(sin, cos)
        arc = Arc.of(sin, cos, 0.0, FLOAT).beside(t, FLOAT)
        meters: float = line.meters(arc, s, g, line.gamma(t, s, g), 0.0)
        return meters


def small(lon: float) -> float:
    """A longitude without many revolutions."""
    return math.remainder(lon, 360.0) if abs(lon) > MANY_TURNS else lon


def on_sphere(s: FloatArray, c: FloatArray, lon: FloatArray) -> Point:
    """Points with the given sine and cosine of the reduced latitude."""
    w = np.sqrt(1.0 - SERIES.e2 * (1.0 - s * s))
    return Point(RAD2DEG * np.arctan2(s, SERIES.f1 * c), lon, s, c, w / SERIES.f1 - 1.0)


# --------------------------------------------------------------------------------------------------
# Right triangles
# --------------------------------------------------------------------------------------------------


class _Triangle(NamedTuple):
    """The right triangle of one sample."""

    sin1: Real
    cos1: Real
    """Sine and cosine of the arc ``sigma`` along the geodesic."""
    sin2: Real
    cos2: Real
    """The same for the arc ``chi``, which is positive to the right."""
    s: Real
    g: Real
    """``sin(beta)`` and ``cos(beta) cos(alpha)`` at the foot."""
    g3: Real
    """``cos(beta) cos(alpha)`` of the perpendicular at the given point."""
    chi: Real
    """``S^2 + s^2 = cos(alpha_0)^2`` of the perpendicular."""


class _Foot(NamedTuple):
    """The two distances in meters, and the arc along the geodesic."""

    right: Real
    along: Real
    sigma: Real
    focal: Real
    far: Real
    """Next to a pole of the geodesic, and far enough from it for two samples."""


class _Problem(NamedTuple):
    """The geodesic through the base point, and the given point."""

    line: Line
    s3: Real
    z3: Real
    c2: Real
    """``cos(beta_3)^2``."""
    right: tuple[Real, Real, Real]
    ahead: tuple[Real, Real, Real]
    """Sine of ``chi``, and ``cos(chi)`` times the sine of ``sigma``, as linear functions of
    ``sin(omega)`` and ``1 - cos(omega)``."""
    cc: Real
    ss: Real
    """``cos(chi)`` times the cosine of ``sigma`` is ``ss + cc cos(omega)``."""
    sin: Real
    versine: Real

    @classmethod
    def of(cls, leg: Leg, p: Point, m: Functions) -> _Problem:
        base, line = leg.p1, leg.line()
        sep = separation(base, p, m)
        sc = base.s * p.c
        return cls(
            line,
            p.s,
            p.s * p.s,
            p.c * p.c,
            (-sep.near * line.sa, p.c * line.ca, -(sc * line.sa)),
            (sep.near * line.ca, p.c * line.sa, sc * line.ca),
            base.c * p.c,
            base.s * p.s,
            sep.sin,
            sep.versine,
        )

    def triangle(self, sin: Real, versine: Real, m: Functions) -> _Triangle:
        sin2 = linear(self.right, sin, versine)
        ahead = linear(self.ahead, sin, versine)
        up = (self.ss + self.cc) - self.cc * versine
        cos2 = m.sqrt(ahead * ahead + up * up)
        # A pole of the geodesic has the same distance from all of its points
        pole = cos2 == 0.0
        inv = 1.0 / m.where(pole, 1.0, cos2)
        sin1, cos1 = ahead * inv, m.where(pole, 1.0, up * inv)
        s, g = self.line.at(sin1, cos1)
        sin0 = self.line.sin0
        g3, chi = -(s * sin2 + sin0 * cos2), s * s + sin0 * sin0
        return _Triangle(sin1, cos1, sin2, cos2, s, g, g3, chi)

    def stretch(self, t: _Triangle, integral: Real, m: Functions) -> Real:
        """``1 / (1 - Gamma')``, from the integral of ``e'^2 z / (1 + e'^2 z)^(1/2)`` along the
        perpendicular."""

        def less(z: Real) -> Real:
            """``1 - w``."""
            y = SERIES.e2 * (1.0 - z)
            return y * (0.5 + y * (0.125 + y * (1.0 / 16.0 + y * (5.0 / 128.0))))

        products = less(self.z3) * (t.s * self.s3) - less(t.s * t.s) * (self.line.sin0 * t.g3)
        gap = products + SERIES.f1 * (t.s * t.g3) * integral
        whole = t.chi * t.cos2
        # Along the equator, w = 1 - f everywhere
        equator = whole == 0.0
        return m.where(equator, 1.0, whole) / m.where(equator, 1.0 - WGS84_F, whole - gap)

    def foot(self, turns: Real, three: bool, m: Functions) -> _Foot:
        """The foot from two samples or from three, after a number of revolutions."""
        e2, line, sin0 = SERIES.e2, self.line, self.line.sin0

        # First sample
        o = self.triangle(self.sin, self.versine, m)
        arc1, arc2 = Arc.of(o.sin1, o.cos1, turns, m), Arc.of(o.sin2, o.cos2, 0.0, m)

        def roughly(table: ArcIntegral) -> Real:
            """An integral along the perpendicular with a few digits."""
            a, h = table.a, table.h
            low, high = 2.0 * h[0][1] * o.chi + 2.0 * h[0][0], 2.0 * h[1][0]
            mean = (a[2] * o.chi + a[1]) * o.chi + a[0]
            first = (o.s * sin0) * (high * (o.s * o.s) + low)
            return mean * arc2.sigma - (first + (self.s3 * o.g3) * (high * self.z3 + low))

        along = line.roughly(arc1.sigma, o.s, o.g)
        gamma = e2 * (sin0 * along + o.g * roughly(SERIES.slope))
        u = self.stretch(o, roughly(ROUGH_REDUCED), m)
        # The derivatives of sigma, and the second derivative of S sigma + S' chi
        tan = o.sin2 / m.where(o.cos2 == 0.0, 1.0, o.cos2)
        d1 = sin0 + o.s * tan
        d2 = o.g * (d1 * tan + o.s * (tan * tan + 1.0))
        bend = sin0 * d2 - arc2.sigma * (o.g * d1 * d1 + o.s * d2) - 3.0 * (o.g * o.s) * d1
        step = gamma * u
        v = step + 0.25 * e2 * bend * u * (step * step)

        # Next samples
        cosine = 1.0 - self.versine
        for last in (False, True) if three else (True,):
            sv, vv = rotation(v)
            sin = self.sin + (cosine * sv - self.sin * vv)
            n = self.triangle(sin, self.versine + (self.sin * sv + cosine * vv), m)
            if three:
                arc1 = Arc.of(n.sin1, n.cos1, 0.0, m).beside(arc1.sigma, m)
                arc2 = Arc.of(n.sin2, n.cos2, 0.0, m)
            else:
                arc1 = arc1.plus(arcsin_small(n.sin1 * o.cos1 - n.cos1 * o.sin1))
                arc2 = arc2.plus(arcsin_small(n.sin2 * o.cos2 - n.cos2 * o.sin2))
            sigma = arc2.sigma
            table = SERIES.longitude
            mean = mean_value(table, n.chi)
            turned = Along.of(table, mean, n.chi, n.s, -sin0).to(sigma, self.s3, n.g3)
            gamma1, gamma2 = line.gamma(arc1.sigma, n.s, n.g), e2 * n.g * turned
            delta = (gamma1 + gamma2) - v
            table = SERIES.reduced
            mean = mean_value(table, n.chi)
            reduced = Along.of(table, mean, n.chi, n.s, -sin0).to(sigma, self.s3, n.g3)
            gap = self.stretch(n, reduced, m) * delta
            if not last:
                v = v + gap

        # First and second variation
        tan = n.sin2 / m.where(n.cos2 == 0.0, 1.0, n.cos2)
        d1 = sin0 + n.s * tan
        d2 = n.g * (d1 * tan + n.s * (tan * tan + 1.0))
        shift = d1 * gap
        y = e2 * (1.0 - n.s * n.s)
        w = 1.0 - y * (0.5 + y * (0.125 + y / 16.0))
        more1 = w * (shift + 0.5 * d2 * (gap * gap))
        more2 = n.g * delta - 0.5 * n.s * shift * delta
        table = SERIES.length
        rest = Along.of(table, excess(table, n.chi), n.chi, n.s, -sin0).to(sigma, self.s3, n.g3)
        quarter, size = (o.cos2 * o.cos2) * (o.cos2 * o.cos2), self.c2 * line.chi
        return _Foot(
            arc2.meters(more2 + (rest - n.g * gamma2)),
            line.meters(arc1, n.s, n.g, gamma1, more1),
            arc1.sigma,
            quarter < _NOT_FOCAL * size,
            quarter >= _FAR * size,
        )


# --------------------------------------------------------------------------------------------------
# Points next to a pole of the geodesic, and points that are farther away
# --------------------------------------------------------------------------------------------------


class Curve(Protocol):
    """A curve with a parameter."""

    def at(self, t: FloatArray) -> tuple[Point, Real, Real]:
        """The points of the curve, and sine and cosine of its azimuth there."""
        ...

    def length_to(self, t: float) -> float:
        """Length in meters from the first point."""
        ...


_THETA: FloatArray = (2.0 * np.arange(8, dtype=np.float64) + 1.0) * (PI / 16.0)
NODES: FloatArray = np.cos(_THETA)
WEIGHTS: FloatArray = np.where(np.arange(8) % 2 == 0, 1.0, -1.0) * np.sin(_THETA)
"""Chebyshev points ``cos(theta_j)`` with ``theta_j = (2 j + 1) pi / 16``, and the weights
``(-1)^j sin(theta_j)``."""


def quotient(values: FloatArray) -> float:
    """The zero of a function in ``-1 <= t <= 1`` from its values at :data:`NODES`."""
    zeros = np.flatnonzero(values == 0.0)
    if zeros.size:
        return float(NODES[zeros[0]])
    weights = WEIGHTS / values
    return min(max(float((weights @ NODES) / weights.sum()), -1.0), 1.0)


def _scan(curve: Curve, p: Point, t: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The distance in meters with its sign, positive to the right of the curve, and its
    derivative, the negative cosine of the angle between the curve and the geodesic to ``p``."""
    foot, sa, ca = curve.at(t)
    sb, cb, length = directions(foot, p, SERIES)
    return np.copysign(length, ca * sb - sa * cb), -(sa * sb + ca * cb)


def nearest_on_curve(curve: Curve, p: Point, start: float, end: float, more: float) -> Foot2:
    """Distances to the right of a curve and along it for the point between two parameters that is
    nearest to ``p``. If the distance has no minimum there, the search goes on by ``more`` in both
    directions.

    The derivative of the distance is known at all samples. Two scans find an interval where it
    changes its sign. There the quotient of two sums over eight samples gives the zero.
    """
    t = np.concatenate(([start - more], np.linspace(start, end, _COARSE - 2), [end + more]))
    with np.errstate(all="ignore"):
        distance, slope = _scan(curve, p, t)
        size = abs(distance)
        falls = (slope[:-1] < 0.0) & (slope[1:] >= 0.0)
        part = slope[:-1] / (slope[:-1] - slope[1:])
        estimate = size[:-1] + 0.5 * SERIES.a * np.diff(t) * slope[:-1] * part
        inner = falls.copy()
        inner[[0, -1]] = False
        if inner.any():
            falls = inner
        k = 1 + int(np.nanargmin(size[1:-1]))
        best = float(t[k]), float(distance[k])
        smallest = np.min(estimate, where=falls, initial=math.inf)
        # Every minimum that can be the smallest one
        for i in np.flatnonzero(falls & (estimate < smallest + 2e4)).tolist():
            fine = np.linspace(t[i], t[i + 1], _FINE)
            _, slope = _scan(curve, p, fine)
            for j in np.flatnonzero((slope[:-1] < 0.0) & (slope[1:] >= 0.0)).tolist():
                middle, half = 0.5 * (fine[j] + fine[j + 1]), 0.5 * (fine[j + 1] - fine[j])
                _, last = _scan(curve, p, half * NODES + middle)
                found = np.array([half * quotient(last) + middle])
                value, _ = _scan(curve, p, found)
                if abs(value[0]) <= abs(best[1]):
                    best = float(found[0]), float(value[0])
    return best[1], curve.length_to(best[0])


def _both_ways(leg: Leg, p: Point) -> Foot2 | None:
    """The nearest point after at most half a revolution in both directions. There is none for a
    point next to a pole of the geodesic."""
    problem = _Problem.of(leg, p, FLOAT)
    one = problem.foot(0.0, True, FLOAT)
    if one.focal:
        return None
    if abs(one.sigma) > PI:
        # On an ellipsoid the geodesic is not closed. Next to its far end both ways are possible.
        other = problem.foot(-math.copysign(1.0, one.sigma), True, FLOAT)
        if abs(other.right) < abs(one.right):
            one = other
    return one.right, one.along


# --------------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------------


def clamped(p1: Point, p2: Point, length: float, p: Point, right: float) -> Foot2:
    """The distances from the nearer end of a segment, on the given side."""
    d1 = geodesic_distance_scalar_math(p1.lat, p1.lon, p.lat, p.lon)
    d2 = geodesic_distance_scalar_math(p2.lat, p2.lon, p.lat, p.lon)
    side = -1.0 if right < 0.0 else 1.0
    return (side * d1 + 0.0, 0.0) if d1 <= d2 else (side * d2 + 0.0, length)


def distances_from_leg(leg: Leg, lat: float, lon: float, clamp: bool) -> Foot2:
    """Distances to the right of a segment and along it."""
    if not (abs(lat) <= 90.0 and math.isfinite(lon)):
        return _NONE
    p = point(lat, small(lon), SERIES, FLOAT)
    if coincident(leg.p1, p, FLOAT):
        return 0.0, 0.0
    if coincident(leg.p2, p, FLOAT):
        return 0.0, leg.length
    foot = _Problem.of(leg, p, FLOAT).foot(0.0, False, FLOAT)
    found: Foot2 | None = (foot.right, foot.along)
    if not (foot.far and abs(foot.along) <= _HALF_WAY):
        found = _both_ways(leg, p)
    if found is None and clamp:
        # Next to a pole of the geodesic, the segment can have a nearest point of its own
        a12 = geodesic_inverse_full_scalar_math(leg.p1.lat, leg.p1.lon, leg.p2.lat, leg.p2.lon)[3]
        right, along = nearest_on_curve(leg, p, 0.0, a12 * DEG2RAD, 0.0)
        return right + 0.0, min(max(along, 0.0), leg.length) + 0.0
    if found is None:
        found = nearest_on_curve(leg, p, -PI, PI, 0.02)
    right, along = found
    if clamp and not 0.0 <= along <= leg.length:
        return clamped(leg.p1, leg.p2, leg.length, p, right)
    return right + 0.0, along + 0.0


def finish(
    p1: Point,
    p2: Point,
    end: Real,
    p: Point,
    values: tuple[FloatArray, FloatArray],
    clamp: bool,
    ends_only: BoolArray | None = None,
    sure: BoolArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """The distances from the nearer end where the foot lies outside of a segment, and the ends of
    the segment themselves. A foot on the segment is certainly nearer than both ends for the
    elements ``sure``."""
    right, along = values
    if clamp:
        inside = (along >= 0.0) & (along <= end)
        if ends_only is not None:
            inside &= ~ends_only
        at = np.flatnonzero(~inside if sure is None else ~(inside & sure))
        if at.size:
            q, length = taken(p, at), end[at] if isinstance(end, np.ndarray) else end
            d1 = distances(taken(p1, at), q, SERIES)
            d2 = distances(taken(p2, at), q, SERIES)
            nearer = d1 <= d2
            distance = np.where(nearer, d1, d2)
            foot = inside[at] & (abs(right[at]) <= distance)
            at_end = np.where(nearer, 0.0 * d2, np.where(d1 > d2, length, np.nan))
            along[at] = np.where(foot, along[at], at_end)
            side = np.where(right[at] < 0.0, -distance, distance)
            right[at] = np.where(foot, right[at], side)
    at_start, at_end = coincident(p1, p, ARRAY), coincident(p2, p, ARRAY)
    right = np.where(at_start | at_end, 0.0, right) + 0.0
    along = np.where(at_start, 0.0, np.where(at_end, end, along)) + 0.0
    return right, along


def _block(
    leg: Leg, clamp: bool, three: bool, p: Point
) -> tuple[tuple[FloatArray, ...], BoolArray]:
    foot = _Problem.of(leg, p, ARRAY).foot(0.0, three, ARRAY)
    good = ~foot.focal if three else foot.far
    good = good & (abs(foot.along) <= _HALF_WAY)
    values = finish(leg.p1, leg.p2, leg.length, p, (foot.right, foot.along), clamp)
    for q in (leg.p1, leg.p2, p):
        good = good & (abs(q.lat) <= 90.0) & (abs(q.lon) <= MANY_TURNS)
    return values, good & ~np.isnan(values[0] + values[1])


def _from_leg(
    leg: Leg, clamp: bool, three: bool, lat: FloatArray, lon: FloatArray
) -> tuple[tuple[FloatArray, ...], BoolArray]:
    return _block(leg, clamp, three, point(lat, lon, SERIES, ARRAY))


def distances_from_leg_arrays(
    leg: Leg, lat: FloatArray, lon: FloatArray, clamp: bool, out: Sequence[FloatArray]
) -> None:
    """The same for arrays of points with one dimension."""
    kernels = [partial(_from_leg, leg, clamp, three) for three in (False, True)]
    in_blocks(kernels, partial(_single_from_leg, leg, clamp), (lat, lon), out)


def _single_from_leg(leg: Leg, clamp: bool, lat: float, lon: float) -> Foot2:
    return distances_from_leg(leg, lat, lon, clamp)


def _between(clamp: bool, three: bool, *x: FloatArray) -> tuple[tuple[FloatArray, ...], BoolArray]:
    p1, p2, p = (point(x[i], x[i + 1], SERIES, ARRAY) for i in (0, 2, 4))
    return _block(Leg(p1, p2, *directions(p1, p2, SERIES)), clamp, three, p)


def _single(clamp: bool, *x: float) -> Foot2:
    leg = Leg.between(*x[:4])
    return _NONE if leg is None else distances_from_leg(leg, x[4], x[5], clamp)


def distances_from_segments(
    columns: Sequence[FloatArray], clamp: bool, out: Sequence[FloatArray]
) -> None:
    """The same for arrays with the coordinates of the ends of the segments, and of the points."""
    kernels = [partial(_between, clamp, three) for three in (False, True)]
    in_blocks(kernels, partial(_single, clamp), columns, out)
