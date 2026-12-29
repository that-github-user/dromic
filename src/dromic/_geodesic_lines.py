"""Crossings of two geodesics of WGS84 from two samples, without iteration.

Python mirror of ``dromic-core/src/geometry/geodesic_lines.rs``. All formulas are written once and
serve both single floats (with :mod:`math`) and arrays (with NumPy).

Every geodesic belongs to a great circle of the auxiliary sphere with the same reduced latitudes
``beta`` and the same azimuths ``alpha``. Two geodesics cross if their great circles cross and if
both ways to the crossing give the same longitude. Let ``omega`` be the difference of the longitudes
of the two given points on the sphere. The crossing of the great circles is an elementary function
of ``omega``, and the difference of the longitudes on the ellipsoid is::

    lambda(omega) = omega - Gamma(omega)
    Gamma = e^2 (S_1 int d sigma / (1 + w) - S_2 int d sigma / (1 + w))

with ``S = cos(beta) sin(alpha)``, ``w^2 = 1 - e^2 cos(beta)^2``, and the integrals along both
geodesics from the given points to the crossing. The slope has a closed form::

    d lambda / d omega = w(beta) at the crossing,   1 - f <= w <= 1

for every pair of geodesics and every angle between them. Therefore two samples are enough:

- **First sample**, ``omega = lambda_12``. Its value, its slope, and the curvature of ``Gamma``,
  which has a closed form as well, give ``omega_0 = lambda_12 + v_0``.
- **Second sample**, ``omega_0``. The first variation closes the gap
  ``delta = Gamma(omega_0) - v_0`` that is left,
  ``d s_i = a cos(beta) cos(alpha_j) / sin(alpha_1 - alpha_2) delta``, and the second variation,
  which has a closed form as well, removes the next term.

Let ``kappa = |sin(alpha_1 - alpha_2)| / sqrt(1 - (S_1^2 + S_2^2) / 2)`` with the angle at the
crossing. It is small if the geodesics are almost parallel. In this case the problem starts from the
points where both geodesics cross the equator, and a third sample is taken. Then
``|Gamma| <= pi f kappa``, however small the angle is.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from dromic._constants import WGS84_A, WGS84_F
from dromic._geodesic_numpy import geodesic_inverse_scalar_math
from dromic._inverse_samples import (
    ARRAY,
    FLOAT,
    ArcIntegral,
    Functions,
    InverseSeries,
    Point,
    Real,
    coefficients,
    difference,
    directions,
    excess,
    inverse_samples,
    inverse_series,
    mean_value,
    point,
    rotation,
    sine_of_reduced,
)
from dromic._types import FloatArray

BoolArray = NDArray[np.bool_]
Indices = NDArray[np.intp]


def _wgs84() -> InverseSeries:
    series = inverse_series(WGS84_A, WGS84_F)
    assert series is not None
    return series


SERIES: InverseSeries = _wgs84()
_NEAREST: float = 19_970_000.0
"""A crossing with ``|s1| + |s2|`` below ``pi b`` is the nearest one (Karney 2024)."""
_REGULAR: float = 1024.0
_ALMOST_REGULAR: float = 16.0
"""Two samples are sufficient for ``|Gamma| <= kappa / 32``, and three for
``|Gamma| <= kappa / 4``."""
_PARALLEL: float = 1e-12
"""Geodesics with a smaller sine of the angle between them do not cross."""
_TOLERANCE: float = 1e-6
"""Tolerance in meters at the ends of a segment."""
_LONGEST: float = 19_300_000.0
"""Longest segment in meters that ends well before the antipode."""
MANY_TURNS: float = 36_000.0
"""Longitudes and azimuths beyond this value in degrees are reduced before."""
_BLOCK: int = 8192
PI: float = math.pi
TAU: float = 2.0 * math.pi
DEG2RAD: float = math.pi / 180.0
RAD2DEG: float = 180.0 / math.pi

Crossing4 = tuple[float, float, float, float]
_NONE: Crossing4 = (math.nan, math.nan, math.nan, math.nan)


# --------------------------------------------------------------------------------------------------
# Geodesics
# --------------------------------------------------------------------------------------------------


def _end(h: tuple[Real, ...], s: Real, g: Real) -> Real:
    h0, h1, h2, h3, h4 = h
    z, sg = s * s, s * g
    return (sg + sg) * ((((h4 * z + h3) * z + h2) * z + h1) * z + h0)


class Along(NamedTuple):
    """An integral along one geodesic, ``mean sigma - 2 [s g h(s^2)]`` with ``s = sin(beta)`` and
    ``g = cos(beta) cos(alpha)``."""

    mean: Real
    h: tuple[Real, ...]
    start: Real
    """``2 s g h`` at the given point."""

    @classmethod
    def of(cls, table: ArcIntegral, mean: Real, chi: Real, s: Real, g: Real) -> Along:
        h = coefficients(table, chi)
        return cls(mean, h, _end(h, s, g))

    def to(self, sigma: Real, s: Real, g: Real) -> Real:
        """The integral from the given point to the point with ``s`` and ``g`` at ``sigma``."""
        return self.mean * sigma + (self.start - _end(self.h, s, g))


class Arc(NamedTuple):
    """An arc ``sigma = k pi + r``."""

    k: Real
    r: Real
    sigma: Real

    @classmethod
    def of(cls, sin: Real, cos: Real, turns: Real, m: Functions) -> Arc:
        """``atan2(sin, cos)`` for a point of the unit circle, and a number of revolutions."""
        sign, back = m.copysign(1.0, sin), cos < 0.0
        r = sign * m.atan2(abs(sin), abs(cos))
        r = m.where(back, -r, r)
        k = m.where(back, sign, 0.0) + 2.0 * turns
        return cls(k, r, k * PI + r)

    def meters(self, rest: Real) -> Real:
        """The length ``a (sigma + rest)`` in meters."""
        high, low = SERIES.half_turn
        return self.k * high + (SERIES.a * self.r + (self.k * low + SERIES.a * rest))

    def plus(self, d: Real) -> Arc:
        """The arc that is longer by ``d``."""
        return Arc(self.k, self.r + d, self.sigma + d)

    def turned(self, turns: Real) -> Arc:
        """The arc with more revolutions."""
        k = self.k + 2.0 * turns
        return Arc(k, self.r, k * PI + self.r)

    def beside(self, sigma: Real, m: Functions) -> Arc:
        """The number of revolutions that makes the arc most similar to ``sigma``."""
        return self.turned(m.rint((sigma - self.sigma) / TAU))


class Line(NamedTuple):
    """A geodesic through a given point."""

    s: Real
    c: Real
    """Sine and cosine of the reduced latitude."""
    sa: Real
    ca: Real
    """Sine and cosine of the azimuth."""
    sin0: Real
    g: Real
    """``sin(alpha_0) = cos(beta) sin(alpha)`` and ``cos(beta) cos(alpha)``."""
    chi: Real
    """``cos(alpha_0)^2``."""
    longitude: Along
    """Integral of ``1 / (1 + w)``."""
    length: Along
    """Integral of ``w + e^2 S^2 / (1 + w) - 1``."""
    rough: tuple[Real, Real, float, Real]
    """Integral of ``1 / (1 + w)`` with an error of about ``1e-9``: mean value, ``2 h``, start."""

    @classmethod
    def of(cls, s: Real, c: Real, sa: Real, ca: Real) -> Line:
        sin0, g = c * sa, c * ca
        chi = 1.0 - sin0 * sin0
        a, h = SERIES.slope.a, SERIES.slope.h
        mean = (a[2] * chi + a[1]) * chi + a[0]
        low, high = 2.0 * h[0][1] * chi + 2.0 * h[0][0], 2.0 * h[1][0]
        longitude, length = SERIES.longitude, SERIES.length
        return cls(
            s,
            c,
            sa,
            ca,
            sin0,
            g,
            chi,
            Along.of(longitude, mean_value(longitude, chi), chi, s, g),
            Along.of(length, excess(length, chi), chi, s, g),
            (mean, low, high, s * g * (high * (s * s) + low)),
        )

    def at(self, sin: Real, cos: Real) -> tuple[Real, Real]:
        """``sin(beta)`` and ``cos(beta) cos(alpha)`` at the arc with this sine and cosine."""
        return self.s * cos + self.g * sin, self.g * cos - self.s * sin

    def roughly(self, sigma: Real, s: Real, g: Real) -> Real:
        """Integral of ``1 / (1 + w)`` with a few digits."""
        mean, low, high, start = self.rough
        return mean * sigma + (start - s * g * (high * (s * s) + low))

    def gamma(self, sigma: Real, s: Real, g: Real) -> Real:
        """``Gamma`` of this geodesic alone."""
        return SERIES.e2 * self.sin0 * self.longitude.to(sigma, s, g)

    def meters(self, arc: Arc, s: Real, g: Real, gamma: Real, more: Real) -> Real:
        """Length up to the arc, plus the arc ``more`` of the true length."""
        return arc.meters(more + (self.length.to(arc.sigma, s, g) - self.sin0 * gamma))


def arcsin_small(d: Real) -> Real:
    """``arcsin(d)`` for ``|d| <= 0.07``."""
    w = d * d
    c = 5.0 / 112.0 + w * (35.0 / 1152.0 + w * (63.0 / 2816.0))
    return d + d * w * (1.0 / 6.0 + w * (3.0 / 40.0 + w * c))


def _inverse_w(y: Real) -> Real:
    """``1 / w`` with a few digits, for ``y = e^2 cos(beta)^2``."""
    return 1.0 + y * (0.5 + y * (3.0 / 8.0 + y * (5.0 / 16.0)))


def quadrant(q: Real, s: Real, c: Real, m: Functions) -> tuple[Real, Real]:
    """Sine and cosine after ``q`` more quarters of a revolution."""
    k = q - 4.0 * m.rint(0.25 * q)
    odd, back = abs(k) == 1.0, (k < 0.0) | (k == 2.0)
    s, c = m.where(odd, c, s), m.where(odd, -s, c)
    return m.where(back, -s, s), m.where(back, -c, c)


def _azimuth(azi: Real, m: Functions) -> tuple[Real, Real]:
    """Sine and cosine of an azimuth in degrees. All multiples of 90 degrees are exact."""
    q = m.rint(azi / 90.0)
    x = (azi - 90.0 * q) * DEG2RAD
    return quadrant(q, m.sin(x), m.cos(x), m)


class Separation(NamedTuple):
    """Where a second point lies as seen from a first one."""

    near: Real
    """``sin(beta_2 - beta_1)``."""
    sin: Real
    versine: Real
    """``sin(lambda)`` and ``1 - cos(lambda)``."""


def separation(p: Point, q: Point, m: Functions) -> Separation:
    d, rest = difference(p.lon, q.lon)
    degrees = d - 360.0 * m.rint(d / 360.0)
    # Half of it, or the rest to 90 degrees
    half = 0.5 * abs(degrees)
    back = half > 45.0
    x = m.where(back, 90.0 - half, half) * DEG2RAD
    tiny = rest * m.copysign(0.5 * DEG2RAD, degrees) * m.where(back, -1.0, 1.0)
    s, c = m.sin(x), m.cos(x)
    small, other = s + c * tiny, c - s * tiny
    twice = 2.0 * m.where(back, other, small)
    return Separation(
        rise(p, q, m),
        m.copysign(twice * m.where(back, small, other), degrees),
        twice * m.where(back, other, small),
    )


def rise(p: Point, q: Point, m: Functions) -> Real:
    """``sin(beta_2 - beta_1)``. Small differences of the latitudes enter without cancellation."""
    angle = q.lat - p.lat
    small = sine_of_reduced(p, q, m.sin(angle * DEG2RAD), SERIES)
    return m.where(abs(angle) <= 45.0, small, p.c * q.s - p.s * q.c)


def linear(c: tuple[Real, Real, Real], sin: Real, versine: Real) -> Real:
    """``c[0] + c[1] sin(omega) + c[2] (1 - cos(omega))``."""
    return c[0] + (c[1] * sin + c[2] * versine)


def coincident(p: Point, q: Point, m: Functions) -> Real:
    """Whether two points are the same."""
    d, rest = difference(p.lon, q.lon)
    turns = m.rint(d / 360.0)
    return (p.lat == q.lat) & (((d - 360.0 * turns) + rest == 0.0) | (abs(q.lat) == 90.0))


def wrap(lon: Real, m: Functions) -> Real:
    """The longitude in ``[-180, 180)``."""
    x = m.where((lon >= -180.0) & (lon < 180.0), lon, lon - 360.0 * m.rint(lon / 360.0))
    return m.where(x >= 180.0, -180.0, x) + 0.0


# --------------------------------------------------------------------------------------------------
# Two geodesics
# --------------------------------------------------------------------------------------------------


class _Arcs(NamedTuple):
    """``sin(sigma)`` and ``cos(sigma)`` of the arcs to the crossing, and the sine of the angle
    there with its reciprocal."""

    s1: Real
    c1: Real
    s2: Real
    c2: Real
    sine: Real
    inv: Real


class _Sample(NamedTuple):
    """The great circles of the second or the third sample."""

    at: _Arcs
    arcs: tuple[Arc, Arc]
    s: Real
    t: Real
    """``sin(beta)`` at the crossing from both geodesics."""
    g1: Real
    g2: Real
    """``cos(beta) cos(alpha)`` of both."""
    gamma1: Real
    gamma2: Real
    delta: Real
    """Difference between the given longitude and that of this sample."""
    sin: Real
    versine: Real
    """Sine and versed sine of the longitude on the sphere."""
    y: Real
    """``e^2 cos(beta)^2``."""


class _Crossing(NamedTuple):
    """One crossing of two geodesics."""

    s1: Real
    s2: Real
    """Lengths in meters from the given points."""
    arc1: Real
    arc2: Real
    """The arcs of the first sample."""
    x: Real
    y: Real
    z: Real
    """The crossing on the sphere. The first point lies on the meridian ``y = 0``."""
    gamma: Real
    """``Gamma`` of the first geodesic."""
    sine: Real
    """Sine of the angle between the geodesics."""
    regular: Real
    """Whether the number of samples is sufficient."""

    def position(self, lon: Real, m: Functions) -> tuple[Real, Real]:
        """Latitude and longitude in degrees if the first point has the longitude ``lon``."""
        r = m.sqrt(self.x * self.x + self.y * self.y)
        lat = m.atan2(self.z, SERIES.f1 * r) * RAD2DEG
        omega = m.atan2(self.y, self.x) * RAD2DEG
        return lat, wrap(lon + (omega - RAD2DEG * self.gamma), m)


_Linear = tuple[Real, Real, Real]


class _Lines(NamedTuple):
    """Two geodesics."""

    a: Line
    b: Line
    n1: _Linear
    d1: _Linear
    n2: _Linear
    d2: _Linear
    """Sine and cosine of the arcs to the crossing times the sine of the angle there, as linear
    functions of ``sin(omega)`` and ``1 - cos(omega)``."""
    sin: Real
    versine: Real
    near: Real
    """``sin(lambda)``, ``1 - cos(lambda)``, and ``sin(beta_2 - beta_1)``."""

    @classmethod
    def of(cls, a: Line, b: Line, turn: Real, sep: Separation, m: Functions) -> _Lines:
        """``turn`` is ``sin(alpha_1 - alpha_2)``."""
        both = a.c * b.c + a.s * b.s
        # 1 - cos(beta_2 - beta_1)
        near = sep.near
        gap = m.where(both > 0.0, near * near / (abs(both) + 1.0), 1.0 - both)
        p, q = a.sa * b.ca, a.ca * b.sa
        cc, ss, s12 = a.ca * b.ca, a.sa * b.sa, a.s * b.s
        return cls(
            a,
            b,
            (-near * b.sa, a.c * b.ca, b.s * a.c * b.sa),
            (turn + q * gap, cc * a.s + ss * b.s, q * s12 - p),
            (-near * a.sa, b.c * a.ca, -(a.s * b.c * a.sa)),
            (turn - p * gap, cc * b.s + ss * a.s, q - p * s12),
            sep.sin,
            sep.versine,
            near,
        )

    def values(self, sin: Real, versine: Real) -> tuple[Real, Real, Real, Real]:
        return (
            linear(self.n1, sin, versine),
            linear(self.d1, sin, versine),
            linear(self.n2, sin, versine),
            linear(self.d2, sin, versine),
        )

    def nearer(self, m: Functions) -> Real:
        """The sign that belongs to the crossing with the smaller sum of the arcs."""
        n1, d1, n2, d2 = self.values(self.sin, self.versine)
        return m.copysign(1.0, abs(n1) * d2 + d1 * abs(n2))

    def arcs(self, sign: Real, sin: Real, versine: Real, m: Functions) -> _Arcs:
        n1, d1, n2, d2 = (sign * x for x in self.values(sin, versine))
        m1, m2 = m.sqrt(n1 * n1 + d1 * d1), m.sqrt(n2 * n2 + d2 * d2)
        inv = 1.0 / (m1 * m2)
        i1, i2 = inv * m2, inv * m1
        return _Arcs(n1 * i1, d1 * i1, n2 * i2, d2 * i2, m1, i1 * sign)

    def sample(
        self, sign: Real, v: Real, o: _Arcs, arcs: tuple[Arc, Arc], three: bool, m: Functions
    ) -> _Sample:
        """The great circles for ``omega = lambda + v``."""
        a, b = self.a, self.b
        cosine = 1.0 - self.versine
        if three:
            # Also for more revolutions
            half = m.sin(0.5 * v)
            sv, vv = m.sin(v), 2.0 * half * half
        else:
            sv, vv = rotation(v)
        sin = self.sin + (cosine * sv - self.sin * vv)
        versine = self.versine + (self.sin * sv + cosine * vv)
        n = self.arcs(sign, sin, versine, m)
        if three:
            # The arcs can change by more
            arcs = (
                Arc.of(n.s1, n.c1, 0.0, m).beside(arcs[0].sigma, m),
                Arc.of(n.s2, n.c2, 0.0, m).beside(arcs[1].sigma, m),
            )
        else:
            arcs = (
                arcs[0].plus(arcsin_small(n.s1 * o.c1 - n.c1 * o.s1)),
                arcs[1].plus(arcsin_small(n.s2 * o.c2 - n.c2 * o.s2)),
            )
        s, g1 = a.at(n.s1, n.c1)
        t, g2 = b.at(n.s2, n.c2)
        gamma1, gamma2 = a.gamma(arcs[0].sigma, s, g1), b.gamma(arcs[1].sigma, t, g2)
        delta = (gamma1 - gamma2) - v
        y = SERIES.e2 * (1.0 - s * s)
        return _Sample(n, arcs, s, t, g1, g2, gamma1, gamma2, delta, sin, versine, y)

    def agree(self, n: _Sample, m: Functions) -> Real:
        """The change of the second arc that brings both ends together.

        Rounding errors move the ends of the two arcs apart by some units of the last digit times
        the distance of the given points, divided by the sine of the angle. The scalar product of
        the first end with the direction of the second geodesic at the second end shows this
        difference. It counts if the distance of the given points is larger than the sine.
        """
        a, b, at = self.a, self.b, n.at
        x, y = a.c * at.c1 - a.s * a.ca * at.s1, a.sa * at.s1
        u, v = -(b.c * at.s2 + b.s * b.ca * at.c2), b.sa * at.c2
        cosine = 1.0 - n.versine
        apart = x * (u * cosine - v * n.sin) + y * (v * cosine + u * n.sin) + n.s * n.g2
        square = self.near * self.near + 2.0 * a.c * b.c * self.versine
        return m.where(square > at.sine * at.sine, apart, 0.0)

    def crossing(
        self, sign: Real, turns1: Real, turns2: Real, three: bool, m: Functions
    ) -> _Crossing:
        """The crossing that belongs to a sign and to numbers of revolutions on both geodesics,
        from two samples or from three."""
        a, b, e2 = self.a, self.b, SERIES.e2

        # First sample
        o = self.arcs(sign, self.sin, self.versine, m)
        arcs = Arc.of(o.s1, o.c1, turns1, m), Arc.of(o.s2, o.c2, turns2, m)
        s, g1 = a.at(o.s1, o.c1)
        t, g2 = b.at(o.s2, o.c2)
        one, two = a.roughly(arcs[0].sigma, s, g1), b.roughly(arcs[1].sigma, t, g2)
        gamma = e2 * (a.sin0 * one - b.sin0 * two)
        p = _inverse_w(e2 * (1.0 - s * s))
        step = gamma * p
        curve = -0.5 * e2 * s * (g1 * g2) * o.inv
        v = step + (step * p) * (step * p) * curve
        limit = _ALMOST_REGULAR if three else _REGULAR
        regular = gamma * gamma * (0.5 * limit * (a.chi + b.chi)) <= o.sine * o.sine

        # Second sample, and the third one
        n = self.sample(sign, v, o, arcs, three, m)
        if three:
            n = self.sample(sign, v + n.delta * _inverse_w(n.y), o, arcs, three, m)

        # The first and the second variation close the gap that is left
        inv, inv_w = n.at.inv, _inverse_w(n.y)
        bend, gap = n.s * n.delta * inv_w, inv * n.delta
        more1 = gap * (n.g2 - bend * (n.g1 * inv + 0.5 * b.sin0))
        more2 = gap * (n.g1 - bend * (n.g2 * inv - 0.5 * a.sin0)) + self.agree(n, m)
        shift = more1 * inv_w
        second = 0.5 * shift
        sin = n.at.s1 + shift * (n.at.c1 - second * n.at.s1)
        cos = n.at.c1 - shift * (n.at.s1 + second * n.at.c1)
        half = 0.5 + n.y * (0.125 + n.y / 16.0)
        return _Crossing(
            a.meters(n.arcs[0], n.s, n.g1, n.gamma1, more1),
            b.meters(n.arcs[1], n.t, n.g2, n.gamma2, more2),
            arcs[0].sigma,
            arcs[1].sigma,
            a.c * cos - a.s * a.ca * sin,
            a.sa * sin,
            n.s + shift * (n.g1 - second * n.s),
            n.gamma1 + half * (e2 * a.sin0) * shift,
            n.at.sine,
            regular,
        )


def _from_azimuths(p: Point, azi1: Real, q: Point, azi2: Real, m: Functions) -> _Lines:
    sa1, ca1 = _azimuth(azi1, m)
    sa2, ca2 = _azimuth(azi2, m)
    # The sine of the exact difference of the azimuths
    d, rest = difference(azi2, azi1)
    quarters = m.rint(d / 90.0)
    x, tiny = (d - 90.0 * quarters) * DEG2RAD, rest * DEG2RAD
    s, c = m.sin(x), m.cos(x)
    turn, _ = quadrant(quarters, s + c * tiny, c - s * tiny, m)
    a, b = Line.of(p.s, p.c, sa1, ca1), Line.of(q.s, q.c, sa2, ca2)
    return _Lines.of(a, b, turn, separation(p, q, m), m)


def _from_directions(
    p: Point, d: tuple[Real, Real], q: Point, e: tuple[Real, Real], m: Functions
) -> _Lines:
    """The same for two points with the sine and the cosine of the azimuths."""
    a, b = Line.of(p.s, p.c, *d), Line.of(q.s, q.c, *e)
    return _Lines.of(a, b, d[0] * e[1] - d[1] * e[0], separation(p, q, m), m)


# --------------------------------------------------------------------------------------------------
# The nearest one of several crossings
# --------------------------------------------------------------------------------------------------


class _Best:
    """The nearest crossing so far."""

    def __init__(self, lengths: tuple[float, float]) -> None:
        self.lengths = lengths
        self.middles = [0.5 * x if x < math.inf else 0.0 for x in lengths]
        self.cost = math.inf
        self.result = _NONE

    def may_be_nearer(self, arc1: float, arc2: float) -> bool:
        """Whether a crossing with these arcs on the sphere may be nearer than the best one."""
        a = SERIES.a
        cost = abs(a * arc1 - self.middles[0]) + abs(a * arc2 - self.middles[1])
        return cost < min(self.cost, _NEAREST) + 0.6 * a

    def compare(self, c: _Crossing, s1: float, s2: float, lon: float) -> None:
        """Takes the crossing if it is nearer to the given points, or to the middles."""
        cost = abs(s1 - self.middles[0]) + abs(s2 - self.middles[1])
        inside = all(
            length == math.inf or -_TOLERANCE <= s <= length + _TOLERANCE
            for s, length in zip((s1, s2), self.lengths, strict=True)
        )
        if inside and cost < self.cost:
            self.cost = cost
            self.result = (*c.position(lon, FLOAT), s1, s2)


def _from_points(lines: _Lines, lon: float, best: _Best) -> bool:
    """All crossings that may be the nearest one. The result is false for geodesics that are almost
    parallel."""
    for sign in (1.0, -1.0):
        arc1 = arc2 = 0.0
        # Also the other way round on both geodesics
        for one, two in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
            turns = -math.copysign(one, arc1), -math.copysign(two, arc2)
            first = one + two == 0.0
            if not first and not best.may_be_nearer(arc1 + TAU * turns[0], arc2 + TAU * turns[1]):
                continue
            c = lines.crossing(sign, *turns, True, FLOAT)
            if not (c.sine > _PARALLEL and c.regular):
                return False
            if first:
                arc1, arc2 = c.arc1, c.arc2
            best.compare(c, c.s1, c.s2, lon)
    return True


class _Node(NamedTuple):
    """The point where a geodesic crosses the equator to the north, and the way from there to the
    given point."""

    line: Line
    arc: Arc
    sin: float
    cos: float
    """Sine and cosine of the difference of the longitudes on the sphere."""
    gamma: float
    length: float

    @classmethod
    def of(cls, line: Line) -> _Node:
        cos0 = math.sqrt(line.s * line.s + line.g * line.g)
        # The equator starts from the given point
        sin, cos = (0.0, 1.0) if cos0 == 0.0 else (line.s / cos0, line.g / cos0)
        arc = Arc.of(sin, cos, 0.0, FLOAT)
        # The factor cos(beta) is left out, so that this holds for lines from a pole as well
        y, x = line.sa * line.s, line.ca
        size = math.sqrt(x * x + y * y)
        sin, cos = (0.0, 1.0) if size == 0.0 else (y / size, x / size)
        node = cls(Line.of(0.0, 1.0, line.sin0, cos0), arc, sin, cos, 0.0, 0.0)
        return node.turned(arc, line)

    def turned(self, arc: Arc, line: Line) -> _Node:
        """With another number of revolutions between the node and the given point."""
        gamma = self.line.gamma(arc.sigma, line.s, line.g)
        length = self.line.meters(arc, line.s, line.g, gamma, 0.0)
        return self._replace(arc=arc, gamma=gamma, length=length)


def _from_nodes(lines: _Lines, lon: float, best: _Best) -> None:
    """The nearest crossing of two geodesics that are almost parallel, or almost opposite."""
    a, b = lines.a, lines.b
    # The cosine of the angle between the great circles. Both shall go the same way.
    cosine = 1.0 - lines.versine
    parallels = a.c * b.c + a.s * b.s * cosine
    turned = a.ca * b.sa * b.s - a.sa * b.ca * a.s
    same = a.ca * b.ca * cosine + (a.sa * b.sa * parallels + lines.sin * turned)
    way = math.copysign(1.0, same)
    b = Line.of(b.s, b.c, way * b.sa, way * b.ca)

    from_ = _Node.of(a)
    to = _Node.of(b)
    # Difference of the longitudes of the nodes on the sphere, without angles
    cos = from_.cos * to.cos + from_.sin * to.sin
    sin = from_.sin * to.cos - from_.cos * to.sin
    sin, cos = lines.sin * cos + cosine * sin, cosine * cos - lines.sin * sin
    to = to.turned(to.arc.beside(from_.arc.sigma, FLOAT), b)
    apart = to.arc.sigma - from_.arc.sigma
    # Two segments can also meet after the longer way around the Earth. The nearest crossing lies
    # there only if both ways between the given points are almost equally long.
    both = abs(apart) >= PI - 0.1 or best.lengths[0] < math.inf
    others = (0.0, -math.copysign(1.0, apart)) if both else (0.0,)
    for other in others:
        to = to.turned(to.arc.turned(other), b)
        # The same on the ellipsoid
        rest = to.gamma - from_.gamma
        s, c = math.sin(rest), math.cos(rest)
        s, c = sin * c + cos * s, cos * c - sin * s
        turn = from_.line.sa * to.line.ca - from_.line.ca * to.line.sa
        sep = Separation(0.0, s, s * s / (1.0 + c) if c > 0.0 else 1.0 - c)
        nodes = _Lines.of(from_.line, to.line, turn, sep, FLOAT)
        start = lon + (from_.gamma - math.atan2(from_.sin, from_.cos)) * RAD2DEG

        for sign in (1.0, -1.0):
            c0 = nodes.crossing(sign, 0.0, 0.0, True, FLOAT)
            # Both geodesics make the same number of revolutions
            more = round((c0.arc1 - c0.arc2) / TAU)
            for turns in (0.0, 1.0, -1.0):
                arc1 = c0.arc1 - from_.arc.sigma + TAU * turns
                arc2 = c0.arc2 - to.arc.sigma + TAU * (turns + more)
                if not best.may_be_nearer(arc1, way * arc2):
                    continue
                c1 = nodes.crossing(sign, turns, turns + more, True, FLOAT)
                if c1.sine > _PARALLEL:
                    best.compare(c1, c1.s1 - from_.length, way * (c1.s2 - to.length), start)


def _search(lines: _Lines, lon: float, lengths: tuple[float, float]) -> Crossing4:
    """Searches among several crossings."""
    best = _Best(lengths)
    try:
        known = _from_points(lines, lon, best)
    except ZeroDivisionError:
        known = False
    if not known:
        try:
            _from_nodes(lines, lon, best)
        except ZeroDivisionError:
            # The same geodesic
            return _NONE
    return best.result


# --------------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------------

Kernel = Callable[..., tuple[tuple[FloatArray, ...], BoolArray]]


def in_blocks(
    kernels: Sequence[Kernel],
    rest: Callable[..., tuple[float, ...]],
    columns: Sequence[FloatArray],
    out: Sequence[FloatArray],
) -> None:
    """Fills the arrays ``out``. The kernels get the elements that the ones before have left over,
    and ``rest`` gets single elements."""
    n = columns[0].shape[0]
    for at in range(0, n, _BLOCK):
        block = [x[at : at + _BLOCK] for x in columns]
        results = [x[at : at + _BLOCK] for x in out]
        left: Indices = np.arange(block[0].shape[0])
        everything = True
        for kernel in kernels:
            if left.size == 0:
                break
            x = block if everything else [column[left] for column in block]
            with np.errstate(all="ignore"):
                values, good = kernel(*x)
            for result, value in zip(results, values, strict=True):
                if everything:
                    result[...] = value
                else:
                    result[left] = value
            left, everything = left[~good], False
        for i in left.tolist():
            for result, y in zip(results, rest(*(float(x[i]) for x in block)), strict=True):
                result[i] = y


def _nearest(
    lat1: Real,
    lon1: Real,
    azi1: Real,
    lat2: Real,
    lon2: Real,
    azi2: Real,
    three: bool,
    m: Functions,
) -> tuple[tuple[Real, Real, Real, Real], Real]:
    """The nearest crossing, and whether it is complete."""
    p, q = point(lat1, lon1, SERIES, m), point(lat2, lon2, SERIES, m)
    lines = _from_azimuths(p, azi1, q, azi2, m)
    c = lines.crossing(lines.nearer(m), 0.0, 0.0, three, m)
    lat, lon = c.position(lon1, m)
    # The first point itself
    still = (c.s1 == 0.0) & c.regular
    lat, lon = m.where(still, lat1, lat), m.where(still, wrap(lon1, m), lon)
    good = c.regular & (abs(c.s1) + abs(c.s2) <= _NEAREST) & (c.sine > _PARALLEL)
    return (lat + 0.0, lon, c.s1 + 0.0, c.s2 + 0.0), good


def _nearest_block(three: bool, *x: FloatArray) -> tuple[tuple[FloatArray, ...], BoolArray]:
    lat1, lon1, azi1, lat2, lon2, azi2 = x
    values, good = _nearest(lat1, lon1, azi1, lat2, lon2, azi2, three, ARRAY)
    size = np.maximum(np.maximum(abs(lon1), abs(lon2)), np.maximum(abs(azi1), abs(azi2)))
    return values, good & (abs(lat1) <= 90.0) & (abs(lat2) <= 90.0) & (size <= MANY_TURNS)


def nearest_crossing(
    lat1: float, lon1: float, azi1: float, lat2: float, lon2: float, azi2: float
) -> Crossing4:
    """Latitude, longitude, and both lengths of the nearest crossing of two geodesics, each of them
    given by a point and an azimuth in degrees. All results are NaN if there is none."""
    if not (
        abs(lat1) <= 90.0
        and abs(lat2) <= 90.0
        and math.isfinite(lon1)
        and math.isfinite(lon2)
        and math.isfinite(azi1)
        and math.isfinite(azi2)
    ):
        return _NONE
    if max(abs(lon1), abs(lon2), abs(azi1), abs(azi2)) > MANY_TURNS:
        lon1, azi1 = math.remainder(lon1, 360.0), math.remainder(azi1, 360.0)
        lon2, azi2 = math.remainder(lon2, 360.0), math.remainder(azi2, 360.0)
    try:
        values, good = _nearest(lat1, lon1, azi1, lat2, lon2, azi2, False, FLOAT)
        if good:
            return values
    except ZeroDivisionError:
        pass
    p, q = point(lat1, lon1, SERIES, FLOAT), point(lat2, lon2, SERIES, FLOAT)
    lines = _from_azimuths(p, azi1, q, azi2, FLOAT)
    return _search(lines, p.lon, (math.inf, math.inf))


def nearest_crossings(columns: Sequence[FloatArray], out: Sequence[FloatArray]) -> None:
    """The same for arrays with one dimension."""
    kernels = [partial(_nearest_block, three) for three in (False, True)]
    in_blocks(kernels, nearest_crossing, columns, out)


class Direction(NamedTuple):
    """The shortest geodesic between two points."""

    sa: float
    ca: float
    """Sine and cosine of the azimuth at the first point."""
    length: float


def direction(lat1: float, lon1: float, lat2: float, lon2: float) -> Direction | None:
    """``None`` for coincident points."""
    known = inverse_samples(lat1, lon1, lat2, lon2, SERIES)
    if known is not None:
        return Direction(*known)
    azi, _, length = geodesic_inverse_scalar_math(lat1, lon1, lat2, lon2)
    if not 0.0 < length < math.inf:
        return None
    return Direction(*_azimuth(azi, FLOAT), length)


def _between(
    p: Point, d: tuple[Real, Real, Real], q: Point, e: tuple[Real, Real, Real], m: Functions
) -> tuple[tuple[Real, Real, Real, Real], Real]:
    """The crossing of two segments, and whether it is complete."""
    (sa1, ca1, length1), (sa2, ca2, length2) = d, e
    lines = _from_directions(p, (sa1, ca1), q, (sa2, ca2), m)
    # Of two opposite crossings on the sphere, only one can lie ahead of both first points. If both
    # are next to these points and their antipodes, the points themselves count.
    n1, d1, n2, d2 = lines.values(lines.sin, lines.versine)
    close = abs(n1) + abs(n2) < 0.05 * (abs(d1) + abs(d2))
    sign = m.copysign(1.0, m.where(close, d1 + d2, n1 + n2))
    c = lines.crossing(sign, 0.0, 0.0, False, m)
    hit = (
        (c.s1 >= -_TOLERANCE)
        & (c.s1 <= length1 + _TOLERANCE)
        & (c.s2 >= -_TOLERANCE)
        & (c.s2 <= length2 + _TOLERANCE)
    )
    lat, lon = c.position(p.lon, m)
    good = c.regular & (c.sine > _PARALLEL) & (m.maximum(length1, length2) <= _LONGEST)
    return (
        m.where(hit, lat + 0.0, math.nan),
        m.where(hit, lon, math.nan),
        m.where(hit, m.minimum(m.maximum(c.s1, 0.0), length1), math.nan),
        m.where(hit, m.minimum(m.maximum(c.s2, 0.0), length2), math.nan),
    ), good


def _segments_block(*x: FloatArray) -> tuple[tuple[FloatArray, ...], BoolArray]:
    points = [point(x[i], x[i + 1], SERIES, ARRAY) for i in (0, 2, 4, 6)]
    p1, p2, p3, p4 = points
    d, e = directions(p1, p2, SERIES), directions(p3, p4, SERIES)
    values, good = _between(p1, d, p3, e, ARRAY)
    for p in points:
        good = good & (abs(p.lat) <= 90.0) & (abs(p.lon) <= MANY_TURNS)
    return values, good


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
    try:
        values, good = _between(p, d, q, e, FLOAT)
        if good:
            return values
    except ZeroDivisionError:
        pass
    lines = _from_directions(p, d[:2], q, e[:2], FLOAT)
    lat, lon, s1, s2 = _search(lines, p.lon, (d.length, e.length))
    if math.isnan(lat):
        return _NONE
    return lat + 0.0, lon, min(max(s1, 0.0), d.length), min(max(s2, 0.0), e.length)


def segment_crossings(columns: Sequence[FloatArray], out: Sequence[FloatArray]) -> None:
    """The same for arrays with one dimension."""
    in_blocks([_segments_block], segment_crossing, columns, out)
