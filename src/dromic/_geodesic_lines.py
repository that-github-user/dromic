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
crossing. It is small if the geodesics are almost parallel. In this case both ways are counted from
the points where the geodesics cross the equator. Then ``|Gamma| <= pi f kappa``, however small the
angle is, and two samples are always enough (:mod:`dromic._geodesic_crossings`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from dromic._constants import WGS84_A, WGS84_F
from dromic._geodesic_numpy import geodesic_inverse_scalar_math
from dromic._inverse_samples import (
    FLOAT,
    ArcIntegral,
    Functions,
    InverseSeries,
    Point,
    Real,
    coefficients,
    difference,
    excess,
    inverse_samples,
    inverse_series,
    mean_value,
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
_REGULAR: float = 1024.0
"""Two samples are sufficient for ``|Gamma| <= kappa / 32``. This is the square of 32."""
MANY_TURNS: float = 36_000.0
"""Longitudes and azimuths beyond this value in degrees are reduced before."""
_TURN: float = 1.02 / 298.0
"""More than ``f``, for the difference between the longitudes on the ellipsoid and on the sphere."""
_BLOCK: int = 8192
PI: float = math.pi
TAU: float = 2.0 * math.pi
DEG2RAD: float = math.pi / 180.0
RAD2DEG: float = 180.0 / math.pi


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

    def eastward(self) -> Line:
        """The mirror image that runs to the east."""
        return self._replace(sa=abs(self.sa), sin0=abs(self.sin0))

    def on_the_equator(self, cos0: Real) -> Line:
        """The same geodesic from the equator, where the cosine of its azimuth is ``cos0``."""
        return Line(
            0.0,
            1.0,
            self.sin0,
            cos0,
            self.sin0,
            cos0,
            self.chi,
            self.longitude._replace(start=0.0),
            self.length._replace(start=0.0),
            (*self.rough[:3], 0.0),
        )

    def tilt(self) -> Real:
        """``cos(alpha_0)^2`` with all digits, also for a geodesic along the equator, where the
        difference in ``chi`` is 0."""
        return self.s * self.s + self.g * self.g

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
    return same_place(p.lat, p.lon, q.lat, q.lon, m)


def same_place(lat1: Real, lon1: Real, lat2: Real, lon2: Real, m: Functions) -> Real:
    """Whether two pairs of coordinates belong to the same point."""
    d, rest = difference(lon1, lon2)
    turns = m.rint(d / 360.0)
    return (lat1 == lat2) & (((d - 360.0 * turns) + rest == 0.0) | (abs(lat2) == 90.0))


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
    """The great circles of the second sample."""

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


class Crossing(NamedTuple):
    """One crossing of two geodesics."""

    s1: Real
    s2: Real
    """Lengths in meters from the given points."""
    x: Real
    y: Real
    z: Real
    """The crossing on the sphere. The first point lies on the meridian ``y = 0``."""
    gamma: Real
    """``Gamma`` of the first geodesic."""
    sine: Real
    """Sine of the angle between the geodesics."""
    arcs: tuple[Real, Real]
    """Arcs of the first sample."""
    regular: Real
    """Whether two samples are sufficient."""

    def position(self, lon: Real, m: Functions) -> tuple[Real, Real]:
        """Latitude and longitude in degrees if the first point has the longitude ``lon``."""
        r = m.sqrt(self.x * self.x + self.y * self.y)
        lat = m.atan2(self.z, SERIES.f1 * r) * RAD2DEG
        # A pole has every longitude
        omega = m.where(r == 0.0, 0.0, m.atan2(self.y, self.x)) * RAD2DEG
        return lat, wrap(lon + (omega - RAD2DEG * self.gamma), m)


_Linear = tuple[Real, Real, Real]


class Lines(NamedTuple):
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
    def of(cls, a: Line, b: Line, turn: Real, sep: Separation, m: Functions) -> Lines:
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
        # Arcs of 0 and 180 degrees are exact. A small angle would enlarge every rounding error, and
        # a common start of two geodesics would not stay in its place
        c1 = m.where(n1 == 0.0, m.copysign(1.0, d1), d1 * i1)
        c2 = m.where(n2 == 0.0, m.copysign(1.0, d2), d2 * i2)
        return _Arcs(n1 * i1, c1, n2 * i2, c2, m1, i1 * sign)

    def sample(self, sign: Real, v: Real, o: _Arcs, arcs: tuple[Arc, Arc], m: Functions) -> _Sample:
        """The great circles for ``omega = lambda + v``, whose arcs are close to those of the first
        sample."""
        a, b = self.a, self.b
        cosine = 1.0 - self.versine
        sv, vv = rotation(v)
        sin = self.sin + (cosine * sv - self.sin * vv)
        versine = self.versine + (self.sin * sv + cosine * vv)
        n = self.arcs(sign, sin, versine, m)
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
        difference. It counts if the distance of the given points is larger than the sine, or if an
        eighth of the first arc is, because next to a pole points can be close to each other in
        spite of very different longitudes.
        """
        a, b, at = self.a, self.b, n.at
        x, y = a.c * at.c1 - a.s * a.ca * at.s1, a.sa * at.s1
        u, v = -(b.c * at.s2 + b.s * b.ca * at.c2), b.sa * at.c2
        cosine = 1.0 - n.versine
        apart = x * (u * cosine - v * n.sin) + y * (v * cosine + u * n.sin) + n.s * n.g2
        square = self.near * self.near + 2.0 * a.c * b.c * self.versine
        needed = m.maximum(square, at.s1 * at.s1 / 64.0) > at.sine * at.sine
        return m.where(needed, apart, 0.0)

    def ahead(self, m: Functions) -> Real:
        """The sign that belongs to the crossing of the great circles ahead of both given points. If
        both crossings are next to these points and their antipodes, the points themselves count."""
        n1, d1, n2, d2 = self.values(self.sin, self.versine)
        close = abs(n1) + abs(n2) < 0.05 * (abs(d1) + abs(d2))
        return m.copysign(1.0, m.where(close, d1 + d2, n1 + n2))

    def only(
        self, sign: Real, arcs: tuple[Real, Real], length1: Real, length2: Real, m: Functions
    ) -> Real:
        """Whether two segments with the given lengths can only have the crossing that belongs to a
        sign and to the arcs of the first sample, or no crossing at all.

        The great circles also cross at the opposite point. A crossing of the geodesics has another
        longitude on the sphere, by at most ``f (|S_1| sigma_1 + |S_2| sigma_2)`` with the arcs of
        the segments. This moves the values by at most ``cos(alpha_0)`` of the other geodesic times
        this difference. A point that lies farther behind the start of a segment, or farther than a
        quarter of a revolution from its middle, therefore has no crossing of both
        (``docs/derivation.md``, Theorem 29)."""
        n1, d1, n2, d2 = (sign * x for x in self.values(self.sin, self.versine))
        arc1, arc2 = length1 / (SERIES.a * SERIES.f1), length2 / (SERIES.a * SERIES.f1)
        # Cosine of the arc from the middle of a segment, times the sine of the angle
        h1 = d1 * m.cos(0.5 * arc1) + n1 * m.sin(0.5 * arc1)
        h2 = d2 * m.cos(0.5 * arc2) + n2 * m.sin(0.5 * arc2)
        turn = _TURN * (abs(self.a.sin0) * arc1 + abs(self.b.sin0) * arc2) + 1e-14
        limit = m.sqrt(m.maximum(self.a.tilt(), self.b.tilt())) * turn
        not_opposite = m.maximum(m.maximum(n1, h1), m.maximum(n2, h2)) > limit
        not_here = m.minimum(m.minimum(n1, h1), m.minimum(n2, h2)) < -limit
        # Otherwise the arcs of a crossing lie at most a quarter of a revolution beside the segments
        same_turn = m.minimum(arcs[0] - arc1, arcs[1] - arc2) >= -1.5 * PI
        return not_opposite & (not_here | same_turn)

    def crossing(self, sign: Real, m: Functions, *, passes: bool = False) -> Crossing:
        """The crossing that belongs to a sign, from two samples. For two passes through a
        hemisphere, both arcs lie between 0 and 180 degrees, otherwise between -180 and 180
        degrees."""
        a, b, e2 = self.a, self.b, SERIES.e2

        # First sample
        o = self.arcs(sign, self.sin, self.versine, m)
        arcs = Arc.of(o.s1, o.c1, 0.0, m), Arc.of(o.s2, o.c2, 0.0, m)
        if passes:
            # Rounding errors can turn an arc of 180 degrees into one of -180 degrees
            arcs = arcs[0].beside(0.5 * PI, m), arcs[1].beside(0.5 * PI, m)
        s, g1 = a.at(o.s1, o.c1)
        t, g2 = b.at(o.s2, o.c2)
        one, two = a.roughly(arcs[0].sigma, s, g1), b.roughly(arcs[1].sigma, t, g2)
        gamma = e2 * (a.sin0 * one - b.sin0 * two)
        p = _inverse_w(e2 * (1.0 - s * s))
        step = gamma * p
        curve = -0.5 * e2 * s * (g1 * g2) * o.inv
        v = step + (step * p) * (step * p) * curve
        regular = gamma * gamma * (0.5 * _REGULAR * (a.tilt() + b.tilt())) <= o.sine * o.sine

        # Second sample
        n = self.sample(sign, v, o, arcs, m)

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
        return Crossing(
            a.meters(n.arcs[0], n.s, n.g1, n.gamma1, more1),
            b.meters(n.arcs[1], n.t, n.g2, n.gamma2, more2),
            a.c * cos - a.s * a.ca * sin,
            a.sa * sin,
            n.s + shift * (n.g1 - second * n.s),
            n.gamma1 + half * (e2 * a.sin0) * shift,
            n.at.sine,
            (arcs[0].sigma, arcs[1].sigma),
            regular,
        )


def from_azimuths(p: Point, azi1: Real, q: Point, azi2: Real, m: Functions) -> Lines:
    """Two geodesics, each given by a point and an azimuth in degrees."""
    sa1, ca1 = _azimuth(azi1, m)
    sa2, ca2 = _azimuth(azi2, m)
    # The sine of the exact difference of the azimuths
    d, rest = difference(azi2, azi1)
    quarters = m.rint(d / 90.0)
    x, tiny = (d - 90.0 * quarters) * DEG2RAD, rest * DEG2RAD
    s, c = m.sin(x), m.cos(x)
    turn, _ = quadrant(quarters, s + c * tiny, c - s * tiny, m)
    a, b = Line.of(p.s, p.c, sa1, ca1), Line.of(q.s, q.c, sa2, ca2)
    return Lines.of(a, b, turn, separation(p, q, m), m)


def from_directions(
    p: Point, d: tuple[Real, Real], q: Point, e: tuple[Real, Real], m: Functions
) -> Lines:
    """The same for two points with the sine and the cosine of the azimuths."""
    a, b = Line.of(p.s, p.c, *d), Line.of(q.s, q.c, *e)
    return Lines.of(a, b, d[0] * e[1] - d[1] * e[0], separation(p, q, m), m)


# --------------------------------------------------------------------------------------------------
# Lists, and the geodesic between two points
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
