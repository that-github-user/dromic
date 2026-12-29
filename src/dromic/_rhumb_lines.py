"""Crossings of two loxodromes in closed form, without iteration.

Python mirror of ``dromic-core/src/geometry/rhumb_lines.rs``. All formulas are written once and
serve both single floats (with :mod:`math`) and arrays (with NumPy).

The longitude ``lambda`` and the isometric latitude ``psi`` are the coordinates of the Mercator
plane, in which loxodromes are straight lines. Let ``Lambda`` and ``Psi`` be the differences of
these coordinates between two given points, and let the loxodromes through them have the azimuths
``alpha_1`` and ``alpha_2``. In this plane the ways from the given points to the crossing have the
lengths::

    t_1 = (Lambda cos(alpha_2) - Psi sin(alpha_2)) / sin(alpha_1 - alpha_2)
    t_2 = (Lambda cos(alpha_1) - Psi sin(alpha_1)) / sin(alpha_1 - alpha_2)

No equation is left. The rest leads back from the plane to the ellipsoid:

- **Latitude.** On the way from the latitude ``phi`` the isometric latitude changes by
  ``x = t cos(alpha)``. For ``x >= 0`` the conformal latitude ``chi`` changes by
  ``2 arctan(c E / (u E + u + v))`` with ``E = exp(x) - 1``, ``c = cos(phi)``, ``u = c exp(psi)``,
  and ``v = c exp(-psi)``. For ``x < 0`` the numbers ``u`` and ``v`` change places, and ``E``
  belongs to ``|x|``. All terms are positive, so that nothing cancels.
- **Lengths.** Two finite sums of sines of multiples of ``2 chi`` give the geodetic latitude and the
  length of the meridian. For WGS84 six terms are enough. The length along the loxodrome is that of
  the meridian divided by ``cos(alpha)``.
- **Nearest crossing.** ``Lambda`` may contain any number of revolutions, and each number belongs to
  one crossing. As a function of the length of the meridian, ``|s_1| + |s_2|`` is convex, and it is
  smallest at the given point of that loxodrome whose azimuth has the smaller ``|cos(alpha)|``.
  Therefore only the two crossings next to this point are compared.

The formulas hold for all azimuths. For a parallel, ``cos(alpha) = 0`` is replaced by a tiny number.

If the angle between the loxodromes is small, rounding errors move the crossing along both of them.
The longer way then follows from the shorter one, so that both ways lead to the same point.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache, partial
from typing import Any, NamedTuple, TypeVar

import numpy as np

from dromic._constants import C_CHI_MU_EXACT, WGS84_A, WGS84_F, _eval_horner_n
from dromic._geodesic_lines import (
    DEG2RAD,
    MANY_TURNS,
    RAD2DEG,
    TAU,
    BoolArray,
    in_blocks,
    quadrant,
    wrap,
)
from dromic._inverse_samples import ARRAY, FLOAT, Functions, Real, difference
from dromic._rhumb_geodesic_intersect import C_PHI_CHI_8
from dromic._types import FloatArray

_PARALLEL: float = 1e-12
"""Loxodromes with a smaller sine of the angle between them do not cross."""
_ZONAL: float = 1e-25
"""Takes the place of ``cos(alpha) = 0``."""
_BEYOND: float = 80.0
"""At this distance in the Mercator plane from any point the pole is reached."""
_POLE: float = 1.24e-16
"""Latitudes with a smaller cosine are rounded to those of the poles."""
_SHALLOW: float = 0.125
"""The longer way follows from the shorter one if the sine of the angle is smaller than this."""
_TOLERANCE: float = 1e-6
"""Tolerance in meters at the ends of a segment."""
_SAME: float = 1e-7
_RELATIVELY_SAME: float = 1e-13
"""Two sums ``|s1| + |s2|`` count as equal up to this difference in meters, or relative to the
sum."""
_TINY: float = 1e-140
"""Segments shorter than this in the Mercator plane have no accurate square."""
_LARGE: float = 2.0**900
_DEG2RAD_LOW: float = 2.9486522708701687e-19
"""``DEG2RAD`` plus this number is the exact value."""
_SPLIT: float = 2.0**27 + 1.0

Four = tuple[Real, Real, Real, Real]
Two = tuple[Real, Real]
_NONE: tuple[float, float, float, float] = (math.nan, math.nan, math.nan, math.nan)


# --------------------------------------------------------------------------------------------------
# Constants of an ellipsoid
# --------------------------------------------------------------------------------------------------

_C_MU_CHI_8: tuple[tuple[float, ...], ...] = (
    (
        1 / 2,
        -2 / 3,
        5 / 16,
        41 / 180,
        -127 / 288,
        7891 / 37800,
        72161 / 387072,
        -18975107 / 50803200,
    ),
    (
        13 / 48,
        -3 / 5,
        557 / 1440,
        281 / 630,
        -1983433 / 1935360,
        13769 / 28800,
        148003883 / 174182400,
    ),
    (
        61 / 240,
        -103 / 140,
        15061 / 26880,
        167603 / 181440,
        -67102379 / 29030400,
        79682431 / 79833600,
    ),
    (49561 / 161280, -179 / 168, 6601661 / 7257600, 97445 / 49896, -40176129013 / 7664025600),
    (34729 / 80640, -3418889 / 1995840, 14644087 / 9123840, 2605413599 / 622702080),
    (212378941 / 319334400, -30705481 / 10378368, 175214326799 / 58118860800),
    (1522256789 / 1383782400, -16759934899 / 3113510400),
    (1424729850961 / 743921418240,),
)
"""Conformal to rectifying latitude, ``mu - chi = sum_k C_k(n) sin(2 k chi)``, to order ``n^8``."""
_ORDER: int = 8


class Spheroid(NamedTuple):
    """An ellipsoid of revolution with a flattening up to 1/100, described by series."""

    radius: float
    """The meridian between two rectifying latitudes ``mu`` has the length
    ``radius (mu_2 - mu_1)``."""
    quarter: tuple[float, float]
    """A quarter of the meridian as the sum of two numbers."""
    shift: tuple[float, ...]
    """``e artanh(e s) = s (c_0 + c_1 s^2 + ...)``."""
    phi: tuple[float, ...]
    mu: tuple[float, ...]
    """``phi = chi + sum_k phi_k sin(2 k chi)`` and ``mu = chi + sum_k mu_k sin(2 k chi)``."""
    chi: tuple[float, ...]
    """``chi = mu + sum_k chi_k sin(2 k mu)``."""


def _coefficients(table: tuple[tuple[float, ...], ...], n: float) -> tuple[float, ...]:
    """``n^k (c_(k, 0) + c_(k, 1) n + ...)`` for ``k = 1, 2, ...``."""
    out, power = [], n
    for row in table:
        total = 0.0
        for c in reversed(row):
            total = total * n + c
        out.append(total * power)
        power *= n
    return tuple(out)


@lru_cache(maxsize=64)
def spheroid(a: float, f: float) -> Spheroid:
    """For WGS84 six terms of the series are enough, and eight terms for all other ellipsoids."""
    n, e2 = f / (2.0 - f), f * (2.0 - f)
    phi, mu = _coefficients(C_PHI_CHI_8, n), _coefficients(_C_MU_CHI_8, n)
    if a == WGS84_A and f == WGS84_F:
        radius = 6367449.145823415
        quarter = 10001965.729312724, -6.9077713040975e-10
        few = 6
    else:
        z = n * n
        radius = (
            a / (1.0 + n) * (1.0 + z / 4.0 + z * z / 64.0 + z**3 / 256.0 + 25.0 * z**4 / 16384.0)
        )
        quarter = 0.5 * math.pi * radius, 0.0
        few = _ORDER
    shift = tuple(e2 ** (m + 1) / (2 * m + 1) for m in range(few + 1))
    chi = tuple(float(c) for c in _eval_horner_n(C_CHI_MU_EXACT, n))
    return Spheroid(radius, quarter, shift, phi[:few], mu[:few], chi)


# --------------------------------------------------------------------------------------------------
# Functions with little rounding error
# --------------------------------------------------------------------------------------------------


def _product(a: Real, b: Real) -> Two:
    """The exact product as the sum of two numbers (Dekker 1971)."""
    p = a * b
    x, y = _SPLIT * a, _SPLIT * b
    a1, b1 = x - (x - a), y - (y - b)
    a2, b2 = a - a1, b - b1
    return p, ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2


def _radians(x: Real, lo: Real) -> Two:
    """``x + lo`` degrees in radians as the sum of two numbers."""
    r, rest = _product(x, DEG2RAD)
    return r, rest + (x * _DEG2RAD_LOW + lo * DEG2RAD)


def _sincos(x: Real, lo: Real, m: Functions) -> Two:
    """Sine and cosine of ``x + lo`` degrees for ``|x| <= 45``."""
    r, rest = _radians(x, lo)
    s, c = m.sin(r), m.cos(r)
    return s + c * rest, c - s * rest


def _across(hi: Real, lo: Real, psi: Real, azimuth: Two) -> Real:
    """``lambda c - psi s`` for ``lambda = hi + lo``."""
    s, c = azimuth
    p, p_lo = _product(hi, c)
    q, q_lo = _product(psi, s)
    return (p - q) + ((p_lo - q_lo) + lo * c)


def _ratio(x: Real, y: Real) -> Two:
    """``x / y`` as the sum of two numbers."""
    t = x / y
    p, lo = _product(t, y)
    return t, ((x - p) - lo) / y


def _part(t: Two, c: Real) -> Two:
    """``t c`` as the sum of two numbers."""
    x, lo = _product(t[0], c)
    return x, lo + t[1] * c


# --------------------------------------------------------------------------------------------------
# From the Mercator plane to the ellipsoid
# --------------------------------------------------------------------------------------------------


class Place(NamedTuple):
    """A given point."""

    lat: Real
    lon: Real
    """Coordinates in degrees."""
    s: Real
    c: Real
    """Sine and cosine of the geodetic latitude."""
    shift: Real
    """``e artanh(e s)``."""

    @classmethod
    def of(cls, lat: Real, lon: Real, body: Spheroid, m: Functions) -> Place:
        size = abs(lat)
        high = size > 45.0
        s, c = _sincos(m.where(high, 90.0 - size, size), 0.0, m)
        y = m.copysign(m.where(high, c, s), lat)
        z, total = y * y, body.shift[-1]
        for k in body.shift[-2::-1]:
            total = total * z + k
        return cls(lat, lon, y, m.where(high, s, c), y * total)

    def rise(self, q: Place, m: Functions) -> Real:
        """The isometric latitude of another point minus that of this one."""
        # sin(phi_2) - sin(phi_1). Small differences of the latitudes enter without cancellation
        angle = q.lat - self.lat
        near = abs(angle) <= 45.0
        small, _ = _sincos(m.where(near, angle, 0.0), 0.0, m)
        sine = m.where(near, small, q.s * self.c - self.s * q.c)
        cosine = self.c * q.c + self.s * q.s
        ahead = cosine > 0.0
        top = m.where(ahead, sine * (self.c + q.c), q.s - self.s)
        bottom = m.where(ahead, 1.0 + cosine, 1.0)
        return m.asinh(top / (bottom * (self.c * q.c))) - (q.shift - self.shift)


class _Base(NamedTuple):
    """What the ways from a given point to other parallels have in common."""

    c: Real
    up: Real
    down: Real
    both: Real
    """``c exp(psi)``, ``c exp(-psi)``, and their sum."""
    square: Real
    """``8 c^2``."""

    @classmethod
    def of(cls, p: Place, m: Functions) -> _Base:
        side = m.copysign(1.0, p.s)
        shift, more = p.shift * side, 1.0 + abs(p.s)
        # cosh and sinh
        w = shift * shift
        even = 1.0 + w * (0.5 + w * (1.0 / 24.0 + w / 720.0))
        odd = shift * (1.0 + w * (1.0 / 6.0 + w * (1.0 / 120.0 + w / 5040.0)))
        square = p.c * p.c
        big, small = more * (even - odd), square / more * (even + odd)
        north, half = side > 0.0, even - abs(p.s) * odd
        up, down = m.where(north, big, small), m.where(north, small, big)
        return cls(p.c, up, down, half + half, 8.0 * square)


class _Change(NamedTuple):
    """The change of the latitudes on the way from a given point to another parallel, without its
    sign."""

    k: Real
    r: Real
    """The conformal latitude changes by ``k pi / 2 + r``."""
    phi: Real
    mu: Real
    """What the geodetic and the rectifying latitude change more than that."""
    cosine: Real
    """Cosine of the new conformal latitude."""

    @classmethod
    def of(cls, p: _Base, way: Two, body: Spheroid, m: Functions) -> _Change:
        """For the difference ``way`` of the isometric latitudes."""
        x, lo = way
        north, size = x > 0.0, abs(x)
        far = size > _BEYOND
        less = m.expm1(m.where(far, _BEYOND, size))
        lo = m.where(far, 0.0, m.where(north, lo, -lo))
        less = less + (less + 1.0) * lo
        e = less + 1.0
        u, v = m.where(north, p.up, p.down), m.where(north, p.down, p.up)
        # The tangent of half the change of the conformal latitude
        top, top_lo = _product(p.c, less)
        below, ue = u * less + p.both, u * e
        up = top > below
        num, den = m.minimum(top, below), m.maximum(top, below)
        half = num > 0.41421356237309503 * den
        less_lo, more_lo = m.where(up, -top_lo, top_lo), top_lo
        step = m.where(half, 1.0, 0.0)
        diff, total = num - den, num + den
        num_lo = m.where(half, (num - (diff + den)) + less_lo, m.where(up, 0.0, top_lo))
        den_lo = m.where(half, (num - (total - den)) + more_lo, m.where(up, top_lo, 0.0))
        num, den = m.where(half, diff, num), m.where(half, total, den)
        rest = (num_lo * den - num * den_lo) / (den * den + num * num)
        r = m.atan2(num, den) + rest

        # Products of the sines and of the cosines of both latitudes
        bottom = (ue * e + v) * p.both
        sines = 2.0 * (u - v) * (ue * e - v)
        cosines = p.square * e
        x, y = (cosines - sines) / bottom, (cosines + sines) / bottom
        # 2 cos(k (chi_1 + chi_2)) sin(k (chi_2 - chi_1)) / sin(chi_2 - chi_1)
        c0, c1, s0, s1 = 2.0, x, 0.0, 1.0
        phi, mu = x * body.phi[0], x * body.mu[0]
        for a, b in zip(body.phi[1:], body.mu[1:], strict=True):
            c0, c1 = c1, x * c1 - c0
            s0, s1 = s1, y * s1 - s0
            term = c1 * s1
            phi, mu = phi + term * a, mu + term * b
        sine = 2.0 * (top * below) / bottom
        return cls(
            m.where(up, 2.0 - step, step),
            2.0 * m.where(up, -r, r),
            sine * phi,
            sine * mu,
            4.0 * (p.c * e * p.both) / bottom,
        )

    def degrees(self) -> Real:
        """The change of the geodetic latitude."""
        return self.k * 90.0 + (self.r + self.phi) * RAD2DEG

    def meters(self, body: Spheroid, cosine: Real) -> Real:
        """The length of the loxodrome, from the cosine of its azimuth."""
        rest = self.r * body.radius + (self.k * body.quarter[1] + self.mu * body.radius)
        return (self.k * body.quarter[0] + rest) / cosine


# --------------------------------------------------------------------------------------------------
# Two loxodromes
# --------------------------------------------------------------------------------------------------


def _longitude(from_: Real, to: Real, m: Functions) -> Two:
    """The difference of two longitudes in degrees without whole revolutions."""
    d, lo = difference(from_, to)
    return difference(-lo, d - 360.0 * m.rint(d / 360.0))


def _shorter(from_: Real, to: Real, m: Functions) -> Real:
    """The difference of the longitudes in radians along a segment, at most half a revolution."""
    r, lo = _longitude(from_, to, m)
    # Half a revolution goes in the direction of the given numbers
    side = m.where(lo == 0.0, to - from_, -lo)
    return _radians(m.where(abs(r) == 180.0, m.copysign(180.0, side), r), lo)[0]


def _directions(azi1: Real, azi2: Real, m: Functions) -> tuple[Two, Two, Two]:
    """Sines and cosines of two azimuths in degrees, and those of the first one minus the second
    one."""

    def of(azi: Real, lo: Real) -> Two:
        q = m.rint(azi / 90.0)
        s, c = _sincos(azi - 90.0 * q, lo, m)
        return quadrant(q, s, c, m)

    return of(azi1, 0.0), of(azi2, 0.0), of(*difference(azi2, azi1))


def _angle(a: Two, b: Two) -> Two:
    """Sine and cosine of the first azimuth minus the second one."""
    p, p_lo = _product(a[0], b[1])
    q, q_lo = _product(a[1], b[0])
    return (p - q) + (p_lo - q_lo), a[1] * b[1] + a[0] * b[0]


class Crossing(NamedTuple):
    """One crossing of two loxodromes."""

    result: Four
    """Latitude and longitude in degrees, and the lengths from the given points in meters."""
    ways: Two
    """The lengths in the Mercator plane."""

    def cost(self) -> Real:
        """``|s1| + |s2|``."""
        return abs(self.result[2]) + abs(self.result[3])


class Lines(NamedTuple):
    """Two loxodromes through given points."""

    p: Place
    q: Place
    a: Two
    b: Two
    """Sine and cosine of the azimuths."""
    turn: Two
    """Sine and cosine of the first azimuth minus the second one."""
    slopes: Two
    """The cosines of both azimuths without zeros."""
    lon: Two
    """Difference of the longitudes in degrees, at most half a revolution."""
    psi: Real
    """Difference of the isometric latitudes."""

    @classmethod
    def of(cls, p: Place, q: Place, a: Two, b: Two, turn: Two, m: Functions) -> Lines:
        slopes = m.where(a[1] == 0.0, _ZONAL, a[1]), m.where(b[1] == 0.0, _ZONAL, b[1])
        return cls(p, q, a, b, turn, slopes, _longitude(p.lon, q.lon, m), p.rise(q, m))

    def crossing(self, body: Spheroid, k: Real, m: Functions) -> Crossing:
        """The crossing for ``k`` more revolutions of the second point."""
        p, q, a, b, psi = self.p, self.q, self.a, self.b, self.psi
        (sine, cosine), (slope1, slope2) = self.turn, self.slopes

        # Difference of the longitudes in radians
        degrees, rest = difference(-self.lon[0], 360.0 * k)
        hi, lo = _radians(degrees, rest + self.lon[1])
        # Both ways in the Mercator plane
        n1, n2 = _across(hi, lo, psi, b), _across(hi, lo, psi, a)
        (t1, rest1), (t2, rest2) = _ratio(n1, sine), _ratio(n2, sine)
        # For a small angle the longer one follows from the shorter one
        shallow, first = abs(sine) < _SHALLOW, abs(n1) <= abs(n2)
        new1, new2 = shallow & m.logical_not(first), shallow & first
        far1 = t2 * cosine + (hi * a[0] + psi * a[1])
        far2 = t1 * cosine - (hi * b[0] + psi * b[1])
        t1, rest1 = m.where(new1, far1, t1), m.where(new1, 0.0, rest1)
        t2, rest2 = m.where(new2, far2, t2), m.where(new2, 0.0, rest2)

        # The same on the ellipsoid
        way1, way2 = _part((t1, rest1), slope1), _part((t2, rest2), slope2)
        one = _Change.of(_Base.of(p, m), way1, body, m)
        two = _Change.of(_Base.of(q, m), way2, body, m)
        s1 = m.copysign(one.meters(body, abs(slope1)), t1)
        s2 = m.copysign(two.meters(body, abs(slope2)), t2)

        # The place follows from the nearer point
        near = abs(way1[0]) <= abs(way2[0])
        change = m.where(near, one.degrees(), two.degrees())
        change = m.copysign(change, m.where(near, way1[0], way2[0]))
        # The latitude of a parallel stays as it is
        change = m.where(m.where(near, a[1], b[1]) == 0.0, 0.0, change)
        lat = m.where(near, p.lat, q.lat) + change
        small = m.where(near, one.cosine, two.cosine)
        east1, east2 = t1 * a[0], t2 * b[0]
        near = abs(east1) <= abs(east2)
        lon = m.where(near, p.lon, q.lon) + m.where(near, east1, east2) * RAD2DEG
        # A pole has every longitude. That of a meridian is the most natural one
        pole = (small <= _POLE) | (abs(lat) >= 90.0)
        other = m.where(b[0] == 0.0, wrap(q.lon, m), 0.0)
        other = m.where(a[0] == 0.0, wrap(p.lon, m), other)
        lat = m.where(pole, m.copysign(90.0, lat), lat)
        return Crossing(
            (lat + 0.0, m.where(pole, other, wrap(lon, m)), s1 + 0.0, s2 + 0.0), (t1, t2)
        )

    def nearest(self, body: Spheroid, m: Functions) -> tuple[Four, Real]:
        """The nearest crossing, and whether it is certain."""
        (slope1, slope2), psi = self.slopes, self.psi
        size1, size2 = abs(slope1), abs(slope2)
        # The loxodrome closer to a parallel. Without rounding, `start` is the number of revolutions
        # for which the crossing is its given point
        first = size1 <= size2
        sine, slope = m.where(first, self.b[0], self.a[0]), m.where(first, slope2, slope1)
        start = (psi * sine / slope * RAD2DEG - self.lon[0]) / 360.0
        k = m.rint(start)
        best = self.crossing(body, k, m)

        # Change of the isometric latitude from one crossing to the next one
        period = abs(TAU * (slope1 * slope2) / self.turn[0])
        way = m.where(first, best.ways[0], best.ways[1])
        size, c = m.minimum(size1, size2), m.where(first, self.p.c, self.q.c)
        # The other crossing next to this point is certainly farther away if its distance from the
        # parallel of the point is large enough. At a distance y from this parallel in the Mercator
        # plane the loxodrome has at least the length 0.85 radius c y / (1 + y) / |cos(alpha)|
        y = period - abs(way * size)
        sure = best.cost() * size * (1.0 + y) < 0.85 * body.radius * c * y
        # For equal cosines all crossings between the parallels of both points have the same sum
        many = (abs(size1 - size2) <= _PARALLEL * size1) & (abs(psi) >= 0.999 * period)
        if m is FLOAT:
            if not sure:
                other = self.crossing(body, k + m.copysign(1.0, start - k), m)
                best, sure = _nearer(best, other, m)
            return best.result, sure and not many
        at = np.flatnonzero(~sure)
        if at.size:
            now: Crossing = _taken(best, at)
            step = k[at] + np.copysign(1.0, (start - k)[at])
            now, sure[at] = _nearer(now, _taken(self, at).crossing(body, step, m), m)
            for x, new in zip(best.result, now.result, strict=True):
                x[at] = new
        return best.result, sure & ~many


def _nearer(x: Crossing, y: Crossing, m: Functions) -> tuple[Crossing, Real]:
    """The one of two crossings with the smaller sum of the lengths, and whether the sums differ."""
    one, two = x.cost(), y.cost()
    nearer = two < one
    result = tuple(m.where(nearer, b, a) for a, b in zip(x.result, y.result, strict=True))
    sure = abs(two - one) > _SAME + _RELATIVELY_SAME * (one + two)
    return Crossing((result[0], result[1], result[2], result[3]), x.ways), sure


_Tuple = TypeVar("_Tuple", bound=tuple[Any, ...])


def _taken(x: _Tuple, at: Any) -> _Tuple:
    """Some of the elements of all arrays in a tuple."""
    parts = (_taken(v, at) if isinstance(v, tuple) else v[at] for v in x)
    return type(x)(*parts) if hasattr(x, "_fields") else type(x)(parts)


# --------------------------------------------------------------------------------------------------
# The nearest crossing of two loxodromes
# --------------------------------------------------------------------------------------------------


def _nearest(
    lat1: Real,
    lon1: Real,
    azi1: Real,
    lat2: Real,
    lon2: Real,
    azi2: Real,
    body: Spheroid,
    m: Functions,
) -> tuple[Four, Real]:
    """The nearest crossing, and whether it is certain."""
    a, b, turn = _directions(azi1, azi2, m)
    p, q = Place.of(lat1, lon1, body, m), Place.of(lat2, lon2, body, m)
    result, sure = Lines.of(p, q, a, b, turn, m).nearest(body, m)
    return result, sure & (abs(turn[0]) > _PARALLEL)


def _reduced(x: float) -> float:
    """An angle in degrees, without revolutions if there are many of them."""
    return x if abs(x) <= MANY_TURNS else math.remainder(x, 360.0)


def _nearest_block(body: Spheroid, *x: FloatArray) -> tuple[tuple[FloatArray, ...], BoolArray]:
    lat1, lon1, azi1, lat2, lon2, azi2 = x
    values, good = _nearest(lat1, lon1, azi1, lat2, lon2, azi2, body, ARRAY)
    size = np.maximum(np.maximum(abs(lon1), abs(lon2)), np.maximum(abs(azi1), abs(azi2)))
    return values, good & (abs(lat1) < 90.0) & (abs(lat2) < 90.0) & (size <= MANY_TURNS)


def nearest_crossing(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    body: Spheroid,
) -> tuple[float, float, float, float]:
    """Latitude, longitude, and both lengths of the nearest crossing of two loxodromes, each of them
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
    lon1, azi1, lon2, azi2 = _reduced(lon1), _reduced(azi1), _reduced(lon2), _reduced(azi2)
    if abs(lat1) < 90.0 and abs(lat2) < 90.0:
        try:
            values, good = _nearest(lat1, lon1, azi1, lat2, lon2, azi2, body, FLOAT)
            if good:
                return values
        except ZeroDivisionError:
            pass
    return _nearest_of_all(lat1, lon1, azi1, lat2, lon2, azi2, body)


def nearest_crossings(
    columns: Sequence[FloatArray], out: Sequence[FloatArray], body: Spheroid
) -> None:
    """The same for arrays with one dimension."""
    rest = partial(nearest_crossing, body=body)
    in_blocks([partial(_nearest_block, body)], rest, columns, out)


# --------------------------------------------------------------------------------------------------
# The first crossing of two segments
# --------------------------------------------------------------------------------------------------


class _Touch(NamedTuple):
    """Whether two segments cross for a certain number of revolutions."""

    way: Real
    """The way to the crossing along the first segment in the Mercator plane."""
    hit: Real
    clear: Real
    """Whether this is certain."""

    @classmethod
    def of(cls, lam: Real, psi: Real, a: Two, b: Two, inv: Real, ends: Four) -> _Touch:
        """``ends`` contains the lengths of the segments, and the tolerances at their ends."""
        size1, size2, tolerance1, tolerance2 = ends
        t1 = (lam * b[1] - psi * b[0]) * inv
        t2 = (lam * a[1] - psi * a[0]) * inv
        # Rounding errors of the directions count if the segments are almost parallel
        error = 3e-15 * (abs(lam) + abs(psi) + size1 + size2) * abs(inv)
        in1, out1 = _between(t1, size1, tolerance1 + error)
        in2, out2 = _between(t2, size2, tolerance2 + error)
        hit = in1 & in2
        return cls(t1, hit, hit | out1 | out2)


def _between(t: Real, size: Real, margin: Real) -> Two:
    """Whether ``0 < t < size`` and whether ``t`` is outside, both with a margin."""
    beyond = abs(t - 0.5 * size) - 0.5 * size
    return beyond < -margin, beyond > margin


def _between_segments(x: Sequence[Real], body: Spheroid, m: Functions) -> tuple[Four, Real]:
    """The first crossing of two segments, and whether it is certain."""
    p1, p2, p3, p4 = (Place.of(x[i], x[i + 1], body, m) for i in (0, 2, 4, 6))
    # The segments and the way between their first points in the Mercator plane
    east1, north1 = _shorter(p1.lon, p2.lon, m), p1.rise(p2, m)
    east2, north2 = _shorter(p3.lon, p4.lon, m), p3.rise(p4, m)
    size1 = m.sqrt(east1 * east1 + north1 * north1)
    size2 = m.sqrt(east2 * east2 + north2 * north2)
    a, b = (east1 / size1, north1 / size1), (east2 / size2, north2 / size2)
    turn = _angle(a, b)
    d, _ = _longitude(p1.lon, p3.lon, m)
    psi = p1.rise(p3, m)

    # Two numbers of revolutions are possible
    inv, step = 1.0 / turn[0], -m.copysign(1.0, d)
    tolerances = 2e-13 / m.minimum(p1.c, p2.c), 2e-13 / m.minimum(p3.c, p4.c)
    ends = size1, size2, *tolerances
    one = _Touch.of(d * DEG2RAD, psi, a, b, inv, ends)
    two = _Touch.of((d + 360.0 * step) * DEG2RAD, psi, a, b, inv, ends)

    parallel = abs(turn[0]) <= _PARALLEL
    valid = m.minimum(size1, size2) > _TINY
    # Two half revolutions can touch each other after a third number of revolutions
    small = abs(east1) + abs(east2) <= 6.28
    good = valid & (parallel | (small & one.clear & two.clear))
    hit = good & m.logical_not(parallel) & (one.hit | two.hit)
    k = m.where(two.hit & (m.logical_not(one.hit) | (two.way < one.way)), step, 0.0)
    lines = Lines.of(p1, p3, a, b, turn, m)
    if m is FLOAT:
        return lines.crossing(body, k, m).result if hit else _NONE, good
    at = np.flatnonzero(hit)
    out = tuple(np.full(hit.shape, np.nan) for _ in range(4))
    if at.size:
        found = _taken(lines, at).crossing(body, k[at], m).result
        for values, new in zip(out, found, strict=True):
            values[at] = new
    return (out[0], out[1], out[2], out[3]), good


def _apart_block(*x: FloatArray) -> tuple[tuple[FloatArray, ...], BoolArray]:
    """Segments whose latitudes are apart. Along a loxodrome the latitude changes in one direction
    only."""
    lat1, _, lat2, _, lat3, _, lat4, _ = x
    apart = np.minimum(lat1, lat2) - np.maximum(lat3, lat4) > 1e-10
    apart |= np.minimum(lat3, lat4) - np.maximum(lat1, lat2) > 1e-10
    for lat in (lat1, lat2, lat3, lat4):
        apart &= abs(lat) < 90.0
    for lon in x[1::2]:
        apart &= abs(lon) <= MANY_TURNS
    nothing = np.full(lat1.shape, np.nan)
    return (nothing,) * 4, apart


def _segments_block(body: Spheroid, *x: FloatArray) -> tuple[tuple[FloatArray, ...], BoolArray]:
    values, good = _between_segments(x, body, ARRAY)
    for lat, lon in zip(x[::2], x[1::2], strict=True):
        good = good & (abs(lat) < 90.0) & (abs(lon) <= MANY_TURNS)
    return values, good


def segment_crossing(*x: float, body: Spheroid) -> tuple[float, float, float, float]:
    """Latitude, longitude, and the lengths from the first points of the first crossing of two
    segments, each of them given by the coordinates of two points."""
    if max(map(abs, x[::2])) < 90.0 and max(map(abs, x[1::2])) <= MANY_TURNS:
        try:
            values, good = _between_segments(x, body, FLOAT)
            if good:
                return values
        except ZeroDivisionError:
            pass
    hits = all_crossings(*x, body=body)
    return hits[0] if hits else _NONE


def segment_crossings(
    columns: Sequence[FloatArray], out: Sequence[FloatArray], body: Spheroid
) -> None:
    """The same for arrays with one dimension."""
    rest = partial(segment_crossing, body=body)
    in_blocks([_apart_block, partial(_segments_block, body)], rest, columns, out)


# --------------------------------------------------------------------------------------------------
# General search for single problems
# --------------------------------------------------------------------------------------------------


def _to_poles(lat: float, body: Spheroid) -> tuple[float, float]:
    """Distances in meters from a point to the North Pole and to the South Pole."""
    high, low = body.quarter
    if abs(lat) == 90.0:
        return (0.0, 2.0 * (high + low)) if lat > 0.0 else (2.0 * (high + low), 0.0)
    base = _Base.of(Place.of(lat, 0.0, body, FLOAT), FLOAT)
    north, south = (
        _Change.of(base, (way, 0.0), body, FLOAT).meters(body, 1.0)
        for way in (2.0 * _BEYOND, -2.0 * _BEYOND)
    )
    return north, south


class _Track(NamedTuple):
    """A loxodrome, or a segment of one."""

    lat: float
    lon: float
    """Coordinates in degrees of one of its points that is not a pole."""
    azimuth: tuple[float, float]
    """Sine and cosine."""
    offset: float = 0.0
    """Length from the start up to this point in meters."""
    length: float = math.inf
    east: float = 0.0
    """Difference of the longitudes of its ends in radians."""

    @classmethod
    def between(
        cls, p: tuple[float, float], q: tuple[float, float], body: Spheroid
    ) -> _Track | None:
        """The segment between two points."""
        poles = abs(p[0]) == 90.0, abs(q[0]) == 90.0
        if not any(poles):
            from_ = Place.of(*p, body, FLOAT)
            east = _shorter(p[1], q[1], FLOAT)
            north = from_.rise(Place.of(*q, body, FLOAT), FLOAT)
            if east == 0.0 and north == 0.0:
                return None
            # The square of a very small number would vanish
            scale = _LARGE if max(abs(east), abs(north)) <= _TINY else 1.0
            x, y = east * scale, north * scale
            size = math.sqrt(x * x + y * y)
            azimuth = x / size, y / size
            slope, way = (azimuth[1], north) if north else (_ZONAL, _ZONAL * size / scale)
            change = _Change.of(_Base.of(from_, FLOAT), (way, 0.0), body, FLOAT)
            return cls(*p, azimuth, 0.0, change.meters(body, abs(slope)), east)
        if p[0] == q[0]:
            return None
        # A meridian. It belongs to the end that is not a pole
        start, end = _to_poles(p[0], body)[0], _to_poles(q[0], body)[0]
        length = abs(start - end)
        (lat, lon), offset = (p, 0.0) if not poles[0] else (q, length)
        if all(poles):
            lat, lon, offset = 0.0, p[1], 0.5 * length
        return cls(lat, lon, (0.0, math.copysign(1.0, q[0] - p[0])), offset, length)

    def poles(self, body: Spheroid) -> tuple[float, float]:
        """Lengths from the start of a meridian to the North Pole and to the South Pole."""
        north, south = _to_poles(self.lat, body)
        side = self.azimuth[1]
        return self.offset + side * north, self.offset - side * south


def _crossings(
    one: _Track, two: _Track, turn: Two, ks: Sequence[float], body: Spheroid
) -> list[tuple[float, float, float, float]]:
    """The crossings of two loxodromes for some numbers of revolutions."""
    p, q = Place.of(one.lat, one.lon, body, FLOAT), Place.of(two.lat, two.lon, body, FLOAT)
    lines = Lines.of(p, q, one.azimuth, two.azimuth, turn, FLOAT)
    out = []
    for k in ks:
        lat, lon, s1, s2 = lines.crossing(body, k, FLOAT).result
        out.append((lat, lon, one.offset + s1, two.offset + s2))
    return out


def _meridians_cross(lon1: float, lon2: float) -> bool:
    """Whether two meridians in degrees are neither the same nor opposite ones. The others meet only
    at the poles."""
    d = abs(sum(_longitude(lon1, lon2, FLOAT)))
    return d > _PARALLEL and 180.0 - d > _PARALLEL


class _Best:
    """The best one of several crossings."""

    def __init__(self) -> None:
        self.cost = self.longest = math.inf
        self.result = _NONE

    def compare(self, x: tuple[float, float, float, float]) -> None:
        """The smallest ``|s1| + |s2|`` counts. Among equal sums it is the smaller one of the longer
        ways, then the higher latitude, then the smaller longitude, and then the ways ahead."""
        lat, lon, s1, s2 = x
        cost, longest = abs(s1) + abs(s2), max(abs(s1), abs(s2))
        if not math.isfinite(cost):
            return
        same = max(_SAME, _RELATIVELY_SAME * cost)
        old_lat, old_lon, old1, old2 = self.result
        if abs(cost - self.cost) > same:
            better = cost < self.cost
        elif abs(longest - self.longest) > same:
            better = longest < self.longest
        else:
            better = (lat, -abs(lon), s1 + s2) > (old_lat, -abs(old_lon), old1 + old2)
        if better:
            self.cost, self.longest = cost, longest
            self.result = lat + 0.0, lon + 0.0, s1 + 0.0, s2 + 0.0


def _isometric(mu: float, body: Spheroid) -> float:
    """The isometric latitude for a rectifying latitude, for the choice between crossings."""
    chi = mu + sum(c * math.sin(2 * (k + 1) * mu) for k, c in enumerate(body.chi))
    return math.asinh(math.tan(chi))


def _nearest_of_all(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    body: Spheroid,
) -> tuple[float, float, float, float]:
    """The nearest crossing of two loxodromes for all cases that are left over: starts at a pole,
    two meridians, and several crossings with almost the same sum ``|s1| + |s2|``."""
    a, b, turn = _directions(azi1, azi2, FLOAT)
    tracks = [_Track(lat1, lon1, a), _Track(lat2, lon2, b)]
    best = _Best()
    if a[0] == 0.0 and b[0] == 0.0:
        if _meridians_cross(lon1, lon2):
            ends = zip(*(track.poles(body) for track in tracks), strict=True)
            for pole, (s1, s2) in zip((90.0, -90.0), ends, strict=True):
                best.compare((pole, wrap(lon1, FLOAT), s1, s2))
        return best.result
    # A loxodrome that is not a meridian ends at a pole, and there is no other one in this place
    for i, other in ((0, 1), (1, 0)):
        track, crossed = tracks[i], tracks[other]
        if abs(track.lat) == 90.0 and track.azimuth[0] != 0.0:
            if crossed.azimuth[0] != 0.0:
                return _NONE
            s = crossed.poles(body)[0 if track.lat > 0.0 else 1] + 0.0
            lon = wrap(crossed.lon, FLOAT)
            return (track.lat, lon, 0.0, s) if other else (track.lat, lon, s, 0.0)
    if abs(turn[0]) <= _PARALLEL:
        return _NONE
    # A meridian that starts at a pole is given by its point on the parallel of the other point
    for i, other in ((0, 1), (1, 0)):
        track = tracks[i]
        if abs(track.lat) == 90.0:
            lat = tracks[other].lat
            north, south = _to_poles(lat, body)
            way = -north if track.lat > 0.0 else south
            tracks[i] = track._replace(lat=lat, offset=way / track.azimuth[1])

    one, two = tracks
    p, q = (Place.of(track.lat, track.lon, body, FLOAT) for track in tracks)
    lam, psi = _radians(*_longitude(p.lon, q.lon, FLOAT))[0], p.rise(q, FLOAT)
    slope1, slope2 = a[1] or _ZONAL, b[1] or _ZONAL
    size1, size2 = abs(slope1), abs(slope2)
    # Number of revolutions for which the crossing is the first point or the second one
    start1, start2 = (
        (psi * x / slope - lam) / TAU for x, slope in ((b[0], slope2), (a[0], slope1))
    )
    k = float(round(start1 if size1 <= size2 else start2))
    ks = [k - 1.0, k, k + 1.0]
    if abs(size1 - size2) <= _PARALLEL * size1:
        # All crossings between both parallels have the same sum. The one in the middle is the best
        ways = _to_poles(p.lat, body)[0] + _to_poles(q.lat, body)[0]
        middle = _isometric(0.5 * math.pi - 0.5 * ways / body.radius, body)
        middle -= math.asinh(p.s / p.c) - p.shift
        k = float(round(start1 + middle / (TAU * slope1 * slope2 / turn[0])))
        ks += [k - 1.0, k, k + 1.0]
    for x in _crossings(one, two, turn, ks, body):
        best.compare(x)
    return best.result


def all_crossings(*x: float, body: Spheroid) -> list[tuple[float, float, float, float]]:
    """All crossings of two segments, sorted by their distance from the first point."""
    if not (max(map(abs, x[::2])) <= 90.0 and all(map(math.isfinite, x))):
        return []
    p1, p2, p3, p4 = ((x[i], _reduced(x[i + 1])) for i in (0, 2, 4, 6))
    one, two = _Track.between(p1, p2, body), _Track.between(p3, p4, body)
    if one is None or two is None:
        return []
    hits = []

    def add(lat: float, lon: float, s1: float, s2: float) -> None:
        """Adds a crossing if it lies on both segments, and moves lengths next to the ends to the
        ends."""
        if (
            -_TOLERANCE <= s1 <= one.length + _TOLERANCE
            and -_TOLERANCE <= s2 <= two.length + _TOLERANCE
        ):
            s1, s2 = min(max(s1, 0.0), one.length), min(max(s2, 0.0), two.length)
            hits.append((lat + 0.0, lon + 0.0, s1 + 0.0, s2 + 0.0))

    if one.azimuth[0] == 0.0 and two.azimuth[0] == 0.0:
        if _meridians_cross(one.lon, two.lon):
            for pole, s1, s2 in zip((90.0, -90.0), one.poles(body), two.poles(body), strict=True):
                add(pole, wrap(one.lon, FLOAT), s1, s2)
        return sorted(hits, key=lambda hit: hit[2])
    turn = _angle(one.azimuth, two.azimuth)
    if abs(turn[0]) <= _PARALLEL:
        return []

    # Common ends are crossings, however small the angle is
    ks = [-2.0, -1.0, 0.0, 1.0, 2.0]
    lam, _ = _radians(*_longitude(one.lon, two.lon, FLOAT))
    for p, s1, east1 in ((p1, 0.0, 0.0), (p2, one.length, one.east)):
        for q, s2, east2 in ((p3, 0.0, 0.0), (p4, two.length, two.east)):
            if p[0] == q[0] and abs(p[0]) != 90.0 and _longitude(p[1], q[1], FLOAT) == (0.0, 0.0):
                k = float(round((east1 - east2 - lam) / TAU))
                if k in ks:
                    # There is no other crossing for this number of revolutions
                    ks.remove(k)
                    add(p[0], wrap(p[1], FLOAT), s1, s2)
    for hit in _crossings(one, two, turn, ks, body):
        add(*hit)
    return sorted(hits, key=lambda hit: hit[2])
