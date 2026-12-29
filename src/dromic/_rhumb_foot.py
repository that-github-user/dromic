"""The point of a WGS84 loxodrome next to a given point, from two exact geodesics without iteration.

Python mirror of ``dromic-core/src/geometry/rhumb_foot.rs``. All formulas are written once and serve
both single floats (with :mod:`math`) and arrays (with NumPy).

In the Mercator plane a loxodrome is a straight line. Its distance ``p`` from the given point is
known from the coordinates alone. On the ellipsoid the nearest point of the loxodrome is the foot of
a geodesic that meets it at a right angle. Let ``chi`` be the arc of this geodesic on the auxiliary
sphere. The latitude of the foot and the longitude on the sphere are elementary functions of
``chi``, because the azimuth at the foot is known. Together with the integrals of the geodesic, and
with the isometric latitude, they give the function ``p(chi)``, which has to have the given value.

Lengths next to the foot are larger by the factor ``a cos(beta)`` than in the Mercator plane.
Therefore the distance ``x`` in meters satisfies ``d x = a cos(beta) d p``. The factor is positive
and bounded between the poles, so a small error of ``p`` stays small. The foot itself moves along
the loxodrome at a rate that has a closed form as well.

- **Start.** For ``|p| <= 0.4`` a polynomial in ``p`` gives ``chi`` to a few digits. For larger
  values the start is the foot on the sphere. It is a zero of the function
  ``H(t) = Re(exp(-i alpha) sinh(zeta(t)))`` minus a constant, where ``zeta`` runs along the line in
  the Mercator plane. ``H`` is an entire function, and the quotient of two sums over six equally
  spaced samples in ``|t| <= 1.1`` gives the zero.
- **First geodesic.** The gap between ``p(chi)`` for the start and the given value, with the slope
  and the curvature of ``p(chi)``, leads to a second arc.
- **Second geodesic.** The gap ``delta`` that is left in the Mercator plane is smaller than
  ``6e-9``. The rates of both distances remove it. What remains is a term of the order
  ``delta^2 / 2``, and ``delta`` is known, so every result carries its own bound.

An oblique loxodrome turns about the poles infinitely often and passes the given point again and
again. The result belongs to the turns next to the segment: the longitude of the given point lies at
most half a revolution before the first point of the segment or behind the second one. Only if a
pole is nearer than the feet on these turns, the nearest point of all turns is returned.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial
from typing import NamedTuple

import numpy as np

from dromic._geodesic_foot import (
    NODES,
    ROUGH_REDUCED,
    Foot2,
    clamped,
    finish,
    nearest_on_curve,
    on_sphere,
    quotient,
    small,
)
from dromic._geodesic_lines import (
    DEG2RAD,
    MANY_TURNS,
    PI,
    RAD2DEG,
    SERIES,
    TAU,
    Along,
    BoolArray,
    Indices,
    coincident,
    direction,
    in_blocks,
    rise,
)
from dromic._geodesic_numpy import geodesic_distance_scalar_math
from dromic._inverse_samples import (
    ARRAY,
    FLOAT,
    ArcIntegral,
    Functions,
    Point,
    Real,
    difference,
    excess,
    mean_value,
    point,
    rotation,
    slowness,
)
from dromic._types import FloatArray

_NEAR: float = 0.4
"""The polynomial gives the start for distances in the Mercator plane up to this value."""
_GAP: float = 6e-9
"""The gap in the Mercator plane that the second geodesic may leave, times ``1 + |drift|``."""
_PART: float = 0.22
"""Half the distance between the samples of ``H``."""
_QUARTER: float = 1.5
"""A little less than a quarter of a revolution."""
_TINY: float = 1e-140
"""Smaller segments in the Mercator plane have no accurate square."""
_SAME: float = 1e-4
"""Relative difference of two distances that the start can still tell apart."""
_BEYOND: float = 0.79
"""Square of the largest distance on the sphere, in units of the sine of the distance to the
pole."""

_PARALLELS: tuple[float, ...] = tuple(t / (2 * m + 1) for m, t in enumerate(slowness(SERIES.e2)))
"""``t_m / (2 m + 1)`` for the polynomial ``1 / (1 + w) = sum_m t_m sin(beta)^(2 m)``."""
_ROUGH_PARALLELS: tuple[float, ...] = tuple(
    t / (2 * m + 1) for m, t in enumerate(slowness(SERIES.e2, 2))
)
"""The same with a polynomial of degree 2 in ``sin(beta)^2``."""


def _fourier() -> tuple[float, ...]:
    f = 1.0 - SERIES.f1
    n = f / (2.0 - f)
    n2 = n * n
    c0 = (1.0 + n2 / 4.0 + n2 * n2 / 64.0) / (1.0 + n)
    return (
        c0,
        c0 * n * (-1.0 + n2 * (3.0 / 8.0 - n2 / 16.0)),
        c0 * n2 * (-1.0 / 8.0 + n2 / 16.0),
        c0 * n * n2 * (-1.0 / 24.0 + n2 * (3.0 / 128.0)),
        c0 * n2 * n2 * (-5.0 / 256.0),
    )


_MERIDIAN: tuple[float, ...] = _fourier()
"""``int w d beta = c_0 beta + sum_k (c_k / 2) sin(2 k beta)``."""


# --------------------------------------------------------------------------------------------------
# Loxodromes
# --------------------------------------------------------------------------------------------------


def _mean_slowness(s1: Real, s2: Real, rough: bool = False) -> Real:
    """Mean value of ``1 / (1 + w)`` for ``sin(beta)`` between two values, or the same with an error
    of about ``1e-9``."""
    # Complete symmetric polynomials of degree 2, 4, ...
    q, r = s1 * s1 + s2 * s2, s1 * s2
    r2 = r * r
    h1 = q + r
    h2 = q * h1 - r2
    if rough:
        c0, c1, c2 = _ROUGH_PARALLELS
        return c0 + (c1 * h1 + c2 * h2)
    c0, c1, c2, c3, c4, c5 = _PARALLELS
    h3 = q * h2 - r2 * h1
    h4 = q * h3 - r2 * h2
    h5 = q * h4 - r2 * h3
    return c0 + (c1 * h1 + (c2 * h2 + (c3 * h3 + (c4 * h4 + c5 * h5))))


def _roughly(
    table: ArcIntegral, square: Real, sigma: Real, s: Real, g: Real, s3: Real, g3: Real
) -> Real:
    """An integral along the perpendicular with an error of about ``1e-9``, from the point with
    ``s = sin(beta)`` and ``g = cos(beta) cos(azimuth)`` to that with ``s3`` and ``g3``. ``square``
    is ``cos(alpha_0)^2``."""
    a, h = table.a, table.h
    low, high = 2.0 * h[0][1] * square + 2.0 * h[0][0], 2.0 * h[1][0]
    mean = (a[2] * square + a[1]) * square + a[0]
    first = (s * g) * (high * (s * s) + low)
    return mean * sigma + (first - (s3 * g3) * (high * (s3 * s3) + low))


class _Step(NamedTuple):
    """The change from one parallel to another one."""

    sin: Real
    cos: Real
    """Sine and cosine of the difference of the reduced latitudes."""
    psi: Real
    """Difference of the isometric latitudes."""

    @classmethod
    def of(
        cls, s1: Real, c1: Real, s2: Real, c2: Real, sin: Real, cos: Real, m: Functions
    ) -> _Step:
        # sin(beta_2) - sin(beta_1), and the same divided by the cosines
        ahead, cc = cos > 0.0, c1 * c2
        top = m.where(ahead, sin * (c1 + c2), s2 - s1)
        x = top / (m.where(ahead, 1.0 + cos, 1.0) * cc)
        psi = m.asinh(x) - SERIES.e2 * ((x * cc) * _mean_slowness(s1, s2))
        return cls(sin, cos, psi)

    @classmethod
    def between(cls, p: Point, q: Point, m: Functions) -> _Step:
        return cls.of(p.s, p.c, q.s, q.c, rise(p, q, m), p.c * q.c + p.s * q.s, m)

    def radius(self, s1: Real, c1: Real, s2: Real, c2: Real, m: Functions) -> Real:
        """Length along a loxodrome in units of ``a``, divided by that in the Mercator plane."""
        zonal = self.psi == 0.0
        length = _meridian(self.sin, self.cos, c1 * c2 - s1 * s2, m)
        return m.where(zonal, c1, length / m.where(zonal, 1.0, self.psi))

    def along(
        self, s1: Real, c1: Real, s2: Real, c2: Real, ca: Real, flat: Real, m: Functions
    ) -> Real:
        """Length along a loxodrome in units of ``a``, from the cosine of its azimuth and from its
        length ``flat`` in the Mercator plane."""
        zonal = (self.psi == 0.0) | (ca == 0.0)
        length = _meridian(self.sin, self.cos, c1 * c2 - s1 * s2, m)
        # Next to a pole the isometric latitude is not accurate, but the length of the meridian is
        polar = 8.0 * c2 * abs(self.psi) < abs(length * ca)
        top = m.where(zonal, c1 * flat, m.where(polar, length, length * flat))
        return top / m.where(zonal, 1.0, m.where(polar, ca, self.psi))


def _meridian(sin: Real, cos: Real, total: Real, m: Functions) -> Real:
    """Length of the meridian in units of ``a``, from the sine and the cosine of the difference of
    the reduced latitudes and from the cosine of their sum."""
    x, y = 2.0 * total, 2.0 * cos
    # 2 cos(k (beta_1 + beta_2)) and sin(k (beta_2 - beta_1)) / sin(beta_2 - beta_1)
    t2 = x * x - 2.0
    t3 = x * t2 - x
    t4 = x * t3 - t2
    u3 = y * y - 1.0
    u4 = y * u3 - y
    c0, c1, c2, c3, c4 = _MERIDIAN
    ends = 0.5 * ((c1 * x + c2 * (t2 * y)) + (c3 * (t3 * u3) + c4 * (t4 * u4)))
    return c0 * m.atan2(sin, cos) + sin * ends


def _longitude(p: Point, q: Point, m: Functions) -> Real:
    """The difference of the longitudes in radians, at most half a revolution."""
    d, rest = difference(p.lon, q.lon)
    r = d - 360.0 * m.rint(d / 360.0)
    # Half a revolution goes in the direction of the given numbers
    half = m.copysign(180.0, m.where(rest == 0.0, d, -rest))
    return m.where(abs(r) == 180.0, half, r) * DEG2RAD + rest * DEG2RAD


class RhumbLeg(NamedTuple):
    """A segment of a loxodrome."""

    p1: Point
    p2: Point
    sa: Real
    ca: Real
    """Sine and cosine of the azimuth."""
    lam: Real
    """Difference of the longitudes in radians."""
    size: Real
    length: Real
    """Length in the Mercator plane, and in meters."""

    @classmethod
    def of(cls, p1: Point, p2: Point, m: Functions, scale: float = 1.0) -> RhumbLeg:
        """The segment between two points. It is not valid if one of them is a pole, and for a size
        below ``_TINY / scale``."""
        lam = _longitude(p1, p2, m)
        step = _Step.between(p1, p2, m)
        x, y = scale * lam, scale * step.psi
        size = m.sqrt(x * x + y * y)
        radius = step.radius(p1.s, p1.c, p2.s, p2.c, m)
        length = SERIES.a * radius * (size / scale)
        return cls(p1, p2, x / size, y / size, lam, size / scale, length)

    @classmethod
    def between(cls, lat1: float, lon1: float, lat2: float, lon2: float) -> RhumbLeg | None:
        """The segment between two points, or ``None`` if they coincide or are not valid."""
        if not (
            abs(lat1) <= 90.0 and abs(lat2) <= 90.0 and math.isfinite(lon1) and math.isfinite(lon2)
        ):
            return None
        p1, p2 = point(lat1, small(lon1), SERIES, FLOAT), point(lat2, small(lon2), SERIES, FLOAT)
        if p1.c != 0.0 and p2.c != 0.0:
            if coincident(p1, p2, FLOAT):
                return None
            size = max(abs(lat2 - lat1), abs(_longitude(p1, p2, FLOAT)))
            # The square of a very small number would vanish
            return cls.of(p1, p2, FLOAT, 1.0 if size > _TINY else 2.0**900)
        if lat1 == lat2:
            return None
        # A meridian
        line = _Loxodrome(p1.s, p1.c, 0.0, 0.0, math.copysign(1.0, lat2 - lat1))
        length = line.length_to(abs(math.atan2(p2.s, p2.c) - math.atan2(p1.s, p1.c)))
        return cls(p1, p2, 0.0, line.ca, 0.0, math.inf, length)


# --------------------------------------------------------------------------------------------------
# Right triangles
# --------------------------------------------------------------------------------------------------


class _Shape(NamedTuple):
    """The right triangle for one arc ``chi``, without angles."""

    sine: Real
    cosine: Real
    s: Real
    c: Real
    inv: Real
    """Sine and cosine of the reduced latitude of the foot, and the reciprocal of the cosine."""
    gap: Real
    """``sin(beta_3) - sin(beta)``."""
    x: Real
    y: Real
    """``cos(beta_3)`` times the cosine and the sine of the longitude ``omega`` on the sphere."""


class _Triangle(NamedTuple):
    """The same triangle on the ellipsoid."""

    lam: Real
    psi: Real
    """Differences of the longitude and of the isometric latitude from the foot to the point."""
    gamma: Real
    sin0: Real
    """``Gamma`` and ``cos(beta) sin(azimuth)`` of the perpendicular."""
    g: Real
    g3: Real
    """``cos(beta) cos(azimuth)`` at the foot and at the given point."""


class _Center(NamedTuple):
    """The first geodesic, with its longitude and its isometric latitude on the sphere."""

    shape: _Shape
    omega: Real
    u: Real
    square: Real
    """``cos(beta_3)^(-2)``."""


class _Start(NamedTuple):
    """Start for the first geodesic."""

    chi: Real
    good: Real

    def nearer(self, other: _Start, m: Functions) -> tuple[Real, Real]:
        """Whether this foot is nearer than the other one, and whether the start is not accurate
        enough to decide."""
        one, two = abs(self.chi), abs(other.chi)
        nearer = self.good & (m.logical_not(other.good) | (one < two))
        return nearer, self.good & other.good & (abs(one - two) <= _SAME * two)

    @staticmethod
    def select(mask: Real, a: _Start, b: _Start, m: Functions) -> _Start:
        return _Start(*(m.where(mask, x, y) for x, y in zip(a, b, strict=True)))


class _Distances(NamedTuple):
    """Distances in meters."""

    right: Real
    along: Real
    radius: Real
    """Cosine of the reduced latitude of the foot."""
    root: Real
    """Cosine of the longitude between the foot and the given point, times that of its latitude."""
    good: Real
    """Whether the gap of the second geodesic is small enough."""


class _Place(NamedTuple):
    """A point of the Mercator plane."""

    sinh: Real
    cosh: Real
    """``cos(beta_3) sinh(psi)`` and ``cos(beta_3) cosh(psi)``."""
    sin: Real
    cos: Real
    """Sine and cosine of the longitude, which starts from the given point."""


def _turned(sine: Real, versine: Real, t: Real) -> tuple[Real, Real]:
    """``sin`` and ``1 - cos`` of an angle that is larger by ``t``."""
    cosine, (st, vt) = 1.0 - versine, rotation(t)
    return sine + (cosine * st - sine * vt), versine + (sine * st + cosine * vt)


class _Problem(NamedTuple):
    """The loxodrome and the given point."""

    s3: Real
    c3: Real
    sa: Real
    ca: Real
    s1: Real
    c1: Real
    """The point where the lengths start."""
    across: Real
    along: Real
    """The coordinates of the given point in the Mercator plane."""

    def shape(self, sine: Real, versine: Real, m: Functions) -> _Shape:
        """``sine`` and ``versine`` are ``sin(chi)`` and ``1 - cos(chi)``."""
        s3, c3 = self.s3, self.c3
        cosine, y, z = 1.0 - versine, self.ca * sine, self.sa * sine
        x = m.sqrt((c3 - y) * (c3 + y))
        r = cosine * cosine + z * z
        # r times the cosine of the latitude of the foot, and times sin(beta_3) - sin(beta)
        c, gap = cosine * x - z * s3, (z * z - cosine * versine) * s3 - z * x
        both = 1.0 / (r * c)
        shrink = both * c
        gap = gap * shrink
        return _Shape(sine, cosine, s3 - gap, c * shrink, r * r * both, gap, x, y)

    def beside(self, a: _Shape, o: _Center, near: bool) -> tuple[Real, Real]:
        """Longitude and isometric latitude for the second geodesic."""
        # Sine of the difference of the longitudes, and sinh of that of the isometric latitudes
        b = o.shape
        d = (a.y * b.x - a.x * b.y) * o.square
        inv = a.inv * b.inv
        if near:
            e = (a.gap - b.gap) * inv
        else:
            # Next to a pole the sines are almost equal
            turn = b.s * a.c - b.c * a.s
            e = turn * (a.c + b.c) * (inv * (0.5 + 0.125 * (turn * turn)))
        d2, e2 = d * d, e * e
        return (
            o.omega + (d + d * d2 * (1.0 / 6.0 + d2 * (3.0 / 40.0))),
            o.u + (e + e * e2 * (e2 * (3.0 / 40.0) - 1.0 / 6.0)),
        )

    def triangle(
        self, chi: Real, a: _Shape, omega: Real, u: Real, rough: bool = False
    ) -> _Triangle:
        """The triangle on the ellipsoid, or the same with an error of about ``1e-11``."""
        sin0, g = a.c * self.ca, -(a.c * self.sa)
        g3 = g * a.cosine - a.s * a.sine
        square = 1.0 - sin0 * sin0
        if rough:
            integral = _roughly(SERIES.slope, square, chi, a.s, g, self.s3, g3)
        else:
            table = SERIES.longitude
            along = Along.of(table, mean_value(table, square), square, a.s, g)
            integral = along.to(chi, self.s3, g3)
        gamma = SERIES.e2 * sin0 * integral
        psi = u - SERIES.e2 * (a.gap * _mean_slowness(a.s, self.s3, rough))
        return _Triangle(omega - gamma, psi, gamma, sin0, g, g3)

    def gap(self, x: _Triangle) -> Real:
        """``p - p(chi)``."""
        return self.across - (self.ca * x.lam - self.sa * x.psi)

    def foot(self, start: _Start, near: bool, m: Functions) -> tuple[Real, _Shape, _Triangle, Real]:
        """The arc of the second geodesic, its triangle, and the gap that it leaves in the Mercator
        plane."""
        half = 0.5 * start.chi
        sin, cos = m.sin(half), m.cos(half)
        sine, versine = 2.0 * sin * cos, 2.0 * sin * sin
        a = self.shape(sine, versine, m)
        inv = 1.0 / self.c3
        o = _Center(a, m.atan2(a.y, a.x), m.asinh(a.gap * a.inv * inv), inv * inv)
        x = self.triangle(start.chi, a, o.omega, o.u, rough=True)
        gap = self.gap(x)
        # Here q = d beta / d chi. The slope of p(chi) is 1 / (c (1 + y)) up to terms of order e^4,
        # and its derivative is s q / c^2 up to terms of order e^2
        q = -(x.g3 / a.x)
        bend = a.s * q
        square = self.ca * self.ca
        y = 0.5 * SERIES.e2 * a.c * (self.sa * a.c * q + square * (a.c - start.chi * bend))
        t = gap * a.c * ((1.0 + y) - 0.5 * bend * gap)
        shape = self.shape(*_turned(sine, versine, t), m)
        chi = start.chi + t
        x = self.triangle(chi, shape, *self.beside(shape, o, near))
        return chi, shape, x, self.gap(x)

    def drift(self, chi: Real, foot: _Shape, x: _Triangle, m: Functions) -> tuple[Real, Real]:
        """The rate ``d t / d p`` at which the foot moves along the loxodrome, both measured in the
        Mercator plane, and ``1 / w`` at the foot.

        With the integral ``J = e^2 int sin(beta)^2 / w d chi`` of the perpendicular and with
        ``B = w_3 sin(beta_3) - g_3 J``, it is ``b s (c a B + w s g_3) / (c b^2 s B - a w g_3)``,
        where ``a`` and ``b`` are the sine and the cosine of the azimuth, and ``s`` and ``c`` those
        of the reduced latitude of the foot."""

        def w(y: Real) -> Real:
            return 1.0 - y * (0.5 + y * (0.125 + 0.0625 * y))

        sa, ca, s, c = self.sa, self.ca, foot.s, foot.c
        y = SERIES.e2 * (c * c)
        square = 1.0 - x.sin0 * x.sin0
        j = SERIES.f1 * _roughly(ROUGH_REDUCED, square, chi, s, x.g, self.s3, x.g3)
        b = w(SERIES.e2 * (self.c3 * self.c3)) * self.s3 - x.g3 * j
        wg = w(y) * x.g3
        up, down = c * sa * b + s * wg, c * (ca * ca) * s * b - sa * wg
        inv = 1.0 + y * (0.5 + y * (0.375 + y * (5.0 / 16.0 + 35.0 / 128.0 * y)))
        # Both vanish on the equator
        return ca * s * up / m.where(down == 0.0, 1.0, down), inv

    def distances(self, start: _Start, near: bool, m: Functions) -> _Distances:
        """Distances to the right of the loxodrome, and along it."""
        chi, shape, x, gap = self.foot(start, near, m)
        drift, inv = self.drift(chi, shape, x, m)
        square, table = 1.0 - x.sin0 * x.sin0, SERIES.length
        rest = Along.of(table, excess(table, square), square, shape.s, x.g)
        more = rest.to(chi, self.s3, x.g3) - x.sin0 * x.gamma + shape.c * gap
        # From the first point to the foot in the Mercator plane, and on the ellipsoid
        flat = self.along - (self.sa * x.lam + self.ca * x.psi) - drift * gap
        turn = gap * (self.sa - self.ca * drift) * (shape.c * inv)
        s1, c1 = self.s1, self.c1
        s2, c2 = shape.s + shape.c * turn, shape.c - shape.s * turn
        step = _Step.of(s1, c1, s2, c2, c1 * s2 - s1 * c2, c1 * c2 + s1 * s2, m)
        return _Distances(
            SERIES.a * chi + SERIES.a * more,
            SERIES.a * step.along(s1, c1, s2, c2, self.ca, flat, m),
            shape.c,
            shape.x,
            start.good & (abs(gap) * (1.0 + abs(drift)) <= _GAP),
        )

    # Starts

    def near(self) -> _Start:
        """The start for a point next to the loxodrome."""
        p, s3, c3, sa = self.across, self.s3, self.c3, self.sa
        # p / w, with 1 / w^2 = 1 + y + ...
        y = SERIES.e2 * (c3 * c3)
        q = p + p * (y * (0.5 + 0.375 * y))
        b2, s2, slant = self.ca * self.ca, s3 * s3, sa * s3
        third = (b2 - 1.0 + 2.0 * s2) / 6.0 - 0.5 * (b2 * s2)
        fourth = slant * (0.625 * (b2 * s2) + (5.0 / 24.0 - (5.0 / 12.0 * b2 + 0.25 * s2)))
        series = 1.0 + q * (-0.5 * (slant + y * slant) + q * (third + q * fourth))
        return _Start(c3 * q * series, abs(p) <= _NEAR)

    def at(self, p: Real, t: Real, m: Functions) -> _Place:
        """The point ``t`` of the line in the Mercator plane that has the distance ``p`` from the
        given point."""
        up = m.exp(p * self.sa + t * self.ca)
        sh, ch = 0.5 * (up - 1.0 / up), 0.5 * (up + 1.0 / up)
        lam = t * self.sa - p * self.ca
        return _Place(self.s3 * ch + sh, self.s3 * sh + ch, m.sin(lam), m.cos(lam))

    def values(self, x: _Place) -> Real:
        """``H`` at a point of the line."""
        return self.ca * (x.sinh * x.cos) + self.sa * (x.cosh * x.sin) - self.ca * self.s3

    def far(self, p: Real, m: Functions) -> _Start:
        """The start for other points, from the foot on the sphere."""
        # c3 sinh(zeta) and c3 cosh(zeta) times exp(-i alpha) at the foot in the Mercator plane
        x, back = self.at(p, 0.0, m), self.ca - 1j * self.sa
        a = (x.sinh * x.cos + 1j * (x.cosh * x.sin)) * back
        b = (x.cosh * x.cos + 1j * (x.sinh * x.sin)) * back
        # cosh(tau) and sinh(tau) for tau = PART exp(i alpha), and the same for 3 tau and 5 tau
        tau = _PART * (self.ca + 1j * self.sa)
        z = tau * tau
        cosh = 1.0 + z * (0.5 + z * (1.0 / 24.0 + z / 720.0))
        sinh = tau * (1.0 + z * (1.0 / 6.0 + z * (1.0 / 120.0 + z / 5040.0)))
        two = 4.0 * (cosh * cosh) - 2.0
        cosh3, sinh3 = two * cosh - cosh, two * sinh + sinh
        cosh5, sinh5 = two * cosh3 - cosh, two * sinh3 - sinh
        # Half the sums and half the differences of H(t) and H(-t)
        level = self.ca * self.s3
        e1, o1 = (a * cosh).real - level, (b * sinh).real
        e3, o3 = (a * cosh3).real - level, (b * sinh3).real
        e5, o5 = (a * cosh5).real - level, (b * sinh5).real
        # Products of both values. The weights are 10, -5, 1.
        d1, d3, d5 = (e1 - o1) * (e1 + o1), (e3 - o3) * (e3 + o3), (e5 - o5) * (e5 + o5)
        w1, w3, w5 = 10.0 * d3 * d5, -5.0 * d1 * d5, d1 * d3
        top = w1 * e1 + (3.0 * w3 * e3 + 5.0 * w5 * e5)
        bottom = w1 * o1 + (w3 * o3 + w5 * o5)
        return self.start(p, -_PART * (top / bottom), m)

    def start(self, p: Real, t: Real, m: Functions) -> _Start:
        """The start from the foot on the sphere, which is the point ``t`` of the line."""
        s3, c3, sa, ca = self.s3, self.c3, self.sa, self.ca
        x = self.at(p, t, m)
        inv = 1.0 / x.cosh
        s, c = x.sinh * inv, c3 * inv
        north, east = c * (s3 - x.sinh * x.cos), -(c3 * x.sin)
        up = inv * (x.sinh * s3 + c3 * c3 * x.cos)
        right, ahead = ca * east - sa * north, sa * east + ca * north
        chi = m.atan2(right, up)
        # First term of the difference between ellipsoid and sphere
        shift = 0.5 * SERIES.e2 * c * (ca * ca * c * chi - sa * (s3 - s))
        good = (
            (abs(ahead) <= 0.004 * c)
            & (right * right <= _BEYOND * (c3 * c3))
            & (up > 0.0)
            & (x.cos > 0.0)
        )
        return _Start(chi + shift, good)

    # Passages without a foot

    def beyond(self, p: Real, m: Functions) -> Real:
        """Whether the sphere has no foot next to the line that is nearer than the pole.

        On the side of the pole there is always one. On the other side ``p`` is limited."""
        s3, c3, sa, ca = self.s3, self.c3, self.sa, self.ca
        # A little more than the distance to the pole, but not more than a quarter of a revolution,
        # and not beyond the point where the nearest and the farthest point meet
        size = m.minimum(c3 * m.minimum(1.01, 1.0 / m.maximum(abs(ca), 1e-300)), 1.0)
        sine = m.copysign(size, -(sa * s3))
        y, z = ca * sine, sa * sine
        x = m.sqrt(m.maximum(c3 * c3 - y * y, 0.0))
        square = m.maximum(1.0 - sine * sine, 0.0)
        cosine = m.sqrt(square)
        r = square + z * z
        c, gap = cosine * x - z * s3, s3 * (r - cosine) - z * x
        limit = ca * m.atan2(y, x) - sa * m.asinh(gap / (c3 * c))
        return (p * sine > 0.0) & (abs(p) > abs(limit))

    def without_foot(self, start: Real, end: Real, m: Functions) -> Real:
        """Whether the segment between two arcs of the line in the Mercator plane has certainly no
        foot."""
        p, sa, ca = self.across, self.sa, self.ca
        # Less than a quarter of a revolution from the given point
        inv = 1.0 / sa
        one, two = (p * ca - 0.5 * PI) * inv, (p * ca + 0.5 * PI) * inv
        start = m.maximum(m.minimum(one, two), start)
        end = m.minimum(m.maximum(one, two), end)
        x, y = self.at(p, start, m), self.at(p, end, m)
        falls = (self.values(x) > 0.02 * x.cosh) | (self.values(y) < -0.02 * y.cosh)
        return (start >= end) | falls

    # Single points that the formulas leave over

    def passage(self) -> tuple[_Start, float] | None:
        """The foot on the sphere next to one passage of the loxodrome, as a start for the first
        geodesic and as a point ``t`` of the line in the Mercator plane.

        The function ``H(t)`` increases as long as the longitude differs by less than a quarter of a
        revolution from that of the given point."""
        p, sa, ca = self.across, self.sa, self.ca
        start, end = -float(_TIMES[-1]), float(_TIMES[-1])
        if sa == 0.0:
            if abs(p * ca) >= 0.5 * PI:
                return None
        else:
            one, two = (p * ca - 0.5 * PI) / sa, (p * ca + 0.5 * PI) / sa
            start, end = max(start, min(one, two)), min(end, max(one, two))
        if not start < end:
            return None

        def values(t: FloatArray) -> FloatArray:
            found: FloatArray = self.values(self.at(p, t, ARRAY))
            return found

        below, above = values(np.array([start, end]))
        if not (below < 0.0 and above > 0.0):
            return None

        def bracket(t: FloatArray) -> tuple[float, float]:
            j = max(int(np.argmax(values(t) > 0.0)), 1)
            return float(t[j - 1]), float(t[j])

        wide = np.clip(np.concatenate((-_TIMES[::-1], _TIMES)), start, end)
        wide[0], wide[-1] = start, end
        low, high = bracket(np.linspace(*bracket(wide), 16))
        middle, half = 0.5 * (low + high), 0.5 * (high - low)
        found = half * quotient(values(half * NODES + middle)) + middle
        return self.start(p, found, FLOAT)._replace(good=True), found


_TIMES: FloatArray = 0.8 * (math.sqrt(1.25) * 1.25 ** np.arange(20, dtype=np.float64) - 1.0)
"""Points ``t`` of the line on both sides of the foot in the Mercator plane, with growing distances
up to 61."""


# --------------------------------------------------------------------------------------------------
# All turns of a loxodrome
# --------------------------------------------------------------------------------------------------


class _Loxodrome(NamedTuple):
    """The loxodrome through a point. The arc ``t`` is measured on the auxiliary sphere."""

    s: float
    c: float
    lon: float
    """Longitude in degrees."""
    sa: float
    ca: float

    def at(self, t: FloatArray) -> tuple[Point, float, float]:
        sin, cos = np.sin(self.ca * t), np.cos(self.ca * t)
        s, c = self.s * cos + self.c * sin, np.maximum(self.c * cos - self.s * sin, 0.0)
        lon = np.full(t.shape, self.lon)
        if self.sa != 0.0:
            step = _Step.of(self.s, self.c, s, c, sin, cos, ARRAY)
            lon = lon + RAD2DEG * (self.sa * (step.psi / self.ca))
        return on_sphere(s, c, lon), self.sa, self.ca

    def length_to(self, t: float) -> float:
        sin, cos = math.sin(self.ca * t), math.cos(self.ca * t)
        s, c = self.s * cos + self.c * sin, self.c * cos - self.s * sin
        length: float = _meridian(sin, cos, self.c * c - self.s * s, FLOAT)
        return length * SERIES.a / self.ca

    def arc(self, psi: float, poles: tuple[float, float]) -> float:
        """Arc up to a point with the difference ``psi`` of the isometric latitudes, on the sphere
        and not beyond the poles."""
        if abs(psi) > 60.0:
            return poles[1] if psi * self.ca > 0.0 else poles[0]
        # tan(d beta / 2) = sinh(d psi / 2) / cosh(psi_1 + d psi / 2)
        sinh, cosh = math.sinh(0.5 * psi), math.cosh(0.5 * psi)
        beta = 2.0 * math.atan2(self.c * sinh, cosh + self.s * sinh)
        return min(max(beta / self.ca, poles[0]), poles[1])


def _nearer(one: Foot2 | None, two: Foot2 | None) -> Foot2 | None:
    """The nearer one of two feet."""
    if one is None or two is None:
        return two if one is None else one
    return two if abs(two[0]) < abs(one[0]) else one


class _Turns:
    """The turns of the loxodrome through a segment, for points that the formulas leave over."""

    def __init__(self, leg: RhumbLeg) -> None:
        self.leg = leg
        # The point where the coordinates start, and the length from the first point to there. This
        # is the first point if it is not a pole. A segment that begins at a pole follows the
        # meridian of its second point.
        if leg.p1.c != 0.0:
            base, self.before = leg.p1, 0.0
        elif leg.p2.c != 0.0:
            base, self.before = leg.p2, leg.length
        else:
            base, self.before = point(0.0, leg.p1.lon, SERIES, FLOAT), 0.5 * leg.length
        self.base: Point = base
        self.line = _Loxodrome(base.s, base.c, base.lon, leg.sa, leg.ca)
        # A meridian ends at the poles, all other loxodromes shortly before them
        back = 0.0 if leg.sa == 0.0 else 1e-12
        beta = math.atan2(base.s, base.c)
        ends = [max(0.5 * PI - beta - back, 0.0), -max(0.5 * PI + beta - back, 0.0)]
        ends = sorted(x / leg.ca for x in ends)
        self.poles = ends[0], ends[1]

    def foot(self, p: Point, lams: Sequence[float], rises: float) -> Foot2 | None:
        """The nearest foot for one or two longitudes of the point, in radians from the start of the
        line. Between the longitude of the foot and that of the point is less than a quarter of a
        revolution."""
        line = self.line
        found = []
        for lam in lams:
            across, along = line.ca * lam - line.sa * rises, line.sa * lam + line.ca * rises
            problem = _Problem(p.s, p.c, line.sa, line.ca, line.s, line.c, across, along)
            passage = problem.passage()
            if passage is not None:
                found.append((problem, *passage))
        if len(found) == 2:
            one, two = (abs(start.chi) for _, start, _ in found)
            # Two feet are left if their distances are almost the same
            if abs(one - two) > _SAME * two:
                del found[int(one < two)]
        best = None
        for problem, start, t in found:
            x = _exact(problem, start)
            if x is not None and line.sa != 0.0 and x.radius < 1e-12:
                # Next to a pole the end of the loxodrome takes its place
                continue
            if x is not None and x.good and x.root > 0.1 * p.c:
                best = _nearer(best, (x.right, x.along))
                continue
            # The nearest and the farthest point almost meet
            t += problem.along
            one, two = sorted(line.arc((t + d) * line.ca, self.poles) for d in (-0.5, 0.5))
            best = _nearer(best, nearest_on_curve(line, p, one, two, 0.0))
        return best

    def longitudes(self, p: Point) -> list[float]:
        """Longitudes of the given point, in radians from the point where the line starts, that
        count for this segment."""
        lam = float(_longitude(self.base, p, FLOAT))
        side = math.copysign(1.0, self.leg.lam)
        other = TAU + lam * side - abs(self.leg.lam)
        return [lam, lam + side * TAU] if other <= PI else [lam]

    def rises(self, p: Point) -> float:
        """Difference of the isometric latitudes from the start of the line to the point."""
        s, c = self.line.s, self.line.c
        step = _Step.of(s, c, p.s, p.c, c * p.s - s * p.c, c * p.c + s * p.s, FLOAT)
        return float(step.psi)

    def nearest(self, p: Point) -> Foot2:
        """Distances to the nearest point of the loxodrome."""
        line = self.line
        best = None
        if p.c != 0.0:
            rises = self.rises(p)
            best = self.foot(p, self.longitudes(p), rises)
        to_pole = geodesic_distance_scalar_math(math.copysign(90.0, p.lat), 0.0, p.lat, p.lon)
        if best is None or abs(best[0]) > to_pole:
            best = None
            if line.sa != 0.0 and p.c != 0.0:
                # The passages on both sides of the point
                lam = float(_longitude(self.base, p, FLOAT))
                turns = (lam - rises * line.sa / line.ca) / TAU
                whole = round(turns)
                other = whole + math.copysign(1.0, turns - whole)
                best = self.foot(p, [lam - TAU * whole, lam - TAU * other], rises)
            if best is None or abs(best[0]) > to_pole:
                best = _nearer(best, self.pole(p))
        assert best is not None
        return best[0], self.before + best[1]

    def inside(self, p: Point) -> tuple[Foot2 | None, float]:
        """The foot on the segment, and the side of the loxodrome where the point lies."""
        line, leg = self.line, self.leg
        if p.c == 0.0:
            return None, -line.sa * p.lat
        rises = self.rises(p)
        # Only the point with the smaller difference of the longitudes can have its foot there
        lams = self.longitudes(p)
        if len(lams) == 2 and abs(lams[1]) - abs(leg.lam) < abs(lams[0]):
            lams = lams[1:]
        found = self.foot(p, lams[:1], rises)
        side = line.ca * lams[0] - line.sa * rises
        if found is None or not 0.0 <= self.before + found[1] <= leg.length:
            return None, side
        return (found[0], self.before + found[1]), side

    def pole(self, p: Point) -> Foot2 | None:
        """Distances to the nearer end of the loxodrome at a pole."""
        line, best = self.line, None
        ends, _, _ = line.at(np.array(self.poles))
        for t, lat, lon in zip(self.poles, ends.lat.tolist(), ends.lon.tolist(), strict=True):
            # A line next to a parallel turns about the pole too often for a longitude
            d = direction(lat, lon if math.isfinite(lon) else line.lon, p.lat, p.lon)
            right = 0.0
            if d is not None:
                right = math.copysign(d.length, line.ca * d.sa - line.sa * d.ca)
            best = _nearer(best, (right, line.length_to(t)))
        return best


def _exact(problem: _Problem, start: _Start) -> _Distances | None:
    try:
        return problem.distances(start, False, FLOAT)
    except (ValueError, ZeroDivisionError):
        return None


# --------------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------------


class _Task(NamedTuple):
    """A segment and a given point, or arrays of them."""

    problem: _Problem
    next: Real
    """The distance ``across`` for the same point one revolution farther."""
    both: Real
    """Whether that point is as close to the segment."""
    whole: Real
    """One revolution in the direction of the segment."""
    size: Real
    """Length of the segment in the Mercator plane."""
    step: _Step
    sure: Real
    """Whether the segment lies within a quarter of a revolution from the given point on both
    sides. Then the distance has no maximum on the segment, and a foot is nearer than both ends."""

    @classmethod
    def of(cls, leg: RhumbLeg, p: Point, clamp: bool, m: Functions) -> _Task:
        lam, step = _longitude(leg.p1, p, m), _Step.between(leg.p1, p, m)
        side = m.copysign(1.0, leg.lam)
        whole, gap = side * TAU, -(lam * side)
        other = (TAU - gap) - abs(leg.lam)
        both = other <= PI
        if clamp:
            # Only the point with the smaller difference of the longitudes can have its foot there
            lam = m.where(both & (other < gap), lam + whole, lam)
            both = both & False
        across = leg.ca * lam - leg.sa * step.psi
        along = leg.sa * lam + leg.ca * step.psi
        problem = _Problem(p.s, p.c, leg.sa, leg.ca, leg.p1.s, leg.p1.c, across, along)
        sure = m.maximum(abs(lam), abs(leg.lam - lam)) <= _QUARTER
        return cls(problem, across + whole * leg.ca, both, whole, leg.size, step, sure)

    def taken(self, at: Indices) -> _Task:
        def some(x: Real) -> Real:
            return x[at] if isinstance(x, np.ndarray) else x

        problem, next_, both, whole, size, step, sure = self
        return _Task(
            _Problem(*map(some, problem)),
            some(next_),
            some(both),
            some(whole),
            some(size),
            _Step(*map(some, step)),
            some(sure),
        )

    def near(self, m: Functions) -> Real:
        """Whether the given point is next to the loxodrome."""
        distance = abs(self.problem.across)
        return (distance <= _NEAR) & (m.logical_not(self.both) | (abs(self.next) >= 2.0 * distance))

    def far(self, clamp: bool, m: Functions) -> tuple[_Problem, _Start, Real]:
        """The start for a point that is not next to the loxodrome, and segments that are certainly
        without a foot."""
        x = self.problem
        zonal = x.ca == 0.0
        # The foot on a parallel is known
        chi = m.atan2(-(x.sa * self.step.sin), self.step.cos)
        parallel = _Start(chi, zonal)
        if m.any(zonal) and not m.any(m.logical_not(zonal)):
            return x, parallel, zonal & False
        start, both = x.far(x.across, m), self.both & m.logical_not(zonal)
        # Two feet with almost the same distance
        unclear = both & False
        if m.any(both):
            second = x.far(self.next, m)
            nearer, same = second.nearer(start, m)
            unclear, take = both & same, both & nearer
            x = x._replace(
                across=m.where(take, self.next, x.across),
                along=m.where(take, x.along + self.whole * x.sa, x.along),
            )
            start = _Start.select(take, second, start, m)
        left = m.logical_not(zonal | start.good)
        ends_only = left & False
        if m.any(left) and clamp:
            ends_only = left & x.without_foot(-x.along, self.size - x.along, m)
        elif m.any(left):
            # All other turns if the pole is nearer than the turns next to the segment
            left = left & x.beyond(x.across, m)
            left = left & (m.logical_not(both) | x.beyond(self.next, m))
            period = TAU * m.where(zonal, 1.0, x.ca)
            turns = -m.rint(x.across / period)
            first = x.across + turns * period
            back = -m.copysign(1.0, first * x.ca)
            one, two = x.far(first, m), x.far(first + back * period, m)
            take, same = two.nearer(one, m)
            best = _Start.select(take, two, one, m)
            left = left & best.good
            unclear = unclear | (left & same)
            turns, first = (
                m.where(take, turns + back, turns),
                m.where(take, first + back * period, first),
            )
            x = x._replace(
                across=m.where(left, first, x.across),
                along=m.where(left, x.along + TAU * turns * x.sa, x.along),
            )
            start = _Start.select(left, best, start, m)
        start = _Start.select(zonal, parallel, start, m)
        return x, start._replace(good=start.good & m.logical_not(unclear)), ends_only


def _single_task(leg: RhumbLeg, p: Point, clamp: bool) -> tuple[Foot2 | None, float, bool]:
    """The foot from the formulas, the side of the loxodrome where the point lies, and whether a
    foot on the segment is certainly its nearest point."""
    task = _Task.of(leg, p, clamp, FLOAT)
    x = task.problem
    if task.near(FLOAT):
        found = x.distances(x.near(), True, FLOAT)
    else:
        x, start, ends_only = task.far(clamp, FLOAT)
        if ends_only:
            return (0.0, -math.inf), x.across, True
        if not start.good:
            return None, 0.0, False
        found = x.distances(start, False, FLOAT)
    return ((found.right, found.along) if found.good else None), found.right, task.sure


def distances_from_rhumb_leg(leg: RhumbLeg, lat: float, lon: float, clamp: bool) -> Foot2:
    """Distances to the right of a segment and along it."""
    if not (abs(lat) <= 90.0 and math.isfinite(lon)):
        return math.nan, math.nan
    p = point(lat, small(lon), SERIES, FLOAT)
    if coincident(leg.p1, p, FLOAT):
        return 0.0, 0.0
    if coincident(leg.p2, p, FLOAT):
        return 0.0, leg.length
    found, side, sure = None, 0.0, False
    if leg.p1.c != 0.0 and leg.p2.c != 0.0 and p.c != 0.0:
        try:
            found, side, sure = _single_task(leg, p, clamp)
        except (ArithmeticError, ValueError):
            found = None
    if found is None:
        found, side = _left_over(leg, p, clamp)
        sure = False
    if clamp:
        if found is not None and not 0.0 <= found[1] <= leg.length:
            found = None
        if found is None or not sure:
            # The nearer end, or a foot that is still nearer
            end = clamped(leg.p1, leg.p2, leg.length, p, side)
            if found is None or abs(end[0]) < abs(found[0]):
                return end
    assert found is not None
    return found[0] + 0.0, found[1] + 0.0


def _left_over(leg: RhumbLeg, p: Point, clamp: bool) -> tuple[Foot2 | None, float]:
    """The nearest point for points that the formulas leave over."""
    if leg.ca == 0.0:
        # The foot on a parallel has the longitude of the point
        lat1 = leg.p1.lat
        distance = geodesic_distance_scalar_math(lat1, p.lon, p.lat, p.lon)
        right = math.copysign(distance, -leg.sa * (p.lat - lat1))
        lam = float(_longitude(leg.p1, p, FLOAT))
        return (right, SERIES.a * leg.p1.c * lam * leg.sa), right
    turns = _Turns(leg)
    if clamp:
        found, side = turns.inside(p)
        return found, side if found is None else found[0]
    found = turns.nearest(p)
    return found, found[0]


def _block(leg: RhumbLeg, clamp: bool, p: Point) -> tuple[tuple[FloatArray, ...], BoolArray]:
    task = _Task.of(leg, p, clamp, ARRAY)
    n = task.problem.across.shape[0]
    right, along = np.full(n, np.nan), np.full(n, np.nan)
    good, ends_only = np.zeros(n, dtype=np.bool_), np.zeros(n, dtype=np.bool_)

    def put(at: Indices, found: _Distances) -> None:
        right[at], along[at], good[at] = found.right, found.along, found.good

    near = task.near(ARRAY)
    at = np.flatnonzero(near)
    if at.size:
        x = task.taken(at).problem
        put(at, x.distances(x.near(), True, ARRAY))
    at = np.flatnonzero(~near)
    if at.size:
        x, start, ends = task.taken(at).far(clamp, ARRAY)
        put(at, x.distances(start, False, ARRAY))
        ends_only[at] = ends
        right[at] = np.where(ends, x.across, right[at])
        good |= ends_only
    values = finish(leg.p1, leg.p2, leg.length, p, (right, along), clamp, ends_only, task.sure)
    for q in (leg.p1, leg.p2, p):
        good = good & (abs(q.lat) <= 90.0) & (abs(q.lon) <= MANY_TURNS)
    good = good & (leg.size > _TINY) & ~np.isnan(values[0] + values[1])
    return values, good


def _from_leg(
    leg: RhumbLeg, clamp: bool, lat: FloatArray, lon: FloatArray
) -> tuple[tuple[FloatArray, ...], BoolArray]:
    return _block(leg, clamp, point(lat, lon, SERIES, ARRAY))


def _single_from_leg(leg: RhumbLeg, clamp: bool, lat: float, lon: float) -> Foot2:
    return distances_from_rhumb_leg(leg, lat, lon, clamp)


def distances_from_rhumb_leg_arrays(
    leg: RhumbLeg, lat: FloatArray, lon: FloatArray, clamp: bool, out: Sequence[FloatArray]
) -> None:
    """The same for arrays of points with one dimension."""
    poles = leg.p1.c == 0.0 or leg.p2.c == 0.0
    kernels = [] if poles else [partial(_from_leg, leg, clamp)]
    in_blocks(kernels, partial(_single_from_leg, leg, clamp), (lat, lon), out)


def _between(clamp: bool, *x: FloatArray) -> tuple[tuple[FloatArray, ...], BoolArray]:
    p1, p2, p = (point(x[i], x[i + 1], SERIES, ARRAY) for i in (0, 2, 4))
    return _block(RhumbLeg.of(p1, p2, ARRAY), clamp, p)


def _single(clamp: bool, *x: float) -> Foot2:
    leg = RhumbLeg.between(*x[:4])
    if leg is None:
        return math.nan, math.nan
    return distances_from_rhumb_leg(leg, x[4], x[5], clamp)


def distances_from_rhumb_segments(
    columns: Sequence[FloatArray], clamp: bool, out: Sequence[FloatArray]
) -> None:
    """The same for arrays with the coordinates of the ends of the segments, and of the points."""
    in_blocks([partial(_between, clamp)], partial(_single, clamp), columns, out)
