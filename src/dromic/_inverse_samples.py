"""Geodesic between two points of an Earth-like ellipsoid without iteration.

Python mirror of ``dromic-core/src/geodesic/inverse_samples.rs``. All formulas are written once and
serve both single floats (with :mod:`math`) and arrays (with NumPy).

On the auxiliary sphere the shortest geodesic is the great circle with the same azimuths. If
``omega`` is the difference of the longitudes there, all other quantities have closed forms, in
particular the difference of the longitudes on the ellipsoid and the length::

    lambda(omega) = omega - Gamma(omega),   Gamma = e^2 S int d sigma / (1 + w),   S = sin(alpha_0)
    s(omega) = a int w d sigma,             w^2 = 1 - e^2 cos(beta)^2

with the integrals along the arc between the points. Karney (2013) solves the equation
``lambda(omega) = lambda_12`` by Newton's method until the steps are small. Here an explicit start
is so close to the solution that one geodesic is enough, or two next to the antipode:

- **Start.** ``omega_0 = lambda_12 + v_0``, where ``v_0`` contains the first terms of the expansion
  of ``omega - lambda`` in powers of ``e^2``. They have a closed form on the sphere.
- **Length.** For fixed latitudes ``ds = a S d lambda``. With ``delta = Gamma(omega_0) - v_0`` the
  length is ``a (int (w + e^2 S^2 / (1 + w)) d sigma - S v_0 + S' delta^2 / 2)``, evaluated at
  ``omega_0``.
- **Azimuths.** The slope of ``Gamma`` at ``omega_0`` has a closed form as well, and so has the
  first term ``2 kappa`` of its curvature. The solution is ``omega_0 + tau`` with
  ``tau = u delta + kappa u (u delta)^2`` and ``u = 1 / (1 - Gamma'(omega_0))``.
- **Pairs next to the antipode.** The start is the solution of the astroid's quartic equation for a
  slightly shorter scale. The geodesic there and the same step lead to ``omega_0``.

In exact arithmetic the geodesic meets the latitude of the second point at the given longitude to
within ``1e-17`` rad, and the relative error of the length is below ``1e-17``, for all pairs of
points and ``0 < f <= 1/290`` (``paper/inverse_bound.py``).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np

from dromic._types import FloatArray

MAX_FLATTENING: float = 1.0 / 290.0
"""Largest flattening for which the numbers of samples and terms are sufficient."""

_DEGREE: int = 5
_NEAR: float = 16.0
_SMALL: float = 1e-42
"""Shorter arcs have no result here."""
_TINY: float = 1e-70
"""Takes the place of the latitude difference to the antipode if it is zero."""
_PI: float = math.pi
_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_BLOCK: int = 8192

_REACH: float = 2.0**-9
"""Next to the antipode the start is closer to the solution than this, in units of the distance from
the antipode on the auxiliary sphere. Rounding errors can lead further away."""

Real = Any
"""A float or an array."""


class Functions(NamedTuple):
    """The functions of :mod:`math` or of NumPy."""

    sqrt: Callable[..., Real]
    sin: Callable[..., Real]
    cos: Callable[..., Real]
    atan2: Callable[..., Real]
    cbrt: Callable[..., Real]
    copysign: Callable[..., Real]
    maximum: Callable[..., Real]
    minimum: Callable[..., Real]
    rint: Callable[..., Real]
    where: Callable[..., Real]
    asinh: Callable[..., Real]
    exp: Callable[..., Real]
    expm1: Callable[..., Real]
    logical_not: Callable[..., Real]
    any: Callable[..., bool]


def _where(condition: bool, yes: float, no: float) -> float:
    return yes if condition else no


def _any(condition: Real) -> bool:
    return bool(np.any(condition))


FLOAT = Functions(
    math.sqrt,
    math.sin,
    math.cos,
    math.atan2,
    math.cbrt,
    math.copysign,
    max,
    min,
    round,
    _where,
    math.asinh,
    math.exp,
    math.expm1,
    operator.not_,
    bool,
)
ARRAY = Functions(
    np.sqrt,
    np.sin,
    np.cos,
    np.arctan2,
    np.cbrt,
    np.copysign,
    np.maximum,
    np.minimum,
    np.rint,
    np.where,
    np.arcsinh,
    np.exp,
    np.expm1,
    np.logical_not,
    _any,
)


# --------------------------------------------------------------------------------------------------
# Constants of an ellipsoid
# --------------------------------------------------------------------------------------------------


class ArcIntegral(NamedTuple):
    """Integral of a polynomial ``sum_m t_m z^m``, ``z = sin(beta)^2``, over the arc of a geodesic.

    It is ``a(chi) sigma - 2 [sin(beta) cos(beta) cos(alpha) h(z, chi)]`` with
    ``chi = cos(alpha_0)^2``.
    """

    a: tuple[float, ...]
    h: tuple[tuple[float, ...], ...]
    """Coefficient of ``chi^k z^i`` in the column ``i`` and the row ``k``."""


class InverseSeries(NamedTuple):
    """Constants of the inverse problem on one ellipsoid."""

    a: float
    f: float
    f1: float
    """``1 - f``."""
    e2: float
    ep2: float
    excess: tuple[float, ...]
    """``((1 - e^2 z)^(-1/2) - 1) / z`` for ``z = sin(phi)^2``."""
    half_turn: tuple[float, float]
    """``a pi`` as the sum of two numbers."""
    longitude: ArcIntegral
    """Integral of ``1 / (1 + w)``."""
    slope: ArcIntegral
    """The same with an error of about ``1e-9``, for the slope."""
    length: ArcIntegral
    """Integral of ``w + e^2 S^2 / (1 + w)``. The constant term of ``a`` is 1."""
    reduced: ArcIntegral
    """Integral of ``e'^2 z / (1 + e'^2 z)^(1/2)`` for the reduced length."""


def _chebyshev(n: int) -> list[float]:
    """Shifted Chebyshev polynomial ``T_n(2 z - 1)``, by powers of ``z``."""
    before, now = [1.0], [-1.0, 2.0]
    if n == 0:
        return before
    for _ in range(n - 1):
        after = [0.0] + [4.0 * c for c in now]
        for i, c in enumerate(now):
            after[i] -= 2.0 * c
        for i, c in enumerate(before):
            after[i] -= c
        before, now = now, after
    return now


def _shortened(powers: list[float], degree: int) -> list[float]:
    """A polynomial of a lower degree. The best approximations take the place of the highest
    powers."""
    t = list(powers)
    while len(t) > degree + 1:
        chebyshev = _chebyshev(len(t) - 1)
        c = t.pop() / chebyshev.pop()
        for i, value in enumerate(chebyshev):
            t[i] -= c * value
    return t


def _arc_integral(powers: list[float], degree: int) -> tuple[list[float], list[list[float]]]:
    """From the coefficients of the powers of ``z``, with a polynomial of the given degree."""
    t = _shortened(powers, degree)
    # J_m = int z^m = (2m - 1) / (2m) chi J_(m-1) - sin(beta)^(2m - 1) g / (2m)
    a, mean = [t[0]] + [0.0] * _DEGREE, 1.0
    h = [[0.0] * (_DEGREE - i) for i in range(_DEGREE)]
    ends: list[float] = []
    for m in range(1, degree + 1):
        ratio = (2 * m - 1) / (2 * m)
        mean *= ratio
        a[m] = t[m] * mean
        ends = [ratio * end for end in ends] + [1.0 / (2 * m)]
        for i, end in enumerate(ends):
            h[i][m - 1 - i] = 0.5 * t[m] * end
    return a, h


def _in_powers_of_z(powers: list[float]) -> list[float]:
    """The same polynomial, given by the coefficients of the powers of ``1 - z``."""
    return [
        sum((-1) ** m * math.comb(j, m) * power for j, power in enumerate(powers)) for m in range(9)
    ]


def _frozen(a: list[float], h: list[list[float]]) -> ArcIntegral:
    return ArcIntegral(tuple(a), tuple(tuple(column) for column in h))


def arc_integral(powers: list[float], degree: int) -> ArcIntegral:
    """Integral of the polynomial with these coefficients of the powers of ``z``."""
    return _frozen(*_arc_integral(powers, degree))


def _powers_of_w(e2: float) -> list[float]:
    """The powers of ``1 - z`` in ``1 / (1 + w)``."""
    # 1 - w = 2 sum_j C_(j-1) (y / 4)^j, 1 / (1 + w) = sum_j C_j (y / 4)^j / 2, with the Catalan
    # numbers C_j and y = e^2 (1 - z)
    terms = [0.5]
    for j in range(8):
        terms.append(terms[-1] * (e2 / 4.0) * (4 * j + 2) / (j + 2))
    return terms


def slowness(e2: float, degree: int = _DEGREE) -> list[float]:
    """The coefficients of the powers of ``z`` in a polynomial for ``1 / (1 + w)``."""
    return _shortened(_in_powers_of_z(_powers_of_w(e2)), degree)


@lru_cache(maxsize=64)
def inverse_series(a: float, f: float) -> InverseSeries | None:
    """Constants for ``0 <= f <= 1/290`` (the Earth's ellipsoids and the sphere), or ``None``."""
    if not 0.0 <= f <= MAX_FLATTENING:
        return None
    e2 = f * (2.0 - f)
    terms = _powers_of_w(e2)
    longitude = _in_powers_of_z(terms)
    a_length, h_length = _arc_integral(
        _in_powers_of_z([1.0] + [-e2 * term for term in terms[:8]]), _DEGREE
    )
    # Plus e^2 (1 - chi) times the integral of 1 / (1 + w)
    a_other, h_other = _arc_integral(longitude, _DEGREE - 1)
    for column, other in zip([a_length, *h_length], [a_other, *h_other], strict=True):
        for k in range(len(column)):
            column[k] += e2 * (other[k] - (other[k - 1] if k > 0 else 0.0))
    # (1 + y)^(-1/2) = sum_j binomial(-1/2, j) y^j
    ep2 = e2 / (1.0 - f) ** 2
    reduced = [0.0, ep2]
    for j in range(1, 8):
        reduced.append(-reduced[-1] * ep2 * (2 * j - 1) / (2 * j))
    # (1 - x)^(-1/2) - 1 = sum_j binomial(2 j, j) (x / 4)^j, j > 0
    more = [0.5 * e2]
    for j in range(1, 9):
        more.append(more[-1] * (e2 * (2 * j + 1) / (2 * j + 2)))
    # Error of the rounded product of a and pi, and the digits of pi beyond the first 53 bits
    half_turn = a * _PI
    split = 134_217_729.0
    a1, p1 = split * a - (split * a - a), split * _PI - (split * _PI - _PI)
    a2, p2 = a - a1, _PI - p1
    error = ((a1 * p1 - half_turn) + a1 * p2 + a2 * p1) + a2 * p2
    return InverseSeries(
        a=a,
        f=f,
        f1=1.0 - f,
        e2=e2,
        ep2=ep2,
        excess=tuple(_shortened(more, _DEGREE)),
        half_turn=(half_turn, error + a * 1.2246467991473532e-16),
        longitude=_frozen(*_arc_integral(longitude, _DEGREE)),
        slope=_frozen(*_arc_integral(longitude, 2)),
        length=_frozen(a_length, h_length),
        reduced=_frozen(*_arc_integral(reduced, _DEGREE)),
    )


# --------------------------------------------------------------------------------------------------
# Great circles through the latitudes of two points
# --------------------------------------------------------------------------------------------------


class Point(NamedTuple):
    """One point, or an array of points, with everything that depends on the point alone."""

    lat: Real
    lon: Real
    s: Real
    """Sine of the reduced latitude."""
    c: Real
    """Cosine of the reduced latitude."""
    excess: Real
    """``(1 - e^2 sin(phi)^2)^(-1/2) - 1``."""

    @property
    def r(self) -> Real:
        """``(1 - e^2 sin(phi)^2)^(-1/2)``."""
        return 1.0 + self.excess


class _Pair(NamedTuple):
    """What all great circles through the latitudes of two points share.

    The quantities belong to the first point and to the second one (``t = 1``) or, if that is more
    than 90 degrees of longitude away, to its antipode (``t = -1``).
    """

    degrees: Real
    """Difference of the longitudes, whose sign is that of the azimuths."""
    t: Real
    b: Real
    """``c1 c2``."""
    ss: Real
    """``t s1 s2``."""
    sc: Real
    """``t s1 c2``."""
    cs: Real
    """``c1 s2``."""
    near: Real
    """``sin(beta_2 - t beta_1)``."""
    c1: Real
    c2: Real
    z1: Real
    z2: Real
    """``s1^2`` and ``s2^2``."""
    sin: Real
    """``sin(lambda)``."""
    versine: Real
    """``1 - t cos(lambda)``."""


class _Start(NamedTuple):
    """The start ``omega_0 = lambda + v0``, and the arc for ``omega = lambda``."""

    sin: Real
    cos: Real
    """``sin(sigma)`` and ``t cos(sigma)``."""
    rest: Real
    """Length of the arc, or what is missing to half a turn (``t = -1``)."""
    sigma: Real
    v0: Real
    stretch: Real
    """Derivative of ``omega`` with respect to ``lambda``."""


class _Circle(NamedTuple):
    """Great circle for one value of ``omega``."""

    sin: Real
    inv: Real
    cos: Real
    """``sin(sigma)``, its reciprocal, and ``t cos(sigma)``."""
    sin0: Real
    chi: Real
    """``sin(alpha_0)`` and ``cos(alpha_0)^2``."""
    rate: Real
    """Derivative of ``sin(alpha_0)`` with respect to ``omega``."""
    step: Real
    twist: Real
    """``t (s2 g2 - s1 g1)``, and ``t (s1 g1 + s2 g2) (s2^2 - s1^2)``, with
    ``g = cos(beta) cos(alpha)``."""
    more: Real
    """Length of the arc beyond that of the neighboring circle."""


class _Sample(NamedTuple):
    """The geodesic at ``omega_0``."""

    sin: Real
    cos: Real
    versine: Real
    """``sin(omega)``, ``cos(omega)``, and ``1 - t cos(omega)``."""
    circle: _Circle
    sigma: Real
    rough: Real
    """The integral in ``Gamma`` with a smaller number of digits."""


class _Parts(NamedTuple):
    """What the results of one kind of pairs follow from."""

    pair: _Pair
    start: _Start
    sample: _Sample
    reach: Real = None
    """Largest distance of the solution from ``omega_0``, next to the antipode."""


class _Ends(NamedTuple):
    """``sin(sigma)`` times sine and cosine of the azimuths, and ``1 - t cos(omega)``."""

    y1: Real
    x1: Real
    y2: Real
    x2: Real
    versine: Real


def _polynomial(c: tuple[float, ...], x: Real) -> Real:
    r = c[-1]
    for k in reversed(c[:-1]):
        r = r * x + k
    return r


def mean_value(table: ArcIntegral, chi: Real) -> Real:
    """``a(chi)``."""
    a0, a1, a2, a3, a4, a5 = table.a
    return ((((a5 * chi + a4) * chi + a3) * chi + a2) * chi + a1) * chi + a0


def excess(table: ArcIntegral, chi: Real) -> Real:
    """``a(chi) - a(0)``."""
    _, a1, a2, a3, a4, a5 = table.a
    return ((((a5 * chi + a4) * chi + a3) * chi + a2) * chi + a1) * chi


def coefficients(table: ArcIntegral, chi: Real) -> tuple[Real, Real, Real, Real, float]:
    """The coefficients of the powers of ``z`` in ``h(z, chi)``."""
    h0, h1, h2, h3, (c4,) = table.h
    c0 = (((h0[4] * chi + h0[3]) * chi + h0[2]) * chi + h0[1]) * chi + h0[0]
    c1 = ((h1[3] * chi + h1[2]) * chi + h1[1]) * chi + h1[0]
    c2 = (h2[2] * chi + h2[1]) * chi + h2[0]
    return c0, c1, c2, h3[1] * chi + h3[0], c4


def _ends_of(table: ArcIntegral, chi: Real, pair: _Pair, circle: _Circle) -> Real:
    """The boundary terms of an integral, times ``t``."""
    c0, c1, c2, c3, c4 = coefficients(table, chi)
    # z1 + z2, z1 z2, and z1^2 + z2^2
    both, product = pair.z1 + pair.z2, pair.z1 * pair.z2
    squares = both * both - 2.0 * product
    # The sum of h at both ends, and the quotient of its difference and z2 - z1. Neither is a small
    # difference of large terms.
    total = (
        2.0 * c0
        + squares * (c2 - c4 * product)
        + both * (c1 + (squares - product) * (c3 + c4 * both))
    )
    slope = c1 + c3 * (squares + product) + both * (c2 + c4 * squares)
    return circle.step * total + circle.twist * slope


def _rise(pair: _Pair) -> Real:
    """``sin(beta_2)^2 - sin(beta_1)^2 = sin(beta_2 - beta_1) sin(beta_2 + beta_1)``."""
    return pair.near * (pair.cs + pair.sc)


def rotation(v: Real) -> tuple[Real, Real]:
    """``(sin(v), 1 - cos(v))`` for ``|v| <= 0.012``."""
    w = v * v
    s = -1.0 / 6.0 + w * (1.0 / 120.0 - w / 5040.0)
    c = 0.5 - w * (1.0 / 24.0 - w / 720.0)
    return v + v * w * s, w * c


def _arcsin_small(d: Real) -> Real:
    """``arcsin(d)`` for ``|d| <= 0.012``."""
    w = d * d
    return d + d * w * (1.0 / 6.0 + w * (3.0 / 40.0 + w * (15.0 / 336.0)))


def difference(a: Real, b: Real) -> tuple[Real, Real]:
    """``b - a`` as the exact sum of two numbers."""
    d = b - a
    v = d - b
    return d, (b - (d - v)) - (a + v)


def point(lat: Real, lon: Real, series: InverseSeries, m: Functions) -> Point:
    size = abs(lat)
    high = size > 45.0
    x = m.where(high, 90.0 - size, size) * _DEG2RAD
    s, c = m.sin(x), m.cos(x)
    y = m.copysign(m.where(high, c, s), lat)
    z = y * y
    more = z * _polynomial(series.excess, z)
    # (1 - f) r y and r x with r = 1 + more, with little more than one rounding error each
    x = m.where(high, s, c)
    return Point(lat, lon, _reduced(y, more, series), x + x * more, more)


def _reduced(x: Real, more: Real, series: InverseSeries) -> Real:
    """``(1 - f) (1 + more) x``."""
    return x + x * (series.f1 * more - series.f)


def sine_of_reduced(p: Point, q: Point, sine: Real, series: InverseSeries) -> Real:
    """``sin(beta_2 -+ beta_1) = (1 - f) r1 r2 sin(phi_2 -+ phi_1)`` from the last sine."""
    return _reduced(sine, (p.excess + q.excess) + p.excess * q.excess, series)


def _pair(p: Point, q: Point, series: InverseSeries, m: Functions) -> _Pair:
    d, rest = difference(p.lon, q.lon)
    degrees = d - 360.0 * m.rint(d / 360.0)
    # Half of the difference, or the rest to 90 degrees
    half = 0.5 * abs(degrees)
    back = half > 45.0
    t = m.where(back, -1.0, 1.0)
    x = m.where(back, 90.0 - half, half) * _DEG2RAD
    tiny = rest * m.copysign(0.5 * _DEG2RAD, degrees) * t
    s, c = m.sin(x), m.cos(x)
    small, other = s + c * tiny, c - s * tiny

    # Small differences of the latitudes enter without cancellation
    sc, cs = t * (p.s * q.c), p.c * q.s
    angle = q.lat - t * p.lat
    sine = sine_of_reduced(p, q, m.sin(angle * _DEG2RAD), series)
    near = m.where(abs(angle) <= 45.0, sine, cs - sc)
    return _Pair(
        degrees,
        t,
        p.c * q.c,
        t * (p.s * q.s),
        sc,
        cs,
        near,
        p.c,
        q.c,
        p.s * p.s,
        q.s * q.s,
        2.0 * small * other,
        2.0 * small * small,
    )


def _arc(pair: _Pair, versine: Real) -> tuple[Real, Real]:
    """``sin(sigma)^2`` and ``t cos(sigma)``."""
    w, total = pair.b * versine, pair.b + pair.ss
    cos = total - w
    return w * (total + cos) + pair.near * pair.near, cos


def _step(pair: _Pair, versine: Real, inv: Real, sin: Real) -> tuple[Real, Real]:
    """``t (s2 g2 - s1 g1)``, and the derivative ``g1 g2 / sin(sigma)`` of ``S``.

    Next to the antipode the derivative has a small relative error, too.
    """
    x1, x2 = pair.near + pair.sc * versine, pair.near - pair.cs * versine
    product = pair.b * inv * (x1 * x2)
    return product - sin * pair.ss, pair.t * product * (inv * inv)


def _circle(
    pair: _Pair,
    versine: Real,
    sine: Real,
    arc: tuple[Real, Real, Real],
    start: tuple[Real, Real],
) -> _Circle:
    """The great circle for ``1 - t cos(omega) = versine``, next to an arc with the sine and the
    cosine ``start``."""
    sin, inv, cos = arc
    sin0 = pair.b * inv * sine
    step, rate = _step(pair, versine, inv, sin)
    rise = _rise(pair)
    return _Circle(
        sin,
        inv,
        cos,
        sin0,
        1.0 - sin0 * sin0,
        rate,
        step,
        rise * (rise * (cos * inv)),
        pair.t * _arcsin_small(sin * start[1] - cos * start[0]),
    )


def _rough(pair: _Pair, circle: _Circle, sigma: Real, series: InverseSeries) -> Real:
    """The integral in ``Gamma`` with a smaller number of digits."""
    (a0, a1, a2, *_), h, chi = series.slope.a, series.slope.h, circle.chi
    high = h[1][0]
    both = high * (pair.z1 + pair.z2) + 2.0 * (h[0][1] * chi + h[0][0])
    ends = circle.step * both + circle.twist * high
    mean = (a2 * chi + a1) * chi + a0
    return mean * sigma - pair.t * ends


def _exact(pair: _Pair, circle: _Circle, sigma: Real, series: InverseSeries) -> Real:
    """The integral in ``Gamma``."""
    table, chi = series.longitude, circle.chi
    return mean_value(table, chi) * sigma - pair.t * _ends_of(table, chi, pair, circle)


def _gamma(circle: _Circle, integral: Real, series: InverseSeries) -> Real:
    """``Gamma`` from its integral."""
    return series.e2 * circle.sin0 * integral


def _slope(
    pair: _Pair, circle: _Circle, sigma: Real, whole: Real, series: InverseSeries
) -> tuple[Real, Real]:
    """``1 / (1 - d Gamma / d omega)``, and half of the first term of ``d^2 Gamma / d omega^2``
    times it, for the integral ``whole`` in ``Gamma``."""
    t, s, chi, s1 = pair.t, circle.sin0, circle.chi, circle.rate
    cot = t * circle.cos * circle.inv
    # Derivative of chi = 1 - S^2
    chi1 = -2.0 * (s * s1)
    # Differences of sin(beta) g and sin(beta)^3 g between the ends, g = cos(beta) cos(alpha)
    z1, z2 = pair.z1, pair.z2
    z = z1 + z2
    first = t * circle.step
    third = 0.5 * (z * first + t * circle.twist)
    # 2 int sin(beta)^2 and its derivative, and the derivative of 8/3 int sin(beta)^4
    two = chi * sigma - first
    two1 = chi1 * sigma + s * (first * cot + (chi + z))
    four1 = chi1 * two + chi * two1 + (2.0 / 3.0) * s * (third * cot + (z1 * z1 + z2 * z2))
    a0, a1, a2, *_ = series.slope.a
    rise = a0 * s + a1 * two1 + a2 * four1
    u = 1.0 / (1.0 - series.e2 * (s1 * whole + s * rise))
    # Second derivative of S sigma
    s2 = -s * (chi + 3.0 * s1 * cot)
    return u, 0.25 * series.e2 * (s2 * sigma + 3.0 * (s * s1)) * u


def _start(pair: _Pair, series: InverseSeries, m: Functions) -> tuple[_Start, Real]:
    """The start, and the pairs next to the antipode."""
    e, t = 0.5 * series.e2, pair.t
    square, cos_t = _arc(pair, pair.versine)
    sin = m.sqrt(square)
    inv = 1.0 / sin
    rest = m.atan2(sin, cos_t)
    back = t < 0.0
    sigma = m.where(back, _PI - rest, rest)
    cos = t * cos_t

    # S and its derivatives with respect to omega
    step, s1 = _step(pair, pair.versine, inv, sin)
    s = pair.b * inv * pair.sin
    ss = s * s
    s2 = -s * ((1.0 - ss) + 3.0 * s1 * (cos * inv))
    # S sigma and its derivatives
    q, q1, q2 = s * sigma, s1 * sigma + ss, s2 * sigma + 3.0 * (s * s1)
    # int sin(beta)^2 d sigma
    sines = 0.5 * ((1.0 - ss) * sigma - t * step)

    first = e * (q + 0.5 * e * (s * (sigma - sines)))
    slope = e * q1
    v0 = first * ((1.0 + slope) + (slope * slope + 0.5 * (e * q) * (e * q2)))
    # 16 (1 + cos(sigma)) < b, with 1 + cos(sigma) = sin(sigma)^2 / (1 - cos(sigma)), which keeps
    # its digits near the poles
    near = back & (_NEAR * square < pair.b * (1.0 + cos_t)) & (series.e2 > 0.0)
    return _Start(sin, cos_t, rest, sigma, v0, 1.0 + slope), near


def _sample(pair: _Pair, start: _Start, series: InverseSeries, m: Functions) -> _Sample:
    """The geodesic at ``omega_0``."""
    cl = pair.t - pair.t * pair.versine
    sv, vv = rotation(start.v0)
    sin = pair.sin + (cl * sv - pair.sin * vv)
    turn = pair.sin * sv + cl * vv
    versine = pair.versine + pair.t * turn
    square, cos = _arc(pair, versine)
    root = m.sqrt(square)
    circle = _circle(pair, versine, sin, (root, 1.0 / root, cos), (start.sin, start.cos))
    sigma = start.sigma + circle.more
    return _Sample(sin, cl - turn, versine, circle, sigma, _rough(pair, circle, sigma, series))


def _length(
    pair: _Pair, start: _Start, sample: _Sample, series: InverseSeries, m: Functions
) -> Real:
    """Length of the geodesic between the points from the one at ``omega_0``."""
    t, circle, chi = pair.t, sample.circle, sample.circle.chi
    ends = _ends_of(series.length, chi, pair, circle)
    # The constant term of the mean, 1, is left out here
    mean = excess(series.length, chi)
    # Second variation, with the derivative of sin(alpha_0)
    delta = _gamma(circle, sample.rough, series) - start.v0
    second = 0.5 * (circle.rate * start.stretch) * (delta * delta)
    more = circle.more + ((mean * sample.sigma - t * ends) + (second - circle.sin0 * start.v0))
    # Everything beyond the arc, in units of a
    high, low = series.half_turn
    back = t < 0.0
    part = series.a * (t * start.rest) + (m.where(back, low, 0.0) + series.a * more)
    return m.where(back, high, 0.0) + part


def _shift(parts: _Parts, series: InverseSeries, m: Functions) -> Real:
    """``omega - omega_0`` of the solution."""
    pair, start, sample, reach = parts
    circle, sigma = sample.circle, sample.sigma
    whole = _exact(pair, circle, sigma, series)
    u, curve = _slope(pair, circle, sigma, whole, series)
    tau = (_gamma(circle, whole, series) - start.v0) * u
    tau = tau + curve * (tau * tau)
    return tau if reach is None else m.maximum(m.minimum(tau, reach), -reach)


def _ends(pair: _Pair, sample: _Sample, tau: Real) -> _Ends:
    """Both ends of the geodesic for ``omega = omega_0 + tau``."""
    t2 = 0.5 * (tau * tau)
    # It is not negative, except for rounding errors
    sin = abs(sample.sin + (sample.cos * tau - sample.sin * t2))
    versine = sample.versine + pair.t * (sample.sin * tau + sample.cos * t2)
    return _Ends(
        pair.c2 * sin,
        pair.near + pair.sc * versine,
        pair.c1 * sin,
        pair.t * (pair.near - pair.cs * versine),
        versine,
    )


# --------------------------------------------------------------------------------------------------
# Pairs next to the antipode
# --------------------------------------------------------------------------------------------------


def _astroid(x: Real, y: Real, m: Functions) -> Real:
    """Largest root of ``mu^4 + 2 mu^3 + (1 - x^2 - y^2) mu^2 - 2 y^2 mu - y^2 = 0`` for ``y > 0``.

    It is the distance from the antipode that belongs to the point ``(x, y)`` in units of the
    astroid (Karney 2013, Eq. (55)). Only a few correct digits are needed.
    """
    p, q = x * x, y * y
    r = (p + q - 1.0) / 6.0
    r2 = r * r
    r3 = r2 * r
    s = 0.25 * p * q
    discriminant = s * (s + 2.0 * r3)
    root = m.sqrt(abs(discriminant))
    # Outside of the astroid: Cardano's formula, with the sign that avoids cancellation
    total = s + r3
    cube = total + m.copysign(root, total)
    c = m.cbrt(m.maximum(abs(cube), 1e-300))
    outside = m.copysign(c + r2 / c, cube)
    # Inside: the largest of three real roots
    inside = 2.0 * r * m.cos(m.atan2(root, -total) / 3.0)
    u = r + m.where(discriminant < 0.0, inside, outside)
    v = m.sqrt(u * u + q)
    low = u < 0.0
    uv = m.where(low, q, u + v) / m.where(low, v - u, 1.0)
    w = (uv - q) / (2.0 * v)
    return uv / (m.sqrt(w * w + uv) + w)


def _opposite(p: Point, q: Point, series: InverseSeries, m: Functions) -> _Parts:
    """The geodesic at ``omega_0`` next to the antipode."""
    pair = _pair(p, q, series, m)
    # x = pi - lambda. The other way round is shorter if it is negative.
    _, rest = difference(p.lon, q.lon)
    x = (180.0 - abs(pair.degrees)) - rest * m.copysign(1.0, pair.degrees)
    degrees = m.where(x < 0.0, -pair.degrees, pair.degrees)
    x = abs(x) * _DEG2RAD
    # sin(beta_1 + beta_2). If it is zero, the geodesic takes the side of the first point.
    side = m.where(pair.near == 0.0, p.lat, pair.near)
    size = m.maximum(abs(pair.near), _TINY)
    pair = pair._replace(degrees=degrees, near=m.copysign(size, side))

    # Longitude that is missing after half a revolution, and the start xi = pi - omega
    b = pair.b
    missing = series.e2 * _PI * m.sqrt(b) * mean_value(series.longitude, 1.0 - b)
    # |s1 + s2| / b, with |s1 + s2| / |sin(beta_1 + beta_2)| = cos((beta_1 - beta_2) / 2)
    # / cos((beta_1 + beta_2) / 2). Next to the poles the first cosine is small.
    plus = 1.0 + pair.ss
    ratio = (pair.c1 * pair.c1 + pair.c2 * pair.c2 + b * (plus - b)) / (plus * (plus + b))
    eta = size * m.sqrt(ratio) / b
    short = 1.0 - 0.5 * series.e2 * b
    mu = _astroid(x / missing, short * eta / missing, m)
    xi = x * (mu / (short * (1.0 + mu)))
    reach = _REACH * m.sqrt(xi * xi + eta * eta)

    # The geodesic there. The solution is at xi - tau.
    sh, ch = m.sin(0.5 * xi), m.cos(0.5 * xi)
    sine, versine = 2.0 * sh * ch, 2.0 * sh * sh
    square, kappa = _arc(pair, versine)
    root = m.sqrt(square)
    rest = m.atan2(root, kappa)
    sigma = _PI - rest
    circle = _circle(pair, versine, sine, (root, 1.0 / root, kappa), (root, kappa))
    whole = _exact(pair, circle, sigma, series)
    u, curve = _slope(pair, circle, sigma, whole, series)
    v0 = x - xi
    tau = (_gamma(circle, whole, series) - v0) * u
    tau = m.maximum(m.minimum(tau + curve * (tau * tau), reach), -reach)

    # The geodesic at xi - tau
    start = _Start(root, kappa, rest, sigma, v0 + tau, u)
    sv, vv = rotation(tau)
    cosine = 1.0 - versine
    sine, versine = (
        sine - (cosine * sv + sine * vv),
        versine - (sine * sv - cosine * vv),
    )
    square, cos = _arc(pair, versine)
    sin = m.sqrt(square)
    circle = _circle(pair, versine, sine, (sin, 1.0 / sin, cos), (root, kappa))
    sigma = sigma + circle.more
    rough = _rough(pair, circle, sigma, series)
    return _Parts(pair, start, _Sample(sine, versine - 1.0, versine, circle, sigma, rough), reach)


# --------------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------------


class Wanted(NamedTuple):
    """The results that are asked for."""

    azimuths: bool = False
    scales: bool = False
    """Arc length, reduced length, and both geodesic scales."""
    area: bool = False
    slopes: bool = False
    """The slopes of the length and, together with the azimuths, those of the azimuths."""


class Results(NamedTuple):
    """The geodesics between pairs of points."""

    s12: Real
    azi1: Real = None
    azi2: Real = None
    """Azimuths in degrees from 0 to 360."""
    ends: tuple[Real, Real] | None = None
    """Sine and cosine of the azimuth at the first point, not normalized."""
    a12: Real = None
    m12: Real = None
    big_m12: Real = None
    big_m21: Real = None
    big_s12: Real = None
    known: Real = None
    """Where the area is known. It is not for meridians over a pole."""
    s12_lat1: Real = None
    s12_lat2: Real = None
    s12_lon: Real = None
    """Slopes of the length per degree of ``lat1``, ``lat2``, and ``lon2``. That of ``lon1`` is the
    opposite of the last one."""
    azi1_lat1: Real = None
    azi1_lat2: Real = None
    azi1_lon: Real = None
    azi2_lat1: Real = None
    azi2_lat2: Real = None
    azi2_lon: Real = None


LENGTH_SLOPES: tuple[str, ...] = ("s12_lat1", "s12_lat2", "s12_lon")
AZIMUTH_SLOPES: tuple[str, ...] = (
    "azi1_lat1",
    "azi1_lat2",
    "azi1_lon",
    "azi2_lat1",
    "azi2_lat2",
    "azi2_lon",
)


def _azimuth(y: Real, x: Real, west: Real, m: Functions) -> Real:
    azi = m.atan2(y, x) * _RAD2DEG
    azi = m.where(west, 360.0 - azi, azi)
    return m.where(azi >= 360.0, 0.0, azi)


def _final(pair: _Pair, e: _Ends, m: Functions) -> tuple[_Circle, Real, Real]:
    """The great circle of the solution, and ``cos(beta) cos(alpha)`` at both ends."""
    square, cos = _arc(pair, e.versine)
    sin = m.sqrt(square)
    inv = 1.0 / sin
    sin0 = pair.c1 * e.y1 * inv
    (step, rate), rise = _step(pair, e.versine, inv, sin), _rise(pair)
    twist = rise * (rise * (cos * inv))
    circle = _Circle(sin, inv, cos, sin0, 1.0 - sin0 * sin0, rate, step, twist, 0.0)
    return circle, pair.c1 * e.x1 * inv, pair.c2 * e.x2 * inv


def _scales(
    pair: _Pair,
    final: tuple[_Circle, Real, Real],
    p: Point,
    q: Point,
    series: InverseSeries,
    m: Functions,
) -> tuple[Real, Real, Real, Real]:
    """Arc length in degrees, reduced length, and the geodesic scales in both directions
    (Karney 2013, Eqs. (38) to (40)), without small differences of large terms."""
    circle, g1, g2 = final
    t, sin = pair.t, circle.sin
    rest = m.atan2(sin, circle.cos)
    back = t < 0.0
    sigma = m.where(back, _PI - rest, rest)
    a12 = m.where(back, 180.0 - rest * _RAD2DEG, rest * _RAD2DEG)
    ends = _ends_of(series.reduced, circle.chi, pair, circle)
    j = mean_value(series.reduced, circle.chi) * sigma - t * ends
    # On the equator all products with g1 and g2 are zero
    inv_chi = 1.0 / m.maximum(pair.z1 + g1 * g1, 1e-200)
    # r2 - r1
    rise = series.ep2 * pair.near * (pair.sc + pair.cs) / (p.r + q.r)
    reduced = q.r * sin + inv_chi * (rise * (p.s * g2) - g1 * g2 * j)
    both, cos = rise * (p.s * q.s), t * circle.cos
    return (
        a12,
        series.a * series.f1 * reduced,
        cos + inv_chi * (both - p.s * g2 * j) / p.r,
        cos - inv_chi * (both - q.s * g1 * j) / q.r,
    )


def length_slopes(
    p: Point, q: Point, first: tuple[Real, Real], cos2: Real, series: InverseSeries
) -> tuple[Real, Real, Real]:
    """Slopes of the length for ``lat1``, ``lat2``, and ``lon2``, per degree (first variation).

    ``first`` holds the sine and the cosine of the azimuth at the first point.
    """
    sin1, cos1 = first
    size = series.a * _DEG2RAD
    # Radii of the meridians: a (1 - e^2) r^3
    along = size * series.f1 * series.f1
    return (
        -along * (p.r * p.r * p.r) * cos1,
        along * (q.r * q.r * q.r) * cos2,
        size * p.c * sin1,
    )


def azimuth_slopes(
    p: Point,
    q: Point,
    first: tuple[Real, Real],
    second: tuple[Real, Real],
    scales: tuple[Real, Real, Real],
    series: InverseSeries,
) -> tuple[Real, Real, Real, Real, Real, Real]:
    """Slopes of both azimuths for ``lat1``, ``lat2``, and ``lon2``.

    A shift of one end by ``d`` across the geodesic turns the azimuths by ``d / m12`` and by this
    times a geodesic scale. No term is a small difference of large ones.
    """
    (sin1, cos1), (sin2, cos2), (m12, big_m12, big_m21) = first, second, scales
    size = series.a / m12
    along = size * series.f1 * series.f1
    across1 = along * (p.r * p.r * p.r) * sin1
    across2 = along * (q.r * q.r * q.r) * sin2
    return (
        big_m12 * across1,
        -across2,
        size * q.c * cos2,
        across1,
        -big_m21 * across2,
        size * p.c * cos1,
    )


def _c4(c4x: tuple[float, ...], eps: Real) -> list[Real]:
    """Karney's ``C4[0..5]``."""
    c: list[Real] = []
    at, power = 0, 1.0
    for count in range(6, 0, -1):
        c.append(power * _polynomial(c4x[at : at + count], eps))
        at += count
        power = power * eps
    return c


def _cosines(c: list[Real], sin: Real, cos: Real) -> Real:
    """``sum_l c[l] cos((2 l + 1) x)`` (Clenshaw)."""
    twice = 2.0 * (cos - sin) * (cos + sin)
    y0, y1 = c[5], 0.0
    for value in reversed(c[:5]):
        y0, y1 = twice * y0 - y1 + value, y0
    return cos * (y0 - y1)


def _area(
    pair: _Pair,
    final: tuple[_Circle, Real, Real],
    p: Point,
    q: Point,
    ell: Any,
    m: Functions,
) -> tuple[Real, Real]:
    """Area between the geodesic and the equator (Karney 2013, Eqs. (59) and (63)), and where it is
    known."""
    circle, g1, g2 = final
    sin, cos, sin0 = circle.sin, pair.t * circle.cos, circle.sin0
    # On the equator g1, g2 and the area are zero
    cos0 = m.sqrt(pair.z1 + g1 * g1)
    equator = cos0 < 1e-100
    s1, s2 = m.where(equator, 1.0, p.s), m.where(equator, 1.0, q.s)
    r1, r2 = 1.0 / m.sqrt(s1 * s1 + g1 * g1), 1.0 / m.sqrt(s2 * s2 + g2 * g2)
    s1, k1, s2, k2 = s1 * r1, g1 * r1, s2 * r2, g2 * r2

    kk = cos0 * cos0 * ell.ep2
    eps = kk / (2.0 * (1.0 + m.sqrt(1.0 + kk)) + kk)
    c4 = _c4(ell.c4x, eps)
    series = ell.a * ell.a * ell.e2 * cos0 * sin0 * (_cosines(c4, s2, k2) - _cosines(c4, s1, k1))
    low = cos <= 0.0
    half = m.where(low, k1 * (1.0 - cos) + sin * s1, 0.0)
    half = m.where(low, half, sin * (k1 * sin / m.where(low, 1.0, 1.0 + cos) + s1))
    turn = m.atan2(cos0 * sin0 * half, sin0 * sin0 + cos0 * cos0 * (k1 * k2))
    total = m.where(equator, 0.0, ell.c2 * turn + series)
    same = (pair.sin == 0.0) & (pair.t > 0.0)
    return m.where(pair.degrees < 0.0, -total, total) + 0.0, (sin0 != 0.0) | same


def _solution(
    p: Point,
    q: Point,
    parts: _Parts,
    ell: Any,
    wanted: Wanted,
    m: Functions,
) -> Results:
    """The results of one kind of pairs."""
    series: InverseSeries = ell.inverse
    pair, sample = parts.pair, parts.sample
    s12 = _length(pair, parts.start, sample, series, m)
    if not (wanted.azimuths or wanted.scales or wanted.area or wanted.slopes):
        return Results(s12)
    e = _ends(pair, sample, _shift(parts, series, m))
    west = pair.degrees < 0.0
    azi1 = azi2 = ends = a12 = m12 = big_m12 = big_m21 = area = known = None
    if wanted.azimuths:
        azi1, azi2 = _azimuth(e.y1, e.x1, west, m), _azimuth(e.y2, e.x2, west, m)
        ends = m.where(west, -e.y1, e.y1), e.x1
    turning = wanted.slopes and wanted.azimuths
    if wanted.scales or wanted.area or turning:
        final = _final(pair, e, m)
    if wanted.scales or turning:
        a12, m12, big_m12, big_m21 = _scales(pair, final, p, q, series, m)
    if wanted.area:
        area, known = _area(pair, final, p, q, ell, m)
    x = Results(s12, azi1, azi2, ends, a12, m12, big_m12, big_m21, area, known)
    if not wanted.slopes:
        return x
    unit1, unit2 = 1.0 / m.sqrt(e.y1 * e.y1 + e.x1 * e.x1), 1.0 / m.sqrt(e.y2 * e.y2 + e.x2 * e.x2)
    first = m.where(west, -e.y1, e.y1) * unit1, e.x1 * unit1
    second = m.where(west, -e.y2, e.y2) * unit2, e.x2 * unit2
    lat1, lat2, lon = length_slopes(p, q, first, second[1], series)
    x = x._replace(s12_lat1=lat1, s12_lat2=lat2, s12_lon=lon)
    if turning:
        turns = azimuth_slopes(p, q, first, second, (m12, big_m12, big_m21), series)
        x = x._replace(**dict(zip(AZIMUTH_SLOPES, turns, strict=True)))
    return x


def solve_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell: Any, wanted: Wanted
) -> Results | None:
    """The shortest geodesic between two points on the ellipsoid ``ell`` with ``ell.inverse``.

    The coordinates have to be valid. Coincident points and points at opposite poles have no result.
    """
    series: InverseSeries = ell.inverse
    d, rest = difference(lon1, lon2)
    if not (abs(d) < 1e9 and abs(rest) <= 1e-7):
        # Longitudes of many revolutions
        lon1, lon2 = math.remainder(lon1, 360.0), math.remainder(lon2, 360.0)
    p, q = point(lat1, lon1, series, FLOAT), point(lat2, lon2, series, FLOAT)
    try:
        pair = _pair(p, q, series, FLOAT)
        start, near = _start(pair, series, FLOAT)
        if near:
            parts = _opposite(p, q, series, FLOAT)
        else:
            parts = _Parts(pair, start, _sample(pair, start, series, FLOAT))
            if not parts.sample.circle.sin > _SMALL:
                return None
        return _solution(p, q, parts, ell, wanted, FLOAT)
    except ZeroDivisionError:
        return None


def solve_arrays(
    lat1: FloatArray,
    lon1: FloatArray,
    lat2: FloatArray,
    lon2: FloatArray,
    ell: Any,
    wanted: Wanted,
    out: dict[str, FloatArray],
) -> FloatArray:
    """The same for arrays with one dimension. Fills the arrays in ``out``, whose names are those of
    the fields in :class:`Results`, and returns the indices of the pairs without a result."""
    n = lat1.shape[0]
    left = []
    for at in range(0, n, _BLOCK):
        part = slice(at, min(at + _BLOCK, n))
        x = lat1[part], lon1[part], lat2[part], lon2[part]
        left.append(at + _solve_block(*x, ell, wanted, {k: v[part] for k, v in out.items()}))
    return np.concatenate(left) if left else np.empty(0, dtype=np.intp)


def _solve_block(
    lat1: FloatArray,
    lon1: FloatArray,
    lat2: FloatArray,
    lon2: FloatArray,
    ell: Any,
    wanted: Wanted,
    out: dict[str, FloatArray],
) -> Any:
    series: InverseSeries = ell.inverse
    p, q = point(lat1, lon1, series, ARRAY), point(lat2, lon2, series, ARRAY)
    pair = _pair(p, q, series, ARRAY)
    start, near = _start(pair, series, ARRAY)
    sample = _sample(pair, start, series, ARRAY)
    x = _solution(p, q, _Parts(pair, start, sample), ell, wanted, ARRAY)
    d, rest = difference(lon1, lon2)
    good = (
        (sample.circle.sin > _SMALL)
        & (abs(lat1) <= 90.0)
        & (abs(lat2) <= 90.0)
        & (abs(d) < 1e9)
        & (abs(rest) <= 1e-7)
    )
    if x.known is not None:
        good &= x.known
    for name, array in out.items():
        array[...] = getattr(x, name)
    at = np.flatnonzero(near & good)
    if at.size:
        p, q = Point(*(v[at] for v in p)), Point(*(v[at] for v in q))
        parts = _opposite(p, q, series, ARRAY)
        x = _solution(p, q, parts, ell, wanted, ARRAY)
        solved = parts.sample.circle.sin > 0.0
        good[at] = solved if x.known is None else solved & x.known
        for name, array in out.items():
            array[at] = getattr(x, name)
    return np.flatnonzero(~good)


def taken(p: Point, at: Any) -> Point:
    """Some of the points of an array. A single point stays as it is."""
    return Point(*(v[at] if isinstance(v, np.ndarray) else v for v in p))


def _shortest(
    p: Point, q: Point, series: InverseSeries, wanted: Wanted
) -> tuple[Results, Any, tuple[Results, Any] | None]:
    """The shortest geodesics between points of arrays, where they are known, and the results and
    the indices of the pairs next to the antipode."""
    pair = _pair(p, q, series, ARRAY)
    start, near = _start(pair, series, ARRAY)
    parts = _Parts(pair, start, _sample(pair, start, series, ARRAY))
    ell = _Shape(series)
    x = _solution(p, q, parts, ell, wanted, ARRAY)
    good = parts.sample.circle.sin > _SMALL
    at = np.flatnonzero(near & good)
    if at.size == 0:
        return x, good, None
    p, q = taken(p, at), taken(q, at)
    parts = _opposite(p, q, series, ARRAY)
    good[at] = parts.sample.circle.sin > 0.0
    return x, good, (_solution(p, q, parts, ell, wanted, ARRAY), at)


def directions(
    p: Point, q: Point, series: InverseSeries
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Sine and cosine of the azimuth at the first point, and the length of the shortest geodesic.

    The results are NaN for coincident points, points at opposite poles, and invalid coordinates.
    """
    x, good, opposite = _shortest(p, q, series, Wanted(azimuths=True))
    assert x.ends is not None
    (y1, x1), s12 = x.ends, x.s12
    if opposite is not None:
        other, at = opposite
        assert other.ends is not None
        y1[at], x1[at], s12[at] = other.ends[0], other.ends[1], other.s12
    size = np.where(good, np.hypot(y1, x1), np.nan)
    return y1 / size, x1 / size, np.where(good, s12, np.nan)


def distances(p: Point, q: Point, series: InverseSeries) -> FloatArray:
    """The length of the shortest geodesic, or NaN as above."""
    x, good, opposite = _shortest(p, q, series, Wanted())
    if opposite is not None:
        other, at = opposite
        x.s12[at] = other.s12
    return np.asarray(np.where(good, x.s12, np.nan), dtype=np.float64)


def inverse_samples(
    lat1: float, lon1: float, lat2: float, lon2: float, series: InverseSeries
) -> tuple[float, float, float] | None:
    """Sine and cosine of the azimuth at the first point, and the length of the shortest geodesic.

    Coincident points, points at opposite poles, and invalid coordinates have no result.
    """
    if not (
        abs(lat1) <= 90.0 and abs(lat2) <= 90.0 and math.isfinite(lon1) and math.isfinite(lon2)
    ):
        return None
    x = solve_scalar(lat1, lon1, lat2, lon2, _Shape(series), Wanted(azimuths=True))
    if x is None or x.ends is None:
        return None
    y1, x1 = x.ends
    size = math.hypot(y1, x1)
    return y1 / size, x1 / size, x.s12


class _Shape(NamedTuple):
    """An ellipsoid that has only the constants of the inverse problem."""

    inverse: InverseSeries
