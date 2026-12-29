"""Geodesic between two points for arrays of other libraries, without iteration and branches.

One formula serves all pairs of points of an Earth-like ellipsoid (``0 < f <= 1/290``). This suits
compilers like that of JAX and processors like GPUs, which treat all elements of an array alike.

The notation is that of :mod:`dromic._inverse_samples`. The place of a geodesic is the difference
``omega`` of the longitudes on the auxiliary sphere. All other quantities are closed functions of
it, in particular the difference ``lambda(omega)`` of the longitudes on the ellipsoid. The geodesic
between the points belongs to the root of ``F(omega) = lambda_12 - lambda(omega)``:

- **Start.** Closed formulas give a place next to the root. They are the first terms of a series or,
  next to the antipode, the solution of the astroid's quartic equation.
- **Two exact geodesics.** The geodesic at the start and the slope and the curvature of ``F`` there,
  which are closed functions as well, lead to a second place. The longitude that is still missing
  there, ``delta = F(omega)``, is below ``1e-9`` rad. The geodesic at this place gives the results.
  The first terms of their expansion in powers of ``delta`` lead to the given longitude. They need
  ``S = sin(alpha_0)`` with its slope, the reduced length, and for the azimuths the curvature.

In exact arithmetic the last step meets the longitude to ``1e-18`` rad and the length to a relative
error of ``1e-21``, for all pairs of points (``paper/inverse_bound.py``).

**Derivatives.** The results do not depend on the place of the last geodesic, except for terms of
the third order in ``delta``. Automatic differentiation therefore treats this place as a constant
(see :func:`_constant`), and nothing before it is differentiated. The first derivatives are exact to
rounding errors, and so are the second derivatives of the length, except next to the antipode, where
their relative errors reach ``1e-10``. The second derivatives of the azimuths have relative errors
of up to ``2e-11``, or ``3e-9`` next to the antipode. Third derivatives are not supported.

**On a sphere**, ``omega`` is the difference of the longitudes itself, and only the last geodesic
remains (:func:`sphere_arrays`). All derivatives are exact there.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

from dromic._arrays import array, azimuth
from dromic._inverse_samples import (
    ArcIntegral,
    InverseSeries,
    _polynomial,
    coefficients,
    difference,
    excess,
    mean_value,
)

_PI: float = math.pi
_DEG2RAD: float = math.pi / 180.0

_REACH: float = 2.0**-9
"""Next to the antipode both steps are shorter than this, in units of the distance from the antipode
on the auxiliary sphere. Longer ones can only be rounding errors."""

# Approximations by Chebyshev polynomials for arguments from 0 to 1, by powers
_ARC_START: tuple[float, ...] = (
    1.5697916310764763,
    -0.9643524770616827,
    0.5722264760041111,
    -0.17839949045348993,
)
"""``sigma k / sin(sigma)`` for ``k = cos(sigma / 2)``, with a relative error of ``7e-4``."""
_ARC_FINE: tuple[float, ...] = (
    1.5707963267927945,
    -0.9999999990276333,
    0.7853980884215582,
    -0.6666643715993985,
    0.5890115540616504,
    -0.5329691863622179,
    0.4885073501342363,
    -0.44639657889725143,
    0.3940814504097588,
    -0.3189692957301996,
    0.22105680117236234,
    -0.12134880877451329,
    0.04813744455680135,
    -0.012057731950573046,
    0.0014169567941277974,
)
"""The same with a relative error of ``2e-12``."""
_CUBIC: tuple[float, ...] = (
    1.1546011886918732,
    -0.21876307422797556,
    0.08690042091109981,
    -0.022815057096799565,
)
"""``(2 cos(2 arccos(h) / 3) - 1) / h``, with a relative error of ``8e-5``."""


class _Numbers(NamedTuple):
    """The functions of the library, and what depends on the type of the arrays."""

    xp: Any
    zero: Any
    one: Any
    third: Any
    turn: Any
    """360, for degrees."""
    integer: Any
    """Integers as long as the floating point numbers, if the library has them."""
    small: float
    coarse: Any
    fine: Any
    """Reciprocal distances of the places of the last geodesic, the second one for places below
    ``small``."""
    near: float
    """Smallest angle between a point and the parallel of the antipode of the other one. It is a
    quarter of the distance between 1 and the next number."""
    tiny: float
    """Smallest arc that is not zero. The cube of its reciprocal is no overflow."""


def _numbers(xp: Any, dtype: Any, device: Any) -> _Numbers:
    def scalar(value: float) -> Any:
        return array(xp, value, dtype, device)

    same = xp, scalar(0.0), scalar(1.0), scalar(1.0 / 3.0), scalar(360.0)
    if float(xp.finfo(dtype).eps) < 1e-10:
        long = getattr(xp, "int64", None)
        return _Numbers(
            *same, long, 2.0**-27, scalar(2.0**62), scalar(2.0**89), 2.0**-54, 2.0**-300
        )
    short = getattr(xp, "int32", None)
    return _Numbers(*same, short, 2.0**-14, scalar(2.0**30), scalar(2.0**44), 2.0**-25, 2.0**-40)


def _constant(m: _Numbers, x: Any) -> Any:
    """``x`` for ``|x| < 2``, rounded to a multiple of a small number, and without derivatives.

    No library differentiates through arrays of integers. This also spares it the work.
    """
    scale = m.xp.where(m.xp.abs(x) < m.small, m.fine, m.coarse)
    whole = m.xp.round(x * scale)
    if m.integer is not None:
        whole = m.xp.astype(m.xp.astype(whole, m.integer), x.dtype)
    return whole / scale


def _large_constant(m: _Numbers, x: Any) -> Any:
    """``x`` of any size, to fewer digits if it is large, and without derivatives.

    This serves the factors of ``delta^2``, whose own derivatives make no difference.
    """
    share = _constant(m, x / (1.0 + m.xp.abs(x)))
    return share / m.xp.maximum(1.0 - m.xp.abs(share), m.one * m.near)


class _Points(NamedTuple):
    """Points with everything that depends on one point alone."""

    lat: Any
    lon: Any
    """From -180 to 180."""
    s: Any
    c: Any
    """Sine and cosine of the reduced latitude."""
    r: Any
    """``(1 - e^2 sin(phi)^2)^(-1/2)``."""
    valid: Any


class _Sphere(NamedTuple):
    """The shape of a sphere, in the place of :class:`InverseSeries`."""

    f1: float = 1.0
    e2: float = 0.0


class _Pairs(NamedTuple):
    """What all great circles through the latitudes of two points share.

    The longitudes of the points differ by ``n pi + y`` with ``|y| <= pi/2``.
    """

    y: Any
    odd: Any
    """1 for odd numbers ``n``, and 0 for even ones."""
    t: Any
    """-1 for odd numbers ``n``, and 1 for even ones. For odd numbers, the angles below belong to
    the antipode of the first point."""
    b: Any
    """``c1 c2``."""
    cc: Any
    """``c1^2 + c2^2``."""
    ss: Any
    """``t s1 s2``."""
    sc: Any
    """``t s1 c2``."""
    cs: Any
    """``c1 s2``."""
    near: Any
    """``sin(beta_2 - t beta_1)``."""
    rise: Any
    """``s2^2 - s1^2``."""
    sums: tuple[Any, Any, Any, Any]
    """``z1^k + z2^k`` for ``z = s^2`` and ``k`` from 1 to 4."""
    slopes: tuple[Any, Any, Any]
    """``(z2^k - z1^k) / (z2 - z1)`` for ``k`` from 2 to 4."""


class _Circle(NamedTuple):
    """The great circle for ``theta = omega - n pi``."""

    sin: Any
    inv: Any
    cos: Any
    """``sin(sigma)``, its reciprocal, and ``t cos(sigma)``."""
    s: Any
    """``S = sin(alpha_0)``."""
    x1: Any
    x2: Any
    """``sin(sigma) cos(alpha)`` at the first point, and the same with ``t`` at the second one."""
    product: Any
    """``b x1 x2 / sin(sigma)``."""


def _points(m: _Numbers, lat: Any, lon: Any, series: InverseSeries | _Sphere) -> _Points:
    xp = m.xp
    valid = (xp.abs(lat) <= 90.0) & xp.isfinite(lon)
    lat, lon = xp.where(valid, lat, m.zero), xp.where(valid, lon, m.zero)
    pole = xp.round(lat / 90.0)
    x = (lat - 90.0 * pole) * _DEG2RAD
    sin, cos, middle = xp.sin(x), xp.cos(x), 1.0 - pole * pole
    s, c = pole * cos + middle * sin, middle * cos - pole * sin
    r = 1.0 / xp.sqrt(1.0 - series.e2 * (s * s))
    return _Points(lat, lon - 360.0 * xp.round(lon / 360.0), series.f1 * s * r, c * r, r, valid)


def _pairs(m: _Numbers, p: _Points, q: _Points, series: InverseSeries | _Sphere) -> _Pairs:
    xp = m.xp
    d, rest = difference(p.lon, q.lon)
    n = xp.round(d / 180.0)
    y = ((d - 180.0 * n) + rest) * _DEG2RAD
    # n is at most 2
    odd = (n * n) * (4.0 - n * n) / 3.0
    t = 1.0 - 2.0 * odd
    sc, cs = t * (p.s * q.c), p.c * q.s
    # Small differences of the latitudes enter without cancellation
    angle = q.lat - t * p.lat
    near = series.f1 * (p.r * q.r) * xp.sin(angle * _DEG2RAD)
    near = xp.where(xp.abs(angle) <= 45.0, near, cs - sc)
    z1, z2 = p.s * p.s, q.s * q.s
    both, zz = z1 + z2, z1 * z2
    both2 = both * both
    squares = both2 - 2.0 * zz
    return _Pairs(
        y,
        odd,
        t,
        p.c * q.c,
        p.c * p.c + q.c * q.c,
        t * (p.s * q.s),
        sc,
        cs,
        near,
        near * (sc + cs),
        (both, squares, both * (both2 - 3.0 * zz), squares * squares - 2.0 * (zz * zz)),
        (both, both2 - zz, both * squares),
    )


def _sine_versine(m: _Numbers, x: Any) -> tuple[Any, Any]:
    """``sin(x)`` and ``1 - cos(x)``."""
    sin, cos = m.xp.sin(0.5 * x), m.xp.cos(0.5 * x)
    return 2.0 * (sin * cos), 2.0 * (sin * sin)


def _arc(pair: _Pairs, versine: Any) -> tuple[Any, Any]:
    """``sin(sigma)^2`` and ``t cos(sigma)`` for ``1 - cos(theta) = versine``."""
    w, total = pair.b * versine, pair.b + pair.ss
    cos = total - w
    return w * (total + cos) + pair.near * pair.near, cos


def _circle(m: _Numbers, pair: _Pairs, sine: Any, versine: Any, *, last: bool = False) -> _Circle:
    """The great circle for ``sin(theta) = sine`` and ``1 - cos(theta) = versine``.

    For the last one, ``sin(sigma)`` and its reciprocal are zero if the points are the same or lie
    at opposite poles.
    """
    square, cos = _arc(pair, versine)
    sin = m.xp.sqrt(m.xp.maximum(square, m.one * (m.tiny * m.tiny)))
    inv = 1.0 / sin
    if last:
        solid = sin > m.tiny
        sin, inv = m.xp.where(solid, sin, m.zero), m.xp.where(solid, inv, m.zero)
    x1, x2 = pair.near + pair.sc * versine, pair.near - pair.cs * versine
    share = pair.b * inv
    return _Circle(sin, inv, cos, share * (pair.t * sine), x1, x2, share * (x1 * x2))


def _slope(pair: _Pairs, circle: _Circle) -> Any:
    """``dS / d omega = c1 c2 cos(alpha_1) cos(alpha_2) / sin(sigma)``."""
    return pair.t * circle.product * (circle.inv * circle.inv)


def _sigma(m: _Numbers, c: tuple[float, ...], sin: Any, cos: Any) -> Any:
    """The angle ``sigma`` to a few digits, from its sine and cosine."""
    k2 = m.xp.where(cos < 0.0, sin * sin / (1.0 + m.xp.abs(cos)), 1.0 + cos)
    k = m.xp.sqrt(0.5 * k2)
    return sin * _polynomial(c, k) / k


def _ends(pair: _Pairs, circle: _Circle) -> tuple[Any, Any]:
    """``t (s2 g2 - s1 g1)`` and ``t (s1 g1 + s2 g2) (z2 - z1)`` with ``g = cos(beta) cos(alpha)``,
    where ``z = s^2``."""
    return (
        circle.product - circle.sin * pair.ss,
        pair.rise * pair.rise * (circle.cos * circle.inv),
    )


def _boundary(table: ArcIntegral, chi: Any, pair: _Pairs, ends: tuple[Any, Any]) -> Any:
    """The boundary terms of an integral, times ``t``."""
    c0, c1, c2, c3, c4 = coefficients(table, chi)
    (p1, p2, p3, p4), (d2, d3, d4) = pair.sums, pair.slopes
    return ends[0] * (2.0 * c0 + c1 * p1 + c2 * p2 + c3 * p3 + c4 * p4) + ends[1] * (
        c1 + c2 * d2 + c3 * d3 + c4 * d4
    )


def _integral(pair: _Pairs, circle: _Circle, sigma: Any, series: InverseSeries) -> Any:
    """The integral of ``1 / (1 + w)`` over the arc."""
    table, chi = series.longitude, 1.0 - circle.s * circle.s
    ends = _boundary(table, chi, pair, _ends(pair, circle))
    return mean_value(table, chi) * sigma - pair.t * ends


def _turning(
    pair: _Pairs,
    circle: _Circle,
    sigma: Any,
    integral: Any,
    series: InverseSeries,
    *,
    last: bool = False,
) -> tuple[Any, Any]:
    """The first derivative of ``omega - lambda`` and half of the second one, with nine digits.

    Only the last geodesic needs so many digits of the second one. For the other one, the first term
    is enough.
    """
    t, s, s1, both = pair.t, circle.s, _slope(pair, circle), pair.sums[0]
    chi, cot = 1.0 - s * s, t * circle.cos * circle.inv
    s2 = -s * (chi + 3.0 * s1 * cot)
    # Derivative of chi
    chi1 = -2.0 * (s * s1)
    # Differences of sin(beta) g and sin(beta)^3 g between the ends, g = cos(beta) cos(alpha). Their
    # derivatives are -s times the terms behind them.
    step, turn = _ends(pair, circle)
    first = t * step
    third = 0.5 * (both * first + t * turn)
    first1, third1 = first * cot + both, third * cot + pair.sums[1]
    # 2 int sin(beta)^2, 8/3 int sin(beta)^4, and their derivatives
    two = chi * sigma - first
    two1 = chi1 * sigma + s * (chi + first1)
    four1 = chi1 * two + chi * two1 + (2.0 / 3.0) * (s * third1)
    a0, a1, a2, *_ = series.slope.a
    rise = a0 * s + a1 * two1 + a2 * four1
    slope = series.e2 * (s1 * integral + s * rise)
    if not last:
        return slope, 0.25 * series.e2 * (s2 * sigma + 3.0 * (s * s1))
    chi2 = -2.0 * (s1 * s1 + s * s2)
    ss, bend = s * s, 1.0 + cot * cot
    two2 = chi2 * sigma + 2.0 * (chi1 * s) + s1 * (chi + first1)
    two2 = two2 - ss * (first1 * cot + first * bend)
    four2 = chi2 * two + 2.0 * (chi1 * two1) + chi * two2
    four2 = four2 + (2.0 / 3.0) * (s1 * third1 - ss * (third1 * cot + third * bend))
    rise1 = a0 * s1 + a1 * two2 + a2 * four2
    return slope, 0.5 * series.e2 * (s2 * integral + 2.0 * (s1 * rise) + s * rise1)


def _astroid(m: _Numbers, x: Any, y: Any) -> Any:
    """Largest root of ``mu^4 + 2 mu^3 + (1 - x^2 - y^2) mu^2 - 2 y^2 mu - y^2 = 0`` for ``y > 0``,
    to a few digits (Karney 2013, Eq. (55))."""
    xp = m.xp
    p, q = x * x, y * y
    r = (p + q - 1.0) / 6.0
    s, r3 = 0.25 * p * q, r * r * r
    discriminant = s * (s + 2.0 * r3)
    inside = (discriminant <= 0.0) & (r < 0.0)
    # Outside of the astroid: Cardano's formula
    cube = s + r3 + xp.sqrt(xp.where(inside, m.zero, discriminant))
    root = xp.pow(xp.where(inside | (cube < m.tiny * m.tiny), m.one, cube), m.third)
    # Inside: the largest of three real roots
    size = xp.maximum(xp.abs(r), m.one * m.tiny)
    h = xp.sqrt(xp.minimum(0.5 * s / (size * size * size), m.one))
    u = xp.where(inside, size * h * _polynomial(_CUBIC, h), r + root + r * r / root)
    v = xp.sqrt(u * u + q)
    uv = u + v
    w = (uv - q) / (2.0 * v)
    return uv / (xp.sqrt(w * w + uv) + w)


def _start(m: _Numbers, pair: _Pairs, side: Any, series: InverseSeries) -> tuple[_Pairs, Any, Any]:
    """A place next to the solution ``theta``, and a bound of the steps from there."""
    xp, y, b, e = m.xp, pair.y, pair.b, 0.5 * series.e2
    circle = _circle(m, pair, *_sine_versine(m, y))
    # Two terms of the expansion of omega - lambda in powers of e^2
    sigma = _sigma(m, _ARC_START, circle.sin, pair.t * circle.cos)
    slope = _slope(pair, circle) * sigma + circle.s * circle.s
    v0 = e * (circle.s * sigma) * (1.0 + e * slope)

    # Next to the antipode, whose neighborhood shrinks like b. The antipode itself is left out.
    opposite = (pair.odd > 0.0) & (8.0 * (circle.sin * circle.sin) < b * b)
    to_side = xp.copysign(m.one * m.near, xp.where(pair.near == 0.0, side, pair.near))
    near = pair.near + xp.where(opposite & (xp.abs(pair.near) < m.near), to_side, m.zero)
    b, cc = xp.where(opposite, b, m.one), xp.where(opposite, pair.cc, m.one)
    plus = 1.0 + xp.where(opposite, pair.ss, m.zero)
    # Next to the end of the cut locus the solution is as sensitive to this number as to y
    missing = series.e2 * _PI * xp.sqrt(b) * mean_value(series.longitude, 1.0 - b)
    # |s1 + s2| / b, without cancellation next to the poles
    eta = xp.maximum(xp.abs(near), m.one * m.near) / b
    eta = eta * xp.sqrt((cc + b * (plus - b)) / (plus * (plus + b)))
    # For the arc between the second point and the antipode of the first one
    less = 1.0 - e * b
    mu = _astroid(m, y / missing, eta * less / missing)
    xi = y * (mu / (1.0 + mu)) / less
    return (
        pair._replace(near=near),
        xp.where(opposite, xi, y + v0),
        xp.where(opposite, _REACH * xp.sqrt(xi * xi + eta * eta), m.one),
    )


def _place(m: _Numbers, pair: _Pairs, side: Any, series: InverseSeries) -> tuple[_Pairs, Any, Any]:
    """The place ``theta`` of the last geodesic, without derivatives, and a bound of its step."""
    xp = m.xp
    pair, start, reach = _start(m, pair, side, series)
    circle = _circle(m, pair, *_sine_versine(m, start))
    # A small error of this arc only moves the place of the last geodesic
    sigma = _sigma(m, _ARC_FINE, circle.sin, pair.t * circle.cos)
    integral = _integral(pair, circle, sigma, series)
    slope, curve = _turning(pair, circle, sigma, integral, series)
    rate = 1.0 / (1.0 - slope)
    tau = ((pair.y - start) + series.e2 * circle.s * integral) * rate
    tau = xp.maximum(xp.minimum(tau + curve * rate * (tau * tau), reach), -reach)
    return pair, _constant(m, start + tau), reach


def _azimuths(
    m: _Numbers, p: _Points, q: _Points, pair: _Pairs, circle: _Circle, sine: Any, versine: Any
) -> tuple[Any, Any]:
    """Azimuths at both points for ``t sin(theta) = sine`` and ``1 - cos(theta) = versine``.

    Coincident points start toward the equator, like geodesics from pole to pole.
    """
    xp, t = m.xp, pair.t
    solid, south = circle.sin > 0.0, -xp.copysign(m.one, p.lat)
    near = xp.where(solid, pair.near, south * t)
    sc, c2 = xp.where(solid, pair.sc, -south * t), xp.where(solid, q.c, m.one)
    return (
        azimuth(xp, c2 * sine, near + sc * versine, m.zero, m.turn),
        azimuth(xp, p.c * sine, t * (near - pair.cs * versine), m.zero, m.turn),
    )


def _solve(
    m: _Numbers, p: _Points, q: _Points, series: InverseSeries, *, length: bool, azimuths: bool
) -> tuple[Any, Any, Any]:
    """Azimuths and lengths of the shortest geodesics between valid points."""
    xp = m.xp
    pair, theta, reach = _place(m, _pairs(m, p, q, series), p.lat, series)
    t = pair.t

    # The geodesic at this place
    sine, versine = _sine_versine(m, theta)
    circle = _circle(m, pair, sine, versine, last=True)
    ends, slope = _ends(pair, circle), _slope(pair, circle)
    s, chi = circle.s, 1.0 - circle.s * circle.s
    rest = xp.atan2(circle.sin, circle.cos)
    sigma = pair.odd * _PI + t * rest
    # The longitude that is still missing
    gap = pair.y - theta
    integral = _integral(pair, circle, sigma, series)
    delta = gap + series.e2 * s * integral

    # d lambda / d omega from the reduced length (Karney 2013, Eq. (38))
    g1, g2 = p.c * circle.x1 * circle.inv, q.c * (t * circle.x2) * circle.inv
    chi0 = p.s * p.s + g1 * g1
    j = mean_value(series.reduced, chi0) * sigma
    j = j - t * _boundary(series.reduced, chi0, pair, ends)
    change = series.ep2 * pair.rise / (p.r + q.r)
    part = circle.inv * g2 * (change * p.s - g1 * j) / xp.maximum(chi0, m.one * 2.0**-60)
    bend = series.f1 * (q.r + part)
    unit = 1.0 / xp.where(xp.abs(bend) > m.tiny, bend, m.one)
    # Without a slope, for points at two vertices, there is no last step
    unit = xp.where(xp.abs(delta * unit) < reach, unit, m.zero)
    s12 = azi1 = azi2 = None
    if length:
        more = excess(series.length, chi) * sigma - t * _boundary(series.length, chi, pair, ends)
        # The square of a tiny number multiplies the last term
        more = more + (s * gap + 0.5 * (slope * _large_constant(m, unit)) * (delta * delta))
        high, low = series.half_turn
        s12 = pair.odd * high + (series.a * (t * rest) + (pair.odd * low + series.a * more))
    if azimuths:
        # The turn to the given longitude
        _, curvature = _turning(pair, circle, sigma, integral, series, last=True)
        curvature = _large_constant(m, curvature * unit)
        tau = delta * unit
        tau = tau + curvature * (tau * tau)
        tau = xp.where(xp.abs(tau) < reach, tau, m.zero)
        half, cosine = 0.5 * (tau * tau), 1.0 - versine
        versine = versine + (sine * tau + cosine * half)
        sine = t * (sine + (cosine * tau - sine * half))
        azi1, azi2 = _azimuths(m, p, q, pair, circle, sine, versine)
    return azi1, azi2, s12


def inverse_arrays(
    xp: Any,
    device: Any,
    coordinates: tuple[Any, Any, Any, Any],
    series: InverseSeries,
    *,
    length: bool,
    azimuths: bool,
) -> tuple[Any, Any, Any]:
    """``(azi1, azi2, s12)`` for the coordinates ``(lat1, lon1, lat2, lon2)`` in degrees.

    The results are ``None`` if they are not asked for, and NaN for invalid coordinates.
    """
    lat1, lon1, lat2, lon2 = coordinates
    # JAX makes single precision arrays unless it is told otherwise
    m = _numbers(xp, lat1.dtype, device)
    p, q = _points(m, lat1, lon1, series), _points(m, lat2, lon2, series)
    azi1, azi2, s12 = _solve(m, p, q, series, length=length, azimuths=azimuths)
    return _known(m, p.valid & q.valid, azi1, azi2, s12)


def _known(m: _Numbers, valid: Any, *results: Any) -> tuple[Any, Any, Any]:
    """The results, or NaN for invalid coordinates."""
    nan = m.one * m.xp.nan
    azi1, azi2, s12 = (None if v is None else m.xp.where(valid, v, nan) for v in results)
    return azi1, azi2, s12


def sphere_arrays(
    xp: Any,
    device: Any,
    coordinates: tuple[Any, Any, Any, Any],
    a: float,
    *,
    length: bool,
    azimuths: bool,
) -> tuple[Any, Any, Any]:
    """The results of :func:`inverse_arrays` on a sphere with radius ``a``."""
    lat1, lon1, lat2, lon2 = coordinates
    m, shape = _numbers(xp, lat1.dtype, device), _Sphere()
    p, q = _points(m, lat1, lon1, shape), _points(m, lat2, lon2, shape)
    pair = _pairs(m, p, q, shape)
    sine, versine = _sine_versine(m, pair.y)
    circle = _circle(m, pair, sine, versine, last=True)
    s12 = azi1 = azi2 = None
    if length:
        s12 = a * (pair.odd * _PI + pair.t * xp.atan2(circle.sin, circle.cos))
    if azimuths:
        azi1, azi2 = _azimuths(m, p, q, pair, circle, pair.t * sine, versine)
    return _known(m, p.valid & q.valid, azi1, azi2, s12)
