"""Rhumb lines for arrays of other libraries, by pure functions without branches.

All functions consist of operations of the Python Array API standard (2023.12). They write to no
array and wait for no values, so JAX can compile them and GPUs can run them. PyTorch comes in
through :mod:`dromic._torch`.

A rhumb line crosses all meridians at the angle ``alpha``. Let ``mu``, ``chi``, and ``psi`` be the
differences of the rectifying, the conformal, and the isometric latitude of two points, and
``lambda`` the difference of their longitudes. Then

    tan(alpha) = lambda / psi,    s = R mu / cos(alpha)

with the radius ``R`` of the rectifying sphere. Along a parallel, ``mu`` and ``psi`` are zero. The
functions here therefore use the quotient ``q = chi / psi``, the mean of the cosine of the conformal
latitude along the line:

    alpha = atan2(q lambda, chi),    s = R (mu / chi) sqrt(chi^2 + (q lambda)^2),
    lambda = (s / R) sin(alpha) (chi / mu) / q.

Both quotients are smooth functions of the latitudes. ``mu / chi`` comes from divided differences of
Fourier series, and :func:`_mean_cosine` gives ``q``. Parallels, meridians, and the equator are
therefore no special cases, neither for the results nor for their derivatives. If a line ends at a
pole, ``q`` is zero.

**Precision.** With ``float64``, the results differ from those for NumPy arrays by a few rounding
errors. With ``float32``, the relative error is that of the type, about 1 m for 10,000 km.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np

from dromic._arrays import (
    array,
    azimuth,
    count_to,
    empty,
    indices,
    latitude_sine_cosine,
    longitude,
    longitudes_apart,
    reduced,
    resolve,
    sine_cosine,
    spaced,
)
from dromic._constants import (
    C_CHI_MU,
    C_CHI_PHI,
    C_MU_CHI,
    C_MU_PHI,
    C_PHI_MU,
    WGS84_A,
    WGS84_E2,
    WGS84_F,
    WGS84_RQ,
)
from dromic._torch import is_tensor, rhumb_ends, rhumb_lines, shares_memory

_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi

_Series = tuple[float, float, float, float, float, float]


def _series(c: Any) -> _Series:
    c1, c2, c3, c4, c5, c6 = (float(x) for x in c)
    return c1, c2, c3, c4, c5, c6


class Body(NamedTuple):
    """The ellipsoid, as far as rhumb lines need it."""

    a: float
    f: float
    e2: float
    rq: float
    """Radius of the rectifying sphere."""
    is_sphere: bool
    c_mu_phi: _Series
    """Coefficients for the difference of two auxiliary latitudes, here of the rectifying latitude
    ``mu`` and the geographic latitude ``phi``. The others are the conformal latitude ``chi``."""
    c_chi_phi: _Series
    c_phi_mu: _Series
    c_chi_mu: _Series
    c_mu_chi: _Series


WGS84: Body = Body(
    WGS84_A,
    WGS84_F,
    WGS84_E2,
    WGS84_RQ,
    False,
    *(_series(c) for c in (C_MU_PHI, C_CHI_PHI, C_PHI_MU, C_CHI_MU, C_MU_CHI)),
)


class _Numbers(NamedTuple):
    """The functions of the library, and some numbers as arrays."""

    xp: Any
    zero: Any
    one: Any
    turn: Any
    """360, for degrees."""
    nan: Any
    tiny: float
    """A number whose product with a longitude is not zero."""
    eps: float


def _numbers(xp: Any, dtype: Any, device: Any) -> _Numbers:
    zero, one, turn, nan = (array(xp, x, dtype, device) for x in (0.0, 1.0, 360.0, xp.nan))
    info = xp.finfo(dtype)
    tiny, eps = math.sqrt(float(info.smallest_normal)), float(info.eps)
    return _Numbers(xp, zero, one, turn, nan, tiny, eps)


_NUMPY: _Numbers = _numbers(np, np.float64, None)
"""For the slopes of the NumPy engine."""


class _Points(NamedTuple):
    """Points with everything that depends on one point alone."""

    valid: Any
    lat: Any
    lon: Any
    near: Any
    """The longitude from -180 to 180."""
    y: Any
    x: Any
    """Sine and cosine of the latitude."""
    double: tuple[Any, Any]
    """``cos(2 phi)`` and ``sin(2 phi) / 2``."""
    cosine: Any
    """Cosine of the conformal latitude."""

    def at(self, index: Any) -> _Points:
        valid, lat, lon, near, y, x, (c2, s2), cosine = self
        double = c2[index], s2[index]
        return _Points(
            valid[index],
            lat[index],
            lon[index],
            near[index],
            y[index],
            x[index],
            double,
            cosine[index],
        )


def _double(y: Any, x: Any) -> tuple[Any, Any]:
    return (x - y) * (x + y), x * y


def _turn(c: _Series, double: tuple[Any, Any]) -> tuple[Any, Any]:
    """Sine and cosine of ``sum_l c[l] sin(2 l phi)``, a small angle."""
    c1, c2, c3, c4, c5, c6 = c
    u = 2.0 * double[0]
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2
    b1 = u * b2 - b3 + c1
    d = (2.0 * double[1]) * b1
    d2 = d * d
    return (
        d * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0))),
        1.0 - d2 * (0.5 - d2 * (1.0 / 24.0)),
    )


def _points(m: _Numbers, lat: Any, lon: Any, ell: Body) -> _Points:
    xp = m.xp
    valid = (xp.abs(lat) <= 90.0) & xp.isfinite(lon)
    lat, lon = xp.where(valid, lat, m.zero), xp.where(valid, lon, m.zero)
    y, x = latitude_sine_cosine(xp, lat)
    double, cosine = _double(y, x), x
    if not ell.is_sphere:
        sin, cos = _turn(ell.c_chi_phi, double)
        cosine = x * cos - y * sin
    return _Points(valid, lat, lon, reduced(xp, lon, m.zero), y, x, double, cosine)


class _Differences(NamedTuple):
    """What the divided differences of all Fourier series share, for latitudes that differ by an
    angle ``d``."""

    mean_c: Any
    slope_c: Any
    bend: Any
    mean_s: Any
    slope_s: Any


def _differences(
    m: _Numbers,
    d: Any,
    p: tuple[Any, Any, tuple[Any, Any]],
    q: tuple[Any, Any, tuple[Any, Any]],
) -> _Differences:
    """``p`` and ``q`` hold the sine and the cosine of each latitude, and those of its double."""
    xp = m.xp
    (y1, x1, (c1, s1)), (y2, x2, (c2, s2)) = p, q
    d2 = d * d
    small = xp.abs(d) < 0.05
    # sin(d) / d
    sinc = xp.where(
        small,
        1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))),
        (y2 * x1 - y1 * x2) / xp.where(small, m.one, d),
    )
    slope = -4.0 * (y1 * x2 + x1 * y2) * sinc
    return _Differences(
        c1 + c2, slope, (0.25 * d2) * slope, s1 + s2, 2.0 * (x1 * x2 - y1 * y2) * sinc
    )


def _quotient(c: _Series, at: _Differences) -> Any:
    """Quotient of the differences of an auxiliary latitude and the given one."""
    return 1.0 + _excess(c, at)


def _excess(c: _Series, at: _Differences) -> Any:
    """What the quotient has more than 1 (Clenshaw)."""
    c1, c2, c3, c4, c5, c6 = c
    x, dx, bend, z, dz = at
    b5, d5 = c5 + x * c6, dx * c6
    b4, d4 = (c4 - c6) + x * b5 + bend * d5, x * d5 + dx * b5
    b3, d3 = c3 + x * b4 + bend * d4 - b5, x * d4 + dx * b4 - d5
    b2, d2 = c2 + x * b3 + bend * d3 - b4, x * d3 + dx * b3 - d4
    b1, d1 = c1 + x * b2 + bend * d2 - b3, x * d2 + dx * b2 - d3
    return z * d1 + dz * b1


def _mean_cosine(m: _Numbers, x1: Any, x2: Any, chi: Any) -> Any:
    """``q = chi / psi`` for the cosines ``x1`` and ``x2`` of two conformal latitudes that differ by
    ``chi``.

    ``sinh(psi) = 2 tan(chi / 2) / h`` with the harmonic mean ``h`` of the cosines. Hence ``q`` is
    the product of ``h`` and of two factors of the form ``1 + O(chi^2)``.
    """
    xp = m.xp
    total = x1 + x2
    mean = 2.0 * (x1 * x2) / xp.where(total == 0.0, m.one, total)
    free = mean > 0.0
    half = 0.5 * xp.where(free, chi, m.zero)
    psi = xp.asinh(2.0 * xp.tan(half) / xp.where(free, mean, m.one))
    small = xp.abs(psi) < 0.1
    h2, p2 = half * half, psi * psi
    # half / tan(half) and sinh(psi) / psi
    first = 1.0 - h2 * (1.0 / 3.0 + h2 * (1.0 / 45.0 + h2 * (2.0 / 945.0 + h2 * (1.0 / 4725.0))))
    second = 1.0 + p2 * (
        1.0 / 6.0 + p2 * (1.0 / 120.0 + p2 * (1.0 / 5040.0 + p2 * (1.0 / 362880.0)))
    )
    return xp.where(small, mean * first * second, chi / xp.where(small, m.one, psi))


def _solve(
    m: _Numbers, p: _Points, q: _Points, *, course: bool, length: bool, ell: Body
) -> tuple[Any, Any]:
    """Azimuth and length of the rhumb lines between two points."""
    xp = m.xp
    valid = p.valid & q.valid
    chi = (q.lat - p.lat) * _DEG2RAD
    lam = longitudes_apart(xp, p.lon, q.lon, p.near, q.near, m.zero) * _DEG2RAD
    scale: Any = ell.rq
    if not ell.is_sphere:
        at = _differences(m, chi, (p.y, p.x, p.double), (q.y, q.x, q.double))
        conformal = _quotient(ell.c_chi_phi, at)
        chi = chi * conformal
        if length:
            scale = ell.rq * _quotient(ell.c_mu_phi, at) / conformal
    mean = _mean_cosine(m, p.cosine, q.cosine, chi)

    azi = s12 = None
    if course:
        # Points at the same pole lie on a parallel, like all others of the same latitude
        east = lam * xp.maximum(mean, m.one * m.tiny)
        same = (east == 0.0) & (chi == 0.0)
        azi = azimuth(xp, xp.where(same, m.zero, east), xp.where(same, m.one, chi), m.zero, m.turn)
        azi = xp.where(valid, azi, m.nan)
    if length:
        east = lam * mean
        square = chi * chi + east * east
        same = square == 0.0
        s12 = scale * xp.where(same, m.zero, xp.sqrt(xp.where(same, m.one, square)))
        s12 = xp.where(valid, s12, m.nan)
    return azi, s12


def _between(
    lat1: Any, lon1: Any, lat2: Any, lon2: Any, *, course: bool, length: bool, ell: Body
) -> tuple[Any, Any]:
    xp, dtype, device, points = resolve(lat1, lon1, lat2, lon2)

    def solve(points: Any) -> tuple[Any, Any]:
        m = _numbers(xp, dtype, device)
        la1, lo1, la2, lo2 = points
        # Before the arrays are broadcast to a common shape, this is less work
        p, q = _points(m, la1, lo1, ell), _points(m, la2, lo2, ell)
        return _solve(m, p, q, course=course, length=length, ell=ell)

    if is_tensor(points[0]):
        return rhumb_lines(points, ell, course, length, solve)
    return solve(points)


def rhumb_inverse_array_api(
    lat1: Any, lon1: Any, lat2: Any, lon2: Any, *, ell: Body = WGS84
) -> tuple[Any, Any]:
    """Azimuth and length of the rhumb lines between two points."""
    return _between(lat1, lon1, lat2, lon2, course=True, length=True, ell=ell)


def rhumb_distance_array_api(
    lat1: Any, lon1: Any, lat2: Any, lon2: Any, *, ell: Body = WGS84
) -> Any:
    """Length of the rhumb lines between two points."""
    _, s12 = _between(lat1, lon1, lat2, lon2, course=False, length=True, ell=ell)
    return s12


def rhumb_azimuth_array_api(
    lat1: Any, lon1: Any, lat2: Any, lon2: Any, *, ell: Body = WGS84
) -> Any:
    """Azimuth of the rhumb lines between two points."""
    azi, _ = _between(lat1, lon1, lat2, lon2, course=True, length=False, ell=ell)
    return azi


def rhumb_direct_array_api(
    lat1: Any, lon1: Any, azi: Any, s12: Any, *, ell: Body = WGS84
) -> tuple[Any, Any]:
    """End points of the rhumb lines from given points with given azimuths and lengths."""
    xp, dtype, device, lines = resolve(lat1, lon1, azi, s12)

    def solve(lines: Any) -> tuple[Any, Any]:
        la1, lo1, az, dist = lines
        return _ends(_numbers(xp, dtype, device), la1, lo1, az, dist, ell)

    if is_tensor(lines[0]):
        ends: tuple[Any, Any] = rhumb_ends(lines, ell, solve)
        return ends
    return solve(lines)


def _ends(m: _Numbers, la1: Any, lo1: Any, az: Any, dist: Any, ell: Body) -> tuple[Any, Any]:
    xp, zero, one = m.xp, m.zero, m.one
    start = (xp.abs(la1) <= 90.0) & xp.isfinite(lo1)
    straight, far = xp.isfinite(az), xp.isfinite(dist)
    la1, lo1 = xp.where(start, la1, zero), xp.where(start, lo1, zero)
    side, along = sine_cosine(xp, xp.where(straight, az, zero), zero)
    way = xp.where(far, dist, zero) / ell.rq

    # Rectifying latitudes
    y1, x1 = latitude_sine_cosine(xp, la1)
    if not ell.is_sphere:
        sin, cos = _turn(ell.c_mu_phi, _double(y1, x1))
        y1, x1 = y1 * cos + x1 * sin, x1 * cos - y1 * sin
    mu = way * along
    margin = 4.0 * m.eps
    to_north, to_south = xp.atan2(x1, y1), xp.atan2(x1, -y1)
    beyond = (mu > to_north + margin) | (-mu > to_south + margin)
    mu = xp.where(beyond, zero, mu)
    north, south = (mu >= to_north - margin) & (mu > 0.0), (-mu >= to_south - margin) & (mu < 0.0)
    sin, cos = xp.sin(mu), xp.cos(mu)
    y2, x2 = y1 * cos + x1 * sin, xp.maximum(x1 * cos - y1 * sin, zero)
    unit = 1.5 - 0.5 * (x2 * x2 + y2 * y2)
    y2 = xp.where(north, one, xp.where(south, -one, y2 * unit))
    x2 = xp.where(north | south, zero, x2 * unit)

    # The latitude, and the cosines of the conformal latitudes
    chi, up, conformal = mu, mu, one
    if not ell.is_sphere:
        double1, double2 = _double(y1, x1), _double(y2, x2)
        at = _differences(m, mu, (y1, x1, double1), (y2, x2, double2))
        up, conformal = mu * _quotient(ell.c_phi_mu, at), _quotient(ell.c_chi_mu, at)
        chi = mu * conformal
        (sin1, cos1), (sin2, cos2) = (_turn(ell.c_chi_mu, d) for d in (double1, double2))
        x1, x2 = x1 * cos1 - y1 * sin1, x2 * cos2 - y2 * sin2
    lat2 = la1 + up * _RAD2DEG
    lat2 = xp.where(north, 90.0 * one, xp.where(south, -90.0 * one, lat2))

    # A line to a pole circles it infinitely often, except for meridians
    mean = _mean_cosine(m, x1, x2, chi)
    pole = mean == 0.0
    lam = way * side * conformal / xp.where(pole, one, mean)
    lon2 = longitude(xp, lo1, xp.where(pole, zero, lam) * _RAD2DEG, zero, m.turn)
    lon2 = xp.where(pole & (side != 0.0) & (way != 0.0), m.nan, lon2)

    known = start & straight & far & ~beyond
    return xp.where(known, lat2, m.nan), xp.where(known, lon2, m.nan)


def _columns(points: Any, name: str) -> None:
    if points.ndim != 2 or points.shape[1] != 2:
        shape = tuple(points.shape)
        raise ValueError(f"{name} must have shape (N, 2) of (lat, lon) pairs, got {shape}.")


def _same_length(lats: Any, lons: Any) -> int:
    if lats.ndim != 1 or lons.ndim != 1 or lats.shape != lons.shape:
        raise ValueError(
            f"lats and lons must be 1-D arrays of equal length, got shapes {tuple(lats.shape)} "
            f"and {tuple(lons.shape)}."
        )
    return int(lats.shape[0])


def rhumb_cdist_array_api(pts1: Any, pts2: Any, *, ell: Body = WGS84) -> Any:
    """Matrix of the lengths of all rhumb lines between two sets of points."""
    xp, dtype, device, (p1, p2) = resolve(pts1, pts2)
    _columns(p1, "pts1")
    _columns(p2, "pts2")
    if p1.shape[0] == 0 or p2.shape[0] == 0:
        return empty(xp, (p1.shape[0], p2.shape[0]), dtype, device)
    return rhumb_distance_array_api(
        p1[:, 0:1], p1[:, 1:2], p2[:, 0][None, :], p2[:, 1][None, :], ell=ell
    )


def _legs(
    xp: Any, dtype: Any, device: Any, lat: Any, lon: Any, first: Any, second: Any, *, ell: Body
) -> Any:
    """Lengths of the rhumb lines between the vertices ``first`` and ``second``."""
    if is_tensor(lat) and shares_memory(lat, lon):
        ends = lat[first], lon[first], lat[second], lon[second]
        return rhumb_distance_array_api(*ends, ell=ell)
    m = _numbers(xp, dtype, device)
    vertices = _points(m, lat, lon, ell)
    p, q = vertices.at(first), vertices.at(second)
    return _solve(m, p, q, course=False, length=True, ell=ell)[1]


def rhumb_pdist_array_api(pts: Any, *, condensed: bool = False, ell: Body = WGS84) -> Any:
    """Lengths of the rhumb lines between all points of a set, as a matrix or its upper half."""
    xp, dtype, device, (p,) = resolve(pts)
    _columns(p, "pts")
    n = p.shape[0]
    if not condensed:
        return rhumb_cdist_array_api(p, p, ell=ell)
    if n <= 1:
        return empty(xp, (0,), dtype, device)
    rows, columns = (indices(xp, index, device) for index in np.triu_indices(n, k=1))
    return _legs(xp, dtype, device, p[:, 0], p[:, 1], rows, columns, ell=ell)


def rhumb_leg_lengths_array_api(lats: Any, lons: Any, *, ell: Body = WGS84) -> Any:
    """Lengths of the legs of a path."""
    xp, dtype, device, (la, lo) = resolve(lats, lons)
    n = _same_length(la, lo)
    if n <= 1:
        return empty(xp, (0,), dtype, device)
    return _legs(xp, dtype, device, la, lo, slice(0, n - 1), slice(1, n), ell=ell)


def rhumb_path_length_array_api(lats: Any, lons: Any, *, ell: Body = WGS84) -> Any:
    """Length of a path, as an array without dimensions."""
    xp, dtype, device, (la, lo) = resolve(lats, lons)
    if _same_length(la, lo) <= 1:
        return array(xp, 0.0, dtype, device)
    return xp.sum(rhumb_leg_lengths_array_api(la, lo, ell=ell))


def check_intermediate(n_points: Any, ends: tuple[bool, bool]) -> int:
    """The number of points on a line between two others."""
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)):
        raise ValueError(f"n_points must be an int >= 0, got {n_points!r}.")
    if n_points < 0:
        raise ValueError(f"n_points must be >= 0, got {n_points!r}.")
    if n_points == 1 and all(ends):
        raise ValueError("n_points must be >= 2 when both include_start and include_end are True.")
    return int(n_points)


def with_ends(
    m: Any,
    device: Any,
    points: tuple[Any, Any, Any, Any],
    ends: tuple[bool, bool],
    found: tuple[Any, Any],
) -> tuple[Any, Any]:
    """The points ``found`` on a line, with the given points at its ends."""
    xp = m.xp
    lats, lons = found
    la1, lo1, la2, lo2 = points
    index, last = count_to(xp, lats.shape[0], device), lats.shape[0] - 1
    valid = (xp.abs(la1) <= 90.0) & (xp.abs(la2) <= 90.0) & xp.isfinite(lo1) & xp.isfinite(lo2)
    for wanted, place, lat, lon in ((ends[0], 0, la1, lo1), (ends[1], last, la2, lo2)):
        if wanted:
            lon = longitude(xp, xp.where(valid, lon, m.zero), m.zero, m.zero, m.turn)
            here = index == place
            lats = xp.where(here, xp.where(valid, lat, m.nan), lats)
            lons = xp.where(here, xp.where(valid, lon, m.nan), lons)
    return lats, lons


def rhumb_intermediate_array_api(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    *,
    n_points: int,
    include_start: bool = True,
    include_end: bool = True,
    ell: Body = WGS84,
) -> tuple[Any, Any]:
    """Points at equal distances on the rhumb line between two points."""
    xp, dtype, device, points = resolve(lat1, lon1, lat2, lon2)
    ends = bool(include_start), bool(include_end)
    n = check_intermediate(n_points, ends)
    if n == 0:
        return empty(xp, (0,), dtype, device), empty(xp, (0,), dtype, device)
    la1, lo1, la2, lo2 = points
    azi, s12 = rhumb_inverse_array_api(la1, lo1, la2, lo2, ell=ell)
    before, behind = 1 - ends[0], 1 - ends[1]
    parts = n + before + behind - 1
    share = spaced(xp, before / parts, (parts - behind) / parts, n, dtype, device)
    found = rhumb_direct_array_api(la1, lo1, azi, s12 * share, ell=ell)
    return with_ends(_numbers(xp, dtype, device), device, (la1, lo1, la2, lo2), ends, found)


__all__ = [
    "rhumb_azimuth_array_api",
    "rhumb_cdist_array_api",
    "rhumb_direct_array_api",
    "rhumb_distance_array_api",
    "rhumb_intermediate_array_api",
    "rhumb_inverse_array_api",
    "rhumb_leg_lengths_array_api",
    "rhumb_path_length_array_api",
    "rhumb_pdist_array_api",
]
