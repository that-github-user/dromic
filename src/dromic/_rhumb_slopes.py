"""Slopes of rhumb lines: how azimuths, lengths, and end points change with the given numbers.

All slopes are closed formulas (``docs/derivation.md``, Section 5.6). Let ``psi`` and ``lambda`` be
the differences of the isometric latitudes and of the longitudes of two points. In Mercator's map of
a sphere with radius 1, the line between them is straight and has the length
``L = sqrt(psi^2 + lambda^2)``. On the ellipsoid, it is ``R`` times as long. This mean radius ``R``
lies between the radii ``r1`` and ``r2`` of the parallels through both points. All slopes follow
from these radii, and from the quotients

    D1 = (R - r1) / psi,    D2 = (r2 - R) / psi.

Both are smooth functions of the latitudes, and :func:`_radii` computes them without the loss of
digits of a small difference. Parallels, meridians, and the equator are therefore no special cases.
Slopes that do not exist are zero, and so are those for invalid numbers.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np

from dromic._arrays import (
    latitude_sine_cosine,
    longitudes_apart,
    near_sine_cosine,
    reduced,
)
from dromic._ellipsoid import _active_ellipsoid_bundle
from dromic._pool import run_in_pool
from dromic._rhumb_array_api import (
    _NUMPY,
    WGS84,
    Body,
    _differences,
    _double,
    _excess,
    _turn,
)
from dromic._rhumb_numpy import (
    _CHUNK_SIZE,
    _effective_rhumb_workers,
    _tile_aligned_ranges,
    rhumb_azimuth_ellipsoid_numpy,
    rhumb_direct_ellipsoid_numpy,
    rhumb_distance_ellipsoid_numpy,
    rhumb_inverse_ellipsoid_numpy,
)
from dromic._types import FloatArray

_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_ZERO: FloatArray = _NUMPY.zero

_COTANGENT: tuple[float, ...] = (
    1 / 3,
    1 / 45,
    2 / 945,
    1 / 4725,
    2 / 93555,
    1382 / 638512875,
    4 / 18243225,
    3617 / 162820783125,
    87734 / 38979295480125,
    349222 / 1531329465290625,
)
"""Coefficients of ``(1 - x / tan(x)) / x^2`` as a polynomial of ``x^2``."""
_HYPERBOLIC_SINE: tuple[float, ...] = tuple(1 / math.factorial(2 * k + 3) for k in range(9))
"""The same for ``(sinh(x) / x - 1) / x^2``."""
_SHORT: float = 0.02
"""Differences of the latitudes in radians below which series take the place of divided
differences."""
_NEARLY_NOTHING: float = 1e-280
"""Squares of lengths in Mercator's map up to which points are coincident."""

_Pair = tuple[Any, Any]


class _Band(NamedTuple):
    """The latitudes of both ends of a rhumb line, as sines and cosines, and their differences."""

    phi: tuple[_Pair, _Pair]
    """Geographic latitudes."""
    chi: tuple[_Pair, _Pair]
    """Conformal latitudes."""
    chi12: Any
    psi12: Any
    """Difference of the isometric latitudes."""
    sinh_psi12: Any
    excess: Any
    """Difference of the rectifying latitudes over that of the conformal ones, minus 1."""


def _band(phi: Any, chi: Any, chi12: Any, excess: Any) -> _Band:
    (_, x1), (_, x2) = chi
    sinh_psi12 = np.tan(0.5 * chi12) * (x1 + x2) / (x1 * x2)
    return _Band(phi, chi, chi12, np.arcsinh(sinh_psi12), sinh_psi12, excess)


def _near(x: Any) -> Any:
    """Finite angles without full turns, from -180 to 180 and without rounding errors."""
    size = np.max(np.abs(x))
    if size <= 180.0:
        return x
    return x - 360.0 * np.round(x / 360.0) if size <= 1e12 else reduced(np, x, _ZERO)


def _converted(c: Any, y: Any, x: Any) -> _Pair:
    """Sine and cosine of another latitude from those of a given one."""
    sin, cos = _turn(c, _double(y, x))
    return y * cos + x * sin, x * cos - y * sin


def _polynomial(c: tuple[float, ...], x: Any) -> Any:
    y: Any = c[-1]
    for value in reversed(c[:-1]):
        y = y * x + value
    return y


def _stretch(c: Any, y: Any, x: Any) -> Any:
    """Slope of the rectifying latitude for the conformal one, minus 1."""
    u = 2.0 * (x - y) * (x + y)
    b0: Any = 0.0
    b1: Any = 0.0
    for k in range(6, 0, -1):
        b0, b1 = u * b0 - b1 + 2 * k * c[k - 1], b0
    return 0.5 * u * b0 - b1


def _radii(band: _Band, ell: Body) -> tuple[Any, _Pair, _Pair]:
    """Mean radius of the line, the quotients ``D1`` and ``D2``, and the radii of both parallels.

    The radius of the rectifying sphere is the unit.
    """
    (y1, x1), (y2, x2) = band.chi
    chi, psi = band.chi12, band.psi12
    total = x1 + x2
    harmonic = 2.0 * x1 * x2 / total

    # sinh(psi) / psi, the mean cosine q = chi / psi, and (q - harmonic) / psi
    near = np.abs(psi) < 1.0
    p2, h2 = psi * psi, 0.25 * chi * chi
    a, b = _polynomial(_COTANGENT, h2), _polynomial(_HYPERBOLIC_SINE, p2)
    grow = 1.0 + b * p2
    q = harmonic * grow * (1.0 - a * h2)
    bulge = harmonic * psi * (b - a * (0.25 * q * q) * grow)
    if not near.all():
        mean = chi / psi
        grow = np.where(near, grow, band.sinh_psi12 / psi)
        q = np.where(near, q, mean)
        bulge = np.where(near, bulge, (mean - harmonic) / psi)
    both = 0.5 * harmonic * grow * (y1 + y2) / total
    growth1, growth2 = bulge - x1 * both, -x2 * both - bulge
    if ell.is_sphere:
        return q, (growth1, growth2), (x1, x2)

    c = ell.c_mu_chi
    p, p1, p2 = band.excess, _stretch(c, y1, x1), _stretch(c, y2, x2)
    # (p1 - p2) / chi12 and (2 p - p1 - p2) / chi12
    turn, arch = (p1 - p2) / chi, ((p - p1) + (p - p2)) / chi
    short = np.abs(chi) < _SHORT
    if short.any():
        ends = (y1[short], x1[short]), (y2[short], x2[short])
        turn[short], arch[short] = _short_differences(c, *ends, chi[short])
    half = 0.5 * q * q
    growth1 = (1.0 + p1) * growth1 + half * (arch - turn)
    growth2 = (1.0 + p2) * growth2 - half * (arch + turn)
    return (1.0 + p) * q, (growth1, growth2), ((1.0 + p1) * x1, (1.0 + p2) * x2)


def _short_differences(c: Any, first: _Pair, second: _Pair, chi12: Any) -> _Pair:
    """The quotients ``turn`` and ``arch`` in :func:`_radii` for nearly equal latitudes."""
    (y1, x1), (y2, x2) = first, second
    sin, cos = y1 * x2 + x1 * y2, x1 * x2 - y1 * y2
    u, x = 2.0 * cos, chi12 * chi12
    a0: Any = 0.0
    a1: Any = 0.0
    b0: Any = 0.0
    b1: Any = 0.0
    for k in range(6, 0, -1):
        t, w = k * k * x, 4.0 * k * k * c[k - 1]
        a0, a1 = u * a0 - a1 + w * (1.0 - t / 6.0 * (1.0 - t / 20.0)), a0
        b0, b1 = u * b0 - b1 + w * k / 3.0 * (1.0 - t / 10.0 * (1.0 - t / 28.0)), b0
    return sin * a0, chi12 * (0.5 * u * b0 - b1)


def _rates(band: _Band, e2: float) -> _Pair:
    """Slopes of the isometric latitudes for the geographic ones."""
    first, second = ((1.0 - e2) / ((1.0 - e2 * y * y) * x) for y, x in band.phi)
    return first, second


def _meridian(y: Any, ell: Body) -> Any:
    """Slope of the rectifying latitude for the geographic one, from the sine of the latter."""
    w2 = 1.0 - ell.e2 * y * y
    return ell.a * (1.0 - ell.e2) / (ell.rq * w2 * np.sqrt(w2))


# --------------------------------------------------------------------------------------------------
# Lines between points
# --------------------------------------------------------------------------------------------------


def _pair_slopes(
    x: Sequence[FloatArray], azimuths: bool, lengths: bool, ell: Body
) -> list[FloatArray]:
    """Slopes of the lengths and of the azimuths for ``lat1``, ``lat2``, and ``lon2``."""
    lat1, lon1, lat2, lon2 = x
    valid = (np.abs(lat1) <= 90.0) & (np.abs(lat2) <= 90.0)
    valid &= np.isfinite(lon1) & np.isfinite(lon2)
    inside = valid & (np.abs(lat1) < 90.0) & (np.abs(lat2) < 90.0)
    if not inside.all():
        lat1, lon1, lat2, lon2 = (np.where(inside, v, 0.0) for v in (lat1, lon1, lat2, lon2))
    lam = longitudes_apart(np, lon1, lon2, _near(lon1), _near(lon2), _ZERO) * _DEG2RAD
    phi12 = (lat2 - lat1) * _DEG2RAD
    phi = latitude_sine_cosine(np, lat1), latitude_sine_cosine(np, lat2)
    (y1, x1), (y2, x2) = phi
    chi12, excess, chi = phi12, 0.0, phi
    if not ell.is_sphere:
        at = _differences(_NUMPY, phi12, (y1, x1, _double(y1, x1)), (y2, x2, _double(y2, x2)))
        to_chi = _excess(ell.c_chi_phi, at)
        chi12 = phi12 * (1.0 + to_chi)
        if lengths:
            excess = (_excess(ell.c_mu_phi, at) - to_chi) / (1.0 + to_chi)
        chi = _converted(ell.c_chi_phi, y1, x1), _converted(ell.c_chi_phi, y2, x2)
    band = _band(phi, chi, chi12, excess)
    k1, k2 = _rates(band, ell.e2)
    psi = band.psi12
    square = lam * lam + psi * psi
    apart = square > _NEARLY_NOTHING
    inverse = np.where(apart, 1.0 / np.sqrt(np.where(apart, square, 1.0)), 0.0)

    found = []
    if lengths:
        mean, (d1, d2), (r1, r2) = _radii(band, ell)
        scale, lam2 = inverse * (ell.rq * _DEG2RAD), lam * lam
        found += [
            k1 * (lam2 * d1 - r1 * psi) * scale,
            k2 * (lam2 * d2 + r2 * psi) * scale,
            mean * lam * scale,
        ]
    if azimuths:
        sin, cos = lam * inverse, psi * inverse
        found += [k1 * sin * inverse, -k2 * sin * inverse, cos * inverse]
    if not inside.all():
        found = [np.where(inside, v, 0.0) for v in found]
        if lengths:
            # All lines to a pole are meridians
            lat1, _, lat2, _ = x
            north = np.where(valid & ~inside, np.sign(lat2 - lat1), 0.0) * (ell.rq * _DEG2RAD)
            for k, side, lat in ((0, -1.0, lat1), (1, 1.0, lat2)):
                y, _ = latitude_sine_cosine(np, np.where(valid, lat, 0.0))
                found[k] = np.where(inside, found[k], side * north * _meridian(y, ell))
    return found


# --------------------------------------------------------------------------------------------------
# End points
# --------------------------------------------------------------------------------------------------


def _band_from(lat: FloatArray, mu12: FloatArray, ell: Body) -> _Band:
    """The latitudes of a line that starts at the latitude ``lat``, for a difference ``mu12`` of the
    rectifying latitudes."""
    y0, x0 = latitude_sine_cosine(np, lat)
    y1, x1 = (y0, x0) if ell.is_sphere else _converted(ell.c_mu_phi, y0, x0)
    s, c = np.sin(mu12), np.cos(mu12)
    y2, x2 = y1 * c + x1 * s, x1 * c - y1 * s
    if ell.is_sphere:
        ends = (y1, x1), (y2, x2)
        return _band(ends, ends, mu12, 0.0)
    at = _differences(_NUMPY, mu12, (y1, x1, _double(y1, x1)), (y2, x2, _double(y2, x2)))
    to_chi = _excess(ell.c_chi_mu, at)
    chi = _converted(ell.c_chi_mu, y1, x1), _converted(ell.c_chi_mu, y2, x2)
    phi = (y0, x0), _converted(ell.c_phi_mu, y2, x2)
    return _band(phi, chi, mu12 * (1.0 + to_chi), -to_chi / (1.0 + to_chi))


def _end_slopes(x: Sequence[FloatArray], lat2: FloatArray, ell: Body) -> list[FloatArray]:
    """Slopes of the latitudes ``lat2`` and of the longitudes of end points.

    They are those for ``lat1``, the azimuth, and the length.
    """
    lat1, _, azi, s12 = x
    # The latitude does not grow beyond that of a pole
    valid = (np.abs(lat2) < 90.0) | (lat1 == lat2)
    inside = valid & (np.abs(lat1) < 90.0)
    lat, azi, s12 = (np.where(valid, v, 0.0) for v in (lat1, azi, s12))
    sin, cos = near_sine_cosine(np, _near(azi))
    way = s12 / ell.rq
    band = _band_from(np.where(inside, lat, 0.0), np.where(inside, way * cos, 0.0), ell)
    k1, k2 = _rates(band, ell.e2)
    mean, (d1, d2), (r1, r2) = _radii(band, ell)
    m1, m2 = k1 * r1, k2 * r2
    side, along = way * sin, d2 / r2
    lam, per_meter = side / mean, _RAD2DEG / ell.rq
    lons = [
        -lam * k1 * (d1 + d2) / r2,
        band.psi12 + lam * lam * along,
        sin / r2 * per_meter,
    ]
    if not inside.all():
        # A line winds around a pole infinitely often. Only the latitude has slopes there.
        lons = [np.where(inside, v, 0.0) for v in lons]
        first, _ = latitude_sine_cosine(np, lat)
        second, _ = latitude_sine_cosine(np, np.where(valid, lat2, 0.0))
        m1 = np.where(inside, m1, _meridian(first, ell))
        m2 = np.where(inside, m2, _meridian(second, ell))
    lats = [m1 / m2, -side / m2, cos / m2 * per_meter]
    if not valid.all():
        lats = [np.where(valid, v, 0.0) for v in lats]
    return lats + lons


# --------------------------------------------------------------------------------------------------
# Lists
# --------------------------------------------------------------------------------------------------


def _in_tiles(
    function: Callable[[list[FloatArray]], list[FloatArray]],
    count: int,
    values: Sequence[FloatArray],
    threads: int | None,
) -> list[FloatArray]:
    """The ``count`` results of a function for parts of its arguments, put together."""
    shape = np.broadcast_shapes(*(v.shape for v in values))
    results = [np.empty(shape) for _ in range(count)]
    columns = [v.reshape(-1) for v in results]
    given = [np.broadcast_to(v, shape).reshape(-1) for v in values]
    n = given[0].size

    def solve(bounds: tuple[int, int]) -> None:
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for start in range(*bounds, _CHUNK_SIZE):
                part = slice(start, min(start + _CHUNK_SIZE, bounds[1]))
                found = function([v[part].astype(np.float64, copy=False) for v in given])
                for column, result in zip(columns, found, strict=True):
                    column[part] = result

    workers = _effective_rhumb_workers(threads, n)
    if workers > 1:
        run_in_pool(solve, _tile_aligned_ranges(n, workers, _CHUNK_SIZE))
    elif n > 0:
        solve((0, n))
    return results


def _options(ell: Body, threads: int | None, *names: str) -> dict[str, Any]:
    """The arguments of the functions for all ellipsoids."""
    given = {"a_rad": ell.a, "e2": ell.e2, "rq": ell.rq, "is_sphere": ell.is_sphere}
    return given | {"threads": threads} | {name: getattr(ell, name) for name in names}


def rhumb_slopes_numpy(
    lat1: FloatArray,
    lon1: FloatArray,
    lat2: FloatArray,
    lon2: FloatArray,
    *,
    azimuths: bool,
    lengths: bool,
    ell: Body = WGS84,
    threads: int | None = None,
) -> tuple[FloatArray, ...]:
    """Azimuths, lengths, or both of rhumb lines, the slopes of the lengths per degree of ``lat1``,
    ``lat2``, and ``lon2``, and those of the azimuths.

    The slope for ``lon1`` is the opposite of that for ``lon2``.
    """
    x = lat1, lon1, lat2, lon2
    options = _options(ell, threads, "c_chi_phi", "c_mu_phi")
    values: tuple[FloatArray, ...]
    if azimuths and lengths:
        values = rhumb_inverse_ellipsoid_numpy(*x, **options)
    elif azimuths:
        values = (rhumb_azimuth_ellipsoid_numpy(*x, **options),)
    else:
        values = (rhumb_distance_ellipsoid_numpy(*x, **options),)
    slopes = _in_tiles(
        lambda x: _pair_slopes(x, azimuths, lengths, ell), 3 * len(values), x, threads
    )
    return (*values, *slopes)


def rhumb_direct_slopes_numpy(
    lat1: FloatArray,
    lon1: FloatArray,
    azi: FloatArray,
    s12: FloatArray,
    *,
    ell: Body = WGS84,
    threads: int | None = None,
) -> tuple[FloatArray, ...]:
    """End points of rhumb lines, and the slopes of their latitudes and of their longitudes, each
    for ``lat1``, the azimuth (both per degree), and the length (in degrees per meter).
    """
    x = lat1, lon1, azi, s12
    options = _options(ell, threads, "c_mu_phi", "c_phi_mu", "c_chi_mu")
    lat2, lon2 = rhumb_direct_ellipsoid_numpy(*x, **options)
    slopes = _in_tiles(lambda x: _end_slopes(x[:4], x[4], ell), 6, (*x, lat2), threads)
    return (lat2, lon2, *slopes)


# --------------------------------------------------------------------------------------------------
# The active engine
# --------------------------------------------------------------------------------------------------


def _packed(ell: Body) -> FloatArray | None:
    """The ellipsoid as the Rust engine takes it."""
    if ell == WGS84:
        return None
    a, f, e2, rq, is_sphere, *series, _ = ell
    return np.array([a, f, e2, rq, float(is_sphere), *(c for cs in series for c in cs)])


def rhumb_slopes(
    lat1: FloatArray,
    lon1: FloatArray,
    lat2: FloatArray,
    lon2: FloatArray,
    *,
    azimuths: bool,
    lengths: bool,
    ell: Body = WGS84,
) -> tuple[FloatArray, ...]:
    """The results of :func:`rhumb_slopes_numpy` from the active engine."""
    x, bundle = (lat1, lon1, lat2, lon2), _active_ellipsoid_bundle()
    if bundle.slopes is None:
        return rhumb_slopes_numpy(*x, azimuths=azimuths, lengths=lengths, ell=ell)
    found: tuple[FloatArray, ...] = bundle.slopes(
        *x, azimuths, lengths, _packed(ell), None, bundle.parallel, bundle.parallel_threshold
    )
    return found


def rhumb_direct_slopes(
    lat1: FloatArray, lon1: FloatArray, azi: FloatArray, s12: FloatArray, *, ell: Body = WGS84
) -> tuple[FloatArray, ...]:
    """The results of :func:`rhumb_direct_slopes_numpy` from the active engine."""
    x, bundle = (lat1, lon1, azi, s12), _active_ellipsoid_bundle()
    if bundle.direct_slopes is None:
        return rhumb_direct_slopes_numpy(*x, ell=ell)
    found: tuple[FloatArray, ...] = bundle.direct_slopes(
        *x, _packed(ell), None, bundle.parallel, bundle.parallel_threshold
    )
    return found
