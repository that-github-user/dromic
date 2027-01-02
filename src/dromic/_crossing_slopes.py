"""Slopes of crossings: how the crossing of a geodesic and a rhumb line moves with both lines.

Let ``theta`` be the angle at the crossing, from the first line to the second one. If the first line
moves across itself there by a small distance ``w``, to its right, the crossing moves by
``w / sin(theta)`` along the second line. If the second line moves by ``w`` across itself, the
crossing moves by ``-w / sin(theta)`` along the first one. The reduced length and the scale of a
geodesic tell how far it moves across itself, and lengths in Mercator's map tell this for a rhumb
line (``docs/derivation.md``, Section 6.3.10).

All slopes are closed formulas. They do not depend on the way in which the crossing was found.
Slopes that do not exist are zero, and so are those of missing crossings.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from dromic._arrays import near_sine_cosine
from dromic._geodesic_numpy import (
    _AT_POLE,
    GeodesicEllipsoidParams,
    _Course,
    _direct_tile,
    _spread,
    make_geodesic_ellipsoid_params,
)
from dromic._rhumb_array_api import WGS84, Body
from dromic._rhumb_slopes import (
    _DEG2RAD,
    _band_from,
    _in_tiles,
    _meridian,
    _near,
    _radii,
    _rates,
)
from dromic._types import FloatArray

CROSSING_SLOPES: int = 21
"""The number of slopes of a crossing.

The latitude and the longitude of the crossing, the length of the geodesic, and that of the rhumb
line have five slopes each. They are those for the latitude, the longitude, and the azimuth of the
geodesic, and for the latitude and the azimuth of the rhumb line. A change of the longitude of the
rhumb line has the opposite effect of the same change for the geodesic, except for the longitude of
the crossing. The last number is the opposite of its slope.
"""

_Three = tuple[Any, Any, Any]


class _Line(NamedTuple):
    """One of two lines at their crossing. Lengths are in units of the equatorial radius."""

    course: tuple[Any, Any]
    """Sine and cosine of the azimuth."""
    shift: _Three
    """How far the line moves across itself, to its right, per radian of the latitude, the
    longitude, and the azimuth at its start."""
    stretch: _Three
    """How the length of the line changes at the same time, if the crossing only moves across it."""


def _geodesic(way: _Course, ell: GeodesicEllipsoidParams) -> tuple[_Line, tuple[Any, Any]]:
    """A geodesic, and the inverse radii of the meridian and of the parallel at the crossing."""
    (salp1, calp1), (salp0, calp0) = way.azi1, way.azi0
    (sbet1, cbet1), (sbet2, cbet2) = way.beta1, way.beta2
    spread, f1 = _spread(way, ell), ell.f1
    meridian1, meridian2 = (f1 * f1 * (1.0 + ell.ep2 * y * y) ** 1.5 for y in (sbet1, sbet2))
    course = salp0 / cbet2, calp0 * way.sigma2[1] / cbet2
    shift = -spread.scale12 * salp1 * meridian1, cbet2 * course[1], f1 * spread.length
    stretch = -calp1 * meridian1, -salp1 * cbet1, 0.0
    return _Line(course, shift, stretch), (1.0 / meridian2, 1.0 / cbet2)


def _rhumb(
    lat: FloatArray, azi: FloatArray, s12: FloatArray, ell: Body
) -> tuple[_Line, Any, tuple[Any, Any]]:
    """A rhumb line, whether it ends before a pole, and `(sin_phi2, cos_phi2)` at its end."""
    sin, cos = near_sine_cosine(np, _near(azi))
    way = s12 / ell.rq
    mu12 = way * cos
    band = _band_from(lat, mu12, ell)
    k1, _ = _rates(band, ell.e2)
    mean, (d1, d2), (r1, r2) = _radii(band, ell)
    unit = ell.rq / ell.a
    # Length in Mercator's map
    length, radius = way / mean, r2 * unit
    shift = -radius * sin * k1, radius * cos, radius * length
    stretch = (
        ((d1 + d2) * length * sin * sin - r1 * cos) * k1 * unit,
        -radius * sin,
        -d2 * length * length * sin * unit,
    )
    return (
        _Line((sin, cos), shift, stretch),
        (np.abs(mu12) < np.pi) & (band.phi[1][1] > 0.0),
        band.phi[1],
    )


def _meet(first: _Line, second: _Line, radii: tuple[Any, Any], a: float) -> list[FloatArray]:
    """The slopes for two lines, without a rule for lines that touch.

    ``radii`` holds the inverse radii of curvature of the meridian and of the parallel at the
    crossing.
    """
    (s1, c1), (s2, c2) = first.course, second.course
    inverse, cos = 1.0 / (s2 * c1 - c2 * s1), c2 * c1 + s2 * s1
    scale = a * _DEG2RAD
    lats, lons, firsts, seconds = [], [], [], []
    for i in range(3):
        # The first line pushes the crossing along the second one
        way = first.shift[i] * inverse
        lats.append(way * c2 * radii[0])
        lons.append(way * s2 * radii[1])
        firsts.append((way * cos + first.stretch[i]) * scale)
        seconds.append(way * scale)
    for i in (0, 2):
        # The second line pushes it along the first one
        way = -second.shift[i] * inverse
        lats.append(way * c1 * radii[0])
        lons.append(way * s1 * radii[1])
        firsts.append(way * scale)
        seconds.append((way * cos + second.stretch[i]) * scale)
    return [*lats, *lons, *firsts, *seconds, s1 * c2 * inverse]


def _slopes(x: Sequence[FloatArray], geod: GeodesicEllipsoidParams, ell: Body) -> list[FloatArray]:
    lat_g, azi_g, s_g, lat_r, azi_r, s_r = x
    ends = (np.empty_like(lat_g) for _ in range(3))
    way = _direct_tile(lat_g, np.zeros_like(lat_g), azi_g, s_g, geod, *ends)
    known = way.valid & np.isfinite(azi_r) & np.isfinite(s_r) & (np.abs(lat_r) <= 90.0)
    known &= way.beta2[1] >= _AT_POLE
    # A rhumb line that starts at a pole is a meridian, and only its longitude and its length have
    # slopes. It leads the crossing like the same meridian from another start.
    inside = known & (np.abs(lat_r) < 90.0)
    rhumb, ends_before, _ = _rhumb(
        np.where(inside, lat_r, 0.0), np.where(known, azi_r, 0.0), np.where(inside, s_r, 0.0), ell
    )
    geodesic, radii = _geodesic(way, geod)
    found = _meet(geodesic, rhumb, radii, ell.a)
    if not inside.all():
        for i in (3, 4, 8, 9, 13, 14, 18, 19):
            found[i] = np.where(inside, found[i], 0.0)
        pole = ell.rq * _DEG2RAD * _meridian(1.0, ell) * rhumb.course[1]
        found[18] = np.where(inside, found[18], -pole)
    known &= ends_before & np.isfinite(found[-1])
    return found if known.all() else [np.where(known, v, 0.0) for v in found]


def _geod_geod_slopes(
    x: Sequence[FloatArray], geod: GeodesicEllipsoidParams, ell: Body
) -> list[FloatArray]:
    lat1, azi1, s1, lat2, azi2, s2 = x
    zeros = np.zeros_like(lat1)
    way1 = _direct_tile(lat1, zeros, azi1, s1, geod, *(np.empty_like(lat1) for _ in range(3)))
    way2 = _direct_tile(lat2, zeros, azi2, s2, geod, *(np.empty_like(lat2) for _ in range(3)))
    known = way1.valid & way2.valid & (way1.beta2[1] >= _AT_POLE) & (way2.beta2[1] >= _AT_POLE)
    geod1, radii = _geodesic(way1, geod)
    geod2, _ = _geodesic(way2, geod)
    found = _meet(geod1, geod2, radii, ell.a)
    known &= np.isfinite(found[-1])
    return found if known.all() else [np.where(known, v, 0.0) for v in found]


def _rhumb_rhumb_slopes(x: Sequence[FloatArray], ell: Body) -> list[FloatArray]:
    lat1, azi1, s1, lat2, azi2, s2 = x
    known = (
        np.isfinite(azi1)
        & np.isfinite(s1)
        & (np.abs(lat1) <= 90.0)
        & np.isfinite(azi2)
        & np.isfinite(s2)
        & (np.abs(lat2) <= 90.0)
    )
    in1 = known & (np.abs(lat1) < 90.0)
    in2 = known & (np.abs(lat2) < 90.0)
    r1, ends1, (sp1, cp1) = _rhumb(
        np.where(in1, lat1, 0.0), np.where(known, azi1, 0.0), np.where(in1, s1, 0.0), ell
    )
    r2, ends2, (sp2, cp2) = _rhumb(
        np.where(in2, lat2, 0.0), np.where(known, azi2, 0.0), np.where(in2, s2, 0.0), ell
    )
    sp = np.where(in1, sp1, sp2)
    cp = np.where(in1, cp1, cp2)
    non_polar = cp >= _AT_POLE
    w = 1.0 / np.sqrt(1.0 - ell.e2 * sp * sp)
    meridian2 = (1.0 - ell.e2) * w * w * w
    parallel2 = w * np.where(non_polar, cp, 1.0)
    radii = (1.0 / meridian2, 1.0 / parallel2)
    found = _meet(r1, r2, radii, ell.a)
    if not in1.all():
        for i in (0, 2, 5, 7, 10, 12, 15, 17):
            found[i] = np.where(in1, found[i], 0.0)
        pole1 = ell.rq * _DEG2RAD * _meridian(1.0, ell) * r1.course[1]
        found[10] = np.where(in1, found[10], -pole1)
    if not in2.all():
        for i in (3, 4, 8, 9, 13, 14, 18, 19):
            found[i] = np.where(in2, found[i], 0.0)
        pole2 = ell.rq * _DEG2RAD * _meridian(1.0, ell) * r2.course[1]
        found[18] = np.where(in2, found[18], -pole2)
    known &= ends1 & ends2 & non_polar & np.isfinite(found[-1])
    return found if known.all() else [np.where(known, v, 0.0) for v in found]


def geodesic_rhumb_slopes_numpy(
    lat_g: FloatArray,
    azi_g: FloatArray,
    s_geod: FloatArray,
    lat_r: FloatArray,
    azi_r: FloatArray,
    s_rhumb: FloatArray,
    *,
    ell: Body = WGS84,
    threads: int | None = None,
) -> tuple[FloatArray, ...]:
    """Slopes of the crossings of geodesics and rhumb lines, in the order of `CROSSING_SLOPES`.

    ``s_geod`` and ``s_rhumb`` are the lengths from the starts of the lines to their crossings. They
    may be negative. All slopes are per degree, those of the lengths in meters.
    """
    geod = make_geodesic_ellipsoid_params(ell.a, ell.f)
    lines = [np.asarray(v) for v in (lat_g, azi_g, s_geod, lat_r, azi_r, s_rhumb)]
    return tuple(_in_tiles(lambda x: _slopes(x, geod, ell), CROSSING_SLOPES, lines, threads))


def geodesic_geodesic_slopes_numpy(
    lat1: FloatArray,
    azi1: FloatArray,
    s1: FloatArray,
    lat2: FloatArray,
    azi2: FloatArray,
    s2: FloatArray,
    *,
    ell: Body = WGS84,
    threads: int | None = None,
) -> tuple[FloatArray, ...]:
    """Slopes of the crossings of two geodesics, in the order of `CROSSING_SLOPES`."""
    geod = make_geodesic_ellipsoid_params(ell.a, ell.f)
    lines = [np.asarray(v) for v in (lat1, azi1, s1, lat2, azi2, s2)]
    return tuple(
        _in_tiles(lambda x: _geod_geod_slopes(x, geod, ell), CROSSING_SLOPES, lines, threads)
    )


def rhumb_rhumb_slopes_numpy(
    lat1: FloatArray,
    azi1: FloatArray,
    s1: FloatArray,
    lat2: FloatArray,
    azi2: FloatArray,
    s2: FloatArray,
    *,
    ell: Body = WGS84,
    threads: int | None = None,
) -> tuple[FloatArray, ...]:
    """Slopes of the crossings of two rhumb lines, in the order of `CROSSING_SLOPES`."""
    lines = [np.asarray(v) for v in (lat1, azi1, s1, lat2, azi2, s2)]
    return tuple(_in_tiles(lambda x: _rhumb_rhumb_slopes(x, ell), CROSSING_SLOPES, lines, threads))
