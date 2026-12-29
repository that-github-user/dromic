"""The geodesic between two points from one or two geodesics, without iteration.

Checks ``_inverse_samples`` and the public functions of both backends against results computed in
quadruple precision and against Karney's method on all ellipsoids of the Earth, in special cases,
and for lists of all lengths. The Rust version has the same tests next to its code.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import numpy as np
import pytest

import dromic
from dromic import _geodesic_numpy as karney
from dromic._constants import WGS84_A, WGS84_F
from dromic._inverse_samples import (
    MAX_FLATTENING,
    InverseSeries,
    inverse_samples,
    inverse_series,
    mean_value,
)
from dromic._types import FloatArray

_BACKENDS = ["numpy", *(["rust"] if importlib.util.find_spec("dromic_rs") is not None else [])]


def _series(f: float) -> InverseSeries:
    series = inverse_series(WGS84_A, f)
    assert series is not None
    return series


def _karney(f: float) -> karney.GeodesicEllipsoidParams:
    """Karney's method."""
    return karney.make_geodesic_ellipsoid_params(WGS84_A, f)._replace(inverse=None)


_WGS84 = _series(WGS84_F)

# Results from quadruple precision on WGS84: both points, azi1, azi2, s12, a12, m12, M12, M21, S12
_EXACT = {
    "New York to London": (
        (40.64, -73.78, 51.47, -0.45),
        (51.37923282084673, 107.98534814074004, 5555408.658207163, 49.974247980286314),
        (4880031.852737885, 0.6442918227469142, 0.6446034053246349, 40029334723728.15),
    ),
    "9 millimeters on a parallel": (
        (36.6, -121.9, 36.6, -121.8999999),
        (89.99999997018875, 90.00000002981125, 0.008947576813318571, 8.055182919363837e-08),
        (0.008947576813318571, 1.0, 1.0, 42116.08679331644),
    ),
    "1 meter": (
        (70.0, 25.0, 70.00000634, 25.00001854),
        (45.02732295613762, 45.027340378039156, 1.000755335426136, 8.993481140396025e-06),
        (1.000755335426132, 0.9999999999999878, 0.9999999999999878, 12335613.464992553),
    ),
    "11 kilometers over the date line": (
        (52.0, 179.9999, 51.9, -179.9999),
        (179.92911207190403, 179.92926956660162, 11126.648798374183, 0.10008025605911808),
        (11126.643163840432, 0.9999984808062443, 0.9999984807947095, 111382930.4336542),
    ),
    "equator": (
        (0.0, -20.0, 0.0, 70.0),
        (90.0, 90.0, 10018754.171394622, 90.30276808388788),
        (6356663.562029597, -0.005284275340853734, -0.005284275340853734, 0.0),
    ),
    "meridian": (
        (10.0, 20.0, 70.0, 20.0),
        (0.0, 0.0, 6663125.894535822, 59.970931009466874),
        (5514453.087723739, 0.5007268475682572, 0.502750607755179, 0.0),
    ),
    "nearly antipodal, inside of the astroid (Karney 2013)": (
        (-30.0, 0.0, 29.9, 179.8),
        (161.8905247363272, 18.09073724573928, 19989832.827609528, 179.8949713881555),
        (57277.37689301808, -0.9956576725042569, -1.0043210545406838, -101790744713220.83),
    ),
    "nearly antipodal, outside of the astroid": (
        (0.0, 0.0, 0.5, 179.5),
        (25.671872868291796, 154.3270854699417, 19936288.578965314, 179.44709778088753),
        (115892.37647240955, -0.9999534394571247, -0.9998706251164126, 91000874089108.47),
    ),
    "nearly antipodal, close to the astroid": (
        (0.0, 0.0, 0.5, 179.7),
        (15.55688279349054, 164.44251389085494, 19944127.42075046, 179.48272530252004),
        (119695.00597380538, -0.9999592465612198, -0.9998707542731803, 105380512494532.66),
    ),
    "from one pole nearly to the other one": (
        (-89.95, 10.0, 89.93, -160.0),
        (212.69559240463886, 337.3041170862477, 20001418.11411471, 179.97742230948163),
        (2513.3928757969165, -0.999988020728901, -1.0000076778674076, 88275728470168.27),
    ),
    "around the Antarctic": (
        (-33.9, 151.2, -33.9, -71.3),
        (145.1645206872827, 34.835479312717304, 11292215.569973102, 101.57531121016719),
        (6261325.494763812, -0.19714712834326298, -0.19714712834326298, -78042390212535.48),
    ),
    "one geodesic, next to the boundary": (
        (-45.0, -60.0, 44.0, 90.0),
        (82.16034080836053, 76.87166875865324, 17645637.37247269, 158.92838181415777),
        (2288440.604499347, -0.9321374156912727, -0.9326443500270206, -3738093144161.909),
    ),
    "two geodesics, next to the boundary": (
        (-45.0, -60.0, 44.0, 100.0),
        (87.14942229231843, 79.06267076491085, 18430317.373931196, 165.9912379415397),
        (1541070.5314512155, -0.9693395599034501, -0.9700980097587039, -5715832120959.959),
    ),
}


def _errors(x: Any, exact: Any) -> FloatArray:
    """Differences of all eight results in meters. The azimuths move the other end sideways."""
    x, exact = np.asarray(x, dtype=np.float64), np.asarray(exact, dtype=np.float64)
    d = x - exact
    turn = np.sin(np.radians(d[:2])) * np.maximum(np.abs(exact[4]), 1e-3)
    return np.abs(
        np.stack([*turn, d[2], np.radians(d[3]) * WGS84_A, d[4], *(d[5:7] * 1e7), d[7] * 1e-7])
    )


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("name", _EXACT)
def test_agrees_with_quadruple_precision(name: str, backend: Any) -> None:
    """All results of single pairs and of arrays are correct to nanometers."""
    points, first, second = _EXACT[name]
    limit = 2e-12 + np.where(np.arange(8) < 4, 6e-16 * first[2], 6e-9)
    with dromic.geodesic_backend(backend):
        single = np.array(dromic.geodesic_inverse_full(*points))
        assert np.all(_errors(single, first + second) <= limit)
        many = np.array(dromic.geodesic_inverse_full(*(np.full(40, x) for x in points)))
        assert np.all(_errors(many.T[7], first + second) <= limit)
        for azi1, azi2, s12 in (
            dromic.geodesic_inverse(*points),
            np.array(dromic.geodesic_inverse(*(np.full(40, x) for x in points))).T[7],
        ):
            short = (azi1, azi2, s12, *first[3:], *second)
            assert np.all(_errors(short, first + second) <= limit)
        assert abs(float(dromic.geodesic_distance(*points)) - first[2]) <= limit[2]
    found = inverse_samples(*points, _WGS84)
    assert found is not None
    sin, cos = math.sin(math.radians(first[0])), math.cos(math.radians(first[0]))
    assert abs(found[0] * cos - found[1] * sin) * second[0] <= 1e-15 * first[2]
    assert abs(found[2] - first[2]) <= limit[2]


def _pairs(rng: np.random.Generator, n: int) -> list[tuple[float, float, float, float]]:
    """Points far apart, next to each other, and next to the antipode in turns."""
    pairs = []
    for i in range(n):
        lat1, lon1 = float(rng.uniform(-90.0, 90.0)), float(rng.uniform(-180.0, 180.0))
        u, v = (float(x) for x in rng.uniform(-1.0, 1.0, 2))
        near = (2.0, 0.01, 1e-6)[i // 3 % 3]
        lat2, lon2 = (
            (90.0 * u, 180.0 * v),
            (lat1 + near * u, lon1 + near * v),
            (-lat1 + near * u, lon1 + 180.0 + near * v),
        )[i % 3]
        pairs.append((lat1, lon1, min(max(lat2, -90.0), 90.0), lon2))
    return pairs


@pytest.mark.parametrize("f", [0.0, 1e-9, 1.0 / 400.0, WGS84_F, MAX_FLATTENING])
def test_agrees_with_karney_on_all_ellipsoids_of_the_earth(f: float) -> None:
    """Azimuth and length agree for all distances, up to the antipode."""
    params, series = _karney(f), _series(f)
    for pair in _pairs(np.random.default_rng(20261223), 900):
        found = inverse_samples(*pair, series)
        assert found is not None, pair
        sin1, cos1, s12 = found
        other = karney._gen_inverse_scalar(params, *pair, karney.OUT_ALL)
        sideways = abs(sin1 * other.calp1 - cos1 * other.salp1) * abs(other.m12)
        assert sideways <= 1e-8, pair
        assert abs(s12 - other.s12) <= 2e-8, pair


def test_mirror_images_have_mirror_image_results() -> None:
    """Reflections at the equator and at a meridian change signs only, bit for bit."""
    for lat1, lon1, lat2, lon2 in _pairs(np.random.default_rng(20261223), 600):
        found = inverse_samples(lat1, lon1, lat2, lon2, _WGS84)
        assert found is not None
        sin1, cos1, s12 = found
        assert inverse_samples(-lat1, lon1, -lat2, lon2, _WGS84) == (sin1, -cos1, s12)
        assert inverse_samples(lat1, -lon1, lat2, -lon2, _WGS84) == (-sin1, cos1, s12)


def test_pairs_and_ellipsoids_without_a_result() -> None:
    """Pairs without an azimuth, invalid coordinates, and flattenings beyond the proven range."""
    for pair in (
        (12.0, 34.0, 12.0, 34.0),
        (12.0, 34.0, 12.0, 394.0),
        (90.0, 0.0, 90.0, 50.0),
        (90.0, 0.0, -90.0, 50.0),
        (90.5, 0.0, 10.0, 50.0),
        (math.nan, 0.0, 10.0, 50.0),
        (10.0, 0.0, 10.0, math.inf),
    ):
        assert inverse_samples(*pair, _WGS84) is None, pair
    for f in (-1e-9, 1.0 / 289.0, 0.01, math.nan):
        assert inverse_series(WGS84_A, f) is None


@pytest.mark.parametrize("backend", _BACKENDS)
def test_points_next_to_the_second_vertex(backend: Any) -> None:
    """Points of opposite latitudes with the longitudes of a geodesic between two vertices.

    It starts due east and ends due east. Beyond its longitude two geodesics are the shortest ones,
    which start at the angle ``90 - a`` and ``90 + a`` degrees, where ``a`` grows like the square
    root of the longitude beyond. For the longitudes next to it, the samples of the solver differ by
    less than their rounding errors.
    """

    def missing(sin0: FloatArray) -> FloatArray:
        """What such a geodesic lacks to half a turn of longitude, in radians."""
        out: FloatArray = math.pi * _WGS84.e2 * sin0
        return out * mean_value(_WGS84.longitude, 1.0 - sin0 * sin0)

    lat = np.repeat(np.linspace(-89.0, 89.0, 60), 81)
    beta = np.arctan((1.0 - WGS84_F) * np.tan(np.radians(lat)))
    cos_beta = np.cos(beta)
    steps = np.tile(np.arange(-40.0, 41.0), 60) * np.spacing(179.0)
    lon = 180.0 - np.degrees(missing(cos_beta)) + steps
    exact = np.array(
        [
            karney._gen_inverse_scalar(_karney(WGS84_F), *x, karney.OUT_ALL).s12
            for x in zip(lat, 0.0 * lat, -lat, lon, strict=True)
        ]
    )
    for sign in (1.0, -1.0):
        with dromic.geodesic_backend(backend):
            azi1, azi2, s12 = dromic.geodesic_inverse(lat, 0.0, -lat, sign * lon)
            single = [
                dromic.geodesic_inverse(float(a), 0.0, float(-a), float(sign * b))
                for a, b in zip(lat[::7], lon[::7], strict=True)
            ]
        assert np.max(np.abs(s12 - exact)) <= 2e-8
        np.testing.assert_allclose(
            np.array(single).T, np.array([azi1, azi2, s12])[:, ::7], rtol=0.0, atol=2e-8
        )
        north = np.radians(np.where(sign > 0.0, azi1, 360.0 - azi1))
        beyond = np.radians(180.0 - lon) - missing(cos_beta * np.sin(north))
        # The geodesic passes the end point within rounding errors, or the point comes before the
        # vertices. Then the azimuth differs from 90 degrees by a tiny known angle.
        assert np.all(beyond > -3e-17)
        turn = np.cos(north) + 0.5 * np.sin(beta) * beyond
        assert np.all((beyond * cos_beta < 3e-17) | (np.abs(turn) < 8e-16))
        assert np.all(np.cos(north) * lat >= -1e-11)
        np.testing.assert_allclose((azi1 + azi2) % 360.0, 180.0, rtol=0.0, atol=1e-11)


def _special_pairs() -> FloatArray:
    """Coincident and antipodal points, poles, meridians, the equator, and numbers next to them."""
    size = (0.0, 1e-9, 1e-3, 30.0, 45.0, 89.9999999, 90.0)
    lat = sorted({s * x for s in (-1.0, 1.0) for x in size})
    lon = (0.0, 1e-9, 1e-5, 1.0, 90.0, 135.0, 179.0, 179.39, 179.4, 179.9, 180.0 - 1e-9, 180.0)
    turns = [*lon, *(360.0 - x for x in lon), 180.0 - 3e-14, 180.0 + 3e-14, 720.0, 1e15]
    starts = ((0.0, 1.0), (10.0, -1.0), (-179.0, 1.0))
    return np.array(
        [
            (lat1, lon1, lat2, lon1 + sign * d)
            for lat1 in lat
            for lat2 in lat
            for d in turns
            for lon1, sign in starts
        ]
    ).T


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("special", [False, True])
def test_arrays_agree_with_karney(special: bool, backend: Any) -> None:
    """All results of all functions, far apart, next to each other, and next to the antipode."""
    pairs = _special_pairs() if special else np.array(_pairs(np.random.default_rng(5), 6000)).T
    params = _karney(WGS84_F)
    with dromic.geodesic_backend(backend):
        full = np.array(dromic.geodesic_inverse_full(*pairs))
        short = np.array(dromic.geodesic_inverse(*pairs))
        distance = dromic.geodesic_distance(*pairs)
        azimuth = dromic.geodesic_azimuth(*pairs)
        back = np.asarray(dromic.geodesic_distance(*pairs[[2, 3, 0, 1]]))
        # Pairs from the whole range as single calls
        some = range(0, pairs.shape[1], 23)
        single = np.array(
            [dromic.geodesic_inverse_full(*(float(x) for x in pairs[:, i])) for i in some]
        ).T
    exact = np.array(karney._run_inverse_full_batch(*pairs, ell=params, threads=1))
    # Karney's azimuths and areas have large errors for short lines and next to the antipode
    s12, m12 = exact[2], np.abs(exact[4])
    error = _errors(full, exact)
    assert np.max(error[:2, s12 > 1.0]) <= 2e-8 and np.max(error[2:7]) <= 2e-8
    assert np.max(error[7] * np.minimum(m12 / 1e6, 1.0)) <= 5e-8
    # Same results from all functions. NumPy's functions may differ in the last bits for floats.
    np.testing.assert_array_equal(short, full[:3])
    np.testing.assert_array_equal(distance, full[2])
    np.testing.assert_array_equal(azimuth, full[0])
    np.testing.assert_allclose(back, full[2], rtol=0.0, atol=0.0 if backend == "rust" else 1e-8)
    close = _errors(single, full[:, ::23])
    assert np.max(close[:, s12[::23] > 1.0]) <= (0.0 if backend == "rust" else 2e-8)
    assert np.all((full[:2] >= 0.0) & (full[:2] < 360.0))


@pytest.mark.parametrize("backend", _BACKENDS)
def test_lists_of_all_lengths_with_pairs_of_all_kinds(backend: Any) -> None:
    """Every pair has the same result in every list, also next to pairs without a direction."""
    pairs = np.array(_pairs(np.random.default_rng(7), 300)).T
    pairs[:, 3::23] = pairs[[0, 1, 0, 1], 3::23]
    pairs[:3, 7::23] = [[90.0], [0.0], [-90.0]]
    pairs[:, 11::23] = [[40.0], [10.0], [50.0], [-170.0]]
    pairs[3, 13::23] += 3.6e14
    pairs[2, 17::23] = np.nan
    pairs[0, 19::23] = 90.5
    with dromic.geodesic_backend(backend):
        whole = np.array(dromic.geodesic_inverse_full(*pairs))
        for n in (0, 1, 2, 5, 8, 9, 16, 33, 64, 65, 129):
            part = np.array(dromic.geodesic_inverse_full(*pairs[:, 40 : 40 + n]))
            np.testing.assert_allclose(part[2], whole[2, 40 : 40 + n], rtol=0.0, atol=1e-8)
            np.testing.assert_array_equal(np.isnan(part), np.isnan(whole[:, 40 : 40 + n]))
    bad = np.isnan(whole)
    np.testing.assert_array_equal(bad.any(axis=0), bad.all(axis=0))
    np.testing.assert_array_equal(np.flatnonzero(bad[0]) % 23, [17, 19] * 13)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("n", [20, 200])
def test_polygons_and_matrices_consist_of_the_same_distances(n: int, backend: Any) -> None:
    """Sums over edges and matrices use the same solutions as the pairs."""
    turn = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    lat = 45.0 + (20.0 + 8.0 * np.sin(5.0 * turn)) * np.sin(turn)
    lon = 170.0 + 30.0 * np.cos(turn)
    with dromic.geodesic_backend(backend):
        area, perimeter = dromic.geodesic_polygon_area_perimeter(lat, lon)
        edges = np.array(dromic.geodesic_inverse_full(lat, lon, np.roll(lat, -1), np.roll(lon, -1)))
        assert abs(perimeter - math.fsum(edges[2])) <= 1e-6
        # Counterclockwise, not around a pole
        assert abs(area + math.fsum(edges[7])) <= 1.0
        assert abs(dromic.geodesic_path_length(lat, lon) - math.fsum(edges[2, :-1])) <= 1e-6
        points = np.column_stack([lat, lon])
        square = dromic.geodesic_pdist(points)
        np.testing.assert_array_equal(square, square.T)
        np.testing.assert_allclose(
            square, dromic.geodesic_cdist(points, points), rtol=0.0, atol=1e-8
        )
        np.testing.assert_allclose(np.diag(square, 1), edges[2, :-1], rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("f", [WGS84_F, 0.0, 0.01, -0.01])
@pytest.mark.parametrize("scale_deg", [40.0, 0.4, 1e-3, 1e-5])
def test_segments_of_all_lengths_cross_where_their_lines_do(
    scale_deg: float, f: float, backend: Any
) -> None:
    """The crossing of two segments lies on the geodesic between the end points, at any scale."""
    ell = dromic.Ellipsoid(WGS84_A, f)
    rng = np.random.default_rng(20261223)
    n = 200
    lat, lon = rng.uniform(-60.0, 60.0, n), rng.uniform(-180.0, 180.0, n)
    # Both segments pass within a tenth of their length of the center
    turn = rng.uniform(0.0, math.pi, n)
    ends = []
    for angle in (turn, turn + rng.uniform(0.5, 2.6, n)):
        north, east = np.cos(angle), np.sin(angle) / np.cos(np.radians(lat))
        off = 0.05 * scale_deg * rng.uniform(-1.0, 1.0, (4, n))
        for sign, k in ((-0.5, 0), (0.5, 2)):
            ends.append(np.clip(lat + sign * scale_deg * north + off[k], -89.0, 89.0))
            ends.append(lon + sign * scale_deg * east + off[k + 1])
    with dromic.geodesic_backend(backend):
        hit_lat, hit_lon, s_g, s_r = ell.geodesic_rhumb_segment_intersect(*ends)
        found = np.isfinite(s_g)
        assert found.mean() > 0.9
        azi_g, _, len_g = ell.geodesic_inverse(*ends[:4])
        on_g = ell.geodesic_direct(ends[0], ends[1], azi_g, s_g)
        # A second path to the same point, from the other end
        azi_b, _, _ = ell.geodesic_inverse(ends[2], ends[3], ends[0], ends[1])
        back = ell.geodesic_direct(ends[2], ends[3], azi_b, len_g - s_g)
        azi_r, _ = ell.rhumb_inverse(*ends[4:])
        on_r = ell.rhumb_direct(ends[4], ends[5], azi_r, s_r)
    for other in (on_g, back, on_r):
        north = np.radians(other[0] - hit_lat) * ell.a
        east = np.radians((other[1] - hit_lon + 180.0) % 360.0 - 180.0) * ell.a
        gap = np.hypot(north, east * np.cos(np.radians(hit_lat)))[found]
        assert gap.max() <= 3e-8


@pytest.mark.skipif(len(_BACKENDS) < 2, reason="needs both backends")
def test_nearly_antipodal_segments_have_the_same_crossings_in_both_backends() -> None:
    """Geodesics that end within 1.5 degrees of the antipode of their start."""
    rng = np.random.default_rng(20261223)
    n = 400
    lat, lon = rng.uniform(-60.0, 60.0, n), rng.uniform(-180.0, 180.0, n)
    near = rng.uniform(-1.5, 1.5, (4, n))
    ends = (
        lat,
        lon,
        -lat + near[0],
        lon + 180.0 + near[1],
        lat + 2.0 * near[2],
        lon + rng.uniform(-20.0, -2.0, n),
        lat + 2.0 * near[3],
        lon + rng.uniform(30.0, 100.0, n),
    )
    hits = []
    for backend in ("numpy", "rust"):
        with dromic.geodesic_backend(backend):
            hits.append(np.array(dromic.geodesic_rhumb_segment_intersect(*ends)))
    found = np.isfinite(hits[0][2])
    np.testing.assert_array_equal(found, np.isfinite(hits[1][2]))
    assert np.count_nonzero(found) > 100
    np.testing.assert_allclose(hits[0][2:, found], hits[1][2:, found], rtol=0.0, atol=2e-6)
