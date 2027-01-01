"""Crossings of two geodesics, and the points of geodesics and loxodromes next to a given point.

Both backends take them from fixed samples, without iteration. They are checked against results that
were computed in quadruple precision, against many points of the same curves, in special cases, and
for lists. The Rust version has the same tests next to its code.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dromic
from dromic._types import FloatArray

_BACKENDS = ["numpy", *(["rust"] if importlib.util.find_spec("dromic_rs") is not None else [])]

# Results from quadruple precision on WGS84.
# Two points with azimuths: latitude, longitude, both lengths, and the sine of the angle
_CROSSINGS = [
    (
        (36.85, -76.29, 60.0, 50.11, -5.53, 210.0),
        (43.97797257280107, -10.342202208695737, 5503450.768148153, 773205.063127576, 0.98242048),
    ),
    (
        (0.0, 0.0, 45.0, 0.0, 10.0, 315.0),
        (5.014383417542911, 5.0, 785148.3166339586, 785148.3166339586, 0.99997076),
    ),
    (
        (-34.2, 151.3, 77.7, 35.4, 140.1, 160.5),
        (
            -31.825634477291484,
            161.68901915503264,
            1005294.6695969587,
            7776116.222815481,
            0.99992347,
        ),
    ),
    (
        (10.0, 20.0, 30.0, 10.001, 20.002, 120.0),
        (10.001608437235983, 20.000936839327032, 205.42792578762123, -134.5961519067591, 1.0),
    ),
    (
        (48.1, 11.5, 90.0, 48.2, 11.6, 90.001),
        (
            26.158983971332223,
            -52.230775277529816,
            -5969467.00651386,
            -5976907.790250803,
            0.00216466,
        ),
    ),
    (
        (60.0, 179.9, 100.0, 61.0, -179.5, 200.0),
        (60.01036607268842, 179.78198608843377, -6684.667910919576, 117109.58426247512, 0.98635113),
    ),
    (
        (89.0, 10.0, 5.0, 88.5, -170.0, 20.0),
        (87.69145121983355, -177.16160217525177, 368934.8030071723, -93965.61596613794, 0.25892491),
    ),
    (
        (-20.0, -50.0, 270.0, 25.0, 130.0, 271.5),
        (
            -4.8208849165675005,
            26.362779730551317,
            -8409559.42996415,
            11615848.256530853,
            0.08989425,
        ),
    ),
    (
        (0.001, 0.0, 90.0, -0.001, 1.0, 89.99),
        (0.0009772075105677, 12.2152768417569, 1359798.3977237411, 1248478.9262109993, 0.00017826),
    ),
    (
        (45.0, 0.0, 0.0, 30.0, 100.0, 270.0),
        (-5.891541486705769, 0.0, -5636420.3194336295, 11302624.059941102, 0.87132278),
    ),
    (
        (-70.5, 33.3, 123.4, 12.3, -98.7, 321.0),
        (
            -52.14205613103444,
            0.22211482426813314,
            -2638624.8541415464,
            -11686653.155688332,
            0.88685147,
        ),
    ),
    (
        (51.4778, 0.0, 90.0, 51.4779, 0.0001, 89.9999),
        (
            43.03390370868599,
            -41.93163077082642,
            -3259889.448557378,
            -3259896.3959843195,
            3.56602355e-06,
        ),
    ),
]
# Two segments: the same results
_SEGMENTS = [
    (
        (-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0),
        (0.0, 0.0, 156899.56829134, 156899.56829134, 0.99997846),
    ),
    (
        (40.7, -74.0, 38.7, -9.1, 60.0, -45.0, 10.0, -30.0),
        (
            44.390866170891854,
            -37.653872379774576,
            2988532.163089789,
            1805338.3002421425,
            0.94980096,
        ),
    ),
    (
        (35.0, 139.0, 37.0, -122.0, 60.0, 170.0, 10.0, 180.0),
        (47.14568030362361, 174.23211933649517, 3218328.869511316, 1457094.1943336509, 0.99903922),
    ),
    (
        (48.0, 11.0, 48.01, 11.01, 48.005, 10.99, 48.005, 11.02),
        (48.00500097929726, 11.005000385076352, 669.6529878226223, 1119.3008626705796, 0.83035341),
    ),
    (
        (0.5, 0.0, -0.3, 179.0, -40.0, 90.0, 40.0, 92.0),
        (23.946018672224714, 91.52904511705056, 10149254.190143095, 7080619.717464635, 0.9999977),
    ),
    (
        (80.0, 0.0, 80.0, 179.5, 80.0, 90.0, 80.0, -90.3),
        (89.94855812960273, 120.78731909875795, 1119777.6022941705, 1111893.689826363, 0.99999848),
    ),
    (
        (-33.9, 18.4, -34.6, -58.4, -60.0, -20.0, -10.0, -15.0),
        (-40.96024311471917, -17.21876586504033, 3224450.4657444614, 2126633.628390013, 0.99315836),
    ),
]
# The ends of a segment and a point: distance to the right of the geodesic, and distance along it
_GEODESICS = [
    ((36.85, -76.29, 50.11, -5.53, 45.2, -42.1), (500924.16485089564, 2956410.382326043)),
    ((0.0, 0.0, 0.0, 10.0, 1.0, 5.0), (-110574.3885577988, 556597.4539663679)),
    ((37.5, -122.4, 35.6762, 139.6503, 21.3, -157.8), (-2919634.5588953225, 2596439.4797000038)),
    ((48.0, 11.0, 48.01, 11.02, 48.004, 11.005), (-133.67671339958946, 564.9390254660594)),
    ((-10.0, 170.0, 20.0, -150.0, 60.0, 100.0), (-8985555.592785178, 9180531.49265364)),
    ((0.0, 0.0, 0.5, 90.0, 88.0, 10.0), (-9762634.98515039, 2580368.19214247)),
    ((0.3, 0.0, -0.4, 80.0, -89.2, 45.0), (9884129.719283009, 8371606.3265367225)),
    ((10.0, 20.0, 40.0, 20.0, 25.0, 22.0), (201892.8545689795, 1661689.1654943053)),
    ((0.0, 0.0, 10.0, 10.0, -30.0, -120.0), (-1155068.8731198772, -12923595.834569113)),
    ((-45.0, 60.0, -44.9999, 60.0001, -44.99, 60.02), (643.3935830849733, 1818.8544784932174)),
    ((89.5, 0.0, 89.4, 120.0, 89.9, 60.0), (-19266.76241565984, 47420.030710190986)),
    ((30.0, 0.0, -29.9, 179.2, 5.0, 60.0), (3046102.7410843964, 6415872.284819392)),
]
# The same for loxodromes
_LOXODROMES = [
    ((36.85, -76.29, 50.11, -5.53, 45.2, -42.1), (-169169.71386113824, 3046114.3343127714)),
    ((50.0, 0.0, 50.0, 60.0, 30.0, 20.0), (2220733.643743766, 1433915.07232006)),
    ((10.0, 20.0, 40.0, 20.0, 25.0, 22.0), (201892.8545689795, 1661689.1654943053)),
    (
        (37.7749, -122.4194, 35.6762, 139.6503, -69.96, -122.58),
        (155622.7778088927, 454707828.8237599),
    ),
    ((-60.0, 10.0, -58.0, -170.0, -70.0, 100.0), (-1007968.0905477875, -4980724.913870199)),
    ((48.0, 11.0, 48.01, 11.02, 48.004, 11.005), (-133.7277472610648, 564.9322125297382)),
    ((0.0, 0.0, 80.0, 170.0, 85.0, -60.0), (348246.0984280256, 15402487.487283083)),
    (
        (
            -29.880405494106043,
            -136.84748921449136,
            23.13004617714543,
            -142.87134204870452,
            -18.97194214400597,
            117.7583767930463,
        ),
        (7903403.387728118, -6735469.848175487),
    ),
    ((10.0, 0.0, 20.0, 179.0, 15.0, -10.0), (-615258.7717788862, -1063042.6775218758)),
    ((89.0, 10.0, 88.0, 50.0, 88.9, 30.0), (-23288.114288094916, 37743.15471208963)),
    ((-35.0, 150.0, 35.0, -120.0, 0.0, 0.0), (8421680.136046108, 18610692.26288867)),
    ((20.0, 30.0, 20.5, 30.2, 60.0, -150.0), (3329336.434351583, 8270953.9488708945)),
]
_DIRECT: Any = np.vectorize(dromic.geodesic_direct, otypes=[float, float, float])
_RHUMB: Any = np.vectorize(dromic.rhumb_direct, otypes=[float, float])


def _alone_and_in_lists(f: Callable[..., Any], x: Any, **options: Any) -> list[FloatArray]:
    """The results of a single call, and three elements of a list."""
    many = np.asarray(f(*(np.full(40, v) for v in x), **options))
    return [np.asarray(f(*x, **options)), many[:, 0], many[:, 17], many[:, 39]]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("segments", [False, True])
def test_crossings_agree_with_quadruple_precision(segments: bool, backend: Any) -> None:
    f: Any = dromic.geodesic_segment_intersect if segments else dromic.geodesic_intersect
    table: Any = _SEGMENTS if segments else _CROSSINGS
    with dromic.geodesic_backend(backend):
        for x, (lat, lon, s1, s2, sine) in table:
            for y in _alone_and_in_lists(f, x):
                east = math.remainder(y[1] - lon, 360.0) * math.cos(math.radians(lat))
                error = np.abs([111e3 * (y[0] - lat), 111e3 * east, y[2] - s1, y[3] - s2])
                assert np.all(error * sine <= 6e-9), (x, error)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_feet_agree_with_quadruple_precision(backend: Any) -> None:
    with dromic.geodesic_backend(backend):
        for x, (right, along) in _GEODESICS:
            for y in _alone_and_in_lists(dromic.geodesic_cross_track, x):
                # The place of the foot is less certain far away from the geodesic
                error = abs(y[0] - right), abs(y[1] - along) * abs(math.cos(right / 6.371e6))
                assert max(error) <= 6e-9, (x, error)
    with dromic.rhumb_backend(backend):
        for x, (right, along) in _LOXODROMES:
            for y in _alone_and_in_lists(dromic.rhumb_cross_track, x):
                # One of these loxodromes has a length of 450 000 km up to the foot
                limit = max(2e-8, 4e-16 * abs(along))
                assert abs(y[0] - right) <= 6e-9 and abs(y[1] - along) <= limit, x


def _points(rng: np.random.Generator, n: int) -> tuple[FloatArray, FloatArray]:
    return np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))), rng.uniform(-180.0, 180.0, n)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("angle", [60.0, 1.0, 1e-2, 1e-4, 1e-7])
def test_both_lengths_lead_to_the_same_point(angle: float, backend: Any) -> None:
    """Also for geodesics that are almost parallel or almost opposite."""
    rng, n = np.random.default_rng(1), 400
    lat, lon = _points(rng, n)
    azi, turn = rng.uniform(0.0, 360.0, n), angle * rng.uniform(0.1, 1.0, n)
    size = np.where(np.arange(n) % 2 == 0, 9.9e6, 1e5)
    ways = size * rng.uniform(-1.0, 1.0, (2, n))
    x1 = _DIRECT(lat, lon, azi, ways[0])
    x2 = _DIRECT(lat, lon, azi + turn + 180.0 * rng.integers(0, 2, n), ways[1])
    with dromic.geodesic_backend(backend):
        found = np.array(dromic.geodesic_intersect(*x1, *x2))
        alone = [dromic.geodesic_intersect(*x) for x in zip(*x1, *x2, strict=True)]
    for y in (found, np.array(alone).T):
        p, q = _DIRECT(*x1, y[2]), _DIRECT(*x2, y[3])
        assert np.max(dromic.geodesic_distance(p[0], p[1], q[0], q[1])) <= 1.5e-8
        assert np.max(dromic.geodesic_distance(p[0], p[1], y[0], y[1])) <= 1.5e-8
        assert np.all(np.abs(y[2:]).sum(axis=0) <= np.abs(ways).sum(axis=0) + 1e-6 / turn)
        assert np.all((y[1] >= -180.0) & (y[1] < 180.0))


@pytest.mark.parametrize("backend", _BACKENDS)
def test_two_geodesics_along_the_equator(backend: Any) -> None:
    """Both stay within a meter of the equator and cross at angles down to `1e-11` radians.

    In version 1.0.0 the ends of both lengths were up to 130 km apart for some of these pairs.
    """
    rng, n = np.random.default_rng(7), 3000
    small = rng.uniform(-1.0, 1.0, (3, n)) * 10.0 ** rng.uniform(-9.0, -5.5, (3, n))
    x1 = small[0], rng.uniform(-180.0, 180.0, n), 90.0 + small[1]
    lat, lon, azi = _DIRECT(*x1, rng.uniform(-2e7, 2e7, n))
    x2 = lat + 0.01 * small[2], lon, azi + 0.1 * small[2] + 180.0 * rng.integers(0, 2, n)
    x = np.array([*x1, *x2])
    with dromic.geodesic_backend(backend):
        found = np.array(dromic.geodesic_intersect(*x))
        alone = np.array([dromic.geodesic_intersect(*y) for y in x.T[:300]]).T
    for y in (found, alone):
        # Great circles that differ by less than 1e-12 count as one
        cross = np.flatnonzero(~np.isnan(y[2]))
        assert len(cross) > 0.9 * y.shape[1]
        p, q = _DIRECT(*x[:3, cross], y[2, cross]), _DIRECT(*x[3:, cross], y[3, cross])
        assert np.max(dromic.geodesic_distance(p[0], p[1], q[0], q[1])) <= 1.5e-8


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("length", [1.9e7, 1e6, 1e3])
def test_segments_with_a_common_point(length: float, backend: Any) -> None:
    """Segments that end in the same point, or cross there, for all directions."""
    rng, n = np.random.default_rng(2), 400
    lat, lon = _points(rng, n)
    azi = rng.uniform(0.0, 360.0, (2, n))
    ways = length * rng.uniform(0.05, 1.0, (2, n))
    x1, x2 = _DIRECT(lat, lon, azi[0], ways[0]), _DIRECT(lat, lon, azi[1], ways[1])
    angle = np.sin(np.radians(azi[1] - azi[0]))
    with dromic.geodesic_backend(backend):
        y = np.array(
            dromic.geodesic_segment_intersect(x1[0], x1[1], lat, lon, x2[0], x2[1], lat, lon)
        )
        assert np.all(np.isfinite(y))
        clear = np.abs(angle) > 1e-3
        errors = np.abs(y[2:] - ways)[:, clear] * np.abs(angle[clear])
        # Long segments can cross a second time, nearer to their middles
        near = np.max(errors, axis=0) <= 2e-8
        assert np.all(near | (ways.sum(axis=0)[clear] > 1.9e7))
        y = np.array(
            dromic.geodesic_segment_intersect(lat, lon, x1[0], x1[1], lat, lon, x2[0], x2[1])
        )
        assert np.max(np.abs(y[2:][:, clear & (ways.sum(axis=0) < 1.9e7)])) <= 2e-8


def _nearest_of_many(
    f: Any, start: tuple[FloatArray, FloatArray], azi: Any, length: Any, p: Any
) -> FloatArray:
    """The smallest distance of points from many points of the segments."""
    best = np.full(length.shape, np.inf)
    for part in np.linspace(0.0, 1.0, 81):
        q = f(*start, azi, part * length)
        best = np.minimum(best, dromic.geodesic_distance(q[0], q[1], *p))
    return best


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("size", [180.0, 10.0, 0.01])
def test_clamped_feet_are_the_nearest_points_of_segments(size: float, backend: Any) -> None:
    rng, n = np.random.default_rng(3), 600
    start = _points(rng, n)
    start = 0.98 * start[0], start[1]

    def near() -> tuple[FloatArray, FloatArray]:
        lat, lon = _points(rng, n)
        if size < 180.0:
            lat = start[0] + size / 90.0 * lat
            lon = start[1] + size / 180.0 * lon
        return np.clip(lat, -90.0, 90.0), lon

    end, p = near(), near()
    cases: list[tuple[Any, Any, Any, Any]] = [
        (dromic.rhumb_backend, dromic.rhumb_cross_track, dromic.rhumb_inverse, _RHUMB),
        (dromic.geodesic_backend, dromic.geodesic_cross_track, dromic.geodesic_inverse, _DIRECT),
    ]
    for context, f, inverse, direct in cases:
        with context(backend):
            ahead = inverse(*start, *end)
            azi, length = ahead[0], ahead[-1]
            right, along = f(*start, *end, *p, clamp=True)
            alone = [f(*x, clamp=True) for x in zip(*start, *end, *p, strict=True)]
        assert np.max(np.abs(np.array(alone).T - [right, along])) <= 1e-7
        assert np.all((along >= 0.0) & (along <= length * (1.0 + 4e-15)))
        q = direct(*start, azi, along)
        exact = dromic.geodesic_distance(q[0], q[1], *p)
        assert np.max(np.abs(np.abs(right) - exact)) <= 3e-8
        assert np.all(np.abs(right) <= _nearest_of_many(direct, start, azi, length, p) + 3e-8)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_segments_next_to_their_poles(backend: Any) -> None:
    """A quarter of a revolution away, several points of a geodesic can be nearest."""
    rng, n = np.random.default_rng(4), 60
    start = _points(rng, n)
    start = 0.98 * start[0], start[1]
    azi, length = rng.uniform(0.0, 360.0, n), rng.uniform(1e6, 1.9e7, n)
    end = _DIRECT(*start, azi, length)
    middle = _DIRECT(*start, azi, length * rng.uniform(0.0, 1.0, n))
    p = _DIRECT(*middle[:2], middle[2] + 90.0, rng.uniform(9.9e6, 1.01e7, n))[:2]
    with dromic.geodesic_backend(backend):
        right, along = dromic.geodesic_cross_track(*start, *end[:2], *p, clamp=True)
        free, _ = dromic.geodesic_cross_track(*start, *end[:2], *p)
    q = _DIRECT(*start, azi, along)
    assert np.max(np.abs(np.abs(right) - dromic.geodesic_distance(q[0], q[1], *p))) <= 3e-8
    assert np.all(np.abs(right) <= _nearest_of_many(_DIRECT, start, azi, length, p) + 1e-7)
    assert np.all(np.abs(free) <= np.abs(right) + 1e-7)


def _special() -> FloatArray:
    """Pairs of points with poles, equal points, many revolutions, and numbers that are no place."""
    lat = [-90.0, -45.0, -0.0, 1e-9, 45.0, 90.0, 91.0, math.nan]
    lon = [-180.0, 0.0, 60.0, 90.0, 180.0, 540.0, 1e9, math.inf]
    rng = np.random.default_rng(5)
    x = [rng.choice(lat if i % 2 == 0 else lon, 1500) for i in range(8)]
    x[4][::7], x[5][::7] = x[0][::7], x[1][::7]
    x[6][::5], x[7][::5] = x[2][::5], x[3][::5]
    return np.array(x)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_special_points(backend: Any) -> None:
    """Single calls and lists have results for the same points in both backends."""
    x = _special()
    calls: list[tuple[Any, Any, FloatArray, dict[str, Any]]] = [
        (dromic.geodesic_backend, dromic.geodesic_segment_intersect, x, {}),
        (dromic.geodesic_backend, dromic.geodesic_intersect, x[[0, 1, 3, 4, 5, 7]], {}),
        (dromic.geodesic_backend, dromic.geodesic_cross_track, x[:6], {"clamp": False}),
        (dromic.geodesic_backend, dromic.geodesic_cross_track, x[:6], {"clamp": True}),
        (dromic.rhumb_backend, dromic.rhumb_cross_track, x[:6], {"clamp": False}),
        (dromic.rhumb_backend, dromic.rhumb_cross_track, x[:6], {"clamp": True}),
    ]
    for context, f, columns, options in calls:
        with context(backend):
            many = np.array(f(*columns, **options))
            alone = np.array([f(*map(float, v), **options) for v in columns.T]).T
        with context("numpy"):
            other = np.array(f(*columns, **options))
        assert np.array_equal(np.isfinite(many), np.isfinite(alone))
        assert np.array_equal(np.isfinite(many), np.isfinite(other))
        if len(many) == 2:
            valid = np.isfinite(columns).all(axis=0) & (np.abs(columns[::2]) <= 90.0).all(axis=0)
            known = np.isfinite(many[0])
            assert not np.any(known & ~valid)
            # A distance from the segment exists unless its ends coincide
            rhumb = context is dromic.rhumb_backend
            distance: Any = dromic.rhumb_distance if rhumb else dromic.geodesic_distance
            apart = [distance(*map(float, v)) > 0.0 for v in columns[:4].T]
            assert np.array_equal(known, valid & apart)
            assert np.nanmax(np.abs(np.abs(many[0]) - np.abs(alone[0]))) <= 2e-8


@pytest.mark.skipif(len(_BACKENDS) < 2, reason="needs both backends")
def test_rust_lists_and_single_calls_agree_bit_for_bit() -> None:
    rng, n = np.random.default_rng(6), 500
    p = [_points(rng, n) for _ in range(4)]
    near = np.arange(n) % 2 == 1
    for q in p[1:]:
        for x, start in zip(q, p[0], strict=True):
            x[near] = np.clip(start[near] + 0.01 * x[near], -90.0, 90.0)
    segments, azi = [v for q in p for v in q], rng.uniform(0.0, 360.0, (2, n))
    calls: list[tuple[Any, Any, dict[str, Any]]] = [
        (dromic.geodesic_intersect, (*p[0], azi[0], *p[1], azi[1]), {}),
        (dromic.geodesic_segment_intersect, segments, {}),
        (dromic.geodesic_cross_track, segments[:6], {}),
        (dromic.geodesic_cross_track, segments[:6], {"clamp": True}),
        (dromic.rhumb_cross_track, segments[:6], {}),
        (dromic.rhumb_cross_track, segments[:6], {"clamp": True}),
    ]
    with dromic.backend("rust"):
        for f, x, options in calls:
            many = np.array(f(*x, **options, threads=1))
            alone = np.array([f(*map(float, v), **options) for v in zip(*x, strict=True)]).T
            assert np.array_equal(many, alone, equal_nan=True)
            assert np.array_equal(many, f(*x, **options, threads=4), equal_nan=True)
