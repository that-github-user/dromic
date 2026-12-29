"""Crossings of two rhumb lines and of two rhumb segments in closed form.

Both backends are checked against results that were computed in quadruple precision, against other
crossings of the same lines, in special cases, and for lists. The Rust version has the same tests
next to its code.
"""

from __future__ import annotations

import importlib.util
import itertools
import math
from typing import Any

import numpy as np
import pytest

import dromic
from dromic import _rhumb_lines
from dromic._inverse_samples import ARRAY
from dromic._types import FloatArray

_BACKENDS = ["numpy", *(["rust"] if importlib.util.find_spec("dromic_rs") is not None else [])]

# Results from quadruple precision on WGS84.
# Two points with azimuths: latitude, longitude, both lengths, and the sine of the angle
_CROSSINGS = [
    (
        (36.85, -76.29, 60.0, 50.11, -5.53, 210.0),
        (67.27109130195865, 13.97991322123276, 6769444.837058636, -2207215.393589196, 0.5),
    ),
    (
        (0.0, 0.0, 45.0, 0.0, 10.0, 315.0),
        (5.027148481109636, 5.0, 786143.7900492505, 786143.7900492505, 1.0),
    ),
    (
        (-34.2, 151.3, 77.7, 35.4, 140.1, 160.5),
        (-31.645660174157836, 165.1928207435102, 1329783.8305378114, 7873123.119344045, 0.9921147),
    ),
    (
        (10.0, 20.0, 30.0, 10.001, 20.002, 120.0),
        (10.001608440252417, 20.000936838012333, 205.4281426574854, -134.59644355752798, 1.0),
    ),
    # 24 revolutions
    (
        (48.1, 11.5, 90.0, 48.2, 11.6, 90.001),
        (48.1, -66.36330219641016, -5799338.2929535955, 637090334.2442423, 1.7453293e-5),
    ),
    (
        (60.0, 179.9, 100.0, 61.0, -179.5, 200.0),
        (
            60.011450323676904,
            179.77031991010944,
            -7346.508809689656,
            117213.88203581164,
            0.98480775,
        ),
    ),
    (
        (89.0, 10.0, 5.0, 88.5, -170.0, 20.0),
        (89.9999801820581, 64.28260138907238, 112118.29533258162, 178290.6082175599, 0.25881905),
    ),
    (
        (-20.0, -50.0, 270.0, 25.0, 130.0, 271.5),
        (-20.0, 85.09783750715381, -14137595.061886828, -190183376.79263836, 0.026176948),
    ),
    (
        (0.001, 0.0, 90.0, -0.001, 1.0, 89.99),
        (0.001, 12.382443843641518, 1378407.343241941, 1267087.8718921584, 0.00017453292),
    ),
    (
        (45.0, 0.0, 0.0, 30.0, 100.0, 270.0),
        (30.0, 0.0, -1664830.9800373607, 9648628.025089651, 1.0),
    ),
    (
        (-70.5, 33.3, 123.4, 12.3, -98.7, 321.0),
        (
            -39.71877996584194,
            -53.82688390601788,
            -6224484.225476496,
            -7409902.935338677,
            0.30236989,
        ),
    ),
    (
        (51.4778, 0.0, 90.0, 51.4779, 0.0001, 89.9999),
        (51.4778, -91.75457484632545, -6374580.114294614, -6374580.092008882, 1.7453293e-6),
    ),
    # 15 revolutions
    (
        (52.0, 4.0, 89.5, -33.0, 18.0, 271.0),
        (51.7803026879872, -36.68632258884092, -2801189.500117064, 538129050.9894147, 0.026176948),
    ),
    (
        (70.0, -150.0, 85.0, -60.0, 20.0, 94.0),
        (
            -59.979573631086716,
            19.416941905356037,
            -165459869.2833595,
            -32624.139623566818,
            0.15643447,
        ),
    ),
    # Next to a pole, where the longitude has no meaning
    (
        (-45.0, 170.0, 45.0, -45.5, -175.0, 45.0001),
        (-90.0, 0.0, -7095139.63777332, -7016566.395901934, 1.7453293e-6),
    ),
    (
        (89.999, 30.0, 91.0, 89.99, -60.0, 10.0),
        (89.99902006503706, -36.53268792542946, -128.41460276128853, 1023.029070065649, 0.98768834),
    ),
    (
        (1.0, 0.0, 180.0, -1.0, 179.0, 91.0),
        (2.1449545264005763, 0.0, -126603.51717651225, -19925750.385299753, 0.9998477),
    ),
]

# Two segments, with the same results without the angle
_SEGMENTS = [
    (
        (-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0),
        (0.0, 0.0, 156899.56845311375, 156899.56845311375),
    ),
    (
        (40.7, -74.0, 38.7, -9.1, 60.0, -45.0, 10.0, -30.0),
        (39.58503139954153, -37.58585317235219, 3105419.972407466, 2330043.17035567),
    ),
    (
        (35.0, 139.0, 37.0, -122.0, 60.0, 170.0, 10.0, 180.0),
        (35.74705887959902, 175.68426731927283, 3334532.8731010784, 2728187.071329477),
    ),
    (
        (10.0, 0.0, 40.0, 170.0, 30.0, -10.0, 20.0, 165.0),
        (24.98495190765323, 79.56662359318325, 8583180.182846062, 8863946.496359894),
    ),
    (
        (-80.0, -100.0, -60.0, 70.0, -60.0, -100.0, -80.0, 60.0),
        (-72.88176938067812, -17.575757575757574, 2252700.310441552, 3863366.944715303),
    ),
    (
        (48.0, 11.0, 48.1, 11.1, 48.1, 11.0, 48.0, 11.1),
        (48.05002441814445, 11.05, 6696.833814233248, 6690.354548324156),
    ),
    (
        (5.0, 0.0, 5.0, 90.0, 0.0, 45.0, 10.0, 45.0),
        (5.0, 45.0, 4990441.780445731, 552885.45105836),
    ),
    (
        (0.0, -179.0, 20.0, 179.0, 20.0, -179.5, 0.0, 179.5),
        (10.157897612975175, -180.0, 1128764.815526774, 1090368.7973389942),
    ),
    (
        (60.0, 10.0, -60.0, -160.0, -30.0, -120.0, 40.0, 50.0),
        (-22.42655606711803, -100.88331232332489, 13794399.659051344, 2084699.8441158563),
    ),
]


def _errors(y: Any, exact: Any) -> FloatArray:
    """Errors in meters of latitude, longitude, and both lengths."""
    lat, lon, s1, s2 = exact
    east = 111e3 * math.cos(math.radians(lat)) * math.remainder(y[1] - lon, 360.0)
    return np.abs([111e3 * (y[0] - lat), east, y[2] - s1, y[3] - s2])


@pytest.mark.parametrize("backend", _BACKENDS)
def test_quadruple_precision(backend: Any) -> None:
    with dromic.backend(backend):
        for x, (*exact, sine) in _CROSSINGS:
            assert np.max(_errors(dromic.rhumb_intersect(*x), exact)) * sine <= 6e-9
        for y, (_, (*exact, sine)) in zip(
            np.array(dromic.rhumb_intersect(*np.array([x for x, _ in _CROSSINGS]).T)).T,
            _CROSSINGS,
            strict=True,
        ):
            assert np.max(_errors(y, exact)) * sine <= 6e-9
        many = np.array(dromic.rhumb_segment_intersect(*np.array([x for x, _ in _SEGMENTS]).T)).T
        for y, (segments, exact_hit) in zip(many, _SEGMENTS, strict=True):
            hits = np.array(dromic.rhumb_segment_intersections(*segments))
            assert hits.shape == (4, 1)
            for result in (y, dromic.rhumb_segment_intersect(*segments), hits[:, 0]):
                assert np.max(_errors(result, exact_hit)) <= 1.5e-8


def _random_lines(n: int, seed: int, tight: bool) -> FloatArray:
    rng = np.random.default_rng(seed)
    lat = np.degrees(np.arcsin(rng.uniform(-0.999, 0.999, (2, n))))
    lon = rng.uniform(-180.0, 180.0, (2, n))
    slope = rng.choice([-1.0, 1.0], (2, n)) * rng.uniform(0.05, 1.0, (2, n))
    azi = rng.choice([90.0, 270.0], (2, n)) + (1.0 if tight else 90.0) * slope
    return np.array([lat[0], lon[0], azi[0], lat[1], lon[1], azi[1]])


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("tight", [False, True])
def test_no_other_crossing_is_nearer(tight: bool, backend: Any) -> None:
    """Each number of revolutions belongs to one crossing. Tight spirals have many of them between
    the given points."""
    x = _random_lines(2000, 1, tight)
    with dromic.backend(backend):
        lat, lon, s1, s2 = dromic.rhumb_intersect(*x)
    best = np.abs(s1) + np.abs(s2)
    assert np.all((np.abs(lat) <= 90.0) & (lon >= -180.0) & (lon < 180.0))
    body = _rhumb_lines.spheroid(6378137.0, 1.0 / 298.257223563)
    p, q = (_rhumb_lines.Place.of(x[i], x[i + 1], body, ARRAY) for i in (0, 3))
    a, b, turn = _rhumb_lines._directions(x[2], x[5], ARRAY)
    lines = _rhumb_lines.Lines.of(p, q, a, b, turn, ARRAY)
    # The numbers of revolutions for which the crossing is one of the given points
    starts = [(np.radians(lines.lon[0]) - lines.psi * s / c) / -math.tau for s, c in (a, b)]
    low, high = np.floor(np.minimum(*starts)) - 2.0, np.ceil(np.maximum(*starts)) + 2.0
    found = np.zeros(best.shape, dtype=bool)
    for k in range(int(np.max(high - low)) + 1):
        turns = np.minimum(low + k, high)
        cost = lines.crossing(body, turns, ARRAY).cost()
        assert np.all(cost >= best - 2e-7 - 1e-12 * best)
        found |= cost <= best + 2e-7 + 1e-12 * best
    assert np.all(found)
    assert np.max(high - low) > (100.0 if tight else 5.0)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("f", [1.0 / 298.257223563, 0.01, 0.0, -0.01])
@pytest.mark.parametrize("angle", [90.0, 1e-2, 1e-6])
def test_both_lengths_lead_to_the_same_point(angle: float, f: float, backend: Any) -> None:
    """For ellipsoids of all kinds, and for lines that are almost parallel or almost opposite."""
    rng, n = np.random.default_rng(2), 500
    body = dromic.Ellipsoid(6378137.0, f)
    lat, lon = np.degrees(np.arcsin(rng.uniform(-0.9, 0.9, n))), rng.uniform(-180.0, 180.0, n)
    azi, turn = rng.uniform(0.0, 360.0, n), angle * rng.uniform(0.1, 1.0, n)
    ways = 1e6 * rng.uniform(-1.0, 1.0, (2, n))
    azi2 = azi + turn + 180.0 * rng.integers(0, 2, n)
    x1 = *body.rhumb_direct(lat, lon, azi, ways[0]), azi
    x2 = *body.rhumb_direct(lat, lon, azi2, ways[1]), azi2
    with dromic.backend(backend):
        found = np.array(dromic.rhumb_intersect(*x1, *x2, ellipsoid=body))
        alone = [dromic.rhumb_intersect(*x, ellipsoid=body) for x in zip(*x1, *x2, strict=True)]
    for y in (found, np.array(alone).T):
        p, q = body.rhumb_direct(*x1, y[2]), body.rhumb_direct(*x2, y[3])
        # The other functions have an error of this size for a large flattening
        size = (1e-6 if abs(f) == 0.01 else 1.5e-8) + 1e-14 * np.abs(y[2:]).sum(axis=0)
        assert np.all(body.rhumb_distance(p[0], p[1], q[0], q[1]) <= size)
        assert np.all(body.rhumb_distance(p[0], p[1], y[0], y[1]) <= size)
        limit = np.abs(ways).sum(axis=0) + 2.0 * size + 1e-6 / turn
        assert np.all(np.abs(y[2:]).sum(axis=0) <= limit)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_parallels_and_meridians_are_exact(backend: Any) -> None:
    with dromic.backend(backend):
        for azi, other in itertools.product((90.0, 270.0, -90.0, 450.0), (0.0, 180.0, 360.0)):
            lat, lon, s1, s2 = dromic.rhumb_intersect(0.0, 170.0, azi, -12.3, -170.0, other)
            assert (lat, lon) == (0.0, -170.0)
            east = 1.0 if azi in (90.0, 450.0) else -1.0
            assert abs(s1 - east * 20.0 * math.radians(6378137.0)) <= 1e-9
            north = 1.0 if other != 180.0 else -1.0
            assert abs(s2 - north * dromic.rhumb_distance(-12.3, 0.0, 0.0, 0.0)) <= 1e-9
        # The given point itself
        assert dromic.rhumb_intersect(12.3, 45.6, 78.0, 12.3, 45.6, 9.0) == (12.3, 45.6, 0.0, 0.0)
        # Half a revolution in both directions is equally far. The way ahead counts
        lat, lon, s1, s2 = dromic.rhumb_intersect(0.0, 0.0, 270.0, 30.0, 180.0, 0.0)
        assert (lat, lon) == (0.0, -180.0)
        assert s1 > 2e7 and s2 < 0.0


@pytest.mark.parametrize("backend", _BACKENDS)
def test_common_ends_are_found_once(backend: Any) -> None:
    """Also for half revolutions, and for angles of some units of the last digit."""
    rng = np.random.default_rng(3)
    lats, lons = [-45.0, 0.0, 1e-9, 30.0], [0.0, 1e-9, 60.0, 180.0, -180.0, 360.0]
    x = np.array([rng.choice(lats if i % 2 == 0 else lons, 1500) for i in range(8)])
    x[4:6, ::2] = x[:2, ::2]
    x[6:8, 1::4] = x[2:4, 1::4]
    common = 0
    with dromic.backend(backend):
        first = np.array(dromic.rhumb_segment_intersect(*x)).T
        for v, y in zip(x.T.tolist(), first, strict=True):
            hits = np.array(dromic.rhumb_segment_intersections(*v)).T
            one = hits[0] if len(hits) else np.full(4, np.nan)
            # The functions of NumPy and those for single numbers differ in the last digit
            size = 0.0 if backend == "rust" else 1e-4
            assert np.allclose(one, y, rtol=0.0, atol=size, equal_nan=True)
            for one, two in itertools.combinations(hits, 2):
                assert np.max(np.abs(one[2:] - two[2:])) > 1e-3
            azi1, length1 = dromic.rhumb_inverse(*v[:4])
            azi2, length2 = dromic.rhumb_inverse(*v[4:])
            if min(length1, length2) == 0.0 or abs(math.sin(math.radians(azi1 - azi2))) < 1e-9:
                continue
            ends = itertools.product(
                ((v[:2], 0.0), (v[2:4], length1)), ((v[4:6], 0.0), (v[6:], length2))
            )
            for (p, s1), (q, s2) in ends:
                if p[0] == q[0] and math.remainder(p[1] - q[1], 360.0) == 0.0:
                    same = (hits[:, 0] == p[0]) & (
                        np.abs(hits[:, 2:] - [s1, s2]).max(axis=1) < 1e-7
                    )
                    assert np.count_nonzero(same) == 1
                    common += 1
    assert common > 400


def _special() -> FloatArray:
    """Pairs of points with poles, equal points, many revolutions, and numbers that are no place."""
    lat = [-90.0, -45.0, -0.0, 1e-9, 45.0, 90.0, 91.0, math.nan]
    lon = [-180.0, 0.0, 60.0, 90.0, 180.0, 540.0, 1e9, math.inf]
    rng = np.random.default_rng(5)
    x = np.array([rng.choice(lat if i % 2 == 0 else lon, 1500) for i in range(8)])
    x[4:6, ::7] = x[:2, ::7]
    x[6:8, ::5] = x[2:4, ::5]
    return x


@pytest.mark.parametrize("backend", _BACKENDS)
def test_special_points(backend: Any) -> None:
    """Single calls and lists have the same results, and both backends too."""
    x = _special()
    for f, columns in (
        (dromic.rhumb_segment_intersect, x),
        (dromic.rhumb_intersect, x[[0, 1, 3, 4, 5, 7]]),
    ):
        call: Any = f
        with dromic.backend(backend):
            many = np.array(call(*columns))
            alone = np.array([call(*map(float, v)) for v in columns.T]).T
        with dromic.backend("numpy"):
            other = np.array(call(*columns))
        assert 100 < np.count_nonzero(np.isfinite(many[0])) < 1200
        for y in (alone, other):
            assert np.array_equal(np.isnan(many), np.isnan(y))
            assert np.nanmax(np.abs(many[2:] - y[2:])) <= 2e-8
            turns = np.abs(many[1] - y[1])
            assert np.nanmax(np.minimum(turns, 360.0 - turns)) <= 1e-13
            assert np.nanmax(np.abs(many[0] - y[0])) <= 1e-13


@pytest.mark.skipif(len(_BACKENDS) < 2, reason="needs both backends")
def test_rust_lists_and_single_calls_agree_bit_for_bit() -> None:
    n = 600
    lines = np.concatenate([_random_lines(n, 6, tight) for tight in (False, True)], axis=1)
    rng = np.random.default_rng(7)
    start = lines[[0, 1, 0, 1, 0, 1, 0, 1]]
    size = np.array([1.0, 2.0])[np.arange(8) % 2][:, None] * rng.choice([1e-4, 0.1, 90.0], 2 * n)
    segments = start + size * rng.uniform(-1.0, 1.0, start.shape)
    segments[::2] = np.clip(segments[::2], -90.0, 90.0)
    with dromic.backend("rust"):
        for f, x in ((dromic.rhumb_intersect, lines), (dromic.rhumb_segment_intersect, segments)):
            call: Any = f
            many = np.array(call(*x, threads=1))
            alone = np.array([call(*map(float, v)) for v in x.T]).T
            assert np.array_equal(many, alone, equal_nan=True)
            assert np.array_equal(many, call(*x, threads=4), equal_nan=True)
            assert np.count_nonzero(np.isfinite(many[0])) > 100
