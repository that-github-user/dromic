"""All crossings of two geodesics within given lengths, and what the theorems say about them.

Theorems 24 to 29 are in Section 6.2.1 of `docs/derivation.md`. The Rust version has the same tests
next to its code.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import numpy as np
import pytest

import dromic
from dromic._constants import WGS84_A, WGS84_B, WGS84_E2
from dromic._types import FloatArray

_BACKENDS = ["numpy", *(["rust"] if importlib.util.find_spec("dromic_rs") is not None else [])]
_DIRECT: Any = np.vectorize(dromic.geodesic_direct, otypes=[float, float, float])

# Results from extended precision on WGS84: two points with azimuths, the ranges of both lengths,
# and latitude, longitude, both lengths, and the sine of the angle of every crossing
_LISTS: list[tuple[Any, Any, Any]] = [
    (
        (36.85, -76.29, 60.0, 50.11, -5.53, 210.0),
        ((0.0, 3e7), (-2.5e7, 1.5e7)),
        [
            (43.97797257280107, -10.342202208695737, 5503450.768148153, 773205.063127576, 0.98242),
            (
                -43.93773944579652,
                169.4363187020454,
                25507652.22186016,
                -19222267.765185406,
                0.982925,
            ),
        ],
    ),
    (
        (10.0, 20.0, 75.0, -5.0, 30.0, -104.0),
        ((-3e7, 3e7), (-3e7, 3e7)),
        [
            (
                13.957940309043195,
                118.09325718989734,
                -29456696.516379877,
                -9945206.19970576,
                0.286936,
            ),
            (
                -13.95850853693176,
                -62.483713588687034,
                -9483492.819788477,
                -29918431.068109097,
                0.286898,
            ),
            (
                -13.885723034579553,
                -62.11721552412391,
                -9443074.92528685,
                10113486.485048074,
                0.291588,
            ),
            (
                13.886307130010481,
                117.30575740356098,
                10530122.36451956,
                -9859732.700225635,
                0.291551,
            ),
        ],
    ),
    (
        (48.1, 11.5, 90.0, 48.2, 11.6, 90.001),
        ((-3.5e7, 1e7), (-3.5e7, 1e7)),
        [
            (
                -26.012653212084005,
                127.99213436414286,
                -25982647.33002169,
                -25990088.11369053,
                0.00215865,
            ),
            (
                26.158983971332223,
                -52.230775277529816,
                -5969467.00651386,
                -5976907.790250803,
                0.00216466,
            ),
        ],
    ),
    (
        (0.0, 0.0, 90.0, -20.0, 130.0, 33.0),
        ((-3e7, 3e7), (-1.8e7, 1.8e7)),
        [
            (0.0, 142.44662606498392, -24217930.806804625, 2595370.1547667905, 0.858989),
            (0.0, -37.24457404222747, -4146047.0171931365, -17399760.329576245, 0.858989),
            (0.0, 142.44662606498392, 15857085.878773861, 2595370.1547667905, 0.858989),
        ],
    ),
]


def _within(x: Any, first: Any, second: Any, **options: Any) -> FloatArray:
    """The crossings with lengths in two ranges, as an array with four rows."""
    (s1_min, s1_max), (s2_min, s2_max) = first, second
    limits = {"s1_min": s1_min, "s2_min": s2_min}
    found = dromic.geodesic_intersections_within(*x, s1_max, s2_max, **limits, **options)
    return np.array(found)


def _pairs(rng: np.random.Generator, n: int) -> FloatArray:
    """Random geodesics, geodesics that are almost parallel or almost opposite, geodesics whose
    nearest crossing is almost half a revolution away, and geodesics next to the equator."""
    lat, lon = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, (2, n)))), rng.uniform(-180, 180, (2, n))
    azi = rng.uniform(-180.0, 180.0, (2, n))
    kind, size = np.arange(n) % 4, 10.0 ** rng.uniform(-8.0, 0.0, n)
    jitter = size * rng.uniform(-1.0, 1.0, (4, n))
    near = np.array(_DIRECT(lat[0], lon[0], azi[0], rng.uniform(-2e7, 2e7, n))) + jitter[:3]
    near[2] += 180.0 * rng.integers(0, 2, n)
    far = np.array(_DIRECT(lat[0], lon[0], azi[0], 1.9985e7 + rng.uniform(-2e4, 2e4, n)))
    lat[1] = np.select([kind == 1, kind == 2], [near[0], far[0]], lat[1])
    lon[1] = np.select([kind == 1, kind == 2], [near[1], far[1]], lon[1])
    azi[1] = np.where(kind == 1, near[2], azi[1])
    flat = kind == 3
    lat[:, flat] = jitter[:2, flat]
    azi[:, flat] = (90.0 * rng.choice([-1.0, 1.0], (2, n)) + jitter[2:])[:, flat]
    return np.array([lat[0].clip(-90, 90), lon[0], azi[0], lat[1].clip(-90, 90), lon[1], azi[1]])


def _gap(x: FloatArray, hits: FloatArray) -> FloatArray:
    """The largest distance between the ends of both geodesics and the position."""
    p, q = _DIRECT(*x[:3], hits[2]), _DIRECT(*x[3:], hits[3])
    ends: FloatArray = np.asarray(dromic.geodesic_distance(p[0], p[1], q[0], q[1]))
    return np.maximum(ends, dromic.geodesic_distance(p[0], p[1], hits[0], hits[1]))


def _half_revolution(lat: Any, azi: Any) -> FloatArray:
    """The length between two crossings of the equator, by the trapezoidal rule."""
    beta = np.arctan(WGS84_B / WGS84_A * np.tan(np.radians(lat)))
    cos0 = np.hypot(np.sin(beta), np.cos(beta) * np.cos(np.radians(azi)))
    sigma = np.pi * np.arange(32)[:, None] / 32
    speed = np.sqrt(1.0 - WGS84_E2 * (1.0 - (cos0 * np.sin(sigma)) ** 2))
    result: FloatArray = np.pi * WGS84_A * speed.mean(axis=0)
    return result


@pytest.mark.parametrize("backend", _BACKENDS)
def test_lists_agree_with_extended_precision(backend: Any) -> None:
    with dromic.geodesic_backend(backend):
        for x, ranges, reference in _LISTS:
            hits = _within(x, *ranges)
            assert hits.shape == (4, len(reference)), x
            for hit, (lat, lon, s1, s2, sine) in zip(hits.T, reference, strict=True):
                east = math.remainder(hit[1] - lon, 360.0) * math.cos(math.radians(lat))
                error = [111e3 * (hit[0] - lat), 111e3 * east, hit[2] - s1, hit[3] - s2]
                assert np.max(np.abs(error)) * sine <= 1.2e-8, (x, error)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_no_crossing_is_missing(backend: Any) -> None:
    """The nearest crossings from many places on both geodesics are all crossings."""
    rng, size = np.random.default_rng(31), 5e7
    x = _pairs(rng, 80)
    half = _half_revolution(x[0], x[2]) + _half_revolution(x[3], x[5])
    ways = np.linspace(-size, size, 11)
    one, two = (w.ravel() for w in np.meshgrid(ways, ways))
    for i, y in enumerate(x.T):
        starts = *_DIRECT(*y[:3], one), *_DIRECT(*y[3:], two)
        with dromic.geodesic_backend(backend):
            hits = _within(y, (-size, size), (-size, size))
            near = np.array(dromic.geodesic_intersect(*starts))[2:] + np.array([one, two])
        assert np.all(np.diff(hits[2]) >= 0.0)
        assert np.all((hits[1] >= -180.0) & (hits[1] < 180.0) & (np.abs(hits[0]) <= 90.0))
        # Rounding errors of the check included
        assert np.max(_gap(y, hits)) <= 4e-8, y
        near = near[:, np.max(np.abs(near), axis=0) < size - 1e4]
        apart = np.abs(near[:, :, None] - hits[2:, None, :]).sum(axis=0)
        assert np.all(apart.min(axis=1) < 1e4), y
        inside = np.max(np.abs(hits[2:]), axis=0) < size - 1e4
        assert np.all(apart.min(axis=0)[inside] < 1e4), y
        # The ways between two crossings are at least as long as half a revolution of each geodesic
        # (Theorem 27). Small angles leave the places uncertain.
        between = np.abs(hits[2:, :, None] - hits[2:, None, :]).sum(axis=0)
        assert np.min(between + 1e9 * np.eye(len(between))) >= half[i] - 1e3, y


@pytest.mark.parametrize("backend", _BACKENDS)
def test_nearest_crossing_is_part_of_the_list(backend: Any) -> None:
    x = _pairs(np.random.default_rng(32), 400)
    with dromic.geodesic_backend(backend):
        many = np.array(dromic.geodesic_intersect(*x))
        assert np.max(_gap(x, many)) <= 3e-8
        for y, near in zip(x.T, many.T, strict=True):
            hits = _within(y, (-2.1e7, 2.1e7), (-2.1e7, 2.1e7))
            ways = np.abs(hits[2:]).sum(axis=0)
            best = hits[:, np.argmin(ways)]
            alone = np.array(dromic.geodesic_intersect(*map(float, y)))
            for z in (near, alone):
                # Small angles leave the place uncertain, and two crossings can be equally near
                same = np.abs(z[2:] - best[2:]).sum() < 1e3
                assert same or abs(np.abs(z[2:]).sum() - ways.min()) <= 1e-6, y
        # Both lose the same longitude, and only the angle shows which one is steeper
        flat = (
            -3.0300294827388964e-8,
            -90.4697438336824,
            -90.00000004706263,
            2.1175955380092138e-8,
            96.99366354901174,
            90.00000006186592,
        )
        s1, s2 = dromic.geodesic_intersect(*flat)[2:]
        assert abs(s1 - 976654.867) < 0.1 and abs(s2 - 18230030.766) < 0.1


@pytest.mark.parametrize("backend", _BACKENDS)
def test_crossing_of_segments_is_the_closest_one_to_their_midpoints(backend: Any) -> None:
    """Part (b) of Theorem 27, which Karney (2024) stated as a conjecture."""
    rng, n = np.random.default_rng(33), 4000
    lat, lon = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, (2, n)))), rng.uniform(-180, 180, (2, n))
    # Many of them almost reach the antipode
    length = 1.9999e7 * (1.0 - rng.uniform(0.0, 1.0, (2, n)) ** 3)
    ends = [_DIRECT(lat[i], lon[i], rng.uniform(0.0, 360.0, n), length[i]) for i in (0, 1)]
    segments = [v for i in (0, 1) for v in (lat[i], lon[i], ends[i][0], ends[i][1])]
    with dromic.geodesic_backend(backend):
        hits = np.array(dromic.geodesic_segment_intersect(*segments))
        cross = np.isfinite(hits[0])
        assert np.count_nonzero(cross) > 800
        middles = []
        for i in (0, 1):
            azi, _, way = dromic.geodesic_inverse(*segments[4 * i : 4 * i + 4])
            middles.append((_DIRECT(lat[i], lon[i], azi, 0.5 * way), 0.5 * way))
        (p, half1), (q, half2) = middles
        near = np.array(dromic.geodesic_intersect(*p, *q))[:, cross]
    # The angle leaves the place uncertain
    off = np.hypot(near[2] - hits[2, cross] + half1[cross], near[3] - hits[3, cross] + half2[cross])
    assert np.median(off) <= 1e-8 and np.max(off) <= 1.0


@pytest.mark.parametrize("backend", _BACKENDS)
def test_ranges_and_options(backend: Any) -> None:
    x = (10.0, 20.0, 75.0, -5.0, 30.0, -104.0)
    long = (-2e8, 2e8)
    with dromic.geodesic_backend(backend):
        hits = _within(x, long, long)
        n = hits.shape[1]
        assert n > 180
        for k in (0, 1, 2, 7, 8, 9, 100, n, 10**9):
            assert np.array_equal(_within(x, long, long, max_hits=k), hits[:, :k])
        # Both ends belong to the range
        s1, s2 = hits[2:, n // 2]
        assert _within(x, (s1, s1), (s2, s2)).shape == (4, 1)
        assert _within(x, (s1 - 1.0, s1), (s2, 1e8)).shape == (4, 1)
        assert _within(x, (s1 + 1e-5, s1 + 1.0), (s2, s2)).shape == (4, 0)
        # More revolutions of the angles
        turned = (x[0], x[1] + 360e6, x[2] - 360e3, x[3], x[4], x[5] + 720.0)
        few = _within(x, (0.0, 2e7), (-2e7, 0.0))
        assert few.shape == (4, 1)
        assert np.max(np.abs(_within(turned, (0.0, 2e7), (-2e7, 0.0)) - few)) <= 1e-8
        # Integers, and the lower ends are 0 without a value
        lats, *_ = dromic.geodesic_intersections_within(10, 20, 75, -5, 30, 76, 10**8, 10**8)
        assert lats.dtype == np.float64 and lats.ndim == 1
        # Not valid
        for first in ((1.0, 0.0), (0.0, math.nan), (0.0, math.inf), (0.0, 1e13)):
            assert _within(x, first, long).shape == (4, 0)
            assert _within(x, long, first).shape == (4, 0)
        for i in range(6):
            for bad in (math.nan, math.inf):
                assert _within((*x[:i], bad, *x[i + 1 :]), long, long).shape == (4, 0)
        assert _within((90.1, *x[1:]), long, long).shape == (4, 0)
        for wrong in (-1, 1.5, True, "3"):
            with pytest.raises(ValueError, match="max_hits"):
                _within(x, long, long, max_hits=wrong)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_crossings_between_the_equator_and_the_end_of_a_range(backend: Any) -> None:
    """The geodesics have almost the same or almost opposite directions. Rounding errors of the
    longitudes move their crossing by many meters, also across the equator."""
    # Lengths from 50-digit arithmetic, and the sine of the angle
    known = [
        ((0.0, 0.0, 5.0, 0.0, 1e-14, 184.999999999), 63.53933458293009, 1.745e-11),
        (
            (
                0.0,
                -125.76091341293116,
                23.172037793660376,
                0.0,
                -125.76091341293119,
                203.1720377938245,
            ),
            1015.407339078006,
            2.865e-12,
        ),
    ]
    rng, n = np.random.default_rng(35), 600
    lon, azi = rng.uniform(-180.0, 180.0, n), rng.uniform(1.0, 89.0, n)
    small = 10.0 ** rng.uniform(-10.0, -7.0, n) * rng.choice([-1.0, 1.0], n)
    aside = 10.0 ** rng.uniform(-15.0, -12.0, n) * rng.uniform(-3.0, 3.0, n)
    back = 180.0 * rng.integers(0, 2, n)
    other, count = (-3e7, 3e7), 0
    with dromic.geodesic_backend(backend):
        for x, s1, sine in known:
            hits = _within(x, (1.0, 1e7), other)
            assert hits.shape == (4, 1), x
            assert abs(hits[2, 0] - s1) * sine < 1e-14
        for x in zip(0.0 * lon, lon, azi, 0.0 * lon, lon + aside, azi + back + small, strict=True):
            hits = _within(x, (-1e7, 1e7), other)
            for s1 in hits[2, (np.abs(hits[2]) > 3e-3) & (np.abs(hits[2]) < 1e6)]:
                # The two parts of a range have the same crossings as the whole range
                middle = 0.5 * s1
                parts = _within(x, (-1e7, middle), other), _within(x, (middle, 1e7), other)
                assert np.array_equal(np.concatenate(parts, axis=1), hits), (x, middle)
                count += 1
    assert count > 400


@pytest.mark.parametrize("backend", _BACKENDS)
def test_common_crossing_next_to_the_equator(backend: Any) -> None:
    """Geodesics that stay within some meters of the equator and cross it at the same point. A pass
    of the one takes the same longitude as a pass of the other one, up to rounding errors."""
    rng, n = np.random.default_rng(37), 20_000
    high = 10.0 ** rng.uniform(-8.0, -3.0, (2, n))
    far = rng.uniform(1.0, 85.0, (2, n))
    # Both segments run through the point (0, 0) by symmetry
    x = [v for h, w in zip(high, far, strict=True) for v in (-h, -w, h, w)]
    half = [0.5 * np.asarray(dromic.geodesic_inverse(*x[i : i + 4])[2]) for i in (0, 4)]
    slope = np.radians(high / np.sin(np.radians(far)))
    angle = np.abs(slope[0] - slope[1])
    clear = angle > 3e-12
    # The second geodesic starts at the common point
    closest = 1.362e-05, 89.69824704017273, 90.0, 0.0, 0.0, 89.9999864312
    around = (-2.5e7, 2.5e7)
    with dromic.geodesic_backend(backend):
        lat, lon, s1, s2 = np.array(dromic.geodesic_segment_intersect(*x))[:, clear]
        assert not np.any(np.isnan(lat))
        for s, middle in zip((s1, s2), half, strict=True):
            assert np.all(np.abs(s - middle[clear]) * angle[clear] < 1e-7)
        lat, lon, s1, s2 = dromic.geodesic_segment_intersect(
            -4.4e-06, -55.0, 4.4e-06, 55.0, -2.3e-06, -25.0, 2.3e-06, 25.0
        )
        assert abs(lon) < 1e-7 and s1 == pytest.approx(6122571.994, abs=0.1)
        s1, s2 = dromic.geodesic_intersect(*closest)[2:]
        assert s1 == pytest.approx(-9985163.186, abs=0.1) and s2 == pytest.approx(0.0, abs=0.1)
        hits = _within(closest, around, around)
        assert hits.shape == (4, 3) and hits[2, 0] == pytest.approx(s1, abs=1e-6)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_common_start_at_small_angles(backend: Any) -> None:
    """A common start is a crossing with both lengths 0, however small the angle is."""
    rng, n = np.random.default_rng(38), 4_000
    lat = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    lon, azi = rng.uniform(-180.0, 180.0, (2, n))
    other = azi + 10.0 ** rng.uniform(-10.0, -4.0, n) * rng.choice([-1.0, 1.0], n)
    ends = [
        dromic.geodesic_direct(lat, lon, a, rng.uniform(1e3, 1.5e7, n))[:2] for a in (azi, other)
    ]
    one, two = (dromic.geodesic_inverse(lat, lon, *end)[0] for end in ends)
    clear = np.abs(np.sin(np.radians(one - two))) > 3e-12
    with dromic.geodesic_backend(backend):
        hits = np.array(dromic.geodesic_intersect(lat, lon, azi, lat, lon, other))
        assert np.array_equal(hits, np.array([lat, lon, 0.0 * lat, 0.0 * lat]))
        hits = np.array(dromic.geodesic_segment_intersect(lat, lon, *ends[0], lat, lon, *ends[1]))
        assert np.all(hits[2:, clear] == 0.0)
        for i in range(0, n, 20):
            x = lat[i], lon[i], azi[i], lat[i], lon[i], other[i]
            assert np.array_equal(_within(x, (0.0, 1e7), (0.0, 1e7))[2:], np.zeros((2, 1)))


@pytest.mark.parametrize("backend", _BACKENDS)
def test_common_end_of_two_segments(backend: Any) -> None:
    """A common end of two segments is their crossing for every angle above the limit, with exactly
    the given coordinates and the lengths up to it. The segments can start or end there, and the
    second one can also continue the first one like the next leg of a route."""
    rng, n = np.random.default_rng(40), 6_000
    lat = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    lat[: n // 10] = 0.0
    lat[n // 10 : n // 5] = np.copysign(90.0, lat[n // 10 : n // 5])
    lon, azi = rng.uniform(-180.0, 180.0, (2, n))
    # The same place in other coordinates. A turn is exact for longitudes with a few digits
    lon[::7] = np.rint(lon[::7] * 1024.0) / 1024.0
    there = np.where(np.arange(n) % 7 == 0, lon - np.copysign(360.0, lon), lon)
    there = np.where(abs(lat) == 90.0, rng.uniform(-180.0, 180.0, n), there)
    angle = 10.0 ** rng.uniform(-10.0, 1.0, n) * rng.choice([-1.0, 1.0], n)
    ways = 10.0 ** rng.uniform(3.0, 7.29, (2, n))
    other = azi + angle + rng.choice([0.0, 180.0], n)
    a = dromic.geodesic_direct(lat, lon, azi, ways[0])[:2]
    b = dromic.geodesic_direct(lat, lon, other, ways[1])[:2]
    p, q = (lat, lon), (lat, there)
    way1, way2 = dromic.geodesic_distance(*p, *a), dromic.geodesic_distance(*q, *b)
    with dromic.geodesic_backend(backend):
        for one, two, s1, s2 in (
            ((*p, *a), (*q, *b), 0.0 * way1, 0.0 * way2),
            ((*a, *p), (*b, *q), way1, way2),
            ((*a, *p), (*q, *b), way1, 0.0 * way2),
            ((*p, *a), (*b, *q), 0.0 * way1, way2),
        ):
            hits = np.array(dromic.geodesic_segment_intersect(*one, *two))
            assert np.array_equal(hits[:2], [lat, lon])
            assert np.all(np.abs(hits[2:] - [s1, s2]) <= 1e-8)
            assert np.array_equal(hits[2:] == 0.0, np.array([s1, s2]) == 0.0)
            for i in range(0, n, n // 50):
                x = [float(v[i]) for v in (*one, *two)]
                single = dromic.geodesic_segment_intersect(*x)
                assert single[:2] == (lat[i], lon[i])
                assert abs(single[2] - s1[i]) <= 1e-8 and abs(single[3] - s2[i]) <= 1e-8
        # Two segments with both ends in common, and two parts of one geodesic
        poles = 90.0, 10.0, -90.0, 10.0, 90.0, 50.0, -90.0, 50.0
        assert abs(dromic.geodesic_segment_intersect(*poles)[0]) == 90.0
        for x in (
            (1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0),
            (0.0, 0.0, 0.0, 10.0, 0.0, 10.0, 0.0, 25.0),
            (0.0, 7.0, 10.0, 7.0, 10.0, 7.0, 25.0, 7.0),
        ):
            assert np.all(np.isnan(dromic.geodesic_segment_intersect(*x)))
            columns = [np.array([v, v]) for v in x]
            assert np.all(np.isnan(dromic.geodesic_segment_intersect(*columns)))


@pytest.mark.parametrize("backend", _BACKENDS)
def test_segments_that_touch_each_other_on_the_equator(backend: Any) -> None:
    """One segment starts exactly where the other one crosses the equator, or on a segment of the
    equator. Rounding errors and the sign of a zero decide on which side of the equator this
    crossing lies."""
    rng, n = np.random.default_rng(41), 3_000
    zero, lon = np.zeros(n), np.rint(rng.uniform(-180.0, 180.0, n))
    azi = rng.uniform(-180.0, 180.0, n)
    # Every third segment is a part of a meridian, and every third one a part of the equator
    azi[::3] = 180.0 * np.rint(azi[::3] / 180.0)
    azi[1::3] = np.copysign(90.0, azi[1::3])
    length, part = rng.uniform(1.5e7, 1.98e7, n), rng.uniform(0.01, 0.99, n)
    start = np.array(dromic.geodesic_direct(zero, lon, azi, -part * length)[:2])
    end = np.array(dromic.geodesic_direct(zero, lon, azi, (1.0 - part) * length)[:2])
    signed = np.copysign(0.0, rng.uniform(-1.0, 1.0, (3, n)))
    turn = np.copysign(rng.uniform(170.0, 179.3, n), azi)
    start[:, 1::3] = np.array([signed[0], lon - part * turn])[:, 1::3]
    end[:, 1::3] = np.array([signed[1], lon + (1.0 - part) * turn])[:, 1::3]
    turn, other = rng.uniform(10.0, 170.0, n), rng.uniform(1e5, 1.98e7, n)
    branch = signed[2], lon, *dromic.geodesic_direct(zero, lon, azi + turn, other)[:2]
    with dromic.geodesic_backend(backend):
        for one, two, i in (((*start, *end), branch, 3), (branch, (*start, *end), 2)):
            hits = np.array(dromic.geodesic_segment_intersect(*one, *two))
            assert np.all(np.abs(hits[0]) <= 1e-11) and np.all(hits[i] <= 1e-6)
            for k in range(0, n, 40):
                single = dromic.geodesic_segment_intersect(*(float(v[k]) for v in (*one, *two)))
                assert abs(single[0]) <= 1e-11 and single[i] <= 1e-6


@pytest.mark.parametrize("backend", _BACKENDS)
def test_small_angles_at_the_far_ends_of_long_segments(backend: Any) -> None:
    """Two segments meet at a small angle almost opposite to their starts. The great circles can
    cross far away from there. Version 1.1.0 missed some of these crossings (Theorem 29)."""
    rng, n = np.random.default_rng(42), 20_000
    lat = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    lon, azi = rng.uniform(-180.0, 180.0, (2, n))
    turn = 10.0 ** rng.uniform(-1.0, 1.0, n) + 180.0 * (rng.random(n) < 0.75)
    before = rng.uniform(1.6e7, 1.9e7, (2, n))
    behind = rng.uniform(1e4, 1.925e7 - before)
    ends = [
        dromic.geodesic_direct(lat, lon, a, way)[:2]
        for i, a in enumerate((azi, azi + turn))
        for way in (-before[i], behind[i])
    ]
    x = np.concatenate(ends)
    with dromic.geodesic_backend(backend):
        hits = np.array(dromic.geodesic_segment_intersect(*x))
        assert np.all(np.isfinite(hits))
        assert np.max(np.abs(hits[2:] - before) * np.abs(np.sin(np.radians(turn)))) <= 1e-6
        for k in range(0, n, 100):
            assert math.isfinite(dromic.geodesic_segment_intersect(*map(float, x[:, k]))[0])


@pytest.mark.parametrize("backend", _BACKENDS)
def test_largest_sum_of_both_lengths(backend: Any) -> None:
    rng, size = np.random.default_rng(36), 9e7
    with dromic.geodesic_backend(backend):
        for i, x in enumerate(_pairs(rng, 80).T):
            ranges = [(-size, size), (-size, size)]
            if i % 3 == 0:
                ranges = [tuple(np.sort(rng.uniform(-size, size, 2))) for _ in range(2)]
            hits = _within(x, *ranges)
            sums = np.abs(hits[2:]).sum(axis=0)
            for most in (-1.0, 0.0, 1e6, 2e7, rng.uniform(0.0, 2.0 * size), 3.0 * size):
                # Small angles leave the lengths uncertain
                if np.min(np.abs(sums - most), initial=1.0) >= 1e-3:
                    short = _within(x, *ranges, sum_max=most)
                    assert np.array_equal(short, hits[:, sums <= most]), (x, ranges, most)
            assert np.array_equal(_within(x, *ranges, sum_max=None), hits)
        assert _within(x, *ranges, sum_max=math.nan).shape == (4, 0)
        assert np.array_equal(_within(x, *ranges, sum_max=math.inf), hits)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_special_geodesics(backend: Any) -> None:
    around = (-3e7, 3e7)
    with dromic.geodesic_backend(backend):
        # Two meridians cross at the poles, and nowhere else
        hits = _within((10.0, 0.0, 0.0, 20.0, 50.0, 180.0), around, around)
        assert hits.shape == (4, 5) and np.all(np.abs(hits[0]) == 90.0)
        # The equator and a meridian
        hits = _within((0.0, 0.0, 90.0, 0.0, 50.0, 0.0), (0.0, 4e7), (0.0, 4e7))
        assert hits.shape == (4, 2) and np.all(hits[0] == 0.0)
        # A geodesic crosses itself, but the equator does not
        around = (-4.1e7, 4.1e7)
        hits = _within((30.0, 0.0, 90.0, 30.0, 0.0, 90.0), around, around)
        assert hits.shape[1] > 0 and np.all(np.abs(hits[2] - hits[3]) > 1e6)
        assert _within((0.0, 0.0, 90.0, 0.0, 77.0, -90.0), around, around).shape == (4, 0)
        # No point of the same geodesic is a nearest crossing
        assert np.all(np.isnan(dromic.geodesic_intersect(30.0, 0.0, 90.0, 30.0, 0.0, 90.0)))


@pytest.mark.skipif(len(_BACKENDS) < 2, reason="needs both backends")
def test_both_backends_have_the_same_crossings() -> None:
    size = 1e8
    for y in _pairs(np.random.default_rng(34), 60).T:
        with dromic.geodesic_backend("numpy"):
            one = _within(y, (-size, size), (0.0, size))
        with dromic.geodesic_backend("rust"):
            two = _within(y, (-size, size), (0.0, size))
        assert one.shape == two.shape and one.shape[1] > 10
        assert np.max(_gap(y, one)) <= 1e-7 and np.max(_gap(y, two)) <= 1e-7


@pytest.mark.parametrize("backend", _BACKENDS)
def test_max_hits_does_not_stop_early_across_pass_boundary(backend: Any) -> None:
    """With a wide second range (> 2,048 pairs per pass) and small crossing angle (large blur),
    limiting ``max_hits`` must still visit the next pass until its lower bound exceeds the
    ``max_hits``-th smallest ``s1`` (matching Rust's ``List::full`` rule)."""
    # Small angle at the equator gives a large blur (~1 pass) and a wide second range forces
    # flushing inside the first pass before pass h1 + 1 is visited.
    pair = (0.0, 0.0, 45.0, 0.0, 1e-13, 45.0 + 1e-8)
    first = (1.99e7, 2.2e7)
    second = (-1.1e11, 1.1e11)
    with dromic.geodesic_backend(backend):
        full = _within(pair, first, second, max_hits=64)
        assert full.shape[1] >= 10
        for limit in (1, 3, 5, 10):
            capped = _within(pair, first, second, max_hits=limit)
            assert np.array_equal(capped, full[:, :limit]), (backend, limit)
    if len(_BACKENDS) >= 2:
        with dromic.geodesic_backend("numpy"):
            np_hits = _within(pair, first, second, max_hits=5)
        with dromic.geodesic_backend("rust"):
            rs_hits = _within(pair, first, second, max_hits=5)
        assert np_hits.shape == rs_hits.shape == (4, 5)
        # 1 ULP at s2 ~ 1.1e11 m is ~2.4e-5 m, so compare relative to arc length
        assert np.allclose(np_hits[2], rs_hits[2], rtol=1e-13, atol=1e-6)
        assert np.allclose(np_hits[3], rs_hits[3], rtol=1e-13, atol=1e-6)
