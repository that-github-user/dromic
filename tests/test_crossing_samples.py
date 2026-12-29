"""Crossings of a geodesic and a loxodrome from fixed samples, without iteration.

Checks the solver of ``_rhumb_geodesic_intersect`` and ``_crossing_samples`` (and its Rust mirror)
against crossings computed in 240-bit arithmetic, one for each form of the crossing function and
each kind of ellipsoid, and the rule that end points shared by two segments are reported exactly
once.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any, NamedTuple

import numpy as np
import pytest

import dromic
from dromic import _crossing_samples as cs

_BACKENDS = ["numpy", *(["rust"] if importlib.util.find_spec("dromic_rs") is not None else [])]
_ELLIPSOIDS = {
    "wgs84": dromic.Ellipsoid(6378137.0, 1.0 / 298.257223563),
    "sphere": dromic.Ellipsoid(6371000.0, 0.0),
    "oblate": dromic.Ellipsoid(6378137.0, 0.01),
    "prolate": dromic.Ellipsoid(6378137.0, -0.01),
}


class _Case(NamedTuple):
    """Two lines ``(lat, lon, azimuth)``, a window, and all crossings ``(lat, lon, s_g, s_r)``."""

    ellipsoid: str
    geodesic: tuple[float, float, float]
    loxodrome: tuple[float, float, float]
    s_geod: tuple[float, float]
    s_rhumb_max: float | None
    crossings: list[tuple[float, float, float, float]]
    tol_m: float = 2e-8


# Reference values from 240-bit arithmetic for exactly the given binary64 inputs
_CASES = {
    "flat loxodrome": _Case(
        "wgs84",
        (12.0, 5.0, 63.0),
        (-20.0, 40.0, 12.0),
        (-2e7, 2e7),
        3e7,
        [(27.552312336640508, 50.370697778990134, 5023179.5305388272, 5378735.3839799315)],
    ),
    "between the slopes at which the variable may change": _Case(
        "oblate",
        (30.0, -10.0, 48.0),
        (5.0, 60.0, 30.6),
        (-2e7, 2e7),
        3e7,
        [(44.323197889595512, 85.927615087868347, 8197733.2905430766, 5014300.695144292)],
    ),
    "slightly flatter than the geodesic at the equator": _Case(
        "wgs84",
        (0.0, 0.0, 45.0),
        (1.0, 1.2, 44.0),
        (-2e7, 2e7),
        3e7,
        [(6.3046301260078348, 6.3006843162634034, 987927.31416246505, 815447.31469980162)],
        5e-8,
    ),
    "near triple contact": _Case(
        "wgs84",
        (0.0, 0.0, 45.0),
        (0.0, 0.0, 45.01),
        (-1e7, 1e7),
        3e7,
        [
            (-1.859699173154312, -1.8482234583452102, -290863.44078563765, -290863.44432900945),
            (0.0, 0.0, 0.0, 0.0),
            (1.859699173154312, 1.8482234583452102, 290863.44078563765, 290863.44432900945),
        ],
        1e-6,
    ),
    "steep loxodrome, prolate": _Case(
        "prolate",
        (-25.0, 100.0, 120.0),
        (10.0, 80.0, 70.0),
        (-2e7, 2e7),
        4e7,
        [(2.7857034761625923, 59.645783293886709, -5373160.1436154079, -2394292.012855845)],
    ),
    "steep loxodrome, sphere": _Case(
        "sphere",
        (40.0, 0.0, 290.0),
        (15.0, -30.0, 280.0),
        (-2e7, 2e7),
        4e7,
        [
            (-0.95415091519988726, 61.469484639030419, -7694540.8788914615, -10216177.702103905),
            (25.019596847010792, -90.572323473216628, 8299350.0138513707, 6416009.3781599887),
            (-26.159651850603169, -150.14280195224234, 16857881.375463899, -26356420.95261097),
        ],
        4e-8,
    ),
    "geodesic near a pole": _Case(
        "wgs84",
        (50.0, 20.0, 0.3),
        (30.0, -70.0, 40.0),
        (0.0, 1.2e7),
        3e7,
        [
            (80.063539460818433, 20.869470001927603, 3351550.8609107924, 7273887.7620336898),
            (89.576702615851246, 172.71047058090218, 4503179.6789072184, 8660819.3953901399),
        ],
    ),
    "geodesic near the equator": _Case(
        "oblate",
        (0.5, 10.0, 90.5),
        (3.0, 0.0, 110.0),
        (-2e7, 2e7),
        3e7,
        [(0.52887060545722342, 6.6580834000929121, -372019.08483243367, 788314.83310181776)],
    ),
    "spiral": _Case(
        "wgs84",
        (10.0, 0.0, 50.0),
        (20.0, 0.0, 89.9),
        (0.0, 5e5),
        None,
        [
            (10.248337893051492, 0.29896541273894289, 42756.371259165309, -618246478.18290257),
            (10.871337002481676, 1.0525585424623742, 150233.24913444291, -578763409.11760128),
            (11.493027721668872, 1.8099802025585894, 257809.29034250352, -539361668.11502719),
            (12.113339369711911, 2.5714929209692285, 365493.76618899655, -500045659.13095808),
            (12.732202102937832, 3.3373669643068369, 473296.60714078409, -460819735.69848537),
        ],
        4e-7,
    ),
    "meridian": _Case(
        "prolate",
        (-35.0, -60.0, 75.0),
        (20.0, 30.0, 180.0),
        (-2e7, 2e7),
        3e7,
        [(17.500778408582033, 29.999999999999996, 11172031.443339771, 282921.22770609282)],
    ),
}


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("name", _CASES)
def test_crossings_agree_with_240_bit_arithmetic(name: str, backend: Any) -> None:
    """All crossings of a window, in order, with nanometer accuracy."""
    case = _CASES[name]
    ell = _ELLIPSOIDS[case.ellipsoid]
    with dromic.geodesic_backend(backend):
        hits = np.column_stack(
            ell.geodesic_rhumb_intersections_within(
                *case.geodesic,
                *case.loxodrome,
                case.s_geod[1],
                s_geod_min=case.s_geod[0],
                s_rhumb_max=case.s_rhumb_max,
            )
        )
    assert hits.shape == (len(case.crossings), 4), f"{name}: {len(hits)} crossings"
    for hit, ref in zip(hits, case.crossings, strict=True):
        north = math.radians(hit[0] - ref[0]) * ell.a
        east = math.radians((hit[1] - ref[1] + 180.0) % 360.0 - 180.0) * ell.a
        gap = math.hypot(north, east * math.cos(math.radians(ref[0])))
        assert gap <= case.tol_m, f"{name}: position off by {gap:.2e} m"
        assert abs(hit[2] - ref[2]) <= case.tol_m, f"{name}: s_geod off by {hit[2] - ref[2]:.2e} m"
        assert abs(hit[3] - ref[3]) <= case.tol_m, f"{name}: s_rhumb off by {hit[3] - ref[3]:.2e} m"


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("scale_deg", [30.0, 1.0, 1e-2, 1e-4])
def test_exactly_shared_end_points_are_reported_once(scale_deg: float, backend: Any) -> None:
    """Route legs that meet at a waypoint cross there, at any angle and on any scale."""
    rng = np.random.default_rng(20261223)
    for _ in range(60):
        p = (float(rng.uniform(-50.0, 50.0)), float(rng.uniform(-180.0, 180.0)))
        q, r = (
            (p[0] + scale_deg * float(u), p[1] + scale_deg * float(v))
            for u, v in rng.uniform(-1.0, 1.0, (2, 2))
        )
        # Geodesic and loxodrome segments by end points, and the points that they share
        for g1, g2, r1, r2, shared in (
            (p, q, p, q, (p, q)),
            (q, p, p, q, (q, p)),
            (p, q, p, r, (p,)),
            (q, p, p, r, (p,)),
            (p, q, r, p, (p,)),
            (q, p, r, p, (p,)),
        ):
            with dromic.geodesic_backend(backend):
                lat, lon, s_g, s_r = dromic.geodesic_rhumb_segment_intersections(*g1, *g2, *r1, *r2)
                len_g = dromic.geodesic_distance_scalar(*g1, *g2)
                len_r = dromic.rhumb_distance_scalar(*r1, *r2)
            assert np.all(np.diff(s_g) >= 0.0)
            for point in shared:
                gap = np.hypot(lat - point[0], (lon - point[1] + 180.0) % 360.0 - 180.0)
                at = np.flatnonzero(gap * 111_200.0 < 1e-2)
                assert len(at) == 1, f"{g1} {g2} {r1} {r2}: {len(at)} crossings at {point}"
                i = at[0]
                assert s_g[i] == (0.0 if point == g1 else pytest.approx(len_g, abs=1e-8))
                assert s_r[i] == (0.0 if point == r1 else pytest.approx(len_r, abs=1e-8))


@pytest.mark.parametrize("backend", _BACKENDS)
def test_segments_agree_with_an_enumeration_of_both_lines(backend: Any) -> None:
    """The early rejection by longitudes and latitudes leaves out no crossing."""
    rng = np.random.default_rng(20261223)
    crossed = 0
    for i in range(300):
        # Four end points, near each other, across the antimeridian, or with nearly equal longitudes
        center = rng.uniform((-85.0, -180.0), (85.0, 180.0))
        points = center + 10.0 ** rng.uniform(-2.0, 0.0) * rng.uniform(-1.0, 1.0, (4, 2)) * (
            60,
            179,
        )
        points[:, 0] = np.clip(points[:, 0], -89.9, 89.9)
        if i % 3 == 1:
            points[:, 1] = 179.9 + rng.uniform(0.0, 0.2, 4)
        elif i % 3 == 2:
            points[2:, 1] = points[:2, 1] + rng.uniform(-0.2, 0.2, 2)
        g1, g2, r1, r2 = (tuple(map(float, p)) for p in points)
        with dromic.geodesic_backend(backend):
            segments = dromic.geodesic_rhumb_segment_intersections(*g1, *g2, *r1, *r2)
            azi_g, _, len_g = dromic.geodesic_inverse(*g1, *g2)
            azi_r, len_r = dromic.rhumb_inverse(*r1, *r2)
            lines = dromic.geodesic_rhumb_intersections_within(
                *g1, azi_g, *r1, azi_r, len_g, s_rhumb_max=len_r
            )
        # Apart from the end points, where the tolerances of the two queries differ
        inside = [
            hits[2][
                (np.minimum(hits[2], hits[3]) > 1e-3)
                & (hits[2] < len_g - 1e-3)
                & (hits[3] < len_r - 1e-3)
            ]
            for hits in (segments, lines)
        ]
        assert len(inside[0]) == len(inside[1]), f"{g1} {g2} {r1} {r2}"
        np.testing.assert_allclose(inside[0], inside[1], rtol=0.0, atol=1e-6)
        crossed += len(inside[0])
    assert crossed > 50


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("lon_r1", [-180.0, -90.0, 0.0, 90.0, 180.0])
def test_loxodrome_segments_over_half_a_turn(lon_r1: float, backend: Any) -> None:
    """A longitude difference of exactly 180 degrees, among others from the antimeridian."""
    rng = np.random.default_rng(20261223)
    crossed = 0
    for _ in range(150):
        r1 = (float(rng.integers(-5, 6) * 15), lon_r1)
        r2 = (r1[0] + float(rng.choice([-15, 15, 30])), lon_r1 + float(rng.choice([-180, 180])))
        g1, g2 = (
            (float(lat), float(lon)) for lat, lon in rng.uniform((-70, -180), (70, 180), (2, 2))
        )
        with dromic.geodesic_backend(backend):
            azi_g, _, len_g = dromic.geodesic_inverse(*g1, *g2)
            azi_r, len_r = dromic.rhumb_inverse(*r1, *r2)
            segments = dromic.geodesic_rhumb_segment_intersections(*g1, *g2, *r1, *r2)
            lines = dromic.geodesic_rhumb_intersections_within(
                *g1, azi_g, *r1, azi_r, len_g, s_rhumb_max=len_r
            )
        ahead = lines[3] >= 0.0
        assert len(segments[0]) == np.count_nonzero(ahead), f"{g1} {g2} {r1} {r2}"
        np.testing.assert_allclose(segments[2], lines[2][ahead], rtol=0.0, atol=1e-6)
        crossed += len(segments[0])
    assert crossed > 10


@pytest.mark.parametrize("backend", _BACKENDS)
def test_forward_query_from_a_crossing_returns_it(backend: Any) -> None:
    """A query that starts at the result of another query finds the same crossing again."""
    rng = np.random.default_rng(20261223)
    for _ in range(150):
        lat_g, lon_g, lat_r, lon_r = rng.uniform((-80, -180, -80, -180), (80, 180, 80, 180))
        azi_g, azi_r = rng.uniform(-180.0, 180.0, 2)
        lines = (lat_g, lon_g, azi_g, lat_r, lon_r, azi_r)
        with dromic.geodesic_backend(backend):
            closest = dromic.geodesic_rhumb_intersect_scalar(*lines)
            first = dromic.geodesic_rhumb_intersect_next_scalar(*lines)
            for hit in (closest, first):
                again = dromic.geodesic_rhumb_intersect_next_scalar(*lines, s_geod_min=hit[2])
                assert again == pytest.approx(hit, rel=1e-13, abs=5e-8), lines


@pytest.mark.parametrize("backend", _BACKENDS)
def test_segments_on_one_curve_have_no_isolated_crossing(backend: Any) -> None:
    """Shared end points do not count if both segments lie on the equator or on one meridian."""
    with dromic.geodesic_backend(backend):
        for q in ((0.0, 0.0, 0.0, 40.0), (-10.0, 25.0, 35.0, 25.0)):
            assert len(dromic.geodesic_rhumb_segment_intersections(*q, *q)[0]) == 0
        # A steep loxodrome that leaves the meridian at the shared end point
        lat, lon, _, s_r = dromic.geodesic_rhumb_segment_intersections(
            -30.0, 5.0, 60.0, 5.0, -29.0, 5.000001, 60.0, 5.0
        )
    assert (lat.tolist(), lon.tolist()) == ([60.0], [5.0])
    assert s_r[0] > 9e6


@pytest.mark.skipif(len(_BACKENDS) < 2, reason="needs both backends")
def test_windows_over_a_pole_have_the_same_crossings_in_both_backends() -> None:
    """Near a pole the crossings are closer than the merging distance, on both sides of the pole."""
    rng = np.random.default_rng(20261223)
    for i in range(60):
        lat_g, lon_g, lat_r, lon_r = rng.uniform((-75, -180, -75, -180), (75, 180, 75, 180))
        azi_g = 180.0 * float(rng.integers(2))
        course = 90.0 + 180.0 * float(rng.integers(2)) + rng.uniform(-14.0, 14.0)
        lines = (lat_g, lon_g, azi_g, lat_r, lon_r, course)
        s_geod_max = rng.uniform(1.8e7, 3.9e7)
        hits = []
        for backend in ("numpy", "rust"):
            with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
                hits.append(
                    dromic.geodesic_rhumb_intersections_within(*lines, s_geod_max, max_hits=8192)
                )
        assert len(hits[0][2]) == len(hits[1][2]), f"pair {i}: {lines}"
        np.testing.assert_allclose(hits[0][2], hits[1][2], rtol=0.0, atol=1e-6)
        gaps = np.hypot(np.diff(hits[0][2]), np.diff(hits[0][3]))
        assert gaps.size == 0 or gaps.min() > 1e-5


@pytest.mark.parametrize("f", [1.0 / 298.257223563, 0.01, -0.01, 0.0])
def test_isometric_series_agrees_with_the_closed_form(f: float) -> None:
    """``psi = atanh(x) - sum_i e^2 c_i x^(2i+1)`` for ``x = sin(beta)``."""
    e2 = f * (2.0 - f)
    iso = cs.isometric_series(e2)
    for x in np.linspace(-0.95, 0.95, 39).tolist():
        tan_phi = x / math.sqrt(1.0 - x * x) / (1.0 - f)
        sin_phi = tan_phi / math.hypot(1.0, tan_phi)
        e = math.sqrt(abs(e2))
        ellipsoidal = -e * math.atanh(e * sin_phi) if f >= 0.0 else e * math.atan(e * sin_phi)
        closed = math.asinh(tan_phi) + ellipsoidal
        assert math.atanh(x) - cs.isometric_correction(iso, x) == pytest.approx(closed, abs=2e-15)


def test_sample_points_are_chebyshev_points() -> None:
    """Sixteen points and weights of the quotient, in ascending order."""
    x = np.array([math.cos((2 * j - 1) * math.pi / 32.0) for j in range(16, 0, -1)])
    w = np.array([(-1.0) ** j * math.sin((2 * j - 1) * math.pi / 32.0) for j in range(16, 0, -1)])
    np.testing.assert_allclose(cs._NODES, x, atol=1e-16)
    np.testing.assert_allclose(cs._WEIGHTS, w, atol=1e-16)
