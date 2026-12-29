"""Slopes of rhumb lines and of the direct problems, which gradients of PyTorch tensors use."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dromic
from dromic._geodesic import geodesic_direct_slopes
from dromic._geodesic_numpy import geodesic_direct_slopes_numpy, make_geodesic_ellipsoid_params
from dromic._rhumb_slopes import (
    rhumb_direct_slopes,
    rhumb_direct_slopes_numpy,
    rhumb_slopes,
    rhumb_slopes_numpy,
)

RUST = importlib.util.find_spec("dromic_rs") is not None
BACKENDS = ["numpy"] + (["rust"] if RUST else [])
BODIES = (
    dromic.WGS84,
    dromic.FAI_SPHERE,
    dromic.Ellipsoid(6_378_137.0, 1.0 / 300.0),
    dromic.Ellipsoid(3_000.0, 0.01),
    dromic.Ellipsoid(6.4e6, -0.008),
)


class _engine:
    """Both kinds of lines come from the same engine."""

    def __init__(self, name: Any) -> None:
        self.contexts = dromic.rhumb_backend(name), dromic.geodesic_backend(name)

    def __enter__(self) -> None:
        for context in self.contexts:
            context.__enter__()

    def __exit__(self, *args: Any) -> None:
        for context in self.contexts:
            context.__exit__(*args)


def _pairs(n: int, seed: int = 1) -> list[Any]:
    """Pairs of points at all distances, some of them on one parallel or meridian."""
    rng = np.random.default_rng(seed)
    lat1, lon1 = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))), rng.uniform(-180.0, 180.0, n)
    size, azi = 10.0 ** rng.uniform(-6.0, 2.0, n), rng.uniform(0.0, 2.0 * np.pi, n)
    lat2, lon2 = np.clip(lat1 + size * np.cos(azi), -89.999, 89.999), lon1 + size * np.sin(azi)
    kind = np.arange(n) % 9
    return [lat1, lon1, np.where(kind == 1, lat1, lat2), np.where(kind == 2, lon1, lon2)]


def _lines(n: int, seed: int = 2) -> list[Any]:
    """Starts, azimuths, and lengths, some to the four winds, and some without a length."""
    rng = np.random.default_rng(seed)
    lat, lon = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))), rng.uniform(-180.0, 180.0, n)
    kind = np.arange(n) % 9
    azi = np.where(kind == 1, 90.0 * rng.integers(0, 4, n), rng.uniform(0.0, 360.0, n))
    s12 = np.where(kind == 2, 0.0, 10.0 ** rng.uniform(0.0, 7.2, n) * rng.choice([-1.0, 1.0], n))
    return [lat, lon, azi, s12]


# Lines, and the slopes of their results, from differences with 50 digits
_RHUMB_LINES: Any = (
    (
        (-11.773495266668448, -90.05564498053486, -83.18945363077547, 37.501738862806775),
        (115566.16239236388, 101130.32377347823, 34464.89505859224),
        (0.19204385054311235, -1.5954564156203994, -0.22178553002343687),
    ),
    (
        (-81.3186494589392, -138.67019175530797, -81.31865197206675, -138.67019116604615),
        (111598.369581375, -111598.36955597915, 596.3320485526624),
        (805983.7382221782, -805983.9698259211, -3437419.776992215),
    ),
    (
        (-69.00744967154083, 83.67938021197034, -69.00744967154083, -162.59380106271155),
        (103359.45606761388, 103359.45606761388, 39996.69023069336),
        (1.4050838117174138, -1.4050838117174138, 0.0),
    ),
    (
        (20.65653652471549, -102.44949858929111, 20.65653657683676, 50.718025846756944),
        (-52203.15423212286, -52203.15420623829, 104206.38698416043),
        (0.3974281521470226, -0.3974281522849213, 1.3524054617509827e-10),
    ),
)
_RHUMB_ENDS: Any = (
    (
        (39.77424812120009, -90.05564498053486, 56.78737287869056, 67576.04151399966),
        (0.9999423265680306, -0.008886772596601972, 4.933032176840699e-06),
        (0.00962919988410435, 0.007515871322813372, 9.812889918307018e-06),
    ),
    (
        (0.0, -102.44949858929111, 260.2201058801641, 1157483.0001697016),
        (0.9999903320232293, 0.18004290923228033, -1.536180562386159e-06),
        (0.002757570834846179, -0.03050019552561569, -8.856841939143828e-06),
    ),
    (
        (-81.3186494589392, -138.67019175530797, 266.86654464018466, 0.0),
        (1.0, 0.0, -4.895021701723517e-07),
        (0.0, 0.0, -5.923141873767963e-05),
    ),
)
_GEODESIC_ENDS: Any = (
    (
        (39.77424812120009, -90.05564498053486, 56.78737287869056, 67576.04151399966),
        (0.9998755314484641, -0.008929591062962627, 4.876914627934918e-06),
        (0.009708532411731738, 0.0074906232096859605, 9.860079300925478e-06),
        (0.015105777029331358, 1.0047692675863809, 6.351863406867284e-06),
    ),
    (
        (0.0, -102.44949858929111, 260.2201058801641, 1157483.0001697016),
        (0.9839240881234925, 0.17913443328688328, -1.511499672182555e-06),
        (0.005457447147919141, -0.030177975396250282, -8.860989476755115e-06),
        (-0.1780204180275156, 0.9843993657703801, 2.734741498234559e-07),
    ),
    (
        (-81.3186494589392, -138.67019175530797, 266.86654464018466, 0.0),
        (1.0, 0.0, -4.895021701723517e-07),
        (0.0, 0.0, -5.923141873767963e-05),
        (0.0, 1.0, 5.855280846036825e-05),
    ),
)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("function", "table", "values", "per_meter"),
    [
        (lambda *x: rhumb_slopes(*x, azimuths=True, lengths=True), _RHUMB_LINES, 2, 1.0),
        (rhumb_direct_slopes, _RHUMB_ENDS, 2, 1.1e5),
        (geodesic_direct_slopes, _GEODESIC_ENDS, 3, 1.1e5),
    ],
)
def test_slopes_are_exact(
    backend: str, function: Callable[..., Any], table: Any, values: int, per_meter: float
) -> None:
    units = np.array([1.0, 1.0, per_meter])
    with _engine(backend):
        found = function(*np.array([row[0] for row in table]).T)
    for i, (_, *exact) in enumerate(table):
        for k, want in enumerate(exact):
            got = np.array([v[i] for v in found[values + 3 * k : values + 3 * k + 3]])
            error = np.max(np.abs(got - want) * units) / np.max(np.abs(want) * units)
            assert error <= 2e-15, (i, k, got, want)


@pytest.mark.parametrize("backend", BACKENDS)
def test_results_are_those_without_slopes(backend: str) -> None:
    """To the last digit, and for arrays that share values up to rounding errors."""
    pairs, lines = _pairs(3000), _lines(3000)
    lines[0][:3], lines[0][3:5] = (90.0, -90.0, np.nan), 95.0
    pairs[0][:3], pairs[3][3:5] = (90.0, -90.0, np.nan), np.inf
    with _engine(backend):
        for body in BODIES:
            a, f, ell = body.a, body.f, body._body()
            for shaped, limit in (
                (lambda x: x, 0.0),
                (lambda x: [v[7:8] for v in x], 0.0),
                (lambda x: [x[0][:1], x[1][:1], *(v[:40] for v in x[2:])], 1.0),
                (lambda x: [*(v[:30, None] for v in x[:2]), *(v[:40] for v in x[2:])], 1.0),
            ):
                x, y = shaped(pairs), shaped(lines)
                with np.errstate(invalid="ignore"):
                    cases = (
                        (rhumb_direct_slopes(*y, ell=ell), body.rhumb_direct(*y)),
                        (geodesic_direct_slopes(*y, a=a, f=f), body.geodesic_direct(*y)),
                        (
                            rhumb_slopes(*x, azimuths=True, lengths=True, ell=ell),
                            body.rhumb_inverse(*x),
                        ),
                        (
                            rhumb_slopes(*x, azimuths=True, lengths=False, ell=ell),
                            (body.rhumb_azimuth(*x),),
                        ),
                        (
                            rhumb_slopes(*x, azimuths=False, lengths=True, ell=ell),
                            (body.rhumb_distance(*x),),
                        ),
                    )
                for found, want in cases:
                    assert len(found) == 4 * len(want)
                    for k, value in enumerate(want):
                        size = 1e-8 if np.any(value > 400.0) else 2e-13
                        np.testing.assert_allclose(
                            found[k], value, rtol=1e-15 * limit, atol=size * limit
                        )
                    assert all(v.shape == want[0].shape for v in found)
                    # No slope is infinite or unknown
                    assert all(np.isfinite(v).all() for v in found[len(want) :])


def _found(body: Any, name: str, x: Any) -> Any:
    """The results of a function with their slopes."""
    if name == "rhumb_inverse":
        return rhumb_slopes(*x, azimuths=True, lengths=True, ell=body._body())
    if name == "rhumb_direct":
        return rhumb_direct_slopes(*x, ell=body._body())
    return geodesic_direct_slopes(*x, a=body.a, f=body.f)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ["rhumb_inverse", "rhumb_direct", "geodesic_direct"])
def test_slopes_match_differences(backend: str, name: str) -> None:
    between = name == "rhumb_inverse"
    with _engine(backend):
        for body in BODIES:
            degree = np.radians(body.a)  # in meters
            x = _pairs(400, 3) if between else _lines(400, 4)
            if not between:
                x[3] = x[3] * (body.a / dromic.WGS84.a)
            function = getattr(body, name)
            results, found = function(*x), _found(body, name, x)
            # Away from the poles, and for points that are not next to each other
            calm = (np.abs(x[0]) < 80.0) & (np.abs(x[2] if between else results[0]) < 80.0)
            if between:
                calm &= results[1] > degree
            for k, argument in enumerate((0, 2, 3)):
                step = np.zeros(4)
                step[argument] = 1e-4 * (degree if argument == 3 and not between else 1.0)
                up = function(*(v + d for v, d in zip(x, step, strict=True)))
                down = function(*(v - d for v, d in zip(x, step, strict=True)))
                for j in range(len(results)):
                    # The slopes of the length come before those of the azimuth
                    place = 3 * (1 - j) if between else 3 * j
                    want = 2.0 * step[argument] * found[len(results) + place + k]
                    change = up[j] - down[j]
                    if between and j == 1:
                        want, change = want / degree, change / degree
                    else:
                        change = change - 360.0 * np.round(change / 360.0)
                    error = np.abs(change - want)
                    assert np.all((error <= 1e-10 + 1e-5 * np.abs(want))[calm]), (body, k, j)


def _special() -> tuple[Any, Any]:
    pairs = (
        (10.0, 20.0, 10.0, 20.0),
        (90.0, 5.0, 90.0, 25.0),
        (91.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, np.nan),
        (90.0, 5.0, 20.0, 25.0),
        (20.0, 5.0, -90.0, 25.0),
        (20.0, 5.0, 30.0, 185.0),
        (20.0, 185.0, 30.0, 5.0),
        (20.0, 725.0, 30.0, 25.0),
        (20.0, 5.0, 30.0, 25.0),
    )
    lines = (
        (90.0, 20.0, 135.0, 1e6),
        (90.0, 20.0, 135.0, 0.0),
        (0.0, 20.0, 0.0, 10_001_965.729312723),
        (50.0, 20.0, 10.0, 1e7),
        (95.0, 20.0, 10.0, 1e6),
        (5.0, 20.0, np.nan, 1e6),
        (30.0, 20.0, 430.0, 1e6),
        (30.0, 740.0, 70.0, 1e6),
        (30.0, 20.0, 70.0, 1e6),
    )
    return np.array(pairs).T, np.array(lines).T


@pytest.mark.parametrize("backend", BACKENDS)
def test_poles_opposite_meridians_and_invalid_numbers(backend: str) -> None:
    pairs, lines = _special()
    with _engine(backend):
        between = np.array(rhumb_slopes(*pairs, azimuths=True, lengths=True)).T
        rhumb = np.array(rhumb_direct_slopes(*lines)).T
        geodesic = np.array(geodesic_direct_slopes(*lines)).T
    meridian = 111693.97955992
    # Coincident points, points at the same pole, and invalid ones
    assert np.all(between[:4, 2:] == 0.0)
    assert np.array_equal(np.isnan(between[:, 0]), [False] * 2 + [True] * 2 + [False] * 6)
    # All lines to a pole are meridians
    assert between[4, 2] == pytest.approx(meridian) == -between[5, 3]
    assert np.all(between[4:6, 4:] == 0.0)
    # On opposite meridians, the longitudes decide on the side. Full turns do not matter.
    np.testing.assert_allclose(between[6, [4, 5]], -between[7, [4, 5]], rtol=1e-15)
    np.testing.assert_allclose(between[8, 2:], between[9, 2:], rtol=1e-15)

    # From a pole, only the latitude has slopes. A line that ends at a pole has none.
    assert rhumb[0, 2] == pytest.approx(1.0, abs=2e-4)
    assert rhumb[0, 3] == pytest.approx(-0.110506033297)
    assert np.all(rhumb[0, 5:] == 0.0)
    assert rhumb[1, 2] == 1.0
    assert np.all(rhumb[2:6, 2:] == 0.0)
    np.testing.assert_allclose(rhumb[6:8, 2:], rhumb[[8, 8], 2:], rtol=3e-15)
    # A geodesic from a pole follows the meridian of its azimuth
    assert geodesic[0, 7] == pytest.approx(-1.0)
    assert geodesic[0, 10] == pytest.approx(0.0, abs=1e-15)
    assert np.all(geodesic[[1, 2, 4, 5], 3:] == 0.0)
    assert np.all(np.isfinite(geodesic[3, 3:]))
    np.testing.assert_allclose(geodesic[6:8, 3:], geodesic[[8, 8], 3:], rtol=3e-15)


def _gaps(want: Any, got: Any, values: int, per_meter: float) -> Any:
    """Differences of the three slopes of each result over the largest of them, or over 1."""
    units = np.array([[1.0], [1.0], [per_meter]])
    for first in range(values, len(want), 3):
        a, b = (np.array(v[first : first + 3]) * units for v in (want, got))
        yield np.max(np.abs(a - b), axis=0) / np.maximum(np.max(np.abs(a), axis=0), 1.0)


@pytest.mark.skipif(not RUST, reason="dromic-rs is not installed")
@pytest.mark.parametrize("threads", [1, 2])
def test_engines_agree(threads: int) -> None:
    from dromic_rs import (
        geodesic_direct_slopes_batch,
        rhumb_direct_slopes_batch,
        rhumb_slopes_batch,
    )

    from dromic._rhumb_slopes import _packed

    x, y = _pairs(20_000, 5), _lines(20_000, 6)
    for body in BODIES:
        a, f, ell = body.a, body.f, body._body()
        y[3] = _lines(20_000, 6)[3] * (a / dromic.WGS84.a)
        pairs = rhumb_slopes_numpy(*x, azimuths=True, lengths=True, ell=ell, threads=threads)
        ends = rhumb_direct_slopes_numpy(*y, ell=ell, threads=threads)
        geodesic = make_geodesic_ellipsoid_params(a, f)
        far = geodesic_direct_slopes_numpy(*y, ell=geodesic, threads=threads)
        buffer, degree = _packed(ell), np.radians(a)
        for want, got, values, per_meter, lat2 in (
            (pairs, rhumb_slopes_batch(*x, True, True, buffer, threads), 2, 1.0, x[2]),
            (ends, rhumb_direct_slopes_batch(*y, buffer, threads), 2, degree, ends[0]),
            (far, geodesic_direct_slopes_batch(*y, a, f, threads), 3, degree, far[0]),
        ):
            # Next to a pole, the slopes are as sensitive as the longitude
            lat1 = x[0] if lat2 is x[2] else y[0]
            calm = (np.abs(lat1) < 89.0) & ~(np.abs(lat2) > 89.0)
            for gap in _gaps(want, got, values, per_meter):
                assert np.all(gap <= np.where(calm, 5e-14, 1e-9))
    with pytest.raises(ValueError, match="have to be wanted"):
        rhumb_slopes_batch(*x, False, False)


def test_other_engines_leave_the_slopes_to_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The backend `numba`, and versions of `dromic-rs` without slopes."""
    from dromic import _ellipsoid, _geodesic, _rhumb_slopes

    pairs, lines = _pairs(50), _lines(50)
    bundle = _ellipsoid._active_ellipsoid_bundle()._replace(slopes=None, direct_slopes=None)
    monkeypatch.setattr(_rhumb_slopes, "_active_ellipsoid_bundle", lambda: bundle)
    geodesic = _geodesic._active_geodesic_bundle()._replace(direct_slopes=None)
    monkeypatch.setattr(_geodesic, "_active_geodesic_bundle", lambda: geodesic)
    for got, want in (
        (
            rhumb_slopes(*pairs, azimuths=True, lengths=True),
            rhumb_slopes_numpy(*pairs, azimuths=True, lengths=True),
        ),
        (rhumb_direct_slopes(*lines), rhumb_direct_slopes_numpy(*lines)),
        (geodesic_direct_slopes(*lines), geodesic_direct_slopes_numpy(*lines)),
    ):
        for a, b in zip(got, want, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("backend", BACKENDS)
def test_shapes(backend: str) -> None:
    with _engine(backend):
        lat, lon = np.arange(3.0)[:, None], np.arange(4.0)
        number = np.array(5.0)
        for function, count in (
            (lambda *x: rhumb_slopes(*x, azimuths=True, lengths=True), 8),
            (lambda *x: rhumb_slopes(*x, azimuths=True, lengths=False), 4),
            (rhumb_direct_slopes, 8),
            (geodesic_direct_slopes, 12),
        ):
            for x, shape in (
                ((lat, lon, number, number), (3, 4)),
                ((number,) * 4, ()),
                ((lat[:0], number, number, number), (0, 1)),
            ):
                assert [v.shape for v in function(*x)] == [shape] * count
