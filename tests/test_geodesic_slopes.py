"""Slopes of the lengths and azimuths of geodesics, which gradients of PyTorch tensors use."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pytest

import dromic
from dromic._geodesic import _slopes_from_spread, geodesic_slopes
from dromic._geodesic_numpy import geodesic_slopes_numpy, make_geodesic_ellipsoid_params

BACKENDS = ["numpy"] + (["rust"] if importlib.util.find_spec("dromic_rs") is not None else [])


def _pairs(n: int, seed: int) -> list[Any]:
    """Pairs at all distances, some of them next to the antipode."""
    rng = np.random.default_rng(seed)
    lat1, lon1 = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))), rng.uniform(-180.0, 180.0, n)
    size, azi = 10.0 ** rng.uniform(-5.0, 2.0, n), rng.uniform(0.0, 2.0 * np.pi, n)
    lat2, lon2 = np.clip(lat1 + size * np.cos(azi), -90.0, 90.0), lon1 + size * np.sin(azi)
    opposite = np.arange(n) % 7 == 3
    lat2 = np.where(opposite, -lat1 + rng.uniform(-0.6, 0.6, n) * np.cos(np.radians(lat1)), lat2)
    lon2 = np.where(opposite, lon1 + 180.0 + rng.uniform(-0.6, 0.6, n), lon2)
    return [lat1, lon1, np.clip(lat2, -90.0, 90.0), lon2]


@pytest.mark.parametrize("backend", BACKENDS)
def test_slopes_are_those_of_the_functions(backend: Any) -> None:
    """The values are those of the inverse problem. The slopes match differences of them."""
    x = _pairs(5000, 1)
    with dromic.geodesic_backend(backend):
        azi1, azi2, s12, *slopes = geodesic_slopes(*x, azimuths=True)
        alone = geodesic_slopes(*x, azimuths=False)
        want = dromic.geodesic_inverse(*x)
        for got, value in zip((azi1, azi2, s12), want, strict=True):
            np.testing.assert_allclose(got, value, rtol=1e-15, atol=6e-14)
        for got, value in zip(alone, (s12, *slopes[:3]), strict=True):
            np.testing.assert_allclose(got, value, rtol=4e-15, atol=1e-9)
        # Far enough from the antipode, where the azimuths turn fast
        far = (s12 > 1e5) & (s12 < 1.9e7) & (np.abs(x[0]) < 89.0) & (np.abs(x[2]) < 89.0)
        x = [v[far] for v in x]
        for k, coordinate in enumerate((0, 2, 3)):
            step = np.zeros(4)
            step[coordinate] = 1e-5
            up = dromic.geodesic_inverse(*(v + d for v, d in zip(x, step, strict=True)))
            down = dromic.geodesic_inverse(*(v - d for v, d in zip(x, step, strict=True)))
            for j, place in enumerate((3, 6, 0)):
                change = up[j] - down[j]
                if j < 2:
                    change -= 360.0 * np.round(change / 360.0)
                got, size = slopes[place + k][far], 1.2e5 if j == 2 else 1.0 / np.sin(1.2e5 / 6.4e6)
                np.testing.assert_allclose(got, change / 2e-5, rtol=0.0, atol=2e-6 * size)


def _special_pairs() -> Any:
    return np.array(
        [
            (10.0, 20.0, 10.0, 20.0),
            (91.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, np.nan),
            (90.0, 0.0, -90.0, 30.0),
            (-90.0, 0.0, 90.0, 30.0),
            (30.0, 0.0, 40.0, 180.0),
            (0.0, 0.0, 0.0, 180.0),
            (12.0, 5.0, 60.0, 5.0 + 3.6e14),
        ]
    ).T


def test_special_pairs_and_shapes() -> None:
    """Coincident points and invalid coordinates have slopes of zero."""
    pairs = _special_pairs()
    along = dromic.geodesic_direct(0.0, 0.0, 0.0, 1.0)[0]  # degrees of latitude in a meter
    meridian = 111693.97955992
    for backend in BACKENDS:
        with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
            x = np.array(geodesic_slopes(*pairs, azimuths=True)).T
        assert np.array_equal(np.isnan(x[:, 2]), [False, True, True] + [False] * 5)
        assert np.all(np.isfinite(x[:, 3:]))
        assert np.all(x[:3, 3:] == 0.0)
        # From pole to pole, a point can only move toward the equator
        np.testing.assert_allclose(
            x[3:5, 3:6], [(meridian, -meridian, 0), (-meridian, meridian, 0)]
        )
        assert np.array_equal(x[3:5, 8], [-1.0, 1.0])
        # Over a pole, and along a meridian with a longitude of many turns
        assert np.all(np.abs(x[5, 5]) <= 1e-9)
        np.testing.assert_allclose(x[7, 3], -x[7, 4], rtol=0.01)
        # At the antipode on the equator, the geodesic starts due north
        assert x[6, 3] == x[6, 4] == pytest.approx(-1.0 / along, rel=1e-7)

        with dromic.geodesic_backend(backend):  # type: ignore[arg-type]
            lat, lon = np.arange(3.0)[:, None], np.arange(4.0)
            wide = geodesic_slopes(lat, lon, 50.0, np.float32(7.0), azimuths=False)
            assert [v.shape for v in wide] == [(3, 4)] * 4
            one = geodesic_slopes(2.0, 3.0, 50.0, 7.0, azimuths=False)
            assert [float(v) for v in one] == [float(v[2, 3]) for v in wide]
            assert [v.shape for v in geodesic_slopes(lat[:0], 0, 0, 0, azimuths=True)] == [
                (0, 1)
            ] * 12


@pytest.mark.skipif("rust" not in BACKENDS, reason="dromic-rs is not installed")
def test_engines_agree() -> None:
    """Both engines have the same slopes to rounding errors, on several ellipsoids."""
    from dromic_rs import geodesic_slopes_batch

    x = _pairs(20_000, 2)
    for a, f in (
        (dromic.WGS84.a, dromic.WGS84.f),
        (3_396_190.0, 1.0 / 298.0),
        (6_378_249.0, 1 / 1e4),
    ):
        ell = make_geodesic_ellipsoid_params(a, f)
        want = np.array(geodesic_slopes_numpy(*x, azimuths=True, ell=ell))
        got = np.array(geodesic_slopes_batch(*x, True, a, f, threads=1))
        assert np.array_equal(got, np.array(geodesic_slopes_batch(*x, True, a, f, threads=2)))
        for first in (3, 6, 9):
            size = np.max(np.abs(want[first : first + 3]), axis=0)
            error = np.max(np.abs(got[first : first + 3] - want[first : first + 3]), axis=0) / size
            # The azimuths are as sensitive as the reduced length
            limit = 4e-15 if first == 3 else 2e-14 + 4e-9 / np.maximum(want[2], 1e-3)
            sound = want[2] < 1.99e7
            assert np.all((error <= limit)[sound])
            assert np.all(error <= 1e-9)
    for f in (0.0, -1.0 / 300.0, 1.0 / 200.0):
        with pytest.raises(ValueError, match="1/290"):
            geodesic_slopes_batch(*x, True, dromic.WGS84.a, f)


def _parallels_and_meridians(n: int) -> list[Any]:
    """Pairs of equal and of opposite latitudes, on the equator, and on meridians."""
    rng = np.random.default_rng(3)
    lat1, lon1, kind = rng.uniform(-80.0, 80.0, n), rng.uniform(-180.0, 180.0, n), np.arange(n) % 5
    lat2 = np.select([kind == 0, kind == 1, kind == 2], [lat1, -lat1, 0.0 * lat1], -0.7 * lat1)
    lon2 = lon1 + np.select([kind == 3, kind == 4], [0.0, 180.0], rng.uniform(-170.0, 170.0, n))
    return [np.where(kind == 2, 0.0, lat1), lon1, lat2, lon2]


@pytest.mark.parametrize("backend", BACKENDS)
def test_slopes_from_the_reduced_length(backend: Any) -> None:
    """Spheres and unusual flattenings have their slopes from there. On WGS84, both ways agree."""
    a, f = dromic.WGS84.a, dromic.WGS84.f
    x = [
        np.concatenate(v) for v in zip(_pairs(3000, 4), _parallels_and_meridians(500), strict=True)
    ]
    with dromic.geodesic_backend(backend):
        for pairs, limit in ((x, 1e-9), (_special_pairs(), 1e-7)):
            want = np.array(geodesic_slopes(*pairs, azimuths=True))
            got = np.array(_slopes_from_spread(*pairs, True, make_geodesic_ellipsoid_params(a, f)))
            np.testing.assert_allclose(got[:3], want[:3], rtol=1e-15, atol=6e-14)
            for first in (3, 6, 9):
                exact, found = want[first : first + 3], got[first : first + 3]
                size = np.maximum(np.max(np.abs(exact), axis=0), 1e-6)
                error = np.max(np.abs(found - exact), axis=0) / size
                assert np.all((error <= limit)[np.isfinite(want[2])]), first
        # Differences on other ellipsoids
        x = _parallels_and_meridians(500)
        for f in (0.0, 0.01, -0.008):
            body = dromic.Ellipsoid(a, f)
            found = np.array(geodesic_slopes(*x, azimuths=True, a=a, f=f))
            alone = np.array(geodesic_slopes(*x, azimuths=False, a=a, f=f))
            np.testing.assert_array_equal(alone, found[2:6])
            calm = (found[2] > 1e6) & (found[2] < 1.8e7)
            for k, coordinate in enumerate((0, 2, 3)):
                step = np.zeros(4)
                step[coordinate] = 1e-5
                up = np.array(body.geodesic_inverse(*(v + d for v, d in zip(x, step, strict=True))))
                down = np.array(
                    body.geodesic_inverse(*(v - d for v, d in zip(x, step, strict=True)))
                )
                change = up - down
                change[:2] -= 360.0 * np.round(change[:2] / 360.0)
                for j, place in enumerate((6, 9, 3)):
                    gap = np.abs(found[place + k] - change[j] / 2e-5)[calm]
                    assert np.all(gap <= (0.5 if j == 2 else 1e-5)), (f, k, j)
