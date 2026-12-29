"""Slopes of the crossings of geodesics and rhumb lines, which gradients of PyTorch tensors use."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pytest
from tests._exact_crossing_slopes import UP_TO_CROSSINGS

import dromic
from dromic._crossing_slopes import CROSSING_SLOPES, geodesic_rhumb_slopes_numpy
from dromic._geodesic import geodesic_rhumb_slopes

RUST = importlib.util.find_spec("dromic_rs") is not None
BACKENDS: list[Any] = ["numpy"] + (["rust"] if RUST else [])
BODIES = (
    None,
    dromic.FAI_SPHERE,
    dromic.Ellipsoid(6_378_137.0, 1.0 / 300.0),
    dromic.Ellipsoid(3_000.0, 0.01),
    dromic.Ellipsoid(6.4e6, -0.008),
)


def _table(found: Any) -> Any:
    """The slopes of the latitude, the longitude, and both lengths for all six numbers."""
    a = np.asarray(found)
    columns = [
        [*a[5 * i : 5 * i + 4], -a[20 if i == 1 else 5 * i + 1], a[5 * i + 4]] for i in range(4)
    ]
    return np.array(columns)


@pytest.mark.parametrize("backend", BACKENDS)
def test_slopes_are_exact(backend: Any) -> None:
    lines = np.array([row[0] for row in UP_TO_CROSSINGS]).T
    with dromic.geodesic_backend(backend):
        found = geodesic_rhumb_slopes(*lines)
        alone = [geodesic_rhumb_slopes(*row[0]) for row in UP_TO_CROSSINGS]
    assert len(found) == CROSSING_SLOPES
    for i, (_, exact) in enumerate(UP_TO_CROSSINGS):
        want = np.array(exact)
        for got in (_table(found)[..., i], _table(alone[i])):
            error = np.abs(got - want).max(1) / np.abs(want).max(1)
            assert np.all(error <= 3e-15), (i, got, want)


def _lines(n: int, seed: int = 1) -> list[Any]:
    """Pairs of a geodesic and a rhumb line, some of them along parallels and meridians."""
    rng = np.random.default_rng(seed)
    kind = np.arange(n) % 11
    lat_g, lat_r = np.degrees(np.arcsin(rng.uniform(-0.98, 0.98, (2, n))))
    lon_g, lon_r = rng.uniform(-180.0, 180.0, (2, n))
    azi_g, azi_r = rng.uniform(0.0, 360.0, (2, n))
    quarter = 90.0 * rng.integers(0, 4, n)
    azi_g, azi_r = np.where(kind == 1, quarter, azi_g), np.where(kind == 2, quarter, azi_r)
    lat_g = np.where(kind == 3, 0.0, lat_g)
    return [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r]


def _up_to_crossings(x: Any, body: Any) -> tuple[Any, Any]:
    """The crossings, and the arguments for their slopes."""
    lat, lon, s_g, s_r = dromic.geodesic_rhumb_intersect(*x, ellipsoid=body)
    return (lat, lon, s_g, s_r), (x[0], x[2], s_g, x[3], x[5], s_r)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("body", BODIES)
def test_slopes_match_differences(backend: Any, body: Any) -> None:
    x = _lines(600)
    degree = np.radians(6_378_137.0 if body is None else body.a)  # in meters
    units = np.array([1.0, 1.0, degree, degree])
    with dromic.geodesic_backend(backend):
        crossings, lines = _up_to_crossings(x, body)
        table = _table(geodesic_rhumb_slopes(*lines, ellipsoid=body)) / units[:, None, None]
        # Without a crossing, next to a pole, next to a contact, and where another crossing becomes
        # the closest one, differences are no slopes
        step, rough = 1e-6, ~(np.abs(crossings[0]) < 89.0)
        for k in range(6):
            up, down = (
                np.array(_up_to_crossings([v + d * (i == k) for i, v in enumerate(x)], body)[0])
                for d in (step, -step)
            )
            change = (up - down) / units[:, None]
            change[:2] -= 360.0 * np.round(change[:2] / 360.0)
            error = np.abs(change / (2.0 * step) - table[:, k])
            size = np.abs(table).max(1)
            rough |= np.isnan(change).any(0) | (np.abs(change) > 100.0 * step * (1.0 + size)).any(0)
            rough |= size.max(0) > 30.0
            assert np.all(error[:, ~rough] <= 1e-5 * (1.0 + size[:, ~rough])), k
    assert rough.mean() < 0.05


def _special() -> Any:
    """Lines through poles, lines that touch, and invalid ones."""
    quarter = 10_001_965.729312723
    return np.array(
        [
            (90.0, 135.0, 1e6, 50.0, 45.0, 3e6),
            (-90.0, 30.0, 1e6, -50.0, 145.0, 3e6),
            (60.0, 100.0, 1e6, 90.0, 180.0, 3e6),
            (60.0, 100.0, 1e6, 70.0, 180.0, 1e6),
            (30.0, 430.0, 1e6, 30.0, -500.0, 3e6),
            (30.0, 70.0, 1e6, 30.0, 220.0, 3e6),
            (30.0, 70.0, -3e9, 30.0, 220.0, 3e6),
            (35.0, 0.0, 1e6, 20.0, 0.0, 1e6),
            (0.0, 90.0, 1e6, 0.0, 270.0, 1e6),
            (0.0, 0.0, quarter, 30.0, 0.0, 6e6),
            (35.0, 45.0, np.nan, 45.0, 135.0, np.nan),
            (95.0, 45.0, 1e6, 45.0, 135.0, 1e6),
            (35.0, 45.0, 1e6, 45.0, np.inf, 1e6),
            (35.0, 45.0, 1e6, 45.0, 0.0, 1e8),
        ]
    ).T


@pytest.mark.parametrize("backend", BACKENDS)
def test_poles_contacts_and_invalid_numbers(backend: Any) -> None:
    with dromic.geodesic_backend(backend):
        found = _table(geodesic_rhumb_slopes(*_special()))
    assert np.all(np.isfinite(found))
    # Lines that touch, crossings at a pole, missing ones, and rhumb lines beyond a pole
    assert np.all(found[..., 7:] == 0.0)
    assert np.all(np.abs(found[..., :7]).max((0, 1)) > 1.0)
    # From a pole, only the longitude and the length of a rhumb line have slopes
    pole, other = found[..., 2], found[..., 3]
    np.testing.assert_allclose(pole[:, [0, 1, 2, 4]], other[:, [0, 1, 2, 4]], rtol=3e-15, atol=1e-9)
    assert np.all(pole[:3, [3, 5]] == 0.0)
    assert pole[3, 5] == 0.0
    assert pole[3, 3] == pytest.approx(111693.97955992)
    # Full turns do not matter
    np.testing.assert_allclose(found[..., 4], found[..., 5], rtol=3e-15)


def test_no_lines_and_shapes() -> None:
    for backend in BACKENDS:
        with dromic.geodesic_backend(backend):
            assert [v.shape for v in geodesic_rhumb_slopes(*[np.empty(0)] * 6)] == [(0,)] * 21
            x = np.array([30.0, 31.0])[:, None], 70.0, 1e6, np.array([30.0, 40.0, 50.0]), 45.0, 3e6
            wide = geodesic_rhumb_slopes(*x)
            assert {v.shape for v in wide} == {(2, 3)}
            for i, j in np.ndindex(2, 3):
                one = geodesic_rhumb_slopes(x[0][i, 0], *x[1:3], x[3][j], *x[4:])
                assert all(v.shape == () for v in one)
                np.testing.assert_allclose([v[i, j] for v in wide], one, rtol=1e-14)


@pytest.mark.skipif(not RUST, reason="dromic-rs is not installed")
@pytest.mark.parametrize("threads", [1, 2])
def test_engines_agree(threads: int) -> None:
    from dromic_rs import geodesic_rhumb_slopes_batch

    from dromic._rhumb_slopes import _packed

    x = _lines(20_000, 2)
    for body in BODIES:
        _, lines = _up_to_crossings(x, body)
        ell = dromic.WGS84 if body is None else body
        buffer = _packed(ell._body())
        want = _table(geodesic_rhumb_slopes_numpy(*lines, ell=ell._body(), threads=threads))
        got = _table(geodesic_rhumb_slopes_batch(*lines, buffer, threads))
        # Next to a contact, the slopes are as sensitive as the crossing. On WGS84 the engines have
        # different formulas for the end of the geodesic.
        size = np.abs(want).max(1)
        units = np.array([1.0, 1.0, np.radians(ell.a), np.radians(ell.a)])[:, None]
        large = np.maximum(1.0, size / units).max(0)
        assert np.all(np.abs(got - want).max(1) <= 2e-13 * large * np.maximum(size, units))


def test_other_engines_leave_the_slopes_to_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The backend `numba`, and versions of `dromic-rs` without slopes."""
    from dromic import _geodesic

    bundle = _geodesic._active_geodesic_bundle()._replace(geod_rhumb_slopes=None)
    monkeypatch.setattr(_geodesic, "_active_geodesic_bundle", lambda: bundle)
    for body in BODIES:
        ell = dromic.WGS84 if body is None else body
        got = geodesic_rhumb_slopes(*_special(), ellipsoid=body)
        for a, b in zip(
            got, geodesic_rhumb_slopes_numpy(*_special(), ell=ell._body()), strict=True
        ):
            np.testing.assert_array_equal(a, b)
