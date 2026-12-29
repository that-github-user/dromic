"""Results against Karney's own C++ library, GeographicLib.

``tests/fixtures/geographiclib_wgs84.npz`` contains problems on WGS84 and the results of the library
for them: the geodesic between two points, the direct problem, the closest crossing of two
geodesics, and both problems of rhumb lines, for points anywhere on the Earth and for points that
are 1,000 km, 10 km, and 100 m apart. The points for the geodesic between two points also cover all
categories of Karney's test set (https://doi.org/10.5281/zenodo.32156), such as points next to a
pole and points at two vertices. ``paper/geographiclib_comparison.py --fixture`` writes the file.
The tests need neither the library nor a compiler.

The tolerances are the sum of the errors of both libraries, which
``paper/geographiclib_comparison.json`` lists for more problems.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import dromic
from dromic._types import FloatArray

PATH = Path(__file__).resolve().parent / "fixtures" / "geographiclib_wgs84.npz"
BACKENDS = ["numpy", *(["rust"] if importlib.util.find_spec("dromic_rs") is not None else [])]


def solved(problem: str, backend: str) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The given numbers, the results of GeographicLib, and those of dromic."""
    with np.load(PATH) as data:
        given, found = data[f"{problem}_given"], data[f"{problem}_found"]
    function: Any = getattr(dromic, problem)
    with dromic.geodesic_backend(backend), dromic.rhumb_backend(backend):
        return given, found, np.stack(function(*given.T), axis=1)


def turned(azi: FloatArray, other: FloatArray) -> FloatArray:
    """Angle between two azimuths in degrees."""
    out: FloatArray = np.abs((azi - other + 180.0) % 360.0 - 180.0)
    return out


def moved(place: FloatArray, other: FloatArray) -> FloatArray:
    """Distance between two places that are close to each other, in meters."""
    north = 111_700.0 * (place[:, 0] - other[:, 0])
    east = 111_400.0 * np.cos(np.radians(place[:, 0])) * turned(place[:, 1], other[:, 1])
    out: FloatArray = np.hypot(north, east)
    return out


def test_version_and_number_of_problems() -> None:
    with np.load(PATH) as data:
        assert str(data["version"]) == "2.8"
        assert sum(len(data[k]) for k in data.files if k.endswith("_given")) == 1200


@pytest.mark.parametrize("backend", BACKENDS)
def test_geodesic_between_two_points(backend: str) -> None:
    _, found, own = solved("geodesic_inverse", backend)
    with np.load(PATH) as data:
        kinds = data["geodesic_inverse_kinds"]
    antipodal, vertices = kinds == "nearly antipodal", np.char.find(kinds, "vertices") >= 0
    assert np.max(np.abs(own[:, 2] - found[:, 2])) < 12e-9
    # Turning a geodesic by an angle moves it by at most this angle times its length, and by at most
    # the angle times the radius of the Earth. Next to the antipode the azimuth itself is sensitive,
    # above all if both points are vertices
    course = np.radians(turned(own[:, 0], found[:, 0])) * np.minimum(own[:, 2], 6.4e6)
    assert np.max(course[~antipodal & ~vertices]) < 25e-9
    assert np.max(course[antipodal]) < 1e-6
    assert np.max(course[vertices]) < 0.5


@pytest.mark.parametrize("backend", BACKENDS)
def test_direct_problem(backend: str) -> None:
    _, found, own = solved("geodesic_direct", backend)
    assert np.max(moved(own, found)) < 20e-9
    assert np.max(turned(own[:, 2], found[:, 2])) < 3e-13


@pytest.mark.parametrize("backend", BACKENDS)
def test_closest_crossing_of_two_geodesics(backend: str) -> None:
    given, found, own = solved("geodesic_intersect", backend)
    with dromic.geodesic_backend(backend):
        first = dromic.geodesic_direct(given[:, 0], given[:, 1], given[:, 2], own[:, 2])[2]
        second = dromic.geodesic_direct(given[:, 3], given[:, 4], given[:, 5], own[:, 3])[2]
    # Errors across the geodesics grow with one over the sine of their angle
    sine = np.abs(np.sin(np.radians(first - second)))
    assert np.max(np.abs(own[:, 2:] - found[:, 2:]) * sine[:, None]) < 15e-9
    assert np.max(moved(own, found) * sine) < 15e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_rhumb_line_between_two_points(backend: str) -> None:
    _, found, own = solved("rhumb_inverse", backend)
    assert np.max(np.abs(own[:, 1] - found[:, 1])) < 25e-9
    assert np.max(np.radians(turned(own[:, 0], found[:, 0])) * own[:, 1]) < 10e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_direct_problem_of_rhumb_lines(backend: str) -> None:
    _, found, own = solved("rhumb_direct", backend)
    assert np.max(moved(own, found)) < 25e-9
