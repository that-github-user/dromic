"""Random pairs of points on the Earth for the experiments on the geodesic between two points."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Columns = tuple[NDArray[np.float64], ...]

LENGTHS_KM = {"1000 km": 1000.0, "100 km": 100.0, "10 km": 10.0, "100 m": 0.1, "1 m": 0.001}
KINDS = ("anywhere", *LENGTHS_KM, "nearly antipodal")
SPECIAL = (
    "one end near a pole",
    "ends near opposite poles",
    "nearly meridional",
    "nearly equatorial",
    "between vertices",
    "ending close to vertices",
)
"""With the kinds above, the categories of Karney's test set (doi:10.5281/zenodo.32156)."""
F = 1 / 298.257223563


def on_earth(lat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Latitudes beyond a pole, reflected at the pole."""
    return np.where(np.abs(lat) > 90.0, np.copysign(180.0, lat) - lat, lat)


def to_next_vertex(lat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Longitude in degrees between a vertex of a geodesic on WGS84 and the next one."""
    beta = np.arctan((1 - F) * np.tan(np.radians(lat)))
    arcs = np.pi * (np.arange(64) + 0.5) / 64
    cos2 = np.cos(beta)[:, None] ** 2 + (np.sin(beta)[:, None] * np.cos(arcs)) ** 2
    e2 = F * (2 - F)
    mean = np.mean(1 / (1 + np.sqrt(1 - e2 * cos2)), axis=1)
    return 180.0 * (1 - e2 * np.cos(beta) * mean)


def special_pairs(rng: np.random.Generator, n: int, kind: str) -> Columns:
    """Pairs of the categories in ``SPECIAL``, with small offsets of all orders of magnitude."""
    lat1, lon1 = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))), rng.uniform(-180.0, 180.0, n)
    lat2, lon2 = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))), rng.uniform(-180.0, 180.0, n)
    small = [10.0 ** rng.uniform(-9, 0, n) * rng.choice([-1, 1], n) for _ in range(2)]
    if kind == "one end near a pole":
        return lat1, lon1, np.sign(small[0]) * (90.0 - np.abs(small[0])), lon2
    if kind == "ends near opposite poles":
        return np.abs(small[0]) - 90.0, lon1, 90.0 - np.abs(small[1]), lon2
    if kind == "nearly meridional":
        return lat1, lon1, lat2, lon1 + rng.choice([0.0, 180.0], n) + small[0]
    if kind == "nearly equatorial":
        return small[0], lon1, small[1], lon1 + rng.uniform(0.0, 179.0, n)
    lon2 = lon1 + to_next_vertex(lat1)
    if kind == "between vertices":
        return lat1, lon1, -lat1, lon2
    return lat1, lon1, on_earth(-lat1 + small[0]), lon2 + small[1]


def point_pairs(rng: np.random.Generator, n: int, kind: str) -> Columns:
    """Latitudes and longitudes of the first and of the second points in degrees."""
    if kind in SPECIAL:
        return special_pairs(rng, n, kind)
    lat1, lon1 = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))), rng.uniform(-180.0, 180.0, n)
    if kind == "anywhere":
        lat2, lon2 = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))), rng.uniform(-180.0, 180.0, n)
        return lat1, lon1, lat2, lon2
    if kind == "nearly antipodal":  # up to 1.5 degrees from the antipode
        return (
            lat1,
            lon1,
            on_earth(-lat1 + rng.uniform(-1.5, 1.5, n)),
            lon1 + 180.0 + rng.uniform(-1.5, 1.5, n),
        )
    lat1 = np.degrees(np.arcsin(rng.uniform(-0.98, 0.98, n)))
    arc, azi = np.degrees(LENGTHS_KM[kind] / 6371.0), rng.uniform(0.0, 2.0 * np.pi, n)
    lat2 = lat1 + arc * np.cos(azi)
    return lat1, lon1, lat2, lon1 + arc * np.sin(azi) / np.cos(np.radians(0.5 * (lat1 + lat2)))
