"""True errors of crossings of geodesics and of loxodromes, and of distances from them, on WGS84.

The script calls ``geodesic_intersect``, ``rhumb_intersect``, ``geodesic_cross_track`` and
``rhumb_cross_track`` for random data and checks every result in 45-digit arithmetic, with exactly
the same binary inputs. The exact curves lead to the computed places, and what is left there gives
the errors:

* Two curves end at the computed lengths in two points, which should be the same. Their distance and
  the azimuths of both curves give the errors of the lengths.
* The exact geodesic from the computed foot to the given point gives the distance from the curve.
  The right angle is missed by a small angle, which gives the error of the distance along the curve.
  A loxodrome can be nearest at its end next to a pole, where there is no right angle. These results
  are counted, but they do not contribute to the errors.

It also samples the curves and counts the results with a nearer point. For a geodesic all points
within half a revolution of its first point count. For a loxodrome these are the turns that pass the
given point where its longitude is at most half a revolution before the first point of the segment
or behind the second one, and all sampled turns if a pole is nearer than those. Two loxodromes cross
once for each number of revolutions, and the script counts the results with a nearer crossing.

Run it with ``python paper/geometry_accuracy.py`` (a few minutes, needs ``mpmath``). It writes
``paper/geometry_accuracy.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
from numpy.typing import NDArray
from wgs84_accuracy import (
    DEG,
    E2,
    MERIDIAN,
    SEED,
    A,
    Columns,
    F,
    Geodesic,
    Loxodrome,
    isometric,
    summary,
)

import dromic

OUT_PATH = Path(__file__).resolve().parent / "geometry_accuracy.json"
KINDS = {"anywhere": None, "1000 km": 1000.0, "10 km": 10.0, "100 m": 0.1}
FUNCTIONS = ("geodesic_intersect", "rhumb_intersect", "geodesic_cross_track", "rhumb_cross_track")
Place = tuple[Any, Any, Any]


def points(rng: np.random.Generator, n: int, count: int, km: float | None) -> Columns:
    """``count`` random points anywhere on the Earth, or within a distance of a common center."""
    if km is None:
        return tuple(
            x
            for _ in range(count)
            for x in (np.degrees(np.arcsin(rng.uniform(-1, 1, n))), rng.uniform(-180, 180, n))
        )
    lat, lon = np.degrees(np.arcsin(rng.uniform(-0.95, 0.95, n))), rng.uniform(-180, 180, n)
    out: list[NDArray[np.float64]] = []
    for _ in range(count):
        size = np.degrees(km / 6371.0) * np.sqrt(rng.uniform(0, 1, n))
        azi = rng.uniform(0, 2 * np.pi, n)
        lat1 = np.clip(lat + size * np.cos(azi), -89.9, 89.9)
        lon1 = lon + size * np.sin(azi) / np.cos(np.radians(lat1))
        out += [lat1, (lon1 + 180.0) % 360.0 - 180.0]
    return tuple(out)


# ---------------------------------------------------------------------------
# Exact places
# ---------------------------------------------------------------------------


def on_geodesic(line: Geodesic, s: Any) -> Place:
    """Latitude and longitude (deg) and azimuth (rad) at the distance ``s`` from the first point."""
    curve = line.curve
    arc = curve.arc(curve.length(line.start) + s)
    lon = line.lon + (curve.longitude(arc) - curve.longitude(line.start)) / DEG
    azi = mp.atan2(curve.sin0, curve.cos0 * mp.cos(arc))
    return mp.atan(curve.tan_phi(arc)) / DEG, lon, azi


def loxodrome(lat1: float, lon1: float, lat2: float, lon2: float) -> Loxodrome:
    """The shorter one of the two loxodromes between two points with less than one revolution."""
    turn = mp.mpf(lon2) - mp.mpf(lon1)
    turn -= 360 * mp.nint(turn / 360)
    rise = isometric(mp.tan(lat2 * DEG)) - isometric(mp.tan(lat1 * DEG))
    return Loxodrome(lat1, lon1, mp.atan2(turn * DEG, rise))


def on_loxodrome(line: Loxodrome, lat: float, s: Any) -> Place:
    """The same for a loxodrome that starts at the latitude ``lat``."""
    course = mp.atan2(line.sin, line.cos)
    if line.cos == 0:
        radius = A * mp.cos(lat * DEG) / mp.sqrt(1 - E2 * mp.sin(lat * DEG) ** 2)
        return mp.mpf(lat), line.lon + s * line.sin / radius / DEG, course
    tan_phi = mp.tan(MERIDIAN.arc(line.meridian + s * line.cos)) / (1 - F)
    lon = line.lon + line.sin / line.cos * (isometric(tan_phi) - line.psi) / DEG
    return mp.atan(tan_phi) / DEG, lon, course


def offset(p: Place, q: Place) -> tuple[Any, Any]:
    """The way from ``q`` to the adjacent point ``p``, to the north and to the east in meters."""
    turn = p[1] - q[1]
    turn -= 360 * mp.nint(turn / 360)
    w2 = 1 - E2 * mp.sin(q[0] * DEG) ** 2
    north = (p[0] - q[0]) * DEG * A * (1 - E2) / w2 / mp.sqrt(w2)
    return north, turn * DEG * A * mp.cos(q[0] * DEG) / mp.sqrt(w2)


# ---------------------------------------------------------------------------
# Errors in nanometers
# ---------------------------------------------------------------------------


def of_crossing(x: list[float], y: list[float], rhumb: bool) -> tuple[float, float]:
    """Errors of the lengths and of the place.

    Both are ``NaN`` if two loxodromes cross at a pole."""
    if rhumb and abs(y[0]) == 90.0:
        return float("nan"), float("nan")
    if rhumb:
        p = on_loxodrome(Loxodrome(x[0], x[1], x[2] * DEG), x[0], mp.mpf(y[2]))
        q = on_loxodrome(Loxodrome(x[3], x[4], x[5] * DEG), x[3], mp.mpf(y[3]))
    else:
        p = on_geodesic(Geodesic(x[0], x[1], x[2] * DEG), mp.mpf(y[2]))
        q = on_geodesic(Geodesic(x[3], x[4], x[5] * DEG), mp.mpf(y[3]))
    north, east = offset(p, q)
    sine = mp.sin(p[2] - q[2])
    e1 = (east * mp.cos(q[2]) - north * mp.sin(q[2])) / sine
    e2 = (east * mp.cos(p[2]) - north * mp.sin(p[2])) / sine
    north, east = offset((mp.mpf(y[0]), mp.mpf(y[1]), None), p)
    place = mp.hypot(north + e1 * mp.cos(p[2]), east + e1 * mp.sin(p[2]))
    return float(1e9 * max(abs(e1), abs(e2))), float(1e9 * place)


def of_foot(x: list[float], y: list[float], rhumb: bool) -> tuple[float, float]:
    """Errors of the distance from the curve and of the distance along it.

    Both are ``NaN`` for the end of a loxodrome next to a pole."""
    right, along = y
    line: Any = loxodrome(*x[:4]) if rhumb else Geodesic.between(*x[:4])
    foot = on_loxodrome(line, x[0], mp.mpf(along)) if rhumb else on_geodesic(line, mp.mpf(along))
    to_pole = float(90 - abs(foot[0]))
    if rhumb and to_pole < 1e-10:
        return float("nan"), float("nan")
    ahead = Geodesic.between(foot[0], foot[1], x[4], x[5])
    curve = ahead.curve
    distance = curve.length(ahead.end) - curve.length(ahead.start)
    slope = -mp.cos(ahead.azi - foot[2])
    # The second derivative of the distance does not need many digits
    course = float(mp.degrees(line.azi if not rhumb else foot[2]))
    step = 1e-3 * float(distance)
    if rhumb:
        step = min(step, 1e4 * to_pole / max(abs(float(line.cos)), 1e-9))

    def slope_at(s: float) -> float:
        if rhumb:
            lat, lon = dromic.rhumb_direct(x[0], x[1], course, s)
            azi = course
        else:
            lat, lon, azi = dromic.geodesic_direct(x[0], x[1], course, s)
        return -float(np.cos(np.radians(dromic.geodesic_inverse(lat, lon, x[4], x[5])[0] - azi)))

    bend = (slope_at(along + step) - slope_at(along - step)) / (2 * step)
    exact = distance - slope**2 / (2 * bend)
    return float(1e9 * abs(abs(mp.mpf(right)) - exact)), float(1e9 * abs(slope / bend))


def latitude(psi: NDArray[np.float64]) -> NDArray[np.float64]:
    """Geodetic latitude in radians for an isometric latitude, to a few units of the last digit."""
    e, psi = np.sqrt(float(E2)), np.clip(psi, -300.0, 300.0)
    phi = np.arctan(np.sinh(psi))
    for _ in range(8):
        phi = np.arctan(np.sinh(psi + e * np.arctanh(e * np.sin(phi))))
    return phi


def with_nearer_crossings(x: Columns, found: NDArray[np.float64]) -> int:
    """Number of results for which two loxodromes have a nearer crossing."""
    lat1, lon1, azi1, lat2, lon2, azi2 = x
    psi1, psi2 = (np.array([float(isometric(mp.tan(v * DEG))) for v in y]) for y in (lat1, lat2))
    (s1, c1), (s2, c2) = ((np.sin(v), np.cos(v)) for v in (np.radians(azi1), np.radians(azi2)))
    rise, turn = psi2 - psi1, np.radians(lon2 - lon1)
    # The numbers of revolutions for which the crossing is one of the given points
    ends = [(rise * s / c - turn) / (2.0 * np.pi) for s, c in ((s1, c1), (s2, c2))]
    low, high = np.floor(np.minimum(*ends)) - 1.0, np.ceil(np.maximum(*ends)) + 1.0
    best = np.full(lat1.shape, np.inf)
    for k in range(int(np.max(high - low)) + 1):
        lon = turn + 2.0 * np.pi * np.minimum(low + k, high)
        ways = c1 * (lon * c2 - rise * s2) / (s1 * c2 - c1 * s2)
        lat = np.degrees(latitude(psi1 + ways))
        one = np.array(dromic.rhumb_distance(lat1, 0.0, lat, 0.0)) / np.abs(c1)
        two = np.array(dromic.rhumb_distance(lat2, 0.0, lat, 0.0)) / np.abs(c2)
        best = np.minimum(best, one + two)
    return int(np.count_nonzero(best < np.abs(found[2]) + np.abs(found[3]) - 1.0))


def with_nearer_points(x: Columns, right: NDArray[np.float64], rhumb: bool) -> int:
    """Number of results with a nearer point."""
    lat1, lon1, lat2, lon2, lat3, lon3 = x
    part = np.linspace(0.0, 1.0, 4001)[:, None]
    allowed: Any = True
    if rhumb:
        psi1, psi2 = (
            np.array([float(isometric(mp.tan(v * DEG))) for v in y]) for y in (lat1, lat2)
        )
        turn = np.radians((lon2 - lon1 + 180.0) % 360.0 - 180.0)
        # Three quarters of a revolution before the segment and behind it, but not beyond the poles
        more = np.minimum(1.5 * np.pi / np.abs(turn), 30.0 / np.abs(psi2 - psi1))
        ways = -more + (1.0 + 2.0 * more) * part
        phi = latitude(psi1 + ways * (psi2 - psi1))
        lat, lon = np.degrees(phi), lon1 + np.degrees(ways * turn)
        # The longitude of the given point on this turn, measured from the first point
        there = (lon3 + 360.0 * np.rint((lon - lon3) / 360.0) - lon1) * np.sign(turn)
        allowed = (there >= -180.0) & (there <= 180.0 + np.degrees(np.abs(turn)))
    else:
        azi = dromic.geodesic_azimuth(lat1, lon1, lat2, lon2)
        lat, lon, _ = dromic.geodesic_direct(lat1, lon1, azi, 1.9e7 * (2.0 * part - 1.0))
    distance = dromic.geodesic_distance(lat, lon, np.broadcast_to(lat3, lat.shape), lon3)
    nearest = np.min(np.where(allowed, distance, np.inf), axis=0)
    to_pole = dromic.geodesic_distance(lat3, lon3, np.copysign(90.0, lat3), lon3)
    nearest = np.where(nearest > to_pole, np.min(distance, axis=0), nearest)
    return int(np.count_nonzero(nearest < np.abs(right) - 1.0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=500)
    parser.add_argument("--functions", nargs="*", default=FUNCTIONS)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    for name in args.functions:
        rhumb, crossing = name.startswith("rhumb"), name.endswith("intersect")
        for kind, km in KINDS.items():
            rng = np.random.default_rng(SEED)
            if crossing:
                lat1, lon1, lat2, lon2 = points(rng, args.cases, 2, km)
                azi1, azi2 = rng.uniform(0, 360, (2, args.cases))
                columns: Columns = (lat1, lon1, azi1, lat2, lon2, azi2)
                measures = "lengths", "place"
            else:
                columns = points(rng, args.cases, 3, km)
                measures = "across", "along"
            with dromic.backend("rust"):
                found = np.stack(getattr(dromic, name)(*columns))
                farther = 0
                if not crossing:
                    farther = with_nearer_points(columns, found[0], rhumb)
                elif rhumb:
                    farther = with_nearer_crossings(columns, found)
                errors_of = of_crossing if crossing else of_foot
                table = [
                    errors_of(x, y, rhumb)
                    for x, y in zip(np.transpose(columns).tolist(), found.T.tolist(), strict=True)
                ]
            errors = np.array(table)
            ends = np.isnan(errors).any(axis=1)
            errors = errors[~ends]
            row: dict[str, Any] = {"function": name, "points": kind, "cases": args.cases}
            row |= {measure: summary(errors[:, j]) for j, measure in enumerate(measures)}
            row |= {"farther": farther, "ends": int(np.count_nonzero(ends))}
            rows.append(row)
            print(
                f"{name:22s} {kind:9s} median, 99 %, largest (nm): "
                + " | ".join(f"{m} " + " ".join(f"{v:.2g}" for v in row[m]) for m in measures)
                + f" | {farther} with a nearer one, {row['ends']} at a pole",
                flush=True,
            )
    args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
