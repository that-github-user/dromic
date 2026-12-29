"""True errors of the geodesic between two points on WGS84 (Experiment 6 of the paper).

The script solves the inverse problem of geodesy for random pairs of points with
``dromic.geodesic_inverse``, which needs no iteration on WGS84, and with GeographicLib, which uses
Karney's method with Newton steps (its C version, by ``pyproj.Geod``). Both run in double precision.
It computes the exact geodesic for the same binary inputs in 45-digit arithmetic and records

* the error of the length,
* the larger error of the azimuths at both points,
* the largest distance between both geodesics. This is the distance between the end of the computed
  geodesic and the second point or, for geodesics of more than 10,000 km, also the distance at
  10,000 km from the first point, where a small error of the azimuth has the largest effect.

Run it with ``python paper/inverse_accuracy.py`` (about three minutes, needs ``mpmath`` and
``pyproj``). It writes ``paper/inverse_accuracy.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
from point_pairs import KINDS, Columns, point_pairs
from pyproj import Geod
from wgs84_accuracy import DEG, E2, SEED, A, Geodesic, summary

import dromic

OUT_PATH = Path(__file__).resolve().parent / "inverse_accuracy.json"
MEASURES = ("length", "azimuth", "line")
QUARTER = mp.mpf(10_000_000)


def by_dromic(columns: Columns) -> Columns:
    """Azimuths at both points (deg) and lengths (m) by the compiled version of ``dromic``."""
    with dromic.geodesic_backend("rust"):
        azi1, azi2, s12 = dromic.geodesic_inverse(*columns)
    return np.asarray(azi1), np.asarray(azi2), np.asarray(s12)


def by_geographiclib(columns: Columns) -> Columns:
    """The same by the C version of GeographicLib."""
    lat1, lon1, lat2, lon2 = columns
    azi1, azi2, s12 = Geod(ellps="WGS84").inv(lon1, lat1, lon2, lat2, return_back_azimuth=False)
    return np.asarray(azi1), np.asarray(azi2), np.asarray(s12)


def position(geodesic: Geodesic, s: Any) -> tuple[Any, Any]:
    """Latitude and longitude (deg) at the distance ``s`` from the first point."""
    curve = geodesic.curve
    arc = curve.arc(curve.length(geodesic.start) + s)
    turn = (curve.longitude(arc) - curve.longitude(geodesic.start)) / DEG
    return mp.atan(curve.tan_phi(arc)) / DEG, geodesic.lon + turn


def distance(p: tuple[Any, Any], q: tuple[Any, Any]) -> Any:
    """Distance of two adjacent points in nanometers."""
    lat, turn = q[0], p[1] - q[1]
    turn -= 360 * mp.nint(turn / 360)
    w2 = 1 - E2 * mp.sin(lat * DEG) ** 2
    north = (p[0] - lat) * DEG * A * (1 - E2) / w2 / mp.sqrt(w2)
    east = turn * DEG * A * mp.cos(lat * DEG) / mp.sqrt(w2)
    return 1e9 * mp.hypot(north, east)


def turned(azi: Any, exact: Any) -> Any:
    """Absolute difference of two azimuths in degrees."""
    turn = azi - exact
    return abs(turn - 360 * mp.nint(turn / 360))


def errors(pair: list[float], result: list[float], exact: Geodesic) -> list[float]:
    """Errors of the length (nm), of the azimuths (deg), and of the course of the geodesic (nm)."""
    azi1, azi2, s12 = (mp.mpf(v) for v in result)
    curve = exact.curve
    length = curve.length(exact.end) - curve.length(exact.start)
    at_end = mp.atan2(curve.sin0, curve.cos0 * mp.cos(exact.end)) / DEG
    azimuth = max(turned(azi1, exact.azi / DEG), turned(azi2, at_end))
    computed = Geodesic(pair[0], pair[1], azi1 * DEG)
    line = distance(position(computed, s12), (mp.mpf(pair[2]), mp.mpf(pair[3])))
    if length > QUARTER:
        line = max(line, distance(position(computed, QUARTER), position(exact, QUARTER)))
    return [float(1e9 * abs(s12 - length)), float(azimuth), float(line)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    for kind in KINDS:
        columns = point_pairs(np.random.default_rng(SEED), args.pairs, kind)
        pairs = np.stack(columns, axis=1).tolist()
        exact = [Geodesic.between(*pair) for pair in pairs]
        row: dict[str, Any] = {"points": kind, "pairs": args.pairs}
        for method, solve in (("dromic", by_dromic), ("geographiclib", by_geographiclib)):
            results = np.stack(solve(columns), axis=1).tolist()
            table = np.array([errors(*v) for v in zip(pairs, results, exact, strict=True)])
            row[method] = {name: summary(table[:, j]) for j, name in enumerate(MEASURES)}
        rows.append(row)
        for method in ("dromic", "geographiclib"):
            print(
                f"{kind:16s} {method:13s} median, 99 %, largest: "
                + " | ".join(
                    f"{name} " + " ".join(f"{v:.2g}" for v in row[method][name])
                    for name in MEASURES
                ),
                flush=True,
            )
    args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
