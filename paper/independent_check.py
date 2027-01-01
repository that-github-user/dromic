"""Crossings of two geodesics against an independent program in 128-bit arithmetic.

A comparison with GeographicLib on random pairs (``paper/two_geodesics.py``) hardly tests the
decisions of ``dromic``: which passes cross, which crossing is the closest one, and which one two
segments have. They are at risk in special positions. This script therefore compares ``dromic``
with ``paper/independent_check.cpp``, which numbers all crossings with the pairs of integers of
Theorem 24 (``docs/derivation.md``) and solves one equation for each pair. Both programs have no
code in common.

- *Geodesics* anywhere, almost parallel ones, geodesics close to the equator or to a meridian, two
  descriptions of the same geodesic, geodesics that cross each other on the equator, geodesics
  through a pole, and points and azimuths on a coarse grid. The script compares the closest
  crossings and the lists of all crossings in random ranges. Every other list has a range that ends
  at a crossing, or a few millionths of a meter before or behind it.
- *Segments* anywhere, segments that touch another one with an end, long segments that meet at a
  small angle, also almost opposite to their starts, segments of almost half of the circumference,
  and ends on a coarse grid.

Ends count with a tolerance of ``1e-6`` m, and geodesics that cross at an angle below ``1e-12``
radians as the same one. A crossing that rounding errors can move across one of these limits may be
missing or not. The largest error is multiplied by the sine of the angle.

Run it with ``python paper/independent_check.py``. It needs a C++ compiler with ``libquadmath``,
such as GCC, and takes about half an hour on two cores. It writes ``paper/independent_check.json``.
The option ``--backend numpy`` tests the version without Rust.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

import dromic

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "independent_check.json"
SEED = 20261231
TOLERANCE = 1e-6
PARALLEL = 1e-12
FAR = 4.1e7
"""The closest crossing is always nearer than this, in meters."""
PASS = 2.0003e7
"""Almost the length of the longest shortest paths in meters."""
Array = NDArray[np.float64]


class Reference:
    """The independent program."""

    def __init__(self, folder: str, jobs: int) -> None:
        self.program, self.jobs = f"{folder}/independent_check", jobs
        source = str(HERE / "independent_check.cpp")
        flags = ["-O3", "-march=native", source, "-lquadmath", "-o", self.program]
        subprocess.run(["g++", *flags], check=True)

    def solve(self, mode: str, x: Array) -> tuple[Array, list[Array]]:
        """The first four numbers of each problem, and its crossings."""

        def part(rows: Array) -> tuple[list[Array], list[Array]]:
            command = [self.program, mode, str(len(rows))]
            done = subprocess.run(command, input=rows.tobytes(), capture_output=True, check=True)
            numbers, heads, crossings, at = np.frombuffer(done.stdout), [], [], 0
            for _ in rows:
                end = at + 4 + 5 * int(numbers[at])
                heads.append(numbers[at : at + 4])
                crossings.append(numbers[at + 4 : end].reshape(-1, 5))
                at = end
            return heads, crossings

        with ThreadPoolExecutor(self.jobs) as pool:
            parts = list(pool.map(part, np.array_split(np.ascontiguousarray(x), self.jobs)))
        return np.array([h for heads, _ in parts for h in heads]), [
            c for _, cs in parts for c in cs
        ]


# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------


class Problems:
    """Pairs of geodesics and of segments, one in each row."""

    def __init__(self, seed: list[int], n: int) -> None:
        self.rng, self.n = np.random.default_rng(seed), n

    def between(self, low: float, high: float) -> Array:
        return self.rng.uniform(low, high, self.n)

    def power(self, low: float, high: float) -> Array:
        """Powers of 10 with both signs."""
        value: Array = 10.0 ** self.between(low, high) * self.some(0.5, 1.0, -1.0)
        return value

    def some(self, share: float, x: Any, y: Any) -> Array:
        value: Array = np.where(self.rng.random(self.n) < share, x, y)
        return value

    def of(self, *values: float) -> Array:
        return np.array(values)[self.rng.integers(0, len(values), self.n)]

    def point(self) -> tuple[Array, Array]:
        return np.degrees(np.arcsin(self.between(-1.0, 1.0))), self.between(-180.0, 180.0)

    def azimuth(self) -> Array:
        return self.between(-180.0, 180.0)

    def geodesics(self, kind: str) -> Array:
        one = [*self.point(), self.azimuth()]
        two = [*self.point(), self.azimuth()]
        if kind in ("almost parallel", "the same geodesic"):
            lat, lon, azi = dromic.geodesic_direct(*one, self.between(-3e7, 3e7))
            size = self.power(-11.0, 0.0) if kind == "almost parallel" else 0.0 * lat
            lat = np.clip(lat + size * self.between(-1.0, 1.0), -90.0, 90.0)
            two = [lat, lon + size, azi + size * self.between(-1.0, 1.0) + self.of(0.0, 180.0)]
        elif kind == "close to the equator or a meridian":
            for x in (one, two):
                flat, near = self.rng.random(self.n) < 0.5, self.power(-12.0, 0.5)
                x[0] = np.where(flat, self.power(-12.0, 0.5), self.between(-90.0, 90.0))
                x[2] = np.where(flat, self.of(-90.0, 90.0), self.of(0.0, 180.0)) + near
        elif kind == "common crossing of the equator":
            lon = self.azimuth()
            for x, there in ((one, lon), (two, lon + self.some(0.4, 0.0, self.power(-15.0, -3.0)))):
                x[2] = self.azimuth()
                end = dromic.geodesic_direct(0.0 * lon, there, x[2], self.between(-2e7, 2e7))
                at_node = self.rng.random(self.n) < 0.4
                x[:] = [
                    np.where(at_node, u, v) for u, v in zip((0.0, there, x[2]), end, strict=True)
                ]
        elif kind == "through a pole":
            one[0] = self.of(-90.0, 90.0)
            two[0] = self.some(0.3, one[0], two[0])
            two[2] = self.some(0.5, self.of(0.0, 180.0), two[2])
        elif kind == "on a grid":
            lats = -90.0, -60.0, -45.0, -30.0, -10.0, 0.0, 0.0, 0.0, 10.0, 30.0, 45.0, 60.0, 90.0
            azis = 0.0, 10.0, 30.0, 45.0, 60.0, 80.0, 90.0, 100.0, 120.0, 135.0, 150.0, 170.0, 180.0
            lons = 0.0, 0.0, 10.0, 30.0, 45.0, 60.0, 90.0, 120.0, 135.0, 150.0, 179.0, 180.0
            one, two = (
                [self.of(*v) * self.of(-1.0, 1.0) for v in (lats, lons, azis)] for _ in "12"
            )
        return np.column_stack([*one, *two])

    def length(self, kind: str) -> Array:
        """Any length, or almost half of the circumference, down to the limit of rounding errors."""
        if kind == "any":
            return PASS * self.between(1e-3, 1.0)
        return self.some(
            0.5, self.between(1.9e7, 1.99e7), PASS * (1.0 - 10.0 ** self.between(-8, -2))
        )

    def through(
        self, p: tuple[Array, Array], azi: Array, before: Array, behind: Array
    ) -> list[Array]:
        """The ends of a segment through a point."""
        start = dromic.geodesic_direct(*p, azi, -before)
        return [*start[:2], *dromic.geodesic_direct(*p, azi, behind)[:2]]

    def segments(self, kind: str) -> Array:
        p, azi, length = self.point(), self.azimuth(), self.length("any")
        one = self.through(p, azi, 0.0 * azi, length)
        two = self.through(self.point(), self.azimuth(), 0.0 * azi, self.length("any"))
        if kind == "almost half of the circumference":
            one = self.through(p, azi, 0.0 * azi, self.length("long"))
            two = self.through(self.point(), self.azimuth(), 0.0 * azi, self.length("long"))
        elif kind == "one touches the other":
            # On or next to the equator, at a pole, or anywhere, and often on a meridian
            lat = self.some(0.5, 0.0, self.some(0.3, self.of(-90.0, 90.0), p[0]))
            lat = self.some(0.2, self.power(-14.0, -3.0), lat)
            # Every fifth one touches a part of the equator, whose latitudes have both signs
            flat = self.rng.random(self.n) < 0.2
            p = np.where(flat, 0.0, lat), self.some(0.5, np.rint(p[1]), p[1])
            azi = self.some(0.3, self.of(0.0, 180.0), azi)
            length = self.some(0.5, length, self.length("long"))
            part = self.between(0.0, 1.0)
            one = self.through(p, azi, part * length, (1.0 - part) * length)
            turn = self.between(90.0, 179.3) * self.of(-1.0, 1.0)
            lons = p[1] - part * turn, p[1] + (1.0 - part) * turn
            equator = self.of(-0.0, 0.0), lons[0], self.of(-0.0, 0.0), lons[1]
            one = [np.where(flat, u, v) for u, v in zip(equator, one, strict=True)]
            length = self.some(0.5, self.length("any"), self.length("long"))
            two = [*p, *dromic.geodesic_direct(*p, self.azimuth(), length)[:2]]
            two[0] = np.where(flat, self.of(-0.0, 0.0), two[0])
        elif kind in ("small angle", "small angle almost opposite to the starts"):
            other = azi + self.power(-2.5, 1.3) + self.of(0.0, 180.0)
            two_azimuths, both = (azi, other), []
            for a in two_azimuths:
                length = self.some(0.5, self.between(1.6e7, 1.93e7), self.length("any"))
                before = self.between(0.0, 1.0) * length
                if kind != "small angle":
                    length = self.between(1.7e7, 1.93e7)
                    before = self.between(0.85, 1.0) * length
                both.append(self.through(p, a, before, length - before))
            one, two = both
        elif kind == "ends on a grid":
            lats = 0.0, 0.0, 0.0, 10.0, 30.0, 45.0, 60.0, 87.0, 88.0, 90.0
            lons = (
                0.0,
                0.0,
                1.0,
                2.0,
                10.0,
                30.0,
                60.0,
                90.0,
                120.0,
                150.0,
                170.0,
                178.0,
                179.0,
                180.0,
            )
            both = [
                [self.of(*v) * self.of(-1.0, 1.0) for v in (lats, lons, lats, lons)] for _ in "12"
            ]
            one, two = both
        x = np.column_stack([*one, *two])
        # Exchange the segments and the ends of each of them
        for order in ([4, 5, 6, 7, 0, 1, 2, 3], [2, 3, 0, 1, 4, 5, 6, 7], [0, 1, 2, 3, 6, 7, 4, 5]):
            chosen = self.rng.random(self.n) < 0.5
            x[chosen] = x[chosen][:, order]
        return x


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


class Report:
    def __init__(self, problem: str, kind: str) -> None:
        self.row: dict[str, Any] = {"problem": problem, "kind": kind, "pairs": 0, "crossings": 0}
        self.row |= {"missing": 0, "wrong": 0, "largest error": 0.0}

    def add(self, key: str, value: float, x: Array) -> None:
        self.row[key] += int(value)
        if value:
            print("   ", key, x.tolist(), flush=True)

    def compare(self, x: Array, true: Array, inside: Array, found: Array, error: Array) -> None:
        """``true`` has the lengths and sines of all crossings close to the ranges, ``inside`` how
        far they lie inside of the ranges, and ``error`` the possible rounding errors in meters."""
        self.row["pairs"] += 1
        self.row["crossings"] += int(np.sum((inside >= 0.0) & (true[:, 2] > PARALLEL)))
        sure = (inside > error - TOLERANCE) & (true[:, 2] > 1.01 * PARALLEL)
        possible = (inside > -error - TOLERANCE) & (true[:, 2] > 0.99 * PARALLEL)
        apart = np.abs(true[:, None, :2] - found[None, :, :]).max(axis=2)
        same = apart <= error[:, None] + TOLERANCE * (np.abs(inside[:, None]) <= 2.0 * TOLERANCE)
        self.add("missing", np.sum(sure & ~same.any(axis=1)), x)
        # Each result belongs to another crossing
        right = same & possible[:, None]
        self.add("wrong", len(found) - np.sum(right.any(axis=1)), x)
        clear = right & (inside >= 0.0)[:, None]
        errors = np.where(clear, apart, 0.0) * true[:, 2:3]
        self.row["largest error"] = max(
            self.row["largest error"], 1e9 * float(errors.max(initial=0.0))
        )


def rounding(true: Array) -> Array:
    """Possible rounding errors in meters. They grow with the lengths and at small angles."""
    ways = np.abs(true[:, 0]) + np.abs(true[:, 1])
    value: Array = (3e-8 + 5e-16 * ways) / np.maximum(true[:, 2], 1e-30)
    return value


def closest(reference: Reference, problems: Problems, kind: str) -> dict[str, Any]:
    x, report = problems.geodesics(kind), Report("closest crossing", kind)
    limits = np.tile([-FAR, FAR, -FAR, FAR, FAR], (problems.n, 1))
    crossings = reference.solve("within", np.column_stack([x, limits]))[1]
    results = np.array(dromic.geodesic_intersect(*x.T)).T
    for row, true, result in zip(x, crossings, results, strict=True):
        error, way = rounding(true), np.abs(true[:, 0]) + np.abs(true[:, 1])
        clear, possible = true[:, 2] > 1.01 * PARALLEL, true[:, 2] > 0.99 * PARALLEL
        # Two crossings can be equally close
        good = way <= (way + error)[clear].min(initial=np.inf) + error
        if np.isnan(result[0]):
            # The same geodesic has no closest crossing
            report.row["pairs"] += 1
            report.add("missing", not (~clear).any(), row)
            continue
        right = (np.abs(true[:, :2] - result[2:]).max(axis=1) <= error) & good & possible
        few = true[right] if right.any() else true[clear & good][:1]
        report.compare(row, few, np.full(len(few), 1.0), result[None, 2:], rounding(few))
    return report.row


def lists(reference: Reference, problems: Problems, kind: str) -> dict[str, Any]:
    x, report, n = problems.geodesics(kind), Report("all crossings", kind), problems.n
    rng, beyond = problems.rng, 1.0
    middle = rng.uniform(-1e8, 1e8, (n, 2))
    half = 10.0 ** rng.uniform(5.0, 8.3, (n, 2))
    limits = np.stack([middle - half, middle + half], axis=2).reshape(n, 4)
    most = np.where(rng.random(n) < 0.5, np.inf, 10.0 ** rng.uniform(7.0, 8.5, n))
    # Every other pair gets ranges that end at a crossing, or next to it
    around = np.tile([-6e7, 6e7, -6e7, 6e7, 1.2e8], (n, 1))
    crossings = reference.solve("within", np.column_stack([x, around])[::2])[1]
    for i, true in enumerate(crossings):
        true = true[true[:, 2] > 1e-2]
        if len(true):
            limits[2 * i], most[2 * i] = around[0, :4], np.inf
            hit, side = true[rng.integers(len(true))], rng.integers(4)
            limits[2 * i, side] = hit[side // 2] + rng.choice([0.0, 5e-7, -5e-7, 3e-6, -3e-6])
            if rng.random() < 0.5:
                other = (side + 2) % 4
                limits[2 * i, other] = hit[other // 2] + rng.choice([0.0, 5e-7, -5e-7])
    wider = limits + beyond * np.array([-1.0, 1.0, -1.0, 1.0])
    crossings = reference.solve("within", np.column_stack([x, wider, most + beyond]))[1]
    for row, (low1, high1, low2, high2), sum_max, true in zip(
        x, limits, most, crossings, strict=True
    ):
        ranges = {"s1_min": low1, "s2_min": low2, "sum_max": sum_max}
        found = np.array(dromic.geodesic_intersections_within(*row, high1, high2, **ranges))[2:].T
        s1, s2 = true[:, 0], true[:, 1]
        left = [s1 - low1, high1 - s1, s2 - low2, high2 - s2, sum_max - np.abs(s1) - np.abs(s2)]
        report.compare(
            np.append(row, ranges["s1_min"]), true, np.min(left, axis=0), found, rounding(true)
        )
    return report.row


def segments(reference: Reference, problems: Problems, kind: str) -> dict[str, Any]:
    x, report = problems.segments(kind), Report("segments", kind)
    heads, crossings = reference.solve("segments", np.column_stack([x, np.full(problems.n, 10.0)]))
    results = np.array(dromic.geodesic_segment_intersect(*x.T)).T
    for row, head, true, result in zip(x, heads, crossings, results, strict=True):
        # Only pairs of segments with a unique shortest path
        if head[3] == 0.0:
            s1, s2 = true[:, 0], true[:, 1]
            inside = np.min([s1, head[1] - s1, s2, head[2] - s2], axis=0)
            # The ends determine the azimuth of a long segment with a larger error
            left = max(1.0 - max(head[1:3]) / 2.0004e7, 1e-9)
            error = rounding(true) * (1.0 + 0.02 / left**0.5 + 1e-3 / left * (left < 0.03))
            if (true[:, 2] <= PARALLEL).any() and np.isnan(result[0]):
                # Two parts of the same geodesic
                report.row["pairs"] += 1
                continue
            found = result[None, 2:] if np.isfinite(result[0]) else np.empty((0, 2))
            report.compare(row, true, inside, found, error)
    return report.row


GEODESICS = (
    "anywhere",
    "almost parallel",
    "close to the equator or a meridian",
    "the same geodesic",
    "common crossing of the equator",
    "through a pole",
    "on a grid",
)
SEGMENTS = (
    "anywhere",
    "one touches the other",
    "small angle",
    "small angle almost opposite to the starts",
    "almost half of the circumference",
    "ends on a grid",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=int, default=10_000, help="problems of each kind")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--backend", choices=("numpy", "rust"), default="rust")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as folder, dromic.geodesic_backend(args.backend):
        reference = Reference(folder, args.jobs)
        for number, (solve, kinds) in enumerate(
            ((closest, GEODESICS), (lists, GEODESICS), (segments, SEGMENTS))
        ):
            for i, kind in enumerate(kinds):
                rows.append(solve(reference, Problems([SEED, number, i], args.pairs), kind))
                print(rows[-1], flush=True)
    result = {"version": dromic.__version__, "rows": rows}
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
