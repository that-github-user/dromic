"""Accuracy and speed on WGS84 against Karney's own C++ library, GeographicLib.

Both libraries solve the same random problems in double precision: the inverse and the direct
problem of geodesics, the closest crossing of two geodesics, and the inverse and the direct problem
of rhumb lines. The exact results for the same binary inputs come from 45-digit arithmetic, and the
script records for each kind of points

* the error of each length and of each place in nanometers, and of the azimuths in degrees,
* the largest distance of the geodesic between two points from the exact one ("course"),
* the time per problem on one core. Both libraries solve the problems one after the other in a
  compiled loop (``geographiclib_batch.cpp`` and ``single_calls``). ``dromic`` also gets the whole
  list at once, and it is called from Python for each problem.

GeographicLib is used twice, built with its own settings and built for the processor of the
computer. The paper compares with the second one, which is faster.

``dromic`` returns azimuths between 0 and 360 degrees and GeographicLib between -180 and 180, where
double precision is finer. For azimuths above 180 degrees the script therefore takes the azimuth of
the mirrored problem from ``dromic`` and changes its sign, so that the range is the same.

For the geodesic between two points, the kinds of points include all categories of Karney's test
set (https://doi.org/10.5281/zenodo.32156). With ``--testset FILE`` the script also solves the
problems of this set, or of a part of it, with both libraries and compares the lengths with the
exact ones in the file. It compares its own reference with the first 100 of them.

In the direct problems the errors of both libraries are close to each other. The script therefore
repeats these problems with eight other sets of random numbers and records the quotients of the
errors.

Run it with ``python paper/geographiclib_comparison.py --flags "-I... -L... -lGeographicLib"
--tuned="-march=native -I... -L... -lGeographicLib"``. It needs a C++ compiler, a Rust compiler,
``mpmath``, ``pyproj``, and ``geographiclib``, and it takes about 90 minutes on two cores. It writes
``paper/geographiclib_comparison.json``.

With ``--fixture`` it only writes ``tests/fixtures/geographiclib_wgs84.npz``: a few problems of each
kind with the results of GeographicLib, against which the tests of the package compare its own. With
``--problem geodesic_inverse`` it only repeats the errors for one problem, with ``--azimuths`` only
the test that separates the azimuths by their ranges, with ``--distances`` only the largest errors
of the length for given distances, with ``--repeat-directs`` only the test with other random
numbers (for one of the problems if ``--problem`` names it), and with ``--times`` only the
measurement of the times, on another computer for example.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import shlex
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import geometry_accuracy as geometry
import mpmath as mp
import numpy as np
from array_lines_accuracy import exact_rhumb_direct, exact_rhumb_inverse
from inverse_accuracy import errors as errors_between
from numpy.typing import NDArray
from point_pairs import KINDS, SPECIAL, Columns, point_pairs
from this_machine import first_line, processor, program
from wgs84_accuracy import DEG, Geodesic, summary

import dromic
from dromic.rust import cpu_isa

PAPER_DIR = Path(__file__).resolve().parent
OUT_PATH = PAPER_DIR / "geographiclib_comparison.json"
FIXTURE_PATH = PAPER_DIR.parent / "tests" / "fixtures" / "geographiclib_wgs84.npz"
SEED = 20261225
SIZES = {"1000 km": 1.0e6, "10 km": 1.0e4, "100 m": 100.0}
QUARTER = 10_001_965.7
"""Length of a meridian from the equator to a pole in meters."""
TIMED = 100_000
DISTANCES = [10.0 ** (k / 2) for k in range(-6, 15)] + [1.99e7]
"""Distances in meters for the largest errors of the length."""
Array = NDArray[np.float64]

# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------


def directs(rng: np.random.Generator, n: int, kind: str) -> Columns:
    """Starting points, azimuths, and lengths."""
    lat, lon = np.degrees(np.arcsin(rng.uniform(-1, 1, n))), rng.uniform(-180, 180, n)
    s12 = np.full(n, SIZES[kind]) if kind in SIZES else rng.uniform(0, 2.0e7, n)
    return lat, lon, rng.uniform(0, 360, n), s12


def rhumb_directs(rng: np.random.Generator, n: int, kind: str) -> Columns:
    """The same for rhumb lines, none of which reaches a pole."""
    lat, lon, azi, s12 = directs(rng, n, kind)
    room = 0.99 * QUARTER * (1 - np.abs(lat) / 90)
    s12 = np.minimum(s12, room / np.maximum(np.abs(np.cos(np.radians(azi))), 1e-9))
    return lat, lon, azi, s12


def rhumb_pairs(rng: np.random.Generator, n: int, kind: str) -> Columns:
    if kind != "almost along a parallel":
        return point_pairs(rng, n, kind)
    lat, lon = np.degrees(np.arcsin(rng.uniform(-0.98, 0.98, n))), rng.uniform(-180, 180, n)
    rise = 10.0 ** rng.uniform(-8, -2, n) * rng.choice([-1, 1], n)
    return lat, lon, lat + rise, lon + rng.uniform(1, 100, n)


def crossings(rng: np.random.Generator, n: int, kind: str) -> Columns:
    """Two geodesics through random points with random azimuths."""
    lat1, lon1, lat2, lon2 = geometry.points(rng, n, 2, geometry.KINDS[kind])
    return lat1, lon1, rng.uniform(0, 360, n), lat2, lon2, rng.uniform(0, 360, n)


# ---------------------------------------------------------------------------
# Errors of the results of all methods for one problem
# ---------------------------------------------------------------------------


def turned(azi: float, exact: Any) -> float:
    turn = mp.mpf(azi) - exact
    return float(abs(turn - 360 * mp.nint(turn / 360)))


def moved(lat: float, lon: float, exact: Any) -> float:
    """Distance of a computed place from the exact one in nanometers."""
    return float(1e9 * mp.hypot(*geometry.offset((mp.mpf(lat), mp.mpf(lon), None), exact)))


def of_inverse(job: tuple[list[float], list[list[float]]]) -> list[list[float]]:
    x, found = job
    exact = Geodesic.between(*x)
    return [errors_between(x, y, exact) for y in found]


def of_direct(job: tuple[list[float], list[list[float]]]) -> list[list[float]]:
    x, found = job
    exact = geometry.on_geodesic(Geodesic(x[0], x[1], x[2] * DEG), mp.mpf(x[3]))
    return [[moved(y[0], y[1], exact), turned(y[2], exact[2] / DEG)] for y in found]


def of_crossing(job: tuple[list[float], list[list[float]]]) -> list[list[float]]:
    x, found = job
    return [list(geometry.of_crossing(x, y, False)) for y in found]


def of_rhumb_inverse(job: tuple[list[float], list[list[float]]]) -> list[list[float]]:
    x, found = job
    azi, s12 = exact_rhumb_inverse(*[mp.mpf(v) for v in x])
    return [[float(1e9 * abs(mp.mpf(y[1]) - s12)), turned(y[0], azi)] for y in found]


def of_rhumb_direct(job: tuple[list[float], list[list[float]]]) -> list[list[float]]:
    x, found = job
    exact = exact_rhumb_direct(*[mp.mpf(v) for v in x])
    return [[moved(y[0], y[1], exact)] for y in found]


Problem = tuple[Callable[..., Columns], tuple[str, ...], int, Callable[..., Any], tuple[str, ...]]
NEAR = ("anywhere", *SIZES)
PROBLEMS: dict[str, Problem] = {
    "geodesic_inverse": (
        point_pairs,
        (*KINDS, *SPECIAL),
        3,
        of_inverse,
        ("length", "azimuth", "course"),
    ),
    "geodesic_direct": (directs, NEAR, 3, of_direct, ("place", "azimuth")),
    "geodesic_intersect": (crossings, NEAR, 4, of_crossing, ("length", "place")),
    "rhumb_inverse": (
        rhumb_pairs,
        (*NEAR, "almost along a parallel"),
        2,
        of_rhumb_inverse,
        ("length", "azimuth"),
    ),
    "rhumb_direct": (rhumb_directs, NEAR, 2, of_rhumb_direct, ("place",)),
}

# ---------------------------------------------------------------------------
# Both libraries
# ---------------------------------------------------------------------------


class Library:
    """GeographicLib behind the program ``geographiclib_batch.cpp``."""

    def __init__(self, folder: Path, name: str, flags: str) -> None:
        self.folder, self.program = folder, folder / name
        source = str(PAPER_DIR / "geographiclib_batch.cpp")
        command = ["c++", "-O3", "-std=c++17", source, "-o", str(self.program)]
        subprocess.run([*command, *shlex.split(flags)], check=True)
        self.version = ""

    def solve(self, problem: str, columns: Columns, passes: int = 1) -> tuple[Array, float]:
        """Results, and the time per problem in nanoseconds."""
        given, found = self.folder / "in.bin", self.folder / "out.bin"
        np.stack(columns, axis=1).astype(np.float64).tofile(given)
        command = [self.program, problem, given, found, str(passes)]
        out = subprocess.run(command, capture_output=True, text=True, check=True).stdout.split()
        self.version = out[0]
        return np.fromfile(found).reshape(len(columns[0]), -1), float(out[1])


class SingleCalls(Library):
    """The compiled solver behind the program in ``single_calls``, called once for each problem."""

    def __init__(self, folder: Path) -> None:
        target = folder / "target"
        self.folder, self.program = folder, target / "release" / "single-calls"
        manifest = str(PAPER_DIR / "single_calls" / "Cargo.toml")
        command = [program("cargo") or "cargo", "build", "--release", "--quiet"]
        command += ["--manifest-path", manifest, "--target-dir", str(target)]
        subprocess.run(command, check=True)
        self.version = ""


DIRECT = ("geodesic_direct", "rhumb_direct")
AZIMUTHS = {"geodesic_inverse": (0, 1), "geodesic_direct": (2,), "rhumb_inverse": (0,)}
"""The columns of the results that contain azimuths."""


def mirrored(problem: str, columns: Columns) -> Columns:
    """The same problem, reflected at the meridian of Greenwich.

    The difference in it is exact for the azimuths above 180 degrees, for which it is used.
    """
    if problem == "geodesic_direct":
        lat, lon, azi, s12 = columns
        return lat, -lon, (360.0 - azi) % 360.0, s12
    lat1, lon1, lat2, lon2 = columns
    return lat1, -lon1, lat2, -lon2


def by_dromic(engine: str, problem: str, columns: Columns) -> Array:
    """Results of ``dromic``, with azimuths between -180 and 180 degrees."""
    with dromic.geodesic_backend(engine), dromic.rhumb_backend(engine):
        table = np.stack(getattr(dromic, problem)(*columns), axis=1)
        if problem in AZIMUTHS:
            other = np.stack(getattr(dromic, problem)(*mirrored(problem, columns)), axis=1)
            for k in AZIMUTHS[problem]:
                table[:, k] = np.where(table[:, k] > 180.0, -other[:, k], table[:, k])
    return table


def times(problem: str, columns: Columns, libraries: dict[str, Library]) -> dict[str, float]:
    """Nanoseconds per problem, the best of several rounds in which all methods take turns.

    ``dromic`` stands for the whole list at once and "single call" for calls from Python.
    """
    whole = getattr(dromic, problem)
    single = getattr(dromic, f"{problem}_scalar", whole)
    rows = np.stack(columns, axis=1)[:20_000].tolist()
    best = dict.fromkeys(("dromic", "single call", *libraries), float("inf"))
    for _ in range(8):
        start = time.perf_counter_ns()
        found = whole(*columns, threads=1)
        spent = {"dromic": (time.perf_counter_ns() - start) / len(columns[0])}
        start = time.perf_counter_ns()
        for row in rows:
            single(*row)
        spent["single call"] = (time.perf_counter_ns() - start) / len(rows)
        for name, library in libraries.items():
            table, spent[name] = library.solve(problem, columns, 2)
            if isinstance(library, SingleCalls):
                # Not all functions for single problems have the last bits of those for lists
                gap = np.abs(table.T - np.stack(found))
                if np.minimum(gap, np.abs(gap - 360.0)).max() > 1e-6:
                    raise ArithmeticError("single calls and lists have different results")
        best = {name: min(best[name], spent[name]) for name in best}
    return best


def difference_from(row: list[str]) -> tuple[Any, Any]:
    """Difference of the reference from a published geodesic, in nanometers and in degrees."""
    lat1, lon1, azi1, lat2, lon2, azi2, s12 = (mp.mpf(v) for v in row[:7])
    g = Geodesic.between(lat1, lon1, lat2, lon2)
    at_end = mp.atan2(g.curve.sin0, g.curve.cos0 * mp.cos(g.end)) / DEG
    turns = [g.azi / DEG - azi1, at_end - azi2]
    azimuth = max(abs(turn - 360 * mp.nint(turn / 360)) for turn in turns)
    return 1e9 * abs(g.curve.length(g.end) - g.curve.length(g.start) - s12), azimuth


def check_reference(testset: Path | None) -> dict[str, Any]:
    """Differences between the reference and Karney's published geodesics (nm and degrees)."""
    from geographiclib.test import test_geodesic

    text = inspect.getsource(test_geodesic.GeodesicTest)
    text = text[text.index("testcases = [") : text.index("]]") + 1]
    rows = [row.split(",") for row in re.findall(r"\[([^\[\]]+)\]", text)]
    length, azimuth = (max(v) for v in zip(*map(difference_from, rows), strict=True))
    result = {"geodesics": len(rows), "length": float(length), "azimuth": float(azimuth)}
    if testset:
        with testset.open(encoding="utf-8") as file:
            rows = [line.split() for line, _ in zip(file, range(100), strict=False)]
        length, azimuth = (max(v) for v in zip(*map(difference_from, rows), strict=True))
        result |= {"testset_geodesics": len(rows)}
        result |= {"testset_length": float(length), "testset_azimuth": float(azimuth)}
    return result


def on_testset(path: Path, libraries: dict[str, Library]) -> list[dict[str, Any]]:
    """Errors of the lengths (nm) for Karney's test set, in parts of 50,000 geodesics."""
    lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines()]
    given = np.array([[line[0], line[1], line[3], line[4]] for line in lines], float)
    exact = [mp.mpf(line[6]) for line in lines]
    found = {
        name: lib.solve("geodesic_inverse", tuple(given.T))[0] for name, lib in libraries.items()
    }
    found["dromic"] = by_dromic("rust", "geodesic_inverse", tuple(given.T))
    parts = []
    for i in range(0, len(lines), 50_000):
        cut = slice(i, i + 50_000)
        part: dict[str, Any] = {"first": i, "count": len(lines[cut])}
        for name, table in found.items():
            errors = [
                float(1e9 * abs(mp.mpf(s) - t))
                for s, t in zip(table[cut, 2].tolist(), exact[cut], strict=True)
            ]
            part[name] = summary(np.array(errors))
        parts.append(part)
        print("test set", part, flush=True)
    return parts


def azimuth_ranges(library: Library, problems: int = 3000) -> dict[str, dict[str, float]]:
    """Median errors of the azimuths in both halves of the circle in degrees.

    Between 180 and 360 degrees, where ``dromic`` returns coarser numbers than GeographicLib, the
    exact azimuth, rounded to the same number of digits, shows the effect of the range alone, and
    the mirrored problem gives the result of ``dromic`` without it.
    """
    columns = point_pairs(np.random.default_rng(SEED + 1), problems, "anywhere")
    exact = [Geodesic.between(*x).azi / DEG % 360 for x in np.stack(columns, axis=1).tolist()]
    found = {
        "dromic": dromic.geodesic_inverse(*columns)[0],
        "mirrored": by_dromic("rust", "geodesic_inverse", columns)[:, 0],
        "geographiclib": library.solve("geodesic_inverse", columns)[0][:, 0],
        "rounded": np.array([float(v) for v in exact]),
    }
    east = np.array([v <= 180 for v in exact])
    result: dict[str, dict[str, float]] = {"0 to 180": {}, "180 to 360": {}}
    for name, azimuths in found.items():
        errors = np.array([turned(a, v) for a, v in zip(azimuths.tolist(), exact, strict=True)])
        result["0 to 180"][name] = float(np.median(errors[east]))
        result["180 to 360"][name] = float(np.median(errors[~east]))
    return result


def by_distance(library: Library, pool: Any, problems: int = 1000) -> list[dict[str, float]]:
    """Largest errors of the length (nm) for random pairs of points at given distances."""
    rows = []
    for k, s12 in enumerate(DISTANCES):
        lat1, lon1, azi1, _ = directs(np.random.default_rng(SEED + 100 + k), problems, "anywhere")
        lat2, lon2, _ = dromic.geodesic_direct(lat1, lon1, azi1, s12)
        columns = (lat1, lon1, lat2, lon2)
        found = [
            by_dromic("rust", "geodesic_inverse", columns),
            library.solve("geodesic_inverse", columns)[0],
        ]
        given, both = np.stack(columns, axis=1), np.stack(found, axis=1)
        jobs = zip(given.tolist(), both.tolist(), strict=True)
        largest = np.array(pool.map(of_inverse, jobs, chunksize=25))[:, :, 0].max(axis=0)
        rows.append({"distance": s12, "count": problems})
        rows[-1] |= {"dromic": float(largest[0]), "geographiclib": float(largest[1])}
        print(rows[-1], flush=True)
    return rows


def other_random_numbers(
    library: Library, pool: Any, problems: int, names: Iterable[str] = DIRECT, sets: int = 8
) -> list[dict[str, Any]]:
    """Errors of ``dromic`` divided by those of GeographicLib for direct problems.

    Each set of random numbers gives the quotients of the medians, of the 99 percent quantiles, and
    of the largest errors, for the places and for the azimuths, if the problem has them.
    """
    rows = []
    for problem in names:
        make, kinds, _, errors, measures = PROBLEMS[problem]
        for kind in kinds:
            quotients: list[list[list[float]]] = [[] for _ in measures]
            for k in range(1, sets + 1):
                columns = make(np.random.default_rng(SEED + k), problems, kind)
                found = [by_dromic("rust", problem, columns), library.solve(problem, columns)[0]]
                given, both = np.stack(columns, axis=1), np.stack(found, axis=1)
                jobs = zip(given.tolist(), both.tolist(), strict=True)
                table = np.array(pool.map(errors, jobs, chunksize=25))
                for j, found_quotients in enumerate(quotients):
                    ours, theirs = summary(table[:, 0, j]), summary(table[:, 1, j])
                    found_quotients.append([a / b for a, b in zip(ours, theirs, strict=True)])
            rows.append({"problem": problem, "points": kind, "count": problems})
            rows[-1]["quotients_median_99_largest"] = dict(zip(measures, quotients, strict=True))
            print(rows[-1], flush=True)
    return rows


def write_fixture(library: Library, problems: int = 40) -> None:
    """Problems of all kinds with the results of GeographicLib, for the tests of the package."""
    arrays: dict[str, Any] = {}
    for problem, (make, kinds, _, _, _) in PROBLEMS.items():
        lists = [
            make(np.random.default_rng(SEED + k), problems, kind) for k, kind in enumerate(kinds)
        ]
        columns = tuple(np.concatenate(c) for c in zip(*lists, strict=True))
        arrays[f"{problem}_given"] = np.stack(columns, axis=1)
        arrays[f"{problem}_found"] = library.solve(problem, columns)[0]
        arrays[f"{problem}_kinds"] = np.repeat(np.array(kinds), problems)
    np.savez_compressed(FIXTURE_PATH, version=np.array(library.version), **arrays)
    print(f"Wrote {FIXTURE_PATH}")


def compare(
    problem: str, args: argparse.Namespace, libraries: dict[str, Library], pool: Any
) -> list[dict[str, Any]]:
    """Errors and times of all methods for all kinds of points of one problem."""
    make, kinds, _, errors, measures = PROBLEMS[problem]
    library, tuned = libraries["geographiclib"], libraries["tuned"]
    rows = []
    for kind in kinds:
        columns = make(np.random.default_rng(SEED), args.problems, kind)
        found = {
            "dromic": by_dromic("rust", problem, columns),
            "numpy": by_dromic("numpy", problem, columns),
            "geographiclib": library.solve(problem, columns)[0],
            "tuned": tuned.solve(problem, columns)[0],
        }
        if problem == "geodesic_intersect":  # all found the same crossings
            gap = np.abs(found["dromic"] - found["geographiclib"])[:, 2:]
            if gap.max() > 0.01:
                raise ArithmeticError("different crossings")
        jobs = zip(
            np.stack(columns, axis=1).tolist(),
            np.stack(list(found.values()), axis=1).tolist(),
            strict=True,
        )
        table = np.array(pool.map(errors, jobs, chunksize=25))
        row: dict[str, Any] = {"problem": problem, "points": kind, "count": args.problems}
        for j, method in enumerate(found):
            row[method] = {name: summary(table[:, j, k]) for k, name in enumerate(measures)}
        many = make(np.random.default_rng(SEED), TIMED, kind)
        row["ns"] = times(problem, many, libraries)
        rows.append(row)
        text = " | ".join(
            f"{name} "
            + " ".join(f"{v:.2g}" for v in row["dromic"][name])
            + " against "
            + " ".join(f"{v:.2g}" for v in row["geographiclib"][name])
            for name in measures
        )
        spent = " ".join(f"{k} {v:.0f}" for k, v in row["ns"].items())
        print(f"{problem:18s} {kind:23s} {text} | ns: {spent}", flush=True)
    return rows


def merge(rows: list[dict[str, Any]], new: list[dict[str, Any]]) -> None:
    """Replaces the rows for the same problem and the same points."""
    changed = {(row["problem"], row["points"]): row for row in new}
    rows[:] = [changed.get((row["problem"], row["points"]), row) for row in rows]


def machine() -> dict[str, Any]:
    """The processor and the compilers behind the times."""
    compilers = [first_line("c++", "--version"), first_line("rustc", "--version")]
    return {"processor": processor(), "vector_unit": cpu_isa(), "compilers": compilers}


def all_libraries(folder: Path, args: argparse.Namespace) -> dict[str, Library]:
    """Both builds of GeographicLib, and the program that calls ``dromic``."""
    library = Library(folder, "standard", args.flags)
    tuned = Library(folder, "tuned", args.tuned) if args.tuned else library
    return {"geographiclib": library, "tuned": tuned, "compiled call": SingleCalls(folder)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flags", default="-lGeographicLib", help="for the library as it is")
    parser.add_argument("--tuned", default="", help="for a library built for this processor")
    parser.add_argument("--problems", type=int, default=10_000, help="number per kind of points")
    parser.add_argument("--testset", type=Path, help="Karney's test set or a part of it")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--fixture", action="store_true", help="only write the file for the tests")
    parser.add_argument(
        "--problem", choices=PROBLEMS, help="only repeat the errors for one problem"
    )
    parser.add_argument("--azimuths", action="store_true", help="only repeat the test of ranges")
    parser.add_argument("--distances", action="store_true", help="only errors by distance")
    parser.add_argument("--repeat-directs", action="store_true", help="only other random numbers")
    parser.add_argument("--times", action="store_true", help="only measure the times again")
    args = parser.parse_args()
    if args.fixture:
        with tempfile.TemporaryDirectory() as folder:
            write_fixture(Library(Path(folder), "standard", args.flags))
        return
    if args.azimuths:
        with tempfile.TemporaryDirectory() as folder:
            ranges = azimuth_ranges(Library(Path(folder), "tuned", args.tuned or args.flags))
        result = json.loads(args.out.read_text(encoding="utf-8")) | {"azimuth_ranges": ranges}
        print(ranges)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        return
    if args.repeat_directs or args.distances:
        with tempfile.TemporaryDirectory() as folder, Pool(args.processes) as pool:
            library = Library(Path(folder), "tuned", args.tuned or args.flags)
            repeated: dict[str, Any] = {}
            if args.repeat_directs:
                names = [args.problem] if args.problem else DIRECT
                repeated["other_random_numbers"] = other_random_numbers(
                    library, pool, args.problems, names
                )
            if args.distances:
                repeated["by_distance"] = by_distance(library, pool)
        result = json.loads(args.out.read_text(encoding="utf-8"))
        merge(result["other_random_numbers"], repeated.pop("other_random_numbers", []))
        result |= repeated
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        return
    if args.times:
        result = json.loads(args.out.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            libraries = all_libraries(Path(folder), args)
            for row in result["rows"]:
                problem, kind = row["problem"], row["points"]
                many = PROBLEMS[problem][0](np.random.default_rng(SEED), TIMED, kind)
                row["ns"] = times(problem, many, libraries)
                spent = " ".join(f"{k} {v:.0f}" for k, v in row["ns"].items())
                print(f"{problem:18s} {kind:23s} ns: {spent}", flush=True)
        result |= machine()
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        return
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as folder, Pool(args.processes) as pool:
        libraries = all_libraries(Path(folder), args)
        tuned = libraries["tuned"]
        for problem in [args.problem] if args.problem else PROBLEMS:
            rows += compare(problem, args, libraries, pool)
        if args.problem:
            result = json.loads(args.out.read_text(encoding="utf-8"))
            merge(result["rows"], rows)
            args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
            return
        result = {
            "version": tuned.version,
            **machine(),
            "list": TIMED,
            "flags": {"standard": "-O3", "tuned": "-O3 -march=native" if args.tuned else ""},
            "reference": check_reference(args.testset),
            "rows": rows,
            "azimuth_ranges": azimuth_ranges(tuned),
            "by_distance": by_distance(tuned, pool),
            "other_random_numbers": other_random_numbers(tuned, pool, args.problems),
        }
        if args.testset:
            both = {name: libraries[name] for name in ("geographiclib", "tuned")}
            result["testset"] = on_testset(args.testset, both)
    print("reference against the published geodesics:", result["reference"])
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
