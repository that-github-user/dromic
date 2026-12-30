"""Experiments of the paper on crossings from one evaluation.

The script compares the installed version of this package with the complete solver, that is, the one
of the first paper. For this purpose it builds the compiled extension twice more from the source
next to this folder: once without the search in single precision, so that every pair goes to the
complete solver, and once with infinite results for all pairs that the search passes on. It has four
steps:

- ``times``: time per pair for batches of 65,536 pairs on one core, for all vector units,
- ``shares``: percentages of the pairs that the search passes on to the complete solver,
- ``errors``: errors of the position and of both lengths against a solution in 45-digit arithmetic,
- ``search``: comparison with the complete solver where its result jumps. The script moves one
  coordinate of each pair by bisection toward such a jump, and compares the solvers at every step.

Run it on an idle computer from the folder of the repository::

    python paper/one_evaluation.py --release old/bin/python --preliminary first/bin/python

Both options are paths of other environments: one with version 0.9.0, for the times, and one with
version 1.0.0, for the times and the search. Version 1.0.0 contains a preliminary form of the
method, whose bounds of the rounding errors came from measurements. The script needs ``maturin``, a
Rust compiler, and ``mpmath``, takes about an hour, and writes ``paper/one_evaluation.json``.
``--steps`` repeats only some of the steps, and ``--pairs`` changes the size of the search, which is
1e9 for the paper. With ``--figures`` the script writes the numbers and the figures of the paper
(``paper/one_evaluation_figures.py``) and needs ``pdflatex``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
from numpy.typing import NDArray

PAPER = Path(__file__).resolve().parent
OUT_PATH = PAPER / "one_evaluation.json"
SEED = 20261229
STEPS = ["times", "shares", "errors", "search"]
BOX = (-89.99, 89.99)
"""Range of the latitudes in the search."""
Array = NDArray[np.float64]

QUERIES = {
    "closest": ("geodesic_rhumb_intersect", 6),
    "next": ("geodesic_rhumb_intersect_next", 7),
    "segments": ("geodesic_rhumb_segment_intersect", 8),
    "geodesic segments": ("geodesic_segment_intersect", 8),
    "rhumb segments": ("rhumb_segment_intersect", 8),
}
"""Queries with the names of the functions and their numbers of columns."""

GEOMETRY = "crates/dromic-core/src/geometry"
CHANGES = {
    # Every pair goes to the complete solver, that of the first paper
    "before": [
        ("rhumb_geodesic.rs", "        earth: Some(&Earth::WGS84),\n", "        earth: None,\n"),
        ("intersect.rs", "segment_crossings(\n        Geodesics,\n", "map(\n        Segments,\n"),
        (
            "rhumb_rhumb.rs",
            "segment_crossings(\n        Loxodromes,\n",
            "map(\n        Segments::<FEW>(&Spheroid::WGS84),\n",
        ),
        (
            "rhumb_rhumb.rs",
            "segment_crossings(Loxodromes, x, y, opts)",
            "map(Segments::<FEW>(&Spheroid::WGS84), x, y, opts)",
        ),
    ],
    # Every pair that the search passes on has infinite results
    "search": [
        (
            "rhumb_geodesic.rs",
            "(lat[place], lon[place], s_geod[place], s_rhumb[place]) = hit;",
            "let _ = hit;\n            [lat[place], lon[place], s_geod[place], s_rhumb[place]]"
            " = [f64::INFINITY; 4];",
        ),
        (
            "segment_filter.rs",
            "self.out[k][i] = result[k];",
            "self.out[k][i] = result[k].max(f64::INFINITY);",
        ),
    ],
}
"""Changes of the source for two further builds of the compiled extension."""

Installed = tuple[str, Path | None]
"""A Python, and a folder with another build of the compiled extension if it is not its own."""


# ---------------------------------------------------------------------------
# Several versions
# ---------------------------------------------------------------------------


def serve() -> None:
    """Answers queries from the standard input with the installed version."""
    import dromic

    dromic.set_geodesic_backend("rust", parallel=False)
    for line in sys.stdin:
        task = json.loads(line)
        function, width = QUERIES[task["query"]]
        columns = np.load(task["input"])
        solve = getattr(dromic, function)
        best, start, count = np.inf, time.perf_counter(), 0
        while count == 0 or time.perf_counter() - start < task["seconds"]:
            begin = time.perf_counter()
            found = solve(*columns[:width])
            best = min(best, time.perf_counter() - begin)
            count += 1
        np.save(task["output"], np.array(found))
        print(json.dumps({"seconds": best}), flush=True)


def build(folder: Path, name: str) -> Path:
    """Builds the extension with some ``CHANGES`` in ``folder``, and returns where it is."""
    source = folder / "rust"
    shutil.copytree(PAPER.parent / "rust", source, ignore=shutil.ignore_patterns("target"))
    for file, old, new in CHANGES[name]:
        path = source / GEOMETRY / file
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            raise RuntimeError(f"{file} has changed: adapt this script")
        path.write_text(text.replace(old, new), encoding="utf-8")
    maturin = [sys.executable, "-m", "maturin", "build", "--release", "--locked"]
    manifest = str(source / "crates/dromic-py/Cargo.toml")
    subprocess.run([*maturin, "--manifest-path", manifest, "--out", str(folder)], check=True)
    with zipfile.ZipFile(next(folder.glob("*.whl"))) as wheel:
        wheel.extractall(folder / "extension")
    return folder / "extension"


class Version:
    """A version of the package in a process of its own."""

    def __init__(self, installed: Installed, unit: str | None = None) -> None:
        python, extension = installed
        settings = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"}
        settings["OMP_NUM_THREADS"] = "1"
        if extension:
            settings["PYTHONPATH"] = str(extension)
        if unit:
            settings["DROMIC_SIMD"] = unit
        self.folder = tempfile.TemporaryDirectory(
            dir="/dev/shm" if Path("/dev/shm").exists() else None
        )
        self.process = subprocess.Popen(
            [python, str(Path(__file__).resolve()), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=settings,
            text=True,
        )

    def ask(self, query: str, columns: Array, seconds: float = 0.0) -> tuple[Array, float]:
        """The results of a query, and the time of the fastest run."""
        given, found = (str(Path(self.folder.name) / name) for name in ("x.npy", "y.npy"))
        np.save(given, columns)
        task = {"query": query, "input": given, "output": found, "seconds": seconds}
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        self.process.stdin.write(json.dumps(task) + "\n")
        self.process.stdin.flush()
        answer = self.process.stdout.readline()
        if not answer:
            raise RuntimeError("the installed version has failed")
        result: Array = np.load(found)
        return result, json.loads(answer)["seconds"]

    def __enter__(self) -> Version:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        assert self.process.stdin is not None
        self.process.stdin.close()
        self.process.wait()
        self.folder.cleanup()


# ---------------------------------------------------------------------------
# Lists of pairs
# ---------------------------------------------------------------------------


def signs(rng: np.random.Generator, n: int) -> Array:
    return rng.choice(np.array([-1.0, 1.0]), n)


def lines(rng: np.random.Generator, n: int, kind: str) -> Array:
    """Geodesics and loxodromes, and lengths from which the next crossing is counted."""
    x = np.array([rng.uniform(-limit, limit, n) for limit in (75.0, 180.0, 180.0) * 2])
    near = signs(rng, n) * 10.0 ** rng.uniform(-5.0, 0.0, n)
    if kind == "geodesic next to a pole":
        x[2] = rng.choice(np.array([0.0, 180.0]), n) + near
    elif kind == "start next to a pole":
        x[3] = signs(rng, n) * (90.0 - 10.0 ** rng.uniform(-6.0, 0.0, n))
    elif kind == "tight loxodrome":
        x[5] = 90.0 * signs(rng, n) + near
    elif kind == "within 0.003 degrees of a parallel":
        x[5] = 90.0 * signs(rng, n) + signs(rng, n) * 10.0 ** rng.uniform(-6.0, -2.6, n)
    elif kind == "parallel":
        x[5] = 90.0 * signs(rng, n)
    return np.vstack([x, rng.uniform(-1e7, 3e7, n)])


def segments(rng: np.random.Generator, n: int, kind: str) -> Array:
    """The four end points of two segments."""
    lat, lon = rng.uniform(-70.0, 70.0, n), rng.uniform(-180.0, 180.0, n)
    if kind == "local":
        wide = 4.5 / np.cos(np.radians(lat))
        rows = [
            center + size * rng.uniform(-1.0, 1.0, n)
            for center, size in [(lat, 4.5), (lon, wide)] * 4
        ]
        return np.array(rows)
    rows = []
    for _ in range(2):
        lat, lon = rng.uniform(-75.0, 75.0, n), rng.uniform(-180.0, 180.0, n)
        climb, turn = rng.uniform(-25.0, 25.0, n), rng.uniform(-35.0, 35.0, n)
        end = (lon + turn + 180.0) % 360.0 - 180.0
        rows += [lat, lon, np.clip(lat + climb, -85.0, 85.0), end]
    return np.array(rows)


def pairs(rng: np.random.Generator, n: int, query: str, kind: str) -> Array:
    return segments(rng, n, kind) if "segments" in query else lines(rng, n, kind)


# ---------------------------------------------------------------------------
# Times
# ---------------------------------------------------------------------------

TIMED = [
    ("closest", "random"),
    ("closest", "geodesic next to a pole"),
    ("closest", "tight loxodrome"),
    ("closest", "within 0.003 degrees of a parallel"),
    ("closest", "parallel"),
    ("next", "random"),
    ("next", "parallel"),
    ("segments", "local"),
    ("segments", "distant"),
    ("geodesic segments", "local"),
    ("geodesic segments", "distant"),
    ("rhumb segments", "local"),
    ("rhumb segments", "distant"),
]


def vector_units() -> list[str]:
    """The vector units of this processor, the widest one first."""
    from dromic.rust import cpu_isa

    widest = str(cpu_isa())
    return ["avx512", "avx2"] if widest == "avx512" else [widest]


def measure_times(versions: dict[str, Installed], rounds: int) -> dict[str, Any]:
    """Nanoseconds per pair for batches on one core, by vector unit and batch."""
    n = 65_536
    batches = {
        (query, kind): pairs(np.random.default_rng(SEED), n, query, kind) for query, kind in TIMED
    }
    best: dict[str, dict[str, dict[str, float]]] = {}
    for _ in range(rounds):
        for unit in vector_units():
            for name, installed in versions.items():
                if name == "search":
                    continue
                with Version(installed, unit) as version:
                    for (query, kind), columns in batches.items():
                        # The first run loads the program and the data
                        version.ask(query, columns)
                        _, seconds = version.ask(query, columns, 0.7)
                        row = best.setdefault(unit, {}).setdefault(f"{query}, {kind}", {})
                        row[name] = min(row.get(name, np.inf), 1e9 * seconds / n)
    for unit, table in best.items():
        for label, row in table.items():
            print(f"{unit:7s} {label:50s}", "  ".join(f"{k} {v:9.1f}" for k, v in row.items()))
    return best


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

SOLVED = [
    ("closest", "random"),
    ("closest", "start next to a pole"),
    ("next", "random"),
    ("segments", "local"),
    ("segments", "distant"),
]


def exact_crossing(query: str, pair: Array, s_geod: float) -> Any:
    """The crossing next to a computed one in 45-digit arithmetic."""
    import wgs84_accuracy as reference
    from mpmath import mpf

    q = [mpf(float(value)) for value in pair]
    if query == "segments":
        # The loxodrome turns by less than 180 degrees
        q[7] -= 360 * round((q[7] - q[5]) / 360)
        geodesic = reference.Geodesic.between(*q[:4])
        loxodrome = reference.Loxodrome.between(*q[4:8])
    else:
        geodesic = reference.Geodesic(q[0], q[1], q[2] * reference.DEG)
        loxodrome = reference.Loxodrome(q[3], q[4], q[5] * reference.DEG)
    return reference.crossing_near(geodesic, loxodrome, s_geod)


def measure_errors(versions: dict[str, Installed], count: int) -> dict[str, Any]:
    """Errors in nanometers of ``count`` crossings of each kind.

    ``rounded`` contains the errors of the exact results after rounding to double precision.
    """
    import wgs84_accuracy as reference

    result: dict[str, Any] = {}
    names = ["now", "before"]
    for query, kind in SOLVED:
        found: dict[str, Array] = {}
        there = np.zeros(0, dtype=bool)
        size = 2 * count
        while np.count_nonzero(there) < count:
            # Only few pairs of distant segments cross
            size *= 4
            columns = pairs(np.random.default_rng(SEED + 1), size, query, kind)
            for name in names:
                with Version(versions[name]) as version:
                    found[name], _ = version.ask(query, columns)
            there = np.all([np.isfinite(found[name][2]) for name in names], axis=0)
        table: dict[str, list[Any]] = {name: [] for name in [*names, "rounded"]}
        for i in np.flatnonzero(there)[:count]:
            exact = exact_crossing(query, columns[:, i], float(found[names[0]][2, i]))
            if exact is not None:
                for name in names:
                    table[name].append(reference.errors(found[name][:, i], exact))
                closest = np.array([float(x) for x in exact])
                table["rounded"].append(reference.errors(closest, exact))
        rows = {}
        for name in table:
            values = np.sort(np.array(table[name]), axis=0)
            rows[name] = {
                label: {
                    "median": float(np.median(values[:, k])),
                    "99 %": float(np.percentile(values[:, k], 99)),
                    "quantiles": [
                        round(float(x), 4)
                        for x in np.percentile(values[:, k], np.linspace(0.0, 99.9, 112))
                    ],
                }
                for k, label in enumerate(["position", "s_geod", "s_rhumb"])
            }
            numbers = "  ".join(
                f"{label} {x['median']:.2f} {x['99 %']:.1f}" for label, x in rows[name].items()
            )
            print(f"{query}, {kind}: {len(values)} crossings, {name}: {numbers}", flush=True)
        result[f"{query}, {kind}"] = {"crossings": len(table[names[0]]), **rows}
    return result


# ---------------------------------------------------------------------------
# Pairs that the search passes on
# ---------------------------------------------------------------------------

SHARED = [
    *TIMED,
    ("closest", "start next to a pole"),
    ("closest", "0.115 to 1 degrees from a parallel"),
    ("closest", "up to 1e5 turns"),
    ("closest", "1e5 to 1e7 turns"),
    ("closest", "1e7 to 1e9 turns"),
]


def measure_shares(versions: dict[str, Installed], n: int) -> dict[str, Any]:
    """Percentages of the pairs that go to the complete solver."""
    result = {}
    with Version(versions["search"]) as version:
        for query, kind in SHARED:
            if "turns" in kind:
                # The latitude of these loxodromes changes by about one radian in so many turns
                columns = lines(np.random.default_rng(SEED + 2), n, "random")
                low, high = {"up": (2.0, 5.0), "1e": (5.0, 7.0)}[kind[:2]]
                if kind.startswith("1e7"):
                    low, high = 7.0, 9.0
                rng = np.random.default_rng(SEED + 3)
                turns = 10.0 ** rng.uniform(low, high, n)
                columns[5] = 90.0 * signs(rng, n) + signs(rng, n) * np.degrees(0.5 / np.pi / turns)
            elif kind.startswith("0.115"):
                columns = lines(np.random.default_rng(SEED + 2), n, "random")
                rng = np.random.default_rng(SEED + 3)
                away = 10.0 ** rng.uniform(np.log10(0.115), 0.0, n)
                columns[5] = 90.0 * signs(rng, n) + signs(rng, n) * away
            else:
                columns = pairs(np.random.default_rng(SEED + 2), n, query, kind)
            found, _ = version.ask(query, columns)
            result[f"{query}, {kind}"] = share = 100.0 * float(np.isinf(found[2]).mean())
            print(f"{query}, {kind}: {share:.3f} %", flush=True)
    return result


# ---------------------------------------------------------------------------
# Search for lost crossings
# ---------------------------------------------------------------------------

A, F = 6378137.0, 1.0 / 298.257223563


def revolution(columns: Array) -> Array:
    """The length of one revolution of each geodesic."""
    sine_sq = np.sin(np.radians(columns[0])) ** 2
    cos_beta_sq = (1.0 - sine_sq) / (1.0 - sine_sq * F * (2.0 - F))
    sine_sq = cos_beta_sq * np.sin(np.radians(columns[2])) ** 2
    # A mean over equal steps is exact here up to rounding errors
    sigma = np.pi * (np.arange(16)[:, None] + 0.5) / 16
    cos_beta_sq = 1.0 - (1.0 - sine_sq) * np.sin(sigma) ** 2
    mean: Array = np.sqrt(1.0 - F * (2.0 - F) * cos_beta_sq).mean(axis=0)
    return 2.0 * np.pi * A * mean


def hard_lines(rng: np.random.Generator, n: int, where: str, wind: str) -> Array:
    """Lines next to the equator or to a pole, or anywhere, with loxodromes of all bearings."""
    u, sign = rng.uniform, lambda: signs(rng, n)
    tilt = 10.0 ** u(-2.7, 0.8, n)
    if where == "equator":
        x = u(-np.pi, np.pi, n)
        lat, azi = tilt * np.sin(x), 90.0 * sign() + tilt * np.cos(x)
        lat_r = tilt * u(-1.4, 1.4, n)
    elif where == "pole":
        # The latitude of the loxodrome's start is close to the largest one of the geodesic
        s0, x = 10.0 ** u(-3.0, 0.0, n), u(-np.pi, np.pi, n)
        c0 = np.sqrt(1.0 - s0 * s0)
        sine = c0 * np.sin(x)
        lat = np.degrees(np.arctan2(sine, np.sqrt(1.0 - sine * sine) * (1.0 - F)))
        azi = np.degrees(np.arctan2(s0 * sign(), c0 * np.cos(x)))
        close = 1.0 + sign() * 10.0 ** u(-9.0, -1.0, n)
        lat_r = sign() * np.degrees(np.arcsin(np.minimum(c0 * close, 0.9999)))
    else:
        lat, lat_r = np.degrees(np.arcsin(u(-1.0, 1.0, (2, n))))
        azi = u(-180.0, 180.0, n)
    if wind == "tight":
        azi_r = 90.0 * sign() + sign() * 10.0 ** u(-6.0, 1.0, n)
    elif wind == "similar":
        azi_r = 90.0 * sign() + sign() * tilt * u(0.0, 2.0, n) ** rng.choice([1.0, 0.1], n)
    else:
        azi_r = u(-180.0, 180.0, n)
    start = np.where(rng.random(n) < 0.2, 0.0, sign() * 10.0 ** u(0.0, 8.3, n))
    return np.array([lat, u(-180.0, 180.0, n), azi, lat_r, u(-180.0, 180.0, n), azi_r, start])


def hard_segments(rng: np.random.Generator, n: int, kind: str) -> tuple[Array, Array]:
    """Segments that pass close to a common point, and their sizes in degrees."""
    u = rng.uniform
    low, high = {"tiny": (-6.0, -3.0), "local": (-3.0, -0.8)}.get(kind, (-3.0, 0.45))
    lat = np.degrees(np.arcsin(u(-1.0, 1.0, n)))
    if kind == "pole":
        lat = signs(rng, n) * (90.0 - 10.0 ** u(-4.0, 1.2, n))
    lon, size = u(-180.0, 180.0, n), 10.0 ** u(low, high, n)

    def walk(azi: Array, arc: Array) -> list[Array]:
        phi, a = np.radians(lat), np.radians(azi)
        sine = np.sin(phi) * np.cos(arc) + np.cos(phi) * np.sin(arc) * np.cos(a)
        east = np.sin(a) * np.sin(arc) * np.cos(phi)
        turn = np.degrees(np.arctan2(east, np.cos(arc) - np.sin(phi) * sine))
        return [np.degrees(np.arcsin(np.clip(sine, -1.0, 1.0))), (lon + turn + 180) % 360 - 180]

    rows: list[Array] = []
    if kind == "end":
        # A loxodrome from the other hemisphere that ends near a pole, and a geodesic across it
        s = signs(rng, n)
        begin, end = -s * u(0.0, 89.0, n), s * (90.0 - 10.0 ** u(-2.0, 0.5, n))
        middle, half = begin + (end - begin) * u(0.0, 1.0, n), 10.0 ** u(-1.0, 1.0, n)
        rows = [middle + half * u(-1.0, 1.0, n), u(-180.0, 180.0, n)]
        rows += [middle + half * u(-1.0, 1.0, n), u(-180.0, 180.0, n)]
        return np.clip([*rows, begin, u(-180.0, 180.0, n), end, u(-180.0, 180.0, n)], *BOX), size
    for _ in range(2):
        azi = u(-180.0, 180.0, n)
        if kind == "flat":
            azi = 90.0 * signs(rng, n) + signs(rng, n) * 10.0 ** u(-8.0, 0.5, n)
        rows += walk(azi + 180.0, size * u(-0.15, 1.0, n)) + walk(azi, size * u(-0.15, 1.0, n))
    return np.array(rows), np.degrees(size)


SEARCHED = [
    *[
        (q, w, x)
        for q in ("closest", "next")
        for w in ("any", "equator", "pole")
        for x in ("any", "tight")
    ],
    ("closest", "equator", "similar"),
    ("next", "equator", "similar"),
    *[("segments", kind, "") for kind in ("tiny", "local", "long", "flat", "pole", "end")],
    *[("geodesic segments", kind, "") for kind in ("local", "long", "pole")],
    *[("rhumb segments", kind, "") for kind in ("local", "long", "pole")],
]


def lost(query: str, columns: Array, new: Array, old: Array) -> NDArray[np.bool_]:
    """Pairs for which only one version finds a crossing, or the new one a farther crossing."""
    missing = np.isnan(new[2]) != np.isnan(old[2])
    if query == "closest":
        a, b = np.abs(new[2:4]).sum(axis=0), np.abs(old[2:4]).sum(axis=0)
        far = a > b + 1e-3 + 1e-11 * b
    elif query == "next":
        scale = np.abs(old[2:4]).sum(axis=0)
        at_start = np.abs(new[2] - columns[6]) < 1e-6 + 1e-12 * scale
        far = (np.abs(new[2] - old[2]) > 1e-3 + 1e-10 * scale) & ~at_start
    else:
        # Segments of a few meters that are almost parallel leave the position uncertain
        far = np.abs(new[2:4] - old[2:4]).sum(axis=0) > 1e-2
    return np.asarray(missing | (far & ~missing))


class Bisection:
    """Moves one coordinate of each pair between two values with different results."""

    def __init__(self, query: str, versions: dict[str, Version]) -> None:
        self.query, self.versions = query, versions
        names = [name for name in ("now", "preliminary") if name in versions]
        self.found: dict[str, Any] = {
            "compared": 0,  # pairs
            "decided": 0,  # of these, pairs that do not go to the complete solver
            "jumps": 0,  # bisections that end where the result jumps
            "lost": dict.fromkeys(names, 0),
            "excess": dict.fromkeys(names, 0.0),  # of the cost of a closest crossing, in meters
            "ties": 0,  # different closest crossings with the same cost up to rounding
            "ties lost": 0,  # of these, pairs for which the loxodrome reaches the other one first
            "beyond": 0,  # closest crossings that are more than half a revolution away
            "beyond decided": 0,
        }

    def lengths(self, columns: Array) -> Array:
        """Both lengths by the complete solver, after a comparison with the other versions."""
        found = self.found
        old, _ = self.versions["before"].ask(self.query, columns)
        alone, _ = self.versions["search"].ask(self.query, columns)
        decided = ~np.isinf(alone[2])
        found["compared"] += columns.shape[1]
        found["decided"] += int(decided.sum())
        cost = np.abs(old[2:4]).sum(axis=0)
        for name in found["lost"]:
            new, _ = self.versions[name].ask(self.query, columns)
            wrong = lost(self.query, columns, new, old)
            found["lost"][name] += int(wrong.sum())
            if self.query == "closest":
                excess = np.abs(new[2:4]).sum(axis=0) - cost
                found["excess"][name] = max(
                    found["excess"][name], float(excess[wrong].max(initial=0))
                )
            if self.query == "closest" and name == "now":
                other = (np.abs(new[2] - old[2]) > 1.0) & ~wrong
                found["ties"] += int(other.sum())
                found["ties lost"] += int((np.abs(new[3]) > np.abs(old[3]))[other].sum())
            for i in np.flatnonzero(wrong)[:2] if name == "now" else ():
                pair = columns[:, i].tolist()
                print("  ", self.query, pair, new[:, i], old[:, i], flush=True)
        if self.query == "closest":
            beyond = np.abs(old[2]) > 0.5 * revolution(columns) + 1e-3
            found["beyond"] += int(beyond.sum())
            found["beyond decided"] += int((beyond & decided).sum())
        return np.where(np.isnan(old[2:4]), 1e12, old[2:4])

    def run(self, base: Array, column: NDArray[np.int64], step: Array, count: int) -> None:
        """``count`` steps from ``base``, whose entries in ``column`` change by up to ``step``."""
        n = base.shape[1]
        latitudes = [0, 2, 4, 6] if "segments" in self.query else [0, 3]

        def at(t: Array) -> Array:
            columns = base.copy()
            columns[column, np.arange(n)] += step * t
            columns[latitudes] = np.clip(columns[latitudes], *BOX)
            return columns

        low, high = np.zeros(n), np.ones(n)
        at_low, at_high = self.lengths(at(low)), self.lengths(at(high))
        for _ in range(count):
            middle = 0.5 * (low + high)
            there = self.lengths(at(middle))
            first = np.abs(there - at_low).sum(axis=0) > np.abs(there - at_high).sum(axis=0)
            low, high = np.where(first, low, middle), np.where(first, middle, high)
            at_low = np.where(first, at_low, there)
            at_high = np.where(first, there, at_high)
        # Without a jump the lengths change by less than this in the last step
        self.found["jumps"] += int((np.abs(at_high - at_low).sum(axis=0) > 1e3).sum())


def search(versions: dict[str, Installed], count: int) -> dict[str, Any]:
    """Compares the versions with the complete solver while it approaches jumps of the result."""
    n, steps = 131_072, 22
    rounds = max(1, round(count / (len(SEARCHED) * n * (steps + 2))))
    result: dict[str, Any] = {}
    with contextlib.ExitStack() as running:
        asked = {
            name: running.enter_context(Version(installed))
            for name, installed in versions.items()
            if name != "release"
        }
        for query, where, wind in SEARCHED:
            bisection = Bisection(query, asked)
            for k in range(rounds):
                rng = np.random.default_rng((SEED, k))
                if "segments" in query:
                    base, size = hard_segments(rng, n, where)
                    column = rng.integers(0, 8, n)
                else:
                    base, size = hard_lines(rng, n, where, wind), 10.0 ** rng.uniform(-1.0, 2.2, n)
                    column = rng.integers(0, 6, n)
                bisection.run(base, column, size * rng.uniform(-1.0, 1.0, n), steps)
            label = ", ".join(x for x in (query, where, wind) if x)
            result[label] = bisection.found
            print(label, bisection.found, flush=True)
    return result


# ---------------------------------------------------------------------------


def run(args: argparse.Namespace, steps: list[str]) -> None:
    """Runs the chosen steps and stores their results."""
    import this_machine

    kept = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}
    versions: dict[str, Installed] = {"now": (sys.executable, None)}
    for name in ("release", "preliminary"):
        if python := getattr(args, name):
            versions[name] = (python, None)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        for name in CHANGES:
            folder = Path(args.builds or temporary).resolve() / name
            extension = folder / "extension"
            versions[name] = (
                sys.executable,
                extension if extension.exists() else build(folder, name),
            )
        work: dict[str, Callable[[], dict[str, Any]]] = {
            "times": lambda: measure_times(versions, args.rounds),
            "shares": lambda: measure_shares(versions, 1 << 20),
            "errors": lambda: measure_errors(versions, args.crossings),
            "search": lambda: search(versions, int(args.pairs)),
        }
        for step in steps:
            kept[step] = work[step]()
            if step == "times":
                kept["computer"] = this_machine.description()
            OUT_PATH.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--release", metavar="PYTHON", help="with version 0.9.0, for the times")
    parser.add_argument("--preliminary", metavar="PYTHON", help="with 1.0.0, times and search")
    parser.add_argument("--builds", metavar="FOLDER", help="keeps the two further builds there")
    parser.add_argument("--steps", nargs="+", choices=STEPS)
    parser.add_argument("--rounds", type=int, default=3, help="repetitions of all times")
    parser.add_argument("--crossings", type=int, default=2000, help="per kind, for the errors")
    parser.add_argument("--pairs", type=float, default=1e8, help="comparisons of the search")
    parser.add_argument("--figures", action="store_true", help="numbers and figures of the paper")
    args = parser.parse_args()
    if args.serve:
        serve()
        return
    steps = args.steps or ([] if args.figures else STEPS)
    if steps:
        run(args, steps)
    if args.figures:
        import one_evaluation_figures

        one_evaluation_figures.main()


if __name__ == "__main__":
    main()
