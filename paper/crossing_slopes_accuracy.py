"""True errors of the derivatives of crossings on WGS84.

A small change of one line moves the crossing along the other line. The derivatives of a crossing
are therefore closed formulas of the crossing itself (``docs/derivation.md``, Section 6.3.10). The
script evaluates them at the exact crossing in 45-digit arithmetic, for the queries and the binary
inputs of ``wgs84_accuracy.py``. For some crossings of each kind it confirms them by quotients of
differences of exact crossings.

Then it compares the gradients of PyTorch tensors, which come from the closed formulas of the active
engine. The position and both lengths have one derivative for each given number. The error of a
gradient is the largest error among these derivatives, divided by the largest of them. The script
records the median, the 99 % quantile, and the maximum of these errors for the latitude, the
longitude, and both lengths. A crossing at a small angle ``theta`` is sensitive to rounding errors,
and so are its derivatives. The last numbers are therefore the same errors times ``|sin(theta)|``.

For comparison, the script also computes the derivatives in the usual way, as quotients of central
differences of computed crossings. It takes the best one of four steps.

Run it with ``python paper/crossing_slopes_accuracy.py`` (about three minutes, needs ``mpmath`` and
``torch``). It writes ``paper/crossing_slopes_accuracy.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
from numpy.typing import NDArray
from wgs84_accuracy import (
    DEG,
    E2,
    SEED,
    SIN2,
    A,
    Curve,
    F,
    Geodesic,
    Loxodrome,
    crossing_near,
    fourier,
    isometric,
    lines,
    nearly_antipodal,
    segments,
    series,
)

import dromic

OUT_PATH = Path(__file__).resolve().parent / "crossing_slopes_accuracy.json"
STEP = mp.mpf(10) ** -12
STEPS = (1e-3, 1e-4, 1e-5, 1e-6)
"""Steps in degrees for differences in double precision."""
Array = NDArray[np.float64]

# ---------------------------------------------------------------------------
# Exact derivatives
# ---------------------------------------------------------------------------


def radii(lat: Any) -> tuple[Any, Any]:
    """Radius of curvature of the meridian, and radius of the parallel."""
    w = mp.sqrt(1 - E2 * mp.sin(lat * DEG) ** 2)
    return A * (1 - E2) / w**3, A * mp.cos(lat * DEG) / w


def spread(curve: Curve, x: Any, y: Any) -> tuple[Any, Any]:
    """Reduced length and scale between two arcs of a geodesic."""
    k2 = E2 / (1 - E2) * curve.cos0**2
    integral = fourier([k2 * v / mp.sqrt(1 + k2 * v) for v in SIN2])
    j = series(integral, y) - series(integral, x)
    w1, w2 = (mp.sqrt(1 + k2 * mp.sin(t) ** 2) for t in (x, y))
    s1, c1, s2, c2 = mp.sin(x), mp.cos(x), mp.sin(y), mp.cos(y)
    return (
        A * (1 - F) * (w2 * c1 * s2 - w1 * s1 * c2 - c1 * c2 * j),
        c1 * c2 + (w2 * s1 * s2 - s1 * c2 * j) / w1,
    )


def across(lat: Any, sin: Any, cos: Any) -> tuple[Any, Any]:
    """How far a point moves to the right of a course, per radian of its latitude and longitude."""
    meridian, parallel = radii(lat)
    return -meridian * sin, parallel * cos


def exact(row: list[float], s_geod: float) -> tuple[Any, Any] | None:
    """The exact crossing of two lines, and its derivatives per degree of all given numbers.

    ``row`` holds a latitude, a longitude, and an azimuth for each line, or the end points of both
    lines.
    """
    v = [mp.mpf(x) for x in row]
    if len(v) == 6:
        g, r = Geodesic(v[0], v[1], v[2] * DEG), Loxodrome(v[3], v[4], v[5] * DEG)
    else:
        g, r = Geodesic.between(*v[:4]), Loxodrome.between(*v[4:])
    crossing = crossing_near(g, r, s_geod)
    if crossing is None:
        return None
    lat, _, s_g, s_r = crossing
    curve, x = g.curve, g.start
    y = curve.arc(curve.length(x) + s_g)
    meridian, parallel = radii(lat)

    def course(arc: Any) -> tuple[Any, Any]:
        cos = curve.cos0 * mp.cos(arc)
        return curve.sin0 / mp.hypot(curve.sin0, cos), cos / mp.hypot(curve.sin0, cos)

    start, end = course(x), course(y)
    lat_r = v[3] if len(v) == 6 else v[4]
    psi = isometric(mp.tan(lat * DEG)) - isometric(mp.tan(lat_r * DEG))
    length, radius = psi / r.cos, radii(lat_r)[1]
    # Shifts of both curves across themselves at the crossing, and turns of the bearing
    first, second = across(v[0], *start), across(lat_r, r.sin, r.cos)
    if len(v) == 6:
        reduced, scale = spread(curve, x, y)
        shifts_g = [scale * first[0], scale * first[1], reduced]
        # The scale of a rotation around the axis is that of the radius of the parallel
        shifts_g[1] = parallel * end[1]
        shifts_r = [parallel / radius * second[0], parallel * r.cos, parallel * length]
        turns = [mp.mpf(0), mp.mpf(0), mp.mpf(1)]
    else:
        before, _ = spread(curve, x, y)
        behind, _ = spread(curve, y, g.end)
        whole, _ = spread(curve, x, g.end)
        last = across(v[2], *course(g.end))
        shifts_g = [w * behind / whole for w in first] + [w * before / whole for w in last]
        full = (isometric(mp.tan(v[6] * DEG)) - isometric(mp.tan(v[4] * DEG))) / r.cos
        ends = [w / radius for w in second]
        ends += [w / radii(v[6])[1] for w in across(v[6], r.sin, r.cos)]
        parts = [(full - length) / full] * 2 + [length / full] * 2
        shifts_r = [parallel * w * part for w, part in zip(ends, parts, strict=True)]
        turns = [-ends[0] / full, -ends[1] / full, ends[2] / full, ends[3] / full]

    meridian_g, parallel_g = radii(v[0])
    along = [meridian_g * start[1], parallel_g * start[0], mp.mpf(0), mp.mpf(0)]
    moved = [radii(lat_r)[0], mp.mpf(0), mp.mpf(0), mp.mpf(0)]
    sin = r.sin * end[1] - r.cos * end[0]
    cos = r.cos * end[1] + r.sin * end[0]
    columns = []
    for k, w in enumerate(shifts_g):
        t = w / sin  # along the loxodrome
        columns.append((t * r.cos / meridian, t * r.sin / parallel, t * cos - along[k], t))
    for k, w in enumerate(shifts_r):
        t = -w / sin  # along the geodesic
        s = (t * end[1] - moved[k]) / r.cos + s_r * r.sin / r.cos * turns[k]
        columns.append((t * end[1] / meridian, t * end[0] / parallel, t, s))
    table = [[c[i] * (DEG if i > 1 else 1) for c in columns] for i in range(4)]
    return (crossing, sin), table


def by_differences(row: list[float], s_geod: float) -> Any:
    """The derivatives as quotients of differences of exact crossings."""
    columns = []
    for k in range(len(row)):
        ends = []
        for step in (STEP, -STEP):
            v = [mp.mpf(x) + step * (j == k) for j, x in enumerate(row)]
            if len(v) == 6:
                g, r = Geodesic(v[0], v[1], v[2] * DEG), Loxodrome(v[3], v[4], v[5] * DEG)
            else:
                g, r = Geodesic.between(*v[:4]), Loxodrome.between(*v[4:])
            ends.append(crossing_near(g, r, s_geod))
        change = [a - b for a, b in zip(*ends, strict=True)]
        change[1] -= 360 * mp.nint(change[1] / 360)
        columns.append([d / (2 * STEP) for d in change])
    return [[c[i] for c in columns] for i in range(4)]


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def query(name: str, n: int) -> tuple[Any, list[Array]]:
    """A function of ``dromic``, and random arguments for it."""
    rng = np.random.default_rng(SEED)
    if name.startswith("closest"):
        return dromic.geodesic_rhumb_intersect, list(lines(rng, n, name.split(", ")[1]))
    if name == "next":
        columns, least = lines(rng, n, "random"), rng.uniform(-1e7, 3e7, n)
        return lambda *x: dromic.geodesic_rhumb_intersect_next(*x, least), list(columns)
    if name == "segments, nearly antipodal":
        ends = nearly_antipodal(rng, 8 * n)
    else:
        sizes = {"1000 km": 4.5, "10 km": 0.045, "100 m": 0.00045}
        ends = segments(rng, 8 * n, sizes[name.removeprefix("segments up to ")])
    hit = np.flatnonzero(np.isfinite(dromic.geodesic_rhumb_segment_intersect(*ends)[2]))[:n]
    return dromic.geodesic_rhumb_segment_intersect, [c[hit] for c in ends]


def gradients(function: Any, columns: list[Array], *, operations: bool) -> tuple[Array, Array]:
    """Lengths of the geodesics up to the crossings, and tables of derivatives for each of them.

    With ``operations``, they come from the operations of PyTorch, as for higher derivatives.
    """
    import torch

    x = [torch.tensor(c, requires_grad=True) for c in columns]
    results = function(*x)
    ones = torch.ones(len(columns[0]), dtype=torch.float64)
    options = {"retain_graph": True, "create_graph": operations}
    table = [torch.autograd.grad(y, x, ones, **options) for y in results]
    found = np.array([[v.detach().numpy() for v in row] for row in table])
    return results[2].detach().numpy(), np.moveaxis(found, 2, 0)


def differences(function: Any, columns: list[Array], step: float) -> Array:
    """The same tables from differences of computed crossings."""
    table = []
    for k, column in enumerate(columns):
        high, low = column + step, column - step
        ends = [np.array(function(*columns[:k], v, *columns[k + 1 :])) for v in (high, low)]
        change = ends[0] - ends[1]
        change[1] -= 360 * np.round(change[1] / 360)
        table.append(change / (high - low))
    return np.moveaxis(np.array(table), (0, 1, 2), (2, 1, 0))


QUERIES = (
    "closest, random",
    "closest, polar",
    "closest, spiral",
    "next",
    "segments up to 1000 km",
    "segments up to 10 km",
    "segments up to 100 m",
    "segments, nearly antipodal",
)
RESULTS = ("lat", "lon", "s_geod", "s_rhumb")


def summary(errors: Array) -> list[float]:
    """Median, 99 percent quantile, and maximum."""
    return [float(np.median(errors)), float(np.percentile(errors, 99)), float(errors.max())]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=1000)
    parser.add_argument("--checks", type=int, default=20, help="crossings to check by differences")
    args = parser.parse_args()
    start, rows = time.perf_counter(), []
    for name in QUERIES:
        function, columns = query(name, args.pairs)
        found = {}
        for label, engine, operations in (
            ("rust", "rust", False),
            ("numpy", "numpy", False),
            ("operations", "rust", True),
        ):
            with dromic.geodesic_backend(engine), dromic.rhumb_backend(engine):  # type: ignore[arg-type]
                found[label] = gradients(function, columns, operations=operations)
        places, tables, sines, gap, checks = [], [], [], 0.0, args.checks
        for i, s_geod in enumerate(found["rust"][0]):
            row = [float(c[i]) for c in columns]
            solved = exact(row, s_geod) if np.isfinite(s_geod) else None
            if solved is None:
                continue
            (_, sin), table = solved
            # Loxodromes next to a parallel need smaller steps than 45 digits allow
            if checks > 0 and (len(row) == 8 or abs(np.cos(np.radians(row[5]))) > 1e-3):
                checks -= 1
                for a, b in zip(table, by_differences(row, s_geod), strict=True):
                    size = max(abs(v) for v in a)
                    gap = max(gap, float(max(abs(p - q) for p, q in zip(a, b, strict=True)) / size))
            places.append(i)
            sines.append(abs(float(sin)))
            tables.append([[float(v) for v in line] for line in table])
        want, sine = np.array(tables), np.array(sines)[:, None]
        result: dict[str, Any] = {"query": name, "crossings": len(places), "confirmed_to": gap}
        texts = []
        for label, (lengths, table) in found.items():
            own = want.copy()
            # Next to a contact, engines can choose different ones of two equally close crossings
            for j in np.flatnonzero(np.abs(lengths - found["rust"][0])[places] > 1e-3):
                solved = exact([float(c[places[j]]) for c in columns], lengths[places[j]])
                assert solved is not None
                own[j] = [[float(v) for v in line] for line in solved[1]]
            error = np.abs(table[places] - own).max(axis=2) / np.abs(own).max(axis=2)
            result[label] = {k: summary(v) for k, v in zip(RESULTS, error.T, strict=True)}
            result[label] |= {"all": summary(error), "times_sine": float((error * sine).max())}
            texts.append(label + " {:.1e} {:.1e} {:.1e}".format(*result[label]["all"]))
        best = []
        for step in STEPS:
            table = differences(function, columns, step)[places]
            error = np.abs(table - want).max(axis=2) / np.abs(want).max(axis=2)
            # A step can lose the crossing or lead to another one
            best.append([*summary(np.nan_to_num(error, nan=1.0)), step])
        result["double_differences"] = dict(
            zip(("median", "99 percent", "largest", "step"), min(best), strict=True)
        )
        texts.append("differences {:.1e} {:.1e} {:.1e} (step {:.0e})".format(*min(best)))
        rows.append(result)
        print(
            f"{name:27s} {len(places):5d} crossings, formulas confirmed to {gap:.0e} | "
            "median, 99 %, largest: "
            + " | ".join(texts)
            + f"   ({time.perf_counter() - start:.0f} s)",
            flush=True,
        )
    OUT_PATH.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
