"""True errors of rhumb lines and of the direct problems for arrays, with derivatives, on WGS84.

``dromic.rhumb_inverse``, ``dromic.rhumb_direct``, and ``dromic.geodesic_direct`` take arrays of JAX
and PyTorch. The script computes their results and derivatives in double precision. With JAX the
derivatives come from automatic differentiation, and with PyTorch from the closed formulas of the
active engine. The script computes exact results for the same binary inputs in 50-digit arithmetic,
and exact derivatives by quotients of differences. For every kind of lines it records

* the error of each result, in nanometers on the ground, or in degrees for azimuths,
* the relative error of its derivatives. This is the largest error of the four derivatives divided
  by the largest one of them, where 111 km of a length count as much as one degree.

Both are given as median and largest value.

Parallels, meridians, the equator, the four directions of the compass, and lines without length are
among the kinds. There automatic differentiation is wrong if a formula puts a constant in the place
of a result, although the results are right.

Run it with ``python paper/array_lines_accuracy.py`` (about four minutes, needs ``mpmath``,
``jax``, and ``torch``). It writes ``paper/array_lines_accuracy.json``. The option ``--exact FILE``
keeps the exact values for a later run, for example with another version of ``dromic`` and with
``--library jax``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
from numpy.typing import NDArray
from wgs84_accuracy import DEG, E2, A, Geodesic, isometric

import dromic

mp.mp.dps = 50

OUT_PATH = Path(__file__).resolve().parent / "array_lines_accuracy.json"
SEED = 16
STEP = mp.mpf(10) ** -15
PER_DEGREE = 111e3
"""Meters of a length that count as much as one degree."""
Array = NDArray[np.float64]

# ---------------------------------------------------------------------------
# Exact results
# ---------------------------------------------------------------------------


def turned(angle: Any) -> Any:
    """An angle in degrees between -180 and 180."""
    return angle - 360 * mp.nint(angle / 360)


def root(phi: Any) -> Any:
    return mp.sqrt(1 - E2 * mp.sin(phi) ** 2)


def meridian(phi: Any) -> Any:
    """Length of the meridian from the equator."""
    return A * (mp.ellipe(phi, E2) - E2 * mp.sin(phi) * mp.cos(phi) / root(phi))


def exact_rhumb_inverse(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> list[Any]:
    phi1, phi2, lam = lat1 * DEG, lat2 * DEG, turned(lon2 - lon1) * DEG
    if phi1 == phi2:
        return [mp.mpf(90 if lam > 0 else 270), A * mp.cos(phi1) / root(phi1) * abs(lam)]
    psi = isometric(mp.tan(phi2)) - isometric(mp.tan(phi1))
    length = abs(meridian(phi2) - meridian(phi1)) * mp.sqrt(1 + (lam / psi) ** 2)
    return [mp.atan2(lam, psi) / DEG % 360, length]


def exact_rhumb_direct(lat1: Any, lon1: Any, azi: Any, s12: Any) -> list[Any]:
    phi1, north, east = lat1 * DEG, s12 * mp.cos(azi * DEG), s12 * mp.sin(azi * DEG)
    if azi % 180 == 90:
        north = mp.mpf(0)
    if azi % 180 == 0:
        east = mp.mpf(0)
    goal, phi2 = meridian(phi1) + north, phi1
    for _ in range(60):
        step = (meridian(phi2) - goal) * root(phi2) ** 3 / (A * (1 - E2))
        phi2 -= step
        if abs(step) < mp.mpf(10) ** -46:
            break
    per_meter = root(phi1) / (A * mp.cos(phi1))
    if abs(phi2 - phi1) > mp.mpf(10) ** -30:
        psi = isometric(mp.tan(phi2)) - isometric(mp.tan(phi1))
        per_meter = psi / (meridian(phi2) - meridian(phi1))
    return [phi2 / DEG, turned(lon1 + east * per_meter / DEG)]


def exact_geodesic_direct(lat1: Any, lon1: Any, azi: Any, s12: Any) -> list[Any]:
    geodesic = Geodesic(lat1, lon1, azi * DEG)
    curve = geodesic.curve
    end = curve.arc(curve.length(geodesic.start) + s12)
    lon2 = lon1 + (curve.longitude(end) - curve.longitude(geodesic.start)) / DEG
    azi2 = mp.atan2(curve.sin0, curve.cos0 * mp.cos(end)) / DEG
    return [mp.atan(curve.tan_phi(end)) / DEG, turned(lon2), azi2 % 360]


def exact(function: Callable[..., list[Any]], names: tuple[str, ...], inputs: Array) -> Any:
    """Results as sums of two numbers of double precision, and their derivatives."""
    n, m = len(inputs), len(names)
    high, low, slopes = np.empty((n, m)), np.empty((n, m)), np.empty((n, m, 4))
    for i, row in enumerate(inputs.tolist()):
        center = [mp.mpf(v) for v in row]
        for j, value in enumerate(function(*center)):
            high[i, j] = float(value)
            low[i, j] = float(value - mp.mpf(high[i, j]))
        for k in range(4):
            ends = []
            for step in (STEP, -STEP):
                ends.append(function(*[v + step * (j == k) for j, v in enumerate(center)]))
            change = [a - b for a, b in zip(*ends, strict=True)]
            for j, name in enumerate(names):
                gap = change[j] if name == "s12" else turned(change[j])
                slopes[i, j, k] = float(gap / (2 * STEP))
    return {"high": high, "low": low, "slopes": slopes}


# ---------------------------------------------------------------------------
# Lines
# ---------------------------------------------------------------------------


def lines(n: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pairs of points for the inverse problem, and starts, azimuths, and lengths for the others."""
    rng = np.random.default_rng(SEED)

    def near(x: Array, size: float) -> Array:
        return x + rng.uniform(-size, size, n)

    lat1, lon1 = rng.uniform(-85, 85, n), rng.uniform(-180, 180, n)
    lat2, lon2 = rng.uniform(-85, 85, n), rng.uniform(-180, 180, n)
    pairs = {
        "anywhere": (lat1, lon1, lat2, lon2),
        "up to 10 km": (lat1, lon1, near(lat1, 0.06), near(lon1, 0.06)),
        "up to 1 m": (lat1, lon1, near(lat1, 6e-6), near(lon1, 6e-6)),
        "same latitude": (lat1, lon1, lat1, lon2),
        "nearly the same latitude": (lat1, lon1, near(lat1, 1e-7), lon2),
        "same longitude": (lat1, lon1, lat2, lon1),
        "from the equator": (0 * lat1, lon1, lat2, lon2),
        "along the equator": (0 * lat1, lon1, 0 * lat1, lon2),
    }
    azi, s12, middle = rng.uniform(0, 360, n), rng.uniform(1e3, 3e6, n), rng.uniform(-55, 55, n)
    axes, sides = 90.0 * rng.integers(0, 4, n), 90.0 + 180.0 * rng.integers(0, 2, n)
    ways = {
        "anywhere": (middle, lon1, azi, s12),
        "up to 10 km": (lat1, lon1, azi, s12 / 300),
        "up to 1 m": (lat1, lon1, azi, s12 / 3e6),
        "north, east, south, or west": (middle, lon1, axes, s12),
        "from the equator": (0 * lat1, lon1, azi, s12),
        "along the equator": (0 * lat1, lon1, sides, s12),
        "without length": (lat1, lon1, azi, 0 * s12),
    }
    return pairs, ways


# ---------------------------------------------------------------------------
# Results of dromic
# ---------------------------------------------------------------------------


def by_jax(function: Callable[..., Any], inputs: Array) -> tuple[Array, Array]:
    """Results of the compiled function, and their derivatives."""
    import jax

    jax.config.update("jax_enable_x64", True)
    columns = [jax.numpy.asarray(v) for v in inputs.T]
    values, back = jax.vjp(jax.jit(function), *columns)
    ones, zeros = jax.numpy.ones(len(inputs)), jax.numpy.zeros(len(inputs))
    slopes = []
    for j in range(len(values)):
        row = back(tuple(ones if j == k else zeros for k in range(len(values))))
        slopes.append(np.stack([np.asarray(v) for v in row], axis=1))
    return np.stack([np.asarray(v) for v in values], axis=1), np.stack(slopes, axis=1)


def by_torch(function: Callable[..., Any], inputs: Array) -> tuple[Array, Array]:
    """The same with tensors in main memory."""
    import torch

    columns = [torch.tensor(v, requires_grad=True) for v in inputs.T]
    values = function(*columns)
    slopes = []
    for value in values:
        row = torch.autograd.grad(value.sum(), columns, retain_graph=True, allow_unused=True)
        zeros = torch.zeros(len(inputs), dtype=torch.float64)
        slopes.append(np.stack([(zeros if v is None else v).numpy() for v in row], axis=1))
    return np.stack([v.detach().numpy() for v in values], axis=1), np.stack(slopes, axis=1)


LIBRARIES = {"jax": by_jax, "torch": by_torch}


def errors(
    names: tuple[str, ...], values: Array, slopes: Array, reference: dict[str, Array]
) -> dict[str, dict[str, list[float]]]:
    """Median and largest errors of each result and of its derivatives."""
    inverse, rows = "s12" in names, {}
    for j, name in enumerate(names):
        miss = values[:, j] - reference["high"][:, j] - reference["low"][:, j]
        if name == "s12":
            size = 1e9 * np.abs(miss)
        else:
            size = np.abs(miss - 360 * np.round(miss / 360))
            if not name.startswith("azi"):
                narrow = np.cos(np.radians(reference["high"][:, 0])) if name == "lon2" else 1.0
                size = 1e9 * PER_DEGREE * narrow * size
        units = np.array([1.0, 1.0, 1.0, 1.0 if inverse else PER_DEGREE])
        gap = np.abs((slopes[:, j] - reference["slopes"][:, j]) * units).max(axis=1)
        gap /= np.abs(reference["slopes"][:, j] * units).max(axis=1)
        found = {"value": size, "slopes": gap}
        rows[name] = {k: [float(np.median(v)), float(v.max())] for k, v in found.items()}
    return rows


PROBLEMS: Any = {
    "rhumb_inverse": (exact_rhumb_inverse, ("azi", "s12")),
    "rhumb_direct": (exact_rhumb_direct, ("lat2", "lon2")),
    "geodesic_direct": (exact_geodesic_direct, ("lat2", "lon2", "azi2")),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", choices=tuple(LIBRARIES), action="append")
    parser.add_argument("--lines", type=int, default=300)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--exact", type=Path, help="keep the exact values in this file")
    args = parser.parse_args()
    known: dict[str, Array] = {}
    if args.exact is not None and args.exact.exists():
        known = dict(np.load(args.exact))
    pairs, ways = lines(args.lines)
    rows: list[dict[str, Any]] = []
    for problem, (solution, names) in PROBLEMS.items():
        for kind, columns in (pairs if "s12" in names else ways).items():
            inputs = np.stack(columns, axis=1)
            key = f"{problem} {kind}"
            if f"{key} high" not in known:
                found = exact(solution, names, inputs)
                known |= {f"{key} {name}": v for name, v in found.items()}
            reference = {name: known[f"{key} {name}"] for name in ("high", "low", "slopes")}
            row: dict[str, Any] = {"function": problem, "lines": kind, "number": args.lines}
            for library in args.library or LIBRARIES:
                results = LIBRARIES[library](getattr(dromic, problem), inputs)
                row[library] = errors(names, *results, reference)
                texts = []
                for name, v in row[library].items():
                    texts.append(f"{name} {v['value'][1]:.2g}, {v['slopes'][1]:.1e}")
                print(f"{key:42s} {library:6s} " + " | ".join(texts), flush=True)
            rows.append(row)
    if args.exact is not None:
        np.savez(args.exact, **known)
    args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
