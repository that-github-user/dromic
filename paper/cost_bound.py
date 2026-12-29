"""Number of pieces and largest cost of the closest crossing (Theorem 6(c) of the paper).

The First-Integer Rule divides the geodesic into pieces with one candidate sheet each. The theorem
bounds the cost of the closest crossing by ``s_r_min + 6.3 pi a`` for ``|f| <= 0.01``, and hence the
number of pieces by 44 (72 if the search also stops at nodes and vertices, as the solver does).
This script looks for unfavorable pairs:

1. It computes ``(J - s_r_min) / (pi a)`` for a million pairs per ellipsoid and random seed, among
   them near-polar geodesics and tightly wound loxodromes, and improves the largest values by random
   steps.
2. It counts the pieces that the NumPy solver examines.

Run it with ``python paper/cost_bound.py`` (about four minutes, needs the compiled backend). It
writes ``paper/cost_bound.json``, from which ``paper/generate_tables.py`` takes the numbers.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

import dromic
from dromic import _rhumb_geodesic_intersect as solver

Array = NDArray[Any]

OUT_PATH = Path(__file__).resolve().parent / "cost_bound.json"
EQUATORIAL_AXIS_M = 6378137.0
FLATTENINGS = (0.0, 1.0 / 298.257223563, 0.01, -0.01)
SEEDS = (1, 2)
PAIRS = 1_000_000
PAIRS_COUNTED = 20_000
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


def draw(rng: np.random.Generator, n: int) -> Array:
    """Columns: latitude and azimuth of the geodesic; latitude, longitude, and bearing of the rhumb.

    Half of the loxodromes lie within ``10^-7`` to 30 degrees of a parallel, and nearly a third of
    the geodesics within ``10^-6`` to 10 degrees of a meridian.
    """

    def direction() -> Array:
        flat = rng.choice((90.0, 270.0), n) + 10.0 ** rng.uniform(-7, 1.5, n) * rng.choice(
            (-1, 1), n
        )
        return np.where(rng.random(n) < 0.5, rng.uniform(0, 360, n), flat)

    polar = 10.0 ** rng.uniform(-6, 1, n) + 180.0 * rng.integers(0, 2, n)
    return np.column_stack(
        [
            rng.uniform(-89, 89, n),
            np.where(rng.random(n) < 0.3, polar, direction()),
            rng.uniform(-89.9, 89.9, n),
            rng.uniform(-180, 180, n),
            direction(),
        ]
    )


def meridian_arc(phi: Array, a: float, e2: float) -> Array:
    """Length of the meridian from the equator, with a 24-point Gauss rule."""
    half = 0.5 * phi[:, None]
    s = np.sin(half * (1.0 + _NODES))
    length: Array = (a * (1 - e2) * (1 - e2 * s * s) ** -1.5 * _WEIGHTS).sum(-1) * half[:, 0]
    return length


def excess(pairs: Array, ellipsoid: dromic.Ellipsoid) -> Array:
    """``(J - s_r_min) / (pi a)`` of the closest crossing; -1 for excluded pairs."""
    lat_g, azi_g, lat_r, lon_r, azi_r = pairs.T
    a, f = ellipsoid.a, ellipsoid.f
    e2 = f * (2 - f)
    with dromic.geodesic_backend("rust"):
        _lat, _lon, s_g, s_r = dromic.geodesic_rhumb_intersect(
            lat_g, np.zeros(len(pairs)), azi_g, lat_r, lon_r, azi_r, ellipsoid=ellipsoid
        )
    beta = np.arctan((1 - f) * np.tan(np.radians(lat_g)))
    sin0 = np.abs(np.cos(beta) * np.sin(np.radians(azi_g)))
    phi_max = np.arctan2(np.sqrt((1 - sin0) * (1 + sin0)), (1 - f) * sin0)
    # The distance from due east or west is formed before the sine, where it is exact
    cos_r = np.abs(np.sin(np.radians(np.mod(azi_r, 180.0) - 90.0)))
    gap = meridian_arc(np.abs(np.radians(lat_r)), a, e2) - meridian_arc(phi_max, a, e2)
    value = (np.abs(s_g) + np.abs(s_r) - np.maximum(0.0, gap) / cos_r) / (math.pi * a)
    # Lengths of tighter spirals have rounding errors of more than a meter
    valid = (sin0 > 1e-12) & (sin0 < 1 - 1e-12) & (cos_r > 1e-9) & np.isfinite(value)
    return np.where(valid, value, -1.0)


def search(ellipsoid: dromic.Ellipsoid, seed: int) -> dict[str, Any]:
    """Largest excess of random pairs, and after 60 rounds of random steps from the best ones."""
    rng = np.random.default_rng(seed)
    pairs = draw(rng, PAIRS)
    values = excess(pairs, ellipsoid)
    summary = {"random_mean": float(values[values >= 0].mean()), "random_max": float(values.max())}
    for k in range(60):
        if k % 15 == 0:  # continue with 40 copies of the best thousand
            best = np.argsort(-values)[:1000]
            pairs, values = np.repeat(pairs[best], 40, 0), np.repeat(values[best], 40)
        scale = 10.0 ** rng.uniform(-6, 1.3, (len(pairs), 1)) * (rng.random(pairs.shape) < 0.5)
        moved = pairs + scale * rng.standard_normal(pairs.shape)
        moved[:, [0, 2]] = np.clip(moved[:, [0, 2]], -89.999, 89.999)
        new = excess(moved, ellipsoid)
        better = new > values
        pairs[better], values[better] = moved[better], new[better]
    i = int(values.argmax())
    return {**summary, "searched_max": float(values[i]), "worst_pair": pairs[i].tolist()}


def count_pieces(ellipsoid: dromic.Ellipsoid, extra: list[list[float]]) -> dict[str, Any]:
    """Pieces that the NumPy solver examines, for random pairs and the given ones."""
    count = 0
    original = solver._GeneralPair._knot

    def counted(self: Any, *args: Any) -> Any:
        nonlocal count
        count += 1
        return original(self, *args)

    pairs = np.vstack([draw(np.random.default_rng(5), PAIRS_COUNTED), extra])
    counts = []
    solver._GeneralPair._knot = counted  # type: ignore[method-assign, assignment]
    try:
        for lat_g, azi_g, lat_r, lon_r, azi_r in pairs.tolist():
            count = 0
            solver.geodesic_rhumb_intersect_scalar(
                lat_g, 0.0, azi_g, lat_r, lon_r, azi_r, ellipsoid=ellipsoid
            )
            counts.append(count)
    finally:
        solver._GeneralPair._knot = original  # type: ignore[method-assign]
    return {"pairs": len(counts), "mean": float(np.mean(counts)), "max": max(counts)}


def main() -> None:
    start = time.perf_counter()
    results: list[dict[str, Any]] = []
    for f in FLATTENINGS:
        ellipsoid = dromic.Ellipsoid(EQUATORIAL_AXIS_M, f)
        searches = [search(ellipsoid, seed) for seed in SEEDS]
        pieces = count_pieces(ellipsoid, [s["worst_pair"] for s in searches])
        results.append({"f": f, "searches": searches, "pieces": pieces})
        print(
            f"f = {f:+.6f}: (J - s_r_min) / (pi a) up to "
            f"{max(s['random_max'] for s in searches):.4f} for {len(SEEDS) * PAIRS} random pairs "
            f"and {max(s['searched_max'] for s in searches):.4f} after the search; pieces "
            f"examined: mean {pieces['mean']:.1f}, at most {pieces['max']}   "
            f"({time.perf_counter() - start:.0f} s)",
            flush=True,
        )
    OUT_PATH.write_text(json.dumps({"pairs": PAIRS, "ellipsoids": results}, indent=1), "utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
