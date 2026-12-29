"""True errors of the geodesic between two points on WGS84 for JAX and PyTorch, with derivatives.

For JAX and other libraries whose arrays have ``__array_namespace__``, ``dromic.geodesic_inverse``
uses two geodesics for all pairs of points, without iteration. For PyTorch tensors in main
memory the engine computes the results, together with their slopes. The script solves random pairs
of points in double precision and takes the derivatives, with ``jax.grad`` and compiled by
``jax.jit``, or with ``torch.autograd.grad``.
It computes the exact geodesics for the same binary inputs in 45-digit arithmetic and their
derivatives by quotients of differences and records

* the error of the length in nanometers and its relative error,
* the larger error of the azimuths at both points in degrees,
* the relative error of the gradient of the length with respect to the four coordinates and the
  larger one of the gradients of both azimuths (Euclidean norms).

Run it with ``python paper/array_accuracy.py`` (about five minutes, needs ``mpmath`` and ``jax``)
or with the option ``--library torch`` (needs ``mpmath`` and ``torch``). It writes
``paper/array_accuracy.json`` or ``paper/array_accuracy_torch.json``. The option ``--exact FILE``
keeps the exact values for a later run, for example with another version of ``dromic``.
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
from point_pairs import KINDS, point_pairs
from wgs84_accuracy import DEG, Geodesic, summary

import dromic

FOLDER = Path(__file__).resolve().parent
SEED = 20261224
STEP = mp.mpf(10) ** -14
ORDER = (2, 0, 1)
"""Places of the length and of both azimuths in the results of ``dromic.geodesic_inverse``."""
MEASURES = ("length", "relative", "azimuth", "length_gradient", "azimuth_gradient")
Array = NDArray[np.float64]


def solve(pair: list[Any]) -> list[Any]:
    """Exact length (m) and azimuths at both points (deg, from 0 to 360)."""
    geodesic = Geodesic.between(*pair)
    curve = geodesic.curve
    length = curve.length(geodesic.end) - curve.length(geodesic.start)
    at_end = mp.atan2(curve.sin0, curve.cos0 * mp.cos(geodesic.end)) / DEG
    return [length, geodesic.azi / DEG % 360, at_end % 360]


def turned(azi: Any) -> Any:
    """Difference of two azimuths in degrees between -180 and 180."""
    return azi - 360 * mp.nint(azi / 360)


def exact(pairs: Array) -> dict[str, Array]:
    """Exact results as sums of two numbers of double precision, and their gradients."""
    n = len(pairs)
    high, low, slopes = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 3, 4))
    for i, pair in enumerate(pairs.tolist()):
        center = [mp.mpf(v) for v in pair]
        for j, value in enumerate(solve(center)):
            high[i, j] = float(value)
            low[i, j] = float(value - mp.mpf(high[i, j]))
        for k in range(4):
            ends = []
            for step in (STEP, -STEP):
                ends.append(solve([v + step * (j == k) for j, v in enumerate(center)]))
            change = [a - b for a, b in zip(*ends, strict=True)]
            slopes[i, :, k] = [float(turned(v) / (2 * STEP)) for v in change]
    return {"high": high, "low": low, "slopes": slopes}


def by_jax() -> Callable[[Array], tuple[Array, Array]]:
    """Length and azimuths of compiled ``dromic.geodesic_inverse``, and their gradients."""
    import jax

    jax.config.update("jax_enable_x64", True)

    def one(index: int) -> Any:
        return lambda *pair: dromic.geodesic_inverse(*pair)[index]

    slopes = [jax.jit(jax.vmap(jax.grad(one(index), argnums=(0, 1, 2, 3)))) for index in ORDER]
    solve = jax.jit(dromic.geodesic_inverse)

    def run(pairs: Array) -> tuple[Array, Array]:
        columns = [jax.numpy.asarray(v) for v in pairs.T]
        values = solve(*columns)
        found = [np.stack([np.asarray(v) for v in slope(*columns)], axis=1) for slope in slopes]
        return np.stack([np.asarray(values[index]) for index in ORDER], axis=1), np.stack(found, 1)

    return run


def by_torch() -> Callable[[Array], tuple[Array, Array]]:
    """The same with tensors in main memory."""
    import torch

    def run(pairs: Array) -> tuple[Array, Array]:
        columns = [torch.tensor(v, requires_grad=True) for v in pairs.T]
        solved = dromic.geodesic_inverse(*columns)
        values = [solved[index] for index in ORDER]
        slopes = [torch.autograd.grad(v.sum(), columns, retain_graph=True) for v in values]
        found = [np.stack([v.numpy() for v in row], axis=1) for row in slopes]
        return np.stack([v.detach().numpy() for v in values], axis=1), np.stack(found, axis=1)

    return run


LIBRARIES = {
    "jax": (by_jax, "array_accuracy.json"),
    "torch": (by_torch, "array_accuracy_torch.json"),
}


def errors(values: Array, slopes: Array, reference: dict[str, Array]) -> dict[str, Array]:
    """The five measures for every pair of points."""
    miss = (values - reference["high"]) - reference["low"]
    length = np.abs(miss[:, 0])
    azimuth = np.abs(miss[:, 1:] - 360 * np.round(miss[:, 1:] / 360)).max(axis=1)
    gap = np.linalg.norm(slopes - reference["slopes"], axis=2)
    gap /= np.linalg.norm(reference["slopes"], axis=2)
    relative = length / reference["high"][:, 0]
    return dict(
        zip(MEASURES, (1e9 * length, relative, azimuth, gap[:, 0], gap[:, 1:].max(1)), strict=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", choices=tuple(LIBRARIES), default="jax")
    parser.add_argument("--pairs", type=int, default=300)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--exact", type=Path, help="keep the exact values in this file")
    args = parser.parse_args()
    library, name = LIBRARIES[args.library]
    run, out = library(), args.out or FOLDER / name
    known: dict[str, Array] = {}
    if args.exact is not None and args.exact.exists():
        known = dict(np.load(args.exact))
    rows: list[dict[str, Any]] = []
    for kind in KINDS:
        columns = point_pairs(np.random.default_rng(SEED), args.pairs, kind)
        pairs = np.stack(columns, axis=1)
        if f"{kind} high" not in known:
            known |= {f"{kind} {name}": v for name, v in exact(pairs).items()}
        reference = {name: known[f"{kind} {name}"] for name in ("high", "low", "slopes")}
        row: dict[str, Any] = {"points": kind, "pairs": args.pairs}
        row |= {name: summary(v) for name, v in errors(*run(pairs), reference).items()}
        rows.append(row)
        print(
            f"{kind:16s} median, 99 %, largest: "
            + " | ".join(f"{m} " + " ".join(f"{v:.2g}" for v in row[m]) for m in MEASURES),
            flush=True,
        )
    if args.exact is not None:
        np.savez(args.exact, **known)
    out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
