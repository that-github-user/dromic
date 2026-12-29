"""Times of crossings with all derivatives, for tensors of PyTorch on one core.

Each function receives random pairs of curves on WGS84, once as arrays, once as tensors, and once as
tensors that need gradients. The gradients are those of the sum of all four results for all given
coordinates and azimuths. The times are the shortest of repeated runs, in nanoseconds per pair.

Run it with ``python paper/gradient_times.py`` (about one minute, needs ``torch``). It writes
``paper/gradient_times.json``.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

PAPER = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER))

import this_machine  # noqa: E402

import dromic  # noqa: E402

OUT_PATH = PAPER / "gradient_times.json"
PAIRS = {"rust": 100_000, "numpy": 1_000}
ROUNDS = {"rust": 30, "numpy": 5}


def lines(rng: np.random.Generator, n: int) -> list[Any]:
    """A geodesic and a loxodrome, each given by a point and an azimuth."""
    limits = (75.0, 180.0, 180.0) * 2
    return [rng.uniform(-limit, limit, n) for limit in limits]


def segments(rng: np.random.Generator, n: int, size: float) -> list[Any]:
    """Four points close to each other for a geodesic and a loxodrome, ``size`` in degrees."""
    center = (rng.uniform(-60.0, 60.0, n), rng.uniform(-170.0, 170.0, n))
    return [c + rng.uniform(-size, size, n) for _ in range(4) for c in center]


def queries(rng: np.random.Generator, n: int) -> dict[str, tuple[Callable[..., Any], list[Any]]]:
    pairs = lines(rng, n)
    return {
        "closest": (dromic.geodesic_rhumb_intersect, pairs),
        "next": (dromic.geodesic_rhumb_intersect_next, pairs),
        "segments up to 1000 km": (dromic.geodesic_rhumb_segment_intersect, segments(rng, n, 4.5)),
        "segments up to 10 km": (dromic.geodesic_rhumb_segment_intersect, segments(rng, n, 0.045)),
    }


def shortest(calls: dict[str, Callable[[], Any]], rounds: int, n: int) -> dict[str, float]:
    """Shortest times of calls that take turns, in nanoseconds per pair."""
    best = dict.fromkeys(calls, float("inf"))
    for _ in range(rounds):
        for name, call in calls.items():
            start = time.perf_counter()
            call()
            best[name] = min(best[name], time.perf_counter() - start)
    return {name: 1e9 * t / n for name, t in best.items()}


def main() -> None:
    torch.set_num_threads(1)
    out: dict[str, Any] = {"machine": this_machine.description(), "torch": torch.__version__}
    out |= {"pairs": PAIRS, "ns_per_pair": {}}
    for engine, n in PAIRS.items():
        alone = {"parallel": False} if engine == "rust" else {}
        dromic.set_geodesic_backend(engine, **alone)
        dromic.set_rhumb_backend(engine, **alone)
        out["ns_per_pair"][engine] = {}
        for name, (function, given) in queries(np.random.default_rng(20261226), n).items():
            plain = [torch.tensor(x) for x in given]
            leaves = [torch.tensor(x, requires_grad=True) for x in given]
            ones = [torch.ones(n, dtype=torch.float64)] * 4
            calls = {
                "arrays": lambda f=function, x=given: f(*x),
                "tensors": lambda f=function, x=plain: f(*x),
                "gradients": lambda f=function, x=leaves, y=ones: torch.autograd.grad(f(*x), x, y),
            }
            spent = shortest(calls, ROUNDS[engine], n)
            out["ns_per_pair"][engine][name] = spent
            print(engine, name, {k: round(t) for k, t in spent.items()}, flush=True)
    OUT_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
