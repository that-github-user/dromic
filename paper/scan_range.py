"""Is the scan of ``enumeration_test.py`` wide enough to find the closest crossing of two lines?

The scan covers three half revolutions of the geodesic on both sides of its origin. By the stopping
rule of the paper, a crossing that is closer than the reported one, whose cost is J, satisfies
|s_g| < J - s_r,min. This script draws all pairs of lines of the test again, with the same seeds,
and compares this length with the length of the scan. The scan is wide enough if every ratio is
below 1.

Run: ``python paper/scan_range.py`` (about 3 seconds)
"""

from __future__ import annotations

import enumeration_test as test
import numpy as np

import dromic


def largest_ratio(row: int) -> tuple[int, float]:
    """Number of pairs in a row of the plan, and the largest ratio of the two lengths."""
    family, name, solver, total = test.PLAN[row]
    _, make, chunk = test.FAMILIES[family]
    f = test.ELLIPSOIDS[name]
    ellipsoid = dromic.Ellipsoid(test.A, f)
    pairs, largest = 0, 0.0
    for part in range((total + test.SHARE - 1) // test.SHARE):
        size = min(test.SHARE, total - part * test.SHARE)
        rng = np.random.default_rng([20261225, row, part])
        for n in [chunk] * (size // chunk) + [size % chunk] * (size % chunk > 0):
            x = make(rng, n)
            with dromic.geodesic_backend(solver):
                _, _, s_g, s_r = dromic.geodesic_rhumb_intersect(*x.T, ellipsoid=ellipsoid)
            p = test.Pairs(x, f)
            sine, cosine = p.reduced(x[:, 3])
            start = np.abs(p.meridian(np.abs(sine), cosine))
            band = p.meridian(p.cos0, p.sin0)  # the vertex has the reduced latitude 90 - alpha_0
            least = np.maximum(0, (start - band) / np.abs(p.cos_r))  # s_r,min
            scanned = 3 * np.pi * test.A * p.for_length[:, 0]
            ratio = (np.abs(s_g) + np.abs(s_r) - least) / scanned
            ratio = ratio[np.isfinite(ratio)]
            pairs, largest = pairs + len(ratio), max(largest, float(ratio.max()))
    return pairs, largest


def main() -> None:
    rows = [
        i for i, (family, *_) in enumerate(test.PLAN) if test.FAMILIES[family][0] is test.closest
    ]
    results = []
    for row in rows:
        results.append(largest_ratio(row))
        family, name, solver, _ = test.PLAN[row]
        n_pairs, max_ratio = results[-1]
        print(f"{family}, {name}, {solver}: {n_pairs} pairs, largest ratio {max_ratio:.4f}")
    pairs, ratio = sum(r[0] for r in results), max(r[1] for r in results)
    print(f"all: {pairs} pairs, largest ratio {ratio:.4f}")
    if ratio >= 1:
        raise SystemExit("The scan is too short for at least one pair.")


if __name__ == "__main__":
    main()
