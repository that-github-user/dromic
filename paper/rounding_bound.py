"""Proof of the error bound for the compiled distance on WGS84, rounding errors included.

For all pairs of points with coordinates in double precision, latitudes of up to 90 degrees and
longitudes of up to 360 degrees, the distance from ``dromic`` differs from the length of the
shortest geodesic by less than 8.5 nm and by less than ``2.5e-15`` of its length.

The bound is the sum of two parts. ``paper/inverse_bound.py`` proves that the formulas have a
relative error below ``1e-17`` in exact arithmetic, which is at most 0.21 nm. This script proves
that all rounding errors together change the result by at most 8.29 nm and by at most ``2.48e-15``
of the length:

1. The Rust program in ``paper/rounding_bound`` compiles the source files of the kernel with
   intervals in the place of numbers and lists the constants that occur. The script compares each of
   them with the number for which it stands, in exact arithmetic with fractions or in ball
   arithmetic.
2. Where a polynomial replaces a sine, an arcsine, or a root, the source declares its error. The
   script proves these numbers by ball arithmetic.
3. The Rust program bounds the sum of the effects of all rounding errors for millions of boxes,
   which cover all pairs of points.
4. As a test of the program, it runs a million single pairs with the ordinary kernel next to the
   intervals. Every number has to lie in its interval, and the library has to return the same
   length, bit for bit, for the pair and for its mirror images. The script compares the lengths of
   some of the pairs with 45-digit arithmetic.
5. Next to the antipode the proof takes the computed start for given. The script tests the lemma of
   the paper on its rounding errors in 100-digit arithmetic.

Run it with ``python paper/rounding_bound.py``. It needs Rust, ``python-flint``, and ``mpmath``, and
it takes about half an hour on two cores. It writes ``paper/rounding_bound.json``. With
``--quick`` it leaves out the third step.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import struct
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
from flint import arb, ctx, fmpq
from this_machine import first_line, processor

PAPER_DIR = Path(__file__).resolve().parent
CORE = PAPER_DIR.parent / "rust" / "crates" / "dromic-core" / "src"
PROGRAM = PAPER_DIR / "rounding_bound" / "Cargo.toml"
OUT_PATH = PAPER_DIR / "rounding_bound.json"
METHOD = 1e-17
"""Relative error of the formulas in exact arithmetic (``paper/inverse_bound.py``)."""
LONGEST = 2.00040e7
"""More than the largest distance in meters, the length of a meridian from pole to pole."""
UNIT = 2.0**-53

A = Fraction(6_378_137)
F = Fraction(10**9, 298_257_223_563)
E2 = F * (2 - F)

ctx.prec = 300


def ball(x: Fraction) -> Any:
    """The fraction as a ball."""
    return arb(fmpq(x.numerator, x.denominator))


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def chebyshev(n: int) -> list[Fraction]:
    """The shifted Chebyshev polynomial ``T_n(2 z - 1)``, by powers of ``z``."""
    before, now = [Fraction(1)], [Fraction(-1), Fraction(2)]
    if n == 0:
        return before
    for _ in range(n - 1):
        after = [Fraction(0), *(4 * c for c in now)]
        for i, c in enumerate(now):
            after[i] -= 2 * c
        for i, c in enumerate(before):
            after[i] -= c
        before, now = now, after
    return now


def shortened(powers: Sequence[Fraction], degree: int) -> tuple[list[Fraction], Fraction]:
    """A polynomial of a lower degree with the best approximations in the place of the highest
    powers, and a bound of its error for ``0 <= z <= 1``."""
    t, error = list(powers), Fraction(0)
    while len(t) > degree + 1:
        polynomial = chebyshev(len(t) - 1)
        c = t.pop() / polynomial.pop()
        error += abs(c)
        for i, value in enumerate(polynomial):
            t[i] -= c * value
    return t, error


def in_powers_of_z(powers: Sequence[Fraction]) -> list[Fraction]:
    """The same polynomial, given by the coefficients of the powers of ``1 - z``."""
    return [
        sum(((-1) ** m * math.comb(j, m) * p for j, p in enumerate(powers)), Fraction(0))
        for m in range(len(powers))
    ]


Table = tuple[list[Fraction], list[list[Fraction]]]


def arc_integral(powers: Sequence[Fraction], degree: int) -> Table:
    """The coefficients of an integral over the arc, as in ``ArcIntegral::from_powers``."""
    t, _ = shortened(powers, degree)
    a, mean, ends = [t[0]] + [Fraction(0)] * 5, Fraction(1), [Fraction(0)] * 5
    h = [[Fraction(0)] * 5 for _ in range(5)]
    for m in range(1, degree + 1):
        ratio = Fraction(2 * m - 1, 2 * m)
        mean *= ratio
        a[m] = t[m] * mean
        ends = [ratio * end for end in ends[: m - 1]] + [Fraction(1, 2 * m)] + ends[m:]
        for i in range(m):
            h[m - 1 - i][i] = t[m] * ends[i] / 2
    return a, h


def plus(one: Table, other: Table) -> Table:
    """``one + e^2 (1 - chi) other``."""
    (a, h), (b, g) = one, other
    a = [x + E2 * (b[k] - (b[k - 1] if k else 0)) for k, x in enumerate(a)]
    rows = range(5)
    h = [[h[k][i] + E2 * (g[k][i] - (g[k - 1][i] if k else 0)) for i in rows] for k in rows]
    return a, h


def excess() -> list[Fraction]:
    """The powers of ``z`` in ``((1 - e^2 z)^(-1/2) - 1) / z``."""
    return [Fraction(math.comb(2 * j, j), 4**j) * E2**j for j in range(1, 10)]


def exact_numbers() -> dict[str, Any]:
    """The numbers for which the constants of the kernel stand."""
    catalan = [Fraction(math.comb(2 * j, j), j + 1) for j in range(9)]
    # 1 / (1 + w) and w in powers of 1 - z
    longitude = in_powers_of_z([catalan[j] * (E2 / 4) ** j / 2 for j in range(9)])
    length = in_powers_of_z(
        [Fraction(1), *(-2 * catalan[j] * (E2 / 4) ** (j + 1) for j in range(8))]
    )
    tables = {
        "longitude": arc_integral(longitude, 5),
        "slope": arc_integral(longitude, 2),
        "length": plus(arc_integral(length, 5), arc_integral(longitude, 4)),
    }
    numbers: dict[str, Any] = {}
    for name, (a, h) in tables.items():
        for k, x in enumerate(a):
            numbers[f"{name}.a[{k}]"] = x
        for k, row in enumerate(h):
            for i, x in enumerate(row):
                numbers[f"{name}.h[{k}][{i}]"] = x
                numbers[f"2 {name}.h[{k}][{i}]"] = 2 * x
    for k, x in enumerate(shortened(excess(), 5)[0]):
        numbers[f"excess[{k}]"] = x
    numbers |= {"1 - f": 1 - F, "-f": -F, "e^2": E2, "e^2 / 2": E2 / 2, "e^2 / 4": E2 / 4}
    for fraction in (
        "1/360",
        "1/6",
        "3/40",
        "15/336",
        "1/120",
        "-1/5040",
        "1/720",
        "-1/24",
        "-1/6",
        "2/3",
    ):
        numbers[fraction] = Fraction(fraction)
    pi, half = arb.pi(), arb(1) / arb(2).sqrt()
    numbers |= {
        "pi / 4": pi / 4,
        "e^2 pi": ball(E2) * pi,
        "a pi / 4, second part": ball(A) * pi / 4 - arb(6378137.0 * (math.pi / 4)),
        "pi / 180, second part": pi / 180 - arb(math.pi / 180),
        # What the rounded number 1 / sqrt(2) lacks, relative to itself
        "1 / sqrt(2), rest": half / arb(math.sqrt(0.5)) - 1,
    }
    return numbers


def coefficients(source: str, name: str) -> list[float]:
    """A table of coefficients from the source."""
    found = re.search(rf"const {name}: \[f64; \d+\] = \[(.*?)\];", source, re.S)
    assert found is not None
    return [float(x) for x in re.findall(r"(-?[\d._]+(?:e-?\d+)?),\s*//", found.group(1))]


def constants(run: Callable[..., str], source: str) -> tuple[str, dict[str, Any]]:
    """The error of every constant of the kernel, as a file for the program."""
    # Coefficients, first parts of sums, and thresholds are exact by definition. Step 2 treats what
    # the polynomials with these coefficients approximate.
    exact = {
        x: name
        for name in ("SIN_COEFFS", "COS_COEFFS", "ASIN_COEFFS")
        for x in coefficients(source, name)
    }
    threshold = re.search(r"const SIN_PI_8: f64 = ([\d._]+);", source)
    assert threshold is not None
    exact |= {
        math.pi / 180: "pi / 180, first part",
        6378137.0 * (math.pi / 4): "a pi / 4, first part",
        math.sqrt(0.5): "1 / sqrt(2), first part",
        float(threshold.group(1).replace("_", "")): "limit of the arcsine",
        1e-70: "smallest distance from the antipode",
    }
    numbers, lines, worst = exact_numbers(), [], 0.0
    for word in sorted(set(run("-", "constants").split())):
        x = struct.unpack(">d", bytes.fromhex(word))[0]
        if x in exact:
            lines.append(f"{word} 0.0")
            continue
        distance = {
            name: abs(arb(x) - (ball(value) if isinstance(value, Fraction) else value))
            for name, value in numbers.items()
        }
        name = min(distance, key=lambda name: float(distance[name].mid()))
        error = float(distance[name].upper()) * (1.0 + 1e-12)
        # A constant that stands for none of the numbers is an error in this script
        assert error <= 1e-13 * abs(x) or error <= 1e-32, (x, name, error)
        worst = max(worst, error / abs(x) if abs(x) > 1e-15 else 0.0)
        lines.append(f"{word} {error!r}")
    return "\n".join(lines), {"count": len(lines), "largest_relative_error": worst}


# ---------------------------------------------------------------------------
# Approximations
# ---------------------------------------------------------------------------


def largest(
    differences: list[Any], power: int, floor: Callable[[Any], Any], end: Any, tail: Any, parts: int
) -> float:
    """Upper bound of ``|sum_k d_k w^k + tail| w^power / floor(w)`` for ``0 <= w <= end``."""

    def at(c: list[Any], w: Any) -> Any:
        r = arb(0)
        for x in reversed(c):
            r = r * w + x
        return r

    slopes, best = [k * d for k, d in enumerate(differences)][1:], 0.0
    for i in range(parts):
        a, b = end * i / parts, end * (i + 1) / parts
        w, m = a.union(b), arb(((a + b) / 2).mid())
        value = at(differences, m) + at(slopes, w) * (w - m) + tail * arb(0, 1)
        best = max(best, float((abs(value) * w**power / floor(w)).upper()))
    return best * (1.0 + 1e-10)


def approximations(math_source: str, inverse_source: str) -> dict[str, dict[str, float]]:
    """Proves the errors that the source declares, and compares them with the declared ones."""

    def declared(source: str, pattern: str) -> float:
        found = re.search(pattern, source)
        assert found is not None, pattern
        return float(found.group(1).replace("_", ""))

    def lacking(series: list[Any], name: str) -> list[Any]:
        given = [arb(x) for x in coefficients(math_source, name)]
        return [x - (given[k] if k < len(given) else 0) for k, x in enumerate(series)]

    fac, out = math.factorial, {}
    terms = range(30)
    sine = [arb((-1) ** (k + 1)) / fac(2 * k + 3) for k in terms]
    cosine = [arb((-1) ** k) / fac(2 * k + 4) for k in terms]
    arcsine = [ball(Fraction(math.comb(2 * k, k), 4**k * (2 * k + 1))) for k in range(1, 81)]
    limit = declared(math_source, r"LEAN_LIMIT: f64 = ([\d._]+)")
    end = arb(limit) ** 2 * (1 + arb("1e-12"))
    small = arb("0.001")
    # sin(r) = r + r^3 P(r^2), cos(r) = 1 - r^2 / 2 + r^4 Q(r^2), arcsin(x) = x + x^3 R(x^2)
    rel_sine = largest(
        lacking(sine, "SIN_COEFFS"),
        1,
        lambda w: w.sqrt().sin() / w.sqrt() if w.lower() > small else arb("0.999"),
        end,
        arb("1e-40"),
        20_000,
    )
    rel_cosine = largest(
        lacking(cosine, "COS_COEFFS"),
        2,
        lambda w: w.sqrt().cos() if w.lower() > small else arb("0.999"),
        end,
        arb("1e-40"),
        20_000,
    )
    # The rest d of the angle enters as d (1 - r^2 / 2) into the sine, where d cos(r) + O(d^2) is
    # exact, and as -d r into the cosine, where -d sin(r) + O(d^2) is exact. The bounds grow with r.
    r = arb(limit) * (1 + arb("1e-12"))
    for name, rest, pattern in (
        ("sine", arb("7e-17"), r"LEAN_ERROR: f64 = ([\d.e-]+)"),
        ("cosine", arb("7e-17"), r"LEAN_ERROR: f64 = ([\d.e-]+)"),
        ("sine_of_sum", arb("5.7e-16"), r"LEAN_SUM_ERROR: \[f64; 2\] = \[([\d.e-]+),"),
        ("cosine_of_sum", arb("5.7e-16"), r"LEAN_SUM_ERROR: \[f64; 2\] = \[[\d.e-]+, ([\d.e-]+)\]"),
    ):
        if name.startswith("sine"):
            more = rest * (r.cos() - 1 + r * r / 2) / r.sin() + rest * rest
            value = rel_sine + float(more.upper())
        else:
            more = (rest * (r - r.sin()) + rest * rest) / r.cos()
            value = rel_cosine + float(more.upper())
        out[name] = {"proved": value, "declared": declared(math_source, pattern)}
    x = arb(declared(math_source, r"ARC_LIMIT: f64 = ([\d._]+)")) * (1 + arb("1e-12"))
    value = largest(
        lacking(arcsine, "ASIN_COEFFS"),
        1,
        lambda w: w.sqrt().asin() / w.sqrt() if w.lower() > small else arb(1),
        x * x,
        2 * x**160,
        60_000,
    )
    # The rest of 1 / sqrt(2) enters as x rest, where x rest / sqrt(1 - x^2) is exact
    value += float((arb("7e-17") * (1 / (1 - x * x).sqrt() - 1) + arb("1e-32")).upper())
    out["arcsine"] = {
        "proved": value,
        "declared": declared(math_source, r"ARC_ERROR: f64 = ([\d.e-]+)"),
    }

    def call(argument: str) -> tuple[Any, float]:
        pattern = rf"approximates\({argument}, ([\d.]+), ([\d.e-]+)\)"
        found = re.findall(pattern, inverse_source)
        assert found, pattern
        return found

    # (1 - z)^(-1/2) - 1 over z = sin(phi)^2, up to z^9, and what the shorter polynomial lacks
    tail = 4 * E2**10
    value = float((ball(shortened(excess(), 5)[1] + tail) / ball(E2 / 2)).upper())
    out["excess"] = {
        "proved": value,
        "declared": declared(inverse_source, r"EXCESS_ERROR: f64 = ([\d.e-]+)"),
    }
    ((t, error),) = call("t")
    # The next terms of the series after t^8 have coefficients below 0.19
    out["inverse_root"] = {
        "proved": float((arb("0.19") * arb(t) ** 9 / (1 - arb(t))).upper()),
        "declared": float(error),
    }
    ((d, error),) = call("d")
    # The term of d^9 has the coefficient 35 / 1152
    out["small_arcsine"] = {
        "proved": float((arb(35) / 1152 * arb(d) ** 8 / (1 - arb(d) ** 2)).upper()),
        "declared": float(error),
    }
    (v, error), (_, versine) = call("v")
    out["small_sine"] = {
        "proved": float((arb(v) ** 8 / fac(9) * (1 + arb("1e-3"))).upper()),
        "declared": float(error),
    }
    out["small_versine"] = {
        "proved": float((2 * arb(v) ** 6 / fac(8) * (1 + arb("1e-3"))).upper()),
        "declared": float(versine),
    }
    for name, row in out.items():
        assert row["proved"] <= row["declared"], (name, row)
    return out


# ---------------------------------------------------------------------------
# The computed start next to the antipode
# ---------------------------------------------------------------------------


def astroid(x: float, y: float) -> float:
    """The solution of the quartic equation in double precision, as in ``astroid`` of the kernel."""
    p, q = x * x, y * y
    r = (p + q - 1.0) * (1.0 / 6.0)
    r2 = r * r
    r3, s = r2 * r, p * q * 0.25
    discriminant = s * (2.0 * r3 + s)
    root, total = math.sqrt(abs(discriminant)), s + r3
    if discriminant < 0.0:
        u = r + 2.0 * r * math.cos(math.atan2(root, -total) / 3.0)
    else:
        cube = total + math.copysign(root, total)
        c = math.cbrt(max(abs(cube), 1e-300))
        u = r + math.copysign(c + r2 / c, cube)
    v = math.sqrt(u * u + q)
    uv = q / (v - u) if u < 0.0 else u + v
    w = (uv - q) / (2.0 * v)
    return uv / (math.sqrt(w * w + uv) + w)


def exact_astroid(x: float, y: float) -> Any:
    """The positive root of ``(x / (1 + z))^2 + (y / z)^2 = 1``."""
    big_x, big_y = mp.mpf(x), mp.mpf(y)
    low, high = big_y, big_x + big_y + 1
    while high - low > low * mp.mpf(10) ** -30:
        middle = mp.sqrt(low * high) if high > 4 * low else (low + high) / 2
        if (big_x / (1 + middle)) ** 2 + (big_y / middle) ** 2 > 1:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def start_test(count: int = 20_000) -> dict[str, float]:
    """Largest rounding error of the start, in units of what a relative change of the data by
    ``2^-53`` does, over the whole range of the data, next to the astroid, and next to its cusps."""
    rng, most = random.Random(20261227), 0.0
    with mp.workdps(100):
        for k in range(count):
            sign, power = rng.choice((-1, 1)), 10.0 ** rng.uniform(-17, -1)
            if k % 4 == 0:
                x, y = 10.0 ** rng.uniform(-20, 17), 10.0 ** rng.uniform(-69, 17)
            elif k % 4 == 1:
                c = rng.random() ** rng.choice((1, 6, 20))
                c = rng.choice((c, 1.0 - c))
                x, y = c**1.5 * (1.0 + sign * power), (1.0 - c) ** 1.5
            elif k % 4 == 2:
                x, y = 1.0 + sign * power, 10.0 ** rng.uniform(-69, 0)
            else:
                x, y = 3.0 * rng.random(), 3.0 * rng.random()
            y = max(y, 1e-69)
            z, exact = mp.mpf(astroid(x, y)), exact_astroid(x, y)
            # xi = x z / (1 + z) and rho = z, both in units of varpi
            error = abs(x * z / (1 + z) - x * exact / (1 + exact)) / exact
            data = 1 + (1 + exact) * exact**2 / (exact**3 + mp.mpf(y) ** 2)
            most = max(most, float(error / data / UNIT))
    return {"problems": count, "largest_error": most}


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------


def lengths_test(rows: Any, count: int) -> dict[str, float]:
    """Compares the lengths of the first pairs with 45-digit arithmetic."""
    from wgs84_accuracy import Geodesic

    # The reference is not made for meridians
    rows = rows[np.isfinite(rows[:, 4]) & ((rows[:, 3] - rows[:, 1]) % 180.0 != 0.0)][:count]
    worst, largest_error = 0.0, 0.0
    with mp.workdps(45):
        for *pair, s12, bound in rows.tolist():
            exact = Geodesic.between(*pair)
            length = exact.curve.length(exact.end) - exact.curve.length(exact.start)
            error = float(abs(mp.mpf(s12) - length))
            worst = max(worst, error / (bound + METHOD * float(length)))
            largest_error = max(largest_error, error)
    return {"pairs": len(rows), "largest_error": largest_error, "largest_share_of_bound": worst}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="without the proof for all pairs")
    parser.add_argument("--audit", type=int, default=1_000_000, help="number of single pairs")
    parser.add_argument("--lengths", type=int, default=5_000, help="lengths in 45-digit arithmetic")
    args = parser.parse_args()
    math_source = (CORE / "simd" / "math.rs").read_text(encoding="utf-8")
    inverse_source = (CORE / "geodesic" / "inverse_samples.rs").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as folder:
        build = ["cargo", "build", "--release", "--manifest-path", str(PROGRAM)]
        subprocess.run([*build, "--target-dir", folder], check=True)
        program = Path(folder) / "release" / "rounding-bound"

        def run(*arguments: str) -> str:
            done = subprocess.run([program, *arguments], stdout=subprocess.PIPE, text=True)
            assert done.returncode == 0, done.stdout
            return done.stdout

        out: dict[str, Any] = {"approximations": approximations(math_source, inverse_source)}
        table, out["constants"] = constants(run, math_source)
        file = Path(folder) / "constants.txt"
        file.write_text(table + "\n", encoding="utf-8")
        for name, row in out["approximations"].items():
            print(f"{name:16s} {row['proved']:.3g} <= {row['declared']:.3g}", flush=True)
        print(out["constants"], flush=True)

        pairs = Path(folder) / "pairs.bin"
        out["audit"] = json.loads(run(str(file), "audit", str(args.audit), "1", str(pairs)))
        out["audit"]["lengths"] = lengths_test(np.fromfile(pairs).reshape(-1, 6), args.lengths)
        print(out["audit"], flush=True)
        out["start"] = start_test()
        print(out["start"], flush=True)
        if not args.quick:
            out["cover"] = json.loads(run(str(file), "cover"))
            print(json.dumps(out["cover"], indent=1), flush=True)
            out["processor"], out["rustc"] = processor(), first_line("rustc", "--version")
            largest_error, relative = out["cover"]["limits"]
            out["bound"] = largest_error + METHOD * LONGEST
            out["relative_bound"] = relative + METHOD
            assert out["bound"] < 8.5e-9
            assert out["relative_bound"] < 2.5e-15
            OUT_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
            print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
