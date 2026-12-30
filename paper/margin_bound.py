"""Proof of the margins with which binary32 finds crossings of geodesics and loxodromes.

The compiled engine finds the closest and the next crossing in single precision and evaluates both
curves once in double precision at this place (Section 6.3.11 of ``docs/derivation.md``). It accepts
the result only if no rounding error can have led to another crossing. For this it uses bounds of
these errors: the constants ``SHEET_ERROR``, ``VALUE_ERROR``, ``POLYNOMIAL_ERROR``, ``SERIES``,
``WIDTH``, ``ARC_ERROR``, ``COST_ERROR`` and ``PLACE_ERROR``, and for loxodromes close to a parallel
``TURN_ERROR``, ``FALL_ERROR``, ``CLOSE`` and ``LENGTH``. This script proves them for all lines that
the kernels accept and for all ellipsoids with a flattening of up to 1/290.

1. The Rust program ``functions`` in ``paper/margin_bound`` computes the largest errors of the
   arctangent, the logarithm, the exponential, the sine and the cosine in single precision from all
   of their arguments. The numbers in ``src/near.rs`` have to be larger.
2. The program ``margin-bound`` compiles the source of the kernels (``guess.rs`` and
   ``parallel_guess.rs``) with numbers that carry an interval of the exact value and bounds of their
   errors, and covers all lines with a few million boxes. Every operation adds its largest possible
   rounding error. Undecided comparisons are followed both ways.
3. In exact arithmetic the kernel leaves out small terms of the series for the ellipsoid. The script
   bounds them by their first term and a geometric series.
4. It adds everything up and compares the sums with the constants in the source.
5. It does the same for loxodromes close to a parallel, with the few sums that the boxes leave out.
6. Lists of segments pass a filter in single precision (``segment_filter.rs``). Its rounding errors
   are at most ``DISTANCE_ERROR`` times the differences of the coordinates and a weight that grows
   next to the poles. The script follows its formulas with bounds that are linear in these
   differences. The same margin decides on which side of a loxodrome the ends of a geodesic lie
   (``segment_guess.rs``).
7. As a test, the program computes the same errors for a million random lines in single and in
   double precision. All of them have to stay below the bounds. This run also checks that every
   constant of the kernel is the rounded value of the number for which it stands.

Run it with ``python paper/margin_bound.py``. It needs Rust, takes about three minutes on two cores,
and writes ``paper/margin_bound.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

PAPER_DIR = Path(__file__).resolve().parent
GEOMETRY = PAPER_DIR.parent / "rust" / "crates" / "dromic-core" / "src" / "geometry"
PROGRAM = PAPER_DIR / "margin_bound"
OUT_PATH = PAPER_DIR / "margin_bound.json"
FLATTENING = 1.0 / 290.0
U = 2.0**-24
"""Largest relative rounding error of an operation in single precision."""
SAFE = 1.0 + 1e-6
"""Factor for the rounding errors of this script itself."""
SMALL_SINE = 1.9
"""Error of the sine in units of ``U``, for each radian of its argument."""
LN_RATIO = 24.6
"""Relative error of ``ln((1 + v) / (1 - v))`` in units of ``U``."""


def program(name: str, *arguments: str) -> dict[str, Any]:
    """The JSON output of a program in ``paper/margin_bound``."""
    command = ["cargo", "run", "--release", "--quiet", "--bin", name, "--", *arguments]
    run = subprocess.run(command, cwd=PROGRAM, check=True, capture_output=True, text=True)
    output: dict[str, Any] = json.loads(run.stdout)
    return output


def constant(file: str, name: str) -> float:
    """A constant of the kernel, as a number in single precision."""
    text = (GEOMETRY / file).read_text(encoding="utf-8")
    found = re.search(rf"const {name}: f(?:32|64) = ([-\d_.e]+);", text)
    if found is None:
        raise ValueError(f"{name} is missing in {file}")
    return float(found.group(1).replace("_", ""))


def pair(file: str, name: str) -> tuple[float, float]:
    """The same for a constant that consists of two numbers."""
    text = (GEOMETRY / file).read_text(encoding="utf-8")
    number = r"([-\d_.e]+)"
    found = re.search(rf"const {name}: \[f(?:32|64); 2\] = \[{number}, {number}\];", text)
    if found is None:
        raise ValueError(f"{name} is missing in {file}")
    first, second = (float(x.replace("_", "")) for x in found.groups())
    return first, second


def tables() -> dict[str, list[float]]:
    """The errors of the elementary functions in ``src/near.rs``."""
    text = (PROGRAM / "src" / "near.rs").read_text(encoding="utf-8")
    found: dict[str, list[float]] = {}
    for name, numbers in re.findall(
        r"^const (LN|ATAN|EXP|EXP_BOTH|SINH|SIN|COS): (?:\[f64; \d+\]|f64) = \[?([^;\]]+)\]?;",
        text,
        re.MULTILINE,
    ):
        found[name] = [float(x) for x in numbers.replace("\n", " ").split(",") if x.strip()]
    return found


def check_functions() -> dict[str, Any]:
    """Step 1."""
    measured = program("functions")
    declared = tables()
    atan = measured["atan_unit"]
    if not (max(atan[:-3]) < declared["ATAN"][0] and max(atan) < declared["ATAN"][1]):
        raise AssertionError("arctangent")
    if len(measured["ln"]) != len(declared["LN"]):
        raise AssertionError("logarithm")
    for a, b in zip(measured["ln"], declared["LN"], strict=True):
        if not a < b:
            raise AssertionError("logarithm")
    for name, key in [("exp_up", "EXP"), ("exp_down", "EXP"), ("exp_both", "EXP_BOTH")]:
        if not measured[name] < declared[key][0]:
            raise AssertionError(name)
    for name, key in [("sinh_small", "SINH"), ("sin", "SIN"), ("cos", "COS")]:
        if not measured[name] < declared[key][0]:
            raise AssertionError(name)
    if not (max(measured["sin_small"], measured["sin"] / 0.785) < SMALL_SINE):
        raise AssertionError("small sine")
    if not measured["ln_ratio"] < LN_RATIO:
        raise AssertionError("logarithm of a ratio")
    return {
        "atan_unit": max(atan),
        "ln": max(measured["ln"]),
        **{k: v for k, v in measured.items() if not isinstance(v, list)},
    }


def series() -> dict[str, float]:
    """Step 3: what the simplified series leave out, for the largest flattening.

    With ``D = cos(beta)^2 = 1 - c0^2 sin(sigma)^2`` and ``w = sqrt(1 - e^2 D)`` the rates are

    - ``d(omega - lambda) / d(sigma) = s0 (1 - w) / D``,
    - ``d(psi) / d(beta) = w / cos(beta)``,
    - ``d(length) / d(sigma) = sqrt(1 + k^2 sin(sigma)^2)`` in polar radii.

    Here ``(1 - w) / D = e^2 / 2 + e^4 D / 8 + e^6 D^2 / 16 + ...``. All coefficients are positive,
    and each is less than ``e^2`` times the one before.
    """
    f = FLATTENING
    e2 = f * (2.0 - f)
    k2 = e2 / (1.0 - f) ** 2
    farthest = 2.5 * math.pi
    # A next crossing may lie many revolutions away
    away = farthest + constant("ahead.rs", "FARTHEST")
    rest = e2**3 / 16.0 / (1.0 - e2)
    # The kernel keeps the mean over a revolution. The periodic part of the term with D is
    # e^4 c0^2 s0 sin(2 sigma) / 32 at each place, and c0^2 s0 is at most 2 / sqrt(27)
    longitude = e2**2 / 32.0 * 2.0 / math.sqrt(27.0)
    # The integral of cos(beta)^5 is at most 8 / 15
    isometric = rest * 8.0 / 15.0
    # The term sin(4 sigma) k^4 / 256, and the next power, whose integral of sin(sigma)^6 is at most
    # 5 / 16 |sigma| + 1 / 3
    length = k2**2 / 256.0 + k2**3 / 16.0 * (0.3125 * farthest + 1.0 / 3.0)
    # sqrt(1 - e^2 D) = 1 - e^2 D / 2 - e^4 D^2 / 8 - ..., and the kernel uses the slope
    # e^2 / 2 (1 + 0.21 e^2). The difference D^2 / 8 - 0.105 D is largest at D = 0.42 or D = 1
    width = e2**2 * max(0.105**2 / 0.5, 0.125 - 0.105) + rest
    # The arc from the length by two steps of a series in k^2 / 4
    inverse = (k2 / 4.0) ** 3
    return {
        "longitude": longitude,
        "longitude_of_revolutions": rest * away,
        "isometric": isometric,
        "length": length,
        "w": width,
        "arc_of_length": length + inverse,
    }


def sums(found: dict[str, Any], left_out: dict[str, float]) -> dict[str, dict[str, float]]:
    """Step 4: the proved bounds next to the constants of the source."""
    ends, values, costs, given = (found[k] for k in ["ends", "values", "costs", "given"])
    tau = 2.0 * math.pi
    # Two longitudes and three isometric latitudes enter 2 pi K. The unit of the errors is larger
    # than 1 and than |tan(alpha_r)|
    turns = 2.0 * left_out["longitude"] + left_out["longitude_of_revolutions"]
    turns += 3.0 * left_out["isometric"]
    # The next crossing adds up to 16 revolutions, which change 2 pi K by less than 0.35, to the
    # value at the node, which is less than 5.2 units
    turns += 0.35 * 8.0 * U + 5.2 * U
    # `target` there: up to two revolutions, whose length in 2 pi K is rounded
    revolutions = 2.0 * 2.0 * (math.pi * 2.0 * U + 8.8e-8)
    lengths = 2.0 * left_out["length"]
    # The place in double precision is the arc in quarter turns and a rest, both in single precision
    quarters = 5.0 * 4.4e-8 + U
    bounds = {
        "SHEET_ERROR": ("guess.rs", ends["sheet"] + ends["other"] + turns / tau),
        "VALUE_ERROR": ("guess.rs", ends["vertex"] + values["value"] + turns + revolutions),
        "POLYNOMIAL_ERROR": ("guess.rs", 2.0 * values["polynomial"] + 2.0 * left_out["w"]),
        "ARC_ERROR": ("guess.rs", costs["arc"] + quarters),
        "COST_ERROR": ("guess.rs", max(ends["costs"], costs["cost"]) + lengths),
        "PLACE_ERROR": (
            "ahead.rs",
            given["place"] * given["part"] + (lengths + left_out["arc_of_length"]) / tau,
        ),
    }
    result = {}
    for name, (file, bound) in bounds.items():
        used = constant(file, name)
        result[name] = {"proved": bound * SAFE, "used": used}
    # At the given place the part without the place needs the series as well
    used = constant("guess.rs", "SHEET_ERROR")
    result["SHEET_ERROR at the given place"] = {
        "proved": (given["sheet"] * given["part"] + turns / tau) * SAFE,
        "used": used,
    }
    result["CERTAIN"] = {"proved": constant("ahead.rs", "CERTAIN"), "used": given["certain"]}
    result.update(taylor(values))
    missed = {name: x for name, x in result.items() if not x["proved"] <= x["used"]}
    if missed:
        raise AssertionError(f"not proved: {missed}")
    return result


def taylor(values: dict[str, float]) -> dict[str, dict[str, float]]:
    """The constants of Theorem 17: the rest of Taylor's series, and the slack of its condition."""
    f = FLATTENING
    e2 = f * (2.0 - f)
    # The poles of cot and csc: the nearest one is at least cos(beta) away, and the others at least
    # pi / 2, pi, 3 pi / 2, ...
    others = sum((2.0 / (j * math.pi)) ** 6 for j in range(1, 200)) + 1e-9
    # Steps of up to half the cosine of the latitude
    rest = (1.0 + others) / 6.0 / (1.0 - 0.5)
    width = 0.75 * e2 / (1.0 - f)
    value = constant("guess.rs", "VALUE_ERROR")
    # The smallest accepted `steep`, for each unit of (1 + |tan|) cos(beta), and its relative error
    least = math.sqrt(5.0 * value)
    relative = values["steep"] / least + 1.1e-6
    # The condition with exact numbers has to imply that the interval is short, on which the cosine
    # of the latitude changes by at most this part, and that the rate keeps half of its size there
    condition = 5.0 * (1.0 - 2.0 * relative - values["there"] - 20.0 * U)
    part = 2.0 * math.sqrt(0.0075 / condition)
    second = 4.0 * (1.0 + e2 / (1.0 - f)) / (1.0 - part) ** 2
    # The cost changes by at most 1 / (1 - f) for each radian
    factor = 2.0 / (1.0 - f) * (1.0 + relative + values["there"] + 20.0 * U)
    return {
        "SERIES": {"proved": rest * SAFE, "used": constant("guess.rs", "SERIES")},
        "WIDTH": {"proved": width * SAFE, "used": constant("guess.rs", "WIDTH")},
        "second derivative": {"proved": second, "used": condition},
        "factor of the error": {"proved": factor, "used": 2.05},
    }


def levels(found: dict[str, Any], left_out: dict[str, float]) -> dict[str, dict[str, float]]:
    """Step 5: the margins for loxodromes within 0.115 degrees of a parallel.

    In the notation of Theorem 19 the kernel solves ``G(y) = F(y) + side w Lambda(y) = T`` with
    ``u = |w| <= 1/500``. All longitudes are smaller than ``3 pi``.
    """
    file = "parallel_guess.rs"
    vertices, places = found["vertices"], found["levels"]
    f, tau = FLATTENING, 2.0 * math.pi
    e2 = f * (2.0 - f)
    steepest = 1.0 / 500.0
    # Rounding errors of the numbers 2 pi and pi / 2 themselves
    turn, quarter = (abs(float(np.float32(x)) - x) for x in (tau, tau / 4.0))
    # Largest longitude on the geodesic from the vertex, for tan(y / 2) <= 2 but only up to the
    # first crossings, whose isometric latitude below the vertex is at most 1.43 times its own
    farthest = math.acos(-0.43)

    # The longitude of a place on the parallel from the loxodrome's start, reduced to one turn: five
    # sums and three subtractions of 2 pi
    vertex = vertices["lon"] + left_out["longitude"]
    turned = vertex + vertices["shift"] + 3.0 * turn
    turned += U * (2.0 * (tau + farthest) + 2.0 * tau + 0.1)
    place = places["lon"] + left_out["longitude"]
    # T: three rounding errors for each unit of T, and those of the products with w
    target = turned + U * 2.0 * (tau + farthest)
    # The isometric latitude on the sphere at the exact place. Its hyperbolic sine loses most digits
    # where it is no longer computed from its own polynomial
    declared = tables()
    exp, sinh = declared["EXP"][0], declared["SINH"][0]
    growth = (exp + max(sinh, exp / math.tanh(0.34) + 1.0) + 1.0) * U
    square = vertices["open"] + 2.0 * vertices["k"] + 3.0 * U
    # e^(2 F) - 1 has this relative error, and F has at most the same one
    sphere = (growth + square) * (1.0 + 1e-4)
    # The part of the ellipsoid is at most e^2 F, and its series leaves out terms with e^6
    fall = sphere + places["rest"] + e2**3 / 8.0 / (1.0 - e2)
    # Rounding errors of the sums F - rest - T + w Lambda
    fall += 5.0 * U
    turns = target + place + U * 8.0 * farthest

    # The step from the residue: the rate of G keeps half of its size, and w >= 1 - f. Next to the
    # vertex the smallest rate that is accepted follows from the smallest residue
    ratio = 1.9 / constant(file, "COVERED")
    near = math.sqrt(ratio / (8.4 * constant(file, "TURN_ERROR")))
    rate = U + (places["sin"] + 2.0 * U) * (1.0 + near) * (1.0 + 1e-3)
    step = 2.0 / (1.0 - f) * (1.0 + 1e-5 + places["cos_sq"] + 5.0 * U + 2.0 * rate)

    # The mean radius of the parallels from two terms of a series in the isometric latitude `way`,
    # relative to the radius at the start: errors of the first two coefficients, and the third one
    way = steepest * (tau + farthest)
    radius = 0.13 * e2**2 * way + 0.172 * e2 * way**2 + 1.84 / 24.0 * way**3
    # Without the factor 1 / sin(alpha_r)
    radius = (radius + 0.5 * steepest**2) * (1.0 + 2.0 * way) + 10.0 * U
    # Errors of both lengths in polar radii, for each unit of their sum and in addition. The length
    # of a revolution and the sums for the next one come on top
    lengths = places["length"] + 2.0 * left_out["length"]
    # For parallels a smaller sin(alpha_0) than SMALLEST is replaced, which moves both longitudes
    replaced = constant(file, "SMALLEST") / constant("parallels.rs", "OBLIQUE")
    lengths += 1.0035 * (turned + place + 2.0 * replaced + 12.0 * U)
    lengths = max(lengths, radius)
    other = vertices["revolution"] + left_out["length"] + 6.0 * U * tau * 1.0035

    # The number T that belongs to no crossing: u^2 / c0 (v asin(v) - 1 + sqrt(1 - v^2)) / v^2 with
    # v = u / ((1 - f) c0), which grows with v, and u <= 0.57 c0
    v = 0.57 / (1.0 - f)
    low = (v * math.asin(v) - 1.0 + math.sqrt(1.0 - v * v)) / v**2 / (1.0 - f)
    close, bend = pair(file, "CLOSE")
    # Counted turns: the errors of the longitude, and those of double precision
    counted = turned + 3.0 * turn + 20.0 * U + 4.0 * 1.2e-16 * constant("parallels.rs", "MOST")
    counted += 4e-15 / constant("parallels.rs", "FLATTEST")
    # Two arcs up to a parallel, and the sums with them
    arcs = 2.0 * vertices["arc"] + 2.0 * left_out["arc_of_length"] + 2.0 * quarter
    arcs += 40.0 * U + 2.0 * turn
    bounds = {
        "level_fall": (sphere, constant(file, "FALL_ERROR")),
        "TURN_ERROR": (turns, constant(file, "TURN_ERROR")),
        "FALL_ERROR": (fall, constant(file, "FALL_ERROR")),
        "factor of the step": (step, 2.1),
        "COST_ERROR for parallels": (lengths + other, constant(file, "COST_ERROR")),
        "CLOSE next to 0": (max(turns + 8.0 * U * tau, counted) / tau, close),
        "CLOSE for a missing crossing": (low / tau * (1.0 + 1e-6), bend),
        "ARC_ERROR for parallels": (2.0 * arcs, constant(file, "ARC_ERROR")),
        "LENGTH": (4.0 * other + 2.0 * lengths, constant(file, "LENGTH")),
    }
    result = {k: {"proved": x * SAFE, "used": used} for k, (x, used) in bounds.items()}
    missed = {name: x for name, x in result.items() if not x["proved"] <= x["used"]}
    if missed:
        raise AssertionError(f"not proved: {missed}")
    return result


# ---------------------------------------------------------------------------
# The filter for pairs of segments
# ---------------------------------------------------------------------------

Vector = NDArray[np.float64]
DIFFERENCES = ["climb_1", "climb_2", "climb_11", "lon_1", "lon_2", "between"]


@dataclass
class Linear:
    """A number of the filter with bounds of its size and of its error in units of ``U``.

    Both are at most a constant, and at most a linear function of the sizes of the differences
    between the coordinates of the end points. ``None`` stands for a missing linear bound.
    """

    most: float
    error: float
    part: Vector | None = None
    error_part: Vector | None = None

    def rounded(self) -> Linear:
        """The rounding error of the operation that gives this number."""
        parts = None
        if self.part is not None and self.error_part is not None:
            parts = self.error_part + self.part
        return Linear(self.most, self.error + self.most, self.part, parts)

    def below(self, most: float) -> Linear:
        """The same number with a bound that is known otherwise."""
        return Linear(min(self.most, most), self.error, self.part, self.error_part)

    def times(self, factor: float) -> Linear:
        """An exact product with a power of 2."""
        parts = [None if x is None else factor * x for x in (self.part, self.error_part)]
        return Linear(factor * self.most, factor * self.error, *parts)


def smaller(a: Vector | None, b: Vector | None) -> Vector | None:
    """The linear bound with the smaller coefficients."""
    if a is None or b is None:
        return b if a is None else a
    return a if float(np.max(a)) <= float(np.max(b)) else b


def scaled(x: Vector | None, factor: float) -> Vector | None:
    """A multiple of a linear bound."""
    return None if x is None else factor * x


def plus(a: Vector | None, b: Vector | None) -> Vector | None:
    """The sum of two linear bounds."""
    return None if a is None or b is None else a + b


def exact_product(a: Linear, b: Linear) -> Linear:
    """The product without the rounding error of the operation itself."""
    part = smaller(scaled(a.part, b.most), scaled(b.part, a.most))
    first = smaller(scaled(a.part, b.error), scaled(b.error_part, a.most))
    second = smaller(scaled(b.part, a.error), scaled(a.error_part, b.most))
    error = a.most * b.error + b.most * a.error
    return Linear(a.most * b.most, error, part, plus(first, second))


def fused(a: Linear, b: Linear, c: Linear) -> Linear:
    """``a b + c`` or ``a b - c``, rounded once."""
    x = exact_product(a, b)
    total = Linear(
        x.most + c.most, x.error + c.error, plus(x.part, c.part), plus(x.error_part, c.error_part)
    )
    return total.rounded()


Angle = tuple[Linear, Linear]


def sine_and_cosine(x: Linear) -> Angle:
    """Sine and cosine of an angle of up to 6.4."""
    parts = None
    if x.part is not None and x.error_part is not None:
        parts = x.error_part + SMALL_SINE * x.part
    return (
        Linear(min(1.0, x.most), x.error + 1.48, x.part, parts),
        Linear(1.0, x.error + 1.63),
    )


def angle_sum(a: Angle, b: Angle) -> Angle:
    """``sum`` in ``segment_filter.rs``."""
    sine = fused(a[0], b[1], exact_product(a[1], b[0]).rounded())
    cosine = fused(a[1], b[1], exact_product(a[0], b[0]).rounded())
    return sine.below(1.0), cosine.below(1.0)


def direction(start: Angle, end: Angle, climb: Angle, half_lon: Angle) -> tuple[Vector, Vector]:
    """Errors of both components of ``direction`` in ``segment_filter.rs``."""
    versine = exact_product(half_lon[0].times(2.0), half_lon[0]).rounded().below(2.0)
    sine = exact_product(half_lon[0].times(2.0), half_lon[1]).rounded().below(1.0)
    east = exact_product(end[1], sine).rounded()
    north = fused(exact_product(start[0], end[1]).rounded(), versine, climb[0])
    if east.error_part is None or north.error_part is None:
        raise AssertionError("no linear bound")
    return east.error_part, north.error_part


def end_points() -> dict[str, Angle]:
    """The latitudes of the filter and their differences (``Latitudes::new``)."""
    unit = np.eye(len(DIFFERENCES))

    def difference(name: str, most: float) -> Linear:
        one = unit[DIFFERENCES.index(name)]
        return Linear(most, most, one, one)

    quarter = 0.5 * math.pi
    x = {
        "start": sine_and_cosine(Linear(quarter, quarter)),
        "climb_1": sine_and_cosine(difference("climb_1", math.pi)),
        "climb_2": sine_and_cosine(difference("climb_2", math.pi)),
        "climb_11": sine_and_cosine(difference("climb_11", math.pi)),
        "half_1": sine_and_cosine(difference("lon_1", 3.13).times(0.5)),
        "half_2": sine_and_cosine(difference("lon_2", 3.13).times(0.5)),
        "half": sine_and_cosine(difference("between", 6.27).times(0.5)),
    }
    x["p1"] = angle_sum(x["start"], x["climb_11"])
    x["p2"] = angle_sum(x["p1"], x["climb_1"])
    x["q1"] = x["start"]
    x["q2"] = angle_sum(x["start"], x["climb_2"])
    return x


def geodesic_filter(margin: float) -> float:
    """The largest error of a distance from a great circle, divided by its margin.

    The margin is ``margin * U * (1 + 1 / least)`` for each unit of the sum of all differences,
    where ``least`` is the smallest cosine of the latitudes. With the arc ``sigma`` of a segment and
    its differences ``climb`` and ``lon``, ``2 sin(sigma / 2) >= 2 / pi hypot(climb, least lon)``.
    For ``sigma`` up to a quarter turn this gives ``sin(sigma) >= 0.45 max(climb, least lon)``.
    Beyond it ``sin(sigma) >= 0.526``, because the filter requires ``1 + cos(sigma) >= 0.15``.
    """
    x = end_points()
    along = [
        (direction(x["p1"], x["p2"], x["climb_1"], x["half_1"]), "climb_1", "lon_1"),
        (direction(x["q1"], x["q2"], x["climb_2"], x["half_2"]), "climb_2", "lon_2"),
    ]
    first = angle_sum(x["climb_2"], x["climb_11"]), angle_sum(x["half"], x["half_2"])
    second = angle_sum(x["climb_11"], x["climb_1"]), angle_sum(x["half_1"], x["half"])
    others = [
        [
            direction(x["p1"], x["q1"], x["climb_11"], x["half"]),
            direction(x["p1"], x["q2"], *first),
        ],
        [
            direction(x["q1"], x["p1"], x["climb_11"], x["half"]),
            direction(x["q1"], x["p2"], *second),
        ],
    ]
    worst = 0.0
    for ((east, north), climb, lon), points in zip(along, others, strict=True):
        size = np.hypot(east, north)
        by_climb, by_lon = (float(size[DIFFERENCES.index(name)]) for name in (climb, lon))
        point = max(math.hypot(float(np.max(a)), float(np.max(b))) for a, b in points)
        # Two units for the rounding of the cross product and one for the length of the direction.
        # The errors of 1 - cos(sigma) matter only through the curvature. Above an arc of 2.5
        # degrees they are below the slack of CURVATURE, and below it they take less than 5 units
        rest = point + 3.0 + 5.0
        near, per_least = (by_climb / 0.45 + rest, by_lon / 0.45)
        far = (math.pi * by_climb + 3.13 * by_lon) / 0.526 / (0.5 * math.pi) + rest
        worst = max(worst, (near + per_least) / (2.0 * margin), per_least / margin)
        worst = max(worst, far / (2.0 * margin))
    return worst


def loxodrome_filter(margin: float) -> float:
    """The same for the distance from a loxodrome on the Mercator map.

    Let two points have the isometric latitudes ``psi_1`` and ``psi_2`` on the sphere, with the
    difference ``Delta``, and let ``d`` be the difference of the latitudes. The filter computes
    ``Delta = 2 artanh(t)`` with ``t = sin(d) / (cos_1 + cos_2)``. The relative error of ``Delta``
    is the one of ``t`` times ``sinh(Delta) / Delta``. Boxes of ``psi_1`` and ``psi_2`` cover all
    latitudes up to 89.9 degrees with differences of up to 150 degrees.
    """
    x = end_points()
    cosines = x["p1"][1].error + x["p2"][1].error + 2.0
    highest = math.asinh(math.tan(math.radians(89.91)))
    width = 0.02
    ends = np.arange(-highest, highest + width, width)
    low, high = np.meshgrid(ends, ends)
    # The first latitude is the smaller one. Both boxes reach `width` upward
    use = high >= low
    apart = np.where(use, high - low, 0.0)
    farthest = apart + width
    nearest = np.maximum(apart - width, 0.0)

    def latitude(psi: Vector) -> Vector:
        return np.arcsin(np.tanh(psi))

    climb = latitude(high + width) - latitude(low)
    use &= latitude(high) - latitude(low + width) <= math.radians(150.0)
    climb = np.minimum(np.maximum(climb, 1e-9), math.radians(150.0))
    away = np.maximum(np.abs(low), np.abs(low + width))
    away_2 = np.maximum(np.abs(high), np.abs(high + width))
    close = np.where(low * (low + width) < 0.0, 0.0, np.minimum(abs(low), abs(low + width)))
    close_2 = np.where(high * (high + width) < 0.0, 0.0, np.minimum(abs(high), abs(high + width)))
    total = 1.0 / np.cosh(away) + 1.0 / np.cosh(away_2)
    least = np.minimum(1.0 / np.cosh(close), 1.0 / np.cosh(close_2))
    # Errors of sin(d), of the sum of the cosines, and of the division
    sine = (1.0 + SMALL_SINE) * climb / np.sin(climb) + 1.0
    relative = (sine + cosines / total) * np.sinh(farthest) / farthest + LN_RATIO
    # The part of the ellipsoid, at most e^2 times the difference of the sines of the latitudes
    e2 = FLATTENING * (2.0 - FLATTENING)
    ellipsoid = sine + cosines / total + (climb + 1.63) / (1.0 + np.cos(climb)) + 5.0
    # The series leaves out terms with e^6 and higher powers
    left_out = e2**3 / (1.0 - e2) / U
    relative = (relative + e2 * ellipsoid + left_out) / (1.0 - e2) + 1.0
    # Two sums of two differences, the products and the difference of a cross product
    needed = 2.0 * relative + 4.0
    # `strain` is 0.2 t / (1 - t) = 0.1 (exp(Delta) - 1) with a relative error of less than 3 %
    given = margin * (1.0 + 1.0 / least + 0.1 * (np.exp(nearest) - 1.0) * 0.97)
    return float(np.max(np.where(use, needed / given, 0.0)))


def filters() -> dict[str, dict[str, float]]:
    """Step 6: the margins of the filters, and the curvature of the images on the sphere."""
    file = "segment_filter.rs"
    used = constant(file, "DISTANCE_ERROR")
    margin = used / U * (1.0 - 0.01)
    e2 = FLATTENING * (2.0 - FLATTENING)
    # The distance of the image of a loxodrome from a great circle is the product of its curvature
    # with 1 / cos(l / 2) - 1 <= l^2 / 8 / (1 - 5 l^2 / 48). The cosine of the latitude has its
    # largest relative error at 89.9 degrees. It enters the tangent once and the square of the
    # length l twice, and l itself is known up to one part in 10,000
    ends = end_points()
    cosine = max(ends[name][1].error for name in ["p1", "p2", "q1", "q2"]) * U
    relative = 1.0 + 3.0 * cosine / math.cos(math.radians(89.91)) + 2.1e-4 + 20.0 * U
    bulge, bend = pair(file, "BULGE")
    result = {
        "DISTANCE_ERROR for geodesics": {"proved": geodesic_filter(margin) * used, "used": used},
        "DISTANCE_ERROR for loxodromes": {"proved": loxodrome_filter(margin) * used, "used": used},
        "CURVATURE": {"proved": 0.5 * e2 / (1.0 - e2), "used": constant(file, "CURVATURE")},
        "TILT": {
            "proved": e2 / (1.0 - e2) * 2.0 / math.sqrt(27.0) * relative,
            "used": constant(file, "TILT"),
        },
        "BULGE": {"proved": relative / 8.0, "used": bulge},
        "BULGE of the denominator": {"proved": 5.0 / 48.0 * relative, "used": bend},
    }
    missed = {name: x for name, x in result.items() if not x["proved"] <= x["used"]}
    if missed:
        raise AssertionError(f"not proved: {missed}")
    return result


def check_samples(
    found: dict[str, Any], bounds: dict[str, dict[str, float]], count: int
) -> dict[str, Any]:
    """Step 7: no error of a random line exceeds its bound."""
    samples = program("margin-bound", str(count))
    ends, values, costs = found["ends"], found["values"], found["costs"]
    vertices, places = found["vertices"], found["levels"]
    limits = {
        "turns": ends["turns"],
        "costs": ends["costs"],
        "x_1": ends["x_1"],
        "s_1": ends["s_1"],
        "m_r": ends["m_r"],
        "vertex": ends["vertex"],
        "value": values["value"],
        "polynomial": 2.0 * values["polynomial"],
        "steep": values["steep"],
        "arc": costs["arc"],
        "cost": costs["cost"],
        "given": 1.0,
        "level_to_vertex": vertices["arc"],
        "level_lon_v": vertices["lon"],
        "level_shift": vertices["shift"],
        "level_revolution": vertices["revolution"],
        "level_fall": bounds["level_fall"]["proved"],
        "level_arc": places["arc"],
        "level_lon": places["lon"],
        "level_cos_sq": places["cos_sq"],
        "level_rest": places["rest"],
        "level_length": places["length"],
    }
    for name in ["samples_wgs84", "samples_flattest"]:
        for key, limit in limits.items():
            if not samples[name][key] <= limit:
                raise AssertionError(f"{key} of a random line: {samples[name][key]} > {limit}")
    return samples


def main() -> None:
    """Run all steps and write the result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lines", type=int, default=1_000_000, help="number of random lines")
    lines = parser.parse_args().lines
    functions = check_functions()
    print("functions:", functions)
    covers = program("margin-bound")
    print("covers:", json.dumps(covers, indent=1))
    left_out = series()
    print("left out by the series:", left_out)
    bounds = {**sums(covers, left_out), **levels(covers, left_out), **filters()}
    for name, x in bounds.items():
        print(f"{name}: {x['proved']:.4g} <= {x['used']:.4g}")
    samples = check_samples(covers, bounds, lines)
    result = {
        "functions": functions,
        "covers": covers,
        "series": left_out,
        "bounds": bounds,
        "samples": samples,
    }
    OUT_PATH.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
