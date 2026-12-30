"""Numerical tests of the theorems that turn error bounds into decisions.

A proof assistant has verified these theorems (``paper/formal``), and this script tests them in
another way. It draws random curves, many of them close to the worst cases, and compares both sides
of each statement. It uses only the formulas of the paper and never calls the solver:

- ``exceptions``: Theorem 4(c), the position opposite to the start,
- ``guess``: Theorem 7, the error of a guess,
- ``decision``: Theorem 9 together with Theorem 4(c), with artificial errors of ``K`` and ``J``,
- ``segments``: Theorem 14, a geodesic segment next to a loxodrome,
- ``parallels``: Theorem 15, loxodromes close to a parallel,
- ``steps``: Theorem 16, accepted steps, in 60-digit arithmetic,
- ``following``: Theorem 17, the next crossing, with artificial errors of ``K``,
- ``double``: the effect of double precision on ``K`` and ``J`` (Appendix C.6).

Every number that it prints is the largest quotient of both sides of an inequality, which must not
exceed 1, or a count of wrong decisions, which must be 0. Run it from the folder of the repository::

    python paper/theorem_tests.py

It takes a few minutes and writes ``paper/theorem_tests.json``. ``--size`` multiplies the number of
curves.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

OUT_PATH = Path(__file__).resolve().parent / "theorem_tests.json"
SEED = 20261229
F = 1.0 / 290.0
"""The largest flattening of the theorems. Lengths are in units of the equatorial radius."""
PI = np.pi
Array = NDArray[Any]


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------


def gauss(count: int, kind: type) -> tuple[Array, Array]:
    """Nodes and weights on the interval from 0 to 1 in the given precision."""
    x = np.polynomial.legendre.leggauss(count)[0].astype(kind)
    one = kind(1)
    for _ in range(3):
        p, q = np.ones_like(x), x
        for j in range(2, count + 1):
            p, q = q, ((2 * j - 1) * x * q - (j - 1) * p) / j
        slope = count * (x * q - p) / (x * x - one)
        x = x - q / slope
    return (one + x) / 2, one / ((one - x * x) * slope * slope)


class Curves:
    """Geodesics with ``sin(alpha_0) = s0`` and loxodromes with ``tan(alpha_r) = slope``.

    Arcs count from the point at which the geodesic crosses the equator northward. The geodesic
    starts at ``x_1``, and the loxodrome at the reduced latitude ``beta_r``. ``shift`` is added to
    ``K``.
    """

    def __init__(
        self,
        s0: Array,
        slope: Array,
        x_1: Array,
        beta_r: Array,
        shift: Array,
        c0: Array | None = None,
    ) -> None:
        self.kind = s0.dtype.type
        self.e2 = self.kind(F) * (2 - self.kind(F))
        self.s0, self.slope, self.x_1, self.beta_r, self.shift = s0, slope, x_1, beta_r, shift
        self.c0 = np.sqrt((1 - s0) * (1 + s0)) if c0 is None else c0
        self.pi = self.kind(4) * np.arctan(self.kind(1))
        self.nodes = gauss(20, self.kind)
        self.stretch = np.sqrt(1 + slope * slope)
        self.m_r = self.meridian(beta_r)
        half = self.integrals(np.full_like(s0, self.pi / 2))
        self.quarter_twist, self.quarter_length = half[0], half[2]
        self.gamma = 2 * self.quarter_twist / self.pi
        self.length = 4 * self.quarter_length
        self.psi_r = self.isometric(beta_r)
        self.lon_1, _, self.s_1 = self.position(x_1)

    def integrals(self, x: Array) -> tuple[Array, Array, Array]:
        """Ellipsoidal parts of the longitude and of the isometric latitude, and the length."""
        t, weight = self.nodes
        arc = x[..., None] * t
        sin = np.sin(arc)
        cos_sq = 1 - (self.c0[..., None] * sin) ** 2
        w = np.sqrt(1 - self.e2 * cos_sq)
        part = self.e2 / (1 + w)
        return (
            self.s0 * x * (part * weight).sum(-1),
            self.c0 * x * (part * np.cos(arc) * weight).sum(-1),
            x * (w * weight).sum(-1),
        )

    def meridian(self, beta: Array) -> Array:
        t, weight = self.nodes
        cos = np.cos(beta[..., None] * t)
        total: Array = beta * (np.sqrt(1 - self.e2 * cos * cos) * weight).sum(-1)
        return total

    def isometric(self, beta: Array) -> Array:
        t, weight = self.nodes
        cos = np.cos(beta[..., None] * t)
        part = self.e2 * cos / (1 + np.sqrt(1 - self.e2 * cos * cos))
        value: Array = np.arcsinh(np.tan(beta)) - beta * (part * weight).sum(-1)
        return value

    def position(self, x: Array) -> tuple[Array, Array, Array]:
        """Longitude, reduced latitude, and length at an arc, from the crossing of the equator."""
        q = np.round(x / self.pi)
        rest = x - q * self.pi
        twist, _, length = self.integrals(rest)
        lon = np.arctan2(self.s0 * np.sin(rest), np.cos(rest)) + q * self.pi
        lon = lon - twist - 2 * q * self.quarter_twist
        beta = np.arcsin(self.c0 * np.sin(rest)) * np.where(q % 2 == 0, 1, -1)
        return lon, beta, length + 2 * q * self.quarter_length

    def turns(self, x: Array) -> Array:
        """The sheet coordinate ``K``."""
        q = np.round(x / self.pi)
        rest = x - q * self.pi
        twist, bend, _ = self.integrals(rest)
        lon = np.arctan2(self.s0 * np.sin(rest), np.cos(rest)) + q * self.pi
        lon = lon - twist - 2 * q * self.quarter_twist
        psi = (np.arctanh(self.c0 * np.sin(rest)) - bend) * np.where(q % 2 == 0, 1, -1)
        value: Array = (lon - self.lon_1 - self.slope * (psi - self.psi_r)) / (2 * self.pi)
        return value + self.shift

    def cost(self, x: Array) -> Array:
        """The sum ``J`` of both lengths."""
        _, beta, length = self.position(x)
        way = np.abs(self.meridian(beta) - self.m_r) * self.stretch
        value: Array = np.abs(length - self.s_1) + way
        return value

    def critical(self) -> tuple[Array, Array]:
        """The arc of the critical points, and whether they exist."""
        cos = self.s0 / (self.c0 * np.abs(self.slope))
        return np.arccos(np.minimum(cos, 1)), cos < 1

    def divisions(self) -> tuple[Array, Array]:
        """The positions between which ``K`` and ``J`` are monotone, sorted, over three revolutions
        around the start, and whether ``K`` turns there."""
        x_c, turning = self.critical()
        sin = np.sin(self.beta_r) / self.c0
        level = np.where(np.abs(sin) < 1, np.arcsin(np.clip(sin, -1, 1)), np.nan)
        x_c = np.where(turning, x_c, np.nan)
        rows, kinds = [], []
        # K turns where cos(x) and the slope have the same sign
        same = self.slope > 0
        base = [(x_c, same), (-x_c, same), (PI - x_c, ~same), (PI + x_c, ~same)]
        for x, turns in [*base, (level, None), (PI - level, None)]:
            for j in range(-2, 4):
                rows.append(x + 2 * PI * j)
                kinds.append(np.zeros(len(x), dtype=bool) if turns is None else turns)
        for j in range(-3, 4):
            rows.append(self.x_1 + PI * j)
            kinds.append(np.zeros(len(self.x_1), dtype=bool))
        x, turns = np.array(rows), np.array(kinds)
        x = np.where(np.abs(x - self.x_1) <= 3 * PI * (1 + 1e-15), x, np.nan)
        order = np.argsort(x, axis=0)
        return np.take_along_axis(x, order, 0), np.take_along_axis(turns, order, 0)

    def solve(self, low: Array, high: Array, sheet: Array) -> Array:
        """The position at which ``K`` is ``sheet`` between two positions, by bisection."""
        falls = self.turns(low) > self.turns(high)
        for _ in range(52):
            middle = 0.5 * (low + high)
            before = (self.turns(middle) < sheet) != falls
            low, high = np.where(before, middle, low), np.where(before, high, middle)
        return 0.5 * (low + high)

    def pick(self, index: Array) -> Curves:
        rows = (self.s0, self.slope, self.x_1, self.beta_r, self.shift)
        return Curves(*(row[index] for row in rows))


class Draw:
    """Columns of ``n`` random numbers."""

    def __init__(self, rng: np.random.Generator, n: int) -> None:
        self.rng, self.n = rng, n

    def uniform(self, low: float, high: float) -> Array:
        return self.rng.uniform(low, high, self.n)

    def log(self, low: float, high: float) -> Array:
        """Powers of ten with exponents between two numbers."""
        value: Array = 10.0 ** self.rng.uniform(low, high, self.n)
        return value

    def sign(self) -> Array:
        return self.rng.choice(np.array([-1.0, 1.0]), self.n)

    def error(self, size: Array) -> Array:
        """An error with the largest possible size, or none."""
        value: Array = size * self.rng.choice(np.array([-1.0, 0.0, 1.0]), self.n)
        return value

    def mix(self, share: float, some: Array, others: Array) -> Array:
        """Takes the given share from the first column and the others from the second one."""
        return np.where(self.rng.random(self.n) < share, some, others)


def curves(draw: Draw, steepest: float = 500.0) -> Curves:
    """Random curves, many of them with a slow ``K`` or a start at a special position."""
    n = draw.n
    alpha = draw.mix(0.5, draw.uniform(0.002, PI / 2 - 0.002), draw.log(-2.7, 0.19))
    alpha = draw.mix(0.3, PI / 2 - 0.9 * alpha, alpha)
    # Almost the same bearing where the geodesic crosses the equator
    similar = np.tan(alpha) * (1 + draw.sign() * draw.log(-5, -0.5))
    slope = draw.mix(0.4, similar, draw.log(-2.5, np.log10(steepest)))
    slope = np.minimum(slope, steepest) * draw.sign()
    x_c = np.arccos(np.minimum(np.abs(np.tan(alpha) / slope), 1))
    special = np.array([np.zeros(n), np.full(n, PI / 2), x_c, PI - x_c])
    special = special[draw.rng.integers(4, size=n), range(n)]
    special = special * draw.sign() + draw.sign() * draw.log(-6, -0.5)
    x_1 = draw.mix(0.5, draw.uniform(-PI, PI), special)
    near = np.arcsin(np.cos(alpha) * np.sin(x_1)) + draw.sign() * draw.log(-6, -0.5)
    beta_r = np.arcsin(draw.uniform(-0.9999, 0.9999))
    beta_r = draw.mix(0.4, np.clip(near, -1.55, 1.55), beta_r)
    return Curves(np.sin(alpha), slope, x_1, beta_r, draw.uniform(-0.5, 0.5))


def slowest_arc(change: Array, s0: Array, p: Array) -> Array:
    """The longest arc on which ``2 pi K`` changes by ``change`` in one direction (Theorem 8)."""
    steady = np.where(s0 > p, change / ((1 - F) * np.maximum(s0 - p, 1e-300)), np.inf)
    arc: Array = np.minimum(np.minimum(np.cbrt(28 * change / p), steady), PI)
    return arc


# ---------------------------------------------------------------------------
# Theorem 4(c)
# ---------------------------------------------------------------------------


def exceptions(rng: np.random.Generator, n: int) -> dict[str, float]:
    """Pairs of positions behind the opposite one, one of which hides the other one.

    ``K`` differs by ``gamma`` between them. For each distance of the nearer one from the opposite
    position the function looks whether the crossing beyond half a revolution can be the closer one.
    """
    grid = np.concatenate([[0.0], np.exp(np.linspace(np.log(1e-9), np.log(0.95), 5000))])
    steps = np.diff(grid)

    def sums(rate: Array) -> Array:
        return np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * steps)])

    e2 = F * (2 - F)
    worst = {"distance of K": 0.0, "fall of J": 0.0, "arc between both": 0.0}
    found = 0
    for _ in range(n):
        alpha = rng.uniform(0.001, PI / 2 - 0.001)
        if rng.random() < 0.3:
            alpha = 10.0 ** rng.uniform(-4.0, 0.0)
        slope = 10.0 ** rng.uniform(-3.0, np.log10(500.0))
        if rng.random() < 0.3:
            slope = min(np.tan(alpha) * (1 + 10.0 ** rng.uniform(-5.0, 0.0)), 500.0)
        s0, c0 = np.sin(alpha), np.cos(alpha)
        cos = s0 / (c0 * slope)
        x = rng.uniform(-PI, PI)
        if rng.random() < 0.3:
            x = PI / 2 + rng.normal() * 0.03 * rng.choice([1.0, s0])
        elif cos < 1 and rng.random() < 0.5:
            x = rng.choice([-1, 1]) * np.arccos(cos) + rng.normal() * 10.0 ** rng.uniform(-4, -1)
        x += PI * rng.integers(2)
        t = (np.arange(200) + 0.5) * PI / 200
        gamma = s0 * np.mean(e2 / (1 + np.sqrt(1 - e2 * (1 - (c0 * np.sin(t)) ** 2))))
        cosine = np.cos(x + grid)
        cos_sq = s0 * s0 + (c0 * cosine) ** 2
        w = np.sqrt(1 - e2 * cos_sq)
        rate = w * (s0 - slope * c0 * cosine) / cos_sq
        way = w * c0 * cosine / np.sqrt(cos_sq) * np.sqrt(1 + slope * slope)
        turns, total, climb, length = sums(rate), sums(np.abs(rate)), sums(way), sums(w)
        r = abs(way[0]) / w[0]
        nu = max(1.0, 0.55 * (1 + r) + 0.0016 * slope)
        target = total + 2 * PI * gamma
        inside = target < total[-1]
        far = np.interp(target[inside], total, grid)
        near = [row[inside] for row in (turns, climb, length, total)]
        ends = [np.interp(far, grid, row) for row in (turns, climb, length)]
        steady = np.abs(np.abs(ends[0] - near[0]) - 2 * PI * gamma) < 1e-4 * gamma
        hides = steady & (near[2] + ends[2] < np.abs(ends[1] - near[1]))
        if not hides.any():
            continue
        found += 1
        scale = 2 * PI * gamma * nu
        fall = np.maximum(np.abs(ends[1]) - ends[2], np.abs(near[1]) - near[2])[hides].max()
        for name, value in (
            ("distance of K", near[3][hides].max() / scale),
            ("fall of J", fall / (scale + 2 * PI * gamma)),
            ("arc between both", (far - grid[inside])[hides].max() / 0.85),
        ):
            worst[name] = max(worst[name], float(value))
    return {"geometries": found, **worst}


# ---------------------------------------------------------------------------
# Theorem 7
# ---------------------------------------------------------------------------


def guess(rng: np.random.Generator, n: int) -> dict[str, float]:
    """The rest of the Taylor polynomial, and the change of ``H`` around a guess."""
    draw = Draw(rng, n)
    alpha = draw.mix(0.5, draw.uniform(1e-3, PI / 2 - 1e-3), draw.log(-4, 0))
    s0, c0 = np.sin(alpha), np.cos(alpha)
    chi = draw.mix(0.5, draw.uniform(0, PI / 2), draw.log(-5, 0)) * draw.sign()
    slope = draw.mix(0.3, np.zeros(n), draw.log(-2, 3))
    e2 = F * (2 - F)
    t, weight = gauss(40, np.float64)

    def squared(x: Array) -> Array:
        value: Array = s0[:, None] ** 2 + (c0[:, None] * np.sin(x)) ** 2
        return value

    def rate(x: Array) -> Array:
        d = squared(x)
        top = s0[:, None] - (slope * c0)[:, None] * np.sin(x)
        value: Array = np.sqrt(1 - e2 * d) * top / d
        return value

    # Taylor coefficients of E from those of its numerator and its denominator
    sin, cos = np.sin(chi), np.cos(chi)
    factorial = [1, 1, 2, 6, 24, 120]
    sines = [(sin, cos, -sin, -cos)[j % 4] / factorial[j] for j in range(6)]
    top = [s0 * (j == 0) - slope * c0 * sines[j] for j in range(6)]
    square = [c0**2 * sum(sines[i] * sines[j - i] for i in range(j + 1)) for j in range(6)]
    square[0] = square[0] + s0**2
    terms: list[Array] = []
    for j in range(6):
        rest = sum((terms[i] * square[j - i] for i in range(j)), np.zeros(n))
        terms.append((top[j] - rest) / square[0])
    d_0 = square[0]
    step = 0.5 * np.sqrt(d_0) * draw.mix(0.5, np.ones(n), draw.log(-2, 0)) * draw.sign()
    exact = (rate(chi[:, None] + step[:, None] * t) * weight).sum(1) * step
    polynomial = sum(terms[j] * step ** (j + 1) / (j + 1) for j in range(5))
    left = np.abs(exact - np.sqrt(1 - e2 * d_0) * polynomial)
    right = (1 + slope) * (0.36 * (np.abs(step) / np.sqrt(d_0)) ** 6 + 0.0052 * step**2)
    first = (left / right)[right > 1e-13 * (1 + slope)].max()
    # Part (b), with equality in one of the two conditions
    h_1 = rate(chi[:, None])[:, 0]
    eta = np.minimum(d_0 * h_1**2 / (4.8 * (1 + slope)), 0.0075 * (1 + slope))
    good = eta > 1e-12
    reach = 2 * eta / np.maximum(np.abs(h_1), 1e-300)
    changes = []
    for side in (-1.0, 1.0):
        values = rate(chi[:, None] + side * reach[:, None] * t)
        changes.append(np.abs((values * weight).sum(1)) * reach)
        if np.any((values * h_1[:, None])[good] <= 0):
            changes.append(np.zeros(n))
    second = max(float((eta / np.maximum(change, 1e-300))[good].max()) for change in changes)
    return {"rest of the polynomial": float(first), "eta over the change of H": second}


# ---------------------------------------------------------------------------
# Theorems 9 and 17
# ---------------------------------------------------------------------------


def all_crossings(c: Curves) -> tuple[Array, Array]:
    """The best crossing on each piece within one and a half revolutions, by exact values."""
    x, _ = c.divisions()
    turns = np.array([c.turns(row) for row in x])
    costs = np.array([c.cost(row) for row in x])
    shape = (len(x) - 1, x.shape[1])
    where, value = np.full(shape, np.nan), np.full(shape, np.inf)
    for i in range(len(x) - 1):
        cheap = costs[i] <= costs[i + 1]
        k_a, k_b = np.where(cheap, turns[i], turns[i + 1]), np.where(cheap, turns[i + 1], turns[i])
        sheet = np.where(k_b >= k_a, np.ceil(k_a), np.floor(k_a))
        there = np.where(k_b >= k_a, sheet <= k_b, sheet >= k_b) & np.isfinite(x[i + 1])
        index = np.flatnonzero(there)
        if len(index):
            some = c.pick(index)
            root = some.solve(x[i][index], x[i + 1][index], sheet[index])
            where[i, index], value[i, index] = root, some.cost(root)
    return where, value


def moved(c: Curves, rng: np.random.Generator, x: Array, size: Array) -> Curves:
    """Shifts ``K`` so that it lies about ``size`` away from an integer at the arcs ``x``."""
    turns = c.turns(x)
    shift = c.shift - turns + np.round(turns) + size * rng.uniform(-1.2, 1.2, len(x))
    return Curves(c.s0, c.slope, c.x_1, c.beta_r, np.where(np.isfinite(turns), shift, c.shift))


def decision(rng: np.random.Generator, n: int) -> dict[str, float]:
    """Takes the decision of Theorem 9 for values of ``K`` and ``J`` with artificial errors."""
    draw = Draw(rng, n)
    c = curves(draw)
    # Large errors show whether rounded values that have changed their order are treated correctly.
    # Some pairs are copies of one for which this matters: a geodesic from 8 degrees south with the
    # azimuth 88.6 degrees, and a loxodrome from 7.9 degrees north, 188.5 degrees farther east, with
    # the bearing 81.7 degrees
    copies = np.arange(n) % 50 == 0
    beta_1, beta_r = (np.arctan((1 - F) * np.tan(np.radians(x))) for x in (-8.0, 7.9))
    azimuth = np.radians(88.6)
    x_1 = np.arctan2(np.sin(beta_1), np.cos(beta_1) * np.cos(azimuth))
    slope = np.tan(np.radians(81.7))
    same = (np.cos(beta_1) * np.sin(azimuth), slope, x_1, beta_r, -188.5 / 360)
    rows = (c.s0, c.slope, c.x_1, c.beta_r, c.shift)
    c = Curves(*(np.where(copies, x, row) for x, row in zip(same, rows, strict=True)))
    epsilon = draw.mix(0.6, draw.log(-6, -2), draw.uniform(0.01, 0.45))
    epsilon = np.where(copies, 0.23, epsilon)
    epsilon_j = np.where(copies, 1e-6, draw.log(-6, -2))
    p = np.abs(c.slope) * c.c0
    _, beta_1, _ = c.position(c.x_1)
    r = c.c0 * np.abs(np.cos(c.x_1)) / np.cos(beta_1) * c.stretch
    nu = np.maximum(1, 0.55 * (1 + r) + 0.0016 * np.abs(c.slope))
    # An integer next to K at one of the critical points or at the opposite position
    x_c, _ = c.critical()
    x_c = np.where(c.slope > 0, x_c, PI - x_c) * draw.sign()
    x_c = x_c - 2 * PI * np.round((x_c - c.x_1) / (2 * PI))
    target = draw.mix(0.8, draw.mix(0.5, c.x_1 + PI, x_c), np.full(n, np.nan))
    target = np.where(copies, np.nan, target)
    c = moved(c, rng, target, draw.mix(0.5, c.gamma * nu, epsilon))

    x, kinds = c.divisions()
    inside = np.abs(x - c.x_1) <= PI * (1 + 1e-15)
    turns = np.array([c.turns(row) for row in x])
    costs = np.array([c.cost(row) for row in x])
    signs = rng.choice([-1.0, 1.0, 0.0], (2, *x.shape))
    signs[:, :, copies] = rng.choice([-1.0, 1.0], (2, len(x), copies.sum()), p=[0.75, 0.25])
    turns_c, costs_c = turns + signs[0] * epsilon, costs + signs[1] * epsilon_j
    limits = [np.full(n, np.inf)]
    best, best_id = np.full(n, np.inf), np.full(n, -1)
    offers = []
    change = 2 * PI * epsilon
    arc = slowest_arc(change, c.s0, p)
    hidden = (1 + np.sqrt(2)) * arc + np.sqrt(2) * change
    m = len(x)
    # The range around each piece on which K is monotone
    low, high = np.empty_like(x), np.empty_like(x)
    for i in range(m):
        low[i] = x[i] if i == 0 else np.where(kinds[i], x[i], low[i - 1])
    for i in reversed(range(m)):
        after = x[i] if i == m - 1 else np.where(np.isfinite(high[i + 1]), high[i + 1], x[i])
        high[i] = np.where(kinds[i], x[i], after)
    for i in range(m - 1):
        piece = inside[i] & inside[i + 1]
        cheap = costs_c[i] <= costs_c[i + 1]
        k_a = np.where(cheap, turns_c[i], turns_c[i + 1])
        k_b = np.where(cheap, turns_c[i + 1], turns_c[i])
        j_a = np.minimum(costs_c[i], costs_c[i + 1])
        j_b = np.maximum(costs_c[i], costs_c[i + 1])
        sign = np.where(k_b >= k_a, 1.0, -1.0)
        k_a, k_b = k_a * sign, k_b * sign
        sheet = np.ceil(k_a)
        hit = piece & (sheet <= k_b)
        # (i), where the crossing on the first sheet counts if it exists
        index = np.flatnonzero(hit)
        value = np.full(n, np.inf)
        if len(index):
            some = c.pick(index)
            start, end = low[i][index], high[i + 1][index]
            wanted = (sheet * sign)[index]
            k_low, k_high = some.turns(start), some.turns(end)
            exists = (np.minimum(k_low, k_high) <= wanted) & (wanted <= np.maximum(k_low, k_high))
            root = some.solve(start, end, wanted)
            value[index] = np.where(exists, some.cost(root), np.inf)
        offers.append((hit, value, j_a))
        closer = value < best
        best, best_id = np.where(closer, value, best), np.where(closer, i, best_id)
        # (ii)
        both = np.abs(k_b - k_a) < 2 * epsilon
        short = piece & ((np.floor(k_b) + 1 - k_b <= epsilon) | hit & both)
        past = piece & (k_a - np.floor(k_a) <= epsilon)
        limits.append(np.where(short, np.where(both, j_a, j_b) - hidden, np.inf))
        limits.append(np.where(past, j_a - hidden, np.inf))
        several = piece & (j_b - j_a <= 2 * epsilon_j) & (np.abs(k_b - k_a) + 2 * epsilon >= 1)
        limits.append(np.where(several, j_a, np.inf))
    for i, (hit, value, j_a) in enumerate(offers):
        known = np.isfinite(value) & ((rng.random(n) < 0.8) | (best_id == i))
        number = np.where(known, value - epsilon_j, j_a)
        # Several pieces can name the crossing that is chosen
        chosen = known & (value <= best * (1 + 1e-12))
        limits.append(np.where(hit & ~chosen, number, np.inf))
    # (iii)
    top = c.meridian(np.arcsin(c.c0))
    limits.append(1.5 * c.length + np.maximum(np.abs(c.m_r) - top, 0) * c.stretch)
    change = 2 * PI * c.gamma
    arc = slowest_arc(change, c.s0, p)
    hidden = (1 + np.sqrt(2)) * arc + np.sqrt(2) * change
    for i in range(1, m - 1):
        turn = inside[i] & kinds[i]
        lowest = turn & (c.turns(x[i] + 1e-4) > turns[i])
        upper, lower = turns_c[i] + epsilon, turns_c[i] - epsilon
        late = np.where(
            lowest,
            lower <= np.ceil(upper) - 1 + c.gamma,
            upper >= np.floor(lower) + 1 - c.gamma,
        )
        index = np.flatnonzero(turn & late)
        if len(index):
            away = x[i] + np.where(lowest, 2 * PI, -2 * PI)
            number = np.full(n, np.inf)
            number[index] = c.pick(index).cost(away[index])
            limits.append(number + epsilon_j * draw.sign() - hidden)
    # Both positions opposite to the start. K is larger by 1 - gamma at the one ahead
    for side, gain in ((PI, 0.0), (-PI, 1 - c.gamma)):
        at = np.argmax(x == c.x_1 + side, axis=0)
        opposite = turns_c[at, range(n)] + gain
        integer = np.floor(opposite + epsilon + c.gamma * (1 + nu))
        close = opposite - epsilon - integer <= c.gamma * nu
        limits.append(np.where(close, costs_c[at, range(n)] - change * (1 + nu), np.inf))

    accepted = np.isfinite(best) & (best < np.min(limits, axis=0) - epsilon_j)
    where, value = all_crossings(c)
    index = np.argmin(value, axis=0)
    true = value[index, range(n)]
    beyond = np.abs(where[index, range(n)] - c.x_1) > PI
    wrong = accepted & (best > true + 1e-9 * (1 + true))
    return {
        "pairs": n,
        "accepted": int(accepted.sum()),
        "closest crossing beyond half a revolution": int(beyond.sum()),
        "wrong decisions": int(wrong.sum()),
    }


def following(rng: np.random.Generator, n: int) -> dict[str, float]:
    """Takes the decision of Theorem 17 for values of ``K`` with artificial errors."""
    draw = Draw(rng, n)
    c = curves(draw)
    epsilon = draw.log(-6, -2)
    epsilon_0 = epsilon * (1 + draw.log(-3, 0.7))
    x_c, turning = c.critical()
    # The critical points around the start, which is the given position here
    node = np.where(c.slope > 0, 0.0, PI)
    v = c.x_1 - node - 2 * PI * np.round((c.x_1 - node) / (2 * PI))
    base = c.x_1 - v
    side = draw.mix(0.5, c.x_1, base + x_c * draw.sign())
    c = moved(c, rng, draw.mix(0.8, side, np.full(n, np.nan)), 2 * epsilon_0)
    falls = turning & (np.abs(v) < x_c)
    past = v >= x_c
    # The critical point before the start, and the three after it
    last = np.where(falls, base - x_c, np.where(past, base + x_c, base + x_c - 2 * PI))
    turn = 2 * PI
    ends = [np.where(falls, base + x_c, np.where(past, base - x_c + turn, base - x_c))]
    farther = np.where(past, base + x_c + turn, base + x_c)
    ends.append(np.where(falls, base - x_c + turn, farther))
    ends.append(ends[0] + turn)
    sign = np.where(falls, -1.0, 1.0)
    k_0 = sign * c.turns(c.x_1)
    computed = k_0 + draw.error(epsilon_0)
    exact = [sign * c.turns(np.where(turning, end, 0.0)) for end in ends]
    exact = [np.where(turning, value, np.inf) for value in exact]
    rounded = [value + draw.error(epsilon) for value in exact]
    before = np.where(turning, sign * c.turns(np.where(turning, last, 0.0)), -np.inf)
    whole = np.round(computed)
    close = np.abs(computed - whole) <= epsilon_0
    before = before + draw.error(epsilon)
    clear = np.minimum(np.abs(computed - rounded[0]), np.abs(computed - before)) >= 2 * epsilon_0
    here = close & clear & (whole >= k_0)
    n_1 = np.where(close, whole + 1, np.ceil(computed))
    first = n_1 <= exact[0]
    second = (rounded[0] < n_1 - epsilon) & (n_1 - 1 >= exact[1])
    third = (rounded[0] < n_1 - epsilon) & (rounded[1] > n_1 - 1 + epsilon) & (n_1 <= exact[2])
    sure = (~close | clear) & (here | first | second | third)
    piece = np.where(here | first, 0, np.where(second, 1, 2))
    sheet = np.where(here, whole, np.where(piece == 1, n_1 - 1, n_1))
    # The first integer on the first piece that contains one, by the exact values
    start, true_piece, true_sheet = k_0, np.full(n, 3), np.full(n, np.nan)
    for i in range(3):
        wanted = np.ceil(start) if i != 1 else np.floor(start)
        there = (wanted <= exact[i]) if i != 1 else (wanted >= exact[i])
        new = there & (true_piece == 3)
        true_piece, true_sheet = np.where(new, i, true_piece), np.where(new, wanted, true_sheet)
        start = exact[i]
    wrong = sure & ((piece != true_piece) | (sheet != true_sheet))
    return {
        "positions": n,
        "accepted": int(sure.sum()),
        "with a crossing next to the position": int((sure & close).sum()),
        "wrong decisions": int(wrong.sum()),
    }


# ---------------------------------------------------------------------------
# Theorem 14
# ---------------------------------------------------------------------------


def segments(rng: np.random.Generator, n: int) -> dict[str, float]:
    """How far the distance falls in case (c), and how much ``N`` changes next to an end in (a)."""
    draw = Draw(rng, n)
    e2 = F * (2 - F)
    s0 = draw.log(-3, -1e-4)
    c0 = np.sqrt(1 - s0 * s0)
    x, bearing = draw.uniform(-PI, PI), draw.uniform(-PI, PI)
    t, weight = gauss(24, np.float64)

    def rates(x: Array) -> tuple[Array, Array, Array]:
        sin = c0 * np.sin(x)
        cos = np.sqrt(1 - sin * sin)
        w = np.sqrt(1 - e2 * cos * cos)
        azimuth = np.arctan2(s0, c0 * np.cos(x))
        first = np.sin(azimuth - bearing) / cos
        second = sin * np.sin(2 * azimuth - bearing) / cos**2
        change = e2 * sin * c0 * np.cos(x) / w
        return w * first, w * second + change * first, cos

    # Positions next to the closest one of the geodesic
    for _ in range(4):
        d_1, d_2, cos = rates(x)
        step = np.clip(-d_1 / np.where(d_2 == 0, 1, d_2), -0.2 * cos, 0.2 * cos)
        x = x + step * draw.uniform(0.85, 1.0)
    d_1, d_2, cos = rates(x)
    b = np.abs(d_2)
    good = np.abs(d_1) <= 0.06 * b * cos * np.minimum(1, b * cos * cos)
    worst = 0.0
    scale = np.maximum(d_1**2 / np.maximum(b, 1e-300), 1e-300)
    for part in np.linspace(-1, 1, 81):
        end = part * 2.2 * np.abs(d_1) / np.maximum(b, 1e-300)
        nodes = x[:, None] + end[:, None] * t
        cos_sq = 1 - (c0[:, None] * np.sin(nodes)) ** 2
        top = (s0 * np.cos(bearing))[:, None] - (c0 * np.sin(bearing))[:, None] * np.cos(nodes)
        fall = (np.sqrt(1 - e2 * cos_sq) * top / cos_sq * weight).sum(1) * end * np.sign(d_2)
        worst = max(worst, float((-fall / scale)[good].max()))
    # Case (a): N changes by at most half of 1e-6 up to its extreme value on the equator
    change = np.abs(c0 * np.sin(bearing)) * (1 - np.cos(draw.uniform(0, 1e-3)))
    return {
        "positions": int(good.sum()),
        "largest fall of the distance": worst,
        "change of N": float(change.max() / 1e-6),
    }


# ---------------------------------------------------------------------------
# Theorem 15
# ---------------------------------------------------------------------------


def parallels(rng: np.random.Generator, n: int) -> dict[str, float]:
    """Compares the candidates of Theorem 15 with all crossings around the start."""
    draw = Draw(rng, n)
    reach = rng.random(n) < 0.6
    c0 = np.minimum(draw.mix(0.5, draw.log(-1.7, 0), draw.uniform(0.02, 0.9999)), 0.9999)
    below = draw.mix(0.5, draw.uniform(0, 1), 1 - draw.log(-7, 0))
    sin_r = np.where(reach, c0 * below, c0 + (0.99999 - c0) * draw.log(-5, 0))
    beta_r = np.arcsin(np.clip(sin_r, 0, 0.99999))
    largest = np.minimum(1 / 500, np.where(reach, (0.9 * c0 + sin_r) / 20, 0.57 * c0))
    u = largest * draw.mix(0.5, np.ones(n), draw.log(-3, 0)) * (1 - 1e-12)
    side = draw.sign()
    # Arcs count from the northern vertex here
    x_v = draw.uniform(-PI, PI)
    zeros = np.zeros(n)
    c = Curves(np.sqrt(1 - c0 * c0), np.ones(n), zeros, zeros, zeros)
    psi_v = c.isometric(np.arcsin(c0))
    down = psi_v - c.isometric(beta_r)
    lon_r = draw.uniform(-PI, PI)
    drift = u * 2 * PI * c.gamma
    m_r = c.meridian(beta_r)

    lon_top = c.position(np.full(n, PI / 2))[0]

    def solve(value: Array, sign: Array, some: Array) -> Array:
        """The position at which the rising part of ``G`` takes a value, for some of the pairs."""
        index = np.flatnonzero(some)
        y = np.zeros(n)
        if len(index):
            d, slope, wanted = c.pick(index), (sign * u)[index], value[index]
            low = np.where(slope < 0, np.arcsin(np.minimum(1, -slope * d.s0 / d.c0)), 0.0)
            high = PI - low
            for _ in range(50):
                middle = 0.5 * (low + high)
                lon, beta, _ = d.position(middle + PI / 2)
                g = psi_v[index] - d.isometric(beta) + slope * (lon - lon_top[index])
                low, high = np.where(g > wanted, low, middle), np.where(g > wanted, middle, high)
            y[index] = 0.5 * (low + high)
        return y

    def lengths(y: Array, sign: float, j: Array) -> tuple[Array, Array]:
        """Lengths of both curves up to the arc ``y`` from the vertex, ``j`` revolutions farther."""
        x = x_v + sign * y
        _, beta, _ = c.position(y + PI / 2)
        _, _, s = c.position(x + PI / 2 - x_v)
        _, _, s_0 = c.position(PI / 2 - x_v)
        way = np.sqrt(1 + u * u) / u * np.abs(c.meridian(beta) - m_r)
        return s - s_0 + j * c.length, way

    # The longitude of the vertex from the start of the geodesic
    lon_v = lon_top - c.position(PI / 2 - x_v)[0]
    turn = 2 * PI * c.gamma
    level = np.arccos(np.clip(np.sin(beta_r) / c0, -1, 1))
    lon_level = c.position(level + PI / 2)[0] - lon_top
    good, best = reach.copy(), np.full(n, np.inf)
    bound, true = c.length.copy(), np.full(n, np.inf)
    for sign in (1.0, -1.0):
        climbs = sign * side
        nearest = -np.round((x_v + sign * level) / (2 * PI))
        for j_more in range(-2, 3):
            j = nearest + j_more
            covered = np.mod(lon_v - lon_r + sign * lon_level - j * turn, 2 * PI)
            for more in range(-3, 3):
                value = down + climbs * u * lon_level - side * u * (covered + 2 * PI * more)
                there = reach & (value > 0)
                y = solve(value, climbs, there)
                s_g, s_r = lengths(y, sign, j)
                total = np.where(there, np.abs(s_g) + s_r, np.inf)
                true = np.minimum(true, total)
                if j_more == 0 and more in (-1, 0):
                    there = reach & (value > drift)
                    missing = value < -0.52 * u * u / c0 - drift
                    cos_sq = c.s0**2 + (c0 * np.sin(y)) ** 2
                    top = c0 * np.sin(y) + climbs * u * c.s0
                    h = 2 * drift * cos_sq / ((1 - F) * np.maximum(top, 1e-300))
                    good &= missing | there & (4 * c0 * h <= top)
                    best = np.where(there, np.minimum(best, total), best)
                    farther = c.length - np.abs(s_g) + np.maximum(s_r - turn, 0) - 2.01 * h
                    bound = np.where(there, np.minimum(bound, farther), bound)
    lowest = np.minimum(best, bound)
    slack_c = (true - lowest)[good]
    # Part (d)
    way_down = np.mod(-side * (lon_v - lon_r), 2 * PI)
    turns = way_down + 2 * PI * np.maximum(0, np.ceil((-down / u - way_down) / (2 * PI)))
    value = turns * u + down
    fine = ~reach & (value > 0) & (value < psi_v)
    fine &= 2 * PI * u - value > 0.52 * u * u / c0 + drift
    y = solve(value, np.ones(n), fine)
    pair = [lengths(y, sign, np.zeros(n)) for sign in (1.0, -1.0)]
    s_g = np.where(side > 0, pair[0][0], pair[1][0])
    closest = np.abs(s_g) + pair[0][1]
    cos_sq = c.s0**2 + (c0 * np.sin(y)) ** 2
    near = 2 * np.abs(s_g) <= c.length - turn - 1.06 * 2 * PI * F * cos_sq
    near &= 2 * np.abs(s_g) <= 2 * c.length - (2 * y + value / u)
    fine &= near
    true = np.full(n, np.inf)
    whole = np.round((turns - way_down) / (2 * PI))
    for sign in (1.0, -1.0):
        for j in range(-6, 7):
            for more in range(-9, 3):
                covered = way_down + side * j * turn + 2 * PI * (whole + more)
                value = covered * u + down
                there = fine & (value > 0) & (value < 2 * psi_v - PI * u)
                y = solve(value, sign * side, there)
                s_g, s_r = lengths(y, sign, np.full(n, float(j)))
                true = np.minimum(true, np.where(there, np.abs(s_g) + s_r, np.inf))
    slack_d = (true - closest)[fine]
    tolerance = 1e-8 * (1 + 1 / u.min())
    return {
        "pairs of (c)": int(good.sum()),
        "wrong bounds of (c)": int((slack_c < -tolerance).sum()),
        "pairs of (d)": int(fine.sum()),
        "wrong decisions of (d)": int((slack_d < -tolerance).sum()),
    }


# ---------------------------------------------------------------------------
# Theorem 16
# ---------------------------------------------------------------------------


def steps(rng: np.random.Generator, n: int) -> dict[str, float]:
    """The largest error of an accepted step in units of the proved bound."""
    import mpmath as mp

    mp.mp.dps = 60
    f = mp.mpf(1) / 290
    e2 = f * (2 - f)
    order = 12
    worst, count = mp.mpf(0), 0

    def product(a: list[Any], b: list[Any]) -> list[Any]:
        return [mp.fsum(a[i] * b[j - i] for i in range(j + 1)) for j in range(order)]

    def small() -> Any:
        """A random distance on a logarithmic scale."""
        return mp.mpf(float(rng.choice([-1.0, 1.0]) * 10.0 ** rng.uniform(-9, 0)))

    def quotient(step: Any, e: list[Any], radius: Any) -> Any:
        """The quotient for a step of Newton's method, or 0 if the conditions do not hold."""
        p, q = e[2] * step / e[1], e[3] * step**2 / e[1]
        taken, bent = step * (1 + p) / (1 + 2 * p + q), abs(p) + abs(q)
        small = abs(taken) <= mp.mpf("3e-5") * radius and bent <= mp.mpf("0.01")
        return taken if small and bent * abs(taken) <= mp.mpf("6e-10") * radius else mp.mpf(0)

    for _ in range(n):
        alpha = mp.mpf(10.0 ** rng.uniform(-6, 0)) * mp.pi / 2
        if rng.random() < 0.5:
            alpha = mp.pi / 2 - alpha
        s0, c0 = mp.sin(alpha), mp.cos(alpha)
        x = mp.mpf(rng.uniform(-3.1416, 3.1416))
        if rng.random() < 0.4:
            x = int(rng.integers(-1, 3)) * mp.pi / 2 + small()
        bearing = mp.atan2(s0, c0 * mp.cos(x)) + small()
        if rng.random() < 0.3:
            bearing = mp.mpf(rng.uniform(-3.1416, 3.1416))
        # Taylor coefficients of F from those of sine and cosine
        sin = [mp.sin(x + j * mp.pi / 2) / mp.factorial(j) for j in range(order)]
        cos = [mp.cos(x + j * mp.pi / 2) / mp.factorial(j) for j in range(order)]
        d = [-(c0**2) * value for value in product(sin, sin)]
        d[0] += 1
        square = [-e2 * value for value in d]
        square[0] += 1
        w = [mp.sqrt(square[0])]
        for j in range(1, order):
            w.append((square[j] - mp.fsum(w[i] * w[j - i] for i in range(1, j))) / (2 * w[0]))
        top = [-c0 * mp.sin(bearing) * value for value in cos]
        top[0] += s0 * mp.cos(bearing)
        top = product(w, top)
        rate: list[Any] = []
        for j in range(order):
            rate.append((top[j] - mp.fsum(rate[i] * d[j - i] for i in range(j))) / d[0])
        e = [None, *(rate[j] / (j + 1) for j in range(order))]
        radius = mp.sqrt(d[0])
        if abs(e[1]) * radius < mp.mpf("1e-9"):
            continue

        for side in (1, -1):
            # The longest step in this direction that counts, or a shorter one
            low, high = mp.mpf(0), mp.mpf("3.1e-5") * radius
            for _ in range(40):
                middle = (low + high) / 2
                counts = quotient(side * middle, e, radius) != 0
                low, high = (middle, high) if counts else (low, middle)
            step = side * low * mp.mpf(1 if rng.random() < 0.7 else rng.uniform(0.3, 1.0))
            taken = quotient(step, e, radius)
            count += 1
            root = taken
            for _ in range(6):
                value = -e[1] * step + mp.fsum(e[j] * root**j for j in range(1, order + 1))
                root -= value / mp.fsum(j * e[j] * root ** (j - 1) for j in range(1, order + 1))
            worst = max(worst, abs(e[1] * (taken - root)))
    return {"steps": count, "error": float(worst / mp.mpf("2e-18"))}


# ---------------------------------------------------------------------------
# Double precision
# ---------------------------------------------------------------------------


def double(rng: np.random.Generator, n: int) -> dict[str, float]:
    """The effect of rounded numbers in double precision on ``K`` and ``J`` at the division points.

    The search receives sines and cosines from double precision, together with the differences of
    squares that give the critical points and the positions on the parallel. The function compares
    ``K`` and ``J`` from rounded numbers with the exact ones at the same positions. It adds what is
    left because these positions are not exactly the division points. The last number belongs to
    loxodromes close to a parallel, for which double precision counts the turns up to the vertex.
    """
    wide = np.longdouble
    if np.finfo(wide).eps > 1e-18:
        return {}
    draw = Draw(rng, n)
    one, ratio = wide(1), 1 - wide(F)
    pi = 4 * np.arctan(one)
    # Half of the geodesics stay close to the equator
    lat = draw.mix(0.5, draw.uniform(-89, 89), draw.sign() * draw.log(-3, 1))
    flat = 90 + draw.sign() * draw.log(-3.5, 1)
    azimuth = draw.mix(0.5, flat, draw.uniform(0.01, 179.99))
    s0 = np.cos(np.arctan(float(ratio) * np.tan(np.radians(lat)))) * np.sin(np.radians(azimuth))
    # The latitude of the vertex, and the slope of a loxodrome with critical points at the equator
    vertex = np.degrees(np.arctan(np.sqrt(1 - s0**2) / s0 / float(ratio)))
    lat_r = draw.mix(0.5, draw.uniform(-89, 89), draw.sign() * draw.log(-3, 1))
    lat_r = draw.mix(0.3, vertex * (1 + draw.sign() * draw.log(-12, -1)), lat_r)
    lat_r = np.clip(lat_r, -89, 89)
    slope = draw.mix(0.3, s0 / np.sqrt(1 - s0**2) * (1 + draw.log(-10, 0)), draw.log(-2, 2.7))
    slope = np.clip(slope, 1e-2, 500.0) * draw.sign()

    def numbers(rounded: bool) -> tuple[Curves, list[Array]]:
        """The curves, and the positions at which they are divided, from the start."""

        def store(y: Array) -> Array:
            return y.astype(np.float64).astype(wide) if rounded else y

        def angle(degrees: Array) -> Array:
            return degrees.astype(wide) * pi / 180

        beta_1, beta_r = (np.arctan(ratio * np.tan(angle(value))) for value in (lat, lat_r))
        sin_1, cos_1 = store(np.sin(beta_1)), store(np.cos(beta_1))
        sin_r, cos_r = store(np.sin(beta_r)), store(np.cos(beta_r))
        east = store(cos_1 * store(np.sin(angle(azimuth))))
        north = store(cos_1 * store(np.cos(angle(azimuth))))
        tangent = slope.astype(wide)
        sine = store(np.abs(tangent) / np.sqrt(1 + tangent**2))
        level = np.maximum(store((cos_r - east) * (cos_r + east)), 0)
        turn = np.maximum(store((sine - east) * (sine + east)), 0)
        x_1 = np.arctan2(sin_1, north)
        c0 = np.sqrt(north**2 + sin_1**2)
        beta_r = np.arctan2(sin_r, cos_r)
        c = Curves(east, tangent, x_1, beta_r, np.zeros(n, dtype=wide), c0)
        x_c = np.arctan2(np.sqrt(turn) / sine, east / np.abs(tangent))
        x_c = np.where(turn > 0, x_c, np.nan)
        x_l = np.where(level > 0, np.arctan2(np.abs(sin_r), np.sqrt(level)), np.nan)
        x_l = x_l * np.sign(sin_r)
        places = (x_c, -x_c, pi - x_c, pi + x_c, x_l, pi - x_l, x_1, x_1 + pi)
        return c, [x - x_1 for x in places]

    (exact, right), (changed, given) = numbers(False), numbers(True)
    size = np.abs(slope)
    psi_v = np.arctanh(np.sqrt(1 - s0**2))
    psi_r = np.abs(np.arcsinh(np.tan(np.radians(lat_r))))
    unit_k = 1 + size * (1 + (psi_r + psi_v) / 8)
    unit_j = 1 + np.sqrt(1 + size**2)
    k = j = 0.0
    for i, (y, z) in enumerate(zip(given, right, strict=True)):
        turns, cost = exact.turns(exact.x_1 + y), exact.cost(exact.x_1 + y)
        error_k = np.abs(changed.turns(changed.x_1 + y) - turns)
        error_j = np.abs(changed.cost(changed.x_1 + y) - cost)
        if i < 4:
            error_k = error_k + np.abs(turns - exact.turns(exact.x_1 + z))
            error_j = error_j + np.abs(cost - exact.cost(exact.x_1 + z))
        elif i < 6:
            _, beta, _ = exact.position(exact.x_1 + y)
            error_j = error_j + np.abs(exact.meridian(beta) - exact.m_r) * exact.stretch
        k = max(k, float(np.nanmax(error_k / unit_k)))
        j = max(j, float(np.nanmax(error_j / (cost + unit_j))))

    # The loxodrome starts farther from the equator than the vertex, and makes up to 1e10 turns for
    # each radian of the isometric latitude
    high = np.degrees(np.arctan(1 / np.tan(draw.log(-3, 0.19))))
    lat_v = high * draw.uniform(0, 1)
    side = lat_v * draw.uniform(-1, 1)
    c_v = np.cos(np.arctan(float(ratio) * np.tan(np.radians(lat_v))))
    sine = c_v / np.cos(np.arctan(float(ratio) * np.tan(np.radians(side))))
    azimuth = np.degrees(np.arcsin(np.minimum(sine, 1)))
    flat = np.degrees(draw.log(-10, -2.7))

    def counted(rounded: bool) -> Array:
        """The turns up to the vertex."""

        def store(y: Array) -> Array:
            return y.astype(np.float64).astype(wide) if rounded else y

        def isometric(sin: Array, cos: Array) -> Array:
            e = np.sqrt(1 - ratio**2)
            return np.arcsinh(sin / cos) - e * np.arctanh(e * sin / np.sqrt(1 - (e * cos) ** 2))

        beta_1, beta_r = (
            np.arctan(ratio * np.tan(x.astype(wide) * pi / 180)) for x in (side, high)
        )
        sin_1, cos_1 = store(np.sin(beta_1)), store(np.cos(beta_1))
        angle = azimuth.astype(wide) * pi / 180
        east = store(cos_1 * store(np.sin(angle)))
        north = store(cos_1 * store(np.cos(angle)))
        c0 = store(np.sqrt(store(north**2 + sin_1**2)))
        start = isometric(store(np.sin(beta_r)), store(np.cos(beta_r)))
        climb = store(start - isometric(c0, east))
        bearing = flat.astype(wide) * pi / 180
        return store(climb / store(store(np.sin(bearing)) / store(np.cos(bearing)))) / (2 * pi)

    turns = float(np.max(np.abs(counted(True) - counted(False))))
    return {"pairs": n, "K in its unit": k, "J in its unit": j, "counted turns": turns}


TESTS = {
    "exceptions": (exceptions, 6_000),
    "guess": (guess, 400_000),
    "decision": (decision, 100_000),
    "segments": (segments, 400_000),
    "parallels": (parallels, 20_000),
    "steps": (steps, 400),
    "following": (following, 400_000),
    "double": (double, 100_000),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=list(TESTS))
    parser.add_argument("--size", type=float, default=1.0, help="factor for the number of curves")
    parser.add_argument("--seed", type=int, default=SEED)
    options = parser.parse_args()
    np.seterr(all="ignore")
    results: dict[str, Any] = {}
    failed = False
    for number, name in enumerate(options.tests):
        test, count = TESTS[name]
        start = time.perf_counter()
        rng = np.random.default_rng([options.seed, number])
        result = test(rng, max(1, round(count * options.size)))
        results[name] = result
        failed |= any(value > 0 for key, value in result.items() if key.startswith("wrong"))
        numbers = ", ".join(f"{key} {value:.6g}" for key, value in result.items())
        print(f"{name} ({time.perf_counter() - start:.0f} s): {numbers}", flush=True)
    if options.tests == list(TESTS) and options.size >= 1:
        OUT_PATH.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    sys.exit(failed)


if __name__ == "__main__":
    main()
