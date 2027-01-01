"""The distance between two crossings on ellipsoids that are longer from pole to pole.

Theorem 27 (``docs/derivation.md``, Section 6.2.1) compares the ways between two crossings with the
ways to the cut points, the points where the geodesics cease to be shortest paths. On a prolate
ellipsoid the cut points of a point ``Q`` lie on the opposite meridian. The proof turns one geodesic
about ``Q`` and compares the curvatures of two circles around ``Q`` (``paper/two_geodesics.tex``,
Section 3.2 and Appendix A). It holds exactly up to the ratio ``b/a = 2``. This module uses only the
formulas of the text and never calls the solver.

Two geodesics leave ``Q``. Geodesic 1 reaches the point ``R`` before the opposite meridian, and
geodesic 2 starts to the other side and passes this meridian before it reaches ``R``. ``limit``
tests every step of the proof for random geodesics and the theorem for random pairs. It also
measures how much longer than necessary the ways between ``Q`` and ``R`` are, and it computes the
constants of the proof and the counterexample of the paper.
``paper/two_geodesics.py --parts limit`` calls it.

Lengths are divided by the equatorial radius, so the polar semi-axis is the ratio ``b/a``.
"""

from __future__ import annotations

from collections.abc import Callable
from multiprocessing import Pool
from typing import Any

import mpmath as mp
import numpy as np
from two_geodesics import PI, SEED, Array, Curve

STEPS = (1.05, 1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.05)
"""Ratios b/a for which the test follows each step of the proof. The last one lies beyond the
limit, where the steps must fail."""
RATIOS = tuple(round(1.05 + 0.05 * k, 2) for k in range(26))
"""Ratios b/a for which the test looks for the limit of the theorem. Beyond 2.3 the smallest value
depends on the sample."""
EXAMPLE = {"ratio": 2.5, "latitude": 15.0, "azimuths": (120.0, 70.0), "lengths": (3.9, 2.65)}
"""The counterexample: the geographic latitude of the common start, and the azimuths there. The
second one points to the west."""


def zero(value: Callable[[Array], tuple[Array, Array]], low: Array, high: Array) -> Array:
    """The zero of a function that is negative at ``low`` and positive at ``high``: Newton steps
    with its derivative, and bisection where they leave the interval or do not get shorter."""
    x, last = 0.5 * (low + high), high - low
    found = np.zeros(x.shape, dtype=bool)
    for _ in range(100):
        y, slope = value(x)
        low, high = np.where(y < 0.0, x, low), np.where(y < 0.0, high, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = -y / slope
        good = (x + step >= low) & (x + step <= high) & (np.abs(step) <= 0.5 * last)
        step = np.where(good, step, 0.5 * (low + high) - x)
        # Places that are found stay where they are
        step = np.where(found | (y == 0.0), 0.0, step)
        x, last = x + step, np.where(found, last, np.abs(step))
        found = last <= 4e-15 * (1.0 + np.abs(x))
        if np.all(found):
            break
    return x


class Prolate(Curve):
    """Geodesics to the east from given points on an ellipsoid with ``a = 1 < b``."""

    def __init__(self, lat: Array, azi: Array, ratio: float) -> None:
        super().__init__(np.cos(lat) * np.sin(azi), 1.0 - ratio)
        rise = np.arcsin(np.clip(np.sin(lat) / self.c0, -1.0, 1.0))
        self.start: Array = np.where(np.cos(azi) >= 0.0, rise, PI - rise)
        self.start_lon, self.start_length = self.position(self.start)

    def at(self, turn: Array) -> Array:
        """The arc where the longitude has changed by ``turn``. The unknown is the longitude on the
        sphere, because the other one grows ``w`` times as fast."""
        on_sphere = self.on_sphere(self.start)

        def arc(x: Array) -> Array:
            turns = np.round(x / PI)
            rest = x - PI * turns
            value: Array = PI * turns + np.arctan2(np.sin(rest), self.s0 * np.cos(rest))
            return value

        def ahead(x: Array) -> tuple[Array, Array]:
            place = arc(x)
            w = np.sqrt(1.0 - self.e2 * (1.0 - (self.c0 * np.sin(place)) ** 2))
            return self.position(place)[0] - self.start_lon - turn, w

        return arc(zero(ahead, on_sphere, on_sphere + turn))

    def way(self, arc: Array) -> Array:
        value: Array = self.position(arc)[1] - self.start_length
        return value

    def lat(self, arc: Array) -> Array:
        value: Array = np.arcsin(np.clip(self.c0 * np.sin(arc), -1.0, 1.0))
        return value

    def north(self, arc: Array) -> Array:
        """The cosine of the azimuth."""
        value: Array = np.clip(self.c0 * np.cos(arc) / np.cos(self.lat(arc)), -1.0, 1.0)
        return value

    def climb(self, arc: Array) -> Array:
        """The derivative of the reduced latitude with respect to the longitude."""
        d = 1.0 - (self.c0 * np.sin(arc)) ** 2
        value: Array = d * self.north(arc) / (self.s0 * np.sqrt(1.0 - self.e2 * d))
        return value


class Field(Prolate):
    """The same geodesics with the distance between neighbors from the common start."""

    PARTS = 8

    def neighbors(self, arc: Array) -> tuple[Array, Array]:
        """The distance between neighboring geodesics divided by the angle between them, and its
        derivative with respect to the length: the reduced length and the geodesic scale of Karney
        (2013)."""
        ratio2, turn, total = 1.0 - self.e2, arc - self.start, np.zeros_like(arc)
        for part in range(self.PARTS):
            place = self.start[..., None] + turn[..., None] * (part + self.nodes) / self.PARTS
            sin = self.c0[..., None] * np.sin(place)
            w = np.sqrt(1.0 - self.e2 * (1.0 - sin**2))
            total += (self.weight * (w - ratio2 / w)).sum(-1) * turn / self.PARTS
        w1, w2 = (
            np.sqrt(1.0 - self.e2 * (1.0 - (self.c0 * np.sin(x)) ** 2)) for x in (self.start, arc)
        )
        sin1, cos1, sin2, cos2 = np.sin(self.start), np.cos(self.start), np.sin(arc), np.cos(arc)
        apart: Array = w2 * cos1 * sin2 - w1 * sin1 * cos2 - cos1 * cos2 * total
        change: Array = cos1 * cos2 + w1 / w2 * sin1 * sin2 + cos1 * sin2 * total / w2
        return apart, change

    def descent(self, arc: Array) -> Array:
        """The angle by which the geodesic descends to the south."""
        value: Array = -np.arcsin(self.north(arc))
        return value


def pairs(rng: np.random.Generator, n: int, near: float) -> tuple[Array, Array, Array]:
    """The latitude of ``Q`` and two azimuths. With ``near`` below 1, one half of the geodesics
    stays close to the equator."""
    lat = np.arcsin(rng.uniform(-1.0, 1.0, n))
    one, two = rng.uniform(0.0, PI, n), rng.uniform(0.0, PI, n)
    two = np.where(rng.random(n) < 0.5, two, one + 0.2 * rng.normal(size=n))
    small = near * 10.0 ** rng.uniform(-1.5, 0.0, n)
    flat = rng.random(n) < 0.5
    lat = np.where(flat, small * rng.uniform(-1.0, 1.0, n), lat)
    one = np.where(flat, 0.5 * PI + small * rng.uniform(-1.0, 1.0, n), one)
    two = np.where(flat, 0.5 * PI + small * rng.uniform(-1.0, 1.0, n), two)
    return lat, np.clip(one, 1e-3, PI - 1e-3), np.clip(two, 1e-3, PI - 1e-3)


def steep_pairs(rng: np.random.Generator, n: int) -> tuple[Array, Array, Array]:
    """The same for geodesics close to a meridian. A third of them have a partner that is not."""
    lat = np.arcsin(rng.uniform(-1.0, 1.0, n))
    near = rng.choice(np.array([-1.0, 1.0]), (2, n)) * 10.0 ** rng.uniform(-2.5, -0.5, (2, n))
    one, two = near % PI
    two = np.where(rng.random(n) < 1 / 3, rng.uniform(0.0, PI, n), two)
    return lat, np.clip(one, 1e-3, PI - 1e-3), np.clip(two, 1e-3, PI - 1e-3)


def crossings_behind(
    lat: Array, azi1: Array, azi2: Array, ratio: float, least: float
) -> tuple[dict[str, Array], Array]:
    """The next crossing of geodesic 2 with geodesic 1 behind the opposite meridian, and whether
    there is one. The cut points must have a difference of latitude of at least ``least``.

    ``excess`` is the sum of the ways between both crossings less the ways to the cut points.
    ``measure`` divides twice this value by the square of the distance between the cut points. Close
    to the equator it is ``-cot(pi a / b) a / b``."""
    n = lat.size
    one, two = Prolate(lat, azi1, ratio), Prolate(lat, azi2, ratio)
    full = np.full(n, PI)
    cut1, cut2 = one.at(full), two.at(full)
    side = np.sign(one.lat(cut1) - two.lat(cut2))

    def ahead(back: Array) -> tuple[Array, Array]:
        """How far geodesic 2 is ahead of geodesic 1 after the way back by ``back``."""
        arc1, arc2 = one.at(PI - back), two.at(PI + back)
        value = side * (two.lat(arc2) - one.lat(arc1))
        return value, side * (one.climb(arc1) + two.climb(arc2))

    # The geodesics from Q do not cross each other, so there is at most one sign change
    meet = (ahead(full)[0] >= 0.0) & (np.abs(one.lat(cut1) - two.lat(cut2)) > least)
    back = zero(ahead, np.zeros(n), np.where(meet, full, 0.0))
    arc1, arc2 = one.at(PI - back), two.at(PI + back)
    excess = one.way(arc1) + two.way(arc2) - one.way(cut1) - two.way(cut2)
    meridian = Curve(np.zeros(n), 1.0 - ratio)
    apart = meridian.integrals(one.lat(cut1))[1] - meridian.integrals(two.lat(cut2))[1]
    # The angle in R between geodesic 1 on its way to the cut point and geodesic 2 on its way back
    chi = np.arcsin(one.north(arc1)) + np.arcsin(two.north(arc2))
    values = {
        "excess": excess,
        "measure": 2.0 * excess / np.where(meet, apart**2, 1.0),
        "chi": chi,
        "way 1": one.way(arc1),
        "way 2": two.way(arc2),
        "cut 1": one.way(cut1),
        "cut 2": two.way(cut2),
    }
    return values, meet


def second_crossing(
    rng: np.random.Generator, n: int, ratio: float, steep: bool = False
) -> dict[str, Array]:
    """The values of :func:`crossings_behind` for random pairs that have such a crossing."""
    drawn = steep_pairs(rng, n) if steep else pairs(rng, n, 0.5)
    values, meet = crossings_behind(*drawn, ratio, 1e-3)
    return {name: value[meet] for name, value in values.items()}


def shortest(lat: Array, turn: Array, end: Array, ratio: float) -> Array:
    """The azimuth of the shortest path from the latitude ``lat`` to the latitude ``end`` whose
    longitude changes by ``turn``, less than pi. It counts from the north."""

    def above(azi: Array) -> tuple[Array, Array]:
        line = Field(lat, azi, ratio)
        arc = line.at(turn)
        reached = line.lat(arc)
        w = np.sqrt(1.0 - line.e2 * np.cos(reached) ** 2)
        return end - reached, line.neighbors(arc)[0] / np.cos(line.descent(arc)) / w

    return zero(above, np.full(lat.shape, 1e-9), np.full(lat.shape, PI - 1e-9))


def steps(job: tuple[int, int]) -> dict[str, float]:
    """The steps of the proof for random geodesics, as in Appendix A of the paper.

    Geodesic 2 starts in ``Q`` to the east, descends at its cut point ``Z``, and reaches a random
    point ``X`` before it returns to the meridian of ``Q``. Geodesic 1 is the shortest path from
    ``Q`` to ``X``. The row contains the numbers of places that contradict a statement, and

    * ``pairs``: the number of places before the first conjugate point,
    * ``largest sum``: the largest sum of the curvatures of both circles around ``Q``, times the
      polar semi-axis, before the first conjugate point,
    * ``smaller S``: the number of places where geodesic 1 has the smaller constant ``S``,
    * ``in a cap``: the number of the other places with ``Q`` or ``X`` in a cap."""
    number, n = job
    ratio = STEPS[number]
    rng = np.random.default_rng([SEED, 100 + number])
    drawn = zip(pairs(rng, n, 0.5), steep_pairs(rng, n), strict=True)
    lat, _, azi = (np.concatenate(both) for both in drawn)
    full, two = np.full(lat.size, PI), Field(lat, azi, ratio)
    down, back = two.descent(two.at(full)), lat - two.lat(two.at(2.0 * full))
    clear = (np.abs(down) > 1e-6) & (np.abs(back) > 1e-9)
    row: dict[str, float] = {"ratio": ratio, "geodesics": int(lat.size)}
    row["side of the return"] = int(np.sum(clear & (np.sign(down) != np.sign(back))))

    chosen = np.flatnonzero(down > 1e-7)
    lat, azi, down, full = lat[chosen], azi[chosen], down[chosen], full[chosen]
    two = Field(lat, azi, ratio)
    n = lat.size
    turn = PI * rng.uniform(0.001, 0.999, n) ** rng.choice(np.array([1.0, 2.0]), n)
    # Most of the places are close to the cut point, where the ways are short
    turn = np.where(rng.random(n) < 0.3, turn, PI - turn * 10.0 ** rng.uniform(-2.0, 0.0, n))
    arc2 = two.at(2.0 * PI - turn)
    end = two.lat(arc2)
    first = shortest(lat, turn, end, ratio)
    one = Field(lat, first, ratio)
    arc1 = one.at(turn)
    found = np.abs(one.lat(arc1) - end) < 1e-9
    row["shortest path missing"] = int(np.sum(~found))

    # Distances from the axis, and the quotient of the sine of the latitude and w
    near, far, edge = np.cos(lat), np.cos(end), 1.0 / (ratio + 1.0)
    g = np.sin(end) / np.sqrt(1.0 - two.e2 * far**2)
    (apart1, change1), (apart2, change2) = one.neighbors(arc1), two.neighbors(arc2)
    psi1, psi2 = one.descent(arc1), two.descent(arc2)
    before = found & (apart2 > 1e-7)
    with np.errstate(divide="ignore", invalid="ignore"):
        curve1, curve2 = change1 / apart1, change2 / apart2
    bound = 0.5 / np.tan(0.5 * turn)
    close = 1e-6 * (1.0 + bound)
    row["pairs"] = int(np.sum(before))
    limit1 = bound * np.cos(psi1) + g * np.sin(psi1)
    limit2 = -bound * np.cos(psi2) + g * np.sin(psi2)
    row["comparison 1"] = int(np.sum(found & (far * curve1 > limit1 + close)))
    row["comparison 2"] = int(np.sum(before & (far * curve2 > limit2 + close)))
    chi = psi1 + psi2
    turned = (chi > -1e-9) & (chi < PI) & (first > azi - 1e-9)
    row["turning"] = int(np.sum(found & ~turned))
    # If geodesic 1 has the smaller constant, both meet in the south
    flatter = before & (one.s0 < two.s0 - 1e-9)
    row["smaller S"] = int(np.sum(flatter))
    row["not in the south"] = int(np.sum(flatter & (end > 1e-9)))
    # Otherwise the comparison with the equator holds
    other = before & ~flatter
    row["in a cap"] = int(np.sum(other & ((near < edge) | (far < edge))))
    row["bound 1"] = int(np.sum(other & (one.s0 * curve1 > bound + close)))
    row["bound 2"] = int(np.sum(other & (two.s0 * curve2 > close - bound)))
    row["largest sum"] = float(ratio * np.max((curve1 + curve2)[before]))
    row["sums that are positive"] = int(np.sum(((curve1 + curve2) > close)[before]))
    # The first variation: the excess does not fall while geodesic 2 turns into its place
    slope = apart2 * np.tan(0.5 * chi) - two.neighbors(two.at(full))[0] * np.tan(down)
    row["first variation"] = int(np.sum(found & (slope > 1e-6)))
    print(", ".join(f"{key} {value:.6g}" for key, value in row.items()), flush=True)
    return row


def passages() -> dict[str, float]:
    """The inequalities for the way through a cap in Appendix A.4 of the paper.

    A geodesic descends at the point ``E`` in a cap. The distance of ``E`` from the axis is a part
    of that of the edge, and ``theta`` is half of the longitude at which the geodesic has entered
    the parallel of ``E``. Every value is the smallest difference of both sides for 20 ratios up
    to 2."""
    nodes, weight = np.polynomial.legendre.leggauss(200)
    angle = np.concatenate([10.0 ** np.linspace(-4.0, -1.0, 40), np.linspace(0.1, 1.45, 60)])
    angle = np.concatenate([angle, 0.5 * PI - 10.0 ** np.linspace(-0.9, -3.0, 30)])
    parts = np.array([0.01, 0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0])[:, None]
    theta = (
        0.5 * PI * np.concatenate([10.0 ** np.linspace(-4.0, -1.0, 20), np.linspace(0.1, 1.0, 40)])
    )
    lowest: dict[str, float] = {}
    for ratio in np.linspace(1.05, 2.0, 20):
        end = (parts / (ratio + 1.0)) ** 2
        psi = 0.5 * angle[:, None] * (nodes + 1.0)
        part = 0.5 * angle[:, None] * weight
        # The square of the distance from the axis between the vertex and E
        d = end[..., None] * (np.cos(angle)[:, None] / np.cos(psi)) ** 2
        w2 = 1.0 + (ratio**2 - 1.0) * d
        slope = np.sqrt((1.0 - d) / w2)
        x = (part / slope).sum(-1)
        p = 2.0 * (part * ratio**2 * d / w2**2 / slope**3).sum(-1)
        t = np.tan(angle) * np.ones_like(end)
        g = np.sqrt((1.0 - end) / (1.0 + (ratio**2 - 1.0) * end)) * np.ones_like(t)
        m = 0.5 * ratio**2 * end / (1.0 - end)
        nu, v = (0.5 / np.tan(y) for y in (theta, x[..., None] + theta))
        t3, g3 = t[..., None], g[..., None]
        first = (nu - g3 * t3) / (g3 + nu * t3)
        second = v / (g3 - t3 * v)
        values = {
            "upper slope": g * np.tan(x) / t - 1.0,
            "lower slope": 1.0 - (1.0 - m) * np.tan(x) / t,
            "denominator": 1.0 - t3 * v / g3,
            "margin": ((second - first) / g3 + p[..., None]) / x[..., None],
        }
        for name, value in values.items():
            lowest[name] = min(lowest.get(name, np.inf), float(np.min(value)))
    print("passages", lowest, flush=True)
    return lowest


def counterexample() -> dict[str, float]:
    """Two segments with a common start on an ellipsoid with ``b = 2.5 a``, in 30 digits."""
    mp.mp.dps = 30
    ratio, lat = mp.mpf(EXAMPLE["ratio"]), mp.radians(EXAMPLE["latitude"])  # type: ignore[arg-type]
    beta, e2 = mp.atan(ratio * mp.tan(lat)), 1 - ratio**2

    class Line:
        def __init__(self, azi: float) -> None:
            alpha = mp.radians(azi)
            self.s = mp.cos(beta) * mp.sin(alpha)
            self.c = mp.sqrt(1 - self.s**2)
            self.start = mp.atan2(mp.sin(beta), mp.cos(beta) * mp.cos(alpha))

        def integral(self, g: Any, arc: Any) -> Any:
            def h(x: Any) -> Any:
                return g(mp.sqrt(1 - e2 * (1 - (self.c * mp.sin(x)) ** 2)))

            return mp.quad(h, mp.linspace(self.start, arc, 5))

        def lon(self, arc: Any) -> Any:
            def sphere(x: Any) -> Any:
                turns = mp.floor((x + mp.pi) / (2 * mp.pi))
                return mp.atan2(self.s * mp.sin(x), mp.cos(x)) + 2 * mp.pi * turns

            extra = e2 * self.s * self.integral(lambda w: 1 / (1 + w), arc)
            return sphere(arc) - sphere(self.start) - extra

        def at(self, turn: Any) -> Any:
            low, high = self.start, self.start + turn
            for _ in range(100):
                middle = (low + high) / 2
                low, high = (middle, high) if self.lon(middle) < turn else (low, middle)
            return (low + high) / 2

        def way(self, arc: Any) -> Any:
            return self.integral(lambda w: w, arc)

        def lat(self, arc: Any) -> Any:
            return mp.asin(self.c * mp.sin(arc))

    one, two = (Line(azi) for azi in EXAMPLE["azimuths"])  # type: ignore[attr-defined]
    if abs(one.s - two.s) < 0.01:
        raise ValueError("both directions belong to the same geodesic")

    def gap(back: Any) -> Any:
        return one.lat(one.at(mp.pi - back)) - two.lat(two.at(mp.pi + back))

    back = mp.findroot(gap, (mp.radians(83), mp.radians(84)), solver="secant", tol=1e-40)
    arc1, arc2 = one.at(mp.pi - back), two.at(mp.pi + back)
    way1, way2 = one.way(arc1), two.way(arc2)
    cut1, cut2 = one.way(one.at(mp.pi)), two.way(two.at(mp.pi))
    half1, half2 = (mp.mpf(str(v)) / 2 for v in EXAMPLE["lengths"])  # type: ignore[attr-defined]
    if not (2 * half1 < cut1 and 2 * half2 < cut2):
        raise ValueError("a segment is not the only shortest path between its ends")
    place = mp.degrees(mp.atan(mp.tan(one.lat(arc1)) / ratio))
    return {
        "latitude": float(place),
        "longitude": float(mp.degrees(mp.pi - back)),
        "way 1": float(way1),
        "way 2": float(way2),
        "cut 1": float(cut1),
        "cut 2": float(cut2),
        "start": float(half1 + half2),
        "other": float(abs(way1 - half1) + abs(way2 - half2)),
        "check": float(abs(gap(back))),
    }


def nearest_cut_point(ratio: Any) -> tuple[Any, Any]:
    """The reduced latitude ``beta_0`` and the smallest way ``c_0`` to a cut point on a prolate
    ellipsoid, in 30 digits (Appendix A.5 of the paper).

    It belongs to a meridian that leads from the latitude ``beta_0`` over the pole to a point of the
    same latitude."""
    mp.mp.dps = 30
    e2 = 1 - mp.mpf(ratio) ** 2

    def w(x: Any) -> Any:
        return mp.sqrt(1 - e2 * mp.cos(x) ** 2)

    def gap(x: Any) -> Any:
        return mp.tan(x) + e2 * mp.quad(lambda t: 1 / (1 + w(t)), [x, mp.pi / 2])

    lat = mp.findroot(gap, (0, mp.pi / 3), solver="anderson")
    return lat, 2 * mp.quad(w, [lat, mp.pi / 2])


def smallest(third_flattening: float) -> dict[str, float]:
    """The smallest distance of a point from one of its cut points on a prolate ellipsoid.

    The result is divided by ``a`` and by ``pi R`` with the authalic radius ``R``, the unit of
    Karney's constants. ``random`` comes from random geodesics. Up to ``largest ratio`` the smallest
    way is not shorter than ``pi b / 2``."""
    mp.mp.dps = 30
    n = mp.mpf(third_flattening)
    ratio = (1 - n) / (1 + n)
    way = nearest_cut_point(ratio)[1]
    # The area of a prolate ellipsoid is 2 pi a^2 (1 + b/a asin(e)/e) with its own e
    own = mp.sqrt(1 - 1 / ratio**2)
    authalic = mp.sqrt((1 + ratio * mp.asin(own) / own) / 2)
    rng = np.random.default_rng([SEED, 300])
    lat, azi, _ = pairs(rng, 100_000, 0.5)
    line = Prolate(lat, azi, float(ratio))

    def longer(b: Any) -> Any:
        return nearest_cut_point(b)[1] - mp.pi * b / 2

    end = mp.findroot(longer, (1.5, 1.52), solver="anderson", tol=1e-20)
    return {
        "n": third_flattening,
        "smallest": float(way),
        "in Karney's unit": float(way / (mp.pi * authalic)),
        "random": float(np.min(line.way(line.at(np.full(lat.size, PI))))),
        "largest ratio": float(end),
    }


def worst(job: tuple[int, int]) -> dict[str, Any]:
    """The smallest excess of random pairs for one ratio, also for pairs close to a meridian.

    ``longest violation`` is the largest sum of both ways of a pair that contradicts the claim,
    divided by ``pi b``. It is 0 if there is no such pair, and must be smaller than 1."""
    number, pairs = job
    ratio = RATIOS[number]
    rng = np.random.default_rng([SEED, 200 + number])
    x = second_crossing(rng, pairs, ratio)
    y = second_crossing(rng, pairs, ratio, steep=True)
    # By Theorem 6 of the paper the ways of a violation are together shorter than ``pi b``
    sums = [(z["way 1"] + z["way 2"])[z["excess"] < 0.0] for z in (x, y)]
    row = {
        "ratio": ratio,
        "pairs": int(x["excess"].size),
        "violations": int(sums[0].size + sums[1].size),
        "longest violation": float(max(np.max(z, initial=0.0) for z in sums) / (PI * ratio)),
        "smallest": float(np.min(x["measure"])),
        "equator": float(-1.0 / (ratio * np.tan(PI / ratio))),
        "pairs close to a meridian": int(y["excess"].size),
        "smallest close to a meridian": float(np.min(y["measure"])),
    }
    print(", ".join(f"{key} {value:.6g}" for key, value in row.items()), flush=True)
    return row


def limit(size: float, processes: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    count = round(20_000 * size)
    with Pool(processes) as pool:
        result["steps"] = pool.map(steps, [(k, count) for k in range(len(STEPS))], 1)
        result["limit"] = pool.map(worst, [(k, count) for k in range(len(RATIOS))], 1)
    result["passages"] = passages()
    result["smallest"] = smallest(-0.01)
    print(result["smallest"], flush=True)
    result["counterexample"] = counterexample()
    print(result["counterexample"], flush=True)
    return result
