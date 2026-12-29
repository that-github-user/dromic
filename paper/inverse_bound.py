"""Computer-assisted steps in the proof of the error bounds for the geodesic between two points.

The geodesic between two points follows from the difference ``omega`` of their longitudes on the
auxiliary sphere. For most pairs of points an explicit starting point ``omega_0`` is so close to the
solution that one geodesic gives everything. Its longitude misses the given one by ``delta``, and
the closed slope of the longitude removes this gap. A theorem states that the resulting geodesic
meets the latitude of the second point at the given longitude to within ``3e-18`` rad, and that
the relative error of the length is below ``3e-18``, for all flattenings ``0 < f <= 1/290`` and all
pairs of points with ``16 (1 + cos(sigma)) >= b``. The script proves the inequalities of its proof:

1. **One geodesic.** The remainders of the expansions are explicit functions of three parameters.
   The script divides the range of the parameters into boxes until the inequalities hold on every
   box. It also does so for the polynomials that replace the integrands in ``dromic``. With them,
   both errors are below ``1e-17``.
2. **One formula for all pairs.** A second theorem uses four samples around an explicit center for
   every pair and then the exact geodesic at the place that they give, or two geodesics. The proof
   by hand needs no computer, and a proof assistant has checked it. The script evaluates its
   numbers again: the bounds of the derivatives, the distance of the center from the solution, the
   errors after one and after two steps, and the error of the quotient. It also proves that two
   geodesics with polynomials in place of the integrands have errors below ``1e-17`` next to the
   antipode, where ``dromic`` uses them, and the numbers with which ``paper/rounding_bound`` bounds
   the effect of a rounded start and a rounded step there.

Two further steps belong to other results on WGS84, the end point of a geodesic with a given
length and the crossings of two rhumb lines:

3. **One place for the end point.** Taylor's formula for the inverse function of the length gives
   the arc from a place next to the end. The script bounds its remainder.
4. **Two series with six terms.** The latitude and the length of the meridian are series in the
   conformal latitude. The script bounds the sums of the coefficients behind the sixth term.

All computations use ball arithmetic (Arb, through ``python-flint``): every number is an interval
that contains the exact value, so rounding errors cannot affect the result.

Run it with ``python inverse_bound.py`` (a few seconds). It writes ``inverse_bound.json``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from decimal import ROUND_CEILING, Decimal
from fractions import Fraction
from functools import cache
from itertools import pairwise
from pathlib import Path

from flint import acb, arb, arb_series, ctx, fmpq

ctx.prec = 80

FLATTENING = arb(1) / 290
E2 = FLATTENING * (2 - FLATTENING)
E = E2 / 2
N = FLATTENING / (2 - FLATTENING)  # largest value of g = (1 - w) / (1 + w) at real points
HALF_WIDTH = arb(1) / 128
CLAIM = arb("3e-18")
CLAIM_POLYNOMIALS = arb("1e-17")
CLAIM_PLACE = arb("1.81e-10")
CLAIM_LONGITUDE = arb("1e-24")
CLAIM_LENGTH = arb("1e-30")
CLAIM_LONGITUDE_TWICE = arb("1e-18")
CLAIM_LENGTH_TWICE = arb("1e-21")
CLAIM_SERIES = {
    "latitude": arb("2.14e-18"),
    "length": arb("5.79e-19"),
    "length_all": arb("0.0017"),
}
PI = arb.pi()

DATA_ERROR = "1e-12"
"""Relative errors of the data for which the computed start next to the antipode is exact."""
START = "0.0014"
"""Largest distance of this start from the solution, in units of the distance ``rho`` from the
antipode, except around the cusps of the astroid, ``rho < CUSP varpi`` and ``g < SHARP rho``."""
CUSP, SHARP = "1e-7", "2e-4"
OUT_PATH = Path(__file__).resolve().parent / "inverse_bound.json"


def hull(lo: arb, hi: arb) -> arb:
    """The interval between two numbers."""
    return lo.union(hi)


def around(size: arb) -> arb:
    """The interval ``-size <= x <= size``."""
    return hull(-size.upper(), size.upper())


def square(x: arb) -> arb:
    return x * x


def root(x: arb) -> arb:
    """Square root of a number that is known not to be negative."""
    return hull(x.lower().max(arb(0)).sqrt(), x.upper().sqrt())


def between(x: arb, lo: arb | int, hi: arb | int) -> arb:
    """The part of ``x`` in the interval ``lo <= x <= hi`` that is known to contain the number."""
    a, b = x.lower().max(arb(lo).lower()), x.upper().min(arb(hi).upper())
    if not a <= b:
        raise ValueError(f"no number between {lo} and {hi} in {x}")
    return hull(a, b)


def catalan(j: int) -> int:
    return math.comb(2 * j, j) // (j + 1)


# ---------------------------------------------------------------------------
# Integrals over the arc and their derivatives
# ---------------------------------------------------------------------------


@cache
def arc_moments(p: float) -> tuple[arb, ...]:
    """``p^(k + 1/2) |A^(k)(2 p - 1)|`` for ``k = 0, ..., 4`` and ``0 <= p <= 1``.

    ``A(C) = arccos(C) / sqrt(1 - C^2)``. All of the numbers decrease with ``p``.
    """
    if p == 0.0:
        limits = []
        for k in range(5):
            x = PI * math.factorial(k) / 2 ** (k + 1)
            for i in range(k):
                x = x * (2 * i + 1) / (2 * i + 2)
            limits.append(x)
        return tuple(limits)
    exact = arb(p)
    c = 2 * exact - 1
    if p < 0.8:
        d = 1 - c * c
        a = [c.acos() / d.sqrt()]
        a.append((1 - c * a[0]) / d)
        for k in range(1, 4):
            a.append((k * k * a[k - 1] - (2 * k + 1) * c * a[k]) / d)
    else:
        # A = 2F1(1, 1; 3/2; 1 - p)
        a, factor = [], arb(1)
        for k in range(5):
            h = arb(3) / 2 + k
            a.append(factor * (1 - exact).hypgeom_2f1(arb(1 + k), arb(1 + k), h))
            factor = factor * (1 + k) * (1 + k) / h / 2
    power, values = exact.sqrt(), []
    for x in a:
        values.append(x * power)
        power = power * exact
    return tuple(values)


class Arc:
    """``q``, ``K``, and ``K_2`` with their derivatives by ``omega``, divided by ``b^(1/2)``.

    They are the integrals of ``1``, ``z``, and ``z^2`` times ``sin(alpha_0)``, ``z = cos(beta)^2``.
    The arguments are ``b``, ``t = sin(omega) / m``, ``c = cos(omega)``, ``m^2``, ``share = m_0^2 /
    m^2``, and ``free = 1 - b (1 + m_0^2)``.
    """

    def __init__(
        self, b: arb, t: arb, c: arb, m2: arb, share: arb, free: arb, order: int = 3
    ) -> None:
        self.w = w = 1 / root(m2)
        self.p = p = between(b * m2, 0, 1)
        low, high = arc_moments(float(p.upper())), arc_moments(max(0.0, float(p.lower())))
        self.a = a = [hull(x, y) for x, y in zip(low, high, strict=True)]
        m02 = share * m2
        x = 2 * m02 * free
        half = between(b * (1 + x), 0, 1)  # (c1^2 + c2^2) / 2
        e = 2 * (1 - share) - 2 * b + 2 * share * free * (1 - 2 * p)
        # The same for the integral of z. The limits are those of D_(k-1) ... D_0 z.
        k = [
            between(a[0] * half + e * a[1], 0, a[0]),
            between(a[1] * (2 * half - 1) + e * a[2], -a[1], a[1]),
            between(a[2] * (3 * half - 2) + e * a[3], -2 * a[2], a[2]),
            between(a[3] * (4 * half - 3) + e * a[4], -3 * a[3], a[3]),
        ]
        self.mean = k[0]
        # sin(alpha_0)^2 / b, which is at most 1
        short = not p < arb("0.95")
        self.hat = hull(arb(0), arb(1)) if short else between(square(t) / (4 * (1 - p)), 0, 1)
        # The integral of z^2 lies between (int z)^2 / int 1 and int z
        second = between(hull(square(k[0]) / a[0], k[0]), 0, a[0])
        if not short:
            fourth = 2 * (1 + x) - 4 * b * square(1 + x) + 2 * b
            ends = 2 * (1 - share) * fourth - 4 * b * share
            ends += 2 * share * free * (6 + 4 * x - 16 * b * m02 - 8 * b * m02 * x)
            ends *= b * root(p) / (4 * (1 - p))
            value = ends + 3 * (1 + b * self.hat) * k[0] - 2 * b * self.hat * a[0]
            second = between(value / 4, second.lower(), second.upper())
        self.second = second
        first = between((k[1] + a[1]) / 2, 0, a[1])
        rise = between(hull(3 * square(first) / a[1] - 2 * first, first), -a[1] / 3, a[1])
        first = between((k[2] + 2 * a[2]) / 3, 0, a[2])
        bend = hull(6 * square(first) / a[2] - 6 * first + a[2], a[2])
        bend = between(bend, -a[2] / 2, a[2])
        self.q = derivatives(a, t, c, w, order)
        self.k = derivatives(k, t, c, w, min(order, 3))
        self.m = derivatives([second, rise, bend], t, c, w, 2)
        # Sums of the absolute values of the terms
        self.size = derivatives(a, t, -abs(c), w, order, absolute=True)


def derivatives(
    g: list[arb], t: arb, c: arb, w: arb, order: int, absolute: bool = False
) -> list[arb]:
    """The derivatives of ``sin(omega) I_0`` for the scaled moments ``g`` of ``I_0, I_1, ...``."""
    s = -1 if not absolute else 1
    if absolute:
        c = -c
    t2, w2 = square(t), square(w)
    out = [t * g[0], w * (c * g[0] + t2 * g[1])]
    out.append(s * t * g[0] + w2 * t * (3 * c * g[1] + t2 * g[2]))
    if order > 2:
        third = 3 * square(c) * g[1] + 6 * c * t2 * g[2] + square(t2) * g[3]
        out.append(w * (s * c * g[0] + s * 4 * t2 * g[1]) + w * w2 * third)
    if order > 3:
        fourth = 15 * square(c) * g[2] + 10 * c * t2 * g[3] + square(t2) * g[4]
        value = t * g[0] + s * w2 * t * (15 * c * g[1] + 10 * t2 * g[2])
        out.append(value + square(w2) * t * fourth)
    return out


# ---------------------------------------------------------------------------
# One geodesic
# ---------------------------------------------------------------------------


def series_rest(order: int) -> arb:
    """``sum_{j >= 3} C_j (e^2 / 4)^j w_j``.

    ``w_j`` is the sum of the absolute coefficients of ``D_(order-1) ... D_0 z^j``. Terms beyond
    ``j = 40`` are smaller than the factor at the end.
    """
    total = arb(0)
    for j in range(3, 41):
        w = Fraction(1)
        for i in range(order):
            w *= 1 + Fraction(2 * j, i + 1)
        total += catalan(j) * (E2 / 4) ** j * fmpq(w.numerator, w.denominator)
    return total * (1 + arb(2) ** -60)


class Polynomials:
    """Errors of the polynomials in ``y = sin(beta)^2`` that replace the integrands in ``dromic``.

    They are the partial sums of the expansions of the Taylor polynomials of degree 8 in ``e^2 z``,
    ``z = 1 - y``, in the Chebyshev polynomials ``T_n(2 y - 1)``.
    """

    def __init__(self) -> None:
        x = E2 / 4

        def coefficient(n: int, term: Callable[[int], arb]) -> arb:
            # z^j has the coefficient 2^(1 - 2 j) binomial(2 j, j - n) of T_n, up to the sign
            values = (
                term(j) * arb(2) ** (1 - 2 * j) * math.comb(2 * j, j - n) for j in range(n, 41)
            )
            return sum(values, arb(0)) * (1 + arb(2) ** -60)

        def longitude(j: int) -> arb:  # 1 / (1 + w) = sum_j C_j (e^2 z / 4)^j / 2
            return arb(catalan(j)) / 2 * x**j

        def length(j: int) -> arb:  # w = 1 - 2 sum_j C_(j-1) (e^2 z / 4)^j
            return 2 * arb(catalan(j - 1)) * x**j

        rest = sum((longitude(j) for j in range(9, 41)), arb(0)) * (1 + arb(2) ** -60)
        self.rest = rest
        self.terms = {n: coefficient(n, longitude) for n in range(3, 9)}
        self.degree2 = sum(self.terms.values(), arb(0)) + rest
        self.degree4 = sum((self.terms[n] for n in range(5, 9)), arb(0)) + rest
        self.degree5 = sum((self.terms[n] for n in range(6, 9)), arb(0)) + rest
        self.powers = {j: longitude(j) for j in range(9, 41)}
        self.length5 = sum((coefficient(n, length) for n in range(6, 9)), arb(0))
        self.length5 += sum((length(j) for j in range(9, 41)), arb(0)) * (1 + arb(2) ** -60)

    def derivative(self, order: int) -> arb:
        """Bound for a derivative of the error of the polynomial of degree 5 between 0 and 1.

        The derivatives of ``T_n`` are largest at the ends of the interval.
        """
        total = arb(0)
        for n in range(6, 9):
            top = Fraction(2**order)
            for i in range(order):
                top *= Fraction(n * n - i * i, 2 * i + 1)
            total += self.terms[n] * exact(top)
        for j, value in self.powers.items():
            total += value * math.perm(j, order) * (1 + arb(2) ** -50)
        return total

    def bend(self) -> arb:
        """Bound for the derivative of the error of the polynomial of degree 2 between 0 and 1."""
        total = sum((term * 2 * n * n for n, term in self.terms.items()), arb(0))
        rest = sum((value * j for j, value in self.powers.items()), arb(0))
        return total + rest * (1 + arb(2) ** -50)

    def rate(self, straight: arb, bent: arb, largest: float) -> arb:
        """Bound for the derivative of the integral with the polynomial of degree 2.

        ``straight`` and ``bent`` are the factors of ``r`` and of ``(y r)'``, where ``r`` is the
        error of the polynomial, and ``largest`` is an upper bound of ``y``.
        """
        total = self.terms[3] * (straight + bent * largest_slope(largest))
        for n in range(4, 9):
            total += self.terms[n] * (straight + bent * (1 + 2 * n * n))
        return total + self.rest * (straight + bent)


def largest_slope(x: float) -> arb:
    """Bound of ``|(y T_3(2 y - 1))'| = |128 y^3 - 144 y^2 + 36 y - 1|`` for ``0 <= y <= x``."""
    # 1 at y = 0, less than 1.62 at the first extremum, and less than 3.62 at the second one
    end = abs(((128 * x - 144) * x + 36) * x - 1) * (1 + 1e-9)
    known = [1.0, end]
    if x > 0.1584:
        known.append(1.62)
    if x > 0.5914:
        known.append(3.62)
    return arb(max(known))


REST = [series_rest(order) for order in range(5)]
REST[1] = REST[0]  # |D_0 z^j| <= 1
POLYNOMIALS = Polynomials()


class Far:
    """Bounds for all pairs in a box with ``16 (1 + cos(sigma)) >= b`` at ``omega = lambda``.

    The parameters are ``b = cos(beta_1) cos(beta_2)``, ``theta = cos(omega / 2) / m``, and ``m^2 =
    (1 + cos(sigma)) / (2 b)`` at ``omega = lambda``. ``e`` is an interval of ``e^2 / 2``.
    """

    # Largest distance of the points next to omega_0 from it, and the changes that it causes
    reach = arb("5e-7")

    def __init__(self, b: arb, theta: arb, m2: arb, e: arb) -> None:
        top = e.upper()
        nu2 = between(square(theta) * m2, 0, 1)  # cos(omega / 2)^2
        c = 2 * nu2 - 1
        t = between(2 * theta * root(1 - nu2), 0, 2)
        share = between(1 - square(theta), 0, 1)
        free = between(1 - b * (1 + share * m2), 0, 1)
        r, m = root(b), root(m2)
        at = Arc(b, t, c, m2, share, free)
        er, w = e * r, at.w

        # The start v0 = e b^(1/2) t v
        g = at.a[0] + e * at.mean / 2
        slopes = at.q[1] + er * (square(at.q[1]) + at.q[0] * at.q[2] / 2)
        v = g * (1 + er * slopes)
        v0 = er * t * v
        v0 = between(v0, 0, v0.upper())
        cv, sv = v0.cos(), v0.sin()
        half_sine, half_cosine = (v0 / 2).sin(), (v0 / 2).cos()
        s = t * m
        drop = (s * half_cosine + c * half_sine) * half_sine / m2
        drop = between(drop, 0, drop.upper())
        # sin(omega_0) / sin(lambda)
        turn = cv + c * w * er * v * (1 - hull(arb(0), square(v0) / 6))
        turn = between(turn, 0, turn.upper())
        shrink = root(1 - drop)
        t0, c0 = t * turn / shrink, c * cv - s * sv
        m20, share0 = m2 * square(shrink), share / square(shrink)
        # All points within the distance reach
        small = 40 * self.reach
        t0 = between(t0 + around(small), 0, t0.upper() + small)
        c0 = between(c0 + around(self.reach), -1, 1)
        m20 = m20 + around(self.reach)
        share0 = between(share0 + around(small), 0, 1)
        near = Arc(b, t0, c0, m20, share0, free)
        way = Arc(b, hull(t, t0), hull(c, c0), hull(m2, m20), hull(share, share0), free, 4)

        # delta = lambda_12 - lambda(omega_0) = b^(1/2) e^3 t d
        d = at.second / 2 + hull(arb(0), REST[0] / square(top)) * at.a[0]
        d += (at.k[1] / 2 + e / 2 * at.m[1] + around(REST[1] / top * at.size[1])) * r * v
        d += e * b * r * g * at.q[1] * (square(at.q[1]) + at.q[0] * at.q[2] / 2)
        d += e * b / 2 * at.q[2] * t * g * (at.mean / 2 + r * g * slopes * (2 + er * slopes))
        d += e * b / 4 * (at.k[2] + e * at.m[2] + around(2 * REST[2] / top * at.size[2])) * t * v**2
        third = at.q[3] + e / 2 * at.k[3] + around((3 * top**2 / 2 + REST[3]) * at.size[3])
        d += e * b * r / 6 * third * t**2 * v**3
        fourth = way.q[4] + around((2 * top + 3 * top**2 + REST[4]) * way.size[4])
        d += square(e * b * square(v)) / 24 * fourth * t**3

        # Derivatives of Gamma next to omega_0
        rest = around(REST[1] * near.size[1])
        first = er * (near.q[1] + e / 2 * near.k[1] + e**2 / 2 * near.m[1] + rest)
        extra = near.k[2] / 2 + e / 2 * near.m[2] + around(REST[2] / top * near.size[2])
        second = er * (near.q[2] + e * extra)
        rest = around((3 * top**2 / 2 + REST[3]) * near.size[3])
        third = er * (near.q[3] + e / 2 * near.k[3] + rest)
        slope = 1 - first
        if not slope > arb(1) / 2:
            raise ValueError("the bound of the slope is too weak")
        u = 1 / slope

        # The place tau (1 + bow) after the step, with bow = e q'' tau u / 2
        tau = abs(e**3 * r * t * d * u)
        curve = er * near.q[2]
        bow = abs(curve) * u * tau / 2
        if not (tau * (1 + bow)).upper() < self.reach:
            raise ValueError("the bound of the distance is too weak")
        self.residual = abs(e * er * extra) + tau * abs(third) / 3 * (1 + bow) ** 3
        self.residual += tau * abs(curve * second) * u * (1 + bow / 2)
        self.residual *= square(tau) / 2

        # Length, relative to a sigma
        p, hat, a0 = near.p, near.hat, near.a[0]
        cosine = 2 * p - 1
        chi = between(1 - b * hat, 0, 1)
        scaled = abs(e**3 * d) / turn  # |delta| m / (b^(1/2) sin(omega_0))
        inner = abs(c0 - hat * cosine)
        gap = at.q[2] * v0 + way.q[3] * square(v0) / 2 + e / 2 * near.k[1] + e**2 / 2 * near.m[1]
        gap = er * (gap + around(REST[1] * near.size[1])) + square(first) * u
        bend = b * r * hat * inner * near.w / a0
        cubic = scaled**3 * square(b) * hat / (6 * a0)
        length = bend * square(scaled) / 2 * abs(gap)
        length += cubic * (chi * square(t0) + 3 * hat * inner * abs(cosine) * near.w**2) * u**2
        length += cubic * inner * t0 * near.w * abs(second) * u**3
        unit = (1 + 20 * self.reach) / (1 - FLATTENING)  # from a sigma to the length
        self.length = length * unit

        # The polynomials of dromic: degree 5 for the longitude and the length, and degree 2 for the
        # slope and for delta in the length
        rate = POLYNOMIALS.rate(
            abs(c0) * a0, square(t0) * near.a[1], min(1.0, float(chi.upper()) * (1 + 1e-12))
        )
        rate = 2 * er * near.w * rate
        other = 1 / (slope - around(rate))
        shift = 2 * er * t0 * a0 * POLYNOMIALS.degree5 + tau * rate
        self.residual_polynomials = self.residual + shift * other * slope * (1 + arb("1e-5"))
        rough = 2 * e * a0 * POLYNOMIALS.degree2
        length = bend / 2 * (1 + abs(er * slopes)) * rough * (2 * scaled + rough)
        length += POLYNOMIALS.length5 + 2 * e * b * hat * POLYNOMIALS.degree4
        self.length_polynomials = self.length + length * unit

    def proved(self) -> bool:
        """Whether all claims hold in the box."""
        return bool(
            self.residual < CLAIM
            and self.length < CLAIM
            and self.residual_polynomials < CLAIM_POLYNOMIALS
            and self.length_polynomials < CLAIM_POLYNOMIALS
        )


def far_boxes(e: arb) -> int:
    """Prove the claims for ``1/32 <= m^2 <= 4``. Returns the number of boxes.

    The boxes begin a little below ``1/32``, because ``dromic`` decides by rounded numbers which
    pairs are next to the antipode.
    """
    count, parts = 0, [(0.0, 1.0, 0.0, 1.0, (1 - 2**-40) / 32, 4.0)]
    while parts:
        b0, b1, t0, t1, m0, m1 = parts.pop()
        # cos(omega / 2)^2 = theta^2 m^2 <= 1, and b (1 + (1 - theta^2) m^2) <= 1
        if t0 * t0 * m0 > 1 + 1e-12 or b0 * (1 + max(0.0, 1 - t1 * t1) * m0) > 1 + 1e-12:
            continue
        try:
            box = (hull(arb(b0), arb(b1)), hull(arb(t0), arb(t1)), hull(arb(m0), arb(m1)))
            if Far(*box, e).proved():
                count += 1
                continue
        except (ValueError, ZeroDivisionError):
            pass
        size = ((b1 - b0) / max(b1, 0.05), 2 * (t1 - t0), 1.5 * math.log(m1 / m0))
        if max(size) < 1e-4:
            raise ArithmeticError(f"no proof near b = {b0}, theta = {t0}, m^2 = {m0}")
        if size[0] == max(size):
            x = (b0 + b1) / 2
            parts += [(b0, x, t0, t1, m0, m1), (x, b1, t0, t1, m0, m1)]
        elif size[1] == max(size):
            x = (t0 + t1) / 2
            parts += [(b0, b1, t0, x, m0, m1), (b0, b1, x, t1, m0, m1)]
        else:
            x = math.sqrt(m0 * m1)
            parts += [(b0, b1, t0, t1, m0, x), (b0, b1, t0, t1, x, m1)]
    return count


def far_rest() -> tuple[arb, arb]:
    """Simple bounds of both errors for ``m >= 2``, where ``b <= 1/(1 + m_0^2) <= 1/4``.

    Every derivative is at most the sum of the absolute values of its terms for ``b = 0`` and
    ``m = 2``, times the largest value of ``|D_(k-1) ... D_0 z^j|``, ``j <= 2``.
    """
    a, w = arc_moments(0.0), arb(1) / 2
    size = [a[0] * w]
    size.append(size[0] + a[1] * w**3)
    size.append(2 * (size[0] + 3 * a[1] * w**3 + a[2] * w**5))
    size.append(3 * (size[0] + 4 * a[1] * w**3 + 6 * a[2] * w**5 + a[3] * w**7))
    r, more = arb(1) / 2, 1 + 2 * E  # the rest of the series is smaller than the first two terms
    v = size[0] * more * (1 + E * (size[1] + size[2]))
    # delta <= b^(1/2) e^3 sin(omega) d
    d = size[0] / 2 + r * v * size[1] / 2 + 20 * E * size[2] ** 2 + 20 * E * size[3]
    slope = 1 - E * r * more * size[1]
    tau = r * E**3 * d / slope
    curve = E**2 * r * size[2] + tau * E * r * (size[3] + size[2] ** 2) * 2
    residual = square(tau) / 2 * curve
    gap = E * r * size[2] * E * r * v + E**2 * r * size[1] + square(E * r * size[1]) * 2
    # hat <= 1, |c - hat C| <= 2, the first moment is at least 1/m, and b m^2 <= 1
    length = r**3 * 2 * square(2 * E**3 * d) * gap + r**4 * (2 * E**3 * d) ** 3 * 8
    return residual * more, length * more


# ---------------------------------------------------------------------------
# One formula for all pairs
# ---------------------------------------------------------------------------


class Numbers:
    """The numbers in the proof for one formula. Every method proves the inequalities of one step.

    Each inequality compares two numbers, the largest value that a term can take and the rounded
    value in the paper. All numbers belong to the largest flattening, and factors of ``b <= 1`` are
    left out. ``m``, ``M``, ``P``, ``v``, ``rho``, and ``eta`` are those of the proof.
    """

    rest = arb("0.00175")  # bound of r - epsilon and of the derivatives of r, over epsilon
    # Bounds of the first four derivatives of Gamma: a factor, and the coefficients of the powers
    # of 1/m^2 behind it
    plain = (
        (arb("0.01631"), (1,)),
        (arb("0.01092"), (1, Fraction(7, 2))),
        (arb("0.01095"), (Fraction(9, 2), Fraction(51, 4))),
        (arb("0.01101"), (1, Fraction(55, 2), Fraction(123, 2))),
    )
    relative = (arb("1.63"), arb("4.4"), arb("16.5"))  # of lambda'', ..., over M^k lambda'
    local = (arb(5) / 3, arb(9) / 2, arb("17.1"))  # the same around the solution

    def __init__(self) -> None:
        self.count = 0
        self.leading = PI * E
        self.small = self.leading * self.rest

    def need(self, value: arb, bound: arb | str) -> arb:
        """Prove ``value <= bound`` and return the bound."""
        bound = arb(bound)
        self.count += 1
        if not value <= bound:
            raise ArithmeticError(f"no proof for {value} <= {bound}")
        return bound

    def integrand(self) -> None:
        """The function ``r`` and its derivatives at ``z = 1``, where they are largest."""
        self.need(self.leading, "0.010834")
        self.need(self.small, "1.9e-5")
        z = arb_series([1, 1], prec=5)
        r = arb_series([E2], prec=5) / (1 + (1 - E2 * z).sqrt())
        self.need(r[0] - E, self.rest * E)
        for k in range(1, 5):
            self.need(r[k] * math.factorial(k), self.rest * E)

    def derivatives(self) -> None:
        """The derivatives of ``X I_0`` as polynomials in ``X``, ``Y``, and the moments ``I_k``."""
        terms = {(1, 0, 0): 1}
        for order, (factor, wanted) in enumerate(self.plain, 1):
            new: dict[tuple[int, int, int], int] = {}
            for (p, q, k), c in terms.items():
                for key, value in (
                    ((p - 1, q + 1, k), p * c),
                    ((p + 1, q - 1, k), -q * c),
                    ((p + 1, q, k + 1), c),
                ):
                    if value:
                        new[key] = new.get(key, 0) + value
            terms = new
            # |X| <= 2 b m, |Y| <= b, and I_k <= k! PI / (2^(k+1) (b^(1/2) m)^(2k+1))
            sizes: dict[int, Fraction] = {}
            for (p, _, k), c in terms.items():
                size = Fraction(abs(c) * 2**p * math.factorial(k), 2 ** (k + 1))
                sizes[2 * k + 1 - p] = sizes.get(2 * k + 1 - p, Fraction(0)) + size
            found = [sizes[j] for j in sorted(sizes)]
            scale = Fraction(3, 2) if order == 1 else Fraction(1)
            if found != [scale * c for c in wanted]:
                raise ArithmeticError(f"other coefficients: {found}")
            top = 1 + (2, 4, 6, 9)[order - 1] * self.rest
            self.need(self.leading * top * exact(scale), factor)

    def near_antipode(self) -> None:
        """Pairs with ``m <= 1/4``, where ``M >= 4``."""
        s, tail = arb(16) / 15, []
        for order, (factor, coefficients) in enumerate(self.plain, 1):
            powers = sum(exact(c) * s**j for j, c in enumerate(coefficients))
            tail.append(factor * powers * (s.sqrt() if order % 2 else 1))
        bounds = ("0.0169", "0.0517", "0.205", "1.11")
        tail = [self.need(x, y) for x, y in zip(tail, bounds, strict=True)]
        # Bounds of S', of S / sin(sigma), and of |S'| / sin(sigma), over M, M, and M^2
        a = self.need(s.sqrt() / 2, "0.5165")
        k, kk = s / 2, s / 4
        self.need(s * s.sqrt() / 2, "0.56")
        third = self.need(3 * kk + 3 * k * 3 * k + 3 * k**2, "4.22")
        self.need(9 * kk + 9 * k**2 + 6 * k**2, "6.67")
        self.need(6 * k + 6 * a + 6 * k, "9.5")
        fourth = 27 * kk * k + 9 * k * kk + 3 * k * (3 * kk + 12 * k**2) + 18 * k**3 + 6 * k**3
        fourth = self.need(fourth, "15.51")
        # The slope: d Gamma_pi / dS lies next to PI epsilon, and S' is at least -0.56 m
        q = self.leading * (1 + 2 * self.rest)
        self.need(tail[0] + 2 * q * arb("0.56") / 4, "0.02")
        # w = PI epsilon_1 |S'| / P
        w = self.need(self.rest / (1 - 2 * self.rest), "0.00176")
        m, linear = arb(4), arb("1.6")
        # The higher derivatives: the coefficient of P and the rest, for M = 4
        bends = [
            (linear * m + 5 * w * a * m, q + tail[1]),
            (
                2 + third * m**2 + 15 * w * (1 + linear * a * m**2) + 19 * w * a**2 * m**2,
                linear * m * q + tail[2],
            ),
            (
                arb("9.5") * m
                + fourth * m**3
                + 5 * w * (a * m * (8 + (4 * third + 3 * linear**2) * m**2) + 10 * linear * m)
                + 114 * w * a * m * (1 + linear * a * m**2)
                + 78 * w * a**3 * m**3,
                (2 + arb("6.67") * m**2) * q + 15 * self.small + tail[3],
            ),
        ]
        for k_, ((factor, more), bound) in enumerate(zip(bends, self.relative, strict=True), 1):
            self.need(factor / m**k_, bound)
            self.need(more / m**k_, bound * arb("0.98"))
        self.need(2 * linear * a + 5 * a**2, 3)
        self.need(2 + 4 * (1 + arb(7) / 2 * s), 21)
        self.need((2 * linear + 5 * a) * w, "0.0102")
        self.need(21 * self.small, "0.0004")
        self.need(arb("0.0102"), arb(1) / 90)

    def everywhere(self) -> None:
        """Pairs with ``m >= 1/4``, and places around the solution."""
        slope = 1 - 4 * self.plain[0][0]
        self.need(arb("0.93"), slope)
        for m in (arb(1), arb(4)):  # the quotients are convex functions of M
            for (factor, coefficients), k, bound in zip(
                self.plain[1:], (1, 2, 3), self.relative, strict=True
            ):
                powers = sum(exact(c) * m ** (2 * j) for j, c in enumerate(coefficients))
                self.need(factor * powers * (m if k == 2 else 1) / m**k / slope, bound)
            self.need(4 * self.small * (1 + arb(7) / 2 * m**2) / m / slope, arb(1) / 90)
        for k, (x, y) in enumerate(zip(self.relative, self.local, strict=True), 1):
            self.need(x / arb("0.99") ** k, y)
        self.need(1 / arb("89.1"), arb(1) / 89)
        self.need((arb(1) / 15).exp(), 1 + arb(2) / 15)
        self.need(1 + arb(10) / 3 / 90, "1.04")

    def one_step(self) -> None:
        """The error of one step from a place ``x`` with ``M |x - omega_*| <= 1/200``."""
        near = arb("1.04")
        bend = self.need((arb(5) / 3 + arb(1) / 89) / 2, "0.84")
        more = self.need(1 + bend * near / 200, "1.0044")
        cubic = arb(5) / 6 * bend * (1 + more) + arb(3) / 4 * near * more**3
        self.need(cubic, "2.2")
        self.need(near, "1.1")
        self.need(near**2 / 2, "0.6")

    def far(self) -> tuple[arb, arb, arb]:
        """The center and the step away from the antipode."""
        v = self.need(self.leading * (1 + self.rest), "0.010854")  # over b^(1/2)
        low = arb("0.17")
        self.need(low, 1 / arb(32).sqrt() - arb("0.006"))
        self.need(2 * arb(2).sqrt(), 1 / low)
        turn = 1 + PI / 2 / low
        curve = self.need(1 + arb(7) / 2 / low**2, "122.2")
        slope = self.need(E * turn, "0.0354")
        bow = self.need(self.leading * curve * v / 2, "0.0072")
        eta = self.need(slope * (slope + self.rest) + bow + self.rest, "0.0103")
        self.need(1 / (1 - eta) * eta / 2, "0.0053")
        scale = self.need(2 * (1 + eta), "2.03")
        big = 1 / low  # M b^(1/2)
        rate = self.need((1 + self.plain[0][0] / low) * arb("1.04"), "1.14")
        gap = self.need(4 * self.small * curve, "0.0093")
        two, three = arb("1.04") ** 2 * v, arb("1.04") ** 3 * v**2
        k = (
            self.need(gap / 2 * two * v, "6e-7"),
            self.need(arb("2.2") * big**2 * rate * three * v, "1.3e-4"),
            self.need(arb("1.1") * big * two / 178, "4.3e-4"),
            self.need(arb("1.1") * arb("2.2") * big**2 * three, "0.012"),
        )
        sine = self.need(PI / 2 / low * arb("1.0001"), "9.25")
        arc = self.need((1 + self.rest) * E, "0.00346")
        # E v^3 over the arc, with 1/sin(sigma) <= sine / (b sigma) and v <= arc b^(1/2) sigma
        total = 7 * sine**2 * arc**3 + arb(5) / 3 * big * 2 * sine * arc**3 * PI
        total = self.need(rate * total, "5.6e-5")
        length = self.need(arb("0.6") * total / (1 - FLATTENING), "3.5e-5")
        self.need(scale * v / low, "0.509")
        return self.results(k, length, eta, scale)

    def near(self) -> tuple[arb, arb, arb]:
        """The center and the step next to the antipode, where ``m^2 <= b / 30``."""
        m2 = arb(1) / 30
        rho = self.need((4 * m2 * (1 + m2)).sqrt(), "0.3713")
        reach = self.need(2 * (1 + m2).sqrt(), "2.0331")  # M rho
        wide = arb("0.26")
        self.need(((1 + m2) / (1 - m2)).sqrt(), 1 + 4 * wide * m2)
        self.need(1 / (1 - m2), 1 + 4 * wide * m2)
        first = wide * rho * self.leading * (1 + self.rest)
        second = self.small / 4 * rho
        third = E * (wide * rho**2 + self.rest * (1 + wide * rho**2))
        error = self.need(first + second + third, "0.00119")
        eta = arb("0.0013")
        growth = arb("0.00129")
        self.need(growth, (1 - E) * eta)
        self.need(growth, eta / (1 + eta) ** 3)
        self.need(error, growth)
        self.need(self.rest / 2, "0.0009")
        self.need(4 * eta / (1 - eta), "0.0053")
        scale = self.need((1 + eta) / 4, "0.2504")
        self.need(reach * eta, arb(1) / 200)
        big = arb(30).sqrt()
        more = 1 / (1 - reach * eta / 2)
        q = self.leading * (1 + 2 * self.rest) * arb("0.5165")
        rate = self.need(q * more + arb("1.02") / big, "0.2")
        # |theta| <= (1 + 6.78 eta) |x - omega_*|
        self.need(arb(10) / 3 * reach, "6.78")
        size = self.need(1 + arb("6.78") * eta, "1.0089")
        mt = self.need(reach * size, "2.052")
        # (1 + 1.02 eta)^2 (1 + 6.78 eta)^2 <= 1 + 15.7 eta
        self.need(more, 1 + arb("1.02") * eta)
        self.need(((1 + arb("1.02") * eta) * (1 + arb("6.78") * eta)) ** 2, 1 + arb("15.7") * eta)
        square_term = self.small / 2 * (3 * reach**2 + 21 * rho**2)
        k = (
            self.need(square_term, "1.45e-4"),
            self.need(arb("15.7") * square_term + arb("2.2") * rate * mt**3, 4),
            self.need(arb("1.1") * mt * size / 178, "0.014"),
            self.need(arb("1.1") * arb("2.2") * mt**2 * size, "11.3"),
        )
        sine = self.need(more / (2 * (1 - arb(1) / 29).sqrt()), "0.51")
        bend = self.need(1 / big**2 + 6 * sine**2 + arb(5) / 3 * 2 * sine, "3.295")
        total = self.need(rate * bend, "0.66")
        self.need(2, (1 - FLATTENING) * (-arb(14) / 15).acos())
        length = self.need(arb("0.6") * total * reach**3 / 2, "1.68")
        self.need(reach * (1 + eta) / 4, "0.509")
        return self.results(k, length, eta, scale)

    def results(self, k: tuple[arb, ...], length: arb, eta: arb, scale: arb) -> tuple[arb, ...]:
        """Errors after a step from ``3.2e-10 W``, and after two steps from the center."""
        start = self.need(arb("3.2e-10") * scale, "6.5e-10" if scale > 1 else "8.02e-11")
        place = self.need(k[2] * eta**2 + k[3] * eta**3, "6e-8")
        found = []
        for x in (start, place):
            found += [k[0] * x**2 + k[1] * x**3, length * x**3]
        return tuple(found)

    def samples(self) -> arb:
        """Error of the quotient of four samples in units of ``W``, from Rolle's theorem."""
        mw = arb("0.509")
        ratio = 1 + arb(10) / 3 * mw / 64
        low = -self.need(-1 / ratio, "-0.974")
        high = self.need(ratio, "1.027")
        two = self.need(self.local[0] * mw * ratio, "0.871")
        three = self.need(self.local[1] * mw**2 * ratio, "1.197")
        four = self.need(self.local[2] * mw**3 * ratio, "2.315")
        size = self.need(high / 64, "0.0161")
        # Largest values A of |Q|, B of |Q'|, and C = |Q''|, in units of |u|:
        #   low A <= 1 + size B + low B / 64
        #   2 low B <= size C + two A + 2 low C / 64
        #   3 low C <= 3 two B + three A
        # First C and B in units of A
        c1, c0 = two / low, three / (3 * low)
        d = size / (2 * low) + arb(1) / 64
        b = (two / (2 * low) + d * c0) / (1 - d * c1)
        c = c1 * b + c0
        a = 1 / (low - (size + low / 64) * b)
        fourth = self.need(a * (6 * c * two + 4 * b * three + four), "9.3")
        error = fourth / 24 * HALF_WIDTH**4 / 8
        self.need(error, CLAIM_PLACE)
        return error

    def polynomials(self, exact_error: arb) -> tuple[arb, arb]:
        """Errors after two geodesics next to the antipode, with polynomials for the integrands.

        If a polynomial of degree 5 takes the place of ``1 / (1 + w)``, the geodesics belong to
        another function. The proof uses the integrand only through the bounds of its first four
        derivatives, which hold for the polynomial as well. At the solution of the other function
        the longitude differs by at most ``e^2 pi`` times the error of the polynomial. A polynomial
        of degree 2 in the slope changes the slope by at most ``M`` times a small number, and the
        last step has at most the length ``4.9e-8 rho`` with ``M rho <= 2.0331``. The relative error
        of the length contains the errors of both integrands.
        """
        r = arb_series([E2], prec=5) / (1 + (1 - E2 * arb_series([1, 1], prec=5)).sqrt())
        for k in range(5):
            error = self.need(E2 * POLYNOMIALS.derivative(k), arb("1e-9") * E)
            largest = r[k] * math.factorial(k) - (E if k == 0 else 0)
            self.need(largest + error, self.rest * E)
        slope = E2 * PI / 2 * POLYNOMIALS.rate(arb(1), arb(1), 1.0)
        eta = arb("0.0013")
        last = self.need(arb("0.014") * eta**2 + arb("11.3") * eta**3, "4.9e-8")
        change = exact_error + E2 * PI * POLYNOMIALS.degree5
        change += last * arb("2.0331") * slope * arb("1.01")
        self.need(change, CLAIM_POLYNOMIALS)
        stretch = (POLYNOMIALS.length5 + E2 * POLYNOMIALS.degree4) / (1 - FLATTENING)
        length = change / arb("2.5") + stretch
        self.need(length, CLAIM_POLYNOMIALS)
        return change, length

    def program(self) -> dict[str, arb]:
        """The numbers of ``paper/rounding_bound`` for pairs next to the antipode, except for those
        around the cusps (:meth:`cusps`).

        A rounded start lies within ``0.0014 rho`` of the solution, and the step from there leads to
        a place within ``7e-8 rho`` of it in exact arithmetic. The formula for the length then has
        an error of ``1.68 (d / rho)^3`` of the length at a place in the distance ``d``. The program
        differs from it in three details: it takes the slope ``lambda'`` from the first place, the
        missing longitude ``delta`` from a polynomial of degree 2, and the integrals of the length
        from polynomials of the degrees 5 and 4.
        """
        # The computed start solves A(xi) = x for data x, g, and varpi with small relative errors.
        # In units of varpi, A(xi) = (1 - epsilon b) xi + xi / rho differs from pi - lambda by less
        # than 0.00119 rho + 0.0009 (g / rho)^2. If xi moves away from the solution by 0.0014 rho,
        # A changes by more than 0.00139 (rho + (g / rho)^2), and that is more than all errors.
        data = arb(DATA_ERROR)
        for rho, ratio in ((arb(CUSP), arb(0)), (arb(0), arb(SHARP))):
            free = (arb("0.00139") - arb("0.00119") - data) * rho
            free += (arb("0.00139") - arb("0.0009")) * ratio**2
            self.need(arb("2.4") * data, free)
        # The slope is e^2 (S' int P_5 + S (int P_2)'). Let D = P_2 - P_5. The integral of D over
        # half a revolution is a function of S^2 whose derivative is at most PI / 2 times that of D,
        # and the arc between the second point and the antipode is short. Relative to lambda':
        small, bent = POLYNOMIALS.degree2, POLYNOMIALS.bend()
        m2 = arb(1) / 29
        wide = PI / 4 / (1 - m2) ** 1.5
        short = arb("1.03") * small + 2 * m2.sqrt() * arb("0.38") * wide * (small + 2 * bent)
        slope = self.need(2 * bent / (1 - 2 * self.rest) + E2 * short / arb("0.9"), "2e-8")

        eta, reach = arb(START), arb("2.0331")
        self.need(reach * eta, arb(1) / 200)
        size = 1 + arb("6.78") * eta
        self.need(arb("1.0044") * size * eta, "0.00147")
        mt = reach * size
        place = arb("1.1") * mt * size / 178 * eta**2
        place += arb("1.1") * arb("2.2") * mt**2 * size * eta**3 + slope * size * eta
        # The polynomial of degree 5 moves the solution by its error over the slope, which is at
        # least 0.9 for rho > 1e-7 varpi and at least 0.99 varpi g^2 / rho^3 for g > 2e-4 rho
        moved = E2 * PI * POLYNOMIALS.degree5
        least = arb("0.99") * self.leading
        place += (moved / (arb("0.9") * arb(CUSP) * least)).max(moved / (arb(SHARP) ** 2 * least))
        place = self.need(place, "7e-8")
        # The slopes at both places
        turn = arb(10) / 3 * reach * arb("0.00147")
        turn = self.need(turn / (1 - turn) + slope, "0.0101")
        rough = self.need(E2 * PI * small, "8.8e-12")
        integrands = (POLYNOMIALS.length5 + E2 * POLYNOMIALS.degree4) / (1 - FLATTENING)
        integrands = self.need(integrands, CLAIM_POLYNOMIALS)
        return {"slope": slope, "place": place, "turn": turn, "rough": rough, "length": integrands}

    def cusps(self) -> arb:
        """Error of the length in meters around the cusps, ``rho < 1e-7 varpi`` and
        ``g < 2e-4 rho`` at the solution, where rounding errors can move the start by more than
        ``rho``. All lengths are in units of ``varpi``, which is at most ``0.010854 b^(1/2)``."""
        near, sharp, data = arb(CUSP), arb(SHARP), arb(DATA_ERROR)
        # A(xi) = (1 - epsilon b) xi + xi / rho differs from pi - lambda by this
        gap = lambda rho, ratio: arb("0.00119") * rho + arb("0.0009") * ratio**2  # noqa: E731
        low = (1 - sharp**2).sqrt() - gap(near, sharp)
        high = 1 + near + gap(near, sharp)
        # The computed start solves the same equation for data with small relative errors
        low, high = low * (1 - 3 * data), high * (1 + 3 * data)
        # Larger starts than this one would lead beyond the largest value
        start = arb("1.25") * near
        beyond = (1 - E) * start + (1 - (sharp * near / start) ** 2).sqrt()
        self.need(high, beyond)
        # cos(theta) >= low - xi for the direction theta of the start
        ratio = self.need((1 - (low - start) ** 2).sqrt(), "5.5e-4")
        rho = start / (1 - ratio**2).sqrt()
        missing = self.need((gap(rho, ratio) + 3 * data * high) * arb("0.010854"), "5.2e-12")
        # The limited step does not lead away from the solution, except for its rounding errors.
        # Then the first two derivatives of the length with respect to the longitude, S and
        # S' / lambda' <= 1 / (0.99 PI epsilon), leave this error
        after = missing * arb("1.05") + arb("1e-16")
        bend = 1 / (arb("0.99") * self.leading)
        rough = E2 * PI * POLYNOMIALS.degree2
        error = 6378137 * bend * (after**2 + arb("1.05") * (after + rough) ** 2) / 2
        return self.need(error, "1e-12")

    def prove(self) -> dict[str, arb]:
        """All steps in the order of the proof."""
        self.integrand()
        self.derivatives()
        self.near_antipode()
        self.everywhere()
        self.one_step()
        errors = [x.max(y) for x, y in zip(self.far(), self.near(), strict=True)]
        bounds = (CLAIM_LONGITUDE, CLAIM_LENGTH, CLAIM_LONGITUDE_TWICE, CLAIM_LENGTH_TWICE)
        for error, bound in zip(errors, bounds, strict=True):
            self.need(error, bound)
        names = ("longitude", "length", "longitude_twice", "length_twice")
        return {"place": self.samples(), **dict(zip(names, errors, strict=True))}


def exact(x: Fraction | int) -> arb:
    """A fraction as an interval."""
    x = Fraction(x)
    return arb(x.numerator) / x.denominator


def two_series(points: int = 96, terms: int = 12, prec: int = 200) -> dict[str, arb]:
    """Sums of the coefficients of the two series in the conformal latitude ``x`` on WGS84.

    The series are ``phi - x = sum p_n sin(2 n x)`` and ``mu(phi) / m - x = sum q_n sin(2 n x)``,
    where ``mu`` is the length of the meridian and ``m`` its mean rate. The estimate by hand gives
    ``|p_n| <= 0.72 r^n`` and ``|q_n| <= 3.4 r^n`` with ``r = exp(-4.22)``. The first coefficients
    follow from equally spaced values of ``x``, and the same bounds contain the error of these sums.
    """
    old, ctx.prec = ctx.prec, prec
    f = arb(10**9) / 298257223563
    e2 = f * (2 - f)
    e = e2.sqrt()
    start = e * (6 * e).atanh()
    shift = 6 * start / (2 - start.cosh() - 6 * start.sinh())
    if not (shift < arb("0.36") and arb(6).acosh() - arb("0.36") > arb("2.11")):
        raise ArithmeticError(f"no strip for the series: {shift}")

    def elliptic(phi: arb) -> arb:
        return acb.elliptic_e_inc(acb(phi), acb(e2)).real

    def latitude(x: arb) -> arb:
        """The geodetic latitude for ``0 < x < pi / 2``."""
        y = x.sin()
        t = y.mid()
        for _ in range(60):
            t = (y.atanh() + e * (e * t).atanh()).tanh().mid()
        # The derivative 1 / (1 - t^2) - e^2 / (1 - e^2 t^2) of the difference is larger than 0.99
        difference = t.atanh() - e * (e * t).atanh() - y.atanh()
        return (t + around(abs(difference) / arb("0.99"))).asin()

    def length(phi: arb) -> arb:
        return elliptic(phi) - e2 * phi.sin() * phi.cos() / (1 - square(e * phi.sin())).sqrt()

    quarter = arb.pi() / 2
    mean = elliptic(quarter) / quarter
    xs = [quarter * (2 * j + 1) / points for j in range(points)]
    lower = [latitude(x) for x in xs[: points // 2]]
    phi = lower + [arb.pi() - value for value in reversed(lower)]
    half = [length(value) / mean for value in lower]
    mu = half + [arb.pi() - value for value in reversed(half)]
    r = (-arb("4.22")).exp()
    sums = []
    for values, size in ((phi, arb("0.72")), (mu, arb("3.4"))):
        coefficients = []
        for n in range(1, terms + 1):
            total = sum(
                ((v - x) * (2 * n * x).sin() for v, x in zip(values, xs, strict=True)), arb(0)
            )
            coefficients.append(2 * total / points + around(2 * size * r ** (points - n) / (1 - r)))
        first = terms + 1
        rest = size * r**first / (1 - r)
        weighted = 2 * size * r**first * (first / (1 - r) + r / square(1 - r))
        sums.append((coefficients, rest, weighted))
    (p, rest, _), (q, _, weighted) = sums
    result = {
        "latitude": sum((abs(c) for c in p[6:]), rest),
        "length": sum((2 * n * abs(c) for n, c in enumerate(q[6:], 7)), weighted),
        "length_all": sum((2 * n * abs(c) for n, c in enumerate(q, 1)), weighted),
    }
    ctx.prec = old
    return result


def end_point(pieces: int = 48) -> dict[str, arb]:
    """Errors of the arc and of the longitude at the end of a geodesic with a given length.

    The length in units of ``a`` is the integral ``I`` of ``w`` over the arc. The solver evaluates
    it at the arc ``u = t (1 + nu)`` for ``t = s / a <= 4 (1 - f)``, where ``1 + nu`` contains three
    terms of the reciprocal of the mean of ``w``. The defect ``x = t - I(u)`` consists of the error
    of this reciprocal and of the periodic part of ``I``. The solution is the value of the inverse
    function of ``I`` at ``t``, and Taylor's formula at ``I(u)`` with four terms gives it with an
    error of at most ``max |c_5| x^5``, where ``c_5`` is the fifth coefficient at places in between.
    One product of the fourth coefficient is left out.
    """
    f = arb(10**9) / 298257223563
    e2 = f * (2 - f)
    longest = 4 * (1 - f)
    # Mean of w - 1 = -2 sum_j C_(j-1) (e^2 y / 4)^j for y = 1 - chi sin(sigma)^2, by powers of chi
    mean = [arb(0)] * 21
    for j in range(1, 21):
        size = -2 * arb(catalan(j - 1)) * (e2 / 4) ** j
        for k in range(j + 1):
            part = Fraction((-1) ** k * math.comb(j, k) * math.comb(2 * k, k), 4**k)
            mean[k] += size * fmpq(part.numerator, part.denominator)
    m0, m1, m2 = mean[:3]
    r = 1 / (1 + m0)
    nu = (-m0 * r, -m1 * r**2, (m1**2 * r - m2) * r**2)
    tail = (e2 / 4) ** 20
    stretch, fifth, first = arb(0), arb(0), arb(0)
    for i in range(16):
        chi = hull(arb(i) / 16, arb(i + 1) / 16)
        m = sum((c * chi**k for k, c in enumerate(mean)), around(tail))
        # The first three terms of (1 + nu) (1 + m) - 1 cancel in exact arithmetic
        rest = sum((c * chi ** (k - 3) for k, c in enumerate(mean) if k > 2), around(tail))
        cubic = (nu[1] * m2 + nu[2] * m1) + nu[2] * m2 * chi + rest * (1 + hull(arb(0), nu[0]))
        stretch = stretch.max(abs(cubic * chi**3).upper() + abs(tail * m).upper())
        for k in range(pieces):
            place = hull(PI * k / pieces, PI * (k + 1) / pieces)
            turning = arb_series([2 * place, 2], prec=6).cos()
            w = (1 - e2 + e2 * chi / 2 - e2 * chi / 2 * turning).sqrt()
            inverse = (w.integral()).reversion()
            fifth = fifth.max(abs(inverse[5]).upper())
            first = first.max(abs(w[1] / w[0]).upper())
    # The periodic part of I is at most e^2 / 8 for the first term and half of all others
    periodic = e2 / 8 + sum((arb(catalan(j - 1)) * (e2 / 4) ** j for j in range(2, 21)), 2 * tail)
    defect = longest * stretch + 2 * periodic
    q = defect / (1 - e2).sqrt()
    arc = fifth * defect**5 + arb(5) / 8 * first**3 * q**4
    # The polynomials in the places of w and 1 / w, the second one with a relative error of 2e-17
    # in 1 / w - 1 (paper/rounding_bound.py)
    arc += longest * arb("1.01") * POLYNOMIALS.length5 + arb("2e-17") * e2 * defect
    longitude = e2 * longest * arb("1.01") * POLYNOMIALS.degree5
    return {"defect": defect, "arc": arc, "longitude": longitude}


def top(x: arb) -> float:
    """Upper bound as a float."""
    return float(x.upper())


def above(x: arb, digits: int) -> str:
    """Upper bound, rounded up to a number of significant digits."""
    bound = Decimal(top(x))
    step = Decimal(1).scaleb(bound.adjusted() - digits + 1)
    return f"{float(bound.quantize(step, rounding=ROUND_CEILING)):.{digits}g}"


def main() -> None:
    """Prove all inequalities and write the numbers."""
    # The bounds grow like a high power of e^2, so that the smaller flattenings need few boxes
    parts = [arb(0), arb("0.6"), arb("0.85"), arb("0.95"), arb(1)]
    boxes = sum(far_boxes(hull(a * E, b * E)) for a, b in pairwise(parts))
    residual, length = far_rest()
    if not (residual < CLAIM / 100 and length < CLAIM / 100):
        raise ArithmeticError(f"no proof for m >= 2: {residual}, {length}")
    print(
        f"one geodesic: longitude within {top(CLAIM):.0e} rad, relative error of the length "
        f"below {top(CLAIM):.0e}, and {top(CLAIM_POLYNOMIALS):.0e} with polynomials ({boxes} boxes)"
    )
    numbers = Numbers()
    formula = numbers.prove()
    print(
        f"one formula: place within {above(formula['place'], 3)} of the scale, longitude within "
        f"{above(formula['longitude'], 2)} rad, relative error of the length below "
        f"{above(formula['length'], 2)}, with two geodesics {above(formula['longitude_twice'], 2)} "
        f"rad and {above(formula['length_twice'], 2)}"
    )
    change, stretch = numbers.polynomials(formula["longitude_twice"])
    print(
        f"two geodesics with polynomials: longitude within {above(change, 2)} rad, relative error "
        f"of the length below {above(stretch, 2)} ({numbers.count} inequalities)"
    )
    program, cusps = numbers.program(), numbers.cusps()
    print(
        f"numbers for the rounded program: place within {top(program['place']):.0e} rho, slopes "
        f"within {top(program['turn']):.4f}, missing longitude within {top(program['rough']):.1e} "
        f"rad, and {top(cusps):.0e} m around the cusps"
    )
    end = end_point()
    if not (end["arc"] < arb("1e-17") and end["longitude"] < arb("2e-18")):
        raise ArithmeticError(f"no proof for the end point: {end}")
    print(
        f"end point: distance of the place below {above(end['defect'], 3)}, arc within "
        f"{above(end['arc'], 2)} rad, longitude within {above(end['longitude'], 2)} rad"
    )
    series = two_series()
    if not all(series[key] < bound for key, bound in CLAIM_SERIES.items()):
        raise ArithmeticError(f"no proof for the two series: {series}")
    print(
        f"two series with six terms: rest below {above(series['latitude'], 3)} rad for the "
        f"latitude and {above(series['length'], 3)} for the rate of the length, "
        f"whose whole series is below {above(series['length_all'], 2)}"
    )
    results = {
        "largest_flattening": float(FLATTENING),
        "claim": float(CLAIM),
        "claim_polynomials": float(CLAIM_POLYNOMIALS),
        "one_geodesic": {
            "boxes": boxes,
            "far_residual": top(residual),
            "far_length": top(length),
        },
        "polynomials": {
            "degree2": top(POLYNOMIALS.degree2),
            "degree4": top(POLYNOMIALS.degree4),
            "degree5": top(POLYNOMIALS.degree5),
            "length5": top(POLYNOMIALS.length5),
        },
        "one_formula": {
            "inequalities": numbers.count,
            **{key: top(value) for key, value in formula.items()},
        },
        "two_geodesics_with_polynomials": {"longitude": top(change), "length": top(stretch)},
        "rounded_program": {
            **{key: top(value) for key, value in program.items()},
            "cusps": top(cusps),
        },
        "end_point": {key: top(value) for key, value in end.items()},
        "two_series": {key: top(value) for key, value in series.items()},
    }
    OUT_PATH.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
