"""Error of the step whose samples merge (Theorem 9 of the paper), in 50-digit arithmetic.

The step is a quotient of two Taylor coefficients of ``1 / (G - G*)`` at one place ``u0`` of the
geodesic. This script tests the three statements that the paper makes about its error:

1. Theorem 9(b), for functions ``F`` that are real only at real points of the unit disc. With
   ``F(0) = 0`` they are limits of sums of ``c z / (1 - 2 x z + z**2)`` with ``c > 0`` and
   ``-1 <= x <= 1``. The script draws such sums and records the largest quotient of the error and
   the bound.
2. Theorem 9(c), for the crossing function ``G`` and seven samples. The script draws ellipsoids with
   ``f <= 0.01``, geodesics, loxodromes, and places at random, among them places next to a critical
   arc and loxodromes next to triple contact. In every second test the crossing is as far away as
   the two checks of the theorem allow. The theorem bounds the error of the arc by ``9e-18`` rad.
3. The step of the compiled solver, which leaves out small terms of the last two Taylor
   coefficients. They contain the higher derivatives of ``w`` and hence the factor ``e**2``.

The reference is the same quotient with 24 samples. Its value of ``G`` agrees with ``G*`` to at
least 40 digits, which the script checks.

Run it with ``python paper/merged_error.py`` (about two minutes, needs ``mpmath``). It writes
``paper/merged_error.json``.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

from mpmath import mp

OUT_PATH = Path(__file__).resolve().parent / "merged_error.json"
SEED = 20261226
ORDER = 24
STEP_MAX = mp.mpf("1.4e-3")
CLEARANCE = 512
BOUND = 9e-18
FLATTENINGS = {
    "WGS84": 1 / 298.257223563,
    "sphere": 0.0,
    "0.01": 0.01,
    "-0.01": -0.01,
    "-1": -1.0,
    "-10": -10.0,
}
Series = list[Any]

mp.dps = 50

# ---------------------------------------------------------------------------
# Power series
# ---------------------------------------------------------------------------


def product(a: Series, b: Series) -> Series:
    return [mp.fsum(a[i] * b[n - i] for i in range(n + 1)) for n in range(len(a))]


def quotient(a: Series, b: Series) -> Series:
    out: Series = []
    for n in range(len(a)):
        out.append((a[n] - mp.fsum(out[i] * b[n - i] for i in range(n))) / b[0])
    return out


def root(a: Series) -> Series:
    out = [mp.sqrt(a[0])]
    for n in range(1, len(a)):
        out.append((a[n] - mp.fsum(out[i] * out[n - i] for i in range(1, n))) / (2 * out[0]))
    return out


def merged_step(f: Series, change: Any, samples: int) -> Any:
    """The quotient of the coefficients ``samples - 2`` and ``samples - 1`` of ``1 / (F - F*)``.

    ``f`` contains the Taylor coefficients 1, 2, ... of ``F``, and ``change`` is ``F* - F(u0)``.
    """
    below = [-change, *f[: samples - 1]]
    h = quotient([mp.mpf(1)] + [mp.mpf(0)] * (samples - 1), below)
    return h[samples - 2] / h[samples - 1]


# ---------------------------------------------------------------------------
# The crossing function
# ---------------------------------------------------------------------------


class Pair:
    """A geodesic and a loxodrome, with ``k = tan(alpha_0 / 2)**2`` and ``T = tan(alpha_r)``."""

    def __init__(self, f: Any, alpha0: Any, slope: Any) -> None:
        self.e2 = f * (2 - f)
        self.slope = slope
        self.s0, self.c0 = mp.sin(alpha0), mp.cos(alpha0)
        self.tan = mp.tan(alpha0 / 2)
        self.k = self.tan**2
        self.q = self.s0 / self.c0 / slope
        self.limit = 2 / mp.pi * mp.atanh(self.s0)

    def rates(self, u: Any) -> tuple[Series, Series]:
        """Taylor coefficients of ``w`` and of ``G' / w`` in the coordinate ``u``."""
        k = self.k
        s = [(mp.sinh(u) if n % 2 == 0 else mp.cosh(u)) / mp.factorial(n) for n in range(ORDER)]
        c = [(mp.cosh(u) if n % 2 == 0 else mp.sinh(u)) / mp.factorial(n) for n in range(ORDER)]
        s2 = product(s, s)
        one = [mp.mpf(1)] + [mp.mpf(0)] * (ORDER - 1)
        up = [a + k * b for a, b in zip(one, s2, strict=True)]
        down = [a - k * b for a, b in zip(one, s2, strict=True)]
        below = product(c, [a + k * k * b for a, b in zip(one, s2, strict=True)])
        above = [a - (1 - k) * self.slope * b for a, b in zip(up, s, strict=True)]
        g = [-(1 + k) * x for x in quotient(above, below)]
        cos_v = quotient(down, up)
        w2 = [self.e2 * self.c0**2 * x for x in product(cos_v, cos_v)]
        w2[0] += 1 - self.e2
        return root(w2), g

    def arc(self, u: Any) -> Any:
        """The arc ``v`` from the vertex."""
        return 2 * mp.atan(self.tan * mp.sinh(u))

    def value(self, sigma: Any) -> Any:
        """``G`` at a real or imaginary arc from the node, to about twelve digits."""
        with mp.workdps(20):
            sigma = mp.mpmathify(sigma)

            def w(x: Any) -> Any:
                return mp.sqrt(1 - self.e2 + self.e2 * self.c0**2 * mp.sin(x) ** 2)

            sb = self.c0 * mp.sin(sigma)
            cb = mp.sqrt(self.s0**2 + (self.c0 * mp.cos(sigma)) ** 2)
            omega = mp.atan(self.s0 * mp.tan(sigma))
            if mp.im(sigma) == 0:
                omega += mp.pi * mp.floor(mp.re(sigma) / mp.pi + mp.mpf(1) / 2)
            omega -= self.e2 * self.s0 * mp.quad(lambda x: 1 / (1 + w(x)), [0, sigma])
            e = mp.sqrt(mp.mpc(self.e2))
            psi = mp.asinh(sb / cb / mp.sqrt(1 - self.e2)) - e * mp.atanh(e * sb / w(sigma))
            value = omega - self.slope * psi
            return mp.im(value) if mp.re(sigma) == 0 and mp.im(sigma) != 0 else mp.re(value)

    def clearance(self, u: Any) -> Any:
        """Distance of ``G(u)`` from the critical values at the ends of its piece."""
        sigma = mp.pi / 2 - self.arc(u)
        here = self.value(sigma)
        if self.q > 1:
            return mp.hypot(here, self.value(mp.mpc(0, mp.acosh(self.q))))
        critical = mp.acos(self.q)
        level = -abs(self.value(critical))
        if sigma >= critical:
            return abs(here - level)
        if sigma <= -critical:
            return abs(here + level)
        return min(abs(here - level), abs(here + level))


def draw(rng: random.Random, f: float) -> tuple[Pair, Any]:
    """A random pair of curves and a random place on the geodesic."""
    if rng.random() < 0.5:
        alpha0 = rng.uniform(1e-3, 1.5707)
    else:
        alpha0 = 10 ** rng.uniform(-8.0, -0.3)
        alpha0 = alpha0 if rng.random() < 0.7 else 1.5707963 - alpha0
    kind = rng.randrange(4)
    if kind == 0:
        slope = mp.tan(mp.mpf(rng.uniform(1e-4, 1.5707)))
    elif kind == 1:
        slope = mp.mpf(10) ** rng.uniform(-4.0, 7.0)
    else:  # next to triple contact, or next to the slope at which the solver changes Y
        near = mp.tan(alpha0) if kind == 2 else 2 / mp.pi * mp.atanh(mp.sin(alpha0))
        slope = near * (1 + rng.choice([-1, 1]) * mp.mpf(10) ** rng.uniform(-6.0, -0.5))
    pair = Pair(mp.mpf(f), mp.mpf(alpha0), slope)
    end = mp.asinh(1 / pair.tan)
    u = mp.mpf(rng.uniform(-1.0, 1.0)) * end
    if pair.q < 1 and rng.random() < 0.4:  # next to a critical arc
        critical = mp.asinh(mp.tan((mp.pi / 2 - mp.acos(pair.q)) / 2) / pair.tan)
        u = critical + rng.choice([-1, 1]) * mp.mpf(10) ** rng.uniform(-7.0, -0.5)
    return pair, u


def step_errors(rng: random.Random, f: float, far: bool) -> tuple[float, float]:
    """Errors of the arc for the exact step and for the step of the solver."""
    pair, u = draw(rng, f)
    w, g = pair.rates(u)
    rate = product(w, g)
    coefficients = [x / (n + 1) for n, x in enumerate(rate)]
    change = STEP_MAX * abs(coefficients[0])
    if pair.slope > pair.limit or abs(f) > 0.01:
        change = min(change, pair.clearance(u) / CLEARANCE)
    change *= rng.choice([-1, 1]) * (1 if far else rng.random())
    exact = merged_step(coefficients, change, ORDER)
    rest = mp.polyval([*coefficients[::-1], -change], exact)
    if abs(rest) > abs(change) * mp.mpf(10) ** -40:
        raise ArithmeticError("the reference is not exact")
    crossing = pair.arc(u + exact)
    error = abs(pair.arc(u + merged_step(coefficients, change, 7)) - crossing)
    # The solver uses w up to its third Taylor coefficient, and only three terms for the last rate
    short = coefficients[:6]
    short[4] = (w[0] * g[4] + w[1] * g[3] + w[2] * g[2] + w[3] * g[1]) / 5
    short[5] = (w[0] * g[5] + w[1] * g[4] + w[2] * g[3]) / 6
    solver = abs(pair.arc(u + merged_step(short, change, 7)) - crossing)
    return float(error), float(solver)


# ---------------------------------------------------------------------------
# Functions that are real only at real points
# ---------------------------------------------------------------------------


def general_quotient(rng: random.Random, samples: int) -> float:
    """Error of the step divided by its bound, for a random function in the unit disc."""
    count = rng.randrange(1, 5)
    cosines = [mp.mpf(rng.choice([-1.0, 1.0, rng.uniform(-1.0, 1.0)])) for _ in range(count)]
    weights = [mp.mpf(rng.random()) + mp.mpf("1e-3") for _ in range(count)]
    # z / (1 - 2 x z + z**2) has the Chebyshev polynomials of the second kind as coefficients
    before, now = [mp.mpf(0)] * count, [mp.mpf(1)] * count
    f = []
    for _ in range(samples):
        f.append(mp.fdot(weights, now))
        now, before = [2 * x * a - b for x, a, b in zip(cosines, now, before, strict=True)], now
    place = rng.choice([-1, 1]) * mp.mpf(10) ** rng.uniform(-3.0, -0.8)
    change = mp.fsum(
        c * place / (1 - 2 * place * x + place**2) for c, x in zip(weights, cosines, strict=True)
    )
    a = abs(place)
    return float(abs(merged_step(f, change, samples) - place) * (1 - 6 * a) / (4 * a**samples))


def main() -> None:
    start = time.perf_counter()
    rng = random.Random(SEED)
    general = {}
    for samples in (2, 3, 5, 7, 9):
        quotients = [general_quotient(rng, samples) for _ in range(2000)]
        general[str(samples)] = {"tests": len(quotients), "largest": max(quotients)}
        print(f"{samples} samples: largest quotient of error and bound {max(quotients):.4f}")
    rows = {}
    for name, f in FLATTENINGS.items():
        found = [step_errors(rng, f, i % 2 == 0) for i in range(1500)]
        rows[name] = {
            "tests": len(found),
            "largest": max(x for x, _ in found),
            "largest_solver": max(x for _, x in found) if abs(f) <= 0.01 else None,
        }
        print(f"f = {name}: {rows[name]}   ({time.perf_counter() - start:.0f} s)", flush=True)
    data = {"bound": BOUND, "general": general, "flattenings": rows}
    OUT_PATH.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
