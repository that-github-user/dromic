"""Error of the quotient of two sums that gives a crossing (Section 4.3 of the paper).

The solver computes the arc ``v`` between a vertex of the geodesic and a crossing as::

    sum_j w_j v_j / (Y_j - Y*)  /  sum_j w_j / (Y_j - Y*)

with 16 Chebyshev points in a window of the geodesic. Theorem 9 of the companion paper proves for
``|f| <= 0.01`` that the error is below ``1e-16`` rad. This script measures it in 40-digit
arithmetic, for loxodromes of all slopes, among them both slopes at which the solver changes ``Y``
and slopes next to triple contact, and for windows of three kinds: the equal parts of a quarter
turn, windows at random positions, which may extend beyond the node or the vertex, and windows whose
center is the critical point of the crossing function.

For comparison, the script also solves ``Y = Y*`` for one crossing of each window with Newton's
method. It starts from the chord between the ends of the window, or from the inverse parabola
through the ends and the middle, as in ``paper/newton_steps.patch``. The script counts the steps to
``1e-16`` rad and records the largest error after each step.

Run it with ``python paper/sample_error.py`` (about five minutes, needs ``mpmath``). It writes
``paper/sample_error.json``.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import mpmath as mp

OUT_PATH = Path(__file__).resolve().parent / "sample_error.json"
WGS84_F = 1.0 / 298.257223563
FLATTENINGS = {"-0.01": -0.01, "0": 0.0, "1/298.26": WGS84_F, "+0.01": 0.01}
AZIMUTHS_DEG = (0.001, 0.1, 1, 3, 7, 12, 18, 24, 30, 36, 42, 50, 60, 70, 80, 89.99)
WINDOW_MAX = 0.45
SAMPLES = 16
RANDOM_WINDOWS = 4
STEPS = 6
STARTS = ("chord", "parabola")


def quarter_turn(alpha0: float) -> float:
    """Length of a quarter turn in the coordinate ``z``."""
    return math.log(1.0 / math.tan(alpha0 / 4))


def equal_windows(alpha0: float) -> tuple[list[float], float]:
    """Centers of the windows that divide a quarter turn, and their length."""
    length = quarter_turn(alpha0)
    parts = math.ceil(length / WINDOW_MAX - 1e-12)
    return [(i + 0.5) * length / parts for i in range(parts)], length / parts


def switching_slope(alpha0: float) -> float:
    """Slope ``T_0 = (2 / pi) atanh(sin(alpha_0))`` at which the solver changes the function Y."""
    return 2.0 / math.pi * math.atanh(math.sin(alpha0))


class ExactGeodesic:
    """Longitude and isometric latitude of a geodesic with ``alpha_0 > 0``, in mpmath arithmetic."""

    def __init__(self, f: float, alpha0: float) -> None:
        self.f = mp.mpf(f)
        self.e2 = self.f * (2 - self.f)
        self.sin0, self.cos0 = mp.sin(mp.mpf(alpha0)), mp.cos(mp.mpf(alpha0))
        # Fourier series of the integrand of the longitude, whose terms decrease geometrically
        n = 2 if f == 0 else 24 if abs(f) < 0.01 else 60
        u = [mp.pi * m / n for m in range(n)]
        g = [1 / (1 + mp.sqrt(1 - self.e2 * self.cos2_beta(x))) for x in u]
        self.series = [mp.fsum(g) / n]
        self.series += [
            2 * mp.fsum(a * mp.cos(2 * j * x) for a, x in zip(g, u, strict=True)) / n
            for j in range(1, n // 2)
        ]

    def cos2_beta(self, sigma: Any) -> Any:
        return self.sin0**2 + (self.cos0 * mp.cos(sigma)) ** 2

    def longitude(self, sigma: Any) -> Any:
        s, c = mp.sin(sigma), mp.cos(sigma)
        omega = sigma + mp.atan2((self.sin0 - 1) * s * c, c * c + self.sin0 * s * s)
        series = self.series[0] * sigma + mp.fsum(
            a * mp.sin(2 * j * sigma) / (2 * j) for j, a in enumerate(self.series[1:], 1)
        )
        return omega - self.e2 * self.sin0 * series

    def psi(self, sigma: Any) -> Any:
        tan_phi = self.cos0 * mp.sin(sigma) / mp.sqrt(self.cos2_beta(sigma)) / (1 - self.f)
        sin_phi = tan_phi / mp.sqrt(1 + tan_phi**2)
        e = mp.sqrt(abs(self.e2))
        correction = e * mp.atanh(e * sin_phi) if self.f > 0 else -e * mp.atan(e * sin_phi)
        return mp.asinh(tan_phi) - correction

    def critical_value(self, slope: Any) -> Any:
        """``|G|`` at the critical points ``cos(sigma) = q``, real or imaginary."""
        q = self.sin0 / (self.cos0 * slope)
        if q <= 1:
            sigma = mp.acos(q)
            return slope * self.psi(sigma) - self.longitude(sigma)
        y = mp.acosh(q)
        series = self.series[0] * y + mp.fsum(
            a * mp.sinh(2 * j * y) / (2 * j) for j, a in enumerate(self.series[1:], 1)
        )
        # psi(i y) and omega(i y), divided by i
        cos2_beta = self.sin0**2 + (self.cos0 * q) ** 2
        tan_phi = self.cos0 * mp.sinh(y) / mp.sqrt(cos2_beta) / (1 - self.f)
        sin_phi = tan_phi / mp.sqrt(1 - tan_phi**2)
        e = mp.sqrt(abs(self.e2))
        correction = e * mp.atan(e * sin_phi) if self.f > 0 else -e * mp.atanh(e * sin_phi)
        omega = mp.atanh(self.sin0 * mp.tanh(y))
        return omega - self.e2 * self.sin0 * series - slope * (mp.asin(tan_phi) - correction)


def separating_function(slope: Any, plain: bool, geodesic: ExactGeodesic) -> Any:
    """``Y`` as a function of the arc and of ``G``, both measured from the node."""
    if plain:
        return lambda _sigma, g: g
    q = geodesic.sin0 / (geodesic.cos0 * slope)
    g_c = geodesic.critical_value(slope)
    if q > 1:
        return lambda _sigma, g: 2 * mp.sinh(mp.asinh(g / g_c) / 3)
    sigma_c = mp.acos(q)

    def root(sigma: Any, g: Any) -> Any:
        if abs(sigma) <= sigma_c:
            return -2 * mp.sin(mp.asin(min(1, max(-1, g / g_c))) / 3)
        side, g = mp.sign(sigma), mp.sign(sigma) * g
        if g <= g_c:
            return side * 2 * mp.cos(mp.acos(max(-1, g / g_c)) / 3)
        return side * 2 * mp.cosh(mp.acosh(g / g_c) / 3)

    return root


def newton_errors(
    geodesic: ExactGeodesic, slope: Any, plain: bool, place: tuple[Any, ...], arc: Any
) -> list[list[Any]]:
    """Errors of the arc after 0 to ``STEPS`` steps of Newton's method on ``Y``, for both starts.

    The unknown is the coordinate ``t`` of the samples, which is -1 and 1 at the ends."""
    k, side, center, length = place
    c = mp.tanh(mp.mpf(length) / 4)
    separate = separating_function(slope, plain, geodesic)
    unit = 1 if plain else geodesic.critical_value(slope) * mp.mpf(3) / 2
    sign = 1 if geodesic.sin0 > geodesic.cos0 * slope else -1

    def at(t: Any) -> tuple[Any, Any, Any]:
        """The coordinate ``z``, the arc, and ``Y``."""
        z = center + 2 * mp.atanh(c * t)
        sigma = mp.pi / 2 - side * 2 * mp.atan(k * mp.sinh(z))
        return z, sigma, separate(sigma, geodesic.longitude(sigma) - slope * geodesic.psi(sigma))

    def rate(t: Any, z: Any, sigma: Any, y: Any) -> Any:
        """The derivative of ``Y``."""
        cos2 = geodesic.cos2_beta(sigma)
        out = mp.sqrt(1 - geodesic.e2 * cos2) / cos2
        out *= geodesic.sin0 - geodesic.cos0 * slope * mp.cos(sigma)
        if not plain:
            out /= unit * (y * y + sign)
        out *= -side * 2 * k * mp.cosh(z) / (1 + (k * mp.sinh(z)) ** 2)
        return out * 2 * c / (1 - (c * t) ** 2)

    wanted = separate(arc, geodesic.longitude(arc) - slope * geodesic.psi(arc))
    below, middle, above = (at(mp.mpf(t))[2] for t in (-1, 0, 1))
    down, up = below - middle, above - middle
    chord = (2 * wanted - above - below) / (above - below)
    parabola = (wanted - middle) * ((wanted - below) * down + (wanted - above) * up)
    parabola /= (above - below) * up * down
    errors = []
    for t in (chord, parabola):
        errors.append([])
        for _ in range(STEPS + 1):
            t = min(mp.mpf(1), max(mp.mpf(-1), t))
            z, sigma, y = at(t)
            errors[-1].append(abs(sigma - arc))
            t -= (y - wanted) / rate(t, z, sigma, y)
    return errors


Rows = list[tuple[Any, Any, Any]]


def window_rows(geodesic: ExactGeodesic, k: Any, side: int, center: Any, length: Any) -> Rows:
    """Arc from the node, longitude, and isometric latitude: the samples, then six crossings."""
    c = mp.tanh(mp.mpf(length) / 4)
    points = [c * mp.cos((2 * j - 1) * mp.pi / (2 * SAMPLES)) for j in range(1, SAMPLES + 1)]
    points += [c * mp.mpf(x) for x in ("-0.97", "-0.55", "-0.13", "0.31", "0.77", "1")]
    rows = []
    for x in points:
        sigma = mp.pi / 2 - side * 2 * mp.atan(k * mp.sinh(center + 2 * mp.atanh(x)))
        rows.append((sigma, geodesic.longitude(sigma), geodesic.psi(sigma)))
    return rows


def largest_error(f: float, alpha0: float, rng: random.Random) -> dict[str, Any]:
    """Largest error of the arc (rad), over slopes, windows, and crossings, and their number.

    For Newton's method and both starts, the result also has the largest error after each step and
    the number of windows for each number of steps to ``1e-16`` rad."""
    geodesic = ExactGeodesic(f, alpha0)
    k = mp.tan(mp.mpf(alpha0) / 2)
    weights = [
        (-1) ** j * mp.sin((2 * j - 1) * mp.pi / (2 * SAMPLES)) for j in range(1, SAMPLES + 1)
    ]
    centers, length = equal_windows(alpha0)
    places = [(center, length) for center in centers]
    places += [(rng.uniform(0.0, quarter_turn(alpha0)), WINDOW_MAX) for _ in range(RANDOM_WINDOWS)]
    windows = [(k, side, *place) for side in (1, -1) for place in places]
    fixed = [window_rows(geodesic, *window) for window in windows]
    t_0, steep = switching_slope(alpha0), math.tan(alpha0)
    slopes = [(part * t_0, True) for part in (0.01, 0.3, 0.7, 0.95, 1.0)]
    slopes += [(part * t_0, False) for part in (1.0, 1.03, 1.06, 1.1, 1.15)]
    slopes += [(part * steep, False) for part in (0.9, 1 - 1e-6, 1 + 1e-6, 1.02, 1.5, 4, 50, 1e4)]
    worst, tests = mp.mpf(0), 0
    counts = {start: [0] * (STEPS + 2) for start in STARTS}
    largest = {start: [mp.mpf(0)] * (STEPS + 1) for start in STARTS}
    pick = random.Random(rng.getstate()[1][0])
    for value, plain in slopes:
        slope = mp.mpf(value)
        separate = separating_function(slope, plain, geodesic)
        tables, at = list(fixed), list(windows)
        q = geodesic.sin0 / (geodesic.cos0 * slope)
        if q < 1:
            center = mp.asinh(mp.tan(mp.asin(q) / 2) / k)
            at.append((k, 1, center, WINDOW_MAX))
            tables.append(window_rows(geodesic, *at[-1]))
        for window, rows in zip(at, tables, strict=True):
            y = [separate(sigma, lam - slope * psi) for sigma, lam, psi in rows]
            for i in range(SAMPLES, len(rows)):
                h = [w / (a - y[i]) for w, a in zip(weights, y[:SAMPLES], strict=True)]
                arc = mp.fsum(a * r[0] for a, r in zip(h, rows[:SAMPLES], strict=True)) / mp.fsum(h)
                worst = max(worst, abs(arc - rows[i][0]))
                tests += 1
            arc = rows[pick.randrange(SAMPLES, len(rows))][0]
            both = newton_errors(geodesic, slope, plain, window, arc)
            for start, found in zip(STARTS, both, strict=True):
                exact = [error < mp.mpf(10) ** -16 for error in found]
                counts[start][exact.index(True) if any(exact) else STEPS + 1] += 1
                largest[start] = [max(x) for x in zip(largest[start], found, strict=True)]
    return {
        "error": float(worst),
        "tests": tests,
        "newton": {
            start: {"steps": counts[start], "errors": [float(x) for x in largest[start]]}
            for start in STARTS
        },
    }


def main() -> None:
    mp.mp.dps = 40
    start = time.perf_counter()
    rng = random.Random(20261223)
    results: dict[str, Any] = {"samples": SAMPLES, "window_max": WINDOW_MAX, "ellipsoids": {}}
    for label, f in FLATTENINGS.items():
        rows = []
        for alpha0_deg in AZIMUTHS_DEG:
            rows.append({"alpha0_deg": alpha0_deg})
            rows[-1] |= largest_error(f, math.radians(alpha0_deg), rng)
        results["ellipsoids"][label] = rows
        print(
            f"f = {label:>8}: largest error {max(r['error'] for r in rows):.1e} rad in "
            f"{sum(r['tests'] for r in rows)} tests   ({time.perf_counter() - start:.0f} s)",
            flush=True,
        )
        for begin in STARTS:
            found = [r["newton"][begin] for r in rows]
            print(
                f"    Newton's method from the {begin}: windows by steps "
                f"{[sum(x['steps'][i] for x in found) for i in range(STEPS + 2)]}, largest errors "
                + " ".join(f"{max(x['errors'][i] for x in found):.1e}" for i in range(STEPS + 1)),
                flush=True,
            )
    OUT_PATH.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
