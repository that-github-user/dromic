"""True errors of all crossing queries on WGS84 (Experiment 6 of the paper).

The script runs each query for random pairs of lines and computes every returned crossing again in
45-digit arithmetic, from exactly the same binary inputs. It records the errors of the position and
of both arc lengths, and, for comparison, the errors that the exact crossing has after rounding to
double precision.

The longitude and the length of a geodesic come from the Fourier series of their integrands, whose
terms decrease by a factor of about 1000 each. The crossing itself is the quotient of two sums over
twelve points of a very short interval around the computed arc. A change of sign of the crossing
function within ``1e-28`` rad on both sides confirms it.

Run it with ``python paper/wgs84_accuracy.py`` (about five minutes, needs ``mpmath``). It writes
``paper/wgs84_accuracy.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
from numpy.typing import NDArray

import dromic

OUT_PATH = Path(__file__).resolve().parent / "wgs84_accuracy.json"
SEED = 20261223
Columns = tuple[NDArray[np.float64], ...]

mp.mp.dps = 45
A = mp.mpf(6378137)
F = 1 / mp.mpf("298.257223563")
E2 = F * (2 - F)
E = mp.sqrt(E2)
PI = +mp.pi
DEG = PI / 180

# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------

TERMS = 24
COS2 = [[mp.cos(2 * PI * j * i / TERMS) for i in range(TERMS)] for j in range(TERMS // 2)]
SIN2 = [mp.sin(PI * i / TERMS) ** 2 for i in range(TERMS)]


def fourier(values: list[Any]) -> list[Any]:
    """Integral of an even function of ``2 sigma``: mean, and coefficients of ``sin(2 j sigma)``."""
    means = [mp.fsum(a * b for a, b in zip(values, row, strict=True)) / TERMS for row in COS2]
    return means[:1] + [mean / j for j, mean in enumerate(means[1:], 1)]


def series(coefficients: list[Any], sigma: Any) -> Any:
    return coefficients[0] * sigma + mp.fsum(
        c * mp.sin(2 * j * sigma) for j, c in enumerate(coefficients[1:], 1)
    )


def reduced(lat: float) -> tuple[Any, Any]:
    """Sine and cosine of the reduced latitude."""
    y, x = (1 - F) * mp.sin(lat * DEG), mp.cos(lat * DEG)
    h = mp.hypot(y, x)
    return y / h, x / h


def isometric(tan_phi: Any) -> Any:
    return mp.asinh(tan_phi) - E * mp.atanh(E * tan_phi / mp.sqrt(1 + tan_phi**2))


class Curve:
    """Geodesic with the azimuth ``alpha_0`` at the equator, by the arc from its node."""

    def __init__(self, sin0: Any, cos0: Any) -> None:
        self.sin0, self.cos0 = sin0, cos0
        w = [mp.sqrt(1 - E2 + E2 * cos0**2 * s2) for s2 in SIN2]
        self.lengths = fourier(w)
        self.longitudes = fourier([1 / (1 + x) for x in w])

    def length(self, sigma: Any) -> Any:
        return A * series(self.lengths, sigma)

    def longitude(self, sigma: Any) -> Any:
        s, c, k = mp.sin(sigma), mp.cos(sigma), abs(self.sin0)
        omega = sigma + mp.atan2((k - 1) * s * c, c * c + k * s * s)
        return mp.sign(self.sin0) * (omega - E2 * k * series(self.longitudes, sigma))

    def tan_phi(self, sigma: Any) -> Any:
        s = self.cos0 * mp.sin(sigma)
        cos_beta = mp.hypot(self.sin0, self.cos0 * mp.cos(sigma))
        return s / cos_beta / (1 - F)

    def arc(self, length: Any) -> Any:
        """Arc at which the length has a given value, accurate to about ``1e-17`` rad."""
        mean = self.lengths[0]
        sigma = length / A / mean
        for _ in range(7):
            sigma -= (self.length(sigma) - length) / A / mean
        return sigma


MERIDIAN = Curve(mp.mpf(0), mp.mpf(1))


def meridian_arc(tan_phi: Any) -> Any:
    return MERIDIAN.length(mp.atan((1 - F) * tan_phi))


class Geodesic:
    """Geodesic through a point, given by its azimuth there or by a second point.

    ``start`` and ``end`` are the arcs of both points from the node of the geodesic.
    """

    def __init__(self, lat: float, lon: float, azi: Any) -> None:
        self.lon, self.azi = mp.mpf(lon), azi
        sb, cb = reduced(lat)
        sa, ca = mp.sin(azi), mp.cos(azi)
        self.curve = Curve(sa * cb, mp.hypot(ca, sa * sb))
        self.start = self.end = mp.atan2(sb, ca * cb)

    @classmethod
    def between(cls, lat1: float, lon1: float, lat2: float, lon2: float) -> Geodesic:
        """The shortest geodesic between two points, also next to the antipode.

        The longitude increases with the longitude ``omega`` on the auxiliary sphere, and their
        difference is at most ``f pi``. This gives a bracket for ``omega``.

        If the latitudes are opposite and the longitude is larger than that of a geodesic between
        two vertices, the arc is half a revolution, and the unknown is the azimuth. Two geodesics
        are then the shortest ones, and the result is the one that starts toward the nearer pole.
        """
        (s1, c1), (s2, c2) = reduced(lat1), reduced(lat2)
        turn = mp.mpf(lon2) - mp.mpf(lon1)
        turn -= 360 * mp.nint(turn / 360)
        target, sign = abs(turn) * DEG, -1 if turn < 0 else 1

        def with_longitude(omega: Any) -> tuple[Geodesic, Any]:
            y, x = c2 * mp.sin(omega), c1 * s2 - s1 * c2 * mp.cos(omega)
            geodesic = cls(lat1, lon1, mp.atan2(sign * y, x))
            arc = mp.atan2(mp.hypot(y, x), s1 * s2 + c1 * c2 * mp.cos(omega))
            geodesic.end = geodesic.start + arc
            curve = geodesic.curve
            passed = series(curve.longitudes, geodesic.end)
            passed -= series(curve.longitudes, geodesic.start)
            return geodesic, omega - E2 * abs(curve.sin0) * passed - target

        def with_azimuth(angle: Any) -> tuple[Geodesic, Any]:
            geodesic = cls(lat1, lon1, sign * (angle if lat1 >= 0 else PI - angle))
            geodesic.end = geodesic.start + PI
            passed = PI * geodesic.curve.longitudes[0]
            return geodesic, target - PI + E2 * abs(geodesic.curve.sin0) * passed

        if lat1 == -lat2 and abs(lat1) < 90 and with_azimuth(PI / 2)[1] > 0:
            return root(with_azimuth, mp.mpf(0), PI / 2)
        return root(with_longitude, target, min(target + mp.mpf(1.001) * F * PI, PI))


def root(line: Callable[[Any], tuple[Geodesic, Any]], low: Any, high: Any) -> Geodesic:
    """The geodesic whose value is zero, by the Illinois variant of the secant method."""
    at_low, at_high = line(low)[1], line(high)[1]
    side = 0
    for _ in range(200):
        middle = (low * at_high - high * at_low) / (at_high - at_low)
        geodesic, value = line(middle)
        if abs(value) < mp.mpf(10) ** (-mp.mp.dps + 6) or high - low < mp.mpf(10) ** -42:
            return geodesic
        if value < 0:
            low, at_low = middle, value
            at_high = at_high / 2 if side < 0 else at_high
            side = -1
        else:
            high, at_high = middle, value
            at_low = at_low / 2 if side > 0 else at_low
            side = 1
    raise ArithmeticError("no convergence of the reference")


class Loxodrome:
    """Loxodrome through a point, given by its bearing or by a second point."""

    def __init__(self, lat: float, lon: float, bearing: Any) -> None:
        self.lon, self.sin, self.cos = mp.mpf(lon), mp.sin(bearing), mp.cos(bearing)
        tan_phi = mp.tan(lat * DEG)
        self.psi, self.meridian = isometric(tan_phi), meridian_arc(tan_phi)

    @classmethod
    def between(cls, lat1: float, lon1: float, lat2: float, lon2: float) -> Loxodrome:
        psi = [isometric(mp.tan(lat * DEG)) for lat in (lat1, lat2)]
        return cls(lat1, lon1, mp.atan2((mp.mpf(lon2) - mp.mpf(lon1)) * DEG, psi[1] - psi[0]))


Crossing = tuple[Any, Any, Any, Any]


def crossing_near(g: Geodesic, r: Loxodrome, s_geod: float) -> Crossing | None:
    """The exact crossing next to a computed one: latitude and longitude (deg), ``s_g``, ``s_r``."""
    curve, slope = g.curve, r.sin / r.cos
    origin = curve.length(g.start)
    base = curve.longitude(g.start) + (r.lon - g.lon) * DEG
    center = curve.arc(origin + mp.mpf(s_geod))

    def sheet(sigma: Any) -> Any:
        psi = isometric(curve.tan_phi(sigma)) - r.psi
        return (curve.longitude(sigma) - base - slope * psi) / (2 * PI)

    k = mp.nint(sheet(center))
    n = 12
    width = min(mp.mpf(10) ** -7, abs(curve.sin0) / 100)
    top, bottom = [], []
    for j in range(1, n + 1):
        theta = (2 * j - 1) * PI / (2 * n)
        step = width * mp.cos(theta)
        h = (-1) ** j * mp.sin(theta) / (sheet(center + step) - k)
        top.append(h * step)
        bottom.append(h)
    sigma = center + mp.fsum(top) / mp.fsum(bottom)
    eps = mp.mpf(10) ** -28
    if abs(sigma - center) > width or (sheet(sigma - eps) - k) * (sheet(sigma + eps) - k) >= 0:
        return None  # next to a tangency, where the computed crossing can be far from the exact one
    tan_phi = curve.tan_phi(sigma)
    lon = g.lon + (curve.longitude(sigma) - curve.longitude(g.start)) / DEG
    lon -= 360 * mp.nint(lon / 360)
    s_rhumb = (meridian_arc(tan_phi) - r.meridian) / r.cos
    return mp.atan(tan_phi) / DEG, lon, curve.length(sigma) - origin, s_rhumb


def errors(hit: NDArray[np.float64], exact: Crossing) -> tuple[float, float, float]:
    """Errors of the position and of both lengths in nanometers."""
    lat, lon, s_geod, s_rhumb = exact
    w2 = 1 - E2 * mp.sin(lat * DEG) ** 2
    north = (hit[0] - lat) * DEG * A * (1 - E2) / w2 / mp.sqrt(w2)
    turn = hit[1] - lon
    turn -= 360 * mp.nint(turn / 360)
    east = turn * DEG * A * mp.cos(lat * DEG) / mp.sqrt(w2)
    lengths = (abs(hit[2] - s_geod), abs(hit[3] - s_rhumb))
    return tuple(float(1e9 * x) for x in (mp.hypot(north, east), *lengths))  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Workloads
# ---------------------------------------------------------------------------


def lines(rng: np.random.Generator, n: int, kind: str) -> Columns:
    """Geodesics ``lat, lon, azi`` and loxodromes ``lat, lon, azi``."""
    lat_g, lat_r = rng.uniform(-75.0, 75.0, (2, n))
    lon_g, lon_r = rng.uniform(-180.0, 180.0, (2, n))
    azi_g, azi_r = rng.uniform(0.0, 360.0, (2, n))
    if kind == "polar":  # the geodesic passes a pole at a distance between 6 cm and 200 km
        closest = 10.0 ** rng.uniform(-8.0, -1.5, n) * rng.choice([-1.0, 1.0], n)
        azi_g = np.degrees(closest / np.cos(np.radians(lat_g))) + rng.choice([0.0, 180.0], n)
    if kind == "spiral":  # the loxodrome lies within 1 degree and 1e-7 degrees of a parallel
        tilt = 10.0 ** rng.uniform(-7.0, 0.0, n) * rng.choice([-1.0, 1.0], n)
        azi_r = rng.choice([90.0, 270.0], n) + tilt
    return lat_g, lon_g, azi_g, lat_r, lon_r, azi_r


def segments(rng: np.random.Generator, n: int, size_deg: float) -> Columns:
    """End points of pairs of segments that lie within a square of the given size."""
    lat, lon = rng.uniform(-60.0, 60.0, n), rng.uniform(-170.0, 170.0, n)
    steps = rng.uniform(-size_deg, size_deg, (8, n))
    return tuple(center + step for center, step in zip([lat, lon] * 4, steps, strict=True))


def nearly_antipodal(rng: np.random.Generator, n: int) -> Columns:
    """Geodesics that end within 1.5 degrees of the antipode, and loxodromes across them."""
    lat, lon = rng.uniform(-60.0, 60.0, n), rng.uniform(-180.0, 180.0, n)
    near = rng.uniform(-1.5, 1.5, (4, n))
    return (
        lat,
        lon,
        -lat + near[0],
        lon + 180.0 + near[1],
        lat + 2.0 * near[2],
        lon + rng.uniform(-20.0, -2.0, n),
        lat + 2.0 * near[3],
        lon + rng.uniform(30.0, 100.0, n),
    )


def crossings_of_lines(columns: Columns, found: Columns, picks: NDArray[Any]) -> list[Any]:
    out = []
    for i in picks:
        lat_g, lon_g, azi_g, lat_r, lon_r, azi_r = (float(c[i]) for c in columns[:6])
        hit = np.array([c[i] for c in found])
        geodesic = Geodesic(lat_g, lon_g, azi_g * DEG)
        out.append((hit, crossing_near(geodesic, Loxodrome(lat_r, lon_r, azi_r * DEG), hit[2])))
    return out


def workload(name: str, rng: np.random.Generator, n: int) -> list[Any]:
    """Computed and exact crossings of one kind of query."""
    if name.startswith("closest"):
        columns = lines(rng, n, name.split(", ")[1])
        found = dromic.geodesic_rhumb_intersect(*columns)
        return crossings_of_lines(columns, found, np.flatnonzero(np.isfinite(found[2])))
    if name == "next":
        columns = lines(rng, n, "random")
        found = dromic.geodesic_rhumb_intersect_next(*columns, rng.uniform(-1e7, 3e7, n))
        return crossings_of_lines(columns, found, np.flatnonzero(np.isfinite(found[2])))
    if name == "all in a window":
        out: list[Any] = []
        while len(out) < n:
            line = [c[0] for c in lines(rng, 1, "random")]
            hits = np.column_stack(
                dromic.geodesic_rhumb_intersections_within(*line, 2e7, s_geod_min=-2e7)
            )
            for hit in hits[rng.permutation(len(hits))[:4]]:
                columns = tuple(np.array([v]) for v in line)
                out += crossings_of_lines(columns, tuple(hit[:, None]), np.array([0]))
        return out
    if name == "segments, nearly antipodal":
        n //= 4  # the reference needs more steps
        ends = nearly_antipodal(rng, 8 * n)
    else:
        sizes = {"1000 km": 4.5, "10 km": 0.045, "100 m": 0.00045}
        ends = segments(rng, 8 * n, sizes[name.removeprefix("segments up to ")])
    found = dromic.geodesic_rhumb_segment_intersect(*ends)
    out = []
    for i in np.flatnonzero(np.isfinite(found[2]))[:n]:
        q = [float(c[i]) for c in ends]
        hit = np.array([c[i] for c in found])
        geodesic, loxodrome = Geodesic.between(*q[:4]), Loxodrome.between(*q[4:])
        out.append((hit, crossing_near(geodesic, loxodrome, hit[2])))
    return out


WORKLOADS = (
    "closest, random",
    "closest, polar",
    "closest, spiral",
    "next",
    "all in a window",
    "segments up to 1000 km",
    "segments up to 10 km",
    "segments up to 100 m",
    "segments, nearly antipodal",
)


def summary(values: NDArray[np.float64]) -> list[float]:
    """Median, 99 percent quantile, and maximum."""
    return [float(np.median(values)), float(np.percentile(values, 99)), float(values.max())]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="rust", choices=("rust", "numpy"))
    parser.add_argument("--pairs", type=int, default=2000)
    args = parser.parse_args()
    start = time.perf_counter()
    rows = []
    for name in WORKLOADS:
        rng = np.random.default_rng(SEED)
        with dromic.geodesic_backend(args.backend):
            results = workload(name, rng, args.pairs)
        solved = [(hit, exact) for hit, exact in results if exact is not None]
        table = np.array([errors(hit, exact) for hit, exact in solved])
        rounded = np.array(
            [errors(np.array([float(x) for x in exact]), exact) for _, exact in solved]
        )
        row = {"query": name, "crossings": len(solved), "unresolved": len(results) - len(solved)}
        for j, label in enumerate(("position", "s_geod", "s_rhumb")):
            row[label] = summary(table[:, j])
            row[f"{label}_rounded"] = summary(rounded[:, j])
        rows.append(row)
        print(
            f"{name:27s} {len(solved):5d} crossings, {row['unresolved']} next to a tangency | "
            "median, 99 % (nm): "
            + ", ".join(
                f"{label} {row[label][0]:.2f} {row[label][1]:.1f}"
                for label in ("position", "s_geod", "s_rhumb")
            )
            + f" | position after rounding {row['position_rounded'][0]:.2f}"
            f"   ({time.perf_counter() - start:.0f} s)",
            flush=True,
        )
    if args.backend == "rust":
        OUT_PATH.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
