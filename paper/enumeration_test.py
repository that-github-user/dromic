"""Test of completeness against an enumeration that uses none of the theorems of the paper.

The reference shares no code and no series with ``dromic`` or GeographicLib. It integrates the
longitude and the length of the geodesic with Fourier coefficients from the trapezoidal rule, and it
evaluates the sheet coordinate K on a fine grid. Where three neighboring values show an extremum, it
adds the extremum itself, which a golden-section search finds. It then counts every integer between
two neighboring points, and bisection gives the crossings. The critical points, the stopping rule,
and the first-integer rule of the paper are not used.

A result is right only if it agrees with the reference in both directions: no crossing is missing,
none is added, and the place and both lengths of each crossing are the same. The closest crossing of
two lines must be a crossing of the reference, and none of the others may be closer. If the results
differ, the reference repeats the scan with 32 times as many points, because three crossings can lie
between two points of the grid. A difference that remains counts as an error. Pairs whose reference
crossings lie within a millimeter of an end point or of the end of a range are left out, because
rounding decides there.

The script also tests the comparison itself. It changes the results of the solver on purpose, for
example by a crossing that is left out, added, or moved by a millimeter, and expects an error.

Run: ``python paper/enumeration_test.py`` (about 10 minutes on two cores, writes
``paper/enumeration_test.json``)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyproj

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import dromic  # noqa: E402

A = 6378137.0
WGS84 = 1 / 298.257223563
ELLIPSOIDS = {"WGS84": WGS84, "sphere": 0.0, "f = 0.01": 0.01, "f = -0.01": -0.01}
GRID = 32
"""Points of the grid per quarter turn."""
EDGE = 1e-3
"""Meters from an end point within which a crossing is not compared."""
MOST = 2000
"""Pairs with more crossings in the range of the reference are left out."""
ACROSS = 1e-6
"""Largest difference in meters across the curves, for the place and both lengths of a crossing."""


def sincos_deg(x):
    """Sine and cosine of degrees, exact at multiples of 90 degrees."""
    x = np.remainder(np.asarray(x, float), 360)
    quadrant = np.rint(x / 90)
    rest = np.radians(x - 90 * quadrant)
    s, c = np.sin(rest), np.cos(rest)
    k = quadrant.astype(int) % 4
    return np.choose(k, [s, c, -s, -c]), np.choose(k, [c, -s, -c, s])


def fourier(values):
    """Coefficients of an even function with the period pi, from equally spaced values."""
    m = values.shape[-1]
    angles = np.pi * np.arange(m) / m
    c = values @ np.cos(2 * np.outer(angles, np.arange(11))) * (2 / m)
    c[..., 0] /= 2
    return c


class Pairs:
    """Geodesics and loxodromes, each given by a point and an azimuth, on one ellipsoid."""

    def __init__(self, x, f=WGS84):
        self.x, self.f, self.e2 = x, f, f * (2 - f)
        lat_g, lon_g, az_g, lat_r, lon_r, az_r = x.T
        sin_a, cos_a = sincos_deg(az_g)
        self.sin_r, self.cos_r = sincos_deg(az_r)
        sin_b, cos_b = self.reduced(lat_g)
        sin0 = sin_a * cos_b
        self.cos0 = np.hypot(cos_a, sin_a * sin_b)
        self.start = np.arctan2(sin_b, cos_a * cos_b)
        self.side, self.sin0 = np.where(sin0 < 0, -1.0, 1.0), np.abs(sin0)
        self.apart = np.radians(np.remainder(lon_g - lon_r + 180, 360) - 180)
        angles = np.pi * np.arange(48) / 48
        w = np.sqrt(
            1 - self.e2 * (self.sin0[:, None] ** 2 + (self.cos0[:, None] * np.cos(angles)) ** 2)
        )
        self.for_longitude, self.for_length = fourier(1 / (1 + w)), fourier(w)
        self.for_meridian = fourier(np.sqrt(1 - self.e2 * np.cos(angles) ** 2)[None])[0]
        sin_o, cos_o = self.reduced(lat_r)
        self.meridian_r, self.psi_r = self.meridian(sin_o, cos_o), self.isometric(sin_o, cos_o)
        at_start = self.start[:, None]
        self.lon_start = self.longitude(at_start)[:, 0]
        self.len_start = self.series(self.for_length, at_start)[:, 0]

    def __getitem__(self, i):
        return Pairs(self.x[i], self.f)

    def reduced(self, lat):
        s, c = sincos_deg(lat)
        s = (1 - self.f) * s
        r = np.hypot(s, c)
        return s / r, c / r

    def isometric(self, sin_b, cos_b):
        t = sin_b / ((1 - self.f) * cos_b)
        s = t / np.sqrt(1 + t * t)
        e = np.sqrt(abs(self.e2))
        return np.arcsinh(t) - (e * np.arctanh(e * s) if self.e2 >= 0 else -e * np.arctan(e * s))

    def meridian(self, sin_b, cos_b):
        beta, c = np.arctan2(sin_b, cos_b), self.for_meridian
        k = np.arange(1, 11)
        return A * (c[0] * beta + np.sin(2 * beta[..., None] * k) @ (c[1:] / (2 * k)))

    @staticmethod
    def series(c, sigma):
        """Integral of a Fourier series from 0 to sigma by Clenshaw's recurrence."""
        s, x = np.sin(2 * sigma), 2 * np.cos(2 * sigma)
        b1 = b2 = 0.0
        for k in range(10, 0, -1):
            b1, b2 = c[:, k, None] / (2 * k) + x * b1 - b2, b1
        return c[:, :1] * sigma + s * b1

    def longitude(self, sigma):
        s0, s, c = self.sin0[:, None], np.sin(sigma), np.cos(sigma)
        omega = sigma + np.arctan2((s0 - 1) * s * c, c * c + s0 * s * s)
        return omega - self.e2 * s0 * self.series(self.for_longitude, sigma)

    def values(self, sigma):
        """The sheet coordinate and both signed lengths at arcs of the shape (pairs, points)."""
        sin_b = self.cos0[:, None] * np.sin(sigma)
        cos_b = np.hypot(self.sin0[:, None], self.cos0[:, None] * np.cos(sigma))
        gained = self.side[:, None] * (self.longitude(sigma) - self.lon_start[:, None])
        climbed = self.isometric(sin_b, cos_b) - self.psi_r[:, None]
        slope = (self.sin_r / self.cos_r)[:, None]
        sheet = (self.apart[:, None] + gained - slope * climbed) / (2 * np.pi)
        s_g = A * (self.series(self.for_length, sigma) - self.len_start[:, None])
        s_r = (self.meridian(sin_b, cos_b) - self.meridian_r[:, None]) / self.cos_r[:, None]
        return sheet, s_g, s_r

    def place(self, sigma):
        """Latitude and longitude in degrees, and the sine of the angle between the curves."""
        cos_s = np.cos(sigma)
        sin_b, cos_b = self.cos0 * np.sin(sigma), np.hypot(self.sin0, self.cos0 * cos_s)
        lat = np.degrees(np.arctan2(sin_b, (1 - self.f) * cos_b))
        gained = self.side * (self.longitude(sigma[:, None])[:, 0] - self.lon_start)
        sine = np.abs(self.side * self.sin0 * self.cos_r - self.cos0 * cos_s * self.sin_r) / cos_b
        return lat, self.x[:, 1] + np.degrees(gained), sine


def grid(p, low, high, points):
    """Arcs between ``low`` and ``high`` that are dense next to the poles, with all extrema of K."""
    half = np.arctan2(p.sin0, 1 + p.cos0)
    reach = np.arcsinh(1 / np.tan(half))
    v = 2 * np.arctan(
        np.tan(half)[:, None] * np.sinh(reach[:, None] * np.linspace(0, 1, points + 1))
    )
    first = np.floor((np.min(low - np.pi / 2)) / np.pi)
    count = int(np.ceil((np.max(high) - np.pi / 2) / np.pi) - first) + 1
    vertices = np.pi / 2 + np.pi * (first + np.arange(count))
    arcs = np.concatenate([vertices[:, None, None] - v, vertices[:, None, None] + v])
    arcs = np.moveaxis(arcs, 0, 1).reshape(len(v), -1)
    arcs = np.concatenate([arcs, p.start[:, None], low[:, None], high[:, None]], axis=1)
    arcs = np.sort(np.clip(arcs, low[:, None], high[:, None]), axis=1)
    sheet = p.values(arcs)[0]
    rise = np.diff(sheet, axis=1)
    row, i = np.nonzero(rise[:, :-1] * rise[:, 1:] < 0)
    if len(row):
        q, up = p[row], np.where(rise[row, i] > 0, 1.0, -1.0)
        a, b, g = arcs[row, i], arcs[row, i + 2], (np.sqrt(5) - 1) / 2
        for _ in range(45):
            x1, x2 = b - g * (b - a), a + g * (b - a)
            k = q.values(np.stack([x1, x2], axis=1))[0]
            left = up * (k[:, 0] - k[:, 1]) > 0
            a, b = np.where(left, a, x1), np.where(left, x2, b)
        most = np.bincount(row, minlength=len(arcs)).max()
        place = np.arange(len(row)) - np.searchsorted(row, row)
        extra = np.repeat(arcs[:, -1:], most, axis=1)
        extra[row, place] = (a + b) / 2
        arcs = np.sort(np.concatenate([arcs, extra], axis=1), axis=1)
        sheet = p.values(arcs)[0]
    return arcs, sheet


def enumerate_all(p, low, high, points, best=0):
    """All crossings with low <= sigma <= high, or the ``best`` cheapest ones by a rough estimate.

    Returns a table of the crossings and a mask of the pairs left out."""
    arcs, sheet = grid(p, low, high, points)
    a, b = np.minimum(sheet[:, :-1], sheet[:, 1:]), np.maximum(sheet[:, :-1], sheet[:, 1:])
    first, last = np.ceil(a), np.floor(b)
    number = np.maximum(0, last - first + 1)
    out = number.sum(axis=1) > MOST
    number[out] = 0
    row, cell = np.nonzero(number)
    repeat = number[row, cell].astype(int)
    offset = np.arange(repeat.sum()) - np.repeat(np.cumsum(repeat) - repeat, repeat)
    row, cell = np.repeat(row, repeat), np.repeat(cell, repeat)
    k = first[row, cell] + offset
    if best and len(row):
        _, s_g, s_r = p.values(arcs)
        cost = np.abs(s_g) + np.abs(s_r)
        ka, kb = sheet[row, cell], sheet[row, cell + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.where(kb == ka, 0.0, (k - ka) / (kb - ka))
        rough = cost[row, cell] + t * (cost[row, cell + 1] - cost[row, cell])
        order = np.lexsort((rough, row))
        rank = np.arange(len(row)) - np.searchsorted(row[order], row[order])
        keep = order[rank < best]
        row, cell, k = row[keep], cell[keep], k[keep]
    q = p[row]
    lo, hi = arcs[row, cell], arcs[row, cell + 1]
    up = np.where(sheet[row, cell + 1] >= sheet[row, cell], 1.0, -1.0)
    for _ in range(54):
        middle = (lo + hi) / 2
        below = (q.values(middle[:, None])[0][:, 0] - k) * up < 0
        lo, hi = np.where(below, middle, lo), np.where(below, hi, middle)
    middle = (lo + hi) / 2
    _, s_g, s_r = q.values(middle[:, None])
    columns = [row, k, s_g[:, 0], s_r[:, 0], *q.place(middle), np.abs(q.cos_r)]
    found = np.rec.fromarrays(columns, names="row,k,s_g,s_r,lat,lon,sine,cos_r")
    # a crossing at a point of the grid belongs to two cells
    found = found[np.lexsort((found.s_g, found.k, found.row))]
    twin = np.zeros(len(found), bool)
    twin[1:] = (np.diff(found.row) == 0) & (np.diff(found.k) == 0) & (np.diff(found.s_g) < 1e-7)
    return found[~twin], out


def difference(results, wanted, f):
    """Differences between results and crossings of the reference in meters, across the curves.

    An error across the curves moves a crossing along them by a multiple of its size, which is the
    reciprocal of the sine of the angle between the curves. For the length of the loxodrome, the
    reciprocal of the cosine of its azimuth is a further factor."""
    lat, lon, s_g, s_r = (np.asarray(v, float) for v in results)
    e2 = f * (2 - f)
    s, c = sincos_deg(wanted.lat)
    w = 1 - e2 * s * s
    north = A * (1 - e2) / w**1.5 * np.radians(lat - wanted.lat)
    east = A * c / np.sqrt(w) * np.radians(np.remainder(lon - wanted.lon + 180, 360) - 180)
    parts = [np.hypot(north, east), s_g - wanted.s_g, (s_r - wanted.s_r) * wanted.cos_r]
    largest = np.max(np.abs(parts), axis=0) * wanted.sine
    return np.where(np.isnan(largest), np.inf, largest)


def random_lines(rng, n):
    lat = lambda: np.degrees(np.arcsin(rng.uniform(-1, 1, n)))  # noqa: E731
    lon = lambda: rng.uniform(-180, 180, n)  # noqa: E731
    return np.stack([lat(), lon(), rng.uniform(0, 360, n), lat(), lon(), rng.uniform(0, 360, n)], 1)


def whole_degrees(rng, n):
    """Lines with data in whole degrees, without meridians, parallels, and the equator.

    Another family contains loxodromes along a meridian. The solver treats the other special curves
    by formulas of their own, which ``differential_test.py`` and the test suite cover."""
    lat = lambda: rng.integers(-89, 90, n).astype(float)  # noqa: E731
    lon = lambda: rng.integers(-180, 181, n).astype(float)  # noqa: E731
    azimuth = lambda: rng.integers(0, 360, n).astype(float)  # noqa: E731
    x = np.stack([lat(), lon(), azimuth(), lat(), lon(), azimuth()], axis=1)
    equator = (x[:, 0] == 0) & (x[:, 2] % 180 == 90)
    return x[(x[:, 2] % 180 != 0) & (x[:, 5] % 90 != 0) & ~equator]


def along_a_meridian(rng, n):
    """Random geodesics, and loxodromes that follow a meridian to the north or to the south."""
    x = random_lines(rng, n)
    x[:, 5] = rng.choice([0.0, 180.0], n)
    return x


def unchanged(results):
    return results


def closest(x, f, solver, points=GRID, change=unchanged):
    """The closest crossing against all crossings within three half revolutions on both sides."""
    with dromic.geodesic_backend(solver):
        results = dromic.geodesic_rhumb_intersect(*x.T, ellipsoid=dromic.Ellipsoid(A, f))
    results = np.array(change(results))
    p = Pairs(x, f)
    all_found, out = enumerate_all(p, p.start - 3 * np.pi, p.start + 3 * np.pi, points, best=8)
    row, cost = all_found.row, np.abs(all_found.s_g) + np.abs(all_found.s_r)
    lowest = np.full(len(x), np.inf)
    np.minimum.at(lowest, row, cost)
    use = ~out & np.isfinite(lowest)
    # crossings of the reference that nothing undercuts, apart from rounding errors
    best = cost <= lowest[row] + 1e-6 + 1e-12 * lowest[row]
    row, off = row[best], difference(results[:, row[best]], all_found[best], f)
    excess = np.full(len(x), np.inf)
    np.minimum.at(excess, row, off)
    excess[~use] = 0.0
    wrong = excess > ACROSS
    repeated = wrong & (points == GRID)
    if repeated.any():
        i = np.flatnonzero(repeated)
        again = closest(x[i], f, solver, 32 * GRID, lambda _: results[:, i])
        wrong[i], excess[i] = again["wrong"], again["excess"]
    r = {"use": use, "wrong": wrong, "excess": excess, "crossings": use.astype(int)}
    return r | {"repeated": repeated}


def lines_of(y, f):
    """Azimuths and lengths of geodesic segments (PROJ) and loxodrome segments (closed form)."""
    lat1, lon1, lat2, lon2, la1, lo1, la2, lo2 = y.T
    azimuth, _, length = pyproj.Geod(a=A, f=f).inv(lon1, lat1, lon2, lat2)
    p = Pairs(np.stack([lat1, lon1, azimuth, la1, lo1, np.full(len(y), 45.0)], axis=1), f)
    s1, c1 = p.reduced(la1)
    s2, c2 = p.reduced(la2)
    east = np.radians(np.remainder(lo2 - lo1 + 180, 360) - 180)
    north = p.isometric(s2, c2) - p.isometric(s1, c1)
    bearing = np.degrees(np.arctan2(east, north))
    x = np.stack([lat1, lon1, azimuth, la1, lo1, bearing], axis=1)
    q = Pairs(x, f)
    return x, length, (q.meridian(s2, c2) - q.meridian(s1, c1)) / q.cos_r


def in_order(all_found, inside, pairs):
    """Selected crossings of the reference for each pair, in the order along the geodesic."""
    chosen = all_found[inside]
    chosen = chosen[np.lexsort((chosen.s_g, chosen.row))]
    number = np.bincount(chosen.row, minlength=pairs)
    return chosen, number, np.concatenate([[0], np.cumsum(number)])


def segments(y, f, solver, points=GRID, change=unchanged):
    """All crossings of two segments."""
    x, length_g, length_r = lines_of(y, f)
    p = Pairs(x, f)
    end = p.start + 1.02 * length_g / (A * (1 - max(f, 0.0))) + 1e-6
    all_found, out = enumerate_all(p, p.start - 1e-6, end, points)
    row, s_g, s_r = all_found.row, all_found.s_g, all_found.s_r
    lg, lr = length_g[row], length_r[row]
    near = (s_g > -EDGE) & (s_g < lg + EDGE) & (s_r > -EDGE) & (s_r < lr + EDGE)
    at_end = near & (
        (np.abs(s_g) < EDGE)
        | (np.abs(s_g - lg) < EDGE)
        | (np.abs(s_r) < EDGE)
        | (np.abs(s_r - lr) < EDGE)
    )
    use = ~out & (np.bincount(row[at_end], minlength=len(y)) == 0)
    chosen, expected, begin = in_order(all_found, near & ~at_end, len(y))
    excess = np.zeros(len(y))
    ellipsoid = dromic.Ellipsoid(A, f)
    with dromic.geodesic_backend(solver):
        for i in np.flatnonzero(use):
            hits = change(
                dromic.geodesic_rhumb_segment_intersections(*y[i].tolist(), ellipsoid=ellipsoid)
            )
            wanted = chosen[begin[i] : begin[i + 1]]
            if len(hits[2]) != len(wanted):
                excess[i] = np.inf
            elif len(wanted):
                excess[i] = np.max(difference(hits, wanted, f))
    wrong = excess > ACROSS
    repeated = wrong & (points == GRID)
    if repeated.any():
        i = np.flatnonzero(repeated)
        again = segments(y[i], f, solver, 32 * GRID, change)
        wrong[i], excess[i], use[i] = again["wrong"], again["excess"], again["use"]
        expected[i] = again["crossings"]
    r = {"use": use, "wrong": wrong, "excess": excess, "crossings": np.where(use, expected, 0)}
    return r | {"repeated": repeated}


def ranges(x, bounds, f, solver, points=GRID, change=unchanged):
    """All crossings in a range of lengths, and the first crossing after its beginning."""
    low, high = bounds.T
    p = Pairs(x, f)
    per_arc = A * (1 - max(f, 0.0)), A * (1 - min(f, 0.0))
    a = p.start + np.where(low < 0, low / per_arc[0], low / per_arc[1]) * 1.001 - 1e-6
    b = p.start + np.where(high < 0, high / per_arc[1], high / per_arc[0]) * 1.001 + 1e-6
    all_found, out = enumerate_all(p, np.minimum(a, b), np.maximum(a, b), points)
    row, s_g = all_found.row, all_found.s_g
    lo, hi = low[row], high[row]
    at_end = (np.abs(s_g - lo) < EDGE) | (np.abs(s_g - hi) < EDGE)
    inside = (s_g >= lo) & (s_g <= hi)
    use = ~out & (np.bincount(row[at_end], minlength=len(x)) == 0)
    chosen, expected, begin = in_order(all_found, inside, len(x))
    excess = np.zeros(len(x))
    ellipsoid = dromic.Ellipsoid(A, f)
    with dromic.geodesic_backend(solver):
        for i in np.flatnonzero(use):
            line = x[i].tolist()
            hits = dromic.geodesic_rhumb_intersections_within(
                *line,
                float(high[i]),
                s_geod_min=float(low[i]),
                max_hits=2 * MOST,
                ellipsoid=ellipsoid,
            )
            hits, wanted = change(hits), chosen[begin[i] : begin[i + 1]]
            if len(hits[2]) != len(wanted):
                excess[i] = np.inf
            elif len(wanted):
                after = dromic.geodesic_rhumb_intersect_next_scalar(
                    *line, float(low[i]), ellipsoid=ellipsoid
                )
                after = np.array(after)[:, None]
                excess[i] = max(
                    np.max(difference(hits, wanted, f)), difference(after, wanted[:1], f)[0]
                )
    wrong = excess > ACROSS
    repeated = wrong & (points == GRID)
    if repeated.any():
        i = np.flatnonzero(repeated)
        again = ranges(x[i], bounds[i], f, solver, 32 * GRID, change)
        wrong[i], excess[i], use[i] = again["wrong"], again["excess"], again["use"]
        expected[i] = again["crossings"]
    r = {"use": use, "wrong": wrong, "excess": excess, "crossings": np.where(use, expected, 0)}
    return r | {"repeated": repeated}


def all_sizes(rng, n):
    """Two segments in the same region, with sizes from 100 meters to thousands of kilometers."""
    center = np.stack([rng.uniform(-65, 65, n), rng.uniform(-180, 180, n)], axis=1)
    y = np.tile(center, 4) + rng.uniform(-1, 1, (n, 8)) * 10 ** rng.uniform(-3, 1.6, n)[:, None]
    y[:, 0::2] = np.clip(y[:, 0::2], -89, 89)
    return y[y[:, 4] != y[:, 6]]


def across_equator(rng, n):
    """Long segments across the equator, which can cross three times."""
    lat, lon, d = rng.uniform(20, 60, n), rng.uniform(-180, 180, n), rng.uniform(100, 175, n)
    move = lambda a, b: rng.uniform(a, b, n)  # noqa: E731
    geodesic = -lat, lon, lat + move(-6, 6), lon + d
    loxodrome = move(-6, 6) - lat, lon + move(-6, 12), lat + move(-6, 6), lon + d + move(-12, 6)
    return np.stack([*geodesic, *loxodrome], axis=1)


def with_bounds(rng, n):
    low = rng.uniform(-3e7, 3e7, n)
    return random_lines(rng, n), np.stack([low, low + rng.uniform(1e6, 5e7, n)], axis=1)


FAMILIES = {
    "lines": (closest, random_lines, 2000),
    "lines in whole degrees": (closest, whole_degrees, 2000),
    "segments of all sizes": (segments, all_sizes, 2000),
    "segments across the equator": (segments, across_equator, 2000),
    "ranges": (ranges, with_bounds, 500),
    "lines along a meridian": (closest, along_a_meridian, 2000),
}
SHARE = 10_000
"""Pairs that share one seed."""
PLAN = (
    ("lines", "WGS84", "rust", 400_000),
    ("lines in whole degrees", "WGS84", "rust", 200_000),
    ("segments of all sizes", "WGS84", "rust", 200_000),
    ("segments across the equator", "WGS84", "rust", 200_000),
    ("ranges", "WGS84", "rust", 50_000),
    *(("lines", name, "rust", 20_000) for name in ("sphere", "f = 0.01", "f = -0.01")),
    *(
        ("segments across the equator", name, "rust", 20_000)
        for name in ("sphere", "f = 0.01", "f = -0.01")
    ),
    ("lines", "WGS84", "numpy", 20_000),
    ("segments across the equator", "WGS84", "numpy", 10_000),
    ("lines along a meridian", "WGS84", "rust", 20_000),
)


MISTAKES = {
    "moved by a millimeter": lambda r: (np.asarray(r[0]) + 9e-9, *r[1:]),
    "both lengths zero": lambda r: (*r[:2], 0 * np.asarray(r[2]), 0 * np.asarray(r[3])),
    "half of both lengths": lambda r: (*r[:2], np.asarray(r[2]) / 2, np.asarray(r[3]) / 2),
}
IN_LISTS = {
    "one crossing left out": lambda r: [v[:-1] for v in r],
    "one crossing twice": lambda r: [np.append(v, v[-1:]) for v in r],
}
"""Changes of the results that the comparison must notice."""


def following(x):
    """The next crossing in place of the closest one."""

    def change(results):
        rows = np.column_stack([x, np.asarray(results[2]) + 1.0]).tolist()
        return np.array([dromic.geodesic_rhumb_intersect_next_scalar(*row) for row in rows]).T

    return change


def deliberate_mistakes():
    """Number of pairs with a changed result, and number of those that the comparison notices."""
    rows = []
    for family, (query, make, _) in FAMILIES.items():
        n = 200 if family == "ranges" else 1000
        data = make(np.random.default_rng(20261225), n)
        data = data if isinstance(data, tuple) else (data,)
        lines = query is closest
        extra = {"the next crossing instead": following(data[0])} if lines else IN_LISTS
        for mistake, change in (MISTAKES | extra).items():
            # one point more per quarter turn, so that no second scan follows
            r = query(*data, WGS84, "rust", GRID + 1, change)
            changed = r["use"] & (r["crossings"] > 0)
            noticed = int((r["wrong"] & changed).sum())
            rows.append({"family": family, "mistake": mistake, "pairs": int(changed.sum())})
            rows[-1]["noticed"] = noticed
            print(rows[-1], flush=True)
    return rows


def one_share(task):
    """Tests one share of a family and counts its results."""
    row, part, total = task
    family, ellipsoid, solver, _ = PLAN[row]
    query, make, chunk = FAMILIES[family]
    rng, f = np.random.default_rng([20261225, row, part]), ELLIPSOIDS[ellipsoid]
    tally = {"pairs": 0, "crossings": 0, "not_oblique": 0, "left_out": 0, "repeated": 0}
    tally |= {"wrong": 0, "largest": 0.0}
    several = np.zeros(4, int)
    begin = time.time()
    for size in [chunk] * (total // chunk) + [total % chunk] * (total % chunk > 0):
        data = make(rng, size)
        data = data if isinstance(data, tuple) else (data,)
        r = query(*data, f, solver)
        tally["not_oblique"] += size - len(data[0])
        use = r["use"]
        tally["pairs"] += int(use.sum())
        tally["left_out"] += int((~use).sum())
        tally["repeated"] += int(r["repeated"].sum())
        tally["wrong"] += int((r["wrong"] & use).sum())
        tally["crossings"] += int(r["crossings"][use].sum())
        good = use & ~r["wrong"]
        tally["largest"] = max(tally["largest"], float(np.max(r["excess"][good], initial=0.0)))
        several += np.bincount(np.minimum(r["crossings"][use], 3), minlength=4)
    return row, tally, several, time.time() - begin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=1.0, help="share of the pairs to test")
    parser.add_argument("--processes", type=int, default=os.cpu_count())
    parser.add_argument("--out", default=str(ROOT / "paper" / "enumeration_test.json"))
    args = parser.parse_args()
    mistakes = deliberate_mistakes()
    tasks = []
    for row, (*_, total) in enumerate(PLAN):
        left, part = max(1, int(total * args.scale)), 0
        while left:
            tasks.append((row, part, min(left, SHARE)))
            left, part = left - tasks[-1][2], part + 1
    rows = [
        {"family": family, "ellipsoid": ellipsoid, "solver": solver, "pairs": 0, "crossings": 0}
        | {"not_oblique": 0, "left_out": 0, "repeated": 0, "wrong": 0, "largest": 0.0}
        | {"with_0_1_2_3": [0] * 4, "seconds": 0.0}
        for family, ellipsoid, solver, _ in PLAN
    ]
    with ProcessPoolExecutor(args.processes) as pool:
        for row, tally, several, seconds in pool.map(one_share, tasks):
            r = rows[row]
            for key in ("pairs", "crossings", "not_oblique", "left_out", "repeated", "wrong"):
                r[key] += tally[key]
            r["largest"] = max(r["largest"], tally["largest"])
            r["with_0_1_2_3"] = [
                a + int(b) for a, b in zip(r["with_0_1_2_3"], several, strict=True)
            ]
            r["seconds"] = round(r["seconds"] + seconds, 1)
    for r in rows:
        print(r)
    record = {
        "points_per_quarter_turn": GRID,
        "range_of_lines": "three half revolutions on both sides",
        "not_compared_within_m_of_an_end": EDGE,
        "largest_difference_across_the_curves_m": ACROSS,
        "deliberate_mistakes": mistakes,
        "rows": rows,
        "pairs": sum(r["pairs"] for r in rows),
        "repeated": sum(r["repeated"] for r in rows),
        "wrong": sum(r["wrong"] for r in rows),
    }
    Path(args.out).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print("{pairs} pairs, {repeated} second scans, {wrong} wrong results".format(**record))


if __name__ == "__main__":
    main()
