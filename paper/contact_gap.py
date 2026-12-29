"""Gaps of the computed crossings next to random contacts on WGS84.

At a contact the place of a crossing is ill-conditioned, so the paper judges a result there by its
distance from both curves. The script places a loxodrome next to a contact with a random geodesic.
In every second pair the curves overlap by ``1e-9.5`` to ``1e-3`` meters. In the other pairs the
overlap lies between 10 and -40 nanometers, where a negative number means a miss. Then the script
runs the query for all crossings next to the contact, and it computes in 45-digit arithmetic, from
the same binary inputs,

- the exact overlap, and from it the number of crossings that the solver should find: two for an
  overlap, one contact for a miss of up to 20 nanometers, and none beyond,
- the distance of every reported point from the geodesic and from the loxodrome, across the curves.
  At a miss no point can lie on both curves, so the width of the gap is subtracted there.

Rounding decides close to the limits. The script therefore records the largest overlap or miss for
which the solver confused a contact with two crossings, and how far from the limit of 20 nanometers
it still decided otherwise. The families are oblique loxodromes, which touch a random geodesic at a
latitude of at least one degree, and parallels at the vertex of a geodesic, whose latitude covers
all orders of magnitude from 0.01 to 89 degrees. Both origins lie up to 10,000 kilometers from the
contact.

Run it with ``python paper/contact_gap.py`` (about six minutes, needs ``mpmath``). It writes
``paper/contact_gap.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
from wgs84_accuracy import DEG, E2, PI, A, F, Geodesic, Loxodrome, isometric, summary

import dromic

OUT_PATH = Path(__file__).resolve().parent / "contact_gap.json"
SEED = 20261225
LIMIT_NM = 20.0
"""Largest miss that the solver reports as a contact."""
REACH = 1e7
"""Largest distance in meters between the origins and the contact, along both curves."""


def radii(tan_phi: Any) -> tuple[Any, Any]:
    """Radii of curvature of the meridian and of the parallel."""
    sin2 = tan_phi**2 / (1 + tan_phi**2)
    w2 = 1 - E2 * sin2
    return A * (1 - E2) / w2 / mp.sqrt(w2), A * mp.sqrt((1 - sin2) / w2)


def wrapped(degrees: Any) -> Any:
    return degrees - 360 * mp.nint(degrees / 360)


def random_overlap(rng: np.random.Generator) -> float:
    """Overlap in meters, negative for a miss."""
    return 10.0 ** rng.uniform(-9.5, -3) if rng.random() < 0.5 else rng.uniform(-40e-9, 10e-9)


class Contact:
    """A geodesic and a loxodrome that almost touch."""

    line: tuple[float, ...]
    """Latitude, longitude, and azimuth of the geodesic, and the same for the loxodrome."""
    s_geod: float
    """Length of the geodesic to the critical point."""
    reach: float
    """Meters on both sides of this point in which the crossings are sought."""
    overlap: Any
    """Distance by which the curves overlap there, negative if they miss each other."""

    def window(self, tan_phi: Any, sine: Any) -> float:
        """Meters on both sides of the contact that contain its crossings and no others.

        Two crossings lie ``sqrt(2 d / kappa)`` from the contact for the overlap ``d`` and the
        relative curvature ``kappa`` of the curves, whose bearing has the given sine.
        """
        kappa = abs(tan_phi / mp.sqrt(1 + tan_phi**2) * sine) / radii(tan_phi)[1]
        return float(10 + 3 * mp.sqrt(2 * max(abs(self.overlap), mp.mpf(40e-9)) / kappa))

    def from_geodesic(self, hit: Any) -> Any:
        """Distance of a reported point from the geodesic, across the curve."""
        curve, g = self.geodesic.curve, self.geodesic
        sigma = curve.arc(curve.length(g.start) + mp.mpf(hit[2]))
        tan_phi = curve.tan_phi(sigma)
        meridian, parallel = radii(tan_phi)
        lon = g.lon + (curve.longitude(sigma) - curve.longitude(g.start)) / DEG
        north = (hit[0] - mp.atan(tan_phi) / DEG) * DEG * meridian
        east = wrapped(hit[1] - lon) * DEG * parallel
        azimuth = mp.atan2(curve.sin0, curve.cos0 * mp.cos(sigma))
        return abs(east * mp.cos(azimuth) - north * mp.sin(azimuth))

    def from_loxodrome(self, hit: Any) -> Any:
        """Distance of a reported point from the loxodrome, across the curve."""
        raise NotImplementedError


class Oblique(Contact):
    def __init__(self, rng: np.random.Generator) -> None:
        while True:
            lat_g = np.degrees(np.arcsin(rng.uniform(-0.98, 0.98)))
            lon_g, azi_g, azi_r = rng.uniform(-180, 180), rng.uniform(0, 360), rng.uniform(0, 360)
            self.geodesic = g = Geodesic(lat_g, lon_g, azi_g * DEG)
            curve, bearing = g.curve, azi_r * DEG
            cosine = curve.sin0 / curve.cos0 * mp.cot(bearing)
            if abs(cosine) > mp.mpf("0.999"):
                continue
            side = rng.choice([-1, 1])
            sigma = side * mp.acos(cosine) + 2 * PI * rng.integers(-1, 2)
            s_geod = curve.length(sigma) - curve.length(g.start)
            tan_phi = curve.tan_phi(sigma)
            if abs(s_geod) > REACH or abs(tan_phi) < mp.tan(DEG):
                continue
            # the origin lies up to 10,000 km away along the loxodrome
            away = rng.uniform(-1, 1) * REACH * float(mp.cos(bearing)) / 111e3
            lat_r = float(mp.atan(tan_phi) / DEG) + away
            if abs(lat_r) < 85:
                break
        wanted = random_overlap(rng)
        # K has a minimum at the critical point for a positive curvature and a maximum otherwise
        bend = mp.sign(mp.tan(bearing) * mp.sin(sigma))
        climbed = isometric(tan_phi) - isometric(mp.tan(lat_r * DEG))
        gained = curve.longitude(sigma) - curve.longitude(g.start) - mp.tan(bearing) * climbed
        width = radii(tan_phi)[1] * abs(mp.cos(bearing))
        lon_r = float(wrapped(lon_g + (gained + bend * wanted / width) / DEG))
        self.line = (lat_g, lon_g, azi_g, lat_r, lon_r, azi_r)
        self.s_geod = float(s_geod)
        self.loxodrome = Loxodrome(lat_r, lon_r, bearing)
        self.overlap = -bend * wrapped(lon_g + gained / DEG - lon_r) * DEG * width
        self.reach = self.window(tan_phi, mp.sin(bearing))

    def from_loxodrome(self, hit: Any) -> Any:
        r, tan_phi = self.loxodrome, mp.tan(hit[0] * DEG)
        lon = r.lon + (isometric(tan_phi) - r.psi) * r.sin / r.cos / DEG
        return abs(wrapped(hit[1] - lon) * DEG * radii(tan_phi)[1] * r.cos)


class AtVertex(Contact):
    def __init__(self, rng: np.random.Generator) -> None:
        while True:
            vertex = 10.0 ** rng.uniform(-2, np.log10(89))
            lat_g = vertex * rng.uniform(-0.999, 0.999)
            cosines = np.cos(np.arctan((1 - float(F)) * np.tan(np.radians([vertex, lat_g]))))
            azi_g = np.degrees(np.arcsin(cosines[0] / cosines[1]))
            azi_g = rng.choice([-1, 1]) * rng.choice([azi_g, 180 - azi_g])
            lon_g = rng.uniform(-180, 180)
            self.geodesic = g = Geodesic(lat_g, lon_g, azi_g * DEG)
            curve, side = g.curve, rng.choice([-1, 1])
            sigma = side * PI / 2
            s_geod = curve.length(sigma) - curve.length(g.start)
            tan_phi = curve.tan_phi(sigma)
            if abs(s_geod) < REACH:
                break
        wanted = random_overlap(rng)
        meridian = radii(tan_phi)[0]
        self.lat = float((mp.atan(tan_phi) - side * wanted / meridian) / DEG)
        lon_r = rng.uniform(-180, 180)
        self.line = (lat_g, lon_g, azi_g, self.lat, lon_r, 90.0)
        self.s_geod = float(s_geod)
        self.overlap = side * (mp.atan(tan_phi) - self.lat * DEG) * meridian
        self.reach = self.window(tan_phi, 1)

    def from_loxodrome(self, hit: Any) -> Any:
        return abs(hit[0] - mp.mpf(self.lat)) * DEG * radii(mp.tan(self.lat * DEG))[0]


FAMILIES = {"oblique loxodromes": Oblique, "parallels": AtVertex}


def test(family: str, pairs: int) -> dict[str, Any]:
    """Runs the query next to ``pairs`` contacts of one family."""
    rng = np.random.default_rng(SEED)
    crossings: list[tuple[float, float]] = []  # distances from both curves where they overlap
    contacts: list[float] = []  # larger distance at a miss, without the width of the gap
    confused, off_limit, wrong = 0.0, 0.0, 0
    for _ in range(pairs):
        contact = FAMILIES[family](rng)
        s, reach = contact.s_geod, contact.reach
        found = dromic.geodesic_rhumb_intersections_within(
            *contact.line, s + reach, s_geod_min=s - reach
        )
        hits = np.column_stack(found)
        overlap = float(contact.overlap) * 1e9
        for hit in hits:
            geodesic = float(contact.from_geodesic(hit)) * 1e9
            loxodrome = float(contact.from_loxodrome(hit)) * 1e9
            if overlap > 0:
                crossings.append((geodesic, loxodrome))
            else:
                contacts.append(abs(max(geodesic, loxodrome) + overlap))
        expected = 2 if overlap > 0 else 1 if overlap >= -LIMIT_NM else 0
        numbers = {len(hits), expected}
        if numbers == {1, 2}:
            confused = max(confused, abs(overlap))
        elif numbers == {0, 1}:
            off_limit = max(off_limit, abs(overlap + LIMIT_NM))
        elif len(numbers) > 1:
            wrong += 1
    table = np.array(crossings)
    return {
        "family": family,
        "pairs": pairs,
        "points_on_overlapping_curves": len(crossings),
        "from_geodesic_nm": summary(table[:, 0]),
        "from_loxodrome_nm": summary(table[:, 1]),
        "contacts_at_a_miss": len(contacts),
        "beyond_the_gap_nm": summary(np.array(contacts)),
        "contact_confused_with_two_crossings_up_to_nm": confused,
        "contact_confused_with_a_miss_up_to_nm_from_the_limit": off_limit,
        "other_numbers_of_crossings": wrong,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=10_000, help="contacts of each family")
    args = parser.parse_args()
    start, rows = time.perf_counter(), []
    for solver in ("rust", "numpy"):
        with dromic.geodesic_backend(solver):
            for family in FAMILIES:
                row = {"solver": solver} | test(family, args.pairs)
                rows.append(row)
                print(row, f"({time.perf_counter() - start:.0f} s)", flush=True)
    record = {"limit_nm": LIMIT_NM, "flattening": float(F), "rows": rows}
    OUT_PATH.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
