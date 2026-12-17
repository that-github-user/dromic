"""Aviation: sample a great-circle (geodesic) flight path and check its properties.

Samples the geodesic from New York (JFK) to London (LHR) at a fixed along-track spacing,
shows how the true heading changes along a great circle, and compares the geodesic length
against the constant-heading rhumb line.

Run::

    python examples/aviation_great_circle.py
"""

from __future__ import annotations

import numpy as np

import dromic

METERS_PER_NAUTICAL_MILE = 1852.0

JFK = (40.6413, -73.7781)
LHR = (51.4700, -0.4543)


def nmi(meters: float) -> float:
    """Convert meters to nautical miles."""
    return meters / METERS_PER_NAUTICAL_MILE


def main() -> None:
    lat1, lon1 = JFK
    lat2, lon2 = LHR

    azi1, azi2, s12 = dromic.geodesic_inverse_scalar(lat1, lon1, lat2, lon2)
    print(f"JFK -> LHR geodesic: {nmi(s12):.1f} nmi")
    print(f"  departure true heading {azi1:.2f} deg, arrival true heading {azi2:.2f} deg")

    # Waypoints roughly every 250 nautical miles, including both endpoints.
    lats, lons = dromic.geodesic_intermediate(
        lat1, lon1, lat2, lon2, max_del_s=250.0 * METERS_PER_NAUTICAL_MILE
    )
    print(f"\n{len(lats)} waypoints (<= 250 nmi apart):")
    for i, (lat, lon) in enumerate(zip(lats.tolist(), lons.tolist(), strict=True)):
        print(f"  {i:2d}: lat {lat:8.4f}  lon {lon:9.4f}")

    # Every sampled point lies on the geodesic: its cross-track distance is ~0 (meters).
    xtd, atd = dromic.geodesic_cross_track(lat1, lon1, lat2, lon2, lats, lons)
    print(f"\nmax |cross-track| of samples: {np.abs(xtd).max():.3e} m")
    print(f"along-track of last sample  : {nmi(atd[-1]):.1f} nmi (geodesic {nmi(s12):.1f} nmi)")

    # Initial true heading of each leg between consecutive waypoints rotates along a great circle.
    headings, _, leg_s = dromic.geodesic_inverse(lats[:-1], lons[:-1], lats[1:], lons[1:])
    print(f"\nleg heading changes from {headings[0]:.1f} to {headings[-1]:.1f} deg")
    print(f"sum of {len(leg_s)} leg lengths: {nmi(leg_s.sum()):.1f} nmi")

    # Constant-heading alternative.
    rhumb_azi, rhumb_s = dromic.rhumb_inverse_scalar(lat1, lon1, lat2, lon2)
    print(f"\nrhumb line: {nmi(rhumb_s):.1f} nmi at constant heading {rhumb_azi:.2f} deg")
    saved = rhumb_s - s12
    print(f"geodesic saves {nmi(saved):.1f} nmi ({100 * saved / rhumb_s:.2f} %)")


if __name__ == "__main__":
    main()
