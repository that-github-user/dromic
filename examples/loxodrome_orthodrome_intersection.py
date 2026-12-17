"""Intersect a rhumb line (loxodrome) with a geodesic (orthodrome) on the WGS84 ellipsoid.

Navigation problem: where does a constant-bearing track cross a great-circle track, and how
far along each must a vessel travel to get there? ``dromic`` solves this exactly on the
ellipsoid (not on a sphere). This example also finds every crossing within a distance window
and the crossing of two finite segments.

Run::

    python examples/loxodrome_orthodrome_intersection.py
"""

from __future__ import annotations

import numpy as np

import dromic


def km(meters: float) -> float:
    """Convert meters to kilometers."""
    return float(meters) / 1000.0


def main() -> None:
    # Geodesic from (0, 0) heading 45 deg; rhumb from (0, 2) at constant 315 deg.
    lat, lon, s_geod, s_rhumb = dromic.geodesic_rhumb_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
    print("Primary intersection of the unbounded lines")
    print(f"  point             : lat {lat:.6f}, lon {lon:.6f}")
    print(f"  along the geodesic: {km(s_geod):.3f} km")
    print(f"  along the rhumb   : {km(s_rhumb):.3f} km")

    # Independent check: walk each line from its origin and confirm both land on the point.
    g_lat, g_lon, _ = dromic.geodesic_direct_scalar(0.0, 0.0, 45.0, s_geod)
    r_lat, r_lon = dromic.rhumb_direct_scalar(0.0, 2.0, 315.0, s_rhumb)
    print(f"  walked geodesic -> ({g_lat:.9f}, {g_lon:.9f})")
    print(f"  walked rhumb    -> ({r_lat:.9f}, {r_lon:.9f})")

    # Two long legs that cross in the middle: finite segments given by their endpoints.
    hit_lats, hit_lons, hit_sg, hit_sr = dromic.geodesic_rhumb_segment_intersections(
        0.0, 0.0, 10.0, 10.0, 0.0, 10.0, 10.0, 0.0
    )
    print(f"\nSegment crossings: {len(hit_lats)}")
    for k in range(len(hit_lats)):
        print(f"  hit {k}: lat {hit_lats[k]:.5f}, lon {hit_lons[k]:.5f},", end=" ")
        print(f"s_geod {km(hit_sg[k]):.2f} km, s_rhumb {km(hit_sr[k]):.2f} km")

    # All crossings of two unbounded lines within a distance window along the geodesic.
    in_lats, _, in_sg, _ = dromic.geodesic_rhumb_intersections_within(
        0.0, 0.0, 45.0, 0.0, 2.0, 315.0, s_geod_max=40_000_000.0
    )
    print(f"\nCrossings within 40,000 km of geodesic travel: {len(in_lats)}")
    nearest = np.round(np.sort(np.abs(in_sg))[:3] / 1000.0, 1).tolist()
    print(f"  nearest geodesic distances (km): {nearest}")

    # Optional: rhumb-rhumb intersection, when this dromic version provides it.
    rhumb_intersect = getattr(dromic, "rhumb_intersect", None)
    if rhumb_intersect is None:
        print("\n(rhumb_intersect is not available in this dromic version; skipping)")
    else:
        rr_lat, rr_lon, s1, s2 = rhumb_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
        print(f"\nrhumb x rhumb: lat {rr_lat:.6f}, lon {rr_lon:.6f}", end=" ")
        print(f"({km(s1):.2f} km, {km(s2):.2f} km)")


if __name__ == "__main__":
    main()
