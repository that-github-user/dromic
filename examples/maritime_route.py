"""Maritime passage planning: constant-bearing (rhumb) versus shortest (geodesic) route.

A ship steering a fixed compass course follows a rhumb line (loxodrome). The shortest
path between the same ports is the geodesic (orthodrome). This example compares both for
a North Atlantic crossing and prints waypoints for the constant-bearing leg.

Run::

    python examples/maritime_route.py

Only the core ``dromic`` package (NumPy backend or optional ``dromic-rs``) is required.
"""

from __future__ import annotations

import dromic

METERS_PER_NAUTICAL_MILE = 1852.0

# (latitude, longitude) in degrees; latitude first everywhere in dromic.
NORFOLK = (36.85, -76.29)
SOUTHAMPTON = (50.90, -1.40)


def nmi(meters: float) -> float:
    """Convert meters to nautical miles."""
    return meters / METERS_PER_NAUTICAL_MILE


def main() -> None:
    lat1, lon1 = NORFOLK
    lat2, lon2 = SOUTHAMPTON

    rhumb_azi, rhumb_s = dromic.rhumb_inverse_scalar(lat1, lon1, lat2, lon2)
    geod_azi1, _, geod_s = dromic.geodesic_inverse_scalar(lat1, lon1, lat2, lon2)

    print("Norfolk -> Southampton (WGS84)")
    print(f"  rhumb line : {nmi(rhumb_s):8.1f} nmi, constant course {rhumb_azi:6.2f} deg")
    print(f"  geodesic   : {nmi(geod_s):8.1f} nmi, initial course  {geod_azi1:6.2f} deg")
    extra = rhumb_s - geod_s
    print(f"  penalty for constant bearing: {nmi(extra):.1f} nmi ({100 * extra / geod_s:.2f} %)")

    # Waypoints every ~500 nautical miles along the constant-bearing leg.
    lats, lons = dromic.rhumb_intermediate(
        lat1, lon1, lat2, lon2, max_del_s=500.0 * METERS_PER_NAUTICAL_MILE
    )
    print("\nRhumb waypoints (about every 500 nmi):")
    for i, (lat, lon) in enumerate(zip(lats.tolist(), lons.tolist(), strict=True)):
        print(f"  WP{i}: lat {lat:8.4f}  lon {lon:9.4f}")

    # Sanity check: stepping the full rhumb distance along the course reaches the destination.
    end_lat, end_lon = dromic.rhumb_direct_scalar(lat1, lon1, rhumb_azi, rhumb_s)
    print(f"\nrhumb_direct round trip error: {abs(end_lat - lat2):.1e} deg lat,", end=" ")
    print(f"{abs(end_lon - lon2):.1e} deg lon")

    # How far does the rhumb line stray from the great-circle (geodesic) track?
    xtd, _ = dromic.geodesic_cross_track(lat1, lon1, lat2, lon2, lats, lons)
    print(f"max rhumb-waypoint offset from the geodesic: {nmi(abs(xtd).max()):.1f} nmi")


if __name__ == "__main__":
    main()
