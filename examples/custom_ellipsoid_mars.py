"""Custom reference ellipsoids: Mars, the Moon, and a user-defined planetary body.

``dromic`` ships presets (``WGS84``, ``GRS80``, ``MARS``, ``MOON``, ...) and accepts any
ellipsoid with flattening ``|f| <= 0.01`` (oblate, spherical, or prolate). Every solver is
available as an ``Ellipsoid`` method, so planetary missions use the same exact algorithms
as Earth work.

Run::

    python examples/custom_ellipsoid_mars.py
"""

from __future__ import annotations

import dromic

# Approximate Olympus Mons and Gale Crater planetographic coordinates (degrees).
OLYMPUS_MONS = (18.65, -133.8)
GALE_CRATER = (-5.4, 137.8)


def km(meters: float) -> float:
    """Convert meters to kilometers."""
    return float(meters) / 1000.0


def main() -> None:
    mars = dromic.MARS
    print(f"{mars.name}: a = {mars.a:.1f} m, 1/f = {1.0 / mars.f:.3f}, b = {mars.b:.1f} m")

    azi1, azi2, s12 = mars.geodesic_inverse_scalar(*OLYMPUS_MONS, *GALE_CRATER)
    print(f"\nOlympus Mons -> Gale Crater on {mars.name}")
    print(f"  geodesic: {km(s12):.2f} km, initial azimuth {azi1:.2f} deg, final {azi2:.2f} deg")
    rhumb_azi, rhumb_s = mars.rhumb_inverse_scalar(*OLYMPUS_MONS, *GALE_CRATER)
    print(f"  rhumb   : {km(rhumb_s):.2f} km at constant azimuth {rhumb_azi:.2f} deg")

    # A user-defined body: an oblate "super-Earth" with equatorial radius 8,000 km, 1/f = 150.
    super_earth = dromic.Ellipsoid.from_inv_f(8_000_000.0, 150.0, name="super-earth")
    print(f"\n{super_earth.name}: a = {super_earth.a:.0f} m, f = {super_earth.f:.6f},", end=" ")
    print(f"sphere? {super_earth.is_sphere}")
    quarter = super_earth.geodesic_distance_scalar(0.0, 0.0, 0.0, 90.0)
    print(f"  quarter of the equator (geodesic): {km(quarter):.3f} km")

    # A perfect sphere is the special case f == 0.
    sphere = dromic.Ellipsoid(6_371_000.0, 0.0, name="sphere")
    sphere_quarter = sphere.geodesic_distance_scalar(0.0, 0.0, 0.0, 90.0)
    print(f"\n{sphere.name}: equator quarter = {km(sphere_quarter):.3f} km")

    # The intersection solver also takes an ellipsoid.
    lat, lon, sg, sr = mars.geodesic_rhumb_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
    print(f"\nMars geodesic x rhumb crossing: lat {lat:.6f}, lon {lon:.6f}", end=" ")
    print(f"({km(sg):.2f} km, {km(sr):.2f} km)")

    # Compare with Earth for the same degree-space problem.
    earth_s = dromic.WGS84.geodesic_distance_scalar(0.0, 0.0, 0.0, 1.0)
    mars_s = mars.geodesic_distance_scalar(0.0, 0.0, 0.0, 1.0)
    print(
        f"\n1 degree of equatorial longitude: Earth {km(earth_s):.3f} km, Mars {km(mars_s):.3f} km"
    )


if __name__ == "__main__":
    main()
