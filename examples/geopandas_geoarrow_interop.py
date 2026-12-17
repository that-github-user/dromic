"""GIS interop: GeoPandas / Shapely / GeoArrow with ``dromic`` (all imports are guarded).

``dromic`` never imports GeoPandas, Shapely, or PyArrow itself. It understands:

* any object exposing ``__geo_interface__`` (Shapely, GeoPandas rows, GeoJSON-like dicts),
* any object exposing the Arrow PyCapsule interface (``__arrow_c_array__`` /
  ``__arrow_c_stream__``) for GeoArrow point arrays,
* plain NumPy ``(N, 2)`` arrays in ``(lon, lat)`` order via :func:`dromic.from_lonlat`.

This script always runs: without the optional packages it uses a tiny stand-in geometry that
implements ``__geo_interface__``. Install ``geopandas`` and ``pyarrow`` to see the full flow.

Run::

    python examples/geopandas_geoarrow_interop.py
"""

from __future__ import annotations

from typing import Any

import numpy as np

import dromic

# (lon, lat) pairs, the standard GIS axis order: Norfolk, Bermuda, Azores, Southampton.
VOYAGE_LONLAT = [(-76.29, 36.85), (-64.78, 32.30), (-25.67, 37.74), (-1.40, 50.90)]


class StandInLineString:
    """Minimal object with the GeoJSON-like ``__geo_interface__`` protocol (no dependencies)."""

    def __init__(self, coordinates: list[tuple[float, float]]) -> None:
        self._coordinates = coordinates

    @property
    def __geo_interface__(self) -> dict[str, Any]:
        return {"type": "LineString", "coordinates": self._coordinates}


def _report_route(name: str, lats: np.ndarray, lons: np.ndarray) -> None:
    rhumb_km = float(dromic.rhumb_path_length(lats, lons)) / 1000.0
    geod_km = float(dromic.geodesic_path_length(lats, lons)) / 1000.0
    print(f"  {name}: {len(lats)} vertices, rhumb path {rhumb_km:,.1f} km,", end=" ")
    print(f"geodesic path {geod_km:,.1f} km")


def main() -> None:
    # 1) Any object with __geo_interface__ -> (lat, lon) arrays.
    try:
        import shapely.geometry as sg

        line: Any = sg.LineString(VOYAGE_LONLAT)
        source = "shapely.LineString"
    except ImportError:
        line = StandInLineString(VOYAGE_LONLAT)
        source = "stand-in __geo_interface__ object"
    print(f"1) __geo_interface__ ({source})")
    latlon = dromic.from_lonlat(line)
    lats, lons = latlon[:, 0], latlon[:, 1]
    _report_route("route", lats, lons)

    # 2) GeoPandas column of points -> dromic arrays (and back to a GeoArrow point array).
    print("2) GeoPandas")
    try:
        import geopandas as gpd
    except ImportError:
        print("  geopandas not installed; skipping (pip install geopandas)")
    else:
        points = gpd.GeoSeries(
            gpd.points_from_xy([c[0] for c in VOYAGE_LONLAT], [c[1] for c in VOYAGE_LONLAT]),
            crs="EPSG:4326",
        )
        gp_lats = points.y.to_numpy()
        gp_lons = points.x.to_numpy()
        _report_route("GeoSeries", gp_lats, gp_lons)
        legs = dromic.geodesic_leg_lengths(gp_lats, gp_lons)
        print(f"  geodesic legs (km): {np.round(np.asarray(legs) / 1000.0, 1).tolist()}")

    # 3) Zero-dependency GeoArrow export; PyArrow (optional) can consume the capsule directly.
    print("3) GeoArrow point array")
    geoarrow = dromic.to_geoarrow(np.column_stack([lats, lons]))
    round_trip = dromic.from_lonlat(geoarrow)
    exact = bool(np.array_equal(round_trip, latlon))
    print(f"  exported {len(round_trip)} points; round trip exact: {exact}")
    try:
        import pyarrow as pa
    except ImportError:
        print("  pyarrow not installed; skipping Arrow consumer demo")
    else:
        arrow_points = pa.array(geoarrow)
        print(f"  pyarrow sees: {arrow_points.type}, length {len(arrow_points)}")
        _report_route("pyarrow column", *np.asarray(dromic.from_lonlat(arrow_points)).T)


if __name__ == "__main__":
    main()
