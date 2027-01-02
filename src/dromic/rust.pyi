"""Type stubs for `dromic.rust` direct `METH_FASTCALL` Rust scalar kernels."""

from __future__ import annotations

from dromic._ellipsoid import Ellipsoid
from dromic._types import ArrayLike, FloatArray

def cpu_isa() -> str:
    """Return active runtime SIMD ISA (`'scalar'`, `'neon'`, `'avx2+fma'`, or `'avx512'`)."""
    ...

def pack_ellipsoid(ellipsoid: Ellipsoid) -> FloatArray:
    """Pack a `dromic.Ellipsoid` into a read-only 29-float64 buffer for Rust scalar kernels."""
    ...

def rhumb_inverse_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    """Solve a single WGS84 inverse rhumb leg returning `(azi, s12)`."""
    ...

def rhumb_direct_scalar(lat1: float, lon1: float, azi: float, s12: float) -> tuple[float, float]:
    """Solve a single WGS84 direct rhumb leg returning `(lat2, lon2)`."""
    ...

def rhumb_distance_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve a single WGS84 rhumb distance `s12` in meters."""
    ...

def rhumb_azimuth_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve a single WGS84 rhumb azimuth in degrees `[0, 360)`."""
    ...

def rhumb_inverse_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> tuple[float, float]:
    """Solve a single custom-ellipsoid inverse rhumb leg returning `(azi, s12)`."""
    ...

def rhumb_direct_ellipsoid_scalar(
    lat1: float, lon1: float, azi: float, s12: float, ell_buf: FloatArray
) -> tuple[float, float]:
    """Solve a single custom-ellipsoid direct rhumb leg returning `(lat2, lon2)`."""
    ...

def rhumb_distance_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> float:
    """Solve a single custom-ellipsoid rhumb distance `s12` in meters."""
    ...

def rhumb_azimuth_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> float:
    """Solve a single custom-ellipsoid rhumb azimuth in degrees `[0, 360)`."""
    ...

def pack_rhumb_point(lat: float, lon: float) -> FloatArray:
    """Pack a WGS84 `(lat, lon)` into the 11-float64 `RhumbPoint` state vector."""
    ...

def pack_rhumb_line(lat1: float, lon1: float, azi: float) -> FloatArray:
    """Pack a WGS84 `(lat1, lon1, azi)` into the 17-float64 `RhumbLine` state vector."""
    ...

def rhumb_line_position_packed(s12: float, state: FloatArray) -> tuple[float, float]:
    """Solve `(lat2, lon2)` at distance `s12` (m) along a packed 17-float64 `RhumbLine` state."""
    ...

def rhumb_point_inverse_packed(s1: FloatArray, s2: FloatArray) -> tuple[float, float]:
    """Solve `(azi, s12)` between two packed 11-float64 `RhumbPoint` states."""
    ...

def rhumb_point_distance_packed(s1: FloatArray, s2: FloatArray) -> float:
    """Solve rhumb distance `s12` (m) between two packed 11-float64 `RhumbPoint` states."""
    ...

def rhumb_point_azimuth_packed(s1: FloatArray, s2: FloatArray) -> float:
    """Solve rhumb azimuth (deg) between two packed 11-float64 `RhumbPoint` states."""
    ...

def geodesic_inverse_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float, float]:
    """Solve a single WGS84 geodesic inverse leg returning `(azi1, azi2, s12)`."""
    ...

def geodesic_direct_scalar(
    lat1: float, lon1: float, azi1: float, s12: float
) -> tuple[float, float, float]:
    """Solve a single WGS84 geodesic direct leg returning `(lat2, lon2, azi2)`."""
    ...

def geodesic_distance_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve a single WGS84 geodesic distance `s12` in meters."""
    ...

def geodesic_azimuth_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Solve a single WGS84 geodesic forward azimuth `azi1` in degrees `[0, 360)`."""
    ...

def geodesic_inverse_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> tuple[float, float, float]:
    """Solve a single custom-ellipsoid geodesic inverse leg returning `(azi1, azi2, s12)`."""
    ...

def geodesic_direct_ellipsoid_scalar(
    lat1: float, lon1: float, azi1: float, s12: float, ell_buf: FloatArray
) -> tuple[float, float, float]:
    """Solve a single custom-ellipsoid geodesic direct leg returning `(lat2, lon2, azi2)`."""
    ...

def geodesic_distance_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> float:
    """Solve a single custom-ellipsoid geodesic distance `s12` in meters."""
    ...

def geodesic_azimuth_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> float:
    """Solve a single custom-ellipsoid geodesic forward azimuth `azi1` in degrees `[0, 360)`."""
    ...

def geodesic_inverse_full_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float, float, float, float, float, float, float]:
    """Solve full WGS84 Karney inverse returning `(azi1, azi2, s12, a12, m12, M12, M21, S12)`."""
    ...

def geodesic_inverse_full_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> tuple[float, float, float, float, float, float, float, float]:
    """Solve full custom-ellipsoid Karney inverse `(azi1, azi2, s12, a12, m12, M12, M21, S12)`."""
    ...

def pack_geodesic_line(lat1: float, lon1: float, azi1: float) -> FloatArray:
    """Pack WGS84 `(lat1, lon1, azi1)` into a read-only 36-float64 `GeodesicLine` state."""
    ...

def geodesic_line_position_packed(s12: float, state: FloatArray) -> tuple[float, float, float]:
    """Solve `(lat2, lon2, azi2)` at distance `s12` (m) along a packed 36-f64 `GeodesicLine`."""
    ...

def geodesic_intersect_scalar(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
) -> tuple[float, float, float, float]:
    """Find closest WGS84 intersection `(lat, lon, s1, s2)` of two infinite geodesics."""
    ...

def geodesic_intersections_within_scalar(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    s1_max: float,
    s2_max: float,
    s1_min: float = 0.0,
    s2_min: float = 0.0,
    sum_max: float | None = None,
    max_hits: int = 1024,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Find all WGS84 intersections of two geodesics within given limits of both lengths."""
    ...

def geodesic_segment_intersect_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
) -> tuple[float, float, float, float]:
    """Find WGS84 intersection `(lat, lon, s1, s2)` of two finite geodesic segments."""
    ...

def geodesic_rhumb_intersect_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
) -> tuple[float, float, float, float]:
    """Find closest WGS84 intersection `(lat, lon, s_geod, s_rhumb)` of geodesic & rhumb."""
    ...

def geodesic_rhumb_intersect_next_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_geod_min: float = 0.0,
) -> tuple[float, float, float, float]:
    """Find next forward WGS84 geodesic-rhumb intersection with `s_geod >= s_geod_min`."""
    ...

def geodesic_rhumb_intersections_within_scalar(
    lat_g: float,
    lon_g: float,
    azi_g: float,
    lat_r: float,
    lon_r: float,
    azi_r: float,
    s_geod_max: float,
    s_geod_min: float = 0.0,
    s_rhumb_max: float | None = None,
    max_hits: int = 1024,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Enumerate WGS84 geodesic-rhumb intersections in `[s_geod_min, s_geod_max]`."""
    ...

def geodesic_rhumb_segment_intersect_scalar(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
) -> tuple[float, float, float, float]:
    """Find first WGS84 intersection `(lat, lon, s_geod, s_rhumb)` of geodesic & rhumb segments."""
    ...

def geodesic_rhumb_segment_intersections_scalar(
    lat_g1: float,
    lon_g1: float,
    lat_g2: float,
    lon_g2: float,
    lat_r1: float,
    lon_r1: float,
    lat_r2: float,
    lon_r2: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return all WGS84 intersections `(lats, lons, s_geod, s_rhumb)` of finite segments."""
    ...

def rhumb_intersect_scalar(
    lat1: float,
    lon1: float,
    azi1: float,
    lat2: float,
    lon2: float,
    azi2: float,
) -> tuple[float, float, float, float]:
    """Find closest WGS84 intersection `(lat, lon, s1, s2)` of two unbounded rhumb lines."""
    ...

def rhumb_segment_intersect_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
) -> tuple[float, float, float, float]:
    """Find first WGS84 intersection `(lat, lon, s1, s2)` of two finite rhumb segments."""
    ...

def rhumb_segment_intersections_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    lat4: float,
    lon4: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return all WGS84 intersections `(lats, lons, s1, s2)` of two finite rhumb segments."""
    ...

def geodesic_cross_track_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    clamp: bool = False,
) -> tuple[float, float]:
    """Compute signed WGS84 geodesic cross-track and along-track distances `(xtd, atd)`."""
    ...

def rhumb_cross_track_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    clamp: bool = False,
) -> tuple[float, float]:
    """Compute signed WGS84 geodesic cross-track and rhumb along-track distances `(xtd, atd)`."""
    ...

def geodesic_nearest_on_path_scalar(
    lats: ArrayLike, lons: ArrayLike, lat3: float, lon3: float
) -> tuple[int, float, float]:
    """Find nearest WGS84 geodesic leg `(leg_index, xtd_m, atd_m)` for a single query."""
    ...

def rhumb_nearest_on_path_full_scalar(
    lats: ArrayLike, lons: ArrayLike, lat3: float, lon3: float
) -> tuple[int, float, float]:
    """Find nearest finite WGS84 rhumb leg `(leg_index, xtd_m, atd_m)` for a single query point."""
    ...

def geodetic_to_ecef_scalar(lat: float, lon: float, h: float) -> tuple[float, float, float]: ...
def ecef_to_geodetic_scalar(x: float, y: float, z: float) -> tuple[float, float, float]: ...
def ecef_to_enu_scalar(
    x: float, y: float, z: float, lat0: float, lon0: float, h0: float
) -> tuple[float, float, float]: ...
def enu_to_ecef_scalar(
    e: float, n: float, u: float, lat0: float, lon0: float, h0: float
) -> tuple[float, float, float]: ...
def geodetic_to_enu_scalar(
    lat: float, lon: float, h: float, lat0: float, lon0: float, h0: float
) -> tuple[float, float, float]: ...
def enu_to_geodetic_scalar(
    e: float, n: float, u: float, lat0: float, lon0: float, h0: float
) -> tuple[float, float, float]: ...
def geodetic_to_ned_scalar(
    lat: float, lon: float, h: float, lat0: float, lon0: float, h0: float
) -> tuple[float, float, float]: ...
def ned_to_geodetic_scalar(
    n: float, e: float, d: float, lat0: float, lon0: float, h0: float
) -> tuple[float, float, float]: ...
def geodetic_to_aer_scalar(
    lat: float, lon: float, h: float, lat0: float, lon0: float, h0: float
) -> tuple[float, float, float]: ...
def aer_to_geodetic_scalar(
    azi: float, elev: float, slant_range: float, lat0: float, lon0: float, h0: float
) -> tuple[float, float, float]: ...
def geodetic_line_of_sight_scalar(
    lat1: float, lon1: float, h1: float, lat2: float, lon2: float, h2: float
) -> tuple[bool, float, float]: ...
def ray_ellipsoid_intersect_scalar(
    lat0: float, lon0: float, h0: float, azi: float, elev: float
) -> tuple[float, float, float]: ...
def geodetic_horizon_scalar(
    lat: float, lon: float, h: float, azi: float
) -> tuple[float, float, float]: ...
def geodesic_cpa_scalar(
    lat1: float,
    lon1: float,
    azi1: float,
    speed1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    speed2: float,
    t_min: float = 0.0,
    t_max: float | None = None,
) -> tuple[float, float, float, float, float, float]: ...
def rhumb_cpa_scalar(
    lat1: float,
    lon1: float,
    azi1: float,
    speed1: float,
    lat2: float,
    lon2: float,
    azi2: float,
    speed2: float,
    t_min: float = 0.0,
    t_max: float | None = None,
) -> tuple[float, float, float, float, float, float]: ...

__all__ = [
    "aer_to_geodetic_scalar",
    "cpu_isa",
    "ecef_to_enu_scalar",
    "ecef_to_geodetic_scalar",
    "enu_to_ecef_scalar",
    "enu_to_geodetic_scalar",
    "geodesic_azimuth_ellipsoid_scalar",
    "geodesic_azimuth_scalar",
    "geodesic_cpa_scalar",
    "geodesic_cross_track_scalar",
    "geodesic_direct_ellipsoid_scalar",
    "geodesic_direct_scalar",
    "geodesic_distance_ellipsoid_scalar",
    "geodesic_distance_scalar",
    "geodesic_intersect_scalar",
    "geodesic_intersections_within_scalar",
    "geodesic_inverse_ellipsoid_scalar",
    "geodesic_inverse_full_ellipsoid_scalar",
    "geodesic_inverse_full_scalar",
    "geodesic_inverse_scalar",
    "geodesic_line_position_packed",
    "geodesic_nearest_on_path_scalar",
    "geodesic_rhumb_intersect_next_scalar",
    "geodesic_rhumb_intersect_scalar",
    "geodesic_rhumb_intersections_within_scalar",
    "geodesic_rhumb_segment_intersect_scalar",
    "geodesic_rhumb_segment_intersections_scalar",
    "geodesic_segment_intersect_scalar",
    "geodetic_horizon_scalar",
    "geodetic_line_of_sight_scalar",
    "geodetic_to_aer_scalar",
    "geodetic_to_ecef_scalar",
    "geodetic_to_enu_scalar",
    "geodetic_to_ned_scalar",
    "ned_to_geodetic_scalar",
    "pack_ellipsoid",
    "pack_geodesic_line",
    "pack_rhumb_line",
    "pack_rhumb_point",
    "ray_ellipsoid_intersect_scalar",
    "rhumb_azimuth_ellipsoid_scalar",
    "rhumb_azimuth_scalar",
    "rhumb_cpa_scalar",
    "rhumb_cross_track_scalar",
    "rhumb_direct_ellipsoid_scalar",
    "rhumb_direct_scalar",
    "rhumb_distance_ellipsoid_scalar",
    "rhumb_distance_scalar",
    "rhumb_intersect_scalar",
    "rhumb_inverse_ellipsoid_scalar",
    "rhumb_inverse_scalar",
    "rhumb_line_position_packed",
    "rhumb_nearest_on_path_full_scalar",
    "rhumb_point_azimuth_packed",
    "rhumb_point_distance_packed",
    "rhumb_point_inverse_packed",
    "rhumb_segment_intersect_scalar",
    "rhumb_segment_intersections_scalar",
]
