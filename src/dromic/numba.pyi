"""Type stubs for `dromic.numba` `@numba.njit`-callable rhumb device kernels."""

from __future__ import annotations

from dromic._ellipsoid import Ellipsoid
from dromic._types import FloatArray

def pack_ellipsoid(ellipsoid: Ellipsoid) -> FloatArray:
    """Pack a `dromic.Ellipsoid` into a read-only 29-float64 buffer for `@njit` kernels."""
    ...

def rhumb_inverse_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    """Direct `@numba.njit(fastmath=False, nogil=True)` WGS84 inverse rhumb `(azi, s12)`."""
    ...

def rhumb_direct_scalar(lat1: float, lon1: float, azi: float, s12: float) -> tuple[float, float]:
    """Direct `@numba.njit(fastmath=False, nogil=True)` WGS84 direct rhumb `(lat2, lon2)`."""
    ...

def rhumb_distance_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Direct `@numba.njit(fastmath=False, nogil=True)` WGS84 rhumb distance `s12` (m)."""
    ...

def rhumb_azimuth_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Direct `@numba.njit(fastmath=False, nogil=True)` WGS84 rhumb azimuth in `[0, 360)`."""
    ...

def rhumb_inverse_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> tuple[float, float]:
    """Device `@numba.njit` inverse rhumb kernel for a packed ellipsoid `(azi, s12)`."""
    ...

def rhumb_direct_ellipsoid_scalar(
    lat1: float, lon1: float, azi: float, s12: float, ell_buf: FloatArray
) -> tuple[float, float]:
    """Device `@numba.njit` direct rhumb kernel for a packed ellipsoid `(lat2, lon2)`."""
    ...

def rhumb_distance_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> float:
    """Device `@numba.njit` distance-only rhumb kernel for a packed ellipsoid `s12` (m)."""
    ...

def rhumb_azimuth_ellipsoid_scalar(
    lat1: float, lon1: float, lat2: float, lon2: float, ell_buf: FloatArray
) -> float:
    """Device `@numba.njit` azimuth-only rhumb kernel for a packed ellipsoid in `[0, 360)`."""
    ...

def pack_rhumb_point(lat: float, lon: float) -> FloatArray:
    """Pack WGS84 `(lat, lon)` into the 11-float64 `RhumbPoint` state inside `@njit` loops."""
    ...

def pack_rhumb_line(lat1: float, lon1: float, azi: float) -> FloatArray:
    """Pack WGS84 `(lat1, lon1, azi)` into the 17-float64 `RhumbLine` state inside `@njit`."""
    ...

def rhumb_line_position_packed(s12: float, state: FloatArray) -> tuple[float, float]:
    """Device `@numba.njit` `RhumbLine.position_scalar` over a packed 17-float64 state vector."""
    ...

def rhumb_point_inverse_packed(s1: FloatArray, s2: FloatArray) -> tuple[float, float]:
    """Device `@numba.njit` `RhumbPoint.inverse_to` over two packed 11-float64 state vectors."""
    ...

def rhumb_point_distance_packed(s1: FloatArray, s2: FloatArray) -> float:
    """Device `@numba.njit` `RhumbPoint.distance_to` over two packed 11-float64 state vectors."""
    ...

def rhumb_point_azimuth_packed(s1: FloatArray, s2: FloatArray) -> float:
    """Device `@numba.njit` `RhumbPoint.azimuth_to` over two packed 11-float64 state vectors."""
    ...

__all__ = [
    "pack_ellipsoid",
    "pack_rhumb_line",
    "pack_rhumb_point",
    "rhumb_azimuth_ellipsoid_scalar",
    "rhumb_azimuth_scalar",
    "rhumb_direct_ellipsoid_scalar",
    "rhumb_direct_scalar",
    "rhumb_distance_ellipsoid_scalar",
    "rhumb_distance_scalar",
    "rhumb_inverse_ellipsoid_scalar",
    "rhumb_inverse_scalar",
    "rhumb_line_position_packed",
    "rhumb_point_azimuth_packed",
    "rhumb_point_distance_packed",
    "rhumb_point_inverse_packed",
]
