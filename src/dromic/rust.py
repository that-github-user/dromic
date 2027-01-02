"""Direct `METH_FASTCALL` Rust WGS84 & custom-ellipsoid scalar kernels and ISA diagnostics.

Import this submodule when calling scalar rhumb, geodesic, or geometry kernels in tight
Python loops to avoid wrapper dispatch overhead (`~75-150 ns` per call) or to inspect the
runtime-dispatched SIMD instruction set (`cpu_isa()`).

When `dromic-rs` is installed (`pip install "dromic[rust]"`), importing `dromic`
automatically activates the `'rust'` backend unless overridden by `DROMIC_BACKEND=numpy`
(or `DROMIC_BACKEND=numba`). When `dromic-rs` is not installed, `dromic` stays on
pure-Python `'numpy'` / `'pyproj'` with zero compiled imports. Requires the optional
extra `pip install "dromic[rust]"`.

Examples
--------
>>> import dromic
>>> import dromic.rust as drs
>>> drs.cpu_isa() in ("scalar", "neon", "avx2+fma", "avx512")
True
>>> round(drs.rhumb_distance_scalar(0.0, 0.0, 0.0, 1.0), 2)
111319.49
>>> round(drs.geodesic_distance_scalar(0.0, 0.0, 0.0, 1.0), 2)
111319.49
>>> mars_buf = drs.pack_ellipsoid(dromic.MARS)
>>> round(drs.rhumb_distance_ellipsoid_scalar(0.0, 0.0, 0.0, 1.0, mars_buf), 2)
59274.7
>>> round(drs.geodesic_distance_ellipsoid_scalar(0.0, 0.0, 0.0, 1.0, mars_buf), 2)
59274.7
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, Protocol

from dromic._ellipsoid import Ellipsoid
from dromic._types import ArrayLike, FloatArray

_EXPECTED_RUST_ABI: int = 8

try:
    _dromic_rs: Any = importlib.import_module("dromic_rs")
except ImportError as exc:
    raise ImportError(
        'dromic.rust requires the optional "rust" extra: pip install "dromic[rust]"'
    ) from exc

_ABI_VERSION: Any = getattr(_dromic_rs, "__abi_version__", None)
if _ABI_VERSION != _EXPECTED_RUST_ABI:
    raise ImportError(
        f"Incompatible dromic-rs ABI version {_ABI_VERSION!r}; expected {_EXPECTED_RUST_ABI}. "
        'Reinstall the matching extension via `pip install --upgrade "dromic[rust]"`.'
    )

_pack_ellipsoid_params: Callable[..., FloatArray] = _dromic_rs.pack_ellipsoid_params


class _CrossTrackScalar(Protocol):
    def __call__(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        lat3: float,
        lon3: float,
        clamp: bool = False,
    ) -> tuple[float, float]: ...


def pack_ellipsoid(ellipsoid: Ellipsoid) -> FloatArray:
    """Pack a `dromic.Ellipsoid` into a read-only 29-float64 buffer for Rust scalar kernels.

    Pass the returned read-only array into `rhumb_*_ellipsoid_scalar` or
    `geodesic_*_ellipsoid_scalar`.
    """
    if not isinstance(ellipsoid, Ellipsoid):
        raise TypeError(f"ellipsoid must be a dromic.Ellipsoid, got {type(ellipsoid).__name__}.")
    return _pack_ellipsoid_params(
        ellipsoid._a,
        ellipsoid._f,
        ellipsoid._e2,
        ellipsoid._rq,
        ellipsoid._is_sphere,
        ellipsoid._c_mu_phi,
        ellipsoid._c_chi_phi,
        ellipsoid._c_phi_mu,
        ellipsoid._c_chi_mu,
    )


cpu_isa: Callable[[], str] = _dromic_rs.cpu_isa

# Rhumb WGS84 & ellipsoid scalars
rhumb_inverse_scalar: Callable[[float, float, float, float], tuple[float, float]] = (
    _dromic_rs.rhumb_inverse_scalar
)
rhumb_direct_scalar: Callable[[float, float, float, float], tuple[float, float]] = (
    _dromic_rs.rhumb_direct_scalar
)
rhumb_distance_scalar: Callable[[float, float, float, float], float] = (
    _dromic_rs.rhumb_distance_scalar
)
rhumb_azimuth_scalar: Callable[[float, float, float, float], float] = (
    _dromic_rs.rhumb_azimuth_scalar
)

rhumb_inverse_ellipsoid_scalar: Callable[
    [float, float, float, float, FloatArray], tuple[float, float]
] = _dromic_rs.rhumb_inverse_ellipsoid_scalar
rhumb_direct_ellipsoid_scalar: Callable[
    [float, float, float, float, FloatArray], tuple[float, float]
] = _dromic_rs.rhumb_direct_ellipsoid_scalar
rhumb_distance_ellipsoid_scalar: Callable[[float, float, float, float, FloatArray], float] = (
    _dromic_rs.rhumb_distance_ellipsoid_scalar
)
rhumb_azimuth_ellipsoid_scalar: Callable[[float, float, float, float, FloatArray], float] = (
    _dromic_rs.rhumb_azimuth_ellipsoid_scalar
)

pack_rhumb_point: Callable[[float, float], FloatArray] = _dromic_rs.pack_rhumb_point
pack_rhumb_line: Callable[[float, float, float], FloatArray] = _dromic_rs.pack_rhumb_line

rhumb_line_position_packed: Callable[[float, FloatArray], tuple[float, float]] = (
    _dromic_rs.rhumb_line_pos_scalar
)
rhumb_point_inverse_packed: Callable[[FloatArray, FloatArray], tuple[float, float]] = (
    _dromic_rs.rhumb_point_inverse_scalar
)
rhumb_point_distance_packed: Callable[[FloatArray, FloatArray], float] = (
    _dromic_rs.rhumb_point_distance_scalar
)
rhumb_point_azimuth_packed: Callable[[FloatArray, FloatArray], float] = (
    _dromic_rs.rhumb_point_azimuth_scalar
)

# Geodesic WGS84 & ellipsoid scalars (Karney 2013)
geodesic_inverse_scalar: Callable[[float, float, float, float], tuple[float, float, float]] = (
    _dromic_rs.geodesic_inverse_scalar
)
geodesic_direct_scalar: Callable[[float, float, float, float], tuple[float, float, float]] = (
    _dromic_rs.geodesic_direct_scalar
)
geodesic_distance_scalar: Callable[[float, float, float, float], float] = (
    _dromic_rs.geodesic_distance_scalar
)
geodesic_azimuth_scalar: Callable[[float, float, float, float], float] = (
    _dromic_rs.geodesic_azimuth_scalar
)

geodesic_inverse_ellipsoid_scalar: Callable[
    [float, float, float, float, FloatArray], tuple[float, float, float]
] = _dromic_rs.geodesic_inverse_ellipsoid_scalar
geodesic_direct_ellipsoid_scalar: Callable[
    [float, float, float, float, FloatArray], tuple[float, float, float]
] = _dromic_rs.geodesic_direct_ellipsoid_scalar
geodesic_distance_ellipsoid_scalar: Callable[[float, float, float, float, FloatArray], float] = (
    _dromic_rs.geodesic_distance_ellipsoid_scalar
)
geodesic_azimuth_ellipsoid_scalar: Callable[[float, float, float, float, FloatArray], float] = (
    _dromic_rs.geodesic_azimuth_ellipsoid_scalar
)

geodesic_inverse_full_scalar: Callable[
    [float, float, float, float],
    tuple[float, float, float, float, float, float, float, float],
] = _dromic_rs.geodesic_inverse_full_scalar
geodesic_inverse_full_ellipsoid_scalar: Callable[
    [float, float, float, float, FloatArray],
    tuple[float, float, float, float, float, float, float, float],
] = _dromic_rs.geodesic_inverse_full_ellipsoid_scalar

pack_geodesic_line: Callable[[float, float, float], FloatArray] = _dromic_rs.pack_geodesic_line
geodesic_line_position_packed: Callable[[float, FloatArray], tuple[float, float, float]] = (
    _dromic_rs.geodesic_line_pos_scalar
)

# Fused native geometry scalars
geodesic_intersect_scalar: Callable[
    [float, float, float, float, float, float], tuple[float, float, float, float]
] = _dromic_rs.geodesic_intersect_scalar
geodesic_intersections_within_scalar: Callable[
    ..., tuple[FloatArray, FloatArray, FloatArray, FloatArray]
] = _dromic_rs.geodesic_intersections_within_scalar
geodesic_segment_intersect_scalar: Callable[
    [float, float, float, float, float, float, float, float], tuple[float, float, float, float]
] = _dromic_rs.geodesic_segment_intersect_scalar
geodesic_rhumb_intersect_scalar: Callable[
    [float, float, float, float, float, float], tuple[float, float, float, float]
] = _dromic_rs.geodesic_rhumb_intersect_scalar
geodesic_rhumb_intersect_next_scalar: Callable[..., tuple[float, float, float, float]] = (
    _dromic_rs.geodesic_rhumb_intersect_next_scalar
)
geodesic_rhumb_intersections_within_scalar: Callable[
    ..., tuple[FloatArray, FloatArray, FloatArray, FloatArray]
] = _dromic_rs.geodesic_rhumb_intersections_within_scalar
geodesic_rhumb_segment_intersect_scalar: Callable[
    [float, float, float, float, float, float, float, float], tuple[float, float, float, float]
] = _dromic_rs.geodesic_rhumb_segment_intersect_scalar
geodesic_rhumb_segment_intersections_scalar: Callable[
    [float, float, float, float, float, float, float, float],
    tuple[FloatArray, FloatArray, FloatArray, FloatArray],
] = _dromic_rs.geodesic_rhumb_segment_intersections_scalar
rhumb_intersect_scalar: Callable[
    [float, float, float, float, float, float], tuple[float, float, float, float]
] = _dromic_rs.rhumb_intersect_scalar
rhumb_segment_intersect_scalar: Callable[
    [float, float, float, float, float, float, float, float], tuple[float, float, float, float]
] = _dromic_rs.rhumb_segment_intersect_scalar
rhumb_segment_intersections_scalar: Callable[
    [float, float, float, float, float, float, float, float],
    tuple[FloatArray, FloatArray, FloatArray, FloatArray],
] = _dromic_rs.rhumb_segment_intersections_scalar
geodesic_cross_track_scalar: _CrossTrackScalar = _dromic_rs.geodesic_cross_track_scalar
rhumb_cross_track_scalar: _CrossTrackScalar = _dromic_rs.rhumb_cross_track_scalar
geodesic_nearest_on_path_scalar: Callable[
    [ArrayLike, ArrayLike, float, float], tuple[int, float, float]
] = _dromic_rs.geodesic_nearest_on_path_scalar
rhumb_nearest_on_path_full_scalar: Callable[
    [ArrayLike, ArrayLike, float, float], tuple[int, float, float]
] = _dromic_rs.rhumb_nearest_on_path_full_scalar

# 3-D Earth geodetic Cartesian, local frames, LOS, ray & horizon scalars
geodetic_to_ecef_scalar: Callable[[float, float, float], tuple[float, float, float]] = (
    _dromic_rs.geodetic_to_ecef_scalar
)
ecef_to_geodetic_scalar: Callable[[float, float, float], tuple[float, float, float]] = (
    _dromic_rs.ecef_to_geodetic_scalar
)
ecef_to_enu_scalar: Callable[
    [float, float, float, float, float, float], tuple[float, float, float]
] = _dromic_rs.ecef_to_enu_scalar
enu_to_ecef_scalar: Callable[
    [float, float, float, float, float, float], tuple[float, float, float]
] = _dromic_rs.enu_to_ecef_scalar
geodetic_to_enu_scalar: Callable[
    [float, float, float, float, float, float], tuple[float, float, float]
] = _dromic_rs.geodetic_to_enu_scalar
enu_to_geodetic_scalar: Callable[
    [float, float, float, float, float, float], tuple[float, float, float]
] = _dromic_rs.enu_to_geodetic_scalar
geodetic_to_ned_scalar: Callable[
    [float, float, float, float, float, float], tuple[float, float, float]
] = _dromic_rs.geodetic_to_ned_scalar
ned_to_geodetic_scalar: Callable[
    [float, float, float, float, float, float], tuple[float, float, float]
] = _dromic_rs.ned_to_geodetic_scalar
geodetic_to_aer_scalar: Callable[
    [float, float, float, float, float, float], tuple[float, float, float]
] = _dromic_rs.geodetic_to_aer_scalar
aer_to_geodetic_scalar: Callable[
    [float, float, float, float, float, float], tuple[float, float, float]
] = _dromic_rs.aer_to_geodetic_scalar
geodetic_line_of_sight_scalar: Callable[
    [float, float, float, float, float, float], tuple[bool, float, float]
] = _dromic_rs.geodetic_line_of_sight_scalar
ray_ellipsoid_intersect_scalar: Callable[
    [float, float, float, float, float], tuple[float, float, float]
] = _dromic_rs.ray_ellipsoid_intersect_scalar
geodetic_horizon_scalar: Callable[[float, float, float, float], tuple[float, float, float]] = (
    _dromic_rs.geodetic_horizon_scalar
)
geodesic_cpa_scalar: Callable[..., tuple[float, float, float, float, float, float]] = (
    _dromic_rs.geodesic_cpa_scalar
)
rhumb_cpa_scalar: Callable[..., tuple[float, float, float, float, float, float]] = (
    _dromic_rs.rhumb_cpa_scalar
)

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
