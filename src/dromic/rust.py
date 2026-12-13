"""Direct `METH_FASTCALL` Rust WGS84 & custom-ellipsoid scalar kernels and ISA diagnostics.

Import this submodule when calling scalar rhumb kernels in tight Python loops to avoid
wrapper dispatch overhead (`~75-115 ns` per call) or to inspect the runtime-dispatched
SIMD instruction set (`cpu_isa()`).

Importing `dromic` itself never imports `dromic_rs`; the compiled extension is loaded
only when `dromic.rust` is explicitly imported (or when `set_backend("rust")` /
`set_rhumb_backend("rust")` is called). Requires the optional extra
`pip install "dromic[rust]"`.

Examples
--------
>>> import dromic
>>> import dromic.rust as drs
>>> drs.cpu_isa() in ("scalar", "neon", "avx2+fma", "avx512")
True
>>> round(drs.rhumb_distance_scalar(0.0, 0.0, 0.0, 1.0), 2)
111319.49
>>> mars_buf = drs.pack_ellipsoid(dromic.MARS)
>>> round(drs.rhumb_distance_ellipsoid_scalar(0.0, 0.0, 0.0, 1.0, mars_buf), 2)
59274.7
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from dromic._ellipsoid import Ellipsoid
from dromic._types import FloatArray

_EXPECTED_RUST_ABI: int = 1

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


def pack_ellipsoid(ellipsoid: Ellipsoid) -> FloatArray:
    """Pack a `dromic.Ellipsoid` into a read-only 29-float64 buffer for Rust scalar kernels.

    Pass the returned read-only array into `rhumb_inverse_ellipsoid_scalar`,
    `rhumb_direct_ellipsoid_scalar`, `rhumb_distance_ellipsoid_scalar`, or
    `rhumb_azimuth_ellipsoid_scalar`.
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

__all__ = [
    "cpu_isa",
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
