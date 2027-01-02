"""Immutable arbitrary-ellipsoid solver (`Ellipsoid`) and standard geodetic/planetary presets.

Evaluates Karney's exact 6th-order auxiliary latitude series tables from `dromic._constants`
once per `Ellipsoid(a, f)` construction, guaranteeing nanometer-level accuracy for all
ellipsoids with `|f| <= 1/100` (WGS84, GRS80, NAD83, Clarke 1866, Mars, Moon, spheres) and
an exact Clenshaw-free spherical fast path when `f == 0`.

Constructing an `Ellipsoid` never imports `pyproj`; `pyproj.Geod(a=..., f=...)` is created
lazily only when a geodesic method is invoked under the `'pyproj'` geodesic backend
(zero `pyproj` import when `geodesic_backend='rust'` is active, which is automatic when
`dromic-rs` is installed).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, NamedTuple, overload

import numpy as np
from numpy.typing import NDArray

from dromic._arrays import check_scalars, is_foreign
from dromic._constants import (
    C_CHI_MU_EXACT,
    C_CHI_PHI_EXACT,
    C_MU_CHI_EXACT,
    C_MU_PHI_EXACT,
    C_PHI_CHI_EXACT,
    C_PHI_MU_EXACT,
    WGS84_A,
    WGS84_F,
    _eval_horner_n,
)
from dromic._geodesic import (
    _PYPROJ_MISSING_MSG,
    _active_geodesic_bundle,
    _as_coords_2d,
    _check_intermediate_args,
    _check_intermediate_endpoints,
    _check_out_array,
    _check_out_tuple,
    _check_threads,
    _dealias_inputs,
    _set_ellipsoid_cls,
)
from dromic._geodesic import geodesic_azimuth as _wgs84_geod_azi
from dromic._geodesic import geodesic_azimuth_scalar as _wgs84_geod_azi_s
from dromic._geodesic import geodesic_cdist as _wgs84_geod_cdist
from dromic._geodesic import geodesic_direct as _wgs84_geod_dir
from dromic._geodesic import geodesic_direct_scalar as _wgs84_geod_dir_s
from dromic._geodesic import geodesic_distance as _wgs84_geod_dist
from dromic._geodesic import geodesic_distance_scalar as _wgs84_geod_dist_s
from dromic._geodesic import geodesic_intermediate as _wgs84_geod_intermediate
from dromic._geodesic import geodesic_inverse as _wgs84_geod_inv
from dromic._geodesic import geodesic_inverse_full as _wgs84_geod_inv_full
from dromic._geodesic import geodesic_inverse_full_scalar as _wgs84_geod_inv_full_s
from dromic._geodesic import geodesic_inverse_scalar as _wgs84_geod_inv_s
from dromic._geodesic import geodesic_leg_lengths as _wgs84_geod_leg_lengths
from dromic._geodesic import geodesic_path_length as _wgs84_geod_path_length
from dromic._geodesic import geodesic_pdist as _wgs84_geod_pdist
from dromic._geodesic import geodesic_polygon_area_perimeter as _wgs84_geod_polygon
from dromic._geodesic import geodesic_rhumb_intersect as _geod_rhumb_intersect
from dromic._geodesic import geodesic_rhumb_intersect_next as _geod_rhumb_intersect_next
from dromic._geodesic import (
    geodesic_rhumb_intersect_next_scalar as _geod_rhumb_intersect_next_scalar,
)
from dromic._geodesic import geodesic_rhumb_intersect_scalar as _geod_rhumb_intersect_scalar
from dromic._geodesic import (
    geodesic_rhumb_intersections_within as _geod_rhumb_intersections_within,
)
from dromic._geodesic import geodesic_rhumb_segment_intersect as _geod_rhumb_segment_intersect
from dromic._geodesic import (
    geodesic_rhumb_segment_intersect_scalar as _geod_rhumb_segment_intersect_scalar,
)
from dromic._geodesic import (
    geodesic_rhumb_segment_intersections as _geod_rhumb_segment_intersections,
)
from dromic._geodesic_array_api import (
    geodesic_azimuth_array_api,
    geodesic_cdist_array_api,
    geodesic_direct_array_api,
    geodesic_distance_array_api,
    geodesic_intermediate_array_api,
    geodesic_inverse_array_api,
    geodesic_leg_lengths_array_api,
    geodesic_path_length_array_api,
    geodesic_pdist_array_api,
)
from dromic._geodesic_numpy import (
    geodesic_cdist_numpy,
    geodesic_intermediate_numpy,
    geodesic_inverse_ellipsoid_numpy,
    geodesic_inverse_ellipsoid_scalar_math,
    geodesic_inverse_full_ellipsoid_numpy,
    geodesic_inverse_full_ellipsoid_scalar_math,
    geodesic_leg_lengths_numpy,
    geodesic_path_length_numpy,
    geodesic_pdist_numpy,
    make_geodesic_ellipsoid_params,
)
from dromic._interop import (
    CoordOrder,
    _combine_polygon_with_holes,
    _from_arrow_1d_float64,
    _swap_xp_2d,
    _unpack_polygon_and_holes,
    _unpack_polyline_coords,
    _validate_coord_order,
)
from dromic._math import (
    _as_float64_masked_safe,
    _atan2d_scalar,
    _sincosd_lat_scalar,
    _sincosd_scalar,
    broadcast_float64,
    wrap_lon180_scalar,
)
from dromic._rhumb_area import rhumb_polygon_area_perimeter_ellipsoid_numpy
from dromic._rhumb_array_api import (
    Body,
    rhumb_azimuth_array_api,
    rhumb_direct_array_api,
    rhumb_distance_array_api,
    rhumb_inverse_array_api,
)
from dromic._rhumb_intersect import rhumb_intersect as _rhumb_intersect
from dromic._rhumb_intersect import rhumb_intersect_scalar as _rhumb_intersect_scalar
from dromic._rhumb_intersect import rhumb_segment_intersect as _rhumb_segment_intersect
from dromic._rhumb_intersect import (
    rhumb_segment_intersect_scalar as _rhumb_segment_intersect_scalar,
)
from dromic._rhumb_intersect import (
    rhumb_segment_intersections as _rhumb_segment_intersections,
)
from dromic._rhumb_numpy import (
    _check_rhumb_threads,
    rhumb_azimuth_ellipsoid_numpy,
    rhumb_direct_ellipsoid_numpy,
    rhumb_distance_ellipsoid_numpy,
    rhumb_inverse_ellipsoid_numpy,
)
from dromic._rhumb_scalar import _ang_diff_slow
from dromic._torch import is_tensor, run
from dromic._types import ArrayInput, ArrayLike, FloatArray, ScalarInput

_PI: float = math.pi
_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_POLE_EPS: float = 4.0 * float(np.finfo(np.float64).eps)
_NAN: float = math.nan
_SCALAR_TYPES = (int, float, np.floating, np.integer)
_NDARRAY = np.ndarray
_F64_DTYPE: np.dtype[np.float64] = np.dtype(np.float64)
_F32_DTYPE: np.dtype[np.float32] = np.dtype(np.float32)
_F_MAX: float = 0.01  # O(n^6) series stays nanometer-exact for |f| <= 1/100
_SCALAR_OUT_MSG = "out= is not supported for scalar or 0-D inputs."


class _EllipsoidBundle(NamedTuple):
    """Atomic immutable snapshot of optional accelerated kernels for custom `Ellipsoid` solvers."""

    inv_scalar: Any
    dir_scalar: Any
    dist_scalar: Any
    azi_scalar: Any
    inv_batch: Any
    dir_batch: Any
    dist_batch: Any
    azi_batch: Any
    pack_params: Any
    parallel: bool
    parallel_threshold: int
    accepts_threads: bool = False
    rhumb_polygon: Any = None
    slopes: Any = None
    direct_slopes: Any = None


_EMPTY_ELLIPSOID_BUNDLE: _EllipsoidBundle = _EllipsoidBundle(
    None, None, None, None, None, None, None, None, None, True, 2048
)
_ELLIPSOID_BUNDLE: _EllipsoidBundle = _EMPTY_ELLIPSOID_BUNDLE
_EllipsoidCtxGetter = Callable[[], _EllipsoidBundle | None]
_ELLIPSOID_CTX_GETTER: _EllipsoidCtxGetter | None = None
_ELLIPSOID_DISPATCH_LOCK = threading.Lock()
_ELLIPSOID_DISPATCH: tuple[_EllipsoidBundle, _EllipsoidCtxGetter | None] = (
    _EMPTY_ELLIPSOID_BUNDLE,
    None,
)

_WGS84_INV: Any = None
_WGS84_DIR: Any = None
_WGS84_DIST: Any = None
_WGS84_AZI: Any = None
_WGS84_INV_S: Any = None
_WGS84_DIR_S: Any = None
_WGS84_DIST_S: Any = None
_WGS84_AZI_S: Any = None
_WGS84_RHUMB_POLYGON: Any = None


def _set_ellipsoid_bundle(bundle: _EllipsoidBundle) -> None:
    """Atomically swap the process-wide accelerated rhumb kernel snapshot for `_ellipsoid`."""
    global _ELLIPSOID_BUNDLE, _ELLIPSOID_DISPATCH
    with _ELLIPSOID_DISPATCH_LOCK:
        _ELLIPSOID_BUNDLE = bundle
        _ELLIPSOID_DISPATCH = (bundle, _ELLIPSOID_CTX_GETTER)


def _set_ellipsoid_context_getter(getter: _EllipsoidCtxGetter | None) -> None:
    """Install (or clear with `None`) the active-context `_EllipsoidBundle` getter."""
    global _ELLIPSOID_CTX_GETTER, _ELLIPSOID_DISPATCH
    with _ELLIPSOID_DISPATCH_LOCK:
        _ELLIPSOID_CTX_GETTER = getter
        _ELLIPSOID_DISPATCH = (_ELLIPSOID_BUNDLE, getter)


def _set_wgs84_rhumb_dispatch(
    inv: Any,
    dir_: Any,
    dist: Any,
    azi: Any,
    inv_s: Any,
    dir_s: Any,
    dist_s: Any,
    azi_s: Any,
    rhumb_polygon: Any = None,
) -> None:
    """Bind top-level WGS84 rhumb dispatchers once at `dromic` import time."""
    global _WGS84_INV, _WGS84_DIR, _WGS84_DIST, _WGS84_AZI
    global _WGS84_INV_S, _WGS84_DIR_S, _WGS84_DIST_S, _WGS84_AZI_S, _WGS84_RHUMB_POLYGON
    _WGS84_INV = inv
    _WGS84_DIR = dir_
    _WGS84_DIST = dist
    _WGS84_AZI = azi
    _WGS84_INV_S = inv_s
    _WGS84_DIR_S = dir_s
    _WGS84_DIST_S = dist_s
    _WGS84_AZI_S = azi_s
    _WGS84_RHUMB_POLYGON = rhumb_polygon


def _active_ellipsoid_bundle() -> _EllipsoidBundle:
    bundle, getter = _ELLIPSOID_DISPATCH
    if getter is not None:
        b = getter()
        if b is not None:
            return b
    return bundle


def _add_lon_wrap180_scalar(lo1_w: float, dlon_deg: float) -> float:
    """Two-stage exact `wrap_lon180(lo1_w + dlon_deg)` preserving small `lo1_w` at `1e300`."""
    if -180.0 < dlon_deg < 180.0:
        s = lo1_w + dlon_deg
    else:
        s = lo1_w + math.remainder(dlon_deg, 360.0)
    if s >= 180.0:
        s -= 360.0
    elif s < -180.0:
        s += 360.0
    return 0.0 if s == 0.0 else s


def _promote(x: Any) -> NDArray[Any]:
    """float64/float32 ndarrays pass through zero-copy; MaskedArray & Arrow nulls fill with NaN."""
    if type(x) is _NDARRAY and (x.dtype == _F64_DTYPE or x.dtype == _F32_DTYPE):
        res: NDArray[Any] = x
        return res
    if isinstance(x, np.ma.MaskedArray):
        return np.asarray(np.ma.filled(x.astype(np.float64), np.nan), dtype=np.float64)
    if not isinstance(x, (_NDARRAY, list, tuple)):
        arrow_arr = _from_arrow_1d_float64(x)
        if arrow_arr is not None:
            return arrow_arr
    return np.asarray(x, dtype=np.float64)


def _clenshaw_sin6_scalar(
    c: tuple[float, float, float, float, float, float], y: float, x: float
) -> float:
    c1, c2, c3, c4, c5, c6 = c
    u = 2.0 * (x - y) * (x + y)
    b5 = u * c6 + c5
    b4 = u * b5 + (c4 - c6)
    b3 = u * b4 - b5 + c3
    b2 = u * b3 - b4 + c2
    b1 = u * b2 - b3 + c1
    return (2.0 * x * y) * b1


def _convert_aux_scalar(
    c: tuple[float, float, float, float, float, float], y: float, x: float
) -> tuple[float, float]:
    d = _clenshaw_sin6_scalar(c, y, x)
    d2 = d * d
    sd = d * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    cd = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return y * cd + x * sd, x * cd - y * sd


def _convert_aux_cos_scalar(
    c: tuple[float, float, float, float, float, float], y: float, x: float
) -> float:
    d = _clenshaw_sin6_scalar(c, y, x)
    d2 = d * d
    sd = d * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    cd = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return x * cd - y * sd


def _dclenshaw_scalar(
    c: tuple[float, float, float, float, float, float],
    x_bar: float,
    dx: float,
    d2q_dx: float,
    z_bar: float,
    dz: float,
) -> float:
    c1, c2, c3, c4, c5, c6 = c
    b5 = c5 + x_bar * c6
    db5 = dx * c6
    b4 = (c4 - c6) + x_bar * b5 + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5
    b3 = c3 + x_bar * b4 + d2q_dx * db4 - b5
    db3 = x_bar * db4 + dx * b4 - db5
    b2 = c2 + x_bar * b3 + d2q_dx * db3 - b4
    db2 = x_bar * db3 + dx * b3 - db4
    b1 = c1 + x_bar * b2 + d2q_dx * db2 - b3
    db1 = x_bar * db2 + dx * b2 - db3
    return z_bar * db1 + dz * b1


class Ellipsoid:
    """Immutable reference ellipsoid supporting exact WGS84-class rhumb and geodesic solvers.

    Evaluates Karney's 6th-order auxiliary latitude Fourier coefficients once at construction
    from the exact rational polynomials in third flattening `n = f / (2 - f)`. Supports all
    oblate, spherical (`f == 0`), and prolate ellipsoids with `|f| <= 0.01` (`1/100`), where
    series truncation remains in the nanometer regime.

    Examples
    --------
    >>> import dromic
    >>> azi, s12 = dromic.GRS80.rhumb_inverse(0.0, 0.0, 0.0, 1.0)
    >>> (round(azi, 6), round(s12, 2))
    (90.0, 111319.49)
    >>> _, s_mars = dromic.MARS.rhumb_inverse(0.0, 0.0, 0.0, 1.0)
    >>> round(s_mars, 2)
    59274.7
    """

    __slots__ = (
        "_a",
        "_b",
        "_c_chi_mu",
        "_c_chi_phi",
        "_c_mu_chi",
        "_c_mu_phi",
        "_c_phi_chi",
        "_c_phi_mu",
        "_e2",
        "_f",
        "_geod",
        "_geod_lock",
        "_is_sphere",
        "_is_wgs84",
        "_n",
        "_name",
        "_nb_buf",
        "_rq",
    )

    _a: float
    _b: float
    _c_chi_mu: tuple[float, float, float, float, float, float]
    _c_chi_phi: tuple[float, float, float, float, float, float]
    _c_mu_chi: tuple[float, float, float, float, float, float]
    _c_mu_phi: tuple[float, float, float, float, float, float]
    _c_phi_chi: tuple[float, float, float, float, float, float]
    _c_phi_mu: tuple[float, float, float, float, float, float]
    _e2: float
    _f: float
    _geod: Any
    _geod_lock: threading.Lock
    _is_sphere: bool
    _is_wgs84: bool
    _n: float
    _name: str
    _nb_buf: FloatArray | None
    _rq: float

    def __init__(self, a: float, f: float, *, name: str = "") -> None:
        a_f = float(a)
        f_f = float(f)
        if not (math.isfinite(a_f) and a_f > 0.0):
            raise ValueError(f"Equatorial radius a must be finite and > 0, got {a!r}.")
        if not (math.isfinite(f_f) and abs(f_f) <= _F_MAX):
            raise ValueError(
                f"Flattening f must satisfy |f| <= {_F_MAX} (1/100) for O(n^6) nanometer "
                f"accuracy, got {f!r}."
            )
        n = f_f / (2.0 - f_f)
        is_sphere = f_f == 0.0
        zero6 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        object.__setattr__(self, "_name", str(name))
        object.__setattr__(self, "_a", a_f)
        object.__setattr__(self, "_f", 0.0 if is_sphere else f_f)
        object.__setattr__(self, "_b", a_f * (1.0 - f_f))
        object.__setattr__(self, "_e2", 0.0 if is_sphere else f_f * (2.0 - f_f))
        object.__setattr__(self, "_n", 0.0 if is_sphere else n)
        object.__setattr__(
            self,
            "_rq",
            a_f
            if is_sphere
            else (a_f / (1.0 + n))
            * (
                1.0
                + n**2 * (1.0 / 4.0)
                + n**4 * (1.0 / 64.0)
                + n**6 * (1.0 / 256.0)
                + n**8 * (25.0 / 16384.0)
            ),
        )
        object.__setattr__(
            self, "_c_chi_phi", zero6 if is_sphere else _eval_horner_n(C_CHI_PHI_EXACT, n)
        )
        object.__setattr__(
            self, "_c_phi_chi", zero6 if is_sphere else _eval_horner_n(C_PHI_CHI_EXACT, n)
        )
        object.__setattr__(
            self, "_c_mu_phi", zero6 if is_sphere else _eval_horner_n(C_MU_PHI_EXACT, n)
        )
        object.__setattr__(
            self, "_c_phi_mu", zero6 if is_sphere else _eval_horner_n(C_PHI_MU_EXACT, n)
        )
        object.__setattr__(
            self, "_c_mu_chi", zero6 if is_sphere else _eval_horner_n(C_MU_CHI_EXACT, n)
        )
        object.__setattr__(
            self, "_c_chi_mu", zero6 if is_sphere else _eval_horner_n(C_CHI_MU_EXACT, n)
        )
        object.__setattr__(self, "_is_sphere", is_sphere)
        object.__setattr__(self, "_is_wgs84", a_f == WGS84_A and f_f == WGS84_F)
        object.__setattr__(self, "_geod", None)
        object.__setattr__(self, "_geod_lock", threading.Lock())
        object.__setattr__(self, "_nb_buf", None)

    @classmethod
    def from_inv_f(cls, a: float, inv_f: float, *, name: str = "") -> Ellipsoid:
        """Construct an `Ellipsoid` from equatorial radius `a` (m) and inverse flattening `1/f`."""
        inv_f_val = float(inv_f)
        if inv_f_val == 0.0 or math.isinf(inv_f_val):
            return cls(a, 0.0, name=name)
        if not math.isfinite(inv_f_val):
            raise ValueError(f"inv_f must be finite or infinite (sphere), got {inv_f!r}.")
        return cls(a, 1.0 / inv_f_val, name=name)

    def __setattr__(self, key: str, value: object) -> None:
        raise AttributeError("Ellipsoid is immutable.")

    def __delattr__(self, key: str) -> None:
        raise AttributeError("Ellipsoid is immutable.")

    @property
    def name(self) -> str:
        return str(self._name)

    @property
    def a(self) -> float:
        """Equatorial semi-major axis in meters."""
        return float(self._a)

    @property
    def b(self) -> float:
        """Polar semi-minor axis in meters."""
        return float(self._b)

    @property
    def f(self) -> float:
        """Flattening `(a - b) / a`."""
        return float(self._f)

    @property
    def e2(self) -> float:
        """First eccentricity squared `f * (2 - f)`."""
        return float(self._e2)

    @property
    def n(self) -> float:
        """Third flattening `f / (2 - f)`."""
        return float(self._n)

    @property
    def rq(self) -> float:
        """Rectifying radius `QuarterMeridian / (pi / 2)` in meters."""
        return float(self._rq)

    @property
    def is_sphere(self) -> bool:
        """True when flattening `f == 0.0`."""
        return bool(self._is_sphere)

    def __repr__(self) -> str:
        return f"Ellipsoid(a={self._a!r}, f={self._f!r}, name={self._name!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Ellipsoid):
            return NotImplemented
        return self._a == other._a and self._f == other._f

    def __hash__(self) -> int:
        return hash((self._a, self._f))

    def __reduce__(self) -> tuple[Any, tuple[float, float, str]]:
        return (_unpickle_ellipsoid, (self._a, self._f, self._name))

    def _get_geod(self) -> Any:
        g = self._geod
        if g is not None:
            return g
        with self._geod_lock:
            g = self._geod
            if g is None:
                try:
                    import pyproj
                except ImportError as exc:
                    raise ImportError(_PYPROJ_MISSING_MSG) from exc

                g = pyproj.Geod(a=self._a, f=self._f)
                object.__setattr__(self, "_geod", g)
        return g

    def _body(self) -> Body:
        return Body(
            self._a,
            self._f,
            self._e2,
            self._rq,
            self._is_sphere,
            self._c_mu_phi,
            self._c_chi_phi,
            self._c_phi_mu,
            self._c_chi_mu,
            self._c_mu_chi,
        )

    def _get_nb_buf(self, pack_params: Any) -> FloatArray:
        buf = self._nb_buf
        if buf is not None:
            return buf
        with self._geod_lock:
            buf = self._nb_buf
            if buf is None:
                packed: FloatArray = pack_params(
                    self._a,
                    self._f,
                    self._e2,
                    self._rq,
                    self._is_sphere,
                    self._c_mu_phi,
                    self._c_chi_phi,
                    self._c_phi_mu,
                    self._c_chi_mu,
                )
                object.__setattr__(self, "_nb_buf", packed)
                buf = packed
        return buf

    # ------------------------------------------------------------------
    # Rhumb scalar methods
    # ------------------------------------------------------------------

    def rhumb_inverse_scalar(
        self, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> tuple[float, float]:
        """Solve a single inverse rhumb leg `(azi, s12)` on this ellipsoid."""
        if self._is_wgs84:
            fn = _WGS84_INV_S
            if fn is None:
                import dromic

                fn = dromic.rhumb_inverse_scalar
            res_w: tuple[float, float] = fn(lat1, lon1, lat2, lon2)
            return res_w
        la1 = lat1 if type(lat1) is float else float(lat1)
        lo1 = lon1 if type(lon1) is float else float(lon1)
        la2 = lat2 if type(lat2) is float else float(lat2)
        lo2 = lon2 if type(lon2) is float else float(lon2)
        bundle = _active_ellipsoid_bundle()
        if bundle.inv_scalar is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(bundle.pack_params)
            az_n, s_n = bundle.inv_scalar(la1, lo1, la2, lo2, buf)
            return float(az_n), float(s_n)
        if not (
            -90.0 <= la1 <= 90.0
            and -90.0 <= la2 <= 90.0
            and math.isfinite(lo1)
            and math.isfinite(lo2)
        ):
            return _NAN, _NAN

        if lo1 == lo2:
            lam12 = 0.0
        elif -180.0 <= lo1 <= 180.0 and -180.0 <= lo2 <= 180.0:
            dl = lo2 - lo1
            lam12 = dl * _DEG2RAD if -180.0 < dl < 180.0 else _ang_diff_slow(lo1, lo2) * _DEG2RAD
        else:
            lam12 = _ang_diff_slow(lo1, lo2) * _DEG2RAD

        y1, x1 = _sincosd_lat_scalar(la1)
        if la1 == la2:
            if lam12 == 0.0:
                return 0.0, 0.0
            if x1 == 0.0:
                return (90.0 if lam12 > 0.0 else 270.0), 0.0
            r_par = (
                self._a * x1
                if self._is_sphere
                else self._a * x1 / math.sqrt(1.0 - self._e2 * y1 * y1)
            )
            return (90.0 if lam12 > 0.0 else 270.0), (r_par * abs(lam12)) + 0.0

        y2, x2 = _sincosd_lat_scalar(la2)
        phi12 = (la2 - la1) * _DEG2RAD

        if self._is_sphere:
            mu12 = phi12
            if lam12 == 0.0 or x1 == 0.0 or x2 == 0.0:
                return (0.0 if phi12 > 0.0 else 180.0), (self._rq * abs(mu12)) + 0.0
            psi12 = math.asinh((1.0 / x1 + 1.0 / x2) * math.tan(0.5 * phi12))
            azi = _atan2d_scalar(lam12 + 0.0, psi12 + 0.0)
            if azi < 0.0:
                azi += 360.0
                if azi >= 360.0:
                    azi = 0.0
            elif azi == 0.0:
                azi = 0.0
            if abs(phi12) < 1e-100 or psi12 == 0.0:
                return azi, (self._a * x1 * abs(lam12)) + 0.0
            q = mu12 / psi12
            return azi, (self._rq * math.hypot(lam12, psi12) * abs(q)) + 0.0

        d2 = phi12 * phi12
        if abs(phi12) < 0.05:
            dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
            )
        else:
            dsinc = (y2 * x1 - y1 * x2) / phi12
        x_bar = (x1 - y1) * (x1 + y1) + (x2 - y2) * (x2 + y2)
        dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = x1 * y1 + x2 * y2
        dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc
        mu12 = phi12 * (1.0 + _dclenshaw_scalar(self._c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz))
        if lam12 == 0.0 or x1 == 0.0 or x2 == 0.0:
            return (0.0 if phi12 > 0.0 else 180.0), (self._rq * abs(mu12)) + 0.0

        xc1 = _convert_aux_cos_scalar(self._c_chi_phi, y1, x1)
        xc2 = _convert_aux_cos_scalar(self._c_chi_phi, y2, x2)
        chi12 = phi12 * (1.0 + _dclenshaw_scalar(self._c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz))
        psi12 = math.asinh((1.0 / xc1 + 1.0 / xc2) * math.tan(0.5 * chi12))
        azi = _atan2d_scalar(lam12 + 0.0, psi12 + 0.0)
        if azi < 0.0:
            azi += 360.0
            if azi >= 360.0:
                azi = 0.0
        elif azi == 0.0:
            azi = 0.0
        if abs(phi12) < 1e-100 or psi12 == 0.0:
            r_par = self._a * x1 / math.sqrt(1.0 - self._e2 * y1 * y1)
            return azi, (r_par * abs(lam12)) + 0.0
        q = mu12 / psi12
        return azi, (self._rq * math.hypot(lam12, psi12) * abs(q)) + 0.0

    def rhumb_distance_scalar(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Solve a single inverse rhumb distance `s12` (m) on this ellipsoid."""
        if self._is_wgs84:
            fn = _WGS84_DIST_S
            if fn is None:
                import dromic

                fn = dromic.rhumb_distance_scalar
            res_w: float = fn(lat1, lon1, lat2, lon2)
            return res_w
        la1 = lat1 if type(lat1) is float else float(lat1)
        lo1 = lon1 if type(lon1) is float else float(lon1)
        la2 = lat2 if type(lat2) is float else float(lat2)
        lo2 = lon2 if type(lon2) is float else float(lon2)
        bundle = _active_ellipsoid_bundle()
        if bundle.dist_scalar is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(bundle.pack_params)
            return float(bundle.dist_scalar(la1, lo1, la2, lo2, buf))
        if not (
            -90.0 <= la1 <= 90.0
            and -90.0 <= la2 <= 90.0
            and math.isfinite(lo1)
            and math.isfinite(lo2)
        ):
            return _NAN

        if lo1 == lo2:
            lam12 = 0.0
        elif -180.0 <= lo1 <= 180.0 and -180.0 <= lo2 <= 180.0:
            dl = lo2 - lo1
            lam12 = dl * _DEG2RAD if -180.0 < dl < 180.0 else _ang_diff_slow(lo1, lo2) * _DEG2RAD
        else:
            lam12 = _ang_diff_slow(lo1, lo2) * _DEG2RAD

        y1, x1 = _sincosd_lat_scalar(la1)
        if la1 == la2:
            if lam12 == 0.0 or x1 == 0.0:
                return 0.0
            r_par = (
                self._a * x1
                if self._is_sphere
                else self._a * x1 / math.sqrt(1.0 - self._e2 * y1 * y1)
            )
            return (r_par * abs(lam12)) + 0.0

        y2, x2 = _sincosd_lat_scalar(la2)
        phi12 = (la2 - la1) * _DEG2RAD

        if self._is_sphere:
            if lam12 == 0.0 or x1 == 0.0 or x2 == 0.0:
                return (self._rq * abs(phi12)) + 0.0
            psi12 = math.asinh((1.0 / x1 + 1.0 / x2) * math.tan(0.5 * phi12))
            if abs(phi12) < 1e-100 or psi12 == 0.0:
                return (self._a * x1 * abs(lam12)) + 0.0
            return (self._rq * math.hypot(lam12, psi12) * abs(phi12 / psi12)) + 0.0

        d2 = phi12 * phi12
        if abs(phi12) < 0.05:
            dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
            )
        else:
            dsinc = (y2 * x1 - y1 * x2) / phi12
        x_bar = (x1 - y1) * (x1 + y1) + (x2 - y2) * (x2 + y2)
        dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = x1 * y1 + x2 * y2
        dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc
        mu12 = phi12 * (1.0 + _dclenshaw_scalar(self._c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz))
        if lam12 == 0.0 or x1 == 0.0 or x2 == 0.0:
            return (self._rq * abs(mu12)) + 0.0

        xc1 = _convert_aux_cos_scalar(self._c_chi_phi, y1, x1)
        xc2 = _convert_aux_cos_scalar(self._c_chi_phi, y2, x2)
        chi12 = phi12 * (1.0 + _dclenshaw_scalar(self._c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz))
        psi12 = math.asinh((1.0 / xc1 + 1.0 / xc2) * math.tan(0.5 * chi12))
        if abs(phi12) < 1e-100 or psi12 == 0.0:
            r_par = self._a * x1 / math.sqrt(1.0 - self._e2 * y1 * y1)
            return (r_par * abs(lam12)) + 0.0
        return (self._rq * math.hypot(lam12, psi12) * abs(mu12 / psi12)) + 0.0

    def rhumb_azimuth_scalar(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Solve a single inverse rhumb azimuth `[0, 360)` on this ellipsoid."""
        if self._is_wgs84:
            fn = _WGS84_AZI_S
            if fn is None:
                import dromic

                fn = dromic.rhumb_azimuth_scalar
            res_w: float = fn(lat1, lon1, lat2, lon2)
            return res_w
        la1 = lat1 if type(lat1) is float else float(lat1)
        lo1 = lon1 if type(lon1) is float else float(lon1)
        la2 = lat2 if type(lat2) is float else float(lat2)
        lo2 = lon2 if type(lon2) is float else float(lon2)
        bundle = _active_ellipsoid_bundle()
        if bundle.azi_scalar is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(bundle.pack_params)
            return float(bundle.azi_scalar(la1, lo1, la2, lo2, buf))
        if not (
            -90.0 <= la1 <= 90.0
            and -90.0 <= la2 <= 90.0
            and math.isfinite(lo1)
            and math.isfinite(lo2)
        ):
            return _NAN

        if lo1 == lo2:
            lam12 = 0.0
        elif -180.0 <= lo1 <= 180.0 and -180.0 <= lo2 <= 180.0:
            dl = lo2 - lo1
            lam12 = dl * _DEG2RAD if -180.0 < dl < 180.0 else _ang_diff_slow(lo1, lo2) * _DEG2RAD
        else:
            lam12 = _ang_diff_slow(lo1, lo2) * _DEG2RAD

        if la1 == la2:
            if lam12 == 0.0:
                return 0.0
            return 90.0 if lam12 > 0.0 else 270.0

        phi12 = (la2 - la1) * _DEG2RAD
        if lam12 == 0.0 or la1 == 90.0 or la1 == -90.0 or la2 == 90.0 or la2 == -90.0:
            return 0.0 if phi12 > 0.0 else 180.0

        y1, x1 = _sincosd_lat_scalar(la1)
        y2, x2 = _sincosd_lat_scalar(la2)

        if self._is_sphere:
            psi12 = math.asinh((1.0 / x1 + 1.0 / x2) * math.tan(0.5 * phi12))
        else:
            d2 = phi12 * phi12
            if abs(phi12) < 0.05:
                dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                    1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
                )
            else:
                dsinc = (y2 * x1 - y1 * x2) / phi12
            x_bar = (x1 - y1) * (x1 + y1) + (x2 - y2) * (x2 + y2)
            dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
            d2q_dx = (0.25 * d2) * dx
            z_bar = x1 * y1 + x2 * y2
            dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc
            xc1 = _convert_aux_cos_scalar(self._c_chi_phi, y1, x1)
            xc2 = _convert_aux_cos_scalar(self._c_chi_phi, y2, x2)
            chi12 = phi12 * (1.0 + _dclenshaw_scalar(self._c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz))
            psi12 = math.asinh((1.0 / xc1 + 1.0 / xc2) * math.tan(0.5 * chi12))

        azi = _atan2d_scalar(lam12 + 0.0, psi12 + 0.0)
        if azi < 0.0:
            azi += 360.0
            if azi >= 360.0:
                azi = 0.0
        elif azi == 0.0:
            azi = 0.0
        return azi

    def rhumb_direct_scalar(
        self, lat1: float, lon1: float, azi: float, s12: float
    ) -> tuple[float, float]:
        """Solve a single direct rhumb leg `(lat2, lon2)` on this ellipsoid."""
        if self._is_wgs84:
            fn = _WGS84_DIR_S
            if fn is None:
                import dromic

                fn = dromic.rhumb_direct_scalar
            res_w: tuple[float, float] = fn(lat1, lon1, azi, s12)
            return res_w
        la1 = lat1 if type(lat1) is float else float(lat1)
        lo1 = lon1 if type(lon1) is float else float(lon1)
        az = azi if type(azi) is float else float(azi)
        dist = s12 if type(s12) is float else float(s12)
        bundle = _active_ellipsoid_bundle()
        if bundle.dir_scalar is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(bundle.pack_params)
            la_n, lo_n = bundle.dir_scalar(la1, lo1, az, dist, buf)
            return float(la_n), float(lo_n)
        if not (
            -90.0 <= la1 <= 90.0
            and math.isfinite(lo1)
            and math.isfinite(az)
            and math.isfinite(dist)
        ):
            return _NAN, _NAN
        la1_c = 0.0 if la1 == 0.0 else la1
        lo1_w = wrap_lon180_scalar(lo1)
        if dist == 0.0:
            return la1_c, lo1_w

        s_azi, c_azi = _sincosd_scalar(az)
        y_phi1, x_phi1 = _sincosd_lat_scalar(la1)
        if self._is_sphere:
            y_mu1, x_mu1 = y_phi1, x_phi1
            xc1 = x_phi1
        else:
            y_mu1, x_mu1 = _convert_aux_scalar(self._c_mu_phi, y_phi1, x_phi1)
            xc1 = _convert_aux_cos_scalar(self._c_chi_mu, y_mu1, x_mu1)

        colat_mu = math.atan2(x_mu1, abs(y_mu1))
        dist_n = colat_mu if y_mu1 >= 0.0 else (_PI - colat_mu)
        dist_s = (_PI - colat_mu) if y_mu1 >= 0.0 else colat_mu

        mu12 = (dist * c_azi) / self._rq
        if mu12 > dist_n + _POLE_EPS or -mu12 > dist_s + _POLE_EPS:
            return _NAN, _NAN

        if c_azi == 0.0:
            if x_phi1 == 0.0:
                return la1_c, _NAN
            r_par = (
                self._a * x_phi1
                if self._is_sphere
                else self._a * x_phi1 / math.sqrt(1.0 - self._e2 * y_phi1 * y_phi1)
            )
            dlon_z = (dist * s_azi / r_par) * _RAD2DEG
            if not math.isfinite(dlon_z):
                return la1_c, _NAN
            return la1_c, _add_lon_wrap180_scalar(lo1_w, dlon_z)

        if mu12 == 0.0:
            if s_azi == 0.0:
                return la1_c, lo1_w
            if x_phi1 == 0.0:
                return la1_c, _NAN
            r_par = (
                self._a * x_phi1
                if self._is_sphere
                else self._a * x_phi1 / math.sqrt(1.0 - self._e2 * y_phi1 * y_phi1)
            )
            dlon_z = (dist * s_azi / r_par) * _RAD2DEG
            if not math.isfinite(dlon_z):
                return la1_c, _NAN
            return la1_c, _add_lon_wrap180_scalar(lo1_w, dlon_z)

        at_north = mu12 >= dist_n - _POLE_EPS and mu12 > 0.0
        at_south = -mu12 >= dist_s - _POLE_EPS and mu12 < 0.0
        if at_north:
            lat2 = 90.0
            y_mu2, x_mu2 = 1.0, 0.0
        elif at_south:
            lat2 = -90.0
            y_mu2, x_mu2 = -1.0, 0.0
        else:
            sd = math.sin(mu12)
            cd = math.cos(mu12)
            y_mu2 = y_mu1 * cd + x_mu1 * sd
            x_mu2 = max(x_mu1 * cd - y_mu1 * sd, 0.0)
            nf = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
            y_mu2 *= nf
            x_mu2 *= nf
            if self._is_sphere:
                y_phi2, x_phi2 = y_mu2, x_mu2
            else:
                y_phi2, x_phi2 = _convert_aux_scalar(self._c_phi_mu, y_mu2, x_mu2)
            lat2 = _atan2d_scalar(y_phi2, x_phi2)
            if lat2 == 0.0:
                lat2 = 0.0

        if s_azi == 0.0:
            return lat2, lo1_w
        if at_north or at_south or x_phi1 == 0.0:
            return lat2, _NAN

        if self._is_sphere:
            xc2 = x_mu2
            chi12 = mu12
        else:
            xc2 = _convert_aux_cos_scalar(self._c_chi_mu, y_mu2, x_mu2)
            d2 = mu12 * mu12
            if abs(mu12) < 0.05:
                dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                    1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
                )
            else:
                dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12
            x_bar = (x_mu1 - y_mu1) * (x_mu1 + y_mu1) + (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
            dx = -4.0 * (y_mu1 * x_mu2 + x_mu1 * y_mu2) * dsinc
            d2q_dx = (0.25 * d2) * dx
            z_bar = x_mu1 * y_mu1 + x_mu2 * y_mu2
            dz = 2.0 * (x_mu1 * x_mu2 - y_mu1 * y_mu2) * dsinc
            chi12 = mu12 * (1.0 + _dclenshaw_scalar(self._c_chi_mu, x_bar, dx, d2q_dx, z_bar, dz))

        psi12 = math.asinh((1.0 / xc1 + 1.0 / xc2) * math.tan(0.5 * chi12))
        dlon_deg = (psi12 * (s_azi / c_azi)) * _RAD2DEG
        if not math.isfinite(dlon_deg):
            return lat2, _NAN
        return lat2, _add_lon_wrap180_scalar(lo1_w, dlon_deg)

    # ------------------------------------------------------------------
    # Rhumb unified scalar / NumPy / Numba / Array-API methods
    # ------------------------------------------------------------------

    @overload
    def rhumb_inverse(
        self,
        lat1: ScalarInput,
        lon1: ScalarInput,
        lat2: ScalarInput,
        lon2: ScalarInput,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[float, float]: ...

    @overload
    def rhumb_inverse(
        self,
        lat1: ArrayInput,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray]: ...

    @overload
    def rhumb_inverse(
        self,
        lat1: ArrayLike,
        lon1: ArrayInput,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray]: ...

    @overload
    def rhumb_inverse(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayInput,
        lon2: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray]: ...

    @overload
    def rhumb_inverse(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayInput,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray]: ...

    @overload
    def rhumb_inverse(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[float, float] | tuple[FloatArray, FloatArray]: ...

    def rhumb_inverse(
        self,
        lat1: Any,
        lon1: Any,
        lat2: Any,
        lon2: Any,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> Any:
        """Solve inverse rhumb `(azi, s12)` for scalars, NumPy arrays, or Array API tensors."""
        if self._is_wgs84:
            fn = _WGS84_INV
            if fn is None:
                import dromic

                fn = dromic.rhumb_inverse
            return fn(lat1, lon1, lat2, lon2, out=out, threads=threads)
        if (
            type(lat1) is float
            and type(lon1) is float
            and type(lat2) is float
            and type(lon2) is float
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_rhumb_threads(threads)
            return self.rhumb_inverse_scalar(lat1, lon1, lat2, lon2)
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(lat2, _SCALAR_TYPES)
            and isinstance(lon2, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_rhumb_threads(threads)
            return self.rhumb_inverse_scalar(float(lat1), float(lon1), float(lat2), float(lon2))
        if is_foreign(lat1) or is_foreign(lon1) or is_foreign(lat2) or is_foreign(lon2):
            if out is not None:
                raise ValueError("out= is only supported for NumPy ndarray inputs.")
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            return run(
                self.rhumb_inverse,
                partial(rhumb_inverse_array_api, ell=self._body()),
                lat1,
                lon1,
                lat2,
                lon2,
            )
        if threads is not None:
            _check_rhumb_threads(threads)
        la1 = _promote(lat1)
        lo1 = _promote(lon1)
        la2 = _promote(lat2)
        lo2 = _promote(lon2)
        if la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0:
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            return self.rhumb_inverse_scalar(
                float(la1.item()), float(lo1.item()), float(la2.item()), float(lo2.item())
            )
        bundle = _active_ellipsoid_bundle()
        if bundle.inv_batch is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(bundle.pack_params)
            if bundle.accepts_threads:
                return bundle.inv_batch(
                    la1,
                    lo1,
                    la2,
                    lo2,
                    buf,
                    out,
                    None if threads is None else int(threads),
                    bundle.parallel,
                    bundle.parallel_threshold,
                )
            use_par = bundle.parallel if threads is None else (threads > 1)
            return bundle.inv_batch(
                la1,
                lo1,
                la2,
                lo2,
                buf,
                out=out,
                parallel=use_par,
                parallel_threshold=bundle.parallel_threshold,
            )
        return rhumb_inverse_ellipsoid_numpy(
            la1,
            lo1,
            la2,
            lo2,
            a_rad=self._a,
            e2=self._e2,
            rq=self._rq,
            c_chi_phi=self._c_chi_phi,
            c_mu_phi=self._c_mu_phi,
            is_sphere=self._is_sphere,
            out=out,
            threads=threads,
        )

    @overload
    def rhumb_direct(
        self,
        lat1: ScalarInput,
        lon1: ScalarInput,
        azi: ScalarInput,
        s12: ScalarInput,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[float, float]: ...

    @overload
    def rhumb_direct(
        self,
        lat1: ArrayInput,
        lon1: ArrayLike,
        azi: ArrayLike,
        s12: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray]: ...

    @overload
    def rhumb_direct(
        self,
        lat1: ArrayLike,
        lon1: ArrayInput,
        azi: ArrayLike,
        s12: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray]: ...

    @overload
    def rhumb_direct(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        azi: ArrayInput,
        s12: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray]: ...

    @overload
    def rhumb_direct(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        azi: ArrayLike,
        s12: ArrayInput,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray]: ...

    @overload
    def rhumb_direct(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        azi: ArrayLike,
        s12: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[float, float] | tuple[FloatArray, FloatArray]: ...

    def rhumb_direct(
        self,
        lat1: Any,
        lon1: Any,
        azi: Any,
        s12: Any,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> Any:
        """Solve direct rhumb `(lat2, lon2)` for scalars, NumPy arrays, or Array API tensors."""
        if self._is_wgs84:
            fn = _WGS84_DIR
            if fn is None:
                import dromic

                fn = dromic.rhumb_direct
            return fn(lat1, lon1, azi, s12, out=out, threads=threads)
        if (
            type(lat1) is float
            and type(lon1) is float
            and type(azi) is float
            and type(s12) is float
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_rhumb_threads(threads)
            return self.rhumb_direct_scalar(lat1, lon1, azi, s12)
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(azi, _SCALAR_TYPES)
            and isinstance(s12, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_rhumb_threads(threads)
            return self.rhumb_direct_scalar(float(lat1), float(lon1), float(azi), float(s12))
        if is_foreign(lat1) or is_foreign(lon1) or is_foreign(azi) or is_foreign(s12):
            if out is not None:
                raise ValueError("out= is only supported for NumPy ndarray inputs.")
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            return run(
                self.rhumb_direct,
                partial(rhumb_direct_array_api, ell=self._body()),
                lat1,
                lon1,
                azi,
                s12,
            )
        if threads is not None:
            _check_rhumb_threads(threads)
        la1 = _promote(lat1)
        lo1 = _promote(lon1)
        az_a = _promote(azi)
        s_a = _promote(s12)
        if la1.ndim == 0 and lo1.ndim == 0 and az_a.ndim == 0 and s_a.ndim == 0:
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            return self.rhumb_direct_scalar(
                float(la1.item()), float(lo1.item()), float(az_a.item()), float(s_a.item())
            )
        bundle = _active_ellipsoid_bundle()
        if bundle.dir_batch is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(bundle.pack_params)
            if bundle.accepts_threads:
                return bundle.dir_batch(
                    la1,
                    lo1,
                    az_a,
                    s_a,
                    buf,
                    out,
                    None if threads is None else int(threads),
                    bundle.parallel,
                    bundle.parallel_threshold,
                )
            use_par = bundle.parallel if threads is None else (threads > 1)
            return bundle.dir_batch(
                la1,
                lo1,
                az_a,
                s_a,
                buf,
                out=out,
                parallel=use_par,
                parallel_threshold=bundle.parallel_threshold,
            )
        return rhumb_direct_ellipsoid_numpy(
            la1,
            lo1,
            az_a,
            s_a,
            a_rad=self._a,
            e2=self._e2,
            rq=self._rq,
            c_mu_phi=self._c_mu_phi,
            c_phi_mu=self._c_phi_mu,
            c_chi_mu=self._c_chi_mu,
            is_sphere=self._is_sphere,
            out=out,
            threads=threads,
        )

    @overload
    def rhumb_distance(
        self,
        lat1: ScalarInput,
        lon1: ScalarInput,
        lat2: ScalarInput,
        lon2: ScalarInput,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> float: ...

    @overload
    def rhumb_distance(
        self,
        lat1: ArrayInput,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def rhumb_distance(
        self,
        lat1: ArrayLike,
        lon1: ArrayInput,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def rhumb_distance(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayInput,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def rhumb_distance(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayInput,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def rhumb_distance(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> float | FloatArray: ...

    def rhumb_distance(
        self,
        lat1: Any,
        lon1: Any,
        lat2: Any,
        lon2: Any,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> Any:
        """Solve distance-only rhumb `s12` (m) on this ellipsoid."""
        if self._is_wgs84:
            fn = _WGS84_DIST
            if fn is None:
                import dromic

                fn = dromic.rhumb_distance
            return fn(lat1, lon1, lat2, lon2, out=out, threads=threads)
        if (
            type(lat1) is float
            and type(lon1) is float
            and type(lat2) is float
            and type(lon2) is float
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_rhumb_threads(threads)
            return self.rhumb_distance_scalar(lat1, lon1, lat2, lon2)
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(lat2, _SCALAR_TYPES)
            and isinstance(lon2, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_rhumb_threads(threads)
            return self.rhumb_distance_scalar(float(lat1), float(lon1), float(lat2), float(lon2))
        if is_foreign(lat1) or is_foreign(lon1) or is_foreign(lat2) or is_foreign(lon2):
            if out is not None:
                raise ValueError("out= is only supported for NumPy ndarray inputs.")
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            return run(
                self.rhumb_distance,
                partial(rhumb_distance_array_api, ell=self._body()),
                lat1,
                lon1,
                lat2,
                lon2,
            )
        if threads is not None:
            _check_rhumb_threads(threads)
        la1 = _promote(lat1)
        lo1 = _promote(lon1)
        la2 = _promote(lat2)
        lo2 = _promote(lon2)
        if la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0:
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            return self.rhumb_distance_scalar(
                float(la1.item()), float(lo1.item()), float(la2.item()), float(lo2.item())
            )
        bundle = _active_ellipsoid_bundle()
        if bundle.dist_batch is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(bundle.pack_params)
            if bundle.accepts_threads:
                return bundle.dist_batch(
                    la1,
                    lo1,
                    la2,
                    lo2,
                    buf,
                    out,
                    None if threads is None else int(threads),
                    bundle.parallel,
                    bundle.parallel_threshold,
                )
            use_par = bundle.parallel if threads is None else (threads > 1)
            return bundle.dist_batch(
                la1,
                lo1,
                la2,
                lo2,
                buf,
                out=out,
                parallel=use_par,
                parallel_threshold=bundle.parallel_threshold,
            )
        return rhumb_distance_ellipsoid_numpy(
            la1,
            lo1,
            la2,
            lo2,
            a_rad=self._a,
            e2=self._e2,
            rq=self._rq,
            c_chi_phi=self._c_chi_phi,
            c_mu_phi=self._c_mu_phi,
            is_sphere=self._is_sphere,
            out=out,
            threads=threads,
        )

    @overload
    def rhumb_azimuth(
        self,
        lat1: ScalarInput,
        lon1: ScalarInput,
        lat2: ScalarInput,
        lon2: ScalarInput,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> float: ...

    @overload
    def rhumb_azimuth(
        self,
        lat1: ArrayInput,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def rhumb_azimuth(
        self,
        lat1: ArrayLike,
        lon1: ArrayInput,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def rhumb_azimuth(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayInput,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def rhumb_azimuth(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayInput,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def rhumb_azimuth(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> float | FloatArray: ...

    def rhumb_azimuth(
        self,
        lat1: Any,
        lon1: Any,
        lat2: Any,
        lon2: Any,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> Any:
        """Solve azimuth-only rhumb `[0, 360)` on this ellipsoid."""
        if self._is_wgs84:
            fn = _WGS84_AZI
            if fn is None:
                import dromic

                fn = dromic.rhumb_azimuth
            return fn(lat1, lon1, lat2, lon2, out=out, threads=threads)
        if (
            type(lat1) is float
            and type(lon1) is float
            and type(lat2) is float
            and type(lon2) is float
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_rhumb_threads(threads)
            return self.rhumb_azimuth_scalar(lat1, lon1, lat2, lon2)
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(lat2, _SCALAR_TYPES)
            and isinstance(lon2, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_rhumb_threads(threads)
            return self.rhumb_azimuth_scalar(float(lat1), float(lon1), float(lat2), float(lon2))
        if is_foreign(lat1) or is_foreign(lon1) or is_foreign(lat2) or is_foreign(lon2):
            if out is not None:
                raise ValueError("out= is only supported for NumPy ndarray inputs.")
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            return run(
                self.rhumb_azimuth,
                partial(rhumb_azimuth_array_api, ell=self._body()),
                lat1,
                lon1,
                lat2,
                lon2,
            )
        if threads is not None:
            _check_rhumb_threads(threads)
        la1 = _promote(lat1)
        lo1 = _promote(lon1)
        la2 = _promote(lat2)
        lo2 = _promote(lon2)
        if la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0:
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            return self.rhumb_azimuth_scalar(
                float(la1.item()), float(lo1.item()), float(la2.item()), float(lo2.item())
            )
        bundle = _active_ellipsoid_bundle()
        if bundle.azi_batch is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(bundle.pack_params)
            if bundle.accepts_threads:
                return bundle.azi_batch(
                    la1,
                    lo1,
                    la2,
                    lo2,
                    buf,
                    out,
                    None if threads is None else int(threads),
                    bundle.parallel,
                    bundle.parallel_threshold,
                )
            use_par = bundle.parallel if threads is None else (threads > 1)
            return bundle.azi_batch(
                la1,
                lo1,
                la2,
                lo2,
                buf,
                out=out,
                parallel=use_par,
                parallel_threshold=bundle.parallel_threshold,
            )
        return rhumb_azimuth_ellipsoid_numpy(
            la1,
            lo1,
            la2,
            lo2,
            a_rad=self._a,
            e2=self._e2,
            rq=self._rq,
            c_chi_phi=self._c_chi_phi,
            c_mu_phi=self._c_mu_phi,
            is_sphere=self._is_sphere,
            out=out,
            threads=threads,
        )

    # ------------------------------------------------------------------
    # Geodesic methods (native Rust Karney in 'rust' mode, pure-NumPy Karney in 'numpy'
    # mode, lazy pyproj.Geod in 'pyproj' mode)
    # ------------------------------------------------------------------

    def geodesic_inverse_scalar(
        self, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> tuple[float, float, float]:
        """Solve scalar geodesic `(azi1, azi2, s12)` on this ellipsoid."""
        if self._is_wgs84:
            return _wgs84_geod_inv_s(lat1, lon1, lat2, lon2)
        la1, lo1, la2, lo2 = float(lat1), float(lon1), float(lat2), float(lon2)
        gb = _active_geodesic_bundle()
        if gb.ell_inv_scalar is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_rs: tuple[float, float, float] = gb.ell_inv_scalar(la1, lo1, la2, lo2, buf)
            return res_rs
        if not (
            -90.0 <= la1 <= 90.0
            and -90.0 <= la2 <= 90.0
            and math.isfinite(lo1)
            and math.isfinite(lo2)
        ):
            return _NAN, _NAN, _NAN
        az1, az2, s12 = self._get_geod().inv(lo1, la1, lo2, la2, False, False, False)
        a1 = float(az1)
        a2 = float(az2)
        s = float(s12)
        if not (math.isfinite(a1) and math.isfinite(a2) and math.isfinite(s)):
            # Upstream PROJ C geodesic.c can return NaN on valid finite prolate (f < 0)
            # pairs when non-FMA rounding drives (1 - salp2^2) slightly negative in Lambda12.
            return geodesic_inverse_ellipsoid_scalar_math(la1, lo1, la2, lo2, a=self._a, f=self._f)
        if a1 < 0.0:
            a1 += 360.0
            if a1 >= 360.0:
                a1 = 0.0
        elif a1 == 0.0:
            a1 = 0.0
        if a2 < 0.0:
            a2 += 360.0
            if a2 >= 360.0:
                a2 = 0.0
        elif a2 == 0.0:
            a2 = 0.0
        return a1, a2, (0.0 if s == 0.0 else s)

    def geodesic_direct_scalar(
        self, lat1: float, lon1: float, azi1: float, s12: float
    ) -> tuple[float, float, float]:
        """Solve scalar geodesic `(lat2, lon2, azi2)` on this ellipsoid."""
        if self._is_wgs84:
            return _wgs84_geod_dir_s(lat1, lon1, azi1, s12)
        la1, lo1, az1, dist = float(lat1), float(lon1), float(azi1), float(s12)
        gb = _active_geodesic_bundle()
        if gb.ell_dir_scalar is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_rs: tuple[float, float, float] = gb.ell_dir_scalar(la1, lo1, az1, dist, buf)
            return res_rs
        if not (
            -90.0 <= la1 <= 90.0
            and math.isfinite(lo1)
            and math.isfinite(az1)
            and math.isfinite(dist)
        ):
            return _NAN, _NAN, _NAN
        lon2, lat2, az2 = self._get_geod().fwd(lo1, la1, az1, dist, False, False, False)
        la2 = 0.0 if lat2 == 0.0 else float(lat2)
        lo2 = -180.0 if lon2 >= 180.0 else (0.0 if lon2 == 0.0 else float(lon2))
        a2 = float(az2)
        if a2 < 0.0:
            a2 += 360.0
            if a2 >= 360.0:
                a2 = 0.0
        elif a2 == 0.0:
            a2 = 0.0
        return la2, lo2, a2

    def geodesic_distance_scalar(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Solve scalar geodesic distance `s12` (m) on this ellipsoid."""
        if self._is_wgs84:
            return _wgs84_geod_dist_s(lat1, lon1, lat2, lon2)
        gb = _active_geodesic_bundle()
        if gb.ell_dist_scalar is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_rs: float = gb.ell_dist_scalar(
                float(lat1), float(lon1), float(lat2), float(lon2), buf
            )
            return res_rs
        return self.geodesic_inverse_scalar(lat1, lon1, lat2, lon2)[2]

    def geodesic_azimuth_scalar(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Solve scalar geodesic forward azimuth `azi1` in `[0, 360)` on this ellipsoid."""
        if self._is_wgs84:
            return _wgs84_geod_azi_s(lat1, lon1, lat2, lon2)
        gb = _active_geodesic_bundle()
        if gb.ell_azi_scalar is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_rs: float = gb.ell_azi_scalar(
                float(lat1), float(lon1), float(lat2), float(lon2), buf
            )
            return res_rs
        return self.geodesic_inverse_scalar(lat1, lon1, lat2, lon2)[0]

    def geodesic_inverse_full_scalar(
        self, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> tuple[float, float, float, float, float, float, float, float]:
        """Solve the full inverse problem `(azi1, azi2, s12, a12, m12, M12, M21, S12)`."""
        if self._is_wgs84:
            return _wgs84_geod_inv_full_s(lat1, lon1, lat2, lon2)
        la1, lo1, la2, lo2 = float(lat1), float(lon1), float(lat2), float(lon2)
        gb = _active_geodesic_bundle()
        if gb.ell_inv_full_scalar is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_rs: tuple[float, float, float, float, float, float, float, float] = (
                gb.ell_inv_full_scalar(la1, lo1, la2, lo2, buf)
            )
            return res_rs
        return geodesic_inverse_full_ellipsoid_scalar_math(la1, lo1, la2, lo2, a=self._a, f=self._f)

    @overload
    def geodesic_inverse_full(
        self,
        lat1: ScalarInput,
        lon1: ScalarInput,
        lat2: ScalarInput,
        lon2: ScalarInput,
        *,
        threads: int | None = None,
    ) -> tuple[float, float, float, float, float, float, float, float]: ...

    @overload
    def geodesic_inverse_full(
        self,
        lat1: ArrayInput,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
    ]: ...

    @overload
    def geodesic_inverse_full(
        self,
        lat1: ArrayLike,
        lon1: ArrayInput,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
    ]: ...

    @overload
    def geodesic_inverse_full(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayInput,
        lon2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
    ]: ...

    @overload
    def geodesic_inverse_full(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayInput,
        *,
        threads: int | None = None,
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
    ]: ...

    @overload
    def geodesic_inverse_full(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> (
        tuple[float, float, float, float, float, float, float, float]
        | tuple[
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
        ]
    ): ...

    def geodesic_inverse_full(
        self,
        lat1: Any,
        lon1: Any,
        lat2: Any,
        lon2: Any,
        *,
        threads: int | None = None,
    ) -> (
        tuple[float, float, float, float, float, float, float, float]
        | tuple[
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
        ]
    ):
        """Solve the full inverse problem `(azi1, azi2, s12, a12, m12, M12, M21, S12)`."""
        if self._is_wgs84:
            res_w: (
                tuple[float, float, float, float, float, float, float, float]
                | tuple[
                    FloatArray,
                    FloatArray,
                    FloatArray,
                    FloatArray,
                    FloatArray,
                    FloatArray,
                    FloatArray,
                    FloatArray,
                ]
            ) = _wgs84_geod_inv_full(lat1, lon1, lat2, lon2, threads=threads)
            return res_w
        if threads is not None:
            _check_threads(threads)
        if (
            type(lat1) is float
            and type(lon1) is float
            and type(lat2) is float
            and type(lon2) is float
        ):
            return self.geodesic_inverse_full_scalar(lat1, lon1, lat2, lon2)
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(lat2, _SCALAR_TYPES)
            and isinstance(lon2, _SCALAR_TYPES)
        ):
            return self.geodesic_inverse_full_scalar(
                float(lat1), float(lon1), float(lat2), float(lon2)
            )
        if any(is_foreign(x) and not is_tensor(x) for x in (lat1, lon1, lat2, lon2)):
            raise TypeError(
                "geodesic_inverse_full() only supports Python scalars and NumPy-compatible inputs."
            )
        la1_r = _promote(lat1)
        lo1_r = _promote(lon1)
        la2_r = _promote(lat2)
        lo2_r = _promote(lon2)
        if la1_r.ndim == 0 and lo1_r.ndim == 0 and la2_r.ndim == 0 and lo2_r.ndim == 0:
            return self.geodesic_inverse_full_scalar(
                float(la1_r.item()),
                float(lo1_r.item()),
                float(la2_r.item()),
                float(lo2_r.item()),
            )
        gb = _active_geodesic_bundle()
        if gb.ell_inv_full_batch is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_b: tuple[
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
            ] = gb.ell_inv_full_batch(
                la1_r,
                lo1_r,
                la2_r,
                lo2_r,
                buf,
                None if threads is None else int(threads),
                gb.parallel,
                gb.parallel_threshold,
            )
            return res_b
        return geodesic_inverse_full_ellipsoid_numpy(
            la1_r, lo1_r, la2_r, lo2_r, a=self._a, f=self._f, threads=threads
        )

    @overload
    def geodesic_inverse(
        self,
        lat1: ScalarInput,
        lon1: ScalarInput,
        lat2: ScalarInput,
        lon2: ScalarInput,
        *,
        out: None = None,
        threads: int | None = None,
    ) -> tuple[float, float, float]: ...

    @overload
    def geodesic_inverse(
        self,
        lat1: ArrayInput,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_inverse(
        self,
        lat1: ArrayLike,
        lon1: ArrayInput,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_inverse(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayInput,
        lon2: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_inverse(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayInput,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_inverse(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray]: ...

    def geodesic_inverse(
        self,
        lat1: Any,
        lon1: Any,
        lat2: Any,
        lon2: Any,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray]:
        """Solve scalar or vectorized geodesic `(azi1, azi2, s12)` on this ellipsoid."""
        if self._is_wgs84:
            res_w: tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray] = (
                _wgs84_geod_inv(lat1, lon1, lat2, lon2, out=out, threads=threads)
            )
            return res_w
        if (
            type(lat1) is float
            and type(lon1) is float
            and type(lat2) is float
            and type(lon2) is float
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_threads(threads)
            return self.geodesic_inverse_scalar(lat1, lon1, lat2, lon2)
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(lat2, _SCALAR_TYPES)
            and isinstance(lon2, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_threads(threads)
            return self.geodesic_inverse_scalar(float(lat1), float(lon1), float(lat2), float(lon2))
        if is_foreign(lat1) or is_foreign(lon1) or is_foreign(lat2) or is_foreign(lon2):
            if out is not None:
                raise ValueError("out= is only supported for NumPy ndarray inputs.")
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            found: tuple[FloatArray, FloatArray, FloatArray] = run(
                self.geodesic_inverse,
                partial(geodesic_inverse_array_api, a=self._a, f=self._f),
                lat1,
                lon1,
                lat2,
                lon2,
            )
            return found
        if threads is not None:
            _check_threads(threads)
        gb = _active_geodesic_bundle()
        if gb.ell_inv_batch is not None:
            la1_r = _promote(lat1)
            lo1_r = _promote(lon1)
            la2_r = _promote(lat2)
            lo2_r = _promote(lon2)
            if la1_r.ndim == 0 and lo1_r.ndim == 0 and la2_r.ndim == 0 and lo2_r.ndim == 0:
                if out is not None:
                    raise ValueError(_SCALAR_OUT_MSG)
                return self.geodesic_inverse_scalar(
                    float(la1_r.item()),
                    float(lo1_r.item()),
                    float(la2_r.item()),
                    float(lo2_r.item()),
                )
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_b: tuple[FloatArray, FloatArray, FloatArray] = gb.ell_inv_batch(
                la1_r,
                lo1_r,
                la2_r,
                lo2_r,
                buf,
                out,
                None if threads is None else int(threads),
                gb.parallel,
                gb.parallel_threshold,
            )
            return res_b
        is_sc, la1, lo1, la2, lo2 = broadcast_float64(lat1, lon1, lat2, lon2)
        if is_sc:
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            return self.geodesic_inverse_scalar(
                float(la1.item()), float(lo1.item()), float(la2.item()), float(lo2.item())
            )
        out_tup: tuple[FloatArray, FloatArray, FloatArray] | None = None
        if out is not None:
            o1, o2, o3 = _check_out_tuple(out, la1.shape, 3)
            out_tup = (o1, o2, o3)
            la1, lo1, la2, lo2 = _dealias_inputs((la1, lo1, la2, lo2), out_tup)
        if la1.size == 0:
            if out_tup is not None:
                return out_tup
            empty = np.empty(la1.shape, dtype=np.float64)
            return empty, empty.copy(), empty.copy()
        valid: NDArray[np.bool_] = (
            (la1 >= -90.0)
            & (la1 <= 90.0)
            & (la2 >= -90.0)
            & (la2 <= 90.0)
            & np.isfinite(lo1)
            & np.isfinite(lo2)
        )
        all_v = bool(valid.all())
        if all_v:
            a1, a2, s = self._get_geod().inv(lo1, la1, lo2, la2, False, False, False)
        else:
            a1, a2, s = self._get_geod().inv(
                np.where(valid, lo1, 0.0),
                np.where(valid, la1, 0.0),
                np.where(valid, lo2, 0.0),
                np.where(valid, la2, 0.0),
                False,
                False,
                False,
            )
        out_a1 = np.asarray(a1, dtype=np.float64)
        out_a2 = np.asarray(a2, dtype=np.float64)
        out_s = np.asarray(s, dtype=np.float64) + 0.0
        out_a1 = np.where(out_a1 < 0.0, out_a1 + 360.0, out_a1)
        out_a1 = np.where(out_a1 >= 360.0, 0.0, out_a1) + 0.0
        out_a2 = np.where(out_a2 < 0.0, out_a2 + 360.0, out_a2)
        out_a2 = np.where(out_a2 >= 360.0, 0.0, out_a2) + 0.0
        if self._f < 0.0:
            bad = valid & ~(np.isfinite(out_a1) & np.isfinite(out_a2) & np.isfinite(out_s))
            if bool(bad.any()):
                fb_a1, fb_a2, fb_s = geodesic_inverse_ellipsoid_numpy(
                    la1[bad], lo1[bad], la2[bad], lo2[bad], a=self._a, f=self._f
                )
                out_a1[bad] = fb_a1
                out_a2[bad] = fb_a2
                out_s[bad] = fb_s
        if not all_v:
            inv = ~valid
            out_a1[inv] = _NAN
            out_a2[inv] = _NAN
            out_s[inv] = _NAN
        if out_tup is not None:
            np.copyto(out_tup[0], out_a1)
            np.copyto(out_tup[1], out_a2)
            np.copyto(out_tup[2], out_s)
            return out_tup
        return out_a1, out_a2, out_s

    @overload
    def geodesic_direct(
        self,
        lat1: ScalarInput,
        lon1: ScalarInput,
        azi1: ScalarInput,
        s12: ScalarInput,
        *,
        out: None = None,
        threads: int | None = None,
    ) -> tuple[float, float, float]: ...

    @overload
    def geodesic_direct(
        self,
        lat1: ArrayInput,
        lon1: ArrayLike,
        azi1: ArrayLike,
        s12: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_direct(
        self,
        lat1: ArrayLike,
        lon1: ArrayInput,
        azi1: ArrayLike,
        s12: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_direct(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        azi1: ArrayInput,
        s12: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_direct(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        azi1: ArrayLike,
        s12: ArrayInput,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_direct(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        azi1: ArrayLike,
        s12: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray]: ...

    def geodesic_direct(
        self,
        lat1: Any,
        lon1: Any,
        azi1: Any,
        s12: Any,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray]:
        """Solve scalar or vectorized geodesic `(lat2, lon2, azi2)` on this ellipsoid."""
        if self._is_wgs84:
            res_w: tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray] = (
                _wgs84_geod_dir(lat1, lon1, azi1, s12, out=out, threads=threads)
            )
            return res_w
        if (
            type(lat1) is float
            and type(lon1) is float
            and type(azi1) is float
            and type(s12) is float
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_threads(threads)
            return self.geodesic_direct_scalar(lat1, lon1, azi1, s12)
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(azi1, _SCALAR_TYPES)
            and isinstance(s12, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_threads(threads)
            return self.geodesic_direct_scalar(float(lat1), float(lon1), float(azi1), float(s12))
        if is_foreign(lat1) or is_foreign(lon1) or is_foreign(azi1) or is_foreign(s12):
            if out is not None:
                raise ValueError("out= is only supported for NumPy ndarray inputs.")
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            found: tuple[FloatArray, FloatArray, FloatArray] = run(
                self.geodesic_direct,
                partial(geodesic_direct_array_api, a=self._a, f=self._f),
                lat1,
                lon1,
                azi1,
                s12,
            )
            return found
        if threads is not None:
            _check_threads(threads)
        gb = _active_geodesic_bundle()
        if gb.ell_dir_batch is not None:
            la1_r = _promote(lat1)
            lo1_r = _promote(lon1)
            az1_r = _promote(azi1)
            s12_r = _promote(s12)
            if la1_r.ndim == 0 and lo1_r.ndim == 0 and az1_r.ndim == 0 and s12_r.ndim == 0:
                if out is not None:
                    raise ValueError(_SCALAR_OUT_MSG)
                return self.geodesic_direct_scalar(
                    float(la1_r.item()),
                    float(lo1_r.item()),
                    float(az1_r.item()),
                    float(s12_r.item()),
                )
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_b: tuple[FloatArray, FloatArray, FloatArray] = gb.ell_dir_batch(
                la1_r,
                lo1_r,
                az1_r,
                s12_r,
                buf,
                out,
                None if threads is None else int(threads),
                gb.parallel,
                gb.parallel_threshold,
            )
            return res_b
        is_sc, la1, lo1, az1, dist = broadcast_float64(lat1, lon1, azi1, s12)
        if is_sc:
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            return self.geodesic_direct_scalar(
                float(la1.item()), float(lo1.item()), float(az1.item()), float(dist.item())
            )
        out_tup: tuple[FloatArray, FloatArray, FloatArray] | None = None
        if out is not None:
            o1, o2, o3 = _check_out_tuple(out, la1.shape, 3)
            out_tup = (o1, o2, o3)
            la1, lo1, az1, dist = _dealias_inputs((la1, lo1, az1, dist), out_tup)
        if la1.size == 0:
            if out_tup is not None:
                return out_tup
            empty = np.empty(la1.shape, dtype=np.float64)
            return empty, empty.copy(), empty.copy()
        valid: NDArray[np.bool_] = (
            (la1 >= -90.0) & (la1 <= 90.0) & np.isfinite(lo1) & np.isfinite(az1) & np.isfinite(dist)
        )
        all_v = bool(valid.all())
        if all_v:
            lo2, la2, a2 = self._get_geod().fwd(lo1, la1, az1, dist, False, False, False)
        else:
            lo2, la2, a2 = self._get_geod().fwd(
                np.where(valid, lo1, 0.0),
                np.where(valid, la1, 0.0),
                np.where(valid, az1, 0.0),
                np.where(valid, dist, 0.0),
                False,
                False,
                False,
            )
        out_la2 = np.asarray(la2, dtype=np.float64) + 0.0
        out_lo2 = np.asarray(lo2, dtype=np.float64)
        out_lo2 = np.where(out_lo2 >= 180.0, -180.0, out_lo2) + 0.0
        out_a2 = np.asarray(a2, dtype=np.float64)
        out_a2 = np.where(out_a2 < 0.0, out_a2 + 360.0, out_a2)
        out_a2 = np.where(out_a2 >= 360.0, 0.0, out_a2) + 0.0
        if not all_v:
            inv = ~valid
            out_la2[inv] = _NAN
            out_lo2[inv] = _NAN
            out_a2[inv] = _NAN
        if out_tup is not None:
            np.copyto(out_tup[0], out_la2)
            np.copyto(out_tup[1], out_lo2)
            np.copyto(out_tup[2], out_a2)
            return out_tup
        return out_la2, out_lo2, out_a2

    @overload
    def geodesic_distance(
        self,
        lat1: ScalarInput,
        lon1: ScalarInput,
        lat2: ScalarInput,
        lon2: ScalarInput,
        *,
        out: None = None,
        threads: int | None = None,
    ) -> float: ...

    @overload
    def geodesic_distance(
        self,
        lat1: ArrayInput,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def geodesic_distance(
        self,
        lat1: ArrayLike,
        lon1: ArrayInput,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def geodesic_distance(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayInput,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def geodesic_distance(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayInput,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def geodesic_distance(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> float | FloatArray: ...

    def geodesic_distance(
        self,
        lat1: Any,
        lon1: Any,
        lat2: Any,
        lon2: Any,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> float | FloatArray:
        """Solve scalar or vectorized geodesic distance `s12` (m) on this ellipsoid."""
        if self._is_wgs84:
            res_w: float | FloatArray = _wgs84_geod_dist(
                lat1, lon1, lat2, lon2, out=out, threads=threads
            )
            return res_w
        if (
            type(lat1) is float
            and type(lon1) is float
            and type(lat2) is float
            and type(lon2) is float
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_threads(threads)
            return self.geodesic_distance_scalar(lat1, lon1, lat2, lon2)
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(lat2, _SCALAR_TYPES)
            and isinstance(lon2, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_threads(threads)
            return self.geodesic_distance_scalar(float(lat1), float(lon1), float(lat2), float(lon2))
        if is_foreign(lat1) or is_foreign(lon1) or is_foreign(lat2) or is_foreign(lon2):
            if out is not None:
                raise ValueError("out= is only supported for NumPy ndarray inputs.")
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            found: FloatArray = run(
                self.geodesic_distance,
                partial(geodesic_distance_array_api, a=self._a, f=self._f),
                lat1,
                lon1,
                lat2,
                lon2,
            )
            return found
        if threads is not None:
            _check_threads(threads)
        gb = _active_geodesic_bundle()
        if gb.ell_dist_batch is not None:
            la1_r = _promote(lat1)
            lo1_r = _promote(lon1)
            la2_r = _promote(lat2)
            lo2_r = _promote(lon2)
            if la1_r.ndim == 0 and lo1_r.ndim == 0 and la2_r.ndim == 0 and lo2_r.ndim == 0:
                if out is not None:
                    raise ValueError(_SCALAR_OUT_MSG)
                return self.geodesic_distance_scalar(
                    float(la1_r.item()),
                    float(lo1_r.item()),
                    float(la2_r.item()),
                    float(lo2_r.item()),
                )
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_b: FloatArray = gb.ell_dist_batch(
                la1_r,
                lo1_r,
                la2_r,
                lo2_r,
                buf,
                out,
                None if threads is None else int(threads),
                gb.parallel,
                gb.parallel_threshold,
            )
            return res_b
        if out is not None:
            is_sc, la1, lo1, la2, lo2 = broadcast_float64(lat1, lon1, lat2, lon2)
            if is_sc:
                raise ValueError(_SCALAR_OUT_MSG)
            o_s = _check_out_array(out, la1.shape, "out")
            la1, lo1, la2, lo2 = _dealias_inputs((la1, lo1, la2, lo2), (o_s,))
            _, _, s_arr = self.geodesic_inverse(la1, lo1, la2, lo2, threads=threads)
            np.copyto(o_s, s_arr)
            return o_s
        res_s: float | FloatArray = self.geodesic_inverse(lat1, lon1, lat2, lon2, threads=threads)[
            2
        ]
        return res_s

    @overload
    def geodesic_azimuth(
        self,
        lat1: ScalarInput,
        lon1: ScalarInput,
        lat2: ScalarInput,
        lon2: ScalarInput,
        *,
        out: None = None,
        threads: int | None = None,
    ) -> float: ...

    @overload
    def geodesic_azimuth(
        self,
        lat1: ArrayInput,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def geodesic_azimuth(
        self,
        lat1: ArrayLike,
        lon1: ArrayInput,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def geodesic_azimuth(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayInput,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def geodesic_azimuth(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayInput,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def geodesic_azimuth(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> float | FloatArray: ...

    def geodesic_azimuth(
        self,
        lat1: Any,
        lon1: Any,
        lat2: Any,
        lon2: Any,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> float | FloatArray:
        """Solve scalar or vectorized geodesic forward azimuth `azi1` on this ellipsoid."""
        if self._is_wgs84:
            res_w: float | FloatArray = _wgs84_geod_azi(
                lat1, lon1, lat2, lon2, out=out, threads=threads
            )
            return res_w
        if (
            type(lat1) is float
            and type(lon1) is float
            and type(lat2) is float
            and type(lon2) is float
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_threads(threads)
            return self.geodesic_azimuth_scalar(lat1, lon1, lat2, lon2)
        if (
            isinstance(lat1, _SCALAR_TYPES)
            and isinstance(lon1, _SCALAR_TYPES)
            and isinstance(lat2, _SCALAR_TYPES)
            and isinstance(lon2, _SCALAR_TYPES)
        ):
            if out is not None:
                raise ValueError(_SCALAR_OUT_MSG)
            if threads is not None:
                _check_threads(threads)
            return self.geodesic_azimuth_scalar(float(lat1), float(lon1), float(lat2), float(lon2))
        if is_foreign(lat1) or is_foreign(lon1) or is_foreign(lat2) or is_foreign(lon2):
            if out is not None:
                raise ValueError("out= is only supported for NumPy ndarray inputs.")
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            found: FloatArray = run(
                self.geodesic_azimuth,
                partial(geodesic_azimuth_array_api, a=self._a, f=self._f),
                lat1,
                lon1,
                lat2,
                lon2,
            )
            return found
        if threads is not None:
            _check_threads(threads)
        gb = _active_geodesic_bundle()
        if gb.ell_azi_batch is not None:
            la1_r = _promote(lat1)
            lo1_r = _promote(lon1)
            la2_r = _promote(lat2)
            lo2_r = _promote(lon2)
            if la1_r.ndim == 0 and lo1_r.ndim == 0 and la2_r.ndim == 0 and lo2_r.ndim == 0:
                if out is not None:
                    raise ValueError(_SCALAR_OUT_MSG)
                return self.geodesic_azimuth_scalar(
                    float(la1_r.item()),
                    float(lo1_r.item()),
                    float(la2_r.item()),
                    float(lo2_r.item()),
                )
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_b: FloatArray = gb.ell_azi_batch(
                la1_r,
                lo1_r,
                la2_r,
                lo2_r,
                buf,
                out,
                None if threads is None else int(threads),
                gb.parallel,
                gb.parallel_threshold,
            )
            return res_b
        if out is not None:
            is_sc, la1, lo1, la2, lo2 = broadcast_float64(lat1, lon1, lat2, lon2)
            if is_sc:
                raise ValueError(_SCALAR_OUT_MSG)
            o_a = _check_out_array(out, la1.shape, "out")
            la1, lo1, la2, lo2 = _dealias_inputs((la1, lo1, la2, lo2), (o_a,))
            a1_arr, _, _ = self.geodesic_inverse(la1, lo1, la2, lo2, threads=threads)
            np.copyto(o_a, a1_arr)
            return o_a
        res_a: float | FloatArray = self.geodesic_inverse(lat1, lon1, lat2, lon2, threads=threads)[
            0
        ]
        return res_a

    @overload
    def geodesic_cdist(
        self,
        pts1: ArrayInput,
        pts2: ArrayInput,
        *,
        order: CoordOrder = "latlon",
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def geodesic_cdist(
        self,
        pts1: Any,
        pts2: Any,
        *,
        order: CoordOrder = "latlon",
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> Any: ...

    def geodesic_cdist(
        self,
        pts1: Any,
        pts2: Any,
        *,
        order: CoordOrder = "latlon",
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> Any:
        """Compute the `(M, N)` pairwise geodesic distance matrix (m) on this ellipsoid."""
        if self._is_wgs84:
            return _wgs84_geod_cdist(pts1, pts2, order=order, out=out, threads=threads)
        ord_v = _validate_coord_order(order)
        if is_foreign(pts1) or is_foreign(pts2):
            if out is not None:
                raise ValueError("out= is only supported for NumPy ndarray inputs.")
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            if ord_v == "lonlat":
                pts1 = _swap_xp_2d(pts1, "pts1")
                pts2 = _swap_xp_2d(pts2, "pts2")
            return run(
                self.geodesic_cdist,
                partial(geodesic_cdist_array_api, a=self._a, f=self._f),
                pts1,
                pts2,
            )
        _check_threads(threads)
        p1 = _as_coords_2d(pts1, "pts1")
        p2 = _as_coords_2d(pts2, "pts2")
        if ord_v == "lonlat":
            p1 = np.ascontiguousarray(p1[:, ::-1])
            p2 = np.ascontiguousarray(p2[:, ::-1])
        gb = _active_geodesic_bundle()
        if gb.ell_cdist is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            use_par = gb.parallel if threads is None else (threads > 1)
            res_cd: FloatArray = gb.ell_cdist(
                p1,
                p2,
                buf,
                out,
                use_par,
                gb.parallel_threshold,
                None if threads is None else int(threads),
            )
            return res_cd
        ell_p = make_geodesic_ellipsoid_params(self._a, self._f)
        return geodesic_cdist_numpy(p1, p2, out=out, threads=threads, ell=ell_p)

    @overload
    def geodesic_pdist(
        self,
        pts: ArrayInput,
        *,
        condensed: bool = False,
        order: CoordOrder = "latlon",
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def geodesic_pdist(
        self,
        pts: Any,
        *,
        condensed: bool = False,
        order: CoordOrder = "latlon",
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> Any: ...

    def geodesic_pdist(
        self,
        pts: Any,
        *,
        condensed: bool = False,
        order: CoordOrder = "latlon",
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> Any:
        """Compute pairwise geodesic distances (m) within one `(M, 2)` point set."""
        if self._is_wgs84:
            return _wgs84_geod_pdist(
                pts, condensed=condensed, order=order, out=out, threads=threads
            )
        ord_v = _validate_coord_order(order)
        if is_foreign(pts):
            if out is not None:
                raise ValueError("out= is only supported for NumPy ndarray inputs.")
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            if ord_v == "lonlat":
                pts = _swap_xp_2d(pts, "pts")
            return run(
                self.geodesic_pdist,
                partial(geodesic_pdist_array_api, a=self._a, f=self._f),
                pts,
                condensed=condensed,
            )
        _check_threads(threads)
        p = _as_coords_2d(pts, "pts")
        if ord_v == "lonlat":
            p = np.ascontiguousarray(p[:, ::-1])
        gb = _active_geodesic_bundle()
        if gb.ell_pdist is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            use_par = gb.parallel if threads is None else (threads > 1)
            res_pd: FloatArray = gb.ell_pdist(
                p,
                buf,
                bool(condensed),
                out,
                use_par,
                gb.parallel_threshold,
                None if threads is None else int(threads),
            )
            return res_pd
        ell_p = make_geodesic_ellipsoid_params(self._a, self._f)
        return geodesic_pdist_numpy(p, condensed=condensed, out=out, threads=threads, ell=ell_p)

    @overload
    def geodesic_leg_lengths(
        self,
        lats: ArrayInput,
        lons: ArrayInput | None = None,
        *,
        order: CoordOrder = "latlon",
        threads: int | None = None,
    ) -> FloatArray: ...

    @overload
    def geodesic_leg_lengths(
        self,
        lats: Any,
        lons: Any = None,
        *,
        order: CoordOrder = "latlon",
        threads: int | None = None,
    ) -> Any: ...

    def geodesic_leg_lengths(
        self,
        lats: Any,
        lons: Any = None,
        *,
        order: CoordOrder = "latlon",
        threads: int | None = None,
    ) -> Any:
        """Return the geodesic length (m) of each leg of a polyline on this ellipsoid."""
        if self._is_wgs84:
            return _wgs84_geod_leg_lengths(lats, lons, order=order, threads=threads)
        lats, lons = _unpack_polyline_coords(lats, lons, order=order)
        if is_foreign(lats) or is_foreign(lons):
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            return run(
                self.geodesic_leg_lengths,
                partial(geodesic_leg_lengths_array_api, a=self._a, f=self._f),
                lats,
                lons,
            )
        _check_threads(threads)
        la_r = _promote(lats)
        lo_r = _promote(lons)
        if la_r.ndim != 1 or lo_r.ndim != 1 or la_r.shape != lo_r.shape:
            raise ValueError(
                f"lats and lons must be 1-D arrays of equal length, got shapes {la_r.shape} and "
                f"{lo_r.shape}."
            )
        if la_r.shape[0] <= 1:
            return np.empty(0, dtype=np.float64)
        gb = _active_geodesic_bundle()
        if gb.ell_leg_lengths is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_ll: FloatArray = gb.ell_leg_lengths(
                la_r,
                lo_r,
                buf,
                gb.parallel,
                gb.parallel_threshold,
                None if threads is None else int(threads),
            )
            return res_ll
        ell_p = make_geodesic_ellipsoid_params(self._a, self._f)
        return geodesic_leg_lengths_numpy(la_r, lo_r, threads=threads, ell=ell_p)

    @overload
    def geodesic_path_length(
        self,
        lats: ArrayInput,
        lons: ArrayInput | None = None,
        *,
        order: CoordOrder = "latlon",
        threads: int | None = None,
    ) -> float: ...

    @overload
    def geodesic_path_length(
        self,
        lats: Any,
        lons: Any = None,
        *,
        order: CoordOrder = "latlon",
        threads: int | None = None,
    ) -> Any: ...

    def geodesic_path_length(
        self,
        lats: Any,
        lons: Any = None,
        *,
        order: CoordOrder = "latlon",
        threads: int | None = None,
    ) -> Any:
        """Return the total geodesic length (m) of a polyline on this ellipsoid."""
        if self._is_wgs84:
            return _wgs84_geod_path_length(lats, lons, order=order, threads=threads)
        lats, lons = _unpack_polyline_coords(lats, lons, order=order)
        if is_foreign(lats) or is_foreign(lons):
            if threads is not None:
                raise ValueError("threads= is only supported for NumPy ndarray inputs.")
            return run(
                self.geodesic_path_length,
                partial(geodesic_path_length_array_api, a=self._a, f=self._f),
                lats,
                lons,
            )
        _check_threads(threads)
        la_r = _promote(lats)
        lo_r = _promote(lons)
        if la_r.ndim != 1 or lo_r.ndim != 1 or la_r.shape != lo_r.shape:
            raise ValueError(
                f"lats and lons must be 1-D arrays of equal length, got shapes {la_r.shape} and "
                f"{lo_r.shape}."
            )
        if la_r.shape[0] <= 1:
            return 0.0
        gb = _active_geodesic_bundle()
        if gb.ell_path_length is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            total_r = float(
                gb.ell_path_length(
                    la_r,
                    lo_r,
                    buf,
                    gb.parallel,
                    gb.parallel_threshold,
                    None if threads is None else int(threads),
                )
            )
            return 0.0 if total_r == 0.0 else total_r
        ell_p = make_geodesic_ellipsoid_params(self._a, self._f)
        return geodesic_path_length_numpy(la_r, lo_r, threads=threads, ell=ell_p)

    @overload
    def geodesic_intermediate(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        *,
        n_points: int | None = None,
        max_del_s: float | None = None,
        include_start: bool = True,
        include_end: bool = True,
    ) -> tuple[FloatArray, FloatArray]: ...

    @overload
    def geodesic_intermediate(
        self,
        lat1: Any,
        lon1: Any,
        lat2: Any,
        lon2: Any,
        *,
        n_points: int | None = None,
        max_del_s: float | None = None,
        include_start: bool = True,
        include_end: bool = True,
    ) -> tuple[Any, Any]: ...

    def geodesic_intermediate(
        self,
        lat1: Any,
        lon1: Any,
        lat2: Any,
        lon2: Any,
        *,
        n_points: int | None = None,
        max_del_s: float | None = None,
        include_start: bool = True,
        include_end: bool = True,
    ) -> tuple[Any, Any]:
        """Sample equally spaced points along the geodesic between two points on this ellipsoid."""
        if self._is_wgs84:
            return _wgs84_geod_intermediate(
                lat1,
                lon1,
                lat2,
                lon2,
                n_points=n_points,
                max_del_s=max_del_s,
                include_start=include_start,
                include_end=include_end,
            )
        if is_foreign(lat1) or is_foreign(lon1) or is_foreign(lat2) or is_foreign(lon2):
            if max_del_s is not None:
                raise TypeError(
                    "max_del_s= is not supported for Array API tensor inputs; pass n_points=."
                )
            if n_points is None:
                _check_intermediate_args(None, None)
                raise ValueError("n_points must be specified for Array API tensor inputs.")
            _check_intermediate_args(n_points, None)
            _check_intermediate_endpoints(n_points, include_start, include_end)
            check_scalars("geodesic_intermediate", lat1, lon1, lat2, lon2)
            found: tuple[Any, Any] = run(
                self.geodesic_intermediate,
                partial(geodesic_intermediate_array_api, a=self._a, f=self._f),
                lat1,
                lon1,
                lat2,
                lon2,
                n_points=n_points,
                include_start=include_start,
                include_end=include_end,
            )
            return found
        _check_intermediate_args(n_points, max_del_s)
        _check_intermediate_endpoints(n_points, include_start, include_end)
        if n_points == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        la1, lo1, la2, lo2 = float(lat1), float(lon1), float(lat2), float(lon2)
        if not (
            -90.0 <= la1 <= 90.0
            and -90.0 <= la2 <= 90.0
            and math.isfinite(lo1)
            and math.isfinite(lo2)
        ):
            k = 1 if n_points is None else int(n_points)
            return np.full(k, _NAN, dtype=np.float64), np.full(k, _NAN, dtype=np.float64)
        gb = _active_geodesic_bundle()
        if gb.ell_intermediate is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            res_int: tuple[FloatArray, FloatArray] = gb.ell_intermediate(
                la1,
                lo1,
                la2,
                lo2,
                buf,
                None if n_points is None else int(n_points),
                None if max_del_s is None else float(max_del_s),
                bool(include_start),
                bool(include_end),
            )
            return res_int
        ell_p = make_geodesic_ellipsoid_params(self._a, self._f)
        return geodesic_intermediate_numpy(
            la1,
            lo1,
            la2,
            lo2,
            n_points=None if n_points is None else int(n_points),
            max_del_s=None if max_del_s is None else float(max_del_s),
            include_start=bool(include_start),
            include_end=bool(include_end),
            ell=ell_p,
        )

    def _geodesic_polygon_single(
        self, lats: ArrayLike, lons: ArrayLike, *, is_poly: bool
    ) -> tuple[float, float]:
        la = _as_float64_masked_safe(lats)
        lo = _as_float64_masked_safe(lons)
        if la.ndim != 1 or lo.ndim != 1 or la.shape != lo.shape:
            raise ValueError(
                f"lats and lons must be 1-D arrays of equal length, got shapes {la.shape} and "
                f"{lo.shape}."
            )
        if la.shape[0] <= 1:
            return 0.0, 0.0
        gb = _active_geodesic_bundle()
        if gb.ell_polygon is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(gb.pack_ellipsoid_params)
            area_r, perim_r = gb.ell_polygon(la, lo, buf, is_poly)
            afr, pfr = float(area_r), float(perim_r)
            return (0.0 if afr == 0.0 else afr), (0.0 if pfr == 0.0 else pfr)
        if not bool(((la >= -90.0) & (la <= 90.0) & np.isfinite(lo)).all()):
            return _NAN, _NAN
        if is_poly:
            perim_p = float(self._get_geod().line_length(lo, la))
            return 0.0, (0.0 if perim_p == 0.0 else perim_p)
        area, perim = self._get_geod().polygon_area_perimeter(lo, la)
        af, pf = float(area), float(perim)
        return (0.0 if af == 0.0 else af), (0.0 if pf == 0.0 else pf)

    def geodesic_polygon_area_perimeter(
        self,
        lats: Any,
        lons: Any = None,
        *,
        polyline: bool = False,
        order: CoordOrder = "latlon",
        holes: Sequence[Any] | None = None,
    ) -> tuple[float, float]:
        """Return signed geodesic polygon `(area_m2, perimeter_m)` on this ellipsoid."""
        if self._is_wgs84:
            return _wgs84_geod_polygon(lats, lons, polyline=polyline, order=order, holes=holes)
        is_poly = bool(polyline)
        ext_la, ext_lo, hole_pairs = _unpack_polygon_and_holes(
            lats, lons, order=order, holes=holes, polyline=is_poly
        )
        return _combine_polygon_with_holes(
            ext_la,
            ext_lo,
            hole_pairs,
            lambda a, b: self._geodesic_polygon_single(a, b, is_poly=is_poly),
        )

    def _rhumb_polygon_single(
        self, lats: ArrayLike, lons: ArrayLike, *, is_poly: bool
    ) -> tuple[float, float]:
        la = _as_float64_masked_safe(lats)
        lo = _as_float64_masked_safe(lons)
        if la.ndim != 1 or lo.ndim != 1 or la.shape != lo.shape:
            raise ValueError(
                f"lats and lons must be 1-D arrays of equal length, got shapes {la.shape} and "
                f"{lo.shape}."
            )
        if la.shape[0] <= 1:
            return 0.0, 0.0
        bundle = _active_ellipsoid_bundle()
        if bundle.rhumb_polygon is not None:
            buf = self._nb_buf
            if buf is None:
                buf = self._get_nb_buf(bundle.pack_params)
            area_r, perim_r = bundle.rhumb_polygon(la, lo, buf, is_poly)
            afr, pfr = float(area_r), float(perim_r)
            return (0.0 if afr == 0.0 else afr), (0.0 if pfr == 0.0 else pfr)
        return rhumb_polygon_area_perimeter_ellipsoid_numpy(
            la,
            lo,
            a=self._a,
            f=self._f,
            rq=self._rq,
            c_chi_phi=self._c_chi_phi,
            c_mu_phi=self._c_mu_phi,
            polyline=is_poly,
        )

    def rhumb_polygon_area_perimeter(
        self,
        lats: Any,
        lons: Any = None,
        *,
        polyline: bool = False,
        order: CoordOrder = "latlon",
        holes: Sequence[Any] | None = None,
    ) -> tuple[float, float]:
        """Return signed rhumb polygon `(area_m2, perimeter_m)` on this ellipsoid.

        Uses Karney (2024b) exact `O(n^6)` Fourier rhumb-area integration with 106-bit
        compensated accumulation. Counter-clockwise vertex order yields positive area in
        `(-area0/2, area0/2]`. The polygon is closed implicitly unless `polyline=True`,
        in which case `(0.0, path_length_m)` is returned without closing the final edge.
        `M <= 1` returns `(0.0, 0.0)` and any domain-invalid vertex returns `(NaN, NaN)`.

        Examples
        --------
        >>> import dromic
        >>> area, perim = dromic.MARS.rhumb_polygon_area_perimeter(
        ...     [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]
        ... )
        >>> (round(area / 1e9, 3), round(perim, 1))
        (3.472, 235698.6)
        """
        if self._is_wgs84:
            fn = _WGS84_RHUMB_POLYGON
            if fn is None:
                import dromic

                fn = dromic.rhumb_polygon_area_perimeter
            res_w: tuple[float, float] = fn(lats, lons, polyline=polyline, order=order, holes=holes)
            return res_w
        is_poly = bool(polyline)
        ext_la, ext_lo, hole_pairs = _unpack_polygon_and_holes(
            lats, lons, order=order, holes=holes, polyline=is_poly
        )
        return _combine_polygon_with_holes(
            ext_la,
            ext_lo,
            hole_pairs,
            lambda a, b: self._rhumb_polygon_single(a, b, is_poly=is_poly),
        )

    # ------------------------------------------------------------------
    # Loxodrome-orthodrome (geodesic-rhumb) intersection methods
    # ------------------------------------------------------------------

    def geodesic_rhumb_intersect_scalar(
        self,
        lat_g: float,
        lon_g: float,
        azi_g: float,
        lat_r: float,
        lon_r: float,
        azi_r: float,
    ) -> tuple[float, float, float, float]:
        """Find closest intersection `(lat, lon, s_geod, s_rhumb)` of a geodesic and rhumb line."""
        return _geod_rhumb_intersect_scalar(
            lat_g,
            lon_g,
            azi_g,
            lat_r,
            lon_r,
            azi_r,
            ellipsoid=None if self._is_wgs84 else self,
        )

    @overload
    def geodesic_rhumb_intersect(
        self,
        lat_g: ScalarInput,
        lon_g: ScalarInput,
        azi_g: ScalarInput,
        lat_r: ScalarInput,
        lon_r: ScalarInput,
        azi_r: ScalarInput,
        *,
        threads: int | None = None,
    ) -> tuple[float, float, float, float]: ...

    @overload
    def geodesic_rhumb_intersect(
        self,
        lat_g: ArrayInput,
        lon_g: ArrayLike,
        azi_g: ArrayLike,
        lat_r: ArrayLike,
        lon_r: ArrayLike,
        azi_r: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayInput,
        azi_g: ArrayLike,
        lat_r: ArrayLike,
        lon_r: ArrayLike,
        azi_r: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayLike,
        azi_g: ArrayInput,
        lat_r: ArrayLike,
        lon_r: ArrayLike,
        azi_r: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayLike,
        azi_g: ArrayLike,
        lat_r: ArrayInput,
        lon_r: ArrayLike,
        azi_r: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayLike,
        azi_g: ArrayLike,
        lat_r: ArrayLike,
        lon_r: ArrayInput,
        azi_r: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayLike,
        azi_g: ArrayLike,
        lat_r: ArrayLike,
        lon_r: ArrayLike,
        azi_r: ArrayInput,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayLike,
        azi_g: ArrayLike,
        lat_r: ArrayLike,
        lon_r: ArrayLike,
        azi_r: ArrayLike,
        *,
        threads: int | None = None,
    ) -> (
        tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]
    ): ...

    def geodesic_rhumb_intersect(
        self,
        lat_g: Any,
        lon_g: Any,
        azi_g: Any,
        lat_r: Any,
        lon_r: Any,
        azi_r: Any,
        *,
        threads: int | None = None,
    ) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Find closest intersection `(lat, lon, s_geod, s_rhumb)` on this ellipsoid."""
        res: (
            tuple[float, float, float, float]
            | tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        ) = _geod_rhumb_intersect(
            lat_g,
            lon_g,
            azi_g,
            lat_r,
            lon_r,
            azi_r,
            ellipsoid=None if self._is_wgs84 else self,
            threads=threads,
        )
        return res

    def geodesic_rhumb_intersect_next_scalar(
        self,
        lat_g: float,
        lon_g: float,
        azi_g: float,
        lat_r: float,
        lon_r: float,
        azi_r: float,
        s_geod_min: float = 0.0,
    ) -> tuple[float, float, float, float]:
        """Find next forward geodesic-rhumb intersection with `s_geod >= s_geod_min`."""
        return _geod_rhumb_intersect_next_scalar(
            lat_g,
            lon_g,
            azi_g,
            lat_r,
            lon_r,
            azi_r,
            s_geod_min,
            ellipsoid=None if self._is_wgs84 else self,
        )

    @overload
    def geodesic_rhumb_intersect_next(
        self,
        lat_g: ScalarInput,
        lon_g: ScalarInput,
        azi_g: ScalarInput,
        lat_r: ScalarInput,
        lon_r: ScalarInput,
        azi_r: ScalarInput,
        s_geod_min: ScalarInput = ...,
        *,
        threads: int | None = None,
    ) -> tuple[float, float, float, float]: ...

    @overload
    def geodesic_rhumb_intersect_next(
        self,
        lat_g: ArrayInput,
        lon_g: ArrayLike,
        azi_g: ArrayLike,
        lat_r: ArrayLike,
        lon_r: ArrayLike,
        azi_r: ArrayLike,
        s_geod_min: ArrayLike = ...,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect_next(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayInput,
        azi_g: ArrayLike,
        lat_r: ArrayLike,
        lon_r: ArrayLike,
        azi_r: ArrayLike,
        s_geod_min: ArrayLike = ...,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect_next(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayLike,
        azi_g: ArrayInput,
        lat_r: ArrayLike,
        lon_r: ArrayLike,
        azi_r: ArrayLike,
        s_geod_min: ArrayLike = ...,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect_next(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayLike,
        azi_g: ArrayLike,
        lat_r: ArrayInput,
        lon_r: ArrayLike,
        azi_r: ArrayLike,
        s_geod_min: ArrayLike = ...,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect_next(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayLike,
        azi_g: ArrayLike,
        lat_r: ArrayLike,
        lon_r: ArrayInput,
        azi_r: ArrayLike,
        s_geod_min: ArrayLike = ...,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect_next(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayLike,
        azi_g: ArrayLike,
        lat_r: ArrayLike,
        lon_r: ArrayLike,
        azi_r: ArrayInput,
        s_geod_min: ArrayLike = ...,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect_next(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayLike,
        azi_g: ArrayLike,
        lat_r: ArrayLike,
        lon_r: ArrayLike,
        azi_r: ArrayLike,
        s_geod_min: ArrayInput,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_intersect_next(
        self,
        lat_g: ArrayLike,
        lon_g: ArrayLike,
        azi_g: ArrayLike,
        lat_r: ArrayLike,
        lon_r: ArrayLike,
        azi_r: ArrayLike,
        s_geod_min: ArrayLike = ...,
        *,
        threads: int | None = None,
    ) -> (
        tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]
    ): ...

    def geodesic_rhumb_intersect_next(
        self,
        lat_g: Any,
        lon_g: Any,
        azi_g: Any,
        lat_r: Any,
        lon_r: Any,
        azi_r: Any,
        s_geod_min: Any = 0.0,
        *,
        threads: int | None = None,
    ) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Find next forward geodesic-rhumb intersection with `s_geod >= s_geod_min`."""
        res: (
            tuple[float, float, float, float]
            | tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        ) = _geod_rhumb_intersect_next(
            lat_g,
            lon_g,
            azi_g,
            lat_r,
            lon_r,
            azi_r,
            s_geod_min,
            ellipsoid=None if self._is_wgs84 else self,
            threads=threads,
        )
        return res

    def geodesic_rhumb_intersections_within(
        self,
        lat_g: float,
        lon_g: float,
        azi_g: float,
        lat_r: float,
        lon_r: float,
        azi_r: float,
        s_geod_max: float,
        *,
        s_geod_min: float = 0.0,
        s_rhumb_max: float | None = None,
        max_hits: int = 1024,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Enumerate geodesic-rhumb crossings in `[s_geod_min, s_geod_max]` on this ellipsoid."""
        return _geod_rhumb_intersections_within(
            lat_g,
            lon_g,
            azi_g,
            lat_r,
            lon_r,
            azi_r,
            s_geod_max,
            s_geod_min=s_geod_min,
            s_rhumb_max=s_rhumb_max,
            max_hits=max_hits,
            ellipsoid=None if self._is_wgs84 else self,
        )

    def geodesic_rhumb_segment_intersect_scalar(
        self,
        lat_g1: float,
        lon_g1: float,
        lat_g2: float,
        lon_g2: float,
        lat_r1: float,
        lon_r1: float,
        lat_r2: float,
        lon_r2: float,
    ) -> tuple[float, float, float, float]:
        """Find first intersection `(lat, lon, s_geod, s_rhumb)` of finite geodesic & rhumb."""
        return _geod_rhumb_segment_intersect_scalar(
            lat_g1,
            lon_g1,
            lat_g2,
            lon_g2,
            lat_r1,
            lon_r1,
            lat_r2,
            lon_r2,
            ellipsoid=None if self._is_wgs84 else self,
        )

    @overload
    def geodesic_rhumb_segment_intersect(
        self,
        lat_g1: ScalarInput,
        lon_g1: ScalarInput,
        lat_g2: ScalarInput,
        lon_g2: ScalarInput,
        lat_r1: ScalarInput,
        lon_r1: ScalarInput,
        lat_r2: ScalarInput,
        lon_r2: ScalarInput,
        *,
        threads: int | None = None,
    ) -> tuple[float, float, float, float]: ...

    @overload
    def geodesic_rhumb_segment_intersect(
        self,
        lat_g1: ArrayInput,
        lon_g1: ArrayLike,
        lat_g2: ArrayLike,
        lon_g2: ArrayLike,
        lat_r1: ArrayLike,
        lon_r1: ArrayLike,
        lat_r2: ArrayLike,
        lon_r2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_segment_intersect(
        self,
        lat_g1: ArrayLike,
        lon_g1: ArrayInput,
        lat_g2: ArrayLike,
        lon_g2: ArrayLike,
        lat_r1: ArrayLike,
        lon_r1: ArrayLike,
        lat_r2: ArrayLike,
        lon_r2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_segment_intersect(
        self,
        lat_g1: ArrayLike,
        lon_g1: ArrayLike,
        lat_g2: ArrayInput,
        lon_g2: ArrayLike,
        lat_r1: ArrayLike,
        lon_r1: ArrayLike,
        lat_r2: ArrayLike,
        lon_r2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_segment_intersect(
        self,
        lat_g1: ArrayLike,
        lon_g1: ArrayLike,
        lat_g2: ArrayLike,
        lon_g2: ArrayInput,
        lat_r1: ArrayLike,
        lon_r1: ArrayLike,
        lat_r2: ArrayLike,
        lon_r2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_segment_intersect(
        self,
        lat_g1: ArrayLike,
        lon_g1: ArrayLike,
        lat_g2: ArrayLike,
        lon_g2: ArrayLike,
        lat_r1: ArrayInput,
        lon_r1: ArrayLike,
        lat_r2: ArrayLike,
        lon_r2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_segment_intersect(
        self,
        lat_g1: ArrayLike,
        lon_g1: ArrayLike,
        lat_g2: ArrayLike,
        lon_g2: ArrayLike,
        lat_r1: ArrayLike,
        lon_r1: ArrayInput,
        lat_r2: ArrayLike,
        lon_r2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_segment_intersect(
        self,
        lat_g1: ArrayLike,
        lon_g1: ArrayLike,
        lat_g2: ArrayLike,
        lon_g2: ArrayLike,
        lat_r1: ArrayLike,
        lon_r1: ArrayLike,
        lat_r2: ArrayInput,
        lon_r2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_segment_intersect(
        self,
        lat_g1: ArrayLike,
        lon_g1: ArrayLike,
        lat_g2: ArrayLike,
        lon_g2: ArrayLike,
        lat_r1: ArrayLike,
        lon_r1: ArrayLike,
        lat_r2: ArrayLike,
        lon_r2: ArrayInput,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def geodesic_rhumb_segment_intersect(
        self,
        lat_g1: ArrayLike,
        lon_g1: ArrayLike,
        lat_g2: ArrayLike,
        lon_g2: ArrayLike,
        lat_r1: ArrayLike,
        lon_r1: ArrayLike,
        lat_r2: ArrayLike,
        lon_r2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> (
        tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]
    ): ...

    def geodesic_rhumb_segment_intersect(
        self,
        lat_g1: Any,
        lon_g1: Any,
        lat_g2: Any,
        lon_g2: Any,
        lat_r1: Any,
        lon_r1: Any,
        lat_r2: Any,
        lon_r2: Any,
        *,
        threads: int | None = None,
    ) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Find first intersection `(lat, lon, s_geod, s_rhumb)` of finite geodesic & rhumb."""
        res: (
            tuple[float, float, float, float]
            | tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        ) = _geod_rhumb_segment_intersect(
            lat_g1,
            lon_g1,
            lat_g2,
            lon_g2,
            lat_r1,
            lon_r1,
            lat_r2,
            lon_r2,
            ellipsoid=None if self._is_wgs84 else self,
            threads=threads,
        )
        return res

    def geodesic_rhumb_segment_intersections(
        self,
        lat_g1: float,
        lon_g1: float,
        lat_g2: float,
        lon_g2: float,
        lat_r1: float,
        lon_r1: float,
        lat_r2: float,
        lon_r2: float,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Return ALL intersections of finite geodesic and rhumb segments on this ellipsoid."""
        return _geod_rhumb_segment_intersections(
            lat_g1,
            lon_g1,
            lat_g2,
            lon_g2,
            lat_r1,
            lon_r1,
            lat_r2,
            lon_r2,
            ellipsoid=None if self._is_wgs84 else self,
        )

    # ------------------------------------------------------------------
    # Rhumb-rhumb (loxodrome-loxodrome) intersection methods
    # ------------------------------------------------------------------

    def rhumb_intersect_scalar(
        self,
        lat1: float,
        lon1: float,
        azi1: float,
        lat2: float,
        lon2: float,
        azi2: float,
    ) -> tuple[float, float, float, float]:
        """Find closest intersection `(lat, lon, s1, s2)` of two unbounded rhumb lines."""
        return _rhumb_intersect_scalar(
            lat1,
            lon1,
            azi1,
            lat2,
            lon2,
            azi2,
            ellipsoid=None if self._is_wgs84 else self,
        )

    @overload
    def rhumb_intersect(
        self,
        lat1: ScalarInput,
        lon1: ScalarInput,
        azi1: ScalarInput,
        lat2: ScalarInput,
        lon2: ScalarInput,
        azi2: ScalarInput,
        *,
        threads: int | None = None,
    ) -> tuple[float, float, float, float]: ...

    @overload
    def rhumb_intersect(
        self,
        lat1: ArrayInput,
        lon1: ArrayLike,
        azi1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        azi2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayInput,
        azi1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        azi2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        azi1: ArrayInput,
        lat2: ArrayLike,
        lon2: ArrayLike,
        azi2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        azi1: ArrayLike,
        lat2: ArrayInput,
        lon2: ArrayLike,
        azi2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        azi1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayInput,
        azi2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        azi1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        azi2: ArrayInput,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        azi1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        azi2: ArrayLike,
        *,
        threads: int | None = None,
    ) -> (
        tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]
    ): ...

    def rhumb_intersect(
        self,
        lat1: Any,
        lon1: Any,
        azi1: Any,
        lat2: Any,
        lon2: Any,
        azi2: Any,
        *,
        threads: int | None = None,
    ) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Find closest intersection `(lat, lon, s1, s2)` of unbounded rhumb lines."""
        res: (
            tuple[float, float, float, float]
            | tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        ) = _rhumb_intersect(
            lat1,
            lon1,
            azi1,
            lat2,
            lon2,
            azi2,
            ellipsoid=None if self._is_wgs84 else self,
            threads=threads,
        )
        return res

    def rhumb_segment_intersect_scalar(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        lat3: float,
        lon3: float,
        lat4: float,
        lon4: float,
    ) -> tuple[float, float, float, float]:
        """Find first intersection `(lat, lon, s1, s2)` of two finite rhumb segments."""
        return _rhumb_segment_intersect_scalar(
            lat1,
            lon1,
            lat2,
            lon2,
            lat3,
            lon3,
            lat4,
            lon4,
            ellipsoid=None if self._is_wgs84 else self,
        )

    @overload
    def rhumb_segment_intersect(
        self,
        lat1: ScalarInput,
        lon1: ScalarInput,
        lat2: ScalarInput,
        lon2: ScalarInput,
        lat3: ScalarInput,
        lon3: ScalarInput,
        lat4: ScalarInput,
        lon4: ScalarInput,
        *,
        threads: int | None = None,
    ) -> tuple[float, float, float, float]: ...

    @overload
    def rhumb_segment_intersect(
        self,
        lat1: ArrayInput,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        lat3: ArrayLike,
        lon3: ArrayLike,
        lat4: ArrayLike,
        lon4: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_segment_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayInput,
        lat2: ArrayLike,
        lon2: ArrayLike,
        lat3: ArrayLike,
        lon3: ArrayLike,
        lat4: ArrayLike,
        lon4: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_segment_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayInput,
        lon2: ArrayLike,
        lat3: ArrayLike,
        lon3: ArrayLike,
        lat4: ArrayLike,
        lon4: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_segment_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayInput,
        lat3: ArrayLike,
        lon3: ArrayLike,
        lat4: ArrayLike,
        lon4: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_segment_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        lat3: ArrayInput,
        lon3: ArrayLike,
        lat4: ArrayLike,
        lon4: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_segment_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        lat3: ArrayLike,
        lon3: ArrayInput,
        lat4: ArrayLike,
        lon4: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_segment_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        lat3: ArrayLike,
        lon3: ArrayLike,
        lat4: ArrayInput,
        lon4: ArrayLike,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_segment_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        lat3: ArrayLike,
        lon3: ArrayLike,
        lat4: ArrayLike,
        lon4: ArrayInput,
        *,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]: ...

    @overload
    def rhumb_segment_intersect(
        self,
        lat1: ArrayLike,
        lon1: ArrayLike,
        lat2: ArrayLike,
        lon2: ArrayLike,
        lat3: ArrayLike,
        lon3: ArrayLike,
        lat4: ArrayLike,
        lon4: ArrayLike,
        *,
        threads: int | None = None,
    ) -> (
        tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]
    ): ...

    def rhumb_segment_intersect(
        self,
        lat1: Any,
        lon1: Any,
        lat2: Any,
        lon2: Any,
        lat3: Any,
        lon3: Any,
        lat4: Any,
        lon4: Any,
        *,
        threads: int | None = None,
    ) -> tuple[float, float, float, float] | tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Find first intersection `(lat, lon, s1, s2)` of two finite rhumb segments."""
        res: (
            tuple[float, float, float, float]
            | tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        ) = _rhumb_segment_intersect(
            lat1,
            lon1,
            lat2,
            lon2,
            lat3,
            lon3,
            lat4,
            lon4,
            ellipsoid=None if self._is_wgs84 else self,
            threads=threads,
        )
        return res

    def rhumb_segment_intersections(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        lat3: float,
        lon3: float,
        lat4: float,
        lon4: float,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Return ALL intersections of two finite rhumb segments on this ellipsoid."""
        return _rhumb_segment_intersections(
            lat1,
            lon1,
            lat2,
            lon2,
            lat3,
            lon3,
            lat4,
            lon4,
            ellipsoid=None if self._is_wgs84 else self,
        )

    # ------------------------------------------------------------------
    # 3-D Geodetic Cartesian, Line-of-Sight, Ray & Horizon Methods
    # ------------------------------------------------------------------

    def geodetic_to_ecef_scalar(
        self, lat: float, lon: float, h: float = 0.0
    ) -> tuple[float, float, float]:
        """Convert scalar geodetic `(lat_deg, lon_deg, h_m)` to ECEF `(x, y, z)` meters."""
        from dromic._cartesian import ellipsoid_geodetic_to_ecef_scalar

        return ellipsoid_geodetic_to_ecef_scalar(self, lat, lon, h)

    def geodetic_to_ecef(
        self,
        lat: Any,
        lon: Any,
        h: Any = 0.0,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[Any, Any, Any]:
        """Convert geodetic `(lat_deg, lon_deg, h_m)` to ECEF `(x, y, z)` meters."""
        from dromic._cartesian import ellipsoid_geodetic_to_ecef

        return ellipsoid_geodetic_to_ecef(self, lat, lon, h, out=out, threads=threads)

    def ecef_to_geodetic_scalar(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """Convert scalar ECEF `(x, y, z)` meters to geodetic `(lat_deg, lon_deg, h_m)`."""
        from dromic._cartesian import ellipsoid_ecef_to_geodetic_scalar

        return ellipsoid_ecef_to_geodetic_scalar(self, x, y, z)

    def ecef_to_geodetic(
        self,
        x: Any,
        y: Any,
        z: Any,
        *,
        out: tuple[FloatArray, FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[Any, Any, Any]:
        """Convert ECEF `(x, y, z)` meters to geodetic `(lat_deg, lon_deg, h_m)`."""
        from dromic._cartesian import ellipsoid_ecef_to_geodetic

        return ellipsoid_ecef_to_geodetic(self, x, y, z, out=out, threads=threads)

    def geodetic_line_of_sight_scalar(
        self, lat1: float, lon1: float, h1: float, lat2: float, lon2: float, h2: float
    ) -> tuple[bool, float, float]:
        """Test exact line-of-sight returning `(visible, clearance_m, slant_range_m)`."""
        from dromic._cartesian import ellipsoid_geodetic_line_of_sight_scalar

        return ellipsoid_geodetic_line_of_sight_scalar(self, lat1, lon1, h1, lat2, lon2, h2)

    def ray_ellipsoid_intersect_scalar(
        self, lat0: float, lon0: float, h0: float, azi: float, elev: float
    ) -> tuple[float, float, float]:
        """Compute first pierce point `(lat_deg, lon_deg, slant_range_m)` of a 3-D ray."""
        from dromic._cartesian import ellipsoid_ray_ellipsoid_intersect_scalar

        return ellipsoid_ray_ellipsoid_intersect_scalar(self, lat0, lon0, h0, azi, elev)

    def geodetic_horizon_scalar(
        self, lat: float, lon: float, h: float, azi: float = 0.0
    ) -> tuple[float, float, float]:
        """Compute exact geometric horizon `(slant_range_m, ground_dist_m, dip_deg)`."""
        from dromic._cartesian import ellipsoid_geodetic_horizon_scalar

        return ellipsoid_geodetic_horizon_scalar(self, lat, lon, h, azi)


def _unpickle_ellipsoid(a: float, f: float, name: str) -> Ellipsoid:
    return Ellipsoid(a, f, name=name)


# Standard geodetic, aviation, and planetary ellipsoid presets (zero pyproj import at import time)
WGS84: Ellipsoid = Ellipsoid.from_inv_f(6378137.0, 298.257223563, name="WGS84")
_set_ellipsoid_cls(Ellipsoid, WGS84)
GRS80: Ellipsoid = Ellipsoid.from_inv_f(6378137.0, 298.257222101, name="GRS80")
NAD83: Ellipsoid = Ellipsoid.from_inv_f(6378137.0, 298.257222101, name="NAD83")
CLARKE1866: Ellipsoid = Ellipsoid(6378206.4, 1.0 - 6356583.8 / 6378206.4, name="CLARKE1866")
FAI_SPHERE: Ellipsoid = Ellipsoid(6371000.0, 0.0, name="FAI_SPHERE")
MARS: Ellipsoid = Ellipsoid(3396190.0, (3396190.0 - 3376200.0) / 3396190.0, name="MARS")
MOON: Ellipsoid = Ellipsoid(1737400.0, 0.0, name="MOON")

__all__ = [
    "CLARKE1866",
    "FAI_SPHERE",
    "GRS80",
    "MARS",
    "MOON",
    "NAD83",
    "WGS84",
    "Ellipsoid",
]
