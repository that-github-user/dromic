"""Stateful precomputed WGS84 routing primitives: RhumbLine, GeodesicLine, RhumbPoint.

Ported in part from GeographicLib v2.4 (MIT License, Copyright (c) 2008-2024 Charles Karney):
- `src/Rhumb.cpp`: `RhumbLine::GenPosition` and `Rhumb::GenInverse`.
- `src/AuxLatitude.cpp`, `src/DAuxLatitude.cpp`: 6th-order auxiliary latitude series
  and 2x2 matrix divided-difference Clenshaw summation.

Geodesic operations in `GeodesicLine` dispatch to `pyproj.Geod` (Karney's C solver in
PROJ) by default, or to the native Rust Karney `GeodLineState` solver in `dromic-rs`
(zero `pyproj` import) when `geodesic_backend="rust"` is active.
"""

from __future__ import annotations

import math
import operator
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, SupportsIndex, overload

import numpy as np
from numpy.typing import NDArray

from dromic._constants import (
    C_CHI_MU,
    C_CHI_PHI,
    C_MU_PHI,
    C_PHI_MU,
    WGS84_A,
    WGS84_E2,
    WGS84_RQ,
)
from dromic._geodesic import (
    _active_geodesic_bundle,
    _as_vertex_arrays,
    _check_out_tuple,
    _dealias_inputs,
    _ensure_pyproj_state,
    _flat,
    _get_wgs84,
    _latlon_to_ecef,
    _point_to_chord_dists,
    _polyline_ecef_sagitta_bounds,
    _validate_ellipsoid,
    _vertex_valid,
    _wrap_lon180_geod_inplace,
    geodesic_direct,
    geodesic_distance,
    geodesic_inverse_scalar,
    get_geodesic_threads,
)
from dromic._math import (
    _as_float64_masked_safe,
    _rem360_ieee_noerr,
    _sincosd_lat_scalar,
    _sincosd_scalar,
    _wrap_lon180_noerr,
    wrap_lon180_scalar,
)
from dromic._pool import run_in_pool, run_in_ranges
from dromic._rhumb_foot import (
    RhumbLeg,
    distances_from_rhumb_leg_arrays,
    distances_from_rhumb_segments,
)
from dromic._rhumb_foot import distances_from_rhumb_leg as _rhumb_cross_track_from_line
from dromic._rhumb_numpy import (
    _atan2d_wrap360_inplace,
    _check_rhumb_threads,
    _effective_rhumb_workers,
    _precompute_rhumb_vertices_numpy,
    _validate_out1,
    _validate_out2,
    _WorkspaceLease,
    rhumb_cdist_numpy,
    rhumb_leg_lengths_numpy,
)
from dromic._rhumb_scalar import rhumb_inverse_scalar_math
from dromic._types import ArrayInput, ArrayLike, FloatArray, ScalarInput

if TYPE_CHECKING:
    from dromic._ellipsoid import Ellipsoid


class _LinesGeodState(NamedTuple):
    """Immutable lazily-initialized `pyproj.Geod` handle bundle for `_lines`."""

    fwd: Callable[..., Any]
    inv: Callable[..., Any]
    fwd_intermediate: Callable[..., Any]
    azis_discard_flag: Any


_LINES_GEOD_LOCK = threading.Lock()
_LINES_GEOD_STATE: _LinesGeodState | None = None


def _ensure_lines_geod() -> _LinesGeodState:
    """Lazily bind `pyproj.Geod` methods atomically under lock on first geodesic call."""
    global _LINES_GEOD_STATE
    st = _LINES_GEOD_STATE
    if st is not None:
        return st
    with _LINES_GEOD_LOCK:
        st = _LINES_GEOD_STATE
        if st is None:
            pyproj_st = _ensure_pyproj_state()
            from pyproj.enums import GeodIntermediateFlag

            st = _LinesGeodState(
                fwd=pyproj_st.fwd,
                inv=pyproj_st.inv,
                fwd_intermediate=pyproj_st.geod.fwd_intermediate,
                azis_discard_flag=GeodIntermediateFlag.AZIS_DISCARD,
            )
            _LINES_GEOD_STATE = st
    return st


_isfinite = math.isfinite
_sin = math.sin
_cos = math.cos
_tan = math.tan
_atan2 = math.atan2
_asinh = math.asinh
_sqrt = math.sqrt
_copysign = math.copysign
_remainder = math.remainder
_um_min: Callable[..., Any] = np.minimum.reduce
_um_max: Callable[..., Any] = np.maximum.reduce

_PI: float = math.pi
_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi
_POLE_EPS: float = 4.0 * float(np.finfo(np.float64).eps)
_NAN: float = math.nan
_NDARRAY = np.ndarray
_F64_DTYPE: np.dtype[np.float64] = np.dtype(np.float64)
_F32_DTYPE: np.dtype[np.float32] = np.dtype(np.float32)
_SCALAR_TYPES = (int, float, np.floating, np.integer)


class _LinesBundle(NamedTuple):
    """Atomic immutable snapshot of optional accelerated kernels for line/point/table primitives."""

    line_scalar: Any
    line_array: Any
    pt_inv: Any
    pt_dist: Any
    pt_azi: Any
    table_build: Any
    table_dist_edges: Any
    table_inv_edges: Any
    table_azi_edges: Any
    table_dist_1tok: Any
    table_inv_1tok: Any
    parallel: bool
    parallel_threshold: int
    table_azi_1tok: Any = None
    table_pdist: Any = None
    table_build_ecef: Any = None
    table_ecef_dist_sq: Any = None
    table_within_radius_cands: Any = None
    table_cdist: Any = None
    table_within_radius_rhumb: Any = None
    table_nearest_k_rhumb: Any = None
    rhumb_nearest_on_path: Any = None
    inv_batch: Any = None
    dir_batch: Any = None
    accepts_threads: bool = False
    inv_scalar: Any = None
    pack_line: Any = None
    rhumb_xtd_scalar: Any = None
    rhumb_xtd_batch: Any = None
    rhumb_nearest_on_path_full_scalar: Any = None
    rhumb_nearest_on_path_full: Any = None
    table_build_ecef_index: Any = None


_EMPTY_LINES_BUNDLE: _LinesBundle = _LinesBundle(
    None, None, None, None, None, None, None, None, None, None, None, True, 2048
)
_LINES_BUNDLE: _LinesBundle = _EMPTY_LINES_BUNDLE
_LinesCtxGetter = Callable[[], _LinesBundle]

# Optional `with rhumb_backend(...)` context getter; None => read `_LINES_BUNDLE` directly
_LINES_CTX_GETTER: _LinesCtxGetter | None = None
_LINES_DISPATCH_LOCK = threading.Lock()
_LINES_DISPATCH: tuple[_LinesBundle, _LinesCtxGetter | None] = (_EMPTY_LINES_BUNDLE, None)


def _set_lines_bundle(bundle: _LinesBundle) -> None:
    """Atomically swap the process-wide accelerated kernel snapshot for `_lines`."""
    global _LINES_BUNDLE, _LINES_DISPATCH
    with _LINES_DISPATCH_LOCK:
        _LINES_BUNDLE = bundle
        _LINES_DISPATCH = (bundle, _LINES_CTX_GETTER)


def _set_lines_context_getter(getter: _LinesCtxGetter | None) -> None:
    """Install (or clear with `None`) the active-context `_LinesBundle` getter."""
    global _LINES_CTX_GETTER, _LINES_DISPATCH
    with _LINES_DISPATCH_LOCK:
        _LINES_CTX_GETTER = getter
        _LINES_DISPATCH = (_LINES_BUNDLE, getter)


def _active_lines_bundle() -> _LinesBundle:
    """Return the active `_LinesBundle` via a single atomic snapshot read."""
    bundle, getter = _LINES_DISPATCH
    return bundle if getter is None else getter()


# Unpacked 6th-order WGS84 auxiliary latitude Clenshaw coefficients
_CP1, _CP2, _CP3, _CP4, _CP5, _CP6 = (float(c) for c in C_CHI_PHI)
_CP4_M_6: float = _CP4 - _CP6

_MP1, _MP2, _MP3, _MP4, _MP5, _MP6 = (float(c) for c in C_MU_PHI)
_MP4_M_6: float = _MP4 - _MP6

_PM1, _PM2, _PM3, _PM4, _PM5, _PM6 = (float(c) for c in C_PHI_MU)
_PM4_M_6: float = _PM4 - _PM6

_CM1, _CM2, _CM3, _CM4, _CM5, _CM6 = (float(c) for c in C_CHI_MU)
_CM4_M_6: float = _CM4 - _CM6

_A: float = float(WGS84_A)
_E2: float = float(WGS84_E2)
_ONE_M_E2: float = 1.0 - _E2
_RQ: float = float(WGS84_RQ)

_RHUMB_LINE_SMALL_N: int = 48
_RHUMB_LINE_SAMPLE_SMALL_N: int = 64
_RHUMB_LINE_CHUNK: int = 2_048
_TABLE_CHUNK: int = 16_384
_TABLE_CDIST_SOA_THRESHOLD: int = 250_000
_PREFILTER_SLACK_M: float = 1e-5


def _validate_n_points(n_points: SupportsIndex) -> int:
    """Coerce `n_points` to a non-negative `int`, rejecting `bool` and negatives."""
    if isinstance(n_points, bool):
        raise ValueError(f"n_points must be a non-negative int, got {n_points!r}")
    n = operator.index(n_points)
    if n < 0:
        raise ValueError(f"n_points must be >= 0, got {n}")
    return n


# ---------------------------------------------------------------------------
# Pure-Python `math` scalar helpers (bound from canonical implementations in `_math`)
# ---------------------------------------------------------------------------

_wrap_lon180_f = wrap_lon180_scalar
_sincosd_lat_f = _sincosd_lat_scalar
_sincosd_f = _sincosd_scalar


def _ang_diff_point_slow(rem_neg_lon1: float, rem_lon2: float, lo1: float, lo2: float) -> float:
    """Shared Dekker TwoSum `ang_diff` fallback for `RhumbPoint` (returns radians)."""
    s = rem_neg_lon1 + rem_lon2
    v = s - rem_neg_lon1
    t = (rem_neg_lon1 - (s - v)) + (rem_lon2 - v)
    if s > 180.0:
        r = s - 360.0
    elif s < -180.0:
        r = s + 360.0
    else:
        r = s
    d = r + t
    v2 = d - r
    t2 = (r - (d - v2)) + (t - v2)
    if d == 0.0 or d == 180.0 or d == -180.0:
        sign_src = -t2 if t2 != 0.0 else (lo2 - lo1)
        d = _copysign(d, sign_src)
    return (d + t2) * _DEG2RAD


def _convert_aux_mp(y: float, x: float) -> tuple[float, float]:
    u = 2.0 * (x - y) * (x + y)
    b5 = u * _MP6 + _MP5
    b4 = u * b5 + _MP4_M_6
    b3 = u * b4 - b5 + _MP3
    b2 = u * b3 - b4 + _MP2
    b1 = u * b2 - b3 + _MP1
    d = (2.0 * x * y) * b1
    d2 = d * d
    sd = d * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    cd = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return y * cd + x * sd, x * cd - y * sd


def _convert_aux_cos_cm(y: float, x: float) -> float:
    u = 2.0 * (x - y) * (x + y)
    b5 = u * _CM6 + _CM5
    b4 = u * b5 + _CM4_M_6
    b3 = u * b4 - b5 + _CM3
    b2 = u * b3 - b4 + _CM2
    b1 = u * b2 - b3 + _CM1
    d = (2.0 * x * y) * b1
    d2 = d * d
    sd = d * (1.0 - d2 * (1.0 / 6.0 - d2 * (1.0 / 120.0)))
    cd = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0))
    return x * cd - y * sd


# ---------------------------------------------------------------------------
# Scoped vectorized helpers for RhumbLine (immediate temp array release)
# ---------------------------------------------------------------------------


def _vec_mu2_to_lat2_xc2(
    y_mu2: FloatArray, x_mu2: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute `(lat2_raw, cos_chi2, u2)` in a tight scope so intermediates free immediately."""
    u2 = 2.0 * (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
    s2 = 2.0 * x_mu2 * y_mu2

    b5 = u2 * _PM6 + _PM5
    b4 = u2 * b5 + _PM4_M_6
    b3 = u2 * b4 - b5 + _PM3
    b2 = u2 * b3 - b4 + _PM2
    b1 = u2 * b2 - b3 + _PM1
    dp = s2 * b1
    dp2 = dp * dp
    sdp = dp * (1.0 - dp2 * (1.0 / 6.0 - dp2 * (1.0 / 120.0)))
    cdp = 1.0 - dp2 * (0.5 - dp2 * (1.0 / 24.0))
    y_phi2 = y_mu2 * cdp + x_mu2 * sdp
    x_phi2 = x_mu2 * cdp - y_mu2 * sdp

    ay = np.abs(y_phi2)
    ax = np.abs(x_phi2)
    swap = ay > ax
    num = np.where(swap, ax, ay)
    den = np.where(swap, ay, ax)
    ang = np.arctan2(num, den) * _RAD2DEG
    x_neg = x_phi2 < 0.0
    pos_y = np.where(
        swap,
        np.where(x_neg, 90.0 + ang, 90.0 - ang),
        np.where(x_neg, 180.0 - ang, ang),
    )
    lat2 = np.where(y_phi2 < 0.0, -pos_y, pos_y)

    b5 = u2 * _CM6 + _CM5
    b4 = u2 * b5 + _CM4_M_6
    b3 = u2 * b4 - b5 + _CM3
    b2 = u2 * b3 - b4 + _CM2
    b1 = u2 * b2 - b3 + _CM1
    dc = s2 * b1
    dc2 = dc * dc
    sdc = dc * (1.0 - dc2 * (1.0 / 6.0 - dc2 * (1.0 / 120.0)))
    cdc = 1.0 - dc2 * (0.5 - dc2 * (1.0 / 24.0))
    xc2 = x_mu2 * cdc - y_mu2 * sdc
    return lat2, xc2, u2


def _vec_dclenshaw_cm(
    y_mu1: float,
    x_mu1: float,
    cos2mu1: float,
    xymu1: float,
    y_mu2: FloatArray,
    x_mu2: FloatArray,
    u2: FloatArray,
    safe_mu12: FloatArray,
) -> FloatArray:
    """Compute divided-difference `C_CHI_MU` sum in a tight scope."""
    d2 = safe_mu12 * safe_mu12
    small = np.abs(safe_mu12) < 0.05
    if bool(small.any()):
        d_safe = np.where(small, 1.0, safe_mu12)
        dsinc_s = 1.0 - (d2 * (1.0 / 6.0)) * (1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0)))
        dsinc = np.where(small, dsinc_s, (y_mu2 * x_mu1 - y_mu1 * x_mu2) / d_safe)
    else:
        dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / safe_mu12

    sin_sum = y_mu1 * x_mu2 + x_mu1 * y_mu2
    cos_sum = x_mu1 * x_mu2 - y_mu1 * y_mu2
    x_bar = cos2mu1 + 0.5 * u2
    dx = -4.0 * sin_sum * dsinc
    d2q_dx = (0.25 * d2) * dx
    z_bar = xymu1 + x_mu2 * y_mu2
    dz = 2.0 * cos_sum * dsinc

    b5_bar = _CM5 + x_bar * _CM6
    db5 = dx * _CM6
    b4_bar = _CM4_M_6 + x_bar * b5_bar + d2q_dx * db5
    db4 = x_bar * db5 + dx * b5_bar
    b3_bar = _CM3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
    db3 = x_bar * db4 + dx * b4_bar - db5
    b2_bar = _CM2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
    db2 = x_bar * db3 + dx * b3_bar - db4
    b1_bar = _CM1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
    db1 = x_bar * db2 + dx * b2_bar - db3
    return z_bar * db1 + dz * b1_bar


def _vec_add_wrap_lon180(base_lon: float, dlon_deg: FloatArray) -> FloatArray:
    """Compute exact `wrap_lon180(base_lon + dlon_deg)` with `base_lon` in `[-180, 180)`."""
    finite = np.isfinite(dlon_deg)
    all_finite = bool(finite.all())
    dlon_safe = dlon_deg if all_finite else np.where(finite, dlon_deg, 0.0)
    if dlon_safe.size > 0:
        dmin = float(np.min(dlon_safe))
        dmax = float(np.max(dlon_safe))
        if dmin <= -180.0 or dmax >= 180.0:
            dlon_safe = _rem360_ieee_noerr(dlon_safe)
    lon2 = _wrap_lon180_noerr(base_lon + dlon_safe)
    if not all_finite:
        np.copyto(lon2, _NAN, where=~finite)
    return lon2


# ---------------------------------------------------------------------------
# RhumbLine
# ---------------------------------------------------------------------------


class RhumbLine:
    """Precomputed WGS84 rhumb line (loxodrome) from `(lat1, lon1)` along constant `azi`.

    Precomputes start-point trigonometry, auxiliary latitudes, polar arc margins,
    azimuth trig, and parallel radius once at construction so repeated `.position(s12)`
    calls along the same leg avoid redundant start-point work.

    Examples
    --------
    >>> from dromic import RhumbLine
    >>> line = RhumbLine(37.5, -122.4, 42.5)
    >>> lat2, lon2 = line.position_scalar(500_000.0)
    >>> (round(lat2, 4), round(lon2, 4))
    (40.8205, -118.4904)
    """

    __slots__ = (
        "_at_pole_start",
        "_azi",
        "_c_azi",
        "_cos2mu1",
        "_dist_n",
        "_dist_s",
        "_inv_x_chi1",
        "_is_meridional",
        "_is_zonal",
        "_lat1",
        "_lat1_canon",
        "_lon1",
        "_lon1_wrapped",
        "_nb_state",
        "_r_par",
        "_s_azi",
        "_tan_azi",
        "_valid",
        "_x_mu1",
        "_xymu1",
        "_y_mu1",
    )

    def __init__(self, lat1: float, lon1: float, azi: float) -> None:
        la1 = float(lat1) + 0.0
        lo1 = float(lon1) + 0.0
        az = float(azi) + 0.0
        self._lat1 = la1
        self._lon1 = lo1
        self._azi = az
        self._nb_state: FloatArray | None = None

        if not (-90.0 <= la1 <= 90.0 and _isfinite(lo1) and _isfinite(az)):
            self._valid = False
            self._lat1_canon = _NAN
            self._lon1_wrapped = _NAN
            self._s_azi = _NAN
            self._c_azi = _NAN
            self._tan_azi = _NAN
            self._y_mu1 = _NAN
            self._x_mu1 = _NAN
            self._inv_x_chi1 = _NAN
            self._cos2mu1 = _NAN
            self._xymu1 = _NAN
            self._dist_n = _NAN
            self._dist_s = _NAN
            self._r_par = _NAN
            self._at_pole_start = False
            self._is_meridional = False
            self._is_zonal = False
            return

        self._valid = True
        self._lat1_canon = la1
        self._lon1_wrapped = _wrap_lon180_f(lo1)
        s_azi, c_azi = _sincosd_f(az)
        y_phi1, x_phi1 = _sincosd_lat_f(la1)
        y_mu1, x_mu1 = _convert_aux_mp(y_phi1, x_phi1)
        x_chi1 = _convert_aux_cos_cm(y_mu1, x_mu1)

        colat_mu = _atan2(x_mu1, abs(y_mu1))
        if y_mu1 >= 0.0:
            dist_n = colat_mu
            dist_s = _PI - colat_mu
        else:
            dist_n = _PI - colat_mu
            dist_s = colat_mu

        self._s_azi = s_azi
        self._c_azi = c_azi
        self._tan_azi = (s_azi / c_azi) if c_azi != 0.0 else 0.0
        self._y_mu1 = y_mu1
        self._x_mu1 = x_mu1
        self._inv_x_chi1 = (1.0 / x_chi1) if x_chi1 != 0.0 else math.inf
        self._cos2mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1)
        self._xymu1 = x_mu1 * y_mu1
        self._dist_n = dist_n
        self._dist_s = dist_s
        self._r_par = _A * x_phi1 / _sqrt(1.0 - _E2 * y_phi1 * y_phi1)
        self._at_pole_start = abs(la1) == 90.0
        self._is_meridional = s_azi == 0.0
        self._is_zonal = c_azi == 0.0

    @property
    def lat1(self) -> float:
        """Start latitude in degrees."""
        return self._lat1

    @property
    def lon1(self) -> float:
        """Start longitude in degrees."""
        return self._lon1

    @property
    def azi(self) -> float:
        """Constant rhumb azimuth in degrees clockwise from true North."""
        return self._azi

    def __repr__(self) -> str:
        return f"RhumbLine(lat1={self._lat1!r}, lon1={self._lon1!r}, azi={self._azi!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RhumbLine):
            return NotImplemented
        return self._lat1 == other._lat1 and self._lon1 == other._lon1 and self._azi == other._azi

    def __hash__(self) -> int:
        return hash((self._lat1, self._lon1, self._azi))

    def __reduce__(self) -> tuple[type[RhumbLine], tuple[float, float, float]]:
        return (RhumbLine, (self._lat1, self._lon1, self._azi))

    def _get_nb_state(self) -> FloatArray:
        """Lazily build the packed read-only 17-float Numba state vector."""
        st = self._nb_state
        if st is None:
            st = np.array(
                (
                    self._lat1,
                    self._lat1_canon,
                    self._lon1_wrapped,
                    self._s_azi,
                    self._c_azi,
                    self._tan_azi,
                    self._y_mu1,
                    self._x_mu1,
                    self._inv_x_chi1,
                    self._cos2mu1,
                    self._xymu1,
                    self._dist_n,
                    self._dist_s,
                    self._r_par,
                    1.0 if self._at_pole_start else 0.0,
                    1.0 if self._is_meridional else 0.0,
                    1.0 if self._is_zonal else 0.0,
                ),
                dtype=np.float64,
            )
            st.flags.writeable = False
            self._nb_state = st
        return st

    @classmethod
    def from_inverse(
        cls, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> tuple[RhumbLine, float]:
        """Build the rhumb line from `(lat1, lon1)` toward `(lat2, lon2)` and its length `s12`.

        Invalid endpoints yield an invalid line (all positions `nan`) and `s12 = nan`.
        """
        la1 = float(lat1)
        lo1 = float(lon1)
        la2 = float(lat2)
        lo2 = float(lon2)
        inv_s = _active_lines_bundle().inv_scalar
        if inv_s is not None:
            azi_a, s12_a = inv_s(la1, lo1, la2, lo2)
            return cls(la1, lo1, float(azi_a)), float(s12_a)
        azi, s12 = rhumb_inverse_scalar_math(la1, lo1, la2, lo2)
        return cls(la1, lo1, azi), s12

    def sample_uniform(
        self, n_points: SupportsIndex, del_s: float, *, include_start: bool = False
    ) -> tuple[FloatArray, FloatArray]:
        """Sample `n_points` uniformly spaced `(lats, lons)` every `del_s` meters along the line.

        Parameters
        ----------
        n_points : int
            Number of points to generate (`>= 0`; `bool` is rejected).
        del_s : float
            Signed distance increment between consecutive points in meters.
        include_start : bool, default=False
            If `False`, samples at `del_s, 2*del_s, ..., n_points*del_s`.
            If `True`, samples at `0, del_s, ..., (n_points - 1)*del_s`.

        Returns
        -------
        lats, lons : ndarray of float64
            1-D arrays of shape `(n_points,)`; samples past a pole are `(nan, nan)`.
            Every sample is bit-identical to `position_scalar(k * del_s)`.
        """
        n = _validate_n_points(n_points)
        if n == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()

        ds = float(del_s)
        if not (self._valid and _isfinite(ds)):
            nans = np.full(n, _NAN, dtype=np.float64)
            return nans, nans.copy()

        if ds == 0.0:
            return (
                np.full(n, self._lat1_canon, dtype=np.float64),
                np.full(n, self._lon1_wrapped, dtype=np.float64),
            )

        k0 = 0 if include_start else 1
        lb = _active_lines_bundle()
        if lb.line_array is None and n <= _RHUMB_LINE_SAMPLE_SMALL_N:
            # Exact k * del_s per sample with hoisted locals (0-ULP vs position_scalar)
            la_l, lo_l = self._position_many([k * ds for k in range(k0, k0 + n)])
            return np.array(la_l, dtype=np.float64), np.array(lo_l, dtype=np.float64)

        dist = np.arange(k0, k0 + n, dtype=np.float64) * ds
        res: tuple[FloatArray, FloatArray] = self.position(dist)
        return res

    def _position_many(self, s_vals: list[float]) -> tuple[list[float], list[float]]:
        """Pure-Python batch of `position_scalar` with hoisted locals (bit-identical).

        Requires `self._valid`. Avoids per-sample method-call and attribute lookups.
        """
        n = len(s_vals)
        out_lat: list[float] = [0.0] * n
        out_lon: list[float] = [0.0] * n
        lat1c = self._lat1_canon
        lon1w = self._lon1_wrapped
        c_azi = self._c_azi
        s_azi = self._s_azi
        tan_azi = self._tan_azi
        y_mu1 = self._y_mu1
        x_mu1 = self._x_mu1
        inv_xc1 = self._inv_x_chi1
        cos2mu1 = self._cos2mu1
        xymu1 = self._xymu1
        r_par = self._r_par
        at_pole_start = self._at_pole_start
        is_merid = self._is_meridional
        over_n = self._dist_n + _POLE_EPS
        over_s = self._dist_s + _POLE_EPS
        land_n = self._dist_n - _POLE_EPS
        land_s = self._dist_s - _POLE_EPS

        for i, s12 in enumerate(s_vals):
            if (s12 - s12) != 0.0:
                out_lat[i] = _NAN
                out_lon[i] = _NAN
                continue
            if s12 == 0.0:
                out_lat[i] = lat1c
                out_lon[i] = lon1w
                continue

            mu12 = (s12 * c_azi) / _RQ
            if mu12 > over_n or -mu12 > over_s:
                out_lat[i] = _NAN
                out_lon[i] = _NAN
                continue

            if mu12 == 0.0:
                out_lat[i] = lat1c
                if is_merid:
                    out_lon[i] = lon1w
                    continue
                if at_pole_start:
                    out_lon[i] = _NAN
                    continue
                dlon_deg = (s12 * s_azi / r_par) * _RAD2DEG
            else:
                if mu12 >= land_n:
                    out_lat[i] = 90.0
                    out_lon[i] = lon1w if is_merid else _NAN
                    continue
                if -mu12 >= land_s:
                    out_lat[i] = -90.0
                    out_lon[i] = lon1w if is_merid else _NAN
                    continue

                s_m = _sin(mu12)
                c_m = _cos(mu12)
                y_mu2 = y_mu1 * c_m + x_mu1 * s_m
                x_mu2 = x_mu1 * c_m - y_mu1 * s_m
                if x_mu2 < 0.0:
                    x_mu2 = 0.0
                inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
                y_mu2 *= inv_r
                x_mu2 *= inv_r

                u2 = 2.0 * (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
                b5 = u2 * _PM6 + _PM5
                b4 = u2 * b5 + _PM4_M_6
                b3 = u2 * b4 - b5 + _PM3
                b2 = u2 * b3 - b4 + _PM2
                b1 = u2 * b2 - b3 + _PM1
                dp = (2.0 * x_mu2 * y_mu2) * b1
                dp2 = dp * dp
                sdp = dp * (1.0 - dp2 * (1.0 / 6.0 - dp2 * (1.0 / 120.0)))
                cdp = 1.0 - dp2 * (0.5 - dp2 * (1.0 / 24.0))
                y_phi2 = y_mu2 * cdp + x_mu2 * sdp
                x_phi2 = x_mu2 * cdp - y_mu2 * sdp

                ay = abs(y_phi2)
                ax = abs(x_phi2)
                if ay > ax:
                    ang = _atan2(ax, ay) * _RAD2DEG
                    pos = (90.0 + ang) if x_phi2 < 0.0 else (90.0 - ang)
                else:
                    ang = _atan2(ay, ax) * _RAD2DEG
                    pos = (180.0 - ang) if x_phi2 < 0.0 else ang
                out_lat[i] = (-pos if y_phi2 < 0.0 else pos) + 0.0

                if is_merid:
                    out_lon[i] = lon1w
                    continue
                if at_pole_start:
                    out_lon[i] = _NAN
                    continue

                b5 = u2 * _CM6 + _CM5
                b4 = u2 * b5 + _CM4_M_6
                b3 = u2 * b4 - b5 + _CM3
                b2 = u2 * b3 - b4 + _CM2
                b1 = u2 * b2 - b3 + _CM1
                dc = (2.0 * x_mu2 * y_mu2) * b1
                dc2 = dc * dc
                sdc = dc * (1.0 - dc2 * (1.0 / 6.0 - dc2 * (1.0 / 120.0)))
                cdc = 1.0 - dc2 * (0.5 - dc2 * (1.0 / 24.0))
                xc2 = x_mu2 * cdc - y_mu2 * sdc

                d2 = mu12 * mu12
                if abs(mu12) < 0.05:
                    dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                        1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
                    )
                else:
                    dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12

                sin_sum = y_mu1 * x_mu2 + x_mu1 * y_mu2
                cos_sum = x_mu1 * x_mu2 - y_mu1 * y_mu2
                x_bar = cos2mu1 + 0.5 * u2
                dx = -4.0 * sin_sum * dsinc
                d2q_dx = (0.25 * d2) * dx
                z_bar = xymu1 + x_mu2 * y_mu2
                dz = 2.0 * cos_sum * dsinc

                b5_bar = _CM5 + x_bar * _CM6
                db5 = dx * _CM6
                b4_bar = _CM4_M_6 + x_bar * b5_bar + d2q_dx * db5
                db4 = x_bar * db5 + dx * b5_bar
                b3_bar = _CM3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
                db3 = x_bar * db4 + dx * b4_bar - db5
                b2_bar = _CM2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
                db2 = x_bar * db3 + dx * b3_bar - db4
                b1_bar = _CM1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
                db1 = x_bar * db2 + dx * b2_bar - db3
                d_mc = z_bar * db1 + dz * b1_bar

                chi12 = mu12 * (1.0 + d_mc)
                psi12 = _asinh((inv_xc1 + 1.0 / xc2) * _tan(0.5 * chi12))
                dlon_deg = (psi12 * tan_azi) * _RAD2DEG

            if (dlon_deg - dlon_deg) != 0.0:
                out_lon[i] = _NAN
                continue
            if dlon_deg >= 180.0 or dlon_deg <= -180.0:
                dlon_deg = _remainder(dlon_deg, 360.0)
            raw_lon = lon1w + dlon_deg
            if raw_lon >= 180.0:
                lo_out = raw_lon - 360.0
            elif raw_lon < -180.0:
                lo_out = raw_lon + 360.0
                if lo_out >= 180.0:
                    lo_out = -180.0
            else:
                lo_out = raw_lon
            out_lon[i] = 0.0 if lo_out == 0.0 else lo_out

        return out_lat, out_lon

    def position_scalar(self, s12: float) -> tuple[float, float]:
        """Solve destination `(lat2, lon2)` as native Python floats for scalar `s12` (m)."""
        if not self._valid:
            return _NAN, _NAN
        if type(s12) is not float:
            s12 = float(s12)
        nb_sc = _active_lines_bundle().line_scalar
        if nb_sc is not None:
            st = self._nb_state
            if st is None:
                st = self._get_nb_state()
            res_sc: tuple[float, float] = nb_sc(s12, st)
            return res_sc
        if not _isfinite(s12):
            return _NAN, _NAN

        if s12 == 0.0:
            return self._lat1_canon, self._lon1_wrapped

        mu12 = (s12 * self._c_azi) / _RQ
        dist_n = self._dist_n
        dist_s = self._dist_s

        if mu12 > dist_n + _POLE_EPS or -mu12 > dist_s + _POLE_EPS:
            return _NAN, _NAN

        if mu12 == 0.0:
            lat2 = self._lat1_canon
            if self._is_meridional:
                return lat2, self._lon1_wrapped
            if self._at_pole_start:
                return lat2, _NAN
            dlon_deg = (s12 * self._s_azi / self._r_par) * _RAD2DEG
            if not _isfinite(dlon_deg):
                return lat2, _NAN
            if dlon_deg >= 180.0 or dlon_deg <= -180.0:
                dlon_deg = _remainder(dlon_deg, 360.0)
            raw_lon = self._lon1_wrapped + dlon_deg
            if raw_lon >= 180.0:
                lo_out = raw_lon - 360.0
            elif raw_lon < -180.0:
                lo_out = raw_lon + 360.0
                if lo_out >= 180.0:
                    lo_out = -180.0
            else:
                lo_out = raw_lon
            return lat2, (0.0 if lo_out == 0.0 else lo_out)

        if mu12 >= dist_n - _POLE_EPS:
            return 90.0, (self._lon1_wrapped if self._is_meridional else _NAN)
        if -mu12 >= dist_s - _POLE_EPS:
            return -90.0, (self._lon1_wrapped if self._is_meridional else _NAN)

        y_mu1 = self._y_mu1
        x_mu1 = self._x_mu1
        s_m = _sin(mu12)
        c_m = _cos(mu12)
        y_mu2 = y_mu1 * c_m + x_mu1 * s_m
        x_mu2 = x_mu1 * c_m - y_mu1 * s_m
        if x_mu2 < 0.0:
            x_mu2 = 0.0
        inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
        y_mu2 *= inv_r
        x_mu2 *= inv_r

        # mu2 -> phi2 (inlined 6th-order Clenshaw C_PHI_MU)
        u2 = 2.0 * (x_mu2 - y_mu2) * (x_mu2 + y_mu2)
        b5 = u2 * _PM6 + _PM5
        b4 = u2 * b5 + _PM4_M_6
        b3 = u2 * b4 - b5 + _PM3
        b2 = u2 * b3 - b4 + _PM2
        b1 = u2 * b2 - b3 + _PM1
        dp = (2.0 * x_mu2 * y_mu2) * b1
        dp2 = dp * dp
        sdp = dp * (1.0 - dp2 * (1.0 / 6.0 - dp2 * (1.0 / 120.0)))
        cdp = 1.0 - dp2 * (0.5 - dp2 * (1.0 / 24.0))
        y_phi2 = y_mu2 * cdp + x_mu2 * sdp
        x_phi2 = x_mu2 * cdp - y_mu2 * sdp

        ay = abs(y_phi2)
        ax = abs(x_phi2)
        if ay > ax:
            ang = _atan2(ax, ay) * _RAD2DEG
            pos = (90.0 + ang) if x_phi2 < 0.0 else (90.0 - ang)
        else:
            ang = _atan2(ay, ax) * _RAD2DEG
            pos = (180.0 - ang) if x_phi2 < 0.0 else ang
        lat2 = (-pos if y_phi2 < 0.0 else pos) + 0.0

        if self._is_meridional:
            return lat2, self._lon1_wrapped
        if self._at_pole_start:
            return lat2, _NAN

        # mu2 -> cos(chi2) reusing u2 = 2 * cos(2*mu2)
        b5 = u2 * _CM6 + _CM5
        b4 = u2 * b5 + _CM4_M_6
        b3 = u2 * b4 - b5 + _CM3
        b2 = u2 * b3 - b4 + _CM2
        b1 = u2 * b2 - b3 + _CM1
        dc = (2.0 * x_mu2 * y_mu2) * b1
        dc2 = dc * dc
        sdc = dc * (1.0 - dc2 * (1.0 / 6.0 - dc2 * (1.0 / 120.0)))
        cdc = 1.0 - dc2 * (0.5 - dc2 * (1.0 / 24.0))
        xc2 = x_mu2 * cdc - y_mu2 * sdc

        # Divided-difference Clenshaw C_CHI_MU reusing precomputed _cos2mu1, _xymu1
        d2 = mu12 * mu12
        if abs(mu12) < 0.05:
            dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
            )
        else:
            dsinc = (y_mu2 * x_mu1 - y_mu1 * x_mu2) / mu12

        sin_sum = y_mu1 * x_mu2 + x_mu1 * y_mu2
        cos_sum = x_mu1 * x_mu2 - y_mu1 * y_mu2
        x_bar = self._cos2mu1 + 0.5 * u2
        dx = -4.0 * sin_sum * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = self._xymu1 + x_mu2 * y_mu2
        dz = 2.0 * cos_sum * dsinc

        b5_bar = _CM5 + x_bar * _CM6
        db5 = dx * _CM6
        b4_bar = _CM4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _CM3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _CM2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _CM1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        d_mc = z_bar * db1 + dz * b1_bar

        chi12 = mu12 * (1.0 + d_mc)
        psi12 = _asinh((self._inv_x_chi1 + 1.0 / xc2) * _tan(0.5 * chi12))
        dlon_deg = (psi12 * self._tan_azi) * _RAD2DEG
        if not _isfinite(dlon_deg):
            return lat2, _NAN
        if dlon_deg >= 180.0 or dlon_deg <= -180.0:
            dlon_deg = _remainder(dlon_deg, 360.0)
        raw_lon = self._lon1_wrapped + dlon_deg
        if raw_lon >= 180.0:
            lo_out = raw_lon - 360.0
        elif raw_lon < -180.0:
            lo_out = raw_lon + 360.0
            if lo_out >= 180.0:
                lo_out = -180.0
        else:
            lo_out = raw_lon
        return lat2, (0.0 if lo_out == 0.0 else lo_out)

    def _position_chunk(self, arr: FloatArray) -> tuple[FloatArray, FloatArray]:
        orig_shape = arr.shape
        valid = np.isfinite(arr)
        all_valid = bool(valid.all())
        dist = arr if all_valid else np.where(valid, arr, 0.0)

        if self._is_zonal:
            lat2 = np.full(orig_shape, self._lat1_canon, dtype=np.float64)
            if self._at_pole_start:
                lon2 = np.where(dist == 0.0, self._lon1_wrapped, _NAN)
            else:
                dlon_deg = (dist * self._s_azi / self._r_par) * _RAD2DEG
                lon2 = _vec_add_wrap_lon180(self._lon1_wrapped, dlon_deg)
                if bool(np.any(dist == 0.0)):
                    np.copyto(lon2, self._lon1_wrapped, where=(dist == 0.0))
            if not all_valid:
                inv = ~valid
                np.copyto(lat2, _NAN, where=inv)
                np.copyto(lon2, _NAN, where=inv)
            return lat2, lon2

        mu12 = (dist * self._c_azi) / _RQ
        over_pole = (mu12 > self._dist_n + _POLE_EPS) | (-mu12 > self._dist_s + _POLE_EPS)
        has_over = bool(over_pole.any())
        safe_mu12 = np.where(over_pole, 0.0, mu12) if has_over else mu12

        at_north = (
            (~over_pole)
            & (mu12 >= self._dist_n - _POLE_EPS)
            & ((mu12 != 0.0) | (self._lat1 == 90.0))
        )
        at_south = (
            (~over_pole)
            & (-mu12 >= self._dist_s - _POLE_EPS)
            & ((mu12 != 0.0) | (self._lat1 == -90.0))
        )
        at_pole_end = at_north | at_south
        has_pole_end = bool(at_pole_end.any())

        s_m = np.sin(safe_mu12)
        c_m = np.cos(safe_mu12)
        y_mu1 = self._y_mu1
        x_mu1 = self._x_mu1
        y_mu2 = y_mu1 * c_m + x_mu1 * s_m
        x_mu2 = np.maximum(x_mu1 * c_m - y_mu1 * s_m, 0.0)
        inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2)
        y_mu2 *= inv_r
        x_mu2 *= inv_r

        if has_pole_end:
            np.copyto(y_mu2, 1.0, where=at_north)
            np.copyto(y_mu2, -1.0, where=at_south)
            np.copyto(x_mu2, 0.0, where=at_pole_end)

        lat2, xc2, u2 = _vec_mu2_to_lat2_xc2(y_mu2, x_mu2)
        zero_mu = safe_mu12 == 0.0
        has_zero_mu = bool(zero_mu.any())
        if has_zero_mu:
            np.copyto(lat2, self._lat1_canon, where=zero_mu)
        if has_pole_end:
            np.copyto(lat2, 90.0, where=at_north)
            np.copyto(lat2, -90.0, where=at_south)
        np.add(lat2, 0.0, out=lat2)

        if self._is_meridional:
            lon2 = np.full(orig_shape, self._lon1_wrapped, dtype=np.float64)
        elif self._at_pole_start:
            lon2 = np.where(dist == 0.0, self._lon1_wrapped, _NAN)
        else:
            d_mc = _vec_dclenshaw_cm(
                y_mu1, x_mu1, self._cos2mu1, self._xymu1, y_mu2, x_mu2, u2, safe_mu12
            )
            chi12 = safe_mu12 * (1.0 + d_mc)
            psi12 = np.arcsinh((self._inv_x_chi1 + 1.0 / xc2) * np.tan(0.5 * chi12))
            dlon_deg = (psi12 * self._tan_azi) * _RAD2DEG
            if has_pole_end:
                np.copyto(dlon_deg, _NAN, where=at_pole_end & (dist != 0.0))
            if has_zero_mu:
                np.copyto(dlon_deg, 0.0, where=(dist == 0.0))

            lon2 = _vec_add_wrap_lon180(self._lon1_wrapped, dlon_deg)

        if not all_valid or has_over:
            inv = (~valid) | over_pole
            np.copyto(lat2, _NAN, where=inv)
            np.copyto(lon2, _NAN, where=inv)

        return lat2, lon2

    @overload
    def position(self, s12: ScalarInput) -> tuple[float, float]: ...

    @overload
    def position(self, s12: ArrayInput) -> tuple[FloatArray, FloatArray]: ...

    @overload
    def position(self, s12: ArrayLike) -> tuple[float, float] | tuple[FloatArray, FloatArray]: ...

    def position(self, s12: Any) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
        """Solve destination `(lat2, lon2)` for scalar or array distance `s12` in meters."""
        if type(s12) is float:
            return self.position_scalar(s12)
        if isinstance(s12, _SCALAR_TYPES):
            return self.position_scalar(float(s12))
        if isinstance(s12, _NDARRAY) and s12.ndim == 0:
            return self.position_scalar(float(s12.item()))

        lb = _active_lines_bundle()
        nb_arr = lb.line_array
        nb_par = lb.parallel
        nb_thr = lb.parallel_threshold
        arr: NDArray[Any]
        if type(s12) is _NDARRAY and (
            s12.dtype == _F64_DTYPE or (nb_arr is not None and s12.dtype == _F32_DTYPE)
        ):
            arr = s12
        else:
            arr = _as_float64_masked_safe(s12)
        if arr.ndim == 0:
            return self.position_scalar(float(arr[()]))

        orig_shape = arr.shape
        n = arr.size
        if n == 0:
            empty = np.empty(orig_shape, dtype=np.float64)
            return empty, empty.copy()

        if not self._valid:
            nans = np.full(orig_shape, _NAN, dtype=np.float64)
            return nans, nans.copy()

        if nb_arr is not None:
            st = self._nb_state
            if st is None:
                st = self._get_nb_state()
            res_arr: tuple[FloatArray, FloatArray] = nb_arr(
                arr, st, parallel=nb_par, parallel_threshold=nb_thr
            )
            return res_arr

        if n <= _RHUMB_LINE_SMALL_N:
            flat_list: list[float] = (arr if arr.ndim == 1 else np.ravel(arr)).tolist()
            out_lat_list, out_lon_list = self._position_many(flat_list)
            out_lat = np.array(out_lat_list, dtype=np.float64)
            out_lon = np.array(out_lon_list, dtype=np.float64)
            if len(orig_shape) == 1:
                return out_lat, out_lon
            return out_lat.reshape(orig_shape), out_lon.reshape(orig_shape)

        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            if n <= _RHUMB_LINE_CHUNK:
                return self._position_chunk(arr)

            flat = arr if arr.ndim == 1 else np.ravel(arr)
            out_lat = np.empty(n, dtype=np.float64)
            out_lon = np.empty(n, dtype=np.float64)
            for start in range(0, n, _RHUMB_LINE_CHUNK):
                stop = min(start + _RHUMB_LINE_CHUNK, n)
                out_lat[start:stop], out_lon[start:stop] = self._position_chunk(flat[start:stop])

        if len(orig_shape) == 1:
            return out_lat, out_lon
        return out_lat.reshape(orig_shape), out_lon.reshape(orig_shape)


# ---------------------------------------------------------------------------
# GeodesicLine
# ---------------------------------------------------------------------------


def _unpickle_geodesic_line(
    lat1: float, lon1: float, azi1: float, ellipsoid: Ellipsoid | None
) -> GeodesicLine:
    return GeodesicLine(lat1, lon1, azi1, ellipsoid=ellipsoid)


class GeodesicLine:
    """Geodesic line on WGS84 (default) or a custom `Ellipsoid`.

    Caches start-point validation and precomputed 36-float64 `GeodLineState` in `'rust'`
    and `'numpy'` modes for fast `.position_scalar(s12)` / `.position(s12)` /
    `.sample_uniform(...)` evaluation without importing `pyproj`.

    Examples
    --------
    >>> from dromic import GeodesicLine
    >>> line = GeodesicLine(37.5, -122.4, 42.5)
    >>> lat2, lon2, azi2 = line.position_scalar(500_000.0)
    >>> (round(lat2, 4), round(lon2, 4), round(azi2, 4))
    (40.7543, -118.4008, 45.0253)
    """

    __slots__ = ("_azi1", "_ellipsoid", "_lat1", "_lon1", "_np_line", "_rs_line", "_valid")

    def __init__(
        self,
        lat1: float,
        lon1: float,
        azi1: float,
        *,
        ellipsoid: Ellipsoid | None = None,
    ) -> None:
        ell: Ellipsoid | None = _validate_ellipsoid(ellipsoid)
        la1 = float(lat1) + 0.0
        lo1 = float(lon1) + 0.0
        az1 = float(azi1) + 0.0
        self._lat1 = la1
        self._lon1 = lo1
        self._azi1 = az1
        self._ellipsoid: Ellipsoid | None = ell
        self._np_line: Any = None
        self._rs_line: Any = None
        self._valid = -90.0 <= la1 <= 90.0 and _isfinite(lo1) and _isfinite(az1)

    def _get_packed_line(self, gb: Any) -> Any:
        ell = self._ellipsoid
        if gb.name == "rust":
            rs_line = self._rs_line
            if rs_line is None:
                if ell is None:
                    rs_line = gb.pack_line(self._lat1, self._lon1, self._azi1)
                else:
                    buf = ell._nb_buf
                    if buf is None:
                        buf = ell._get_nb_buf(gb.pack_ellipsoid_params)
                    rs_line = gb.ell_pack_line(self._lat1, self._lon1, self._azi1, buf)
                self._rs_line = rs_line
            return rs_line
        np_line = self._np_line
        if np_line is None:
            if ell is None:
                np_line = gb.pack_line(self._lat1, self._lon1, self._azi1)
            else:
                buf = ell._nb_buf
                if buf is None:
                    buf = ell._get_nb_buf(gb.pack_ellipsoid_params)
                np_line = gb.ell_pack_line(self._lat1, self._lon1, self._azi1, buf)
            self._np_line = np_line
        return np_line

    def __repr__(self) -> str:
        if self._ellipsoid is None:
            return f"GeodesicLine(lat1={self._lat1!r}, lon1={self._lon1!r}, azi1={self._azi1!r})"
        return (
            f"GeodesicLine(lat1={self._lat1!r}, lon1={self._lon1!r}, azi1={self._azi1!r}, "
            f"ellipsoid={self._ellipsoid!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GeodesicLine):
            return NotImplemented
        return (
            self._lat1 == other._lat1
            and self._lon1 == other._lon1
            and self._azi1 == other._azi1
            and self._ellipsoid == other._ellipsoid
        )

    def __hash__(self) -> int:
        return hash((self._lat1, self._lon1, self._azi1, self._ellipsoid))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        if self._ellipsoid is None:
            return (GeodesicLine, (self._lat1, self._lon1, self._azi1))
        return (_unpickle_geodesic_line, (self._lat1, self._lon1, self._azi1, self._ellipsoid))

    @classmethod
    def from_inverse(
        cls,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        *,
        ellipsoid: Ellipsoid | None = None,
    ) -> tuple[GeodesicLine, float]:
        """Build the geodesic from `(lat1, lon1)` toward `(lat2, lon2)` and its length `s12`.

        Invalid endpoints yield an invalid line (all positions `nan`) and `s12 = nan`.
        """
        ell: Ellipsoid | None = _validate_ellipsoid(ellipsoid)
        la1 = float(lat1)
        lo1 = float(lon1)
        la2 = float(lat2)
        lo2 = float(lon2)
        gb = _active_geodesic_bundle()
        if ell is None:
            if gb.pack_line_from_inverse is not None:
                state, s12_r, az1_r, _az2 = gb.pack_line_from_inverse(la1, lo1, la2, lo2)
                line = cls(la1, lo1, float(az1_r))
                if gb.name == "rust":
                    line._rs_line = state
                else:
                    line._np_line = state
                return line, float(s12_r)
            az1, _, s12 = geodesic_inverse_scalar(la1, lo1, la2, lo2)
            return cls(la1, lo1, az1), s12
        if gb.ell_pack_line_from_inverse is not None:
            buf = ell._nb_buf
            if buf is None:
                buf = ell._get_nb_buf(gb.pack_ellipsoid_params)
            state, s12_e, az1_e, _az2 = gb.ell_pack_line_from_inverse(la1, lo1, la2, lo2, buf)
            line = cls(la1, lo1, float(az1_e), ellipsoid=ell)
            if gb.name == "rust":
                line._rs_line = state
            else:
                line._np_line = state
            return line, float(s12_e)
        az1, _, s12 = ell.geodesic_inverse_scalar(la1, lo1, la2, lo2)
        return cls(la1, lo1, az1, ellipsoid=ell), s12

    @property
    def lat1(self) -> float:
        """Start latitude in degrees."""
        return self._lat1

    @property
    def lon1(self) -> float:
        """Start longitude in degrees."""
        return self._lon1

    @property
    def azi1(self) -> float:
        """Initial forward azimuth in degrees clockwise from true North."""
        return self._azi1

    @property
    def ellipsoid(self) -> Ellipsoid:
        """Reference `Ellipsoid` for this geodesic line (`WGS84` by default)."""
        if self._ellipsoid is not None:
            return self._ellipsoid
        w: Ellipsoid = _get_wgs84()
        return w

    def position_scalar(self, s12: float) -> tuple[float, float, float]:
        """Solve `(lat2, lon2, azi2)` at distance `s12` (m) as native Python floats."""
        if not self._valid:
            return _NAN, _NAN, _NAN
        if type(s12) is not float:
            s12 = float(s12)
        if not _isfinite(s12):
            return _NAN, _NAN, _NAN

        gb = _active_geodesic_bundle()
        if gb.line_pos_scalar is not None:
            packed_line = self._get_packed_line(gb)
            res_rs: tuple[float, float, float] = gb.line_pos_scalar(s12, packed_line)
            return res_rs

        ell = self._ellipsoid
        if ell is not None:
            fwd = ell._get_geod().fwd
        else:
            st = _LINES_GEOD_STATE
            fwd = st.fwd if st is not None else _ensure_lines_geod().fwd
        lon2: float
        lat2: float
        az2: float
        lon2, lat2, az2 = fwd(self._lon1, self._lat1, self._azi1, s12, False, False, False)

        if lat2 == 0.0:
            lat2 = 0.0
        if lon2 >= 180.0:
            lon2 = -180.0
        elif lon2 == 0.0:
            lon2 = 0.0
        if az2 < 0.0:
            az2 += 360.0
            if az2 >= 360.0:
                az2 = 0.0
        elif az2 == 0.0:
            az2 = 0.0
        return lat2, lon2, az2

    @overload
    def position(self, s12: ScalarInput) -> tuple[float, float, float]: ...

    @overload
    def position(self, s12: ArrayInput) -> tuple[FloatArray, FloatArray, FloatArray]: ...

    @overload
    def position(
        self, s12: ArrayLike
    ) -> tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray]: ...

    def position(
        self, s12: Any
    ) -> tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray]:
        """Solve `(lat2, lon2, azi2)` for scalar or array distance `s12` in meters."""
        if type(s12) is float:
            return self.position_scalar(s12)
        if isinstance(s12, _SCALAR_TYPES):
            return self.position_scalar(float(s12))
        if isinstance(s12, _NDARRAY) and s12.ndim == 0:
            return self.position_scalar(float(s12.item()))

        arr = _as_float64_masked_safe(s12)
        if arr.ndim == 0:
            return self.position_scalar(float(arr[()]))
        if not self._valid:
            nans = np.full(arr.shape, _NAN, dtype=np.float64)
            return nans, nans.copy(), nans.copy()
        gb = _active_geodesic_bundle()
        if gb.line_pos_array is not None:
            packed_line = self._get_packed_line(gb)
            res_ra: tuple[FloatArray, FloatArray, FloatArray] = gb.line_pos_array(
                arr, packed_line, gb.parallel, gb.parallel_threshold, None
            )
            return res_ra
        if self._ellipsoid is not None:
            res_ell: tuple[FloatArray, FloatArray, FloatArray] = self._ellipsoid.geodesic_direct(
                self._lat1, self._lon1, self._azi1, arr
            )
            return res_ell
        return geodesic_direct(self._lat1, self._lon1, self._azi1, arr)

    def sample_uniform(
        self, n_points: SupportsIndex, del_s: float, *, include_start: bool = False
    ) -> tuple[FloatArray, FloatArray]:
        """Sample `n_points` uniformly spaced `(lats, lons)` every `del_s` meters.

        Parameters
        ----------
        n_points : int
            Number of points to generate (`>= 0`).
        del_s : float
            Signed distance increment between consecutive points in meters.
        include_start : bool, default=False
            If `False`, samples at `del_s, 2*del_s, ..., n_points*del_s`.
            If `True`, samples at `0, del_s, ..., (n_points - 1)*del_s`.

        Returns
        -------
        lats, lons : ndarray of float64
            1-D arrays of shape `(n_points,)` with `lats` in `[-90, 90]` and
            `lons` normalized to `[-180, 180)`.
        """
        n_pts = _validate_n_points(n_points)
        if n_pts == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()

        ds = float(del_s)
        if not (self._valid and _isfinite(ds)):
            nans = np.full(n_pts, _NAN, dtype=np.float64)
            return nans, nans.copy()

        if ds == 0.0:
            la0, lo0, _ = self.position_scalar(0.0)
            return (
                np.full(n_pts, la0, dtype=np.float64),
                np.full(n_pts, lo0, dtype=np.float64),
            )

        gb = _active_geodesic_bundle()
        if gb.line_sample_uniform is not None:
            packed_line = self._get_packed_line(gb)
            res_su: tuple[FloatArray, FloatArray] = gb.line_sample_uniform(
                packed_line,
                n_pts,
                ds,
                bool(include_start),
                gb.parallel,
                gb.parallel_threshold,
                None,
            )
            return res_su

        st = _LINES_GEOD_STATE
        if st is None:
            st = _ensure_lines_geod()
        ell = self._ellipsoid
        fwd_inter = ell._get_geod().fwd_intermediate if ell is not None else st.fwd_intermediate
        lats = np.empty(n_pts, dtype=np.float64)
        lons = np.empty(n_pts, dtype=np.float64)
        fwd_inter(
            lon1=self._lon1,
            lat1=self._lat1,
            azi1=self._azi1,
            npts=n_pts,
            del_s=ds,
            initial_idx=0 if include_start else 1,
            terminus_idx=0,
            flags=st.azis_discard_flag,
            out_lons=lons,
            out_lats=lats,
            out_azis=None,
            return_back_azimuth=False,
        )

        if n_pts <= 32:
            lats_buf: Any = lats
            lons_buf: Any = lons
            la_mv: Any = memoryview(lats_buf)
            lo_mv: Any = memoryview(lons_buf)
            for i in range(n_pts):
                if la_mv[i] == 0.0:
                    la_mv[i] = 0.0
                lo_v = float(lo_mv[i])
                lo_mv[i] = -180.0 if lo_v >= 180.0 else (0.0 if lo_v == 0.0 else lo_v)
        else:
            mask = np.empty(n_pts, dtype=np.bool_)
            np.add(lats, 0.0, out=lats)
            _wrap_lon180_geod_inplace(lons, mask)

        return lats, lons


# ---------------------------------------------------------------------------
# RhumbPoint
# ---------------------------------------------------------------------------


class RhumbPoint:
    """Precomputed WGS84 waypoint caching auxiliary latitudes for single-calc routing graphs.

    Caches `(y_phi, x_phi, 1/x_chi, cos2phi, xy_phi, r_par)` and IEEE longitude
    remainder once at node creation so repeated A*/Dijkstra edge queries (`inverse_to`,
    `distance_to`, `azimuth_to`) skip all per-endpoint `sin`/`cos` and auxiliary
    latitude conversions.

    Examples
    --------
    >>> from dromic import RhumbPoint
    >>> sf = RhumbPoint(37.5, -122.4)
    >>> lon = RhumbPoint(51.5, -0.1)
    >>> azi, dist = sf.inverse_to(lon)
    >>> (round(azi, 3), round(dist / 1000.0, 2))
    (80.846, 9779.29)
    """

    __slots__ = (
        "_at_pole",
        "_cos2phi",
        "_inv_x_chi",
        "_lat",
        "_lon",
        "_lon_in_180",
        "_nb_state",
        "_r_par",
        "_rem_lon",
        "_valid",
        "_x_phi",
        "_xy_phi",
        "_y_phi",
    )

    def __init__(self, lat: float, lon: float) -> None:
        la = (lat if type(lat) is float else float(lat)) + 0.0
        lo = (lon if type(lon) is float else float(lon)) + 0.0
        self._lat = la
        self._lon = lo
        self._nb_state: FloatArray | None = None

        if not (-90.0 <= la <= 90.0 and (lo - lo) == 0.0):
            self._valid = False
            self._at_pole = False
            self._lon_in_180 = False
            self._rem_lon = _NAN
            self._y_phi = _NAN
            self._x_phi = _NAN
            self._inv_x_chi = _NAN
            self._cos2phi = _NAN
            self._xy_phi = _NAN
            self._r_par = _NAN
            return

        self._valid = True
        abs_la = -la if la < 0.0 else la
        self._at_pole = abs_la == 90.0
        in_180 = -180.0 <= lo <= 180.0
        self._lon_in_180 = in_180
        self._rem_lon = (0.0 if lo == 0.0 else lo) if in_180 else _remainder(lo, 360.0)

        y_phi, x_phi = _sincosd_lat_f(la)
        cos2phi = (x_phi - y_phi) * (x_phi + y_phi)
        xy_phi = x_phi * y_phi
        u_phi = 2.0 * cos2phi

        # Evaluate C_CHI_PHI (cos only); C_MU_PHI is evaluated via divided differences
        b5 = u_phi * _CP6 + _CP5
        b4 = u_phi * b5 + _CP4_M_6
        b3 = u_phi * b4 - b5 + _CP3
        b2 = u_phi * b3 - b4 + _CP2
        b1 = u_phi * b2 - b3 + _CP1
        dc = (2.0 * xy_phi) * b1
        dc2 = dc * dc
        sdc = dc * (1.0 - dc2 * (1.0 / 6.0 - dc2 * (1.0 / 120.0)))
        cdc = 1.0 - dc2 * (0.5 - dc2 * (1.0 / 24.0))
        x_chi = x_phi * cdc - y_phi * sdc

        self._y_phi = y_phi
        self._x_phi = x_phi
        self._inv_x_chi = (1.0 / x_chi) if x_chi != 0.0 else math.inf
        self._cos2phi = cos2phi
        self._xy_phi = xy_phi
        self._r_par = _A * x_phi / _sqrt(1.0 - _E2 * y_phi * y_phi)

    @property
    def lat(self) -> float:
        """Geodetic latitude in degrees."""
        return self._lat

    @property
    def lon(self) -> float:
        """Geodetic longitude in degrees."""
        return self._lon

    def __repr__(self) -> str:
        return f"RhumbPoint(lat={self._lat!r}, lon={self._lon!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RhumbPoint):
            return NotImplemented
        return self._lat == other._lat and self._lon == other._lon

    def __hash__(self) -> int:
        return hash((self._lat, self._lon))

    def __reduce__(self) -> tuple[type[RhumbPoint], tuple[float, float]]:
        return (RhumbPoint, (self._lat, self._lon))

    def _get_nb_state(self) -> FloatArray:
        """Lazily build the packed read-only 11-float Numba state vector."""
        st = self._nb_state
        if st is None:
            st = np.array(
                (
                    self._lat,
                    self._lon,
                    1.0 if self._lon_in_180 else 0.0,
                    self._rem_lon,
                    1.0 if self._at_pole else 0.0,
                    self._y_phi,
                    self._x_phi,
                    self._inv_x_chi,
                    self._cos2phi,
                    self._xy_phi,
                    self._r_par,
                ),
                dtype=np.float64,
            )
            st.flags.writeable = False
            self._nb_state = st
        return st

    def inverse_to(self, other: RhumbPoint) -> tuple[float, float]:
        """Solve `(azi, s12)` as native Python floats to another `RhumbPoint`."""
        if not (self._valid and other._valid):
            return _NAN, _NAN

        nb_inv = _active_lines_bundle().pt_inv
        if nb_inv is not None:
            s1 = self._nb_state
            if s1 is None:
                s1 = self._get_nb_state()
            s2 = other._nb_state
            if s2 is None:
                s2 = other._get_nb_state()
            res_inv: tuple[float, float] = nb_inv(s1, s2)
            return res_inv

        lo1 = self._lon
        lo2 = other._lon
        if lo1 == lo2:
            lam12 = 0.0
        elif self._lon_in_180 and other._lon_in_180:
            dlon_raw = lo2 - lo1
            lam12 = (
                dlon_raw * _DEG2RAD
                if -180.0 < dlon_raw < 180.0
                else _ang_diff_point_slow(-self._rem_lon, other._rem_lon, lo1, lo2)
            )
        else:
            lam12 = _ang_diff_point_slow(-self._rem_lon, other._rem_lon, lo1, lo2)

        la1 = self._lat
        la2 = other._lat
        if la1 == la2:
            if lam12 == 0.0:
                return 0.0, 0.0
            if self._at_pole:
                return (90.0 if lam12 > 0.0 else 270.0), 0.0
            if lam12 > 0.0:
                return 90.0, (self._r_par * lam12) + 0.0
            return 270.0, (self._r_par * (-lam12)) + 0.0

        phi12 = (la2 - la1) * _DEG2RAD
        y1 = self._y_phi
        x1 = self._x_phi
        y2 = other._y_phi
        x2 = other._x_phi

        d2 = phi12 * phi12
        if -0.05 < phi12 < 0.05:
            dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
            )
        else:
            dsinc = (y2 * x1 - y1 * x2) / phi12

        x_bar = self._cos2phi + other._cos2phi
        dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = self._xy_phi + other._xy_phi
        dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

        # Shared setup -> divided-difference C_MU_PHI
        b5_bar = _MP5 + x_bar * _MP6
        db5 = dx * _MP6
        b4_bar = _MP4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _MP3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _MP2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _MP1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        mu12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        # Meridional (lam12 == 0.0) and polar short-circuit
        if lam12 == 0.0 or self._at_pole or other._at_pole:
            return (0.0 if phi12 > 0.0 else 180.0), (_RQ * (-mu12 if mu12 < 0.0 else mu12)) + 0.0

        # Shared setup -> divided-difference C_CHI_PHI
        b5_bar = _CP5 + x_bar * _CP6
        db5 = dx * _CP6
        b4_bar = _CP4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _CP3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _CP2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _CP1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        psi12 = _asinh((self._inv_x_chi + other._inv_x_chi) * _tan(0.5 * chi12))
        y_a = lam12 + 0.0
        x_a = psi12 + 0.0
        ay = -y_a if y_a < 0.0 else y_a
        ax = -x_a if x_a < 0.0 else x_a
        if ay > ax:
            ang = _atan2(ax, ay) * _RAD2DEG
            pos = (90.0 + ang) if x_a < 0.0 else (90.0 - ang)
        else:
            ang = _atan2(ay, ax) * _RAD2DEG
            pos = (180.0 - ang) if x_a < 0.0 else ang
        azi = -pos if y_a < 0.0 else pos
        if azi < 0.0:
            azi += 360.0
            if azi >= 360.0:
                azi = 0.0
        elif azi == 0.0:
            azi = 0.0

        if -1e-100 < phi12 < 1e-100 or psi12 == 0.0:
            s12 = self._r_par * (-lam12 if lam12 < 0.0 else lam12)
        else:
            q = mu12 / psi12
            s12 = _RQ * _sqrt(lam12 * lam12 + psi12 * psi12) * (-q if q < 0.0 else q)
        return azi, s12 + 0.0

    def distance_to(self, other: RhumbPoint) -> float:
        """Solve rhumb distance `s12` (m) as a native Python float, skipping `atan2d`/`wrap360`."""
        if not (self._valid and other._valid):
            return _NAN

        nb_dist = _active_lines_bundle().pt_dist
        if nb_dist is not None:
            s1 = self._nb_state
            if s1 is None:
                s1 = self._get_nb_state()
            s2 = other._nb_state
            if s2 is None:
                s2 = other._get_nb_state()
            res_dist: float = nb_dist(s1, s2)
            return res_dist

        la1 = self._lat
        la2 = other._lat
        lo1 = self._lon
        lo2 = other._lon
        if la1 == la2:
            if lo1 == lo2 or self._at_pole:
                return 0.0
            if self._lon_in_180 and other._lon_in_180:
                dlon_raw = lo2 - lo1
                lam12 = (
                    dlon_raw * _DEG2RAD
                    if -180.0 < dlon_raw < 180.0
                    else _ang_diff_point_slow(-self._rem_lon, other._rem_lon, lo1, lo2)
                )
            else:
                lam12 = _ang_diff_point_slow(-self._rem_lon, other._rem_lon, lo1, lo2)
            return (self._r_par * (-lam12 if lam12 < 0.0 else lam12)) + 0.0

        if lo1 == lo2:
            lam12 = 0.0
        elif self._lon_in_180 and other._lon_in_180:
            dlon_raw = lo2 - lo1
            lam12 = (
                dlon_raw * _DEG2RAD
                if -180.0 < dlon_raw < 180.0
                else _ang_diff_point_slow(-self._rem_lon, other._rem_lon, lo1, lo2)
            )
        else:
            lam12 = _ang_diff_point_slow(-self._rem_lon, other._rem_lon, lo1, lo2)

        phi12 = (la2 - la1) * _DEG2RAD
        y1 = self._y_phi
        x1 = self._x_phi
        y2 = other._y_phi
        x2 = other._x_phi

        d2 = phi12 * phi12
        if -0.05 < phi12 < 0.05:
            dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
            )
        else:
            dsinc = (y2 * x1 - y1 * x2) / phi12

        x_bar = self._cos2phi + other._cos2phi
        dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = self._xy_phi + other._xy_phi
        dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

        b5_bar = _MP5 + x_bar * _MP6
        db5 = dx * _MP6
        b4_bar = _MP4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _MP3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _MP2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _MP1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        mu12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        if lam12 == 0.0 or self._at_pole or other._at_pole:
            return (_RQ * (-mu12 if mu12 < 0.0 else mu12)) + 0.0

        b5_bar = _CP5 + x_bar * _CP6
        db5 = dx * _CP6
        b4_bar = _CP4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _CP3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _CP2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _CP1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        psi12 = _asinh((self._inv_x_chi + other._inv_x_chi) * _tan(0.5 * chi12))
        if -1e-100 < phi12 < 1e-100 or psi12 == 0.0:
            return (self._r_par * (-lam12 if lam12 < 0.0 else lam12)) + 0.0
        q = mu12 / psi12
        return (_RQ * _sqrt(lam12 * lam12 + psi12 * psi12) * (-q if q < 0.0 else q)) + 0.0

    def azimuth_to(self, other: RhumbPoint) -> float:
        """Solve constant rhumb azimuth in `[0, 360)` as a native float, skipping `mu12`/`s12`."""
        if not (self._valid and other._valid):
            return _NAN

        nb_azi = _active_lines_bundle().pt_azi
        if nb_azi is not None:
            s1 = self._nb_state
            if s1 is None:
                s1 = self._get_nb_state()
            s2 = other._nb_state
            if s2 is None:
                s2 = other._get_nb_state()
            res_azi: float = nb_azi(s1, s2)
            return res_azi

        lo1 = self._lon
        lo2 = other._lon
        if lo1 == lo2:
            lam12 = 0.0
        elif self._lon_in_180 and other._lon_in_180:
            dlon_raw = lo2 - lo1
            lam12 = (
                dlon_raw * _DEG2RAD
                if -180.0 < dlon_raw < 180.0
                else _ang_diff_point_slow(-self._rem_lon, other._rem_lon, lo1, lo2)
            )
        else:
            lam12 = _ang_diff_point_slow(-self._rem_lon, other._rem_lon, lo1, lo2)

        la1 = self._lat
        la2 = other._lat
        if la1 == la2:
            if lam12 > 0.0:
                return 90.0
            if lam12 < 0.0:
                return 270.0
            return 0.0
        if lam12 == 0.0 or self._at_pole or other._at_pole:
            return 0.0 if la2 > la1 else 180.0

        phi12 = (la2 - la1) * _DEG2RAD
        y1 = self._y_phi
        x1 = self._x_phi
        y2 = other._y_phi
        x2 = other._x_phi

        d2 = phi12 * phi12
        if -0.05 < phi12 < 0.05:
            dsinc = 1.0 - (d2 * (1.0 / 6.0)) * (
                1.0 - (d2 * (1.0 / 20.0)) * (1.0 - d2 * (1.0 / 42.0))
            )
        else:
            dsinc = (y2 * x1 - y1 * x2) / phi12

        x_bar = self._cos2phi + other._cos2phi
        dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc
        d2q_dx = (0.25 * d2) * dx
        z_bar = self._xy_phi + other._xy_phi
        dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc

        b5_bar = _CP5 + x_bar * _CP6
        db5 = dx * _CP6
        b4_bar = _CP4_M_6 + x_bar * b5_bar + d2q_dx * db5
        db4 = x_bar * db5 + dx * b5_bar
        b3_bar = _CP3 + x_bar * b4_bar + d2q_dx * db4 - b5_bar
        db3 = x_bar * db4 + dx * b4_bar - db5
        b2_bar = _CP2 + x_bar * b3_bar + d2q_dx * db3 - b4_bar
        db2 = x_bar * db3 + dx * b3_bar - db4
        b1_bar = _CP1 + x_bar * b2_bar + d2q_dx * db2 - b3_bar
        db1 = x_bar * db2 + dx * b2_bar - db3
        chi12 = phi12 * (1.0 + (z_bar * db1 + dz * b1_bar))

        psi12 = _asinh((self._inv_x_chi + other._inv_x_chi) * _tan(0.5 * chi12))
        y_a = lam12 + 0.0
        x_a = psi12 + 0.0
        ay = -y_a if y_a < 0.0 else y_a
        ax = -x_a if x_a < 0.0 else x_a
        if ay > ax:
            ang = _atan2(ax, ay) * _RAD2DEG
            pos = (90.0 + ang) if x_a < 0.0 else (90.0 - ang)
        else:
            ang = _atan2(ay, ax) * _RAD2DEG
            pos = (180.0 - ang) if x_a < 0.0 else ang
        azi = -pos if y_a < 0.0 else pos
        if azi < 0.0:
            azi += 360.0
            return 0.0 if azi >= 360.0 else azi
        return 0.0 if azi == 0.0 else azi


# ---------------------------------------------------------------------------
# RhumbPointTable (Indexed Graph / AoS Vertex Table)
# ---------------------------------------------------------------------------


def _build_point_table_numpy(lats: FloatArray, lons: FloatArray) -> FloatArray:
    """Build packed `(V, 11)` float64 table in pure NumPy matching `RhumbPoint._nb_state`."""
    v = lats.shape[0]
    state: FloatArray = np.empty((v, 11), dtype=np.float64)
    if v == 0:
        return state
    la_c = lats + 0.0
    lo_c = lons + 0.0
    state[:, 0] = la_c
    state[:, 1] = lo_c
    val, all_val, _, _, y, x, c2, s2, inv_xc, _, rem_lo, r_par, _ = (
        _precompute_rhumb_vertices_numpy(la_c, lo_c)
    )
    in180 = (lo_c >= -180.0) & (lo_c <= 180.0)
    at_pole = np.abs(la_c) == 90.0
    state[:, 2] = np.where(in180, 1.0, 0.0)
    state[:, 3] = np.where(in180, lo_c + 0.0, rem_lo)
    state[:, 4] = np.where(at_pole, 1.0, 0.0)
    state[:, 5] = y
    state[:, 6] = x
    state[:, 7] = inv_xc
    state[:, 8] = c2
    state[:, 9] = s2
    state[:, 10] = r_par
    if not all_val:
        bad = ~val
        state[bad, 2] = 0.0
        state[bad, 3] = _NAN
        state[bad, 4] = 0.0
        state[bad, 5:11] = _NAN
    return state


def _check_idx_array(idx: Any, v: int, name: str) -> NDArray[np.intp]:
    arr = np.asarray(idx)
    if arr.dtype.kind == "b" or arr.dtype.kind not in ("i", "u"):
        if arr.size == 0:
            arr = arr.astype(np.intp)
        else:
            raise TypeError(f"{name} must be an integer index array, got dtype {arr.dtype}.")
    out: NDArray[np.intp] = np.ascontiguousarray(arr, dtype=np.intp)
    if out.size > 0:
        lo_i = int(_um_min(out, None))
        hi_i = int(_um_max(out, None))
        if lo_i < 0 or hi_i >= v:
            raise IndexError(
                f"{name} index out of bounds for table of length {v}: range [{lo_i}, {hi_i}]."
            )
    return out


def _table_eval_edges_range_numpy(
    state: FloatArray,
    u_flat: NDArray[np.intp],
    v_flat: NDArray[np.intp],
    start: int,
    stop: int,
    *,
    need_azi: bool,
    need_dist: bool,
    az_out: FloatArray | None,
    s_out: FloatArray | None,
) -> None:
    """Evaluate `[start, stop)` indexed edges using a 64-byte-aligned TLS scratch pool."""
    from dromic._auxlat import _dclenshaw_eval6_inplace, _dclenshaw_setup_from_cs_inplace

    total = stop - start
    if total <= 0:
        return
    w = min(total, _TABLE_CHUNK)
    cp_t = (_CP1, _CP2, _CP3, _CP4, _CP5, _CP6)
    mp_t = (_MP1, _MP2, _MP3, _MP4, _MP5, _MP6)

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        with _WorkspaceLease(15, 4, w) as (fpool, bpool):
            for s0 in range(start, stop, w):
                s1 = min(s0 + w, stop)
                m = s1 - s0
                su = state[u_flat[s0:s1]]
                sv = state[v_flat[s0:s1]]

                la1 = su[:, 0]
                lo1 = su[:, 1]
                rl1 = su[:, 3]
                la2 = sv[:, 0]
                lo2 = sv[:, 1]
                rl2 = sv[:, 3]

                valid = bpool[0, :m]
                b1 = bpool[1, :m]
                np.isnan(rl1, out=valid)
                np.isnan(rl2, out=b1)
                valid |= b1
                np.logical_not(valid, out=valid)
                all_val = bool(valid.all())

                phi12 = fpool[0, :m]
                np.subtract(la2, la1, out=phi12)
                phi12 *= _DEG2RAD

                d = fpool[1, :m]
                np.subtract(rl2, rl1, out=d)
                v_ts = fpool[2, :m]
                np.add(d, rl1, out=v_ts)
                t = fpool[3, :m]
                np.subtract(d, v_ts, out=t)
                np.subtract(-rl1, t, out=t)
                t += rl2 - v_ts

                b2 = bpool[2, :m]
                np.abs(d, out=fpool[4, :m])
                np.greater(fpool[4, :m], 180.0, out=b2)
                if bool(b2.any()):
                    dr = d - 360.0 * np.rint(d / 360.0)
                    d2 = dr + t
                    v2 = d2 - dr
                    t2 = (dr - (d2 - v2)) + (t - v2)
                    np.copyto(d, d2, where=b2)
                    np.copyto(t, t2, where=b2)

                np.abs(d, out=fpool[4, :m])
                tie = bpool[3, :m]
                np.equal(d, 0.0, out=tie)
                np.equal(fpool[4, :m], 180.0, out=b2)
                tie |= b2
                if bool(tie.any()):
                    sign_src = np.where(t != 0.0, -t, lo2 - lo1)
                    np.copyto(d, np.copysign(d, sign_src), where=tie)

                lam12 = fpool[1, :m]
                lam12 += t
                lam12 *= _DEG2RAD
                np.equal(lo1, lo2, out=b2)
                if bool(b2.any()):
                    lam12[b2] = 0.0

                y1, x1, ixc1, c2_1, s2_1, rp1 = (
                    su[:, 5],
                    su[:, 6],
                    su[:, 7],
                    su[:, 8],
                    su[:, 9],
                    su[:, 10],
                )
                y2, x2, ixc2, c2_2, s2_2 = sv[:, 5], sv[:, 6], sv[:, 7], sv[:, 8], sv[:, 9]

                x_bar, dx, d2q_dx, z_bar, dz = (
                    fpool[2, :m],
                    fpool[3, :m],
                    fpool[4, :m],
                    fpool[5, :m],
                    fpool[6, :m],
                )
                t0, t1, t2_a, t3, t4, t5, t6 = (
                    fpool[7, :m],
                    fpool[8, :m],
                    fpool[9, :m],
                    fpool[10, :m],
                    fpool[11, :m],
                    fpool[12, :m],
                    fpool[13, :m],
                )
                _dclenshaw_setup_from_cs_inplace(
                    y1,
                    x1,
                    y2,
                    x2,
                    c2_1,
                    s2_1,
                    c2_2,
                    s2_2,
                    phi12,
                    x_bar,
                    dx,
                    d2q_dx,
                    z_bar,
                    dz,
                    t0,
                    t1,
                    t2_a,
                    b1,
                )
                chi12 = t2_a
                _dclenshaw_eval6_inplace(
                    cp_t, x_bar, dx, d2q_dx, z_bar, dz, chi12, t3, t4, t5, t6, t0, t1
                )
                chi12 += 1.0
                chi12 *= phi12
                psi12 = t3
                np.multiply(chi12, 0.5, out=psi12)
                np.tan(psi12, out=psi12)
                np.add(ixc1, ixc2, out=t0)
                psi12 *= t0
                np.arcsinh(psi12, out=psi12)

                same_pole = (su[:, 4] != 0.0) & (la1 == la2)
                has_same_pole = bool(same_pole.any())
                if has_same_pole:
                    psi12[same_pole] = 0.0

                if need_azi and az_out is not None:
                    az_blk = az_out[s0:s1]
                    np.add(lam12, 0.0, out=lam12)
                    np.add(psi12, 0.0, out=psi12)
                    _atan2d_wrap360_inplace(lam12, psi12, az_blk, t0, t1, t4, t5, b1, b2)
                    z_psi = (psi12 == 0.0) & (lam12 == 0.0)
                    if has_same_pole:
                        z_psi &= ~same_pole
                    if bool(z_psi.any()):
                        az_blk[z_psi] = 0.0
                    if not all_val:
                        az_blk[~valid] = _NAN

                if need_dist and s_out is not None:
                    mu12 = t2_a
                    _dclenshaw_eval6_inplace(
                        mp_t,
                        x_bar,
                        dx,
                        d2q_dx,
                        z_bar,
                        dz,
                        mu12,
                        t4,
                        t5,
                        t6,
                        t0,
                        t1,
                        fpool[14, :m],
                    )
                    mu12 += 1.0
                    mu12 *= phi12
                    s_blk = s_out[s0:s1]
                    zonal = (np.abs(phi12) < 1e-100) | (psi12 == 0.0) | same_pole
                    polar = np.isinf(psi12)
                    safe_psi = np.where(zonal | polar, 1.0, psi12)
                    np.hypot(lam12, safe_psi, out=s_blk)
                    s_blk *= _RQ
                    s_blk *= np.abs(mu12 / safe_psi)
                    if bool(zonal.any()):
                        s_blk[zonal] = rp1[zonal] * np.abs(lam12[zonal])
                    if bool(polar.any()):
                        s_blk[polar] = _RQ * np.abs(mu12[polar])
                    s_blk += 0.0
                    if not all_val:
                        s_blk[~valid] = _NAN


def _table_eval_edges_numpy(
    state: FloatArray,
    u_flat: NDArray[np.intp],
    v_flat: NDArray[np.intp],
    *,
    need_azi: bool,
    need_dist: bool,
    out_azi: FloatArray | None = None,
    out_s12: FloatArray | None = None,
    threads: int | None = None,
) -> tuple[FloatArray | None, FloatArray | None]:
    """Evaluate indexed edges from precomputed `(V, 11)` state with pooled scratch & threading."""
    e = u_flat.shape[0]
    az_out = out_azi if (out_azi is not None or not need_azi) else np.empty(e, dtype=np.float64)
    s_out = out_s12 if (out_s12 is not None or not need_dist) else np.empty(e, dtype=np.float64)
    if e == 0:
        return az_out, s_out

    workers = _effective_rhumb_workers(threads, e)
    n_tiles = (e + _TABLE_CHUNK - 1) // _TABLE_CHUNK
    actual_w = min(workers, n_tiles)
    if actual_w > 1:
        ranges = [
            (
                ((i * n_tiles) // actual_w) * _TABLE_CHUNK,
                min(e, (((i + 1) * n_tiles) // actual_w) * _TABLE_CHUNK),
            )
            for i in range(actual_w)
        ]
        ranges = [(lo, hi) for lo, hi in ranges if lo < hi]
        run_in_pool(
            lambda r: _table_eval_edges_range_numpy(
                state,
                u_flat,
                v_flat,
                r[0],
                r[1],
                need_azi=need_azi,
                need_dist=need_dist,
                az_out=az_out,
                s_out=s_out,
            ),
            ranges,
        )
    else:
        _table_eval_edges_range_numpy(
            state,
            u_flat,
            v_flat,
            0,
            e,
            need_azi=need_azi,
            need_dist=need_dist,
            az_out=az_out,
            s_out=s_out,
        )
    return az_out, s_out


def _table_eval_1tok_range_numpy(
    u_state: FloatArray,
    target_state: FloatArray,
    v_idx: NDArray[np.intp] | None,
    start: int,
    stop: int,
    *,
    need_azi: bool,
    need_dist: bool,
    az_out: FloatArray | None,
    s_out: FloatArray | None,
) -> None:
    """Hoisted pure-NumPy `1 -> K` evaluator reading `u_state` once as scalars.

    Writes results for target elements `[start, stop)` into `az_out[0 : stop - start]` /
    `s_out[0 : stop - start]`. When `v_idx is None`, reads `target_state[start:stop]`
    directly as a contiguous slice with zero index gather.
    """
    from dromic._auxlat import _dclenshaw_eval6_inplace, _dclenshaw_setup_from_cs_inplace

    total = stop - start
    if total <= 0:
        return
    la1 = float(u_state[0])
    lo1 = float(u_state[1])
    rl1 = float(u_state[3])
    if math.isnan(rl1):
        if need_azi and az_out is not None:
            az_out[:total] = _NAN
        if need_dist and s_out is not None:
            s_out[:total] = _NAN
        return

    u_is_pole = float(u_state[4]) != 0.0
    y1 = float(u_state[5])
    x1 = float(u_state[6])
    ixc1 = float(u_state[7])
    c2_1 = float(u_state[8])
    s2_1 = float(u_state[9])
    rp1 = float(u_state[10])
    w = min(total, _TABLE_CHUNK)
    cp_t = (_CP1, _CP2, _CP3, _CP4, _CP5, _CP6)
    mp_t = (_MP1, _MP2, _MP3, _MP4, _MP5, _MP6)

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        with _WorkspaceLease(15, 4, w) as (fpool, bpool):
            for s0 in range(start, stop, w):
                s1 = min(s0 + w, stop)
                m = s1 - s0
                o0 = s0 - start
                o1 = s1 - start
                sv = target_state[s0:s1] if v_idx is None else target_state[v_idx[s0:s1]]
                la2 = sv[:, 0]
                lo2 = sv[:, 1]
                rl2 = sv[:, 3]

                valid = bpool[0, :m]
                np.isnan(rl2, out=valid)
                np.logical_not(valid, out=valid)
                all_val = bool(valid.all())

                phi12 = fpool[0, :m]
                np.subtract(la2, la1, out=phi12)
                phi12 *= _DEG2RAD

                d = fpool[1, :m]
                np.subtract(rl2, rl1, out=d)
                v_ts = fpool[2, :m]
                np.add(d, rl1, out=v_ts)
                t = fpool[3, :m]
                np.subtract(d, v_ts, out=t)
                np.subtract(-rl1, t, out=t)
                t += rl2 - v_ts

                b2 = bpool[2, :m]
                np.abs(d, out=fpool[4, :m])
                np.greater(fpool[4, :m], 180.0, out=b2)
                if bool(b2.any()):
                    dr = d - 360.0 * np.rint(d / 360.0)
                    d2 = dr + t
                    v2 = d2 - dr
                    t2 = (dr - (d2 - v2)) + (t - v2)
                    np.copyto(d, d2, where=b2)
                    np.copyto(t, t2, where=b2)

                np.abs(d, out=fpool[4, :m])
                tie = bpool[3, :m]
                np.equal(d, 0.0, out=tie)
                np.equal(fpool[4, :m], 180.0, out=b2)
                tie |= b2
                if bool(tie.any()):
                    sign_src = np.where(t != 0.0, -t, lo2 - lo1)
                    np.copyto(d, np.copysign(d, sign_src), where=tie)

                lam12 = fpool[1, :m]
                lam12 += t
                lam12 *= _DEG2RAD
                np.equal(lo2, lo1, out=b2)
                if bool(b2.any()):
                    lam12[b2] = 0.0

                y2, x2, ixc2, c2_2, s2_2 = sv[:, 5], sv[:, 6], sv[:, 7], sv[:, 8], sv[:, 9]
                x_bar, dx, d2q_dx, z_bar, dz = (
                    fpool[2, :m],
                    fpool[3, :m],
                    fpool[4, :m],
                    fpool[5, :m],
                    fpool[6, :m],
                )
                t0, t1, t2_a, t3, t4, t5, t6 = (
                    fpool[7, :m],
                    fpool[8, :m],
                    fpool[9, :m],
                    fpool[10, :m],
                    fpool[11, :m],
                    fpool[12, :m],
                    fpool[13, :m],
                )
                b1 = bpool[1, :m]
                _dclenshaw_setup_from_cs_inplace(
                    np.broadcast_to(y1, (m,)),
                    np.broadcast_to(x1, (m,)),
                    y2,
                    x2,
                    np.broadcast_to(c2_1, (m,)),
                    np.broadcast_to(s2_1, (m,)),
                    c2_2,
                    s2_2,
                    phi12,
                    x_bar,
                    dx,
                    d2q_dx,
                    z_bar,
                    dz,
                    t0,
                    t1,
                    t2_a,
                    b1,
                )
                chi12 = t2_a
                _dclenshaw_eval6_inplace(
                    cp_t, x_bar, dx, d2q_dx, z_bar, dz, chi12, t3, t4, t5, t6, t0, t1
                )
                chi12 += 1.0
                chi12 *= phi12
                psi12 = t3
                np.multiply(chi12, 0.5, out=psi12)
                np.tan(psi12, out=psi12)
                np.add(ixc1, ixc2, out=t0)
                psi12 *= t0
                np.arcsinh(psi12, out=psi12)

                same_pole = (la2 == la1) if u_is_pole else None
                has_same_pole = same_pole is not None and bool(same_pole.any())
                if same_pole is not None and has_same_pole:
                    psi12[same_pole] = 0.0

                if need_azi and az_out is not None:
                    az_blk = az_out[o0:o1]
                    np.add(lam12, 0.0, out=lam12)
                    np.add(psi12, 0.0, out=psi12)
                    _atan2d_wrap360_inplace(lam12, psi12, az_blk, t0, t1, t4, t5, b1, b2)
                    z_psi = (psi12 == 0.0) & (lam12 == 0.0)
                    if same_pole is not None and has_same_pole:
                        z_psi &= ~same_pole
                    if bool(z_psi.any()):
                        az_blk[z_psi] = 0.0
                    if not all_val:
                        az_blk[~valid] = _NAN

                if need_dist and s_out is not None:
                    mu12 = t2_a
                    _dclenshaw_eval6_inplace(
                        mp_t,
                        x_bar,
                        dx,
                        d2q_dx,
                        z_bar,
                        dz,
                        mu12,
                        t4,
                        t5,
                        t6,
                        t0,
                        t1,
                        fpool[14, :m],
                    )
                    mu12 += 1.0
                    mu12 *= phi12
                    s_blk = s_out[o0:o1]
                    zonal = (np.abs(phi12) < 1e-100) | (psi12 == 0.0)
                    if same_pole is not None and has_same_pole:
                        zonal |= same_pole
                    polar = np.isinf(psi12)
                    safe_psi = np.where(zonal | polar, 1.0, psi12)
                    np.hypot(lam12, safe_psi, out=s_blk)
                    s_blk *= _RQ
                    s_blk *= np.abs(mu12 / safe_psi)
                    if bool(zonal.any()):
                        s_blk[zonal] = rp1 * np.abs(lam12[zonal])
                    if bool(polar.any()):
                        s_blk[polar] = _RQ * np.abs(mu12[polar])
                    s_blk += 0.0
                    if not all_val:
                        s_blk[~valid] = _NAN


def _table_eval_1tok_numpy(
    u_state: FloatArray,
    target_state: FloatArray,
    v_idx: NDArray[np.intp],
    *,
    need_azi: bool,
    need_dist: bool,
    out_azi: FloatArray | None = None,
    out_s12: FloatArray | None = None,
    threads: int | None = None,
) -> tuple[FloatArray | None, FloatArray | None]:
    """Hoisted `1 -> K` pure-NumPy evaluator with pooled scratch and optional `run_in_pool`."""
    n = v_idx.shape[0]
    az_out = out_azi if (out_azi is not None or not need_azi) else np.empty(n, dtype=np.float64)
    s_out = out_s12 if (out_s12 is not None or not need_dist) else np.empty(n, dtype=np.float64)
    if n == 0:
        return az_out, s_out

    workers = _effective_rhumb_workers(threads, n)
    n_tiles = (n + _TABLE_CHUNK - 1) // _TABLE_CHUNK
    actual_w = min(workers, n_tiles)
    if actual_w > 1:
        ranges = [
            (
                ((i * n_tiles) // actual_w) * _TABLE_CHUNK,
                min(n, (((i + 1) * n_tiles) // actual_w) * _TABLE_CHUNK),
            )
            for i in range(actual_w)
        ]
        ranges = [(lo, hi) for lo, hi in ranges if lo < hi]
        run_in_pool(
            lambda r: _table_eval_1tok_range_numpy(
                u_state,
                target_state,
                v_idx,
                r[0],
                r[1],
                need_azi=need_azi,
                need_dist=need_dist,
                az_out=az_out[r[0] : r[1]] if az_out is not None else None,
                s_out=s_out[r[0] : r[1]] if s_out is not None else None,
            ),
            ranges,
        )
    else:
        _table_eval_1tok_range_numpy(
            u_state,
            target_state,
            v_idx,
            0,
            n,
            need_azi=need_azi,
            need_dist=need_dist,
            az_out=az_out,
            s_out=s_out,
        )
    return az_out, s_out


def _build_table_ecef_numpy(state: FloatArray) -> FloatArray:
    """Build `(V, 3)` WGS84 ECEF strictly from pre-reduced `state[:, 3]` (`rem_lon`)."""
    v = state.shape[0]
    xyz: FloatArray = np.empty((v, 3), dtype=np.float64)
    if v == 0:
        return xyz
    rem_lon = state[:, 3]
    valid = ~np.isnan(rem_lon)
    all_val = bool(valid.all())
    with np.errstate(invalid="ignore"):
        lo_rad = (rem_lon if all_val else np.where(valid, rem_lon, 0.0)) * _DEG2RAD
        yp = state[:, 5] if all_val else np.where(valid, state[:, 5], 0.0)
        r_par = state[:, 10] if all_val else np.where(valid, state[:, 10], 0.0)
        n_rad = _A / np.sqrt(1.0 - _E2 * yp * yp)
        xyz[:, 0] = r_par * np.cos(lo_rad)
        xyz[:, 1] = r_par * np.sin(lo_rad)
        xyz[:, 2] = (n_rad * _ONE_M_E2) * yp
    if not all_val:
        xyz[~valid] = _NAN
    return xyz


def _point_to_ecef_scalar(lat: float, lon: float) -> tuple[float, float, float]:
    """Exact WGS84 scalar `(lat, lon)` -> `(x, y, z)` ECEF (meters) via quadrant reduction."""
    y, x = _sincosd_lat_f(lat)
    s_lo, c_lo = _sincosd_f(lon)
    n_rad = _A / _sqrt(1.0 - _E2 * y * y)
    r_par = n_rad * x
    return r_par * c_lo, r_par * s_lo, (n_rad * _ONE_M_E2) * y


def _table_pdist_row_strip_numpy(
    state: FloatArray,
    row_start: int,
    row_end: int,
    cond: FloatArray | None,
    mat: FloatArray | None,
) -> None:
    """Stream upper-triangle rows `[row_start, row_end)` reusing precomputed table state."""
    m = state.shape[0]
    scratch = np.empty(max(1, m - 1 - row_start), dtype=np.float64) if mat is not None else None
    for i in range(row_start, row_end):
        row_len = m - 1 - i
        if row_len == 0:
            continue
        if cond is not None:
            off = i * (2 * m - i - 1) // 2
            _table_eval_1tok_range_numpy(
                state[i],
                state,
                None,
                i + 1,
                m,
                need_azi=False,
                need_dist=True,
                az_out=None,
                s_out=cond[off : off + row_len],
            )
        if mat is not None and scratch is not None:
            buf = scratch[:row_len]
            _table_eval_1tok_range_numpy(
                state[i],
                state,
                None,
                i + 1,
                m,
                need_azi=False,
                need_dist=True,
                az_out=None,
                s_out=buf,
            )
            mat[i, i + 1 :] = buf
            mat[i + 1 :, i] = buf


def _table_pdist_numpy(
    state: FloatArray,
    *,
    condensed: bool,
    out: FloatArray | None,
    threads: int | None,
) -> FloatArray:
    """Pairwise WGS84 rhumb distances from packed `(V, 11)` state in pure NumPy."""
    m = state.shape[0]
    k_pairs = (m * (m - 1)) // 2
    expected_shape: tuple[int, ...] = (k_pairs,) if condensed else (m, m)
    out_arr = _validate_out1(out, expected_shape) if out is not None else None

    if condensed:
        cond = out_arr if out_arr is not None else np.empty(k_pairs, dtype=np.float64)
        if k_pairs == 0:
            return cond
        _run_table_pdist_numpy(state, m, k_pairs, threads, cond, None)
        return cond

    mat = out_arr if out_arr is not None else np.empty((m, m), dtype=np.float64)
    if m == 0:
        return mat
    np.fill_diagonal(mat, np.where(np.isnan(state[:, 3]), _NAN, 0.0))
    if k_pairs == 0:
        return mat
    _run_table_pdist_numpy(state, m, k_pairs, threads, None, mat)
    return mat


def _run_table_pdist_numpy(
    state: FloatArray,
    m: int,
    k_pairs: int,
    threads: int | None,
    cond: FloatArray | None,
    mat: FloatArray | None,
) -> None:
    workers = min(_effective_rhumb_workers(threads, k_pairs), m - 1)
    if workers > 1:
        cuts = [0]
        target_step = k_pairs / workers
        acc = 0
        next_t = target_step
        for i in range(m - 1):
            acc += m - 1 - i
            if acc >= next_t and len(cuts) < workers:
                cuts.append(i + 1)
                next_t += target_step
        cuts.append(m - 1)
        strips = [(cuts[t], cuts[t + 1]) for t in range(len(cuts) - 1) if cuts[t] < cuts[t + 1]]
        run_in_pool(lambda r: _table_pdist_row_strip_numpy(state, r[0], r[1], cond, mat), strips)
    else:
        _table_pdist_row_strip_numpy(state, 0, m - 1, cond, mat)


class RhumbPointTable:
    """Precomputed packed `(V, 11)` WGS84 vertex table for indexed graph & spatial routing queries.

    Precomputes per-vertex trigonometry and auxiliary-latitude terms once for `V` nodes
    in the exact 11-float layout consumed by `RhumbPoint` and `dromic.numba`, enabling
    fast indexed edge evaluation (`distance_edges`, `inverse_edges`, `azimuth_edges`),
    single-source `1 -> K` neighbor relaxation (`distance_from`, `inverse_from`,
    `azimuth_from`), pairwise matrices (`pdist`, `cdist`), and provable 3-D ECEF
    chord-prefiltered spatial queries (`within_radius`, `nearest_k`).

    Examples
    --------
    >>> import dromic
    >>> tbl = dromic.RhumbPointTable([0.0, 0.0, 1.0], [0.0, 1.0, 1.0])
    >>> [round(float(x), 2) for x in tbl.distance_edges([0, 1], [1, 2])]
    [111319.49, 110574.39]
    """

    __slots__ = (
        "_ecef",
        "_ecef_index",
        "_ecef_lock",
        "_lats",
        "_lons",
        "_spatial_queries",
        "_state",
    )

    def __init__(self, lats: ArrayLike, lons: ArrayLike) -> None:
        la = np.ascontiguousarray(_as_float64_masked_safe(lats), dtype=np.float64)
        lo = np.ascontiguousarray(_as_float64_masked_safe(lons), dtype=np.float64)
        if la.ndim != 1 or lo.ndim != 1 or la.shape != lo.shape:
            raise ValueError(
                f"lats and lons must be 1-D arrays of equal length, got {la.shape} and {lo.shape}."
            )
        la = la.copy()
        lo = lo.copy()
        la.flags.writeable = False
        lo.flags.writeable = False
        self._lats: FloatArray = la
        self._lons: FloatArray = lo
        self._ecef: FloatArray | None = None
        self._ecef_index: Any = None
        self._spatial_queries: int = 0
        self._ecef_lock = threading.Lock()

        lb = _active_lines_bundle()
        if lb.table_build is not None:
            st: FloatArray = lb.table_build(
                la, lo, parallel=lb.parallel, parallel_threshold=lb.parallel_threshold
            )
        else:
            st = _build_point_table_numpy(la, lo)
        st.flags.writeable = False
        self._state: FloatArray = st

    @property
    def lats(self) -> FloatArray:
        """Read-only 1-D float64 vertex latitudes in degrees."""
        return self._lats

    @property
    def lons(self) -> FloatArray:
        """Read-only 1-D float64 vertex longitudes in degrees."""
        return self._lons

    @property
    def state(self) -> FloatArray:
        """Read-only `(V, 11)` packed float64 state array compatible with `dromic.numba`."""
        return self._state

    def __len__(self) -> int:
        return int(self._lats.shape[0])

    def __repr__(self) -> str:
        return f"RhumbPointTable(n_points={len(self)})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RhumbPointTable):
            return NotImplemented
        return np.array_equal(self._lats, other._lats, equal_nan=True) and np.array_equal(
            self._lons, other._lons, equal_nan=True
        )

    def __reduce__(self) -> tuple[type[RhumbPointTable], tuple[FloatArray, FloatArray]]:
        return (RhumbPointTable, (self._lats.copy(), self._lons.copy()))

    def _validate_single_index(self, u: SupportsIndex) -> int:
        if isinstance(u, bool):
            raise TypeError("Vertex index must be an integer, not bool.")
        iu = operator.index(u)
        v = len(self)
        if iu < 0 or iu >= v:
            raise IndexError(f"Vertex index {iu} out of bounds for table of length {v}.")
        return iu

    def _get_ecef(self) -> FloatArray:
        """Lazily build and cache read-only `(V, 3)` WGS84 ECEF coordinates."""
        ecef = self._ecef
        if ecef is not None:
            return ecef
        with self._ecef_lock:
            ecef = self._ecef
            if ecef is None:
                lb = _active_lines_bundle()
                if lb.table_build_ecef is not None:
                    xyz: FloatArray = lb.table_build_ecef(
                        self._state,
                        parallel=lb.parallel,
                        parallel_threshold=lb.parallel_threshold,
                    )
                else:
                    xyz = _build_table_ecef_numpy(self._state)
                xyz.flags.writeable = False
                self._ecef = xyz
                ecef = xyz
        return ecef

    def _get_ecef_index(self, lb: _LinesBundle, ecef: FloatArray) -> Any:
        """Lazily build and cache an immutable 3-D ECEF BVH on multi-query workloads (V >= 1024)."""
        idx = self._ecef_index
        if idx is not None:
            return idx
        build_fn = lb.table_build_ecef_index
        if build_fn is None or len(self) < 1024:
            return None
        with self._ecef_lock:
            idx = self._ecef_index
            if idx is not None:
                return idx
            self._spatial_queries += 1
            if self._spatial_queries < 2:
                return None
            idx = build_fn(ecef)
            self._ecef_index = idx
        return idx

    def distance_edges(
        self,
        u_idx: ArrayLike,
        v_idx: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray:
        """Evaluate rhumb distances (m) for indexed edges `(u_idx[k] -> v_idx[k])`."""
        _check_rhumb_threads(threads)
        v = len(self)
        u_arr = _check_idx_array(u_idx, v, "u_idx")
        v_arr = _check_idx_array(v_idx, v, "v_idx")
        u_b, v_b = (
            (u_arr, v_arr) if u_arr.shape == v_arr.shape else np.broadcast_arrays(u_arr, v_arr)
        )
        shape = u_b.shape
        out_arr = (
            _validate_out1(out, shape) if out is not None else np.empty(shape, dtype=np.float64)
        )
        n = u_b.size
        if n == 0:
            return out_arr
        u_f = np.ascontiguousarray(u_b, dtype=np.intp).reshape(-1)
        v_f = np.ascontiguousarray(v_b, dtype=np.intp).reshape(-1)
        out_f = out_arr.reshape(-1)

        lb = _active_lines_bundle()
        if lb.table_dist_edges is not None:
            use_par = lb.parallel if threads is None else (threads > 1)
            if lb.accepts_threads:
                lb.table_dist_edges(
                    self._state,
                    u_f,
                    v_f,
                    out_f,
                    use_par,
                    lb.parallel_threshold,
                    None if threads is None else int(threads),
                )
            else:
                lb.table_dist_edges(
                    self._state,
                    u_f,
                    v_f,
                    out_f,
                    parallel=use_par,
                    parallel_threshold=lb.parallel_threshold,
                )
        else:
            _table_eval_edges_numpy(
                self._state,
                u_f,
                v_f,
                need_azi=False,
                need_dist=True,
                out_s12=out_f,
                threads=threads,
            )
        return out_arr

    def inverse_edges(
        self,
        u_idx: ArrayLike,
        v_idx: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Evaluate `(azi, s12)` for indexed edges `(u_idx[k] -> v_idx[k])`."""
        _check_rhumb_threads(threads)
        v = len(self)
        u_arr = _check_idx_array(u_idx, v, "u_idx")
        v_arr = _check_idx_array(v_idx, v, "v_idx")
        u_b, v_b = (
            (u_arr, v_arr) if u_arr.shape == v_arr.shape else np.broadcast_arrays(u_arr, v_arr)
        )
        shape = u_b.shape
        if out is not None:
            out_azi, out_s12 = _validate_out2(out, shape)
        else:
            out_azi = np.empty(shape, dtype=np.float64)
            out_s12 = np.empty(shape, dtype=np.float64)
        n = u_b.size
        if n == 0:
            return out_azi, out_s12
        u_f = np.ascontiguousarray(u_b, dtype=np.intp).reshape(-1)
        v_f = np.ascontiguousarray(v_b, dtype=np.intp).reshape(-1)
        az_f = out_azi.reshape(-1)
        s_f = out_s12.reshape(-1)

        lb = _active_lines_bundle()
        if lb.table_inv_edges is not None:
            use_par = lb.parallel if threads is None else (threads > 1)
            if lb.accepts_threads:
                lb.table_inv_edges(
                    self._state,
                    u_f,
                    v_f,
                    az_f,
                    s_f,
                    use_par,
                    lb.parallel_threshold,
                    None if threads is None else int(threads),
                )
            else:
                lb.table_inv_edges(
                    self._state,
                    u_f,
                    v_f,
                    az_f,
                    s_f,
                    parallel=use_par,
                    parallel_threshold=lb.parallel_threshold,
                )
        else:
            _table_eval_edges_numpy(
                self._state,
                u_f,
                v_f,
                need_azi=True,
                need_dist=True,
                out_azi=az_f,
                out_s12=s_f,
                threads=threads,
            )
        return out_azi, out_s12

    def azimuth_edges(
        self,
        u_idx: ArrayLike,
        v_idx: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray:
        """Evaluate constant rhumb azimuths `[0, 360)` for indexed edges `(u_idx -> v_idx)`."""
        _check_rhumb_threads(threads)
        v = len(self)
        u_arr = _check_idx_array(u_idx, v, "u_idx")
        v_arr = _check_idx_array(v_idx, v, "v_idx")
        u_b, v_b = (
            (u_arr, v_arr) if u_arr.shape == v_arr.shape else np.broadcast_arrays(u_arr, v_arr)
        )
        shape = u_b.shape
        out_arr = (
            _validate_out1(out, shape) if out is not None else np.empty(shape, dtype=np.float64)
        )
        n = u_b.size
        if n == 0:
            return out_arr
        u_f = np.ascontiguousarray(u_b, dtype=np.intp).reshape(-1)
        v_f = np.ascontiguousarray(v_b, dtype=np.intp).reshape(-1)
        az_f = out_arr.reshape(-1)

        lb = _active_lines_bundle()
        if lb.table_azi_edges is not None:
            use_par = lb.parallel if threads is None else (threads > 1)
            if lb.accepts_threads:
                lb.table_azi_edges(
                    self._state,
                    u_f,
                    v_f,
                    az_f,
                    use_par,
                    lb.parallel_threshold,
                    None if threads is None else int(threads),
                )
            else:
                lb.table_azi_edges(
                    self._state,
                    u_f,
                    v_f,
                    az_f,
                    parallel=use_par,
                    parallel_threshold=lb.parallel_threshold,
                )
        else:
            _table_eval_edges_numpy(
                self._state,
                u_f,
                v_f,
                need_azi=True,
                need_dist=False,
                out_azi=az_f,
                threads=threads,
            )
        return out_arr

    def distance_from(
        self,
        u: SupportsIndex,
        v_idx: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray:
        """Evaluate `1 -> K` rhumb distances (m) from vertex `u` to neighbor indices `v_idx`."""
        _check_rhumb_threads(threads)
        iu = self._validate_single_index(u)
        v_arr = _check_idx_array(v_idx, len(self), "v_idx")
        shape = v_arr.shape
        out_arr = (
            _validate_out1(out, shape) if out is not None else np.empty(shape, dtype=np.float64)
        )
        n = v_arr.size
        if n == 0:
            return out_arr
        v_f = v_arr.reshape(-1)
        out_f = out_arr.reshape(-1)

        lb = _active_lines_bundle()
        if lb.table_dist_1tok is not None:
            use_par = lb.parallel if threads is None else (threads > 1)
            if lb.accepts_threads:
                lb.table_dist_1tok(
                    self._state[iu],
                    self._state,
                    v_f,
                    out_f,
                    use_par,
                    lb.parallel_threshold,
                    None if threads is None else int(threads),
                )
            else:
                lb.table_dist_1tok(
                    self._state[iu],
                    self._state,
                    v_f,
                    out_f,
                    parallel=use_par,
                    parallel_threshold=lb.parallel_threshold,
                )
        else:
            _table_eval_1tok_numpy(
                self._state[iu],
                self._state,
                v_f,
                need_azi=False,
                need_dist=True,
                out_s12=out_f,
                threads=threads,
            )
        return out_arr

    def inverse_from(
        self,
        u: SupportsIndex,
        v_idx: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
        threads: int | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Evaluate `1 -> K` `(azi, s12)` from vertex `u` to neighbor indices `v_idx`."""
        _check_rhumb_threads(threads)
        iu = self._validate_single_index(u)
        v_arr = _check_idx_array(v_idx, len(self), "v_idx")
        shape = v_arr.shape
        if out is not None:
            out_azi, out_s12 = _validate_out2(out, shape)
        else:
            out_azi = np.empty(shape, dtype=np.float64)
            out_s12 = np.empty(shape, dtype=np.float64)
        n = v_arr.size
        if n == 0:
            return out_azi, out_s12
        v_f = v_arr.reshape(-1)
        az_f = out_azi.reshape(-1)
        s_f = out_s12.reshape(-1)

        lb = _active_lines_bundle()
        if lb.table_inv_1tok is not None:
            use_par = lb.parallel if threads is None else (threads > 1)
            if lb.accepts_threads:
                lb.table_inv_1tok(
                    self._state[iu],
                    self._state,
                    v_f,
                    az_f,
                    s_f,
                    use_par,
                    lb.parallel_threshold,
                    None if threads is None else int(threads),
                )
            else:
                lb.table_inv_1tok(
                    self._state[iu],
                    self._state,
                    v_f,
                    az_f,
                    s_f,
                    parallel=use_par,
                    parallel_threshold=lb.parallel_threshold,
                )
        else:
            _table_eval_1tok_numpy(
                self._state[iu],
                self._state,
                v_f,
                need_azi=True,
                need_dist=True,
                out_azi=az_f,
                out_s12=s_f,
                threads=threads,
            )
        return out_azi, out_s12

    def azimuth_from(
        self,
        u: SupportsIndex,
        v_idx: ArrayLike,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray:
        """Evaluate `1 -> K` constant rhumb azimuths `[0, 360)` from vertex `u` to `v_idx`."""
        _check_rhumb_threads(threads)
        iu = self._validate_single_index(u)
        v_arr = _check_idx_array(v_idx, len(self), "v_idx")
        shape = v_arr.shape
        out_arr = (
            _validate_out1(out, shape) if out is not None else np.empty(shape, dtype=np.float64)
        )
        n = v_arr.size
        if n == 0:
            return out_arr
        v_f = v_arr.reshape(-1)
        az_f = out_arr.reshape(-1)

        lb = _active_lines_bundle()
        if lb.table_azi_1tok is not None:
            use_par = lb.parallel if threads is None else (threads > 1)
            if lb.accepts_threads:
                lb.table_azi_1tok(
                    self._state[iu],
                    self._state,
                    v_f,
                    az_f,
                    use_par,
                    lb.parallel_threshold,
                    None if threads is None else int(threads),
                )
            else:
                lb.table_azi_1tok(
                    self._state[iu],
                    self._state,
                    v_f,
                    az_f,
                    parallel=use_par,
                    parallel_threshold=lb.parallel_threshold,
                )
        else:
            _table_eval_1tok_numpy(
                self._state[iu],
                self._state,
                v_f,
                need_azi=True,
                need_dist=False,
                out_azi=az_f,
                threads=threads,
            )
        return out_arr

    def pdist(
        self,
        *,
        condensed: bool = False,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray:
        """Compute symmetric pairwise WGS84 rhumb distances (m) reusing precomputed vertex state."""
        _check_rhumb_threads(threads)
        lb = _active_lines_bundle()
        if lb.table_pdist is not None:
            use_par = lb.parallel if threads is None else (threads > 1)
            if lb.accepts_threads:
                res_r: FloatArray = lb.table_pdist(
                    self._state,
                    condensed,
                    out,
                    use_par,
                    lb.parallel_threshold,
                    None if threads is None else int(threads),
                )
                return res_r
            res: FloatArray = lb.table_pdist(
                self._state,
                condensed=condensed,
                out=out,
                parallel=use_par,
                parallel_threshold=lb.parallel_threshold,
            )
            return res
        return _table_pdist_numpy(self._state, condensed=condensed, out=out, threads=threads)

    def cdist(
        self,
        other: RhumbPointTable,
        *,
        out: FloatArray | None = None,
        threads: int | None = None,
    ) -> FloatArray:
        """Compute `(M, N)` pairwise WGS84 rhumb distances (m) against another `RhumbPointTable`."""
        if not isinstance(other, RhumbPointTable):
            raise TypeError(f"other must be a RhumbPointTable, got {type(other).__name__}.")
        _check_rhumb_threads(threads)
        m = len(self)
        n = len(other)
        out_arr = (
            _validate_out1(out, (m, n)) if out is not None else np.empty((m, n), dtype=np.float64)
        )
        if m == 0 or n == 0:
            return out_arr

        lb = _active_lines_bundle()
        if lb.table_cdist is not None:
            use_par = lb.parallel if threads is None else (threads > 1)
            res_cd: FloatArray = lb.table_cdist(
                self._state,
                other._state,
                out_arr,
                use_par,
                lb.parallel_threshold,
                None if threads is None else int(threads),
            )
            return res_cd
        if m * n >= _TABLE_CDIST_SOA_THRESHOLD:
            p1 = np.column_stack((self._lats, self._lons))
            p2 = np.column_stack((other._lats, other._lons))
            if lb.table_dist_1tok is not None:
                from dromic._rhumb_numba import rhumb_cdist_numba

                return rhumb_cdist_numba(
                    p1,
                    p2,
                    out=out_arr,
                    parallel=lb.parallel,
                    parallel_threshold=lb.parallel_threshold,
                )
            return rhumb_cdist_numpy(p1, p2, out=out_arr, threads=threads)

        if lb.table_dist_1tok is not None:
            idx_n = np.arange(n, dtype=np.intp)
            for i in range(m):
                lb.table_dist_1tok(
                    self._state[i],
                    other._state,
                    idx_n,
                    out_arr[i],
                    parallel=lb.parallel,
                    parallel_threshold=lb.parallel_threshold,
                )
            return out_arr

        for i in range(m):
            _table_eval_1tok_range_numpy(
                self._state[i],
                other._state,
                None,
                0,
                n,
                need_azi=False,
                need_dist=True,
                az_out=None,
                s_out=out_arr[i],
            )
        return out_arr

    def _eval_query_dists(
        self, lat: float, lon: float, cand: NDArray[np.intp], metric: Literal["rhumb", "geodesic"]
    ) -> FloatArray:
        """Evaluate exact rhumb or geodesic distances from `(lat, lon)` to vertex indices `cand`."""
        if metric == "geodesic":
            m = cand.shape[0]
            return geodesic_distance(
                np.full(m, lat, dtype=np.float64),
                np.full(m, lon, dtype=np.float64),
                self._lats[cand],
                self._lons[cand],
            )
        q_state = RhumbPoint(lat, lon)._get_nb_state()
        out_d = np.empty(cand.shape[0], dtype=np.float64)
        lb = _active_lines_bundle()
        if lb.table_dist_1tok is not None:
            lb.table_dist_1tok(
                q_state,
                self._state,
                cand,
                out_d,
                parallel=lb.parallel,
                parallel_threshold=lb.parallel_threshold,
            )
        else:
            _table_eval_1tok_range_numpy(
                q_state,
                self._state,
                cand,
                0,
                cand.shape[0],
                need_azi=False,
                need_dist=True,
                az_out=None,
                s_out=out_d,
            )
        return out_d

    def within_radius(
        self,
        lat: float,
        lon: float,
        radius_m: float,
        *,
        metric: Literal["rhumb", "geodesic"] = "rhumb",
    ) -> tuple[NDArray[np.intp], FloatArray]:
        """Find all table vertices within `radius_m` (m) of `(lat, lon)`, sorted by distance.

        Uses the exact provable 3-D ECEF chord lower bound
        `||P_i - Q||_ECEF <= d_geodesic <= d_rhumb` to prune unreachable vertices with
        zero false eliminations. Ties break deterministically by ascending vertex index.
        """
        if metric not in ("rhumb", "geodesic"):
            raise ValueError(f"metric must be 'rhumb' or 'geodesic', got {metric!r}.")
        la = float(lat)
        lo = float(lon)
        rad = float(radius_m)
        if (
            not (-90.0 <= la <= 90.0 and _isfinite(lo) and _isfinite(rad) and rad >= 0.0)
            or len(self) == 0
        ):
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)

        ecef = self._get_ecef()
        lb = _active_lines_bundle()
        if metric == "rhumb" and lb.table_within_radius_rhumb is not None:
            ecef_idx = self._get_ecef_index(lb, ecef)
            res_wr: tuple[NDArray[np.intp], FloatArray] = (
                lb.table_within_radius_rhumb(
                    self._state,
                    ecef,
                    la,
                    lo,
                    rad,
                    lb.parallel,
                    lb.parallel_threshold,
                    None,
                    ecef_idx,
                )
                if ecef_idx is not None
                else lb.table_within_radius_rhumb(
                    self._state,
                    ecef,
                    la,
                    lo,
                    rad,
                    lb.parallel,
                    lb.parallel_threshold,
                    None,
                )
            )
            return res_wr
        if metric == "geodesic":
            gb = _active_geodesic_bundle()
            if gb.table_within_radius_geodesic is not None:
                ecef_idx = self._get_ecef_index(lb, ecef)
                res_wg: tuple[NDArray[np.intp], FloatArray] = (
                    gb.table_within_radius_geodesic(
                        self._state,
                        ecef,
                        la,
                        lo,
                        rad,
                        gb.parallel,
                        gb.parallel_threshold,
                        None,
                        ecef_idx,
                    )
                    if ecef_idx is not None
                    else gb.table_within_radius_geodesic(
                        self._state,
                        ecef,
                        la,
                        lo,
                        rad,
                        gb.parallel,
                        gb.parallel_threshold,
                        None,
                    )
                )
                return res_wg

        qx, qy, qz = _point_to_ecef_scalar(la, lo)
        r_guard = rad * (1.0 + 1e-11) + _PREFILTER_SLACK_M
        r_guard_sq = r_guard * r_guard

        if lb.table_within_radius_cands is not None:
            cand: NDArray[np.intp] = lb.table_within_radius_cands(
                ecef,
                qx,
                qy,
                qz,
                r_guard_sq,
                parallel=lb.parallel,
                parallel_threshold=lb.parallel_threshold,
            )
        else:
            with np.errstate(invalid="ignore"):
                dx = ecef[:, 0] - qx
                dy = ecef[:, 1] - qy
                dz = ecef[:, 2] - qz
                c2 = dx * dx + dy * dy + dz * dz
                cand = np.flatnonzero(c2 <= r_guard_sq)

        if cand.size == 0:
            return cand, np.empty(0, dtype=np.float64)

        dists = self._eval_query_dists(la, lo, cand, metric)
        keep = dists <= rad
        idx = cand[keep]
        d_keep = dists[keep]
        if idx.size == 0:
            return idx, d_keep
        order = np.argsort(d_keep, kind="mergesort")
        return idx[order], d_keep[order]

    def nearest_k(
        self,
        lat: float,
        lon: float,
        k: SupportsIndex,
        *,
        metric: Literal["rhumb", "geodesic"] = "rhumb",
    ) -> tuple[NDArray[np.intp], FloatArray]:
        """Find the `k` nearest valid table vertices to `(lat, lon)`, sorted by exact distance.

        Uses 3-D ECEF chord-distance seeding + provable exact refinement (`chord <= R_k`)
        with zero false eliminations and deterministic ascending-index tie-breaking.
        """
        if metric not in ("rhumb", "geodesic"):
            raise ValueError(f"metric must be 'rhumb' or 'geodesic', got {metric!r}.")
        ki = _validate_n_points(k)
        la = float(lat)
        lo = float(lon)
        v = len(self)
        if ki == 0 or v == 0 or not (-90.0 <= la <= 90.0 and _isfinite(lo)):
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)

        ecef = self._get_ecef()
        lb = _active_lines_bundle()
        if metric == "rhumb" and lb.table_nearest_k_rhumb is not None:
            ecef_idx = self._get_ecef_index(lb, ecef)
            res_nk: tuple[NDArray[np.intp], FloatArray] = (
                lb.table_nearest_k_rhumb(
                    self._state,
                    ecef,
                    la,
                    lo,
                    ki,
                    lb.parallel,
                    lb.parallel_threshold,
                    None,
                    ecef_idx,
                )
                if ecef_idx is not None
                else lb.table_nearest_k_rhumb(
                    self._state,
                    ecef,
                    la,
                    lo,
                    ki,
                    lb.parallel,
                    lb.parallel_threshold,
                    None,
                )
            )
            return res_nk
        if metric == "geodesic":
            gb = _active_geodesic_bundle()
            if gb.table_nearest_k_geodesic is not None:
                ecef_idx = self._get_ecef_index(lb, ecef)
                res_ng: tuple[NDArray[np.intp], FloatArray] = (
                    gb.table_nearest_k_geodesic(
                        self._state,
                        ecef,
                        la,
                        lo,
                        ki,
                        gb.parallel,
                        gb.parallel_threshold,
                        None,
                        ecef_idx,
                    )
                    if ecef_idx is not None
                    else gb.table_nearest_k_geodesic(
                        self._state,
                        ecef,
                        la,
                        lo,
                        ki,
                        gb.parallel,
                        gb.parallel_threshold,
                        None,
                    )
                )
                return res_ng

        qx, qy, qz = _point_to_ecef_scalar(la, lo)
        if lb.table_ecef_dist_sq is not None:
            c2: FloatArray = lb.table_ecef_dist_sq(
                ecef,
                qx,
                qy,
                qz,
                parallel=lb.parallel,
                parallel_threshold=lb.parallel_threshold,
            )
        else:
            with np.errstate(invalid="ignore"):
                dx = ecef[:, 0] - qx
                dy = ecef[:, 1] - qy
                dz = ecef[:, 2] - qz
                c2 = dx * dx + dy * dy + dz * dz

        valid_mask = np.isfinite(c2)
        n_valid = int(np.count_nonzero(valid_mask))
        if n_valid == 0:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)

        k_eff = min(ki, n_valid)
        c2_clean = c2 if n_valid == v else np.where(valid_mask, c2, math.inf)
        if k_eff < v:
            init_idx: NDArray[np.intp] = np.argpartition(c2_clean, k_eff - 1)[:k_eff].astype(
                np.intp, copy=False
            )
        else:
            init_idx = np.flatnonzero(valid_mask)

        init_d = self._eval_query_dists(la, lo, init_idx, metric)
        r_max = float(np.max(init_d))
        if _isfinite(r_max):
            r_guard = r_max * (1.0 + 1e-11) + _PREFILTER_SLACK_M
            r_guard_sq = r_guard * r_guard
            with np.errstate(invalid="ignore"):
                cand = np.flatnonzero(c2_clean <= r_guard_sq)
        else:
            cand = np.flatnonzero(valid_mask)

        cand_d = self._eval_query_dists(la, lo, cand, metric)
        order = np.argsort(cand_d, kind="mergesort")[:k_eff]
        return cand[order], cand_d[order]


# ---------------------------------------------------------------------------
# Signed WGS84 Rhumb Cross-Track / Along-Track (`rhumb_cross_track[_scalar]`)
# ---------------------------------------------------------------------------


def rhumb_cross_track_scalar(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    *,
    clamp: bool = False,
) -> tuple[float, float]:
    """Compute scalar signed geodesic distance from `(lat3, lon3)` to a WGS84 rhumb line.

    Finds the closest intercept point `P(s)` along the rhumb line through
    `(lat1, lon1) -> (lat2, lon2)` (bounded to polar termination and primary spiral arm)
    minimizing true WGS84 ellipsoidal geodesic distance (`xtd`, positive starboard /
    negative port of track) and returns `(xtd, atd)` in meters. When `clamp=True`,
    intercepts outside `[0, s12]` clamp to the nearer segment endpoint (`min(d1, d2)`).
    """
    la1, lo1 = float(lat1), float(lon1)
    la2, lo2 = float(lat2), float(lon2)
    la3, lo3 = float(lat3), float(lon3)
    lb = _active_lines_bundle()
    if lb.rhumb_xtd_scalar is not None:
        res_rx: tuple[float, float] = lb.rhumb_xtd_scalar(la1, lo1, la2, lo2, la3, lo3, bool(clamp))
        return res_rx
    if not (
        -90.0 <= la1 <= 90.0
        and -90.0 <= la2 <= 90.0
        and -90.0 <= la3 <= 90.0
        and _isfinite(lo1)
        and _isfinite(lo2)
        and _isfinite(lo3)
    ):
        return _NAN, _NAN
    leg = RhumbLeg.between(la1, lo1, la2, lo2)
    if leg is None:
        return _NAN, _NAN
    return _rhumb_cross_track_from_line(leg, la3, lo3, bool(clamp))


def _effective_xtd_workers(threads: int | None, n: int) -> int:
    """Resolve worker count for lists of rhumb cross-track distances."""
    if threads is not None:
        w = int(threads)
        return w if (w > 1 and n >= 2_048) else 1
    g_workers, g_thresh = get_geodesic_threads()
    return g_workers if (g_workers > 1 and n >= max(2_048, g_thresh // 4)) else 1


@overload
def rhumb_cross_track(
    lat1: ScalarInput,
    lon1: ScalarInput,
    lat2: ScalarInput,
    lon2: ScalarInput,
    lat3: ScalarInput,
    lon3: ScalarInput,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float]: ...


@overload
def rhumb_cross_track(
    lat1: ArrayInput,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_cross_track(
    lat1: ArrayLike,
    lon1: ArrayInput,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_cross_track(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayInput,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_cross_track(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayInput,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_cross_track(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayInput,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_cross_track(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayInput,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[FloatArray, FloatArray]: ...


@overload
def rhumb_cross_track(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float] | tuple[FloatArray, FloatArray]: ...


def rhumb_cross_track(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
    lat3: Any,
    lon3: Any,
    *,
    clamp: bool = False,
    out: tuple[FloatArray, FloatArray] | None = None,
    threads: int | None = None,
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Compute signed WGS84 geodesic cross-track and rhumb along-track `(xtd, atd)`.

    `xtd` is the length of the geodesic from the rhumb line to the point (**positive to
    starboard/right**), and `atd` is the signed length along the rhumb line from `(lat1, lon1)`. The
    nearest point of the line comes from two geodesics at explicit places, without iteration. Only
    next to the poles of the curve it comes from a fixed number of samples.

    An oblique rhumb line winds around the poles infinitely often. The turns next to the segment
    `1 -> 2` count, and all turns only if a pole is nearer than those. With `clamp=True` the result
    belongs to the nearest point of the segment itself.

    Examples
    --------
    >>> import dromic
    >>> xtd, atd = dromic.rhumb_cross_track(0.0, 0.0, 0.0, 10.0, -1.0, 5.0)
    >>> (round(xtd, 2), round(atd, 2))
    (110574.39, 556597.45)
    """
    if (
        threads is None
        and out is None
        and type(lat1) is float
        and type(lon1) is float
        and type(lat2) is float
        and type(lon2) is float
        and type(lat3) is float
        and type(lon3) is float
    ):
        return rhumb_cross_track_scalar(lat1, lon1, lat2, lon2, lat3, lon3, clamp=clamp)

    _check_rhumb_threads(threads)
    if (
        type(lat1) is float
        and type(lon1) is float
        and type(lat2) is float
        and type(lon2) is float
        and type(lat3) is float
        and type(lon3) is float
    ):
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        return rhumb_cross_track_scalar(lat1, lon1, lat2, lon2, lat3, lon3, clamp=clamp)

    vals_rct = (lat1, lon1, lat2, lon2, lat3, lon3)
    from dromic._geodesic import _foreign_cross_track, _is_jax_array
    from dromic._torch import is_tensor as _is_tensor_ct

    if _is_tensor_ct(*vals_rct) or _is_jax_array(*vals_rct):
        if out is not None:
            raise ValueError("out= is not supported for foreign Array API / PyTorch inputs.")
        from functools import partial as _partial

        solve_rct = _partial(rhumb_cross_track, clamp=clamp, threads=threads)
        return _foreign_cross_track(solve_rct, vals_rct, kind="rhumb", clamp=clamp)

    if (
        isinstance(lat1, _SCALAR_TYPES)
        and isinstance(lon1, _SCALAR_TYPES)
        and isinstance(lat2, _SCALAR_TYPES)
        and isinstance(lon2, _SCALAR_TYPES)
        and isinstance(lat3, _SCALAR_TYPES)
        and isinstance(lon3, _SCALAR_TYPES)
    ):
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        return rhumb_cross_track_scalar(
            float(lat1),
            float(lon1),
            float(lat2),
            float(lon2),
            float(lat3),
            float(lon3),
            clamp=clamp,
        )

    la1 = _as_float64_masked_safe(lat1)
    lo1 = _as_float64_masked_safe(lon1)
    la2 = _as_float64_masked_safe(lat2)
    lo2 = _as_float64_masked_safe(lon2)
    la3 = _as_float64_masked_safe(lat3)
    lo3 = _as_float64_masked_safe(lon3)

    if (
        la1.ndim == 0
        and lo1.ndim == 0
        and la2.ndim == 0
        and lo2.ndim == 0
        and la3.ndim == 0
        and lo3.ndim == 0
    ):
        if out is not None:
            raise ValueError("out= is not supported for scalar or 0-D inputs.")
        return rhumb_cross_track_scalar(
            float(la1.item()),
            float(lo1.item()),
            float(la2.item()),
            float(lo2.item()),
            float(la3.item()),
            float(lo3.item()),
            clamp=clamp,
        )

    lb = _active_lines_bundle()
    if lb.rhumb_xtd_batch is not None:
        res_rxb: tuple[FloatArray, FloatArray] = lb.rhumb_xtd_batch(
            la1,
            lo1,
            la2,
            lo2,
            la3,
            lo3,
            bool(clamp),
            out,
            None if threads is None else int(threads),
            lb.parallel,
            lb.parallel_threshold,
        )
        return res_rxb

    if la1.ndim == 0 and lo1.ndim == 0 and la2.ndim == 0 and lo2.ndim == 0:
        la3_b, lo3_b = (la3, lo3) if la3.shape == lo3.shape else np.broadcast_arrays(la3, lo3)
        shape = la3_b.shape
        if out is not None:
            o_xtd, o_atd = _check_out_tuple(out, shape, 2)
            la3_b, lo3_b = _dealias_inputs((la3_b, lo3_b), (o_xtd, o_atd))
        else:
            o_xtd = np.empty(shape, dtype=np.float64)
            o_atd = np.empty(shape, dtype=np.float64)
        n = la3_b.size
        if n == 0:
            return o_xtd, o_atd
        leg = RhumbLeg.between(*(float(x.item()) for x in (la1, lo1, la2, lo2)))
        if leg is None:
            o_xtd.fill(_NAN)
            o_atd.fill(_NAN)
            return o_xtd, o_atd
        points = _flat((la3_b, lo3_b))
        flat_out = o_xtd.reshape(-1), o_atd.reshape(-1)
        run_in_ranges(
            lambda part: distances_from_rhumb_leg_arrays(
                leg, points[0][part], points[1][part], bool(clamp), [x[part] for x in flat_out]
            ),
            n,
            _effective_xtd_workers(threads, n),
        )
        return o_xtd, o_atd

    if la1.shape == lo1.shape == la2.shape == lo2.shape == la3.shape == lo3.shape:
        la1_b, lo1_b, la2_b, lo2_b, la3_b, lo3_b = la1, lo1, la2, lo2, la3, lo3
    else:
        la1_b, lo1_b, la2_b, lo2_b, la3_b, lo3_b = np.broadcast_arrays(la1, lo1, la2, lo2, la3, lo3)
    shape = la1_b.shape
    if out is not None:
        o_xtd, o_atd = _check_out_tuple(out, shape, 2)
        la1_b, lo1_b, la2_b, lo2_b, la3_b, lo3_b = _dealias_inputs(
            (la1_b, lo1_b, la2_b, lo2_b, la3_b, lo3_b), (o_xtd, o_atd)
        )
    else:
        o_xtd = np.empty(shape, dtype=np.float64)
        o_atd = np.empty(shape, dtype=np.float64)
    n = la1_b.size
    if n == 0:
        return o_xtd, o_atd
    columns = _flat((la1_b, lo1_b, la2_b, lo2_b, la3_b, lo3_b))
    flat_out = o_xtd.reshape(-1), o_atd.reshape(-1)
    run_in_ranges(
        lambda part: distances_from_rhumb_segments(
            [x[part] for x in columns], bool(clamp), [x[part] for x in flat_out]
        ),
        n,
        _effective_xtd_workers(threads, n),
    )
    return o_xtd, o_atd


# ---------------------------------------------------------------------------
# Chord-Prefiltered Rhumb Nearest Leg on Polyline (`rhumb_nearest_on_path`)
# ---------------------------------------------------------------------------


def _nearest_on_path_rhumb_batch(
    la: FloatArray,
    lo: FloatArray,
    qla: FloatArray,
    qlo: FloatArray,
    *,
    threads: int | None = None,
) -> tuple[NDArray[np.intp], FloatArray, FloatArray]:
    """Prolate-Spheroid chord-prefiltered nearest-rhumb-leg solver for `Q` flat queries."""
    lb = _active_lines_bundle()
    if lb.rhumb_nearest_on_path_full is not None:
        res_rnp: tuple[NDArray[np.intp], FloatArray, FloatArray] = lb.rhumb_nearest_on_path_full(
            la, lo, qla, qlo, lb.parallel, lb.parallel_threshold, threads
        )
        return res_rnp
    q_n = qla.shape[0]
    m_legs = la.shape[0] - 1
    out_idx: NDArray[np.intp] = np.full(q_n, -1, dtype=np.intp)
    out_xtd: FloatArray = np.full(q_n, _NAN, dtype=np.float64)
    out_atd: FloatArray = np.full(q_n, _NAN, dtype=np.float64)
    if q_n == 0:
        return out_idx, out_xtd, out_atd

    q_valid = _vertex_valid(qla, qlo)
    if not bool(q_valid.any()):
        return out_idx, out_xtd, out_atd

    a1, o1, a2, o2 = la[:-1], lo[:-1], la[1:], lo[1:]

    if m_legs <= 4:
        v_valid = _vertex_valid(la, lo)
        leg_valid = v_valid[:-1] & v_valid[1:]
        if not bool(leg_valid.any()):
            return out_idx, out_xtd, out_atd
        valid_q = np.flatnonzero(q_valid)
        x_mat, a_mat = rhumb_cross_track(
            a1[:, None],
            o1[:, None],
            a2[:, None],
            o2[:, None],
            qla[valid_q][None, :],
            qlo[valid_q][None, :],
            clamp=True,
            threads=threads,
        )
        zero_mask = leg_valid[:, None] & np.isnan(x_mat)
        if bool(zero_mask.any()):
            lz, qz = np.nonzero(zero_mask)
            q_abs_z = valid_q[qz]
            x_mat[lz, qz] = geodesic_distance(a1[lz], o1[lz], qla[q_abs_z], qlo[q_abs_z])
            a_mat[lz, qz] = 0.0
        abs_mat = np.where(leg_valid[:, None], np.abs(x_mat), np.inf)
        best_k = np.argmin(abs_mat, axis=0)
        cols = np.arange(valid_q.shape[0])
        out_idx[valid_q] = best_k
        out_xtd[valid_q] = x_mat[best_k, cols]
        out_atd[valid_q] = a_mat[best_k, cols]
        return out_idx, out_xtd, out_atd

    if lb.rhumb_nearest_on_path is not None:
        cand_q: NDArray[np.intp]
        cand_leg: NDArray[np.intp]
        cand_q, cand_leg = lb.rhumb_nearest_on_path(
            la, lo, qla, qlo, lb.parallel, lb.parallel_threshold, threads
        )
        n_cand = cand_q.shape[0]
        if n_cand == 0:
            return out_idx, out_xtd, out_atd
        xc, ac = rhumb_cross_track(
            a1[cand_leg],
            o1[cand_leg],
            a2[cand_leg],
            o2[cand_leg],
            qla[cand_q],
            qlo[cand_q],
            clamp=True,
            threads=threads,
        )
        nanc = np.isnan(xc)
        if bool(nanc.any()):
            lk_n = cand_leg[nanc]
            qa_n = cand_q[nanc]
            xc[nanc] = geodesic_distance(a1[lk_n], o1[lk_n], qla[qa_n], qlo[qa_n])
            ac[nanc] = 0.0
        abs_xc = np.abs(xc)
        for t_i in range(n_cand):
            qa = int(cand_q[t_i])
            dk = float(abs_xc[t_i])
            if not _isfinite(dk):
                continue
            cur_idx = int(out_idx[qa])
            lk = int(cand_leg[t_i])
            if cur_idx < 0:
                out_idx[qa] = lk
                out_xtd[qa] = float(xc[t_i])
                out_atd[qa] = float(ac[t_i])
            else:
                cur_d = abs(float(out_xtd[qa]))
                if not _isfinite(cur_d) or dk < cur_d or (dk == cur_d and lk < cur_idx):
                    out_idx[qa] = lk
                    out_xtd[qa] = float(xc[t_i])
                    out_atd[qa] = float(ac[t_i])
        return out_idx, out_xtd, out_atd

    l_rh = rhumb_leg_lengths_numpy(la, lo)
    leg_valid, a_xyz, u_xyz, c2, delta = _polyline_ecef_sagitta_bounds(la, lo, leg_lengths=l_rh)
    if not bool(leg_valid.any()):
        return out_idx, out_xtd, out_atd

    au = np.einsum("ij,ij->i", a_xyz, u_xyz)
    valid_q = np.flatnonzero(q_valid)
    q_xyz_all = _latlon_to_ecef(qla[valid_q], qlo[valid_q])
    query_tile = max(1, min(64, 500_000 // max(1, m_legs)))

    for b0 in range(0, valid_q.shape[0], query_tile):
        b1 = min(b0 + query_tile, valid_q.shape[0])
        q_idx_batch = valid_q[b0:b1]
        qb = q_idx_batch.shape[0]
        q_xyz = q_xyz_all[b0:b1]

        d_chord = _point_to_chord_dists(q_xyz, a_xyz, u_xyz, c2, au=au)
        d_chord_masked = np.where(leg_valid[None, :], d_chord, np.inf)
        k0 = np.argmin(d_chord_masked, axis=1)

        q_la_b = qla[q_idx_batch]
        q_lo_b = qlo[q_idx_batch]
        x0, a0 = rhumb_cross_track(
            a1[k0], o1[k0], a2[k0], o2[k0], q_la_b, q_lo_b, clamp=True, threads=threads
        )
        nan0 = np.isnan(x0)
        if bool(nan0.any()):
            k0_n = k0[nan0]
            x0[nan0] = geodesic_distance(a1[k0_n], o1[k0_n], q_la_b[nan0], q_lo_b[nan0])
            a0[nan0] = 0.0
        d_upper = np.abs(x0)
        d_upper = np.where(np.isfinite(d_upper), d_upper, np.inf)

        d_lower = d_chord_masked - delta[None, :]
        survive = leg_valid[None, :] & (d_lower <= (d_upper[:, None] + _PREFILTER_SLACK_M))
        survive[np.arange(qb), k0] = False

        out_idx[q_idx_batch] = k0
        out_xtd[q_idx_batch] = x0
        out_atd[q_idx_batch] = a0

        qi_rel, leg_k = np.nonzero(survive)
        if qi_rel.shape[0] > 0:
            q_abs = q_idx_batch[qi_rel]
            xc, ac = rhumb_cross_track(
                a1[leg_k],
                o1[leg_k],
                a2[leg_k],
                o2[leg_k],
                qla[q_abs],
                qlo[q_abs],
                clamp=True,
                threads=threads,
            )
            nanc = np.isnan(xc)
            if bool(nanc.any()):
                lk_n = leg_k[nanc]
                qa_n = q_abs[nanc]
                xc[nanc] = geodesic_distance(a1[lk_n], o1[lk_n], qla[qa_n], qlo[qa_n])
                ac[nanc] = 0.0
            abs_xc = np.abs(xc)
            for t_i in range(qi_rel.shape[0]):
                qa = int(q_abs[t_i])
                dk = float(abs_xc[t_i])
                if not _isfinite(dk):
                    continue
                cur_d = abs(float(out_xtd[qa]))
                lk = int(leg_k[t_i])
                if not _isfinite(cur_d) or dk < cur_d or (dk == cur_d and lk < int(out_idx[qa])):
                    out_idx[qa] = lk
                    out_xtd[qa] = float(xc[t_i])
                    out_atd[qa] = float(ac[t_i])

    return out_idx, out_xtd, out_atd


@overload
def rhumb_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    lat3: ScalarInput,
    lon3: ScalarInput,
    *,
    threads: int | None = None,
) -> tuple[int, float, float]: ...


@overload
def rhumb_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    lat3: ArrayInput,
    lon3: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[NDArray[np.intp], FloatArray, FloatArray]: ...


@overload
def rhumb_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayInput,
    *,
    threads: int | None = None,
) -> tuple[NDArray[np.intp], FloatArray, FloatArray]: ...


@overload
def rhumb_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    lat3: ArrayLike,
    lon3: ArrayLike,
    *,
    threads: int | None = None,
) -> tuple[int, float, float] | tuple[NDArray[np.intp], FloatArray, FloatArray]: ...


def rhumb_nearest_on_path(
    lats: ArrayLike,
    lons: ArrayLike,
    lat3: Any,
    lon3: Any,
    *,
    threads: int | None = None,
) -> tuple[int, float, float] | tuple[NDArray[np.intp], FloatArray, FloatArray]:
    """Find the closest finite WGS84 rhumb leg of a polyline to `(lat3, lon3)`.

    Uses the exact Prolate-Spheroid Sagitta lower bound from exact rhumb leg lengths
    and 3-D ECEF chords to eliminate provably unreachable legs with zero false pruning
    (including spiraling high-latitude rhumb legs). Supports both scalar queries and
    NumPy-broadcast query arrays.

    Parameters
    ----------
    lats, lons : array_like
        1-D equal-length polyline vertex arrays (`M >= 2`).
    lat3, lon3 : float or array_like
        Query point latitude(s) and longitude(s) in degrees.
    threads : int or None, default=None
        Optional worker thread count override (`>= 1`).

    Returns
    -------
    leg_index : int or ndarray of intp
        Zero-based index `k` of the nearest leg `(lats[k], lons[k]) -> (lats[k+1], lons[k+1])`,
        or `-1` if the query point or all polyline legs are domain-invalid.
    xtd_m : float or ndarray of float64
        Signed clamped geodesic cross-track distance in meters (`abs(xtd_m)` is the exact
        minimum geodesic distance from query to rhumb polyline; `+` starboard, `-` port).
    atd_m : float or ndarray of float64
        Clamped rhumb along-track distance along leg `k` in `[0, leg_length]`.

    Examples
    --------
    >>> import dromic
    >>> idx, xtd, atd = dromic.rhumb_nearest_on_path([0.0, 0.0, 1.0], [0.0, 2.0, 2.0], 0.5, 1.0)
    >>> (idx, round(xtd, 1), round(atd, 1))
    (0, -55287.2, 111319.5)
    """
    _check_rhumb_threads(threads)
    t = None if threads is None else int(threads)
    la, lo = _as_vertex_arrays(lats, lons)
    if la.shape[0] < 2:
        raise ValueError(f"Polyline must contain at least 2 vertices, got {la.shape[0]}.")

    if type(lat3) is float and type(lon3) is float:
        if not (-90.0 <= lat3 <= 90.0 and _isfinite(lon3)):
            return -1, _NAN, _NAN
        lb = _active_lines_bundle()
        if lb.rhumb_nearest_on_path_full_scalar is not None:
            r_idx, r_xtd, r_atd = lb.rhumb_nearest_on_path_full_scalar(la, lo, lat3, lon3)
            return int(r_idx), float(r_xtd), float(r_atd)
        idx_1, xtd_1, atd_1 = _nearest_on_path_rhumb_batch(
            la,
            lo,
            np.array([lat3], dtype=np.float64),
            np.array([lon3], dtype=np.float64),
            threads=t,
        )
        return int(idx_1[0]), float(xtd_1[0]), float(atd_1[0])

    qla_raw = _as_float64_masked_safe(lat3)
    qlo_raw = _as_float64_masked_safe(lon3)
    if qla_raw.ndim == 0 and qlo_raw.ndim == 0:
        la3 = float(qla_raw.item())
        lo3 = float(qlo_raw.item())
        if not (-90.0 <= la3 <= 90.0 and _isfinite(lo3)):
            return -1, _NAN, _NAN
        lb = _active_lines_bundle()
        if lb.rhumb_nearest_on_path_full_scalar is not None:
            r_idx, r_xtd, r_atd = lb.rhumb_nearest_on_path_full_scalar(la, lo, la3, lo3)
            return int(r_idx), float(r_xtd), float(r_atd)
        idx_1, xtd_1, atd_1 = _nearest_on_path_rhumb_batch(
            la, lo, np.array([la3], dtype=np.float64), np.array([lo3], dtype=np.float64), threads=t
        )
        return int(idx_1[0]), float(xtd_1[0]), float(atd_1[0])

    qla_b, qlo_b = (
        (qla_raw, qlo_raw)
        if qla_raw.shape == qlo_raw.shape
        else np.broadcast_arrays(qla_raw, qlo_raw)
    )
    q_shape = qla_b.shape
    if qla_b.size == 0:
        return (
            np.empty(q_shape, dtype=np.intp),
            np.empty(q_shape, dtype=np.float64),
            np.empty(q_shape, dtype=np.float64),
        )
    qla_f = np.ascontiguousarray(qla_b, dtype=np.float64).reshape(-1)
    qlo_f = np.ascontiguousarray(qlo_b, dtype=np.float64).reshape(-1)
    o_idx, o_xtd, o_atd = _nearest_on_path_rhumb_batch(la, lo, qla_f, qlo_f, threads=t)
    return o_idx.reshape(q_shape), o_xtd.reshape(q_shape), o_atd.reshape(q_shape)


__all__ = [
    "GeodesicLine",
    "RhumbLine",
    "RhumbPoint",
    "RhumbPointTable",
    "rhumb_cross_track",
    "rhumb_cross_track_scalar",
    "rhumb_nearest_on_path",
]
