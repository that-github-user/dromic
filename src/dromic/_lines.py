"""Stateful precomputed WGS84 routing primitives: RhumbLine, GeodesicLine, RhumbPoint.

Ported in part from GeographicLib v2.4 (MIT License, Copyright (c) 2008-2024 Charles Karney):
- `src/Rhumb.cpp`: `RhumbLine::GenPosition` and `Rhumb::GenInverse`.
- `src/AuxLatitude.cpp`, `src/DAuxLatitude.cpp`: 6th-order auxiliary latitude series
  and 2x2 matrix divided-difference Clenshaw summation.

All geodesic operations in `GeodesicLine` remain strictly backed by `pyproj.Geod`
(Karney's C geodesic solver in PROJ).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from typing import Any, NamedTuple, SupportsIndex, overload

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
    _check_out_tuple,
    _dealias_inputs,
    _ensure_pyproj,
    _wrap_lon180_geod_inplace,
    geodesic_direct,
    geodesic_distance_scalar,
    geodesic_inverse_scalar,
)
from dromic._math import (
    _as_float64_masked_safe,
    _rem360_ieee_noerr,
    _sincosd_lat_scalar,
    _sincosd_scalar,
    _wrap_lon180_noerr,
    wrap_lon180_scalar,
)
from dromic._rhumb_numpy import _precompute_rhumb_vertices_numpy, _validate_out1, _validate_out2
from dromic._rhumb_scalar import rhumb_inverse_scalar_math
from dromic._types import ArrayInput, ArrayLike, FloatArray, ScalarInput

_LINES_GEOD_FWD: Callable[..., Any] | None = None
_LINES_GEOD_INV: Callable[..., Any] | None = None
_LINES_GEOD_FWD_INTERMEDIATE: Callable[..., Any] | None = None
_LINES_AZIS_DISCARD_FLAG: Any = None


def _ensure_lines_geod() -> None:
    """Lazily bind `pyproj.Geod` methods on first geodesic line / cross-track call."""
    global _LINES_GEOD_FWD, _LINES_GEOD_INV, _LINES_GEOD_FWD_INTERMEDIATE
    global _LINES_AZIS_DISCARD_FLAG
    if _LINES_GEOD_FWD is not None:
        return
    geod = _ensure_pyproj()
    from pyproj.enums import GeodIntermediateFlag

    _LINES_AZIS_DISCARD_FLAG = GeodIntermediateFlag.AZIS_DISCARD
    _LINES_GEOD_FWD_INTERMEDIATE = geod.fwd_intermediate
    _LINES_GEOD_INV = geod.inv
    _LINES_GEOD_FWD = geod.fwd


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
    """Atomic immutable snapshot of optional Numba kernels for line/point/table primitives."""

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


_EMPTY_LINES_BUNDLE: _LinesBundle = _LinesBundle(
    None, None, None, None, None, None, None, None, None, None, None, True, 512
)
_LINES_BUNDLE: _LinesBundle = _EMPTY_LINES_BUNDLE


def _set_lines_bundle(bundle: _LinesBundle) -> None:
    """Atomically swap the process-wide Numba kernel snapshot for `_lines`."""
    global _LINES_BUNDLE
    _LINES_BUNDLE = bundle


_LinesCtxGetter = Callable[[], _LinesBundle]

# Optional `with rhumb_backend(...)` context getter; None => read `_LINES_BUNDLE` directly
_LINES_CTX_GETTER: _LinesCtxGetter | None = None


def _set_lines_context_getter(getter: _LinesCtxGetter | None) -> None:
    """Install (or clear with `None`) the active-context `_LinesBundle` getter."""
    global _LINES_CTX_GETTER
    _LINES_CTX_GETTER = getter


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
_RQ: float = float(WGS84_RQ)

_RHUMB_LINE_SMALL_N: int = 48
_RHUMB_LINE_SAMPLE_SMALL_N: int = 64
_RHUMB_LINE_CHUNK: int = 2_048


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
        azi, s12 = rhumb_inverse_scalar_math(la1, lo1, float(lat2), float(lon2))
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
        getter = _LINES_CTX_GETTER
        lb = _LINES_BUNDLE if getter is None else getter()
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
        getter = _LINES_CTX_GETTER
        nb_sc = (_LINES_BUNDLE if getter is None else getter()).line_scalar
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

        getter = _LINES_CTX_GETTER
        lb = _LINES_BUNDLE if getter is None else getter()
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


class GeodesicLine:
    """WGS84 geodesic line backed strictly by `pyproj.Geod` (Karney's C solver).

    Caches start-point validation for fast `.position_scalar(s12)` calls and
    exposes `.sample_uniform(...)` over PROJ's C `geod_lineinit` + `geod_position`
    loop via `pyproj.Geod.fwd_intermediate`.

    Examples
    --------
    >>> from dromic import GeodesicLine
    >>> line = GeodesicLine(37.5, -122.4, 42.5)
    >>> lat2, lon2, azi2 = line.position_scalar(500_000.0)
    >>> (round(lat2, 4), round(lon2, 4), round(azi2, 4))
    (40.7543, -118.4008, 45.0253)
    """

    __slots__ = ("_azi1", "_lat1", "_lon1", "_valid")

    def __init__(self, lat1: float, lon1: float, azi1: float) -> None:
        la1 = float(lat1) + 0.0
        lo1 = float(lon1) + 0.0
        az1 = float(azi1) + 0.0
        self._lat1 = la1
        self._lon1 = lo1
        self._azi1 = az1
        self._valid = -90.0 <= la1 <= 90.0 and _isfinite(lo1) and _isfinite(az1)

    def __repr__(self) -> str:
        return f"GeodesicLine(lat1={self._lat1!r}, lon1={self._lon1!r}, azi1={self._azi1!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GeodesicLine):
            return NotImplemented
        return self._lat1 == other._lat1 and self._lon1 == other._lon1 and self._azi1 == other._azi1

    def __hash__(self) -> int:
        return hash((self._lat1, self._lon1, self._azi1))

    def __reduce__(self) -> tuple[type[GeodesicLine], tuple[float, float, float]]:
        return (GeodesicLine, (self._lat1, self._lon1, self._azi1))

    @classmethod
    def from_inverse(
        cls, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> tuple[GeodesicLine, float]:
        """Build the geodesic from `(lat1, lon1)` toward `(lat2, lon2)` and its length `s12`.

        Invalid endpoints yield an invalid line (all positions `nan`) and `s12 = nan`.
        """
        la1 = float(lat1)
        lo1 = float(lon1)
        az1, _, s12 = geodesic_inverse_scalar(la1, lo1, float(lat2), float(lon2))
        return cls(la1, lo1, az1), s12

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

    def position_scalar(self, s12: float) -> tuple[float, float, float]:
        """Solve `(lat2, lon2, azi2)` at distance `s12` (m) as native Python floats."""
        if not self._valid:
            return _NAN, _NAN, _NAN
        if type(s12) is not float:
            s12 = float(s12)
        if not _isfinite(s12):
            return _NAN, _NAN, _NAN

        fwd = _LINES_GEOD_FWD
        if fwd is None:
            _ensure_lines_geod()
            fwd = _LINES_GEOD_FWD
        lon2: float
        lat2: float
        az2: float
        lon2, lat2, az2 = fwd(self._lon1, self._lat1, self._azi1, s12, False, False, False)  # type: ignore[misc]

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

        fwd_inter = _LINES_GEOD_FWD_INTERMEDIATE
        if fwd_inter is None:
            _ensure_lines_geod()
            fwd_inter = _LINES_GEOD_FWD_INTERMEDIATE
        lats = np.empty(n_pts, dtype=np.float64)
        lons = np.empty(n_pts, dtype=np.float64)
        fwd_inter(  # type: ignore[misc]
            lon1=self._lon1,
            lat1=self._lat1,
            azi1=self._azi1,
            npts=n_pts,
            del_s=ds,
            initial_idx=0 if include_start else 1,
            terminus_idx=0,
            flags=_LINES_AZIS_DISCARD_FLAG,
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

        getter = _LINES_CTX_GETTER
        nb_inv = (_LINES_BUNDLE if getter is None else getter()).pt_inv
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

        getter = _LINES_CTX_GETTER
        nb_dist = (_LINES_BUNDLE if getter is None else getter()).pt_dist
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

        getter = _LINES_CTX_GETTER
        nb_azi = (_LINES_BUNDLE if getter is None else getter()).pt_azi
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


def _table_eval_edges_numpy(
    state: FloatArray,
    u_flat: NDArray[np.intp],
    v_flat: NDArray[np.intp],
    *,
    need_azi: bool,
    need_dist: bool,
    out_azi: FloatArray | None = None,
    out_s12: FloatArray | None = None,
) -> tuple[FloatArray | None, FloatArray | None]:
    """Evaluate indexed edges from precomputed `(V, 11)` state without redoing vertex trig."""
    from dromic._auxlat import _dclenshaw_eval6_inplace, _dclenshaw_setup_from_cs_inplace
    from dromic._rhumb_numpy import _atan2d_wrap360_inplace

    e = u_flat.shape[0]
    az_out = out_azi if (out_azi is not None or not need_azi) else np.empty(e, dtype=np.float64)
    s_out = out_s12 if (out_s12 is not None or not need_dist) else np.empty(e, dtype=np.float64)
    if e == 0:
        return az_out, s_out

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        chunk = 16_384
        for start in range(0, e, chunk):
            stop = min(start + chunk, e)
            m = stop - start
            su = state[u_flat[start:stop]]
            sv = state[v_flat[start:stop]]

            la1 = su[:, 0]
            lo1 = su[:, 1]
            rl1 = su[:, 3]
            la2 = sv[:, 0]
            lo2 = sv[:, 1]
            rl2 = sv[:, 3]
            valid = (~np.isnan(rl1)) & (~np.isnan(rl2))
            all_val = bool(valid.all())

            phi12 = (la2 - la1) * _DEG2RAD
            a = -rl1
            b = rl2
            d = a + b
            v_ts = d - a
            t = (a - (d - v_ts)) + (b - v_ts)
            if bool(((d < -180.0) | (d > 180.0)).any()):
                dr = d - 360.0 * np.rint(d / 360.0)
                d2 = dr + t
                v2 = d2 - dr
                t2 = (dr - (d2 - v2)) + (t - v2)
                big = (d < -180.0) | (d > 180.0)
                d = np.where(big, d2, d)
                t = np.where(big, t2, t)
            tie = (d == 0.0) | (np.abs(d) == 180.0)
            if bool(tie.any()):
                diff_lo = lo2 - lo1
                d = np.where(tie, np.copysign(d, np.where(t != 0.0, -t, diff_lo)), d)
            lam12 = np.where(lo1 == lo2, 0.0, (d + t) * _DEG2RAD)

            y1, x1, ixc1, c2_1, s2_1, rp1 = (
                su[:, 5],
                su[:, 6],
                su[:, 7],
                su[:, 8],
                su[:, 9],
                su[:, 10],
            )
            y2, x2, ixc2, c2_2, s2_2 = sv[:, 5], sv[:, 6], sv[:, 7], sv[:, 8], sv[:, 9]

            x_bar = np.empty(m, dtype=np.float64)
            dx = np.empty(m, dtype=np.float64)
            d2q_dx = np.empty(m, dtype=np.float64)
            z_bar = np.empty(m, dtype=np.float64)
            dz = np.empty(m, dtype=np.float64)
            t0 = np.empty(m, dtype=np.float64)
            t1 = np.empty(m, dtype=np.float64)
            t2_a = np.empty(m, dtype=np.float64)
            t3 = np.empty(m, dtype=np.float64)
            t4 = np.empty(m, dtype=np.float64)
            t5 = np.empty(m, dtype=np.float64)
            t6 = np.empty(m, dtype=np.float64)
            b0 = np.empty(m, dtype=np.bool_)
            b1 = np.empty(m, dtype=np.bool_)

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
                b0,
            )
            chi12 = np.empty(m, dtype=np.float64)
            _dclenshaw_eval6_inplace(
                (_CP1, _CP2, _CP3, _CP4, _CP5, _CP6),
                x_bar,
                dx,
                d2q_dx,
                z_bar,
                dz,
                chi12,
                t3,
                t4,
                t5,
                t6,
                t0,
                t1,
            )
            chi12 += 1.0
            chi12 *= phi12
            psi12 = np.arcsinh((ixc1 + ixc2) * np.tan(0.5 * chi12))
            same_pole = (su[:, 4] != 0.0) & (la1 == la2)
            has_same_pole = bool(same_pole.any())
            if has_same_pole:
                psi12[same_pole] = 0.0

            if need_azi and az_out is not None:
                az_blk = az_out[start:stop]
                _atan2d_wrap360_inplace(lam12 + 0.0, psi12 + 0.0, az_blk, t0, t1, t2_a, t3, b0, b1)
                z_psi = (psi12 == 0.0) & (lam12 == 0.0)
                if has_same_pole:
                    z_psi &= ~same_pole
                if bool(z_psi.any()):
                    az_blk[z_psi] = 0.0
                if not all_val:
                    az_blk[~valid] = _NAN

            if need_dist and s_out is not None:
                mu12 = np.empty(m, dtype=np.float64)
                _dclenshaw_eval6_inplace(
                    (_MP1, _MP2, _MP3, _MP4, _MP5, _MP6),
                    x_bar,
                    dx,
                    d2q_dx,
                    z_bar,
                    dz,
                    mu12,
                    t3,
                    t4,
                    t5,
                    t6,
                    t0,
                    t1,
                )
                mu12 += 1.0
                mu12 *= phi12
                s_blk = s_out[start:stop]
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

    return az_out, s_out


class RhumbPointTable:
    """Precomputed packed `(V, 11)` WGS84 vertex table for indexed graph & A* routing queries.

    Precomputes per-vertex trigonometry and auxiliary-latitude terms once for `V` nodes
    in the exact 11-float layout consumed by `RhumbPoint` and `dromic.numba`, enabling
    fast indexed edge evaluation (`distance_edges`, `inverse_edges`, `azimuth_edges`) and
    single-source `1 -> K` neighbor relaxation (`distance_from`, `inverse_from`).

    Examples
    --------
    >>> import dromic
    >>> tbl = dromic.RhumbPointTable([0.0, 0.0, 1.0], [0.0, 1.0, 1.0])
    >>> [round(float(x), 2) for x in tbl.distance_edges([0, 1], [1, 2])]
    [111319.49, 110574.39]
    """

    __slots__ = ("_lats", "_lons", "_state")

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

        getter = _LINES_CTX_GETTER
        lb = _LINES_BUNDLE if getter is None else getter()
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

    def distance_edges(
        self,
        u_idx: ArrayLike,
        v_idx: ArrayLike,
        *,
        out: FloatArray | None = None,
    ) -> FloatArray:
        """Evaluate rhumb distances (m) for indexed edges `(u_idx[k] -> v_idx[k])`."""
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

        getter = _LINES_CTX_GETTER
        lb = _LINES_BUNDLE if getter is None else getter()
        if lb.table_dist_edges is not None:
            lb.table_dist_edges(
                self._state,
                u_f,
                v_f,
                out_f,
                parallel=lb.parallel,
                parallel_threshold=lb.parallel_threshold,
            )
        else:
            _table_eval_edges_numpy(
                self._state, u_f, v_f, need_azi=False, need_dist=True, out_s12=out_f
            )
        return out_arr

    def inverse_edges(
        self,
        u_idx: ArrayLike,
        v_idx: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Evaluate `(azi, s12)` for indexed edges `(u_idx[k] -> v_idx[k])`."""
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

        getter = _LINES_CTX_GETTER
        lb = _LINES_BUNDLE if getter is None else getter()
        if lb.table_inv_edges is not None:
            lb.table_inv_edges(
                self._state,
                u_f,
                v_f,
                az_f,
                s_f,
                parallel=lb.parallel,
                parallel_threshold=lb.parallel_threshold,
            )
        else:
            _table_eval_edges_numpy(
                self._state, u_f, v_f, need_azi=True, need_dist=True, out_azi=az_f, out_s12=s_f
            )
        return out_azi, out_s12

    def azimuth_edges(
        self,
        u_idx: ArrayLike,
        v_idx: ArrayLike,
        *,
        out: FloatArray | None = None,
    ) -> FloatArray:
        """Evaluate constant rhumb azimuths `[0, 360)` for indexed edges `(u_idx -> v_idx)`."""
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

        getter = _LINES_CTX_GETTER
        lb = _LINES_BUNDLE if getter is None else getter()
        if lb.table_azi_edges is not None:
            lb.table_azi_edges(
                self._state,
                u_f,
                v_f,
                az_f,
                parallel=lb.parallel,
                parallel_threshold=lb.parallel_threshold,
            )
        else:
            _table_eval_edges_numpy(
                self._state, u_f, v_f, need_azi=True, need_dist=False, out_azi=az_f
            )
        return out_arr

    def distance_from(
        self,
        u: SupportsIndex,
        v_idx: ArrayLike,
        *,
        out: FloatArray | None = None,
    ) -> FloatArray:
        """Evaluate `1 -> K` rhumb distances (m) from vertex `u` to neighbor indices `v_idx`."""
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

        getter = _LINES_CTX_GETTER
        lb = _LINES_BUNDLE if getter is None else getter()
        if lb.table_dist_1tok is not None:
            lb.table_dist_1tok(
                self._state[iu],
                self._state,
                v_f,
                out_f,
                parallel=lb.parallel,
                parallel_threshold=lb.parallel_threshold,
            )
        else:
            u_f = np.full(n, iu, dtype=np.intp)
            _table_eval_edges_numpy(
                self._state, u_f, v_f, need_azi=False, need_dist=True, out_s12=out_f
            )
        return out_arr

    def inverse_from(
        self,
        u: SupportsIndex,
        v_idx: ArrayLike,
        *,
        out: tuple[FloatArray, FloatArray] | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Evaluate `1 -> K` `(azi, s12)` from vertex `u` to neighbor indices `v_idx`."""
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

        getter = _LINES_CTX_GETTER
        lb = _LINES_BUNDLE if getter is None else getter()
        if lb.table_inv_1tok is not None:
            lb.table_inv_1tok(
                self._state[iu],
                self._state,
                v_f,
                az_f,
                s_f,
                parallel=lb.parallel,
                parallel_threshold=lb.parallel_threshold,
            )
        else:
            u_f = np.full(n, iu, dtype=np.intp)
            _table_eval_edges_numpy(
                self._state, u_f, v_f, need_azi=True, need_dist=True, out_azi=az_f, out_s12=s_f
            )
        return out_azi, out_s12


# ---------------------------------------------------------------------------
# Signed WGS84 Rhumb Cross-Track / Along-Track (`rhumb_cross_track[_scalar]`)
# ---------------------------------------------------------------------------

_R_MEAN_M: float = 6_371_008.7714150598


def _rhumb_xtd_eval(
    line: RhumbLine, s: float, lon3: float, lat3: float, geod_inv: Callable[..., Any]
) -> tuple[float, float, float]:
    plat, plon = line.position_scalar(s)
    if not (_isfinite(plat) and _isfinite(plon)):
        return _NAN, _NAN, _NAN
    az_p3: float
    r: float
    az_p3, _, r = geod_inv(plon, plat, lon3, lat3, False, False, False)
    if r == 0.0:
        return 0.0, 0.0, 0.0
    d_az = _remainder(az_p3 - line._azi, 360.0)
    return r, d_az, _cos(d_az * _DEG2RAD)


def _rhumb_cross_track_from_line(
    line: RhumbLine,
    s12: float,
    lat2: float,
    lon2: float,
    lat3: float,
    lon3: float,
    *,
    clamp: bool = False,
) -> tuple[float, float]:
    if not (-90.0 <= lat3 <= 90.0 and _isfinite(lon3)):
        return _NAN, _NAN

    geod_inv = _LINES_GEOD_INV
    if geod_inv is None:
        _ensure_lines_geod()
        geod_inv = _LINES_GEOD_INV

    la1 = line._lat1
    lo1 = line._lon1
    if lat3 == la1 and (abs(la1) == 90.0 or _remainder(lon3 - lo1, 360.0) == 0.0):
        return 0.0, 0.0
    if lat3 == lat2 and (abs(lat2) == 90.0 or _remainder(lon3 - lon2, 360.0) == 0.0):
        return 0.0, s12

    # Zonal parallel: the meridian at lon3 meets the parallel lat1 orthogonally at 90 deg.
    if line._is_zonal:
        dlon_13 = _remainder(lon3 - lo1, 360.0)
        s = line._r_par * (dlon_13 * _DEG2RAD) * line._s_azi
        az_p3: float
        r: float
        az_p3, _, r = geod_inv(lon3, la1, lon3, lat3, False, False, False)  # type: ignore[misc]
        d_az = _remainder(az_p3 - line._azi, 360.0)
        xtd = 0.0 if r == 0.0 else (r if d_az >= 0.0 else -r)
        atd = 0.0 if s == 0.0 else s
        if clamp and (atd < 0.0 or atd > s12):
            d1 = geodesic_distance_scalar(la1, lo1, lat3, lon3)
            d2 = geodesic_distance_scalar(lat2, lon2, lat3, lon3)
            if d1 <= d2:
                d_min, atd_c = d1, 0.0
            else:
                d_min, atd_c = d2, s12
            if d_min == 0.0:
                return 0.0, atd_c
            xtd_c = _copysign(d_min, xtd) if xtd != 0.0 else d_min
            return (0.0 if xtd_c == 0.0 else xtd_c), atd_c
        return (0.0 if xtd == 0.0 else xtd), atd

    # Non-zonal: strict polar termination bounds along `line`
    c_azi = line._c_azi
    if c_azi > 0.0:
        s_pole_hi = (line._dist_n * _RQ) / c_azi
        s_pole_lo = -(line._dist_s * _RQ) / c_azi
    else:
        s_pole_hi = (line._dist_s * _RQ) / (-c_azi)
        s_pole_lo = -(line._dist_n * _RQ) / (-c_azi)

    # Pull pole bounds back marginally if float division lands outside _POLE_EPS
    if not _isfinite(line.position_scalar(s_pole_hi)[0]):
        s_pole_hi *= 1.0 - 1e-12
    if not _isfinite(line.position_scalar(s_pole_lo)[0]):
        s_pole_lo *= 1.0 - 1e-12

    az13, s13 = rhumb_inverse_scalar_math(la1, lo1, lat3, lon3)
    s_seed = s13 * _cos((az13 - line._azi) * _DEG2RAD)
    if s_seed > s_pole_hi:
        s_seed = s_pole_hi
    elif s_seed < s_pole_lo:
        s_seed = s_pole_lo

    best_s = s_seed
    best_r, best_daz, best_f = _rhumb_xtd_eval(line, s_seed, lon3, lat3, geod_inv)  # type: ignore[arg-type]
    if not _isfinite(best_r):
        best_s = 0.0
        best_r, best_daz, best_f = _rhumb_xtd_eval(line, 0.0, lon3, lat3, geod_inv)  # type: ignore[arg-type]

    # Check primary-arm anchors to avoid local minima on steep spirals or near poles
    for sc in (0.0, 0.5 * s12, s12, s_pole_lo, s_pole_hi):
        if sc < s_pole_lo or sc > s_pole_hi:
            continue
        rc, dazc, fc = _rhumb_xtd_eval(line, sc, lon3, lat3, geod_inv)  # type: ignore[arg-type]
        if _isfinite(rc) and rc < best_r:
            best_s, best_r, best_daz, best_f = sc, rc, dazc, fc

    s, r_cur, d_az, f = best_s, best_r, best_daz, best_f
    if r_cur == 0.0:
        if not clamp or 0.0 <= s <= s12:
            return 0.0, 0.0 if s == 0.0 else s
        d1 = geodesic_distance_scalar(la1, lo1, lat3, lon3)
        d2 = geodesic_distance_scalar(lat2, lon2, lat3, lon3)
        return (d1, 0.0) if d1 <= d2 else (d2, s12)

    s_pos = s if f > 0.0 else _NAN
    s_neg = s if f < 0.0 else _NAN
    prev_s = _NAN
    prev_f = _NAN

    for _ in range(36):
        if r_cur == 0.0 or abs(f) <= 1e-14 or (r_cur < 5_000_000.0 and abs(r_cur * f) <= 1e-10):
            break
        # At a polar boundary with gradient pushing further past the pole, minimum is at the pole.
        if (s >= s_pole_hi and f > 0.0) or (s <= s_pole_lo and f < 0.0):
            break

        step = _NAN
        if _isfinite(prev_s) and prev_f != f and s != prev_s:
            slope = (f - prev_f) / (s - prev_s)
            if slope < -1e-15:
                step = -f / slope

        if not _isfinite(step):
            sig = r_cur / _R_MEAN_M
            c_sig = _cos(sig)
            if c_sig > 0.1:
                step = _R_MEAN_M * _atan2(_sin(sig) * f, c_sig)
            else:
                step = r_cur * f

        if step > 5_000_000.0:
            step = 5_000_000.0
        elif step < -5_000_000.0:
            step = -5_000_000.0

        s_new = max(s_pole_lo, min(s_pole_hi, s + step))
        if _isfinite(s_pos) and _isfinite(s_neg) and s_pos < s_neg and not (s_pos < s_new < s_neg):
            s_new = 0.5 * (s_pos + s_neg)
        step = s_new - s
        if abs(step) <= 1e-10:
            break

        r_new, daz_new, f_new = _rhumb_xtd_eval(line, s_new, lon3, lat3, geod_inv)  # type: ignore[arg-type]
        if not _isfinite(r_new):
            s_new = s + 0.5 * step
            r_new, daz_new, f_new = _rhumb_xtd_eval(line, s_new, lon3, lat3, geod_inv)  # type: ignore[arg-type]
            if not _isfinite(r_new):
                break

        if f_new > 0.0 and (
            not _isfinite(s_pos) or (s_new > s_pos and (not _isfinite(s_neg) or s_new < s_neg))
        ):
            s_pos = s_new
        elif f_new < 0.0 and (
            not _isfinite(s_neg) or (s_new < s_neg and (not _isfinite(s_pos) or s_new > s_pos))
        ):
            s_neg = s_new

        if r_new < r_cur or (r_new <= r_cur + 1e-9 * max(1.0, r_cur) and abs(f_new) < abs(f)):
            prev_s, prev_f = s, f
            s, r_cur, d_az, f = s_new, r_new, daz_new, f_new
        else:
            if _isfinite(s_pos) and _isfinite(s_neg) and s_pos < s_neg:
                s_try = 0.5 * (s_pos + s_neg)
            else:
                s_try = s + 0.5 * step
            if abs(s_try - s) <= 1e-10:
                break
            r_try, daz_try, f_try = _rhumb_xtd_eval(line, s_try, lon3, lat3, geod_inv)  # type: ignore[arg-type]
            if not _isfinite(r_try):
                break
            if f_try > 0.0 and (
                not _isfinite(s_pos) or (s_try > s_pos and (not _isfinite(s_neg) or s_try < s_neg))
            ):
                s_pos = s_try
            elif f_try < 0.0 and (
                not _isfinite(s_neg) or (s_try < s_neg and (not _isfinite(s_pos) or s_try > s_pos))
            ):
                s_neg = s_try
            if r_try < r_cur or (r_try <= r_cur + 1e-9 * max(1.0, r_cur) and abs(f_try) < abs(f)):
                prev_s, prev_f = s, f
                s, r_cur, d_az, f = s_try, r_try, daz_try, f_try
            else:
                prev_s, prev_f = s_try, f_try

    xtd = 0.0 if r_cur == 0.0 else (r_cur if d_az >= 0.0 else -r_cur)
    if xtd == 0.0:
        xtd = 0.0
    atd = 0.0 if s == 0.0 else s

    if clamp and (atd < 0.0 or atd > s12):
        d1 = geodesic_distance_scalar(la1, lo1, lat3, lon3)
        d2 = geodesic_distance_scalar(lat2, lon2, lat3, lon3)
        if d1 <= d2:
            d_min, atd_c = d1, 0.0
        else:
            d_min, atd_c = d2, s12
        if d_min == 0.0:
            return 0.0, atd_c
        xtd_c = _copysign(d_min, xtd) if xtd != 0.0 else d_min
        return (0.0 if xtd_c == 0.0 else xtd_c), atd_c

    return xtd, atd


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
    if not (
        -90.0 <= la1 <= 90.0
        and -90.0 <= la2 <= 90.0
        and -90.0 <= la3 <= 90.0
        and _isfinite(lo1)
        and _isfinite(lo2)
        and _isfinite(lo3)
    ):
        return _NAN, _NAN
    line, s12 = RhumbLine.from_inverse(la1, lo1, la2, lo2)
    if not line._valid or s12 == 0.0 or not _isfinite(s12):
        return _NAN, _NAN
    return _rhumb_cross_track_from_line(line, s12, la2, lo2, la3, lo3, clamp=clamp)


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
) -> tuple[float, float]: ...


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
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Compute signed WGS84 geodesic cross-track and rhumb along-track `(xtd, atd)`.

    Examples
    --------
    >>> import dromic
    >>> xtd, atd = dromic.rhumb_cross_track(0.0, 0.0, 0.0, 10.0, -1.0, 5.0)
    >>> (round(xtd, 2), round(atd, 2))
    (110574.39, 556597.45)
    """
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
        s_la1, s_lo1 = float(la1.item()), float(lo1.item())
        s_la2, s_lo2 = float(la2.item()), float(lo2.item())
        line, s12 = RhumbLine.from_inverse(s_la1, s_lo1, s_la2, s_lo2)
        if not line._valid or s12 == 0.0 or not _isfinite(s12):
            o_xtd.fill(_NAN)
            o_atd.fill(_NAN)
            return o_xtd, o_atd
        fx = o_xtd.reshape(-1)
        fa = o_atd.reshape(-1)
        f_la3 = la3_b.flat
        f_lo3 = lo3_b.flat
        for i in range(n):
            fx[i], fa[i] = _rhumb_cross_track_from_line(
                line, s12, s_la2, s_lo2, float(f_la3[i]), float(f_lo3[i]), clamp=clamp
            )
        return o_xtd, o_atd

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
    fx = o_xtd.reshape(-1)
    fa = o_atd.reshape(-1)
    f_la1, f_lo1 = la1_b.flat, lo1_b.flat
    f_la2, f_lo2 = la2_b.flat, lo2_b.flat
    f_la3, f_lo3 = la3_b.flat, lo3_b.flat
    for i in range(n):
        fx[i], fa[i] = rhumb_cross_track_scalar(
            float(f_la1[i]),
            float(f_lo1[i]),
            float(f_la2[i]),
            float(f_lo2[i]),
            float(f_la3[i]),
            float(f_lo3[i]),
            clamp=clamp,
        )
    return o_xtd, o_atd


__all__ = [
    "GeodesicLine",
    "RhumbLine",
    "RhumbPoint",
    "RhumbPointTable",
    "rhumb_cross_track",
    "rhumb_cross_track_scalar",
]
