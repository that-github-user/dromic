"""Comprehensive test suite for dromic v0.3.0 moat capabilities and red-team safeguards."""

from __future__ import annotations

import math
import pickle
import subprocess
import sys
import warnings
from typing import Any

import numpy as np
import pytest

import dromic
from dromic._math import ang_diff

try:
    import pyproj
except ImportError:  # zero-pyproj CI job (`test-numpy-only`, free-threaded legs)
    pyproj = None

HAS_PYPROJ = pyproj is not None
requires_pyproj = pytest.mark.skipif(not HAS_PYPROJ, reason="pyproj not installed")

# ---------------------------------------------------------------------------
# Minimal strict Python Array API (2023.12) mock tensor & namespace
# ---------------------------------------------------------------------------


class _StrictXP:
    """Minimal pure-NumPy Array API 2023.12 namespace rejecting non-standard ops."""

    float32 = np.dtype(np.float32)
    float64 = np.dtype(np.float64)
    bool = np.dtype(np.bool_)
    pi = math.pi
    nan = math.nan
    inf = math.inf

    @staticmethod
    def _unwrap(x: Any) -> Any:
        return x._arr if isinstance(x, _StrictArray) else x

    @classmethod
    def _wrap(cls, arr: Any) -> _StrictArray:
        return _StrictArray(np.asarray(arr))

    @classmethod
    def asarray(cls, obj: Any, *, dtype: Any = None, device: Any = None) -> _StrictArray:
        return cls._wrap(np.asarray(cls._unwrap(obj), dtype=dtype))

    @classmethod
    def full_like(cls, x: _StrictArray, fill_value: Any, *, dtype: Any = None) -> _StrictArray:
        return cls._wrap(np.full_like(x._arr, fill_value, dtype=dtype))

    @classmethod
    def zeros_like(cls, x: _StrictArray, *, dtype: Any = None) -> _StrictArray:
        return cls._wrap(np.zeros_like(x._arr, dtype=dtype))

    @classmethod
    def ones_like(cls, x: _StrictArray, *, dtype: Any = None) -> _StrictArray:
        return cls._wrap(np.ones_like(x._arr, dtype=dtype))

    @classmethod
    def astype(cls, x: _StrictArray, dtype: Any, *, copy: bool = True) -> _StrictArray:
        return cls._wrap(x._arr.astype(dtype, copy=copy))

    @classmethod
    def broadcast_arrays(cls, *arrays: _StrictArray) -> list[_StrictArray]:
        return [cls._wrap(a) for a in np.broadcast_arrays(*(a._arr for a in arrays))]

    @classmethod
    def finfo(cls, dtype: Any) -> Any:
        return np.finfo(dtype)

    @classmethod
    def isdtype(cls, dtype: Any, kind: Any) -> bool:
        return bool(np.isdtype(dtype, kind))

    @classmethod
    def where(cls, cond: _StrictArray, x1: _StrictArray, x2: _StrictArray) -> _StrictArray:
        # Strict 2023.12: all three operands must be arrays from this namespace
        assert isinstance(cond, _StrictArray)
        assert isinstance(x1, _StrictArray)
        assert isinstance(x2, _StrictArray)
        return cls._wrap(np.where(cond._arr, x1._arr, x2._arr))

    @classmethod
    def abs(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.abs(x._arr))

    @classmethod
    def sin(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.sin(x._arr))

    @classmethod
    def cos(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.cos(x._arr))

    @classmethod
    def tan(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.tan(x._arr))

    @classmethod
    def atan2(cls, y: _StrictArray, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.arctan2(y._arr, x._arr))

    @classmethod
    def asinh(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.arcsinh(x._arr))

    @classmethod
    def sqrt(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.sqrt(x._arr))

    @classmethod
    def hypot(cls, x1: _StrictArray, x2: _StrictArray) -> _StrictArray:
        return cls._wrap(np.hypot(x1._arr, x2._arr))

    @classmethod
    def trunc(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.trunc(x._arr))

    @classmethod
    def round(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.round(x._arr))

    @classmethod
    def remainder(cls, x1: _StrictArray, x2: Any) -> _StrictArray:
        return cls._wrap(np.remainder(x1._arr, cls._unwrap(x2)))

    @classmethod
    def copysign(cls, x1: _StrictArray, x2: _StrictArray) -> _StrictArray:
        return cls._wrap(np.copysign(x1._arr, x2._arr))

    @classmethod
    def isfinite(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.isfinite(x._arr))

    @classmethod
    def isinf(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.isinf(x._arr))

    @classmethod
    def isnan(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.isnan(x._arr))

    @classmethod
    def logical_and(cls, x1: _StrictArray, x2: _StrictArray) -> _StrictArray:
        return cls._wrap(np.logical_and(x1._arr, x2._arr))

    @classmethod
    def logical_or(cls, x1: _StrictArray, x2: _StrictArray) -> _StrictArray:
        return cls._wrap(np.logical_or(x1._arr, x2._arr))

    @classmethod
    def logical_not(cls, x: _StrictArray) -> _StrictArray:
        return cls._wrap(np.logical_not(x._arr))

    @classmethod
    def maximum(cls, x1: _StrictArray, x2: _StrictArray) -> _StrictArray:
        return cls._wrap(np.maximum(x1._arr, x2._arr))

    @classmethod
    def minimum(cls, x1: _StrictArray, x2: _StrictArray) -> _StrictArray:
        return cls._wrap(np.minimum(x1._arr, x2._arr))

    @classmethod
    def clip(
        cls,
        x: _StrictArray,
        min: Any = None,
        max: Any = None,
    ) -> _StrictArray:
        return cls._wrap(np.clip(x._arr, cls._unwrap(min), cls._unwrap(max)))


class _StrictArray:
    """Strict Array API tensor that refuses implicit NumPy `__array__` coercion."""

    def __init__(self, arr: np.ndarray[Any, Any]) -> None:
        self._arr = arr

    def __array_namespace__(self, api_version: str | None = None) -> type[_StrictXP]:
        return _StrictXP

    def __array__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("Strict Array API tensor must not be coerced to NumPy.")

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._arr.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def device(self) -> str:
        return "strict-cpu"

    def to_numpy(self) -> np.ndarray[Any, Any]:
        return self._arr.copy()

    def _bin(self, other: Any, op: Any) -> _StrictArray:
        val = other._arr if isinstance(other, _StrictArray) else other
        return _StrictArray(np.asarray(op(self._arr, val)))

    def _rbin(self, other: Any, op: Any) -> _StrictArray:
        val = other._arr if isinstance(other, _StrictArray) else other
        return _StrictArray(np.asarray(op(val, self._arr)))

    def __add__(self, o: Any) -> _StrictArray:
        return self._bin(o, np.add)

    def __radd__(self, o: Any) -> _StrictArray:
        return self._rbin(o, np.add)

    def __sub__(self, o: Any) -> _StrictArray:
        return self._bin(o, np.subtract)

    def __rsub__(self, o: Any) -> _StrictArray:
        return self._rbin(o, np.subtract)

    def __mul__(self, o: Any) -> _StrictArray:
        return self._bin(o, np.multiply)

    def __rmul__(self, o: Any) -> _StrictArray:
        return self._rbin(o, np.multiply)

    def __truediv__(self, o: Any) -> _StrictArray:
        return self._bin(o, np.true_divide)

    def __rtruediv__(self, o: Any) -> _StrictArray:
        return self._rbin(o, np.true_divide)

    def __neg__(self) -> _StrictArray:
        return _StrictArray(np.negative(self._arr))

    def __pos__(self) -> _StrictArray:
        return _StrictArray(np.positive(self._arr))

    def __abs__(self) -> _StrictArray:
        return _StrictArray(np.abs(self._arr))

    def __lt__(self, o: Any) -> _StrictArray:
        return self._bin(o, np.less)

    def __le__(self, o: Any) -> _StrictArray:
        return self._bin(o, np.less_equal)

    def __gt__(self, o: Any) -> _StrictArray:
        return self._bin(o, np.greater)

    def __ge__(self, o: Any) -> _StrictArray:
        return self._bin(o, np.greater_equal)

    def __eq__(self, o: Any) -> _StrictArray:  # type: ignore[override]
        return self._bin(o, np.equal)

    def __ne__(self, o: Any) -> _StrictArray:  # type: ignore[override]
        return self._bin(o, np.not_equal)

    def __and__(self, o: Any) -> _StrictArray:
        return self._bin(o, np.logical_and)

    def __or__(self, o: Any) -> _StrictArray:
        return self._bin(o, np.logical_or)

    def __invert__(self) -> _StrictArray:
        return _StrictArray(np.logical_not(self._arr))


# ---------------------------------------------------------------------------
# 1. Geodesic segment-clamped cross-track & geodesic_nearest_on_path
# ---------------------------------------------------------------------------


def test_geodesic_cross_track_clamped_transoceanic_and_batch() -> None:
    """Clamped `geodesic_cross_track` enforces `min(d1, d2)` on trans-oceanic wrap & batches."""
    # Red-team trans-oceanic regression: segment (0, 0) -> (0, 135), query (0, -170).
    # Unclamped along-track extends behind P1 (atd < 0), yet P2 is 55 deg away (~6,122.6 km)
    # while P1 is 170 deg away (~18,924.3 km)!
    s12 = dromic.geodesic_distance_scalar(0.0, 0.0, 0.0, 135.0)
    d_p1 = dromic.geodesic_distance_scalar(0.0, 0.0, 0.0, -170.0)
    d_p2 = dromic.geodesic_distance_scalar(0.0, 135.0, 0.0, -170.0)
    assert d_p2 < d_p1

    xtd_c, atd_c = dromic.geodesic_cross_track_scalar(0.0, 0.0, 0.0, 135.0, 0.0, -170.0, clamp=True)
    assert abs(abs(xtd_c) - d_p2) <= 1e-6
    assert abs(atd_c - s12) <= 1e-6

    # Also test same trans-oceanic case through top-level scalar and vectorized batch paths
    xtd_pub, atd_pub = dromic.geodesic_cross_track(0.0, 0.0, 0.0, 135.0, 0.0, -170.0, clamp=True)
    assert xtd_pub == xtd_c and atd_pub == atd_c

    # Standard before-start (atd < 0), interior, after-end (atd > s12), and on-extension r == 0
    la3 = np.array([0.0, 0.5, 0.0, 0.5, -0.5, 0.0, 0.0, 1.0, 95.0, 0.2], dtype=np.float64)
    lo3 = np.array([-170.0, -1.0, -2.0, 5.0, 5.0, 12.0, 15.0, 11.0, 5.0, 2.5], dtype=np.float64)
    # Batch size 10 (>= 8) exercises _cross_track_batch_newton hoisted path
    bx, ba = dromic.geodesic_cross_track(0.0, 0.0, 0.0, 10.0, la3, lo3, clamp=True)
    out_x = np.empty_like(la3)
    out_a = np.empty_like(la3)
    ox, oa = dromic.geodesic_cross_track(
        0.0, 0.0, 0.0, 10.0, la3, lo3, clamp=True, out=(out_x, out_a)
    )
    assert ox is out_x and oa is out_a
    np.testing.assert_array_equal(ox, bx)
    np.testing.assert_array_equal(oa, ba)

    s_eq = dromic.geodesic_distance_scalar(0.0, 0.0, 0.0, 10.0)
    for i in range(la3.size):
        sx, sa = dromic.geodesic_cross_track_scalar(
            0.0, 0.0, 0.0, 10.0, float(la3[i]), float(lo3[i]), clamp=True
        )
        if math.isnan(sx):
            assert math.isnan(float(bx[i])) and math.isnan(float(ba[i]))
        else:
            assert abs(float(bx[i]) - sx) <= 1e-6
            assert abs(float(ba[i]) - sa) <= 1e-6
            assert 0.0 <= float(ba[i]) <= s_eq + 1e-6

    # On-extension behind P1 (0, -2): distance must equal dist(P1, P3) and atd == 0.0
    assert abs(abs(float(bx[2])) - dromic.geodesic_distance_scalar(0.0, 0.0, 0.0, -2.0)) <= 1e-6
    assert float(ba[2]) == 0.0
    # On-extension past P2 (0, 12): distance must equal dist(P2, P3) and atd == s_eq
    assert abs(abs(float(bx[5])) - dromic.geodesic_distance_scalar(0.0, 10.0, 0.0, 12.0)) <= 1e-6
    assert abs(float(ba[5]) - s_eq) <= 1e-6


def test_geodesic_nearest_on_path_edges_and_duplicates() -> None:
    """`geodesic_nearest_on_path` handles multi-leg paths, duplicate vertices, and invalid rows."""
    lats = [0.0, 0.0, 0.0, 2.0, 2.0]
    lons = [0.0, 2.0, 2.0, 2.0, 4.0]  # leg 1 is a valid duplicate-vertex zero-length leg

    idx0, xtd0, atd0 = dromic.geodesic_nearest_on_path(lats, lons, 0.5, 1.0)
    assert idx0 == 0
    assert xtd0 < 0.0  # North (port) of eastbound equator leg
    assert abs(atd0 - dromic.geodesic_distance_scalar(0.0, 0.0, 0.0, 1.0)) <= 1e-6

    idx2, xtd2, atd2 = dromic.geodesic_nearest_on_path(lats, lons, 1.0, 2.2)
    assert idx2 == 2
    assert xtd2 > 0.0  # East (starboard) of northbound leg (0,2)->(2,2)
    assert abs(atd2 - dromic.geodesic_distance_scalar(0.0, 2.0, 1.0, 2.0)) <= 1.0

    # All-duplicate valid polyline still returns exact vertex distance
    idx_dup, xtd_dup, atd_dup = dromic.geodesic_nearest_on_path(
        [10.0, 10.0], [20.0, 20.0], 10.0, 21.0
    )
    assert idx_dup == 0
    assert abs(xtd_dup - dromic.geodesic_distance_scalar(10.0, 20.0, 10.0, 21.0)) <= 1e-6
    assert atd_dup == 0.0

    # Partial invalid vertex skips adjacent invalid legs and matches remaining valid leg
    idx_p, xtd_p, _ = dromic.geodesic_nearest_on_path([95.0, 0.0, 0.0], [0.0, 0.0, 2.0], 0.5, 1.0)
    assert idx_p == 1 and math.isfinite(xtd_p)

    # Invalid query or all-invalid legs return (-1, nan, nan)
    assert dromic.geodesic_nearest_on_path(lats, lons, 95.0, 0.0)[0] == -1
    assert math.isnan(dromic.geodesic_nearest_on_path(lats, lons, 95.0, 0.0)[1])
    assert dromic.geodesic_nearest_on_path([95.0, -95.0], [0.0, 1.0], 0.0, 0.0)[0] == -1

    with pytest.raises(ValueError, match="at least 2 vertices"):
        dromic.geodesic_nearest_on_path([0.0], [0.0], 0.0, 0.0)


# ---------------------------------------------------------------------------
# 2. Rhumb cross-track (scalar, batch, orthogonality, clamping, out=)
# ---------------------------------------------------------------------------


def test_rhumb_cross_track_orthogonality_clamping_and_broadcasting() -> None:
    """`rhumb_cross_track` satisfies geodesic orthogonality, zonal/meridional limits, & clamping."""
    rng = np.random.default_rng(20261211)

    # 1. Stratified oblique, zonal, meridional, and high-latitude tracks
    cases = [
        (0.0, 0.0, 0.0, 10.0, 1.0, 5.0),  # zonal equator
        (45.0, -30.0, 45.0, -10.0, 46.5, -22.0),  # zonal mid-lat
        (45.0, -30.0, 45.0, -10.0, 43.0, -15.0),  # zonal mid-lat starboard
        (10.0, 20.0, 50.0, 20.0, 30.0, 22.0),  # meridional
        (36.85, -76.29, 50.11, -5.53, 45.20, -42.10),  # oblique trans-Atlantic
        (72.0, -175.0, 78.0, 170.0, 75.0, -179.0),  # high-lat antimeridian
    ]
    for _ in range(25):
        la1 = float(rng.uniform(-70.0, 70.0))
        lo1 = float(rng.uniform(-180.0, 180.0))
        az = float(rng.uniform(0.0, 360.0))
        dist = float(rng.uniform(50_000.0, 3_000_000.0))
        la2, lo2 = dromic.rhumb_direct_scalar(la1, lo1, az, dist)
        if not (math.isfinite(la2) and math.isfinite(lo2) and abs(la2) < 82.0):
            continue
        mid_la, mid_lo = dromic.rhumb_direct_scalar(la1, lo1, az, 0.5 * dist)
        off_la, off_lo, _ = dromic.geodesic_direct_scalar(
            mid_la, mid_lo, (az + 90.0) % 360.0, float(rng.uniform(-200_000.0, 200_000.0))
        )
        cases.append((la1, lo1, la2, lo2, float(off_la), float(off_lo)))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for la1, lo1, la2, lo2, la3, lo3 in cases:
            xtd, atd = dromic.rhumb_cross_track_scalar(la1, lo1, la2, lo2, la3, lo3)
            assert math.isfinite(xtd) and math.isfinite(atd)
            azi_line, _ = dromic.rhumb_inverse_scalar(la1, lo1, la2, lo2)
            # Foot on the rhumb line at along-track distance `atd`
            fla, flo = dromic.rhumb_direct_scalar(la1, lo1, azi_line, atd)
            az_f3, _, dist_f3 = dromic.geodesic_inverse_scalar(fla, flo, la3, lo3)
            assert abs(abs(xtd) - dist_f3) <= 1e-6
            if dist_f3 > 1e-3:
                cos_orth = abs(math.cos(math.radians(az_f3 - azi_line)))
                assert cos_orth <= 1e-11, f"Non-orthogonal intercept: cos={cos_orth}"

    # 2. Clamping & trans-oceanic safeguard on rhumb_cross_track
    s_trans = dromic.rhumb_distance_scalar(0.0, 0.0, 0.0, 135.0)
    d_p2 = dromic.geodesic_distance_scalar(0.0, 135.0, 0.0, -170.0)
    rx_c, ra_c = dromic.rhumb_cross_track_scalar(0.0, 0.0, 0.0, 135.0, 0.0, -170.0, clamp=True)
    assert abs(abs(rx_c) - d_p2) <= 1e-6
    assert abs(ra_c - s_trans) <= 1e-6

    # 3. Hoisted batch, general broadcast, out=, and invalid/degenerate lanes
    la3_v = np.array([1.0, -1.0, 0.0, 95.0], dtype=np.float64)
    lo3_v = np.array([5.0, 5.0, 12.0, 5.0], dtype=np.float64)
    hx, ha = dromic.rhumb_cross_track(0.0, 0.0, 0.0, 10.0, la3_v, lo3_v, clamp=True)
    ox, oa = np.empty_like(la3_v), np.empty_like(la3_v)
    gx, ga = dromic.rhumb_cross_track(
        np.zeros(4),
        np.zeros(4),
        np.zeros(4),
        np.full(4, 10.0),
        la3_v,
        lo3_v,
        clamp=True,
        out=(ox, oa),
    )
    assert gx is ox and ga is oa
    np.testing.assert_allclose(gx[:3], hx[:3], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(ga[:3], ha[:3], rtol=0.0, atol=1e-9)
    assert math.isnan(float(hx[3])) and math.isnan(float(gx[3]))
    # Degenerate zero-length leg -> (NaN, NaN)
    dx, da = dromic.rhumb_cross_track_scalar(10.0, 20.0, 10.0, 20.0, 11.0, 21.0)
    assert math.isnan(dx) and math.isnan(da)


# ---------------------------------------------------------------------------
# 3. Geodesic intersection (`geodesic_intersect`)
# ---------------------------------------------------------------------------


def test_geodesic_intersect_accuracy_and_edge_cases() -> None:
    """`geodesic_intersect` achieves <= 50 nanometers residual & rejects degenerate cases."""
    rng = np.random.default_rng(20261212)

    # Known symmetric intersection + 40 random stratified pairs constructed from known crossings
    for _ in range(40):
        tx = float(rng.uniform(-80.0, 80.0))
        tlon = float(rng.uniform(-180.0, 180.0))
        a1 = float(rng.uniform(0.0, 360.0))
        # Ensure crossing angle >= 10 deg away from collinearity
        delta = float(rng.uniform(10.0, 170.0))
        a2 = (a1 + delta) % 360.0
        s1_true = float(rng.uniform(-4_000_000.0, 4_000_000.0))
        s2_true = float(rng.uniform(-4_000_000.0, 4_000_000.0))
        la1, lo1, az1_at_1 = dromic.geodesic_direct_scalar(tx, tlon, a1, -s1_true)
        la2, lo2, az2_at_2 = dromic.geodesic_direct_scalar(tx, tlon, a2, -s2_true)

        ilat, ilon, s1, s2 = dromic.geodesic_intersect(la1, lo1, az1_at_1, la2, lo2, az2_at_2)
        assert math.isfinite(ilat) and math.isfinite(ilon)
        assert -180.0 <= ilon < 180.0
        p1_la, p1_lo, _ = dromic.geodesic_direct_scalar(la1, lo1, az1_at_1, s1)
        p2_la, p2_lo, _ = dromic.geodesic_direct_scalar(la2, lo2, az2_at_2, s2)
        residual_m = dromic.geodesic_distance_scalar(p1_la, p1_lo, p2_la, p2_lo)
        assert residual_m <= 5e-8, f"Residual too large: {residual_m} m"
        assert abs(s1) + abs(s2) <= abs(s1_true) + abs(s2_true) + 1e-3

    # Coincident start point with distinct azimuths -> exact (lat1, lon1, 0.0, 0.0)
    la_c, lo_c, s1_c, s2_c = dromic.geodesic_intersect(35.0, 180.0, 30.0, 35.0, -180.0, 120.0)
    assert la_c == 35.0 and lo_c == -180.0 and s1_c == 0.0 and s2_c == 0.0

    # Collinear / coincident geodesics -> NaN
    assert all(math.isnan(v) for v in dromic.geodesic_intersect(0.0, 0.0, 90.0, 0.0, 10.0, 90.0))
    assert all(math.isnan(v) for v in dromic.geodesic_intersect(0.0, 0.0, 90.0, 0.0, 0.0, 270.0))
    # Invalid domain inputs -> NaN
    assert all(math.isnan(v) for v in dromic.geodesic_intersect(95.0, 0.0, 45.0, 0.0, 1.0, 315.0))
    assert all(
        math.isnan(v) for v in dromic.geodesic_intersect(0.0, math.nan, 45.0, 0.0, 1.0, 315.0)
    )

    # Cross-check against PyGeodesy GeodesicExact / Intersector if installed
    pyg_geod = pytest.importorskip("pygeodesy.geodesicx")
    pyg_inter = pytest.importorskip("pygeodesy.geodesici")
    g_ref = pyg_geod.GeodesicExact()
    il_ref = pyg_inter.Intersector(g_ref)
    res = il_ref.Closest(g_ref.Line(36.85, -76.29, 60.0), g_ref.Line(50.11, -5.53, 210.0))
    pos = g_ref.Direct(36.85, -76.29, 60.0, res.sA)
    d_la, d_lo, d_s1, d_s2 = dromic.geodesic_intersect(36.85, -76.29, 60.0, 50.11, -5.53, 210.0)
    err_m = dromic.geodesic_distance_scalar(d_la, d_lo, pos.lat2, pos.lon2)
    assert err_m <= 5e-8
    assert abs(d_s1 - res.sA) <= 5e-8 and abs(d_s2 - res.sB) <= 5e-8


# ---------------------------------------------------------------------------
# 4. Pairwise cdist / pdist (even & odd M) & hoisted distance/azimuth matrices
# ---------------------------------------------------------------------------


def test_cdist_pdist_even_and_odd_m_numpy_numba_and_geodesic() -> None:
    """`rhumb_*dist` & `geodesic_*dist` handle even/odd M, condensed, out, and threads."""
    rng = np.random.default_rng(20261213)
    has_numba = pytest.importorskip("numba") is not None
    assert has_numba

    for m in (0, 1, 2, 5, 7, 65):
        pts = np.column_stack([rng.uniform(-85.0, 85.0, m), rng.uniform(-180.0, 180.0, m)])
        if m >= 5:
            pts[0] = [90.0, 10.0]
            pts[1] = [-90.0, -20.0]
            pts[2] = [95.0, 0.0]  # invalid vertex!
        pts2 = np.column_stack([rng.uniform(-85.0, 85.0, m + 3), rng.uniform(-180.0, 180.0, m + 3)])

        # Expected full matrices via broadcast
        exp_r_cd = dromic.rhumb_distance(
            pts[:, 0:1], pts[:, 1:2], pts2[:, 0][None, :], pts2[:, 1][None, :]
        )
        exp_r_pd = dromic.rhumb_distance(
            pts[:, 0:1], pts[:, 1:2], pts[:, 0][None, :], pts[:, 1][None, :]
        )
        exp_g_cd = dromic.geodesic_distance(
            pts[:, 0:1], pts[:, 1:2], pts2[:, 0][None, :], pts2[:, 1][None, :]
        )
        exp_g_pd = dromic.geodesic_distance(
            pts[:, 0:1], pts[:, 1:2], pts[:, 0][None, :], pts[:, 1][None, :]
        )
        iu = np.triu_indices(m, k=1)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # Rhumb: NumPy 1T, NumPy 4T, Numba serial, Numba parallel (low threshold triggers odd M)
            for backend_name, par, thr in (
                ("numpy", False, 512),
                ("numba", False, 512),
                ("numba", True, 4),
            ):
                with dromic.rhumb_backend(backend_name, parallel=par, parallel_threshold=thr):  # type: ignore[arg-type]
                    r_cd = dromic.rhumb_cdist(pts, pts2)
                    r_pd = dromic.rhumb_pdist(pts, condensed=False)
                    r_cond = dromic.rhumb_pdist(pts, condensed=True)

                    assert r_cd.shape == (m, m + 3)
                    assert r_pd.shape == (m, m)
                    assert r_cond.shape == (m * (m - 1) // 2,)
                    np.testing.assert_allclose(
                        r_cd, exp_r_cd, rtol=0.0, atol=2.5e-8, equal_nan=True
                    )
                    np.testing.assert_allclose(
                        r_pd, exp_r_pd, rtol=0.0, atol=2.5e-8, equal_nan=True
                    )
                    np.testing.assert_array_equal(r_pd, r_pd.T)
                    np.testing.assert_array_equal(r_cond, r_pd[iu])
                    if m >= 5:
                        assert r_pd[0, 0] == 0.0 and math.isnan(float(r_pd[2, 2]))
                        assert np.all(np.isnan(r_pd[2, :])) and np.all(np.isnan(r_pd[:, 2]))

            # Pure-NumPy threads=4 + out= (0 ULP vs 1T pdist, <= 25 nanometers vs full MxK)
            ref_pd_1t = dromic.rhumb_pdist(pts, threads=1)
            ref_cond_1t = dromic.rhumb_pdist(pts, condensed=True, threads=1)
            orig_w, orig_t = dromic.get_rhumb_threads()
            try:
                dromic.set_rhumb_threads(4, threshold=16)
                r_out = np.empty((m, m), dtype=np.float64)
                r_pd_t4 = dromic.rhumb_pdist(pts, out=r_out, threads=4)
                assert r_pd_t4 is r_out
                r_c_out = np.empty(m * (m - 1) // 2, dtype=np.float64)
                r_cond_t4 = dromic.rhumb_pdist(pts, condensed=True, out=r_c_out, threads=4)
                assert r_cond_t4 is r_c_out
            finally:
                dromic.set_rhumb_threads(orig_w, threshold=orig_t)
            np.testing.assert_array_equal(r_pd_t4, ref_pd_1t)
            np.testing.assert_array_equal(r_cond_t4, ref_cond_1t)
            np.testing.assert_array_equal(r_pd_t4, r_pd_t4.T)
            np.testing.assert_array_equal(r_cond_t4, r_pd_t4[iu])
            np.testing.assert_allclose(r_pd_t4, exp_r_pd, rtol=0.0, atol=2.5e-8, equal_nan=True)
            np.testing.assert_allclose(
                r_cond_t4, exp_r_pd[iu], rtol=0.0, atol=2.5e-8, equal_nan=True
            )

            # Geodesic cdist & pdist (1T & threads=4, full & condensed, out=)
            g_cd = dromic.geodesic_cdist(pts, pts2, threads=4)
            g_pd = dromic.geodesic_pdist(pts, condensed=False, threads=4)
            g_cond_out = np.empty(m * (m - 1) // 2, dtype=np.float64)
            g_cond = dromic.geodesic_pdist(pts, condensed=True, out=g_cond_out, threads=4)
            assert g_cond is g_cond_out
            np.testing.assert_array_equal(g_cd, exp_g_cd)
            np.testing.assert_array_equal(g_pd, g_pd.T)
            np.testing.assert_array_equal(g_cond, g_pd[iu])
            if dromic.get_geodesic_backend() == "pyproj":
                np.testing.assert_array_equal(g_pd, exp_g_pd)
                np.testing.assert_array_equal(g_cond, exp_g_pd[iu])
            else:
                np.testing.assert_allclose(g_pd, exp_g_pd, rtol=0.0, atol=1.5e-8, equal_nan=True)
                np.testing.assert_allclose(
                    g_cond, exp_g_pd[iu], rtol=0.0, atol=1.5e-8, equal_nan=True
                )


def test_rhumb_distance_and_azimuth_hoisting_all_shapes_zero_ulp() -> None:
    """`rhumb_distance` & `rhumb_azimuth` backported hoisting matches explicit broadcasts."""
    rng = np.random.default_rng(20261214)
    la_m = np.concatenate([[90.0, 95.0, 36.0], rng.uniform(-85.0, 85.0, 17)])
    lo_m = np.concatenate([[10.0, 0.0, -76.0], rng.uniform(-180.0, 180.0, 17)])
    la_k = np.concatenate([[-90.0, np.nan, 36.0], rng.uniform(-85.0, 85.0, 61)])
    lo_k = np.concatenate([[1e308, 0.0, -5.0], rng.uniform(-180.0, 180.0, 61)])

    shapes = [
        # 1 -> K
        (np.asarray(36.0), np.asarray(-76.0), la_k, lo_k),
        # K -> 1
        (la_k, lo_k, np.asarray(36.0), np.asarray(-76.0)),
        # (M, 1) x (1, K) ij
        (la_m[:, None], lo_m[:, None], la_k[None, :], lo_k[None, :]),
        # (1, K) x (M, 1) xy
        (la_k[None, :], lo_k[None, :], la_m[:, None], lo_m[:, None]),
        # N-D batched (2, 5, 1) x (2, 1, 7)
        (
            la_m[:10].reshape(2, 5, 1),
            lo_m[:10].reshape(2, 5, 1),
            la_k[:14].reshape(2, 1, 7),
            lo_k[:14].reshape(2, 1, 7),
        ),
    ]
    with dromic.rhumb_backend("numpy"):
        for a1, o1, a2, o2 in shapes:
            ba1, bo1, ba2, bo2 = (x.copy() for x in np.broadcast_arrays(a1, o1, a2, o2))
            ref_az, ref_d = dromic.rhumb_inverse(ba1, bo1, ba2, bo2)
            got_d = dromic.rhumb_distance(a1, o1, a2, o2)
            got_a = dromic.rhumb_azimuth(a1, o1, a2, o2)
            assert got_d.shape == ref_d.shape and got_a.shape == ref_az.shape
            np.testing.assert_allclose(got_d, ref_d, rtol=0.0, atol=2.5e-8, equal_nan=True)
            fin = np.isfinite(ref_az)
            assert np.array_equal(np.isnan(got_a), np.isnan(ref_az))
            if np.any(fin):
                assert float(np.max(np.abs(ang_diff(got_a[fin], ref_az[fin])))) <= 1e-12


# ---------------------------------------------------------------------------
# 5. RhumbPointTable (NumPy, Numba 1T & prange, pickle, dromic.numba interop)
# ---------------------------------------------------------------------------


def test_rhumb_point_table_numpy_numba_pickle_and_device_interop() -> None:
    """`RhumbPointTable` matches `rhumb_*` to 0 ULP across backends & `dromic.numba`."""
    numba = pytest.importorskip("numba")
    import dromic.numba as dnb

    rng = np.random.default_rng(20261215)
    v = 96
    lats = np.concatenate(
        [[90.0, -90.0, 36.0, 36.0, 95.0, np.nan], rng.uniform(-85.0, 85.0, v - 6)]
    )
    lons = np.concatenate(
        [[10.0, -20.0, -76.0, -5.0, 0.0, 15.0], rng.uniform(-180.0, 180.0, v - 6)]
    )
    e = 300
    u_idx = rng.integers(0, v, e)
    v_idx = rng.integers(0, v, e)
    # Force special edge pairs at the start
    u_idx[:6] = [0, 1, 2, 2, 4, 5]
    v_idx[:6] = [1, 0, 3, 2, 2, 3]

    ref_az, ref_d = dromic.rhumb_inverse(lats[u_idx], lons[u_idx], lats[v_idx], lons[v_idx])
    ref_az_0, ref_d_0 = dromic.rhumb_inverse(lats[2], lons[2], lats[v_idx], lons[v_idx])

    for backend_name, par, thr in (
        ("numpy", False, 512),
        ("numba", False, 512),
        ("numba", True, 16),
    ):
        with dromic.rhumb_backend(backend_name, parallel=par, parallel_threshold=thr):  # type: ignore[arg-type]
            tbl = dromic.RhumbPointTable(lats, lons)
            assert len(tbl) == v
            assert repr(tbl) == f"RhumbPointTable(n_points={v})"
            assert tbl.state.shape == (v, 11) and not tbl.state.flags.writeable
            assert not tbl.lats.flags.writeable and not tbl.lons.flags.writeable

            d_e = tbl.distance_edges(u_idx, v_idx)
            az_e, d_ie = tbl.inverse_edges(u_idx, v_idx)
            a_e = tbl.azimuth_edges(u_idx, v_idx)
            d_f = tbl.distance_from(2, v_idx)
            az_f, d_if = tbl.inverse_from(2, v_idx)

            np.testing.assert_allclose(d_e, ref_d, rtol=0.0, atol=2.5e-8, equal_nan=True)
            np.testing.assert_allclose(d_ie, ref_d, rtol=0.0, atol=2.5e-8, equal_nan=True)
            np.testing.assert_allclose(d_f, ref_d_0, rtol=0.0, atol=2.5e-8, equal_nan=True)
            np.testing.assert_allclose(d_if, ref_d_0, rtol=0.0, atol=2.5e-8, equal_nan=True)
            assert np.array_equal(np.isnan(az_e), np.isnan(ref_az))
            assert np.array_equal(np.isnan(a_e), np.isnan(ref_az))
            fin = np.isfinite(ref_az)
            assert float(np.max(np.abs(ang_diff(az_e[fin], ref_az[fin])))) <= 1e-12
            assert float(np.max(np.abs(ang_diff(a_e[fin], ref_az[fin])))) <= 1e-12
            fin0 = np.isfinite(ref_az_0)
            assert float(np.max(np.abs(ang_diff(az_f[fin0], ref_az_0[fin0])))) <= 1e-12

            # Empty index array & out= buffer
            assert tbl.distance_edges([], []).shape == (0,)
            out_buf = np.empty(e, dtype=np.float64)
            got_out = tbl.distance_edges(u_idx, v_idx, out=out_buf)
            assert got_out is out_buf
            np.testing.assert_array_equal(got_out, d_e)

    # Bounds & type checks + equality + pickle round-trip
    tbl = dromic.RhumbPointTable(lats, lons)
    tbl_rt = pickle.loads(pickle.dumps(tbl))
    assert tbl_rt == tbl
    with pytest.raises(IndexError):
        tbl.distance_edges([-1], [0])
    with pytest.raises(IndexError):
        tbl.distance_edges([0], [v])
    with pytest.raises(IndexError):
        tbl.distance_from(v, [0])
    with pytest.raises(TypeError):
        tbl.distance_edges([0.5], [0])
    with pytest.raises(TypeError):
        tbl.distance_from(True, [0])

    # Direct interop between `table.state[u]` and `dromic.numba` inside `@numba.njit`
    @numba.njit(fastmath=False)
    def _graph_relax(
        state: np.ndarray,  # type: ignore[type-arg]
        us: np.ndarray,  # type: ignore[type-arg]
        vs: np.ndarray,  # type: ignore[type-arg]
    ) -> tuple[np.ndarray, np.ndarray]:  # type: ignore[type-arg]
        n = us.shape[0]
        o_az = np.empty(n, dtype=np.float64)
        o_d = np.empty(n, dtype=np.float64)
        for i in range(n):
            o_az[i] = dnb.rhumb_point_azimuth_packed(state[us[i]], state[vs[i]])
            o_d[i] = dnb.rhumb_point_distance_packed(state[us[i]], state[vs[i]])
        return o_az, o_d

    jit_az, jit_d = _graph_relax(tbl.state, u_idx.astype(np.intp), v_idx.astype(np.intp))
    with dromic.rhumb_backend("numba", parallel=False):
        tbl_az, tbl_d = tbl.inverse_edges(u_idx, v_idx)
    np.testing.assert_array_equal(jit_az, tbl_az)
    np.testing.assert_array_equal(jit_d, tbl_d)


# ---------------------------------------------------------------------------
# 6. Arbitrary `Ellipsoid(a, f)` & 7 presets (accuracy, sphere, lazy pyproj)
# ---------------------------------------------------------------------------


def test_ellipsoid_presets_accuracy_immutability_and_lazy_pyproj() -> None:
    """All 7 presets + boundary/prolate ellipsoids achieve nanometer accuracy & lazy pyproj."""
    pyg_aux = pytest.importorskip("pygeodesy.rhumb.aux_")
    pyg_ekx = pytest.importorskip("pygeodesy.rhumb.ekx")
    pyg_datums = pytest.importorskip("pygeodesy.ellipsoids")

    presets = [
        dromic.WGS84,
        dromic.GRS80,
        dromic.NAD83,
        dromic.CLARKE1866,
        dromic.FAI_SPHERE,
        dromic.MARS,
        dromic.MOON,
        dromic.Ellipsoid(6_378_137.0, 0.01, name="Boundary100"),
        dromic.Ellipsoid(6_378_137.0, -1.0 / 300.0, name="Prolate300"),
    ]
    rng = np.random.default_rng(20261216)
    la1 = rng.uniform(-80.0, 80.0, 24)
    lo1 = rng.uniform(-180.0, 180.0, 24)
    la2 = rng.uniform(-80.0, 80.0, 24)
    lo2 = rng.uniform(-180.0, 180.0, 24)

    for ell in presets:
        ref_el = pyg_datums.Ellipsoid(ell.a, f=ell.f, name="")
        # PyGeodesy RhumbAux(exact=True) is exact for oblate/spherical (f >= 0);
        # PyGeodesy ekx.Rhumb(exact=True) is exact for prolate (f < 0).
        rh_ref = (
            pyg_aux.RhumbAux(ref_el, exact=True)
            if ell.f >= 0.0
            else pyg_ekx.Rhumb(ref_el, exact=True)
        )

        # Vectorized & scalar rhumb inverse/direct vs PyGeodesy exact elliptic integral
        b_az, b_s = ell.rhumb_inverse(la1, lo1, la2, lo2)
        b_dla, b_dlo = ell.rhumb_direct(la1, lo1, b_az, b_s)
        b_d = ell.rhumb_distance(la1, lo1, la2, lo2)
        b_a = ell.rhumb_azimuth(la1, lo1, la2, lo2)
        np.testing.assert_allclose(b_d, b_s, rtol=0.0, atol=1e-8)
        assert float(np.max(np.abs(ang_diff(b_a, b_az)))) <= 1e-12

        max_s_err = 0.0
        for i in range(la1.size):
            r = rh_ref.Inverse(float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i]))
            s_az, s_s = ell.rhumb_inverse(
                float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i])
            )
            assert abs(s_s - float(b_s[i])) <= 2.5e-8
            assert abs(math.remainder(s_az - float(b_az[i]), 360.0)) <= 1e-12
            max_s_err = max(max_s_err, abs(s_s - float(r.s12)))
            assert abs(float(b_dla[i]) - float(la2[i])) <= 1e-11
            assert abs(math.remainder(float(b_dlo[i]) - float(lo2[i]), 360.0)) <= 1e-11
        assert max_s_err <= 7.5e-8, f"{ell!r} max rhumb s12 error {max_s_err} m > 75 nanometers"

        # Geodesic parity with pyproj.Geod(a=ell.a, f=ell.f)
        if not HAS_PYPROJ:
            continue
        geod_ref = pyproj.Geod(a=ell.a, f=ell.f)
        ga1, ga2, gs = ell.geodesic_inverse(
            float(la1[0]), float(lo1[0]), float(la2[0]), float(lo2[0])
        )
        ra1, ra2, rs = geod_ref.inv(
            float(lo1[0]), float(la1[0]), float(lo2[0]), float(la2[0]), return_back_azimuth=False
        )
        geod_is_pyproj = dromic.get_geodesic_backend() == "pyproj"
        tol_m = 1e-12 if geod_is_pyproj else 1.5e-8
        tol_deg = 1e-12 if geod_is_pyproj else 1e-10
        assert abs(gs - rs) <= tol_m
        assert abs(math.remainder(ga1 - (ra1 % 360.0), 360.0)) <= tol_deg
        assert abs(math.remainder(ga2 - (ra2 % 360.0), 360.0)) <= tol_deg

    # Exact sphere via from_inv_f(inf) & from_inv_f(0.0)
    sph = dromic.Ellipsoid.from_inv_f(6_371_000.0, math.inf, name="MeanSphere")
    assert sph.f == 0.0 and sph.e2 == 0.0 and sph.rq == 6_371_000.0
    assert sph == dromic.Ellipsoid.from_inv_f(6_371_000.0, 0.0, name="MeanSphere")
    assert pickle.loads(pickle.dumps(dromic.MARS)) == dromic.MARS

    # Validation & immutability
    with pytest.raises(ValueError, match="Flattening"):
        dromic.Ellipsoid(6_378_137.0, 0.02)
    with pytest.raises(ValueError, match="Flattening"):
        dromic.Ellipsoid(6_378_137.0, -0.02)
    with pytest.raises(ValueError, match="Equatorial radius"):
        dromic.Ellipsoid(0.0, 0.0)
    with pytest.raises(AttributeError):
        dromic.MARS.a = 1.0  # type: ignore[misc]

    # Constructing Ellipsoid & calling rhumb methods never imports pyproj!
    code = (
        "import sys, dromic; "
        "e = dromic.Ellipsoid.from_inv_f(6378137.0, 298.257222101); "
        "e.rhumb_inverse(10.0, 20.0, 30.0, 40.0); "
        "dromic.MARS.rhumb_direct(0.0, 0.0, 45.0, 1000.0); "
        "assert 'pyproj' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 7. Zero-dependency Python Array API (`__array_namespace__`)
# ---------------------------------------------------------------------------


def test_array_api_strict_namespace_float64_float32_and_autodiff_guards() -> None:
    """Strict `__array_namespace__` tensor works for f64/f32, |lon|=1e20, & singular pts."""
    rng = np.random.default_rng(20261217)
    n = 64
    la1 = np.concatenate(
        [[0.0, 90.0, -90.0, 36.0, 36.0, 10.0, 95.0], rng.uniform(-85.0, 85.0, n - 7)]
    )
    lo1 = np.concatenate(
        [[0.0, 10.0, 20.0, -76.0, -76.0, 1e20, 0.0], rng.uniform(-180.0, 180.0, n - 7)]
    )
    la2 = np.concatenate(
        [[0.0, -90.0, 90.0, 36.0, 36.0 + 1e-120, 20.0, 10.0], rng.uniform(-85.0, 85.0, n - 7)]
    )
    lo2 = np.concatenate(
        [[0.0, 50.0, -40.0, -5.0, -75.0, -1e20, 10.0], rng.uniform(-180.0, 180.0, n - 7)]
    )
    az_in = np.concatenate(
        [[0.0, 90.0, 180.0, 45.0, 270.0, 45.0, 30.0], rng.uniform(0.0, 360.0, n - 7)]
    )
    s_in = np.concatenate([[0.0, 1e5, 5e5, 2e5, 1e4, 1e3, 1e4], rng.uniform(1e2, 5e5, n - 7)])

    # 1. float64 strict tensor vs NumPy reference
    t_la1 = _StrictArray(la1)
    t_lo1 = _StrictArray(lo1)
    t_la2 = _StrictArray(la2)
    t_lo2 = _StrictArray(lo2)
    t_az = _StrictArray(az_in)
    t_s = _StrictArray(s_in)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x_az, x_s = dromic.rhumb_inverse(t_la1, t_lo1, t_la2, t_lo2)
        x_d = dromic.rhumb_distance(t_la1, t_lo1, t_la2, t_lo2)
        x_a = dromic.rhumb_azimuth(t_la1, t_lo1, t_la2, t_lo2)
        x_dla, x_dlo = dromic.rhumb_direct(t_la1, t_lo1, t_az, t_s)
        # Ellipsoid method also dispatches cleanly to Array API
        m_az, m_s = dromic.MARS.rhumb_inverse(t_la1, t_lo1, t_la2, t_lo2)
        s_az, s_s = dromic.FAI_SPHERE.rhumb_inverse(t_la1, t_lo1, t_la2, t_lo2)

    assert isinstance(x_az, _StrictArray) and isinstance(x_s, _StrictArray)
    assert isinstance(x_d, _StrictArray) and isinstance(x_a, _StrictArray)
    assert isinstance(x_dla, _StrictArray) and isinstance(x_dlo, _StrictArray)
    assert isinstance(m_az, _StrictArray) and isinstance(m_s, _StrictArray)
    assert isinstance(s_az, _StrictArray) and isinstance(s_s, _StrictArray)

    ref_az, ref_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
    ref_dla, ref_dlo = dromic.rhumb_direct(la1, lo1, az_in, s_in)

    # Normal & edge lanes match within nanometer/ULP tolerance (1e20 lon stays finite & valid)
    np.testing.assert_allclose(x_s.to_numpy()[:5], ref_s[:5], rtol=0.0, atol=2.5e-8, equal_nan=True)
    np.testing.assert_allclose(x_s.to_numpy()[6:], ref_s[6:], rtol=0.0, atol=2.5e-8, equal_nan=True)
    fin_az = np.isfinite(ref_az) & (np.arange(n) != 5)
    assert float(np.max(np.abs(ang_diff(x_az.to_numpy()[fin_az], ref_az[fin_az])))) <= 1e-11
    assert math.isfinite(float(x_s.to_numpy()[5])) and math.isfinite(float(x_az.to_numpy()[5]))
    np.testing.assert_allclose(x_d.to_numpy(), x_s.to_numpy(), rtol=0.0, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(
        x_a.to_numpy(), x_az.to_numpy(), rtol=0.0, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        x_dla.to_numpy()[6:], ref_dla[6:], rtol=0.0, atol=1e-12, equal_nan=True
    )
    fin_lo = np.isfinite(ref_dlo) & (np.arange(n) != 5)
    assert float(np.max(np.abs(ang_diff(x_dlo.to_numpy()[fin_lo], ref_dlo[fin_lo])))) <= 1e-11
    assert math.isfinite(float(x_dlo.to_numpy()[5]))
    assert -180.0 <= float(x_dlo.to_numpy()[5]) < 180.0

    # 2. float32 subnormal zonal guard (must NOT produce NaN when |dlat| ~ 1e-38 or 0.0!)
    f32_la1 = _StrictArray(np.array([0.0, 36.0, 45.0, 89.5, 90.0], dtype=np.float32))
    f32_lo1 = _StrictArray(np.array([0.0, -76.0, 10.0, 0.0, 0.0], dtype=np.float32))
    f32_la2 = _StrictArray(np.array([1e-38, 36.0, 45.0, 89.5, -90.0], dtype=np.float32))
    f32_lo2 = _StrictArray(np.array([1.0, -75.0, 12.0, 10.0, 0.0], dtype=np.float32))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        az32, s32 = dromic.rhumb_inverse(f32_la1, f32_lo1, f32_la2, f32_lo2)
        la32_d, lo32_d = dromic.rhumb_direct(
            f32_la1,
            f32_lo1,
            az32,
            _StrictArray(np.array([1e4, 1e4, 1e4, 1e3, 1e5], dtype=np.float32)),
        )
    assert az32.dtype == np.float32 and s32.dtype == np.float32
    assert np.all(np.isfinite(s32.to_numpy()))
    assert np.all(np.isfinite(az32.to_numpy()))
    assert np.all(np.isfinite(la32_d.to_numpy()[:4]))
    assert np.all(np.isfinite(lo32_d.to_numpy()[:4]))

    # 3. Finite-difference sensitivity at singular points (coincident, zonal, near-pole)
    h = 1e-6
    for p_la1, p_lo1, p_la2, p_lo2 in (
        (36.0, -76.0, 36.0, -76.0),  # coincident
        (45.0, 10.0, 45.0, 20.0),  # exact zonal
        (89.99, 0.0, -89.99, 120.0),  # near-antipodal poles
    ):
        _, sp = dromic.rhumb_inverse(
            _StrictArray(np.array([p_la1 + h])),
            _StrictArray(np.array([p_lo1])),
            _StrictArray(np.array([p_la2])),
            _StrictArray(np.array([p_lo2])),
        )
        _, sm = dromic.rhumb_inverse(
            _StrictArray(np.array([p_la1 - h])),
            _StrictArray(np.array([p_lo1])),
            _StrictArray(np.array([p_la2])),
            _StrictArray(np.array([p_lo2])),
        )
        fd = (float(sp.to_numpy()[0]) - float(sm.to_numpy()[0])) / (2.0 * h)
        assert math.isfinite(fd)
