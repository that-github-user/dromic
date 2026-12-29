"""Adversarial verification for pure-NumPy and Array API (2023.12) Karney (2013) geodesics.

Covers:
1. Pure-NumPy Karney (2013) stratified accuracy (`<= 15 nanometers` vs `pyproj.Geod`) across
   WGS84 (multi-tile `N = 20,000`), oblate/spherical/prolate custom ellipsoids (`|f| <= 0.01`),
   `GeodesicLine`, `intermediate`, `leg_lengths`, `path_length`, `polygon_area_perimeter`,
   `cdist`, `pdist` (`0-ULP` symmetry), `out=` aliasing, `float32`, `MaskedArray`, `0-ULP`
   `1T == 4T` determinism, and domain edge cases.
2. True zero-`pyproj` & zero-`dromic_rs` subprocess execution across the entire geodesic,
   polygon, intersection, cross-track, nearest-on-path, and `RhumbPointTable` API surface.
3. Strict Array API 2023.12 (`_StrictGeodArray`) dispatch across all 9 top-level geodesic APIs
   and 4 `Ellipsoid.geodesic_*` methods under all active CPU backends (`numpy`, `pyproj`, `rust`),
   including `float64` (`<= 15 nanometers`), `float32`, `order="lonlat"`, and error guards.
4. Exact IEEE-754 reverse-mode VJP autodiff tape verifying strictly ZERO `NaN`/`Inf` gradients
   across all singular regimes (coincident, poles, equator, meridian, near/exact antipodal,
   `s12 = 0`) in `float64` & `float32`, plus `< 1e-8` relative error vs central finite differences.
5. The solution of the inverse problem on WGS84 without iteration: lengths, azimuths, and their
   derivatives against values with 45 digits, special pairs of points, single precision, exact
   symmetry, and the same sequence of operations for all pairs.
"""

from __future__ import annotations

import builtins
import importlib.util
import os
import subprocess
import sys
import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from tests._exact_wgs84_oracle import surface_error_m

import dromic
from dromic._constants import WGS84_A, WGS84_F
from dromic._geodesic import geodesic_slopes
from dromic._math import ang_diff, wrap360, wrap_lon180

try:
    import pyproj
except ImportError:  # zero-pyproj CI job (`test-numpy-only`, free-threaded legs)
    pyproj = None

HAS_PYPROJ = pyproj is not None
requires_pyproj = pytest.mark.skipif(not HAS_PYPROJ, reason="pyproj not installed")
# Reference geodesic backend: pyproj.Geod (GeographicLib C) when installed, else the
# pure-NumPy Karney port (<= 15 nm vs GeographicLib).
_REF_GEOD = "pyproj" if HAS_PYPROJ else "numpy"

FloatArray = NDArray[np.float64]
_WGS84_PYPROJ = pyproj.Geod(ellps="WGS84") if HAS_PYPROJ else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_inv_parity(
    got_az1: FloatArray,
    got_az2: FloatArray,
    got_s12: FloatArray,
    ref_az1: FloatArray,
    ref_az2: FloatArray,
    ref_s12: FloatArray,
    *,
    max_s_m: float = 1.5e-8,
    max_az_deg: float = 1e-9,
    label: str = "",
) -> None:
    assert got_s12.shape == ref_s12.shape
    assert np.array_equal(np.isnan(got_az1), np.isnan(ref_az1)), f"{label}: az1 NaN"
    assert np.array_equal(np.isnan(got_az2), np.isnan(ref_az2)), f"{label}: az2 NaN"
    assert np.array_equal(np.isnan(got_s12), np.isnan(ref_s12)), f"{label}: s12 NaN"
    fin = np.isfinite(ref_s12)
    if np.any(fin):
        err_s = float(np.max(np.abs(got_s12[fin] - ref_s12[fin])))
        assert err_s <= max_s_m, f"{label}: s12 err {err_s:.3e} m > {max_s_m:.3e} m"
        assert np.all((got_az1[fin] >= 0.0) & (got_az1[fin] < 360.0))
        assert np.all((got_az2[fin] >= 0.0) & (got_az2[fin] < 360.0))
        az_m = fin & (ref_s12 > 1e-4) & (ref_s12 < 19_980_000.0)
        if np.any(az_m):
            s_az = ref_s12[az_m]
            tol = np.where(
                s_az >= 100.0,
                max_az_deg,
                np.maximum(max_az_deg, np.degrees(5e-9 / s_az)),
            )
            d1 = np.abs(ang_diff(got_az1[az_m], ref_az1[az_m]))
            d2 = np.abs(ang_diff(got_az2[az_m], ref_az2[az_m]))
            assert bool(np.all(d1 <= tol)), f"{label}: az1 err {float(np.max(d1)):.3e} deg"
            assert bool(np.all(d2 <= tol)), f"{label}: az2 err {float(np.max(d2)):.3e} deg"


def _assert_dir_parity(
    got_la: FloatArray,
    got_lo: FloatArray,
    got_az2: FloatArray,
    ref_la: FloatArray,
    ref_lo: FloatArray,
    ref_az2: FloatArray,
    *,
    a: float = 6_378_137.0,
    f: float = 1.0 / 298.257223563,
    max_pos_m: float = 1.5e-8,
    max_az_deg: float = 1e-9,
    label: str = "",
) -> None:
    assert got_la.shape == ref_la.shape
    assert np.array_equal(np.isnan(got_la), np.isnan(ref_la)), f"{label}: la NaN"
    assert np.array_equal(np.isnan(got_lo), np.isnan(ref_lo)), f"{label}: lo NaN"
    assert np.array_equal(np.isnan(got_az2), np.isnan(ref_az2)), f"{label}: az2 NaN"
    fin = np.isfinite(ref_la)
    if np.any(fin):
        assert np.all((got_lo[fin] >= -180.0) & (got_lo[fin] < 180.0))
        assert np.all((got_az2[fin] >= 0.0) & (got_az2[fin] < 360.0))
        if a == 6_378_137.0 and f == 1.0 / 298.257223563:
            pos_err = float(
                np.max(surface_error_m(got_la[fin], got_lo[fin], ref_la[fin], ref_lo[fin]))
            )
        else:
            dlat = np.radians(got_la[fin] - ref_la[fin])
            dlon = np.radians(ang_diff(got_lo[fin], ref_lo[fin]))
            cos_m = np.cos(np.radians(0.5 * (got_la[fin] + ref_la[fin])))
            pos_err = float(a * np.max(np.hypot(dlat, cos_m * dlon)))
        assert pos_err <= max_pos_m, f"{label}: pos err {pos_err:.3e} m > {max_pos_m:.3e} m"
        non_pole = fin & (np.abs(ref_la) < 89.9999)
        if np.any(non_pole):
            az_err = float(np.max(np.abs(ang_diff(got_az2[non_pole], ref_az2[non_pole]))))
            assert az_err <= max_az_deg, f"{label}: az2 err {az_err:.3e} deg > {max_az_deg:.3e} deg"


def _stratified_pairs(seed: int, n_total: int) -> tuple[FloatArray, ...]:
    rng = np.random.default_rng(seed)
    k = n_total // 6
    rem = n_total - 5 * k
    # 1. Global uniform
    g_la1 = rng.uniform(-89.5, 89.5, rem)
    g_lo1 = rng.uniform(-180.0, 180.0, rem)
    g_la2 = rng.uniform(-89.5, 89.5, rem)
    g_lo2 = rng.uniform(-180.0, 180.0, rem)
    # 2. Short legs (0.5 m .. 2 km)
    s_la1 = rng.uniform(-80.0, 80.0, k)
    s_lo1 = rng.uniform(-180.0, 180.0, k)
    s_la2 = np.clip(s_la1 + rng.uniform(-0.01, 0.01, k), -89.9, 89.9)
    s_lo2 = wrap_lon180(s_lo1 + rng.uniform(-0.01, 0.01, k))
    # 3. Equatorial & meridional
    e_la1 = np.zeros(k)
    e_lo1 = rng.uniform(-180.0, 180.0, k)
    e_la2 = np.zeros(k)
    e_lo2 = rng.uniform(-180.0, 180.0, k)
    half = k // 2
    e_la1[:half] = rng.uniform(-89.0, 89.0, half)
    e_la2[:half] = rng.uniform(-89.0, 89.0, half)
    e_lo2[:half] = e_lo1[:half]
    # 4. Polar & near-polar
    p_la1 = rng.choice([-1.0, 1.0], k) * rng.uniform(85.0, 90.0, k)
    p_lo1 = rng.uniform(-180.0, 180.0, k)
    p_la2 = rng.choice([-1.0, 1.0], k) * rng.uniform(85.0, 90.0, k)
    p_lo2 = rng.uniform(-180.0, 180.0, k)
    p_la1[0], p_la2[1] = 90.0, -90.0
    # 5. Antimeridian
    m_la1 = rng.uniform(-75.0, 75.0, k)
    m_lo1 = rng.uniform(170.0, 180.0, k)
    m_la2 = rng.uniform(-75.0, 75.0, k)
    m_lo2 = rng.uniform(-180.0, -170.0, k)
    # 6. Near-antipodal & exact antipodal
    a_la1 = rng.uniform(-80.0, 80.0, k)
    a_lo1 = rng.uniform(-180.0, 180.0, k)
    a_la2 = np.clip(-a_la1 + rng.uniform(-0.4, 0.4, k), -89.99, 89.99)
    a_lo2 = wrap_lon180(a_lo1 + 180.0 + rng.uniform(-0.4, 0.4, k))
    a_la1[0], a_lo1[0], a_la2[0], a_lo2[0] = 0.0, 0.0, 0.0, 180.0
    a_la1[1], a_lo1[1], a_la2[1], a_lo2[1] = 30.0, 10.0, -30.0, -170.0
    a_la1[2], a_lo1[2], a_la2[2], a_lo2[2] = 0.0, 0.0, 0.0, 0.0

    return (
        np.concatenate([g_la1, s_la1, e_la1, p_la1, m_la1, a_la1]),
        np.concatenate([g_lo1, s_lo1, e_lo1, p_lo1, m_lo1, a_lo1]),
        np.concatenate([g_la2, s_la2, e_la2, p_la2, m_la2, a_la2]),
        np.concatenate([g_lo2, s_lo2, e_lo2, p_lo2, m_lo2, a_lo2]),
    )


# ---------------------------------------------------------------------------
# Strict Array API 2023.12 Wrapper (No __array__, No negative slicing, No isclose)
# ---------------------------------------------------------------------------


def _make_strict_xp(*, with_cbrt: bool = True) -> tuple[type[Any], type[Any]]:
    """Build a strict Array API 2023.12 tensor class and namespace pair."""

    def _raw(x: Any) -> Any:
        return x._a if isinstance(x, _StrictGeodArray) else x

    class _XP:
        float64 = np.dtype(np.float64)
        float32 = np.dtype(np.float32)
        int64 = np.dtype(np.int64)
        int32 = np.dtype(np.int32)
        nan = float("nan")

        @staticmethod
        def asarray(obj: Any, *, dtype: Any = None, device: Any = None) -> _StrictGeodArray:
            return _StrictGeodArray(np.asarray(_raw(obj), dtype=dtype))

        @staticmethod
        def astype(
            x: _StrictGeodArray, dtype: Any, *, copy: builtins.bool = True
        ) -> _StrictGeodArray:
            return _StrictGeodArray(
                np.asarray(x._a, dtype=dtype).copy() if copy else x._a.astype(dtype, copy=False)
            )

        @staticmethod
        def isdtype(dtype: Any, kind: str | tuple[str, ...]) -> builtins.bool:
            dt = np.dtype(dtype)
            kinds = (kind,) if isinstance(kind, str) else kind
            for k in kinds:
                if k == "real floating" and np.issubdtype(dt, np.floating):
                    return True
                if k == "bool" and dt == np.dtype(np.bool_):
                    return True
                if k == "integral" and np.issubdtype(dt, np.integer):
                    return True
            return False

        @staticmethod
        def finfo(dtype: Any) -> Any:
            # The attributes of the standard and no others
            info = np.finfo(np.dtype(dtype))
            return SimpleNamespace(
                bits=info.bits,
                eps=float(info.eps),
                max=float(info.max),
                min=float(info.min),
                smallest_normal=float(info.smallest_normal),
                dtype=info.dtype,
            )

        @staticmethod
        def empty(
            shape: tuple[int, ...] | int, *, dtype: Any = None, device: Any = None
        ) -> _StrictGeodArray:
            return _StrictGeodArray(np.empty(shape, dtype=dtype or np.float64))

        @staticmethod
        def zeros_like(x: _StrictGeodArray, *, dtype: Any = None) -> _StrictGeodArray:
            return _StrictGeodArray(np.zeros_like(x._a, dtype=dtype))

        @staticmethod
        def ones_like(x: _StrictGeodArray, *, dtype: Any = None) -> _StrictGeodArray:
            return _StrictGeodArray(np.ones_like(x._a, dtype=dtype))

        @staticmethod
        def full_like(
            x: _StrictGeodArray, fill_value: Any, *, dtype: Any = None
        ) -> _StrictGeodArray:
            return _StrictGeodArray(np.full_like(x._a, fill_value, dtype=dtype))

        @staticmethod
        def arange(
            start: Any,
            stop: Any = None,
            step: Any = 1,
            *,
            dtype: Any = None,
            device: Any = None,
        ) -> _StrictGeodArray:
            arr = (
                np.arange(start, dtype=dtype)
                if stop is None
                else np.arange(start, stop, step, dtype=dtype)
            )
            return _StrictGeodArray(arr)

        @staticmethod
        def linspace(
            start: Any,
            stop: Any,
            num: int,
            *,
            dtype: Any = None,
            device: Any = None,
            endpoint: builtins.bool = True,
        ) -> _StrictGeodArray:
            return _StrictGeodArray(
                np.linspace(start, stop, num, dtype=dtype or np.float64, endpoint=endpoint)
            )

        @staticmethod
        def broadcast_arrays(*arrays: _StrictGeodArray) -> list[_StrictGeodArray]:
            return [_StrictGeodArray(a) for a in np.broadcast_arrays(*[_raw(x) for x in arrays])]

        @staticmethod
        def abs(x: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.abs(_raw(x)))

        @staticmethod
        def sin(x: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.sin(_raw(x)))

        @staticmethod
        def cos(x: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.cos(_raw(x)))

        @staticmethod
        def sqrt(x: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.sqrt(_raw(x)))

        @staticmethod
        def atan2(y: _StrictGeodArray, x: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.arctan2(_raw(y), _raw(x)))

        @staticmethod
        def copysign(x: _StrictGeodArray, y: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.copysign(_raw(x), _raw(y)))

        @staticmethod
        def maximum(x: _StrictGeodArray, y: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.maximum(_raw(x), _raw(y)))

        @staticmethod
        def minimum(x: _StrictGeodArray, y: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.minimum(_raw(x), _raw(y)))

        @staticmethod
        def pow(x: _StrictGeodArray, y: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.power(_raw(x), _raw(y)))

        @staticmethod
        def remainder(x: _StrictGeodArray, y: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.remainder(_raw(x), _raw(y)))

        @staticmethod
        def round(x: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.rint(_raw(x)))

        @staticmethod
        def isfinite(x: _StrictGeodArray) -> _StrictGeodArray:
            return _StrictGeodArray(np.isfinite(_raw(x)))

        @staticmethod
        def where(
            cond: _StrictGeodArray, x: _StrictGeodArray, y: _StrictGeodArray
        ) -> _StrictGeodArray:
            return _StrictGeodArray(np.where(_raw(cond), _raw(x), _raw(y)))

        @staticmethod
        def sum(
            x: _StrictGeodArray, *, axis: int | tuple[int, ...] | None = None, dtype: Any = None
        ) -> _StrictGeodArray:
            return _StrictGeodArray(np.asarray(np.sum(_raw(x), axis=axis, dtype=dtype)))

        @staticmethod
        def take(
            x: _StrictGeodArray, indices: _StrictGeodArray, *, axis: int | None = None
        ) -> _StrictGeodArray:
            return _StrictGeodArray(np.take(_raw(x), _raw(indices), axis=axis))

        @staticmethod
        def flip(
            x: _StrictGeodArray, *, axis: int | tuple[int, ...] | None = None
        ) -> _StrictGeodArray:
            return _StrictGeodArray(np.flip(_raw(x), axis=axis))

        @staticmethod
        def stack(
            arrays: list[_StrictGeodArray] | tuple[_StrictGeodArray, ...], *, axis: int = 0
        ) -> _StrictGeodArray:
            return _StrictGeodArray(np.stack([_raw(a) for a in arrays], axis=axis))

        @staticmethod
        def concat(
            arrays: list[_StrictGeodArray] | tuple[_StrictGeodArray, ...], *, axis: int = 0
        ) -> _StrictGeodArray:
            return _StrictGeodArray(np.concatenate([_raw(a) for a in arrays], axis=axis))

    if with_cbrt:

        def _cbrt(x: Any) -> Any:
            return _StrictGeodArray(np.cbrt(_raw(x)))

        _XP.cbrt = staticmethod(_cbrt)  # type: ignore[attr-defined]

    class _StrictGeodArray:
        def __init__(self, a: Any) -> None:
            self._a = np.asarray(a)

        def __array_namespace__(self, api_version: str | None = None) -> type[_XP]:
            return _XP

        def __array__(self, *args: Any, **kwargs: Any) -> Any:
            raise TypeError("Strict Array API tensor must not be implicitly coerced to NumPy.")

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(int(s) for s in self._a.shape)

        @property
        def ndim(self) -> int:
            return self._a.ndim

        @property
        def size(self) -> int:
            return int(self._a.size)

        @property
        def dtype(self) -> Any:
            return self._a.dtype

        @property
        def device(self) -> str:
            return "strict-cpu"

        def to_numpy(self) -> np.ndarray[Any, Any]:
            return self._a.copy()

        def __getitem__(self, key: Any) -> _StrictGeodArray:
            if isinstance(key, tuple):
                for part in key:
                    if isinstance(part, slice) and part.step is not None and part.step < 0:
                        raise AssertionError("Negative slice step forbidden in Array API 2023.12")
            elif isinstance(key, slice) and key.step is not None and key.step < 0:
                raise AssertionError("Negative slice step forbidden in Array API 2023.12")
            raw_key = tuple(_raw(k) for k in key) if isinstance(key, tuple) else _raw(key)
            return _StrictGeodArray(np.asarray(self._a[raw_key]))

        def __neg__(self) -> _StrictGeodArray:
            return _StrictGeodArray(-self._a)

        def __pos__(self) -> _StrictGeodArray:
            return _StrictGeodArray(+self._a)

        def __add__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(self._a + _raw(o))

        def __radd__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(_raw(o) + self._a)

        def __sub__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(self._a - _raw(o))

        def __rsub__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(_raw(o) - self._a)

        def __mul__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(self._a * _raw(o))

        def __rmul__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(_raw(o) * self._a)

        def __truediv__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(self._a / _raw(o))

        def __rtruediv__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(_raw(o) / self._a)

        def __pow__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(self._a ** _raw(o))

        def __lt__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(self._a < _raw(o))

        def __le__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(self._a <= _raw(o))

        def __gt__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(self._a > _raw(o))

        def __ge__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(self._a >= _raw(o))

        def __eq__(self, o: Any) -> Any:
            return _StrictGeodArray(self._a == _raw(o))

        def __ne__(self, o: Any) -> Any:
            return _StrictGeodArray(self._a != _raw(o))

        def __and__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(np.logical_and(self._a, _raw(o)))

        def __or__(self, o: Any) -> _StrictGeodArray:
            return _StrictGeodArray(np.logical_or(self._a, _raw(o)))

        def __invert__(self) -> _StrictGeodArray:
            return _StrictGeodArray(np.logical_not(self._a))

    return _StrictGeodArray, _XP


# ---------------------------------------------------------------------------
# Exact IEEE-754 Reverse-Mode Autodiff Tape (Faithfully propagates 0 * inf = NaN!)
# ---------------------------------------------------------------------------


def _unbroadcast(grad: np.ndarray[Any, Any], shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    g = np.asarray(grad)
    while g.ndim > len(shape):
        g = np.sum(g, axis=0)
    for ax, dim in enumerate(shape):
        if dim == 1 and g.shape[ax] != 1:
            g = np.sum(g, axis=ax, keepdims=True)
    return g.reshape(shape)


class _VjpTape:
    """Minimal reverse-mode VJP tape faithful to JAX/PyTorch IEEE-754 `0 * inf = NaN` rules."""

    def __init__(self) -> None:
        self.nodes: list[_VjpArray] = []

    def var(self, arr: np.ndarray[Any, Any]) -> _VjpArray:
        node = _VjpArray(np.asarray(arr), self, parents=(), vjp=None)
        self.nodes.append(node)
        return node

    def backward(self, out: _VjpArray, cotangent: np.ndarray[Any, Any] | None = None) -> None:
        for n in self.nodes:
            n.grad = None
        out.grad = (
            np.ones_like(out._a) if cotangent is None else np.asarray(cotangent, dtype=out._a.dtype)
        )
        for n in reversed(self.nodes):
            if n.grad is None or n._vjp is None:
                continue
            parent_grads = n._vjp(n.grad)
            for p, pg in zip(n._parents, parent_grads, strict=True):
                if pg is None:
                    continue
                ug = _unbroadcast(pg, p._a.shape)
                p.grad = ug if p.grad is None else (p.grad + ug)


def _vjp_raw(x: Any) -> np.ndarray[Any, Any]:
    return x._a if isinstance(x, _VjpArray) else np.asarray(x)


def _vjp_wrap(x: Any, tape: _VjpTape, dtype: Any | None = None) -> _VjpArray:
    if isinstance(x, _VjpArray):
        if dtype is None or x._a.dtype == np.dtype(dtype):
            return x
        return _vjp_op(
            tape,
            x._a.astype(dtype),
            (x,),
            lambda g: (g.astype(x._a.dtype),),
        )
    return _VjpArray(np.asarray(x, dtype=dtype), tape, parents=(), vjp=None)


def _vjp_op(
    tape: _VjpTape,
    val: np.ndarray[Any, Any],
    parents: tuple[_VjpArray, ...],
    vjp: Any,
) -> _VjpArray:
    node = _VjpArray(np.asarray(val), tape, parents=parents, vjp=vjp)
    tape.nodes.append(node)
    return node


class _VjpXP:
    float64 = np.dtype(np.float64)
    float32 = np.dtype(np.float32)
    int64 = np.dtype(np.int64)
    int32 = np.dtype(np.int32)
    nan = float("nan")

    def __init__(self, tape: _VjpTape) -> None:
        self._tape = tape

    def asarray(self, obj: Any, *, dtype: Any = None, device: Any = None) -> _VjpArray:
        return _vjp_wrap(obj, self._tape, dtype=dtype)

    def astype(self, x: _VjpArray, dtype: Any, *, copy: builtins.bool = True) -> _VjpArray:
        return _vjp_wrap(x, self._tape, dtype=dtype)

    def isdtype(self, dtype: Any, kind: str | tuple[str, ...]) -> builtins.bool:
        dt = np.dtype(dtype)
        kinds = (kind,) if isinstance(kind, str) else kind
        return any(
            (k == "real floating" and np.issubdtype(dt, np.floating))
            or (k == "bool" and dt == np.dtype(np.bool_))
            or (k == "integral" and np.issubdtype(dt, np.integer))
            for k in kinds
        )

    def finfo(self, dtype: Any) -> Any:
        return np.finfo(np.dtype(dtype))

    def empty(
        self, shape: tuple[int, ...] | int, *, dtype: Any = None, device: Any = None
    ) -> _VjpArray:
        return _vjp_wrap(np.empty(shape, dtype=dtype or np.float64), self._tape)

    def zeros_like(self, x: _VjpArray, *, dtype: Any = None) -> _VjpArray:
        return _vjp_wrap(np.zeros_like(x._a, dtype=dtype), self._tape)

    def ones_like(self, x: _VjpArray, *, dtype: Any = None) -> _VjpArray:
        return _vjp_wrap(np.ones_like(x._a, dtype=dtype), self._tape)

    def full_like(self, x: _VjpArray, fill_value: Any, *, dtype: Any = None) -> _VjpArray:
        return _vjp_wrap(np.full_like(x._a, fill_value, dtype=dtype), self._tape)

    def broadcast_arrays(self, *arrays: _VjpArray) -> list[_VjpArray]:
        wrapped = [_vjp_wrap(a, self._tape) for a in arrays]
        bcast = np.broadcast_arrays(*[w._a for w in wrapped])
        return [
            _vjp_op(self._tape, b, (w,), lambda g: (g,))
            for w, b in zip(wrapped, bcast, strict=True)
        ]

    def abs(self, x: _VjpArray) -> _VjpArray:
        xv = _vjp_wrap(x, self._tape)
        return _vjp_op(self._tape, np.abs(xv._a), (xv,), lambda g: (g * np.sign(xv._a),))

    def sin(self, x: _VjpArray) -> _VjpArray:
        xv = _vjp_wrap(x, self._tape)
        return _vjp_op(self._tape, np.sin(xv._a), (xv,), lambda g: (g * np.cos(xv._a),))

    def cos(self, x: _VjpArray) -> _VjpArray:
        xv = _vjp_wrap(x, self._tape)
        return _vjp_op(self._tape, np.cos(xv._a), (xv,), lambda g: (-g * np.sin(xv._a),))

    def sqrt(self, x: _VjpArray) -> _VjpArray:
        xv = _vjp_wrap(x, self._tape)
        y = np.sqrt(xv._a)
        # Faithful IEEE-754: if xv == 0, 1/(2*0) = inf, so g * inf -> NaN when g == 0!
        return _vjp_op(self._tape, y, (xv,), lambda g: (g * (0.5 / y),))

    def tan(self, x: _VjpArray) -> _VjpArray:
        xv = _vjp_wrap(x, self._tape)
        y = np.tan(xv._a)
        return _vjp_op(self._tape, y, (xv,), lambda g: (g * (1.0 + y * y),))

    def asinh(self, x: _VjpArray) -> _VjpArray:
        xv = _vjp_wrap(x, self._tape)
        return _vjp_op(
            self._tape, np.arcsinh(xv._a), (xv,), lambda g: (g / np.sqrt(1.0 + xv._a * xv._a),)
        )

    def cbrt(self, x: _VjpArray) -> _VjpArray:
        xv = _vjp_wrap(x, self._tape)
        y = np.cbrt(xv._a)
        return _vjp_op(self._tape, y, (xv,), lambda g: (g / (3.0 * y * y),))

    def atan2(self, y: _VjpArray, x: _VjpArray) -> _VjpArray:
        yv, xv = _vjp_wrap(y, self._tape), _vjp_wrap(x, self._tape)
        denom = xv._a * xv._a + yv._a * yv._a
        return _vjp_op(
            self._tape,
            np.arctan2(yv._a, xv._a),
            (yv, xv),
            lambda g: (g * (xv._a / denom), g * (-yv._a / denom)),
        )

    def copysign(self, x: _VjpArray, y: _VjpArray) -> _VjpArray:
        xv, yv = _vjp_wrap(x, self._tape), _vjp_wrap(y, self._tape)
        out = np.copysign(xv._a, yv._a)
        sgn = np.where(np.signbit(xv._a) == np.signbit(yv._a), 1.0, -1.0).astype(xv._a.dtype)
        return _vjp_op(self._tape, out, (xv, yv), lambda g: (g * sgn, None))

    def maximum(self, x: _VjpArray, y: _VjpArray) -> _VjpArray:
        xv, yv = _vjp_wrap(x, self._tape), _vjp_wrap(y, self._tape)
        ge = xv._a >= yv._a
        return _vjp_op(
            self._tape,
            np.maximum(xv._a, yv._a),
            (xv, yv),
            lambda g: (np.where(ge, g, 0.0), np.where(ge, 0.0, g)),
        )

    def minimum(self, x: _VjpArray, y: _VjpArray) -> _VjpArray:
        xv, yv = _vjp_wrap(x, self._tape), _vjp_wrap(y, self._tape)
        le = xv._a <= yv._a
        return _vjp_op(
            self._tape,
            np.minimum(xv._a, yv._a),
            (xv, yv),
            lambda g: (np.where(le, g, 0.0), np.where(le, 0.0, g)),
        )

    def pow(self, x: _VjpArray, y: _VjpArray) -> _VjpArray:
        xv, yv = _vjp_wrap(x, self._tape), _vjp_wrap(y, self._tape)
        out = np.power(xv._a, yv._a)
        return _vjp_op(
            self._tape,
            out,
            (xv, yv),
            lambda g: (g * yv._a * np.power(xv._a, yv._a - 1.0), None),
        )

    def remainder(self, x: _VjpArray, y: _VjpArray) -> _VjpArray:
        xv, yv = _vjp_wrap(x, self._tape), _vjp_wrap(y, self._tape)
        return _vjp_op(self._tape, np.remainder(xv._a, yv._a), (xv,), lambda g: (g,))

    def round(self, x: _VjpArray) -> _VjpArray:
        xv = _vjp_wrap(x, self._tape)
        return _vjp_wrap(np.rint(xv._a), self._tape)

    def isfinite(self, x: _VjpArray) -> _VjpArray:
        return _vjp_wrap(np.isfinite(_vjp_raw(x)), self._tape)

    def where(self, cond: _VjpArray, x: _VjpArray, y: _VjpArray) -> _VjpArray:
        cm = np.asarray(_vjp_raw(cond), dtype=np.bool_)
        xv, yv = _vjp_wrap(x, self._tape), _vjp_wrap(y, self._tape)
        return _vjp_op(
            self._tape,
            np.where(cm, xv._a, yv._a),
            (xv, yv),
            lambda g: (np.where(cm, g, 0.0), np.where(cm, 0.0, g)),
        )

    def sum(
        self, x: _VjpArray, *, axis: int | tuple[int, ...] | None = None, dtype: Any = None
    ) -> _VjpArray:
        xv = _vjp_wrap(x, self._tape)
        val = np.asarray(np.sum(xv._a, axis=axis, dtype=dtype))
        return _vjp_op(self._tape, val, (xv,), lambda g: (np.broadcast_to(g, xv._a.shape).copy(),))


class _VjpArray:
    def __init__(
        self, a: np.ndarray[Any, Any], tape: _VjpTape, *, parents: tuple[_VjpArray, ...], vjp: Any
    ) -> None:
        self._a = np.asarray(a)
        self._tape = tape
        self._xp = _VjpXP(tape)
        self._parents = parents
        self._vjp = vjp
        self.grad: np.ndarray[Any, Any] | None = None

    def __array_namespace__(self, api_version: str | None = None) -> _VjpXP:
        return self._xp

    def __array__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("VJP array must not be implicitly coerced to NumPy.")

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self._a.shape)

    @property
    def ndim(self) -> int:
        return self._a.ndim

    @property
    def size(self) -> int:
        return int(self._a.size)

    @property
    def dtype(self) -> Any:
        return self._a.dtype

    def __neg__(self) -> _VjpArray:
        return _vjp_op(self._tape, -self._a, (self,), lambda g: (-g,))

    def __add__(self, o: Any) -> _VjpArray:
        ov = _vjp_wrap(o, self._tape, dtype=self._a.dtype)
        return _vjp_op(self._tape, self._a + ov._a, (self, ov), lambda g: (g, g))

    def __radd__(self, o: Any) -> _VjpArray:
        return self.__add__(o)

    def __sub__(self, o: Any) -> _VjpArray:
        ov = _vjp_wrap(o, self._tape, dtype=self._a.dtype)
        return _vjp_op(self._tape, self._a - ov._a, (self, ov), lambda g: (g, -g))

    def __rsub__(self, o: Any) -> _VjpArray:
        ov = _vjp_wrap(o, self._tape, dtype=self._a.dtype)
        return _vjp_op(self._tape, ov._a - self._a, (ov, self), lambda g: (g, -g))

    def __mul__(self, o: Any) -> _VjpArray:
        ov = _vjp_wrap(o, self._tape, dtype=self._a.dtype)
        return _vjp_op(self._tape, self._a * ov._a, (self, ov), lambda g: (g * ov._a, g * self._a))

    def __rmul__(self, o: Any) -> _VjpArray:
        return self.__mul__(o)

    def __truediv__(self, o: Any) -> _VjpArray:
        ov = _vjp_wrap(o, self._tape, dtype=self._a.dtype)
        return _vjp_op(
            self._tape,
            self._a / ov._a,
            (self, ov),
            lambda g: (g / ov._a, -g * self._a / (ov._a * ov._a)),
        )

    def __rtruediv__(self, o: Any) -> _VjpArray:
        ov = _vjp_wrap(o, self._tape, dtype=self._a.dtype)
        return ov.__truediv__(self)

    def __lt__(self, o: Any) -> _VjpArray:
        return _vjp_wrap(self._a < _vjp_raw(o), self._tape)

    def __le__(self, o: Any) -> _VjpArray:
        return _vjp_wrap(self._a <= _vjp_raw(o), self._tape)

    def __gt__(self, o: Any) -> _VjpArray:
        return _vjp_wrap(self._a > _vjp_raw(o), self._tape)

    def __ge__(self, o: Any) -> _VjpArray:
        return _vjp_wrap(self._a >= _vjp_raw(o), self._tape)

    def __eq__(self, o: Any) -> Any:
        return _vjp_wrap(self._a == _vjp_raw(o), self._tape)

    def __ne__(self, o: Any) -> Any:
        return _vjp_wrap(self._a != _vjp_raw(o), self._tape)

    def __and__(self, o: Any) -> _VjpArray:
        return _vjp_wrap(np.logical_and(self._a, _vjp_raw(o)), self._tape)

    def __or__(self, o: Any) -> _VjpArray:
        return _vjp_wrap(np.logical_or(self._a, _vjp_raw(o)), self._tape)

    def __invert__(self) -> _VjpArray:
        return _vjp_wrap(np.logical_not(self._a), self._tape)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Karney (2013) Geodesic Accuracy, Ellipsoids, Threading & Edges
# ---------------------------------------------------------------------------


@requires_pyproj
def test_geodesic_numpy_stratified_accuracy_ellipsoids_and_contracts() -> None:
    """Pure-NumPy Karney (2013) achieves `<= 15 nanometers` vs `pyproj.Geod` & 0-ULP 1T == 4T."""
    la1, lo1, la2, lo2 = _stratified_pairs(20260701, 20_000)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with dromic.geodesic_backend(_REF_GEOD):
            p_az1, p_az2, p_s12 = dromic.geodesic_inverse(la1, lo1, la2, lo2)
            p_dla, p_dlo, p_daz = dromic.geodesic_direct(la1, lo1, p_az1, p_s12)

        with dromic.geodesic_backend("numpy"):
            n_az1, n_az2, n_s12 = dromic.geodesic_inverse(la1, lo1, la2, lo2, threads=1)
            m_az1, m_az2, m_s12 = dromic.geodesic_inverse(la1, lo1, la2, lo2, threads=4)
            np.testing.assert_array_equal(n_az1, m_az1)
            np.testing.assert_array_equal(n_az2, m_az2)
            np.testing.assert_array_equal(n_s12, m_s12)
            _assert_inv_parity(n_az1, n_az2, n_s12, p_az1, p_az2, p_s12, label="numpy_20k_inv")

            # Distance-only & azimuth-only 0-ULP parity vs inverse + 1T == 4T
            nd1 = dromic.geodesic_distance(la1, lo1, la2, lo2, threads=1)
            nd4 = dromic.geodesic_distance(la1, lo1, la2, lo2, threads=4)
            na1 = dromic.geodesic_azimuth(la1, lo1, la2, lo2, threads=1)
            na4 = dromic.geodesic_azimuth(la1, lo1, la2, lo2, threads=4)
            np.testing.assert_array_equal(nd1, n_s12)
            np.testing.assert_array_equal(nd4, n_s12)
            np.testing.assert_array_equal(na1, n_az1)
            np.testing.assert_array_equal(na4, n_az1)

            # Direct multi-tile + 1T == 4T
            d_la1, d_lo1, d_az1 = dromic.geodesic_direct(la1, lo1, p_az1, p_s12, threads=1)
            d_la4, d_lo4, d_az4 = dromic.geodesic_direct(la1, lo1, p_az1, p_s12, threads=4)
            np.testing.assert_array_equal(d_la1, d_la4)
            np.testing.assert_array_equal(d_lo1, d_lo4)
            np.testing.assert_array_equal(d_az1, d_az4)
            _assert_dir_parity(d_la1, d_lo1, d_az1, p_dla, p_dlo, p_daz, label="numpy_20k_dir")

            # Custom ellipsoids: oblate, sphere, prolate (|f| <= 0.01)
            s_la1, s_lo1, s_la2, s_lo2 = _stratified_pairs(20260702, 240)
            ellipsoids = [
                dromic.GRS80,
                dromic.CLARKE1866,
                dromic.MARS,
                dromic.MOON,
                dromic.FAI_SPHERE,
                dromic.Ellipsoid(6_378_137.0, 0.01, name="Oblate01"),
                dromic.Ellipsoid(6_378_137.0, -0.01, name="Prolate01"),
            ]
            for ell in ellipsoids:
                gref = pyproj.Geod(a=ell.a, f=ell.f)
                ra1, ra2, rs = gref.inv(s_lo1, s_la1, s_lo2, s_la2, return_back_azimuth=False)
                ra1_w = wrap360(np.asarray(ra1, dtype=np.float64))
                ra2_w = wrap360(np.asarray(ra2, dtype=np.float64))
                rs_arr = np.asarray(rs, dtype=np.float64) + 0.0
                ea1, ea2, es = ell.geodesic_inverse(s_la1, s_lo1, s_la2, s_lo2)
                _assert_inv_parity(ea1, ea2, es, ra1_w, ra2_w, rs_arr, label=f"ell_inv:{ell.name}")
                np.testing.assert_array_equal(ell.geodesic_distance(s_la1, s_lo1, s_la2, s_lo2), es)
                np.testing.assert_array_equal(ell.geodesic_azimuth(s_la1, s_lo1, s_la2, s_lo2), ea1)

                rlo2, rla2, rdaz = gref.fwd(s_lo1, s_la1, ra1_w, rs_arr, return_back_azimuth=False)
                edla, edlo, edaz = ell.geodesic_direct(s_la1, s_lo1, ra1_w, rs_arr)
                _assert_dir_parity(
                    edla,
                    edlo,
                    edaz,
                    np.asarray(rla2, dtype=np.float64) + 0.0,
                    wrap_lon180(np.asarray(rlo2, dtype=np.float64)),
                    wrap360(np.asarray(rdaz, dtype=np.float64)),
                    a=ell.a,
                    f=ell.f,
                    label=f"ell_dir:{ell.name}",
                )

            # GeodesicLine, intermediate, leg_lengths, path_length, polygon, cdist, pdist
            gl, g_s12 = dromic.GeodesicLine.from_inverse(36.85, -76.29, 50.11, -5.53)
            g_pos = gl.position_scalar(g_s12)
            assert abs(g_pos[0] - 50.11) < 1e-10 and abs(g_pos[1] - (-5.53)) < 1e-10
            u_la, u_lo = gl.sample_uniform(25, g_s12 / 25.0, include_start=True)
            assert u_la.shape == (25,) and u_lo.shape == (25,)
            i_la, i_lo = dromic.geodesic_intermediate(36.85, -76.29, 50.11, -5.53, n_points=15)
            assert i_la.shape == (15,) and abs(float(i_la[-1]) - 50.11) < 1e-10
            assert i_lo.shape == (15,) and abs(float(i_lo[-1]) - (-5.53)) < 1e-10

            poly_la = np.array([0.0, 0.0, 10.0, 10.0])
            poly_lo = np.array([0.0, 10.0, 10.0, 0.0])
            np_area, np_perim = dromic.geodesic_polygon_area_perimeter(poly_la, poly_lo)
            pp_area, pp_perim = _WGS84_PYPROJ.polygon_area_perimeter(poly_lo, poly_la)
            assert abs(np_area - pp_area) <= max(1e-4, 1e-13 * abs(pp_area))
            assert abs(np_perim - pp_perim) <= 1.5e-8

            pts = np.column_stack([s_la1[:40], s_lo1[:40]])
            pts[3, 0] = 95.0  # invalid row
            pd1 = dromic.geodesic_pdist(pts, condensed=False, threads=1)
            pd4 = dromic.geodesic_pdist(pts, condensed=False, threads=4)
            pc1 = dromic.geodesic_pdist(pts, condensed=True, threads=1)
            np.testing.assert_array_equal(pd1, pd4)
            np.testing.assert_array_equal(pd1, pd1.T)
            iu = np.triu_indices(40, k=1)
            np.testing.assert_array_equal(pc1, pd1[iu])
            cd1 = dromic.geodesic_cdist(pts[:20], pts[20:], threads=1)
            cd4 = dromic.geodesic_cdist(pts[:20], pts[20:], threads=4)
            np.testing.assert_array_equal(cd1, cd4)

            # Aliased out=, float32, MaskedArray, strided views, empty n==0
            sub = slice(0, 64)
            a_buf, b_buf, c_buf, d_buf = (
                la1[sub].copy(),
                lo1[sub].copy(),
                la2[sub].copy(),
                lo2[sub].copy(),
            )
            al_res = dromic.geodesic_inverse(a_buf, b_buf, c_buf, d_buf, out=(c_buf, a_buf, b_buf))
            assert al_res[0] is c_buf and al_res[1] is a_buf and al_res[2] is b_buf
            np.testing.assert_array_equal(al_res[2], n_s12[sub])

            f32_s = dromic.geodesic_distance(
                la1[sub].astype(np.float32),
                lo1[sub].astype(np.float32),
                la2[sub].astype(np.float32),
                lo2[sub].astype(np.float32),
            )
            assert f32_s.dtype == np.float64 and np.all(np.isfinite(f32_s))

            ma_la1: Any = np.ma.masked_array([10.0, 20.0, 30.0], mask=[False, True, False])
            ma_d = dromic.geodesic_distance(
                ma_la1, [0.0, 0.0, 0.0], [15.0, 25.0, 35.0], [5.0, 5.0, 5.0]
            )
            assert np.isfinite(ma_d[0]) and np.isnan(ma_d[1]) and np.isfinite(ma_d[2])

            emp = np.empty(0, dtype=np.float64)
            assert dromic.geodesic_distance(emp, emp, emp, emp).shape == (0,)


# ---------------------------------------------------------------------------
# 2. True Zero-pyproj & Zero-dromic_rs Subprocess Coverage
# ---------------------------------------------------------------------------


def test_geodesic_zero_pyproj_and_zero_rust_subprocess_full_surface() -> None:
    """Every geodesic, polygon, intersection, & table API runs with pyproj=None & dromic_rs=None."""
    code = r"""
import math, sys
sys.modules["pyproj"] = None
sys.modules["dromic_rs"] = None
import numpy as np
import dromic

assert dromic.get_rhumb_backend() == "numpy"
assert dromic.get_geodesic_backend() == "numpy"

# Actionable ImportError for explicit pyproj request
try:
    dromic.set_geodesic_backend("pyproj")
except ImportError as exc:
    assert "dromic[pyproj]" in str(exc), str(exc)
else:
    raise AssertionError("Expected ImportError when pyproj is unavailable")

# Top-level WGS84 geodesics (scalar & batch)
az1, az2, s12 = dromic.geodesic_inverse(36.85, -76.29, 50.11, -5.53)
assert 5_500_000.0 < s12 < 5_750_000.0
dla, dlo, daz = dromic.geodesic_direct(36.85, -76.29, az1, s12)
assert abs(dla - 50.11) < 1e-10 and abs(dlo - (-5.53)) < 1e-10
assert dromic.geodesic_distance(36.85, -76.29, 50.11, -5.53) == s12
assert dromic.geodesic_azimuth(36.85, -76.29, 50.11, -5.53) == az1

la = np.array([36.85, 0.0, 89.0])
lo = np.array([-76.29, 0.0, 10.0])
la2 = np.array([50.11, 1.0, 89.0])
lo2 = np.array([-5.53, 1.0, -170.0])
assert dromic.geodesic_distance(la, lo, la2, lo2).shape == (3,)
assert dromic.geodesic_pdist(np.column_stack([la, lo])).shape == (3, 3)
assert dromic.geodesic_cdist(np.column_stack([la, lo]), np.column_stack([la2, lo2])).shape == (3, 3)
assert dromic.geodesic_leg_lengths(la, lo).shape == (2,)
assert dromic.geodesic_path_length(la, lo) > 0.0
assert dromic.geodesic_intermediate(0.0, 0.0, 10.0, 10.0, n_points=5)[0].shape == (5,)

# GeodesicLine & custom Ellipsoid
gl = dromic.GeodesicLine(36.85, -76.29, az1)
assert abs(gl.position_scalar(s12)[0] - 50.11) < 1e-10
assert gl.sample_uniform(10, 50_000.0)[0].shape == (10,)
_, _, ms = dromic.MARS.geodesic_inverse(0.0, 0.0, 10.0, 10.0)
assert ms > 0.0
assert dromic.MARS.geodesic_direct(0.0, 0.0, 45.0, ms)[0] > 0.0
assert dromic.MARS.geodesic_polygon_area_perimeter([0.0, 0.0, 1.0], [0.0, 1.0, 0.0])[0] > 0.0
assert dromic.MARS.rhumb_polygon_area_perimeter([0.0, 0.0, 1.0], [0.0, 1.0, 0.0])[0] > 0.0

# Polygons, intersections, cross-track, nearest-on-path & Table
ga, gp = dromic.geodesic_polygon_area_perimeter([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0])
ra, rp = dromic.rhumb_polygon_area_perimeter([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0])
assert ga > 1e10 and gp > 4e5 and ra > 1e10 and rp > 4e5

ix = dromic.geodesic_intersect(0.0, 0.0, 45.0, 0.0, 10.0, 315.0)
assert all(math.isfinite(v) for v in ix)
six = dromic.geodesic_segment_intersect(-5.0, 0.0, 5.0, 10.0, 5.0, 0.0, -5.0, 10.0)
assert all(math.isfinite(v) for v in six)
grix = dromic.geodesic_rhumb_intersect_scalar(0.0, 0.0, 45.0, 0.0, 10.0, 315.0)
assert all(math.isfinite(v) for v in grix)
grs = dromic.geodesic_rhumb_segment_intersect_scalar(-5.0, 0.0, 5.0, 10.0, 5.0, 0.0, -5.0, 10.0)
assert all(math.isfinite(v) for v in grs)
gr_all = dromic.geodesic_rhumb_segment_intersections(-5.0, 0.0, 5.0, 10.0, 5.0, 0.0, -5.0, 10.0)
assert gr_all[0].size == 1

xt, at = dromic.geodesic_cross_track(0.0, 0.0, 0.0, 10.0, 1.0, 5.0)
assert xt < 0.0 and at > 5e5
seg_i, seg_x, seg_a = dromic.geodesic_nearest_on_path([0.0, 0.0, 5.0], [0.0, 10.0, 20.0], 1.0, 5.0)
assert seg_i == 0 and math.isfinite(seg_x) and math.isfinite(seg_a)

tbl = dromic.RhumbPointTable([0.0, 1.0, 10.0], [0.0, 1.0, 10.0])
idx_r, d_r = tbl.within_radius(0.0, 0.0, 200_000.0, metric="geodesic")
idx_k, d_k = tbl.nearest_k(0.0, 0.0, 2, metric="geodesic")
assert idx_r.tolist() == [0, 1] and idx_k.tolist() == [0, 1]
assert d_r[0] == 0.0 and d_k[0] == 0.0
assert sys.modules.get("pyproj") is None
assert sys.modules.get("dromic_rs") is None
"""
    env = os.environ.copy()
    env.pop("DROMIC_BACKEND", None)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-pyproj/zero-rust subprocess failed:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 3. Array API 2023.12 Geodesics Across All 9 APIs, Ellipsoids & Backends
# ---------------------------------------------------------------------------


def test_geodesic_array_api_strict_all_apis_ellipsoids_and_backends() -> None:
    """Strict 2023.12 tensors route to `_geodesic_array_api` under every active CPU backend."""
    StrictArr, _ = _make_strict_xp(with_cbrt=True)
    StrictNoCbrt, _ = _make_strict_xp(with_cbrt=False)

    la1, lo1, la2, lo2 = _stratified_pairs(20260703, 180)
    with dromic.geodesic_backend(_REF_GEOD):
        ref_az1, ref_az2, ref_s12 = dromic.geodesic_inverse(la1, lo1, la2, lo2)
        ref_dla, ref_dlo, ref_daz = dromic.geodesic_direct(la1, lo1, ref_az1, ref_s12)

    active_backends: list[str] = ["numpy", "pyproj"] if HAS_PYPROJ else ["numpy"]
    if importlib.util.find_spec("dromic_rs") is not None:
        active_backends.append("rust")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for be in active_backends:
            with dromic.geodesic_backend(be):  # type: ignore[arg-type]
                g_az1, g_az2, g_s = dromic.geodesic_inverse(
                    StrictArr(la1), StrictArr(lo1), StrictArr(la2), StrictArr(lo2)
                )
                assert isinstance(g_az1, StrictArr) and isinstance(g_s, StrictArr)
                assert g_s.dtype == np.dtype(np.float64)
                _assert_inv_parity(
                    g_az1.to_numpy(),
                    g_az2.to_numpy(),
                    g_s.to_numpy(),
                    ref_az1,
                    ref_az2,
                    ref_s12,
                    label=f"array_api_inv:{be}",
                )

                g_d = dromic.geodesic_distance(
                    StrictArr(la1), StrictArr(lo1), StrictArr(la2), StrictArr(lo2)
                )
                g_a = dromic.geodesic_azimuth(
                    StrictArr(la1), StrictArr(lo1), StrictArr(la2), StrictArr(lo2)
                )
                assert isinstance(g_d, StrictArr) and isinstance(g_a, StrictArr)
                np.testing.assert_allclose(g_d.to_numpy(), ref_s12, rtol=0.0, atol=1.5e-8)

                g_dla, g_dlo, g_daz = dromic.geodesic_direct(
                    StrictArr(la1), StrictArr(lo1), StrictArr(ref_az1), StrictArr(ref_s12)
                )
                assert isinstance(g_dla, StrictArr)
                _assert_dir_parity(
                    g_dla.to_numpy(),
                    g_dlo.to_numpy(),
                    g_daz.to_numpy(),
                    ref_dla,
                    ref_dlo,
                    ref_daz,
                    label=f"array_api_dir:{be}",
                )

        # Halley cbrt fallback (namespace without xp.cbrt) still <= 15 nanometers!
        nc_az1, nc_az2, nc_s = dromic.geodesic_inverse(
            StrictNoCbrt(la1), StrictNoCbrt(lo1), StrictNoCbrt(la2), StrictNoCbrt(lo2)
        )
        assert isinstance(nc_s, StrictNoCbrt)
        _assert_inv_parity(
            nc_az1.to_numpy(),
            nc_az2.to_numpy(),
            nc_s.to_numpy(),
            ref_az1,
            ref_az2,
            ref_s12,
            label="array_api_no_cbrt",
        )

        # Matrix, polyline, intermediate & order="lonlat"
        pts_ll = np.column_stack([la1[:12], lo1[:12]])
        pts_xy = pts_ll[:, ::-1].copy()
        cd_ll = dromic.geodesic_cdist(StrictArr(pts_ll[:6]), StrictArr(pts_ll[6:]))
        cd_xy = dromic.geodesic_cdist(StrictArr(pts_xy[:6]), StrictArr(pts_xy[6:]), order="lonlat")
        assert isinstance(cd_ll, StrictArr) and isinstance(cd_xy, StrictArr)
        np.testing.assert_array_equal(cd_ll.to_numpy(), cd_xy.to_numpy())
        with dromic.geodesic_backend(_REF_GEOD):
            ref_cd = dromic.geodesic_cdist(pts_ll[:6], pts_ll[6:])
            ref_pd = dromic.geodesic_pdist(pts_ll, condensed=False)
            ref_pc = dromic.geodesic_pdist(pts_ll, condensed=True)
            ref_legs = dromic.geodesic_leg_lengths(la1[:10], lo1[:10])
            ref_path = dromic.geodesic_path_length(la1[:10], lo1[:10])
            ref_int = dromic.geodesic_intermediate(36.85, -76.29, 50.11, -5.53, n_points=9)

        np.testing.assert_allclose(cd_ll.to_numpy(), ref_cd, rtol=0.0, atol=1.5e-8)

        pd_s = dromic.geodesic_pdist(StrictArr(pts_ll), condensed=False)
        pc_s = dromic.geodesic_pdist(StrictArr(pts_xy), condensed=True, order="lonlat")
        assert isinstance(pd_s, StrictArr) and isinstance(pc_s, StrictArr)
        np.testing.assert_allclose(pd_s.to_numpy(), ref_pd, rtol=0.0, atol=1.5e-8)
        np.testing.assert_allclose(pc_s.to_numpy(), ref_pc, rtol=0.0, atol=1.5e-8)

        legs_s = dromic.geodesic_leg_lengths(StrictArr(la1[:10]), StrictArr(lo1[:10]))
        path_s = dromic.geodesic_path_length(StrictArr(la1[:10]), StrictArr(lo1[:10]))
        assert isinstance(legs_s, StrictArr) and isinstance(path_s, StrictArr)
        np.testing.assert_allclose(legs_s.to_numpy(), ref_legs, rtol=0.0, atol=1.5e-8)
        assert abs(float(path_s.to_numpy()) - ref_path) <= 1.5e-7

        int_la, int_lo = dromic.geodesic_intermediate(
            StrictArr(np.array(36.85)),
            StrictArr(np.array(-76.29)),
            StrictArr(np.array(50.11)),
            StrictArr(np.array(-5.53)),
            n_points=9,
        )
        assert isinstance(int_la, StrictArr) and isinstance(int_lo, StrictArr)
        assert int_la.shape == (9,)
        np.testing.assert_allclose(int_la.to_numpy(), ref_int[0], rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(int_lo.to_numpy(), ref_int[1], rtol=0.0, atol=1e-10)

        # Ellipsoid.geodesic_* with Array API tensors (WGS84, Mars, Sphere, oblate, prolate)
        for ell in (
            dromic.WGS84,
            dromic.MARS,
            dromic.FAI_SPHERE,
            dromic.Ellipsoid(6_378_137.0, 0.01),
            dromic.Ellipsoid(6_378_137.0, -0.01),
        ):
            if HAS_PYPROJ:
                gref = pyproj.Geod(a=ell.a, f=ell.f)
                ra1, ra2, rs = gref.inv(
                    lo1[:20], la1[:20], lo2[:20], la2[:20], return_back_azimuth=False
                )
            else:
                with dromic.geodesic_backend("numpy"):
                    ra1, ra2, rs = ell.geodesic_inverse(la1[:20], lo1[:20], la2[:20], lo2[:20])
            e_a1, e_a2, e_s = ell.geodesic_inverse(
                StrictArr(la1[:20]), StrictArr(lo1[:20]), StrictArr(la2[:20]), StrictArr(lo2[:20])
            )
            assert isinstance(e_s, StrictArr)
            _assert_inv_parity(
                e_a1.to_numpy(),
                e_a2.to_numpy(),
                e_s.to_numpy(),
                wrap360(np.asarray(ra1, dtype=np.float64)),
                wrap360(np.asarray(ra2, dtype=np.float64)),
                np.asarray(rs, dtype=np.float64) + 0.0,
                label=f"array_api_ell:{ell.name}",
            )
            e_d = ell.geodesic_distance(
                StrictArr(la1[:20]), StrictArr(lo1[:20]), StrictArr(la2[:20]), StrictArr(lo2[:20])
            )
            e_az = ell.geodesic_azimuth(
                StrictArr(la1[:20]), StrictArr(lo1[:20]), StrictArr(la2[:20]), StrictArr(lo2[:20])
            )
            e_dl, _, _ = ell.geodesic_direct(StrictArr(la1[:20]), StrictArr(lo1[:20]), e_a1, e_s)
            assert isinstance(e_d, StrictArr) and isinstance(e_az, StrictArr)
            assert isinstance(e_dl, StrictArr)

        # float32 dtype preservation
        f32_a1, f32_a2, f32_s = dromic.geodesic_inverse(
            StrictArr(la1[:16].astype(np.float32)),
            StrictArr(lo1[:16].astype(np.float32)),
            StrictArr(la2[:16].astype(np.float32)),
            StrictArr(lo2[:16].astype(np.float32)),
        )
        assert f32_a1.dtype == np.dtype(np.float32)
        assert f32_a2.dtype == np.dtype(np.float32)
        assert f32_s.dtype == np.dtype(np.float32)
        assert np.all(np.isfinite(f32_s.to_numpy()))

        # Error guards: out= / threads= -> ValueError; max_del_s= -> TypeError
        st = StrictArr(la1[:4])
        with pytest.raises(ValueError, match="out="):
            dromic.geodesic_distance(st, st, st, st, out=np.empty(4))
        with pytest.raises(ValueError, match="threads="):
            dromic.geodesic_distance(st, st, st, st, threads=2)
        with pytest.raises(ValueError, match="threads="):
            dromic.geodesic_inverse(st, st, st, st, threads=2)
        with pytest.raises(ValueError, match="threads="):
            dromic.geodesic_direct(st, st, st, st, threads=2)
        with pytest.raises(TypeError, match="max_del_s"):
            dromic.geodesic_intermediate(
                StrictArr(np.array(0.0)),
                StrictArr(np.array(0.0)),
                StrictArr(np.array(10.0)),
                StrictArr(np.array(10.0)),
                max_del_s=10_000.0,
            )


# ---------------------------------------------------------------------------
# 4. Reverse-Mode Autodiff (VJP Tape): 0 NaN/Inf Gradients + FD Parity
# ---------------------------------------------------------------------------


def test_geodesic_array_api_reverse_mode_autodiff_zero_nan_and_fd_parity() -> None:
    """Reverse-mode VJP produces ZERO `NaN`/`Inf` grads across all singular regimes & matches FD."""
    # Singular regimes: coincident, poles, equator, meridian, near/exact antipodal, antimeridian
    inv_cases = np.array(
        [
            [37.5, -122.4, 37.5, -122.4],  # coincident oblique
            [0.0, 0.0, 0.0, 0.0],  # coincident origin
            [90.0, 0.0, 90.0, 45.0],  # both North Pole
            [90.0, 0.0, -90.0, 120.0],  # pole to pole
            [90.0, 10.0, 40.0, 50.0],  # North Pole start
            [-90.0, 10.0, 20.0, -30.0],  # South Pole start
            [30.0, 10.0, 90.0, -70.0],  # North Pole end
            [0.0, 0.0, 0.0, 45.0],  # equator
            [0.0, 0.0, 0.0, 180.0],  # exact equatorial antipodal
            [30.0, 10.0, -30.0, -170.0],  # exact oblique antipodal
            [30.0, 10.0, -29.9999, -169.9999],  # near-antipodal Astroid
            [10.0, 25.0, 55.0, 25.0],  # exact meridian
            [10.0, 179.9, 12.0, -179.9],  # antimeridian
            [36.85, -76.29, 50.11, -5.53],  # general oblique
        ],
        dtype=np.float64,
    )
    dir_cases = np.array(
        [
            [37.5, -122.4, 45.0, 0.0],  # s12 = 0
            [0.0, 0.0, 90.0, 100_000.0],  # equator east
            [0.0, 0.0, 0.0, 100_000.0],  # meridian north
            [90.0, 0.0, 180.0, 500_000.0],  # from North Pole
            [-90.0, 0.0, 0.0, 500_000.0],  # from South Pole
            [89.0, 0.0, 0.0, 111_693.9],  # landing near North Pole
            [36.85, -76.29, 62.5, 5_500_000.0],  # general oblique
        ],
        dtype=np.float64,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for dt in (np.float64, np.float32):
            for ell in (dromic.WGS84, dromic.FAI_SPHERE):
                # Inverse VJP across all 3 outputs
                for out_idx in (0, 1, 2):
                    tape = _VjpTape()
                    v_la1 = tape.var(inv_cases[:, 0].astype(dt))
                    v_lo1 = tape.var(inv_cases[:, 1].astype(dt))
                    v_la2 = tape.var(inv_cases[:, 2].astype(dt))
                    v_lo2 = tape.var(inv_cases[:, 3].astype(dt))
                    res = ell.geodesic_inverse(v_la1, v_lo1, v_la2, v_lo2)
                    tape.backward(res[out_idx])
                    for name, var in (
                        ("la1", v_la1),
                        ("lo1", v_lo1),
                        ("la2", v_la2),
                        ("lo2", v_lo2),
                    ):
                        assert var.grad is not None
                        assert np.all(np.isfinite(var.grad)), (
                            f"Non-finite inv grad ({dt}, {ell.name}, out={out_idx}, {name}): "
                            f"{var.grad}"
                        )

                # Direct VJP across all 3 outputs
                for out_idx in (0, 1, 2):
                    tape = _VjpTape()
                    v_la1 = tape.var(dir_cases[:, 0].astype(dt))
                    v_lo1 = tape.var(dir_cases[:, 1].astype(dt))
                    v_az1 = tape.var(dir_cases[:, 2].astype(dt))
                    v_s12 = tape.var(dir_cases[:, 3].astype(dt))
                    res = ell.geodesic_direct(v_la1, v_lo1, v_az1, v_s12)
                    tape.backward(res[out_idx])
                    for name, var in (
                        ("la1", v_la1),
                        ("lo1", v_lo1),
                        ("az1", v_az1),
                        ("s12", v_s12),
                    ):
                        # lat2 and azi2 are independent of lon1 (exact zero gradient)
                        g = np.zeros_like(var._a) if var.grad is None else var.grad
                        assert np.all(np.isfinite(g)), (
                            f"Non-finite dir grad ({dt}, {ell.name}, out={out_idx}, {name}): {g}"
                        )

        # Central finite-difference gradient check on smooth oblique legs (WGS84 & Sphere)
        eps_deg = 1e-5
        eps_m = 10.0
        for ell in (dromic.WGS84, dromic.FAI_SPHERE):
            # Inverse distance s12 gradients wrt (lat1, lon1, lat2, lon2)
            pt = [36.85, -76.29, 50.11, -5.53]
            tape = _VjpTape()
            vs = [tape.var(np.array([v], dtype=np.float64)) for v in pt]
            _, _, v_s = ell.geodesic_inverse(vs[0], vs[1], vs[2], vs[3])
            tape.backward(v_s)
            for k in range(4):
                p_plus = list(pt)
                p_minus = list(pt)
                p_plus[k] += eps_deg
                p_minus[k] -= eps_deg
                fd = (
                    float(ell.geodesic_distance(*p_plus)) - float(ell.geodesic_distance(*p_minus))
                ) / (2.0 * eps_deg)
                got_g = float(vs[k].grad[0])  # type: ignore[index]
                rel = abs(got_g - fd) / max(1.0, abs(fd))
                assert rel < 1e-8, f"inv FD mismatch ({ell.name}, k={k}): {got_g} vs {fd} ({rel})"

            # Direct lat2 & lon2 gradients wrt (lat1, lon1, azi1, s12)
            dpt = [36.85, -76.29, 62.5, 5_500_000.0]
            steps = [eps_deg, eps_deg, eps_deg, eps_m]
            for out_idx in (0, 1):
                tape = _VjpTape()
                dvs = [tape.var(np.array([v], dtype=np.float64)) for v in dpt]
                dres = ell.geodesic_direct(dvs[0], dvs[1], dvs[2], dvs[3])
                tape.backward(dres[out_idx])
                for k in range(4):
                    p_plus = list(dpt)
                    p_minus = list(dpt)
                    p_plus[k] += steps[k]
                    p_minus[k] -= steps[k]
                    fd = (
                        float(ell.geodesic_direct(*p_plus)[out_idx])
                        - float(ell.geodesic_direct(*p_minus)[out_idx])
                    ) / (2.0 * steps[k])
                    got_g = 0.0 if dvs[k].grad is None else float(dvs[k].grad[0])  # type: ignore[index]
                    rel = abs(got_g - fd) / max(1e-6, abs(fd))
                    assert rel < 1e-8, (
                        f"dir FD mismatch ({ell.name}, out={out_idx}, k={k}): "
                        f"{got_g} vs {fd} ({rel})"
                    )


# ---------------------------------------------------------------------------
# 5. Inverse Problem on WGS84 without Iteration: Exact Values and Derivatives
# ---------------------------------------------------------------------------

# Coordinates; length as the sum of two numbers, both azimuths; derivatives of the length and of
# both azimuths with respect to the coordinates. All in meters and degrees, from 45 digits.
_EXACT: tuple[tuple[tuple[float, ...], ...], ...] = (
    # Any distance
    (
        (23.93270684174004, -68.05418357489636, -4.923508267516729, -165.40616789117968),
        (10983355.750871355, -6.87e-10, -91.42348016364133, -113.42122163333117),
        (2751.4160481507156, 101773.19730116132, -43955.17549916194, -101773.19730116132),
        (0.15661053755957027, 0.40208628767422777, 0.9254695983476134, -0.40208628767422777),
        (-1.0098505396540445, 0.02306590851410324, -0.14445230518052604, -0.02306590851410324),
    ),
    (
        (13.556657980476286, -105.7704045228357, -26.526565945754427, 178.74949845887448),
        (9281985.31665581, 7.85e-11, -119.18874475008023, -108.54183712922148),
        (53955.53363934738, 94493.60829683885, -35232.8367198146, -94493.60829683885),
        (-0.09688457420686818, 0.28735597405177005, 0.9524012737486722, -0.28735597405177005),
        (-0.8757133953851906, 0.47859326870965585, 0.10599508788638014, -0.47859326870965585),
    ),
    # 1000 km
    (
        (-4.824802284629914, -68.05418357489636, 3.8782593508785688, -65.78812893983144),
        (994802.6600501743, -6.93e-12, 14.712330997906784, 14.693556451930213),
        (-106956.48787800643, -28171.866813111803, 106962.99973809838, 28171.866813111803),
        (1.604282152969986, -6.213002554221653, -1.6220614665607684, 6.213002554221653),
        (1.6241290833121422, -6.204715254470872, -1.6022395811818597, 6.204715254470872),
    ),
    # 10 km
    (
        (-4.824802284629914, -68.05418357489636, -4.73777166827483, -68.03144467331195),
        (9949.11603848326, 6.95e-13, 14.688243253634354, 14.686347911484619),
        (-106968.28528047541, -28126.758198100677, 106968.94169705531, 28126.758198100677),
        (161.47398325773216, -618.0261152219902, -161.45339395501415, 618.0261152219902),
        (161.47418101423537, -617.9427628141159, -161.453196223746, 617.9427628141159),
    ),
    # 1 m
    (
        (-4.824802284629914, -68.05418357489636, -4.8247935815682785, -68.0541813008611),
        (0.994912820008115, 1.26e-17, 14.687282214981899, 14.687282023714788),
        (-106968.75557411397, -28124.958377932246, 106968.75564035922, 28124.958377932246),
        (1614635.8506057619, -6179444.804264037, -1614635.829628727, 6179444.804264037),
        (1614635.8506057817, -6179444.720154914, -1614635.8296287071, 6179444.720154914),
    ),
    # Next to the antipode
    (
        (23.93270684174004, -68.05418357489636, -24.061445411379566, 110.56743169267715),
        (19890533.544566844, 1.34e-09, 99.70241750645388, 80.63694731410898),
        (18666.02645401511, -100348.43822249009, 18019.369819406158, 100348.43822249009),
        (-71.41616762719259, -10.817839303989206, -71.44954324415028, 10.817839303989206),
        (71.37731269176264, 11.217396420350036, 71.39565476367157, -11.217396420350036),
    ),
    (
        (-5.712374835987232, 103.38344132775353, 5.681085942575947, 283.84601104188886),
        (19981869.187236182, -1.17e-09, -134.1877660049384, -45.80904444139767),
        (77079.26618682637, 79428.93523884611, 77083.5968383581, -79428.93523884611),
        (121.71852239690341, -118.61309166953201, 121.80045766166612, 118.61309166953201),
        (-121.80718101364015, 118.59988115873968, -121.88854351163175, -118.59988115873968),
    ),
)


def test_array_api_inverse_has_exact_values_and_derivatives() -> None:
    """Lengths and azimuths to rounding errors, and derivatives by reverse-mode differentiation."""
    coordinates = np.array([row[0] for row in _EXACT]).T
    s12, low, azi1, azi2 = np.array([row[1] for row in _EXACT]).T
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for out, column in ((2, 2), (0, 3), (1, 4)):
            tape = _VjpTape()
            x = [tape.var(v) for v in coordinates]
            result = dromic.geodesic_inverse(*x)
            values = [np.asarray(v._a) for v in result]
            assert np.max(np.abs((values[2] - s12) - low)) <= 4.0e-9
            assert np.max(np.abs((values[2] - s12) - low) / s12) <= 1.0e-15
            assert np.max(np.abs(ang_diff(values[0], azi1))) <= 1.2e-13
            assert np.max(np.abs(ang_diff(values[1], azi2))) <= 1.2e-13
            tape.backward(result[out])
            slopes = np.stack([v.grad for v in x], axis=1)  # type: ignore[arg-type]
            exact = np.array([row[column] for row in _EXACT])
            error = np.linalg.norm(slopes - exact, axis=1) / np.linalg.norm(exact, axis=1)
            # The last two pairs are more sensitive to rounding errors
            assert np.max(error[:-2]) <= 5.0e-15, (out, error)
            assert np.max(error) <= 2.0e-13, (out, error)


def test_array_api_inverse_next_to_the_second_vertex() -> None:
    """Opposite latitudes with the longitude of a geodesic between two vertices.

    The first geodesic starts due east and is as long as it can be. Next to it, the azimuths have no
    slopes, and all samples have the same value up to rounding errors.
    """
    lat = np.repeat(np.linspace(-89.0, 89.0, 60), 81)
    e2, cos_beta = (
        WGS84_F * (2.0 - WGS84_F),
        np.cos(np.arctan((1.0 - WGS84_F) * np.tan(np.radians(lat)))),
    )
    arcs = np.pi * (np.arange(16) + 0.5) / 16
    cos2 = cos_beta[:, None] ** 2 + (1.0 - cos_beta[:, None] ** 2) * np.cos(arcs) ** 2
    lack = e2 * cos_beta * np.mean(1.0 / (1.0 + np.sqrt(1.0 - e2 * cos2)), axis=1)
    lon = 180.0 - 180.0 * lack + np.tile(np.arange(-40.0, 41.0), 60) * np.spacing(179.0)
    tape = _VjpTape()
    x = [tape.var(v) for v in (lat, 0.0 * lat, -lat, lon)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = dromic.geodesic_inverse(*x)
        azi1, azi2, s12 = (np.asarray(v._a) for v in result)
        tape.backward(result[0])
    assert all(np.all(np.isfinite(v.grad)) for v in x)  # type: ignore[arg-type]
    with dromic.geodesic_backend("numpy"):
        want = dromic.geodesic_inverse(lat, 0.0, -lat, lon)
        end = dromic.geodesic_direct(lat, 0.0, azi1, s12)
    assert np.max(np.abs(s12 - want[2])) <= 8.0e-9
    # The geodesics end at the second points
    east = np.radians(end[1] - lon) * WGS84_A * cos_beta
    assert np.max(np.hypot(np.radians(end[0] + lat) * WGS84_A, east)) <= 2.0e-8
    assert np.max(np.abs(ang_diff(end[2], azi2))) <= 1.0e-9


def test_array_api_inverse_special_pairs_match_the_scalar_functions() -> None:
    """Coincident points, poles, meridians, the equator, opposite points, and invalid input."""
    lats = [0.0, -0.0, 90.0, -90.0, 45.0, -45.0, 1e-9, -89.999999999, 60.123, -60.123]
    lons = [0.0, 180.0, -180.0, 90.0, -90.0, 179.3964, 179.99999999, -179.5, 360.0, 720.5, 1e-9]
    pairs = [
        (lat1, lon1, lat2, lon2)
        for lat1 in lats
        for lat2 in lats
        for lon in lons
        for lon1, lon2 in ((0.0, lon), (lon, 0.0), (170.0, 170.0 + lon))
    ]
    x = np.array(pairs).T
    StrictArr, _ = _make_strict_xp()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = [v.to_numpy() for v in dromic.geodesic_inverse(*(StrictArr(v) for v in x))]
    with dromic.geodesic_backend("numpy"):
        want = dromic.geodesic_inverse(*x)
    assert np.max(np.abs(got[2] - want[2])) <= 3.8e-9
    assert np.array_equal(got[2] == 0.0, want[2] == 0.0)
    for k in (0, 1):
        # Rounding errors of the azimuths, as displacements of the other end. The azimuths of points
        # next to the antipode are more sensitive.
        turn = np.abs(ang_diff(got[k], want[k]))
        moved = np.radians(turn) * np.minimum(want[2], 6.4e6)
        assert np.max(moved[want[2] < 1.99e7]) <= 1.3e-8
        assert np.max(turn[want[2] == 0.0]) <= 3.0e-14
        assert not np.any(np.signbit(got[k]))
        assert np.max(got[k]) < 360.0

    invalid = np.array(
        [[91.0, 0, np.nan, 0], [0.0, np.inf, 0, 0], [0.0, 0, 0, -90.1], [0, 0, 0, np.nan]]
    )
    for v in dromic.geodesic_inverse(*(StrictArr(v) for v in invalid)):
        assert np.all(np.isnan(v.to_numpy()))


def test_array_api_inverse_single_precision_and_symmetry() -> None:
    """In single precision the lengths have small relative errors for all distances above 10 um.

    A distance matrix is exactly symmetric.
    """
    rng = np.random.default_rng(20261224)
    n = 4000
    StrictArr, _ = _make_strict_xp()
    lat1 = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    size, azi = 10.0 ** rng.uniform(-9.0, 2.0, n), rng.uniform(0.0, 2.0 * np.pi, n)
    lat2 = np.clip(lat1 + size * np.cos(azi), -90.0, 90.0)
    x = [v.astype(np.float32) for v in (lat1, np.zeros(n), lat2, size * np.sin(azi))]
    got = dromic.geodesic_distance(*(StrictArr(v) for v in x)).to_numpy()
    assert got.dtype == np.float32
    want = dromic.geodesic_distance(*(v.astype(np.float64) for v in x))
    far = want > 1e-5
    assert np.count_nonzero(far) > 0.9 * n
    assert np.max(np.abs(got[far] - want[far]) / want[far]) <= 1.0e-6

    points = np.stack([lat1, rng.uniform(-180.0, 180.0, n)], axis=1)[:60]
    points[:10, 0], points[10:20, 0] = 0.0, -points[20:30, 0]
    matrix = dromic.geodesic_pdist(StrictArr(points)).to_numpy()
    assert np.array_equal(matrix, matrix.T)
    assert np.all(np.diagonal(matrix) == 0.0)


def test_array_api_inverse_has_no_branches_and_no_iteration() -> None:
    """All pairs need the same operations, and only the last geodesic is differentiated."""
    counts, differentiated = set(), set()
    for pair in (
        (36.85, -76.29, 50.11, -5.53),
        (10.0, 20.0, 10.0, 20.0),
        (90.0, 0.0, -90.0, 10.0),
        (30.0, 0.0, -30.1, 179.9),
        (0.0, 0.0, 0.0, 180.0),
        (99.0, 0.0, 0.0, 0.0),
    ):
        tape = _VjpTape()
        x = [tape.var(np.array([v])) for v in pair]
        s12 = dromic.geodesic_distance(*x)
        counts.add(len(tape.nodes))
        tape.backward(s12)
        differentiated.add(sum(node.grad is not None for node in tape.nodes))
    assert len(counts) == 1
    assert len(differentiated) == 1
    assert differentiated.pop() < 0.5 * counts.pop()


# ---------------------------------------------------------------------------
# 6. Derivatives along parallels, meridians, and the equator
# ---------------------------------------------------------------------------

# Coordinates, results, and the derivatives of each result for all four coordinates, from formulas
# and central differences with 50 digits. The results are the length and the azimuth of rhumb lines,
# and the coordinates of the end of rhumb lines and of geodesics. For these, the coordinates are the
# latitude, the longitude, the azimuth, and the length.
_RHUMB_LINES = (
    (
        (30.0, 0.0, 30.0, 10.0),
        (964862.8025089651, 90.0),
        (
            (-4836.850263565496, -96486.28025089651, -4836.850263565496, 96486.28025089651),
            (6.5826738135202385, 0.0, -6.5826738135202385, 0.0),
        ),
    ),
    (
        (0.0, 5.0, 20.0, 5.0),
        (2212366.2541716336, 0.0),
        (
            (-110574.27582159436, 0.0, 110704.28810608517, 0.0),
            (0.0, -2.8241543620710683, 0.0, 2.8241543620710683),
        ),
    ),
    (
        (0.0, -20.0, 0.0, 40.0),
        (6679169.447596414, 90.0),
        (
            (0.0, -111319.49079327357, 0.0, 111319.49079327357),
            (0.9485369965531733, 0.0, -0.9485369965531733, 0.0),
        ),
    ),
    (
        (0.0, 10.0, 35.0, -60.0),
        (8259157.900343593, 297.97763474958805),
        (
            (-63632.19780030195, 92021.17509328632, 25960.65312529111, -92021.17509328632),
            (-0.6340996752609483, -0.33910947509811196, 0.7758013825369526, 0.33910947509811196),
        ),
    ),
    (
        (-50.0, 170.0, -50.0000001, -150.0),
        (2867830.1416658554, 90.00000022222223),
        (
            (29742.6471284397, -71695.75354164638, 29742.64632179718, 71695.75354164638),
            (2.222222239223631, 5.555555668791715e-09, -2.2222222438715296, -5.555555668791715e-09),
        ),
    ),
    (
        (36.85, -76.29, 50.11, -5.53),
        (5876278.409849585, 75.48071087061771),
        (
            (-68721.44461089035, -77825.52252837419, -23618.800153117158, 77825.52252837419),
            (0.9442110433371216, -0.19651837276513182, -1.1799627190963717, 0.19651837276513182),
        ),
    ),
)

_RHUMB_PATHS = (
    (
        (36.0, -122.0, 90.0, 500000.0),
        (36.0, -116.45453028729787),
        (
            (1.0, 0.0, -0.07864748426811705, 0.0),
            (0.07001083552086534, 1.0, -0.0027530880426124933, 1.1090939425404269e-05),
        ),
    ),
    (
        (0.0, 10.0, 270.0, 1000000.0),
        (0.0, 1.0168471588047856),
        (
            (1.0, 0.0, 0.15784225029068463, 0.0),
            (0.0, 1.0, 0.0, -8.983152841195214e-06),
        ),
    ),
    (
        (0.0, 10.0, 0.0, 1000000.0),
        (9.042944436341475, 10.0),
        (
            (0.9997519444057118, 0.0, 0.0, 9.041451431422963e-06),
            (0.0, 1.0, 0.15743627472699298, 0.0),
        ),
    ),
    (
        (-20.0, 30.0, 180.0, 300000.0),
        (-22.709492978171166, 30.0),
        (
            (0.9996777952335041, 0.0, 0.0, -9.030163260483078e-06),
            (0.0, 1.0, -0.05048674533084074, 0.0),
        ),
    ),
    (
        (45.0, 7.0, 60.0, 0.0),
        (45.0, 7.0),
        (
            (1.0, 0.0, 0.0, 4.499163170373459e-06),
            (0.0, 1.0, 0.0, 1.0983641927443464e-05),
        ),
    ),
    (
        (0.0, 0.0, 35.0, 2000000.0),
        (14.813050940385182, 10.421052854031482),
        (
            (0.9993437036689056, 0.0, -0.18095035580908933, 7.40329911026057e-06),
            (0.023752714617813947, 1.0, 0.25687074685260564, 5.328488729331122e-06),
        ),
    ),
)

_GEODESIC_PATHS = (
    (
        (36.0, -122.0, 90.0, 500000.0),
        (35.871990209035964, -116.4604939100061, 93.25270193334089),
        (
            (0.9953376585988304, 0.0, -0.07844189136765797, -5.113697988827346e-07),
            (0.06949928807592694, 1.0, -0.005477192145081603, 1.105523311342175e-05),
            (0.11894742401168969, 0.0, 0.9937129001080994, 6.478104454337173e-06),
        ),
    ),
    (
        (0.0, 10.0, 270.0, 1000000.0),
        (0.0, 1.0168471588047856, 270.0),
        (
            (0.9876518015080272, 0.0, 0.15719202473389957, 0.0),
            (0.0, 1.0, 0.0, -8.983152841195214e-06),
            (-0.15613972158891115, 0.0, 0.9876518015080272, 0.0),
        ),
    ),
    (
        (0.0, 10.0, 0.0, 1000000.0),
        (9.042944436341475, 10.0, 0.0),
        (
            (0.9997519444057118, 0.0, 0.0, 9.041451431422963e-06),
            (0.0, 1.0, 0.15809182738117808, 0.0),
            (0.0, 0.0, 1.012501884100761, 0.0),
        ),
    ),
    (
        (-20.0, 30.0, 180.0, 300000.0),
        (-22.709492978171166, 30.0, 180.0),
        (
            (0.9996777952335041, 0.0, 0.0, -9.030163260483078e-06),
            (0.0, 1.0, -0.050944289125123055, 0.0),
            (0.0, 0.0, 1.0185561267324748, 0.0),
        ),
    ),
    (
        (45.0, 7.0, 60.0, 0.0),
        (45.0, 7.0, 60.0),
        (
            (1.0, 0.0, 0.0, 4.499163170373459e-06),
            (4.7767368639846855e-25, 1.0, 1.3689363642371275e-25, 1.0983641927443464e-05),
            (3.5158536338584983e-25, 0.0, 1.0, 7.766607689020154e-06),
        ),
    ),
    (
        (0.0, 0.0, 35.0, 2000000.0),
        (14.730647353590983, 10.537812623324548, 36.3660003136861),
        (
            (0.9823854472287381, 0.0, -0.18399068562642026, 7.277669615268868e-06),
            (0.04775617218447296, 1.0, 0.2567425910010388, 5.506310208962218e-06),
            (0.18899679058093735, 0.0, 1.0162168149191508, 1.4001186642924287e-06),
        ),
    ),
)


def _check_slopes(function: Any, cases: Any, scale: float, limit: float) -> None:
    for x, values, slopes in cases:
        for i, (value, exact) in enumerate(zip(values, slopes, strict=True)):
            tape = _VjpTape()
            inputs = [tape.var(np.array([v])) for v in x]
            result = function(*inputs)[i]
            assert abs(float(result._a[0]) - value) <= 1.0e-15 * max(abs(value), 100.0), (x, i)
            tape.backward(result)
            size = np.array([1.0, 1.0, 1.0, scale])
            found = np.array([0.0 if v.grad is None else float(np.sum(v.grad)) for v in inputs])
            error = np.max(np.abs(found - exact) * size) / np.max(np.abs(exact) * size)
            assert error <= limit, (x, i, found, exact)


def test_array_api_derivatives_need_no_special_cases() -> None:
    """Lines along parallels, meridians, and the equator, and lines without a length.

    A constant in the place of a result there would have the right value, but a slope of zero.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check_slopes(lambda *x: dromic.rhumb_inverse(*x)[::-1], _RHUMB_LINES, 1.0, 1.0e-14)
        _check_slopes(dromic.rhumb_direct, _RHUMB_PATHS, 1.1e5, 3.0e-15)
        _check_slopes(dromic.geodesic_direct, _GEODESIC_PATHS, 1.1e5, 3.0e-15)
        # Due north, the azimuth is the zero of its scale, and it still has a slope
        for function in (dromic.geodesic_azimuth, dromic.rhumb_azimuth):
            tape = _VjpTape()
            inputs = [tape.var(np.array([v])) for v in (12.0, 5.0, 60.0, 5.0)]
            azi = function(*inputs)
            assert float(azi._a[0]) == 0.0
            tape.backward(azi)
            lat1, lon1, lat2, lon2 = (float(v.grad[0]) for v in inputs)  # type: ignore[index]
            step = function(12.0, 5.0, 60.0, 5.0 + 1e-4) / 1e-4
            assert lat1 == lat2 == 0.0
            assert lon2 == -lon1
            assert abs(lon2 - step) <= 1.0e-8


def test_array_api_derivatives_on_spheres_and_unusual_flattenings() -> None:
    """Equal and opposite latitudes, the equator, and meridians, against closed slopes."""
    pairs = (
        (45.0, -60.0, 45.5, 60.0),
        (45.0, -60.0, 45.0, 60.0),
        (30.0, 0.0, 30.0, 0.5),
        (45.0, -60.0, -45.0, 60.0),
        (-60.0, 40.0, -60.0, 5.0),
        (0.0, 0.0, 0.0, 30.0),
        (0.0, 30.0, 0.0, 0.0),
        (12.0, 5.0, 60.0, 5.0),
        (60.0, 5.0, -12.0, 5.0),
        (30.0, 0.0, 40.0, 180.0),
        (90.0, 0.0, 40.0, 30.0),
        (40.0, 0.0, -90.0, 30.0),
    )
    for a, f in ((6_371_000.0, 0.0), (6_378_137.0, 0.01), (6.4e6, -0.008)):
        body = dromic.Ellipsoid(a, f)
        for x in pairs:
            closed = [float(v) for v in geodesic_slopes(*x, azimuths=True, a=a, f=f)]
            for i, first in ((0, 6), (1, 9), (2, 3)):
                tape = _VjpTape()
                inputs = [tape.var(np.array([v])) for v in x]
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    result = body.geodesic_inverse(*inputs)[i]
                    tape.backward(result)
                exact = np.array(closed[first : first + 3])
                if f != 0.0:
                    # These versions do not move points at a pole along a meridian
                    exact[:2][np.abs([x[0], x[2]]) == 90.0] = 0.0
                found = np.array([0.0 if v.grad is None else float(v.grad[0]) for v in inputs])
                size = np.max(np.abs(exact), initial=1e-3)
                assert np.max(np.abs(found[[0, 2, 3]] - exact)) <= 1e-9 * size, (f, x, i)
                assert abs(found[1] + found[3]) <= 1e-9 * size
        # Coincident points, and lines between poles
        for x in ((20.0, 10.0, 20.0, 10.0), (90.0, 5.0, 90.0, 40.0), (90.0, 5.0, -90.0, 40.0)):
            for i in range(3):
                tape = _VjpTape()
                inputs = [tape.var(np.array([v])) for v in x]
                tape.backward(body.geodesic_inverse(*inputs)[i])
                assert all(v.grad is None or np.isfinite(v.grad[0]) for v in inputs), (f, x, i)
