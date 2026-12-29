"""Comprehensive test suite for dromic v0.4.0 capabilities, bug fixes (B1-B4), and safeguards."""

from __future__ import annotations

import builtins
import math
import threading
import time
import warnings
from typing import Any, ClassVar

import numpy as np
import pytest

import dromic
from dromic._pool import run_in_pool

# ---------------------------------------------------------------------------
# Strict Array API 2023.12 + Dual-Number AD namespaces for v0.4.0 testing
# ---------------------------------------------------------------------------


class _StrictXPV4:
    """Strict Array API 2023.12 namespace with reverse-mode AD NaN-trap detection."""

    float32 = np.dtype(np.float32)
    float64 = np.dtype(np.float64)
    int64 = np.dtype(np.int64)
    bool = np.dtype(np.bool_)
    pi = math.pi
    nan = math.nan
    inf = math.inf

    ad_traps: ClassVar[list[str]] = []

    @classmethod
    def reset_traps(cls) -> None:
        cls.ad_traps = []

    @staticmethod
    def _u(x: Any) -> Any:
        return x._a if isinstance(x, _StrictArrV4) else x

    @classmethod
    def _w(cls, a: Any) -> _StrictArrV4:
        return _StrictArrV4(np.asarray(a))

    @classmethod
    def asarray(cls, obj: Any, *, dtype: Any = None, device: Any = None) -> _StrictArrV4:
        return _StrictArrV4(np.asarray(cls._u(obj), dtype=dtype))

    @classmethod
    def empty(
        cls, shape: tuple[int, ...], *, dtype: Any = None, device: Any = None
    ) -> _StrictArrV4:
        return _StrictArrV4(np.empty(shape, dtype=dtype))

    @classmethod
    def full_like(cls, x: _StrictArrV4, fill_value: Any, *, dtype: Any = None) -> _StrictArrV4:
        return cls._w(np.full_like(x._a, fill_value, dtype=dtype))

    @classmethod
    def astype(cls, x: _StrictArrV4, dtype: Any, *, copy: builtins.bool = True) -> _StrictArrV4:
        return _StrictArrV4(x._a.astype(dtype, copy=copy))

    @classmethod
    def finfo(cls, dtype: Any) -> Any:
        return np.finfo(dtype)

    @classmethod
    def isdtype(cls, dtype: Any, kind: Any) -> builtins.bool:
        return builtins.bool(np.isdtype(dtype, kind))

    @classmethod
    def where(cls, c: _StrictArrV4, x1: _StrictArrV4, x2: _StrictArrV4) -> _StrictArrV4:
        assert isinstance(c, _StrictArrV4)
        assert isinstance(x1, _StrictArrV4)
        assert isinstance(x2, _StrictArrV4)
        return cls._w(np.where(c._a, x1._a, x2._a))

    @classmethod
    def abs(cls, x: _StrictArrV4) -> _StrictArrV4:
        return cls._w(np.abs(x._a))

    @classmethod
    def sin(cls, x: _StrictArrV4) -> _StrictArrV4:
        return cls._w(np.sin(x._a))

    @classmethod
    def cos(cls, x: _StrictArrV4) -> _StrictArrV4:
        return cls._w(np.cos(x._a))

    @classmethod
    def tan(cls, x: _StrictArrV4) -> _StrictArrV4:
        if not bool(np.all(np.isfinite(x._a))):
            cls.ad_traps.append("tan(non-finite)")
        return cls._w(np.tan(x._a))

    @classmethod
    def atan2(cls, y: _StrictArrV4, x: _StrictArrV4) -> _StrictArrV4:
        ya, xa = np.broadcast_arrays(y._a, x._a)
        if bool(np.any((ya == 0.0) & (xa == 0.0))):
            cls.ad_traps.append("atan2(0,0)")
        if not bool(np.all(np.isfinite(ya) & np.isfinite(xa))):
            cls.ad_traps.append("atan2(non-finite)")
        return cls._w(np.arctan2(y._a, x._a))

    @classmethod
    def asinh(cls, x: _StrictArrV4) -> _StrictArrV4:
        if not bool(np.all(np.isfinite(x._a))):
            cls.ad_traps.append("asinh(non-finite)")
        return cls._w(np.arcsinh(x._a))

    @classmethod
    def sqrt(cls, x: _StrictArrV4) -> _StrictArrV4:
        if bool(np.any(x._a <= 0.0)):
            cls.ad_traps.append("sqrt(<=0)")
        return cls._w(np.sqrt(x._a))

    @classmethod
    def round(cls, x: _StrictArrV4) -> _StrictArrV4:
        return cls._w(np.round(x._a))

    @classmethod
    def remainder(cls, x1: _StrictArrV4, x2: Any) -> _StrictArrV4:
        return cls._w(np.remainder(x1._a, cls._u(x2)))

    @classmethod
    def copysign(cls, x1: _StrictArrV4, x2: _StrictArrV4) -> _StrictArrV4:
        return cls._w(np.copysign(x1._a, x2._a))

    @classmethod
    def isfinite(cls, x: _StrictArrV4) -> _StrictArrV4:
        return cls._w(np.isfinite(x._a))

    @classmethod
    def isinf(cls, x: _StrictArrV4) -> _StrictArrV4:
        return cls._w(np.isinf(x._a))

    @classmethod
    def isnan(cls, x: _StrictArrV4) -> _StrictArrV4:
        return cls._w(np.isnan(x._a))

    @classmethod
    def maximum(cls, x1: _StrictArrV4, x2: _StrictArrV4) -> _StrictArrV4:
        return cls._w(np.maximum(x1._a, x2._a))

    @classmethod
    def sum(
        cls, x: _StrictArrV4, *, axis: Any = None, keepdims: builtins.bool = False
    ) -> _StrictArrV4:
        if keepdims:
            return cls._w(np.sum(x._a, axis=axis, keepdims=True))
        return cls._w(np.sum(x._a, axis=axis, keepdims=False))

    @classmethod
    def linspace(
        cls, s: float, e: float, n: int, *, dtype: Any = None, device: Any = None
    ) -> _StrictArrV4:
        return _StrictArrV4(np.linspace(s, e, n, dtype=dtype))

    @classmethod
    def arange(
        cls,
        s: int,
        e: int | None = None,
        step: int = 1,
        *,
        dtype: Any = None,
        device: Any = None,
    ) -> _StrictArrV4:
        return _StrictArrV4(np.arange(s, e, step, dtype=dtype))


class _StrictArrV4:
    """Strict Array API tensor refusing implicit `__array__` coercion."""

    def __init__(self, a: np.ndarray[Any, Any]) -> None:
        self._a = np.asarray(a)

    def __array_namespace__(self, api_version: str | None = None) -> type[_StrictXPV4]:
        return _StrictXPV4

    def __array__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("Strict Array API tensor must not be coerced to NumPy.")

    @property
    def dtype(self) -> Any:
        return self._a.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self._a.shape)

    @property
    def ndim(self) -> int:
        return self._a.ndim

    @property
    def device(self) -> str:
        return "strict-v4"

    def to_numpy(self) -> np.ndarray[Any, Any]:
        return self._a.copy()

    def __getitem__(self, k: Any) -> _StrictArrV4:
        return _StrictArrV4(self._a[k._a if isinstance(k, _StrictArrV4) else k])

    def _b(self, o: Any, fn: Any) -> _StrictArrV4:
        return _StrictXPV4._w(fn(self._a, o._a if isinstance(o, _StrictArrV4) else o))

    def _rb(self, o: Any, fn: Any) -> _StrictArrV4:
        return _StrictXPV4._w(fn(o._a if isinstance(o, _StrictArrV4) else o, self._a))

    def __add__(self, o: Any) -> _StrictArrV4:
        return self._b(o, np.add)

    def __radd__(self, o: Any) -> _StrictArrV4:
        return self._rb(o, np.add)

    def __sub__(self, o: Any) -> _StrictArrV4:
        return self._b(o, np.subtract)

    def __rsub__(self, o: Any) -> _StrictArrV4:
        return self._rb(o, np.subtract)

    def __mul__(self, o: Any) -> _StrictArrV4:
        return self._b(o, np.multiply)

    def __rmul__(self, o: Any) -> _StrictArrV4:
        return self._rb(o, np.multiply)

    def __truediv__(self, o: Any) -> _StrictArrV4:
        oa = o._a if isinstance(o, _StrictArrV4) else np.asarray(o)
        if bool(np.any(oa == 0.0)):
            _StrictXPV4.ad_traps.append("div_by_0")
        return self._b(o, np.true_divide)

    def __rtruediv__(self, o: Any) -> _StrictArrV4:
        if bool(np.any(self._a == 0.0)):
            _StrictXPV4.ad_traps.append("rdiv_by_0")
        return self._rb(o, np.true_divide)

    def __neg__(self) -> _StrictArrV4:
        return _StrictXPV4._w(np.negative(self._a))

    def __eq__(self, o: Any) -> Any:
        return self._b(o, np.equal)

    def __ne__(self, o: Any) -> Any:
        return self._b(o, np.not_equal)

    def __lt__(self, o: Any) -> Any:
        return self._b(o, np.less)

    def __le__(self, o: Any) -> Any:
        return self._b(o, np.less_equal)

    def __gt__(self, o: Any) -> Any:
        return self._b(o, np.greater)

    def __ge__(self, o: Any) -> Any:
        return self._b(o, np.greater_equal)

    def __and__(self, o: Any) -> _StrictArrV4:
        return self._b(o, np.logical_and)

    def __or__(self, o: Any) -> _StrictArrV4:
        return self._b(o, np.logical_or)

    def __invert__(self) -> _StrictArrV4:
        return _StrictXPV4._w(np.logical_not(self._a))


class _DualXP:
    """Dual-number Array API namespace verifying zero untaken-branch NaN derivatives."""

    float32 = np.dtype(np.float32)
    float64 = np.dtype(np.float64)
    bool = np.dtype(np.bool_)
    pi = math.pi
    nan = math.nan
    inf = math.inf

    @staticmethod
    def _u(x: Any) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        if isinstance(x, _DualArr):
            return x.v, x.d
        a = np.asarray(x)
        return a, np.zeros_like(a, dtype=np.float64)

    @classmethod
    def asarray(cls, obj: Any, *, dtype: Any = None, device: Any = None) -> _DualArr:
        if isinstance(obj, _DualArr):
            return _DualArr(obj.v.astype(dtype, copy=False), obj.d.astype(dtype, copy=False))
        v = np.asarray(obj, dtype=dtype)
        return _DualArr(v, np.zeros_like(v, dtype=np.float64))

    @classmethod
    def full_like(cls, x: _DualArr, fill_value: Any, *, dtype: Any = None) -> _DualArr:
        v = np.full_like(x.v, fill_value, dtype=dtype)
        return _DualArr(v, np.zeros_like(v, dtype=np.float64))

    @classmethod
    def astype(cls, x: _DualArr, dtype: Any, *, copy: builtins.bool = True) -> _DualArr:
        return _DualArr(x.v.astype(dtype, copy=copy), x.d.astype(dtype, copy=copy))

    @classmethod
    def finfo(cls, dtype: Any) -> Any:
        return np.finfo(dtype)

    @classmethod
    def isdtype(cls, dtype: Any, kind: Any) -> builtins.bool:
        return builtins.bool(np.isdtype(dtype, kind))

    @classmethod
    def where(cls, c: _DualArr, x1: _DualArr, x2: _DualArr) -> _DualArr:
        assert not bool(np.any(np.isnan(x1.d))), "NaN derivative leaked into where() true branch"
        assert not bool(np.any(np.isnan(x2.d))), "NaN derivative leaked into where() false branch"
        return _DualArr(np.where(c.v, x1.v, x2.v), np.where(c.v, x1.d, x2.d))

    @classmethod
    def abs(cls, x: _DualArr) -> _DualArr:
        return _DualArr(np.abs(x.v), np.sign(x.v) * x.d)

    @classmethod
    def sin(cls, x: _DualArr) -> _DualArr:
        return _DualArr(np.sin(x.v), np.cos(x.v) * x.d)

    @classmethod
    def cos(cls, x: _DualArr) -> _DualArr:
        return _DualArr(np.cos(x.v), -np.sin(x.v) * x.d)

    @classmethod
    def tan(cls, x: _DualArr) -> _DualArr:
        c = np.cos(x.v)
        return _DualArr(np.tan(x.v), x.d / (c * c))

    @classmethod
    def atan2(cls, y: _DualArr, x: _DualArr) -> _DualArr:
        denom = x.v * x.v + y.v * y.v
        return _DualArr(np.arctan2(y.v, x.v), (x.v * y.d - y.v * x.d) / denom)

    @classmethod
    def asinh(cls, x: _DualArr) -> _DualArr:
        return _DualArr(np.arcsinh(x.v), x.d / np.sqrt(1.0 + x.v * x.v))

    @classmethod
    def sqrt(cls, x: _DualArr) -> _DualArr:
        s = np.sqrt(x.v)
        return _DualArr(s, 0.5 * x.d / s)

    @classmethod
    def round(cls, x: _DualArr) -> _DualArr:
        return _DualArr(np.round(x.v), np.zeros_like(x.d))

    @classmethod
    def remainder(cls, x1: _DualArr, x2: Any) -> _DualArr:
        v2, _ = cls._u(x2)
        return _DualArr(np.remainder(x1.v, v2), x1.d)

    @classmethod
    def copysign(cls, x1: _DualArr, x2: _DualArr) -> _DualArr:
        return _DualArr(np.copysign(x1.v, x2.v), np.copysign(1.0, x2.v) * np.sign(x1.v) * x1.d)

    @classmethod
    def isfinite(cls, x: _DualArr) -> _DualArr:
        return _DualArr(np.isfinite(x.v), np.zeros_like(x.v, dtype=np.float64))

    @classmethod
    def isinf(cls, x: _DualArr) -> _DualArr:
        return _DualArr(np.isinf(x.v), np.zeros_like(x.v, dtype=np.float64))

    @classmethod
    def isnan(cls, x: _DualArr) -> _DualArr:
        return _DualArr(np.isnan(x.v), np.zeros_like(x.v, dtype=np.float64))

    @classmethod
    def maximum(cls, x1: _DualArr, x2: _DualArr) -> _DualArr:
        m = x1.v >= x2.v
        return _DualArr(np.maximum(x1.v, x2.v), np.where(m, x1.d, x2.d))


class _DualArr:
    def __init__(self, v: np.ndarray[Any, Any], d: np.ndarray[Any, Any]) -> None:
        self.v = np.asarray(v)
        self.d = np.asarray(d, dtype=np.float64)

    def __array_namespace__(self, api_version: str | None = None) -> type[_DualXP]:
        return _DualXP

    @property
    def dtype(self) -> Any:
        return self.v.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.v.shape)

    @property
    def ndim(self) -> int:
        return self.v.ndim

    @property
    def device(self) -> str:
        return "dual-cpu"

    def __add__(self, o: Any) -> _DualArr:
        ov, od = _DualXP._u(o)
        return _DualArr(self.v + ov, self.d + od)

    def __radd__(self, o: Any) -> _DualArr:
        return self.__add__(o)

    def __sub__(self, o: Any) -> _DualArr:
        ov, od = _DualXP._u(o)
        return _DualArr(self.v - ov, self.d - od)

    def __rsub__(self, o: Any) -> _DualArr:
        ov, od = _DualXP._u(o)
        return _DualArr(ov - self.v, od - self.d)

    def __mul__(self, o: Any) -> _DualArr:
        ov, od = _DualXP._u(o)
        return _DualArr(self.v * ov, self.d * ov + self.v * od)

    def __rmul__(self, o: Any) -> _DualArr:
        return self.__mul__(o)

    def __truediv__(self, o: Any) -> _DualArr:
        ov, od = _DualXP._u(o)
        return _DualArr(self.v / ov, (self.d * ov - self.v * od) / (ov * ov))

    def __rtruediv__(self, o: Any) -> _DualArr:
        ov, od = _DualXP._u(o)
        return _DualArr(ov / self.v, (od * self.v - ov * self.d) / (self.v * self.v))

    def __neg__(self) -> _DualArr:
        return _DualArr(-self.v, -self.d)

    def _cmp(self, o: Any, fn: Any) -> _DualArr:
        ov, _ = _DualXP._u(o)
        r = fn(self.v, ov)
        return _DualArr(r, np.zeros_like(r, dtype=np.float64))

    def __eq__(self, o: Any) -> Any:
        return self._cmp(o, np.equal)

    def __ne__(self, o: Any) -> Any:
        return self._cmp(o, np.not_equal)

    def __lt__(self, o: Any) -> Any:
        return self._cmp(o, np.less)

    def __le__(self, o: Any) -> Any:
        return self._cmp(o, np.less_equal)

    def __gt__(self, o: Any) -> Any:
        return self._cmp(o, np.greater)

    def __ge__(self, o: Any) -> Any:
        return self._cmp(o, np.greater_equal)

    def __and__(self, o: Any) -> _DualArr:
        return self._cmp(o, np.logical_and)

    def __or__(self, o: Any) -> _DualArr:
        return self._cmp(o, np.logical_or)

    def __invert__(self) -> _DualArr:
        r = np.logical_not(self.v)
        return _DualArr(r, np.zeros_like(r, dtype=np.float64))


# ---------------------------------------------------------------------------
# 1. Persistent bounded ThreadPoolExecutor (`src/dromic/_pool.py`)
# ---------------------------------------------------------------------------


def test_persistent_pool_reentrancy_concurrency_and_exception_out_safety() -> None:
    """`_pool.run_in_pool` is deadlock-free under nesting, concurrency, and exceptions."""
    assert run_in_pool(lambda x: x * 2, []) == []
    assert run_in_pool(lambda x: x * 2, [21]) == [42]

    # 8x8 nested re-entrancy must never deadlock (TLS worker guard runs inner inline)
    nested = run_in_pool(lambda i: run_in_pool(lambda j: i * 10 + j, range(8)), range(8))
    assert nested == [[i * 10 + j for j in range(8)] for i in range(8)]

    # 8 concurrent external caller threads
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def _caller(tid: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(10):
                res = run_in_pool(lambda x: x + tid, range(6))
                assert res == [x + tid for x in range(6)]
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_caller, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()
    assert not errors

    # Exception in slice 1 must cancel/wait slice 2 so `out` is NEVER mutated after re-raise
    out = np.zeros(4, dtype=np.int64)
    started = threading.Event()
    finished = threading.Event()

    def _work(idx: int) -> int:
        if idx == 0:
            started.wait(timeout=2.0)
            raise RuntimeError("boom in slice 0")
        if idx == 1:
            started.set()
            time.sleep(0.05)
            out[1] = 99
            finished.set()
            return 1
        out[idx] = 77
        return idx

    with pytest.raises(RuntimeError, match="boom in slice 0"):
        run_in_pool(_work, [0, 1, 2, 3])
    # By the time run_in_pool returns/raises, active slice 1 MUST already have finished
    assert finished.is_set()
    snap = out.copy()
    time.sleep(0.05)
    np.testing.assert_array_equal(out, snap)

    # 0-ULP 1T == 4T parity across rhumb and geodesic at the new lowered thresholds
    rng = np.random.default_rng(401)
    n = 40_000
    la1 = rng.uniform(-85.0, 85.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-85.0, 85.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    with dromic.rhumb_backend("numpy"):
        r_inv1 = dromic.rhumb_inverse(la1, lo1, la2, lo2, threads=1)
        r_inv4 = dromic.rhumb_inverse(la1, lo1, la2, lo2, threads=4)
        np.testing.assert_array_equal(r_inv1[0], r_inv4[0])
        np.testing.assert_array_equal(r_inv1[1], r_inv4[1])
    g_inv1 = dromic.geodesic_inverse(la1, lo1, la2, lo2, threads=1)
    g_inv4 = dromic.geodesic_inverse(la1, lo1, la2, lo2, threads=4)
    np.testing.assert_array_equal(g_inv1[0], g_inv4[0])
    np.testing.assert_array_equal(g_inv1[1], g_inv4[1])


# ---------------------------------------------------------------------------
# 2. AVX2 micro-tiled Numba + Fast 1-D Numba dispatch
# ---------------------------------------------------------------------------


def test_avx2_micro_tiled_numba_zero_ulp_lane_indep_and_0_360_grid() -> None:
    """AVX2 micro-tiled Numba matches serial/parallel/scalar 0-ULP across sizes & [0, 360) grids."""
    pytest.importorskip("numba")
    rng = np.random.default_rng(402)

    for n in (0, 1, 31, 32, 127, 128, 129, 512, 10_000):
        la1 = rng.uniform(-89.9, 89.9, n)
        lo1 = rng.uniform(-180.0, 180.0, n)
        la2 = rng.uniform(-89.9, 89.9, n)
        lo2 = rng.uniform(-180.0, 180.0, n)
        if n >= 5:
            la1[0], la2[0] = 90.0, 90.0
            la1[1], lo1[1] = 95.0, np.nan
            la1[2], la2[2] = 45.0, 45.0
            lo1[3], lo2[3] = -179.9, 179.9

        with dromic.rhumb_backend("numba", parallel=False):
            az_ser, s_ser = dromic.rhumb_inverse(la1, lo1, la2, lo2)
            d_ser = dromic.rhumb_distance(la1, lo1, la2, lo2)
        with dromic.rhumb_backend("numba", parallel=True, parallel_threshold=64):
            az_par, s_par = dromic.rhumb_inverse(la1, lo1, la2, lo2)
            d_par = dromic.rhumb_distance(la1, lo1, la2, lo2)

        np.testing.assert_array_equal(az_ser, az_par)
        np.testing.assert_array_equal(s_ser, s_par)
        np.testing.assert_array_equal(d_ser, d_par)
        np.testing.assert_array_equal(d_ser, s_ser)

        # Spot-check scalar parity on first/last elements
        if n > 0:
            with dromic.rhumb_backend("numba", parallel=False):
                for idx in (0, n - 1):
                    sc_az, sc_s = dromic.rhumb_inverse_scalar(
                        float(la1[idx]), float(lo1[idx]), float(la2[idx]), float(lo2[idx])
                    )
                    if math.isnan(sc_s):
                        assert math.isnan(s_ser[idx]) and math.isnan(az_ser[idx])
                    else:
                        assert s_ser[idx] == sc_s
                        assert az_ser[idx] == sc_az

    # Batch-lane independence: injecting poles/NaNs in neighbor lanes does not perturb lane 64
    la1 = rng.uniform(-80.0, 80.0, 256)
    lo1 = rng.uniform(-180.0, 180.0, 256)
    la2 = rng.uniform(-80.0, 80.0, 256)
    lo2 = rng.uniform(-180.0, 180.0, 256)
    with dromic.rhumb_backend("numba", parallel=False):
        az0, s0 = dromic.rhumb_inverse(la1, lo1, la2, lo2)
        la1_m = la1.copy()
        lo1_m = lo1.copy()
        la1_m[:64] = 95.0
        lo1_m[65:] = np.nan
        az1, s1 = dromic.rhumb_inverse(la1_m, lo1_m, la2, lo2)
        assert az1[64] == az0[64] and s1[64] == s0[64]

    # [0, 360) longitude grid (triggers n_fast == 0 safeguard)
    lo1_360 = rng.uniform(180.1, 359.9, 512)
    lo2_360 = rng.uniform(180.1, 359.9, 512)
    la1_360 = rng.uniform(-80.0, 80.0, 512)
    la2_360 = rng.uniform(-80.0, 80.0, 512)
    with dromic.rhumb_backend("numba", parallel=True, parallel_threshold=128):
        az_g, s_g = dromic.rhumb_inverse(la1_360, lo1_360, la2_360, lo2_360)
        d_g = dromic.rhumb_distance(la1_360, lo1_360, la2_360, lo2_360)
        ref_d = np.array(
            [
                dromic.rhumb_distance_scalar(
                    float(la1_360[i]), float(lo1_360[i]), float(la2_360[i]), float(lo2_360[i])
                )
                for i in range(512)
            ]
        )
        np.testing.assert_array_equal(d_g, ref_d)
        np.testing.assert_array_equal(s_g, ref_d)
        assert bool(np.all(np.isfinite(az_g)))


def test_fast_1d_numba_dispatch_out_validation_aliasing_and_masked_arrays() -> None:
    """Fast matched 1-D C-contiguous Numba dispatch preserves `out=`, aliasing & masks."""
    pytest.importorskip("numba")
    rng = np.random.default_rng(403)

    with dromic.rhumb_backend("numba", parallel=True, parallel_threshold=512):
        for n in (1, 10, 100):
            la1 = np.ascontiguousarray(rng.uniform(-80.0, 80.0, n), dtype=np.float64)
            lo1 = np.ascontiguousarray(rng.uniform(-180.0, 180.0, n), dtype=np.float64)
            la2 = np.ascontiguousarray(rng.uniform(-80.0, 80.0, n), dtype=np.float64)
            lo2 = np.ascontiguousarray(rng.uniform(-180.0, 180.0, n), dtype=np.float64)
            az = np.ascontiguousarray(rng.uniform(0.0, 360.0, n), dtype=np.float64)
            s = np.ascontiguousarray(rng.uniform(1e3, 1e6, n), dtype=np.float64)

            ref_az, ref_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
            ref_d = dromic.rhumb_distance(la1, lo1, la2, lo2)
            ref_a = dromic.rhumb_azimuth(la1, lo1, la2, lo2)
            ref_dla, ref_dlo = dromic.rhumb_direct(la1, lo1, az, s)
            np.testing.assert_array_equal(ref_d, ref_s)
            np.testing.assert_array_equal(ref_a, ref_az)

            # Invalid `out=` types on 2-output funcs must raise ValueError/TypeError cleanly
            bad_out_arr: Any = np.empty(n)
            bad_out_1tup: Any = (np.empty(n),)
            with pytest.raises((TypeError, ValueError)):
                dromic.rhumb_inverse(la1, lo1, la2, lo2, out=bad_out_arr)
            with pytest.raises((TypeError, ValueError)):
                dromic.rhumb_inverse(la1, lo1, la2, lo2, out=bad_out_1tup)

            # Aliased `out=` (in-place overwrite of input buffers) must match non-aliased 0-ULP
            a_la1, a_lo1 = la1.copy(), lo1.copy()
            dromic.rhumb_inverse(a_la1, a_lo1, la2, lo2, out=(a_la1, a_lo1))
            np.testing.assert_array_equal(a_la1, ref_az)
            np.testing.assert_array_equal(a_lo1, ref_s)

            a_dla, a_dlo = la1.copy(), lo1.copy()
            dromic.rhumb_direct(a_dla, a_dlo, az, s, out=(a_dla, a_dlo))
            np.testing.assert_array_equal(a_dla, ref_dla)
            np.testing.assert_array_equal(a_dlo, ref_dlo)

            a_d = la1.copy()
            dromic.rhumb_distance(a_d, lo1, la2, lo2, out=a_d)
            np.testing.assert_array_equal(a_d, ref_d)

        # MaskedArray must safely bypass fast 1-D ndarray path and yield NaN on masked lanes
        raw_la1 = np.array([10.0, 20.0, 30.0, 40.0])
        raw_lo1 = np.array([0.0, 10.0, 20.0, 30.0])
        raw_la2 = np.array([15.0, 25.0, 35.0, 45.0])
        raw_lo2 = np.array([5.0, 15.0, 25.0, 35.0])
        m_la1 = np.ma.array(raw_la1, mask=[False, True, False, False])
        m_az, m_s = dromic.rhumb_inverse(m_la1, raw_lo1, raw_la2, raw_lo2)
        u_az, u_s = dromic.rhumb_inverse(raw_la1, raw_lo1, raw_la2, raw_lo2)
        assert math.isnan(m_az[1]) and math.isnan(m_s[1])
        assert m_az[0] == u_az[0] and m_s[0] == u_s[0]
        assert m_az[2] == u_az[2] and m_s[2] == u_s[2]


# ---------------------------------------------------------------------------
# 3. Custom Ellipsoid: Tiled NumPy + Packed Numba + `dromic.numba`
# ---------------------------------------------------------------------------


def test_custom_ellipsoid_tiled_numpy_and_packed_numba_all_bodies() -> None:
    """All 7 presets + prolate: tiled NumPy, packed Numba, oracle accuracy, 1e300 wrap, `n==0`."""
    numba = pytest.importorskip("numba")
    pygeodesy = pytest.importorskip("pygeodesy")
    import dromic.numba as dnb

    prolate = dromic.Ellipsoid(6_378_137.0, -1.0 / 300.0, name="PROLATE")
    bodies = [
        dromic.WGS84,
        dromic.GRS80,
        dromic.NAD83,
        dromic.CLARKE1866,
        dromic.MARS,
        dromic.MOON,
        dromic.FAI_SPHERE,
        prolate,
    ]
    rng = np.random.default_rng(404)
    la1 = rng.uniform(-80.0, 80.0, 64)
    lo1 = rng.uniform(-180.0, 180.0, 64)
    la2 = rng.uniform(-80.0, 80.0, 64)
    lo2 = rng.uniform(-180.0, 180.0, 64)
    az = rng.uniform(0.0, 360.0, 64)
    s12 = rng.uniform(1e3, 2e6, 64)
    empty = np.empty(0, dtype=np.float64)

    for ell in bodies:
        buf = dnb.pack_ellipsoid(ell)
        assert buf.shape == (29,) and buf.dtype == np.float64 and not buf.flags.writeable

        # Pure-Python scalar consistency (dedicated distance/azimuth vs inverse)
        with dromic.rhumb_backend("numpy"):
            sc_az, sc_s = ell.rhumb_inverse_scalar(
                float(la1[0]), float(lo1[0]), float(la2[0]), float(lo2[0])
            )
            assert (
                ell.rhumb_distance_scalar(
                    float(la1[0]), float(lo1[0]), float(la2[0]), float(lo2[0])
                )
                == sc_s
            )
            assert (
                ell.rhumb_azimuth_scalar(float(la1[0]), float(lo1[0]), float(la2[0]), float(lo2[0]))
                == sc_az
            )

            # Empty n==0 safeguard
            e_az, e_s = ell.rhumb_inverse(empty, empty, empty, empty)
            e_dla, e_dlo = ell.rhumb_direct(empty, empty, empty, empty)
            assert e_az.shape == (0,) and e_s.shape == (0,)
            assert e_dla.shape == (0,) and e_dlo.shape == (0,)

            np_az, np_s = ell.rhumb_inverse(la1, lo1, la2, lo2)
            np_d = ell.rhumb_distance(la1, lo1, la2, lo2)
            np_a = ell.rhumb_azimuth(la1, lo1, la2, lo2)
            np_dla, np_dlo = ell.rhumb_direct(la1, lo1, az, s12)
            np.testing.assert_array_equal(np_d, np_s)
            np.testing.assert_array_equal(np_a, np_az)

            # Aliased `out=`
            o1, o2 = la1.copy(), lo1.copy()
            ell.rhumb_inverse(o1, o2, la2, lo2, out=(o1, o2))
            np.testing.assert_array_equal(o1, np_az)
            np.testing.assert_array_equal(o2, np_s)

        # Numba backend + 0-ULP parity on WGS84
        with dromic.rhumb_backend("numba", parallel=True, parallel_threshold=16):
            nb_az, nb_s = ell.rhumb_inverse(la1, lo1, la2, lo2)
            nb_d = ell.rhumb_distance(la1, lo1, la2, lo2)
            nb_a = ell.rhumb_azimuth(la1, lo1, la2, lo2)
            nb_dla, nb_dlo = ell.rhumb_direct(la1, lo1, az, s12)
            e_nb_az, e_nb_s = ell.rhumb_inverse(empty, empty, empty, empty)
            assert e_nb_az.shape == (0,) and e_nb_s.shape == (0,)
            np.testing.assert_array_equal(nb_d, nb_s)
            np.testing.assert_array_equal(nb_a, nb_az)
            np.testing.assert_allclose(nb_s, np_s, rtol=0.0, atol=1e-7)
            np.testing.assert_allclose(nb_dla, np_dla, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(nb_dlo, np_dlo, rtol=0.0, atol=1e-11)
            if ell is dromic.WGS84:
                top_az, top_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
                np.testing.assert_array_equal(nb_az, top_az)
                np.testing.assert_array_equal(nb_s, top_s)

    # Spherical `(30, 10, 90, 1e300)` two-stage wrap safeguard (no 10-degree wrap bug!)
    for backend in ("numpy", "numba"):
        with dromic.rhumb_backend(backend):
            sp_la, sp_lo = dromic.FAI_SPHERE.rhumb_direct(
                np.array([30.0]), np.array([10.0]), np.array([90.0]), np.array([1e300])
            )
            _sc_la, sc_lo = dromic.FAI_SPHERE.rhumb_direct_scalar(30.0, 10.0, 90.0, 1e300)
            assert abs(float(sp_la[0]) - 30.0) < 1e-14
            assert abs(float(sp_lo[0]) - sc_lo) < 1e-12

    # 1T == 8T 0-ULP parity for tiled custom ellipsoid NumPy (N = 40,000)
    n_mt = 40_000
    m_la1 = rng.uniform(-80.0, 80.0, n_mt)
    m_lo1 = rng.uniform(-180.0, 180.0, n_mt)
    m_la2 = rng.uniform(-80.0, 80.0, n_mt)
    m_lo2 = rng.uniform(-180.0, 180.0, n_mt)
    with dromic.rhumb_backend("numpy"):
        for ell in (dromic.GRS80, dromic.MARS, dromic.FAI_SPHERE):
            r1 = ell.rhumb_inverse(m_la1, m_lo1, m_la2, m_lo2, threads=1)
            r8 = ell.rhumb_inverse(m_la1, m_lo1, m_la2, m_lo2, threads=8)
            np.testing.assert_array_equal(r1[0], r8[0])
            np.testing.assert_array_equal(r1[1], r8[1])

    # Nanometer oracle accuracy vs PyGeodesy (RhumbAux for f >= 0, ekx.Rhumb for prolate f < 0)
    for ell in (dromic.GRS80, dromic.MARS, dromic.FAI_SPHERE, prolate):
        ref_el = pygeodesy.Ellipsoid(ell.a, f=ell.f, name="")
        rh_ref = (
            pygeodesy.rhumb.aux_.RhumbAux(ref_el, exact=True)
            if ell.f >= 0.0
            else pygeodesy.rhumb.ekx.Rhumb(ref_el, exact=True)
        )
        buf = dnb.pack_ellipsoid(ell)
        for i in range(10):
            ref = rh_ref.Inverse(float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i]))
            _, s_nb = dnb.rhumb_inverse_ellipsoid_scalar(
                float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i]), buf
            )
            assert abs(s_nb - ref.s12) < 1e-7  # < 100 nanometers

    # Composition inside user `@numba.njit(fastmath=False)` serial & prange loops
    @numba.njit(fastmath=False)  # type: ignore[untyped-decorator]
    def _user_ell_kernel(
        a1: Any,
        o1: Any,
        a2: Any,
        o2: Any,
        buf: Any,
    ) -> tuple[Any, Any, Any]:
        k = a1.shape[0]
        od = np.empty(k, dtype=np.float64)
        oa = np.empty(k, dtype=np.float64)
        ola = np.empty(k, dtype=np.float64)
        for i in range(k):
            az_i, s_i = dnb.rhumb_inverse_ellipsoid_scalar(a1[i], o1[i], a2[i], o2[i], buf)
            od[i] = dnb.rhumb_distance_ellipsoid_scalar(a1[i], o1[i], a2[i], o2[i], buf)
            oa[i] = dnb.rhumb_azimuth_ellipsoid_scalar(a1[i], o1[i], a2[i], o2[i], buf)
            la_i, _ = dnb.rhumb_direct_ellipsoid_scalar(a1[i], o1[i], az_i, s_i, buf)
            ola[i] = la_i
        return od, oa, ola

    mars_buf = dnb.pack_ellipsoid(dromic.MARS)
    u_d, u_a, u_la = _user_ell_kernel(la1, lo1, la2, lo2, mars_buf)
    with dromic.rhumb_backend("numba"):
        ref_a, ref_d = dromic.MARS.rhumb_inverse(la1, lo1, la2, lo2)
    np.testing.assert_array_equal(u_d, ref_d)
    np.testing.assert_array_equal(u_a, ref_a)
    np.testing.assert_allclose(u_la, la2, rtol=0.0, atol=1e-11)


# ---------------------------------------------------------------------------
# 4. Hoisted Array API + Bug B1 AD fix + extended coverage
# ---------------------------------------------------------------------------


def test_array_api_b1_autodiff_fix_and_extended_coverage() -> None:
    """Bug B1 AD fix (0 traps, 0 NaN grads) + hoisted cdist/pdist/leg_lengths/path/intermediate."""
    e_la1 = np.array([0.0, 0.0, 90.0, -90.0, 90.0, 45.0, 45.0, 45.0, 36.85, 89.999999, 95.0])
    e_lo1 = np.array([0.0, 0.0, 0.0, 0.0, 10.0, 0.0, -179.9, 1e16, -76.29, 0.0, 0.0])
    e_la2 = np.array([0.0, 0.0, 0.0, 90.0, 90.0, 45.0, 45.0, -45.0, 50.80, 89.999998, 10.0])
    e_lo2 = np.array([0.0, 180.0, 45.0, 0.0, 90.0, 0.0, 179.9, -1e16, -1.09, 90.0, 10.0])

    _StrictXPV4.reset_traps()
    s_az: Any
    s_d: Any
    s_az, s_d = dromic.rhumb_inverse(
        _StrictArrV4(e_la1), _StrictArrV4(e_lo1), _StrictArrV4(e_la2), _StrictArrV4(e_lo2)
    )
    assert _StrictXPV4.ad_traps == []
    with dromic.rhumb_backend("numpy"):
        r_az, r_d = dromic.rhumb_inverse(e_la1, e_lo1, e_la2, e_lo2)
    np.testing.assert_allclose(s_az.to_numpy(), r_az, rtol=4.0e-16, atol=0.0)
    np.testing.assert_allclose(s_d.to_numpy(), r_d, rtol=1.0e-15, atol=0.0)

    # Dual-number AD on all 10 valid singular cases (poles, coincident, zonal, antimeridian)
    idx_v = np.arange(10)
    for seed_i in range(4):
        args = [
            _DualArr(
                arr[idx_v],
                np.ones(10, dtype=np.float64) if i == seed_i else np.zeros(10, dtype=np.float64),
            )
            for i, arr in enumerate((e_la1, e_lo1, e_la2, e_lo2))
        ]
        d_az: Any
        d_s: Any
        d_az, d_s = dromic.rhumb_inverse(*args)
        assert not bool(np.any(np.isnan(d_az.d)))
        assert not bool(np.any(np.isnan(d_s.d)))

    # Smooth dual-number derivative vs central finite difference
    eps = 1e-5
    d_lat1: Any
    _, d_lat1 = dromic.rhumb_inverse(
        _DualArr(np.array([36.85]), np.array([1.0])),
        _DualArr(np.array([-76.29]), np.array([0.0])),
        _DualArr(np.array([50.80]), np.array([0.0])),
        _DualArr(np.array([-1.09]), np.array([0.0])),
    )
    fd = (
        dromic.rhumb_distance_scalar(36.85 + eps, -76.29, 50.80, -1.09)
        - dromic.rhumb_distance_scalar(36.85 - eps, -76.29, 50.80, -1.09)
    ) / (2.0 * eps)
    assert abs(float(d_lat1.d[0]) - fd) / abs(fd) < 1e-8

    # Extended Array API dispatch via top-level `dromic.*`
    rng = np.random.default_rng(405)
    pts = rng.uniform([-80.0, -180.0], [80.0, 180.0], (40, 2))
    with dromic.rhumb_backend("numpy"):
        c_xp = dromic.rhumb_cdist(_StrictArrV4(pts), _StrictArrV4(pts[:20]))
        np.testing.assert_allclose(
            c_xp.to_numpy(), dromic.rhumb_cdist(pts, pts[:20]), rtol=0.0, atol=2.5e-8
        )

        pc_xp = dromic.rhumb_pdist(_StrictArrV4(pts), condensed=True)
        ps_xp = dromic.rhumb_pdist(_StrictArrV4(pts), condensed=False)
        np.testing.assert_allclose(
            pc_xp.to_numpy(), dromic.rhumb_pdist(pts, condensed=True), rtol=0.0, atol=2.5e-8
        )
        np.testing.assert_allclose(
            ps_xp.to_numpy(), dromic.rhumb_pdist(pts, condensed=False), rtol=0.0, atol=2.5e-8
        )
        # Exact bitwise symmetry on square Array API pdist
        np.testing.assert_array_equal(ps_xp.to_numpy(), ps_xp.to_numpy().T)

        legs_xp = dromic.rhumb_leg_lengths(_StrictArrV4(pts[:, 0]), _StrictArrV4(pts[:, 1]))
        np.testing.assert_allclose(
            legs_xp.to_numpy(),
            dromic.rhumb_leg_lengths(pts[:, 0], pts[:, 1]),
            rtol=0.0,
            atol=2.5e-8,
        )

        plen_xp = dromic.rhumb_path_length(_StrictArrV4(pts[:, 0]), _StrictArrV4(pts[:, 1]))
        assert isinstance(plen_xp, _StrictArrV4) and plen_xp.ndim == 0
        assert (
            abs(float(plen_xp.to_numpy()) - dromic.rhumb_path_length(pts[:, 0], pts[:, 1])) < 1e-8
        )

        i_la, i_lo = dromic.rhumb_intermediate(
            _StrictArrV4(np.array(36.85)), -76.29, 50.80, -1.09, n_points=12
        )
        r_ila, r_ilo = dromic.rhumb_intermediate(36.85, -76.29, 50.80, -1.09, n_points=12)
        np.testing.assert_allclose(i_la.to_numpy(), r_ila, rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(i_lo.to_numpy(), r_ilo, rtol=0.0, atol=1e-13)

    # Mandatory validation errors
    with pytest.raises(ValueError):
        dromic.rhumb_path_length(_StrictArrV4(np.zeros((1, 2))), _StrictArrV4(np.zeros((1, 2))))
    with pytest.raises(ValueError):
        dromic.rhumb_path_length(_StrictArrV4(np.zeros(0)), _StrictArrV4(np.zeros(1)))
    with pytest.raises(ValueError):
        dromic.rhumb_intermediate(_StrictArrV4(np.array(0.0)), 0.0, 1.0, 1.0, n_points=-1)
    with pytest.raises(ValueError):
        dromic.rhumb_intermediate(
            _StrictArrV4(np.array(0.0)),
            0.0,
            1.0,
            1.0,
            n_points=1,
            include_start=True,
            include_end=True,
        )
    with pytest.raises(TypeError):
        dromic.rhumb_intermediate(_StrictArrV4(np.array(0.0)), 0.0, 1.0, 1.0, max_del_s=1000.0)
    with pytest.raises(ValueError):
        dromic.rhumb_cdist(_StrictArrV4(pts), _StrictArrV4(pts), threads=2)
    with pytest.raises(ValueError):
        dromic.rhumb_pdist(_StrictArrV4(pts), out=np.empty((40, 40)))


# ---------------------------------------------------------------------------
# 5. Vectorized `rhumb_cross_track` + Bug B2 polar anchor fix
# ---------------------------------------------------------------------------


def test_rhumb_cross_track_b2_polar_fix_and_vectorized_batch() -> None:
    """Bug B2 polar anchor fix + vectorized batch parity, huge lon, `clamp`, `out=`, `1T==4T`."""
    # Bug B2 regression: SF -> Tokyo vs (-69.96, -122.58), clamp=False (~2,237.4 km, NOT 11,941 km!)
    xtd_sc, atd_sc = dromic.rhumb_cross_track_scalar(
        37.7749, -122.4194, 35.6762, 139.6503, -69.96, -122.58, clamp=False
    )
    assert abs(xtd_sc) < 2_500_000.0
    xtd_b, atd_b = dromic.rhumb_cross_track(
        37.7749, -122.4194, 35.6762, 139.6503, np.array([-69.96]), np.array([-122.58]), clamp=False
    )
    assert abs(float(xtd_b[0]) - xtd_sc) < 1e-6
    assert abs(float(atd_b[0]) - atd_sc) < 1e-6

    # Huge longitude precision (|lon| > 1e12)
    shift = 360.0 * 1e12
    x_ref, a_ref = dromic.rhumb_cross_track(
        np.array([30.0]),
        np.array([10.0]),
        np.array([30.0]),
        np.array([20.0]),
        np.array([31.0]),
        np.array([15.0]),
    )
    x_big, a_big = dromic.rhumb_cross_track(
        np.array([30.0]),
        np.array([10.0 + shift]),
        np.array([30.0]),
        np.array([20.0 + shift]),
        np.array([31.0]),
        np.array([15.0 + shift]),
    )
    assert abs(float(x_big[0]) - float(x_ref[0])) < 1e-4
    assert abs(float(a_big[0]) - float(a_ref[0])) < 1e-4

    # Mixed batch vs scalar across oblique, zonal, meridional, polar, degenerate, NaN
    rng = np.random.default_rng(406)
    n = 120
    la1 = rng.uniform(-70.0, 70.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-70.0, 70.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    la3 = rng.uniform(-70.0, 70.0, n)
    lo3 = rng.uniform(-180.0, 180.0, n)
    # Inject special geometries
    la2[0] = la1[0]  # zonal
    lo2[1] = lo1[1]  # meridional
    la2[2], lo2[2] = la1[2], lo1[2]  # degenerate
    la3[3] = 95.0  # invalid

    for clamp in (False, True):
        bx, ba = dromic.rhumb_cross_track(la1, lo1, la2, lo2, la3, lo3, clamp=clamp)
        ox, oa = np.empty(n), np.empty(n)
        dromic.rhumb_cross_track(la1, lo1, la2, lo2, la3, lo3, clamp=clamp, out=(ox, oa))
        np.testing.assert_array_equal(ox, bx)
        np.testing.assert_array_equal(oa, ba)
        for i in range(n):
            sx, sa = dromic.rhumb_cross_track_scalar(
                float(la1[i]),
                float(lo1[i]),
                float(la2[i]),
                float(lo2[i]),
                float(la3[i]),
                float(lo3[i]),
                clamp=clamp,
            )
            if math.isnan(sx):
                assert math.isnan(bx[i]) and math.isnan(ba[i])
            else:
                # Near-zonal spirals reaching the pole (|atd| > 1e8 m) wind infinitely around
                # the pole so left/right sign is undefined at the polar limit; magnitude & atd
                # still agree tightly.
                _, sa_unclamped = (
                    dromic.rhumb_cross_track_scalar(
                        float(la1[i]),
                        float(lo1[i]),
                        float(la2[i]),
                        float(lo2[i]),
                        float(la3[i]),
                        float(lo3[i]),
                        clamp=False,
                    )
                    if clamp
                    else (sx, sa)
                )
                if abs(sa_unclamped) > 1e8:
                    assert abs(abs(bx[i]) - abs(sx)) < 1e-4
                    assert abs(ba[i] - sa) < 1e-2
                else:
                    assert abs(bx[i] - sx) < 1e-5
                    assert abs(ba[i] - sa) < 1e-5

    # Hoisted 1->K corridor 1T == 4T 0-ULP parity
    k = 1_000
    qlat = 37.0 + rng.uniform(-2.0, 2.0, k)
    qlon = -76.0 + rng.uniform(-2.0, 2.0, k)
    t1_x, t1_a = dromic.rhumb_cross_track(36.85, -76.29, 39.0, -74.0, qlat, qlon, threads=1)
    t4_x, t4_a = dromic.rhumb_cross_track(36.85, -76.29, 39.0, -74.0, qlat, qlon, threads=4)
    np.testing.assert_array_equal(t1_x, t4_x)
    np.testing.assert_array_equal(t1_a, t4_a)


# ---------------------------------------------------------------------------
# 6. `geodesic_intersect` (B3, B4, batch) & `geodesic_segment_intersect`
# ---------------------------------------------------------------------------


def test_geodesic_intersect_b3_b4_batch_and_segment_intersect() -> None:
    """B3 polar coincident fix, B4 scale-aware convergence, batch parity, & segment mode."""
    # Bug B3: perpendicular meridians at North Pole intersect AT the pole
    lat_p, lon_p, s1_p, s2_p = dromic.geodesic_intersect(90.0, 0.0, 180.0, 90.0, 90.0, 180.0)
    assert lat_p == 90.0 and s1_p == 0.0 and s2_p == 0.0 and math.isfinite(lon_p)
    # Bug B3: collinear meridians at North Pole (same great circle) -> NaN
    c_lat, c_lon, c_s1, c_s2 = dromic.geodesic_intersect(90.0, 0.0, 0.0, 90.0, 90.0, 90.0)
    assert all(math.isnan(v) for v in (c_lat, c_lon, c_s1, c_s2))

    # Huge lon (3.6e18) and huge azimuth (360e12 + 45, 360e14 == 0 mod 360) match reduced inputs
    r_i = dromic.geodesic_intersect(0.0, 0.0, 45.0, 0.0, 10.0, 315.0)
    b_i = dromic.geodesic_intersect(0.0, 3.6e18, 360e12 + 45.0, 0.0, 10.0, 315.0)
    assert abs(b_i[0] - r_i[0]) < 1e-11 and abs(b_i[1] - r_i[1]) < 1e-11
    r_az0 = dromic.geodesic_intersect(0.0, 0.0, 0.0, 10.0, 10.0, 270.0)
    b_az0 = dromic.geodesic_intersect(0.0, 3.6e18, 360e14, 10.0, 10.0, 270.0)
    assert abs(b_az0[0] - r_az0[0]) < 1e-11 and abs(b_az0[1] - r_az0[1]) < 1e-11

    # Batch geodesic_intersect vs scalar + 1T == 4T 0-ULP
    rng = np.random.default_rng(407)
    n = 150
    la1 = rng.uniform(-60.0, 60.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    az1 = rng.uniform(0.0, 360.0, n)
    la2 = rng.uniform(-60.0, 60.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    az2 = rng.uniform(0.0, 360.0, n)
    la1[0], lo1[0], az1[0], la2[0], lo2[0], az2[0] = 90.0, 0.0, 180.0, 90.0, 90.0, 180.0
    la1[1], lo1[1], az1[1], la2[1], lo2[1], az2[1] = 90.0, 0.0, 0.0, 90.0, 90.0, 90.0

    b1 = dromic.geodesic_intersect(la1, lo1, az1, la2, lo2, az2, threads=1)
    b4 = dromic.geodesic_intersect(la1, lo1, az1, la2, lo2, az2, threads=4)
    for g1, g4 in zip(b1, b4, strict=True):
        np.testing.assert_array_equal(g1, g4)
    for i in range(40):
        sc = dromic.geodesic_intersect(
            float(la1[i]),
            float(lo1[i]),
            float(az1[i]),
            float(la2[i]),
            float(lo2[i]),
            float(az2[i]),
        )
        if math.isnan(sc[0]):
            assert math.isnan(b1[0][i])
        else:
            d_m = dromic.geodesic_distance_scalar(sc[0], sc[1], float(b1[0][i]), float(b1[1][i]))
            assert d_m < 1e-6  # < 1 micrometer

    # geodesic_segment_intersect: X-cross, disjoint, T-endpoint, antimeridian, 15 Mm, 19.9 Mm,
    # North Pole cross, collinear overlap -> NaN
    # 1. X-cross
    xl, xo, xs1, xs2 = dromic.geodesic_segment_intersect(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0)
    assert abs(xl) < 1e-12 and abs(xo) < 1e-12 and xs1 > 0.0 and xs2 > 0.0
    # 2. Disjoint
    dl, do, ds1, ds2 = dromic.geodesic_segment_intersect(0.0, 0.0, 0.0, 5.0, 10.0, 0.0, 10.0, 5.0)
    assert all(math.isnan(v) for v in (dl, do, ds1, ds2))
    # 3. T-endpoint
    tl, to, _ts1, ts2 = dromic.geodesic_segment_intersect(0.0, -5.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0)
    assert abs(tl) < 1e-12 and abs(to) < 1e-12 and abs(ts2) < 1e-6
    # 4. Antimeridian cross
    al, ao, _, _ = dromic.geodesic_segment_intersect(
        -5.0, 178.0, 5.0, -178.0, 5.0, 178.0, -5.0, -178.0
    )
    assert abs(al) < 1e-10 and abs(abs(ao) - 180.0) < 1e-10
    # 5. 15 Mm long segment crossing near endpoint
    az_l, _, _ = dromic.geodesic_inverse_scalar(0.0, 0.0, 0.0, 135.0)
    l2_end_la, l2_end_lo, _ = dromic.geodesic_direct_scalar(0.0, 0.0, az_l, 15_000_000.0)
    ll, lo_, ls1, _ = dromic.geodesic_segment_intersect(
        0.0, 0.0, l2_end_la, l2_end_lo, -5.0, 130.0, 5.0, 130.0
    )
    assert abs(ll) < 1e-8 and abs(lo_ - 130.0) < 1e-8 and ls1 > 14_000_000.0
    # 6. 19.9 Mm near-antipodal segment
    na_la, na_lo, _ = dromic.geodesic_direct_scalar(0.0, 0.0, 90.0, 19_900_000.0)
    nl, no_, _, _ = dromic.geodesic_segment_intersect(0.0, 0.0, na_la, na_lo, -5.0, 90.0, 5.0, 90.0)
    assert abs(nl) < 1e-8 and abs(no_ - 90.0) < 1e-8
    # 7. North Pole cross
    pl, _, _, _ = dromic.geodesic_segment_intersect(80.0, 0.0, 80.0, 180.0, 80.0, 90.0, 80.0, -90.0)
    assert abs(pl - 90.0) < 1e-9
    # 8. Collinear overlap -> NaN
    cl, co, cs1, cs2 = dromic.geodesic_segment_intersect(0.0, 0.0, 0.0, 10.0, 0.0, 5.0, 0.0, 15.0)
    assert all(math.isnan(v) for v in (cl, co, cs1, cs2))

    # Batch segment intersect 1T == 4T 0-ULP
    s_b1 = dromic.geodesic_segment_intersect(
        np.array([-1.0, 0.0, 80.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 80.0]),
        np.array([1.0, 5.0, 180.0]),
        np.array([-1.0, 10.0, 80.0]),
        np.array([1.0, 0.0, 90.0]),
        np.array([1.0, 10.0, 80.0]),
        np.array([-1.0, 5.0, -90.0]),
        threads=1,
    )
    s_b4 = dromic.geodesic_segment_intersect(
        np.array([-1.0, 0.0, 80.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 80.0]),
        np.array([1.0, 5.0, 180.0]),
        np.array([-1.0, 10.0, 80.0]),
        np.array([1.0, 0.0, 90.0]),
        np.array([1.0, 10.0, 80.0]),
        np.array([-1.0, 5.0, -90.0]),
        threads=4,
    )
    for g1, g4 in zip(s_b1, s_b4, strict=True):
        np.testing.assert_array_equal(g1, g4)
    assert abs(float(s_b1[0][0])) < 1e-12
    assert math.isnan(float(s_b1[0][1]))
    assert abs(float(s_b1[0][2]) - 90.0) < 1e-9


# ---------------------------------------------------------------------------
# 7. Batch & chord-prefiltered `geodesic_nearest_on_path` + `rhumb_nearest_on_path`
# ---------------------------------------------------------------------------


def test_nearest_on_path_geodesic_and_rhumb_batch_and_adversarial_safeguards() -> None:
    """Scalar & batch `geodesic_nearest_on_path` + `rhumb_nearest_on_path` match brute force."""
    # Realistic M=100 polyline crossing antimeridian + high latitude + duplicate vertex
    m = 100
    t = np.linspace(0.0, 1.0, m)
    lats = 20.0 + 62.0 * np.sin(math.pi * t)
    lons = 160.0 + 45.0 * t
    lons = ((lons + 180.0) % 360.0) - 180.0
    lats[25], lons[25] = lats[24], lons[24]  # duplicate vertex

    q_lats = np.array([35.0, 75.0, 81.5, 22.0, -10.0])
    q_lons = np.array([179.9, -175.0, -165.0, 161.0, 170.0])

    # Geodesic: scalar & batch vs exhaustive brute force
    g_idx, g_xtd, g_atd = dromic.geodesic_nearest_on_path(lats, lons, q_lats, q_lons)
    assert g_idx.shape == (5,) and g_xtd.shape == (5,) and g_atd.shape == (5,)
    for qi in range(5):
        s_idx, s_xtd, s_atd = dromic.geodesic_nearest_on_path(
            lats, lons, float(q_lats[qi]), float(q_lons[qi])
        )
        assert int(g_idx[qi]) == s_idx
        assert abs(float(g_xtd[qi]) - s_xtd) < 1e-9
        assert abs(float(g_atd[qi]) - s_atd) < 1e-9
        all_x, _all_a = dromic.geodesic_cross_track(
            lats[:-1],
            lons[:-1],
            lats[1:],
            lons[1:],
            float(q_lats[qi]),
            float(q_lons[qi]),
            clamp=True,
        )
        best = int(np.nanargmin(np.abs(all_x)))
        assert abs(abs(s_xtd) - abs(float(all_x[best]))) < 1e-6

    # Rhumb: scalar & batch vs exhaustive brute force (including spiraling polar legs 85-89.8N)
    r_idx, r_xtd, r_atd = dromic.rhumb_nearest_on_path(lats, lons, q_lats, q_lons)
    assert r_idx.shape == (5,) and r_xtd.shape == (5,) and r_atd.shape == (5,)
    for qi in range(5):
        s_idx, s_xtd, s_atd = dromic.rhumb_nearest_on_path(
            lats, lons, float(q_lats[qi]), float(q_lons[qi])
        )
        assert int(r_idx[qi]) == s_idx
        all_x, _ = dromic.rhumb_cross_track(
            lats[:-1],
            lons[:-1],
            lats[1:],
            lons[1:],
            float(q_lats[qi]),
            float(q_lons[qi]),
            clamp=True,
        )
        best = int(np.nanargmin(np.abs(all_x)))
        assert abs(abs(s_xtd) - abs(float(all_x[best]))) < 1e-5

    # Spiraling polar rhumb polyline (85..89.8N)
    p_lats = np.linspace(85.0, 89.8, 20)
    p_lons = np.linspace(-170.0, 170.0, 20)
    pr_i, pr_x, _ = dromic.rhumb_nearest_on_path(p_lats, p_lons, 88.5, 10.0)
    ref_px, _ = dromic.rhumb_cross_track(
        p_lats[:-1], p_lons[:-1], p_lats[1:], p_lons[1:], 88.5, 10.0, clamp=True
    )
    assert abs(abs(pr_x) - float(np.nanmin(np.abs(ref_px)))) < 1e-4
    assert 0 <= pr_i < 19

    # Safeguard 1: lon = 3.6e18 (must not false-prune!)
    la_big = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    lo_big = np.array([3.6e18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    bi, bx, _ = dromic.geodesic_nearest_on_path(la_big, lo_big, 0.0, 0.0)
    assert bi == 0 and abs(bx) < 1e-6
    rbi, rbx, _ = dromic.rhumb_nearest_on_path(la_big, lo_big, 0.0, 0.0)
    assert rbi == 0 and abs(rbx) < 1e-6

    # Safeguard 2: wrap-equivalent zero-length leg (30, 0) -> (30, 360) must NOT poison with NaN!
    la_wrap = np.array([30.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0])
    lo_wrap = np.array([0.0, 360.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    wi, wx, _ = dromic.geodesic_nearest_on_path(la_wrap, lo_wrap, 29.99, 0.0)
    assert wi == 0 and math.isfinite(wx) and abs(abs(wx) - 1108.5) < 5.0
    rwi, rwx, _ = dromic.rhumb_nearest_on_path(la_wrap, lo_wrap, 29.99, 0.0)
    assert rwi == 0 and math.isfinite(rwx) and abs(abs(rwx) - 1108.5) < 5.0

    # Safeguard 3: invalid vertex in polyline under -W error
    la_inv = lats[:12].copy()
    lo_inv = lons[:12].copy()
    la_inv[5] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gi_inv, gx_inv, _ = dromic.geodesic_nearest_on_path(la_inv, lo_inv, 30.0, 165.0)
        ri_inv, rx_inv, _ = dromic.rhumb_nearest_on_path(la_inv, lo_inv, 30.0, 165.0)
    assert gi_inv >= 0 and math.isfinite(gx_inv)
    assert ri_inv >= 0 and math.isfinite(rx_inv)


# ---------------------------------------------------------------------------
# 8. Streaming `geodesic_pdist` & row-tiled `geodesic_cdist`
# ---------------------------------------------------------------------------


def test_streaming_geodesic_pdist_and_rowtiled_geodesic_cdist() -> None:
    """Streaming `geodesic_pdist` (`M=0..300`) and row-tiled `geodesic_cdist` (incl. `n==0`)."""
    rng = np.random.default_rng(409)
    for m in (0, 1, 50, 260, 300):
        pts = rng.uniform([-80.0, -180.0], [80.0, 180.0], (m, 2))
        if m >= 10:
            pts[3, 0] = 95.0  # invalid vertex
        pc1 = dromic.geodesic_pdist(pts, condensed=True, threads=1)
        pc4 = dromic.geodesic_pdist(pts, condensed=True, threads=4)
        ps1 = dromic.geodesic_pdist(pts, condensed=False, threads=1)
        ps4 = dromic.geodesic_pdist(pts, condensed=False, threads=4)
        np.testing.assert_array_equal(pc1, pc4)
        np.testing.assert_array_equal(ps1, ps4)
        if m > 0:
            out_c = np.empty(m * (m - 1) // 2, dtype=np.float64)
            out_s = np.empty((m, m), dtype=np.float64)
            dromic.geodesic_pdist(pts, condensed=True, out=out_c, threads=4)
            dromic.geodesic_pdist(pts, condensed=False, out=out_s, threads=4)
            np.testing.assert_array_equal(out_c, pc1)
            np.testing.assert_array_equal(out_s, ps1)
        if m in (50, 260):
            ref = dromic.geodesic_distance(
                pts[:, 0:1], pts[:, 1:2], pts[:, 0][None, :], pts[:, 1][None, :]
            )
            iu, iv = np.triu_indices(m, k=1)
            np.testing.assert_array_equal(ps1, ps1.T)
            np.testing.assert_array_equal(pc1, ps1[iu, iv])
            if dromic.get_geodesic_backend() == "pyproj":
                np.testing.assert_array_equal(ps1, ref)
                np.testing.assert_array_equal(pc1, ref[iu, iv])
            else:
                np.testing.assert_allclose(ps1, ref, rtol=0.0, atol=1.5e-8, equal_nan=True)
                np.testing.assert_allclose(pc1, ref[iu, iv], rtol=0.0, atol=1.5e-8, equal_nan=True)

    # Row-tiled geodesic_cdist: empty pts1/pts2 (n == 0 safeguard!), out=, 1T == 4T 0-ULP
    p1 = rng.uniform([-80.0, -180.0], [80.0, 180.0], (80, 2))
    p2 = rng.uniform([-80.0, -180.0], [80.0, 180.0], (60, 2))
    empty_pts = np.empty((0, 2), dtype=np.float64)
    assert dromic.geodesic_cdist(p1, empty_pts).shape == (80, 0)
    assert dromic.geodesic_cdist(empty_pts, p2).shape == (0, 60)
    assert dromic.geodesic_cdist(empty_pts, empty_pts).shape == (0, 0)

    c1 = dromic.geodesic_cdist(p1, p2, threads=1)
    c4 = dromic.geodesic_cdist(p1, p2, threads=4)
    out_cd = np.empty((80, 60), dtype=np.float64)
    dromic.geodesic_cdist(p1, p2, out=out_cd, threads=4)
    ref_cd = dromic.geodesic_distance(p1[:, 0:1], p1[:, 1:2], p2[:, 0][None, :], p2[:, 1][None, :])
    np.testing.assert_array_equal(c1, ref_cd)
    np.testing.assert_array_equal(c4, ref_cd)
    np.testing.assert_array_equal(out_cd, ref_cd)


# ---------------------------------------------------------------------------
# 9. `RhumbPointTable` v0.4.0 expansion + provable spatial queries
# ---------------------------------------------------------------------------


def test_rhumb_point_table_expansion_and_spatial_queries() -> None:
    """`RhumbPointTable` `azimuth_from`, MT edges, `pdist`/`cdist`, `within_radius`, `nearest_k`."""
    pytest.importorskip("numba")
    rng = np.random.default_rng(410)
    v = 600
    lats = np.concatenate(
        [
            rng.uniform(-85.0, 85.0, v - 12),
            np.array([89.99, -89.99, 90.0, -90.0, 0.0, 0.0, 95.0, -95.0, np.nan, 10.0, 20.0, 0.0]),
        ]
    )
    lons = np.concatenate(
        [
            rng.uniform(-180.0, 180.0, v - 12),
            np.array(
                [15.0, -179.9, 0.0, 45.0, 179.99, -179.99, 0.0, 0.0, 0.0, np.nan, np.inf, 3.6e18]
            ),
        ]
    )
    tbl = dromic.RhumbPointTable(lats, lons)

    u_idx = rng.integers(0, v, 5_000, dtype=np.intp)
    v_idx = rng.integers(0, v, 5_000, dtype=np.intp)

    for backend in ("numpy", "numba"):
        with dromic.rhumb_backend(backend):
            # azimuth_from + hoisted distance_from / inverse_from
            az_f, d_f = tbl.inverse_from(0, v_idx)
            np.testing.assert_array_equal(tbl.azimuth_from(0, v_idx), az_f)
            np.testing.assert_array_equal(tbl.distance_from(0, v_idx), d_f)
            out_az = np.empty(v_idx.shape[0], dtype=np.float64)
            tbl.azimuth_from(0, v_idx, out=out_az)
            np.testing.assert_array_equal(out_az, az_f)

            # Pooled MT edges 1T == 4T 0-ULP
            e1 = tbl.distance_edges(u_idx, v_idx, threads=1)
            e4 = tbl.distance_edges(u_idx, v_idx, threads=4)
            np.testing.assert_array_equal(e1, e4)
            a1 = tbl.azimuth_edges(u_idx, v_idx, threads=1)
            a4 = tbl.azimuth_edges(u_idx, v_idx, threads=4)
            np.testing.assert_array_equal(a1, a4)

            # pdist (even & odd M): cross-path <= 25 nanometers (Linux SIMD 1-ULP), 0-ULP symmetry
            pts_odd = np.column_stack([lats[:51], lons[:51]])
            tbl_odd = dromic.RhumbPointTable(pts_odd[:, 0], pts_odd[:, 1])
            pd_c = tbl_odd.pdist(condensed=True)
            pd_s = tbl_odd.pdist(condensed=False)
            np.testing.assert_array_equal(pd_s, pd_s.T)
            np.testing.assert_allclose(
                pd_c, dromic.rhumb_pdist(pts_odd, condensed=True), rtol=0.0, atol=2.5e-8
            )
            np.testing.assert_allclose(
                pd_s, dromic.rhumb_pdist(pts_odd, condensed=False), rtol=0.0, atol=2.5e-8
            )

            # cdist: small AoS (50x40 = 2,000 < 250k) AND large SoA (600x500 = 300,000 >= 250k)
            p_a = np.column_stack([lats[:50], lons[:50]])
            p_b = np.column_stack([lats[50:90], lons[50:90]])
            tbl_a = dromic.RhumbPointTable(p_a[:, 0], p_a[:, 1])
            tbl_b = dromic.RhumbPointTable(p_b[:, 0], p_b[:, 1])
            np.testing.assert_allclose(
                tbl_a.cdist(tbl_b), dromic.rhumb_cdist(p_a, p_b), rtol=0.0, atol=2.5e-8
            )

            p_big = np.column_stack([lats[:500], lons[:500]])
            tbl_big = dromic.RhumbPointTable(p_big[:, 0], p_big[:, 1])
            np.testing.assert_allclose(
                tbl.cdist(tbl_big),
                dromic.rhumb_cdist(np.column_stack([lats, lons]), p_big),
                rtol=0.0,
                atol=2.5e-8,
            )

            # Spatial queries: within_radius & nearest_k under -W error (incl. lon=3.6e18 & inf/nan)
            queries = [
                (0.0, 0.0),
                (0.0, 3.6e18),
                (0.0, 179.995),
                (90.0, 0.0),
                (-90.0, 45.0),
                (36.85, -76.29),
            ]
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                for q_la, q_lo in queries:
                    for metric in ("rhumb", "geodesic"):
                        full_d = (
                            dromic.rhumb_distance(q_la, q_lo, lats, lons)
                            if metric == "rhumb"
                            else dromic.geodesic_distance(q_la, q_lo, lats, lons)
                        )
                        idx_r, d_r = tbl.within_radius(q_la, q_lo, 2_000_000.0, metric=metric)
                        ref_mask = np.flatnonzero(full_d <= 2_000_000.0)
                        ref_ord = ref_mask[np.argsort(full_d[ref_mask], kind="mergesort")]
                        np.testing.assert_array_equal(idx_r, ref_ord)
                        np.testing.assert_allclose(d_r, full_d[ref_ord], rtol=0.0, atol=2.5e-8)

                        idx_k, d_k = tbl.nearest_k(q_la, q_lo, 10, metric=metric)
                        ref_k = np.argsort(full_d, kind="mergesort")[:10]
                        np.testing.assert_allclose(d_k, full_d[ref_k], rtol=0.0, atol=2.5e-8)
                        assert idx_k.shape == (10,)

    # Edge cases on spatial queries: k == 0, invalid query, empty table, bad metric
    e_tbl = dromic.RhumbPointTable([], [])
    assert e_tbl.within_radius(0.0, 0.0, 1000.0)[0].size == 0
    assert e_tbl.nearest_k(0.0, 0.0, 5)[0].size == 0
    assert tbl.nearest_k(0.0, 0.0, 0)[0].size == 0
    assert tbl.within_radius(95.0, 0.0, 1000.0)[0].size == 0
    assert tbl.nearest_k(95.0, 0.0, 5)[0].size == 0
    with pytest.raises(ValueError):
        tbl.within_radius(0.0, 0.0, 1000.0, metric="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tbl.nearest_k(0.0, 0.0, -1)
