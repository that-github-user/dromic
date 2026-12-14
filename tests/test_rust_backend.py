"""Adversarial verification & release-gate test suite for the optional Rust backend (`dromic-rs`).

Lazy-import isolation, `DROMIC_BACKEND` validation, and `dromic-core` safe-Rust (`unsafe`
quarantine) invariants run unconditionally even when `dromic_rs` is not installed. All runtime
execution tests cleanly skip via `pytest.importorskip("dromic_rs")` if the companion native
extension is absent.
"""

from __future__ import annotations

import builtins
import contextvars
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import types
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from tests._exact_wgs84_oracle import exact_wgs84_rhumb_inverse, surface_error_m

import dromic
from dromic._constants import WGS84_RQ
from dromic._math import ang_diff

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
NPZ_PATH = FIXTURE_DIR / "rhumb_oracle.npz"
META_PATH = FIXTURE_DIR / "metadata.json"
RUST_CORE_SRC = ROOT / "rust" / "crates" / "dromic-core" / "src"

FloatArray = NDArray[np.float64]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_rust() -> Any:
    """Import `dromic_rs` or cleanly skip the test if the optional Rust extra is absent."""
    return pytest.importorskip("dromic_rs")


def _clean_env(**overrides: str | None) -> dict[str, str]:
    """Return a copy of `os.environ` with `DROMIC_BACKEND` cleared unless overridden."""
    env = os.environ.copy()
    env.pop("DROMIC_BACKEND", None)
    for key, val in overrides.items():
        if val is None:
            env.pop(key, None)
        else:
            env[key] = val
    return env


def _ang_err_max(a: Any, b: Any) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    fin = np.isfinite(aa) & np.isfinite(bb)
    if not np.any(fin):
        return 0.0
    return float(np.max(np.abs(ang_diff(aa[fin], bb[fin]))))


def _assert_inv_parity(
    got_az: FloatArray,
    got_s: FloatArray,
    ref_az: FloatArray,
    ref_s: FloatArray,
    *,
    max_s_m: float = 2.5e-8,
    max_az_deg: float = 1e-11,
    label: str = "",
) -> None:
    assert got_az.shape == ref_az.shape, f"{label}: azi shape mismatch"
    assert got_s.shape == ref_s.shape, f"{label}: s12 shape mismatch"
    assert got_az.dtype == np.float64 and got_s.dtype == np.float64
    assert np.array_equal(np.isnan(got_az), np.isnan(ref_az)), f"{label}: azi NaN mismatch"
    assert np.array_equal(np.isnan(got_s), np.isnan(ref_s)), f"{label}: s12 NaN mismatch"
    fin_az = np.isfinite(ref_az)
    if np.any(fin_az):
        assert np.all((got_az[fin_az] >= 0.0) & (got_az[fin_az] < 360.0)), f"{label}: azi range"
        z_az = got_az[fin_az] == 0.0
        if np.any(z_az):
            assert np.all(~np.signbit(got_az[fin_az][z_az])), f"{label}: negative zero azi"
        err_az = float(np.max(np.abs(ang_diff(got_az[fin_az], ref_az[fin_az]))))
        assert err_az <= max_az_deg, f"{label}: azi err {err_az:.3e} deg > {max_az_deg:.3e} deg"
    fin_s = np.isfinite(ref_s)
    if np.any(fin_s):
        z_s = got_s[fin_s] == 0.0
        if np.any(z_s):
            assert np.all(~np.signbit(got_s[fin_s][z_s])), f"{label}: negative zero s12"
        err_s = float(np.max(np.abs(got_s[fin_s] - ref_s[fin_s])))
        assert err_s <= max_s_m, f"{label}: s12 err {err_s:.3e} m > {max_s_m:.3e} m"


def _assert_dir_parity(
    got_la: FloatArray,
    got_lo: FloatArray,
    ref_la: FloatArray,
    ref_lo: FloatArray,
    *,
    max_pos_m: float = 3.0e-8,
    max_lat_deg: float = 1e-11,
    max_lon_deg: float = 1e-10,
    label: str = "",
) -> None:
    assert got_la.shape == ref_la.shape, f"{label}: lat2 shape mismatch"
    assert got_lo.shape == ref_lo.shape, f"{label}: lon2 shape mismatch"
    assert got_la.dtype == np.float64 and got_lo.dtype == np.float64
    assert np.array_equal(np.isnan(got_la), np.isnan(ref_la)), f"{label}: lat2 NaN mismatch"
    assert np.array_equal(np.isnan(got_lo), np.isnan(ref_lo)), f"{label}: lon2 NaN mismatch"
    fin_la = np.isfinite(ref_la)
    if np.any(fin_la):
        z_la = got_la[fin_la] == 0.0
        if np.any(z_la):
            assert np.all(~np.signbit(got_la[fin_la][z_la])), f"{label}: negative zero lat2"
        err_la = float(np.max(np.abs(got_la[fin_la] - ref_la[fin_la])))
        assert err_la <= max_lat_deg, f"{label}: lat2 err {err_la:.3e} deg > {max_lat_deg:.3e}"
    fin_lo = np.isfinite(ref_lo)
    if np.any(fin_lo):
        assert np.all((got_lo[fin_lo] >= -180.0) & (got_lo[fin_lo] < 180.0)), f"{label}: lon range"
        z_lo = got_lo[fin_lo] == 0.0
        if np.any(z_lo):
            assert np.all(~np.signbit(got_lo[fin_lo][z_lo])), f"{label}: negative zero lon2"
        err_lo = float(np.max(np.abs(ang_diff(got_lo[fin_lo], ref_lo[fin_lo]))))
        assert err_lo <= max_lon_deg, f"{label}: lon2 err {err_lo:.3e} deg > {max_lon_deg:.3e}"
    both = fin_la & fin_lo
    if np.any(both):
        pos_err = surface_error_m(got_la[both], got_lo[both], ref_la[both], ref_lo[both])
        worst = float(np.max(pos_err))
        assert worst <= max_pos_m, f"{label}: pos err {worst:.3e} m > {max_pos_m:.3e} m"


def _strip_rust_comments_and_strings(src: str) -> str:
    """Strip Rust line/nested-block comments, string literals, raw strings, and char literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        # Line comment
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # Nested block comment
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            out.append(" ")
            continue
        # Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
        raw_start = -1
        if ch == "r":
            raw_start = i + 1
        elif ch in ("b", "c") and i + 1 < n and src[i + 1] == "r":
            raw_start = i + 2
        if raw_start != -1:
            j = raw_start
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                hashes = j - raw_start
                closing = '"' + "#" * hashes
                end_idx = src.find(closing, j + 1)
                i = n if end_idx == -1 else end_idx + len(closing)
                out.append(" ")
                continue
        # Byte/C string literal or normal string literal
        if ch == '"' or (ch in ("b", "c") and i + 1 < n and src[i + 1] == '"'):
            i = i + 1 if ch == '"' else i + 2
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            out.append(" ")
            continue
        # Character literal (distinguishing from lifetimes like `'static` or `'a`)
        if ch == "'" and i + 1 < n:
            if src[i + 1] == "\\":
                j = i + 2
                while j < n and src[j] != "'" and src[j] != "\n":
                    j += 1
                if j < n and src[j] == "'":
                    i = j + 1
                    out.append(" ")
                    continue
            elif i + 2 < n and src[i + 2] == "'":
                i += 3
                out.append(" ")
                continue
        out.append(ch)
        i += 1
    return "".join(out)


class _StrictArrayMinimal:
    """Minimal Array API tensor verifying Rust backend never coerces foreign arrays."""

    class _XP:
        float32 = np.dtype(np.float32)
        float64 = np.dtype(np.float64)
        bool = np.dtype(np.bool_)
        pi = math.pi
        nan = math.nan
        inf = math.inf

        @staticmethod
        def _u(x: Any) -> Any:
            return x._a if isinstance(x, _StrictArrayMinimal) else x

        @classmethod
        def _w(cls, a: Any) -> _StrictArrayMinimal:
            return _StrictArrayMinimal(np.asarray(a))

        @classmethod
        def asarray(cls, obj: Any, *, dtype: Any = None, device: Any = None) -> _StrictArrayMinimal:
            return _StrictArrayMinimal(np.asarray(cls._u(obj), dtype=dtype))

        @classmethod
        def full_like(
            cls, x: _StrictArrayMinimal, fill_value: Any, *, dtype: Any = None
        ) -> _StrictArrayMinimal:
            return cls._w(np.full_like(x._a, fill_value, dtype=dtype))

        @classmethod
        def astype(
            cls, x: _StrictArrayMinimal, dtype: Any, *, copy: builtins.bool = True
        ) -> _StrictArrayMinimal:
            return _StrictArrayMinimal(x._a.astype(dtype, copy=copy))

        @classmethod
        def finfo(cls, dtype: Any) -> Any:
            return np.finfo(dtype)

        @classmethod
        def isdtype(cls, dtype: Any, kind: Any) -> builtins.bool:
            return builtins.bool(np.isdtype(dtype, kind))

        @classmethod
        def where(
            cls, c: _StrictArrayMinimal, x1: _StrictArrayMinimal, x2: _StrictArrayMinimal
        ) -> _StrictArrayMinimal:
            return cls._w(np.where(c._a, x1._a, x2._a))

        @classmethod
        def abs(cls, x: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.abs(x._a))

        @classmethod
        def sin(cls, x: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.sin(x._a))

        @classmethod
        def cos(cls, x: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.cos(x._a))

        @classmethod
        def tan(cls, x: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.tan(x._a))

        @classmethod
        def atan2(cls, y: _StrictArrayMinimal, x: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.arctan2(y._a, x._a))

        @classmethod
        def asinh(cls, x: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.arcsinh(x._a))

        @classmethod
        def sqrt(cls, x: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.sqrt(x._a))

        @classmethod
        def round(cls, x: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.round(x._a))

        @classmethod
        def remainder(cls, x1: _StrictArrayMinimal, x2: Any) -> _StrictArrayMinimal:
            return cls._w(np.remainder(x1._a, cls._u(x2)))

        @classmethod
        def copysign(cls, x1: _StrictArrayMinimal, x2: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.copysign(x1._a, x2._a))

        @classmethod
        def isfinite(cls, x: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.isfinite(x._a))

        @classmethod
        def isinf(cls, x: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.isinf(x._a))

        @classmethod
        def isnan(cls, x: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.isnan(x._a))

        @classmethod
        def maximum(cls, x1: _StrictArrayMinimal, x2: _StrictArrayMinimal) -> _StrictArrayMinimal:
            return cls._w(np.maximum(x1._a, x2._a))

    def __init__(self, a: np.ndarray[Any, Any]) -> None:
        self._a = np.asarray(a)

    def __array_namespace__(self, api_version: str | None = None) -> type[_StrictArrayMinimal._XP]:
        return _StrictArrayMinimal._XP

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
        return "strict-rust-bypass"

    def to_numpy(self) -> np.ndarray[Any, Any]:
        return self._a.copy()

    def _b(self, o: Any, fn: Any) -> _StrictArrayMinimal:
        return _StrictArrayMinimal(
            np.asarray(fn(self._a, o._a if isinstance(o, _StrictArrayMinimal) else o))
        )

    def _rb(self, o: Any, fn: Any) -> _StrictArrayMinimal:
        return _StrictArrayMinimal(
            np.asarray(fn(o._a if isinstance(o, _StrictArrayMinimal) else o, self._a))
        )

    def __add__(self, o: Any) -> _StrictArrayMinimal:
        return self._b(o, np.add)

    def __radd__(self, o: Any) -> _StrictArrayMinimal:
        return self._rb(o, np.add)

    def __sub__(self, o: Any) -> _StrictArrayMinimal:
        return self._b(o, np.subtract)

    def __rsub__(self, o: Any) -> _StrictArrayMinimal:
        return self._rb(o, np.subtract)

    def __mul__(self, o: Any) -> _StrictArrayMinimal:
        return self._b(o, np.multiply)

    def __rmul__(self, o: Any) -> _StrictArrayMinimal:
        return self._rb(o, np.multiply)

    def __truediv__(self, o: Any) -> _StrictArrayMinimal:
        return self._b(o, np.true_divide)

    def __rtruediv__(self, o: Any) -> _StrictArrayMinimal:
        return self._rb(o, np.true_divide)

    def __neg__(self) -> _StrictArrayMinimal:
        return _StrictArrayMinimal(np.negative(self._a))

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

    def __and__(self, o: Any) -> _StrictArrayMinimal:
        return self._b(o, np.logical_and)

    def __or__(self, o: Any) -> _StrictArrayMinimal:
        return self._b(o, np.logical_or)

    def __invert__(self) -> _StrictArrayMinimal:
        return _StrictArrayMinimal(np.logical_not(self._a))


# ---------------------------------------------------------------------------
# 1. Unconditional IA, Lazy-Import Isolation, DROMIC_BACKEND & Safe-Rust Audit
# ---------------------------------------------------------------------------


def test_default_import_lazy_isolation_and_invalid_env_var() -> None:
    """Default import auto-activates Rust if installed; never eagerly imports numba/pyproj."""
    # 1a. Unset and empty DROMIC_BACKEND without dromic_rs (with pyproj installed if available)
    code_no_rs = (
        "import importlib.util, sys\n"
        "sys.modules['dromic_rs'] = None\n"
        "has_pp = importlib.util.find_spec('pyproj') is not None\n"
        "import dromic\n"
        "assert dromic.get_rhumb_backend() == 'numpy'\n"
        "assert dromic.get_geodesic_backend() == ('pyproj' if has_pp else 'numpy')\n"
        "assert dromic.get_backend() == 'numpy'\n"
        "assert not ({'numba', 'pyproj', 'pygeodesy', 'pytest'} & set(sys.modules))\n"
        "dromic.rhumb_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "dromic.MARS.rhumb_direct(0.0, 0.0, 45.0, 1000.0)\n"
        "dromic.RhumbPointTable([0.0, 1.0], [0.0, 1.0]).distance_edges([0], [1])\n"
        "assert not ({'numba', 'pyproj'} & set(sys.modules))\n"
    )
    for extra_env in ({}, {"DROMIC_BACKEND": ""}, {"DROMIC_BACKEND": "   "}):
        proc = subprocess.run(
            [sys.executable, "-c", code_no_rs],
            env=_clean_env(**extra_env),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Pure-Python default failed ({extra_env}):\n{proc.stderr}"

    # 1b. Unset DROMIC_BACKEND without dromic_rs AND without pyproj -> (numpy, numpy)
    code_no_rs_no_pp = (
        "import sys\n"
        "sys.modules['dromic_rs'] = None\n"
        "sys.modules['pyproj'] = None\n"
        "import dromic\n"
        "assert dromic.get_rhumb_backend() == 'numpy'\n"
        "assert dromic.get_geodesic_backend() == 'numpy'\n"
        "assert dromic.get_backend() == 'numpy'\n"
        "dromic.geodesic_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "assert 'numba' not in sys.modules\n"
    )
    proc_nopp = subprocess.run(
        [sys.executable, "-c", code_no_rs_no_pp],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_nopp.returncode == 0, f"Zero-pyproj default failed:\n{proc_nopp.stderr}"

    # 2. Unset and empty DROMIC_BACKEND with host environment: auto-Rust when dromic_rs installed
    code_default_host = (
        "import importlib.util, sys, dromic\n"
        "has_rs = importlib.util.find_spec('dromic_rs') is not None\n"
        "has_pp = importlib.util.find_spec('pyproj') is not None\n"
        "assert dromic.get_rhumb_backend() == ('rust' if has_rs else 'numpy')\n"
        "assert dromic.get_geodesic_backend() == ("
        "'rust' if has_rs else ('pyproj' if has_pp else 'numpy'))\n"
        "assert dromic.get_backend() == ('rust' if has_rs else 'numpy')\n"
        "assert not ({'numba', 'pyproj', 'pygeodesy', 'pytest'} & set(sys.modules))\n"
        "dromic.rhumb_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "dromic.MARS.rhumb_direct(0.0, 0.0, 45.0, 1000.0)\n"
        "dromic.RhumbPointTable([0.0, 1.0], [0.0, 1.0]).distance_edges([0], [1])\n"
        "if has_rs:\n"
        "    dromic.geodesic_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "assert not ({'numba', 'pyproj'} & set(sys.modules))\n"
    )
    for extra_env in ({}, {"DROMIC_BACKEND": ""}):
        proc_def = subprocess.run(
            [sys.executable, "-c", code_default_host],
            env=_clean_env(**extra_env),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_def.returncode == 0, (
            f"Host default isolation failed ({extra_env}):\n{proc_def.stderr}"
        )

    # 3. Explicit DROMIC_BACKEND=numpy forces pure-NumPy (numpy, numpy) with zero optional imports
    code_force_np = (
        "import sys, dromic\n"
        "assert dromic.get_rhumb_backend() == 'numpy'\n"
        "assert dromic.get_geodesic_backend() == 'numpy'\n"
        "assert dromic.get_backend() == 'numpy'\n"
        "assert not ({'dromic_rs', 'numba', 'pyproj', 'pygeodesy', 'pytest'} & set(sys.modules))\n"
        "dromic.rhumb_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "dromic.geodesic_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "assert not ({'dromic_rs', 'numba', 'pyproj'} & set(sys.modules))\n"
    )
    proc_np = subprocess.run(
        [sys.executable, "-c", code_force_np],
        env=_clean_env(DROMIC_BACKEND="numpy"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_np.returncode == 0, f"DROMIC_BACKEND=numpy isolation failed:\n{proc_np.stderr}"

    # 4. ABI-mismatched dromic_rs on default import warns and falls back cleanly;
    #    explicit set_backend('rust') still raises ImportError
    code_bad_abi = (
        "import importlib.util, sys, types, warnings\n"
        "has_pp = importlib.util.find_spec('pyproj') is not None\n"
        "fake = types.ModuleType('dromic_rs')\n"
        "fake.__abi_version__ = 999\n"
        "sys.modules['dromic_rs'] = fake\n"
        "with warnings.catch_warnings(record=True) as rec:\n"
        "    warnings.simplefilter('always')\n"
        "    import dromic\n"
        "assert len(rec) == 1 and issubclass(rec[0].category, UserWarning), rec\n"
        "msg = str(rec[0].message)\n"
        "assert 'ABI' in msg and 'dromic[rust]' in msg, msg\n"
        "assert dromic.get_rhumb_backend() == 'numpy'\n"
        "assert dromic.get_geodesic_backend() == ('pyproj' if has_pp else 'numpy')\n"
        "try:\n"
        "    dromic.set_backend('rust')\n"
        "except ImportError as exc:\n"
        "    assert 'ABI' in str(exc) and 'dromic[rust]' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('Expected ImportError for set_backend(rust) with bad ABI')\n"
    )
    proc_abi = subprocess.run(
        [sys.executable, "-c", code_bad_abi],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_abi.returncode == 0, f"ABI fallback warning check failed:\n{proc_abi.stderr}"

    # 5. Invalid DROMIC_BACKEND=bogus must fail loudly with ValueError on import
    code_bogus = (
        "try:\n"
        "    import dromic\n"
        "except ValueError as exc:\n"
        "    assert 'bogus' in str(exc) or 'Unsupported' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('DROMIC_BACKEND=bogus did not raise ValueError')\n"
    )
    proc_bogus = subprocess.run(
        [sys.executable, "-c", code_bogus],
        env=_clean_env(DROMIC_BACKEND="bogus"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bogus.returncode == 0, f"DROMIC_BACKEND=bogus check failed:\n{proc_bogus.stderr}"

    # 6. Missing dromic_rs raises actionable ImportError mentioning `dromic[rust]`
    code_missing = (
        "import sys\n"
        "sys.modules['dromic_rs'] = None\n"
        "import dromic\n"
        "for fn in (\n"
        "    lambda: dromic.set_rhumb_backend('rust'),\n"
        "    lambda: dromic.set_geodesic_backend('rust'),\n"
        "    lambda: dromic.set_backend('rust'),\n"
        "):\n"
        "    try:\n"
        "        fn()\n"
        "    except ImportError as exc:\n"
        "        assert 'dromic[rust]' in str(exc), str(exc)\n"
        "    else:\n"
        "        raise AssertionError('Expected ImportError when dromic_rs is unavailable')\n"
        "try:\n"
        "    import dromic.rust\n"
        "except ImportError as exc:\n"
        "    assert 'dromic[rust]' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('Expected ImportError importing dromic.rust without dromic_rs')\n"
    )
    proc_miss = subprocess.run(
        [sys.executable, "-c", code_missing],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_miss.returncode == 0, f"Missing dromic_rs check failed:\n{proc_miss.stderr}"


def test_dromic_core_no_unsafe_outside_simd() -> None:
    """`dromic-core` enforces `#![deny(unsafe_code)]` with zero `unsafe` outside `src/simd/`."""
    if not RUST_CORE_SRC.is_dir():
        pytest.skip("rust/crates/dromic-core/src not present in installed distribution")

    lib_rs = RUST_CORE_SRC / "lib.rs"
    assert lib_rs.is_file(), f"Missing {lib_rs}"
    lib_stripped = _strip_rust_comments_and_strings(lib_rs.read_text(encoding="utf-8"))
    assert re.search(r"#!\[\s*deny\s*\(\s*unsafe_code\s*\)\s*\]", lib_stripped), (
        "rust/crates/dromic-core/src/lib.rs must enforce #![deny(unsafe_code)]"
    )

    simd_dir = (RUST_CORE_SRC / "simd").resolve()
    safe_simd_files = {
        (simd_dir / "math.rs").resolve(),
        (simd_dir / "arch" / "scalar.rs").resolve(),
    }

    rs_files = sorted(RUST_CORE_SRC.rglob("*.rs"))
    assert rs_files, "No Rust source files found under rust/crates/dromic-core/src"

    offenders: list[str] = []
    for path in rs_files:
        resolved = path.resolve()
        in_simd = simd_dir in resolved.parents
        if in_simd and resolved not in safe_simd_files:
            continue
        stripped = _strip_rust_comments_and_strings(path.read_text(encoding="utf-8"))
        # Strip the crate-level `#![deny(unsafe_code)]` attribute before checking for `unsafe`
        stripped_no_deny = re.sub(r"#!\[\s*deny\s*\(\s*unsafe_code\s*\)\s*\]", "", stripped)
        if re.search(r"\bunsafe\b", stripped_no_deny) or re.search(
            r"allow\s*\([^)]*unsafe_code", stripped_no_deny
        ):
            offenders.append(str(path.relative_to(ROOT)))

    assert not offenders, f"Forbidden unsafe code outside dromic-core/src/simd/: {offenders}"


# ---------------------------------------------------------------------------
# 2. 1.2M Stratified WGS84 Oracle + PyGeodesy (1,014) & 60-Digit Decimal (100)
# ---------------------------------------------------------------------------


def test_rust_committed_pygeodesy_and_60digit_decimal_fixtures() -> None:
    """Rust backend matches 1,014 PyGeodesy + 100 60-digit Decimal fixtures to nanometer level."""
    _require_rust()
    assert NPZ_PATH.exists(), "Missing tests/fixtures/rhumb_oracle.npz"
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(NPZ_PATH.read_bytes()).hexdigest()
    assert actual_sha == meta["npz_sha256"], "Fixture SHA-256 mismatch"

    data = np.load(NPZ_PATH)
    pyg_lat1: FloatArray = data["pyg_lat1"]
    pyg_lon1: FloatArray = data["pyg_lon1"]
    pyg_lat2: FloatArray = data["pyg_lat2"]
    pyg_lon2: FloatArray = data["pyg_lon2"]
    pyg_azi: FloatArray = data["pyg_azi"]
    pyg_s12: FloatArray = data["pyg_s12"]
    pyg_dir_lat2: FloatArray = data["pyg_dir_lat2"]
    pyg_dir_lon2: FloatArray = data["pyg_dir_lon2"]
    assert pyg_lat1.shape == (1014,)

    dec_lat1: FloatArray = data["dec_lat1"]
    dec_lon1: FloatArray = data["dec_lon1"]
    dec_lat2: FloatArray = data["dec_lat2"]
    dec_lon2: FloatArray = data["dec_lon2"]
    dec_azi: FloatArray = data["dec_azi"]
    dec_s12: FloatArray = data["dec_s12"]
    dec_dir_lat2: FloatArray = data["dec_dir_lat2"]
    dec_dir_lon2: FloatArray = data["dec_dir_lon2"]
    assert dec_lat1.shape == (100,)

    non_pole = (np.abs(pyg_lat1) < 90.0) & (np.abs(pyg_lat2) < 90.0)
    ex_azi, ex_s12 = exact_wgs84_rhumb_inverse(
        pyg_lat1[non_pole], pyg_lon1[non_pole], pyg_lat2[non_pole], pyg_lon2[non_pole]
    )

    results_1t: tuple[FloatArray, ...] | None = None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for use_par in (False, True):
            with dromic.rhumb_backend("rust", parallel=use_par, parallel_threshold=64):
                # 1. 1,014 PyGeodesy fixtures
                azi, s12 = dromic.rhumb_inverse(pyg_lat1, pyg_lon1, pyg_lat2, pyg_lon2)
                dist = dromic.rhumb_distance(pyg_lat1, pyg_lon1, pyg_lat2, pyg_lon2)
                az_only = dromic.rhumb_azimuth(pyg_lat1, pyg_lon1, pyg_lat2, pyg_lon2)
                np.testing.assert_array_equal(dist, s12)
                np.testing.assert_array_equal(az_only, azi)

                s_err = np.abs(s12 - pyg_s12)
                non_zero = pyg_s12 > 0.0
                az_err = np.abs(ang_diff(azi[non_zero], pyg_azi[non_zero]))
                assert float(np.percentile(s_err, 95.0)) <= 1e-8
                assert float(np.max(s_err)) <= 2.5e-8
                long_legs = pyg_s12 >= 100.0
                assert float(np.max(np.abs(ang_diff(azi[long_legs], pyg_azi[long_legs])))) <= 1e-9
                assert float(np.max(az_err)) <= 5e-9
                # On all non-pole legs (including ~16 m legs), match exact Gauss-Legendre oracle
                assert float(np.max(np.abs(s12[non_pole] - ex_s12))) <= 2.5e-8
                assert float(np.max(np.abs(ang_diff(azi[non_pole], ex_azi)))) <= 1e-11

                d_lat2, d_lon2 = dromic.rhumb_direct(
                    pyg_lat1[non_pole], pyg_lon1[non_pole], pyg_azi[non_pole], pyg_s12[non_pole]
                )
                dir_err = surface_error_m(
                    d_lat2, d_lon2, pyg_dir_lat2[non_pole], pyg_dir_lon2[non_pole]
                )
                assert float(np.percentile(dir_err, 95.0)) <= 1e-8
                assert float(np.max(dir_err)) <= 2.5e-8

                # 2. 100 ultra-near-polar 60-digit Decimal fixtures (89.95 < |lat| < 90.0)
                azi_np, s12_np = dromic.rhumb_inverse(dec_lat1, dec_lon1, dec_lat2, dec_lon2)
                assert float(np.max(np.abs(s12_np - dec_s12))) <= 1e-8
                assert float(np.max(np.abs(ang_diff(azi_np, dec_azi)))) <= 1e-9

                dlat_np, dlon_np = dromic.rhumb_direct(dec_lat1, dec_lon1, dec_azi, dec_s12)
                dir_np_err = surface_error_m(dlat_np, dlon_np, dec_dir_lat2, dec_dir_lon2)
                assert float(np.max(dir_np_err)) <= 1e-8

                # Scalar parity on near-polar fixtures
                for idx in (0, 25, 50, 75, 99):
                    sc_az, sc_s = dromic.rhumb_inverse_scalar(
                        float(dec_lat1[idx]),
                        float(dec_lon1[idx]),
                        float(dec_lat2[idx]),
                        float(dec_lon2[idx]),
                    )
                    assert type(sc_az) is float and type(sc_s) is float
                    assert abs(sc_s - float(dec_s12[idx])) <= 1e-8
                    assert abs(math.remainder(sc_az - float(dec_azi[idx]), 360.0)) <= 1e-9
                    assert (
                        dromic.rhumb_distance_scalar(
                            float(dec_lat1[idx]),
                            float(dec_lon1[idx]),
                            float(dec_lat2[idx]),
                            float(dec_lon2[idx]),
                        )
                        == sc_s
                    )
                    assert (
                        dromic.rhumb_azimuth_scalar(
                            float(dec_lat1[idx]),
                            float(dec_lon1[idx]),
                            float(dec_lat2[idx]),
                            float(dec_lon2[idx]),
                        )
                        == sc_az
                    )
                    sc_la, sc_lo = dromic.rhumb_direct_scalar(
                        float(dec_lat1[idx]),
                        float(dec_lon1[idx]),
                        float(dec_azi[idx]),
                        float(dec_s12[idx]),
                    )
                    assert type(sc_la) is float and type(sc_lo) is float
                    err_sc = float(
                        surface_error_m(
                            np.array([sc_la]),
                            np.array([sc_lo]),
                            np.array([float(dec_dir_lat2[idx])]),
                            np.array([float(dec_dir_lon2[idx])]),
                        )[0]
                    )
                    assert err_sc <= 1e-8

                cur = (azi, s12, d_lat2, d_lon2, azi_np, s12_np, dlat_np, dlon_np)
                if results_1t is None:
                    results_1t = cur
                else:
                    for got, ref in zip(cur, results_1t, strict=True):
                        np.testing.assert_array_equal(got, ref)


def test_rust_scale_1_2m_stratified_vs_exact_oracle_1t_and_mt() -> None:
    """1,200,000 stratified WGS84 pairs vs Gauss-Legendre oracle under Rust 1T & MT."""
    _require_rust()
    rng = np.random.default_rng(20260405)

    # 1. Global uniform: 300,000
    n_u = 300_000
    la1_u = np.rad2deg(np.arcsin(rng.uniform(-0.999999, 0.999999, n_u)))
    lo1_u = rng.uniform(-180.0, 180.0, n_u)
    la2_u = np.rad2deg(np.arcsin(rng.uniform(-0.999999, 0.999999, n_u)))
    lo2_u = rng.uniform(-180.0, 180.0, n_u)

    # 2. Near-zonal (including exact zonal dlat == 0 and tiny 1e-15..1e-4 deg): 250,000
    n_z = 250_000
    la1_z = rng.uniform(-85.0, 85.0, n_z)
    z_sign = rng.choice([-1.0, 0.0, 1.0], n_z, p=[0.4, 0.2, 0.4])
    dlat_z = z_sign * 10.0 ** rng.uniform(-15.0, -4.0, n_z)
    la2_z = np.clip(la1_z + dlat_z, -89.9, 89.9)
    lo1_z = rng.uniform(-180.0, 180.0, n_z)
    lo2_z = rng.uniform(-180.0, 180.0, n_z)

    # 3. High-latitude & ultra-near-polar (90 - |lat| in [1e-10, 1.0] deg): 250,000
    n_p = 250_000
    sign_p = rng.choice([-1.0, 1.0], n_p)
    la1_p = sign_p * (90.0 - 10.0 ** rng.uniform(-10.0, 0.0, n_p))
    la2_p = sign_p * (90.0 - 10.0 ** rng.uniform(-10.0, 0.0, n_p))
    lo1_p = rng.uniform(-180.0, 180.0, n_p)
    lo2_p = rng.uniform(-180.0, 180.0, n_p)

    # 4. Short tactical legs (1e-3 to 100 m): 150,000
    n_s = 150_000
    la1_s = rng.uniform(-80.0, 80.0, n_s)
    lo1_s = rng.uniform(-180.0, 180.0, n_s)
    la2_s = la1_s + rng.uniform(-1e-3, 1e-3, n_s)
    lo2_s = lo1_s + rng.uniform(-1e-3, 1e-3, n_s)

    # 5. Antimeridian crossings + multi-revolution wrap offsets: 150,000
    n_a = 150_000
    la1_a = rng.uniform(-80.0, 80.0, n_a)
    la2_a = rng.uniform(-80.0, 80.0, n_a)
    lo1_a = 180.0 - rng.uniform(1e-8, 5.0, n_a) + 360.0 * rng.integers(-2, 3, n_a)
    lo2_a = -180.0 + rng.uniform(1e-8, 5.0, n_a) + 360.0 * rng.integers(-2, 3, n_a)

    # 6. Trans-oceanic / near-antipodal longitude differences (170..179.999 deg): 100,000
    n_t = 100_000
    la1_t = rng.uniform(-75.0, 75.0, n_t)
    la2_t = rng.uniform(-75.0, 75.0, n_t)
    lo1_t = rng.uniform(-180.0, 180.0, n_t)
    lo2_t = lo1_t + rng.choice([-1.0, 1.0], n_t) * rng.uniform(170.0, 179.999, n_t)

    lat1 = np.concatenate([la1_u, la1_z, la1_p, la1_s, la1_a, la1_t])
    lon1 = np.concatenate([lo1_u, lo1_z, lo1_p, lo1_s, lo1_a, lo1_t])
    lat2 = np.concatenate([la2_u, la2_z, la2_p, la2_s, la2_a, la2_t])
    lon2 = np.concatenate([lo2_u, lo2_z, lo2_p, lo2_s, lo2_a, lo2_t])
    assert lat1.shape == (1_200_000,)

    ref_azi, ref_s12 = exact_wgs84_rhumb_inverse(lat1, lon1, lat2, lon2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with dromic.rhumb_backend("rust", parallel=False):
            azi_1t, s12_1t = dromic.rhumb_inverse(lat1, lon1, lat2, lon2)
            dist_1t = dromic.rhumb_distance(lat1, lon1, lat2, lon2)
            az_only_1t = dromic.rhumb_azimuth(lat1, lon1, lat2, lon2)
            dir_la_1t, dir_lo_1t = dromic.rhumb_direct(lat1, lon1, ref_azi, ref_s12)

        with dromic.rhumb_backend("rust", parallel=True, parallel_threshold=512):
            azi_mt, s12_mt = dromic.rhumb_inverse(lat1, lon1, lat2, lon2)
            dist_mt = dromic.rhumb_distance(lat1, lon1, lat2, lon2)
            az_only_mt = dromic.rhumb_azimuth(lat1, lon1, lat2, lon2)
            dir_la_mt, dir_lo_mt = dromic.rhumb_direct(lat1, lon1, ref_azi, ref_s12)

    # 1T == MT bit-exact (0 ULP) determinism on identical host ISA
    np.testing.assert_array_equal(azi_1t, azi_mt)
    np.testing.assert_array_equal(s12_1t, s12_mt)
    np.testing.assert_array_equal(dist_1t, dist_mt)
    np.testing.assert_array_equal(dist_1t, s12_1t)
    np.testing.assert_array_equal(az_only_1t, az_only_mt)
    np.testing.assert_array_equal(az_only_1t, azi_1t)
    np.testing.assert_array_equal(dir_la_1t, dir_la_mt)
    np.testing.assert_array_equal(dir_lo_1t, dir_lo_mt)

    # Inverse accuracy gates
    assert np.all(np.isfinite(azi_mt)) and np.all(np.isfinite(s12_mt))
    assert np.all((azi_mt >= 0.0) & (azi_mt < 360.0))
    s_err = np.abs(s12_mt - ref_s12)
    az_err = np.abs(ang_diff(azi_mt, ref_azi))
    assert float(np.percentile(s_err, 99.0)) <= 1e-8, (
        f"p99 s12 error {float(np.percentile(s_err, 99.0)):.3e} m > 10 nanometers"
    )
    assert float(np.percentile(s_err, 99.9)) <= 1.5e-8, (
        f"p99.9 s12 error {float(np.percentile(s_err, 99.9)):.3e} m > 15 nanometers"
    )
    assert float(np.max(s_err)) <= 2.5e-8, (
        f"max s12 error {float(np.max(s_err)):.3e} m > 25 nanometers"
    )
    assert float(np.max(az_err)) <= 1e-9, (
        f"max azi error {float(np.max(az_err)):.3e} deg > 1e-9 deg"
    )

    # Direct accuracy gates (<= 30 nanometers max)
    assert np.all(np.isfinite(dir_la_mt)) and np.all(np.isfinite(dir_lo_mt))
    assert np.all((dir_lo_mt >= -180.0) & (dir_lo_mt < 180.0))
    pos_err = surface_error_m(dir_la_mt, dir_lo_mt, lat2, lon2)
    assert float(np.percentile(pos_err, 95.0)) <= 1e-8, (
        f"p95 direct pos error {float(np.percentile(pos_err, 95.0)):.3e} m > 10 nanometers"
    )
    assert float(np.percentile(pos_err, 99.0)) <= 1.5e-8, (
        f"p99 direct pos error {float(np.percentile(pos_err, 99.0)):.3e} m > 15 nanometers"
    )
    assert float(np.max(pos_err)) <= 3.0e-8, (
        f"max direct pos error {float(np.max(pos_err)):.3e} m > 30 nanometers"
    )


# ---------------------------------------------------------------------------
# 3. Adversarial Numerical, Edge-Case, SIMD Lane-Independence & [0, 360) Grids
# ---------------------------------------------------------------------------


def test_rust_adversarial_edge_cases_poles_1e308_1e300_nan_empty() -> None:
    """Poles, ultra-near-polar, equator, antimeridian, ±1e308, 1e300 wrap, NaN/Inf, n==0."""
    _require_rust()
    quarter_meridian = 0.5 * math.pi * WGS84_RQ

    # 1. Exhaustive edge-case inverse matrix (scalar + batch vs pure NumPy)
    inv_cases = [
        (90.0, 0.0, -90.0, 45.0),  # pole to pole
        (90.0, 10.0, 90.0, 90.0),  # coincident north pole
        (-90.0, -170.0, -90.0, 170.0),  # coincident south pole
        (45.0, 10.0, 90.0, -40.0),  # mid-lat to north pole
        (-45.0, 10.0, -90.0, 120.0),  # mid-lat to south pole
        (90.0 - 1e-10, 0.0, 90.0 - 1e-10, 90.0),  # ultra-near-polar zonal
        (-90.0 + 1e-10, 179.9, -90.0 + 1e-10, -179.9),  # ultra-near-polar antimeridian
        (0.0, 0.0, 0.0, 10.0),  # exact equator
        (0.0, 179.5, 0.0, -179.5),  # equator antimeridian
        (10.0, -75.0, 40.0, -75.0),  # exact meridian north
        (40.0, -75.0, 10.0, -75.0),  # exact meridian south
        (-0.0, -0.0, -0.0, -0.0),  # negative zero coincident
        (0.0, 180.0, 0.0, -180.0),  # antimeridian coincident
        (30.0, 179.9999, 30.0, -179.9999),  # antimeridian zonal
        (10.0, 1e308, 20.0, -1e308),  # extreme ±1e308 longitudes
        (10.0, -1e308, 20.0, 1e308),
        (10.0, 1e308, 10.0, 1e308),
        (10.0, 540.0, 20.0, -540.0),
        (0.0, 0.0, 2.225073858507e-311, 1.0),  # subnormal lat2
        (95.0, 0.0, 10.0, 10.0),  # |lat| > 90
        (-90.0001, 0.0, 10.0, 10.0),
        (math.nan, 0.0, 10.0, 10.0),
        (10.0, math.inf, 20.0, 10.0),
        (10.0, 0.0, 20.0, -math.inf),
    ]
    a1 = np.array([c[0] for c in inv_cases], dtype=np.float64)
    o1 = np.array([c[1] for c in inv_cases], dtype=np.float64)
    a2 = np.array([c[2] for c in inv_cases], dtype=np.float64)
    o2 = np.array([c[3] for c in inv_cases], dtype=np.float64)

    with dromic.rhumb_backend("numpy"):
        np_az, np_s = dromic.rhumb_inverse(a1, o1, a2, o2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for use_par in (False, True):
            with dromic.rhumb_backend("rust", parallel=use_par, parallel_threshold=4):
                rs_az, rs_s = dromic.rhumb_inverse(a1, o1, a2, o2)
                rs_d = dromic.rhumb_distance(a1, o1, a2, o2)
                rs_a = dromic.rhumb_azimuth(a1, o1, a2, o2)
                np.testing.assert_array_equal(rs_d, rs_s)
                np.testing.assert_array_equal(rs_a, rs_az)
                _assert_inv_parity(rs_az, rs_s, np_az, np_s, label=f"edge_inv_par={use_par}")

                # Scalar parity on every edge case + canonical +0.0 check
                for idx, (la1, lo1, la2, lo2) in enumerate(inv_cases):
                    sc_az, sc_s = dromic.rhumb_inverse_scalar(la1, lo1, la2, lo2)
                    assert type(sc_az) is float and type(sc_s) is float
                    if math.isnan(float(np_s[idx])):
                        assert math.isnan(sc_az) and math.isnan(sc_s)
                    else:
                        assert abs(sc_s - float(np_s[idx])) <= 2.5e-8
                        assert abs(math.remainder(sc_az - float(np_az[idx]), 360.0)) <= 1e-11
                        if sc_s == 0.0:
                            assert math.copysign(1.0, sc_s) == 1.0
                        if sc_az == 0.0:
                            assert math.copysign(1.0, sc_az) == 1.0

    # 2. Short ~16 m tactical legs across latitudes 0, 45, 85, 89.9 deg vs exact oracle
    t_lat1 = np.array([0.0, 45.0, -45.0, 85.0, 89.9], dtype=np.float64)
    t_lon1 = np.array([10.0, -76.0, 179.99995, 25.0, -120.0], dtype=np.float64)
    t_lat2 = t_lat1 + np.array([1e-4, -1e-4, 1e-4, 1e-4, 5e-5], dtype=np.float64)
    t_lon2 = t_lon1 + np.array([1e-4, 1.5e-4, 1.5e-4, 1e-3, 1e-2], dtype=np.float64)
    ex_t_az, ex_t_s = exact_wgs84_rhumb_inverse(t_lat1, t_lon1, t_lat2, t_lon2)
    with dromic.rhumb_backend("rust"):
        r_t_az, r_t_s = dromic.rhumb_inverse(t_lat1, t_lon1, t_lat2, t_lon2)
        _assert_inv_parity(r_t_az, r_t_s, ex_t_az, ex_t_s, max_s_m=1e-9, max_az_deg=1e-11)
        r_dla, r_dlo = dromic.rhumb_direct(t_lat1, t_lon1, r_t_az, r_t_s)
        _assert_dir_parity(r_dla, r_dlo, t_lat2, t_lon2, max_pos_m=1e-9)

    # 3. Direct pole landing, polar starts, pole overshoot, and ±1e308 / s12=1e300 wraps
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with dromic.rhumb_backend("rust"):
            # Overshoot -> (NaN, NaN)
            for args in (
                (80.0, 10.0, 0.0, 2_000_000.0),
                (-80.0, 10.0, 180.0, 2_000_000.0),
                (85.0, 0.0, 45.0, 1_500_000.0),
                (-85.0, 0.0, 0.0, -1_000_000.0),
                (90.0, 25.0, 0.0, 10.0),
            ):
                ov_la, ov_lo = dromic.rhumb_direct(*args)
                assert math.isnan(ov_la) and math.isnan(ov_lo)

            # Exact meridian landing on poles
            az_p, s_p = dromic.rhumb_inverse(45.0, 10.0, 90.0, 10.0)
            la_p, lo_p = dromic.rhumb_direct(45.0, 10.0, az_p, s_p)
            assert la_p == 90.0 and lo_p == 10.0
            la_sp, lo_sp = dromic.rhumb_direct(0.0, -120.0, 180.0, quarter_meridian)
            assert la_sp == -90.0 and lo_sp == -120.0

            # Oblique landing on North Pole -> (90.0, NaN)
            la_ob, lo_ob = dromic.rhumb_direct(
                0.0, 0.0, 60.0, quarter_meridian / math.cos(math.radians(60.0))
            )
            assert la_ob == 90.0 and math.isnan(lo_ob)

            # Starting at North Pole
            assert dromic.rhumb_direct(90.0, 25.0, 135.0, 0.0) == (90.0, 25.0)
            la_ms, lo_ms = dromic.rhumb_direct(90.0, 25.0, 180.0, quarter_meridian)
            assert abs(la_ms) < 1e-13 and lo_ms == 25.0
            la_os, lo_os = dromic.rhumb_direct(90.0, 25.0, 135.0, 1_000_000.0)
            assert 0.0 < la_os < 90.0 and math.isnan(lo_os)
            la_es, lo_es = dromic.rhumb_direct(90.0, 25.0, 90.0, 1000.0)
            assert la_es == 90.0 and math.isnan(lo_es)

            # Canonical -0.0 direct
            la_z, lo_z = dromic.rhumb_direct(-0.0, -0.0, 90.0, 0.0)
            assert math.copysign(1.0, la_z) == 1.0 and math.copysign(1.0, lo_z) == 1.0

            # Huge s12 = 1e300 sphere & ellipsoid direct wrap!
            # FAI_SPHERE: (30, 10, 90, 1e300) -> (30.0, -174.0) exact!
            sp_la, sp_lo = dromic.FAI_SPHERE.rhumb_direct(30.0, 10.0, 90.0, 1e300)
            assert sp_la == 30.0 and abs(sp_lo - (-174.0)) < 1e-12
            sp_la_a, sp_lo_a = dromic.FAI_SPHERE.rhumb_direct(
                np.array([30.0, 30.0]),
                np.array([10.0, 10.0]),
                np.array([90.0, 90.0]),
                np.array([1e300, 1e300]),
            )
            np.testing.assert_allclose(sp_la_a, [30.0, 30.0], rtol=0.0, atol=1e-14)
            np.testing.assert_allclose(sp_lo_a, [-174.0, -174.0], rtol=0.0, atol=1e-12)

            # WGS84 & MARS & GRS80 at s12 = 1e300 match NumPy scalar & array
            for ell in (dromic.WGS84, dromic.GRS80, dromic.MARS, dromic.MOON):
                with dromic.rhumb_backend("numpy"):
                    ref_la, ref_lo = ell.rhumb_direct_scalar(30.0, 10.0, 90.0, 1e300)
                got_la, got_lo = ell.rhumb_direct_scalar(30.0, 10.0, 90.0, 1e300)
                assert abs(got_la - ref_la) < 1e-14
                assert abs(math.remainder(got_lo - ref_lo, 360.0)) < 1e-12
                got_la_v, got_lo_v = ell.rhumb_direct(
                    np.array([30.0]), np.array([10.0]), np.array([90.0]), np.array([1e300])
                )
                assert abs(float(got_la_v[0]) - ref_la) < 1e-14
                assert abs(math.remainder(float(got_lo_v[0]) - ref_lo, 360.0)) < 1e-12

            # Direct extreme ±1e308 longitudes & odd ±180/±540 multiples
            ext_lons = np.array(
                [0.001, 1e12, 1e16, 1e20, 1e308, -1e308, 180.0, -180.0, 540.0, -540.0, -0.0],
                dtype=np.float64,
            )
            with dromic.rhumb_backend("numpy"):
                np_ela, np_elo = dromic.rhumb_direct(
                    np.full_like(ext_lons, 10.0),
                    ext_lons,
                    np.full_like(ext_lons, 45.0),
                    np.full_like(ext_lons, 1000.0),
                )
            rs_ela, rs_elo = dromic.rhumb_direct(
                np.full_like(ext_lons, 10.0),
                ext_lons,
                np.full_like(ext_lons, 45.0),
                np.full_like(ext_lons, 1000.0),
            )
            _assert_dir_parity(rs_ela, rs_elo, np_ela, np_elo, label="direct_ext_lons")

            # Empty n == 0 arrays across all entrypoints
            empty = np.empty(0, dtype=np.float64)
            for fn2 in (dromic.rhumb_inverse, dromic.rhumb_direct):
                r0, r1 = fn2(empty, empty, empty, empty)
                assert r0.shape == (0,) and r1.shape == (0,) and r0.dtype == np.float64
            for fn1 in (dromic.rhumb_distance, dromic.rhumb_azimuth):
                r0 = fn1(empty, empty, empty, empty)
                assert r0.shape == (0,) and r0.dtype == np.float64
            assert dromic.rhumb_leg_lengths(empty, empty).shape == (0,)
            assert dromic.rhumb_path_length(empty, empty) == 0.0
            pts0 = np.empty((0, 2), dtype=np.float64)
            pts3 = np.zeros((3, 2), dtype=np.float64)
            assert dromic.rhumb_cdist(pts0, pts3).shape == (0, 3)
            assert dromic.rhumb_cdist(pts3, pts0).shape == (3, 0)
            assert dromic.rhumb_cdist(pts0, pts0).shape == (0, 0)
            assert dromic.rhumb_pdist(pts0, condensed=True).shape == (0,)
            assert dromic.rhumb_pdist(pts0, condensed=False).shape == (0, 0)


def test_rust_simd_tail_lengths_lane_independence_and_noaa_0_360_grid() -> None:
    """Every SIMD tail length (0..513) has 0-ULP lane independence & full-speed [0, 360) grids."""
    _require_rust()
    rng = np.random.default_rng(20261213)

    # 1. Every SIMD tail length (NEON=2, AVX2=4, AVX-512=8) and parallel threshold edge
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for n in (0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 511, 512, 513):
            la1 = rng.uniform(-89.9, 89.9, n)
            lo1 = rng.uniform(-180.0, 180.0, n)
            la2 = rng.uniform(-89.9, 89.9, n)
            lo2 = rng.uniform(-180.0, 180.0, n)
            az_in = rng.uniform(0.0, 360.0, n)
            s_in = rng.uniform(1e2, 5e5, n)
            if n >= 5:
                la1[0], la2[0] = 90.0, 90.0
                la1[1], lo1[1] = 95.0, np.nan
                la1[2], la2[2] = 45.0, 45.0
                lo1[3], lo2[3] = -179.9, 179.9
                s_in[4] = 3e7  # pole overshoot

            with dromic.rhumb_backend("rust", parallel=False):
                i_az1, i_s1 = dromic.rhumb_inverse(la1, lo1, la2, lo2)
                d_la1, d_lo1 = dromic.rhumb_direct(la1, lo1, az_in, s_in)
            with dromic.rhumb_backend("rust", parallel=True, parallel_threshold=64):
                i_azp, i_sp = dromic.rhumb_inverse(la1, lo1, la2, lo2)
                d_lap, d_lop = dromic.rhumb_direct(la1, lo1, az_in, s_in)

            np.testing.assert_array_equal(i_az1, i_azp)
            np.testing.assert_array_equal(i_s1, i_sp)
            np.testing.assert_array_equal(d_la1, d_lap)
            np.testing.assert_array_equal(d_lo1, d_lop)

            with dromic.rhumb_backend("numpy"):
                np_az, np_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
                np_la, np_lo = dromic.rhumb_direct(la1, lo1, az_in, s_in)
            _assert_inv_parity(i_az1, i_s1, np_az, np_s, label=f"tail_inv_n={n}")
            _assert_dir_parity(d_la1, d_lo1, np_la, np_lo, label=f"tail_dir_n={n}")

    # 2. Strict SIMD lane independence: poisoning lanes around index 17 must not shift lane 17
    la1_b = rng.uniform(-80.0, 80.0, 128)
    lo1_b = rng.uniform(-180.0, 180.0, 128)
    la2_b = rng.uniform(-80.0, 80.0, 128)
    lo2_b = rng.uniform(-180.0, 180.0, 128)
    az_b = rng.uniform(0.0, 360.0, 128)
    s_b = rng.uniform(1e3, 2e5, 128)
    with dromic.rhumb_backend("rust", parallel=False):
        az_clean, s_clean = dromic.rhumb_inverse(la1_b, lo1_b, la2_b, lo2_b)
        dla_clean, dlo_clean = dromic.rhumb_direct(la1_b, lo1_b, az_b, s_b)

        la1_p, lo1_p = la1_b.copy(), lo1_b.copy()
        s_p = s_b.copy()
        la1_p[:17] = 95.0
        lo1_p[18:24] = np.nan
        lo1_p[24:32] = np.inf
        la1_p[32:] = 90.0
        s_p[:17] = 5e7
        s_p[18:] = np.nan

        az_poison, s_poison = dromic.rhumb_inverse(la1_p, lo1_p, la2_b, lo2_b)
        dla_poison, dlo_poison = dromic.rhumb_direct(la1_p, lo1_p, az_b, s_p)
        assert az_poison[17] == az_clean[17] and s_poison[17] == s_clean[17]
        assert dla_poison[17] == dla_clean[17] and dlo_poison[17] == dlo_clean[17]

    # 3. [0, 360) NOAA/ERA5 longitude grids: exact accuracy & zero SIMD fallback regression
    n_grid = 100_000
    g_la1 = rng.uniform(-80.0, 80.0, n_grid)
    g_la2 = rng.uniform(-80.0, 80.0, n_grid)
    # Keep lon1, lon2 strictly in [180.1, 359.9) so |lon| > 180 everywhere (pure ERA5 western hem)
    g_lo1_360 = rng.uniform(180.1, 359.9, n_grid)
    g_lo2_360 = rng.uniform(180.1, 359.9, n_grid)
    g_lo1_180 = g_lo1_360 - 360.0
    g_lo2_180 = g_lo2_360 - 360.0

    ex_az_g, ex_s_g = exact_wgs84_rhumb_inverse(g_la1, g_lo1_360, g_la2, g_lo2_360)
    with dromic.rhumb_backend("rust", parallel=False):
        az_360, s_360 = dromic.rhumb_inverse(g_la1, g_lo1_360, g_la2, g_lo2_360)
        az_180, s_180 = dromic.rhumb_inverse(g_la1, g_lo1_180, g_la2, g_lo2_180)
        _assert_inv_parity(az_360, s_360, ex_az_g, ex_s_g, max_az_deg=1e-9, label="noaa_360_oracle")
        _assert_inv_parity(az_360, s_360, az_180, s_180, max_az_deg=1e-11, label="noaa_360_vs_180")

        # Direct on [180.1, 359.9) longitudes
        g_az_d = rng.uniform(0.0, 360.0, 4_096)
        g_s_d = rng.uniform(1e3, 5e5, 4_096)
        d360_la, d360_lo = dromic.rhumb_direct(g_la1[:4096], g_lo1_360[:4096], g_az_d, g_s_d)
        d180_la, d180_lo = dromic.rhumb_direct(g_la1[:4096], g_lo1_180[:4096], g_az_d, g_s_d)
        _assert_dir_parity(d360_la, d360_lo, d180_la, d180_lo, label="noaa_360_direct")

        # Verify [0, 360) hits SIMD fast-path (no scalar-fallback perf cliff vs [-180, 180))
        def _best_time(lo_a: FloatArray, lo_b: FloatArray) -> float:
            best = math.inf
            for _ in range(5):
                t0 = time.perf_counter()
                dromic.rhumb_distance(g_la1, lo_a, g_la2, lo_b)
                best = min(best, time.perf_counter() - t0)
            return best

        t_180 = _best_time(g_lo1_180, g_lo2_180)
        t_360 = _best_time(g_lo1_360, g_lo2_360)
        assert t_360 <= 3.0 * t_180 + 0.005, (
            f"[0, 360) grid regressed vs [-180, 180): {t_360 * 1e3:.2f} ms vs {t_180 * 1e3:.2f} ms"
        )


def test_rust_determinism_1t_vs_mt_pdist_symmetry_and_polyline() -> None:
    """1T == 2T == 4T == default Rayon 0-ULP parity, symmetric pdist, legs, intermediate."""
    _require_rust()
    rng = np.random.default_rng(20261214)

    n = 40_000
    la1 = rng.uniform(-85.0, 85.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-85.0, 85.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    az = rng.uniform(0.0, 360.0, n)
    s12 = rng.uniform(1e2, 5e5, n)
    la1[0], lo1[0] = 90.0, 1e308
    la2[16_384], lo2[16_384] = 95.0, np.nan
    s12[32_768] = 3e7  # pole overshoot

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with dromic.rhumb_backend("rust", parallel=True, parallel_threshold=512):
            inv_1 = dromic.rhumb_inverse(la1, lo1, la2, lo2, threads=1)
            dir_1 = dromic.rhumb_direct(la1, lo1, az, s12, threads=1)
            dist_1 = dromic.rhumb_distance(la1, lo1, la2, lo2, threads=1)
            azi_1 = dromic.rhumb_azimuth(la1, lo1, la2, lo2, threads=1)

            for thr in (2, 4, None):
                inv_t = dromic.rhumb_inverse(la1, lo1, la2, lo2, threads=thr)
                dir_t = dromic.rhumb_direct(la1, lo1, az, s12, threads=thr)
                dist_t = dromic.rhumb_distance(la1, lo1, la2, lo2, threads=thr)
                azi_t = dromic.rhumb_azimuth(la1, lo1, la2, lo2, threads=thr)
                np.testing.assert_array_equal(inv_t[0], inv_1[0])
                np.testing.assert_array_equal(inv_t[1], inv_1[1])
                np.testing.assert_array_equal(dir_t[0], dir_1[0])
                np.testing.assert_array_equal(dir_t[1], dir_1[1])
                np.testing.assert_array_equal(dist_t, dist_1)
                np.testing.assert_array_equal(azi_t, azi_1)

        # Symmetric pdist (even & odd M) & cdist: 0-ULP symmetry + 1T == MT + parity vs NumPy
        for m in (1, 2, 7, 64, 65, 131):
            pts = np.column_stack([rng.uniform(-85.0, 85.0, m), rng.uniform(-180.0, 180.0, m)])
            if m >= 7:
                pts[0] = [90.0, 10.0]
                pts[1] = [-90.0, -20.0]
                pts[2] = [95.0, 0.0]  # invalid vertex
            pts2 = np.column_stack(
                [rng.uniform(-85.0, 85.0, m + 5), rng.uniform(-180.0, 180.0, m + 5)]
            )
            with dromic.rhumb_backend("numpy"):
                np_pd = dromic.rhumb_pdist(pts, condensed=False)
                np_cd = dromic.rhumb_cdist(pts, pts2)

            with dromic.rhumb_backend("rust", parallel=False):
                rs_pd_s1 = dromic.rhumb_pdist(pts, condensed=False)
                rs_pd_c1 = dromic.rhumb_pdist(pts, condensed=True)
                rs_cd_1 = dromic.rhumb_cdist(pts, pts2)
            with dromic.rhumb_backend("rust", parallel=True, parallel_threshold=4):
                rs_pd_sm = dromic.rhumb_pdist(pts, condensed=False)
                rs_pd_cm = dromic.rhumb_pdist(pts, condensed=True)
                rs_cd_m = dromic.rhumb_cdist(pts, pts2)

            np.testing.assert_array_equal(rs_pd_s1, rs_pd_sm)
            np.testing.assert_array_equal(rs_pd_c1, rs_pd_cm)
            np.testing.assert_array_equal(rs_cd_1, rs_cd_m)
            # Zero asymmetries (bitwise mat == mat.T)
            np.testing.assert_array_equal(rs_pd_sm, rs_pd_sm.T)
            iu = np.triu_indices(m, k=1)
            np.testing.assert_array_equal(rs_pd_cm, rs_pd_sm[iu])
            np.testing.assert_allclose(rs_pd_sm, np_pd, rtol=0.0, atol=2.5e-8, equal_nan=True)
            np.testing.assert_allclose(rs_cd_m, np_cd, rtol=0.0, atol=2.5e-8, equal_nan=True)
            if m >= 7:
                assert rs_pd_sm[0, 0] == 0.0 and math.isnan(float(rs_pd_sm[2, 2]))
                assert np.all(np.isnan(rs_pd_sm[2, :])) and np.all(np.isnan(rs_pd_sm[:, 2]))

        # Leg lengths, path length, and intermediate under Rust
        lats_p = rng.uniform(-80.0, 80.0, 1_024)
        lons_p = rng.uniform(-180.0, 180.0, 1_024)
        lons_p[10] = lons_p[9]
        lats_p[20] = lats_p[19]
        with dromic.rhumb_backend("numpy"):
            np_legs = dromic.rhumb_leg_lengths(lats_p, lons_p)
            np_plen = dromic.rhumb_path_length(lats_p, lons_p)
            np_inter = dromic.rhumb_intermediate(37.5, -122.4, 35.6762, 139.6503, n_points=50)
            np_inter_ds = dromic.rhumb_intermediate(
                37.5, -122.4, 35.6762, 139.6503, max_del_s=750_000.0
            )
        with dromic.rhumb_backend("rust", parallel=False):
            rs_legs_1t = dromic.rhumb_leg_lengths(lats_p, lons_p)
        with dromic.rhumb_backend("rust", parallel=True, parallel_threshold=64):
            rs_legs = dromic.rhumb_leg_lengths(lats_p, lons_p)
            np.testing.assert_array_equal(rs_legs, rs_legs_1t)
            np.testing.assert_allclose(rs_legs, np_legs, rtol=0.0, atol=2.5e-8)

            rs_plen = dromic.rhumb_path_length(lats_p, lons_p)
            assert type(rs_plen) is float
            assert abs(rs_plen - np_plen) <= 1e-13 * max(1.0, np_plen)

            bad_legs = dromic.rhumb_leg_lengths(
                [0.0, 1.0, 95.0, 2.0, 3.0], [0.0, 1.0, 1.0, 2.0, 3.0]
            )
            assert np.isfinite(bad_legs[0]) and np.isnan(bad_legs[1]) and np.isnan(bad_legs[2])
            assert np.isfinite(bad_legs[3])
            assert math.isnan(dromic.rhumb_path_length([0.0, 1.0, 95.0], [0.0, 1.0, 1.0]))

            rs_inter = dromic.rhumb_intermediate(37.5, -122.4, 35.6762, 139.6503, n_points=50)
            rs_inter_ds = dromic.rhumb_intermediate(
                37.5, -122.4, 35.6762, 139.6503, max_del_s=750_000.0
            )
            _assert_dir_parity(rs_inter[0], rs_inter[1], np_inter[0], np_inter[1])
            _assert_dir_parity(rs_inter_ds[0], rs_inter_ds[1], np_inter_ds[0], np_inter_ds[1])


def test_rust_broadcast_strided_float32_masked_and_direct_rust_module() -> None:
    """Broadcast hoisting, non-contiguous/reversed views, f32, MaskedArray, and `dromic.rust`."""
    dromic_rs = _require_rust()
    import dromic.rust as drs

    rng = np.random.default_rng(20261215)

    # 1. Broadcast hoisting: 1->K, K->1, (M,1)x(1,K), (1,K)x(M,1), meshgrid, 3-D batched
    k = 128
    la_k = np.concatenate([[90.0, -90.0, 37.5, 95.0, np.nan], rng.uniform(-85.0, 85.0, k - 5)])
    lo_k = np.concatenate([[10.0, -170.0, 1e308, 0.0, 0.0], rng.uniform(-180.0, 180.0, k - 5)])
    az_k = np.concatenate([[0.0, 90.0, 180.0, 270.0, np.nan], rng.uniform(0.0, 360.0, k - 5)])
    s_k = np.concatenate([[0.0, 1e5, 2e7, -5e5, 1e4], rng.uniform(1e3, 1e6, k - 5)])

    la_m = np.concatenate([[90.0, -90.0, 95.0], rng.uniform(-85.0, 85.0, 69)])
    lo_m = np.concatenate([[10.0, 1e308, 0.0], rng.uniform(-180.0, 180.0, 69)])

    la1_mg, la2_mg = np.meshgrid(la_m[:10], la_k[:12], copy=False, indexing="ij")
    lo1_mg, lo2_mg = np.meshgrid(lo_m[:10], lo_k[:12], copy=False, indexing="ij")

    inv_shapes: list[tuple[str, Any, Any, Any, Any]] = [
        ("1->K_normal", 37.5, -122.4, la_k, lo_k),
        ("1->K_pole", 90.0, 15.0, la_k, lo_k),
        ("1->K_invalid", 95.0, 0.0, la_k, lo_k),
        ("K->1_normal", la_k, lo_k, 37.5, -122.4),
        ("K->1_pole", la_k, lo_k, -90.0, 1e308),
        ("(M,1)x(1,K)", la_m[:, None], lo_m[:, None], la_k[None, :64], lo_k[None, :64]),
        ("(1,K)x(M,1)", la_k[None, :64], lo_k[None, :64], la_m[:, None], lo_m[:, None]),
        ("meshgrid_ij", la1_mg, lo1_mg, la2_mg, lo2_mg),
        (
            "3D_batched",
            la_m[:24].reshape(2, 3, 4, 1),
            lo_m[:24].reshape(2, 3, 4, 1),
            la_k[:20].reshape(2, 1, 1, 10),
            lo_k[:20].reshape(2, 1, 1, 10),
        ),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for label, a, b, c, d in inv_shapes:
            with dromic.rhumb_backend("numpy"):
                np_az, np_s = dromic.rhumb_inverse(a, b, c, d)
            for use_par in (False, True):
                with dromic.rhumb_backend("rust", parallel=use_par, parallel_threshold=16):
                    rs_az, rs_s = dromic.rhumb_inverse(a, b, c, d)
                    rs_d = dromic.rhumb_distance(a, b, c, d)
                    rs_a = dromic.rhumb_azimuth(a, b, c, d)
                _assert_inv_parity(rs_az, rs_s, np_az, np_s, label=f"{label}_par={use_par}")
                np.testing.assert_array_equal(rs_d, rs_s)
                np.testing.assert_array_equal(rs_a, rs_az)

        # Direct 1->K (varying & scalar azi/s12), (M,1)x(1,K), and 3-D batched
        dir_shapes: list[tuple[str, Any, Any, Any, Any]] = [
            ("dir_1->K", 37.5, -122.4, az_k, s_k),
            ("dir_1->K_const_az", 37.5, -122.4, 65.0, s_k),
            ("dir_1->K_const_s", 37.5, -122.4, az_k, 50_000.0),
            ("dir_(M,1)x(1,K)", la_m[:, None], lo_m[:, None], az_k[None, :64], s_k[None, :64]),
            (
                "dir_3D",
                la_m[:6].reshape(2, 3, 1),
                lo_m[:6].reshape(2, 3, 1),
                az_k[:14].reshape(2, 1, 7),
                s_k[:14].reshape(2, 1, 7),
            ),
        ]
        for label, a, b, c, d in dir_shapes:
            with dromic.rhumb_backend("numpy"):
                np_la, np_lo = dromic.rhumb_direct(a, b, c, d)
            for use_par in (False, True):
                with dromic.rhumb_backend("rust", parallel=use_par, parallel_threshold=16):
                    rs_la, rs_lo = dromic.rhumb_direct(a, b, c, d)
                _assert_dir_parity(rs_la, rs_lo, np_la, np_lo, label=f"{label}_par={use_par}")

        # Incompatible broadcast shapes raise ValueError
        with dromic.rhumb_backend("rust"), pytest.raises(ValueError):
            dromic.rhumb_inverse(np.zeros(3), np.zeros(4), 0.0, 0.0)

    # 2. Non-contiguous, reversed `[::-1]`, strided `[::2]`, AoS, Fortran, & read-only views
    n_s = 512
    pts1 = np.column_stack([rng.uniform(-85.0, 85.0, n_s), rng.uniform(-180.0, 180.0, n_s)])
    pts2 = np.column_stack([rng.uniform(-85.0, 85.0, n_s), rng.uniform(-180.0, 180.0, n_s)])
    az_s = np.column_stack([rng.uniform(0.0, 360.0, n_s), rng.uniform(1e2, 5e5, n_s)])
    pts1[0] = [90.0, 10.0]
    pts1[1] = [95.0, 0.0]
    pts2[2] = [30.0, np.nan]
    az_s[3] = [0.0, 2e7]

    with dromic.rhumb_backend("rust", parallel=True, parallel_threshold=64):
        c_inv = dromic.rhumb_inverse(
            pts1[:, 0].copy(), pts1[:, 1].copy(), pts2[:, 0].copy(), pts2[:, 1].copy()
        )
        c_dir = dromic.rhumb_direct(
            pts1[:, 0].copy(), pts1[:, 1].copy(), az_s[:, 0].copy(), az_s[:, 1].copy()
        )

        # AoS strided (stride=16 bytes)
        aos_inv = dromic.rhumb_inverse(pts1[:, 0], pts1[:, 1], pts2[:, 0], pts2[:, 1])
        aos_dir = dromic.rhumb_direct(pts1[:, 0], pts1[:, 1], az_s[:, 0], az_s[:, 1])
        np.testing.assert_array_equal(aos_inv[0], c_inv[0])
        np.testing.assert_array_equal(aos_inv[1], c_inv[1])
        np.testing.assert_array_equal(aos_dir[0], c_dir[0])
        np.testing.assert_array_equal(aos_dir[1], c_dir[1])

        # Reversed `[::-1]` negative stride & `[::2]` step-2 views
        rev_inv = dromic.rhumb_inverse(pts1[::-1, 0], pts1[::-1, 1], pts2[::-1, 0], pts2[::-1, 1])
        np.testing.assert_array_equal(rev_inv[0], c_inv[0][::-1])
        np.testing.assert_array_equal(rev_inv[1], c_inv[1][::-1])
        st2_inv = dromic.rhumb_inverse(pts1[::2, 0], pts1[::2, 1], pts2[::2, 0], pts2[::2, 1])
        np.testing.assert_array_equal(st2_inv[0], c_inv[0][::2])
        np.testing.assert_array_equal(st2_inv[1], c_inv[1][::2])
        rev_dir = dromic.rhumb_direct(pts1[::-1, 0], pts1[::-1, 1], az_s[::-1, 0], az_s[::-1, 1])
        np.testing.assert_array_equal(rev_dir[0], c_dir[0][::-1])
        np.testing.assert_array_equal(rev_dir[1], c_dir[1][::-1])

        # Fortran-order 2-D and read-only inputs
        f_a1 = np.asfortranarray(pts1[:, 0].reshape(16, 32))
        f_o1 = np.asfortranarray(pts1[:, 1].reshape(16, 32))
        f_a2 = np.asfortranarray(pts2[:, 0].reshape(16, 32))
        f_o2 = np.asfortranarray(pts2[:, 1].reshape(16, 32))
        for arr in (f_a1, f_o1, f_a2, f_o2):
            arr.setflags(write=False)
        f_inv = dromic.rhumb_inverse(f_a1, f_o1, f_a2, f_o2)
        np.testing.assert_array_equal(f_inv[0], c_inv[0].reshape(16, 32))
        np.testing.assert_array_equal(f_inv[1], c_inv[1].reshape(16, 32))

    # 3. float32 zero-copy SIMD widening: contiguous, strided, reversed, large MT -> 0-ULP vs f64
    for n32 in (33, 20_000):
        p1_32 = np.column_stack(
            [rng.uniform(-85.0, 85.0, n32), rng.uniform(-180.0, 180.0, n32)]
        ).astype(np.float32)
        p2_32 = np.column_stack(
            [rng.uniform(-85.0, 85.0, n32), rng.uniform(-180.0, 180.0, n32)]
        ).astype(np.float32)
        as_32 = np.column_stack([rng.uniform(0.0, 360.0, n32), rng.uniform(1e2, 5e5, n32)]).astype(
            np.float32
        )
        p1_32[0] = [90.0, 10.0]
        p1_32[1] = [95.0, 0.0]
        p2_32[2] = [30.0, np.nan]
        as_32[3] = [0.0, 2e7]

        la1_c32, lo1_c32 = p1_32[:, 0].copy(), p1_32[:, 1].copy()
        la2_c32, lo2_c32 = p2_32[:, 0].copy(), p2_32[:, 1].copy()
        az_c32, s_c32 = as_32[:, 0].copy(), as_32[:, 1].copy()

        la1_p64, lo1_p64 = la1_c32.astype(np.float64), lo1_c32.astype(np.float64)
        la2_p64, lo2_p64 = la2_c32.astype(np.float64), lo2_c32.astype(np.float64)
        az_p64, s_p64 = az_c32.astype(np.float64), s_c32.astype(np.float64)

        for use_par in (False, True):
            with dromic.rhumb_backend("rust", parallel=use_par, parallel_threshold=2_048):
                ref_i = dromic.rhumb_inverse(la1_p64, lo1_p64, la2_p64, lo2_p64)
                got_i32c = dromic.rhumb_inverse(la1_c32, lo1_c32, la2_c32, lo2_c32)
                got_i32s = dromic.rhumb_inverse(p1_32[:, 0], p1_32[:, 1], p2_32[:, 0], p2_32[:, 1])
                got_d32c = dromic.rhumb_distance(la1_c32, lo1_c32, la2_c32, lo2_c32)
                got_a32c = dromic.rhumb_azimuth(la1_c32, lo1_c32, la2_c32, lo2_c32)
                assert got_i32c[0].dtype == np.float64 and got_i32c[1].dtype == np.float64
                np.testing.assert_array_equal(got_i32c[0], ref_i[0])
                np.testing.assert_array_equal(got_i32c[1], ref_i[1])
                np.testing.assert_array_equal(got_i32s[0], ref_i[0])
                np.testing.assert_array_equal(got_i32s[1], ref_i[1])
                np.testing.assert_array_equal(got_d32c, ref_i[1])
                np.testing.assert_array_equal(got_a32c, ref_i[0])

                ref_d = dromic.rhumb_direct(la1_p64, lo1_p64, az_p64, s_p64)
                got_dir32c = dromic.rhumb_direct(la1_c32, lo1_c32, az_c32, s_c32)
                got_dir32s = dromic.rhumb_direct(p1_32[:, 0], p1_32[:, 1], as_32[:, 0], as_32[:, 1])
                assert got_dir32c[0].dtype == np.float64 and got_dir32c[1].dtype == np.float64
                np.testing.assert_array_equal(got_dir32c[0], ref_d[0])
                np.testing.assert_array_equal(got_dir32c[1], ref_d[1])
                np.testing.assert_array_equal(got_dir32s[0], ref_d[0])
                np.testing.assert_array_equal(got_dir32s[1], ref_d[1])

    # 4. np.ma.MaskedArray + foreign Array API bypass under active Rust backend
    raw_la1 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    raw_lo1 = np.array([5.0, 15.0, 25.0, 35.0], dtype=np.float64)
    raw_la2 = np.array([15.0, 25.0, 35.0, 45.0], dtype=np.float64)
    raw_lo2 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    m_la1: Any = np.ma.masked_array(raw_la1, mask=[False, True, False, False])
    m_lo2: Any = np.ma.masked_array(raw_lo2, mask=[False, False, True, False])
    m_az: Any = np.ma.masked_array([45, 90, 135, 180], mask=[False, True, False, False])
    m_s: Any = np.ma.masked_array(
        np.array([1e4, 2e4, 3e4, 4e4], dtype=np.float32), mask=[False, False, True, False]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with dromic.rhumb_backend("rust"):
            ref_u = dromic.rhumb_inverse(raw_la1, raw_lo1, raw_la2, raw_lo2)
            r_az, r_s = dromic.rhumb_inverse(m_la1, raw_lo1, raw_la2, m_lo2)
            r_d = dromic.rhumb_distance(m_la1, raw_lo1, raw_la2, m_lo2)
            r_a = dromic.rhumb_azimuth(m_la1, raw_lo1, raw_la2, m_lo2)
            r_dla, r_dlo = dromic.rhumb_direct(m_la1, raw_lo1, m_az, m_s)
            for out_arr in (r_az, r_s, r_d, r_a, r_dla, r_dlo):
                assert type(out_arr) is np.ndarray and out_arr.dtype == np.float64
                assert np.isfinite(out_arr[0]) and np.isfinite(out_arr[3])
                assert np.isnan(out_arr[1]) and np.isnan(out_arr[2])
            assert r_az[0] == ref_u[0][0] and r_s[3] == ref_u[1][3]

            # Foreign Array API object bypasses Rust/NumPy coercion cleanly
            sa_az: Any
            sa_s: Any
            sa_az, sa_s = dromic.rhumb_inverse(
                _StrictArrayMinimal(raw_la1),
                _StrictArrayMinimal(raw_lo1),
                _StrictArrayMinimal(raw_la2),
                _StrictArrayMinimal(raw_lo2),
            )
            assert isinstance(sa_az, _StrictArrayMinimal) and isinstance(sa_s, _StrictArrayMinimal)
            _assert_inv_parity(sa_az.to_numpy(), sa_s.to_numpy(), ref_u[0], ref_u[1])

    # 5. `dromic.rust` direct METH_FASTCALL callables & `cpu_isa()`
    assert dromic_rs.__abi_version__ >= 1
    assert isinstance(dromic_rs.__version__, str) and len(dromic_rs.__version__) > 0
    isa = drs.cpu_isa()
    assert isinstance(isa, str) and isa in {"scalar", "neon", "avx2+fma", "avx512"}

    sc_az, sc_s = drs.rhumb_inverse_scalar(36.85, -76.29, 50.11, -5.53)
    assert type(sc_az) is float and type(sc_s) is float
    assert drs.rhumb_distance_scalar(36.85, -76.29, 50.11, -5.53) == sc_s
    assert drs.rhumb_azimuth_scalar(36.85, -76.29, 50.11, -5.53) == sc_az
    sc_la, sc_lo = drs.rhumb_direct_scalar(36.85, -76.29, sc_az, sc_s)
    assert type(sc_la) is float and type(sc_lo) is float
    assert abs(sc_la - 50.11) < 1e-11 and abs(sc_lo - (-5.53)) < 1e-11
    assert math.isnan(drs.rhumb_distance_scalar(95.0, 0.0, 0.0, 0.0))

    # Packed ellipsoid + packed RhumbLine / RhumbPoint direct callables
    for ell in (dromic.WGS84, dromic.GRS80, dromic.MARS, dromic.FAI_SPHERE):
        buf = drs.pack_ellipsoid(ell)
        assert buf.shape == (29,) and buf.dtype == np.float64 and not buf.flags.writeable
        e_az, e_s = drs.rhumb_inverse_ellipsoid_scalar(36.85, -76.29, 50.11, -5.53, buf)
        assert drs.rhumb_distance_ellipsoid_scalar(36.85, -76.29, 50.11, -5.53, buf) == e_s
        assert drs.rhumb_azimuth_ellipsoid_scalar(36.85, -76.29, 50.11, -5.53, buf) == e_az
        e_la, e_lo = drs.rhumb_direct_ellipsoid_scalar(36.85, -76.29, e_az, e_s, buf)
        assert abs(e_la - 50.11) < 1e-11 and abs(e_lo - (-5.53)) < 1e-11

    with pytest.raises(TypeError):
        drs.pack_ellipsoid("not-an-ellipsoid")  # type: ignore[arg-type]

    p1_buf = drs.pack_rhumb_point(36.85, -76.29)
    p2_buf = drs.pack_rhumb_point(50.11, -5.53)
    line_buf = drs.pack_rhumb_line(36.85, -76.29, sc_az)
    assert p1_buf.shape == (11,) and line_buf.shape == (17,)
    pa, ps = drs.rhumb_point_inverse_packed(p1_buf, p2_buf)
    assert drs.rhumb_point_distance_packed(p1_buf, p2_buf) == ps
    assert drs.rhumb_point_azimuth_packed(p1_buf, p2_buf) == pa
    assert abs(ps - sc_s) <= 2.5e-8
    pla, plo = drs.rhumb_line_position_packed(sc_s, line_buf)
    assert abs(pla - 50.11) < 1e-11 and abs(plo - (-5.53)) < 1e-11


def test_rust_adversarial_out_buffer_safety() -> None:
    """Adversarial `out=` aliasing, overlapping slices, shared outputs, read-only, wrong meta."""
    _require_rust()
    rng = np.random.default_rng(20261216)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for n in (17, 64, 4_096):
            la1 = np.ascontiguousarray(rng.uniform(-80.0, 80.0, n), dtype=np.float64)
            lo1 = np.ascontiguousarray(rng.uniform(-180.0, 180.0, n), dtype=np.float64)
            la2 = np.ascontiguousarray(rng.uniform(-80.0, 80.0, n), dtype=np.float64)
            lo2 = np.ascontiguousarray(rng.uniform(-180.0, 180.0, n), dtype=np.float64)
            az = np.ascontiguousarray(rng.uniform(0.0, 360.0, n), dtype=np.float64)
            s12 = np.ascontiguousarray(rng.uniform(1e3, 1e6, n), dtype=np.float64)

            with dromic.rhumb_backend("rust", parallel=True, parallel_threshold=64):
                ref_az, ref_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
                ref_d = dromic.rhumb_distance(la1, lo1, la2, lo2)
                ref_a = dromic.rhumb_azimuth(la1, lo1, la2, lo2)
                ref_dla, ref_dlo = dromic.rhumb_direct(la1, lo1, az, s12)

                # 1. Non-aliased out= returns exact caller buffer object
                o0, o1 = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
                r0, r1 = dromic.rhumb_inverse(la1, lo1, la2, lo2, out=(o0, o1))
                assert r0 is o0 and r1 is o1
                np.testing.assert_array_equal(o0, ref_az)
                np.testing.assert_array_equal(o1, ref_s)

                od = np.empty(n, dtype=np.float64)
                assert dromic.rhumb_distance(la1, lo1, la2, lo2, out=od) is od
                np.testing.assert_array_equal(od, ref_d)

                oa = np.empty(n, dtype=np.float64)
                assert dromic.rhumb_azimuth(la1, lo1, la2, lo2, out=oa) is oa
                np.testing.assert_array_equal(oa, ref_a)

                # 2. Direct in-place alias: out[0] is lat1, out[1] is lon1, swapped out=(lo1, la1)
                a0, a1 = la1.copy(), lo1.copy()
                ra0, ra1 = dromic.rhumb_inverse(a0, a1, la2, lo2, out=(a0, a1))
                assert ra0 is a0 and ra1 is a1
                np.testing.assert_array_equal(a0, ref_az)
                np.testing.assert_array_equal(a1, ref_s)

                s0, s1 = la1.copy(), lo1.copy()
                rs0, rs1 = dromic.rhumb_inverse(s0, s1, la2, lo2, out=(s1, s0))
                assert rs0 is s1 and rs1 is s0
                np.testing.assert_array_equal(s1, ref_az)
                np.testing.assert_array_equal(s0, ref_s)

                d0, d1 = az.copy(), s12.copy()
                rd0, rd1 = dromic.rhumb_direct(la1, lo1, d0, d1, out=(d1, d0))
                assert rd0 is d1 and rd1 is d0
                np.testing.assert_array_equal(d1, ref_dla)
                np.testing.assert_array_equal(d0, ref_dlo)

                ad = la2.copy()
                assert dromic.rhumb_distance(la1, lo1, ad, lo2, out=ad) is ad
                np.testing.assert_array_equal(ad, ref_d)

                # 3. Partially overlapping slices (forward +1 shift & backward -2 shift)
                slab_f = np.empty(n + 4, dtype=np.float64)
                slab_f[:n] = la1
                in_f = slab_f[:n]
                out_f = slab_f[1 : n + 1]
                got_f = dromic.rhumb_distance(in_f, lo1, la2, lo2, out=out_f)
                assert got_f is out_f
                np.testing.assert_array_equal(out_f, ref_d)

                slab_b = np.empty(n + 4, dtype=np.float64)
                slab_b[2 : n + 2] = lo2
                in_b = slab_b[2 : n + 2]
                out_b = slab_b[:n]
                out_b2 = np.empty(n, dtype=np.float64)
                gb0, gb1 = dromic.rhumb_inverse(la1, lo1, la2, in_b, out=(out_b, out_b2))
                assert gb0 is out_b and gb1 is out_b2
                np.testing.assert_array_equal(out_b, ref_az)
                np.testing.assert_array_equal(out_b2, ref_s)

                # 4. Overlapping out[0] and out[1] MUST raise ValueError
                shared = np.empty(n, dtype=np.float64)
                with pytest.raises(ValueError):
                    dromic.rhumb_inverse(la1, lo1, la2, lo2, out=(shared, shared))
                with pytest.raises(ValueError):
                    dromic.rhumb_direct(la1, lo1, az, s12, out=(shared, shared))
                ov_slab = np.empty(n + 2, dtype=np.float64)
                with pytest.raises(ValueError):
                    dromic.rhumb_inverse(la1, lo1, la2, lo2, out=(ov_slab[:n], ov_slab[1 : n + 1]))

                # 5. Read-only out= MUST raise ValueError
                ro = np.empty(n, dtype=np.float64)
                ro.setflags(write=False)
                with pytest.raises(ValueError):
                    dromic.rhumb_distance(la1, lo1, la2, lo2, out=ro)
                with pytest.raises(ValueError):
                    dromic.rhumb_inverse(la1, lo1, la2, lo2, out=(ro, np.empty(n)))

                # 6. Wrong shape, wrong dtype, non-C-contiguous out= MUST raise ValueError
                with pytest.raises(ValueError):
                    dromic.rhumb_distance(la1, lo1, la2, lo2, out=np.empty(n + 1))
                with pytest.raises(ValueError):
                    dromic.rhumb_distance(la1, lo1, la2, lo2, out=np.empty((1, n)))
                with pytest.raises(ValueError):
                    dromic.rhumb_distance(la1, lo1, la2, lo2, out=np.empty(n, dtype=np.float32))
                with pytest.raises(ValueError):
                    dromic.rhumb_inverse(
                        la1, lo1, la2, lo2, out=(np.empty(n), np.empty(n, dtype=np.int64))
                    )
                with pytest.raises(ValueError):
                    dromic.rhumb_distance(
                        la1, lo1, la2, lo2, out=np.empty(2 * n, dtype=np.float64)[::2]
                    )

                # 7. Bad tuple / non-ndarray out=
                bad_arr: Any = np.empty(n)
                bad_1tup: Any = (np.empty(n),)
                with pytest.raises((TypeError, ValueError)):
                    dromic.rhumb_inverse(la1, lo1, la2, lo2, out=bad_arr)
                with pytest.raises((TypeError, ValueError)):
                    dromic.rhumb_inverse(la1, lo1, la2, lo2, out=bad_1tup)

                # 8. Scalar / 0-D out= MUST raise ValueError
                with pytest.raises(ValueError, match="scalar or 0-D"):
                    dromic.rhumb_inverse(1.0, 2.0, 3.0, 4.0, out=(np.empty(1), np.empty(1)))
                with pytest.raises(ValueError, match="scalar or 0-D"):
                    dromic.rhumb_direct(
                        np.array(1.0), 2.0, 3.0, 4.0, out=(np.empty(()), np.empty(()))
                    )
                with pytest.raises(ValueError, match="scalar or 0-D"):
                    dromic.rhumb_distance(1.0, 2.0, 3.0, 4.0, out=np.empty(1))
                with pytest.raises(ValueError, match="scalar or 0-D"):
                    dromic.rhumb_azimuth(1.0, 2.0, 3.0, 4.0, out=np.empty(1))

        # 2-D broadcast with out= + Fortran out= rejection
        with dromic.rhumb_backend("rust"):
            m_la = rng.uniform(-80.0, 80.0, 8)[:, None]
            m_lo = rng.uniform(-180.0, 180.0, 8)[:, None]
            k_la = rng.uniform(-80.0, 80.0, 12)[None, :]
            k_lo = rng.uniform(-180.0, 180.0, 12)[None, :]
            out_2d = np.empty((8, 12), dtype=np.float64)
            got_2d = dromic.rhumb_distance(m_la, m_lo, k_la, k_lo, out=out_2d)
            assert got_2d is out_2d
            np.testing.assert_array_equal(out_2d, dromic.rhumb_distance(m_la, m_lo, k_la, k_lo))
            with pytest.raises(ValueError):
                dromic.rhumb_distance(
                    m_la, m_lo, k_la, k_lo, out=np.asfortranarray(np.empty((8, 12)))
                )


# ---------------------------------------------------------------------------
# 4. Cross-Backend 11 / 17 / 29-f64 ABI Interoperability
# ---------------------------------------------------------------------------


def test_rust_cross_backend_ellipsoid_29f64_abi_and_oracle() -> None:
    """Ellipsoids built under NumPy execute identically under Rust (all presets + |f|=0.01)."""
    _require_rust()
    rng = np.random.default_rng(20261217)

    # Construct all ellipsoids under `"numpy"` backend
    with dromic.rhumb_backend("numpy"):
        oblate_bound = dromic.Ellipsoid(6_378_137.0, 0.01, name="Oblate01")
        prolate_bound = dromic.Ellipsoid(6_378_137.0, -0.01, name="Prolate01")
        bodies = [
            dromic.WGS84,
            dromic.GRS80,
            dromic.NAD83,
            dromic.CLARKE1866,
            dromic.MARS,
            dromic.MOON,
            dromic.FAI_SPHERE,
            oblate_bound,
            prolate_bound,
        ]

    n = 256
    la1 = rng.uniform(-85.0, 85.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-85.0, 85.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    az = rng.uniform(0.0, 360.0, n)
    s12 = rng.uniform(1e3, 1.5e6, n)
    # Inject poles, zonal, antimeridian, NaN
    la1[0], la2[0] = 90.0, -90.0
    la1[1], la2[1] = 45.0, 45.0
    lo1[2], lo2[2] = 179.9, -179.9
    la1[3] = 95.0
    empty = np.empty(0, dtype=np.float64)

    for ell in bodies:
        with dromic.rhumb_backend("numpy"):
            np_az, np_s = ell.rhumb_inverse(la1, lo1, la2, lo2)
            np_dla, np_dlo = ell.rhumb_direct(la1, lo1, az, s12)
            np_sc_inv = ell.rhumb_inverse_scalar(36.85, -76.29, 50.11, -5.53)
            np_sc_dir = ell.rhumb_direct_scalar(36.85, -76.29, 62.5, 500_000.0)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with dromic.backend("rust", parallel=False):
                rs_az1, rs_s1 = ell.rhumb_inverse(la1, lo1, la2, lo2)
                rs_d1 = ell.rhumb_distance(la1, lo1, la2, lo2)
                rs_a1 = ell.rhumb_azimuth(la1, lo1, la2, lo2)
                rs_dla1, rs_dlo1 = ell.rhumb_direct(la1, lo1, az, s12)

            with dromic.rhumb_backend("rust", parallel=True, parallel_threshold=32):
                rs_azm, rs_sm = ell.rhumb_inverse(la1, lo1, la2, lo2)
                rs_dm = ell.rhumb_distance(la1, lo1, la2, lo2)
                rs_am = ell.rhumb_azimuth(la1, lo1, la2, lo2)
                rs_dlam, rs_dlom = ell.rhumb_direct(la1, lo1, az, s12)
                rs_sc_inv = ell.rhumb_inverse_scalar(36.85, -76.29, 50.11, -5.53)
                rs_sc_dir = ell.rhumb_direct_scalar(36.85, -76.29, 62.5, 500_000.0)
                assert ell.rhumb_distance_scalar(36.85, -76.29, 50.11, -5.53) == rs_sc_inv[1]
                assert ell.rhumb_azimuth_scalar(36.85, -76.29, 50.11, -5.53) == rs_sc_inv[0]

                # Empty n==0 & aliased out=
                e_az, e_s = ell.rhumb_inverse(empty, empty, empty, empty)
                assert e_az.shape == (0,) and e_s.shape == (0,)
                o1, o2 = la1.copy(), lo1.copy()
                ell.rhumb_inverse(o1, o2, la2, lo2, out=(o1, o2))
                np.testing.assert_array_equal(o1, rs_azm)
                np.testing.assert_array_equal(o2, rs_sm)

                if ell is dromic.WGS84:
                    top_az, top_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
                    np.testing.assert_array_equal(rs_azm, top_az)
                    np.testing.assert_array_equal(rs_sm, top_s)

        # 1T == MT 0-ULP + NumPy parity
        np.testing.assert_array_equal(rs_az1, rs_azm)
        np.testing.assert_array_equal(rs_s1, rs_sm)
        np.testing.assert_array_equal(rs_d1, rs_sm)
        np.testing.assert_array_equal(rs_dm, rs_sm)
        np.testing.assert_array_equal(rs_a1, rs_azm)
        np.testing.assert_array_equal(rs_am, rs_azm)
        np.testing.assert_array_equal(rs_dla1, rs_dlam)
        np.testing.assert_array_equal(rs_dlo1, rs_dlom)
        _assert_inv_parity(rs_azm, rs_sm, np_az, np_s, max_s_m=5e-8, label=f"ell_inv_{ell.name}")
        _assert_dir_parity(
            rs_dlam, rs_dlom, np_dla, np_dlo, max_pos_m=5e-8, label=f"ell_dir_{ell.name}"
        )
        assert abs(rs_sc_inv[1] - np_sc_inv[1]) <= 2.5e-8
        assert abs(math.remainder(rs_sc_inv[0] - np_sc_inv[0], 360.0)) <= 1e-11
        assert abs(rs_sc_dir[0] - np_sc_dir[0]) <= 1e-11
        assert abs(math.remainder(rs_sc_dir[1] - np_sc_dir[1], 360.0)) <= 1e-11

    # Optional PyGeodesy exact cross-check on GRS80, MARS, FAI_SPHERE, |f|=0.01
    try:
        import pygeodesy  # type: ignore[import-untyped]
    except ImportError:
        pygeodesy = None
    if pygeodesy is not None:
        with dromic.rhumb_backend("rust"):
            for ell in (dromic.GRS80, dromic.MARS, dromic.FAI_SPHERE, oblate_bound, prolate_bound):
                ref_el = pygeodesy.Ellipsoid(ell.a, f=ell.f, name="")
                rh_ref = (
                    pygeodesy.rhumb.aux_.RhumbAux(ref_el, exact=True)
                    if ell.f >= 0.0
                    else pygeodesy.rhumb.ekx.Rhumb(ref_el, exact=True)
                )
                tol_m = 1.5e-7 if abs(ell.f) >= 0.009 else 2.5e-8
                for i in range(4, 14):
                    ref = rh_ref.Inverse(float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i]))
                    _, got_s = ell.rhumb_inverse_scalar(
                        float(la1[i]), float(lo1[i]), float(la2[i]), float(lo2[i])
                    )
                    assert abs(got_s - float(ref.s12)) <= tol_m


def test_rust_cross_backend_line_point_table_11_17_abi_and_spatial() -> None:
    """Build RhumbLine/Point/Table under NumPy, query under Rust (and vice versa)."""
    _require_rust()
    rng = np.random.default_rng(20261218)

    # Include random points, poles, antimeridian, invalid/NaN/Inf, huge lon, & exact tie-break dups
    v_rand = 600
    lats = np.concatenate(
        [
            rng.uniform(-85.0, 85.0, v_rand),
            np.array(
                [
                    89.99,
                    -89.99,
                    90.0,
                    -90.0,
                    0.0,
                    0.0,
                    95.0,
                    -95.0,
                    np.nan,
                    10.0,
                    20.0,
                    0.0,
                    # Equidistant / duplicate points for deterministic ascending-index tie-breaking
                    35.0,
                    35.0,
                    35.0,
                    35.0,
                    35.0,
                ],
                dtype=np.float64,
            ),
        ]
    )
    lons = np.concatenate(
        [
            rng.uniform(-180.0, 180.0, v_rand),
            np.array(
                [
                    15.0,
                    -179.9,
                    0.0,
                    45.0,
                    179.99,
                    -179.99,
                    0.0,
                    0.0,
                    0.0,
                    np.nan,
                    np.inf,
                    3.6e18,
                    # Identical coordinate (35.0, -75.0) + symmetric ±1 deg East/West
                    -75.0,
                    -75.0,
                    -75.0,
                    -74.0,
                    -76.0,
                ],
                dtype=np.float64,
            ),
        ]
    )
    v = lats.size
    u_idx = rng.integers(0, v, 4_000, dtype=np.intp)
    v_idx = rng.integers(0, v, 4_000, dtype=np.intp)

    # 1. Build ALL stateful objects strictly under `"numpy"`
    with dromic.rhumb_backend("numpy"):
        tbl_np = dromic.RhumbPointTable(lats, lons)
        line_np = dromic.RhumbLine(37.5, -122.4, 42.5)
        line_pole = dromic.RhumbLine(90.0, 25.0, 180.0)
        line_bad = dromic.RhumbLine(95.0, 0.0, 45.0)
        p1_np = dromic.RhumbPoint(36.85, -76.29)
        p2_np = dromic.RhumbPoint(50.11, -5.53)
        p_ext = dromic.RhumbPoint(10.0, 1e308)
        p_bad = dromic.RhumbPoint(95.0, 0.0)

        dists = np.array(
            [0.0, -0.0, 100.0, 500_000.0, -450_000.0, 2.5e7, np.nan, np.inf], dtype=np.float64
        )
        ref_line_arr = line_np.position(dists)
        ref_line_sc = line_np.position_scalar(500_000.0)
        ref_pole_arr = line_pole.position(np.array([0.0, 1e6, 2.5e7]))
        ref_p_inv = p1_np.inverse_to(p2_np)
        ref_p_ext = p1_np.inverse_to(p_ext)

        ref_e_az, ref_e_d = tbl_np.inverse_edges(u_idx, v_idx)
        ref_f_az, ref_f_d = tbl_np.inverse_from(0, v_idx)
        tbl_odd = dromic.RhumbPointTable(lats[:51], lons[:51])
        ref_pd_c = tbl_odd.pdist(condensed=True)
        ref_pd_s = tbl_odd.pdist(condensed=False)
        tbl_a = dromic.RhumbPointTable(lats[:50], lons[:50])
        tbl_b = dromic.RhumbPointTable(lats[50:90], lons[50:90])
        ref_cd_small = tbl_a.cdist(tbl_b)
        tbl_big = dromic.RhumbPointTable(lats[:500], lons[:500])
        ref_cd_big = tbl_np.cdist(tbl_big)

    assert tbl_np.state.shape == (v, 11) and not tbl_np.state.flags.writeable

    # 2. Switch to `"rust"` (testing BOTH `rhumb_backend("rust")` and `backend("rust")`)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with dromic.backend("rust", parallel=True, parallel_threshold=64):
            # Bidirectional ABI check: table built under Rust matches NumPy-built 11-f64 state
            tbl_rs = dromic.RhumbPointTable(lats, lons)
            assert tbl_rs.state.shape == (v, 11) and not tbl_rs.state.flags.writeable
            fin_st = np.isfinite(tbl_np.state)
            assert np.array_equal(np.isnan(tbl_rs.state), np.isnan(tbl_np.state))
            np.testing.assert_allclose(
                tbl_rs.state[fin_st], tbl_np.state[fin_st], rtol=1e-13, atol=1e-13
            )

            # RhumbLine (built under NumPy, queried under Rust)
            got_la, got_lo = line_np.position(dists)
            _assert_dir_parity(got_la, got_lo, ref_line_arr[0], ref_line_arr[1], label="line_arr")
            got_lsc = line_np.position_scalar(500_000.0)
            assert type(got_lsc[0]) is float and type(got_lsc[1]) is float
            assert abs(got_lsc[0] - ref_line_sc[0]) < 1e-12
            assert abs(math.remainder(got_lsc[1] - ref_line_sc[1], 360.0)) < 1e-12
            got_p_la, got_p_lo = line_pole.position(np.array([0.0, 1e6, 2.5e7]))
            _assert_dir_parity(
                got_p_la, got_p_lo, ref_pole_arr[0], ref_pole_arr[1], label="line_pole"
            )
            bad_la, bad_lo = line_bad.position_scalar(1000.0)
            assert math.isnan(bad_la) and math.isnan(bad_lo)
            assert line_np.position(np.empty(0, dtype=np.float64))[0].shape == (0,)
            # float32 distances on RhumbLine
            f32_d = np.array([0.0, 1000.0, 250_000.0], dtype=np.float32)
            l32_la, l32_lo = line_np.position(f32_d)
            l64_la, l64_lo = line_np.position(f32_d.astype(np.float64))
            np.testing.assert_array_equal(l32_la, l64_la)
            np.testing.assert_array_equal(l32_lo, l64_lo)

            # RhumbPoint (built under NumPy, queried under Rust)
            gp_az, gp_s = p1_np.inverse_to(p2_np)
            assert p1_np.distance_to(p2_np) == gp_s and p1_np.azimuth_to(p2_np) == gp_az
            assert abs(gp_s - ref_p_inv[1]) <= 2.5e-8
            assert abs(math.remainder(gp_az - ref_p_inv[0], 360.0)) <= 1e-11
            ge_az, ge_s = p1_np.inverse_to(p_ext)
            assert abs(ge_s - ref_p_ext[1]) <= 2.5e-8
            assert abs(math.remainder(ge_az - ref_p_ext[0], 360.0)) <= 1e-11
            assert math.isnan(p1_np.distance_to(p_bad))
            assert math.isnan(p1_np.azimuth_to(p_bad))

        with dromic.rhumb_backend("rust", parallel=True, parallel_threshold=64):
            # Edges & 1->K on NumPy-built table
            e_az, e_d = tbl_np.inverse_edges(u_idx, v_idx)
            e_d_only = tbl_np.distance_edges(u_idx, v_idx)
            e_a_only = tbl_np.azimuth_edges(u_idx, v_idx)
            np.testing.assert_array_equal(e_d_only, e_d)
            np.testing.assert_array_equal(e_a_only, e_az)
            _assert_inv_parity(e_az, e_d, ref_e_az, ref_e_d, label="tbl_edges")

            # 1T == MT on table edges
            np.testing.assert_array_equal(tbl_np.distance_edges(u_idx, v_idx, threads=1), e_d)
            np.testing.assert_array_equal(tbl_np.azimuth_edges(u_idx, v_idx, threads=1), e_az)
            out_ed = np.empty(u_idx.shape[0], dtype=np.float64)
            assert tbl_np.distance_edges(u_idx, v_idx, out=out_ed) is out_ed
            np.testing.assert_array_equal(out_ed, e_d)

            # 1 -> K from
            f_az, f_d = tbl_np.inverse_from(0, v_idx)
            np.testing.assert_array_equal(tbl_np.distance_from(0, v_idx), f_d)
            np.testing.assert_array_equal(tbl_np.azimuth_from(0, v_idx), f_az)
            _assert_inv_parity(f_az, f_d, ref_f_az, ref_f_d, label="tbl_1tok")

            # pdist (odd M=51) & cdist (small 50x40 AND large 617x500 >= 250k SoA hoist!)
            pd_c = tbl_odd.pdist(condensed=True)
            pd_s = tbl_odd.pdist(condensed=False)
            np.testing.assert_array_equal(pd_s, pd_s.T)
            np.testing.assert_allclose(pd_c, ref_pd_c, rtol=0.0, atol=2.5e-8, equal_nan=True)
            np.testing.assert_allclose(pd_s, ref_pd_s, rtol=0.0, atol=2.5e-8, equal_nan=True)

            cd_small = tbl_a.cdist(tbl_b)
            cd_big = tbl_np.cdist(tbl_big)
            np.testing.assert_allclose(
                cd_small, ref_cd_small, rtol=0.0, atol=2.5e-8, equal_nan=True
            )
            np.testing.assert_allclose(cd_big, ref_cd_big, rtol=0.0, atol=2.5e-8, equal_nan=True)

            # Spatial queries: within_radius & nearest_k (incl. inf/nan rows & tie-breaking!)
            queries = [
                (0.0, 0.0),
                (0.0, 3.6e18),
                (0.0, 179.995),
                (90.0, 0.0),
                (-90.0, 45.0),
                (35.0, -75.0),  # hits 3 exact duplicates + 2 equidistant ±1 deg ties!
            ]
            for q_la, q_lo in queries:
                full_d = dromic.rhumb_distance(q_la, q_lo, lats, lons)

                # within_radius
                idx_r, d_r = tbl_np.within_radius(q_la, q_lo, 2_000_000.0, metric="rhumb")
                ref_mask = np.flatnonzero(full_d <= 2_000_000.0)
                ref_ord = ref_mask[np.argsort(full_d[ref_mask], kind="mergesort")]
                assert np.all(np.isfinite(d_r))
                np.testing.assert_array_equal(idx_r, ref_ord)
                np.testing.assert_allclose(d_r, full_d[ref_ord], rtol=0.0, atol=2.5e-8)

                # nearest_k
                idx_k, d_k = tbl_np.nearest_k(q_la, q_lo, 10, metric="rhumb")
                valid_idx = np.flatnonzero(np.isfinite(full_d))
                ref_k = valid_idx[np.argsort(full_d[valid_idx], kind="mergesort")[:10]]
                assert idx_k.shape == (10,) and np.all(np.isfinite(d_k))
                np.testing.assert_allclose(d_k, full_d[ref_k], rtol=0.0, atol=2.5e-8)
                # Exact tie-breaking check for the (35.0, -75.0) duplicate cluster
                if q_la == 35.0 and q_lo == -75.0:
                    dup_start = v - 5
                    assert idx_k[:3].tolist() == [dup_start, dup_start + 1, dup_start + 2]
                    assert np.all(d_k[:3] == 0.0)
                    # Symmetric ±1 deg points are equidistant -> ascending index tie-break!
                    if d_k[3] == d_k[4]:
                        assert int(idx_k[3]) < int(idx_k[4])

            # k > n_valid MUST return exactly n_valid finite rows (never inf/nan rows!)
            n_valid = int(
                np.count_nonzero(np.isfinite(dromic.rhumb_distance(0.0, 0.0, lats, lons)))
            )
            assert n_valid < v
            all_k_idx, all_k_d = tbl_np.nearest_k(0.0, 0.0, v + 50, metric="rhumb")
            assert all_k_idx.shape == (n_valid,) and all_k_d.shape == (n_valid,)
            assert np.all(np.isfinite(all_k_d))

            # Edge cases on spatial queries
            all_bad = dromic.RhumbPointTable([95.0, np.nan, 10.0], [0.0, 0.0, np.inf])
            assert all_bad.nearest_k(0.0, 0.0, 3, metric="rhumb")[0].size == 0
            assert all_bad.within_radius(0.0, 0.0, 1e7, metric="rhumb")[0].size == 0
            e_tbl = dromic.RhumbPointTable([], [])
            assert e_tbl.within_radius(0.0, 0.0, 1000.0)[0].size == 0
            assert e_tbl.nearest_k(0.0, 0.0, 5)[0].size == 0
            assert tbl_np.nearest_k(0.0, 0.0, 0)[0].size == 0
            assert tbl_np.within_radius(95.0, 0.0, 1000.0)[0].size == 0
            assert tbl_np.nearest_k(95.0, 0.0, 5)[0].size == 0

            # Bounds & type checks
            with pytest.raises(IndexError):
                tbl_np.distance_edges([-1], [0])
            with pytest.raises(IndexError):
                tbl_np.distance_edges([0], [v])
            with pytest.raises(TypeError):
                tbl_np.distance_edges([0.5], [0])

    # 3. Query Rust-built table back under `"numpy"` (reverse cross-backend check)
    with dromic.rhumb_backend("numpy"):
        np_from_rs_d = tbl_rs.distance_edges(u_idx, v_idx)
        np.testing.assert_allclose(np_from_rs_d, ref_e_d, rtol=0.0, atol=2.5e-8, equal_nan=True)


def test_rust_rhumb_nearest_on_path_parity_and_adversarial_safeguards() -> None:
    """`rhumb_nearest_on_path` under Rust matches brute force, lon=3.6e18, & wrap-zero legs."""
    _require_rust()
    rng = np.random.default_rng(20261219)

    # 1. Antimeridian + high-latitude + duplicate-vertex polyline (M=120)
    m = 120
    t = np.linspace(0.0, 1.0, m)
    lats = 20.0 + 62.0 * np.sin(math.pi * t)
    lons = ((160.0 + 45.0 * t + 180.0) % 360.0) - 180.0
    lats[25], lons[25] = lats[24], lons[24]  # duplicate vertex

    q_lats = np.array([35.0, 75.0, 81.5, 22.0, -10.0, 45.0, 60.0, 80.0], dtype=np.float64)
    q_lons = np.array([179.9, -175.0, -165.0, 161.0, 170.0, 178.0, -179.5, -170.0])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with dromic.rhumb_backend("numpy"):
            np_idx, np_xtd, np_atd = dromic.rhumb_nearest_on_path(lats, lons, q_lats, q_lons)

        with dromic.rhumb_backend("rust", parallel=False):
            r1_idx, r1_xtd, r1_atd = dromic.rhumb_nearest_on_path(lats, lons, q_lats, q_lons)
        with dromic.rhumb_backend("rust", parallel=True, parallel_threshold=2):
            rm_idx, rm_xtd, rm_atd = dromic.rhumb_nearest_on_path(lats, lons, q_lats, q_lons)

        np.testing.assert_array_equal(r1_idx, rm_idx)
        np.testing.assert_array_equal(r1_xtd, rm_xtd)
        np.testing.assert_array_equal(r1_atd, rm_atd)
        np.testing.assert_array_equal(rm_idx, np_idx)
        np.testing.assert_allclose(rm_xtd, np_xtd, rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(rm_atd, np_atd, rtol=0.0, atol=1e-4)

        with dromic.rhumb_backend("rust", parallel=True, parallel_threshold=2):
            # Scalar query parity vs brute-force rhumb_cross_track
            for qi in range(q_lats.size):
                s_idx, s_xtd, s_atd = dromic.rhumb_nearest_on_path(
                    lats, lons, float(q_lats[qi]), float(q_lons[qi])
                )
                assert s_idx == int(rm_idx[qi])
                assert abs(s_xtd - float(rm_xtd[qi])) < 1e-6
                assert abs(s_atd - float(rm_atd[qi])) < 1e-6
                all_x, _ = dromic.rhumb_cross_track(
                    lats[:-1],
                    lons[:-1],
                    lats[1:],
                    lons[1:],
                    float(q_lats[qi]),
                    float(q_lons[qi]),
                    clamp=True,
                )
                assert abs(abs(s_xtd) - float(np.nanmin(np.abs(all_x)))) < 1e-4

            # 2. Larger M=400, Q=32 polyline verifying 0 false pruning by Schur-Bow ECEF prefilter
            t_big = np.linspace(0.0, 1.0, 400)
            la_big_p = -60.0 + 125.0 * t_big + 5.0 * np.sin(8.0 * math.pi * t_big)
            lo_big_p = ((-170.0 + 340.0 * t_big + 180.0) % 360.0) - 180.0
            qb_la = rng.uniform(-70.0, 75.0, 32)
            qb_lo = rng.uniform(-180.0, 180.0, 32)
            b_idx, b_xtd, _ = dromic.rhumb_nearest_on_path(la_big_p, lo_big_p, qb_la, qb_lo)
            for qi in range(32):
                ref_x, _ = dromic.rhumb_cross_track(
                    la_big_p[:-1],
                    lo_big_p[:-1],
                    la_big_p[1:],
                    lo_big_p[1:],
                    float(qb_la[qi]),
                    float(qb_lo[qi]),
                    clamp=True,
                )
                assert abs(abs(float(b_xtd[qi])) - float(np.nanmin(np.abs(ref_x)))) < 1e-3
                assert 0 <= int(b_idx[qi]) < 399

            # 3. Spiraling polar rhumb polyline (85..89.8N)
            p_lats = np.linspace(85.0, 89.8, 20)
            p_lons = np.linspace(-170.0, 170.0, 20)
            pr_i, pr_x, _ = dromic.rhumb_nearest_on_path(p_lats, p_lons, 88.5, 10.0)
            ref_px, _ = dromic.rhumb_cross_track(
                p_lats[:-1], p_lons[:-1], p_lats[1:], p_lons[1:], 88.5, 10.0, clamp=True
            )
            assert 0 <= pr_i < 19
            assert abs(abs(pr_x) - float(np.nanmin(np.abs(ref_px)))) < 1e-3

            # 4. Adversarial safeguard: lon = 3.6e18 (must not false-prune!)
            la_huge = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=np.float64)
            lo_huge = np.array([3.6e18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            hi, hx, _ = dromic.rhumb_nearest_on_path(la_huge, lo_huge, 0.0, 0.0)
            assert hi == 0 and abs(hx) < 1e-5
            hi_b, hx_b, _ = dromic.rhumb_nearest_on_path(
                la_huge, lo_huge, np.array([0.0]), np.array([3.6e18])
            )
            assert int(hi_b[0]) == 0 and abs(float(hx_b[0])) < 1e-5

            # 5. Adversarial safeguard: (30, 0) -> (30, 360) wrap-zero leg must NOT poison with NaN!
            la_wrap = np.array([30.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0], dtype=np.float64)
            lo_wrap = np.array([0.0, 360.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            wi, wx, _ = dromic.rhumb_nearest_on_path(la_wrap, lo_wrap, 29.99, 0.0)
            assert wi == 0 and math.isfinite(wx) and abs(abs(wx) - 1108.5) < 5.0
            wi_b, wx_b, _ = dromic.rhumb_nearest_on_path(
                la_wrap, lo_wrap, np.array([29.99]), np.array([0.0])
            )
            assert int(wi_b[0]) == 0 and math.isfinite(float(wx_b[0]))
            assert abs(abs(float(wx_b[0])) - 1108.5) < 5.0

            # 6. Invalid NaN vertex in polyline & invalid query point
            la_inv = lats[:12].copy()
            lo_inv = lons[:12].copy()
            la_inv[5] = np.nan
            ri_inv, rx_inv, _ = dromic.rhumb_nearest_on_path(la_inv, lo_inv, 30.0, 165.0)
            assert ri_inv >= 0 and math.isfinite(rx_inv)

            qi_bad, qx_bad, qa_bad = dromic.rhumb_nearest_on_path(
                lats[:12], lons[:12], np.array([30.0, 95.0]), np.array([165.0, 0.0])
            )
            assert int(qi_bad[0]) >= 0 and math.isfinite(float(qx_bad[0]))
            assert int(qi_bad[1]) == -1 and math.isnan(float(qx_bad[1]))
            assert math.isnan(float(qa_bad[1]))

            # 7. Trans-oceanic leg (> 12.5 Mm chord) must not be falsely pruned
            la_trans = np.array([0.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64)
            lo_trans = np.array([0.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0])
            ti, tx, _ = dromic.rhumb_nearest_on_path(la_trans, lo_trans, 0.1, 75.0)
            assert (
                ti == 0 and abs(abs(tx) - dromic.rhumb_distance_scalar(0.0, 75.0, 0.1, 75.0)) < 1.0
            )


# ---------------------------------------------------------------------------
# 5. DROMIC_BACKEND=rust Activation, Unified Backend API & contextvars Isolation
# ---------------------------------------------------------------------------


def test_rust_env_var_activation_and_unified_backend_api() -> None:
    """`DROMIC_BACKEND=rust` activates Rust cleanly; `set_backend`/`backend` nest & restore."""
    _require_rust()

    # 1. Fresh subprocess with DROMIC_BACKEND=rust
    code_rust = (
        "import sys, dromic; "
        "assert dromic.get_rhumb_backend() == 'rust'; "
        "assert dromic.get_backend() == 'rust'; "
        "assert 'dromic_rs' in sys.modules; "
        "assert 'numba' not in sys.modules; "
        "assert 'pyproj' not in sys.modules; "
        "az, s = dromic.rhumb_inverse(36.85, -76.29, 50.11, -5.53); "
        "assert 5_000_000.0 < s < 6_000_000.0 and 0.0 <= az < 360.0"
    )
    proc_rust = subprocess.run(
        [sys.executable, "-c", code_rust],
        env=_clean_env(DROMIC_BACKEND="rust"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_rust.returncode == 0, f"DROMIC_BACKEND=rust failed:\n{proc_rust.stderr}"

    # 2. Fresh subprocess with DROMIC_BACKEND=numpy stays lazy (numpy, numpy)
    code_np = (
        "import sys, dromic; "
        "assert dromic.get_rhumb_backend() == 'numpy'; "
        "assert dromic.get_geodesic_backend() == 'numpy'; "
        "assert dromic.get_backend() == 'numpy'; "
        "assert not ({'dromic_rs', 'numba', 'pyproj'} & set(sys.modules))"
    )
    proc_np = subprocess.run(
        [sys.executable, "-c", code_np],
        env=_clean_env(DROMIC_BACKEND="numpy"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_np.returncode == 0, f"DROMIC_BACKEND=numpy failed:\n{proc_np.stderr}"

    # 3. In-process set_backend / get_backend / backend() nesting, exceptions & validation
    orig_be = dromic.get_rhumb_backend()
    orig_geod = dromic.get_geodesic_backend()
    orig_par, orig_thr = dromic.get_numba_parallel()
    try:
        dromic.set_backend("numpy")
        assert dromic.get_backend() == "numpy" and dromic.get_rhumb_backend() == "numpy"

        with dromic.backend("rust", parallel=False, parallel_threshold=2_048):
            assert dromic.get_backend() == "rust" and dromic.get_rhumb_backend() == "rust"
            assert dromic.get_numba_parallel() == (False, 2_048)
            with dromic.backend("numpy"):
                assert dromic.get_backend() == "numpy"
            assert dromic.get_backend() == "rust"

        assert dromic.get_backend() == "numpy"

        with pytest.raises(RuntimeError, match="sentinel"), dromic.backend("rust"):
            assert dromic.get_backend() == "rust"
            raise RuntimeError("sentinel")
        assert dromic.get_backend() == "numpy"

        with pytest.raises(ValueError):
            dromic.set_backend("bogus")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dromic.backend("rust", parallel_threshold=0)
    finally:
        dromic.set_rhumb_backend(orig_be, parallel=orig_par, parallel_threshold=orig_thr)
        dromic.set_geodesic_backend(orig_geod)


def test_rust_contextvars_thread_and_asyncio_isolation() -> None:
    """`with dromic.backend('rust'):` is isolated across 8 threads & interleaved coroutines."""
    _require_rust()

    orig_be = dromic.get_rhumb_backend()
    orig_geod = dromic.get_geodesic_backend()
    orig_par, orig_thr = dromic.get_numba_parallel()
    rng = np.random.default_rng(20261220)
    n = 256
    la1 = rng.uniform(-80.0, 80.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-80.0, 80.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    dists = np.linspace(0.0, 2e6, 128)
    v_lats = rng.uniform(-80.0, 80.0, 64)
    v_lons = rng.uniform(-180.0, 180.0, 64)
    u_idx = rng.integers(0, 64, 128)
    v_idx = rng.integers(0, 64, 128)

    try:
        dromic.set_backend("numpy", parallel=True, parallel_threshold=512)
        ref_az, ref_s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
        ref_sc = dromic.rhumb_inverse_scalar(36.85, -76.29, 50.11, -5.53)
        line = dromic.RhumbLine(36.85, -76.29, 62.5)
        p1 = dromic.RhumbPoint(36.85, -76.29)
        p2 = dromic.RhumbPoint(50.11, -5.53)
        tbl = dromic.RhumbPointTable(v_lats, v_lons)
        ref_line = line.position(dists)
        ref_tbl_d = tbl.distance_edges(u_idx, v_idx)
        ref_mars = dromic.MARS.rhumb_distance(la1[:64], lo1[:64], la2[:64], lo2[:64])

        # 1. 8 concurrent threads with independent scoped backends
        barrier = threading.Barrier(8)

        def _worker(tid: int) -> int:
            barrier.wait(timeout=10.0)
            checks = 0
            for it in range(50):
                mode = (tid + it) % 3
                if mode == 2:
                    assert dromic.get_backend() == "numpy"
                    az, s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
                else:
                    want = "rust" if mode == 0 else "numpy"
                    with dromic.backend(want, parallel=bool(tid & 1)):  # type: ignore[arg-type]
                        assert dromic.get_backend() == want
                        assert dromic.get_rhumb_backend() == want
                        assert dromic.get_numba_parallel()[0] is bool(tid & 1)
                        az, s = dromic.rhumb_inverse(la1, lo1, la2, lo2)
                        sc = dromic.rhumb_inverse_scalar(36.85, -76.29, 50.11, -5.53)
                        assert abs(sc[1] - ref_sc[1]) <= 2.5e-8
                        gl = line.position(dists)
                        np.testing.assert_allclose(gl[0], ref_line[0], rtol=0.0, atol=1e-11)
                        assert abs(p1.distance_to(p2) - ref_sc[1]) <= 2.5e-8
                        np.testing.assert_allclose(
                            tbl.distance_edges(u_idx, v_idx), ref_tbl_d, rtol=0.0, atol=2.5e-8
                        )
                        np.testing.assert_allclose(
                            dromic.MARS.rhumb_distance(la1[:64], lo1[:64], la2[:64], lo2[:64]),
                            ref_mars,
                            rtol=0.0,
                            atol=2.5e-8,
                        )
                        assert dromic.get_backend() == want
                assert _ang_err_max(az, ref_az) <= 1e-11
                np.testing.assert_allclose(s, ref_s, rtol=0.0, atol=2.5e-8)
                checks += 1
            return checks

        with ThreadPoolExecutor(max_workers=8) as pool:
            counts = [f.result() for f in [pool.submit(_worker, i) for i in range(8)]]
        assert counts == [50] * 8
        assert dromic.get_backend() == "numpy"
        assert dromic._ACTIVE_CTX_COUNT == 0

        # 2. Interleaved coroutine / asyncio Task contextvars isolation (socket-free stepper)
        @types.coroutine
        def _yield() -> Iterator[None]:
            yield None

        async def _task(want: str, steps: int) -> list[str]:
            seen: list[str] = []
            with dromic.backend(want):  # type: ignore[arg-type]
                for _ in range(steps):
                    await _yield()
                    seen.append(dromic.get_backend())
                    d = dromic.rhumb_distance_scalar(36.85, -76.29, 50.11, -5.53)
                    assert abs(d - ref_sc[1]) <= 2.5e-8
            seen.append(dromic.get_backend())
            return seen

        specs = [("rust", 5), ("numpy", 7), ("rust", 4), ("numpy", 3)]
        running = [(contextvars.copy_context(), _task(w, st)) for w, st in specs]
        results: list[list[str] | None] = [None] * len(running)
        pending = list(range(len(running)))
        while pending:
            for idx in list(pending):
                ctx, coro = running[idx]
                try:
                    ctx.run(coro.send, None)
                except StopIteration as stop:
                    results[idx] = stop.value
                    pending.remove(idx)
            # Driver context stays untouched
            assert dromic.get_backend() == "numpy"

        assert results[0] == ["rust"] * 5 + ["numpy"]
        assert results[1] == ["numpy"] * 7 + ["numpy"]
        assert results[2] == ["rust"] * 4 + ["numpy"]
        assert results[3] == ["numpy"] * 3 + ["numpy"]
        assert dromic._ACTIVE_CTX_COUNT == 0
    finally:
        dromic.set_rhumb_backend(orig_be, parallel=orig_par, parallel_threshold=orig_thr)
        dromic.set_geodesic_backend(orig_geod)
