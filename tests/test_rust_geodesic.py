"""Adversarial verification & release-gate suite for Milestone 2 Rust Karney Geodesics & Geometry.

Lazy-import isolation, `backend="auto"`, zero-dependency GIS `(lon, lat)` interop, and
`dromic-core` safe-Rust (`unsafe` quarantine on `geodesic/` & `geometry/`) run unconditionally.
Runtime Rust geodesic/geometry execution tests cleanly skip via `_require_rust_m2()` when
`dromic_rs` (ABI v2+) is unavailable.
"""

from __future__ import annotations

import builtins
import contextvars
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import threading
import types
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
from numpy.typing import NDArray
from tests._exact_wgs84_oracle import surface_error_m

import dromic
from dromic._math import ang_diff, wrap_lon180

try:
    import pyproj
except ImportError:  # zero-pyproj CI job (`test-numpy-only`, free-threaded legs)
    pyproj = None

HAS_PYPROJ = pyproj is not None
requires_pyproj = pytest.mark.skipif(not HAS_PYPROJ, reason="pyproj not installed")
# Reference geodesic backend: pyproj.Geod (GeographicLib C) when installed, else the
# pure-NumPy Karney port (<= 15 nm vs GeographicLib).
_REF_GEOD = "pyproj" if HAS_PYPROJ else "numpy"

ROOT = Path(__file__).resolve().parents[1]
RUST_CORE_SRC = ROOT / "rust" / "crates" / "dromic-core" / "src"

FloatArray = NDArray[np.float64]

_WGS84_PYPROJ = pyproj.Geod(ellps="WGS84") if HAS_PYPROJ else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_rust_m2() -> Any:
    """Import `dromic_rs` and require M2 ABI (`>= 2`), else skip cleanly."""
    mod: Any = pytest.importorskip("dromic_rs")
    abi = int(getattr(mod, "__abi_version__", 0))
    if abi < 2:
        pytest.skip(f"dromic_rs ABI v{abi} < 2 (Milestone 2 geodesic bindings not built)")
    return mod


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


def _strip_rust_comments_and_strings(src: str) -> str:
    """Strip Rust line/nested-block comments, string literals, raw strings, and char literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            out.append(" ")
            continue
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


def _assert_canonical_zeros(arr: FloatArray, label: str) -> None:
    zeros = arr == 0.0
    if np.any(zeros):
        assert np.all(~np.signbit(arr[zeros])), f"{label}: non-canonical -0.0"


def _assert_geod_inv_parity(
    got_az1: FloatArray,
    got_az2: FloatArray,
    got_s12: FloatArray,
    ref_az1: FloatArray,
    ref_az2: FloatArray,
    ref_s12: FloatArray,
    *,
    max_s_m: float = 1.5e-8,
    max_az_deg: float = 1e-9,
    skip_antipodal_az: builtins.bool = True,
    label: str = "",
) -> None:
    assert got_az1.shape == ref_az1.shape, f"{label}: azi1 shape mismatch"
    assert got_az2.shape == ref_az2.shape, f"{label}: azi2 shape mismatch"
    assert got_s12.shape == ref_s12.shape, f"{label}: s12 shape mismatch"
    assert got_az1.dtype == np.float64 and got_az2.dtype == np.float64
    assert got_s12.dtype == np.float64
    assert np.array_equal(np.isnan(got_az1), np.isnan(ref_az1)), f"{label}: azi1 NaN mismatch"
    assert np.array_equal(np.isnan(got_az2), np.isnan(ref_az2)), f"{label}: azi2 NaN mismatch"
    assert np.array_equal(np.isnan(got_s12), np.isnan(ref_s12)), f"{label}: s12 NaN mismatch"

    fin_s = np.isfinite(ref_s12)
    if np.any(fin_s):
        _assert_canonical_zeros(got_s12[fin_s], f"{label}.s12")
        s_err = np.abs(got_s12[fin_s] - ref_s12[fin_s])
        worst_s = float(np.max(s_err))
        assert worst_s <= max_s_m, f"{label}: max s12 err {worst_s:.3e} m > {max_s_m:.3e} m"

    fin_a = np.isfinite(ref_az1) & np.isfinite(ref_az2) & fin_s
    if np.any(fin_a):
        assert np.all((got_az1[fin_a] >= 0.0) & (got_az1[fin_a] < 360.0)), f"{label}: az1 range"
        assert np.all((got_az2[fin_a] >= 0.0) & (got_az2[fin_a] < 360.0)), f"{label}: az2 range"
        _assert_canonical_zeros(got_az1[fin_a], f"{label}.azi1")
        _assert_canonical_zeros(got_az2[fin_a], f"{label}.azi2")
        az_mask = fin_a & (ref_s12 > 1e-4)
        if skip_antipodal_az:
            az_mask = az_mask & (ref_s12 < 19_980_000.0)
        if np.any(az_mask):
            s_az = ref_s12[az_mask]
            # Strict <= max_az_deg for legs >= 100 m; for sub-100 m legs enforce
            # <= 5 nanometers lateral arc error (cross-OS libm / Apple Clang fmsub
            # on sbet2*cbet1 - cbet2*sbet1 gives ~0.1 nanometer lateral delta on 0.4 m legs).
            az_tol = np.where(
                s_az >= 100.0,
                max_az_deg,
                np.maximum(max_az_deg, np.degrees(5e-9 / s_az)),
            )
            d1 = np.abs(ang_diff(got_az1[az_mask], ref_az1[az_mask]))
            d2 = np.abs(ang_diff(got_az2[az_mask], ref_az2[az_mask]))
            assert bool(np.all(d1 <= az_tol)), (
                f"{label}: azi1 err {float(np.max(d1)):.3e} deg exceeded tol "
                f"(worst ratio {float(np.max(d1 / az_tol)):.3f}x)"
            )
            assert bool(np.all(d2 <= az_tol)), (
                f"{label}: azi2 err {float(np.max(d2)):.3e} deg exceeded tol "
                f"(worst ratio {float(np.max(d2 / az_tol)):.3f}x)"
            )


def _assert_geod_dir_parity(
    got_la: FloatArray,
    got_lo: FloatArray,
    got_az2: FloatArray,
    ref_la: FloatArray,
    ref_lo: FloatArray,
    ref_az2: FloatArray,
    *,
    max_pos_m: float = 1.5e-8,
    max_az_deg: float = 1e-9,
    label: str = "",
) -> None:
    assert got_la.shape == ref_la.shape, f"{label}: lat2 shape mismatch"
    assert got_lo.shape == ref_lo.shape, f"{label}: lon2 shape mismatch"
    assert got_az2.shape == ref_az2.shape, f"{label}: azi2 shape mismatch"
    assert np.array_equal(np.isnan(got_la), np.isnan(ref_la)), f"{label}: lat2 NaN mismatch"
    assert np.array_equal(np.isnan(got_lo), np.isnan(ref_lo)), f"{label}: lon2 NaN mismatch"
    assert np.array_equal(np.isnan(got_az2), np.isnan(ref_az2)), f"{label}: azi2 NaN mismatch"

    fin = np.isfinite(ref_la) & np.isfinite(ref_lo) & np.isfinite(ref_az2)
    if np.any(fin):
        assert np.all((got_lo[fin] >= -180.0) & (got_lo[fin] < 180.0)), f"{label}: lon2 range"
        assert np.all((got_az2[fin] >= 0.0) & (got_az2[fin] < 360.0)), f"{label}: az2 range"
        _assert_canonical_zeros(got_la[fin], f"{label}.lat2")
        _assert_canonical_zeros(got_lo[fin], f"{label}.lon2")
        _assert_canonical_zeros(got_az2[fin], f"{label}.azi2")
        pos_err = surface_error_m(got_la[fin], got_lo[fin], ref_la[fin], ref_lo[fin])
        worst_pos = float(np.max(pos_err))
        assert worst_pos <= max_pos_m, f"{label}: pos err {worst_pos:.3e} m > {max_pos_m:.3e} m"
        non_pole = fin & (np.abs(ref_la) < 89.9999)
        if np.any(non_pole):
            err_az = float(np.max(np.abs(ang_diff(got_az2[non_pole], ref_az2[non_pole]))))
            assert err_az <= max_az_deg, f"{label}: az2 err {err_az:.3e} deg > {max_az_deg:.3e} deg"


class _GeoObj:
    """Zero-dependency `__geo_interface__` geometry mock (no shapely required)."""

    def __init__(self, mapping: dict[str, Any]) -> None:
        self.__geo_interface__ = mapping


class _StrictSwapArray:
    """Minimal foreign Array API tensor refusing implicit `__array__` coercion."""

    class _XP:
        @staticmethod
        def stack(
            arrays: list[_StrictSwapArray] | tuple[_StrictSwapArray, ...], *, axis: int = 0
        ) -> _StrictSwapArray:
            return _StrictSwapArray(np.stack([a._a for a in arrays], axis=axis))

        @staticmethod
        def flip(
            x: _StrictSwapArray, *, axis: int | tuple[int, ...] | None = None
        ) -> _StrictSwapArray:
            return _StrictSwapArray(np.flip(x._a, axis=axis))

        @staticmethod
        def concat(
            arrays: list[_StrictSwapArray] | tuple[_StrictSwapArray, ...], *, axis: int = 0
        ) -> _StrictSwapArray:
            return _StrictSwapArray(np.concatenate([a._a for a in arrays], axis=axis))

        @staticmethod
        def asarray(obj: Any, *, dtype: Any = None, device: Any = None) -> _StrictSwapArray:
            val = obj._a if isinstance(obj, _StrictSwapArray) else obj
            return _StrictSwapArray(np.asarray(val, dtype=dtype))

    def __init__(self, a: np.ndarray[Any, Any]) -> None:
        self._a = np.asarray(a)

    def __array_namespace__(self, api_version: str | None = None) -> type[_StrictSwapArray._XP]:
        return _StrictSwapArray._XP

    def __array__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("Strict Array API tensor must not be coerced to NumPy.")

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self._a.shape)

    @property
    def ndim(self) -> int:
        return self._a.ndim

    @property
    def dtype(self) -> Any:
        return self._a.dtype

    def __getitem__(self, key: Any) -> _StrictSwapArray:
        return _StrictSwapArray(np.asarray(self._a[key]))

    def to_numpy(self) -> np.ndarray[Any, Any]:
        return self._a.copy()


# ---------------------------------------------------------------------------
# 1. Unconditional Lazy Isolation, `backend="auto"`, GIS Interop & Safe-Rust Audit
# ---------------------------------------------------------------------------


def test_m2_default_lazy_import_geodesic_controls_and_auto_backend() -> None:
    """Default import auto-activates Rust if installed, else numpy/pyproj; auto resolves."""
    # 1a. Default unset DROMIC_BACKEND without dromic_rs (with pyproj available): numpy/pyproj lazy
    code_no_rs = (
        "import importlib.util, sys\n"
        "sys.modules['dromic_rs'] = None\n"
        "has_pp = importlib.util.find_spec('pyproj') is not None\n"
        "import dromic\n"
        "assert dromic.get_backend() == 'numpy'\n"
        "assert dromic.get_rhumb_backend() == 'numpy'\n"
        "assert dromic.get_geodesic_backend() == ('pyproj' if has_pp else 'numpy')\n"
        "assert not ({'numba', 'pyproj', 'pygeodesy', 'pytest'} & set(sys.modules))\n"
        "pts = dromic.from_lonlat([[-76.29, 36.85], [-5.53, 50.11]])\n"
        "assert pts.shape == (2, 2) and pts[0, 0] == 36.85 and pts[0, 1] == -76.29\n"
        "back = dromic.to_lonlat(pts)\n"
        "assert back[0, 0] == -76.29 and back[0, 1] == 36.85\n"
        "dromic.rhumb_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "assert not ({'numba', 'pyproj'} & set(sys.modules))\n"
    )
    proc_no_rs = subprocess.run(
        [sys.executable, "-c", code_no_rs],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_no_rs.returncode == 0, f"Pure-Python M2 isolation failed:\n{proc_no_rs.stderr}"

    # 1a-ii. Unset DROMIC_BACKEND without dromic_rs AND without pyproj -> (numpy, numpy),
    #        and set_geodesic_backend('pyproj') raises actionable ImportError for dromic[pyproj]
    code_no_rs_no_pp = (
        "import sys\n"
        "sys.modules['dromic_rs'] = None\n"
        "sys.modules['pyproj'] = None\n"
        "import dromic\n"
        "assert dromic.get_rhumb_backend() == 'numpy'\n"
        "assert dromic.get_geodesic_backend() == 'numpy'\n"
        "dromic.geodesic_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "try:\n"
        "    dromic.set_geodesic_backend('pyproj')\n"
        "except ImportError as exc:\n"
        "    assert 'dromic[pyproj]' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('Expected ImportError when pyproj is unavailable')\n"
    )
    proc_nopp = subprocess.run(
        [sys.executable, "-c", code_no_rs_no_pp],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_nopp.returncode == 0, f"Zero-pyproj isolation failed:\n{proc_nopp.stderr}"

    # 1b. Default unset DROMIC_BACKEND on host: auto-Rust if dromic_rs installed, zero pyproj/numba
    code_default = (
        "import importlib.util, sys, dromic\n"
        "has_rs = importlib.util.find_spec('dromic_rs') is not None\n"
        "has_pp = importlib.util.find_spec('pyproj') is not None\n"
        "assert dromic.get_backend() == ('rust' if has_rs else 'numpy')\n"
        "assert dromic.get_rhumb_backend() == ('rust' if has_rs else 'numpy')\n"
        "assert dromic.get_geodesic_backend() == ("
        "'rust' if has_rs else ('pyproj' if has_pp else 'numpy'))\n"
        "assert not ({'numba', 'pyproj', 'pygeodesy', 'pytest'} & set(sys.modules))\n"
        "dromic.rhumb_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "if has_rs:\n"
        "    dromic.geodesic_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "assert not ({'numba', 'pyproj'} & set(sys.modules))\n"
    )
    proc_def = subprocess.run(
        [sys.executable, "-c", code_default],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_def.returncode == 0, f"Default M2 auto-Rust isolation failed:\n{proc_def.stderr}"

    # 1c. Explicit DROMIC_BACKEND=numpy activates (numpy, numpy) without importing dromic_rs/pyproj
    code_np_override = (
        "import sys, dromic\n"
        "assert dromic.get_backend() == 'numpy'\n"
        "assert dromic.get_rhumb_backend() == 'numpy'\n"
        "assert dromic.get_geodesic_backend() == 'numpy'\n"
        "assert not ({'dromic_rs', 'numba', 'pyproj', 'pygeodesy', 'pytest'} & set(sys.modules))\n"
        "dromic.geodesic_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "assert not ({'dromic_rs', 'numba', 'pyproj'} & set(sys.modules))\n"
    )
    proc_np = subprocess.run(
        [sys.executable, "-c", code_np_override],
        env=_clean_env(DROMIC_BACKEND="numpy"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_np.returncode == 0, f"DROMIC_BACKEND=numpy override failed:\n{proc_np.stderr}"

    # 2a. DROMIC_BACKEND=auto fallback without dromic_rs/numba -> (numpy, pyproj|numpy)
    code_auto_none = (
        "import importlib.util, sys\n"
        "sys.modules['dromic_rs'] = None\n"
        "sys.modules['numba'] = None\n"
        "has_pp = importlib.util.find_spec('pyproj') is not None\n"
        "import dromic\n"
        "assert dromic.get_rhumb_backend() == 'numpy'\n"
        "assert dromic.get_geodesic_backend() == ('pyproj' if has_pp else 'numpy')\n"
        "assert 'pyproj' not in sys.modules\n"
    )
    proc_an = subprocess.run(
        [sys.executable, "-c", code_auto_none],
        env=_clean_env(DROMIC_BACKEND="auto"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_an.returncode == 0, f"DROMIC_BACKEND=auto fallback failed:\n{proc_an.stderr}"

    # 2b. DROMIC_BACKEND=auto fallback without dromic_rs/numba/pyproj -> (numpy, numpy)
    code_auto_zero = (
        "import sys\n"
        "sys.modules['dromic_rs'] = None\n"
        "sys.modules['numba'] = None\n"
        "sys.modules['pyproj'] = None\n"
        "import dromic\n"
        "assert dromic.get_rhumb_backend() == 'numpy'\n"
        "assert dromic.get_geodesic_backend() == 'numpy'\n"
    )
    proc_az = subprocess.run(
        [sys.executable, "-c", code_auto_zero],
        env=_clean_env(DROMIC_BACKEND="auto"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_az.returncode == 0, (
        f"DROMIC_BACKEND=auto zero-opt fallback failed:\n{proc_az.stderr}"
    )

    # 3. DROMIC_BACKEND=auto fallback to numba when dromic_rs is unavailable
    code_auto_nb = (
        "import importlib.util, sys\n"
        "sys.modules['dromic_rs'] = None\n"
        "has_nb = importlib.util.find_spec('numba') is not None\n"
        "has_pp = importlib.util.find_spec('pyproj') is not None\n"
        "import dromic\n"
        "assert dromic.get_rhumb_backend() == ('numba' if has_nb else 'numpy')\n"
        "assert dromic.get_geodesic_backend() == ('pyproj' if has_pp else 'numpy')\n"
        "assert 'pyproj' not in sys.modules\n"
    )
    proc_nb = subprocess.run(
        [sys.executable, "-c", code_auto_nb],
        env=_clean_env(DROMIC_BACKEND="auto"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_nb.returncode == 0, f"DROMIC_BACKEND=auto numba fallback failed:\n{proc_nb.stderr}"

    # 4. In-process geodesic backend validation, GeodesicBackend literal & scoped restoration
    assert get_args(dromic.GeodesicBackend) == ("numpy", "pyproj", "rust")
    orig_r = dromic.get_rhumb_backend()
    orig_g = dromic.get_geodesic_backend()
    orig_par, orig_thr = dromic.get_numba_parallel()
    try:
        with pytest.raises(ValueError):
            dromic.set_geodesic_backend("invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dromic.geodesic_backend("invalid")  # type: ignore[arg-type]

        dromic.set_geodesic_backend("numpy")
        assert dromic.get_geodesic_backend() == "numpy"
        dromic.set_geodesic_backend(_REF_GEOD)
        assert dromic.get_geodesic_backend() == _REF_GEOD
        with dromic.backend("auto"):
            assert dromic.get_rhumb_backend() in ("rust", "numba", "numpy")
            assert dromic.get_geodesic_backend() in ("rust", "pyproj", "numpy")
        assert dromic.get_geodesic_backend() == _REF_GEOD
    finally:
        dromic.set_rhumb_backend(orig_r, parallel=orig_par, parallel_threshold=orig_thr)
        dromic.set_geodesic_backend(orig_g)


def test_m2_gis_lonlat_interop_and_matrix_order() -> None:
    """`from_lonlat`/`to_lonlat` (arrays, MaskedArray, Array API, `__geo_interface__`) & `order`."""
    # 1. 1-D, 2-D, 3-D, empty, float32, int64 round-trip & non-mutation
    p1d = np.array([-76.29, 36.85], dtype=np.float64)
    p1d_snap = p1d.copy()
    ll1d = dromic.from_lonlat(p1d)
    np.testing.assert_array_equal(p1d, p1d_snap)
    np.testing.assert_array_equal(ll1d, [36.85, -76.29])
    np.testing.assert_array_equal(dromic.to_lonlat(ll1d), p1d)

    p2d = np.array([[-76.29, 36.85], [-5.53, 50.11], [139.6503, 35.6762]], dtype=np.float64)
    ll2d = dromic.from_lonlat(p2d)
    assert ll2d.shape == (3, 2) and ll2d.dtype == np.float64
    np.testing.assert_array_equal(ll2d[:, 0], p2d[:, 1])
    np.testing.assert_array_equal(ll2d[:, 1], p2d[:, 0])
    np.testing.assert_array_equal(dromic.to_lonlat(ll2d), p2d)

    p3d = np.arange(24, dtype=np.float32).reshape(3, 4, 2)
    ll3d = dromic.from_lonlat(p3d)
    assert ll3d.shape == (3, 4, 2)
    np.testing.assert_array_equal(ll3d[..., 0], p3d[..., 1])
    np.testing.assert_array_equal(ll3d[..., 1], p3d[..., 0])
    np.testing.assert_array_equal(dromic.to_lonlat(ll3d), p3d)

    empty = np.empty((0, 2), dtype=np.float64)
    assert dromic.from_lonlat(empty).shape == (0, 2)
    assert dromic.to_lonlat(empty).shape == (0, 2)

    # 2. MaskedArray preserves masks across axis swap
    ma: Any = np.ma.masked_array(p2d, mask=[[False, True], [True, False], [False, False]])
    ma_ll: Any = dromic.from_lonlat(ma)
    assert isinstance(ma_ll, np.ma.MaskedArray)
    np.testing.assert_array_equal(ma_ll.mask, [[True, False], [False, True], [False, False]])
    ma_rt: Any = dromic.to_lonlat(ma_ll)
    assert isinstance(ma_rt, np.ma.MaskedArray)
    np.testing.assert_array_equal(ma_rt.mask, ma.mask)

    # 3. Foreign Array API tensor refuses __array__ coercion
    strict_in = _StrictSwapArray(p2d)
    strict_ll: Any = dromic.from_lonlat(strict_in)
    assert isinstance(strict_ll, _StrictSwapArray)
    np.testing.assert_array_equal(strict_ll.to_numpy(), ll2d)
    strict_rt: Any = dromic.to_lonlat(strict_ll)
    assert isinstance(strict_rt, _StrictSwapArray)
    np.testing.assert_array_equal(strict_rt.to_numpy(), p2d)

    # 4. Zero-dependency `__geo_interface__`: Point, MultiPoint, LineString, Polygon exterior
    g_pt = _GeoObj({"type": "Point", "coordinates": (-76.29, 36.85)})
    np.testing.assert_array_equal(dromic.from_lonlat(g_pt), [36.85, -76.29])

    g_mp = _GeoObj({"type": "MultiPoint", "coordinates": [(-76.29, 36.85), (-5.53, 50.11)]})
    np.testing.assert_array_equal(dromic.from_lonlat(g_mp), [[36.85, -76.29], [50.11, -5.53]])

    g_ls = _GeoObj(
        {
            "type": "LineString",
            "coordinates": [(-76.29, 36.85), (-40.0, 45.0), (-5.53, 50.11)],
        }
    )
    np.testing.assert_array_equal(
        dromic.from_lonlat(g_ls), [[36.85, -76.29], [45.0, -40.0], [50.11, -5.53]]
    )

    ring = [(0.0, 10.0), (2.0, 10.0), (2.0, 12.0), (0.0, 12.0), (0.0, 10.0)]
    g_poly = _GeoObj({"type": "Polygon", "coordinates": [ring]})
    np.testing.assert_array_equal(
        dromic.from_lonlat(g_poly),
        [[10.0, 0.0], [10.0, 2.0], [12.0, 2.0], [12.0, 0.0], [10.0, 0.0]],
    )

    with pytest.raises(ValueError):
        dromic.from_lonlat(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        dromic.to_lonlat(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        dromic.from_lonlat(_GeoObj({"type": "GeometryCollection", "geometries": []}))

    # 5. `order="lonlat"` on all 4 matrix APIs (rhumb & geodesic cdist/pdist)
    rng = np.random.default_rng(20260601)
    pts1_ll = np.column_stack([rng.uniform(-75.0, 75.0, 24), rng.uniform(-180.0, 180.0, 24)])
    pts2_ll = np.column_stack([rng.uniform(-75.0, 75.0, 18), rng.uniform(-180.0, 180.0, 18)])
    pts1_xy = dromic.to_lonlat(pts1_ll)
    pts2_xy = dromic.to_lonlat(pts2_ll)

    np.testing.assert_array_equal(
        dromic.rhumb_cdist(pts1_xy, pts2_xy, order="lonlat"),
        dromic.rhumb_cdist(pts1_ll, pts2_ll, order="latlon"),
    )
    np.testing.assert_array_equal(
        dromic.rhumb_pdist(pts1_xy, condensed=True, order="lonlat"),
        dromic.rhumb_pdist(pts1_ll, condensed=True),
    )
    np.testing.assert_array_equal(
        dromic.rhumb_pdist(pts1_xy, condensed=False, order="lonlat"),
        dromic.rhumb_pdist(pts1_ll, condensed=False),
    )
    np.testing.assert_array_equal(
        dromic.geodesic_cdist(pts1_xy, pts2_xy, order="lonlat"),
        dromic.geodesic_cdist(pts1_ll, pts2_ll),
    )
    np.testing.assert_array_equal(
        dromic.geodesic_pdist(pts1_xy, condensed=True, order="lonlat"),
        dromic.geodesic_pdist(pts1_ll, condensed=True),
    )
    np.testing.assert_array_equal(
        dromic.geodesic_pdist(pts1_xy, condensed=False, order="lonlat"),
        dromic.geodesic_pdist(pts1_ll, condensed=False),
    )
    bad_order: Any = "xy"
    with pytest.raises(ValueError):
        dromic.rhumb_cdist(pts1_ll, pts2_ll, order=bad_order)
    with pytest.raises(ValueError):
        dromic.geodesic_pdist(pts1_ll, order=bad_order)


def test_m2_dromic_core_geodesic_and_geometry_no_unsafe() -> None:
    """`dromic-core/src/geodesic/` and `geometry/` contain strictly zero `unsafe` code."""
    if not RUST_CORE_SRC.is_dir():
        pytest.skip("rust/crates/dromic-core/src not present")

    offenders: list[str] = []
    checked = 0
    for sub in ("geodesic", "geometry"):
        sub_dir = RUST_CORE_SRC / sub
        if not sub_dir.is_dir():
            continue
        for path in sorted(sub_dir.rglob("*.rs")):
            checked += 1
            stripped = _strip_rust_comments_and_strings(path.read_text(encoding="utf-8"))
            if re.search(r"\bunsafe\b", stripped) or re.search(
                r"allow\s*\([^)]*unsafe_code", stripped
            ):
                offenders.append(str(path.relative_to(ROOT)))

    assert not offenders, f"Forbidden unsafe code in geodesic/geometry modules: {offenders}"
    if (RUST_CORE_SRC / "geodesic").is_dir() or (RUST_CORE_SRC / "geometry").is_dir():
        assert checked >= 2


# ---------------------------------------------------------------------------
# 2. Zero-`pyproj`-Import Guarantee under Rust Backend (Subprocess Proof!)
# ---------------------------------------------------------------------------


def test_rust_geodesic_zero_pyproj_import_guarantee() -> None:
    """In `DROMIC_BACKEND=rust`, EVERY geodesic/geometry API runs without importing `pyproj`."""
    _require_rust_m2()

    exercise = (
        "import math, sys\n"
        "import numpy as np\n"
        "import dromic\n"
        "assert dromic.get_backend() == 'rust'\n"
        "assert dromic.get_rhumb_backend() == 'rust'\n"
        "assert dromic.get_geodesic_backend() == 'rust'\n"
        "assert 'dromic_rs' in sys.modules\n"
        "assert 'pyproj' not in sys.modules and 'numba' not in sys.modules\n"
        # Scalar & batch inverse/direct/distance/azimuth
        "az1, az2, s12 = dromic.geodesic_inverse(36.85, -76.29, 50.11, -5.53)\n"
        "assert 5_000_000.0 < s12 < 6_000_000.0\n"
        "assert abs(dromic.geodesic_distance_scalar(36.85, -76.29, 50.11, -5.53) - s12) < 1e-8\n"
        "assert abs(dromic.geodesic_azimuth_scalar(36.85, -76.29, 50.11, -5.53) - az1) < 1e-11\n"
        "la2, lo2, da2 = dromic.geodesic_direct(36.85, -76.29, az1, s12)\n"
        "assert abs(la2 - 50.11) < 1e-10 and abs(lo2 - (-5.53)) < 1e-10\n"
        "arr_la = np.linspace(-60.0, 60.0, 64)\n"
        "arr_lo = np.linspace(-150.0, 150.0, 64)\n"
        "dromic.geodesic_inverse(arr_la, arr_lo, arr_la[::-1], arr_lo[::-1])\n"
        "dromic.geodesic_direct(arr_la, arr_lo, np.full(64, 45.0), np.full(64, 50_000.0))\n"
        "dromic.geodesic_distance(arr_la, arr_lo, arr_la[::-1], arr_lo[::-1])\n"
        "dromic.geodesic_azimuth(arr_la, arr_lo, arr_la[::-1], arr_lo[::-1])\n"
        # Matrix, polyline, intermediate, polygon
        "pts = np.column_stack([arr_la[:16], arr_lo[:16]])\n"
        "dromic.geodesic_cdist(pts, pts[:8])\n"
        "dromic.geodesic_pdist(pts, condensed=True)\n"
        "dromic.geodesic_pdist(pts, condensed=False)\n"
        "dromic.geodesic_leg_lengths(arr_la[:16], arr_lo[:16])\n"
        "dromic.geodesic_path_length(arr_la[:16], arr_lo[:16])\n"
        "dromic.geodesic_intermediate(36.85, -76.29, 50.11, -5.53, n_points=10)\n"
        "dromic.geodesic_intermediate(36.85, -76.29, 50.11, -5.53, max_del_s=1_000_000.0)\n"
        "area, perim = dromic.geodesic_polygon_area_perimeter([0, 0, 1, 1], [0, 1, 1, 0])\n"
        "assert area > 1e10 and perim > 4e5\n"
        # GeodesicLine
        "gl, gs = dromic.GeodesicLine.from_inverse(36.85, -76.29, 50.11, -5.53)\n"
        "gl.position_scalar(500_000.0)\n"
        "gl.position(np.linspace(0.0, gs, 20))\n"
        "gl.sample_uniform(10, 50_000.0, include_start=True)\n"
        # Custom Ellipsoids
        "for ell in (dromic.GRS80, dromic.MARS, dromic.FAI_SPHERE):\n"
        "    ell.geodesic_inverse(10.0, 20.0, 30.0, 40.0)\n"
        "    ell.geodesic_direct(10.0, 20.0, 45.0, 100_000.0)\n"
        "    ell.geodesic_distance(arr_la[:16], arr_lo[:16], arr_la[16:32], arr_lo[16:32])\n"
        "    ell.geodesic_azimuth(arr_la[:16], arr_lo[:16], arr_la[16:32], arr_lo[16:32])\n"
        # Fused geometry: intersect, segment_intersect, cross_track, nearest_on_path
        "dromic.geodesic_intersect(0.0, 0.0, 45.0, 0.0, 10.0, 315.0)\n"
        "dromic.geodesic_intersect(np.array([0.0]), np.array([0.0]), np.array([45.0]), "
        "np.array([0.0]), np.array([10.0]), np.array([315.0]))\n"
        "dromic.geodesic_segment_intersect(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0)\n"
        "dromic.geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, 5.0, clamp=True)\n"
        "dromic.geodesic_cross_track("
        "0.0, 0.0, 0.0, 10.0, np.array([1.0, -1.0]), np.array([5.0, 5.0]))\n"
        "dromic.rhumb_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, 5.0, clamp=True)\n"
        "dromic.rhumb_cross_track("
        "0.0, 0.0, 0.0, 10.0, np.array([1.0, -1.0]), np.array([5.0, 5.0]))\n"
        "dromic.geodesic_nearest_on_path(arr_la[:16], arr_lo[:16], 10.0, 10.0)\n"
        "dromic.geodesic_nearest_on_path("
        "arr_la[:16], arr_lo[:16], np.array([10.0]), np.array([10.0]))\n"
        "dromic.rhumb_nearest_on_path(arr_la[:16], arr_lo[:16], 10.0, 10.0)\n"
        "dromic.rhumb_nearest_on_path("
        "arr_la[:16], arr_lo[:16], np.array([10.0]), np.array([10.0]))\n"
        # RhumbPointTable geodesic spatial queries
        "tbl = dromic.RhumbPointTable(arr_la, arr_lo)\n"
        "tbl.within_radius(0.0, 0.0, 2_000_000.0, metric='geodesic')\n"
        "tbl.nearest_k(0.0, 0.0, 5, metric='geodesic')\n"
        "assert 'pyproj' not in sys.modules, 'pyproj was unexpectedly imported!'\n"
        "assert 'numba' not in sys.modules\n"
    )
    proc_clean = subprocess.run(
        [sys.executable, "-c", exercise],
        env=_clean_env(DROMIC_BACKEND="rust"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_clean.returncode == 0, f"Zero-pyproj check failed:\n{proc_clean.stderr}"

    # Poison `sys.modules['pyproj'] = None` to prove hard zero-dependency execution
    poisoned = "import sys\nsys.modules['pyproj'] = None\n" + exercise.replace(
        "assert 'pyproj' not in sys.modules", "assert sys.modules.get('pyproj') is None"
    )
    proc_poison = subprocess.run(
        [sys.executable, "-c", poisoned],
        env=_clean_env(DROMIC_BACKEND="rust"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_poison.returncode == 0, f"Poisoned pyproj check failed:\n{proc_poison.stderr}"


# ---------------------------------------------------------------------------
# 3. 1,200,000 Stratified WGS84 Karney Geodesic Oracle vs `pyproj.Geod` + Cross-ISA
# ---------------------------------------------------------------------------


@requires_pyproj
def test_rust_geodesic_scale_1_2m_stratified_vs_pyproj_1t_mt() -> None:
    """1,200,000 stratified WGS84 pairs vs `pyproj.Geod`: <= 15 nanometers & 0-ULP 1T == MT."""
    _require_rust_m2()
    rng = np.random.default_rng(20260602)

    # 1. Global uniform: 300,000
    n_u = 300_000
    la1_u = np.rad2deg(np.arcsin(rng.uniform(-0.999999, 0.999999, n_u)))
    lo1_u = rng.uniform(-180.0, 180.0, n_u)
    la2_u = np.rad2deg(np.arcsin(rng.uniform(-0.999999, 0.999999, n_u)))
    lo2_u = rng.uniform(-180.0, 180.0, n_u)

    # 2. Short tactical legs (1e-3..100 m): 150,000
    n_s = 150_000
    la1_s = rng.uniform(-80.0, 80.0, n_s)
    lo1_s = rng.uniform(-180.0, 180.0, n_s)
    la2_s = la1_s + rng.uniform(-1e-3, 1e-3, n_s)
    lo2_s = lo1_s + rng.uniform(-1e-3, 1e-3, n_s)

    # 3. High-latitude & ultra-near-polar (90 - |lat| in [1e-10, 1.0]): 200,000
    n_p = 200_000
    sign_p = rng.choice([-1.0, 1.0], n_p)
    la1_p = sign_p * (90.0 - 10.0 ** rng.uniform(-10.0, 0.0, n_p))
    la2_p = sign_p * (90.0 - 10.0 ** rng.uniform(-10.0, 0.0, n_p))
    lo1_p = rng.uniform(-180.0, 180.0, n_p)
    lo2_p = rng.uniform(-180.0, 180.0, n_p)

    # 4. Antimeridian crossings + multi-revolution wrap offsets: 150,000
    n_a = 150_000
    la1_a = rng.uniform(-80.0, 80.0, n_a)
    la2_a = rng.uniform(-80.0, 80.0, n_a)
    lo1_a = 180.0 - rng.uniform(1e-8, 5.0, n_a) + 360.0 * rng.integers(-2, 3, n_a)
    lo2_a = -180.0 + rng.uniform(1e-8, 5.0, n_a) + 360.0 * rng.integers(-2, 3, n_a)

    # 5. Near-antipodal Astroid stress cases (lat2 ~ -lat1, dlon ~ 180 deg): 150,000
    n_ap = 150_000
    la1_ap = rng.uniform(-75.0, 75.0, n_ap)
    lo1_ap = rng.uniform(-180.0, 180.0, n_ap)
    la2_ap = np.clip(
        -la1_ap + rng.choice([-1.0, 1.0], n_ap) * 10.0 ** rng.uniform(-7.0, 0.3, n_ap),
        -89.9,
        89.9,
    )
    lo2_ap = wrap_lon180(
        lo1_ap + 180.0 + rng.choice([-1.0, 1.0], n_ap) * 10.0 ** rng.uniform(-7.0, 0.3, n_ap)
    )

    # 6. Equatorial & near-equatorial: 150,000
    n_eq = 150_000
    eq_zero = rng.random(n_eq) < 0.35
    la1_eq = np.where(eq_zero, 0.0, rng.uniform(-1e-4, 1e-4, n_eq))
    la2_eq = np.where(eq_zero, 0.0, rng.uniform(-1e-4, 1e-4, n_eq))
    lo1_eq = rng.uniform(-180.0, 180.0, n_eq)
    lo2_eq = wrap_lon180(lo1_eq + rng.choice([-1.0, 1.0], n_eq) * rng.uniform(0.0, 179.99, n_eq))

    # 7. [0, 360) NOAA/ERA5 grids + coincident & meridional pairs: 100,000
    n_g = 100_000
    la1_g = rng.uniform(-80.0, 80.0, n_g)
    lo1_g = rng.uniform(180.1, 359.9, n_g)
    la2_g = rng.uniform(-80.0, 80.0, n_g)
    lo2_g = rng.uniform(180.1, 359.9, n_g)
    # Inject 5% exact coincident & 5% exact meridional
    la2_g[:5_000] = la1_g[:5_000]
    lo2_g[:5_000] = lo1_g[:5_000]
    lo2_g[5_000:10_000] = lo1_g[5_000:10_000]

    lat1 = np.concatenate([la1_u, la1_s, la1_p, la1_a, la1_ap, la1_eq, la1_g])
    lon1 = np.concatenate([lo1_u, lo1_s, lo1_p, lo1_a, lo1_ap, lo1_eq, lo1_g])
    lat2 = np.concatenate([la2_u, la2_s, la2_p, la2_a, la2_ap, la2_eq, la2_g])
    lon2 = np.concatenate([lo2_u, lo2_s, lo2_p, lo2_a, lo2_ap, lo2_eq, lo2_g])
    assert lat1.shape == (1_200_000,)

    # Independent pyproj.Geod C reference
    with dromic.geodesic_backend(_REF_GEOD):
        ref_az1, ref_az2, ref_s12 = dromic.geodesic_inverse(lat1, lon1, lat2, lon2, threads=8)
        ref_dla, ref_dlo, ref_daz2 = dromic.geodesic_direct(lat1, lon1, ref_az1, ref_s12, threads=8)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with dromic.geodesic_backend("rust", parallel=False):
            az1_1t, az2_1t, s12_1t = dromic.geodesic_inverse(lat1, lon1, lat2, lon2, threads=1)
            dist_1t = dromic.geodesic_distance(lat1, lon1, lat2, lon2, threads=1)
            azi_1t = dromic.geodesic_azimuth(lat1, lon1, lat2, lon2, threads=1)
            dla_1t, dlo_1t, daz2_1t = dromic.geodesic_direct(
                lat1, lon1, ref_az1, ref_s12, threads=1
            )

        with dromic.geodesic_backend("rust", parallel=True, parallel_threshold=512):
            az1_mt, az2_mt, s12_mt = dromic.geodesic_inverse(lat1, lon1, lat2, lon2)
            dist_mt = dromic.geodesic_distance(lat1, lon1, lat2, lon2)
            azi_mt = dromic.geodesic_azimuth(lat1, lon1, lat2, lon2)
            dla_mt, dlo_mt, daz2_mt = dromic.geodesic_direct(lat1, lon1, ref_az1, ref_s12)

            # Direct round-trip using Rust's own (az1_mt, s12_mt) proves near-antipodal correctness!
            rt_la, rt_lo, _ = dromic.geodesic_direct(lat1, lon1, az1_mt, s12_mt)

    # 1T == MT bit-exact (0 ULP) determinism
    np.testing.assert_array_equal(az1_1t, az1_mt)
    np.testing.assert_array_equal(az2_1t, az2_mt)
    np.testing.assert_array_equal(s12_1t, s12_mt)
    np.testing.assert_array_equal(dist_1t, dist_mt)
    np.testing.assert_array_equal(dist_1t, s12_1t)
    np.testing.assert_array_equal(azi_1t, azi_mt)
    np.testing.assert_array_equal(azi_1t, az1_1t)
    np.testing.assert_array_equal(dla_1t, dla_mt)
    np.testing.assert_array_equal(dlo_1t, dlo_mt)
    np.testing.assert_array_equal(daz2_1t, daz2_mt)

    # Inverse & Direct <= 15 nanometers max vs pyproj.Geod
    _assert_geod_inv_parity(
        az1_mt,
        az2_mt,
        s12_mt,
        ref_az1,
        ref_az2,
        ref_s12,
        max_s_m=1.5e-8,
        max_az_deg=1e-9,
        label="1.2M_geod_inv",
    )
    _assert_geod_dir_parity(
        dla_mt,
        dlo_mt,
        daz2_mt,
        ref_dla,
        ref_dlo,
        ref_daz2,
        max_pos_m=1.5e-8,
        max_az_deg=1e-9,
        label="1.2M_geod_dir",
    )
    # Round-trip on ALL 1.2M pairs (including all 150k near-antipodal Astroid pairs!)
    rt_err = surface_error_m(rt_la, rt_lo, lat2, lon2)
    assert float(np.max(rt_err)) <= 1.5e-8, (
        f"1.2M round-trip pos error {float(np.max(rt_err)):.3e} m > 15 nanometers"
    )


def test_rust_geodesic_cross_isa_scalar_vs_avx2_bit_exact_determinism() -> None:
    """`DROMIC_SIMD=scalar` and host SIMD ISA (`avx2`) produce 0-ULP bit-identical geodesics."""
    _require_rust_m2()
    import dromic.rust as drs

    host_isa = drs.cpu_isa()
    target_simd = "avx2" if "avx2" in host_isa or "avx512" in host_isa else host_isa

    worker = (
        "import sys\n"
        "import numpy as np\n"
        "import dromic\n"
        "out_path = sys.argv[1]\n"
        "rng = np.random.default_rng(20260603)\n"
        "n = 10_000\n"
        "la1 = rng.uniform(-89.9, 89.9, n)\n"
        "lo1 = rng.uniform(-180.0, 360.0, n)\n"
        "la2 = rng.uniform(-89.9, 89.9, n)\n"
        "lo2 = rng.uniform(-180.0, 360.0, n)\n"
        "az = rng.uniform(0.0, 360.0, n)\n"
        "s = rng.uniform(-1e7, 1e7, n)\n"
        "la1[0], la2[0] = 90.0, -90.0\n"
        "la1[1], lo1[1], la2[1], lo2[1] = 30.0, 10.0, -29.999999, -169.999999\n"
        "la1[2] = 95.0\n"
        "az1, az2, s12 = dromic.geodesic_inverse(la1, lo1, la2, lo2)\n"
        "dla, dlo, daz = dromic.geodesic_direct(la1, lo1, az, s)\n"
        "pts = np.column_stack([la1[:64], lo1[:64]])\n"
        "pd = dromic.geodesic_pdist(pts, condensed=False)\n"
        "np.savez(out_path, az1=az1, az2=az2, s12=s12, dla=dla, dlo=dlo, daz=daz, pd=pd)\n"
    )

    with tempfile.TemporaryDirectory() as tmp:
        p_scalar = Path(tmp) / "scalar.npz"
        p_simd = Path(tmp) / "simd.npz"
        for isa_val, out_p in (("scalar", p_scalar), (target_simd, p_simd)):
            proc = subprocess.run(
                [sys.executable, "-c", worker, str(out_p)],
                env=_clean_env(DROMIC_BACKEND="rust", DROMIC_SIMD=isa_val),
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"Cross-ISA worker ({isa_val}) failed:\n{proc.stderr}"

        with np.load(p_scalar) as d_sc, np.load(p_simd) as d_si:
            for key in ("az1", "az2", "s12", "dla", "dlo", "daz", "pd"):
                np.testing.assert_array_equal(
                    d_sc[key],
                    d_si[key],
                    err_msg=f"Cross-ISA mismatch (scalar vs {target_simd}) on {key}",
                )


# ---------------------------------------------------------------------------
# 4. Corner Cases, Custom Ellipsoids, GeodesicLine, Polygons, Matrix, `f32`, `out=`
# ---------------------------------------------------------------------------


def test_rust_geodesic_corner_cases_antipodal_poles_dblmax_nan_empty() -> None:
    """Near-antipodal Astroid, exact poles, ±1e308, [0, 360), SIMD tails, NaN/Inf, n==0."""
    _require_rust_m2()

    cases = [
        (0.0, 0.0, 0.0, 180.0),  # exact equatorial antipodal
        (0.0, 0.0, 0.0, 179.999999),  # near-antipodal equatorial
        (0.0, 0.0, 0.001, 179.999),
        (30.0, 10.0, -30.0, -170.0),  # exact oblique antipodal
        (30.0, 10.0, -29.999999, -169.999999),  # near-antipodal Astroid
        (1.0, 0.0, -1.0, 179.5),
        (45.0, 0.0, -45.0, 179.9999),
        (89.999999, 0.0, -89.999999, 180.0),  # near-polar antipodal
        (90.0, 0.0, -90.0, 45.0),  # pole to pole
        (90.0, 10.0, 90.0, 90.0),  # coincident north pole
        (-90.0, 0.0, 0.0, 120.0),  # south pole to equator
        (0.0, 0.0, 90.0, 45.0),  # equator to north pole
        (-0.0, -0.0, -0.0, -0.0),  # canonical -0.0 coincident
        (0.0, 180.0, 0.0, -180.0),  # antimeridian coincident
        (10.0, 179.9, 10.0, -179.9),  # antimeridian crossing
        (10.0, 1e308, 20.0, -1e308),  # extreme ±1e308 longitudes
        (10.0, -1e308, 20.0, 1e308),
        (10.0, 540.0, 20.0, -540.0),
        (35.0, 200.0, 36.0, 350.0),  # [0, 360) NOAA grid
        (95.0, 0.0, 10.0, 10.0),  # invalid |lat| > 90
        (-90.0001, 0.0, 10.0, 10.0),
        (math.nan, 0.0, 10.0, 10.0),
        (10.0, math.inf, 20.0, 10.0),
        (10.0, 0.0, 20.0, -math.inf),
    ]
    a1 = np.array([c[0] for c in cases], dtype=np.float64)
    o1 = np.array([c[1] for c in cases], dtype=np.float64)
    a2 = np.array([c[2] for c in cases], dtype=np.float64)
    o2 = np.array([c[3] for c in cases], dtype=np.float64)

    with dromic.geodesic_backend(_REF_GEOD):
        p_az1, p_az2, p_s12 = dromic.geodesic_inverse(a1, o1, a2, o2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for use_par in (False, True):
            with dromic.geodesic_backend("rust", parallel=use_par, parallel_threshold=4):
                r_az1, r_az2, r_s12 = dromic.geodesic_inverse(a1, o1, a2, o2)
                r_dist = dromic.geodesic_distance(a1, o1, a2, o2)
                r_azi = dromic.geodesic_azimuth(a1, o1, a2, o2)
                np.testing.assert_array_equal(r_dist, r_s12)
                np.testing.assert_array_equal(r_azi, r_az1)
                _assert_geod_inv_parity(
                    r_az1, r_az2, r_s12, p_az1, p_az2, p_s12, label=f"corner_inv_par={use_par}"
                )

                # Scalar parity on every corner case
                for idx, (la1, lo1, la2, lo2) in enumerate(cases):
                    sc = dromic.geodesic_inverse_scalar(la1, lo1, la2, lo2)
                    assert all(type(v) is float for v in sc)
                    if math.isnan(float(p_s12[idx])):
                        assert all(math.isnan(v) for v in sc)
                    else:
                        assert abs(sc[2] - float(p_s12[idx])) <= 1.5e-8
                        assert dromic.geodesic_distance_scalar(la1, lo1, la2, lo2) == sc[2]
                        assert dromic.geodesic_azimuth_scalar(la1, lo1, la2, lo2) == sc[0]

        # Direct extreme s12 (multi-rev 5e7 m), negative s12, s12=0, ±1e308 lon/azi, poles
        dir_cases = [
            (37.5, 180.0, 123.4, 0.0),
            (35.0, -75.0, 42.0, -250_000.0),
            (0.0, 0.0, 90.0, 50_000_000.0),
            (45.0, 10.0, 35.0, 45_000_000.0),
            (90.0, 25.0, 180.0, 10_001_965.72931272),
            (-90.0, -120.0, 0.0, 5_000_000.0),
            (10.0, 1e308, 1e308, 1000.0),
            (10.0, -1e308, -1e308, 1000.0),
            (35.0, 220.0, 60.0, 500_000.0),
            (95.0, 0.0, 45.0, 1000.0),
            (10.0, 0.0, math.nan, 1000.0),
            (10.0, 0.0, 45.0, math.inf),
        ]
        da1 = np.array([c[0] for c in dir_cases], dtype=np.float64)
        do1 = np.array([c[1] for c in dir_cases], dtype=np.float64)
        daz = np.array([c[2] for c in dir_cases], dtype=np.float64)
        ds = np.array([c[3] for c in dir_cases], dtype=np.float64)
        with dromic.geodesic_backend(_REF_GEOD):
            pd_la, pd_lo, pd_az = dromic.geodesic_direct(da1, do1, daz, ds)
        with dromic.geodesic_backend("rust"):
            rd_la, rd_lo, rd_az = dromic.geodesic_direct(da1, do1, daz, ds)
            _assert_geod_dir_parity(rd_la, rd_lo, rd_az, pd_la, pd_lo, pd_az, label="corner_dir")

        # SIMD tail lengths 0..65 & strict lane independence
        rng = np.random.default_rng(20260604)
        for n in (0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65):
            la1_t = rng.uniform(-85.0, 85.0, n)
            lo1_t = rng.uniform(-180.0, 180.0, n)
            la2_t = rng.uniform(-85.0, 85.0, n)
            lo2_t = rng.uniform(-180.0, 180.0, n)
            az_t = rng.uniform(0.0, 360.0, n)
            s_t = rng.uniform(-5e6, 5e6, n)
            with dromic.geodesic_backend(_REF_GEOD):
                pi_t = dromic.geodesic_inverse(la1_t, lo1_t, la2_t, lo2_t)
                pd_t = dromic.geodesic_direct(la1_t, lo1_t, az_t, s_t)
            with dromic.geodesic_backend("rust", parallel=False):
                ri_1 = dromic.geodesic_inverse(la1_t, lo1_t, la2_t, lo2_t)
                rd_1 = dromic.geodesic_direct(la1_t, lo1_t, az_t, s_t)
            with dromic.geodesic_backend("rust", parallel=True, parallel_threshold=16):
                ri_m = dromic.geodesic_inverse(la1_t, lo1_t, la2_t, lo2_t)
                rd_m = dromic.geodesic_direct(la1_t, lo1_t, az_t, s_t)
            for g1, gm in zip(ri_1, ri_m, strict=True):
                np.testing.assert_array_equal(g1, gm)
            for g1, gm in zip(rd_1, rd_m, strict=True):
                np.testing.assert_array_equal(g1, gm)
            _assert_geod_inv_parity(*ri_1, *pi_t, label=f"tail_inv_{n}")
            _assert_geod_dir_parity(*rd_1, *pd_t, label=f"tail_dir_{n}")

        # Lane independence: poisoning neighbor lanes cannot perturb lane 17
        la1_b = rng.uniform(-80.0, 80.0, 64)
        lo1_b = rng.uniform(-180.0, 180.0, 64)
        la2_b = rng.uniform(-80.0, 80.0, 64)
        lo2_b = rng.uniform(-180.0, 180.0, 64)
        with dromic.geodesic_backend("rust", parallel=False):
            c0 = dromic.geodesic_inverse(la1_b, lo1_b, la2_b, lo2_b)
            la1_p, lo1_p = la1_b.copy(), lo1_b.copy()
            la1_p[:17] = 95.0
            lo1_p[18:24] = np.nan
            lo1_p[24:] = np.inf
            c1 = dromic.geodesic_inverse(la1_p, lo1_p, la2_b, lo2_b)
            assert c1[0][17] == c0[0][17] and c1[1][17] == c0[1][17] and c1[2][17] == c0[2][17]


def test_rust_geodesic_ellipsoids_line_intermediate_polygon_and_matrix() -> None:
    """Custom Ellipsoids (incl. sphere & prolate), GeodesicLine, intermediate, polygon, matrix."""
    _require_rust_m2()
    rng = np.random.default_rng(20260605)

    # 1. Custom Ellipsoids (WGS84, GRS80, CLARKE1866, MARS, MOON, FAI_SPHERE, prolate f=-0.005)
    prolate = dromic.Ellipsoid(6_378_137.0, -0.005, name="Prolate005")
    oblate = dromic.Ellipsoid(6_378_137.0, 0.01, name="Oblate01")
    bodies = [
        dromic.WGS84,
        dromic.GRS80,
        dromic.CLARKE1866,
        dromic.MARS,
        dromic.MOON,
        dromic.FAI_SPHERE,
        prolate,
        oblate,
    ]
    n = 256
    la1 = rng.uniform(-85.0, 85.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-85.0, 85.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    az = rng.uniform(0.0, 360.0, n)
    s12 = rng.uniform(-1e6, 2e6, n)
    la1[0], la2[0] = 90.0, -90.0
    la1[1], lo1[1], la2[1], lo2[1] = 20.0, 10.0, -19.999, -169.999
    la1[2] = 95.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for ell in bodies:
            with dromic.geodesic_backend(_REF_GEOD):
                p_inv = ell.geodesic_inverse(la1, lo1, la2, lo2)
                p_dir = ell.geodesic_direct(la1, lo1, az, s12)
                p_sc_i = ell.geodesic_inverse_scalar(36.85, -76.29, 50.11, -5.53)
                p_sc_d = ell.geodesic_direct_scalar(36.85, -76.29, 62.5, 500_000.0)

            with dromic.geodesic_backend("rust", parallel=False):
                r_inv1 = ell.geodesic_inverse(la1, lo1, la2, lo2)
                r_dir1 = ell.geodesic_direct(la1, lo1, az, s12)
            with dromic.geodesic_backend("rust", parallel=True, parallel_threshold=32):
                r_invm = ell.geodesic_inverse(la1, lo1, la2, lo2)
                r_dirm = ell.geodesic_direct(la1, lo1, az, s12)
                r_dist = ell.geodesic_distance(la1, lo1, la2, lo2)
                r_azi = ell.geodesic_azimuth(la1, lo1, la2, lo2)
                r_sc_i = ell.geodesic_inverse_scalar(36.85, -76.29, 50.11, -5.53)
                r_sc_d = ell.geodesic_direct_scalar(36.85, -76.29, 62.5, 500_000.0)
                assert ell.geodesic_distance_scalar(36.85, -76.29, 50.11, -5.53) == r_sc_i[2]
                assert ell.geodesic_azimuth_scalar(36.85, -76.29, 50.11, -5.53) == r_sc_i[0]

            for g1, gm in zip(r_inv1, r_invm, strict=True):
                np.testing.assert_array_equal(g1, gm)
            for g1, gm in zip(r_dir1, r_dirm, strict=True):
                np.testing.assert_array_equal(g1, gm)
            np.testing.assert_array_equal(r_dist, r_invm[2])
            np.testing.assert_array_equal(r_azi, r_invm[0])

            tol_m = 5e-8 if abs(ell.f) >= 0.009 else 1.5e-8
            _assert_geod_inv_parity(*r_invm, *p_inv, max_s_m=tol_m, label=f"ell_inv_{ell.name}")
            _assert_geod_dir_parity(*r_dirm, *p_dir, max_pos_m=tol_m, label=f"ell_dir_{ell.name}")
            assert abs(r_sc_i[2] - p_sc_i[2]) <= tol_m
            assert abs(r_sc_d[0] - p_sc_d[0]) <= 1e-11
            assert abs(math.remainder(r_sc_d[1] - p_sc_d[1], 360.0)) <= 1e-11

        # 2. GeodesicLine: position_scalar, position, sample_uniform, from_inverse, pickle
        dists = np.array([0.0, -0.0, 100.0, 500_000.0, -450_000.0, 1.5e7, np.nan, np.inf])
        with dromic.geodesic_backend(_REF_GEOD):
            gl_p, s_p = dromic.GeodesicLine.from_inverse(36.85, -76.29, 50.11, -5.53)
            p_pos = gl_p.position(dists)
            p_sc = gl_p.position_scalar(500_000.0)
            p_u_f = gl_p.sample_uniform(25, 200_000.0, include_start=False)
            p_u_t = gl_p.sample_uniform(25, 200_000.0, include_start=True)
        with dromic.geodesic_backend("rust"):
            gl_r, s_r = dromic.GeodesicLine.from_inverse(36.85, -76.29, 50.11, -5.53)
            assert abs(s_r - s_p) <= 1.5e-8
            assert pickle.loads(pickle.dumps(gl_r)) == gl_r
            r_pos = gl_r.position(dists)
            r_sc = gl_r.position_scalar(500_000.0)
            assert all(type(v) is float for v in r_sc)
            assert abs(r_sc[0] - p_sc[0]) < 1e-12
            assert abs(math.remainder(r_sc[1] - p_sc[1], 360.0)) < 1e-12
            _assert_geod_dir_parity(*r_pos, *p_pos, label="geod_line_pos")
            r_u_f = gl_r.sample_uniform(25, 200_000.0, include_start=False)
            r_u_t = gl_r.sample_uniform(25, 200_000.0, include_start=True)
            assert float(np.max(surface_error_m(*r_u_f, *p_u_f))) <= 1.5e-8
            assert float(np.max(surface_error_m(*r_u_t, *p_u_t))) <= 1.5e-8
            assert gl_r.sample_uniform(0, 1000.0)[0].shape == (0,)
            bad_gl = dromic.GeodesicLine(95.0, 0.0, 45.0)
            assert all(math.isnan(v) for v in bad_gl.position_scalar(1000.0))
            assert np.all(np.isnan(bad_gl.sample_uniform(4, 1000.0)[0]))

        # 3. geodesic_intermediate, geodesic_leg_lengths, geodesic_path_length
        with dromic.geodesic_backend(_REF_GEOD):
            pi_n = dromic.geodesic_intermediate(37.5, -122.4, 35.6762, 139.6503, n_points=50)
            pi_d = dromic.geodesic_intermediate(
                37.5, -122.4, 35.6762, 139.6503, max_del_s=500_000.0
            )
            p_legs = dromic.geodesic_leg_lengths(la1[3:100], lo1[3:100])
            p_plen = dromic.geodesic_path_length(la1[3:100], lo1[3:100])
        with dromic.geodesic_backend("rust"):
            ri_n = dromic.geodesic_intermediate(37.5, -122.4, 35.6762, 139.6503, n_points=50)
            ri_d = dromic.geodesic_intermediate(
                37.5, -122.4, 35.6762, 139.6503, max_del_s=500_000.0
            )
            assert float(np.max(surface_error_m(*ri_n, *pi_n))) <= 1.5e-8
            assert float(np.max(surface_error_m(*ri_d, *pi_d))) <= 1.5e-8
            assert dromic.geodesic_intermediate(0.0, 0.0, 1.0, 1.0, n_points=0)[0].shape == (0,)

            r_legs = dromic.geodesic_leg_lengths(la1[3:100], lo1[3:100])
            r_plen = dromic.geodesic_path_length(la1[3:100], lo1[3:100])
            np.testing.assert_allclose(r_legs, p_legs, rtol=0.0, atol=1.5e-8)
            assert abs(r_plen - p_plen) <= 1e-6
            assert dromic.geodesic_leg_lengths([], []).shape == (0,)
            assert dromic.geodesic_path_length([1.0], [2.0]) == 0.0

        # 4. geodesic_polygon_area_perimeter (box, CW/CCW, polar cap, antimeridian, invalid)
        poly_cases = [
            ([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]),  # 1x1 equatorial CCW
            ([1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]),  # CW
            ([80.0, 80.0, 80.0, 80.0], [0.0, 90.0, 180.0, -90.0]),  # encloses North Pole!
            ([-80.0, -80.0, -80.0, -80.0], [0.0, -90.0, 180.0, 90.0]),  # encloses South Pole!
            ([10.0, 10.0, 20.0, 20.0], [175.0, -175.0, -175.0, 175.0]),  # antimeridian box
            (
                (
                    20.0 + 15.0 * np.sin(np.linspace(0.0, 2.0 * math.pi, 60, endpoint=False))
                ).tolist(),
                (
                    -40.0 + 20.0 * np.cos(np.linspace(0.0, 2.0 * math.pi, 60, endpoint=False))
                ).tolist(),
            ),
        ]
        for pl, po in poly_cases:
            if HAS_PYPROJ:
                ref_a, ref_p = _WGS84_PYPROJ.polygon_area_perimeter(po, pl)
            else:
                with dromic.geodesic_backend("numpy"):
                    ref_a, ref_p = dromic.geodesic_polygon_area_perimeter(pl, po)
            with dromic.geodesic_backend("rust"):
                got_a, got_p = dromic.geodesic_polygon_area_perimeter(pl, po)
            assert type(got_a) is float and type(got_p) is float
            assert abs(got_p - ref_p) <= 1e-6 * max(1.0, ref_p / 1e7)
            assert abs(got_a - ref_a) <= max(1e-2, 1e-11 * abs(ref_a))
        with dromic.geodesic_backend("rust"):
            assert dromic.geodesic_polygon_area_perimeter([], []) == (0.0, 0.0)
            assert dromic.geodesic_polygon_area_perimeter([1.0], [2.0]) == (0.0, 0.0)
            na, np_ = dromic.geodesic_polygon_area_perimeter([0.0, 95.0, 1.0], [0.0, 1.0, 1.0])
            assert math.isnan(na) and math.isnan(np_)

        # 5. Streaming geodesic_pdist (0-ULP symmetry!) & geodesic_cdist
        for m in (0, 1, 2, 7, 65, 130):
            pts = np.column_stack([rng.uniform(-85.0, 85.0, m), rng.uniform(-180.0, 180.0, m)])
            if m >= 7:
                pts[0] = [90.0, 10.0]
                pts[1] = [-90.0, -20.0]
                pts[2] = [95.0, 0.0]
            pts2 = np.column_stack(
                [rng.uniform(-85.0, 85.0, m + 4), rng.uniform(-180.0, 180.0, m + 4)]
            )
            with dromic.geodesic_backend(_REF_GEOD):
                p_pd = dromic.geodesic_pdist(pts, condensed=False)
                p_cd = dromic.geodesic_cdist(pts, pts2)
            with dromic.geodesic_backend("rust", parallel=False):
                r_pd1 = dromic.geodesic_pdist(pts, condensed=False)
                r_pc1 = dromic.geodesic_pdist(pts, condensed=True)
                r_cd1 = dromic.geodesic_cdist(pts, pts2)
            with dromic.geodesic_backend("rust", parallel=True, parallel_threshold=4):
                r_pdm = dromic.geodesic_pdist(pts, condensed=False)
                r_pcm = dromic.geodesic_pdist(pts, condensed=True)
                r_cdm = dromic.geodesic_cdist(pts, pts2)

            np.testing.assert_array_equal(r_pd1, r_pdm)
            np.testing.assert_array_equal(r_pc1, r_pcm)
            np.testing.assert_array_equal(r_cd1, r_cdm)
            # Strict 0-ULP symmetry
            np.testing.assert_array_equal(r_pdm, r_pdm.T)
            iu = np.triu_indices(m, k=1)
            np.testing.assert_array_equal(r_pcm, r_pdm[iu])
            np.testing.assert_allclose(r_pdm, p_pd, rtol=0.0, atol=1.5e-8, equal_nan=True)
            np.testing.assert_allclose(r_cdm, p_cd, rtol=0.0, atol=1.5e-8, equal_nan=True)


def test_rust_geodesic_f32_broadcast_strided_out_aliasing_and_masked() -> None:
    """`f32` zero-copy, broadcast hoisting, strided/reversed views, aliased `out=`, MaskedArray."""
    dromic_rs = _require_rust_m2()
    rng = np.random.default_rng(20260606)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # 1. float32 zero-copy widening -> 0-ULP match vs promoted float64
        for n32 in (33, 8_192):
            la1_32 = rng.uniform(-80.0, 80.0, n32).astype(np.float32)
            lo1_32 = rng.uniform(-180.0, 180.0, n32).astype(np.float32)
            la2_32 = rng.uniform(-80.0, 80.0, n32).astype(np.float32)
            lo2_32 = rng.uniform(-180.0, 180.0, n32).astype(np.float32)
            az_32 = rng.uniform(0.0, 360.0, n32).astype(np.float32)
            s_32 = rng.uniform(-1e6, 1e6, n32).astype(np.float32)
            la1_32[0], lo2_32[1] = np.float32(95.0), np.float32(np.nan)

            with dromic.geodesic_backend("rust", parallel=True, parallel_threshold=512):
                ref_i = dromic.geodesic_inverse(
                    la1_32.astype(np.float64),
                    lo1_32.astype(np.float64),
                    la2_32.astype(np.float64),
                    lo2_32.astype(np.float64),
                )
                got_i = dromic.geodesic_inverse(la1_32, lo1_32, la2_32, lo2_32)
                for g, r in zip(got_i, ref_i, strict=True):
                    assert g.dtype == np.float64
                    np.testing.assert_array_equal(g, r)
                np.testing.assert_array_equal(
                    dromic.geodesic_distance(la1_32, lo1_32, la2_32, lo2_32), ref_i[2]
                )

                ref_d = dromic.geodesic_direct(
                    la1_32.astype(np.float64),
                    lo1_32.astype(np.float64),
                    az_32.astype(np.float64),
                    s_32.astype(np.float64),
                )
                got_d = dromic.geodesic_direct(la1_32, lo1_32, az_32, s_32)
                for g, r in zip(got_d, ref_d, strict=True):
                    assert g.dtype == np.float64
                    np.testing.assert_array_equal(g, r)

        # 2. Broadcast hoisting (1->K, K->1, (M,1)x(1,K), 3-D) & strided/reversed/read-only views
        la_k = rng.uniform(-80.0, 80.0, 128)
        lo_k = rng.uniform(-180.0, 180.0, 128)
        la_m = rng.uniform(-80.0, 80.0, 32)
        lo_m = rng.uniform(-180.0, 180.0, 32)
        for a, b, c, d in (
            (37.5, -122.4, la_k, lo_k),
            (la_k, lo_k, 37.5, -122.4),
            (la_m[:, None], lo_m[:, None], la_k[None, :40], lo_k[None, :40]),
            (
                la_m[:12].reshape(2, 6, 1),
                lo_m[:12].reshape(2, 6, 1),
                la_k[:14].reshape(2, 1, 7),
                lo_k[:14].reshape(2, 1, 7),
            ),
        ):
            with dromic.geodesic_backend(_REF_GEOD):
                p_i = dromic.geodesic_inverse(a, b, c, d)
            with dromic.geodesic_backend("rust", parallel=True, parallel_threshold=16):
                r_i = dromic.geodesic_inverse(a, b, c, d)
            _assert_geod_inv_parity(*r_i, *p_i, label="geod_bcast")

        # Reversed `[::-1]`, step-2 `[::2]`, read-only
        ro_la1 = la_k.copy()
        ro_lo1 = lo_k.copy()
        ro_la1.setflags(write=False)
        ro_lo1.setflags(write=False)
        with dromic.geodesic_backend("rust"):
            base_i = dromic.geodesic_inverse(ro_la1, ro_lo1, la_k[::-1].copy(), lo_k[::-1].copy())
            rev_i = dromic.geodesic_inverse(ro_la1[::-1], ro_lo1[::-1], la_k, lo_k)
            for k in range(3):
                np.testing.assert_array_equal(rev_i[k], base_i[k][::-1])

        # 3. Adversarial `out=` safety: aliased inputs, overlapping slices, shared outs, read-only
        for n in (17, 1_024):
            la1 = rng.uniform(-80.0, 80.0, n)
            lo1 = rng.uniform(-180.0, 180.0, n)
            la2 = rng.uniform(-80.0, 80.0, n)
            lo2 = rng.uniform(-180.0, 180.0, n)
            az = rng.uniform(0.0, 360.0, n)
            s = rng.uniform(-5e5, 5e5, n)

            with dromic.geodesic_backend("rust", parallel=True, parallel_threshold=64):
                ref_inv = dromic.geodesic_inverse(la1, lo1, la2, lo2)
                ref_dir = dromic.geodesic_direct(la1, lo1, az, s)

                # In-place aliased 3-tuple out=
                a, b, c, d = la1.copy(), lo1.copy(), la2.copy(), lo2.copy()
                r_al = dromic.geodesic_inverse(a, b, c, d, out=(c, a, b))
                assert r_al[0] is c and r_al[1] is a and r_al[2] is b
                for g, r in zip(r_al, ref_inv, strict=True):
                    np.testing.assert_array_equal(g, r)

                da, db, dc, dd = la1.copy(), lo1.copy(), az.copy(), s.copy()
                rd_al = dromic.geodesic_direct(da, db, dc, dd, out=(dd, dc, da))
                assert rd_al[0] is dd and rd_al[1] is dc and rd_al[2] is da
                for g, r in zip(rd_al, ref_dir, strict=True):
                    np.testing.assert_array_equal(g, r)

                # Partially overlapping slice out=
                slab = np.empty(n + 4, dtype=np.float64)
                slab[:n] = la1
                out_view = slab[1 : n + 1]
                got_ov = dromic.geodesic_distance(slab[:n], lo1, la2, lo2, out=out_view)
                assert got_ov is out_view
                np.testing.assert_array_equal(got_ov, ref_inv[2])

                # Validation rejections
                shared = np.empty(n, dtype=np.float64)
                with pytest.raises(ValueError):
                    dromic.geodesic_inverse(la1, lo1, la2, lo2, out=(shared, shared, np.empty(n)))
                ro = np.empty(n, dtype=np.float64)
                ro.setflags(write=False)
                with pytest.raises(ValueError):
                    dromic.geodesic_distance(la1, lo1, la2, lo2, out=ro)
                with pytest.raises(ValueError):
                    dromic.geodesic_distance(la1, lo1, la2, lo2, out=np.empty(n + 1))
                with pytest.raises((TypeError, ValueError)):
                    dromic.geodesic_distance(la1, lo1, la2, lo2, out=np.empty(n, dtype=np.float32))
                with pytest.raises(ValueError):
                    dromic.geodesic_distance(1.0, 2.0, 3.0, 4.0, out=np.empty(1))

        # 4. np.ma.MaskedArray
        raw_la1 = np.array([10.0, 20.0, 30.0, 40.0])
        raw_lo1 = np.array([5.0, 15.0, 25.0, 35.0])
        raw_la2 = np.array([15.0, 25.0, 35.0, 45.0])
        raw_lo2 = np.array([10.0, 20.0, 30.0, 40.0])
        m_la1: Any = np.ma.masked_array(raw_la1, mask=[False, True, False, False])
        m_lo2: Any = np.ma.masked_array(raw_lo2, mask=[False, False, True, False])
        with dromic.geodesic_backend("rust"):
            g_az1, g_az2, g_s = dromic.geodesic_inverse(m_la1, raw_lo1, raw_la2, m_lo2)
            for arr in (g_az1, g_az2, g_s):
                assert type(arr) is np.ndarray and arr.dtype == np.float64
                assert np.isfinite(arr[0]) and np.isfinite(arr[3])
                assert np.isnan(arr[1]) and np.isnan(arr[2])

        # 5. `dromic.rust` direct METH_FASTCALL M2/M3/M4/M5 geodesic & geometry scalar callables
        assert dromic_rs.__abi_version__ == 5
        import dromic.rust as drs

        ga1, ga2, gs = drs.geodesic_inverse_scalar(36.85, -76.29, 50.11, -5.53)
        assert type(ga1) is float and type(ga2) is float and type(gs) is float
        assert drs.geodesic_distance_scalar(36.85, -76.29, 50.11, -5.53) == gs
        assert drs.geodesic_azimuth_scalar(36.85, -76.29, 50.11, -5.53) == ga1
        gla2, glo2, gda2 = drs.geodesic_direct_scalar(36.85, -76.29, ga1, gs)
        assert abs(gla2 - 50.11) < 1e-10 and abs(glo2 - (-5.53)) < 1e-10
        assert abs(math.remainder(gda2 - ga2, 360.0)) < 1e-9

        mars_buf = drs.pack_ellipsoid(dromic.MARS)
        ma1, _ma2, ms = drs.geodesic_inverse_ellipsoid_scalar(36.85, -76.29, 50.11, -5.53, mars_buf)
        assert drs.geodesic_distance_ellipsoid_scalar(36.85, -76.29, 50.11, -5.53, mars_buf) == ms
        assert drs.geodesic_azimuth_ellipsoid_scalar(36.85, -76.29, 50.11, -5.53, mars_buf) == ma1
        mla2, mlo2, _ = drs.geodesic_direct_ellipsoid_scalar(36.85, -76.29, ma1, ms, mars_buf)
        assert abs(mla2 - 50.11) < 1e-10 and abs(mlo2 - (-5.53)) < 1e-10

        gline_buf = drs.pack_geodesic_line(36.85, -76.29, ga1)
        pl2, plo2, paz2 = drs.geodesic_line_position_packed(gs, gline_buf)
        assert abs(pl2 - 50.11) < 1e-10 and abs(plo2 - (-5.53)) < 1e-10
        assert abs(math.remainder(paz2 - ga2, 360.0)) < 1e-9

        ix_la, ix_lo, _, _ = drs.geodesic_intersect_scalar(0.0, 0.0, 45.0, 0.0, 10.0, 315.0)
        assert math.isfinite(ix_la) and math.isfinite(ix_lo)
        sx_la, sx_lo, _, _ = drs.geodesic_segment_intersect_scalar(
            -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0
        )
        assert abs(sx_la) < 1e-12 and abs(sx_lo) < 1e-12
        gx_s, ga_s = drs.geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, 5.0, False)
        rx_s, ra_s = drs.rhumb_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, 5.0, False)
        assert gx_s < 0.0 and ga_s > 0.0 and rx_s < 0.0 and ra_s > 0.0


# ---------------------------------------------------------------------------
# 5. Fused Rust Geometry Parity & Edge Invariants (B2, B3, B4, Schur-Bow)
# ---------------------------------------------------------------------------


def test_rust_geodesic_intersect_and_segment_intersect_b3_b4() -> None:
    """Fused Rust `geodesic_[segment_]intersect` preserves B3, B4, and <= 8.7 nanometers."""
    _require_rust_m2()
    rng = np.random.default_rng(20260607)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with dromic.geodesic_backend("rust"):
            # B3: perpendicular meridians at North Pole intersect AT pole; collinear -> NaN
            lp, lop, s1p, s2p = dromic.geodesic_intersect(90.0, 0.0, 180.0, 90.0, 90.0, 180.0)
            assert lp == 90.0 and s1p == 0.0 and s2p == 0.0 and math.isfinite(lop)
            col = dromic.geodesic_intersect(90.0, 0.0, 0.0, 90.0, 90.0, 90.0)
            assert all(math.isnan(v) for v in col)
            assert all(
                math.isnan(v) for v in dromic.geodesic_intersect(0.0, 0.0, 90.0, 0.0, 10.0, 90.0)
            )

            # Huge lon (3.6e18) & azimuth (360e12 + 45, 360e14)
            r_i = dromic.geodesic_intersect(0.0, 0.0, 45.0, 0.0, 10.0, 315.0)
            b_i = dromic.geodesic_intersect(0.0, 3.6e18, 360e12 + 45.0, 0.0, 10.0, 315.0)
            assert abs(b_i[0] - r_i[0]) < 1e-11 and abs(b_i[1] - r_i[1]) < 1e-11

            # 50 stratified known crossings: residual <= 8.7 nanometers!
            for _ in range(50):
                tx = float(rng.uniform(-80.0, 80.0))
                tlon = float(rng.uniform(-180.0, 180.0))
                a1 = float(rng.uniform(0.0, 360.0))
                a2 = (a1 + float(rng.uniform(10.0, 170.0))) % 360.0
                s1_true = float(rng.uniform(-4_000_000.0, 4_000_000.0))
                s2_true = float(rng.uniform(-4_000_000.0, 4_000_000.0))
                la1, lo1, az1_1 = dromic.geodesic_direct_scalar(tx, tlon, a1, -s1_true)
                la2, lo2, az2_2 = dromic.geodesic_direct_scalar(tx, tlon, a2, -s2_true)

                ilat, ilon, s1, s2 = dromic.geodesic_intersect(la1, lo1, az1_1, la2, lo2, az2_2)
                assert math.isfinite(ilat) and math.isfinite(ilon) and -180.0 <= ilon < 180.0
                p1_la, p1_lo, _ = dromic.geodesic_direct_scalar(la1, lo1, az1_1, s1)
                p2_la, p2_lo, _ = dromic.geodesic_direct_scalar(la2, lo2, az2_2, s2)
                res_m = dromic.geodesic_distance_scalar(p1_la, p1_lo, p2_la, p2_lo)
                assert res_m <= 8.7e-9, f"Intersection residual {res_m:.3e} m > 8.7 nanometers"

            # geodesic_segment_intersect edge suite
            xl, xo, xs1, xs2 = dromic.geodesic_segment_intersect(
                -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0
            )
            assert abs(xl) < 1e-12 and abs(xo) < 1e-12 and xs1 > 0.0 and xs2 > 0.0
            assert all(
                math.isnan(v)
                for v in dromic.geodesic_segment_intersect(0.0, 0.0, 0.0, 5.0, 10.0, 0.0, 10.0, 5.0)
            )
            al, ao, _, _ = dromic.geodesic_segment_intersect(
                -5.0, 178.0, 5.0, -178.0, 5.0, 178.0, -5.0, -178.0
            )
            assert abs(al) < 1e-10 and abs(abs(ao) - 180.0) < 1e-10
            # 19.9 Mm near-antipodal segment
            na_la, na_lo, _ = dromic.geodesic_direct_scalar(0.0, 0.0, 90.0, 19_900_000.0)
            nl, no_, _, _ = dromic.geodesic_segment_intersect(
                0.0, 0.0, na_la, na_lo, -5.0, 90.0, 5.0, 90.0
            )
            assert abs(nl) < 1e-8 and abs(no_ - 90.0) < 1e-8
            # North Pole cross
            pl, _, _, _ = dromic.geodesic_segment_intersect(
                80.0, 0.0, 80.0, 180.0, 80.0, 90.0, 80.0, -90.0
            )
            assert abs(pl - 90.0) < 1e-9
            # Collinear overlap -> NaN
            assert all(
                math.isnan(v)
                for v in dromic.geodesic_segment_intersect(0.0, 0.0, 0.0, 10.0, 0.0, 5.0, 0.0, 15.0)
            )

        # Batch intersect & segment_intersect: 0-ULP 1T == MT + parity vs pyproj
        n = 200
        b_la1 = rng.uniform(-60.0, 60.0, n)
        b_lo1 = rng.uniform(-180.0, 180.0, n)
        b_az1 = rng.uniform(0.0, 360.0, n)
        b_la2 = rng.uniform(-60.0, 60.0, n)
        b_lo2 = rng.uniform(-180.0, 180.0, n)
        b_az2 = rng.uniform(0.0, 360.0, n)
        b_la1[0], b_lo1[0], b_az1[0], b_la2[0], b_lo2[0], b_az2[0] = (
            90.0,
            0.0,
            180.0,
            90.0,
            90.0,
            180.0,
        )
        b_la1[1], b_lo1[1], b_az1[1], b_la2[1], b_lo2[1], b_az2[1] = (
            90.0,
            0.0,
            0.0,
            90.0,
            90.0,
            90.0,
        )

        with dromic.geodesic_backend(_REF_GEOD):
            p_b = dromic.geodesic_intersect(b_la1, b_lo1, b_az1, b_la2, b_lo2, b_az2)
        with dromic.geodesic_backend("rust", parallel=True, parallel_threshold=16):
            r_b1 = dromic.geodesic_intersect(b_la1, b_lo1, b_az1, b_la2, b_lo2, b_az2, threads=1)
            r_bm = dromic.geodesic_intersect(b_la1, b_lo1, b_az1, b_la2, b_lo2, b_az2, threads=4)
        for g1, gm in zip(r_b1, r_bm, strict=True):
            np.testing.assert_array_equal(g1, gm)
        assert np.array_equal(np.isnan(r_bm[0]), np.isnan(p_b[0]))
        fin = np.isfinite(p_b[0])
        assert (
            float(np.max(surface_error_m(r_bm[0][fin], r_bm[1][fin], p_b[0][fin], p_b[1][fin])))
            < 1e-5
        )


def test_rust_cross_track_geodesic_and_rhumb_b2_clamp_parity() -> None:
    """Fused Rust `geodesic_cross_track` & `rhumb_cross_track` preserve B2, clamp, & 1T == MT."""
    _require_rust_m2()
    rng = np.random.default_rng(20260608)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with dromic.backend("rust", parallel=True, parallel_threshold=32):
            # 1. Geodesic cross-track trans-oceanic clamp safeguard:
            #    (0, 0) -> (0, 135) vs (0, -170): clamps to nearer endpoint P2 (~6,122.6 km)
            s12 = dromic.geodesic_distance_scalar(0.0, 0.0, 0.0, 135.0)
            d_p2 = dromic.geodesic_distance_scalar(0.0, 135.0, 0.0, -170.0)
            gx_c, ga_c = dromic.geodesic_cross_track_scalar(
                0.0, 0.0, 0.0, 135.0, 0.0, -170.0, clamp=True
            )
            assert abs(abs(gx_c) - d_p2) <= 1e-6 and abs(ga_c - s12) <= 1e-6

            # Sign convention: eastbound equator -> north port (-), south starboard (+)
            xn, an = dromic.geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, 5.0)
            xs, as_ = dromic.geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, -1.0, 5.0)
            assert xn < 0.0 and xs > 0.0 and abs(xn + xs) <= 1e-9 and abs(an - as_) <= 1e-9

            # Coincident canonical +0.0 & degenerate NaN
            x0, a0 = dromic.geodesic_cross_track_scalar(
                37.5, -122.4, 35.6762, 139.6503, 37.5, -122.4
            )
            assert x0 == 0.0 and a0 == 0.0
            assert math.copysign(1.0, x0) == 1.0 and math.copysign(1.0, a0) == 1.0
            xd, ad = dromic.geodesic_cross_track_scalar(10.0, 20.0, 10.0, 20.0, 11.0, 21.0)
            assert math.isnan(xd) and math.isnan(ad)

            # 2. Rhumb cross-track B2 polar pullback regression:
            #    SF -> Tokyo vs (-69.96, -122.58), clamp=False (~2,237.4 km, NOT 11,941 km!)
            rx_b2, ra_b2 = dromic.rhumb_cross_track_scalar(
                37.7749, -122.4194, 35.6762, 139.6503, -69.96, -122.58, clamp=False
            )
            assert abs(rx_b2) < 2_500_000.0 and math.isfinite(ra_b2)

        # Batch parity vs baseline + 0-ULP 1T == MT for BOTH geodesic & rhumb cross_track
        n = 160
        la1 = rng.uniform(-70.0, 70.0, n)
        lo1 = rng.uniform(-180.0, 180.0, n)
        la2 = rng.uniform(-70.0, 70.0, n)
        lo2 = rng.uniform(-180.0, 180.0, n)
        la3 = rng.uniform(-70.0, 70.0, n)
        lo3 = rng.uniform(-180.0, 180.0, n)
        la2[0] = la1[0]  # zonal
        lo2[1] = lo1[1]  # meridional
        la2[2], lo2[2] = la1[2], lo1[2]  # degenerate
        la3[3] = 95.0  # invalid

        pr_a_unclamped: FloatArray | None = None
        for clamp in (False, True):
            with dromic.backend("numpy"):
                pg_x, pg_a = dromic.geodesic_cross_track(la1, lo1, la2, lo2, la3, lo3, clamp=clamp)
                pr_x, pr_a = dromic.rhumb_cross_track(la1, lo1, la2, lo2, la3, lo3, clamp=clamp)
            if not clamp:
                pr_a_unclamped = pr_a

            with dromic.backend("rust", parallel=True, parallel_threshold=16):
                rg_x1, rg_a1 = dromic.geodesic_cross_track(
                    la1, lo1, la2, lo2, la3, lo3, clamp=clamp, threads=1
                )
                rg_xm, rg_am = dromic.geodesic_cross_track(
                    la1, lo1, la2, lo2, la3, lo3, clamp=clamp, threads=4
                )
                rr_x1, rr_a1 = dromic.rhumb_cross_track(
                    la1, lo1, la2, lo2, la3, lo3, clamp=clamp, threads=1
                )
                rr_xm, rr_am = dromic.rhumb_cross_track(
                    la1, lo1, la2, lo2, la3, lo3, clamp=clamp, threads=4
                )

            np.testing.assert_array_equal(rg_x1, rg_xm)
            np.testing.assert_array_equal(rg_a1, rg_am)
            np.testing.assert_array_equal(rr_x1, rr_xm)
            np.testing.assert_array_equal(rr_a1, rr_am)
            np.testing.assert_allclose(rg_xm, pg_x, rtol=0.0, atol=1e-4, equal_nan=True)
            np.testing.assert_allclose(rg_am, pg_a, rtol=0.0, atol=1e-4, equal_nan=True)
            # For rhumb_cross_track, near-zonal polar spirals (|unclamped atd| >= 1e8 m)
            # wind around the pole so Python's vectorized solver can flip sign; compare
            # magnitude + atd on spiral lanes (mirroring test_v04_moat.py) and full signed
            # parity vs Python scalar.
            assert pr_a_unclamped is not None
            fin_r = np.isfinite(pr_x)
            assert np.array_equal(np.isnan(rr_xm), np.isnan(pr_x))
            normal_r = fin_r & (np.abs(pr_a_unclamped) < 1e8)
            spiral_r = fin_r & ~normal_r
            np.testing.assert_allclose(rr_xm[normal_r], pr_x[normal_r], rtol=0.0, atol=1e-4)
            np.testing.assert_allclose(rr_am[normal_r], pr_a[normal_r], rtol=0.0, atol=1e-4)
            if np.any(spiral_r):
                np.testing.assert_allclose(
                    np.abs(rr_xm[spiral_r]), np.abs(pr_x[spiral_r]), rtol=0.0, atol=1e-4
                )
                np.testing.assert_allclose(rr_am[spiral_r], pr_a[spiral_r], rtol=0.0, atol=1e-2)
                with dromic.backend("numpy"):
                    for idx in np.flatnonzero(spiral_r):
                        sx, sa = dromic.rhumb_cross_track_scalar(
                            float(la1[idx]),
                            float(lo1[idx]),
                            float(la2[idx]),
                            float(lo2[idx]),
                            float(la3[idx]),
                            float(lo3[idx]),
                            clamp=clamp,
                        )
                        assert abs(float(rr_xm[idx]) - sx) < 1e-5
                        assert abs(float(rr_am[idx]) - sa) < 1e-5


def test_rust_nearest_on_path_point_table_geodesic_and_contextvars() -> None:
    """`*_nearest_on_path` (Schur-Bow 0 false-prunes), `Table(..., metric='geodesic')` & scoping."""
    _require_rust_m2()
    rng = np.random.default_rng(20260609)

    # 1. Antimeridian + high-lat + duplicate-vertex polyline (M=120) & larger M=400 prefilter
    m = 120
    t = np.linspace(0.0, 1.0, m)
    lats = 20.0 + 62.0 * np.sin(math.pi * t)
    lons = ((160.0 + 45.0 * t + 180.0) % 360.0) - 180.0
    lats[25], lons[25] = lats[24], lons[24]
    q_lats = np.array([35.0, 75.0, 81.5, 22.0, -10.0, 45.0], dtype=np.float64)
    q_lons = np.array([179.9, -175.0, -165.0, 161.0, 170.0, 178.0], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with dromic.backend("numpy"):
            pg_idx, pg_xtd, pg_atd = dromic.geodesic_nearest_on_path(lats, lons, q_lats, q_lons)
            pr_idx, pr_xtd, pr_atd = dromic.rhumb_nearest_on_path(lats, lons, q_lats, q_lons)

        with dromic.backend("rust", parallel=False):
            rg1 = dromic.geodesic_nearest_on_path(lats, lons, q_lats, q_lons)
            rr1 = dromic.rhumb_nearest_on_path(lats, lons, q_lats, q_lons)
        with dromic.backend("rust", parallel=True, parallel_threshold=2):
            rgm = dromic.geodesic_nearest_on_path(lats, lons, q_lats, q_lons)
            rrm = dromic.rhumb_nearest_on_path(lats, lons, q_lats, q_lons)

            for a, b in zip(rg1, rgm, strict=True):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(rr1, rrm, strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(rgm[0], pg_idx)
            np.testing.assert_allclose(rgm[1], pg_xtd, rtol=0.0, atol=1e-4)
            np.testing.assert_allclose(rgm[2], pg_atd, rtol=0.0, atol=1e-4)
            np.testing.assert_array_equal(rrm[0], pr_idx)
            np.testing.assert_allclose(rrm[1], pr_xtd, rtol=0.0, atol=1e-4)
            np.testing.assert_allclose(rrm[2], pr_atd, rtol=0.0, atol=1e-4)

            # Larger M=400, Q=30 polyline proving 0 false pruning vs exhaustive brute force
            t_b = np.linspace(0.0, 1.0, 400)
            la_b = -60.0 + 125.0 * t_b + 5.0 * np.sin(8.0 * math.pi * t_b)
            lo_b = ((-170.0 + 340.0 * t_b + 180.0) % 360.0) - 180.0
            qb_la = rng.uniform(-70.0, 75.0, 30)
            qb_lo = rng.uniform(-180.0, 180.0, 30)
            gb_idx, gb_xtd, _ = dromic.geodesic_nearest_on_path(la_b, lo_b, qb_la, qb_lo)
            rb_idx, rb_xtd, _ = dromic.rhumb_nearest_on_path(la_b, lo_b, qb_la, qb_lo)
            for qi in range(30):
                gx_all, _ = dromic.geodesic_cross_track(
                    la_b[:-1],
                    lo_b[:-1],
                    la_b[1:],
                    lo_b[1:],
                    float(qb_la[qi]),
                    float(qb_lo[qi]),
                    clamp=True,
                )
                rx_all, _ = dromic.rhumb_cross_track(
                    la_b[:-1],
                    lo_b[:-1],
                    la_b[1:],
                    lo_b[1:],
                    float(qb_la[qi]),
                    float(qb_lo[qi]),
                    clamp=True,
                )
                assert 0 <= int(gb_idx[qi]) < 399
                assert abs(abs(float(gb_xtd[qi])) - float(np.nanmin(np.abs(gx_all)))) < 1e-3
                assert 0 <= int(rb_idx[qi]) < 399
                assert abs(abs(float(rb_xtd[qi])) - float(np.nanmin(np.abs(rx_all)))) < 1e-3

            # Adversarial safeguards: lon=3.6e18 AND (30, 0) -> (30, 360) wrap-zero leg NaN guard!
            la_huge = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
            lo_huge = np.array([3.6e18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            assert dromic.geodesic_nearest_on_path(la_huge, lo_huge, 0.0, 0.0)[0] == 0
            assert abs(dromic.geodesic_nearest_on_path(la_huge, lo_huge, 0.0, 0.0)[1]) < 1e-5
            assert dromic.rhumb_nearest_on_path(la_huge, lo_huge, 0.0, 0.0)[0] == 0

            la_wrap = np.array([30.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0])
            lo_wrap = np.array([0.0, 360.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            gwi, gwx, _ = dromic.geodesic_nearest_on_path(la_wrap, lo_wrap, 29.99, 0.0)
            rwi, rwx, _ = dromic.rhumb_nearest_on_path(la_wrap, lo_wrap, 29.99, 0.0)
            assert gwi == 0 and math.isfinite(gwx) and abs(abs(gwx) - 1108.5) < 5.0
            assert rwi == 0 and math.isfinite(rwx) and abs(abs(rwx) - 1108.5) < 5.0

            # 2. RhumbPointTable.{within_radius, nearest_k}(..., metric="geodesic")
            v_rand = 600
            t_lats = np.concatenate(
                [
                    rng.uniform(-85.0, 85.0, v_rand),
                    np.array([90.0, -90.0, 95.0, np.nan, 10.0, 0.0, 35.0, 35.0, 35.0]),
                ]
            )
            t_lons = np.concatenate(
                [
                    rng.uniform(-180.0, 180.0, v_rand),
                    np.array([0.0, 45.0, 0.0, 0.0, np.inf, 3.6e18, -75.0, -75.0, -75.0]),
                ]
            )
            tbl = dromic.RhumbPointTable(t_lats, t_lons)
            for q_la, q_lo in ((0.0, 0.0), (0.0, 3.6e18), (90.0, 0.0), (35.0, -75.0)):
                full_gd = dromic.geodesic_distance(q_la, q_lo, t_lats, t_lons)
                idx_r, d_r = tbl.within_radius(q_la, q_lo, 2_000_000.0, metric="geodesic")
                ref_m = np.flatnonzero(full_gd <= 2_000_000.0)
                ref_ord = ref_m[np.argsort(full_gd[ref_m], kind="mergesort")]
                np.testing.assert_array_equal(idx_r, ref_ord)
                np.testing.assert_allclose(d_r, full_gd[ref_ord], rtol=0.0, atol=1.5e-8)

                idx_k, d_k = tbl.nearest_k(q_la, q_lo, 10, metric="geodesic")
                v_idx = np.flatnonzero(np.isfinite(full_gd))
                ref_k = v_idx[np.argsort(full_gd[v_idx], kind="mergesort")[:10]]
                assert idx_k.shape == (10,) and np.all(np.isfinite(d_k))
                np.testing.assert_allclose(d_k, full_gd[ref_k], rtol=0.0, atol=1.5e-8)
                if q_la == 35.0 and q_lo == -75.0:
                    dup0 = t_lats.size - 3
                    assert idx_k[:3].tolist() == [dup0, dup0 + 1, dup0 + 2]
                    assert np.all(d_k[:3] == 0.0)

            n_val = int(
                np.count_nonzero(np.isfinite(dromic.geodesic_distance(0.0, 0.0, t_lats, t_lons)))
            )
            ak_i, ak_d = tbl.nearest_k(0.0, 0.0, t_lats.size + 20, metric="geodesic")
            assert ak_i.shape == (n_val,) and np.all(np.isfinite(ak_d))

    # 3. `geodesic_backend` contextvars 8-thread + coroutine isolation (numpy, pyproj, rust)
    orig_r = dromic.get_rhumb_backend()
    orig_g = dromic.get_geodesic_backend()
    orig_par, orig_thr = dromic.get_numba_parallel()
    try:
        dromic.set_backend("numpy")
        assert dromic.get_geodesic_backend() == "numpy"
        ref_d = dromic.geodesic_distance_scalar(36.85, -76.29, 50.11, -5.53)
        barrier = threading.Barrier(8)
        backends_3 = ("rust", _REF_GEOD, "numpy")

        def _worker(tid: int) -> int:
            barrier.wait(timeout=10.0)
            for it in range(42):
                want = backends_3[(tid + it) % 3]
                with dromic.geodesic_backend(want):  # type: ignore[arg-type]
                    assert dromic.get_geodesic_backend() == want
                    got = dromic.geodesic_distance_scalar(36.85, -76.29, 50.11, -5.53)
                    assert abs(got - ref_d) <= 1.5e-8
                    assert dromic.get_geodesic_backend() == want
            return 42

        with ThreadPoolExecutor(max_workers=8) as pool:
            assert [f.result() for f in [pool.submit(_worker, i) for i in range(8)]] == [42] * 8
        assert dromic.get_geodesic_backend() == "numpy"

        @types.coroutine
        def _yield() -> Iterator[None]:
            yield None

        async def _task(want: str, steps: int) -> list[str]:
            seen: list[str] = []
            with dromic.geodesic_backend(want):  # type: ignore[arg-type]
                for _ in range(steps):
                    await _yield()
                    seen.append(dromic.get_geodesic_backend())
                    assert (
                        abs(dromic.geodesic_distance_scalar(36.85, -76.29, 50.11, -5.53) - ref_d)
                        <= 1.5e-8
                    )
            seen.append(dromic.get_geodesic_backend())
            return seen

        specs = [("rust", 5), (_REF_GEOD, 6), ("numpy", 4), ("rust", 3)]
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
            assert dromic.get_geodesic_backend() == "numpy"

        assert results[0] == ["rust"] * 5 + ["numpy"]
        assert results[1] == [_REF_GEOD] * 6 + ["numpy"]
        assert results[2] == ["numpy"] * 4 + ["numpy"]
        assert results[3] == ["rust"] * 3 + ["numpy"]
    finally:
        dromic.set_rhumb_backend(orig_r, parallel=orig_par, parallel_threshold=orig_thr)
        dromic.set_geodesic_backend(orig_g)


# ---------------------------------------------------------------------------
# 6. Audit #236 Regression Tests (Interop, Pyproj Threads, Split Atomics, Docs)
# ---------------------------------------------------------------------------


def test_m2_audit_236_interop_empty_copy_ndarray_geo_and_pyproj_threads() -> None:
    """Empty `(0, 2)` fresh copy, `ndarray` `__geo_interface__`, & `pyproj` cross-track threads."""
    # 1. Empty (0, 2) read-only input must still return a fresh writable copy (out.base is None)
    empty_ro = np.empty((0, 2), dtype=np.float64)
    empty_ro.setflags(write=False)
    for fn in (dromic.from_lonlat, dromic.to_lonlat):
        out = fn(empty_ro)
        assert out.shape == (0, 2) and out.dtype == np.float64
        assert out.base is None and out.flags.owndata and out.flags.writeable

    # 2. __geo_interface__ carrying np.ndarray coordinates (not only Python lists/tuples)
    class _GeoObj:
        def __init__(self, iface: dict[str, Any]) -> None:
            self.__geo_interface__ = iface

    pt_arr = np.array([-122.4, 37.5], dtype=np.float64)
    np.testing.assert_array_equal(
        dromic.from_lonlat(_GeoObj({"type": "Point", "coordinates": pt_arr})),
        np.array([37.5, -122.4]),
    )
    ls_arr = np.array([[-122.4, 37.5], [-76.29, 36.85], [139.65, 35.68]], dtype=np.float64)
    np.testing.assert_array_equal(
        dromic.from_lonlat(_GeoObj({"type": "LineString", "coordinates": ls_arr})),
        ls_arr[:, ::-1],
    )
    mp_arr = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)
    np.testing.assert_array_equal(
        dromic.from_lonlat(_GeoObj({"type": "MultiPoint", "coordinates": mp_arr})),
        mp_arr[:, ::-1],
    )
    ring_arr = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    np.testing.assert_array_equal(
        dromic.from_lonlat(_GeoObj({"type": "Polygon", "coordinates": [ring_arr]})),
        ring_arr[:, ::-1],
    )

    # 3. `geodesic_cross_track(..., threads=2)` under "pyproj" matches `threads=1` to 0 ULP
    rng = np.random.default_rng(20260610)
    n = 256
    la1 = rng.uniform(-65.0, 65.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-65.0, 65.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    la3 = rng.uniform(-65.0, 65.0, n)
    lo3 = rng.uniform(-180.0, 180.0, n)
    la2[0], lo2[0] = la1[0], lo1[0]  # degenerate leg
    la3[1] = 95.0  # invalid query lat
    la1[2], lo1[2], la2[2], lo2[2], la3[2], lo3[2] = 0.0, 0.0, 0.0, 135.0, 0.0, -170.0

    with dromic.geodesic_backend(_REF_GEOD):
        for clamp in (False, True):
            x1, a1 = dromic.geodesic_cross_track(
                la1, lo1, la2, lo2, la3, lo3, clamp=clamp, threads=1
            )
            x2, a2 = dromic.geodesic_cross_track(
                la1, lo1, la2, lo2, la3, lo3, clamp=clamp, threads=2
            )
            np.testing.assert_array_equal(x2, x1)
            np.testing.assert_array_equal(a2, a1)


def test_m2_audit_236_rust_split_parallel_atomics_and_docstrings() -> None:
    """`dromic.rust` docstrings non-empty & rhumb/geodesic Rust parallel atomics never clobber."""
    dromic_rs = _require_rust_m2()
    import dromic.rust as drs

    # 1. Every public export in `dromic.rust.__all__` (incl. `cpu_isa`) has a non-empty docstring
    assert isinstance(drs.cpu_isa.__doc__, str) and len(drs.cpu_isa.__doc__.strip()) > 0
    for name in drs.__all__:
        obj = getattr(drs, name)
        assert isinstance(obj.__doc__, str) and len(obj.__doc__.strip()) > 0, (
            f"dromic.rust.{name} is missing a docstring"
        )

    # 2. Split rhumb vs geodesic Rust parallel atomics: mutating one must never clobber the other
    assert hasattr(dromic_rs, "_set_default_parallel")
    assert hasattr(dromic_rs, "_set_default_geod_parallel")
    assert dromic_rs._set_default_parallel is not dromic_rs._set_default_geod_parallel

    def _bundle_state(attr: str) -> tuple[bool, int]:
        b: Any = getattr(dromic, attr)
        return bool(b.parallel), int(b.parallel_threshold)

    orig_r = dromic.get_rhumb_backend()
    orig_g = dromic.get_geodesic_backend()
    orig_par, orig_thr = dromic.get_numba_parallel()
    try:
        # Rhumb serial + Geodesic parallel: geodesic setter must NOT clobber rhumb state
        dromic.set_rhumb_backend("rust", parallel=False, parallel_threshold=4_096)
        dromic.set_geodesic_backend("rust", parallel=True, parallel_threshold=512)
        assert dromic.get_rhumb_backend() == "rust"
        assert dromic.get_geodesic_backend() == "rust"
        assert dromic.get_numba_parallel() == (False, 4_096)
        assert _bundle_state("_CURRENT_BUNDLE") == (False, 4_096)
        assert _bundle_state("_GEOD_CURRENT_BUNDLE") == (True, 512)

        # Reverse direction: geodesic serial + rhumb parallel
        dromic.set_geodesic_backend("rust", parallel=False, parallel_threshold=8_192)
        dromic.set_rhumb_backend("rust", parallel=True, parallel_threshold=1_024)
        assert dromic.get_numba_parallel() == (True, 1_024)
        assert _bundle_state("_CURRENT_BUNDLE") == (True, 1_024)
        assert _bundle_state("_GEOD_CURRENT_BUNDLE") == (False, 8_192)

        # Confirm fast-path executions remain 0-ULP deterministic under mixed parallel settings
        rng = np.random.default_rng(20260611)
        la1 = rng.uniform(-70.0, 70.0, 2_048)
        lo1 = rng.uniform(-180.0, 180.0, 2_048)
        la2 = rng.uniform(-70.0, 70.0, 2_048)
        lo2 = rng.uniform(-180.0, 180.0, 2_048)
        np.testing.assert_array_equal(
            dromic.rhumb_distance(la1, lo1, la2, lo2),
            dromic.rhumb_distance(la1, lo1, la2, lo2, threads=1),
        )
        np.testing.assert_array_equal(
            dromic.geodesic_distance(la1, lo1, la2, lo2),
            dromic.geodesic_distance(la1, lo1, la2, lo2, threads=1),
        )
    finally:
        dromic.set_rhumb_backend(orig_r, parallel=orig_par, parallel_threshold=orig_thr)
        dromic.set_geodesic_backend(orig_g)
