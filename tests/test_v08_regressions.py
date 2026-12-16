"""v0.8.0 regression tests for confirmed audit bugs #3, #4, #5 and input-validation fixes.

* Bug #3: ``geodesic_rhumb_intersections_within`` iterated ``O(1/|cos azi_r|)`` Mercator
  sheets for tight polar spirals whose finite ``s_rhumb_max`` reaches one pole while the
  geodesic window stays out of the rhumb's reachable latitude band (CPU DoS, even with
  ``max_hits=1``).
* Bug #4: negative Arrow ``offset`` values (parent and child arrays) read memory before the
  buffer start; ``import dromic`` touched ``ctypes.pythonapi`` eagerly (breaks PyPy/Pyodide).
* Bug #5: torn backend state when threads toggle ``dromic.backend(...)`` /
  ``geodesic_backend(...)`` while other threads compute (free-threaded builds).
* ``parallel_threshold=True`` (a ``bool``) was silently accepted as ``1``.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import math
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dromic


def _usable(ctx: Callable[[str], contextlib.AbstractContextManager[None]], be: str) -> bool:
    try:
        with ctx(be):
            return True
    except (ImportError, RuntimeError, ValueError):
        return False


RHUMB_BACKENDS = [b for b in ("numpy", "numba", "rust") if _usable(dromic.rhumb_backend, b)]
GEOD_BACKENDS = [b for b in ("numpy", "pyproj", "rust") if _usable(dromic.geodesic_backend, b)]
HAS_RUST = "rust" in GEOD_BACKENDS
requires_rust = pytest.mark.skipif(not HAS_RUST, reason="dromic_rs not installed")
# Loxodrome-orthodrome solvers have exactly two engines: pure Python and Rust.
RGI_BACKENDS = ["numpy", "rust"] if HAS_RUST else ["numpy"]


# ---------------------------------------------------------------------------
# Bug #3: tight polar spiral, pole-reaching s_rhumb_max, out-of-band geodesic window
# ---------------------------------------------------------------------------

_M_PER_DEG = 111_000.0


def _spiral_case(hemi: int, eps: float, heading: str) -> dict[str, float]:
    """Rhumb starting 1 deg from a pole, heading `eps` deg off a parallel toward that pole.

    ``s_rhumb_max`` covers 1.5 deg of meridional progress in each direction, so the forward
    branch reaches the pole while the backward branch stays poleward of ~87.5 deg. The geodesic
    window ([0, 5000 km] from the equator, 0.3 deg off the meridian) only spans |lat| <= ~45 deg,
    although the *full* geodesic later passes within 0.3 deg of the same pole.
    """
    if hemi > 0:
        azi_r = 90.0 - eps if heading == "east" else 270.0 + eps
        azi_g = 0.3
    else:
        azi_r = 90.0 + eps if heading == "east" else 270.0 - eps
        azi_g = 179.7
    return {
        "lat_g": 0.0,
        "lon_g": 0.0,
        "azi_g": azi_g,
        "lat_r": 89.0 * hemi,
        "lon_r": 0.0,
        "azi_r": azi_r,
        "s_geod_max": 5.0e6,
        "s_rhumb_max": 1.5 * _M_PER_DEG / math.sin(math.radians(eps)),
    }


def _within(c: dict[str, float], max_hits: int = 1, **kw: Any) -> tuple[Any, ...]:
    return dromic.geodesic_rhumb_intersections_within(
        c["lat_g"],
        c["lon_g"],
        c["azi_g"],
        c["lat_r"],
        c["lon_r"],
        c["azi_r"],
        c["s_geod_max"],
        s_rhumb_max=c["s_rhumb_max"],
        max_hits=max_hits,
        **kw,
    )


def test_tight_spiral_brute_force_bands_are_disjoint() -> None:
    """Brute-force geometry check backing the ``0 hits`` expectation below."""
    for hemi in (1, -1):
        for heading in ("east", "west"):
            c = _spiral_case(hemi, 1e-2, heading)
            s = np.linspace(0.0, c["s_geod_max"], 2001)
            g_lat, _, _ = dromic.geodesic_direct(
                np.full_like(s, c["lat_g"]), np.full_like(s, c["lon_g"]), c["azi_g"], s
            )
            assert float(np.max(np.abs(g_lat))) < 46.0
            # Rhumb latitude is monotone in s; the backward branch is the equatorward bound.
            lat_back, _ = dromic.rhumb_direct_scalar(
                c["lat_r"], c["lon_r"], c["azi_r"], -c["s_rhumb_max"]
            )
            assert abs(lat_back) > 87.0
            lat_fwd, _ = dromic.rhumb_direct_scalar(
                c["lat_r"], c["lon_r"], c["azi_r"], c["s_rhumb_max"]
            )
            assert not (abs(lat_fwd) < 90.0) or abs(lat_fwd) > 89.9  # forward reaches the pole


_SPIRAL_SCRIPT = r"""
import json, math, sys, time
import numpy as np
import dromic

be = sys.argv[1]
cases = json.loads(sys.stdin.read())
out = []
with dromic.geodesic_backend(be):
    # Warm caches / lazy imports on a cheap instance
    dromic.geodesic_rhumb_intersections_within(
        0.0, 0.0, 0.3, 89.0, 0.0, 89.99, 5.0e6, s_rhumb_max=1.0e8, max_hits=1
    )
    for c in cases:
        ell = getattr(dromic, c["ellipsoid"]) if c["ellipsoid"] else None
        t0 = time.perf_counter()
        res = dromic.geodesic_rhumb_intersections_within(
            c["lat_g"], c["lon_g"], c["azi_g"], c["lat_r"], c["lon_r"], c["azi_r"],
            c["s_geod_max"], s_rhumb_max=c["s_rhumb_max"], max_hits=c["max_hits"],
            ellipsoid=ell,
        )
        dt = time.perf_counter() - t0
        out.append({"sizes": [int(np.asarray(r).size) for r in res], "dt": dt})
print(json.dumps(out))
"""


@pytest.mark.parametrize("be", RGI_BACKENDS)
def test_within_tight_spiral_out_of_band_returns_fast(be: str) -> None:
    """O(1) for every ``eps`` down to 1e-9 deg (was ``O(1/eps)``: ~50 min in Rust at 1e-9).

    Runs in a subprocess with a hard timeout so a regression fails instead of hanging CI.
    """
    cases: list[dict[str, Any]] = []
    for eps in (1e-2, 1e-3, 1e-4, 1e-6, 1e-9):
        for hemi in (1, -1):
            for heading in ("east", "west"):
                for max_hits in (1, 1024):
                    c: dict[str, Any] = dict(_spiral_case(hemi, eps, heading))
                    c.update(max_hits=max_hits, ellipsoid=None)
                    cases.append(c)
        for ell in ("GRS80", "MARS"):
            c = dict(_spiral_case(1, eps, "east"))
            c.update(max_hits=1, ellipsoid=ell)
            cases.append(c)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SPIRAL_SCRIPT, be],
            input=json.dumps(cases),
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"{be}: tight-spiral within() hung (> 120 s for {len(cases)} cases)")
    assert proc.returncode == 0, proc.stderr
    results = json.loads(proc.stdout.strip().splitlines()[-1])
    bound_s = 0.05 if be == "rust" else 0.5
    slow = []
    for c, r in zip(cases, results, strict=True):
        label = f"eps={90.0 - c['azi_r']:+.0e} lat_r={c['lat_r']} ell={c['ellipsoid']}"
        assert r["sizes"] == [0, 0, 0, 0], f"{be} {label}: expected 0 hits, got {r['sizes']}"
        if r["dt"] >= bound_s:
            slow.append(f"{label} azi_r={c['azi_r']!r} max_hits={c['max_hits']}: {r['dt']:.3f}s")
    assert not slow, f"{be}: slow cases (bound {bound_s}s):\n" + "\n".join(slow)


@pytest.mark.parametrize("hemi", [1, -1])
def test_within_tight_spiral_in_band_hits_parity_and_residuals(hemi: int) -> None:
    """When the geodesic window *does* enter the rhumb's band, hits are found and verified."""
    c = _spiral_case(hemi, 1e-2, "east")
    c["s_geod_max"] = 1.25e7  # passes within 0.3 deg of the pole
    results: dict[str, tuple[Any, ...]] = {}
    for be in RGI_BACKENDS:
        with dromic.geodesic_backend(be):  # type: ignore[arg-type]
            results[be] = tuple(np.asarray(r) for r in _within(c, max_hits=6))
    lat, lon, sg, sr = results["numpy"]
    assert lat.size >= 1
    assert np.all(np.diff(sg) >= 0.0)
    assert np.all(np.abs(sr) <= c["s_rhumb_max"] * (1 + 1e-12))
    assert np.all((sg >= 0.0) & (sg <= c["s_geod_max"]))
    for i in range(lat.size):
        gla, glo, _ = dromic.geodesic_direct_scalar(c["lat_g"], c["lon_g"], c["azi_g"], sg[i])
        rla, rlo = dromic.rhumb_direct_scalar(c["lat_r"], c["lon_r"], c["azi_r"], sr[i])
        gd = dromic.geodesic_distance_scalar(gla, glo, lat[i], lon[i])
        rd = dromic.geodesic_distance_scalar(rla, rlo, lat[i], lon[i])
        assert gd < 1e-3 and rd < 1e-3, (i, gd, rd)
    if "rust" in results:
        r_lat, r_lon, r_sg, r_sr = results["rust"]
        assert r_lat.shape == lat.shape
        np.testing.assert_allclose(r_lat, lat, rtol=0.0, atol=1e-9)
        assert np.all(np.abs(np.remainder(r_lon - lon + 180.0, 360.0) - 180.0) <= 1e-9)
        np.testing.assert_allclose(r_sg, sg, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(r_sr, sr, rtol=1e-12, atol=1e-6)


# ---------------------------------------------------------------------------
# Bug #4a: negative Arrow offsets are rejected
# ---------------------------------------------------------------------------


def _arrow_helpers() -> Any:
    from tests import test_geoarrow_interop as h

    return h


@pytest.mark.parametrize("offset", [-1, -8, -(2**40)])
def test_arrow_1d_negative_offset_rejected(offset: int) -> None:
    h = _arrow_helpers()
    from dromic._interop import _from_arrow_1d_float64

    vals = np.array([999.0, 10.0, 20.0, 30.0])

    def _obj() -> Any:
        return h._SyntheticArrowArray(
            lambda: h._make_schema_capsule(b"g"),
            lambda: h._make_1d_capsule(vals[1:], length=3, offset=offset),
        )

    with pytest.raises(ValueError, match=r"(?i)offset"):
        _from_arrow_1d_float64(_obj())
    with pytest.raises(ValueError, match=r"(?i)offset"):
        dromic.rhumb_distance(_obj(), 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match=r"(?i)offset"):
        dromic.geodesic_distance(_obj(), 0.0, 1.0, 1.0)
    # Nullable column with a validity bitmap: the bitmap read must not go out of bounds either
    vbits = [True, True, True]

    def _obj_nullable() -> Any:
        return h._SyntheticArrowArray(
            lambda: h._make_schema_capsule(b"g"),
            lambda: h._make_1d_capsule(
                vals[1:], length=3, offset=offset, valid_bits=vbits, null_count=-1
            ),
        )

    with pytest.raises(ValueError, match=r"(?i)offset"):
        _from_arrow_1d_float64(_obj_nullable())
    # Sanity: the same producer with offset=0 decodes fine
    ok = h._SyntheticArrowArray(
        lambda: h._make_schema_capsule(b"g"),
        lambda: h._make_1d_capsule(vals[1:], length=3, offset=0),
    )
    np.testing.assert_array_equal(np.asarray(_from_arrow_1d_float64(ok)), vals[1:])


def _fsl2_obj(parent_offset: int, child_offset: int) -> Any:
    h = _arrow_helpers()
    from dromic._interop import _ARROW_ARRAY_NAME, _CAPSULE_ARRAY_DTOR, _PY_MEM_RAW_MALLOC

    raw_xy = np.arange(20, dtype=np.float64)

    def _make() -> Any:
        raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(h._ArrowArray))
        ctypes.memset(raw, 0, ctypes.sizeof(h._ArrowArray))
        a = h._ArrowArray.from_address(raw)
        h._fill_fsl2_array(
            a, raw_xy, length=3, parent_offset=parent_offset, child_offset=child_offset
        )
        return h._PY_CAPSULE_NEW(raw, _ARROW_ARRAY_NAME, _CAPSULE_ARRAY_DTOR)

    return h._SyntheticArrowArray(
        lambda: h._make_schema_capsule(b"+w:2", children=[(b"g", b"xy")]), _make
    )


def _struct_obj(parent_offset: int, x_offset: int, y_offset: int) -> Any:
    h = _arrow_helpers()
    from dromic._interop import _ARROW_ARRAY_NAME, _CAPSULE_ARRAY_DTOR, _PY_MEM_RAW_MALLOC

    xs = np.arange(8, dtype=np.float64)
    ys = np.arange(8, dtype=np.float64) + 10.0

    def _make() -> Any:
        raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(h._ArrowArray))
        ctypes.memset(raw, 0, ctypes.sizeof(h._ArrowArray))
        a = h._ArrowArray.from_address(raw)
        h._fill_struct_xy_array(
            a,
            xs,
            ys,
            length=3,
            parent_offset=parent_offset,
            x_offset=x_offset,
            y_offset=y_offset,
        )
        return h._PY_CAPSULE_NEW(raw, _ARROW_ARRAY_NAME, _CAPSULE_ARRAY_DTOR)

    return h._SyntheticArrowArray(
        lambda: h._make_schema_capsule(b"+s", children=[(b"g", b"x"), (b"g", b"y")]), _make
    )


@pytest.mark.parametrize(("parent_offset", "child_offset"), [(-1, 0), (0, -1), (-2, -2)])
def test_arrow_fsl2_negative_parent_or_child_offset_rejected(
    parent_offset: int, child_offset: int
) -> None:
    for fn in (dromic.from_lonlat, dromic.to_lonlat):
        with pytest.raises(ValueError, match=r"(?i)offset"):
            fn(_fsl2_obj(parent_offset, child_offset))
    # Positive control
    got = dromic.from_lonlat(_fsl2_obj(1, 0))
    assert got.shape == (3, 2)


@pytest.mark.parametrize(("p", "x", "y"), [(-1, 0, 0), (0, -1, 0), (0, 0, -3)])
def test_arrow_struct_negative_parent_or_child_offset_rejected(p: int, x: int, y: int) -> None:
    with pytest.raises(ValueError, match=r"(?i)offset"):
        dromic.from_lonlat(_struct_obj(p, x, y))
    assert dromic.from_lonlat(_struct_obj(1, 0, 0)).shape == (3, 2)


# ---------------------------------------------------------------------------
# Bug #4b: importing dromic never touches ctypes.pythonapi (lazy Arrow C-API init)
# ---------------------------------------------------------------------------


def _run_py(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=120
    )


def test_import_dromic_does_not_touch_ctypes_pythonapi() -> None:
    code = r"""
import ctypes

class _Guard:
    def __getattr__(self, name):
        raise AssertionError(f"ctypes.pythonapi.{name} touched at import time")
    def __getitem__(self, name):
        raise AssertionError(f"ctypes.pythonapi[{name!r}] touched at import time")

ctypes.pythonapi = _Guard()

import numpy as np
import dromic
import dromic._interop as interop

assert interop._ARROW_C_API is None, "Arrow C-API initialized eagerly"
# Core numeric APIs and non-Arrow interop never initialize the Arrow C-API either
dromic.rhumb_distance(np.array([0.0, 1.0]), 0.0, 1.0, 1.0)
dromic.geodesic_distance(np.array([0.0, 1.0]), 0.0, 1.0, 1.0)
dromic.from_lonlat(np.array([[10.0, 20.0]]))
dromic.to_lonlat(np.array([[20.0, 10.0]]))
assert interop._ARROW_C_API is None
assert "GeoArrowPointArray" in dromic.__all__
print("OK")
"""
    proc = _run_py(code)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("OK")


def test_arrow_without_pythonapi_raises_runtime_error_only_on_use() -> None:
    code = r"""
import ctypes
del ctypes.pythonapi

import dromic
d = dromic.rhumb_distance_scalar(0.0, 0.0, 1.0, 1.0)
assert d > 0.0
arr = dromic.to_geoarrow([[10.0, 20.0], [30.0, 40.0]])
assert isinstance(arr, dromic.GeoArrowPointArray)
try:
    arr.__arrow_c_array__()
except RuntimeError as exc:
    assert "pythonapi" in str(exc), str(exc)
else:
    raise AssertionError("expected RuntimeError without ctypes.pythonapi")
print("OK")
"""
    proc = _run_py(code)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("OK")


def test_arrow_capsules_released_cleanly_at_interpreter_shutdown() -> None:
    """Capsules that outlive module teardown must not raise unraisable errors (Bug #4b)."""
    code = r"""
import dromic
_keep = [dromic.to_geoarrow([[1.0, 2.0], [3.0, 4.0]]).__arrow_c_array__() for _ in range(8)]
import builtins
builtins._dromic_keep = _keep  # survives until the very end of finalization
print("OK")
"""
    proc = _run_py(code)
    assert proc.returncode == 0, proc.stderr
    assert "Exception ignored" not in proc.stderr, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr


# ---------------------------------------------------------------------------
# Bug #5: concurrent backend toggling while other threads compute
# ---------------------------------------------------------------------------


def test_concurrent_backend_toggling_and_compute_stress() -> None:
    rng = np.random.default_rng(20261216)
    n = 257
    la1 = rng.uniform(-70.0, 70.0, n)
    lo1 = rng.uniform(-180.0, 180.0, n)
    la2 = rng.uniform(-70.0, 70.0, n)
    lo2 = rng.uniform(-180.0, 180.0, n)
    orig_r = dromic.get_rhumb_backend()
    orig_g = dromic.get_geodesic_backend()

    with dromic.rhumb_backend("numpy"), dromic.geodesic_backend("numpy"):
        ref_rd = dromic.rhumb_distance(la1, lo1, la2, lo2)
        ref_rs = dromic.rhumb_distance_scalar(10.0, 20.0, 30.0, 40.0)
        ref_ga1, _, ref_gs = dromic.geodesic_inverse(la1, lo1, la2, lo2)
        ref_gl = dromic.GeodesicLine(36.85, -76.29, 47.0).position(np.linspace(0, 5e6, 33))
        ref_gls = dromic.GeodesicLine(36.85, -76.29, 47.0).position_scalar(1.0e6)

    errors: list[BaseException] = []
    stop = threading.Event()
    n_iter = 60
    barrier = threading.Barrier(8)

    def _check() -> None:
        np.testing.assert_allclose(
            dromic.rhumb_distance(la1, lo1, la2, lo2), ref_rd, rtol=1e-12, atol=1e-6
        )
        assert abs(dromic.rhumb_distance_scalar(10.0, 20.0, 30.0, 40.0) - ref_rs) <= 1e-6
        ga1, _, gs = dromic.geodesic_inverse(la1, lo1, la2, lo2)
        np.testing.assert_allclose(gs, ref_gs, rtol=0.0, atol=1.5e-8)
        assert float(np.max(np.abs(np.remainder(ga1 - ref_ga1 + 180.0, 360.0) - 180.0))) <= 1e-9
        gl = dromic.GeodesicLine(36.85, -76.29, 47.0)
        pos = gl.position(np.linspace(0, 5e6, 33))
        for p, r in zip(pos, ref_gl, strict=True):
            np.testing.assert_allclose(p, r, rtol=0.0, atol=1e-9)
        ps = gl.position_scalar(1.0e6)
        assert all(abs(a - b) <= 1e-9 for a, b in zip(ps, ref_gls, strict=True))

    def _toggler(tid: int) -> None:
        try:
            barrier.wait(timeout=30)
            for it in range(n_iter):
                rb = RHUMB_BACKENDS[(tid + it) % len(RHUMB_BACKENDS)]
                gb = GEOD_BACKENDS[(tid + 2 * it) % len(GEOD_BACKENDS)]
                with dromic.backend(rb):  # type: ignore[arg-type]
                    assert dromic.get_rhumb_backend() == rb
                    with dromic.geodesic_backend(gb):  # type: ignore[arg-type]
                        assert dromic.get_geodesic_backend() == gb
                        _check()
                    assert dromic.get_rhumb_backend() == rb
        except BaseException as exc:
            errors.append(exc)
            stop.set()

    def _worker() -> None:
        try:
            barrier.wait(timeout=30)
            for _ in range(n_iter):
                if stop.is_set():
                    return
                # Context-local scopes in other threads never leak into this thread
                assert dromic.get_rhumb_backend() == orig_r
                assert dromic.get_geodesic_backend() == orig_g
                _check()
        except BaseException as exc:
            errors.append(exc)
            stop.set()

    threads = [threading.Thread(target=_toggler, args=(i,)) for i in range(4)]
    threads += [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert not any(t.is_alive() for t in threads), "stress threads hung"
    if errors:
        raise errors[0]
    assert dromic.get_rhumb_backend() == orig_r
    assert dromic.get_geodesic_backend() == orig_g


def test_concurrent_global_backend_switch_never_tears_dispatch() -> None:
    """``set_*_backend`` racing with compute: every call returns a correct result."""
    orig_r = dromic.get_rhumb_backend()
    orig_g = dromic.get_geodesic_backend()
    orig_par, orig_thr = dromic.get_numba_parallel()
    la = np.linspace(-60.0, 60.0, 101)
    with dromic.rhumb_backend("numpy"), dromic.geodesic_backend("numpy"):
        ref_r = dromic.rhumb_distance(la, 0.0, 10.0, 20.0)
        ref_g = dromic.geodesic_distance(la, 0.0, 10.0, 20.0)
    errors: list[BaseException] = []
    done = threading.Event()

    def _switcher() -> None:
        try:
            for it in range(200):
                dromic.set_rhumb_backend(RHUMB_BACKENDS[it % len(RHUMB_BACKENDS)])  # type: ignore[arg-type]
                dromic.set_geodesic_backend(GEOD_BACKENDS[it % len(GEOD_BACKENDS)])  # type: ignore[arg-type]
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    def _reader() -> None:
        try:
            while not done.is_set():
                np.testing.assert_allclose(
                    dromic.rhumb_distance(la, 0.0, 10.0, 20.0), ref_r, rtol=1e-12, atol=1e-6
                )
                np.testing.assert_allclose(
                    dromic.geodesic_distance(la, 0.0, 10.0, 20.0), ref_g, rtol=0.0, atol=1.5e-8
                )
                dromic.GeodesicLine(0.0, 0.0, 45.0).position_scalar(1e6)
        except BaseException as exc:
            errors.append(exc)

    try:
        ts = [threading.Thread(target=_switcher)] + [
            threading.Thread(target=_reader) for _ in range(4)
        ]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=300)
    finally:
        dromic.set_rhumb_backend(orig_r, parallel=orig_par, parallel_threshold=orig_thr)
        dromic.set_geodesic_backend(orig_g)
    if errors:
        raise errors[0]


# ---------------------------------------------------------------------------
# bool parallel_threshold is rejected everywhere
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [True, False])
def test_parallel_threshold_bool_rejected(bad: bool) -> None:
    orig_r = dromic.get_rhumb_backend()
    orig_g = dromic.get_geodesic_backend()
    orig_par, orig_thr = dromic.get_numba_parallel()
    try:
        with pytest.raises(TypeError):
            dromic.set_rhumb_backend(orig_r, parallel_threshold=bad)
        with pytest.raises(TypeError):
            dromic.set_geodesic_backend(orig_g, parallel_threshold=bad)
        with pytest.raises(TypeError):
            dromic.set_backend(orig_r, parallel_threshold=bad)
        with pytest.raises(TypeError), dromic.backend(orig_r, parallel_threshold=bad):
            pass
        with pytest.raises(TypeError), dromic.rhumb_backend(orig_r, parallel_threshold=bad):
            pass
        with pytest.raises(TypeError), dromic.geodesic_backend(orig_g, parallel_threshold=bad):
            pass
        with pytest.raises(TypeError):
            dromic.set_numba_parallel(True, threshold=bad)
        # Plain integers are still accepted
        with dromic.rhumb_backend(orig_r, parallel_threshold=1024):
            pass
        with dromic.geodesic_backend(orig_g, parallel_threshold=4096):
            pass
    finally:
        dromic.set_rhumb_backend(orig_r, parallel=orig_par, parallel_threshold=orig_thr)
        dromic.set_geodesic_backend(orig_g)
    assert dromic.get_rhumb_backend() == orig_r
    assert dromic.get_geodesic_backend() == orig_g
