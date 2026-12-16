"""v0.8.0 regression tests: memory-layout matrix for inputs and ``out=`` (Bugs #1 / #2).

Bug #1: the Rust bridge built misaligned ``&[f64]`` / ``&mut [f64]`` slices from unaligned
NumPy buffers (undefined behaviour). Bug #2: the tiny-1D pure-Python fast paths crashed with
``NotImplementedError: memoryview: unsupported format =d`` on unaligned ``float64`` inputs.

Every public rhumb/geodesic ``{inverse,direct,distance,azimuth}`` entry point is exercised on
every available backend with unaligned, big-endian (``>f8`` / ``>f4``), Fortran-ordered,
negative-stride, strided, read-only, 0-D and empty inputs at a tiny batch size (hits the
small-N fast paths) and a large batch size (hits the batch / SIMD / Rayon kernels). Results must
be *bitwise* identical to the same backend's result on aligned, native, C-contiguous inputs.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

import dromic

# ---------------------------------------------------------------------------
# Backend discovery
# ---------------------------------------------------------------------------


def _usable(ctx: Callable[[str], contextlib.AbstractContextManager[None]], be: str) -> bool:
    try:
        with ctx(be):
            return True
    except (ImportError, RuntimeError, ValueError):
        return False


RHUMB_BACKENDS = [b for b in ("numpy", "numba", "rust") if _usable(dromic.rhumb_backend, b)]
GEOD_BACKENDS = [b for b in ("numpy", "pyproj", "rust") if _usable(dromic.geodesic_backend, b)]

# (name, family, n_outputs, kind) -- kind selects how the 3rd/4th arguments are generated
FUNCS: list[tuple[str, str, int, str]] = [
    ("rhumb_inverse", "rhumb", 2, "inverse"),
    ("rhumb_direct", "rhumb", 2, "direct"),
    ("rhumb_distance", "rhumb", 1, "inverse"),
    ("rhumb_azimuth", "rhumb", 1, "inverse"),
    ("geodesic_inverse", "geodesic", 3, "inverse"),
    ("geodesic_direct", "geodesic", 3, "direct"),
    ("geodesic_distance", "geodesic", 1, "inverse"),
    ("geodesic_azimuth", "geodesic", 1, "inverse"),
]


def _cases() -> Iterator[Any]:
    for name, family, nout, kind in FUNCS:
        backends = RHUMB_BACKENDS if family == "rhumb" else GEOD_BACKENDS
        for be in backends:
            yield pytest.param(name, family, nout, kind, be, id=f"{name}-{be}")


CASES = list(_cases())


@contextlib.contextmanager
def _backend(family: str, be: str) -> Iterator[None]:
    ctx = dromic.rhumb_backend if family == "rhumb" else dromic.geodesic_backend
    with ctx(be):  # type: ignore[arg-type]
        yield


def _inputs(kind: str, n: int, seed: int = 20261216) -> list[np.ndarray[Any, Any]]:
    rng = np.random.default_rng(seed + n)
    lat1 = rng.uniform(-80.0, 80.0, n)
    lon1 = rng.uniform(-180.0, 180.0, n)
    if kind == "inverse":
        return [lat1, lon1, rng.uniform(-80.0, 80.0, n), rng.uniform(-180.0, 180.0, n)]
    return [lat1, lon1, rng.uniform(0.0, 360.0, n), rng.uniform(-5.0e6, 5.0e6, n)]


def _as_tuple(res: Any) -> tuple[Any, ...]:
    return res if isinstance(res, tuple) else (res,)


# ---------------------------------------------------------------------------
# Layout transforms
# ---------------------------------------------------------------------------


def _unaligned(a: np.ndarray[Any, Any], dtype: Any = None) -> np.ndarray[Any, Any]:
    """Copy ``a`` into a buffer whose data pointer is offset by 1 byte (``ptr % 8 == 1``)."""
    dt = np.dtype(dtype if dtype is not None else a.dtype)
    raw = np.zeros(1 + dt.itemsize * a.size, dtype=np.uint8)
    out = raw[1:].view(dt).reshape(a.shape)
    out[...] = a
    if a.size:
        assert not out.flags.aligned
        assert out.ctypes.data % dt.alignment != 0
    return out


def _neg_stride(a: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    out = np.ascontiguousarray(a[::-1])[::-1]
    assert out.strides[0] < 0 or a.size <= 1
    return out


def _strided(a: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    buf = np.full(2 * a.size, np.nan, dtype=a.dtype)
    out = buf[::2]
    out[...] = a
    return out


def _readonly(a: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    out = a.copy()
    out.setflags(write=False)
    return out


# name -> (transform applied to the test inputs, transform applied to the reference inputs)
_IDENT: Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]] = lambda a: a  # noqa: E731
LAYOUTS: dict[str, tuple[Callable[..., Any], Callable[..., Any]]] = {
    "unaligned": (_unaligned, _IDENT),
    "big_endian_f8": (lambda a: a.astype(">f8"), _IDENT),
    "unaligned_big_endian_f8": (lambda a: _unaligned(a, ">f8"), _IDENT),
    "big_endian_f4": (lambda a: a.astype(">f4"), lambda a: a.astype("<f4")),
    "unaligned_f4": (lambda a: _unaligned(a.astype(np.float32)), lambda a: a.astype(np.float32)),
    "fortran_2d": (
        lambda a: np.asfortranarray(a.reshape(2, -1)),
        lambda a: np.ascontiguousarray(a.reshape(2, -1)),
    ),
    "negative_stride": (_neg_stride, _IDENT),
    "strided": (_strided, _IDENT),
    "readonly": (_readonly, _IDENT),
}

SIZES = [4, 5000]


def _maxulp_for(be: str, n: int) -> int:
    """Strict 0-ULP everywhere except tiny-1D ``numpy`` (`n <= 50`), where aligned
    contiguous inputs use CPython ``math.*`` scalar loops while unaligned/strided inputs
    route through vectorized NumPy SIMD ufuncs (up to 1-2 ULP difference on Linux glibc).
    """
    return 4 if (be == "numpy" and n <= 50) else 0


def _assert_bitwise(
    got: tuple[Any, ...], ref: tuple[Any, ...], label: str, *, maxulp: int = 0
) -> None:
    assert len(got) == len(ref), label
    for i, (g, r) in enumerate(zip(got, ref, strict=True)):
        g_arr = np.asarray(g)
        r_arr = np.asarray(r)
        assert g_arr.shape == r_arr.shape, f"{label}[{i}] shape {g_arr.shape} != {r_arr.shape}"
        assert g_arr.dtype == r_arr.dtype, f"{label}[{i}] dtype {g_arr.dtype} != {r_arr.dtype}"
        if maxulp == 0:
            np.testing.assert_array_equal(g_arr, r_arr, err_msg=f"{label}[{i}]", strict=True)
        else:
            np.testing.assert_array_equal(
                np.isnan(g_arr), np.isnan(r_arr), err_msg=f"{label}[{i}] NaN mask"
            )
            fin = ~np.isnan(r_arr)
            if np.any(fin):
                np.testing.assert_array_max_ulp(g_arr[fin], r_arr[fin], maxulp=maxulp)


# ---------------------------------------------------------------------------
# 1. Inputs: every layout, every function, every backend, tiny and large N
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize(("name", "family", "nout", "kind", "be"), CASES)
def test_input_layout_matches_native_bitwise(
    name: str, family: str, nout: int, kind: str, be: str, layout: str, n: int
) -> None:
    fn = getattr(dromic, name)
    xform, ref_xform = LAYOUTS[layout]
    base = _inputs(kind, n)
    ref_args = [np.ascontiguousarray(ref_xform(a)) for a in base]
    test_args = [xform(a) for a in base]
    snapshots = [a.copy() for a in test_args]
    with _backend(family, be):
        ref = _as_tuple(fn(*ref_args))
        got = _as_tuple(fn(*test_args))
    assert len(got) == nout
    _assert_bitwise(got, ref, f"{name}[{be}] layout={layout} n={n}", maxulp=_maxulp_for(be, n))
    # Inputs are never modified
    for a, snap in zip(test_args, snapshots, strict=True):
        np.testing.assert_array_equal(a, snap, strict=True)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize(("name", "family", "nout", "kind", "be"), CASES)
def test_mixed_layouts_per_argument(
    name: str, family: str, nout: int, kind: str, be: str, n: int
) -> None:
    """Each argument has a different pathological layout (forces the general fallback path)."""
    fn = getattr(dromic, name)
    a0, a1, a2, a3 = _inputs(kind, n)
    with _backend(family, be):
        ref = _as_tuple(fn(a0, a1, a2, a3))
        got = _as_tuple(fn(_unaligned(a0), a1.astype(">f8"), _neg_stride(a2), _readonly(a3)))
        got2 = _as_tuple(fn(a0, _unaligned(a1, ">f8"), _strided(a2), _unaligned(a3)))
    _assert_bitwise(got, ref, f"{name}[{be}] mixed-1 n={n}", maxulp=_maxulp_for(be, n))
    _assert_bitwise(got2, ref, f"{name}[{be}] mixed-2 n={n}", maxulp=_maxulp_for(be, n))


@pytest.mark.parametrize(("name", "family", "nout", "kind", "be"), CASES)
def test_unaligned_broadcast_scalar_and_array(
    name: str, family: str, nout: int, kind: str, be: str
) -> None:
    """Unaligned array broadcast against Python scalars (1 -> K paths)."""
    fn = getattr(dromic, name)
    for n in (3, 4, 17, 2048):
        a0, a1, a2, a3 = _inputs(kind, n)
        with _backend(family, be):
            ref = _as_tuple(fn(float(a0[0]), float(a1[0]), a2, a3))
            got = _as_tuple(fn(float(a0[0]), float(a1[0]), _unaligned(a2), _unaligned(a3)))
        _assert_bitwise(got, ref, f"{name}[{be}] scalar+unaligned n={n}", maxulp=_maxulp_for(be, n))


# ---------------------------------------------------------------------------
# 2. 0-D and empty inputs
# ---------------------------------------------------------------------------


def _zero_d_variants(v: float) -> dict[str, np.ndarray[Any, Any]]:
    ro = np.array(v)
    ro.setflags(write=False)
    return {
        "native": np.array(v),
        "big_endian": np.array(v, dtype=">f8"),
        "unaligned": _unaligned(np.array(v)),
        "unaligned_big_endian": _unaligned(np.array(v), ">f8"),
        "readonly": ro,
    }


@pytest.mark.parametrize(("name", "family", "nout", "kind", "be"), CASES)
def test_zero_d_inputs_match_python_floats(
    name: str, family: str, nout: int, kind: str, be: str
) -> None:
    fn = getattr(dromic, name)
    base = _inputs(kind, 3)
    for i in range(3):
        vals = [float(a[i]) for a in base]
        with _backend(family, be):
            ref = _as_tuple(fn(*vals))
            for label in _zero_d_variants(0.0):
                args = [_zero_d_variants(v)[label] for v in vals]
                got = _as_tuple(fn(*args))
                assert len(got) == nout
                for g, r in zip(got, ref, strict=True):
                    assert np.ndim(g) == 0, f"{name}[{be}] 0-D {label} returned ndim>0"
                    gf, rf = float(g), float(r)
                    assert gf == rf or (gf != gf and rf != rf), (
                        f"{name}[{be}] 0-D {label}: {gf!r} != {rf!r}"
                    )


@pytest.mark.parametrize(("name", "family", "nout", "kind", "be"), CASES)
def test_empty_inputs_all_layouts(name: str, family: str, nout: int, kind: str, be: str) -> None:
    fn = getattr(dromic, name)
    e = np.empty(0)
    variants = {
        "native": e,
        "big_endian": e.astype(">f8"),
        "unaligned": np.zeros(1, np.uint8)[1:].view(np.float64),
        "readonly": _readonly(e),
        "negative_stride": e[::-1],
    }
    with _backend(family, be):
        for label, arr in variants.items():
            got = _as_tuple(fn(arr, arr, arr, arr))
            assert len(got) == nout
            for g in got:
                assert isinstance(g, np.ndarray) and g.shape == (0,), f"{name}[{be}] {label}"
                assert g.dtype == np.float64


# ---------------------------------------------------------------------------
# 3. out= buffers
# ---------------------------------------------------------------------------


def _out_variant(layout: str, n: int) -> np.ndarray[Any, Any]:
    if layout == "native":
        return np.full(n, -1.0)
    if layout == "unaligned":
        return _unaligned(np.full(n, -1.0))
    if layout == "big_endian":
        return np.full(n, -1.0, dtype=">f8")
    if layout == "unaligned_big_endian":
        return _unaligned(np.full(n, -1.0), ">f8")
    if layout == "negative_stride":
        return _neg_stride(np.full(n, -1.0))
    if layout == "strided":
        return _strided(np.full(n, -1.0))
    if layout == "readonly":
        return _readonly(np.full(n, -1.0))
    raise AssertionError(layout)


OUT_LAYOUTS = [
    "unaligned",
    "big_endian",
    "unaligned_big_endian",
    "negative_stride",
    "strided",
    "readonly",
]


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("layout", OUT_LAYOUTS)
@pytest.mark.parametrize(("name", "family", "nout", "kind", "be"), CASES)
def test_out_buffer_layouts_exact_or_rejected(
    name: str, family: str, nout: int, kind: str, be: str, layout: str, n: int
) -> None:
    """Non-native ``out=`` buffers are either filled bit-exactly or cleanly rejected.

    Never silently written with wrong bytes / misaligned stores. Read-only buffers must raise.
    """
    fn = getattr(dromic, name)
    args = _inputs(kind, n)
    outs = tuple(_out_variant(layout, n) for _ in range(nout))
    out_arg: Any = outs if nout > 1 else outs[0]
    with _backend(family, be):
        ref = _as_tuple(fn(*args))
        try:
            res = fn(*args, out=out_arg)
        except (ValueError, TypeError) as exc:
            if layout == "readonly":
                assert "writ" in str(exc).lower() or "read" in str(exc).lower(), str(exc)
            return
    assert layout != "readonly", f"{name}[{be}] accepted a read-only out= buffer"
    got = _as_tuple(res)
    for g, o in zip(got, outs, strict=True):
        assert g is o, f"{name}[{be}] out={layout}: result is not the provided buffer"
    _assert_bitwise(
        tuple(np.asarray(o, dtype=np.float64) for o in outs),
        ref,
        f"{name}[{be}] out={layout} n={n}",
        maxulp=_maxulp_for(be, n),
    )


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize(("name", "family", "nout", "kind", "be"), CASES)
def test_unaligned_inputs_with_native_out(
    name: str, family: str, nout: int, kind: str, be: str, n: int
) -> None:
    fn = getattr(dromic, name)
    args = _inputs(kind, n)
    outs = tuple(np.full(n, -1.0) for _ in range(nout))
    out_arg: Any = outs if nout > 1 else outs[0]
    with _backend(family, be):
        ref = _as_tuple(fn(*args))
        res = _as_tuple(fn(*[_unaligned(a) for a in args], out=out_arg))
    for g, o in zip(res, outs, strict=True):
        assert g is o
    _assert_bitwise(
        outs, ref, f"{name}[{be}] unaligned-in/native-out n={n}", maxulp=_maxulp_for(be, n)
    )


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize(("name", "family", "nout", "kind", "be"), CASES)
def test_unaligned_out_aliasing_unaligned_input(
    name: str, family: str, nout: int, kind: str, be: str, n: int
) -> None:
    """``out=`` aliasing an unaligned input (in-place update) stays exact or is rejected."""
    fn = getattr(dromic, name)
    args = _inputs(kind, n)
    with _backend(family, be):
        ref = _as_tuple(fn(*args))
        ua = [_unaligned(a) for a in args]
        out_bufs = tuple(ua[:nout])
        out_arg: Any = out_bufs if nout > 1 else out_bufs[0]
        try:
            res = _as_tuple(fn(*ua, out=out_arg))
        except (ValueError, TypeError):
            return
    for g, o in zip(res, out_bufs, strict=True):
        assert g is o
    _assert_bitwise(
        tuple(np.asarray(o) for o in out_bufs),
        ref,
        f"{name}[{be}] alias n={n}",
        maxulp=_maxulp_for(be, n),
    )
