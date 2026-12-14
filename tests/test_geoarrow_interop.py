"""Zero-dependency Arrow C Data / Stream Interface & GeoArrow/Polars interop tests.

Uses pure stdlib `ctypes` + `struct` + `numpy` synthetic Arrow C Data (`__arrow_c_array__`)
and Arrow C Stream (`__arrow_c_stream__`) producers (requiring ZERO `pyarrow` / `polars` /
`geoarrow` packages) to verify:
1. Interleaved `FixedSizeList<2, float64|float32>` (`+w:2`) & separated
   `Struct<x: f64|f32, y: f64|f32>` (`+s`) GeoArrow decoding via `from_lonlat` & `to_lonlat`.
2. Arbitrary parent/child offsets (incl. non-byte-aligned bit offsets), nullable rows/coords
   with explicit `null_count > 0` and unknown `null_count == -1` -> `(NaN, NaN)`, all-null
   arrays with `NULL` data buffers, empty `(0, 2)` chunks/streams, and stream error handling.
3. `to_geoarrow(coords, order="latlon"|"lonlat")` (`ARROW:extension:name = geoarrow.point`),
   format (`+w:2`, child `xy: g`), round-trip parity, requested-schema validation, & 0 leaked
   `_LIVE_EXPORTS` capsules across GC and concurrent threads.
4. Zero-copy 1-D Arrow numeric column promotion (`_from_arrow_1d_float64` & end-to-end into
   `rhumb_distance`, `geodesic_distance`, `rhumb_inverse`, `geodesic_inverse`) across float/int
   types, nullable columns -> `NaN`, multi-chunk streams, and zero-copy slice lifetime safety.
"""

from __future__ import annotations

import ctypes
import gc
import importlib.util
import struct
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

import dromic
from dromic._interop import (
    _ARROW_ARRAY_NAME,
    _ARROW_ARRAY_RELEASE_FN,
    _ARROW_FLAG_NULLABLE,
    _ARROW_SCHEMA_NAME,
    _ARROW_SCHEMA_RELEASE_FN,
    _ARROW_STREAM_GET_ERR_FN,
    _ARROW_STREAM_GET_NEXT_FN,
    _ARROW_STREAM_GET_SCHEMA_FN,
    _ARROW_STREAM_NAME,
    _ARROW_STREAM_RELEASE_FN,
    _CAPSULE_ARRAY_DTOR,
    _CAPSULE_DTOR_FN,
    _CAPSULE_SCHEMA_DTOR,
    _LIVE_EXPORTS,
    _PY_CAPSULE_GET_PTR,
    _PY_CAPSULE_GET_PTR_RAW,
    _PY_CAPSULE_NEW,
    _PY_MEM_RAW_FREE,
    _PY_MEM_RAW_MALLOC,
    _ArrowArray,
    _ArrowArrayStream,
    _ArrowSchema,
    _from_arrow_1d_float64,
    _register_export_state,
    _release_exported_array,
    _release_exported_schema,
)

# ---------------------------------------------------------------------------
# Synthetic Zero-Dependency Arrow C Data & Stream Producers
# ---------------------------------------------------------------------------

_TEST_RELEASE_SCHEMA = _ARROW_SCHEMA_RELEASE_FN(_release_exported_schema)
_TEST_RELEASE_ARRAY = _ARROW_ARRAY_RELEASE_FN(_release_exported_array)


def _pack_validity_bitmap(valid_bits: list[bool]) -> np.ndarray[Any, np.dtype[np.uint8]]:
    """Pack LSB-first Arrow validity bitmap."""
    n_bytes = (len(valid_bits) + 7) // 8
    buf = np.zeros(max(1, n_bytes), dtype=np.uint8)
    for i, bit in enumerate(valid_bits):
        if bit:
            buf[i // 8] |= np.uint8(1 << (i % 8))
    return buf


def _make_schema_capsule(
    fmt: bytes,
    name: bytes = b"",
    children: list[tuple[bytes, bytes]] | None = None,
) -> Any:
    raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(_ArrowSchema))
    ctypes.memset(raw, 0, ctypes.sizeof(_ArrowSchema))
    schema = _ArrowSchema.from_address(raw)
    keep: list[Any] = [fmt, name]
    if children:
        c_structs: list[_ArrowSchema] = []
        c_ptrs = (ctypes.POINTER(_ArrowSchema) * len(children))()
        for idx, (cfmt, cname) in enumerate(children):
            cs = _ArrowSchema()
            cs.format = cfmt
            cs.name = cname
            cs.flags = _ARROW_FLAG_NULLABLE
            cs.n_children = 0
            cs.private_data = ctypes.c_void_p(_register_export_state((cs, cfmt, cname)))
            cs.release = _TEST_RELEASE_SCHEMA
            c_structs.append(cs)
            c_ptrs[idx] = ctypes.pointer(cs)
        keep.extend([c_structs, c_ptrs])
        schema.n_children = len(children)
        schema.children = c_ptrs
    else:
        schema.n_children = 0
    schema.format = fmt
    schema.name = name
    schema.flags = _ARROW_FLAG_NULLABLE
    schema.private_data = ctypes.c_void_p(_register_export_state(tuple(keep)))
    schema.release = _TEST_RELEASE_SCHEMA
    return _PY_CAPSULE_NEW(raw, _ARROW_SCHEMA_NAME, _CAPSULE_SCHEMA_DTOR)


def _fill_1d_arrow_array(
    arr: _ArrowArray,
    values: np.ndarray[Any, Any] | None,
    *,
    length: int,
    offset: int = 0,
    valid_bits: list[bool] | None = None,
    null_count: int | None = None,
    release_counter: list[int] | None = None,
) -> None:
    keep: list[Any] = []
    bmp_ptr = 0
    if valid_bits is not None:
        bmp = _pack_validity_bitmap(valid_bits)
        keep.append(bmp)
        bmp_ptr = int(bmp.ctypes.data)
    val_ptr = 0
    if values is not None:
        v_contig = np.ascontiguousarray(values)
        keep.append(v_contig)
        val_ptr = int(v_contig.ctypes.data)

    bufs = (ctypes.c_void_p * 2)(bmp_ptr, val_ptr)
    keep.append(bufs)

    if null_count is None:
        if valid_bits is None:
            nc = 0
        else:
            nc = sum(1 for b in valid_bits[offset : offset + length] if not b)
    else:
        nc = null_count

    arr.length = length
    arr.null_count = nc
    arr.offset = offset
    arr.n_buffers = 2
    arr.n_children = 0
    arr.buffers = bufs
    arr.children = None
    arr.dictionary = None

    def _rel(ptr: Any) -> None:
        if release_counter is not None:
            release_counter[0] += 1
        _release_exported_array(ptr)

    rel_cb = _ARROW_ARRAY_RELEASE_FN(_rel)
    keep.append(rel_cb)
    arr.private_data = ctypes.c_void_p(_register_export_state(tuple(keep)))
    arr.release = rel_cb


def _make_1d_capsule(
    values: np.ndarray[Any, Any] | None,
    *,
    length: int | None = None,
    offset: int = 0,
    valid_bits: list[bool] | None = None,
    null_count: int | None = None,
    release_counter: list[int] | None = None,
) -> Any:
    raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(_ArrowArray))
    ctypes.memset(raw, 0, ctypes.sizeof(_ArrowArray))
    arr = _ArrowArray.from_address(raw)
    n = (len(values) - offset) if length is None and values is not None else (length or 0)
    _fill_1d_arrow_array(
        arr,
        values,
        length=n,
        offset=offset,
        valid_bits=valid_bits,
        null_count=null_count,
        release_counter=release_counter,
    )
    return _PY_CAPSULE_NEW(raw, _ARROW_ARRAY_NAME, _CAPSULE_ARRAY_DTOR)


def _fill_fsl2_array(
    arr: _ArrowArray,
    flat_xy: np.ndarray[Any, Any] | None,
    *,
    length: int,
    parent_offset: int = 0,
    child_offset: int = 0,
    parent_valid: list[bool] | None = None,
    child_valid: list[bool] | None = None,
    parent_null_count: int | None = None,
    child_null_count: int | None = None,
) -> None:
    keep: list[Any] = []
    child = _ArrowArray()
    child_len = 2 * (parent_offset + length) if flat_xy is not None else 0
    _fill_1d_arrow_array(
        child,
        flat_xy,
        length=child_len,
        offset=child_offset,
        valid_bits=child_valid,
        null_count=child_null_count,
    )
    c_ptrs = (ctypes.POINTER(_ArrowArray) * 1)(ctypes.pointer(child))
    keep.extend([child, c_ptrs])

    bmp_ptr = 0
    if parent_valid is not None:
        bmp = _pack_validity_bitmap(parent_valid)
        keep.append(bmp)
        bmp_ptr = int(bmp.ctypes.data)
    bufs = (ctypes.c_void_p * 1)(bmp_ptr)
    keep.append(bufs)

    nc = (
        parent_null_count
        if parent_null_count is not None
        else (
            0
            if parent_valid is None
            else sum(1 for b in parent_valid[parent_offset : parent_offset + length] if not b)
        )
    )
    arr.length = length
    arr.null_count = nc
    arr.offset = parent_offset
    arr.n_buffers = 1
    arr.n_children = 1
    arr.buffers = bufs
    arr.children = c_ptrs
    arr.dictionary = None
    arr.private_data = ctypes.c_void_p(_register_export_state(tuple(keep)))
    arr.release = _TEST_RELEASE_ARRAY


def _fill_struct_xy_array(
    arr: _ArrowArray,
    xs: np.ndarray[Any, Any] | None,
    ys: np.ndarray[Any, Any] | None,
    *,
    length: int,
    parent_offset: int = 0,
    x_offset: int = 0,
    y_offset: int = 0,
    parent_valid: list[bool] | None = None,
    x_valid: list[bool] | None = None,
    y_valid: list[bool] | None = None,
    parent_null_count: int | None = None,
    x_null_count: int | None = None,
    y_null_count: int | None = None,
) -> None:
    keep: list[Any] = []
    cx = _ArrowArray()
    cy = _ArrowArray()
    _fill_1d_arrow_array(
        cx,
        xs,
        length=parent_offset + length if xs is not None else 0,
        offset=x_offset,
        valid_bits=x_valid,
        null_count=x_null_count,
    )
    _fill_1d_arrow_array(
        cy,
        ys,
        length=parent_offset + length if ys is not None else 0,
        offset=y_offset,
        valid_bits=y_valid,
        null_count=y_null_count,
    )
    c_ptrs = (ctypes.POINTER(_ArrowArray) * 2)(ctypes.pointer(cx), ctypes.pointer(cy))
    keep.extend([cx, cy, c_ptrs])

    bmp_ptr = 0
    if parent_valid is not None:
        bmp = _pack_validity_bitmap(parent_valid)
        keep.append(bmp)
        bmp_ptr = int(bmp.ctypes.data)
    bufs = (ctypes.c_void_p * 1)(bmp_ptr)
    keep.append(bufs)

    nc = (
        parent_null_count
        if parent_null_count is not None
        else (
            0
            if parent_valid is None
            else sum(1 for b in parent_valid[parent_offset : parent_offset + length] if not b)
        )
    )
    arr.length = length
    arr.null_count = nc
    arr.offset = parent_offset
    arr.n_buffers = 1
    arr.n_children = 2
    arr.buffers = bufs
    arr.children = c_ptrs
    arr.dictionary = None
    arr.private_data = ctypes.c_void_p(_register_export_state(tuple(keep)))
    arr.release = _TEST_RELEASE_ARRAY


class _SyntheticArrowArray:
    """Minimal producer implementing `__arrow_c_array__`."""

    def __init__(self, schema_fn: Any, array_fn: Any) -> None:
        self._schema_fn = schema_fn
        self._array_fn = array_fn

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        return self._schema_fn(), self._array_fn()


def _stream_dtor(capsule_ptr: Any) -> None:
    raw = _PY_CAPSULE_GET_PTR_RAW(capsule_ptr, _ARROW_STREAM_NAME)
    if not raw:
        return
    sp = ctypes.cast(raw, ctypes.POINTER(_ArrowArrayStream))
    if bool(sp.contents.release):
        sp.contents.release(sp)
    _PY_MEM_RAW_FREE(raw)


_STREAM_DTOR_CB = _CAPSULE_DTOR_FN(_stream_dtor)


class _SyntheticArrowStream:
    """Minimal producer implementing `__arrow_c_stream__` with optional injected error."""

    def __init__(
        self,
        schema_spec: tuple[bytes, list[tuple[bytes, bytes]] | None],
        chunk_fillers: list[Any],
        *,
        fail_get_schema: str | None = None,
        fail_get_next_at: tuple[int, str] | None = None,
    ) -> None:
        self._schema_spec = schema_spec
        self._chunk_fillers = chunk_fillers
        self._fail_get_schema = fail_get_schema
        self._fail_get_next_at = fail_get_next_at

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(_ArrowArrayStream))
        ctypes.memset(raw, 0, ctypes.sizeof(_ArrowArrayStream))
        stream = _ArrowArrayStream.from_address(raw)
        idx = [0]
        err_msg = [ctypes.create_string_buffer(b"")]
        keep: list[Any] = [err_msg]

        def _get_schema(_sp: Any, out_ptr: Any) -> int:
            if self._fail_get_schema is not None:
                err_msg[0] = ctypes.create_string_buffer(self._fail_get_schema.encode("utf-8"))
                return 22
            fmt, children = self._schema_spec
            s_out = out_ptr.contents
            c_keep: list[Any] = [fmt, b""]
            if children:
                c_structs: list[_ArrowSchema] = []
                c_ptrs = (ctypes.POINTER(_ArrowSchema) * len(children))()
                for ci, (cfmt, cname) in enumerate(children):
                    cs = _ArrowSchema()
                    cs.format = cfmt
                    cs.name = cname
                    cs.flags = _ARROW_FLAG_NULLABLE
                    cs.private_data = ctypes.c_void_p(_register_export_state((cs, cfmt, cname)))
                    cs.release = _TEST_RELEASE_SCHEMA
                    c_structs.append(cs)
                    c_ptrs[ci] = ctypes.pointer(cs)
                c_keep.extend([c_structs, c_ptrs])
                s_out.n_children = len(children)
                s_out.children = c_ptrs
            else:
                s_out.n_children = 0
            s_out.format = fmt
            s_out.name = b""
            s_out.flags = _ARROW_FLAG_NULLABLE
            s_out.private_data = ctypes.c_void_p(_register_export_state(tuple(c_keep)))
            s_out.release = _TEST_RELEASE_SCHEMA
            return 0

        def _get_next(_sp: Any, out_ptr: Any) -> int:
            cur = idx[0]
            if self._fail_get_next_at is not None and cur == self._fail_get_next_at[0]:
                err_msg[0] = ctypes.create_string_buffer(self._fail_get_next_at[1].encode("utf-8"))
                return 5
            if cur >= len(self._chunk_fillers):
                out_ptr.contents.release = _ARROW_ARRAY_RELEASE_FN(0)
                return 0
            idx[0] += 1
            self._chunk_fillers[cur](out_ptr.contents)
            return 0

        def _get_err(_sp: Any) -> int:
            return ctypes.addressof(err_msg[0])

        def _release(sp: Any) -> None:
            key = sp.contents.private_data
            sp.contents.release = _ARROW_STREAM_RELEASE_FN(0)
            sp.contents.private_data = None
            if key is not None:
                _LIVE_EXPORTS.pop(int(key), None)

        cb_schema = _ARROW_STREAM_GET_SCHEMA_FN(_get_schema)
        cb_next = _ARROW_STREAM_GET_NEXT_FN(_get_next)
        cb_err = _ARROW_STREAM_GET_ERR_FN(_get_err)
        cb_rel = _ARROW_STREAM_RELEASE_FN(_release)
        keep.extend([cb_schema, cb_next, cb_err, cb_rel])
        stream.get_schema = cb_schema
        stream.get_next = cb_next
        stream.get_last_error = cb_err
        stream.release = cb_rel
        stream.private_data = ctypes.c_void_p(_register_export_state(tuple(keep)))
        return _PY_CAPSULE_NEW(raw, _ARROW_STREAM_NAME, _STREAM_DTOR_CB)


def _parse_arrow_metadata(meta_ptr: int) -> dict[bytes, bytes]:
    """Decode Arrow C Data Interface `ArrowSchema.metadata` binary buffer."""
    out: dict[bytes, bytes] = {}
    if not meta_ptr:
        return out
    n_pairs = struct.unpack("=i", ctypes.string_at(meta_ptr, 4))[0]
    pos = meta_ptr + 4
    for _ in range(n_pairs):
        klen = struct.unpack("=i", ctypes.string_at(pos, 4))[0]
        pos += 4
        key = ctypes.string_at(pos, klen)
        pos += klen
        vlen = struct.unpack("=i", ctypes.string_at(pos, 4))[0]
        pos += 4
        val = ctypes.string_at(pos, vlen)
        pos += vlen
        out[key] = val
    return out


# ---------------------------------------------------------------------------
# 1. GeoArrow FixedSizeList<2> & Struct<x, y> Decoding + Offsets + Nulls + Streams
# ---------------------------------------------------------------------------


def test_geoarrow_fsl2_and_struct_arrays_offsets_nulls_and_streams() -> None:
    """Decode `+w:2` & `+s` (f64/f32) with offsets, `null_count=-1`, all-null, empty & streams."""
    gc.collect()
    base_live = len(_LIVE_EXPORTS)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # 1. Interleaved FixedSizeList<2, f64> and <2, f32> with non-byte-aligned offset=3 & nulls
        for fmt, dt in ((b"g", np.float64), (b"f", np.float32)):
            # Backing buffer has 10 points (offset=3, length=5 -> indices 3..7)
            raw_xy = np.arange(20, dtype=dt).reshape(10, 2)
            # Parent row 4 (output idx 1) null; child coord for row 6 (output idx 3) null!
            p_valid = [True] * 10
            p_valid[4] = False
            c_valid = [True] * 20
            c_valid[12] = False  # x of row 6

            def _make_arr(
                rxy: Any = raw_xy, pv: list[bool] = p_valid, cv: list[bool] = c_valid
            ) -> Any:
                raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(_ArrowArray))
                ctypes.memset(raw, 0, ctypes.sizeof(_ArrowArray))
                a = _ArrowArray.from_address(raw)
                _fill_fsl2_array(
                    a,
                    rxy.ravel(),
                    length=5,
                    parent_offset=3,
                    parent_valid=pv,
                    child_valid=cv,
                    parent_null_count=-1,
                    child_null_count=-1,
                )
                return _PY_CAPSULE_NEW(raw, _ARROW_ARRAY_NAME, _CAPSULE_ARRAY_DTOR)

            obj = _SyntheticArrowArray(
                lambda f=fmt: _make_schema_capsule(b"+w:2", children=[(f, b"xy")]),
                _make_arr,
            )
            got = dromic.from_lonlat(obj)
            assert got.shape == (5, 2) and got.dtype == np.float64 and got.flags.writeable
            expected = raw_xy[3:8, ::-1].astype(np.float64)
            expected[1, :] = np.nan
            expected[3, :] = np.nan
            np.testing.assert_array_equal(got, expected)

        # 2. Separated Struct<x: f64|f32, y: f64|f32> with independent parent & child offsets
        for fmt, dt in ((b"g", np.float64), (b"f", np.float32)):
            xs = np.array([-120.0, -110.0, -100.0, -90.0, -80.0, -70.0, -60.0], dtype=dt)
            ys = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0], dtype=dt)
            # parent_offset=2, x_offset=1, y_offset=0, length=4 -> xs[3:7], ys[2:6]
            y_valid = [True, True, True, False, True, True, True]  # idx 3 -> out row 1 null!

            def _make_struct(xa: Any = xs, ya: Any = ys, yv: list[bool] = y_valid) -> Any:
                raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(_ArrowArray))
                ctypes.memset(raw, 0, ctypes.sizeof(_ArrowArray))
                a = _ArrowArray.from_address(raw)
                _fill_struct_xy_array(
                    a,
                    xa,
                    ya,
                    length=4,
                    parent_offset=2,
                    x_offset=1,
                    y_offset=0,
                    y_valid=yv,
                    y_null_count=-1,
                )
                return _PY_CAPSULE_NEW(raw, _ARROW_ARRAY_NAME, _CAPSULE_ARRAY_DTOR)

            sobj = _SyntheticArrowArray(
                lambda f=fmt: _make_schema_capsule(b"+s", children=[(f, b"x"), (f, b"y")]),
                _make_struct,
            )
            got_s = dromic.from_lonlat(sobj)
            exp_s = np.column_stack([ys[2:6], xs[3:7]]).astype(np.float64)
            exp_s[1, :] = np.nan
            np.testing.assert_array_equal(got_s, exp_s)

        # 3. All-null FSL2 array with NULL child value buffer -> strictly all (NaN, NaN)
        def _make_all_null() -> Any:
            raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(_ArrowArray))
            ctypes.memset(raw, 0, ctypes.sizeof(_ArrowArray))
            a = _ArrowArray.from_address(raw)
            _fill_fsl2_array(
                a,
                None,
                length=3,
                parent_valid=[False, False, False],
                parent_null_count=3,
                child_null_count=6,
            )
            return _PY_CAPSULE_NEW(raw, _ARROW_ARRAY_NAME, _CAPSULE_ARRAY_DTOR)

        all_null_obj = _SyntheticArrowArray(
            lambda: _make_schema_capsule(b"+w:2", children=[(b"g", b"xy")]),
            _make_all_null,
        )
        got_null = dromic.from_lonlat(all_null_obj)
        assert got_null.shape == (3, 2) and bool(np.all(np.isnan(got_null)))

        # 4. Empty (0, 2) array and empty stream -> fresh writeable C-contiguous (0, 2) float64
        empty_stream = _SyntheticArrowStream((b"+w:2", [(b"g", b"xy")]), [])
        got_empty = dromic.from_lonlat(empty_stream)
        assert got_empty.shape == (0, 2) and got_empty.dtype == np.float64
        assert got_empty.flags.c_contiguous and got_empty.flags.writeable

        # 5. Multi-chunk __arrow_c_stream__ (including empty middle chunk)
        c1 = np.array([[-76.29, 36.85], [-5.53, 50.11]], dtype=np.float64)
        c2 = np.array([[139.65, 35.68]], dtype=np.float64)
        stream = _SyntheticArrowStream(
            (b"+w:2", [(b"g", b"xy")]),
            [
                lambda a: _fill_fsl2_array(a, c1.ravel(), length=2),
                lambda a: _fill_fsl2_array(a, np.empty(0, dtype=np.float64), length=0),
                lambda a: _fill_fsl2_array(a, c2.ravel(), length=1),
            ],
        )
        got_stream = dromic.from_lonlat(stream)
        np.testing.assert_array_equal(got_stream, np.vstack([c1, c2])[:, ::-1])

        # 6. Stream errors propagate get_last_error message cleanly without leaking
        bad_schema_stream = _SyntheticArrowStream(
            (b"+w:2", [(b"g", b"xy")]), [], fail_get_schema="boom-schema"
        )
        with pytest.raises(ValueError, match="boom-schema"):
            dromic.from_lonlat(bad_schema_stream)

        bad_next_stream = _SyntheticArrowStream(
            (b"+w:2", [(b"g", b"xy")]),
            [lambda a: _fill_fsl2_array(a, c1.ravel(), length=2)],
            fail_get_next_at=(1, "boom-chunk-1"),
        )
        with pytest.raises(ValueError, match="boom-chunk-1"):
            dromic.from_lonlat(bad_next_stream)

    gc.collect()
    assert len(_LIVE_EXPORTS) == base_live, (
        f"Leaked Arrow exports: {len(_LIVE_EXPORTS) - base_live}"
    )


# ---------------------------------------------------------------------------
# 2. `to_geoarrow` Export Spec, Round-Trip, Lifecycle & Concurrency
# ---------------------------------------------------------------------------


def test_to_geoarrow_export_spec_roundtrip_and_zero_leaks() -> None:
    """`to_geoarrow` emits valid `geoarrow.point` metadata, round-trips, & leaks 0 exports."""
    gc.collect()
    base_live = len(_LIVE_EXPORTS)

    pts_latlon = np.array([[36.85, -76.29], [50.11, -5.53], [35.68, 139.65]], dtype=np.float64)
    pts_lonlat = pts_latlon[:, ::-1].copy()

    ga_from_ll = dromic.to_geoarrow(pts_latlon, order="latlon")
    ga_from_xy = dromic.to_geoarrow(pts_lonlat, order="lonlat")
    assert len(ga_from_ll) == 3 and len(ga_from_xy) == 3

    # Verify raw ArrowSchema metadata & format per GeoArrow spec
    schema_cap = ga_from_ll.__arrow_c_schema__()
    raw_s = _PY_CAPSULE_GET_PTR(schema_cap, _ARROW_SCHEMA_NAME)
    schema = ctypes.cast(raw_s, ctypes.POINTER(_ArrowSchema)).contents
    assert schema.format == b"+w:2" and schema.n_children == 1
    assert schema.children[0].contents.format == b"g"
    assert schema.children[0].contents.name == b"xy"
    meta = _parse_arrow_metadata(int(schema.metadata or 0))
    assert meta[b"ARROW:extension:name"] == b"geoarrow.point"
    assert meta[b"ARROW:extension:metadata"] == b"{}"
    del schema_cap

    # Round-trip to_geoarrow -> from_lonlat & to_lonlat
    np.testing.assert_array_equal(dromic.from_lonlat(ga_from_ll), pts_latlon)
    np.testing.assert_array_equal(dromic.from_lonlat(ga_from_xy), pts_latlon)
    np.testing.assert_array_equal(dromic.to_lonlat(ga_from_ll), pts_lonlat)

    # Empty (0, 2) round-trip
    ga_empty = dromic.to_geoarrow(np.empty((0, 2), dtype=np.float64))
    assert len(ga_empty) == 0
    assert dromic.from_lonlat(ga_empty).shape == (0, 2)

    # requested_schema validation: matching schema succeeds, mismatched raises NotImplementedError
    ok_req = ga_from_ll.__arrow_c_schema__()
    s_cap, a_cap = ga_from_ll.__arrow_c_array__(requested_schema=ok_req)
    del ok_req, s_cap, a_cap
    bad_req = _make_schema_capsule(b"+s", children=[(b"g", b"x"), (b"g", b"y")])
    with pytest.raises(NotImplementedError):
        ga_from_ll.__arrow_c_array__(requested_schema=bad_req)
    del bad_req

    # 8-thread concurrent export/consume stress -> zero leaked _LIVE_EXPORTS
    def _worker(_: int) -> None:
        for _ in range(25):
            rt = dromic.from_lonlat(dromic.to_geoarrow(pts_latlon))
            np.testing.assert_array_equal(rt, pts_latlon)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in [pool.submit(_worker, i) for i in range(8)]:
            f.result()

    del ga_from_ll, ga_from_xy, ga_empty
    gc.collect()
    assert len(_LIVE_EXPORTS) == base_live, f"Leaked exports: {len(_LIVE_EXPORTS) - base_live}"


# ---------------------------------------------------------------------------
# 3. Zero-Copy 1-D Arrow Column Promotion Into Rhumb & Geodesic APIs
# ---------------------------------------------------------------------------


def test_arrow_1d_column_zero_copy_and_null_promotion_in_dromic_apis() -> None:
    """1-D Arrow/Polars columns promote zero-copy for f64 and map nulls -> NaN across APIs."""
    gc.collect()
    base_live = len(_LIVE_EXPORTS)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # 1. Zero-copy read-only view for null-free float64 with offset == 0 + capsule lifetime
        rel_count = [0]
        src_vals = np.array([36.85, 50.11, 35.68, -33.87], dtype=np.float64)
        col_f64 = _SyntheticArrowArray(
            lambda: _make_schema_capsule(b"g", b"lat"),
            lambda: _make_1d_capsule(src_vals, release_counter=rel_count),
        )
        view = _from_arrow_1d_float64(col_f64)
        assert view is not None
        assert view.dtype == np.float64 and not view.flags.writeable
        assert int(view.ctypes.data) == int(src_vals.ctypes.data)  # true zero-copy!
        sub_slice = view[1:3]
        del view
        gc.collect()
        assert rel_count[0] == 0, "Arrow capsule released while derived slice still alive!"
        np.testing.assert_array_equal(sub_slice, src_vals[1:3])
        del sub_slice
        gc.collect()
        assert rel_count[0] == 1, "Arrow capsule not released after last slice GC'd!"

        # 2. Nullable 1-D columns (float64, float32, int64, int32, uint16) + streams -> NaN
        la1_np = np.array([36.85, 0.0, 20.0, 40.0], dtype=np.float64)
        lo1_np = np.array([-76.29, 10.0, 30.0, 50.0], dtype=np.float64)
        la2_np = np.array([50.11, 1.0, 25.0, 45.0], dtype=np.float64)
        lo2_np = np.array([-5.53, 11.0, 35.0, 55.0], dtype=np.float64)

        # Make la1 nullable float64 (idx 1 null, null_count=-1), lo1 float32, la2 int32,
        # lo2 multi-chunk stream (idx 2 null)!
        c_la1 = _SyntheticArrowArray(
            lambda: _make_schema_capsule(b"g"),
            lambda: _make_1d_capsule(la1_np, valid_bits=[True, False, True, True], null_count=-1),
        )
        c_lo1 = _SyntheticArrowArray(
            lambda: _make_schema_capsule(b"f"),
            lambda: _make_1d_capsule(lo1_np.astype(np.float32)),
        )
        c_la2 = _SyntheticArrowArray(
            lambda: _make_schema_capsule(b"i"),
            lambda: _make_1d_capsule(la2_np.astype(np.int32)),
        )
        c_lo2 = _SyntheticArrowStream(
            (b"g", None),
            [
                lambda a: _fill_1d_arrow_array(a, lo2_np[:2], length=2),
                lambda a: _fill_1d_arrow_array(
                    a, lo2_np[2:], length=2, valid_bits=[False, True], null_count=-1
                ),
            ],
        )

        # Reference values with matching dtypes & NaNs at indices 1 and 2
        ref_la1 = la1_np.copy()
        ref_la1[1] = np.nan
        ref_lo1 = lo1_np.astype(np.float32).astype(np.float64)
        ref_la2 = la2_np.astype(np.int32).astype(np.float64)
        ref_lo2 = lo2_np.copy()
        ref_lo2[2] = np.nan

        backends_1d = ["numpy"]
        if importlib.util.find_spec("dromic_rs") is not None:
            backends_1d.append("rust")
        for be in backends_1d:
            with dromic.backend(be):  # type: ignore[arg-type]
                rd_ref = dromic.rhumb_distance(ref_la1, ref_lo1, ref_la2, ref_lo2)
                gd_ref = dromic.geodesic_distance(ref_la1, ref_lo1, ref_la2, ref_lo2)

                rd_got = dromic.rhumb_distance(c_la1, c_lo1, c_la2, c_lo2)
                gd_got = dromic.geodesic_distance(c_la1, c_lo1, c_la2, c_lo2)
                ri_got = dromic.rhumb_inverse(c_la1, c_lo1, c_la2, c_lo2)
                gi_got = dromic.geodesic_inverse(c_la1, c_lo1, c_la2, c_lo2)

                assert isinstance(rd_got, np.ndarray) and isinstance(gd_got, np.ndarray)
                np.testing.assert_array_equal(rd_got, rd_ref)
                np.testing.assert_array_equal(gd_got, gd_ref)
                np.testing.assert_array_equal(ri_got[1], rd_ref)
                np.testing.assert_array_equal(gi_got[2], gd_ref)
                assert np.isfinite(rd_got[0]) and np.isnan(rd_got[1]) and np.isnan(rd_got[2])
                assert np.isfinite(rd_got[3])

        # Unsupported 1-D format raises ValueError cleanly
        bad_1d = _SyntheticArrowArray(
            lambda: _make_schema_capsule(b"u"),  # utf8 string
            lambda: _make_1d_capsule(np.zeros(2, dtype=np.uint8), length=2),
        )
        with pytest.raises(ValueError, match="Unsupported 1-D Arrow"):
            _from_arrow_1d_float64(bad_1d)

    gc.collect()
    assert len(_LIVE_EXPORTS) == base_live, f"Leaked exports: {len(_LIVE_EXPORTS) - base_live}"
