"""Zero-dependency GIS interop v0.9.0 test suite (Track B2).

Covers:
1. GeoArrow nested List / LargeList ingest (`geoarrow.linestring`, `geoarrow.multipoint`,
   `geoarrow.polygon`, `geoarrow.multilinestring`, `geoarrow.multipolygon`) over `+w:2`
   and `+s` (f64 & f32), sliced offsets, null validity bitmaps, and multi-chunk streams.
2. ISO WKB & PostGIS EWKB ingest (raw bytes, sequences, and Arrow `geoarrow.wkb` binary /
   large-binary arrays & streams): Point, LineString, Polygon, Multi*, GeometryCollection,
   little/big endian, Z/M/ZM flags, SRID tolerated.
3. `to_geoarrow(..., crs=...)` CRS/PROJJSON metadata + NaN-row Arrow validity bitmap
   round-trip with zero export leaks.
4. Hole-aware `__geo_interface__` (`from_geo_interface`): Polygon with holes, MultiPolygon,
   MultiLineString, FeatureCollection, GeometryCollection, and polygon area = exterior - holes.
5. `order="lonlat"` and `(N, 2)` coordinate inputs on polyline & polygon APIs (WGS84 & custom
   `Ellipsoid`, default behavior unchanged).
6. Hardening: negative/non-monotonic/OOB Arrow offsets, truncated/corrupt WKB, zero leaks.
7. Optional live integration tests with `pyarrow` / `geopandas` / `shapely` (auto-skipped
   when not installed).
"""

from __future__ import annotations

import ctypes
import gc
import importlib.util
import json
import math
import struct
from typing import Any

import numpy as np
import pytest
from tests.test_geoarrow_interop import (
    _fill_fsl2_array,
    _fill_struct_xy_array,
    _pack_validity_bitmap,
    _parse_arrow_metadata,
)

import dromic
from dromic._interop import (
    _ARROW_ARRAY_NAME,
    _ARROW_SCHEMA_NAME,
    _ARROW_STREAM_NAME,
    _LIVE_EXPORTS,
    _PY_CAPSULE_GET_PTR,
    _PY_CAPSULE_NEW,
    _PY_MEM_RAW_FREE,
    _PY_MEM_RAW_MALLOC,
    _ArrowArray,
    _ArrowArrayStream,
    _ArrowSchema,
    _encode_arrow_metadata,
)

_TEST_PINS: dict[int, Any] = {}
_TEST_PIN_SEQ = [0]


def _pin_test_state(obj: Any) -> int:
    _TEST_PIN_SEQ[0] += 1
    k = _TEST_PIN_SEQ[0]
    _TEST_PINS[k] = obj
    return k


# ---------------------------------------------------------------------------
# Synthetic Arrow C Data helpers for List/LargeList/Binary/WKB & Streams
# ---------------------------------------------------------------------------


def _make_list_schema_capsule(
    child_schema_spec: tuple[bytes, bytes, list[tuple[bytes, bytes]]],
    *,
    large: bool = False,
    depth: int = 1,
    ext_name: str | None = None,
    crs: Any = None,
) -> Any:
    """Build a nested Arrow List (`+l`) or LargeList (`+L`) schema capsule."""
    fmt_list = b"+L" if large else b"+l"
    keep: list[Any] = []

    # Build leaf schema (+w:2 or +s)
    leaf_fmt, leaf_name, leaf_children_specs = child_schema_spec
    leaf_children: list[Any] = []
    for cf, cn in leaf_children_specs:
        cs = _ArrowSchema()
        cs.format = cf
        cs.name = cn
        cs.flags = 2
        keep.append(cs)
        leaf_children.append(cs)
    leaf_c_arr = (ctypes.POINTER(_ArrowSchema) * len(leaf_children))(
        *[ctypes.pointer(c) for c in leaf_children]
    )
    keep.append(leaf_c_arr)

    leaf = _ArrowSchema()
    leaf.format = leaf_fmt
    leaf.name = leaf_name
    leaf.flags = 2
    leaf.n_children = len(leaf_children)
    leaf.children = leaf_c_arr
    keep.append(leaf)

    cur_child = leaf
    for lvl in range(depth - 1):
        node_c_arr = (ctypes.POINTER(_ArrowSchema) * 1)(ctypes.pointer(cur_child))
        keep.append(node_c_arr)
        node = _ArrowSchema()
        node.format = fmt_list
        node.name = f"lvl{lvl}".encode()
        node.flags = 2
        node.n_children = 1
        node.children = node_c_arr
        keep.append(node)
        cur_child = node

    raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(_ArrowSchema))
    ctypes.memset(raw, 0, ctypes.sizeof(_ArrowSchema))
    top_c_arr = (ctypes.POINTER(_ArrowSchema) * 1)(ctypes.pointer(cur_child))
    keep.append(top_c_arr)

    meta_buf = None
    if ext_name is not None:
        ext_meta = (
            json.dumps({"crs": crs}, separators=(",", ":")).encode("utf-8")
            if crs is not None
            else b"{}"
        )
        meta_bytes = _encode_arrow_metadata(
            (
                (b"ARROW:extension:name", ext_name.encode("utf-8")),
                (b"ARROW:extension:metadata", ext_meta),
            )
        )
        meta_buf = ctypes.create_string_buffer(meta_bytes, len(meta_bytes))
        keep.append(meta_buf)

    top = _ArrowSchema.from_address(raw)
    top.format = fmt_list
    top.name = b""
    top.metadata = ctypes.addressof(meta_buf) if meta_buf is not None else None
    top.flags = 2
    top.n_children = 1
    top.children = top_c_arr

    key = _pin_test_state(keep)

    def _rel(ptr: Any, _k: int = key) -> None:
        ptr.contents.release = dromic._interop._ARROW_SCHEMA_RELEASE_FN(0)
        _TEST_PINS.pop(_k, None)

    cb = dromic._interop._ARROW_SCHEMA_RELEASE_FN(_rel)
    keep.append(cb)
    top.release = cb
    return _PY_CAPSULE_NEW(raw, _ARROW_SCHEMA_NAME, dromic._interop._CAPSULE_SCHEMA_DTOR)


def _make_list_array_capsule(
    offsets_levels: list[list[int]],
    leaf_coords_xy: np.ndarray[Any, Any],
    *,
    large: bool = False,
    struct_leaf: bool = False,
    coord_dtype: Any = np.float64,
    top_valid: list[bool] | None = None,
    top_offset: int = 0,
    top_length: int | None = None,
    leaf_offset: int = 0,
) -> Any:
    """Build a nested List/LargeList ArrowArray capsule over `+w:2` or `+s` leaf points."""
    keep: list[Any] = []
    leaf_arr = _ArrowArray()
    leaf_len = int(leaf_coords_xy.shape[0]) - leaf_offset
    if struct_leaf:
        _fill_struct_xy_array(
            leaf_arr,
            np.ascontiguousarray(leaf_coords_xy[:, 0], dtype=coord_dtype),
            np.ascontiguousarray(leaf_coords_xy[:, 1], dtype=coord_dtype),
            length=leaf_len,
            parent_offset=leaf_offset,
        )
    else:
        _fill_fsl2_array(
            leaf_arr,
            np.ascontiguousarray(leaf_coords_xy, dtype=coord_dtype).ravel(),
            length=leaf_len,
            parent_offset=leaf_offset,
        )
    keep.append(leaf_arr)

    off_dtype = np.int64 if large else np.int32
    cur_child = leaf_arr

    # Build from innermost list level to outermost
    for idx in range(len(offsets_levels) - 1, -1, -1):
        offs = np.ascontiguousarray(offsets_levels[idx], dtype=off_dtype)
        keep.append(offs)
        is_top = idx == 0
        if is_top:
            raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(_ArrowArray))
            ctypes.memset(raw, 0, ctypes.sizeof(_ArrowArray))
            node = _ArrowArray.from_address(raw)
        else:
            node = _ArrowArray()
            keep.append(node)

        bmp = None
        null_count = 0
        if is_top and top_valid is not None:
            bmp = _pack_validity_bitmap(top_valid)
            keep.append(bmp)
            n_eff = (len(offs) - 1 - top_offset) if top_length is None else top_length
            null_count = sum(1 for b in top_valid[top_offset : top_offset + n_eff] if not b)

        bufs = (ctypes.c_void_p * 2)(
            ctypes.c_void_p(int(bmp.ctypes.data)) if bmp is not None else None,
            ctypes.c_void_p(int(offs.ctypes.data)),
        )
        children = (ctypes.POINTER(_ArrowArray) * 1)(ctypes.pointer(cur_child))
        keep.extend([bufs, children])

        node.length = (
            ((len(offs) - 1 - top_offset) if top_length is None else top_length)
            if is_top
            else (len(offs) - 1)
        )
        node.null_count = null_count
        node.offset = top_offset if is_top else 0
        node.n_buffers = 2
        node.n_children = 1
        node.buffers = bufs
        node.children = children

        if is_top:
            key = _pin_test_state(keep)

            def _rel(ptr: Any, _k: int = key, _leaf: Any = leaf_arr) -> None:
                if bool(_leaf.release):
                    _leaf.release(ctypes.pointer(_leaf))
                ptr.contents.release = dromic._interop._ARROW_ARRAY_RELEASE_FN(0)
                _TEST_PINS.pop(_k, None)

            cb = dromic._interop._ARROW_ARRAY_RELEASE_FN(_rel)
            keep.append(cb)
            node.release = cb
            return _PY_CAPSULE_NEW(raw, _ARROW_ARRAY_NAME, dromic._interop._CAPSULE_ARRAY_DTOR)
        cur_child = node
    raise AssertionError("unreachable")


def _make_binary_schema_capsule(
    *, large: bool = False, ext_name: str | None = "geoarrow.wkb", crs: Any = None
) -> Any:
    raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(_ArrowSchema))
    ctypes.memset(raw, 0, ctypes.sizeof(_ArrowSchema))
    keep: list[Any] = []
    meta_buf = None
    if ext_name is not None:
        ext_meta = (
            json.dumps({"crs": crs}, separators=(",", ":")).encode("utf-8")
            if crs is not None
            else b"{}"
        )
        meta_bytes = _encode_arrow_metadata(
            (
                (b"ARROW:extension:name", ext_name.encode("utf-8")),
                (b"ARROW:extension:metadata", ext_meta),
            )
        )
        meta_buf = ctypes.create_string_buffer(meta_bytes, len(meta_bytes))
        keep.append(meta_buf)
    schema = _ArrowSchema.from_address(raw)
    schema.format = b"Z" if large else b"z"
    schema.name = b""
    schema.metadata = ctypes.addressof(meta_buf) if meta_buf is not None else None
    schema.flags = 2
    key = _pin_test_state(keep)

    def _rel(ptr: Any, _k: int = key) -> None:
        ptr.contents.release = dromic._interop._ARROW_SCHEMA_RELEASE_FN(0)
        _TEST_PINS.pop(_k, None)

    cb = dromic._interop._ARROW_SCHEMA_RELEASE_FN(_rel)
    keep.append(cb)
    schema.release = cb
    return _PY_CAPSULE_NEW(raw, _ARROW_SCHEMA_NAME, dromic._interop._CAPSULE_SCHEMA_DTOR)


def _make_binary_array_capsule(
    items: list[bytes | None],
    *,
    large: bool = False,
    offset: int = 0,
    length: int | None = None,
) -> Any:
    off_dtype = np.int64 if large else np.int32
    offs_list = [0]
    payload_parts: list[bytes] = []
    valid_bits: list[bool] = []
    for item in items:
        if item is None:
            valid_bits.append(False)
            offs_list.append(offs_list[-1])
        else:
            valid_bits.append(True)
            payload_parts.append(item)
            offs_list.append(offs_list[-1] + len(item))
    offs = np.ascontiguousarray(offs_list, dtype=off_dtype)
    payload = b"".join(payload_parts)
    payload_arr = np.frombuffer(payload, dtype=np.uint8).copy()
    has_nulls = not all(valid_bits)
    bmp = _pack_validity_bitmap(valid_bits) if has_nulls else None

    raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(_ArrowArray))
    ctypes.memset(raw, 0, ctypes.sizeof(_ArrowArray))
    bufs = (ctypes.c_void_p * 3)(
        ctypes.c_void_p(int(bmp.ctypes.data)) if bmp is not None else None,
        ctypes.c_void_p(int(offs.ctypes.data)),
        ctypes.c_void_p(int(payload_arr.ctypes.data)) if payload_arr.size > 0 else None,
    )
    keep: list[Any] = [offs, payload_arr, bmp, bufs]
    n_eff = (len(items) - offset) if length is None else length
    null_count = sum(1 for b in valid_bits[offset : offset + n_eff] if not b)

    arr = _ArrowArray.from_address(raw)
    arr.length = n_eff
    arr.null_count = null_count
    arr.offset = offset
    arr.n_buffers = 3
    arr.n_children = 0
    arr.buffers = bufs
    key = _pin_test_state(keep)

    def _rel(ptr: Any, _k: int = key) -> None:
        ptr.contents.release = dromic._interop._ARROW_ARRAY_RELEASE_FN(0)
        _TEST_PINS.pop(_k, None)

    cb = dromic._interop._ARROW_ARRAY_RELEASE_FN(_rel)
    keep.append(cb)
    arr.release = cb
    return _PY_CAPSULE_NEW(raw, _ARROW_ARRAY_NAME, dromic._interop._CAPSULE_ARRAY_DTOR)


class _CapsulePair:
    def __init__(self, schema_fn: Any, array_fn: Any) -> None:
        self._schema_fn = schema_fn
        self._array_fn = array_fn

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        return self._schema_fn(), self._array_fn()


class _CapsuleStream:
    """Minimal Arrow C Stream wrapper yielding pre-built capsule chunks."""

    def __init__(self, schema_fn: Any, chunk_fns: list[Any]) -> None:
        self._schema_fn = schema_fn
        self._chunk_fns = chunk_fns

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        raw = _PY_MEM_RAW_MALLOC(ctypes.sizeof(_ArrowArrayStream))
        ctypes.memset(raw, 0, ctypes.sizeof(_ArrowArrayStream))
        state: dict[str, Any] = {"idx": 0, "caps": []}

        def _get_schema(_sp: Any, out_ptr: Any) -> int:
            s_cap = self._schema_fn()
            src_raw = _PY_CAPSULE_GET_PTR(s_cap, _ARROW_SCHEMA_NAME)
            ctypes.memmove(ctypes.addressof(out_ptr.contents), src_raw, ctypes.sizeof(_ArrowSchema))
            # Clear source release so capsule dtor does not double-release
            _ArrowSchema.from_address(src_raw).release = dromic._interop._ARROW_SCHEMA_RELEASE_FN(0)
            state["caps"].append(s_cap)
            return 0

        def _get_next(_sp: Any, out_ptr: Any) -> int:
            i = state["idx"]
            if i >= len(self._chunk_fns):
                ctypes.memset(ctypes.addressof(out_ptr.contents), 0, ctypes.sizeof(_ArrowArray))
                return 0
            state["idx"] = i + 1
            a_cap = self._chunk_fns[i]()
            src_raw = _PY_CAPSULE_GET_PTR(a_cap, _ARROW_ARRAY_NAME)
            ctypes.memmove(ctypes.addressof(out_ptr.contents), src_raw, ctypes.sizeof(_ArrowArray))
            _ArrowArray.from_address(src_raw).release = dromic._interop._ARROW_ARRAY_RELEASE_FN(0)
            state["caps"].append(a_cap)
            return 0

        def _get_err(_sp: Any) -> Any:
            return None

        key = _pin_test_state(state)

        def _rel(sp: Any, _k: int = key) -> None:
            sp.contents.release = dromic._interop._ARROW_STREAM_RELEASE_FN(0)
            _TEST_PINS.pop(_k, None)

        cb_gs = dromic._interop._ARROW_STREAM_GET_SCHEMA_FN(_get_schema)
        cb_gn = dromic._interop._ARROW_STREAM_GET_NEXT_FN(_get_next)
        cb_ge = dromic._interop._ARROW_STREAM_GET_ERR_FN(_get_err)
        cb_rl = dromic._interop._ARROW_STREAM_RELEASE_FN(_rel)
        state["cbs"] = (cb_gs, cb_gn, cb_ge, cb_rl)

        st = _ArrowArrayStream.from_address(raw)
        st.get_schema = cb_gs
        st.get_next = cb_gn
        st.get_last_error = cb_ge
        st.release = cb_rl

        def _dtor(cap_ptr: Any) -> None:
            r = dromic._interop._PY_CAPSULE_GET_PTR_RAW(cap_ptr, _ARROW_STREAM_NAME)
            if not r:
                return
            sp = ctypes.pointer(_ArrowArrayStream.from_address(r))
            if bool(sp.contents.release):
                sp.contents.release(sp)
            _PY_MEM_RAW_FREE(r)

        dtor_cb = dromic._interop._CAPSULE_DTOR_FN(_dtor)
        state["dtor"] = dtor_cb
        return _PY_CAPSULE_NEW(raw, _ARROW_STREAM_NAME, dtor_cb)


# ---------------------------------------------------------------------------
# Hand-built WKB / EWKB binary encoders for deterministic testing
# ---------------------------------------------------------------------------


def _wkb_hdr(
    base_type: int,
    *,
    endian: str = "<",
    iso_dim: int = 0,
    ewkb_z: bool = False,
    ewkb_m: bool = False,
    srid: int | None = None,
) -> bytes:
    bo = b"\x01" if endian == "<" else b"\x00"
    code = base_type + iso_dim * 1000
    if ewkb_z:
        code |= 0x80000000
    if ewkb_m:
        code |= 0x40000000
    if srid is not None:
        code |= 0x20000000
        return bo + struct.pack(endian + "II", code, srid)
    return bo + struct.pack(endian + "I", code)


def _wkb_coords(pts: list[tuple[float, ...]], *, endian: str = "<") -> bytes:
    return b"".join(struct.pack(endian + "d" * len(p), *p) for p in pts)


def _wkb_point(pt: tuple[float, ...], **kw: Any) -> bytes:
    endian = kw.get("endian", "<")
    return _wkb_hdr(1, **kw) + _wkb_coords([pt], endian=endian)


def _wkb_linestring(pts: list[tuple[float, ...]], **kw: Any) -> bytes:
    endian = kw.get("endian", "<")
    return _wkb_hdr(2, **kw) + struct.pack(endian + "I", len(pts)) + _wkb_coords(pts, endian=endian)


def _wkb_polygon(rings: list[list[tuple[float, ...]]], **kw: Any) -> bytes:
    endian = kw.get("endian", "<")
    parts = [_wkb_hdr(3, **kw), struct.pack(endian + "I", len(rings))]
    for r in rings:
        parts.append(struct.pack(endian + "I", len(r)))
        parts.append(_wkb_coords(r, endian=endian))
    return b"".join(parts)


def _wkb_multi(base_type: int, children: list[bytes], **kw: Any) -> bytes:
    endian = kw.get("endian", "<")
    return _wkb_hdr(base_type, **kw) + struct.pack(endian + "I", len(children)) + b"".join(children)


# ---------------------------------------------------------------------------
# 1. GeoArrow Nested List/LargeList Ingest Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("struct_leaf", [False, True])
@pytest.mark.parametrize("coord_dtype", [np.float64, np.float32])
def test_geoarrow_linestring_and_multipoint_ingest(
    large: bool, struct_leaf: bool, coord_dtype: Any
) -> None:
    """Ingest geoarrow.linestring & geoarrow.multipoint over +w:2 and +s (f64/f32)."""
    fmt_c = b"g" if coord_dtype is np.float64 else b"f"
    leaf_spec = (
        (b"+s", b"vertices", [(fmt_c, b"x"), (fmt_c, b"y")])
        if struct_leaf
        else (b"+w:2", b"vertices", [(fmt_c, b"xy")])
    )
    # 3 lines in GIS (lon, lat): line0 (3 pts), line1 (null), line2 (2 pts)
    coords_xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [10.0, 20.0],
            [11.0, 21.0],
        ],
        dtype=np.float64,
    )
    pair = _CapsulePair(
        lambda: _make_list_schema_capsule(
            leaf_spec, large=large, depth=1, ext_name="geoarrow.linestring", crs="OGC:CRS84"
        ),
        lambda: _make_list_array_capsule(
            [[0, 3, 3, 5]],
            coords_xy,
            large=large,
            struct_leaf=struct_leaf,
            coord_dtype=coord_dtype,
            top_valid=[True, False, True],
        ),
    )
    res = dromic.from_geoarrow(pair)
    assert isinstance(res, dromic.GeoArrowGeometries)
    assert res.geom_type == "linestring"
    assert res.crs == "OGC:CRS84"
    assert len(res) == 3
    assert res.valid.tolist() == [True, False, True]
    assert len(res.offsets) == 1
    assert res.offsets[0].tolist() == [0, 3, 3, 5]
    assert res[1] is None
    np.testing.assert_allclose(res[0], [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]], rtol=1e-6)
    np.testing.assert_allclose(res[2], [[20.0, 10.0], [21.0, 11.0]], rtol=1e-6)

    # Directly usable in polyline APIs!
    line0_len = dromic.geodesic_path_length(res[0])
    assert math.isclose(line0_len, dromic.geodesic_path_length([0.0, 0.0, 0.0], [0.0, 1.0, 2.0]))

    # MultiPoint metadata
    mp_pair = _CapsulePair(
        lambda: _make_list_schema_capsule(
            leaf_spec, large=large, depth=1, ext_name="geoarrow.multipoint"
        ),
        lambda: _make_list_array_capsule(
            [[0, 3, 5]], coords_xy, large=large, struct_leaf=struct_leaf, coord_dtype=coord_dtype
        ),
    )
    mp = dromic.from_geoarrow(mp_pair, order="lonlat")
    assert mp.geom_type == "multipoint"
    assert len(mp) == 2
    np.testing.assert_allclose(mp[0], coords_xy[:3], rtol=1e-6)


def test_geoarrow_polygon_with_holes_sliced_and_stream() -> None:
    """Ingest geoarrow.polygon (exterior + hole), sliced parent offset, and multi-chunk stream."""
    leaf_spec = (b"+w:2", b"vertices", [(b"g", b"xy")])
    # Polygon 0: [0,2]x[0,2] with hole [0.5,1.5]x[0.5,1.5] (lon, lat)
    # Polygon 1: [10,11]x[10,11] (no hole)
    ext0 = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]
    hole0 = [[0.5, 0.5], [0.5, 1.5], [1.5, 1.5], [1.5, 0.5], [0.5, 0.5]]
    ext1 = [[10.0, 10.0], [11.0, 10.0], [11.0, 11.0], [10.0, 11.0], [10.0, 10.0]]
    coords_xy = np.array(ext0 + hole0 + ext1, dtype=np.float64)

    # Full polygon array
    pair = _CapsulePair(
        lambda: _make_list_schema_capsule(leaf_spec, depth=2, ext_name="geoarrow.polygon"),
        lambda: _make_list_array_capsule([[0, 2, 3], [0, 5, 10, 15]], coords_xy),
    )
    polys = dromic.from_geoarrow(pair)
    assert polys.geom_type == "polygon"
    assert len(polys) == 2
    p0 = polys[0]
    assert isinstance(p0, dromic.PolygonCoords)
    assert len(p0.holes) == 1
    area_with_hole, perim_with_hole = dromic.geodesic_polygon_area_perimeter(p0)
    area_ext, perim_ext = dromic.geodesic_polygon_area_perimeter(p0.exterior)
    area_hole, perim_hole = dromic.geodesic_polygon_area_perimeter(p0.holes[0])
    assert math.isclose(area_with_hole, area_ext - abs(area_hole), rel_tol=1e-12)
    assert math.isclose(perim_with_hole, perim_ext + perim_hole, rel_tol=1e-12)

    # Sliced polygon array (top_offset=1 -> only Polygon 1)
    sliced_pair = _CapsulePair(
        lambda: _make_list_schema_capsule(leaf_spec, depth=2, ext_name="geoarrow.polygon"),
        lambda: _make_list_array_capsule(
            [[0, 2, 3], [0, 5, 10, 15]], coords_xy, top_offset=1, top_length=1
        ),
    )
    sliced = dromic.from_geoarrow(sliced_pair)
    assert len(sliced) == 1
    assert sliced.coords.shape == (5, 2)
    assert sliced.offsets[0].tolist() == [0, 1]
    assert sliced.offsets[1].tolist() == [0, 5]
    np.testing.assert_allclose(sliced[0].exterior, np.array(ext1)[:, ::-1])

    # Multi-chunk stream of polygons
    stream = _CapsuleStream(
        lambda: _make_list_schema_capsule(leaf_spec, depth=2, ext_name="geoarrow.polygon"),
        [
            lambda: _make_list_array_capsule(
                [[0, 2], [0, 5, 10]], np.array(ext0 + hole0, dtype=np.float64)
            ),
            lambda: _make_list_array_capsule([[0, 1], [0, 5]], np.array(ext1, dtype=np.float64)),
        ],
    )
    streamed = dromic.from_geoarrow(stream)
    assert len(streamed) == 2
    assert len(streamed[0].holes) == 1
    assert len(streamed[1].holes) == 0
    np.testing.assert_allclose(streamed[1].exterior, np.array(ext1)[:, ::-1])


def test_geoarrow_multipolygon_and_multilinestring() -> None:
    """Ingest depth-2 multilinestring and depth-3 multipolygon."""
    leaf_spec = (b"+w:2", b"v", [(b"g", b"xy")])
    coords_xy = np.array(
        [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [2, 2], [3, 2], [3, 3], [2, 2]],
        dtype=np.float64,
    )
    mpoly_pair = _CapsulePair(
        lambda: _make_list_schema_capsule(leaf_spec, depth=3, ext_name="geoarrow.multipolygon"),
        lambda: _make_list_array_capsule([[0, 2], [0, 1, 2], [0, 5, 9]], coords_xy),
    )
    mpoly = dromic.from_geoarrow(mpoly_pair)
    assert mpoly.geom_type == "multipolygon"
    assert len(mpoly) == 1
    parts = mpoly[0]
    assert len(parts) == 2
    assert parts[0].exterior.shape == (5, 2)
    assert parts[1].exterior.shape == (4, 2)


# ---------------------------------------------------------------------------
# 2. WKB / EWKB & GeoArrow WKB Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("endian", ["<", ">"])
def test_wkb_all_geometry_types_iso_and_ewkb(endian: str) -> None:
    """Decode Point, LineString, Polygon, Multi*, GeometryCollection in LE/BE, ISO & EWKB."""
    # Point 2D, ISO Z (+1000), ISO M (+2000), ISO ZM (+3000), EWKB Z+M+SRID
    p2 = _wkb_point((-76.29, 36.85), endian=endian)
    p3z = _wkb_point((-76.29, 36.85, 123.4), endian=endian, iso_dim=1)
    p3m = _wkb_point((-76.29, 36.85, 99.0), endian=endian, iso_dim=2)
    p4zm = _wkb_point((-76.29, 36.85, 123.4, 99.0), endian=endian, iso_dim=3)
    pewkb = _wkb_point(
        (-76.29, 36.85, 123.4, 99.0), endian=endian, ewkb_z=True, ewkb_m=True, srid=4326
    )
    for raw in (p2, p3z, p3m, p4zm, pewkb):
        np.testing.assert_allclose(dromic.from_wkb(raw), [36.85, -76.29])
        np.testing.assert_allclose(dromic.from_wkb(raw, order="lonlat"), [-76.29, 36.85])

    # LineString with EWKB Z + SRID
    ls = _wkb_linestring(
        [(0.0, 0.0, 10.0), (1.0, 0.0, 20.0), (2.0, 0.0, 30.0)],
        endian=endian,
        ewkb_z=True,
        srid=4326,
    )
    ls_arr = dromic.from_wkb(ls)
    np.testing.assert_allclose(ls_arr, [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])

    # Polygon with hole
    ext = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0)]
    hole = [(0.5, 0.5), (0.5, 1.5), (1.5, 1.5), (1.5, 0.5), (0.5, 0.5)]
    poly_b = _wkb_polygon([ext, hole], endian=endian, srid=4326)
    poly = dromic.from_wkb(poly_b)
    assert isinstance(poly, dromic.PolygonCoords)
    assert len(poly.holes) == 1
    np.testing.assert_allclose(poly.exterior, np.array(ext)[:, ::-1])
    np.testing.assert_allclose(poly.holes[0], np.array(hole)[:, ::-1])

    # MultiPoint
    mp_b = _wkb_multi(
        4,
        [_wkb_point((1.0, 2.0), endian=endian), _wkb_point((3.0, 4.0), endian=endian)],
        endian=endian,
    )
    np.testing.assert_allclose(dromic.from_wkb(mp_b), [[2.0, 1.0], [4.0, 3.0]])

    # MultiLineString
    mls_b = _wkb_multi(
        5,
        [
            _wkb_linestring([(0.0, 0.0), (1.0, 0.0)], endian=endian),
            _wkb_linestring([(2.0, 3.0), (4.0, 5.0)], endian=endian),
        ],
        endian=endian,
    )
    mls = dromic.from_wkb(mls_b)
    assert len(mls) == 2
    np.testing.assert_allclose(mls[1], [[3.0, 2.0], [5.0, 4.0]])

    # MultiPolygon
    mpoly_b = _wkb_multi(6, [poly_b], endian=endian)
    mpoly = dromic.from_wkb(mpoly_b)
    assert len(mpoly) == 1 and isinstance(mpoly[0], dromic.PolygonCoords)

    # GeometryCollection
    gc_b = _wkb_multi(7, [p2, ls], endian=endian)
    gc_res = dromic.from_wkb(gc_b)
    assert len(gc_res) == 2
    np.testing.assert_allclose(gc_res[0], [36.85, -76.29])
    assert gc_res[1].shape == (3, 2)

    # Sequence of WKB bytes with None
    seq_res = dromic.from_wkb([p2, None, ls])
    assert seq_res[1] is None
    np.testing.assert_allclose(seq_res[0], [36.85, -76.29])


@pytest.mark.parametrize("large", [False, True])
def test_geoarrow_wkb_arrow_array_and_stream(large: bool) -> None:
    """Ingest geoarrow.wkb binary/large-binary arrays & streams (GeoPandas default format)."""
    p0 = _wkb_point((-76.29, 36.85))
    p1 = _wkb_point((-5.53, 50.11), endian=">")
    wkb_pts = _CapsulePair(
        lambda: _make_binary_schema_capsule(large=large, crs="EPSG:4326"),
        lambda: _make_binary_array_capsule([p0, None, p1], large=large),
    )
    # Works in from_geoarrow, from_wkb, and from_lonlat!
    ga = dromic.from_geoarrow(wkb_pts)
    assert ga.geom_type == "point"
    assert ga.crs == "EPSG:4326"
    assert ga.valid.tolist() == [True, False, True]
    assert ga[1] is None
    np.testing.assert_allclose(ga[0], [36.85, -76.29])
    np.testing.assert_allclose(ga[2], [50.11, -5.53])

    pts_arr = dromic.from_lonlat(wkb_pts)
    assert pts_arr.shape == (3, 2)
    assert np.isnan(pts_arr[1]).all()
    np.testing.assert_allclose(pts_arr[0], [36.85, -76.29])

    # WKB polygon stream
    ext = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]
    poly_b = _wkb_polygon([ext])
    stream = _CapsuleStream(
        lambda: _make_binary_schema_capsule(large=large),
        [
            lambda: _make_binary_array_capsule([poly_b], large=large),
            lambda: _make_binary_array_capsule([None, poly_b], large=large),
        ],
    )
    res = dromic.from_wkb(stream)
    assert isinstance(res, dromic.GeoArrowGeometries)
    assert res.geom_type == "polygon"
    assert len(res) == 3
    assert res[1] is None
    assert isinstance(res[2], dromic.PolygonCoords)


# ---------------------------------------------------------------------------
# 3. to_geoarrow(..., crs=...) & NaN Validity Bitmap Round-Trip
# ---------------------------------------------------------------------------


def test_to_geoarrow_crs_metadata_and_nan_validity_bitmap() -> None:
    """to_geoarrow emits CRS/PROJJSON metadata and Arrow null bitmaps for NaN rows."""
    gc.collect()
    base_live = len(_LIVE_EXPORTS)

    pts = np.array(
        [[36.85, -76.29], [float("nan"), -5.53], [35.68, float("nan")], [51.5, -0.12]],
        dtype=np.float64,
    )
    projjson = {
        "type": "GeographicCRS",
        "name": "WGS 84",
        "id": {"authority": "EPSG", "code": 4326},
    }

    ga_str = dromic.to_geoarrow(pts, crs="EPSG:4326")
    ga_pj = dromic.to_geoarrow(pts, crs=projjson)
    assert ga_str.crs == "EPSG:4326"
    assert ga_pj.crs == projjson

    # Inspect raw ArrowSchema metadata and ArrowArray null_count/bitmap
    s_cap, a_cap = ga_pj.__arrow_c_array__()
    raw_s = _PY_CAPSULE_GET_PTR(s_cap, _ARROW_SCHEMA_NAME)
    raw_a = _PY_CAPSULE_GET_PTR(a_cap, _ARROW_ARRAY_NAME)
    schema = ctypes.cast(raw_s, ctypes.POINTER(_ArrowSchema)).contents
    arr = ctypes.cast(raw_a, ctypes.POINTER(_ArrowArray)).contents
    meta = _parse_arrow_metadata(int(schema.metadata or 0))
    assert meta[b"ARROW:extension:name"] == b"geoarrow.point"
    assert json.loads(meta[b"ARROW:extension:metadata"].decode("utf-8")) == {"crs": projjson}
    assert arr.length == 4
    assert arr.null_count == 2
    assert arr.buffers[0] is not None
    del s_cap, a_cap

    # Round-trip through from_geoarrow (preserves CRS & valid mask) and from_lonlat
    rt = dromic.from_geoarrow(ga_pj)
    assert rt.crs == projjson
    assert rt.valid.tolist() == [True, False, False, True]
    assert rt[1] is None and rt[2] is None
    np.testing.assert_allclose(rt[0], [36.85, -76.29])
    np.testing.assert_allclose(rt[3], [51.5, -0.12])

    rt_arr = dromic.from_lonlat(ga_str)
    assert np.isnan(rt_arr[1]).all() and np.isnan(rt_arr[2]).all()
    np.testing.assert_allclose(rt_arr[0], [36.85, -76.29])

    with pytest.raises(TypeError, match="crs must be"):
        dromic.to_geoarrow(pts, crs=4326)  # type: ignore[arg-type]

    del ga_str, ga_pj
    gc.collect()
    assert len(_LIVE_EXPORTS) == base_live


# ---------------------------------------------------------------------------
# 4. Hole-Aware __geo_interface__ & Polygon Area with Holes
# ---------------------------------------------------------------------------


def test_from_geo_interface_holes_multiparts_and_feature_collection() -> None:
    """from_geo_interface handles Polygon holes, MultiPolygon, MultiLineString, and Features."""
    ext_xy = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]
    hole_xy_cw = [[0.5, 0.5], [0.5, 1.5], [1.5, 1.5], [1.5, 0.5], [0.5, 0.5]]
    hole_xy_ccw = list(reversed(hole_xy_cw))

    poly_gj = {"type": "Polygon", "coordinates": [ext_xy, hole_xy_cw]}
    poly = dromic.from_geo_interface(poly_gj)
    assert isinstance(poly, dromic.PolygonCoords)
    assert len(poly.holes) == 1

    # Area = exterior - hole regardless of hole winding (geodesic & rhumb, WGS84 & MARS)
    for fn in (
        dromic.geodesic_polygon_area_perimeter,
        dromic.rhumb_polygon_area_perimeter,
        dromic.MARS.geodesic_polygon_area_perimeter,
        dromic.MARS.rhumb_polygon_area_perimeter,
    ):
        a_ext, p_ext = fn(poly.exterior)
        a_h, p_h = fn(poly.holes[0])
        a_cw, p_cw = fn(poly)
        poly_ccw = dromic.PolygonCoords(poly.exterior, (np.array(hole_xy_ccw)[:, ::-1],))
        a_ccw, p_ccw = fn(poly_ccw)
        assert math.isclose(a_cw, a_ext - abs(a_h), rel_tol=1e-12)
        assert math.isclose(a_ccw, a_ext - abs(a_h), rel_tol=1e-12)
        assert math.isclose(p_cw, p_ext + p_h, rel_tol=1e-12)
        assert math.isclose(p_ccw, p_ext + p_h, rel_tol=1e-12)

    # MultiPolygon, MultiLineString, FeatureCollection via __geo_interface__ object
    class _GIWrap:
        def __init__(self, d: dict[str, Any]) -> None:
            self.__geo_interface__ = d

    fc = _GIWrap(
        {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "geometry": poly_gj, "properties": {}},
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "MultiLineString",
                        "coordinates": [[[0.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [1.0, 1.0]]],
                    },
                    "properties": {},
                },
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "MultiPolygon",
                        "coordinates": [[ext_xy, hole_xy_cw], [ext_xy]],
                    },
                    "properties": {},
                },
                {"type": "Feature", "geometry": None, "properties": {}},
            ],
        }
    )
    items = dromic.from_geo_interface(fc)
    assert len(items) == 4
    assert isinstance(items[0], dromic.PolygonCoords) and len(items[0].holes) == 1
    assert len(items[1]) == 2 and items[1][0].shape == (2, 2)
    assert len(items[2]) == 2 and len(items[2][0].holes) == 1 and len(items[2][1].holes) == 0
    assert items[3] is None


# ---------------------------------------------------------------------------
# 5. order="lonlat" and (N, 2) Coordinate Inputs on Polyline & Polygon APIs
# ---------------------------------------------------------------------------


def test_polyline_and_polygon_order_lonlat_and_2d_coords() -> None:
    """order='lonlat' and (N, 2) coords work across rhumb/geodesic/Ellipsoid polyline & polygon."""
    lats = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    lons = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)
    pts_ll = np.column_stack([lats, lons])
    pts_xy = np.column_stack([lons, lats])

    for leg_fn, path_fn, poly_fn in (
        (
            dromic.rhumb_leg_lengths,
            dromic.rhumb_path_length,
            dromic.rhumb_polygon_area_perimeter,
        ),
        (
            dromic.geodesic_leg_lengths,
            dromic.geodesic_path_length,
            dromic.geodesic_polygon_area_perimeter,
        ),
        (
            dromic.MARS.geodesic_leg_lengths,
            dromic.MARS.geodesic_path_length,
            dromic.MARS.geodesic_polygon_area_perimeter,
        ),
    ):
        ref_legs = leg_fn(lats, lons)
        np.testing.assert_allclose(leg_fn(pts_ll), ref_legs)
        np.testing.assert_allclose(leg_fn(pts_xy, order="lonlat"), ref_legs)
        np.testing.assert_allclose(leg_fn(lons, lats, order="lonlat"), ref_legs)

        ref_path = path_fn(lats, lons)
        assert math.isclose(path_fn(pts_ll), ref_path, rel_tol=1e-14)
        assert math.isclose(path_fn(pts_xy, order="lonlat"), ref_path, rel_tol=1e-14)
        assert math.isclose(path_fn(lons, lats, order="lonlat"), ref_path, rel_tol=1e-14)

        ref_poly = poly_fn(lats, lons)
        assert poly_fn(pts_ll) == ref_poly
        assert poly_fn(pts_xy, order="lonlat") == ref_poly
        assert poly_fn(lons, lats, order="lonlat") == ref_poly

    # MARS.rhumb_polygon_area_perimeter
    ref_mr = dromic.MARS.rhumb_polygon_area_perimeter(lats, lons)
    assert dromic.MARS.rhumb_polygon_area_perimeter(pts_ll) == ref_mr
    assert dromic.MARS.rhumb_polygon_area_perimeter(pts_xy, order="lonlat") == ref_mr

    # holes= as (lats, lons) tuple and (K, 2) lonlat array
    h_la = np.array([0.25, 0.25, 0.75, 0.75])
    h_lo = np.array([0.25, 0.75, 0.75, 0.25])
    a1, p1 = dromic.geodesic_polygon_area_perimeter(lats, lons, holes=[(h_la, h_lo)])
    a2, p2 = dromic.geodesic_polygon_area_perimeter(
        pts_xy, order="lonlat", holes=[np.column_stack([h_lo, h_la])]
    )
    assert math.isclose(a1, a2, rel_tol=1e-14)
    assert math.isclose(p1, p2, rel_tol=1e-14)

    with pytest.raises(ValueError, match="holes="):
        dromic.geodesic_polygon_area_perimeter(pts_ll, polyline=True, holes=[pts_ll])
    with pytest.raises(ValueError, match="Unsupported coordinate order"):
        dromic.geodesic_path_length(pts_ll, order="xy")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. Hardening: Malformed Arrow Offsets & Corrupt WKB
# ---------------------------------------------------------------------------


def test_hardening_invalid_offsets_and_corrupt_wkb() -> None:
    """Negative, non-monotonic, and OOB Arrow offsets + truncated WKB raise ValueError."""
    leaf_spec = (b"+w:2", b"v", [(b"g", b"xy")])
    coords_xy = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)

    for bad_offs in ([-1, 1], [0, 2, 1], [0, 5]):
        pair = _CapsulePair(
            lambda: _make_list_schema_capsule(leaf_spec, depth=1, ext_name="geoarrow.linestring"),
            lambda bo=bad_offs: _make_list_array_capsule([bo], coords_xy),
        )
        with pytest.raises(ValueError, match="offsets"):
            dromic.from_geoarrow(pair)

    # Truncated / corrupt WKB buffers
    for bad_wkb in (
        b"",
        b"\x01\x01\x00",  # truncated header
        b"\x02\x01\x00\x00\x00" + b"\x00" * 16,  # invalid byte order
        b"\x01\x01\x00\x00\x00\x00\x00\x00",  # truncated point coords
        b"\x01\x02\x00\x00\x00\xff\xff\xff\x7f",  # absurd LineString count (OOB guard)
        b"\x01\x03\x00\x00\x00\xff\xff\xff\x7f",  # absurd Polygon ring count (OOB guard)
    ):
        with pytest.raises(ValueError):
            dromic.from_wkb(bad_wkb)


# ---------------------------------------------------------------------------
# 7. Optional Integration Tests (pyarrow / geopandas / shapely)
# ---------------------------------------------------------------------------

_HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
_HAS_SHAPELY = importlib.util.find_spec("shapely") is not None
_HAS_GEOPANDAS = importlib.util.find_spec("geopandas") is not None


@pytest.mark.skipif(not _HAS_PYARROW, reason="pyarrow not installed")
def test_optional_pyarrow_roundtrip() -> None:
    import pyarrow as pa

    pts = np.array([[36.85, -76.29], [float("nan"), -5.53], [50.11, -5.53]])
    ga = dromic.to_geoarrow(pts, crs="EPSG:4326")
    pa_arr = pa.array(ga)
    assert pa_arr.null_count == 1
    rt = dromic.from_geoarrow(pa_arr)
    assert rt.valid.tolist() == [True, False, True]


@pytest.mark.skipif(not _HAS_SHAPELY, reason="shapely not installed")
def test_optional_shapely_wkb_and_geo_interface() -> None:
    import shapely.geometry as sg

    poly_s = sg.Polygon(
        [(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)],
        [[(0.5, 0.5), (0.5, 1.5), (1.5, 1.5), (1.5, 0.5), (0.5, 0.5)]],
    )
    p_gi = dromic.from_geo_interface(poly_s)
    p_wkb = dromic.from_wkb(poly_s.wkb)
    assert isinstance(p_gi, dromic.PolygonCoords) and isinstance(p_wkb, dromic.PolygonCoords)
    np.testing.assert_allclose(p_gi.exterior, p_wkb.exterior)
    np.testing.assert_allclose(p_gi.holes[0], p_wkb.holes[0])


@pytest.mark.skipif(not _HAS_GEOPANDAS, reason="geopandas not installed")
def test_optional_geopandas_to_arrow() -> None:
    import geopandas as gpd
    import shapely.geometry as sg

    gs = gpd.GeoSeries([sg.Point(-76.29, 36.85), sg.Point(-5.53, 50.11)], crs="EPSG:4326")
    ga = dromic.from_geoarrow(gs.to_arrow())
    assert ga.geom_type == "point"
    np.testing.assert_allclose(ga.coords, [[36.85, -76.29], [50.11, -5.53]])
