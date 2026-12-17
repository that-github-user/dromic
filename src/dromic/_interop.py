"""Zero-dependency GIS `(lon, lat)` <-> `(lat, lon)` & GeoArrow/Arrow C interop helpers.

Provides `from_lonlat`, `to_lonlat`, `to_geoarrow`, and internal Arrow 1-D column
extraction (`_from_arrow_1d_float64`) for converting between GIS `(lon, lat)` /
`(x, y)` coordinates (GeoJSON, Shapely, GeoPandas, PROJ, GeoArrow, PyArrow, Polars)
and `dromic`'s canonical `(lat, lon)` convention without any external dependencies
beyond NumPy and the Python standard library (`ctypes`, `struct`).

Supports:
- NumPy `ndarray` of shape `(..., 2)` (preserving dtype and returning fresh writeable
  C-contiguous copies, including for empty `(0, 2)` arrays).
- `numpy.ma.MaskedArray` of shape `(..., 2)` (preserving mask alignment across the swap).
- Python Array API (`__array_namespace__`) tensors without NumPy coercion or negative-step
  slicing (strictly Array API 2023.12 compliant via `xp.stack`).
- Objects exposing the Apache Arrow C Data / Stream Interface (`__arrow_c_array__` /
  `__arrow_c_stream__`): GeoArrow interleaved `FixedSizeList<2, float64|float32>` (`+w:2`)
  and separated `Struct<x: float64|float32, y: float64|float32>` (`+s`) point arrays &
  chunked streams (with full offset, slice, and validity-bitmap -> `NaN` handling), plus
  zero-dependency `geoarrow.point` export via `to_geoarrow`.
- Objects exposing `__geo_interface__` (`Point`, `MultiPoint`, `LineString`, `Polygon`
  exterior ring, and `Feature` wrappers, including `ndarray`-backed coordinates) and
  GeoJSON geometry mappings with zero dependency on `shapely`.
"""

from __future__ import annotations

import json
import math
import struct
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Literal, NamedTuple, TypeVar, overload

import numpy as np
from numpy.typing import NDArray

from dromic._types import FloatArray

CoordOrder = Literal["latlon", "lonlat"]

_NDARRAY = np.ndarray
_SCALAR_TYPES = (int, float, np.floating, np.integer)
_ScalarT = TypeVar("_ScalarT", bound=np.generic)
_NAN = float("nan")
_F64_TYPESTR: str = np.dtype(np.float64).str

# ---------------------------------------------------------------------------
# Apache Arrow C Data Interface & Arrow C Stream Interface (zero dependencies)
# ---------------------------------------------------------------------------

# Module-level pinned capsule names: CPython's PyCapsule stores the raw `const char*`
# pointer without copying, so these bytes objects MUST stay alive for the module lifetime.
_ARROW_SCHEMA_NAME: bytes = b"arrow_schema"
_ARROW_ARRAY_NAME: bytes = b"arrow_array"
_ARROW_STREAM_NAME: bytes = b"arrow_array_stream"

_ARROW_FLAG_NULLABLE: int = 2

_ARROW_1D_FORMATS: dict[bytes, tuple[np.dtype[Any], int]] = {
    b"g": (np.dtype(np.float64), 8),
    b"f": (np.dtype(np.float32), 4),
    b"e": (np.dtype(np.float16), 2),
    b"l": (np.dtype(np.int64), 8),
    b"i": (np.dtype(np.int32), 4),
    b"s": (np.dtype(np.int16), 2),
    b"c": (np.dtype(np.int8), 1),
    b"L": (np.dtype(np.uint64), 8),
    b"I": (np.dtype(np.uint32), 4),
    b"S": (np.dtype(np.uint16), 2),
    b"C": (np.dtype(np.uint8), 1),
}

_ARROW_FLOAT_FORMATS: dict[bytes, tuple[np.dtype[Any], int]] = {
    b"g": (np.dtype(np.float64), 8),
    b"f": (np.dtype(np.float32), 4),
}


# Export lifecycle registry keeping Python buffers, ctypes child structs, and pointer
# arrays alive across Arrow by-value struct moves until `release()` is invoked.
_LIVE_EXPORTS_LOCK: threading.Lock = threading.Lock()
_LIVE_EXPORTS: dict[int, Any] = {}
_EXPORT_SEQ: list[int] = [0]


def _register_export_state(state: Any) -> int:
    with _LIVE_EXPORTS_LOCK:
        key = _EXPORT_SEQ[0] + 1
        _EXPORT_SEQ[0] = key
        _LIVE_EXPORTS[key] = state
        return key


def _encode_arrow_metadata(pairs: Sequence[tuple[bytes, bytes]]) -> bytes:
    """Encode Arrow C Data Interface binary `ArrowSchema.metadata` (host int32 lengths)."""
    parts: list[bytes] = [struct.pack("=i", len(pairs))]
    for key, val in pairs:
        parts.append(struct.pack("=i", len(key)))
        parts.append(key)
        parts.append(struct.pack("=i", len(val)))
        parts.append(val)
    return b"".join(parts)


def _decode_arrow_metadata(meta_ptr: int | None) -> dict[bytes, bytes]:
    """Decode Arrow C Data Interface binary `ArrowSchema.metadata` into a bytes dict."""
    if not meta_ptr:
        return {}
    ct = _get_arrow_c_api().ctypes_mod
    (n_pairs,) = struct.unpack("=i", ct.string_at(meta_ptr, 4))
    if n_pairs < 0:
        raise ValueError(f"Invalid negative ArrowSchema metadata pair count {n_pairs}.")
    pos = 4
    out: dict[bytes, bytes] = {}
    for _ in range(n_pairs):
        (klen,) = struct.unpack("=i", ct.string_at(meta_ptr + pos, 4))
        if klen < 0:
            raise ValueError(f"Invalid negative ArrowSchema metadata key length {klen}.")
        pos += 4
        key = ct.string_at(meta_ptr + pos, klen)
        pos += klen
        (vlen,) = struct.unpack("=i", ct.string_at(meta_ptr + pos, 4))
        if vlen < 0:
            raise ValueError(f"Invalid negative ArrowSchema metadata value length {vlen}.")
        pos += 4
        val = ct.string_at(meta_ptr + pos, vlen)
        pos += vlen
        out[key] = val
    return out


def _extract_geoarrow_ext_info(schema: Any) -> tuple[str | None, Any]:
    """Extract `(extension_name, crs)` from `ArrowSchema.metadata`."""
    meta_ptr = int(schema.metadata) if schema.metadata else 0
    if not meta_ptr:
        return None, None
    meta = _decode_arrow_metadata(meta_ptr)
    ext_name_b = meta.get(b"ARROW:extension:name")
    ext_name = ext_name_b.decode("utf-8", errors="replace") if ext_name_b is not None else None
    crs: Any = None
    ext_meta_b = meta.get(b"ARROW:extension:metadata")
    if ext_meta_b:
        try:
            parsed = json.loads(ext_meta_b.decode("utf-8"))
        except Exception:
            parsed = None
        if isinstance(parsed, dict) and "crs" in parsed:
            crs = parsed["crs"]
    return ext_name, crs


def _validate_and_normalize_crs(crs: str | Mapping[str, Any] | None) -> Any:
    """Validate optional GeoArrow CRS value (string or JSON-serializable PROJJSON mapping)."""
    if crs is None:
        return None
    if isinstance(crs, str):
        return crs
    if isinstance(crs, Mapping):
        return dict(crs)
    raise TypeError(
        f"crs must be a string (e.g. 'EPSG:4326', 'OGC:CRS84', WKT2), a PROJJSON mapping, "
        f"or None; got {type(crs).__name__}."
    )


def _encode_geoarrow_point_metadata(crs: Any = None) -> bytes:
    """Encode `ARROW:extension:name` & `ARROW:extension:metadata` for `geoarrow.point`."""
    if crs is None:
        return _GEOARROW_POINT_METADATA
    ext_meta = json.dumps({"crs": crs}, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return _encode_arrow_metadata(
        (
            (b"ARROW:extension:name", b"geoarrow.point"),
            (b"ARROW:extension:metadata", ext_meta),
        )
    )


_GEOARROW_POINT_METADATA: bytes = _encode_arrow_metadata(
    (
        (b"ARROW:extension:name", b"geoarrow.point"),
        (b"ARROW:extension:metadata", b"{}"),
    )
)
_GEOARROW_FMT_FSL2: bytes = b"+w:2"
_GEOARROW_FMT_F64: bytes = b"g"
_GEOARROW_EMPTY_NAME: bytes = b""
_GEOARROW_XY_NAME: bytes = b"xy"


class _ArrowCApi(NamedTuple):
    ctypes_mod: Any
    schema_t: type[Any]
    array_t: type[Any]
    stream_t: type[Any]
    schema_ptr_t: Any
    array_ptr_t: Any
    stream_ptr_t: Any
    schema_release_fn: Any
    array_release_fn: Any
    stream_get_schema_fn: Any
    stream_get_next_fn: Any
    stream_get_err_fn: Any
    stream_release_fn: Any
    capsule_dtor_fn: Any
    py_capsule_new: Any
    py_capsule_is_valid: Any
    py_capsule_get_ptr: Any
    py_capsule_get_ptr_raw: Any
    py_mem_raw_malloc: Any
    py_mem_raw_free: Any
    release_exported_schema: Any
    release_exported_array: Any
    release_schema_cb: Any
    release_array_cb: Any
    capsule_schema_destructor: Any
    capsule_array_destructor: Any
    capsule_schema_dtor: Any
    capsule_array_dtor: Any


_ARROW_INIT_LOCK: threading.Lock = threading.Lock()
_ARROW_C_API: _ArrowCApi | None = None


def _build_arrow_c_api() -> _ArrowCApi:
    """Construct Arrow C Data ctypes structs, CPython PyCapsule bindings, and shutdown-safe dtors.

    Deferred until first Arrow C Data import/export so importing `dromic` never touches
    `ctypes.pythonapi` or `CFUNCTYPE` (unblocking PyPy and hardening Pyodide).
    """
    try:
        import ctypes
    except Exception as exc:
        raise RuntimeError(
            f"Arrow C Data Interface requires the stdlib `ctypes` module: {exc}"
        ) from exc

    pythonapi = getattr(ctypes, "pythonapi", None)
    if pythonapi is None:
        raise RuntimeError(
            "Arrow C Data Interface requires CPython's `ctypes.pythonapi`, which is unavailable "
            "in this Python runtime (e.g. PyPy or minimal Wasm builds)."
        )

    cfunctype = getattr(ctypes, "CFUNCTYPE", None)
    pyfunctype = getattr(ctypes, "PYFUNCTYPE", None)
    if cfunctype is None or pyfunctype is None:
        raise RuntimeError(
            "Arrow C Data Interface requires `ctypes.CFUNCTYPE` and `ctypes.PYFUNCTYPE`, "
            "which are unavailable in this Python runtime."
        )

    try:

        class _ArrowSchema(ctypes.Structure):
            pass

        schema_ptr_t = ctypes.POINTER(_ArrowSchema)
        schema_release_fn = cfunctype(None, schema_ptr_t)
        _ArrowSchema._fields_ = [
            ("format", ctypes.c_char_p),
            ("name", ctypes.c_char_p),
            ("metadata", ctypes.c_void_p),
            ("flags", ctypes.c_int64),
            ("n_children", ctypes.c_int64),
            ("children", ctypes.POINTER(schema_ptr_t)),
            ("dictionary", schema_ptr_t),
            ("release", schema_release_fn),
            ("private_data", ctypes.c_void_p),
        ]

        class _ArrowArray(ctypes.Structure):
            pass

        array_ptr_t = ctypes.POINTER(_ArrowArray)
        array_release_fn = cfunctype(None, array_ptr_t)
        _ArrowArray._fields_ = [
            ("length", ctypes.c_int64),
            ("null_count", ctypes.c_int64),
            ("offset", ctypes.c_int64),
            ("n_buffers", ctypes.c_int64),
            ("n_children", ctypes.c_int64),
            ("buffers", ctypes.POINTER(ctypes.c_void_p)),
            ("children", ctypes.POINTER(array_ptr_t)),
            ("dictionary", array_ptr_t),
            ("release", array_release_fn),
            ("private_data", ctypes.c_void_p),
        ]

        class _ArrowArrayStream(ctypes.Structure):
            pass

        stream_ptr_t = ctypes.POINTER(_ArrowArrayStream)
        stream_get_schema_fn = cfunctype(ctypes.c_int, stream_ptr_t, schema_ptr_t)
        stream_get_next_fn = cfunctype(ctypes.c_int, stream_ptr_t, array_ptr_t)
        stream_get_err_fn = cfunctype(ctypes.c_void_p, stream_ptr_t)
        stream_release_fn = cfunctype(None, stream_ptr_t)
        _ArrowArrayStream._fields_ = [
            ("get_schema", stream_get_schema_fn),
            ("get_next", stream_get_next_fn),
            ("get_last_error", stream_get_err_fn),
            ("release", stream_release_fn),
            ("private_data", ctypes.c_void_p),
        ]

        # Private CPython PyCapsule & PyMem_Raw C-API bindings constructed via `PYFUNCTYPE`
        # so we never mutate shared `ctypes.pythonapi.*` descriptors used by other libraries.
        # NOTE: Capsule destructors receive a dying `PyObject*` whose refcount is already 0,
        # so destructors MUST accept `ctypes.c_void_p` (never `ctypes.py_object`) and read the
        # pointer via `py_capsule_get_ptr_raw` without touching the capsule's refcount.
        capsule_dtor_fn = cfunctype(None, ctypes.c_void_p)
        py_capsule_new: Any = pyfunctype(
            ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, capsule_dtor_fn
        )(("PyCapsule_New", pythonapi))
        py_capsule_is_valid: Any = pyfunctype(ctypes.c_int, ctypes.py_object, ctypes.c_char_p)(
            ("PyCapsule_IsValid", pythonapi)
        )
        py_capsule_get_ptr: Any = pyfunctype(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(
            ("PyCapsule_GetPointer", pythonapi)
        )
        py_capsule_get_ptr_raw: Any = pyfunctype(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(
            ("PyCapsule_GetPointer", pythonapi)
        )
        py_mem_raw_malloc: Any = pyfunctype(ctypes.c_void_p, ctypes.c_size_t)(
            ("PyMem_RawMalloc", pythonapi)
        )
        py_mem_raw_free: Any = pyfunctype(None, ctypes.c_void_p)(("PyMem_RawFree", pythonapi))

        # Shutdown-safe release callbacks and capsule destructors: every callable, type, and
        # state container is bound via default arguments (zero module-global lookups, including
        # avoiding `ctypes.cast` / `ctypes.POINTER` which depend on `ctypes` module globals).
        def _release_exported_schema(
            schema_ptr: Any,
            _exports: dict[int, Any] = _LIVE_EXPORTS,
            _lock: threading.Lock = _LIVE_EXPORTS_LOCK,
            _release_fn: Any = schema_release_fn,
            _bool: Any = bool,
            _int: Any = int,
            _range: Any = range,
        ) -> None:
            if not schema_ptr:
                return
            schema = schema_ptr.contents
            if schema.n_children > 0 and schema.children:
                for i in _range(_int(schema.n_children)):
                    child_ptr = schema.children[i]
                    if child_ptr and _bool(child_ptr.contents.release):
                        child_ptr.contents.release(child_ptr)
            key = schema.private_data
            schema.release = _release_fn(0)
            schema.private_data = None
            if key is not None:
                with _lock:
                    _exports.pop(_int(key), None)

        def _release_exported_array(
            arr_ptr: Any,
            _exports: dict[int, Any] = _LIVE_EXPORTS,
            _lock: threading.Lock = _LIVE_EXPORTS_LOCK,
            _release_fn: Any = array_release_fn,
            _bool: Any = bool,
            _int: Any = int,
            _range: Any = range,
        ) -> None:
            if not arr_ptr:
                return
            arr = arr_ptr.contents
            if arr.n_children > 0 and arr.children:
                for i in _range(_int(arr.n_children)):
                    child_ptr = arr.children[i]
                    if child_ptr and _bool(child_ptr.contents.release):
                        child_ptr.contents.release(child_ptr)
            key = arr.private_data
            arr.release = _release_fn(0)
            arr.private_data = None
            if key is not None:
                with _lock:
                    _exports.pop(_int(key), None)

        release_schema_cb = schema_release_fn(_release_exported_schema)
        release_array_cb = array_release_fn(_release_exported_array)

        # Pin the C callback thunks inside the destructor defaults so they cannot drop to
        # refcount 0 mid-callback during late interpreter teardown after module globals clear.
        dtor_pin: list[Any] = [release_schema_cb, release_array_cb]

        def _capsule_schema_destructor(
            capsule_ptr: Any,
            _get_ptr: Any = py_capsule_get_ptr_raw,
            _free: Any = py_mem_raw_free,
            _name: bytes = _ARROW_SCHEMA_NAME,
            _schema_t: type[Any] = _ArrowSchema,
            _schema_ptr_t: Any = schema_ptr_t,
            _bool: Any = bool,
            _pin: list[Any] = dtor_pin,
        ) -> None:
            raw = _get_ptr(capsule_ptr, _name)
            if not raw:
                return
            schema_ptr = _schema_ptr_t(_schema_t.from_address(raw))
            if _bool(schema_ptr.contents.release):
                schema_ptr.contents.release(schema_ptr)
            _free(raw)

        def _capsule_array_destructor(
            capsule_ptr: Any,
            _get_ptr: Any = py_capsule_get_ptr_raw,
            _free: Any = py_mem_raw_free,
            _name: bytes = _ARROW_ARRAY_NAME,
            _array_t: type[Any] = _ArrowArray,
            _array_ptr_t: Any = array_ptr_t,
            _bool: Any = bool,
            _pin: list[Any] = dtor_pin,
        ) -> None:
            raw = _get_ptr(capsule_ptr, _name)
            if not raw:
                return
            arr_ptr = _array_ptr_t(_array_t.from_address(raw))
            if _bool(arr_ptr.contents.release):
                arr_ptr.contents.release(arr_ptr)
            _free(raw)

        capsule_schema_dtor = capsule_dtor_fn(_capsule_schema_destructor)
        capsule_array_dtor = capsule_dtor_fn(_capsule_array_destructor)
        dtor_pin.extend((capsule_schema_dtor, capsule_array_dtor))
    except Exception as exc:
        raise RuntimeError(
            "Arrow C Data Interface requires CPython `ctypes.pythonapi` C-API symbols "
            "(PyCapsule_New, PyCapsule_IsValid, PyCapsule_GetPointer, PyMem_RawMalloc, "
            f"PyMem_RawFree) and CFUNCTYPE callbacks, which are unavailable in this runtime: {exc}"
        ) from exc

    return _ArrowCApi(
        ctypes_mod=ctypes,
        schema_t=_ArrowSchema,
        array_t=_ArrowArray,
        stream_t=_ArrowArrayStream,
        schema_ptr_t=schema_ptr_t,
        array_ptr_t=array_ptr_t,
        stream_ptr_t=stream_ptr_t,
        schema_release_fn=schema_release_fn,
        array_release_fn=array_release_fn,
        stream_get_schema_fn=stream_get_schema_fn,
        stream_get_next_fn=stream_get_next_fn,
        stream_get_err_fn=stream_get_err_fn,
        stream_release_fn=stream_release_fn,
        capsule_dtor_fn=capsule_dtor_fn,
        py_capsule_new=py_capsule_new,
        py_capsule_is_valid=py_capsule_is_valid,
        py_capsule_get_ptr=py_capsule_get_ptr,
        py_capsule_get_ptr_raw=py_capsule_get_ptr_raw,
        py_mem_raw_malloc=py_mem_raw_malloc,
        py_mem_raw_free=py_mem_raw_free,
        release_exported_schema=_release_exported_schema,
        release_exported_array=_release_exported_array,
        release_schema_cb=release_schema_cb,
        release_array_cb=release_array_cb,
        capsule_schema_destructor=_capsule_schema_destructor,
        capsule_array_destructor=_capsule_array_destructor,
        capsule_schema_dtor=capsule_schema_dtor,
        capsule_array_dtor=capsule_array_dtor,
    )


def _get_arrow_c_api() -> _ArrowCApi:
    """Return cached Arrow C Data ctypes bindings, initializing lazily under a lock."""
    global _ARROW_C_API
    api = _ARROW_C_API
    if api is not None:
        return api
    with _ARROW_INIT_LOCK:
        if _ARROW_C_API is not None:
            return _ARROW_C_API
        api = _build_arrow_c_api()
        _ARROW_C_API = api
        return api


def _export_geoarrow_point_schema(crs: Any = None) -> Any:
    """Allocate and return an `arrow_schema` PyCapsule for `geoarrow.point` (`+w:2`, `xy: g`)."""
    api = _get_arrow_c_api()
    ct = api.ctypes_mod
    schema_t = api.schema_t
    raw = api.py_mem_raw_malloc(ct.sizeof(schema_t))
    if not raw:
        raise MemoryError("Failed to allocate ArrowSchema.")
    ct.memset(raw, 0, ct.sizeof(schema_t))

    child_schema = schema_t()
    child_schema.format = _GEOARROW_FMT_F64
    child_schema.name = _GEOARROW_XY_NAME
    child_schema.metadata = None
    child_schema.flags = 0
    child_schema.n_children = 0
    child_schema.children = None
    child_schema.dictionary = None
    child_key = _register_export_state((api, child_schema, _GEOARROW_FMT_F64, _GEOARROW_XY_NAME))
    child_schema.private_data = ct.c_void_p(child_key)
    child_schema.release = api.release_schema_cb

    children_arr = (api.schema_ptr_t * 1)(ct.pointer(child_schema))
    meta_bytes = _encode_geoarrow_point_metadata(crs)
    meta_buf = ct.create_string_buffer(meta_bytes, len(meta_bytes))
    parent_key = _register_export_state((api, child_schema, children_arr, meta_buf))

    schema = schema_t.from_address(raw)
    schema.format = _GEOARROW_FMT_FSL2
    schema.name = _GEOARROW_EMPTY_NAME
    schema.metadata = ct.addressof(meta_buf)
    schema.flags = _ARROW_FLAG_NULLABLE
    schema.n_children = 1
    schema.children = children_arr
    schema.dictionary = None
    schema.private_data = ct.c_void_p(parent_key)
    schema.release = api.release_schema_cb

    try:
        return api.py_capsule_new(raw, _ARROW_SCHEMA_NAME, api.capsule_schema_dtor)
    except BaseException:
        schema_ptr = api.schema_ptr_t(schema_t.from_address(raw))
        if bool(schema_ptr.contents.release):
            schema_ptr.contents.release(schema_ptr)
        api.py_mem_raw_free(raw)
        raise


def _export_geoarrow_point_array(coords_lonlat: FloatArray) -> Any:
    """Allocate an `arrow_array` PyCapsule over read-only `(N, 2)` float64 `[lon, lat]`.

    Rows where either coordinate is `NaN` are marked null via an LSB-first Arrow validity
    bitmap on the parent `FixedSizeList<2>` array.
    """
    api = _get_arrow_c_api()
    ct = api.ctypes_mod
    array_t = api.array_t
    raw = api.py_mem_raw_malloc(ct.sizeof(array_t))
    if not raw:
        raise MemoryError("Failed to allocate ArrowArray.")
    ct.memset(raw, 0, ct.sizeof(array_t))

    n_pts = int(coords_lonlat.shape[0])
    child_buffers = (ct.c_void_p * 2)(None, ct.c_void_p(int(coords_lonlat.ctypes.data)))
    child_arr = array_t()
    child_arr.length = 2 * n_pts
    child_arr.null_count = 0
    child_arr.offset = 0
    child_arr.n_buffers = 2
    child_arr.n_children = 0
    child_arr.buffers = child_buffers
    child_arr.children = None
    child_arr.dictionary = None
    # Child holds its own reference to `coords_lonlat` so moving child out independently is safe.
    child_key = _register_export_state((api, coords_lonlat, child_buffers, child_arr))
    child_arr.private_data = ct.c_void_p(child_key)
    child_arr.release = api.release_array_cb

    bmp_arr: NDArray[np.uint8] | None = None
    null_count = 0
    if n_pts > 0:
        invalid = np.isnan(coords_lonlat[:, 0]) | np.isnan(coords_lonlat[:, 1])
        null_count = int(np.count_nonzero(invalid))
        if null_count > 0:
            bmp_arr = np.ascontiguousarray(np.packbits(~invalid, bitorder="little"), dtype=np.uint8)
            bmp_arr.setflags(write=False)

    if bmp_arr is not None:
        parent_buffers = (ct.c_void_p * 1)(ct.c_void_p(int(bmp_arr.ctypes.data)))
    else:
        parent_buffers = (ct.c_void_p * 1)(None)
    parent_children = (api.array_ptr_t * 1)(ct.pointer(child_arr))
    parent_key = _register_export_state(
        (api, coords_lonlat, bmp_arr, child_arr, parent_buffers, parent_children)
    )

    arr = array_t.from_address(raw)
    arr.length = n_pts
    arr.null_count = null_count
    arr.offset = 0
    arr.n_buffers = 1
    arr.n_children = 1
    arr.buffers = parent_buffers
    arr.children = parent_children
    arr.dictionary = None
    arr.private_data = ct.c_void_p(parent_key)
    arr.release = api.release_array_cb

    try:
        return api.py_capsule_new(raw, _ARROW_ARRAY_NAME, api.capsule_array_dtor)
    except BaseException:
        arr_ptr = api.array_ptr_t(array_t.from_address(raw))
        if bool(arr_ptr.contents.release):
            arr_ptr.contents.release(arr_ptr)
        api.py_mem_raw_free(raw)
        raise


def _capsule_to_schema_ptr(cap: Any) -> Any:
    api = _get_arrow_c_api()
    if not api.py_capsule_is_valid(cap, _ARROW_SCHEMA_NAME):
        raise ValueError("Expected a valid 'arrow_schema' PyCapsule.")
    raw = api.py_capsule_get_ptr(cap, _ARROW_SCHEMA_NAME)
    if not raw:
        raise ValueError("Null 'arrow_schema' PyCapsule pointer.")
    ptr = api.schema_ptr_t(api.schema_t.from_address(raw))
    if not bool(ptr.contents.release):
        raise ValueError("ArrowSchema has already been released.")
    return ptr


def _capsule_to_array_ptr(cap: Any) -> Any:
    api = _get_arrow_c_api()
    if not api.py_capsule_is_valid(cap, _ARROW_ARRAY_NAME):
        raise ValueError("Expected a valid 'arrow_array' PyCapsule.")
    raw = api.py_capsule_get_ptr(cap, _ARROW_ARRAY_NAME)
    if not raw:
        raise ValueError("Null 'arrow_array' PyCapsule pointer.")
    ptr = api.array_ptr_t(api.array_t.from_address(raw))
    if not bool(ptr.contents.release):
        raise ValueError("ArrowArray has already been released.")
    return ptr


def _capsule_to_stream_ptr(cap: Any) -> Any:
    api = _get_arrow_c_api()
    if not api.py_capsule_is_valid(cap, _ARROW_STREAM_NAME):
        raise ValueError("Expected a valid 'arrow_array_stream' PyCapsule.")
    raw = api.py_capsule_get_ptr(cap, _ARROW_STREAM_NAME)
    if not raw:
        raise ValueError("Null 'arrow_array_stream' PyCapsule pointer.")
    ptr = api.stream_ptr_t(api.stream_t.from_address(raw))
    if not bool(ptr.contents.release):
        raise ValueError("ArrowArrayStream has already been released.")
    return ptr


def _decode_arrow_validity(bitmap_ptr: int | None, offset: int, length: int) -> NDArray[np.bool_]:
    """Decode an Arrow LSB-first validity bitmap into a boolean mask (`True` = valid)."""
    if length < 0:
        raise ValueError(f"Invalid negative ArrowArray length {length}.")
    if offset < 0:
        raise ValueError(f"Invalid negative ArrowArray offset {offset}.")
    if length == 0:
        return np.empty(0, dtype=np.bool_)
    if not bitmap_ptr:
        return np.ones(length, dtype=np.bool_)
    ct = _get_arrow_c_api().ctypes_mod
    b0 = offset >> 3
    rem = offset & 7
    b1 = (offset + length + 7) >> 3
    nbytes = b1 - b0
    raw = np.ctypeslib.as_array((ct.c_uint8 * nbytes).from_address(bitmap_ptr + b0))
    bits = np.unpackbits(raw, bitorder="little")[rem : rem + length]
    return bits.astype(np.bool_, copy=False)


def _read_arrow_numeric_buffer(
    buf_ptr: int | None,
    dtype: np.dtype[Any],
    itemsize: int,
    offset: int,
    length: int,
) -> FloatArray:
    """Read `length` numeric elements starting at `offset` from an Arrow value buffer as `f64`."""
    if length < 0:
        raise ValueError(f"Invalid negative ArrowArray length {length}.")
    if offset < 0:
        raise ValueError(f"Invalid negative ArrowArray offset {offset}.")
    if length == 0:
        return np.empty(0, dtype=np.float64)
    if not buf_ptr:
        raise ValueError("Arrow array has a NULL value buffer for non-zero length.")
    ct = _get_arrow_c_api().ctypes_mod
    nbytes = length * itemsize
    raw = np.ctypeslib.as_array((ct.c_uint8 * nbytes).from_address(buf_ptr + offset * itemsize))
    view = raw.view(dtype)
    return np.array(view, dtype=np.float64, order="C", copy=True)


def _decode_point_chunk(
    schema: Any,
    arr: Any,
    *,
    swap_to_latlon: bool,
) -> FloatArray:
    """Decode one GeoArrow point `ArrowArray` chunk (`+w:2` or `+s`) into `(N, 2)` float64."""
    n = int(arr.length)
    if n < 0:
        raise ValueError(f"Invalid negative ArrowArray length {n}.")
    p_off = int(arr.offset)
    if p_off < 0:
        raise ValueError(f"Invalid negative ArrowArray offset {p_off}.")
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)

    fmt = schema.format
    p_nulls = int(arr.null_count)
    p_bmp = int(arr.buffers[0]) if (arr.n_buffers >= 1 and arr.buffers and arr.buffers[0]) else 0

    if p_nulls == n:
        return np.full((n, 2), _NAN, dtype=np.float64)

    if fmt == b"+w:2":
        if schema.n_children != 1 or not schema.children or not schema.children[0]:
            raise ValueError("Invalid FixedSizeList<2> ArrowSchema: expected exactly 1 child.")
        if arr.n_children != 1 or not arr.children or not arr.children[0]:
            raise ValueError("Invalid FixedSizeList<2> ArrowArray: expected exactly 1 child.")
        c_schema = schema.children[0].contents
        c_fmt = c_schema.format
        if c_fmt not in _ARROW_FLOAT_FORMATS:
            raise ValueError(
                f"Unsupported GeoArrow FixedSizeList<2> child format {c_fmt!r}; "
                "expected float64 ('g') or float32 ('f')."
            )
        c_dtype, c_itemsize = _ARROW_FLOAT_FORMATS[c_fmt]
        c_arr = arr.children[0].contents
        c_len = int(c_arr.length)
        if c_len < 0:
            raise ValueError(f"Invalid negative GeoArrow child ArrowArray length {c_len}.")
        c_raw_off = int(c_arr.offset)
        if c_raw_off < 0:
            raise ValueError(f"Invalid negative GeoArrow child ArrowArray offset {c_raw_off}.")
        if c_arr.n_buffers < 2 or not c_arr.buffers:
            raise ValueError("Invalid GeoArrow FixedSizeList<2> child ArrowArray buffers.")
        c_off = c_raw_off + 2 * p_off
        if c_len < 2 * (p_off + n):
            raise ValueError("GeoArrow FixedSizeList<2> child ArrowArray is shorter than 2*length.")
        c_nulls = int(c_arr.null_count)
        c_bmp = int(c_arr.buffers[0]) if c_arr.buffers[0] else 0
        if c_nulls == c_len:
            return np.full((n, 2), _NAN, dtype=np.float64)

        val_ptr = int(c_arr.buffers[1]) if c_arr.buffers[1] else 0
        flat = _read_arrow_numeric_buffer(val_ptr, c_dtype, c_itemsize, c_off, 2 * n)
        pts = flat.reshape((n, 2))
        if swap_to_latlon:
            out = np.empty((n, 2), dtype=np.float64)
            out[:, 0] = pts[:, 1]
            out[:, 1] = pts[:, 0]
        else:
            out = pts

        invalid: NDArray[np.bool_] | None = None
        if p_nulls != 0 and p_bmp:
            invalid = ~_decode_arrow_validity(p_bmp, p_off, n)
        if c_nulls != 0 and c_bmp:
            c_valid = _decode_arrow_validity(c_bmp, c_off, 2 * n).reshape((n, 2))
            c_inv = ~(c_valid[:, 0] & c_valid[:, 1])
            invalid = c_inv if invalid is None else (invalid | c_inv)
        if invalid is not None and bool(invalid.any()):
            out[invalid, :] = _NAN
        return out

    if fmt == b"+s":
        if (
            schema.n_children != 2
            or not schema.children
            or not schema.children[0]
            or not schema.children[1]
        ):
            raise ValueError("Invalid GeoArrow Struct ArrowSchema: expected exactly 2 children.")
        if arr.n_children != 2 or not arr.children or not arr.children[0] or not arr.children[1]:
            raise ValueError("Invalid GeoArrow Struct ArrowArray: expected exactly 2 children.")
        c0_s = schema.children[0].contents
        c1_s = schema.children[1].contents
        if c0_s.format not in _ARROW_FLOAT_FORMATS or c1_s.format not in _ARROW_FLOAT_FORMATS:
            raise ValueError(
                f"Unsupported GeoArrow Struct child formats ({c0_s.format!r}, {c1_s.format!r}); "
                "expected float64 ('g') or float32 ('f')."
            )
        dt0, sz0 = _ARROW_FLOAT_FORMATS[c0_s.format]
        dt1, sz1 = _ARROW_FLOAT_FORMATS[c1_s.format]
        c0 = arr.children[0].contents
        c1 = arr.children[1].contents
        c0_len, c1_len = int(c0.length), int(c1.length)
        if c0_len < 0 or c1_len < 0:
            raise ValueError(
                f"Invalid negative GeoArrow Struct child ArrowArray length ({c0_len}, {c1_len})."
            )
        c0_raw_off, c1_raw_off = int(c0.offset), int(c1.offset)
        if c0_raw_off < 0 or c1_raw_off < 0:
            raise ValueError(
                f"Invalid negative GeoArrow Struct child ArrowArray offset "
                f"({c0_raw_off}, {c1_raw_off})."
            )
        if c0.n_buffers < 2 or not c0.buffers or c1.n_buffers < 2 or not c1.buffers:
            raise ValueError("Invalid GeoArrow Struct child ArrowArray buffers.")
        if c0_len < p_off + n or c1_len < p_off + n:
            raise ValueError("GeoArrow Struct child ArrowArray is shorter than parent length.")

        c0_nulls, c1_nulls = int(c0.null_count), int(c1.null_count)
        if c0_nulls == c0_len or c1_nulls == c1_len:
            return np.full((n, 2), _NAN, dtype=np.float64)

        c0_off = c0_raw_off + p_off
        c1_off = c1_raw_off + p_off
        x_vals = _read_arrow_numeric_buffer(
            int(c0.buffers[1]) if c0.buffers[1] else 0, dt0, sz0, c0_off, n
        )
        y_vals = _read_arrow_numeric_buffer(
            int(c1.buffers[1]) if c1.buffers[1] else 0, dt1, sz1, c1_off, n
        )
        out = np.empty((n, 2), dtype=np.float64)
        if swap_to_latlon:
            out[:, 0] = y_vals
            out[:, 1] = x_vals
        else:
            out[:, 0] = x_vals
            out[:, 1] = y_vals

        invalid_s: NDArray[np.bool_] | None = None
        if p_nulls != 0 and p_bmp:
            invalid_s = ~_decode_arrow_validity(p_bmp, p_off, n)
        c0_bmp = int(c0.buffers[0]) if c0.buffers[0] else 0
        if c0_nulls != 0 and c0_bmp:
            inv0 = ~_decode_arrow_validity(c0_bmp, c0_off, n)
            invalid_s = inv0 if invalid_s is None else (invalid_s | inv0)
        c1_bmp = int(c1.buffers[0]) if c1.buffers[0] else 0
        if c1_nulls != 0 and c1_bmp:
            inv1 = ~_decode_arrow_validity(c1_bmp, c1_off, n)
            invalid_s = inv1 if invalid_s is None else (invalid_s | inv1)
        if invalid_s is not None and bool(invalid_s.any()):
            out[invalid_s, :] = _NAN
        return out

    raise ValueError(
        f"Unsupported Arrow point format {fmt!r}; expected FixedSizeList<2> ('+w:2') "
        "or Struct<x, y> ('+s')."
    )


def _validate_point_schema(schema: Any) -> None:
    """Validate that an `ArrowSchema` represents a supported GeoArrow point type."""
    fmt = schema.format
    if fmt == b"+w:2":
        if schema.n_children != 1 or not schema.children or not schema.children[0]:
            raise ValueError("Invalid FixedSizeList<2> ArrowSchema: expected exactly 1 child.")
        c_fmt = schema.children[0].contents.format
        if c_fmt not in _ARROW_FLOAT_FORMATS:
            raise ValueError(
                f"Unsupported GeoArrow FixedSizeList<2> child format {c_fmt!r}; "
                "expected float64 ('g') or float32 ('f')."
            )
        return
    if fmt == b"+s":
        if (
            schema.n_children != 2
            or not schema.children
            or not schema.children[0]
            or not schema.children[1]
        ):
            raise ValueError("Invalid GeoArrow Struct ArrowSchema: expected exactly 2 children.")
        c0_f = schema.children[0].contents.format
        c1_f = schema.children[1].contents.format
        if c0_f not in _ARROW_FLOAT_FORMATS or c1_f not in _ARROW_FLOAT_FORMATS:
            raise ValueError(
                f"Unsupported GeoArrow Struct child formats ({c0_f!r}, {c1_f!r}); "
                "expected float64 ('g') or float32 ('f')."
            )
        return
    if fmt in (b"z", b"Z"):
        return
    raise ValueError(
        f"Unsupported Arrow point format {fmt!r}; expected FixedSizeList<2> ('+w:2'), "
        "Struct<x, y> ('+s'), or WKB binary ('z'/'Z')."
    )


def _decode_point_or_wkb_chunk(
    schema: Any,
    arr: Any,
    *,
    swap_to_latlon: bool,
) -> FloatArray:
    """Decode a GeoArrow point chunk (`+w:2`, `+s`) or WKB point chunk (`z`/`Z`) into `(N, 2)`."""
    fmt = schema.format
    if fmt in (b"z", b"Z"):
        raw_items = _decode_arrow_binary_chunk(schema, arr)
        n = len(raw_items)
        if n == 0:
            return np.empty((0, 2), dtype=np.float64)
        out = np.full((n, 2), _NAN, dtype=np.float64)
        for i, item in enumerate(raw_items):
            if item is None:
                continue
            gtype, val = _parse_wkb_geom(item, swap_to_latlon=swap_to_latlon)
            if gtype != "point":
                raise ValueError(
                    f"from_lonlat/to_lonlat expected WKB Point geometries, got {gtype!r}; "
                    "use dromic.from_wkb() or dromic.from_geoarrow() for non-point geometries."
                )
            out[i, 0] = val[0]
            out[i, 1] = val[1]
        return out
    return _decode_point_chunk(schema, arr, swap_to_latlon=swap_to_latlon)


def _stream_error_msg(stream_ptr: Any, op: str, rc: int) -> str:
    err_fn = stream_ptr.contents.get_last_error
    detail = ""
    if bool(err_fn):
        raw = err_fn(stream_ptr)
        if raw:
            ct = _get_arrow_c_api().ctypes_mod
            msg_bytes = ct.cast(raw, ct.c_char_p).value
            if msg_bytes:
                detail = f": {msg_bytes.decode('utf-8', errors='replace')}"
    return f"ArrowArrayStream.{op} failed (errno={rc}){detail}"


def _extract_arrow_points(obj: Any, *, swap_to_latlon: bool) -> FloatArray | None:
    """Decode an object implementing `__arrow_c_array__` / `__arrow_c_stream__` into `(N, 2)`."""
    if isinstance(obj, (_NDARRAY, _SCALAR_TYPES, list, tuple, Mapping)):
        return None
    has_arr = hasattr(obj, "__arrow_c_array__")
    has_stream = hasattr(obj, "__arrow_c_stream__")
    if not (has_arr or has_stream):
        return None

    api = _get_arrow_c_api()
    ct = api.ctypes_mod

    if has_arr:
        schema_cap, array_cap = obj.__arrow_c_array__()
        schema_ptr = _capsule_to_schema_ptr(schema_cap)
        array_ptr = _capsule_to_array_ptr(array_cap)
        try:
            _validate_point_schema(schema_ptr.contents)
            return _decode_point_or_wkb_chunk(
                schema_ptr.contents, array_ptr.contents, swap_to_latlon=swap_to_latlon
            )
        finally:
            if bool(array_ptr.contents.release):
                array_ptr.contents.release(array_ptr)
            if bool(schema_ptr.contents.release):
                schema_ptr.contents.release(schema_ptr)

    stream_cap = obj.__arrow_c_stream__()
    stream_ptr = _capsule_to_stream_ptr(stream_cap)
    schema = api.schema_t()
    chunks: list[FloatArray] = []
    try:
        rc = int(stream_ptr.contents.get_schema(stream_ptr, ct.byref(schema)))
        if rc != 0:
            raise ValueError(_stream_error_msg(stream_ptr, "get_schema", rc))
        _validate_point_schema(schema)
        while True:
            chunk = api.array_t()
            rc = int(stream_ptr.contents.get_next(stream_ptr, ct.byref(chunk)))
            if rc != 0:
                if bool(chunk.release):
                    chunk.release(ct.byref(chunk))
                raise ValueError(_stream_error_msg(stream_ptr, "get_next", rc))
            if not bool(chunk.release):
                break
            try:
                chunk_len = int(chunk.length)
                if chunk_len < 0:
                    raise ValueError(f"Invalid negative ArrowArray length {chunk_len}.")
                chunk_off = int(chunk.offset)
                if chunk_off < 0:
                    raise ValueError(f"Invalid negative ArrowArray offset {chunk_off}.")
                if chunk_len > 0:
                    chunks.append(
                        _decode_point_or_wkb_chunk(schema, chunk, swap_to_latlon=swap_to_latlon)
                    )
            finally:
                if bool(chunk.release):
                    chunk.release(ct.byref(chunk))
    finally:
        if bool(schema.release):
            schema.release(ct.byref(schema))
        if bool(stream_ptr.contents.release):
            stream_ptr.contents.release(stream_ptr)

    if not chunks:
        return np.empty((0, 2), dtype=np.float64)
    if len(chunks) == 1:
        return chunks[0]
    return np.ascontiguousarray(np.vstack(chunks), dtype=np.float64)


class _ArrowBufferOwner:
    """Read-only NumPy `__array_interface__` holder keeping exported Arrow PyCapsules alive."""

    __slots__ = ("__array_interface__", "_array_cap", "_schema_cap")

    def __init__(self, data_ptr: int, length: int, schema_cap: Any, array_cap: Any) -> None:
        self._schema_cap = schema_cap
        self._array_cap = array_cap
        self.__array_interface__: dict[str, Any] = {
            "version": 3,
            "shape": (length,),
            "typestr": _F64_TYPESTR,
            "data": (data_ptr, True),
            "strides": None,
        }


def _decode_1d_chunk_copy(schema: Any, arr: Any) -> FloatArray:
    """Decode one 1-D Arrow numeric array chunk into a fresh float64 array (nulls -> NaN)."""
    fmt = schema.format
    if fmt not in _ARROW_1D_FORMATS:
        raise ValueError(
            f"Unsupported 1-D Arrow numeric format {fmt!r}; expected float or integer column."
        )
    dtype, itemsize = _ARROW_1D_FORMATS[fmt]
    n = int(arr.length)
    if n < 0:
        raise ValueError(f"Invalid negative ArrowArray length {n}.")
    off = int(arr.offset)
    if off < 0:
        raise ValueError(f"Invalid negative ArrowArray offset {off}.")
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if arr.n_buffers < 2 or not arr.buffers:
        raise ValueError("Invalid 1-D Arrow numeric array: expected at least 2 buffers.")

    null_count = int(arr.null_count)
    if null_count == n:
        return np.full(n, _NAN, dtype=np.float64)

    val_ptr = int(arr.buffers[1]) if arr.buffers[1] else 0
    out = _read_arrow_numeric_buffer(val_ptr, dtype, itemsize, off, n)
    bmp_ptr = int(arr.buffers[0]) if arr.buffers[0] else 0
    if null_count != 0 and bmp_ptr:
        valid = _decode_arrow_validity(bmp_ptr, off, n)
        if not bool(valid.all()):
            out[~valid] = _NAN
    return out


def _from_arrow_1d_float64(obj: Any) -> FloatArray | None:
    """Extract a 1-D `float64` NumPy array from an Arrow/Polars numeric column, or `None`.

    Returns a zero-copy read-only view (keeping the Arrow PyCapsule alive via `arr.base`)
    when `obj` exposes `__arrow_c_array__` with null-free `float64` (`'g'`) and `offset == 0`.
    Converts nullable entries strictly via the Arrow validity bitmap to `NaN`, and
    concatenates multi-chunk `__arrow_c_stream__` inputs cleanly.
    """
    if isinstance(obj, (_NDARRAY, _SCALAR_TYPES, list, tuple, Mapping)):
        return None
    has_arr = hasattr(obj, "__arrow_c_array__")
    has_stream = hasattr(obj, "__arrow_c_stream__")
    if not (has_arr or has_stream):
        return None

    api = _get_arrow_c_api()
    ct = api.ctypes_mod

    if has_arr:
        schema_cap, array_cap = obj.__arrow_c_array__()
        schema_ptr = _capsule_to_schema_ptr(schema_cap)
        array_ptr = _capsule_to_array_ptr(array_cap)
        borrowed = False
        try:
            schema = schema_ptr.contents
            arr = array_ptr.contents
            fmt = schema.format
            if fmt not in _ARROW_1D_FORMATS:
                raise ValueError(
                    f"Unsupported 1-D Arrow numeric format {fmt!r}; "
                    "expected float or integer column."
                )
            n = int(arr.length)
            if n < 0:
                raise ValueError(f"Invalid negative ArrowArray length {n}.")
            off = int(arr.offset)
            if off < 0:
                raise ValueError(f"Invalid negative ArrowArray offset {off}.")
            if n == 0:
                return np.empty(0, dtype=np.float64)
            if arr.n_buffers < 2 or not arr.buffers:
                raise ValueError("Invalid 1-D Arrow numeric array: expected at least 2 buffers.")

            null_count = int(arr.null_count)
            bmp_ptr = int(arr.buffers[0]) if arr.buffers[0] else 0
            val_ptr = int(arr.buffers[1]) if arr.buffers[1] else 0

            # Zero-copy fast path: null-free float64 with offset == 0
            if fmt == b"g" and off == 0:
                has_nulls = False
                if null_count > 0:
                    has_nulls = True
                elif null_count == -1 and bmp_ptr:
                    has_nulls = not bool(_decode_arrow_validity(bmp_ptr, 0, n).all())
                if not has_nulls:
                    if not val_ptr:
                        raise ValueError("Arrow array has a NULL value buffer for non-zero length.")
                    owner = _ArrowBufferOwner(val_ptr, n, schema_cap, array_cap)
                    borrowed = True
                    return np.asarray(owner)

            return _decode_1d_chunk_copy(schema, arr)
        finally:
            if not borrowed:
                if bool(array_ptr.contents.release):
                    array_ptr.contents.release(array_ptr)
                if bool(schema_ptr.contents.release):
                    schema_ptr.contents.release(schema_ptr)

    stream_cap = obj.__arrow_c_stream__()
    stream_ptr = _capsule_to_stream_ptr(stream_cap)
    schema_s = api.schema_t()
    chunks: list[FloatArray] = []
    try:
        rc = int(stream_ptr.contents.get_schema(stream_ptr, ct.byref(schema_s)))
        if rc != 0:
            raise ValueError(_stream_error_msg(stream_ptr, "get_schema", rc))
        if schema_s.format not in _ARROW_1D_FORMATS:
            raise ValueError(
                f"Unsupported 1-D Arrow numeric format {schema_s.format!r}; "
                "expected float or integer column."
            )
        while True:
            chunk = api.array_t()
            rc = int(stream_ptr.contents.get_next(stream_ptr, ct.byref(chunk)))
            if rc != 0:
                if bool(chunk.release):
                    chunk.release(ct.byref(chunk))
                raise ValueError(_stream_error_msg(stream_ptr, "get_next", rc))
            if not bool(chunk.release):
                break
            try:
                chunk_len = int(chunk.length)
                if chunk_len < 0:
                    raise ValueError(f"Invalid negative ArrowArray length {chunk_len}.")
                chunk_off = int(chunk.offset)
                if chunk_off < 0:
                    raise ValueError(f"Invalid negative ArrowArray offset {chunk_off}.")
                if chunk_len > 0:
                    chunks.append(_decode_1d_chunk_copy(schema_s, chunk))
            finally:
                if bool(chunk.release):
                    chunk.release(ct.byref(chunk))
    finally:
        if bool(schema_s.release):
            schema_s.release(ct.byref(schema_s))
        if bool(stream_ptr.contents.release):
            stream_ptr.contents.release(stream_ptr)

    if not chunks:
        return np.empty(0, dtype=np.float64)
    if len(chunks) == 1:
        return chunks[0]
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float64)


class PolygonCoords(NamedTuple):
    """Polygon geometry with exterior ring and zero or more interior hole rings.

    Each ring is a C-contiguous `(N, 2)` float64 array (default `(lat, lon)` order).
    Directly accepted by `geodesic_polygon_area_perimeter` and `rhumb_polygon_area_perimeter`,
    which subtract interior hole areas from the exterior area and sum all ring perimeters.
    """

    exterior: FloatArray
    holes: tuple[FloatArray, ...] = ()


class GeoArrowGeometries:
    """Ragged geometry collection decoded from GeoArrow or WKB Arrow arrays/streams.

    Exposes flat C-contiguous `(M, 2)` `coords`, Arrow-style `int64` `offsets` per nesting
    level (outermost geometry level to innermost coordinate level), top-level `valid` mask,
    and optional parsed `crs` metadata from `ARROW:extension:metadata`.

    - `geom_type == "point"`: `offsets == ()`, `coords` has shape `(N, 2)`.
    - `geom_type in ("linestring", "multipoint")`: `offsets == (geom_offsets,)`.
    - `geom_type in ("polygon", "multilinestring")`: `offsets == (geom_offsets, ring_offsets)`.
    - `geom_type == "multipolygon"`: `offsets == (geom_offsets, poly_offsets, ring_offsets)`.
    - `geom_type == "mixed"`: heterogeneous WKB / GeometryCollection array accessed via
      `parts()` or indexing.
    """

    __slots__ = (
        "_coords",
        "_crs",
        "_geom_type",
        "_mixed_parts",
        "_offsets",
        "_valid",
    )

    def __init__(
        self,
        geom_type: str,
        coords: FloatArray,
        offsets: tuple[NDArray[np.int64], ...],
        valid: NDArray[np.bool_],
        *,
        crs: Any = None,
        mixed_parts: tuple[Any, ...] | None = None,
    ) -> None:
        c = np.array(coords, dtype=np.float64, order="C", copy=False)
        self._geom_type = geom_type
        self._coords = c
        self._offsets = offsets
        self._valid = np.asarray(valid, dtype=np.bool_)
        self._crs = crs
        self._mixed_parts = mixed_parts

    @property
    def geom_type(self) -> str:
        return self._geom_type

    @property
    def coords(self) -> FloatArray:
        return self._coords

    @property
    def offsets(self) -> tuple[NDArray[np.int64], ...]:
        return self._offsets

    @property
    def valid(self) -> NDArray[np.bool_]:
        return self._valid

    @property
    def crs(self) -> Any:
        return self._crs

    def __len__(self) -> int:
        return int(self._valid.shape[0])

    def __repr__(self) -> str:
        return (
            f"GeoArrowGeometries(geom_type={self._geom_type!r}, n={len(self)}, "
            f"n_coords={int(self._coords.shape[0])})"
        )

    def __getitem__(self, idx: int) -> Any:
        n = len(self)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"Geometry index {idx} out of range for length {n}.")
        if not bool(self._valid[idx]):
            return None
        if self._mixed_parts is not None:
            return self._mixed_parts[idx]
        gt = self._geom_type
        if gt == "point":
            return self._coords[idx].copy()
        if gt in ("linestring", "multipoint"):
            off0 = self._offsets[0]
            return self._coords[int(off0[idx]) : int(off0[idx + 1])].copy()
        if gt == "polygon":
            off0, off1 = self._offsets[0], self._offsets[1]
            r0, r1 = int(off0[idx]), int(off0[idx + 1])
            if r0 == r1:
                return PolygonCoords(np.empty((0, 2), dtype=np.float64), ())
            ext = self._coords[int(off1[r0]) : int(off1[r0 + 1])].copy()
            holes = tuple(
                self._coords[int(off1[r]) : int(off1[r + 1])].copy() for r in range(r0 + 1, r1)
            )
            return PolygonCoords(ext, holes)
        if gt == "multilinestring":
            off0, off1 = self._offsets[0], self._offsets[1]
            r0, r1 = int(off0[idx]), int(off0[idx + 1])
            return [self._coords[int(off1[r]) : int(off1[r + 1])].copy() for r in range(r0, r1)]
        if gt == "multipolygon":
            off0, off1, off2 = self._offsets[0], self._offsets[1], self._offsets[2]
            p0, p1 = int(off0[idx]), int(off0[idx + 1])
            polys: list[PolygonCoords] = []
            for p in range(p0, p1):
                r0, r1 = int(off1[p]), int(off1[p + 1])
                if r0 == r1:
                    polys.append(PolygonCoords(np.empty((0, 2), dtype=np.float64), ()))
                else:
                    ext = self._coords[int(off2[r0]) : int(off2[r0 + 1])].copy()
                    holes = tuple(
                        self._coords[int(off2[r]) : int(off2[r + 1])].copy()
                        for r in range(r0 + 1, r1)
                    )
                    polys.append(PolygonCoords(ext, holes))
            return polys
        raise ValueError(f"Unsupported GeoArrowGeometries geom_type {gt!r}.")

    def iter_parts(self) -> Iterator[Any]:
        """Yield each geometry part (`None` for null entries)."""
        for i in range(len(self)):
            yield self[i]

    def parts(self) -> list[Any]:
        """Materialize all `len(self)` geometry parts as a list."""
        return [self[i] for i in range(len(self))]


# ---------------------------------------------------------------------------
# WKB (ISO & EWKB) Decoder (zero dependencies: struct + NumPy)
# ---------------------------------------------------------------------------

_WKB_Z_FLAG: int = 0x80000000
_WKB_M_FLAG: int = 0x40000000
_WKB_SRID_FLAG: int = 0x20000000
_WKB_TYPE_MASK: int = 0x1FFFFFFF

_WKB_TYPE_NAMES: dict[int, str] = {
    1: "point",
    2: "linestring",
    3: "polygon",
    4: "multipoint",
    5: "multilinestring",
    6: "multipolygon",
    7: "geometrycollection",
}


def _wkb_read_header(buf: memoryview, pos: int) -> tuple[str, int, int, int]:
    """Read WKB/EWKB byte-order + type header, returning `(endian, base_type, dims, new_pos)`."""
    nbytes = len(buf)
    if pos + 5 > nbytes:
        raise ValueError(f"Truncated WKB header at byte offset {pos} (buffer length {nbytes}).")
    bo = buf[pos]
    if bo == 1:
        endian = "<"
    elif bo == 0:
        endian = ">"
    else:
        raise ValueError(f"Invalid WKB byte order flag {bo:#x} at offset {pos}; expected 0 or 1.")
    (raw_type,) = struct.unpack_from(endian + "I", buf, pos + 1)
    pos += 5
    has_srid = bool(raw_type & _WKB_SRID_FLAG)
    has_z = bool(raw_type & _WKB_Z_FLAG)
    has_m = bool(raw_type & _WKB_M_FLAG)
    t_low = raw_type & _WKB_TYPE_MASK
    iso_dim = t_low // 1000
    base_type = t_low % 1000
    if iso_dim == 1:
        has_z = True
    elif iso_dim == 2:
        has_m = True
    elif iso_dim == 3:
        has_z = True
        has_m = True
    elif iso_dim != 0:
        raise ValueError(f"Unsupported WKB geometry type code {raw_type:#x}.")
    if base_type not in _WKB_TYPE_NAMES:
        raise ValueError(f"Unsupported WKB geometry type {base_type} (raw={raw_type:#x}).")
    if has_srid:
        if pos + 4 > nbytes:
            raise ValueError(f"Truncated EWKB SRID at byte offset {pos} (buffer length {nbytes}).")
        pos += 4
    dims = 2 + int(has_z) + int(has_m)
    return endian, base_type, dims, pos


def _wkb_read_coords(
    buf: memoryview,
    pos: int,
    count: int,
    dims: int,
    endian: str,
    *,
    swap_to_latlon: bool,
) -> tuple[FloatArray, int]:
    """Read `count` coordinate tuples of `dims` f64s, dropping Z/M and returning `(count, 2)`."""
    if count < 0:
        raise ValueError(f"Invalid negative WKB coordinate count {count}.")
    need = count * dims * 8
    nbytes = len(buf)
    if pos + need > nbytes:
        raise ValueError(
            f"Truncated WKB coordinate block: need {need} bytes at offset {pos}, "
            f"buffer length is {nbytes}."
        )
    if count == 0:
        return np.empty((0, 2), dtype=np.float64), pos
    dt = np.dtype(endian + "f8")
    raw = np.frombuffer(buf, dtype=dt, count=count * dims, offset=pos).reshape((count, dims))
    out = np.empty((count, 2), dtype=np.float64)
    if swap_to_latlon:
        out[:, 0] = raw[:, 1]
        out[:, 1] = raw[:, 0]
    else:
        out[:, 0] = raw[:, 0]
        out[:, 1] = raw[:, 1]
    return out, pos + need


def _parse_wkb_at(
    buf: memoryview, pos: int, *, swap_to_latlon: bool, depth: int = 0
) -> tuple[str, Any, int]:
    """Parse one WKB/EWKB geometry starting at `pos`, returning `(geom_type, value, new_pos)`."""
    if depth > 32:
        raise ValueError("Exceeded maximum WKB nesting depth (32).")
    nbytes = len(buf)
    endian, base_type, dims, pos = _wkb_read_header(buf, pos)

    if base_type == 1:  # Point
        pts, pos = _wkb_read_coords(buf, pos, 1, dims, endian, swap_to_latlon=swap_to_latlon)
        return "point", pts[0].copy(), pos

    if base_type == 2:  # LineString
        if pos + 4 > nbytes:
            raise ValueError(f"Truncated WKB LineString point count at offset {pos}.")
        (n_pts,) = struct.unpack_from(endian + "I", buf, pos)
        pos += 4
        pts, pos = _wkb_read_coords(
            buf, pos, int(n_pts), dims, endian, swap_to_latlon=swap_to_latlon
        )
        return "linestring", pts, pos

    if base_type == 3:  # Polygon
        if pos + 4 > nbytes:
            raise ValueError(f"Truncated WKB Polygon ring count at offset {pos}.")
        (n_rings,) = struct.unpack_from(endian + "I", buf, pos)
        pos += 4
        if n_rings == 0:
            return "polygon", PolygonCoords(np.empty((0, 2), dtype=np.float64), ()), pos
        if pos + int(n_rings) * 4 > nbytes:
            raise ValueError(
                f"Truncated WKB Polygon: {n_rings} rings exceed buffer length {nbytes}."
            )
        rings: list[FloatArray] = []
        for _ in range(int(n_rings)):
            if pos + 4 > nbytes:
                raise ValueError(f"Truncated WKB Polygon ring point count at offset {pos}.")
            (n_pts,) = struct.unpack_from(endian + "I", buf, pos)
            pos += 4
            ring, pos = _wkb_read_coords(
                buf, pos, int(n_pts), dims, endian, swap_to_latlon=swap_to_latlon
            )
            rings.append(ring)
        return "polygon", PolygonCoords(rings[0], tuple(rings[1:])), pos

    if base_type == 4:  # MultiPoint
        if pos + 4 > nbytes:
            raise ValueError(f"Truncated WKB MultiPoint count at offset {pos}.")
        (n_geoms,) = struct.unpack_from(endian + "I", buf, pos)
        pos += 4
        if pos + int(n_geoms) * 21 > nbytes:
            raise ValueError(
                f"Truncated WKB MultiPoint: {n_geoms} points exceed buffer length {nbytes}."
            )
        if n_geoms == 0:
            return "multipoint", np.empty((0, 2), dtype=np.float64), pos
        out = np.empty((int(n_geoms), 2), dtype=np.float64)
        for i in range(int(n_geoms)):
            sub_t, sub_v, pos = _parse_wkb_at(
                buf, pos, swap_to_latlon=swap_to_latlon, depth=depth + 1
            )
            if sub_t != "point":
                raise ValueError(f"Expected Point inside WKB MultiPoint, got {sub_t!r}.")
            out[i, 0] = sub_v[0]
            out[i, 1] = sub_v[1]
        return "multipoint", out, pos

    if base_type == 5:  # MultiLineString
        if pos + 4 > nbytes:
            raise ValueError(f"Truncated WKB MultiLineString count at offset {pos}.")
        (n_geoms,) = struct.unpack_from(endian + "I", buf, pos)
        pos += 4
        if pos + int(n_geoms) * 9 > nbytes:
            raise ValueError(
                f"Truncated WKB MultiLineString: {n_geoms} lines exceed buffer length {nbytes}."
            )
        lines: list[FloatArray] = []
        for _ in range(int(n_geoms)):
            sub_t, sub_v, pos = _parse_wkb_at(
                buf, pos, swap_to_latlon=swap_to_latlon, depth=depth + 1
            )
            if sub_t != "linestring":
                raise ValueError(f"Expected LineString inside WKB MultiLineString, got {sub_t!r}.")
            lines.append(sub_v)
        return "multilinestring", lines, pos

    if base_type == 6:  # MultiPolygon
        if pos + 4 > nbytes:
            raise ValueError(f"Truncated WKB MultiPolygon count at offset {pos}.")
        (n_geoms,) = struct.unpack_from(endian + "I", buf, pos)
        pos += 4
        if pos + int(n_geoms) * 9 > nbytes:
            raise ValueError(
                f"Truncated WKB MultiPolygon: {n_geoms} polygons exceed buffer length {nbytes}."
            )
        polys: list[PolygonCoords] = []
        for _ in range(int(n_geoms)):
            sub_t, sub_v, pos = _parse_wkb_at(
                buf, pos, swap_to_latlon=swap_to_latlon, depth=depth + 1
            )
            if sub_t != "polygon":
                raise ValueError(f"Expected Polygon inside WKB MultiPolygon, got {sub_t!r}.")
            polys.append(sub_v)
        return "multipolygon", polys, pos

    # base_type == 7: GeometryCollection
    if pos + 4 > nbytes:
        raise ValueError(f"Truncated WKB GeometryCollection count at offset {pos}.")
    (n_geoms,) = struct.unpack_from(endian + "I", buf, pos)
    pos += 4
    if pos + int(n_geoms) * 5 > nbytes:
        raise ValueError(
            f"Truncated WKB GeometryCollection: {n_geoms} geometries exceed buffer length {nbytes}."
        )
    items: list[Any] = []
    for _ in range(int(n_geoms)):
        _, sub_v, pos = _parse_wkb_at(buf, pos, swap_to_latlon=swap_to_latlon, depth=depth + 1)
        items.append(sub_v)
    return "geometrycollection", items, pos


def _parse_wkb_geom(
    raw: bytes | bytearray | memoryview, *, swap_to_latlon: bool
) -> tuple[str, Any]:
    """Parse a single WKB/EWKB bytes buffer into `(geom_type, value)`."""
    mv = memoryview(raw)
    if mv.ndim != 1 or mv.itemsize != 1:
        mv = mv.cast("B")
    gtype, val, _ = _parse_wkb_at(mv, 0, swap_to_latlon=swap_to_latlon)
    return gtype, val


# ---------------------------------------------------------------------------
# Arrow Binary (`z`/`Z`) & Nested List (`+l`/`+L`) GeoArrow Decoders
# ---------------------------------------------------------------------------


def _read_arrow_offsets(
    buf_ptr: int | None,
    *,
    large: bool,
    offset: int,
    length: int,
    max_bound: int | None = None,
) -> NDArray[np.int64]:
    """Read and validate `length + 1` Arrow List (`int32`) or LargeList (`int64`) offsets."""
    if length < 0:
        raise ValueError(f"Invalid negative ArrowArray length {length}.")
    if offset < 0:
        raise ValueError(f"Invalid negative ArrowArray offset {offset}.")
    if length == 0:
        return np.zeros(1, dtype=np.int64)
    if not buf_ptr:
        raise ValueError("Arrow List/Binary array has a NULL offsets buffer for non-zero length.")
    ct = _get_arrow_c_api().ctypes_mod
    itemsize = 8 if large else 4
    dtype = np.dtype(np.int64 if large else np.int32)
    count = length + 1
    nbytes = count * itemsize
    raw = np.ctypeslib.as_array((ct.c_uint8 * nbytes).from_address(buf_ptr + offset * itemsize))
    offs = np.array(raw.view(dtype), dtype=np.int64, order="C", copy=True)
    if int(offs[0]) < 0 or bool(np.any(offs[1:] < offs[:-1])):
        raise ValueError("Invalid Arrow offsets buffer: negative or non-monotonic offsets.")
    if max_bound is not None and int(offs[-1]) > max_bound:
        raise ValueError(
            f"Arrow offsets out of bounds: max offset {int(offs[-1])} exceeds child length "
            f"{max_bound}."
        )
    return offs


def _decode_arrow_binary_chunk(schema: Any, arr: Any) -> list[bytes | None]:
    """Decode one Arrow Binary (`b'z'`) or LargeBinary (`b'Z'`) chunk into `list[bytes | None]`."""
    fmt = schema.format
    if fmt == b"z":
        large = False
    elif fmt == b"Z":
        large = True
    else:
        raise ValueError(
            f"Unsupported Arrow binary format {fmt!r}; expected 'z' (binary) or 'Z' (large_binary)."
        )
    n = int(arr.length)
    if n < 0:
        raise ValueError(f"Invalid negative ArrowArray length {n}.")
    p_off = int(arr.offset)
    if p_off < 0:
        raise ValueError(f"Invalid negative ArrowArray offset {p_off}.")
    if n == 0:
        return []
    if arr.n_buffers < 3 or not arr.buffers:
        raise ValueError(
            "Invalid Arrow Binary array: expected 3 buffers (validity, offsets, data)."
        )
    null_count = int(arr.null_count)
    if null_count == n:
        return [None] * n

    bmp_ptr = int(arr.buffers[0]) if arr.buffers[0] else 0
    off_ptr = int(arr.buffers[1]) if arr.buffers[1] else 0
    data_ptr = int(arr.buffers[2]) if arr.buffers[2] else 0

    offs = _read_arrow_offsets(off_ptr, large=large, offset=p_off, length=n)
    valid: NDArray[np.bool_] | None = None
    if null_count != 0 and bmp_ptr:
        valid = _decode_arrow_validity(bmp_ptr, p_off, n)

    start_b = int(offs[0])
    end_b = int(offs[-1])
    total_b = end_b - start_b
    if total_b > 0 and not data_ptr:
        raise ValueError("Arrow Binary array has a NULL data buffer for non-empty byte payload.")
    ct = _get_arrow_c_api().ctypes_mod
    payload = ct.string_at(data_ptr + start_b, total_b) if total_b > 0 else b""

    out: list[bytes | None] = []
    for i in range(n):
        if valid is not None and not bool(valid[i]):
            out.append(None)
        else:
            s0 = int(offs[i]) - start_b
            s1 = int(offs[i + 1]) - start_b
            out.append(payload[s0:s1])
    return out


def _pack_wkb_geometries(
    raw_items: list[bytes | None],
    *,
    swap_to_latlon: bool,
    crs: Any = None,
) -> GeoArrowGeometries:
    """Decode a list of optional WKB byte payloads into a `GeoArrowGeometries` container."""
    n = len(raw_items)
    valid = np.ones(n, dtype=np.bool_)
    parsed: list[tuple[str, Any] | None] = []
    seen_types: set[str] = set()
    for i, item in enumerate(raw_items):
        if item is None:
            valid[i] = False
            parsed.append(None)
        else:
            gt, val = _parse_wkb_geom(item, swap_to_latlon=swap_to_latlon)
            seen_types.add(gt)
            parsed.append((gt, val))

    if not seen_types:
        return GeoArrowGeometries(
            "point",
            np.full((n, 2), _NAN, dtype=np.float64),
            (),
            valid,
            crs=crs,
        )

    if len(seen_types) == 1:
        gt = next(iter(seen_types))
        if gt == "point":
            coords = np.full((n, 2), _NAN, dtype=np.float64)
            for i, p in enumerate(parsed):
                if p is not None:
                    coords[i, 0] = p[1][0]
                    coords[i, 1] = p[1][1]
            return GeoArrowGeometries("point", coords, (), valid, crs=crs)

        if gt in ("linestring", "multipoint"):
            offs0 = np.zeros(n + 1, dtype=np.int64)
            coord_chunks: list[FloatArray] = []
            cur = 0
            for i, p in enumerate(parsed):
                if p is not None:
                    arr = p[1]
                    coord_chunks.append(arr)
                    cur += int(arr.shape[0])
                offs0[i + 1] = cur
            coords = (
                np.ascontiguousarray(np.vstack(coord_chunks), dtype=np.float64)
                if coord_chunks
                else np.empty((0, 2), dtype=np.float64)
            )
            return GeoArrowGeometries(gt, coords, (offs0,), valid, crs=crs)

        if gt == "polygon":
            offs0 = np.zeros(n + 1, dtype=np.int64)
            ring_lens: list[int] = []
            coord_chunks = []
            r_cur = 0
            for i, p in enumerate(parsed):
                if p is not None:
                    poly: PolygonCoords = p[1]
                    if poly.exterior.shape[0] > 0 or poly.holes:
                        coord_chunks.append(poly.exterior)
                        ring_lens.append(int(poly.exterior.shape[0]))
                        r_cur += 1
                        for h in poly.holes:
                            coord_chunks.append(h)
                            ring_lens.append(int(h.shape[0]))
                            r_cur += 1
                offs0[i + 1] = r_cur
            offs1 = np.zeros(len(ring_lens) + 1, dtype=np.int64)
            if ring_lens:
                np.cumsum(ring_lens, out=offs1[1:])
            coords = (
                np.ascontiguousarray(np.vstack(coord_chunks), dtype=np.float64)
                if coord_chunks
                else np.empty((0, 2), dtype=np.float64)
            )
            return GeoArrowGeometries("polygon", coords, (offs0, offs1), valid, crs=crs)

        if gt == "multilinestring":
            offs0 = np.zeros(n + 1, dtype=np.int64)
            line_lens: list[int] = []
            coord_chunks = []
            l_cur = 0
            for i, p in enumerate(parsed):
                if p is not None:
                    for line in p[1]:
                        coord_chunks.append(line)
                        line_lens.append(int(line.shape[0]))
                        l_cur += 1
                offs0[i + 1] = l_cur
            offs1 = np.zeros(len(line_lens) + 1, dtype=np.int64)
            if line_lens:
                np.cumsum(line_lens, out=offs1[1:])
            coords = (
                np.ascontiguousarray(np.vstack(coord_chunks), dtype=np.float64)
                if coord_chunks
                else np.empty((0, 2), dtype=np.float64)
            )
            return GeoArrowGeometries("multilinestring", coords, (offs0, offs1), valid, crs=crs)

        if gt == "multipolygon":
            offs0 = np.zeros(n + 1, dtype=np.int64)
            poly_ring_counts: list[int] = []
            ring_lens = []
            coord_chunks = []
            p_cur = 0
            for i, p in enumerate(parsed):
                if p is not None:
                    for poly in p[1]:
                        rc = 0
                        if poly.exterior.shape[0] > 0 or poly.holes:
                            coord_chunks.append(poly.exterior)
                            ring_lens.append(int(poly.exterior.shape[0]))
                            rc += 1
                            for h in poly.holes:
                                coord_chunks.append(h)
                                ring_lens.append(int(h.shape[0]))
                                rc += 1
                        poly_ring_counts.append(rc)
                        p_cur += 1
                offs0[i + 1] = p_cur
            offs1 = np.zeros(len(poly_ring_counts) + 1, dtype=np.int64)
            if poly_ring_counts:
                np.cumsum(poly_ring_counts, out=offs1[1:])
            offs2 = np.zeros(len(ring_lens) + 1, dtype=np.int64)
            if ring_lens:
                np.cumsum(ring_lens, out=offs2[1:])
            coords = (
                np.ascontiguousarray(np.vstack(coord_chunks), dtype=np.float64)
                if coord_chunks
                else np.empty((0, 2), dtype=np.float64)
            )
            return GeoArrowGeometries("multipolygon", coords, (offs0, offs1, offs2), valid, crs=crs)

    mixed = tuple(None if p is None else p[1] for p in parsed)
    return GeoArrowGeometries(
        "mixed",
        np.empty((0, 2), dtype=np.float64),
        (),
        valid,
        crs=crs,
        mixed_parts=mixed,
    )


_GEOARROW_EXT_TO_TYPE: dict[str, str] = {
    "geoarrow.point": "point",
    "geoarrow.linestring": "linestring",
    "geoarrow.multipoint": "multipoint",
    "geoarrow.polygon": "polygon",
    "geoarrow.multilinestring": "multilinestring",
    "geoarrow.multipolygon": "multipolygon",
    "geoarrow.wkb": "wkb",
}

_DEPTH_TO_DEFAULT_TYPE: dict[int, str] = {
    0: "point",
    1: "linestring",
    2: "polygon",
    3: "multipolygon",
}


def _inspect_geoarrow_schema(schema: Any) -> tuple[str, int, Any]:
    """Validate a GeoArrow `ArrowSchema` and return `(geom_type, list_depth, crs)`.

    For WKB (`b'z'` / `b'Z'`), returns `('wkb', -1, crs)`.
    For native nested GeoArrow (`+l`/`+L` over `+w:2` or `+s`), returns `(geom_type, depth, crs)`.
    """
    ext_name, crs = _extract_geoarrow_ext_info(schema)
    fmt = schema.format
    if fmt in (b"z", b"Z"):
        return "wkb", -1, crs

    depth = 0
    cur = schema
    while cur.format in (b"+l", b"+L"):
        if depth >= 3:
            raise ValueError(
                "Unsupported GeoArrow List nesting depth > 3; expected point (0), "
                "linestring/multipoint (1), polygon/multilinestring (2), or multipolygon (3)."
            )
        if cur.n_children != 1 or not cur.children or not cur.children[0]:
            raise ValueError(f"Invalid Arrow List schema ({cur.format!r}): expected 1 child.")
        cur = cur.children[0].contents
        depth += 1

    # Leaf must be a point schema (+w:2 or +s)
    if cur.format not in (b"+w:2", b"+s"):
        raise ValueError(
            f"Unsupported GeoArrow leaf coordinate format {cur.format!r}; "
            "expected FixedSizeList<2> ('+w:2') or Struct<x, y> ('+s')."
        )
    _validate_point_schema(cur)

    inferred = _GEOARROW_EXT_TO_TYPE.get(ext_name or "")
    if inferred is None or inferred == "wkb":
        geom_type = _DEPTH_TO_DEFAULT_TYPE[depth]
    else:
        expected_depths = {
            "point": 0,
            "linestring": 1,
            "multipoint": 1,
            "polygon": 2,
            "multilinestring": 2,
            "multipolygon": 3,
        }
        if expected_depths[inferred] != depth:
            raise ValueError(
                f"GeoArrow extension {ext_name!r} expects nesting depth "
                f"{expected_depths[inferred]}, got {depth}."
            )
        geom_type = inferred
    return geom_type, depth, crs


def _decode_point_slice(
    schema: Any,
    arr: Any,
    start: int,
    count: int,
    *,
    swap_to_latlon: bool,
) -> FloatArray:
    """Decode `count` points starting at logical index `start` inside point `ArrowArray` `arr`."""
    n_arr = int(arr.length)
    if n_arr < 0:
        raise ValueError(f"Invalid negative ArrowArray length {n_arr}.")
    p_off = int(arr.offset)
    if p_off < 0:
        raise ValueError(f"Invalid negative ArrowArray offset {p_off}.")
    if start < 0 or count < 0 or start + count > n_arr:
        raise ValueError(
            f"GeoArrow point slice [{start}:{start + count}] out of bounds for length {n_arr}."
        )
    if count == 0:
        return np.empty((0, 2), dtype=np.float64)

    eff_off = p_off + start
    fmt = schema.format
    p_nulls = int(arr.null_count)
    p_bmp = int(arr.buffers[0]) if (arr.n_buffers >= 1 and arr.buffers and arr.buffers[0]) else 0
    if p_nulls == n_arr:
        return np.full((count, 2), _NAN, dtype=np.float64)

    if fmt == b"+w:2":
        if arr.n_children != 1 or not arr.children or not arr.children[0]:
            raise ValueError("Invalid FixedSizeList<2> ArrowArray: expected exactly 1 child.")
        c_schema = schema.children[0].contents
        c_dtype, c_itemsize = _ARROW_FLOAT_FORMATS[c_schema.format]
        c_arr = arr.children[0].contents
        c_len = int(c_arr.length)
        if c_len < 0:
            raise ValueError(f"Invalid negative GeoArrow child ArrowArray length {c_len}.")
        c_raw_off = int(c_arr.offset)
        if c_raw_off < 0:
            raise ValueError(f"Invalid negative GeoArrow child ArrowArray offset {c_raw_off}.")
        if c_arr.n_buffers < 2 or not c_arr.buffers:
            raise ValueError("Invalid GeoArrow FixedSizeList<2> child ArrowArray buffers.")
        if c_len < 2 * (eff_off + count):
            raise ValueError("GeoArrow FixedSizeList<2> child ArrowArray is shorter than required.")
        c_off = c_raw_off + 2 * eff_off
        c_nulls = int(c_arr.null_count)
        c_bmp = int(c_arr.buffers[0]) if c_arr.buffers[0] else 0
        if c_nulls == c_len:
            return np.full((count, 2), _NAN, dtype=np.float64)
        val_ptr = int(c_arr.buffers[1]) if c_arr.buffers[1] else 0
        flat = _read_arrow_numeric_buffer(val_ptr, c_dtype, c_itemsize, c_off, 2 * count)
        pts = flat.reshape((count, 2))
        if swap_to_latlon:
            out = np.empty((count, 2), dtype=np.float64)
            out[:, 0] = pts[:, 1]
            out[:, 1] = pts[:, 0]
        else:
            out = pts
        invalid: NDArray[np.bool_] | None = None
        if p_nulls != 0 and p_bmp:
            invalid = ~_decode_arrow_validity(p_bmp, eff_off, count)
        if c_nulls != 0 and c_bmp:
            c_valid = _decode_arrow_validity(c_bmp, c_off, 2 * count).reshape((count, 2))
            c_inv = ~(c_valid[:, 0] & c_valid[:, 1])
            invalid = c_inv if invalid is None else (invalid | c_inv)
        if invalid is not None and bool(invalid.any()):
            out[invalid, :] = _NAN
        return out

    # fmt == b"+s"
    if arr.n_children != 2 or not arr.children or not arr.children[0] or not arr.children[1]:
        raise ValueError("Invalid GeoArrow Struct ArrowArray: expected exactly 2 children.")
    dt0, sz0 = _ARROW_FLOAT_FORMATS[schema.children[0].contents.format]
    dt1, sz1 = _ARROW_FLOAT_FORMATS[schema.children[1].contents.format]
    c0 = arr.children[0].contents
    c1 = arr.children[1].contents
    c0_len, c1_len = int(c0.length), int(c1.length)
    if c0_len < 0 or c1_len < 0:
        raise ValueError(
            f"Invalid negative GeoArrow Struct child ArrowArray length ({c0_len}, {c1_len})."
        )
    c0_raw_off, c1_raw_off = int(c0.offset), int(c1.offset)
    if c0_raw_off < 0 or c1_raw_off < 0:
        raise ValueError(
            f"Invalid negative GeoArrow Struct child ArrowArray offset "
            f"({c0_raw_off}, {c1_raw_off})."
        )
    if c0.n_buffers < 2 or not c0.buffers or c1.n_buffers < 2 or not c1.buffers:
        raise ValueError("Invalid GeoArrow Struct child ArrowArray buffers.")
    if c0_len < eff_off + count or c1_len < eff_off + count:
        raise ValueError("GeoArrow Struct child ArrowArray is shorter than required.")
    c0_nulls, c1_nulls = int(c0.null_count), int(c1.null_count)
    if c0_nulls == c0_len or c1_nulls == c1_len:
        return np.full((count, 2), _NAN, dtype=np.float64)
    c0_off = c0_raw_off + eff_off
    c1_off = c1_raw_off + eff_off
    x_vals = _read_arrow_numeric_buffer(
        int(c0.buffers[1]) if c0.buffers[1] else 0, dt0, sz0, c0_off, count
    )
    y_vals = _read_arrow_numeric_buffer(
        int(c1.buffers[1]) if c1.buffers[1] else 0, dt1, sz1, c1_off, count
    )
    out = np.empty((count, 2), dtype=np.float64)
    if swap_to_latlon:
        out[:, 0] = y_vals
        out[:, 1] = x_vals
    else:
        out[:, 0] = x_vals
        out[:, 1] = y_vals
    invalid_s: NDArray[np.bool_] | None = None
    if p_nulls != 0 and p_bmp:
        invalid_s = ~_decode_arrow_validity(p_bmp, eff_off, count)
    c0_bmp = int(c0.buffers[0]) if c0.buffers[0] else 0
    if c0_nulls != 0 and c0_bmp:
        inv0 = ~_decode_arrow_validity(c0_bmp, c0_off, count)
        invalid_s = inv0 if invalid_s is None else (invalid_s | inv0)
    c1_bmp = int(c1.buffers[0]) if c1.buffers[0] else 0
    if c1_nulls != 0 and c1_bmp:
        inv1 = ~_decode_arrow_validity(c1_bmp, c1_off, count)
        invalid_s = inv1 if invalid_s is None else (invalid_s | inv1)
    if invalid_s is not None and bool(invalid_s.any()):
        out[invalid_s, :] = _NAN
    return out


def _decode_nested_geoarrow_chunk(
    schema: Any,
    arr: Any,
    depth: int,
    *,
    swap_to_latlon: bool,
) -> tuple[FloatArray, tuple[NDArray[np.int64], ...], NDArray[np.bool_]]:
    """Decode one native GeoArrow chunk (depth 0..3) into `(coords, offsets, valid)`."""
    n = int(arr.length)
    if n < 0:
        raise ValueError(f"Invalid negative ArrowArray length {n}.")
    p_off = int(arr.offset)
    if p_off < 0:
        raise ValueError(f"Invalid negative ArrowArray offset {p_off}.")

    if n == 0:
        empty_offs = tuple(np.zeros(1, dtype=np.int64) for _ in range(depth))
        return np.empty((0, 2), dtype=np.float64), empty_offs, np.empty(0, dtype=np.bool_)

    p_nulls = int(arr.null_count)
    p_bmp = int(arr.buffers[0]) if (arr.n_buffers >= 1 and arr.buffers and arr.buffers[0]) else 0
    if p_nulls == n:
        valid = np.zeros(n, dtype=np.bool_)
    elif p_nulls != 0 and p_bmp:
        valid = _decode_arrow_validity(p_bmp, p_off, n)
    else:
        valid = np.ones(n, dtype=np.bool_)

    if depth == 0:
        coords = _decode_point_chunk(schema, arr, swap_to_latlon=swap_to_latlon)
        return coords, (), valid

    offsets_list: list[NDArray[np.int64]] = []
    cur_schema = schema
    cur_arr = arr
    cur_start = 0
    cur_count = n
    for _ in range(depth):
        large = cur_schema.format == b"+L"
        if cur_arr.n_buffers < 2 or not cur_arr.buffers:
            raise ValueError("Invalid Arrow List array: expected at least 2 buffers.")
        if cur_arr.n_children != 1 or not cur_arr.children or not cur_arr.children[0]:
            raise ValueError("Invalid Arrow List array: expected exactly 1 child.")
        arr_len = int(cur_arr.length)
        if arr_len < 0:
            raise ValueError(f"Invalid negative Arrow List length {arr_len}.")
        arr_off = int(cur_arr.offset)
        if arr_off < 0:
            raise ValueError(f"Invalid negative Arrow List offset {arr_off}.")
        if cur_start + cur_count > arr_len:
            raise ValueError(
                f"Arrow List slice [{cur_start}:{cur_start + cur_count}] exceeds length {arr_len}."
            )
        child_arr = cur_arr.children[0].contents
        child_len = int(child_arr.length)
        if child_len < 0:
            raise ValueError(f"Invalid negative Arrow List child length {child_len}.")
        off_ptr = int(cur_arr.buffers[1]) if cur_arr.buffers[1] else 0
        raw_offs = _read_arrow_offsets(
            off_ptr,
            large=large,
            offset=arr_off + cur_start,
            length=cur_count,
            max_bound=child_len,
        )
        base = int(raw_offs[0])
        rel_offs = raw_offs - base
        offsets_list.append(rel_offs)
        cur_start = base
        cur_count = int(rel_offs[-1])
        cur_schema = cur_schema.children[0].contents
        cur_arr = child_arr

    coords = _decode_point_slice(
        cur_schema, cur_arr, cur_start, cur_count, swap_to_latlon=swap_to_latlon
    )
    return coords, tuple(offsets_list), valid


def _concat_geoarrow_chunks(
    geom_type: str,
    depth: int,
    chunks: list[tuple[FloatArray, tuple[NDArray[np.int64], ...], NDArray[np.bool_]]],
    *,
    crs: Any,
) -> GeoArrowGeometries:
    """Concatenate decoded GeoArrow chunks (shifting list offsets by running totals)."""
    if not chunks:
        empty_offs = tuple(np.zeros(1, dtype=np.int64) for _ in range(depth))
        return GeoArrowGeometries(
            geom_type,
            np.empty((0, 2), dtype=np.float64),
            empty_offs,
            np.empty(0, dtype=np.bool_),
            crs=crs,
        )
    if len(chunks) == 1:
        c0, o0, v0 = chunks[0]
        return GeoArrowGeometries(geom_type, c0, o0, v0, crs=crs)

    coords = np.ascontiguousarray(np.vstack([c for c, _, _ in chunks]), dtype=np.float64)
    valid = np.concatenate([v for _, _, v in chunks])
    if depth == 0:
        return GeoArrowGeometries(geom_type, coords, (), valid, crs=crs)

    merged_offs: list[NDArray[np.int64]] = []
    for lvl in range(depth):
        parts: list[NDArray[np.int64]] = [np.zeros(1, dtype=np.int64)]
        running = 0
        for _, o_tup, _ in chunks:
            o_lvl = o_tup[lvl]
            if o_lvl.shape[0] > 1:
                parts.append(o_lvl[1:] + running)
                running += int(o_lvl[-1])
        merged_offs.append(np.concatenate(parts))
    return GeoArrowGeometries(geom_type, coords, tuple(merged_offs), valid, crs=crs)


class GeoArrowPointArray:
    """Lightweight immutable `geoarrow.point` exporter implementing the Arrow PyCapsule Interface.

    Exports interleaved `FixedSizeList<2, float64>` (`+w:2`, child `xy: g`) coordinates
    in standard GIS `[lon, lat]` order with `ARROW:extension:name = "geoarrow.point"`
    and `ARROW:extension:metadata` (JSON `{}` or `{"crs": ...}`) schema metadata. Rows
    containing `NaN` in either coordinate are encoded as Arrow nulls via an LSB-first
    validity bitmap. Compatible directly with `pyarrow.array(...)`, `polars.Series(...)`,
    `geoarrow`, `arro3`, `dromic.from_lonlat(...)`, and `dromic.from_geoarrow(...)` with
    zero external dependencies.
    """

    __slots__ = ("__weakref__", "_coords_lonlat", "_crs")

    def __init__(
        self, coords_lonlat: FloatArray, *, crs: str | Mapping[str, Any] | None = None
    ) -> None:
        buf = np.array(coords_lonlat, dtype=np.float64, order="C", copy=True)
        buf.setflags(write=False)
        self._coords_lonlat = buf
        self._crs: Any = _validate_and_normalize_crs(crs)

    @property
    def crs(self) -> Any:
        """Optional CRS string or PROJJSON dict attached to the GeoArrow extension metadata."""
        return self._crs

    def __len__(self) -> int:
        return int(self._coords_lonlat.shape[0])

    def __repr__(self) -> str:
        if self._crs is None:
            return f"GeoArrowPointArray(n={len(self)})"
        return f"GeoArrowPointArray(n={len(self)}, crs={self._crs!r})"

    def __arrow_c_schema__(self) -> Any:
        """Export the `geoarrow.point` Arrow C schema as an `arrow_schema` PyCapsule."""
        return _export_geoarrow_point_schema(self._crs)

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        """Export `(arrow_schema, arrow_array)` PyCapsules for `geoarrow.point` (`+w:2`, `f64`)."""
        if requested_schema is not None:
            req_ptr = _capsule_to_schema_ptr(requested_schema)
            req = req_ptr.contents
            if (
                req.format != _GEOARROW_FMT_FSL2
                or req.n_children != 1
                or not req.children
                or not req.children[0]
                or req.children[0].contents.format != _GEOARROW_FMT_F64
            ):
                raise NotImplementedError(
                    "to_geoarrow only exports geoarrow.point FixedSizeList<2, float64>."
                )
        return (
            _export_geoarrow_point_schema(self._crs),
            _export_geoarrow_point_array(self._coords_lonlat),
        )


_GeoArrowPointArray = GeoArrowPointArray


# ---------------------------------------------------------------------------
# Coordinate-Order Validation, __geo_interface__, and Swapping Helpers
# ---------------------------------------------------------------------------


def _is_foreign_xp(x: Any) -> bool:
    """True for non-NumPy Array API tensors (JAX, PyTorch, CuPy, Dask, array-api-strict)."""
    return (
        not isinstance(x, (_NDARRAY, _SCALAR_TYPES, list, tuple))
        and hasattr(x, "__array_namespace__")
        and not isinstance(x, np.ma.MaskedArray)
    )


def _validate_coord_order(order: Any) -> CoordOrder:
    """Validate `order` parameter for `(N, 2)` coordinate matrix APIs."""
    if order == "latlon":
        return "latlon"
    if order == "lonlat":
        return "lonlat"
    raise ValueError(f"Unsupported coordinate order {order!r}; expected 'latlon' or 'lonlat'.")


def _coords_seq_to_lonlat_2d(raw: Any, geom_type: str) -> FloatArray:
    """Extract an `(N, 2)` float64 `(lon, lat)` array from a GeoJSON coordinate sequence/ndarray."""
    if raw is None:
        return np.empty((0, 2), dtype=np.float64)
    if isinstance(raw, _NDARRAY):
        if raw.size == 0 and raw.ndim in (1, 2) and (raw.ndim == 1 or raw.shape[1] >= 2):
            return np.empty((0, 2), dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] < 2:
            raise ValueError(f"Invalid coordinates for __geo_interface__ {geom_type!r}.")
        return np.array(raw[:, :2], dtype=np.float64, order="C", copy=True)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"Invalid coordinates for __geo_interface__ {geom_type!r}.")
    n = len(raw)
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)
    out = np.empty((n, 2), dtype=np.float64)
    for i, pt in enumerate(raw):
        if isinstance(pt, _NDARRAY):
            if pt.ndim != 1 or pt.shape[0] < 2:
                raise ValueError(
                    f"Each coordinate in __geo_interface__ {geom_type!r} "
                    "must have at least 2 values."
                )
            out[i, 0] = float(pt[0])
            out[i, 1] = float(pt[1])
            continue
        if not isinstance(pt, Sequence) or isinstance(pt, (str, bytes)) or len(pt) < 2:
            raise ValueError(
                f"Each coordinate in __geo_interface__ {geom_type!r} must have at least 2 values."
            )
        out[i, 0] = float(pt[0])
        out[i, 1] = float(pt[1])
    return out


def _extract_geo_interface_lonlat(obj: Any) -> FloatArray | None:
    """Extract C-contiguous `(lon, lat)` float64 coords from `__geo_interface__`, or `None`."""
    if isinstance(obj, (_NDARRAY, list, tuple)):
        return None
    gi = getattr(obj, "__geo_interface__", None)
    if gi is None:
        if isinstance(obj, Mapping) and "type" in obj:
            gi = obj
        else:
            return None
    if not isinstance(gi, Mapping):
        raise ValueError("__geo_interface__ must be a mapping.")

    gtype = gi.get("type")
    if gtype == "Feature":
        geom = gi.get("geometry")
        if not isinstance(geom, Mapping):
            raise ValueError("__geo_interface__ 'Feature' must contain a geometry mapping.")
        gi = geom
        gtype = gi.get("type")

    if gtype == "Point":
        raw = gi.get("coordinates")
        if raw is None:
            return np.empty((0, 2), dtype=np.float64)
        if isinstance(raw, _NDARRAY):
            if raw.size == 0:
                return np.empty((0, 2), dtype=np.float64)
            if raw.ndim != 1 or raw.shape[0] < 2:
                raise ValueError("Invalid coordinates for __geo_interface__ 'Point'.")
            return np.array([float(raw[0]), float(raw[1])], dtype=np.float64)
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            if len(raw) == 0:
                return np.empty((0, 2), dtype=np.float64)
            if len(raw) < 2:
                raise ValueError("Invalid coordinates for __geo_interface__ 'Point'.")
            return np.array([float(raw[0]), float(raw[1])], dtype=np.float64)
        raise ValueError("Invalid coordinates for __geo_interface__ 'Point'.")

    if gtype in ("MultiPoint", "LineString"):
        return _coords_seq_to_lonlat_2d(gi.get("coordinates"), str(gtype))

    if gtype == "Polygon":
        rings = gi.get("coordinates")
        if rings is None:
            return np.empty((0, 2), dtype=np.float64)
        if isinstance(rings, _NDARRAY):
            if rings.size == 0:
                return np.empty((0, 2), dtype=np.float64)
            if rings.ndim < 2:
                raise ValueError("Invalid coordinates for __geo_interface__ 'Polygon'.")
            return _coords_seq_to_lonlat_2d(rings[0], "Polygon")
        if isinstance(rings, Sequence) and not isinstance(rings, (str, bytes)):
            if len(rings) == 0:
                return np.empty((0, 2), dtype=np.float64)
            return _coords_seq_to_lonlat_2d(rings[0], "Polygon")
        raise ValueError("Invalid coordinates for __geo_interface__ 'Polygon'.")

    raise ValueError(
        f"Unsupported __geo_interface__ geometry type {gtype!r}; "
        "expected 'Point', 'MultiPoint', 'LineString', 'Polygon', or 'Feature'."
    )


def _swap_last_axis(coords: Any) -> Any:
    """Swap the trailing axis of a `(..., 2)` array/tensor without mutating the input."""
    if isinstance(coords, np.ma.MaskedArray):
        if coords.ndim < 1 or coords.shape[-1] != 2:
            raise ValueError(f"coords must have shape (..., 2), got {coords.shape}.")
        return coords[..., ::-1].copy()

    if _is_foreign_xp(coords):
        if coords.ndim < 1 or coords.shape[-1] != 2:
            raise ValueError(f"coords must have shape (..., 2), got {coords.shape}.")
        xp = coords.__array_namespace__()
        return xp.stack((coords[..., 1], coords[..., 0]), axis=-1)

    if isinstance(coords, _NDARRAY):
        if coords.ndim < 1 or coords.shape[-1] != 2:
            raise ValueError(f"coords must have shape (..., 2), got {coords.shape}.")
        return np.array(coords[..., ::-1], order="C", copy=True)

    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 2:
        raise ValueError(f"coords must have shape (..., 2), got {arr.shape}.")
    return np.array(arr[..., ::-1], order="C", copy=True)


def _swap_xp_2d(pts: Any, name: str) -> Any:
    """Swap `(N, 2)` columns for `order='lonlat'` matrix dispatch (preserving MaskedArray/XP)."""
    if isinstance(pts, np.ma.MaskedArray):
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"{name} must have shape (N, 2) of (lon, lat) pairs, got {pts.shape}.")
        return pts[:, ::-1].copy()
    if _is_foreign_xp(pts):
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"{name} must have shape (N, 2) of (lon, lat) pairs, got {pts.shape}.")
        xp = pts.__array_namespace__()
        return xp.stack((pts[:, 1], pts[:, 0]), axis=1)
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2) of (lon, lat) pairs, got {arr.shape}.")
    return np.array(arr[:, ::-1], order="C", copy=True)


# ---------------------------------------------------------------------------
# Public Interop API
# ---------------------------------------------------------------------------


@overload
def from_lonlat(coords: np.ma.MaskedArray[Any, Any]) -> np.ma.MaskedArray[Any, Any]: ...


@overload
def from_lonlat(coords: NDArray[_ScalarT]) -> NDArray[_ScalarT]: ...


@overload
def from_lonlat(coords: Any) -> Any: ...


def from_lonlat(coords: Any) -> Any:
    """Convert `(..., 2)` `(lon, lat)` coords, GeoArrow, or `__geo_interface__` to `(lat, lon)`.

    Accepts NumPy arrays (preserving dtype), `MaskedArray` (preserving masks), Python Array API
    tensors (`__array_namespace__`), objects exposing the Apache Arrow C Data / Stream Interface
    (`__arrow_c_array__` / `__arrow_c_stream__` for GeoArrow `FixedSizeList<2, f64|f32>` or
    `Struct<x, y>` point arrays, mapping null rows/coordinates to `(NaN, NaN)`), Python sequences
    of shape `(..., 2)`, or any geometry object exposing `__geo_interface__` (`Point`,
    `MultiPoint`, `LineString`, `Polygon` exterior ring, or `Feature`; empty geometries including
    empty `Point` return shape `(0, 2)`) with zero external dependencies. Always returns a fresh
    writeable copy without mutating `coords`.

    Examples
    --------
    >>> import dromic
    >>> dromic.from_lonlat([-76.29, 36.85]).tolist()
    [36.85, -76.29]
    >>> dromic.from_lonlat([[-76.29, 36.85], [-5.53, 50.11]]).tolist()
    [[36.85, -76.29], [50.11, -5.53]]
    """
    if not isinstance(coords, (_NDARRAY, list, tuple)):
        arrow_arr = _extract_arrow_points(coords, swap_to_latlon=True)
        if arrow_arr is not None:
            return arrow_arr
        gi_arr = _extract_geo_interface_lonlat(coords)
        if gi_arr is not None:
            return np.array(gi_arr[..., ::-1], order="C", copy=True)
    return _swap_last_axis(coords)


@overload
def to_lonlat(coords: np.ma.MaskedArray[Any, Any]) -> np.ma.MaskedArray[Any, Any]: ...


@overload
def to_lonlat(coords: NDArray[_ScalarT]) -> NDArray[_ScalarT]: ...


@overload
def to_lonlat(coords: Any) -> Any: ...


def to_lonlat(coords: Any) -> Any:
    """Convert `(..., 2)` `(lat, lon)` coordinates to GIS `(lon, lat)` order.

    Accepts NumPy arrays (preserving dtype), `MaskedArray` (preserving masks), Python Array API
    tensors (`__array_namespace__`), GeoArrow point arrays/streams (`__arrow_c_array__` /
    `__arrow_c_stream__`, extracted directly in `(lon, lat)` order with nulls -> `NaN`), Python
    sequences of shape `(..., 2)`, or any geometry object exposing `__geo_interface__` (whose
    GeoJSON coordinates are extracted directly in `(lon, lat)` order; empty geometries return
    shape `(0, 2)`). Always returns a fresh writeable copy without mutating `coords`.

    Examples
    --------
    >>> import dromic
    >>> dromic.to_lonlat([36.85, -76.29]).tolist()
    [-76.29, 36.85]
    >>> dromic.to_lonlat([[36.85, -76.29], [50.11, -5.53]]).tolist()
    [[-76.29, 36.85], [-5.53, 50.11]]
    """
    if not isinstance(coords, (_NDARRAY, list, tuple)):
        arrow_arr = _extract_arrow_points(coords, swap_to_latlon=False)
        if arrow_arr is not None:
            return arrow_arr
        gi_arr = _extract_geo_interface_lonlat(coords)
        if gi_arr is not None:
            return gi_arr
    return _swap_last_axis(coords)


def to_geoarrow(
    coords: Any,
    *,
    order: CoordOrder = "latlon",
    crs: str | Mapping[str, Any] | None = None,
) -> GeoArrowPointArray:
    """Export `(N, 2)` coordinates as a zero-dependency `geoarrow.point` Arrow C array wrapper.

    Returns an immutable object implementing `__arrow_c_array__` and `__arrow_c_schema__`
    for interleaved `FixedSizeList<2, float64>` (`+w:2`, child `xy: g`) points in standard
    GIS `[lon, lat]` order with `ARROW:extension:name = "geoarrow.point"` schema metadata.
    Rows containing `NaN` in either coordinate are exported with an Arrow validity bitmap
    marking those rows null.

    Parameters
    ----------
    coords : array_like, `__geo_interface__`, or GeoArrow object
        Input coordinates of shape `(N, 2)` (or a single 1-D `(2,)` point, promoted to `(1, 2)`).
        When `coords` exposes `__arrow_c_array__` / `__arrow_c_stream__` or `__geo_interface__`,
        coordinates are extracted directly in GIS `(lon, lat)` order regardless of `order`.
    order : {'latlon', 'lonlat'}, default 'latlon'
        Coordinate order of raw array/sequence inputs (`'latlon'` swaps to GIS `[lon, lat]`;
        `'lonlat'` preserves `[lon, lat]`).
    crs : str, Mapping, or None, default None
        Optional CRS identifier (e.g. `'EPSG:4326'`, `'OGC:CRS84'`, WKT2 string) or PROJJSON
        mapping encoded into `ARROW:extension:metadata` as `{"crs": ...}`.

    Returns
    -------
    GeoArrowPointArray
        Immutable Arrow PyCapsule exporter consumable by `pyarrow.array(...)`,
        `polars.Series(...)`, `geoarrow`, `arro3`, `dromic.from_lonlat(...)`, or
        `dromic.from_geoarrow(...)`.

    Examples
    --------
    >>> from dromic._interop import from_lonlat, to_geoarrow
    >>> ga = to_geoarrow([[36.85, -76.29], [50.11, -5.53]])
    >>> from_lonlat(ga).tolist()
    [[36.85, -76.29], [50.11, -5.53]]
    """
    validated_order = _validate_coord_order(order)
    norm_crs = _validate_and_normalize_crs(crs)
    lonlat: FloatArray
    if not isinstance(coords, (_NDARRAY, list, tuple)):
        arrow_arr = _extract_arrow_points(coords, swap_to_latlon=False)
        if arrow_arr is not None:
            lonlat = arrow_arr
        else:
            gi_arr = _extract_geo_interface_lonlat(coords)
            if gi_arr is not None:
                lonlat = gi_arr.reshape((1, 2)) if gi_arr.ndim == 1 else gi_arr
            else:
                lonlat = _coerce_coords_to_lonlat_2d(coords, validated_order)
    else:
        lonlat = _coerce_coords_to_lonlat_2d(coords, validated_order)
    return GeoArrowPointArray(lonlat, crs=norm_crs)


def from_geoarrow(obj: Any, *, order: CoordOrder = "latlon") -> GeoArrowGeometries:
    """Decode a GeoArrow array or stream (`__arrow_c_array__` / `__arrow_c_stream__`).

    Supports native GeoArrow geometries (`geoarrow.point`, `geoarrow.linestring`,
    `geoarrow.multipoint`, `geoarrow.polygon`, `geoarrow.multilinestring`,
    `geoarrow.multipolygon`) over both interleaved `FixedSizeList<2>` (`+w:2`) and
    separated `Struct<x, y>` (`+s`) coordinates with 32-bit `List` (`+l`) or 64-bit
    `LargeList` (`+L`) offsets, as well as `geoarrow.wkb` (`binary` / `large_binary`,
    GeoPandas' default `to_arrow()` format).

    Parameters
    ----------
    obj : object
        Object exposing `__arrow_c_array__` or `__arrow_c_stream__`.
    order : {'latlon', 'lonlat'}, default 'latlon'
        Coordinate order of the returned `coords` array (`'latlon'` swaps GIS `(lon, lat)`
        to `dromic`'s canonical `(lat, lon)`; `'lonlat'` preserves `(lon, lat)`).

    Returns
    -------
    GeoArrowGeometries
        Ragged geometry container with `geom_type`, `coords`, `offsets`, `valid`, `crs`,
        and `.parts()` / indexing helpers directly usable by polyline and polygon APIs.
    """
    ord_v = _validate_coord_order(order)
    swap = ord_v == "latlon"
    has_arr = hasattr(obj, "__arrow_c_array__")
    has_stream = hasattr(obj, "__arrow_c_stream__")
    if not (has_arr or has_stream):
        raise TypeError(
            f"from_geoarrow expected an object exposing __arrow_c_array__ or __arrow_c_stream__, "
            f"got {type(obj).__name__}."
        )

    api = _get_arrow_c_api()
    ct = api.ctypes_mod

    if has_arr:
        schema_cap, array_cap = obj.__arrow_c_array__()
        schema_ptr = _capsule_to_schema_ptr(schema_cap)
        array_ptr = _capsule_to_array_ptr(array_cap)
        try:
            geom_type, depth, crs = _inspect_geoarrow_schema(schema_ptr.contents)
            if depth == -1:
                raw_items = _decode_arrow_binary_chunk(schema_ptr.contents, array_ptr.contents)
                return _pack_wkb_geometries(raw_items, swap_to_latlon=swap, crs=crs)
            c0, o0, v0 = _decode_nested_geoarrow_chunk(
                schema_ptr.contents, array_ptr.contents, depth, swap_to_latlon=swap
            )
            return GeoArrowGeometries(geom_type, c0, o0, v0, crs=crs)
        finally:
            if bool(array_ptr.contents.release):
                array_ptr.contents.release(array_ptr)
            if bool(schema_ptr.contents.release):
                schema_ptr.contents.release(schema_ptr)

    stream_cap = obj.__arrow_c_stream__()
    stream_ptr = _capsule_to_stream_ptr(stream_cap)
    schema = api.schema_t()
    nested_chunks: list[tuple[FloatArray, tuple[NDArray[np.int64], ...], NDArray[np.bool_]]] = []
    wkb_items: list[bytes | None] = []
    try:
        rc = int(stream_ptr.contents.get_schema(stream_ptr, ct.byref(schema)))
        if rc != 0:
            raise ValueError(_stream_error_msg(stream_ptr, "get_schema", rc))
        geom_type, depth, crs = _inspect_geoarrow_schema(schema)
        while True:
            chunk = api.array_t()
            rc = int(stream_ptr.contents.get_next(stream_ptr, ct.byref(chunk)))
            if rc != 0:
                if bool(chunk.release):
                    chunk.release(ct.byref(chunk))
                raise ValueError(_stream_error_msg(stream_ptr, "get_next", rc))
            if not bool(chunk.release):
                break
            try:
                chunk_len = int(chunk.length)
                if chunk_len < 0:
                    raise ValueError(f"Invalid negative ArrowArray length {chunk_len}.")
                chunk_off = int(chunk.offset)
                if chunk_off < 0:
                    raise ValueError(f"Invalid negative ArrowArray offset {chunk_off}.")
                if chunk_len > 0:
                    if depth == -1:
                        wkb_items.extend(_decode_arrow_binary_chunk(schema, chunk))
                    else:
                        nested_chunks.append(
                            _decode_nested_geoarrow_chunk(schema, chunk, depth, swap_to_latlon=swap)
                        )
            finally:
                if bool(chunk.release):
                    chunk.release(ct.byref(chunk))
    finally:
        if bool(schema.release):
            schema.release(ct.byref(schema))
        if bool(stream_ptr.contents.release):
            stream_ptr.contents.release(stream_ptr)

    if depth == -1:
        return _pack_wkb_geometries(wkb_items, swap_to_latlon=swap, crs=crs)
    return _concat_geoarrow_chunks(geom_type, depth, nested_chunks, crs=crs)


def from_wkb(data: Any, *, order: CoordOrder = "latlon") -> Any:
    """Decode ISO WKB or PostGIS EWKB geometries (raw bytes, sequences, or `geoarrow.wkb` Arrow).

    Supports little- and big-endian encodings, ISO Z/M/ZM type codes (`+1000`/`+2000`/`+3000`),
    PostGIS EWKB Z/M/SRID flags (dropping Z/M and tolerating SRID), and all standard geometry
    types (`Point`, `LineString`, `Polygon`, `MultiPoint`, `MultiLineString`, `MultiPolygon`,
    `GeometryCollection`).

    Parameters
    ----------
    data : bytes, bytearray, memoryview, Sequence[bytes | None], or GeoArrow WKB object
        Single WKB buffer, sequence of WKB buffers (with `None` for nulls), or an Arrow
        `geoarrow.wkb` binary/large-binary object exposing `__arrow_c_array__`/`__arrow_c_stream__`.
    order : {'latlon', 'lonlat'}, default 'latlon'
        Coordinate order of returned arrays (`'latlon'` swaps WKB `(x, y)` to `(lat, lon)`).

    Returns
    -------
    FloatArray, PolygonCoords, list, or GeoArrowGeometries
        - Single `bytes`/`bytearray`/`memoryview`: `(2,)` array for `Point`, `(N, 2)` array for
          `LineString`/`MultiPoint`, `PolygonCoords(exterior, holes)` for `Polygon`,
          `list[FloatArray]` for `MultiLineString`, `list[PolygonCoords]` for `MultiPolygon`,
          or `list` for `GeometryCollection`.
        - Arrow `geoarrow.wkb` array/stream: `GeoArrowGeometries`.
        - Sequence of WKB buffers: `list` of decoded geometries (`None` for `None` entries).
    """
    ord_v = _validate_coord_order(order)
    swap = ord_v == "latlon"
    if isinstance(data, (bytes, bytearray, memoryview)):
        _, val = _parse_wkb_geom(data, swap_to_latlon=swap)
        return val
    if not isinstance(data, (_NDARRAY, list, tuple, Mapping)) and (
        hasattr(data, "__arrow_c_array__") or hasattr(data, "__arrow_c_stream__")
    ):
        return from_geoarrow(data, order=ord_v)
    if isinstance(data, Sequence) and not isinstance(data, str):
        out: list[Any] = []
        for item in data:
            if item is None:
                out.append(None)
            elif isinstance(item, (bytes, bytearray, memoryview)):
                _, val = _parse_wkb_geom(item, swap_to_latlon=swap)
                out.append(val)
            else:
                raise TypeError(
                    f"from_wkb sequence elements must be bytes-like or None, got "
                    f"{type(item).__name__}."
                )
        return out
    raise TypeError(
        f"from_wkb expected bytes-like, sequence of bytes-like, or GeoArrow WKB object; "
        f"got {type(data).__name__}."
    )


def _extract_geo_interface_obj(gi: Mapping[str, Any], *, swap: bool, depth: int = 0) -> Any:
    """Recursively decode a GeoJSON / `__geo_interface__` mapping (hole- & multi-part aware)."""
    if depth > 32:
        raise ValueError("Exceeded maximum __geo_interface__ nesting depth (32).")
    gtype = gi.get("type")

    if gtype == "Feature":
        geom = gi.get("geometry")
        if geom is None:
            return None
        if not isinstance(geom, Mapping):
            raise ValueError("__geo_interface__ 'Feature' must contain a geometry mapping or None.")
        return _extract_geo_interface_obj(geom, swap=swap, depth=depth + 1)

    if gtype == "FeatureCollection":
        feats = gi.get("features")
        if feats is None:
            return []
        if not isinstance(feats, Sequence) or isinstance(feats, (str, bytes)):
            raise ValueError("__geo_interface__ 'FeatureCollection' must have a 'features' list.")
        out_fc: list[Any] = []
        for feat in feats:
            if not isinstance(feat, Mapping):
                raise ValueError("Each item in 'FeatureCollection' features must be a mapping.")
            out_fc.append(_extract_geo_interface_obj(feat, swap=swap, depth=depth + 1))
        return out_fc

    if gtype == "GeometryCollection":
        geoms = gi.get("geometries")
        if geoms is None:
            return []
        if not isinstance(geoms, Sequence) or isinstance(geoms, (str, bytes)):
            raise ValueError(
                "__geo_interface__ 'GeometryCollection' must have a 'geometries' list."
            )
        out_gc: list[Any] = []
        for g in geoms:
            if not isinstance(g, Mapping):
                raise ValueError("Each item in 'GeometryCollection' geometries must be a mapping.")
            out_gc.append(_extract_geo_interface_obj(g, swap=swap, depth=depth + 1))
        return out_gc

    if gtype == "Point":
        arr = _extract_geo_interface_lonlat(gi)
        assert arr is not None
        if swap and arr.size > 0:
            return np.array(arr[..., ::-1], dtype=np.float64, order="C", copy=True)
        return arr

    if gtype in ("MultiPoint", "LineString"):
        arr2 = _coords_seq_to_lonlat_2d(gi.get("coordinates"), str(gtype))
        if swap and arr2.size > 0:
            return np.array(arr2[:, ::-1], dtype=np.float64, order="C", copy=True)
        return arr2

    if gtype == "MultiLineString":
        raw_lines = gi.get("coordinates")
        if raw_lines is None:
            return []
        if not isinstance(raw_lines, (Sequence, _NDARRAY)) or isinstance(raw_lines, (str, bytes)):
            raise ValueError("Invalid coordinates for __geo_interface__ 'MultiLineString'.")
        lines: list[FloatArray] = []
        for line in raw_lines:
            la = _coords_seq_to_lonlat_2d(line, "MultiLineString")
            if swap and la.size > 0:
                la = np.array(la[:, ::-1], dtype=np.float64, order="C", copy=True)
            lines.append(la)
        return lines

    if gtype == "Polygon":
        rings = gi.get("coordinates")
        if rings is None:
            return PolygonCoords(np.empty((0, 2), dtype=np.float64), ())
        if not isinstance(rings, (Sequence, _NDARRAY)) or isinstance(rings, (str, bytes)):
            raise ValueError("Invalid coordinates for __geo_interface__ 'Polygon'.")
        if len(rings) == 0:
            return PolygonCoords(np.empty((0, 2), dtype=np.float64), ())
        ring_arrs: list[FloatArray] = []
        for ring in rings:
            ra = _coords_seq_to_lonlat_2d(ring, "Polygon")
            if swap and ra.size > 0:
                ra = np.array(ra[:, ::-1], dtype=np.float64, order="C", copy=True)
            ring_arrs.append(ra)
        return PolygonCoords(ring_arrs[0], tuple(ring_arrs[1:]))

    if gtype == "MultiPolygon":
        raw_polys = gi.get("coordinates")
        if raw_polys is None:
            return []
        if not isinstance(raw_polys, (Sequence, _NDARRAY)) or isinstance(raw_polys, (str, bytes)):
            raise ValueError("Invalid coordinates for __geo_interface__ 'MultiPolygon'.")
        polys: list[PolygonCoords] = []
        for poly_rings in raw_polys:
            if not isinstance(poly_rings, (Sequence, _NDARRAY)) or isinstance(
                poly_rings, (str, bytes)
            ):
                raise ValueError("Invalid polygon rings for __geo_interface__ 'MultiPolygon'.")
            if len(poly_rings) == 0:
                polys.append(PolygonCoords(np.empty((0, 2), dtype=np.float64), ()))
            else:
                r_arrs: list[FloatArray] = []
                for ring in poly_rings:
                    ra = _coords_seq_to_lonlat_2d(ring, "MultiPolygon")
                    if swap and ra.size > 0:
                        ra = np.array(ra[:, ::-1], dtype=np.float64, order="C", copy=True)
                    r_arrs.append(ra)
                polys.append(PolygonCoords(r_arrs[0], tuple(r_arrs[1:])))
        return polys

    raise ValueError(
        f"Unsupported __geo_interface__ geometry type {gtype!r}; expected 'Point', "
        "'MultiPoint', 'LineString', 'MultiLineString', 'Polygon', 'MultiPolygon', "
        "'Feature', 'FeatureCollection', or 'GeometryCollection'."
    )


def from_geo_interface(obj: Any, *, order: CoordOrder = "latlon") -> Any:
    """Extract hole-aware and multi-part geometries from `__geo_interface__` or GeoJSON dicts.

    Supports `Point`, `MultiPoint`, `LineString`, `MultiLineString`, `Polygon` (preserving
    interior hole rings in `PolygonCoords`), `MultiPolygon`, `Feature`, `FeatureCollection`,
    and `GeometryCollection` with zero external dependencies.

    Parameters
    ----------
    obj : object or Mapping
        Any object exposing `__geo_interface__` (e.g. Shapely, GeoPandas, PyShp) or a
        GeoJSON-like mapping with a `'type'` key.
    order : {'latlon', 'lonlat'}, default 'latlon'
        Coordinate order of returned arrays (`'latlon'` swaps GeoJSON `(lon, lat)` to
        `dromic`'s canonical `(lat, lon)`).

    Returns
    -------
    FloatArray, PolygonCoords, list, or None
        - `Point`: `(2,)` array (or `(0, 2)` if empty)
        - `MultiPoint` / `LineString`: `(N, 2)` array
        - `MultiLineString`: `list[FloatArray]`
        - `Polygon`: `PolygonCoords(exterior, holes)`
        - `MultiPolygon`: `list[PolygonCoords]`
        - `Feature`: decoded geometry (`None` if geometry is `None`)
        - `FeatureCollection` / `GeometryCollection`: `list` of decoded geometries

    Examples
    --------
    >>> import dromic
    >>> poly = dromic.from_geo_interface({
    ...     "type": "Polygon",
    ...     "coordinates": [
    ...         [[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]],
    ...         [[0.5, 0.5], [0.5, 1.5], [1.5, 1.5], [1.5, 0.5], [0.5, 0.5]],
    ...     ],
    ... })
    >>> len(poly.holes)
    1
    """
    ord_v = _validate_coord_order(order)
    gi = getattr(obj, "__geo_interface__", None)
    if gi is None:
        if isinstance(obj, Mapping) and "type" in obj:
            gi = obj
        else:
            raise TypeError(
                f"from_geo_interface expected an object with __geo_interface__ or a GeoJSON "
                f"mapping, got {type(obj).__name__}."
            )
    if not isinstance(gi, Mapping):
        raise ValueError("__geo_interface__ must be a mapping.")
    return _extract_geo_interface_obj(gi, swap=(ord_v == "latlon"))


def _unpack_polyline_coords(
    lats_or_coords: Any,
    lons: Any | None,
    *,
    order: CoordOrder = "latlon",
) -> tuple[Any, Any]:
    """Normalize `(lats, lons)` or `(N, 2)` coordinate input according to `order`.

    - When `lons is not None`: returns `(lats_or_coords, lons)` for `order='latlon'`, or
      `(lons, lats_or_coords)` for `order='lonlat'`.
    - When `lons is None`: requires a 2-D `(N, 2)` array/sequence/tensor and returns
      `(col0, col1)` for `order='latlon'` or `(col1, col0)` for `order='lonlat'`.
    """
    ord_v = _validate_coord_order(order)
    if lons is not None:
        if ord_v == "latlon":
            return lats_or_coords, lons
        return lons, lats_or_coords

    if isinstance(lats_or_coords, np.ma.MaskedArray):
        if lats_or_coords.ndim != 2 or lats_or_coords.shape[1] != 2:
            raise ValueError(f"coords must have shape (N, 2), got {lats_or_coords.shape}.")
        return (
            (lats_or_coords[:, 0], lats_or_coords[:, 1])
            if ord_v == "latlon"
            else (lats_or_coords[:, 1], lats_or_coords[:, 0])
        )
    if _is_foreign_xp(lats_or_coords):
        if lats_or_coords.ndim != 2 or lats_or_coords.shape[1] != 2:
            raise ValueError(f"coords must have shape (N, 2), got {lats_or_coords.shape}.")
        return (
            (lats_or_coords[:, 0], lats_or_coords[:, 1])
            if ord_v == "latlon"
            else (lats_or_coords[:, 1], lats_or_coords[:, 0])
        )
    arr = np.asarray(lats_or_coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"coords must have shape (N, 2), got {arr.shape}.")
    if ord_v == "latlon":
        return np.ascontiguousarray(arr[:, 0]), np.ascontiguousarray(arr[:, 1])
    return np.ascontiguousarray(arr[:, 1]), np.ascontiguousarray(arr[:, 0])


def _unpack_hole_ring(ring: Any, *, order: CoordOrder) -> tuple[Any, Any]:
    """Unpack one interior hole ring: either `(K, 2)` array/sequence or `(lats, lons)` 2-tuple."""
    if isinstance(ring, tuple) and len(ring) == 2 and not isinstance(ring[0], _SCALAR_TYPES):
        r0, r1 = ring
        a0 = np.asarray(r0, dtype=np.float64)
        a1 = np.asarray(r1, dtype=np.float64)
        if a0.ndim == 1 and a1.ndim == 1 and a0.shape == a1.shape:
            # Distinguish `(lats, lons)` tuple from a 2-vertex `((lat0, lon0), (lat1, lon1))` pair
            if a0.shape[0] != 2 or isinstance(r0, _NDARRAY):
                return (a0, a1) if order == "latlon" else (a1, a0)
    return _unpack_polyline_coords(ring, None, order=order)


def _unpack_polygon_and_holes(
    lats_or_coords: Any,
    lons: Any | None,
    *,
    order: CoordOrder = "latlon",
    holes: Sequence[Any] | None = None,
    polyline: bool = False,
) -> tuple[Any, Any, tuple[tuple[Any, Any], ...]]:
    """Unpack polygon exterior and optional interior hole rings into `(la, lo, hole_pairs)`."""
    ord_v = _validate_coord_order(order)
    if isinstance(lats_or_coords, PolygonCoords):
        if lons is not None:
            raise ValueError(
                "Cannot pass both a PolygonCoords object and a separate lons argument."
            )
        if holes is not None:
            raise ValueError("Cannot pass holes= when the first argument is already PolygonCoords.")
        ext_la, ext_lo = _unpack_polyline_coords(lats_or_coords.exterior, None, order=ord_v)
        raw_holes: Sequence[Any] = lats_or_coords.holes
    else:
        ext_la, ext_lo = _unpack_polyline_coords(lats_or_coords, lons, order=ord_v)
        raw_holes = () if holes is None else holes

    if polyline and len(raw_holes) > 0:
        raise ValueError("holes= is not supported when polyline=True.")

    hole_pairs = tuple(_unpack_hole_ring(h, order=ord_v) for h in raw_holes)
    return ext_la, ext_lo, hole_pairs


def _combine_polygon_with_holes(
    ext_la: Any,
    ext_lo: Any,
    hole_pairs: tuple[tuple[Any, Any], ...],
    eval_fn: Callable[[Any, Any], tuple[float, float]],
) -> tuple[float, float]:
    """Evaluate exterior and subtract interior hole areas while summing all ring perimeters."""
    ext_a, ext_p = eval_fn(ext_la, ext_lo)
    if not hole_pairs:
        return ext_a, ext_p
    if math.isnan(ext_a) or math.isnan(ext_p):
        return _NAN, _NAN
    sign = -1.0 if ext_a < 0.0 else 1.0
    net_abs = abs(ext_a)
    total_p = ext_p
    for h_la, h_lo in hole_pairs:
        ha, hp = eval_fn(h_la, h_lo)
        if math.isnan(ha) or math.isnan(hp):
            return _NAN, _NAN
        net_abs -= abs(ha)
        total_p += hp
    net_a = sign * net_abs
    return (0.0 if net_a == 0.0 else net_a), (0.0 if total_p == 0.0 else total_p)


def _coerce_coords_to_lonlat_2d(coords: Any, order: CoordOrder) -> FloatArray:
    """Coerce raw array/sequence/MaskedArray coords to C-contiguous `(N, 2)` f64 `[lon, lat]`."""
    if isinstance(coords, np.ma.MaskedArray):
        arr = np.ma.filled(coords, _NAN).astype(np.float64, copy=False)
    else:
        arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] == 2:
        arr = arr.reshape((1, 2))
    elif arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"coords must have shape (N, 2) or (2,), got {arr.shape}.")
    if order == "latlon":
        return np.array(arr[:, ::-1], dtype=np.float64, order="C", copy=True)
    return np.array(arr, dtype=np.float64, order="C", copy=True)


_LAZY_ARROW_ATTRS: dict[str, str] = {
    "_ArrowSchema": "schema_t",
    "_ArrowArray": "array_t",
    "_ArrowArrayStream": "stream_t",
    "_ARROW_SCHEMA_RELEASE_FN": "schema_release_fn",
    "_ARROW_ARRAY_RELEASE_FN": "array_release_fn",
    "_ARROW_STREAM_GET_SCHEMA_FN": "stream_get_schema_fn",
    "_ARROW_STREAM_GET_NEXT_FN": "stream_get_next_fn",
    "_ARROW_STREAM_GET_ERR_FN": "stream_get_err_fn",
    "_ARROW_STREAM_RELEASE_FN": "stream_release_fn",
    "_CAPSULE_DTOR_FN": "capsule_dtor_fn",
    "_PY_CAPSULE_NEW": "py_capsule_new",
    "_PY_CAPSULE_IS_VALID": "py_capsule_is_valid",
    "_PY_CAPSULE_GET_PTR": "py_capsule_get_ptr",
    "_PY_CAPSULE_GET_PTR_RAW": "py_capsule_get_ptr_raw",
    "_PY_MEM_RAW_MALLOC": "py_mem_raw_malloc",
    "_PY_MEM_RAW_FREE": "py_mem_raw_free",
    "_release_exported_schema": "release_exported_schema",
    "_release_exported_array": "release_exported_array",
    "_RELEASE_SCHEMA_CB": "release_schema_cb",
    "_RELEASE_ARRAY_CB": "release_array_cb",
    "_capsule_schema_destructor": "capsule_schema_destructor",
    "_capsule_array_destructor": "capsule_array_destructor",
    "_CAPSULE_SCHEMA_DTOR": "capsule_schema_dtor",
    "_CAPSULE_ARRAY_DTOR": "capsule_array_dtor",
}


def __getattr__(name: str) -> Any:
    field = _LAZY_ARROW_ATTRS.get(name)
    if field is not None:
        return getattr(_get_arrow_c_api(), field)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "GeoArrowGeometries",
    "GeoArrowPointArray",
    "PolygonCoords",
    "from_geo_interface",
    "from_geoarrow",
    "from_lonlat",
    "from_wkb",
    "to_geoarrow",
    "to_lonlat",
]
