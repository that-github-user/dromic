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

import struct
import threading
from collections.abc import Mapping, Sequence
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


def _export_geoarrow_point_schema() -> Any:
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
    meta_buf = ct.create_string_buffer(_GEOARROW_POINT_METADATA, len(_GEOARROW_POINT_METADATA))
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
    """Allocate an `arrow_array` PyCapsule over read-only `(N, 2)` float64 `[lon, lat]`."""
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

    parent_buffers = (ct.c_void_p * 1)(None)
    parent_children = (api.array_ptr_t * 1)(ct.pointer(child_arr))
    parent_key = _register_export_state(
        (api, coords_lonlat, child_arr, parent_buffers, parent_children)
    )

    arr = array_t.from_address(raw)
    arr.length = n_pts
    arr.null_count = 0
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
    raise ValueError(
        f"Unsupported Arrow point format {fmt!r}; expected FixedSizeList<2> ('+w:2') "
        "or Struct<x, y> ('+s')."
    )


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
            return _decode_point_chunk(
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
                    chunks.append(_decode_point_chunk(schema, chunk, swap_to_latlon=swap_to_latlon))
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


class GeoArrowPointArray:
    """Lightweight immutable `geoarrow.point` exporter implementing the Arrow PyCapsule Interface.

    Exports interleaved `FixedSizeList<2, float64>` (`+w:2`, child `xy: g`) coordinates
    in standard GIS `[lon, lat]` order with `ARROW:extension:name = "geoarrow.point"`
    and `ARROW:extension:metadata = "{}"` schema metadata. Compatible directly with
    `pyarrow.array(...)`, `polars.Series(...)`, `geoarrow`, `arro3`, and `dromic.from_lonlat(...)`
    with zero external dependencies.
    """

    __slots__ = ("__weakref__", "_coords_lonlat")

    def __init__(self, coords_lonlat: FloatArray) -> None:
        buf = np.array(coords_lonlat, dtype=np.float64, order="C", copy=True)
        buf.setflags(write=False)
        self._coords_lonlat = buf

    def __len__(self) -> int:
        return int(self._coords_lonlat.shape[0])

    def __repr__(self) -> str:
        return f"GeoArrowPointArray(n={len(self)})"

    def __arrow_c_schema__(self) -> Any:
        """Export the `geoarrow.point` Arrow C schema as an `arrow_schema` PyCapsule."""
        return _export_geoarrow_point_schema()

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
        return _export_geoarrow_point_schema(), _export_geoarrow_point_array(self._coords_lonlat)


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


def to_geoarrow(coords: Any, *, order: CoordOrder = "latlon") -> GeoArrowPointArray:
    """Export `(N, 2)` coordinates as a zero-dependency `geoarrow.point` Arrow C array wrapper.

    Returns an immutable object implementing `__arrow_c_array__` and `__arrow_c_schema__`
    for interleaved `FixedSizeList<2, float64>` (`+w:2`, child `xy: g`) points in standard
    GIS `[lon, lat]` order with `ARROW:extension:name = "geoarrow.point"` schema metadata.

    Parameters
    ----------
    coords : array_like, `__geo_interface__`, or GeoArrow object
        Input coordinates of shape `(N, 2)` (or a single 1-D `(2,)` point, promoted to `(1, 2)`).
        When `coords` exposes `__arrow_c_array__` / `__arrow_c_stream__` or `__geo_interface__`,
        coordinates are extracted directly in GIS `(lon, lat)` order regardless of `order`.
    order : {'latlon', 'lonlat'}, default 'latlon'
        Coordinate order of raw array/sequence inputs (`'latlon'` swaps to GIS `[lon, lat]`;
        `'lonlat'` preserves `[lon, lat]`).

    Returns
    -------
    GeoArrowPointArray
        Immutable Arrow PyCapsule exporter consumable by `pyarrow.array(...)`,
        `polars.Series(...)`, `geoarrow`, `arro3`, or `dromic.from_lonlat(...)`.

    Examples
    --------
    >>> from dromic._interop import from_lonlat, to_geoarrow
    >>> ga = to_geoarrow([[36.85, -76.29], [50.11, -5.53]])
    >>> from_lonlat(ga).tolist()
    [[36.85, -76.29], [50.11, -5.53]]
    """
    validated_order = _validate_coord_order(order)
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
    return GeoArrowPointArray(lonlat)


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
    "GeoArrowPointArray",
    "from_lonlat",
    "to_geoarrow",
    "to_lonlat",
]
