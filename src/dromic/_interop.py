"""Zero-dependency GIS `(lon, lat)` <-> `(lat, lon)` coordinate interop helpers.

Provides `from_lonlat` and `to_lonlat` for converting between GIS `(lon, lat)` /
`(x, y)` coordinates (GeoJSON, Shapely, GeoPandas, PROJ) and `dromic`'s canonical
`(lat, lon)` convention without introducing any external dependencies.

Supports:
- NumPy `ndarray` of shape `(..., 2)` (preserving dtype and returning fresh writeable
  C-contiguous copies, including for empty `(0, 2)` arrays).
- `numpy.ma.MaskedArray` of shape `(..., 2)` (preserving mask alignment across the swap).
- Python Array API (`__array_namespace__`) tensors without NumPy coercion or negative-step
  slicing (strictly Array API 2023.12 compliant via `xp.stack`).
- Objects exposing `__geo_interface__` (`Point`, `MultiPoint`, `LineString`, `Polygon`
  exterior ring, and `Feature` wrappers, including `ndarray`-backed coordinates) and
  GeoJSON geometry mappings with zero dependency on `shapely`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeVar, overload

import numpy as np
from numpy.typing import NDArray

from dromic._types import FloatArray

CoordOrder = Literal["latlon", "lonlat"]

_NDARRAY = np.ndarray
_SCALAR_TYPES = (int, float, np.floating, np.integer)
_ScalarT = TypeVar("_ScalarT", bound=np.generic)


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


@overload
def from_lonlat(coords: np.ma.MaskedArray[Any, Any]) -> np.ma.MaskedArray[Any, Any]: ...


@overload
def from_lonlat(coords: NDArray[_ScalarT]) -> NDArray[_ScalarT]: ...


@overload
def from_lonlat(coords: Any) -> Any: ...


def from_lonlat(coords: Any) -> Any:
    """Convert `(..., 2)` `(lon, lat)` coords or a `__geo_interface__` geometry to `(lat, lon)`.

    Accepts NumPy arrays (preserving dtype), `MaskedArray` (preserving masks), Python Array API
    tensors (`__array_namespace__`), Python sequences of shape `(..., 2)`, or any geometry object
    exposing `__geo_interface__` (`Point`, `MultiPoint`, `LineString`, `Polygon` exterior ring,
    or `Feature`; empty geometries including empty `Point` return shape `(0, 2)`) without
    requiring `shapely`. Always returns a fresh writeable copy without mutating `coords`.

    Examples
    --------
    >>> import dromic
    >>> dromic.from_lonlat([-76.29, 36.85]).tolist()
    [36.85, -76.29]
    >>> dromic.from_lonlat([[-76.29, 36.85], [-5.53, 50.11]]).tolist()
    [[36.85, -76.29], [50.11, -5.53]]
    """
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
    tensors (`__array_namespace__`), Python sequences of shape `(..., 2)`, or any geometry object
    exposing `__geo_interface__` (whose GeoJSON coordinates are extracted directly in `(lon, lat)`
    order; empty geometries return shape `(0, 2)`). Always returns a fresh writeable copy without
    mutating `coords`.

    Examples
    --------
    >>> import dromic
    >>> dromic.to_lonlat([36.85, -76.29]).tolist()
    [-76.29, 36.85]
    >>> dromic.to_lonlat([[36.85, -76.29], [50.11, -5.53]]).tolist()
    [[-76.29, 36.85], [-5.53, 50.11]]
    """
    gi_arr = _extract_geo_interface_lonlat(coords)
    if gi_arr is not None:
        return gi_arr
    return _swap_last_axis(coords)


__all__ = [
    "from_lonlat",
    "to_lonlat",
]
