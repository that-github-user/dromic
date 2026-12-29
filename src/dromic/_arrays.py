"""What the solvers for arrays of other libraries have in common.

JAX, CuPy, and others offer the functions of the Python Array API standard (2023.12) through
``__array_namespace__``. PyTorch does not, and :mod:`dromic._torch` takes its place.

Automatic differentiation runs through the functions for angles here. None of them puts a constant
in the place of a result, as ``where(x == 0, 0, x)`` does. The value would be right, but its slope
would be zero. Full turns, and the sign of a zero, enter as sums with constants instead.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np

from dromic._inverse_samples import difference
from dromic._torch import Namespace, is_tensor, resolve_tensors

_DEG2RAD: float = math.pi / 180.0
_RAD2DEG: float = 180.0 / math.pi

_NDARRAY = np.ndarray
_NUMBERS = (int, float, np.floating, np.integer)


def is_foreign(x: Any) -> bool:
    """Whether ``x`` is an array of another library than NumPy.

    This is any object with ``__array_namespace__``, and a tensor of PyTorch.
    """
    if type(x) is _NDARRAY or isinstance(x, _NUMBERS):
        return False
    if isinstance(x, (_NDARRAY, list, tuple)):
        return False
    return hasattr(x, "__array_namespace__") or is_tensor(x)


def library(x: Any) -> Any:
    """The functions of the library of an array."""
    return Namespace(sys.modules["torch"]) if is_tensor(x) else x.__array_namespace__()


def check_scalars(name: str, *values: Any) -> None:
    """Refuse arrays with dimensions as the ends of a line."""
    if any(getattr(value, "ndim", 0) != 0 for value in values):
        raise ValueError(f"{name} expects 0-D scalar endpoints for lat1, lon1, lat2, lon2.")


def resolve(*values: Any) -> tuple[Any, Any, Any, list[Any]]:
    """The library of the arrays, the type of the results, their device, and all values as arrays.

    The results are as precise as the most precise array of floating point numbers. If all arrays
    hold integers, this is double precision. The shapes of the values stay as they are.
    """
    if any(is_tensor(value) for value in values):
        return resolve_tensors(values)
    xp: Any = None
    ref: Any = None
    for value in values:
        namespace = getattr(value, "__array_namespace__", None)
        if namespace is None or isinstance(value, (int, float)):
            continue
        # Any other library comes before NumPy
        if type(value).__module__ != "numpy":
            xp, ref = namespace(), value
            break
        if xp is None:
            xp, ref = namespace(), value
    if xp is None:
        raise TypeError("Expected at least one Array API object implementing __array_namespace__.")

    dtype = ref.dtype
    for value in values:
        if hasattr(value, "__array_namespace__") and hasattr(value, "dtype"):
            if xp.isdtype(value.dtype, "real floating"):
                dtype = value.dtype
                if dtype == xp.float64:
                    break
    if not xp.isdtype(dtype, "real floating"):
        dtype = xp.float64
    device = getattr(ref, "device", None)

    def convert(value: Any) -> Any:
        if hasattr(value, "__array_namespace__") and type(value).__module__ == type(ref).__module__:
            return xp.astype(value, dtype, copy=False)
        return array(xp, value, dtype, device)

    return xp, dtype, device, [convert(value) for value in values]


def array(xp: Any, value: Any, dtype: Any, device: Any) -> Any:
    """``value`` as an array."""
    try:
        return xp.asarray(value, dtype=dtype, device=device)
    except TypeError:
        return xp.asarray(value, dtype=dtype)


def empty(xp: Any, shape: tuple[int, ...], dtype: Any, device: Any) -> Any:
    """An array without elements, or without values."""
    try:
        return xp.empty(shape, dtype=dtype, device=device)
    except TypeError:
        return xp.empty(shape, dtype=dtype)


def indices(xp: Any, value: Any, device: Any) -> Any:
    """``value`` as an array of integers."""
    try:
        return xp.asarray(value, device=device)
    except TypeError:
        return xp.asarray(value)


def spaced(xp: Any, start: float, stop: float, count: int, dtype: Any, device: Any) -> Any:
    """``count`` numbers from ``start`` to ``stop`` at equal distances."""
    try:
        return xp.linspace(start, stop, count, dtype=dtype, device=device)
    except TypeError:
        return xp.linspace(start, stop, count, dtype=dtype)


def count_to(xp: Any, stop: int, device: Any) -> Any:
    """The integers from 0 to ``stop``, without ``stop``."""
    dtype = getattr(xp, "int64", None)
    try:
        return xp.arange(0, stop, dtype=dtype, device=device)
    except TypeError:
        return xp.arange(0, stop, dtype=dtype)


# --------------------------------------------------------------------------------------------------
# Angles in degrees
#
# ``zero`` and ``turn`` are the numbers 0 and 360 as arrays.
# --------------------------------------------------------------------------------------------------


def reduced(xp: Any, x: Any, zero: Any) -> Any:
    """``x`` without full turns, from -180 to 180 and without rounding errors."""
    large = xp.abs(x) > 1e12
    near = xp.where(large, zero, x)
    near = near - 360.0 * xp.round(near / 360.0)
    far = xp.remainder(xp.where(large, x, zero), xp.full_like(zero, 360.0))
    over = (far > 180.0) | ((far == 180.0) & (x < 0.0))
    return xp.where(large, xp.where(over, far - 360.0, far), near)


def longitude(xp: Any, start: Any, step: Any, zero: Any, turn: Any) -> Any:
    """The longitude ``start + step``, from -180 to 180 and without 180."""
    lon = reduced(xp, start, zero) + reduced(xp, step, zero)
    lon = lon - xp.where(lon >= 180.0, turn, zero)
    return lon + xp.where(lon < -180.0, turn, zero)


def longitudes_apart(xp: Any, lon1: Any, lon2: Any, near1: Any, near2: Any, zero: Any) -> Any:
    """``lon2 - lon1`` from -180 to 180, from the reduced longitudes ``near1`` and ``near2``.

    If the points lie on opposite meridians, the given longitudes decide between -180 and 180.
    """
    d, rest = difference(near1, near2)
    d = d - 360.0 * xp.round(d / 360.0)
    side = xp.where(rest != 0.0, -rest, lon2 - lon1)
    wrong = (xp.abs(d) == 180.0) & (d * side < 0.0)
    return (d - xp.where(wrong, 360.0 * xp.round(d / 180.0), zero)) + rest


def sine_cosine(xp: Any, x: Any, zero: Any) -> tuple[Any, Any]:
    """Sine and cosine of any angle, exact for multiples of 90 degrees."""
    return near_sine_cosine(xp, reduced(xp, x, zero))


def near_sine_cosine(xp: Any, x: Any) -> tuple[Any, Any]:
    """The same for an angle from -180 to 180."""
    quarter = xp.round(x / 90.0)
    angle = (x - 90.0 * quarter) * _DEG2RAD
    sin, cos = xp.sin(angle), xp.cos(angle)
    side, back = xp.abs(quarter) == 1.0, xp.abs(quarter) == 2.0
    return (
        xp.where(side, quarter * cos, xp.where(back, -sin, sin)),
        xp.where(side, -quarter * sin, xp.where(back, -cos, cos)),
    )


def latitude_sine_cosine(xp: Any, lat: Any) -> tuple[Any, Any]:
    """Sine and cosine of a latitude."""
    pole = xp.round(lat / 90.0)
    angle = (lat - 90.0 * pole) * _DEG2RAD
    sin, cos, middle = xp.sin(angle), xp.cos(angle), 1.0 - pole * pole
    return pole * cos + middle * sin, middle * cos - pole * sin


def azimuth(xp: Any, east: Any, north: Any, zero: Any, turn: Any) -> Any:
    """Direction of a vector, clockwise from north, from 0 to 360 and without 360."""
    azi = xp.atan2(east, north) * _RAD2DEG
    azi = azi + xp.where(azi < 0.0, turn, zero)
    return azi - xp.where(azi >= 360.0, turn, zero)
