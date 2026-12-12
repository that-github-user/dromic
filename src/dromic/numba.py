"""Public `@numba.njit`-callable WGS84 rhumb device kernels (`fastmath=False`).

Import this submodule when writing custom `@numba.njit` loops (simulations,
graph search, trajectory optimization, Monte Carlo) so `dromic`'s WGS84 rhumb
kernels inline directly into LLVM machine code with zero Python/FFI overhead.

Importing `dromic` itself never imports `numba`; `numba` is loaded only when
`dromic.numba` is explicitly imported (or when `set_rhumb_backend("numba")` is
called). Requires the optional extra `pip install "dromic[numba]"`.

Examples
--------
>>> import numba
>>> import dromic.numba as dnb
>>> @numba.njit(fastmath=False)
... def _total_leg_distance(la1, lo1, la2, lo2):
...     return dnb.rhumb_distance_scalar(la1, lo1, la2, lo2)
>>> round(float(_total_leg_distance(0.0, 0.0, 0.0, 1.0)), 2)
111319.49
"""

from __future__ import annotations

from collections.abc import Callable

from dromic._types import FloatArray

try:
    from dromic._rhumb_numba import (
        pack_rhumb_line_numba as _pack_rhumb_line,
    )
    from dromic._rhumb_numba import (
        pack_rhumb_point_numba as _pack_rhumb_point,
    )
    from dromic._rhumb_numba import (
        rhumb_azimuth_scalar_numba as _rhumb_azimuth_scalar,
    )
    from dromic._rhumb_numba import (
        rhumb_direct_scalar_numba as _rhumb_direct_scalar,
    )
    from dromic._rhumb_numba import (
        rhumb_distance_scalar_numba as _rhumb_distance_scalar,
    )
    from dromic._rhumb_numba import (
        rhumb_inverse_scalar_numba as _rhumb_inverse_scalar,
    )
    from dromic._rhumb_numba import (
        rhumb_line_pos_packed_numba as _rhumb_line_position_packed,
    )
    from dromic._rhumb_numba import (
        rhumb_point_azimuth_packed_numba as _rhumb_point_azimuth_packed,
    )
    from dromic._rhumb_numba import (
        rhumb_point_distance_packed_numba as _rhumb_point_distance_packed,
    )
    from dromic._rhumb_numba import (
        rhumb_point_inverse_packed_numba as _rhumb_point_inverse_packed,
    )
except ImportError as exc:
    raise ImportError(
        'dromic.numba requires the optional "numba" extra: pip install "dromic[numba]"'
    ) from exc

rhumb_inverse_scalar: Callable[[float, float, float, float], tuple[float, float]] = (
    _rhumb_inverse_scalar
)
rhumb_direct_scalar: Callable[[float, float, float, float], tuple[float, float]] = (
    _rhumb_direct_scalar
)
rhumb_distance_scalar: Callable[[float, float, float, float], float] = _rhumb_distance_scalar
rhumb_azimuth_scalar: Callable[[float, float, float, float], float] = _rhumb_azimuth_scalar

pack_rhumb_point: Callable[[float, float], FloatArray] = _pack_rhumb_point
pack_rhumb_line: Callable[[float, float, float], FloatArray] = _pack_rhumb_line

rhumb_line_position_packed: Callable[[float, FloatArray], tuple[float, float]] = (
    _rhumb_line_position_packed
)
rhumb_point_inverse_packed: Callable[[FloatArray, FloatArray], tuple[float, float]] = (
    _rhumb_point_inverse_packed
)
rhumb_point_distance_packed: Callable[[FloatArray, FloatArray], float] = (
    _rhumb_point_distance_packed
)
rhumb_point_azimuth_packed: Callable[[FloatArray, FloatArray], float] = _rhumb_point_azimuth_packed

__all__ = [
    "pack_rhumb_line",
    "pack_rhumb_point",
    "rhumb_azimuth_scalar",
    "rhumb_direct_scalar",
    "rhumb_distance_scalar",
    "rhumb_inverse_scalar",
    "rhumb_line_position_packed",
    "rhumb_point_azimuth_packed",
    "rhumb_point_distance_packed",
    "rhumb_point_inverse_packed",
]
