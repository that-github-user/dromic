"""Shared type aliases for dromic.

Note on 0-D NumPy arrays:
    Because `ArrayInput = np.ndarray[Any, Any] | Sequence[Any]` cannot statically
    distinguish 0-D arrays from N-D arrays in NumPy's type stubs, static type
    checkers map a 0-D `np.array(37.5)` to the `FloatArray` overload while
    runtime Tier-3 dispatch unboxes all-0-D inputs to native Python `float`s.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray: TypeAlias = NDArray[np.float64]
ScalarInput: TypeAlias = float | np.floating[Any] | np.integer[Any]
ArrayInput: TypeAlias = np.ndarray[Any, Any] | Sequence[Any]

__all__ = ["ArrayInput", "ArrayLike", "FloatArray", "ScalarInput"]
