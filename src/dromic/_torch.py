"""PyTorch tensors.

The solvers take tensors in three ways. The results are always tensors on the same device.

- **Values in main memory.** Such tensors share their memory with NumPy arrays, so the engine for
  NumPy arrays computes the results (see :func:`run`).
- **Values with gradients in main memory.** The engine computes the results together with their
  slopes, which are closed formulas (see :class:`_Problem`).
- **Everything else.** The versions for arrays of other libraries compute the results with the
  operations of PyTorch. This serves tensors on a GPU, second derivatives, forward mode, the
  transformations of ``torch.func``, and ``torch.compile``. :class:`Namespace` offers the operations
  under their names in the Array API standard, which PyTorch does not follow.

This module does not import PyTorch. If there is a tensor, it has been imported already.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import lru_cache, partial
from typing import Any, NamedTuple

import numpy as np

_SAME_NAMES: tuple[str, ...] = (
    "abs",
    "arange",
    "asinh",
    "atan2",
    "cos",
    "empty",
    "finfo",
    "float64",
    "full_like",
    "inf",
    "int32",
    "int64",
    "isfinite",
    "linspace",
    "maximum",
    "minimum",
    "nan",
    "ones_like",
    "pow",
    "remainder",
    "round",
    "sin",
    "sqrt",
    "sum",
    "tan",
    "where",
    "zeros_like",
)


class Namespace:
    """PyTorch with the names of the Array API standard, as far as the solvers use them."""

    def __init__(self, torch: Any) -> None:
        self._torch = torch
        for name in _SAME_NAMES:
            setattr(self, name, getattr(torch, name))

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"The solvers do not use {name!r} with PyTorch.")

    def asarray(self, value: Any, *, dtype: Any = None, device: Any = None) -> Any:
        """Never keeps the gradients of a tensor, as ``torch.asarray``."""
        return self._torch.asarray(value, dtype=dtype, device=device)

    def astype(self, x: Any, dtype: Any, *, copy: bool = True) -> Any:
        return x.to(dtype, copy=copy)

    def isdtype(self, dtype: Any, kind: str) -> bool:
        if kind != "real floating":
            raise ValueError(f"Unknown kind {kind!r}.")
        return bool(dtype.is_floating_point)

    def broadcast_arrays(self, *arrays: Any) -> Any:
        return self._torch.broadcast_tensors(*arrays)

    def stack(self, arrays: Any, *, axis: int = 0) -> Any:
        return self._torch.stack(tuple(arrays), dim=axis)

    def take(self, x: Any, indices: Any, *, axis: int) -> Any:
        return self._torch.index_select(x, axis, indices)

    def copysign(self, x: Any, y: Any) -> Any:
        """The slope of ``torch.copysign`` is zero for ``x = 0``."""
        signbit = self._torch.signbit
        return self._torch.where(signbit(x) == signbit(y), x, -x)


def is_tensor(*values: Any) -> bool:
    """Whether one of the values is a tensor of PyTorch."""
    torch = sys.modules.get("torch")
    return torch is not None and any(isinstance(x, torch.Tensor) for x in values)


def _precision(torch: Any, values: Any, device: Any) -> Any:
    """Type of the results.

    It is ``float64`` if an array has this type or if all of them hold integers, and otherwise
    ``float32``. Apple's GPUs have no ``float64``.
    """
    tensors = [value.dtype for value in values if isinstance(value, torch.Tensor)]
    arrays = [value.dtype for value in values if isinstance(value, np.ndarray)]
    double = torch.float64 in tensors or np.dtype(np.float64) in arrays
    single = any(dtype.is_floating_point for dtype in tensors)
    if device.type == "mps" or (single and not double):
        return torch.float32
    return torch.float64


def resolve_tensors(values: Any) -> tuple[Any, Any, Any, list[Any]]:
    """The namespace, the type of the results, the device, and all values as tensors."""
    torch = sys.modules["torch"]
    tensors = [value for value in values if isinstance(value, torch.Tensor)]
    device = next((x.device for x in tensors if x.device.type != "cpu"), tensors[0].device)
    dtype = _precision(torch, values, device)

    def convert(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            # PyTorch mixes the devices of tensors without dimensions in some operations only
            return value.to(device, dtype) if value.ndim == 0 else value.to(dtype)
        if not isinstance(value, float):
            value = np.asarray(value, dtype=np.float64)
        return torch.tensor(value, dtype=dtype, device=device)

    return Namespace(torch), dtype, device, [convert(value) for value in values]


# --------------------------------------------------------------------------------------------------
# Tensors in main memory
# --------------------------------------------------------------------------------------------------


def _recording(torch: Any) -> bool:
    """Whether PyTorch records the operations, to compile or to export them."""
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return True
    modes = getattr(torch._C, "_len_torch_dispatch_stack", None)
    return modes is not None and modes() > 0


def _array(torch: Any, x: Any) -> Any:
    """A NumPy array that shares the memory of a tensor.

    The result is None if PyTorch has to see what happens to the tensor, or if it is elsewhere.
    """
    if x.device.type != "cpu" or type(x) not in (torch.Tensor, torch.nn.Parameter):
        return None
    if torch.autograd.forward_ad.unpack_dual(x).tangent is not None:
        return None
    try:
        # The transformations of torch.func refuse this
        return x.detach().numpy()
    except (RuntimeError, TypeError):
        return None


def _tensors(torch: Any, results: Any, dtype: Any) -> Any:
    """The results of the engine as tensors."""
    if isinstance(results, tuple):
        return tuple(_tensors(torch, result, dtype) for result in results)
    if isinstance(results, np.ndarray):
        return torch.from_numpy(results).to(dtype)
    return torch.tensor(results, dtype=dtype)


def run(
    on_numpy: Callable[..., Any], on_arrays: Callable[..., Any], *values: Any, **options: Any
) -> Any:
    """Solve problems with arrays of another library than NumPy.

    ``on_numpy`` is the function for NumPy arrays. It takes tensors in main memory that need no
    derivatives. ``on_arrays`` is the version for all libraries.
    """
    torch = sys.modules.get("torch")
    if torch is None or not any(isinstance(value, torch.Tensor) for value in values):
        return on_arrays(*values, **options)
    if _recording(torch):
        return on_arrays(*values, **options)
    gradients = torch.is_grad_enabled()
    arrays = []
    for value in values:
        if isinstance(value, torch.Tensor):
            array = None if gradients and value.requires_grad else _array(torch, value)
            if array is None:
                return on_arrays(*values, **options)
            value = array
        arrays.append(value)
    dtype = _precision(torch, values, torch.device("cpu"))
    return _tensors(torch, on_numpy(*arrays, **options), dtype)


# --------------------------------------------------------------------------------------------------
# Results with gradients, in main memory
# --------------------------------------------------------------------------------------------------


class _Problem(NamedTuple):
    """A function of the engine with four arguments, whose results come with their slopes."""

    solve: Callable[..., Any]
    """Returns all results, and then their slopes. A slope of ``None`` is 1 everywhere."""
    places: tuple[tuple[int | None, ...], ...]
    """For each result, the places of its slopes for the four arguments. Without a place, a slope is
    zero."""
    signs: tuple[float, float, float, float]
    """The signs of the slopes for the four arguments."""


_BETWEEN: tuple[int, int, int, int] = (0, 2, 1, 2)
"""The engine knows the slopes for ``lat1``, ``lat2``, and ``lon2``. That for ``lon1`` is the
opposite of the last one."""
_BETWEEN_SIGNS: tuple[float, float, float, float] = (1.0, -1.0, 1.0, 1.0)


def _from_start(solve: Callable[..., Any], *lines: Any) -> Any:
    """Ends of lines and their slopes, and then those of the longitudes for that of the start.

    The latter are 1, or 0 where the longitude is unknown.
    """
    found = solve(*lines)
    unknown = np.isnan(found[1])
    return (*found, np.where(unknown, 0.0, 1.0) if unknown.any() else None)


def gradient(torch: Any, x: Any, terms: list[tuple[Any, Any]], sign: float) -> Any:
    """The gradient of one argument from those of the results, each with a slope."""
    whole: Any = None
    for grad, slope in terms:
        if whole is None:
            whole = grad if slope is None else grad * slope
        elif slope is None or whole is terms[0][0]:
            whole = whole + (grad if slope is None else grad * slope)
        else:
            # Without memory for each product
            whole.addcmul_(grad, slope)
    if whole is None:
        return torch.zeros_like(x)
    # Elements that share a value of the argument add up
    return (whole if sign > 0.0 else -whole).sum_to_size(x.shape)


@lru_cache(maxsize=1)
def _solved(torch: Any) -> Any:
    """A differentiable function for all problems.

    The engine computes the results together with their slopes. The backward pass multiplies the
    slopes by the gradients that come in.
    """

    def again(ctx: Any, x: Any, grads: Any) -> Any:
        """The gradients by operations of PyTorch, for derivatives of them."""
        needs = ctx.needs_input_grad[2:]
        wanted = [v for v, need in zip(x, needs, strict=True) if need]
        pairs = zip(ctx.operations(x), grads, strict=True)
        results, weights = zip(*((y, g) for y, g in pairs if g is not None), strict=True)
        options = {"create_graph": True, "allow_unused": True, "materialize_grads": True}
        found = iter(torch.autograd.grad(results, wanted, weights, **options))
        return None, None, *(next(found) if need else None for need in needs)

    class Solved(torch.autograd.Function):  # type: ignore[misc]
        @staticmethod
        def forward(ctx: Any, problem: _Problem, operations: Any, *x: Any) -> Any:
            found = problem.solve(*(v.detach().numpy() for v in x))
            tensors = [None if v is None else torch.from_numpy(v).to(x[0].dtype) for v in found]
            count = len(problem.places)
            ctx.problem, ctx.operations = problem, operations
            ctx.save_for_backward(*x, *tensors[count:])
            ctx.set_materialize_grads(False)
            return tuple(tensors[:count])

        @staticmethod
        def backward(ctx: Any, *grads: Any) -> Any:
            saved = ctx.saved_tensors
            x, slopes = saved[:4], saved[4:]
            if all(grad is None for grad in grads):
                return (None,) * 6
            if torch.is_grad_enabled():
                return again(ctx, x, grads)
            gradients: list[Any] = [None] * 4
            for k, need in enumerate(ctx.needs_input_grad[2:]):
                if need:
                    pairs = zip(grads, (places[k] for places in ctx.problem.places), strict=True)
                    terms = [
                        (grad, slopes[place])
                        for grad, place in pairs
                        if grad is not None and place is not None
                    ]
                    gradients[k] = gradient(torch, x[k], terms, ctx.problem.signs[k])
            return None, None, *gradients

    return Solved


def shares_memory(*tensors: Any) -> bool:
    """Whether the engine can compute results for these tensors."""
    torch = sys.modules["torch"]
    return not _recording(torch) and all(_array(torch, x) is not None for x in tensors)


def _solve(problem: _Problem, x: Any, operations: Callable[[Any], Any]) -> Any:
    """The results of a problem for tensors.

    ``operations`` computes them with operations of PyTorch, for tensors that the engine cannot take
    and for higher derivatives.
    """
    if not shares_memory(*x):
        return operations(x)
    return _solved(sys.modules["torch"]).apply(problem, operations, *x)


def geodesics(
    points: Any, a: float, f: float, azimuths: bool, solve: Callable[[Any], Any]
) -> tuple[Any, Any, Any]:
    """Azimuths at both points, and lengths of geodesics between tensors.

    Like in the functions below, ``solve`` does the same with operations of PyTorch.
    """
    from dromic._geodesic import geodesic_slopes

    engine = partial(geodesic_slopes, azimuths=azimuths, a=a, f=f)
    if azimuths:
        places = (3, 5, 4, 5), (6, 8, 7, 8), _BETWEEN
        azi1, azi2, s12 = _solve(_Problem(engine, places, _BETWEEN_SIGNS), points, solve)
        return azi1, azi2, s12
    problem = _Problem(engine, (_BETWEEN,), _BETWEEN_SIGNS)
    (s12,) = _solve(problem, points, lambda x: (solve(x)[2],))
    return None, None, s12


def geodesic_ends(lines: Any, a: float, f: float, solve: Callable[[Any], Any]) -> Any:
    """Latitudes, longitudes, and azimuths at the ends of geodesics from tensors."""
    from dromic._geodesic import geodesic_direct_slopes

    engine = partial(_from_start, partial(geodesic_direct_slopes, a=a, f=f))
    places = (0, None, 1, 2), (3, 9, 4, 5), (6, None, 7, 8)
    return _solve(_Problem(engine, places, (1.0, 1.0, 1.0, 1.0)), lines, solve)


def rhumb_lines(
    points: Any, ell: Any, azimuths: bool, lengths: bool, solve: Callable[[Any], Any]
) -> tuple[Any, Any]:
    """Azimuths and lengths of rhumb lines between tensors, or only one of both."""
    from dromic._rhumb_slopes import rhumb_slopes

    engine: Any = partial(rhumb_slopes, azimuths=azimuths, lengths=lengths, ell=ell)
    places = ((3, 5, 4, 5), _BETWEEN) if azimuths and lengths else (_BETWEEN,)
    problem = _Problem(engine, places, _BETWEEN_SIGNS)
    found = iter(_solve(problem, points, lambda x: [y for y in solve(x) if y is not None]))
    return next(found) if azimuths else None, next(found) if lengths else None


def rhumb_ends(lines: Any, ell: Any, solve: Callable[[Any], Any]) -> Any:
    """Latitudes and longitudes at the ends of rhumb lines from tensors."""
    from dromic._rhumb_slopes import rhumb_direct_slopes

    engine = partial(_from_start, partial(rhumb_direct_slopes, ell=ell))
    places = (0, None, 1, 2), (3, 6, 4, 5)
    return _solve(_Problem(engine, places, (1.0, 1.0, 1.0, 1.0)), lines, solve)
