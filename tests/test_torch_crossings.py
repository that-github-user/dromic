"""Crossings of geodesics and rhumb lines for PyTorch tensors, with exact gradients."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
from typing import Any

import numpy as np
import pytest
from tests._exact_crossing_slopes import BETWEEN_POINTS, UP_TO_CROSSINGS

import dromic

torch = pytest.importorskip("torch")

CUSTOM = dromic.Ellipsoid(6_378_137.0, 1.0 / 300.0)
BODIES = (dromic, CUSTOM, dromic.FAI_SPHERE, dromic.Ellipsoid(6.4e6, -0.008))


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class _engine:
    """All lines come from the same engine."""

    def __init__(self, name: str) -> None:
        rhumb, geodesic = dromic.get_rhumb_backend(), dromic.get_geodesic_backend()
        if name == "numpy":
            rhumb, geodesic = "numpy", "numpy"
        self.contexts = dromic.rhumb_backend(rhumb), dromic.geodesic_backend(geodesic)

    def __enter__(self) -> None:
        for context in self.contexts:
            context.__enter__()

    def __exit__(self, *args: Any) -> None:
        for context in self.contexts:
            context.__exit__(*args)


ENGINES = pytest.mark.parametrize("engine", ["numpy", "auto"])


def _lines(n: int = 60) -> list[Any]:
    """Starts and azimuths of geodesics, and of rhumb lines."""
    rng = np.random.default_rng(20261224)
    lat_g, lat_r = np.degrees(np.arcsin(rng.uniform(-0.95, 0.95, (2, n))))
    lon_g, lon_r = rng.uniform(-180.0, 180.0, (2, n))
    azi_g, azi_r = rng.uniform(0.0, 360.0, (2, n))
    return [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r]


def _ends(n: int = 60) -> list[Any]:
    """End points of geodesics and of rhumb lines in the same region. Some of them cross."""
    rng = np.random.default_rng(20261225)
    lat, lon, size = rng.uniform(-60.0, 60.0, n), rng.uniform(-180.0, 180.0, n), 20.0
    return [c + size * rng.uniform(-1.0, 1.0, n) for c in (lat, lon) * 4]


ARCS = [45.0, -60.0, 45.0, 60.0, 52.0, -60.0, 52.0, 60.0]
"""A geodesic that crosses a parallel twice."""
SPIRAL = [0.0, 0.0, 45.0, 20.0, 0.0, 80.0]


def _functions(body: Any) -> Iterator[tuple[str, Callable[..., Any], list[Any]]]:
    """All functions for crossings, with arguments for them."""
    lines, least = _lines(), np.linspace(0.0, 2e7, 60)
    yield "closest", body.geodesic_rhumb_intersect, lines
    yield "next", body.geodesic_rhumb_intersect_next, lines
    yield "next beyond", lambda *x: body.geodesic_rhumb_intersect_next(*x, least), lines
    yield "segments", body.geodesic_rhumb_segment_intersect, _ends()
    yield "all of two segments", body.geodesic_rhumb_segment_intersections, ARCS
    yield "all within", lambda *x: body.geodesic_rhumb_intersections_within(*x, 9e7), SPIRAL


def _tensors(values: Any, **options: Any) -> list[Any]:
    return [torch.tensor(np.asarray(value), **options) for value in values]


def _slopes(function: Callable[..., Any], values: Any, **options: Any) -> Any:
    """The derivatives of all results, for each coordinate."""
    x = _tensors(values, dtype=torch.float64, requires_grad=True)
    results = function(*x)
    one = [torch.ones_like(result) for result in results]
    if x[0].ndim < results[0].ndim:
        # One pair of lines with many crossings
        rows = [
            [[v.item() for v in torch.autograd.grad(y, x, retain_graph=True)] for y in result]
            for result in results
        ]
        return np.moveaxis(np.array(rows), 2, 1)
    options = {"retain_graph": True, "allow_unused": True, "materialize_grads": True, **options}
    found = [torch.autograd.grad(y, x, v, **options) for y, v in zip(results, one, strict=True)]
    return np.array([[v.detach().numpy() for v in row] for row in found])


def _gap(got: Any, want: Any) -> Any:
    """Differences of the slopes of each result over the largest of them."""
    size = np.abs(want).max(1)
    return np.abs(got - want).max(1) / np.where(size == 0.0, 1.0, size)


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("gradients", [False, True])
def test_results_are_those_of_numpy_arrays(body: Any, gradients: bool) -> None:
    for name, function, values in _functions(body):
        found, exact = function(*_tensors(values, requires_grad=gradients)), function(*values)
        assert len(found) == len(exact) == 4
        for got, want in zip(found, exact, strict=True):
            assert isinstance(got, torch.Tensor), name
            assert got.dtype == torch.float64
            assert got.requires_grad == gradients, name
            np.testing.assert_array_equal(got.detach().numpy(), want, err_msg=name)


def test_types_shapes_and_numbers() -> None:
    lat = torch.tensor([10.0, 20.0], dtype=torch.float32, requires_grad=True)
    for function in (dromic.geodesic_rhumb_intersect, dromic.geodesic_rhumb_intersect_next):
        found = function(lat, 0.0, 45, 5.0, [20.0, 21.0], torch.tensor(300))
        want = function(np.array([10.0, 20.0]), 0.0, 45.0, 5.0, np.array([20.0, 21.0]), 300.0)
        assert [v.dtype for v in found] == [torch.float32] * 4
        for a, b in zip(found, want, strict=True):
            np.testing.assert_allclose(a.detach().numpy(), b, rtol=6e-8)
    # The slopes have the type of the coordinates, and are as exact as this type allows
    slope = torch.autograd.grad(found[2].sum(), lat)[0]
    double = lat.detach().double().requires_grad_()
    other = [0.0, 45, 5.0, [20.0, 21.0], 300]
    exact = torch.autograd.grad(function(double, *other)[2].sum(), double)[0]
    assert slope.dtype == torch.float32
    np.testing.assert_allclose(slope.numpy(), exact.numpy(), rtol=6e-8)
    # Integers have double precision, and so have double precision arrays beside single ones
    whole = torch.tensor([1, 2])
    assert dromic.geodesic_rhumb_intersect(whole, 0, 45, 5, 20, 300)[0].dtype == torch.float64
    assert function(lat, 0.0, np.full(2, 45.0), 5.0, 20.0, 300.0)[0].dtype == torch.float64
    # Tensors without dimensions, without elements, and with shapes to broadcast
    numbers = [10.0, 0.0, 45.0, 5.0, 20.0, 300.0]
    single = dromic.geodesic_rhumb_intersect(torch.tensor(10.0).double(), *numbers[1:])
    assert [v.shape for v in single] == [()] * 4
    assert tuple(v.item() for v in single) == dromic.geodesic_rhumb_intersect(*numbers)
    assert dromic.geodesic_rhumb_intersect(torch.empty(0), *numbers[1:])[3].shape == (0,)
    rows = torch.arange(3.0, dtype=torch.float64, requires_grad=True)[:, None]
    wide = dromic.geodesic_rhumb_intersect(rows, 0.0, 45.0, torch.arange(4.0), 20.0, 300.0)
    assert [v.shape for v in wide] == [(3, 4)] * 4
    assert torch.autograd.grad(wide[2].sum(), rows)[0].shape == (3, 1)
    with torch.no_grad():
        assert not dromic.geodesic_rhumb_intersect(rows, *numbers[1:])[0].requires_grad
    # A part of a complex number that is known with the wrong sign only
    flipped = torch.view_as_complex(torch.tensor([[1.0, 2.0]], dtype=torch.float64)).conj().imag
    found = dromic.geodesic_rhumb_intersect(flipped, *numbers[1:])
    assert found[0].item() == dromic.geodesic_rhumb_intersect(-2.0, *numbers[1:])[0]


def test_errors() -> None:
    x = torch.zeros(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="broadcast"):
        dromic.geodesic_rhumb_intersect(x, 0.0, 1.0, torch.zeros(2), 0.0, 1.0)
    with pytest.raises(ValueError, match="threads"):
        dromic.geodesic_rhumb_intersect(x, 0.0, 1.0, x, 0.0, 1.0, threads=0)
    with pytest.raises(ValueError, match="single numbers"):
        dromic.geodesic_rhumb_segment_intersections(x, *ARCS[1:])
    with pytest.raises(ValueError, match="single numbers"):
        dromic.geodesic_rhumb_intersections_within(x, *SPIRAL[1:], 9e7)
    with pytest.raises(NotImplementedError, match="differs from pair to pair"):
        torch.func.vmap(lambda a: dromic.geodesic_rhumb_segment_intersections(a, *ARCS[1:]))(x)


# Starts of the lines in the first four rows of the table
_STARTS = ((-70.0, -60.0), (12.5, -33.0), (10.0, -20.0), (5.0, 40.0))


@ENGINES
def test_gradients_are_exact(engine: str) -> None:
    with _engine(engine):
        for lons, (up_to, table) in zip(_STARTS, UP_TO_CROSSINGS, strict=False):
            lat_g, azi_g, s_g, lat_r, azi_r, _ = up_to
            values = [np.array([v]) for v in (lat_g, lons[0], azi_g, lat_r, lons[1], azi_r)]
            following = partial(dromic.geodesic_rhumb_intersect_next, s_geod_min=s_g - 1.0)
            for function in (dromic.geodesic_rhumb_intersect, following):
                error = _gap(_slopes(function, values), np.array(table)[..., None])
                assert error.max() <= 4e-15, up_to


@ENGINES
def test_gradients_for_end_points_are_exact(engine: str) -> None:
    with _engine(engine):
        # The slopes for the last lines, 10 km long, are as exact as positions along them
        for (x, table), limit in zip(BETWEEN_POINTS, (2e-15, 2e-15, 4e-13), strict=True):
            # The last crossing, which is the only one in two cases
            want = np.array(table)[..., None]
            found = _slopes(dromic.geodesic_rhumb_segment_intersections, x)
            assert _gap(found[..., -1:], want).max() <= limit, x
            if found.shape[2] == 1:
                values = [np.array([v]) for v in x]
                alone = _slopes(dromic.geodesic_rhumb_segment_intersect, values)
                assert _gap(alone, want).max() <= limit, x


@pytest.mark.parametrize("body", BODIES)
def test_gradients_match_differences(body: Any) -> None:
    for name, function, values in _functions(body):
        found, step = _slopes(function, values), 1e-6
        want = np.zeros_like(found)
        for k in range(len(values)):
            up, down = (
                np.array(function(*(v + d * (i == k) for i, v in enumerate(values))))
                for d in (step, -step)
            )
            change = up - down
            change[:2] -= 360.0 * np.round(change[:2] / 360.0)
            want[:, k] = change / (2.0 * step)
        missing = np.isnan(function(*values)[0])
        assert np.all(found[..., missing] == 0.0), name
        # Close to a contact, and where another crossing is the first one, differences are no slopes
        calm = np.isfinite(want).all((0, 1)) & (np.abs(want[:2]) < 30.0).all((0, 1))
        assert calm.sum() >= (~missing).sum() - 6, name
        assert np.all(_gap(found, want)[..., calm] <= 1e-5), name


def _special() -> Any:
    """Parallels, meridians, the equator, poles, lines that touch, and invalid numbers."""
    return np.array(
        [
            (30.0, 0.0, 62.0, 38.0, 30.0, 90.0),
            (30.0, 0.0, 62.0, 38.0, 30.0, 270.0),
            (52.0, 0.0, 100.0, -20.0, 30.0, 0.0),
            (0.0, 0.0, 90.0, 25.0, 30.0, 200.0),
            (20.0, 5.0, 40.0, 20.0, 5.0, 75.0),
            (50.0, 0.0, 0.0, 10.0, 40.0, 300.0),
            (30.0, 0.0, 430.0, 30.0, 730.0, -500.0),
            (90.0, 10.0, 135.0, 50.0, 40.0, 45.0),
            (-90.0, 10.0, 30.0, -50.0, 40.0, 145.0),
            (60.0, 0.0, 100.0, 90.0, 40.0, 180.0),
            (-60.0, 0.0, 80.0, -90.0, 40.0, 0.0),
            (60.0, 0.0, 100.0, 90.0, 40.0, 135.0),
            (0.0, 0.0, 90.0, 0.0, 40.0, 90.0),
            (0.0, 0.0, 0.0, 30.0, 10.0, 0.0),
            (35.0, 20.0, 0.0, 10.0, 20.0, 0.0),
            (95.0, 0.0, 0.0, 30.0, 10.0, 0.0),
            (35.0, np.nan, 45.0, 45.0, 10.0, 135.0),
            (35.0, 0.0, 45.0, 45.0, 10.0, np.inf),
        ]
    ).T


@ENGINES
@pytest.mark.parametrize("body", BODIES)
def test_both_ways_to_gradients_agree(engine: str, body: Any) -> None:
    """The slopes of the engine, and operations of PyTorch, which higher derivatives need."""
    lines = [np.concatenate([a, b]) for a, b in zip(_lines(400), _special(), strict=True)]
    with _engine(engine):
        for function, x in (
            (body.geodesic_rhumb_intersect, lines),
            (body.geodesic_rhumb_intersect_next, lines),
            (body.geodesic_rhumb_segment_intersect, _ends(400)),
        ):
            fast, slow = _slopes(function, x), _slopes(function, x, create_graph=True)
            assert np.all(np.isfinite(fast)) and np.all(np.isfinite(slow))
            large = np.maximum(1.0, np.abs(fast[:2]).max((0, 1)))
            assert np.all(_gap(slow, fast) <= 5e-14 * large)


def test_missing_crossings_do_not_spoil_the_other_gradients() -> None:
    lat = torch.tensor([10.0, 95.0, float("nan"), 10.0], dtype=torch.float64)
    start = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
    lat_, *_ = dromic.geodesic_rhumb_intersect(start, 0.0, 45.0, lat, 20.0, 300.0)
    assert torch.isnan(lat_).tolist() == [False, True, True, False]
    found = torch.autograd.grad(torch.nansum(lat_), start)[0]
    alone = dromic.geodesic_rhumb_intersect(start, 0.0, 45.0, 10.0, 20.0, 300.0)[0]
    assert found.item() == pytest.approx(2.0 * torch.autograd.grad(alone, start)[0].item())
    # Lines without a crossing have no list of them
    lats, *_ = dromic.geodesic_rhumb_intersections_within(start, *SPIRAL[1:], 1.0)
    assert lats.shape == (0,)
    assert torch.autograd.grad(lats.sum(), start)[0].item() == 0.0


def test_the_least_length_has_no_influence() -> None:
    x = _tensors(_lines(5), requires_grad=True)
    least = torch.full((5,), 1e6, dtype=torch.float64, requires_grad=True)
    s_geod = dromic.geodesic_rhumb_intersect_next(*x, least)[2]
    assert torch.autograd.grad(s_geod.nansum(), least, allow_unused=True)[0] is None


@pytest.mark.parametrize("name", ["closest", "segments"])
def test_first_and_second_derivatives_pass_the_checks_of_torch(name: str) -> None:
    _, given, values = next(f for f in _functions(dromic) if f[0] == name)
    crossing = np.flatnonzero(np.isfinite(given(*values)[0]))[:4]
    x = _tensors([v[crossing] for v in values], requires_grad=True)

    def scaled(*x: Any) -> tuple[Any, ...]:
        """Lengths in thousands of kilometers, which fit the tolerances for degrees."""
        lat, lon, s_geod, s_rhumb = given(*x)
        return lat, lon, 1e-6 * s_geod, 1e-6 * s_rhumb

    options: Any = {"eps": 1e-5, "nondet_tol": 0.0}
    assert torch.autograd.gradcheck(scaled, x, atol=1e-6, rtol=1e-5, **options)
    assert torch.autograd.gradgradcheck(scaled, x, atol=1e-5, rtol=1e-4, **options)


def test_transformations_of_functions() -> None:
    from torch.func import grad, hessian, jacfwd, jacrev, vmap

    function, values = dromic.geodesic_rhumb_intersect, _lines(8)
    x, want = _tensors(values), _slopes(function, values)
    everything = tuple(range(6))
    for transformed in (jacrev, jacfwd):
        found = vmap(transformed(function, argnums=everything))(*x)
        got = np.array([[v.numpy() for v in row] for row in found])
        assert np.all(_gap(got, want) <= 1e-13)
    length = lambda *x: function(*x)[2]  # noqa: E731
    slopes = vmap(grad(length, argnums=everything))(*x)
    assert np.all(_gap(np.array([[v.numpy() for v in slopes]]), want[2:3]) <= 1e-13)
    second = vmap(hessian(length))(*x)
    leaf = x[0].clone().requires_grad_()
    first = torch.autograd.grad(length(leaf, *x[1:]).sum(), leaf, create_graph=True)[0]
    exact = torch.autograd.grad(first.sum(), leaf)[0]
    np.testing.assert_allclose(second.numpy(), exact.numpy(), rtol=1e-9)
    # Batches of tensors with different numbers of dimensions, in any place
    rows, starts = torch.rand(3, 5, dtype=torch.float64), torch.rand(5, dtype=torch.float64)
    lats = vmap(lambda a, b: length(a, 0.0, 45.0, b, starts[0], 300.0), in_dims=(1, 0))
    want = length(rows.T, 0.0, 45.0, starts[:, None], starts[0], 300.0)
    assert torch.equal(lats(rows, starts), want)


def test_forward_mode() -> None:
    from torch.autograd import forward_ad

    for name, function, values in _functions(dromic):
        with forward_ad.dual_level():
            moved = [forward_ad.make_dual(v, torch.ones_like(v)) for v in _tensors(values)]
            found = [forward_ad.unpack_dual(v).tangent.numpy() for v in function(*moved)]
        slopes = _slopes(function, values)
        size = np.maximum(np.abs(slopes).max(1), 1.0)
        assert np.all(np.abs(np.array(found) - slopes.sum(1)) <= 1e-13 * size), name


def test_compiled_functions() -> None:
    x = _tensors(_lines(20), requires_grad=True)
    y = _tensors([v[::-1].copy() for v in _lines(20)], requires_grad=True)
    compiled = torch.compile(dromic.geodesic_rhumb_intersect, backend="eager")
    for lines in (x, y):
        got, want = compiled(*lines), dromic.geodesic_rhumb_intersect(*lines)
        for a, b in zip(got, want, strict=True):
            np.testing.assert_array_equal(a.detach().numpy(), b.detach().numpy())
        found, exact = (torch.autograd.grad(v[2].nansum(), lines) for v in (got, want))
        assert all(torch.equal(a, b) for a, b in zip(found, exact, strict=True))
