"""PyTorch tensors: values, exact gradients, and the transformations of PyTorch."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

import dromic


def test_dromic_does_not_import_torch() -> None:
    code = (
        "import sys, dromic; dromic.rhumb_distance([0.0], 0, 1, 1); print('torch' in sys.modules)"
    )
    found = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert found.stdout.strip() == "False"


torch = pytest.importorskip("torch")

CUSTOM = dromic.Ellipsoid(6_378_137.0, 1.0 / 300.0)
BODIES = (dromic, CUSTOM, dromic.FAI_SPHERE)


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _points(n: int = 40) -> list[Any]:
    rng = np.random.default_rng(20261224)
    limits = ((-80.0, 80.0), (-180.0, 180.0)) * 2
    return [rng.uniform(low, high, n) for low, high in limits]


def _paths(n: int = 40) -> list[Any]:
    rng = np.random.default_rng(20261225)
    lat, lon, _, _ = _points(n)
    return [0.8 * lat, lon, rng.uniform(0.0, 360.0, n), rng.uniform(0.0, 1.0e6, n)]


def _tensors(values: Any, **options: Any) -> list[Any]:
    return [torch.tensor(np.asarray(value), **options) for value in values]


def _functions(body: Any) -> Iterator[tuple[str, Callable[..., Any], list[Any]]]:
    """All functions that take tensors, with arguments for them."""
    pairs, paths = _points(), _paths()
    points, others = np.stack(pairs[:2], axis=1), np.stack(pairs[2:], axis=1)
    for kind in ("rhumb", "geodesic"):
        for name in ("inverse", "distance", "azimuth"):
            yield f"{kind}_{name}", getattr(body, f"{kind}_{name}"), pairs
        yield f"{kind}_direct", getattr(body, f"{kind}_direct"), paths
        if kind == "rhumb" and body is not dromic:
            continue
        cdist, pdist = getattr(body, f"{kind}_cdist"), getattr(body, f"{kind}_pdist")
        yield f"{kind}_cdist", cdist, [points, others[:7]]
        yield f"{kind}_cdist lonlat", lambda a, b, f=cdist: f(a, b, order="lonlat"), [points] * 2
        yield f"{kind}_pdist", pdist, [points]
        yield f"{kind}_pdist condensed", lambda a, f=pdist: f(a, condensed=True), [points]
        for name in ("leg_lengths", "path_length"):
            function = getattr(body, f"{kind}_{name}")
            yield f"{kind}_{name}", function, pairs[:2]
            yield f"{kind}_{name} (N, 2)", function, [points]
        middle = getattr(body, f"{kind}_intermediate")
        ends = [value[0] for value in pairs]
        yield f"{kind}_intermediate", lambda *x, f=middle: f(*x, n_points=5), ends


def _all(result: Any) -> tuple[Any, ...]:
    return result if isinstance(result, tuple) else (result,)


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("gradients", [False, True])
def test_results_are_those_of_numpy_arrays(body: Any, gradients: bool) -> None:
    with np.errstate(invalid="ignore"):
        for name, function, values in _functions(body):
            x = _tensors(values, requires_grad=gradients)
            for got, want in zip(_all(function(*x)), _all(function(*values)), strict=True):
                assert isinstance(got, torch.Tensor), name
                assert got.dtype == torch.float64
                assert got.shape == np.shape(want), name
                assert got.requires_grad == gradients, name
                value = got.detach().numpy()
                size = 3e-8 if np.nanmax(np.abs(want)) > 1000.0 else 2e-13
                np.testing.assert_allclose(value, want, rtol=1e-15, atol=size, err_msg=name)


def test_types_shapes_and_numbers() -> None:
    lat = torch.tensor([10.0, 20.0], dtype=torch.float32)
    s12 = dromic.geodesic_distance(lat, 0.0, [1.0, 2.0], np.array(3.0, dtype=np.float32))
    assert s12.dtype == torch.float32
    want = dromic.geodesic_distance(np.array([10.0, 20.0]), 0.0, np.array([1.0, 2.0]), 3.0)
    np.testing.assert_allclose(s12.numpy(), want, rtol=6e-8)
    # Integers have double precision, and so have double precision arrays beside single ones
    whole = torch.tensor([1, 2])
    assert dromic.rhumb_distance(whole, 0, 5, whole).dtype == torch.float64
    assert dromic.rhumb_distance(lat, 0, 5, np.zeros(2)).dtype == torch.float64
    assert dromic.rhumb_distance(lat.half(), 0, 5, 0).dtype == torch.float32
    # Tensors without dimensions, without elements, and with shapes to broadcast
    single = dromic.geodesic_distance(torch.tensor(1.0, dtype=torch.float64), 0.0, 2.0, 0.0)
    assert single.shape == ()
    assert single.item() == dromic.geodesic_distance(1.0, 0.0, 2.0, 0.0)
    assert dromic.geodesic_distance(torch.empty(0), 0.0, 1.0, 1.0).shape == (0,)
    for gradients in (False, True):
        rows = torch.arange(3.0, dtype=torch.float64, requires_grad=gradients)[:, None]
        wide = dromic.geodesic_inverse(rows, 0.0, 50.0, torch.arange(4.0, dtype=torch.float64))
        assert [value.shape for value in wide] == [(3, 4)] * 3
    # Parameters of a module, parts of tensors, and tensors without gradients inside `no_grad`
    weight = torch.nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    assert dromic.geodesic_path_length(weight).requires_grad
    with torch.no_grad():
        assert not dromic.geodesic_path_length(weight).requires_grad
    flipped = torch.view_as_complex(torch.tensor([[1.0, 2.0]], dtype=torch.float64)).conj().imag
    assert dromic.geodesic_distance(flipped, 0.0, 0.0, 0.0).item() == pytest.approx(221149.45)
    swapped = dromic.from_lonlat(torch.tensor([[1, 2], [3, 4]]))
    assert torch.equal(swapped, torch.tensor([[2, 1], [4, 3]]))
    assert torch.equal(dromic.to_lonlat(swapped), torch.tensor([[1, 2], [3, 4]]))


def test_errors() -> None:
    x = torch.zeros(3)
    with pytest.raises(ValueError, match="threads="):
        dromic.geodesic_distance(x, 0.0, 0.0, 0.0, threads=2)
    with pytest.raises(ValueError, match="out="):
        dromic.rhumb_distance(x, 0.0, 0.0, 0.0, out=np.empty(3))
    for function in (dromic.geodesic_intermediate, dromic.rhumb_intermediate):
        with pytest.raises(ValueError, match="0-D scalar endpoints"):
            function(x, 0.0, 1.0, 1.0, n_points=3)
        with pytest.raises(TypeError, match="max_del_s"):
            function(x[0], 0.0, 1.0, 1.0, max_del_s=1000.0)
    for function in (dromic.geodesic_cdist, dromic.rhumb_cdist):
        with pytest.raises(ValueError, match="shape"):
            function(x, x)


def _slopes(function: Callable[..., Any], values: Any, which: int, **options: Any) -> Any:
    """The derivatives of one result for each coordinate."""
    x = _tensors(values, dtype=torch.float64, requires_grad=True)
    result = _all(function(*x, **options))[which]
    found = torch.autograd.grad(result.sum(), x, allow_unused=True)
    zero = np.zeros(np.shape(values[0]))
    return np.stack([zero if v is None else v.numpy() for v in found], axis=-1)


# Coordinates, and the slopes of the length and both azimuths, from differences with 45 digits
_EXACT: Any = (
    (
        (-4.824802284629914, -68.05418357489636, 3.8782593508785688, -65.78812893983144),
        (-106956.48787800643, -28171.866813111803, 106962.99973809838, 28171.866813111803),
        (1.604282152969986, -6.213002554221653, -1.6220614665607684, 6.213002554221653),
        (1.6241290833121422, -6.204715254470872, -1.6022395811818597, 6.204715254470872),
    ),
    (
        (-4.824802284629914, -68.05418357489636, -4.73777166827483, -68.03144467331195),
        (-106968.28528047541, -28126.758198100677, 106968.94169705531, 28126.758198100677),
        (161.47398325773216, -618.0261152219902, -161.45339395501415, 618.0261152219902),
        (161.47418101423537, -617.9427628141159, -161.453196223746, 617.9427628141159),
    ),
    (
        (23.93270684174004, -68.05418357489636, -24.061445411379566, 110.56743169267715),
        (18666.02645401511, -100348.43822249009, 18019.369819406158, 100348.43822249009),
        (-71.41616762719259, -10.817839303989206, -71.44954324415028, 10.817839303989206),
        (71.37731269176264, 11.217396420350036, 71.39565476367157, -11.217396420350036),
    ),
)


@pytest.mark.parametrize("backend", ["numpy", "auto"])
def test_gradients_of_geodesics_are_exact(backend: Any) -> None:
    x = np.array([row[0] for row in _EXACT]).T
    with dromic.geodesic_backend(backend if backend != "auto" else dromic.get_geodesic_backend()):
        for which, column in ((0, 2), (1, 3), (2, 1)):
            exact = np.array([row[column] for row in _EXACT])
            error = np.abs(_slopes(dromic.geodesic_inverse, x, which) - exact).max(1)
            assert np.all(error <= np.array([5e-15, 5e-15, 1e-12]) * np.abs(exact).max(1))
        exact = np.array([row[1] for row in _EXACT])
        for function in (dromic.geodesic_distance, dromic.geodesic_inverse):
            place = 0 if function is dromic.geodesic_distance else 2
            error = np.abs(_slopes(function, x, place) - exact).max(1)
            assert np.all(error <= 3e-15 * np.abs(exact).max(1))
        exact = np.array([row[2] for row in _EXACT])
        error = np.abs(_slopes(dromic.geodesic_azimuth, x, 0) - exact).max(1)
        assert np.all(error <= np.array([5e-15, 5e-15, 1e-12]) * np.abs(exact).max(1))


# Lines, and the slopes of their results for each argument, from differences with 50 digits
_EXACT_LINES: Any = (
    (
        "rhumb_inverse",
        (-11.773495266668448, -90.05564498053486, -83.18945363077547, 37.501738862806775),
        (0.19204385054311235, 0.22178553002343687, -1.5954564156203994, -0.22178553002343687),
        (115566.16239236388, -34464.89505859224, 101130.32377347823, 34464.89505859224),
    ),
    (
        "rhumb_inverse",
        (-69.00744967154083, 83.67938021197034, -69.00744967154083, -162.59380106271155),
        (1.4050838117174138, 0.0, -1.4050838117174138, 0.0),
        (103359.45606761388, -39996.69023069336, 103359.45606761388, 39996.69023069336),
    ),
    (
        "rhumb_direct",
        (0.0, -102.44949858929111, 260.2201058801641, 1157483.0001697016),
        (0.9999903320232293, 0.0, 0.18004290923228033, -1.536180562386159e-06),
        (0.002757570834846179, 1.0, -0.03050019552561569, -8.856841939143828e-06),
    ),
    (
        "geodesic_direct",
        (39.77424812120009, -90.05564498053486, 56.78737287869056, 67576.04151399966),
        (0.9998755314484641, 0.0, -0.008929591062962627, 4.876914627934918e-06),
        (0.009708532411731738, 1.0, 0.0074906232096859605, 9.860079300925478e-06),
        (0.015105777029331358, 0.0, 1.0047692675863809, 6.351863406867284e-06),
    ),
)


@pytest.mark.parametrize("backend", ["numpy", "auto"])
def test_gradients_of_lines_are_exact(backend: Any) -> None:
    engines = dromic.get_rhumb_backend(), dromic.get_geodesic_backend()
    rhumb, geodesic = engines if backend == "auto" else (backend, backend)
    with dromic.rhumb_backend(rhumb), dromic.geodesic_backend(geodesic):
        for name, x, *exact in _EXACT_LINES:
            values = [np.array([v]) for v in x]
            units = np.array([1.0, 1.0, 1.0, 1.0 if name.endswith("inverse") else 1.1e5])
            for which, want in enumerate(exact):
                error = np.abs(_slopes(getattr(dromic, name), values, which)[0] - want) * units
                assert error.max() <= 2e-15 * np.abs(want * units).max(), (name, which)
                if name.endswith("inverse"):
                    alone = dromic.rhumb_distance if which else dromic.rhumb_azimuth
                    error = np.abs(_slopes(alone, values, 0)[0] - want)
                    assert error.max() <= 2e-15 * np.abs(want).max()


def test_both_ways_to_gradients_agree() -> None:
    """The slopes of the engine, and automatic differentiation of the operations of PyTorch."""
    pairs = [np.concatenate([a, b]) for a, b in zip(_points(500), _special_pairs(), strict=True)]
    paths = [np.concatenate([a, b]) for a, b in zip(_paths(500), _special_paths(), strict=True)]
    for body in (dromic.WGS84, *BODIES[1:], dromic.Ellipsoid(6.4e6, -0.008)):
        for name, x, count in (
            ("geodesic_inverse", pairs, 3),
            ("geodesic_direct", paths, 3),
            ("rhumb_inverse", pairs, 2),
            ("rhumb_direct", paths, 2),
        ):
            # Slopes per meter are small, like those of azimuths per degree for distant points
            units = np.array([1.0, 1.0, 1.0, 1e5 if name.endswith("direct") else 1.0])
            for which in range(count):
                fast = _slopes(getattr(body, name), x, which) * units
                with _operations_of_torch():
                    slow = _slopes(getattr(body, name), x, which) * units
                if name == "geodesic_inverse" and body.f < 0.0:
                    # The operations of PyTorch do not move points at a pole along a meridian
                    fast[x[0] == 90.0, 0] = slow[x[0] == 90.0, 0]
                size = np.maximum(np.abs(slow).max(1), 1.0)
                assert np.all(np.abs(fast - slow).max(1) <= 1e-12 * size), (name, which)


def _special_pairs() -> Any:
    """Pairs along meridians and the equator, at a pole, and with invalid coordinates."""
    return np.array(
        [
            (12.0, 5.0, 60.0, 5.0),
            (60.0, 5.0, 12.0, 5.0),
            (0.0, 0.0, 0.0, 30.0),
            (30.0, 10.0, 30.0, -40.0),
            (90.0, 0.0, 40.0, 30.0),
            (30.0, 0.0, 40.0, 180.0),
            (95.0, 0.0, 40.0, 180.0),
            (0.0, np.nan, 40.0, 180.0),
        ]
    ).T


def _special_paths() -> Any:
    """Lines along meridians, parallels, and the equator, from a pole, and with invalid numbers."""
    return np.array(
        [
            (12.0, 5.0, 0.0, 1e6),
            (12.0, 5.0, 90.0, 1e6),
            (0.0, 5.0, 270.0, 1e6),
            (12.0, 5.0, 60.0, 0.0),
            (12.0, 5.0, 60.0, -1e6),
            (12.0, 725.0, 420.0, 1e6),
            (90.0, 5.0, 180.0, 1e6),
            (90.0, 5.0, 135.0, 1e6),
            (95.0, 5.0, 60.0, 1e6),
            (12.0, np.nan, 60.0, 1e6),
            (12.0, 5.0, np.inf, 1e6),
        ]
    ).T


class _operations_of_torch:
    """Lets the solvers believe that PyTorch records the operations."""

    def __enter__(self) -> None:
        import dromic._torch

        self.module, self.old = dromic._torch, dromic._torch._recording
        self.module._recording = lambda torch: True

    def __exit__(self, *args: object) -> None:
        self.module._recording = self.old


def test_gradients_of_a_single_result() -> None:
    """The other results take no part, and an argument without influence has a gradient of zero."""
    x = _tensors(_paths(5), requires_grad=True)
    for function in (dromic.geodesic_direct, dromic.rhumb_direct):
        for which, factor in ((0, 0.0), (1, 1.0)):
            found = torch.autograd.grad(function(*x)[which].sum(), x)
            assert torch.equal(found[1], torch.full((5,), factor, dtype=torch.float64))
        lat, lon = function(*x)[:2]
        both = torch.autograd.grad([lat, lon], x, [torch.ones(5), 2.0 * torch.ones(5)])
        apart = [torch.autograd.grad(function(*x)[k].sum(), x) for k in (0, 1)]
        for total, first, second in zip(both, *apart, strict=True):
            np.testing.assert_allclose(total, first + 2.0 * second, rtol=1e-15)


def test_invalid_pairs_do_not_spoil_the_other_gradients() -> None:
    lat = torch.tensor([10.0, 95.0, float("nan"), 10.0], dtype=torch.float64)
    start = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    for function in (dromic.geodesic_distance, dromic.rhumb_distance):
        s12 = function(start, 0.0, lat, 10.0)
        assert torch.isnan(s12).tolist() == [False, True, True, False]
        found = torch.autograd.grad(torch.nansum(s12), start)[0]
        alone = torch.autograd.grad(function(start, 0.0, 10.0, 10.0), start)[0]
        assert found.item() == pytest.approx(2.0 * alone.item(), rel=1e-15)


@pytest.mark.parametrize("name", ["inverse", "distance", "azimuth", "direct"])
@pytest.mark.parametrize("kind", ["geodesic", "rhumb"])
def test_first_and_second_derivatives_pass_the_checks_of_torch(kind: str, name: str) -> None:
    function = getattr(dromic, f"{kind}_{name}")
    values = _paths(5) if name == "direct" else _points(5)
    if name == "direct":
        values[3] = values[3] / 1e5 + 1.0
        given = function
        function = lambda lat, lon, azi, way: given(lat, lon, azi, 1e5 * way)  # noqa: E731

    def scaled(*x: Any) -> tuple[Any, ...]:
        """Lengths in thousands of kilometers, which fit the tolerances for degrees."""
        return tuple(y * 1e-6 if y.detach().abs().max() > 1e4 else y for y in _all(function(*x)))

    x = _tensors(values, requires_grad=True)
    options: Any = {"eps": 1e-5, "nondet_tol": 0.0}
    assert torch.autograd.gradcheck(scaled, x, atol=1e-7, rtol=1e-6, **options)
    assert torch.autograd.gradgradcheck(scaled, x, atol=1e-6, rtol=1e-4, **options)


def test_second_derivatives_of_the_length_are_symmetric() -> None:
    x = _tensors(_points(), requires_grad=True)
    first = torch.autograd.grad(dromic.geodesic_distance(*x).sum(), x, create_graph=True)
    second = [torch.autograd.grad(v.sum(), x, retain_graph=True) for v in first]
    matrix = np.array([[v.numpy() for v in row] for row in second])
    gap = np.abs(matrix - matrix.transpose(1, 0, 2)).max((0, 1))
    assert np.all(gap <= 1e-12 * np.abs(matrix).max((0, 1)))


def test_second_derivatives_follow_the_slopes_next_to_a_point() -> None:
    """Quotients of differences of the slopes, which the engine computes, give the same numbers."""
    way, step = np.array([0.6, -0.5, 0.4, 0.7]), 2e-3
    for which in range(3):
        x = _tensors(_points(), requires_grad=True)
        result = dromic.geodesic_inverse(*x)[which]
        first = torch.autograd.grad(result.sum(), x, create_graph=True)
        along = sum(w * v.sum() for w, v in zip(way.tolist(), first, strict=True))
        second = np.stack([v.numpy() for v in torch.autograd.grad(along, x)], axis=-1)
        want = 0.0
        for steps, weight in ((-2, 1.0), (-1, -8.0), (1, 8.0), (2, -1.0)):
            moved = [v + steps * step * w for v, w in zip(_points(), way, strict=True)]
            slopes = _slopes(dromic.geodesic_inverse, moved, which)
            want = want + weight / (12.0 * step) * slopes
        error = np.linalg.norm(second - want, axis=1) / np.linalg.norm(want, axis=1)
        assert np.all(error < 1e-9), which


def test_transformations_of_functions() -> None:
    from torch.func import grad, hessian, jacfwd, jacrev, vmap

    everything = (0, 1, 2, 3)
    for name in ("geodesic_distance", "rhumb_distance", "geodesic_azimuth", "rhumb_azimuth"):
        function = getattr(dromic, name)
        x = _tensors(_points(8))
        want = _slopes(function, _points(8), 0)
        for transformed in (grad, jacrev, jacfwd):
            slopes = vmap(transformed(function, argnums=everything))(*x)
            got = torch.stack(slopes, dim=-1).numpy()
            np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-13 * np.abs(want).max())
        second = vmap(hessian(function))(*x)
        leaf = x[0].clone().requires_grad_()
        first = torch.autograd.grad(function(leaf, *x[1:]).sum(), leaf, create_graph=True)[0]
        exact = torch.autograd.grad(first.sum(), leaf)[0]
        np.testing.assert_allclose(second.numpy(), exact.numpy(), rtol=1e-9)


def test_forward_mode() -> None:
    from torch.autograd import forward_ad

    x = _tensors(_points())
    with forward_ad.dual_level():
        moved = [forward_ad.make_dual(v, torch.ones_like(v)) for v in x]
        slope = forward_ad.unpack_dual(dromic.geodesic_distance(*moved)).tangent
    want = _slopes(dromic.geodesic_distance, _points(), 0).sum(1)
    np.testing.assert_allclose(slope.numpy(), want, rtol=0.0, atol=1e-9)


def test_other_devices_need_no_values() -> None:
    """Tensors of the device `meta` have no values, so none can be looked at on the way."""
    for name, function, values in _functions(dromic):
        for gradients in (False, True):
            x = _tensors(values, device="meta", requires_grad=gradients)
            for got, want in zip(_all(function(*x)), _all(function(*values)), strict=True):
                assert got.device.type == "meta", name
                assert got.shape == np.shape(want), name
                assert got.requires_grad == gradients
    # Beside them, a single number may lie in main memory
    far = torch.zeros(3, dtype=torch.float64, device="meta")
    for number in (torch.tensor(1.0), torch.tensor(2), 3.0):
        assert dromic.rhumb_distance(number, far, far, far).device.type == "meta"
        assert dromic.geodesic_inverse(far, far, number, far)[0].device.type == "meta"


def test_compiled_functions() -> None:
    """The whole function becomes one graph."""
    pairs = _points(20)
    for function in (dromic.geodesic_inverse, dromic.rhumb_inverse):
        compiled = torch.compile(function, backend="eager", fullgraph=True)
        x = _tensors(pairs)
        for k, (got, want) in enumerate(zip(compiled(*x), function(*x), strict=True)):
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-15, atol=6e-14)
            slopes = _slopes(function, pairs, k)
            np.testing.assert_allclose(_slopes(compiled, pairs, k), slopes, rtol=1e-9)


class _Lengths(torch.nn.Module):  # type: ignore[misc]
    """The lengths of a path along geodesics and along rhumb lines."""

    def forward(self, lat: Any, lon: Any) -> Any:
        return dromic.geodesic_path_length(lat, lon) + dromic.rhumb_path_length(lat, lon)


@pytest.mark.parametrize("strict", [False, True])
def test_exported_programs(strict: bool) -> None:
    """An exported program holds the operations, not the results for the example."""
    lat, lon = _tensors([value[:9] for value in _points()[:2]])
    program = torch.export.export(_Lengths(), (lat, lon), strict=strict).module()
    for x in ((lat, lon), (0.5 * lat, lon + 1.0)):
        assert program(*x).item() == pytest.approx(_Lengths()(*x).item(), rel=1e-15)


@pytest.mark.parametrize("reentrant", [False, True])
def test_checkpoints(reentrant: bool) -> None:
    """A checkpoint computes the results again for the gradients, and hands them out once."""
    from torch.utils.checkpoint import checkpoint

    x = _tensors([value[:9] for value in _points()[:2]], requires_grad=True)
    _Lengths()(*x).backward()
    y = [value.detach().requires_grad_() for value in x]
    checkpoint(_Lengths(), *y, use_reentrant=reentrant).backward()
    for a, b in zip(x, y, strict=True):
        assert torch.equal(a.grad, b.grad)


def test_a_step_along_the_gradient_makes_a_path_shorter() -> None:
    lat = torch.tensor([0.0, 5.0, 0.0], dtype=torch.float64, requires_grad=True)
    lon = torch.tensor([0.0, 20.0, 40.0], dtype=torch.float64)
    length = dromic.geodesic_path_length(lat, lon)
    (slope,) = torch.autograd.grad(length, lat)
    assert slope[1] > 0.0
    shorter = dromic.geodesic_path_length(lat - 1e-5 * slope * torch.tensor([0.0, 1.0, 0.0]), lon)
    assert shorter < length
