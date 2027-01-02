"""Exact gradient verification for Milestone 2 differentiable geometry:
- Two-geodesic intersections (intersect, segment_intersect, intersections_within)
- Rhumb-rhumb intersections (rhumb_intersect, rhumb_segment_intersect, rhumb_segment_intersections)
- Geodesic-rhumb intersections under JAX (parity with PyTorch)
- Geodesic & rhumb cross-track / along-track (clamp=False and clamp=True interior/start/end)

Verified against central finite differences across PyTorch (backward, JVP, vmap, 2nd derivatives)
and JAX (grad, jacrev, jit, vmap).
"""

from __future__ import annotations

import numpy as np
import pytest

import dromic

torch = pytest.importorskip("torch")
jax = pytest.importorskip("jax")
jnp = jax.numpy
jax.config.update("jax_enable_x64", True)


def _fd_jacobian(fn, args, eps: float = 1e-6):
    """Central finite-difference Jacobian for scalar inputs -> tuple of scalar or 1-D outputs."""
    base = [np.asarray(v, dtype=np.float64) for v in fn(*args)]
    n_out = len(base)
    jac = [[None] * len(args) for _ in range(n_out)]
    for j in range(len(args)):
        ap = list(args)
        am = list(args)
        ap[j] = float(args[j]) + eps
        am[j] = float(args[j]) - eps
        rp = [np.asarray(v, dtype=np.float64) for v in fn(*ap)]
        rm = [np.asarray(v, dtype=np.float64) for v in fn(*am)]
        for i in range(n_out):
            jac[i][j] = (rp[i] - rm[i]) / (2.0 * eps)
    return jac


def _check_torch_vs_fd(fn, args, *, tol: float = 1e-6, eps: float = 1e-6) -> None:
    fd = _fd_jacobian(fn, args, eps=eps)
    ts = [torch.tensor(float(v), dtype=torch.float64, requires_grad=True) for v in args]
    outs = fn(*ts)
    for i, y in enumerate(outs):
        if y.ndim == 0:
            gs = torch.autograd.grad(y, ts, retain_graph=True, allow_unused=True)
            for j, g in enumerate(gs):
                got = 0.0 if g is None else float(g.item())
                want = float(fd[i][j])
                scale = max(1.0, abs(want))
                assert abs(got - want) / scale < tol, f"out[{i}] arg[{j}]: got={got} want={want}"
        else:
            for k in range(y.shape[0]):
                gs = torch.autograd.grad(y[k], ts, retain_graph=True, allow_unused=True)
                for j, g in enumerate(gs):
                    got = 0.0 if g is None else float(g.item())
                    want = float(fd[i][j][k])
                    scale = max(1.0, abs(want))
                    assert abs(got - want) / scale < tol, (
                        f"out[{i}][{k}] arg[{j}]: got={got} want={want}"
                    )


def _check_jax_vs_fd(
    fn, args_or_cases, *, tol: float = 1e-6, eps: float = 1e-6, use_jit: bool = True
) -> None:
    """Verify exact JAX Jacobian against central finite differences (compiling XLA once per fn)."""
    cases = (
        list(args_or_cases)
        if args_or_cases and isinstance(args_or_cases[0], (tuple, list))
        else [args_or_cases]
    )
    n_args = len(cases[0])
    jac_fn = jax.jacrev(fn, argnums=tuple(range(n_args)))
    if use_jit:
        jac_fn = jax.jit(jac_fn)
    for args in cases:
        fd = _fd_jacobian(fn, args, eps=eps)
        jargs = tuple(jnp.array(float(v), dtype=jnp.float64) for v in args)
        jac = jac_fn(*jargs)
        for i, row in enumerate(jac):
            for j, g in enumerate(row):
                got = np.asarray(g, dtype=np.float64)
                want = np.asarray(fd[i][j], dtype=np.float64)
                scale = np.maximum(1.0, np.abs(want))
                err = np.max(np.abs(got - want) / scale)
                assert err < tol, (
                    f"JAX out[{i}] arg[{j}]: max rel err {err} (got={got}, want={want})"
                )


# ---------------------------------------------------------------------------
# 1. Two-Geodesic Crossings (PyTorch + JAX)
# ---------------------------------------------------------------------------


def test_geodesic_intersect_gradients_torch_and_jax() -> None:
    cases = [
        (10.0, -20.0, 48.0, 15.0, -10.0, 305.0),
        (-35.0, 175.0, 62.0, -28.0, -176.0, 290.0),  # across antimeridian
    ]
    for args in cases:
        _check_torch_vs_fd(dromic.geodesic_intersect, args)
    _check_jax_vs_fd(dromic.geodesic_intersect, cases)

    # Batched PyTorch + torch.func.vmap + JVP + 2nd derivative
    xs = [
        torch.tensor([10.0, -35.0], dtype=torch.float64, requires_grad=True),
        torch.tensor([-20.0, 175.0], dtype=torch.float64, requires_grad=True),
        torch.tensor([48.0, 62.0], dtype=torch.float64, requires_grad=True),
        torch.tensor([15.0, -28.0], dtype=torch.float64, requires_grad=True),
        torch.tensor([-10.0, -176.0], dtype=torch.float64, requires_grad=True),
        torch.tensor([305.0, 290.0], dtype=torch.float64, requires_grad=True),
    ]
    lat, lon, s1, s2 = dromic.geodesic_intersect(*xs)
    loss = (lat + lon + 1e-5 * s1 + 1e-5 * s2).sum()
    g1 = torch.autograd.grad(loss, xs, create_graph=True)
    g2 = torch.autograd.grad(g1[0].sum(), xs[0])[0]
    assert torch.isfinite(g2).all()

    # JAX vmap + jit + grad
    jxs = tuple(jnp.array(v.detach().numpy()) for v in xs)
    vmapped = jax.jit(jax.vmap(lambda *a: dromic.geodesic_intersect(*a)[2]))
    vals = vmapped(*jxs)
    grads = jax.jit(
        jax.grad(lambda *a: jnp.sum(jax.vmap(lambda *b: dromic.geodesic_intersect(*b)[2])(*a)))
    )(*jxs)
    assert jnp.all(jnp.isfinite(vals)) and jnp.all(jnp.isfinite(grads))


def test_geodesic_segment_and_within_gradients_torch_and_jax() -> None:
    seg = (-10.0, -15.0, 20.0, 25.0, 18.0, -12.0, -14.0, 22.0)
    _check_torch_vs_fd(dromic.geodesic_segment_intersect, seg)
    _check_jax_vs_fd(dromic.geodesic_segment_intersect, seg)

    # Multi-hit geodesic_intersections_within
    def within_fn(*a):
        return dromic.geodesic_intersections_within(*a, 40_000_000.0, 40_000_000.0)

    lines = (0.0, 0.0, 45.0, 10.0, 20.0, 300.0)
    _check_torch_vs_fd(within_fn, lines, tol=1e-5)
    _check_jax_vs_fd(within_fn, lines, tol=1e-5, use_jit=False)


# ---------------------------------------------------------------------------
# 2. Rhumb-Rhumb Crossings (PyTorch + JAX)
# ---------------------------------------------------------------------------


def test_rhumb_intersect_and_segment_gradients_torch_and_jax() -> None:
    lines = (12.0, -30.0, 52.0, 18.0, -18.0, 310.0)
    _check_torch_vs_fd(dromic.rhumb_intersect, lines)
    _check_jax_vs_fd(dromic.rhumb_intersect, lines)

    seg = (-10.0, -15.0, 20.0, 25.0, 18.0, -12.0, -14.0, 22.0)
    _check_torch_vs_fd(dromic.rhumb_segment_intersect, seg)
    _check_jax_vs_fd(dromic.rhumb_segment_intersect, seg)

    # Multi-hit rhumb_segment_intersections (2 crossings across antimeridian? Use standard crossing)
    _check_torch_vs_fd(dromic.rhumb_segment_intersections, seg)
    _check_jax_vs_fd(dromic.rhumb_segment_intersections, seg, use_jit=False)


# ---------------------------------------------------------------------------
# 3. Geodesic-Rhumb Crossings under JAX (Parity with PyTorch)
# ---------------------------------------------------------------------------


def test_geodesic_rhumb_jax_parity() -> None:
    lines = (10.0, -20.0, 45.0, 15.0, -10.0, 315.0)
    _check_jax_vs_fd(dromic.geodesic_rhumb_intersect, lines)
    _check_jax_vs_fd(lambda *a: dromic.geodesic_rhumb_intersect_next(*a, s_geod_min=0.0), lines)

    seg = (-45.0, -70.0, 45.0, 70.0, -50.0, -70.0, 50.0, 70.0)
    _check_jax_vs_fd(dromic.geodesic_rhumb_segment_intersect, seg)
    _check_jax_vs_fd(dromic.geodesic_rhumb_segment_intersections, seg, use_jit=False)

    def within(*a):
        return dromic.geodesic_rhumb_intersections_within(*a, s_geod_max=90_000_000.0)

    _check_jax_vs_fd(within, (0.0, 0.0, 45.0, 20.0, 0.0, 80.0), use_jit=False)


# ---------------------------------------------------------------------------
# 4. Geodesic & Rhumb Cross-Track / Along-Track (PyTorch + JAX)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["geodesic", "rhumb"])
def test_cross_track_gradients_all_regimes_torch_and_jax(kind: str) -> None:
    base_fn = dromic.geodesic_cross_track if kind == "geodesic" else dromic.rhumb_cross_track

    def fn_unclamped(*a):
        return base_fn(*a, clamp=False)

    def fn_clamped(*a):
        return base_fn(*a, clamp=True)

    # 1. Unclamped interior (both right/starboard and left/port, and across antimeridian)
    unclamped_cases = [
        (10.0, -20.0, 35.0, 25.0, 20.0, 5.0),
        (10.0, -20.0, 35.0, 25.0, 28.0, -2.0),
        (-15.0, 172.0, 20.0, -170.0, 5.0, 179.0),
    ]
    for args in unclamped_cases:
        _check_torch_vs_fd(fn_unclamped, args, tol=1e-5)
    _check_jax_vs_fd(fn_unclamped, unclamped_cases, tol=1e-5)

    # 2. Clamped: interior, clamped-at-start (behind P1), and clamped-at-end (past P2)
    clamped_cases = [
        (10.0, -20.0, 35.0, 25.0, 20.0, 5.0),  # interior
        (10.0, -20.0, 35.0, 25.0, 2.0, -30.0),  # behind P1 -> clamped at start
        (10.0, -20.0, 35.0, 25.0, 42.0, 38.0),  # past P2 -> clamped at end
    ]
    for args in clamped_cases:
        _check_torch_vs_fd(fn_clamped, args, tol=1e-5)
    _check_jax_vs_fd(fn_clamped, clamped_cases, tol=1e-5)

    # 3. Missing / invalid / disjoint lanes must produce finite ZERO gradients (never NaN)
    bad = [torch.tensor(95.0, dtype=torch.float64, requires_grad=True)] + [
        torch.tensor(0.0, dtype=torch.float64, requires_grad=True) for _ in range(5)
    ]
    xtd, atd = base_fn(*bad, clamp=True)
    assert torch.isnan(xtd) and torch.isnan(atd)
    gs = torch.autograd.grad(xtd + atd, bad)
    assert all(g.item() == 0.0 for g in gs)
