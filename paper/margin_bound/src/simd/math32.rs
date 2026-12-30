//! The names of `rust/crates/dromic-core/src/simd/math32.rs`.

use super::single::SimdF32;

pub(crate) fn atan_unit<F: SimdF32>(x: F) -> F {
    x.atan_unit()
}

pub(crate) fn angle<F: SimdF32>(y: F, x: F) -> F {
    y.angle(x, false, false)
}

pub(crate) fn angle_right<F: SimdF32>(y: F, x: F) -> F {
    y.angle(x, false, true)
}

pub(crate) fn angle_up<F: SimdF32>(y: F, x: F) -> F {
    y.angle(x, true, false)
}

pub(crate) fn ln<F: SimdF32>(x: F) -> F {
    x.ln()
}

pub(crate) fn exp_pair<F: SimdF32>(x: F) -> (F, F) {
    x.exp_pair()
}

pub(crate) fn sinh_exp<F: SimdF32>(x: F) -> (F, F) {
    x.sinh_exp()
}

pub(crate) fn sincos<F: SimdF32>(x: F) -> (F, F) {
    x.sincos()
}

/// Only starting values use this function, for which no bound is needed.
pub(crate) fn ln_ratio<F: SimdF32>(v: F) -> F {
    let one = F::splat(1.0);
    ((one + v) / (one - v)).ln()
}
