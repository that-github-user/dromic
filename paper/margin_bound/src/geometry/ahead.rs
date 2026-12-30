//! The names of `rust/crates/dromic-core/src/geometry/ahead.rs` that `parallel_guess.rs` uses.

use crate::simd::single::SimdF32;

pub(super) struct Ahead<F: SimdF32> {
    pub(super) place: (F, F),
    pub(super) gap: F,
    pub(super) sure: F::Mask,
    pub(super) from: (F, F),
    pub(super) near: F::Mask,
    pub(super) from_gap: F,
    pub(super) slope: F,
}

pub(super) fn quarters<F: SimdF32>(arc: F, rounds: F) -> (F, F) {
    (rounds, arc)
}
