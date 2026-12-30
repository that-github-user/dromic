//! The elementary functions of `dromic-core` in single precision, for one number at a time.

#[path = "../../../rust/crates/dromic-core/src/simd/mod.rs"]
mod simd;

use simd::math32;
use simd::single::{MixedKernel, SimdF32, SimdMixed, WIDEST_SINGLE, dispatch_mixed};

#[derive(Copy, Clone)]
pub enum Function {
    Atan,
    Ln,
    ExpPair,
    SinhExp,
    Sincos,
}

struct One(Function, f32);

impl MixedKernel for One {
    type Output = (f32, f32);

    #[inline(always)]
    fn run<S: SimdMixed>(self) -> (f32, f32) {
        let x = <S::Single as SimdF32>::splat(self.1);
        let (a, b) = match self.0 {
            Function::Atan => (math32::atan_unit(x), x),
            Function::Ln => (math32::ln(x), x),
            Function::ExpPair => math32::exp_pair(x),
            Function::SinhExp => math32::sinh_exp(x),
            Function::Sincos => math32::sincos(x),
        };
        let mut lanes = [[0.0; WIDEST_SINGLE]; 2];
        a.store(&mut lanes[0]);
        b.store(&mut lanes[1]);
        (lanes[0][0], lanes[1][0])
    }
}

/// The value of a function, or both of them.
pub fn value(function: Function, x: f32) -> (f32, f32) {
    dispatch_mixed(One(function, x))
}
