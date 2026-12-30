//! The operations of `SimdF32` in `rust/crates/dromic-core/src/simd/single.rs` for one lane, and the
//! elementary functions of `simd/math32.rs`, for each of which one bound of its error is known.

use std::ops::{Add, Div, Mul, Neg, Sub};

pub(crate) trait SimdF32:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    type Mask: Copy;
    type Index: Copy;

    fn splat(v: f32) -> Self;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn fma(self, b: Self, c: Self) -> Self;
    fn fnmadd(self, b: Self, c: Self) -> Self;
    fn fmsub(self, b: Self, c: Self) -> Self;
    fn min(self, rhs: Self) -> Self;
    fn max(self, rhs: Self) -> Self;
    fn round(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn sign(self) -> Self;
    fn flip(self, sign: Self) -> Self;
    fn copysign(self, sign: Self) -> Self {
        self.abs().flip(sign.sign())
    }
    fn cmp_eq(self, rhs: Self) -> Self::Mask;
    fn cmp_lt(self, rhs: Self) -> Self::Mask;
    fn cmp_le(self, rhs: Self) -> Self::Mask;
    fn cmp_gt(self, rhs: Self) -> Self::Mask {
        rhs.cmp_lt(self)
    }
    fn cmp_ge(self, rhs: Self) -> Self::Mask {
        rhs.cmp_le(self)
    }
    fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    fn or(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    fn xor(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    fn not(a: Self::Mask) -> Self::Mask;
    fn any(mask: Self::Mask) -> bool;
    fn select(mask: Self::Mask, t: Self, f: Self) -> Self;
    fn pick(two: [Self; 2], index: Self::Index) -> Self;

    fn atan_unit(self) -> Self;
    /// The angle from the `x` axis to `(x, self)`, with `x` of any sign if `up` is true and with `self`
    /// of any sign if `right` is true.
    fn angle(self, x: Self, up: bool, right: bool) -> Self;
    fn ln(self) -> Self;
    fn exp_pair(self) -> (Self, Self);
    fn sinh_exp(self) -> (Self, Self);
    fn sincos(self) -> (Self, Self);
}
