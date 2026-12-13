//! 1-lane portable scalar [`SimdF64`] backend (100% safe Rust).

use crate::simd::SimdF64;

/// 1-lane scalar `f64` SIMD backend.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ScalarF64(f64);

const LN_SPLIT_OFFSET: u64 = 0x0009_5F61_9980_C433;
const LN_EXP_MASK: u64 = 0x7FF0_0000_0000_0000;
const LN_ONE_BITS: u64 = 0x3FF0_0000_0000_0000;

#[inline(always)]
fn scalar_sqrt(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::sqrt(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        if x < 0.0 || x.is_nan() {
            return f64::NAN;
        }
        if x == 0.0 || x.is_infinite() {
            return x;
        }
        let mut g = f64::from_bits((x.to_bits() >> 1) + 0x1FF8_0000_0000_0000);
        for _ in 0..6 {
            g = 0.5 * (g + x / g);
        }
        g
    }
}

#[inline(always)]
fn scalar_fma(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        a.mul_add(b, c)
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::fma(a, b, c)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        a * b + c
    }
}

#[inline(always)]
fn scalar_round_ties_even(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.round_ties_even()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::rint(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        const TWO52: f64 = 4_503_599_627_370_496.0;
        let ax = x.abs();
        if ax >= TWO52 || ax.is_nan() {
            return x;
        }
        let r = (ax + TWO52) - TWO52;
        r.copysign(x)
    }
}

impl SimdF64 for ScalarF64 {
    const LANES: usize = 1;
    type Mask = bool;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self(v)
    }

    #[inline(always)]
    fn load_unaligned(slice: &[f64]) -> Self {
        Self(slice[0])
    }

    #[inline(always)]
    fn load_f32_unaligned(slice: &[f32]) -> Self {
        Self(f64::from(slice[0]))
    }

    #[inline(always)]
    fn load_deinterleave_3(pts: &[[f64; 3]]) -> (Self, Self, Self) {
        let p = pts[0];
        (Self(p[0]), Self(p[1]), Self(p[2]))
    }

    #[inline(always)]
    fn store_unaligned(self, slice: &mut [f64]) {
        slice[0] = self.0;
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(scalar_sqrt(self.0))
    }

    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        Self(scalar_fma(self.0, b.0, c.0))
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(scalar_fma(-self.0, b.0, c.0))
    }

    #[inline(always)]
    fn fmsub(self, b: Self, c: Self) -> Self {
        Self(scalar_fma(self.0, b.0, -c.0))
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        Self(if self.0 < rhs.0 { self.0 } else { rhs.0 })
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        Self(if self.0 > rhs.0 { self.0 } else { rhs.0 })
    }

    #[inline(always)]
    fn round_ties_even(self) -> Self {
        Self(scalar_round_ties_even(self.0))
    }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        Self(self.0.copysign(sign.0))
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> Self::Mask {
        self.0 == rhs.0
    }

    #[inline(always)]
    fn cmp_ne(self, rhs: Self) -> Self::Mask {
        self.0 != rhs.0
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> Self::Mask {
        self.0 < rhs.0
    }

    #[inline(always)]
    fn cmp_le(self, rhs: Self) -> Self::Mask {
        self.0 <= rhs.0
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> Self::Mask {
        self.0 > rhs.0
    }

    #[inline(always)]
    fn cmp_ge(self, rhs: Self) -> Self::Mask {
        self.0 >= rhs.0
    }

    #[inline(always)]
    fn mask_and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        a & b
    }

    #[inline(always)]
    fn mask_or(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        a | b
    }

    #[inline(always)]
    fn mask_andnot(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        a & !b
    }

    #[inline(always)]
    fn mask_not(a: Self::Mask) -> Self::Mask {
        !a
    }

    #[inline(always)]
    fn select(mask: Self::Mask, t: Self, f: Self) -> Self {
        if mask { t } else { f }
    }

    #[inline(always)]
    fn all_true(mask: Self::Mask) -> bool {
        mask
    }

    #[inline(always)]
    fn any_true(mask: Self::Mask) -> bool {
        mask
    }

    #[inline(always)]
    fn bitmask(mask: Self::Mask) -> u32 {
        u32::from(mask)
    }

    #[inline(always)]
    fn is_finite(self) -> Self::Mask {
        self.0.is_finite()
    }

    #[inline(always)]
    fn ln_pos_split(self) -> (Self, Self) {
        let bits = self.0.to_bits();
        let adj = bits.wrapping_add(LN_SPLIT_OFFSET);
        let e_biased = (adj >> 52) as i64;
        let k = (e_biased - 1023) as f64;
        let exp_k = (adj & LN_EXP_MASK).wrapping_sub(LN_ONE_BITS);
        let m = f64::from_bits(bits.wrapping_sub(exp_k));
        (Self(k), Self(m))
    }
}
