//! 1-lane portable scalar [`SimdF64`] backend (100% safe Rust).

use crate::simd::SimdF64;
use crate::simd::single::{
    MixedStage, SimdF32, SimdMixed, WIDEST_SINGLE, double_operators, operators,
};

/// 1-lane scalar `f64` SIMD backend.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ScalarF64(f64);

const LN_SPLIT_OFFSET: u64 = 0x0009_5F61_9980_C433;
const LN_EXP_MASK: u64 = 0x7FF0_0000_0000_0000;
const LN_ONE_BITS: u64 = 0x3FF0_0000_0000_0000;
const TWO52_PLUS_1023: f64 = 4_503_599_627_371_519.0;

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

    #[inline(always)]
    fn pow2i(self) -> Self {
        Self(f64::from_bits((self.0 + TWO52_PLUS_1023).to_bits() << 52))
    }
}

/// 1-lane scalar `f32` SIMD backend.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ScalarF32(f32);

/// The functions of `f32` that the standard library has, and replacements without it.
mod single {
    /// Square root.
    #[inline(always)]
    pub(super) fn sqrt(x: f32) -> f32 {
        #[cfg(feature = "std")]
        {
            x.sqrt()
        }
        #[cfg(not(feature = "std"))]
        {
            // The root in double precision has more than twice the digits
            super::scalar_sqrt(f64::from(x)) as f32
        }
    }

    /// `a * b + c` with a single rounding.
    #[inline(always)]
    pub(super) fn fma(a: f32, b: f32, c: f32) -> f32 {
        #[cfg(feature = "std")]
        {
            a.mul_add(b, c)
        }
        #[cfg(all(not(feature = "std"), feature = "libm"))]
        {
            libm::fmaf(a, b, c)
        }
        #[cfg(all(not(feature = "std"), not(feature = "libm")))]
        {
            (f64::from(a) * f64::from(b) + f64::from(c)) as f32
        }
    }

    /// The nearest integer, ties to even.
    #[inline(always)]
    pub(super) fn round(x: f32) -> f32 {
        #[cfg(feature = "std")]
        {
            x.round_ties_even()
        }
        #[cfg(not(feature = "std"))]
        {
            super::scalar_round_ties_even(f64::from(x)) as f32
        }
    }

    /// The largest integer that is not above `x`.
    #[inline(always)]
    pub(super) fn floor(x: f32) -> f32 {
        #[cfg(feature = "std")]
        {
            x.floor()
        }
        #[cfg(not(feature = "std"))]
        {
            let r = round(x);
            (if r > x { r - 1.0 } else { r }).copysign(x)
        }
    }
}

impl ScalarF32 {
    #[inline(always)]
    fn sum(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn difference(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }

    #[inline(always)]
    fn product(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }

    #[inline(always)]
    fn quotient(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }

    #[inline(always)]
    fn negative(self) -> Self {
        Self(-self.0)
    }
}

operators!(ScalarF32: ScalarF32::sum, ScalarF32::difference, ScalarF32::product, ScalarF32::quotient, ScalarF32::negative);

impl SimdF32 for ScalarF32 {
    const LANES: usize = 1;
    type Mask = bool;
    type Index = usize;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        Self(v)
    }

    #[inline(always)]
    fn load(slice: &[f32]) -> Self {
        Self(slice[0])
    }

    #[inline(always)]
    fn store(self, slice: &mut [f32]) {
        slice[0] = self.0;
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(single::sqrt(self.0))
    }

    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        Self(single::fma(self.0, b.0, c.0))
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(single::fma(-self.0, b.0, c.0))
    }

    #[inline(always)]
    fn fmsub(self, b: Self, c: Self) -> Self {
        Self(single::fma(self.0, b.0, -c.0))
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
    fn round(self) -> Self {
        Self(single::round(self.0))
    }

    #[inline(always)]
    fn floor(self) -> Self {
        Self(single::floor(self.0))
    }

    #[inline(always)]
    fn ceil(self) -> Self {
        Self(-single::floor(-self.0))
    }

    #[inline(always)]
    fn sign(self) -> Self {
        Self(0.0_f32.copysign(self.0))
    }

    #[inline(always)]
    fn flip(self, sign: Self) -> Self {
        Self(f32::from_bits(self.0.to_bits() ^ sign.0.to_bits()))
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> bool {
        self.0 == rhs.0
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> bool {
        self.0 < rhs.0
    }

    #[inline(always)]
    fn cmp_le(self, rhs: Self) -> bool {
        self.0 <= rhs.0
    }

    #[inline(always)]
    fn and(a: bool, b: bool) -> bool {
        a & b
    }

    #[inline(always)]
    fn or(a: bool, b: bool) -> bool {
        a | b
    }

    #[inline(always)]
    fn xor(a: bool, b: bool) -> bool {
        a ^ b
    }

    #[inline(always)]
    fn not(a: bool) -> bool {
        !a
    }

    #[inline(always)]
    fn any(mask: bool) -> bool {
        mask
    }

    #[inline(always)]
    fn bitmask(mask: bool) -> u32 {
        u32::from(mask)
    }

    #[inline(always)]
    fn select(mask: bool, t: Self, f: Self) -> Self {
        if mask { t } else { f }
    }

    #[inline(always)]
    fn split(self) -> (Self, Self) {
        let bits = self.0.to_bits();
        let raised = bits.wrapping_add(0x0040_0000);
        let k = (raised >> 23) as i32 - 127;
        let exponent = (raised & 0x7F80_0000).wrapping_sub(0x3F80_0000);
        (
            Self(k as f32),
            Self(f32::from_bits(bits.wrapping_sub(exponent))),
        )
    }

    #[inline(always)]
    fn pow2i(self) -> Self {
        Self(f32::from_bits((self.0 + 12_583_039.0).to_bits() << 23))
    }

    #[inline(always)]
    fn quarter_turns(self) -> (bool, Self, Self) {
        // The last bits of the sum are those of the integer
        let bits = (self.0 + 12_582_912.0).to_bits();
        let top = 0x8000_0000;
        (
            bits & 1 == 1,
            Self(f32::from_bits(bits << 30 & top)),
            Self(f32::from_bits(bits.wrapping_add(1) << 30 & top)),
        )
    }

    #[inline(always)]
    fn index(places: &[u32; WIDEST_SINGLE]) -> usize {
        places[0] as usize
    }

    #[inline(always)]
    fn pick(two: [Self; 2], index: usize) -> Self {
        two[index]
    }

    #[inline(always)]
    fn pack(self, _: bool, slice: &mut [f32]) {
        slice[0] = self.0;
    }
}

double_operators!(ScalarF64);

impl SimdMixed for ScalarF64 {
    type Single = ScalarF32;
    const HALVES: usize = 1;

    #[inline(always)]
    fn narrow([x, _]: [Self; 2]) -> ScalarF32 {
        ScalarF32(x.0 as f32)
    }

    #[inline(always)]
    fn widen(single: ScalarF32, _: usize) -> Self {
        Self(f64::from(single.0))
    }

    #[inline(always)]
    fn widen_mask(mask: bool, _: usize) -> bool {
        mask
    }

    #[inline(always)]
    fn stage<T: MixedStage<Self>>(stage: T) -> T::Output {
        #[cfg(not(debug_assertions))]
        {
            stage.run()
        }
        #[cfg(debug_assertions)]
        {
            #[inline(never)]
            fn call<T: MixedStage<ScalarF64>>(stage: T) -> T::Output {
                stage.run()
            }
            call(stage)
        }
    }
}
