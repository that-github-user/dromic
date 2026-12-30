//! Vectors of `f32` next to vectors of `f64`.
//!
//! A register holds twice as many numbers in single precision. This is enough for every question whose
//! answer needs only a few digits: which crossing is the closest one, whether two segments meet at all,
//! and where an evaluation in double precision has to start.
//!
//! All operations are the exactly rounded ones of IEEE 754 or act on the bits. Estimates of reciprocals
//! and of roots, which differ between processors, do not occur. Therefore the results have the same bits
//! for all instruction sets, like those of [`SimdF64`].

use core::ops::{Add, Div, Mul, Neg, Sub};

use super::{CpuIsa, SimdF64, active_isa, arch};

/// Largest number of lanes of a [`SimdF32`].
pub(crate) const WIDEST_SINGLE: usize = 16;

/// A vector of `f32`. All methods are inlined into the kernels, like those of [`SimdF64`].
pub(crate) trait SimdF32:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Number of lanes.
    const LANES: usize;
    /// The result of a comparison.
    type Mask: Copy;
    /// The places of lanes for [`SimdF32::pick`].
    type Index: Copy;

    /// The same number in all lanes.
    fn splat(v: f32) -> Self;
    /// Loads `Self::LANES` numbers (panics if `slice` is shorter).
    fn load(slice: &[f32]) -> Self;
    /// Stores all lanes (panics if `slice` is shorter).
    fn store(self, slice: &mut [f32]);

    /// Absolute value.
    fn abs(self) -> Self;
    /// Square root.
    fn sqrt(self) -> Self;
    /// `self * b + c` with a single rounding.
    fn fma(self, b: Self, c: Self) -> Self;
    /// `c - self * b` with a single rounding.
    fn fnmadd(self, b: Self, c: Self) -> Self;
    /// `self * b - c` with a single rounding.
    fn fmsub(self, b: Self, c: Self) -> Self;
    /// `self` where `self < rhs`, and otherwise `rhs`. This includes `NaN` and zeros of both signs.
    fn min(self, rhs: Self) -> Self;
    /// `self` where `self > rhs`, and otherwise `rhs`. This includes `NaN` and zeros of both signs.
    fn max(self, rhs: Self) -> Self;
    /// The nearest integer, ties to even.
    fn round(self) -> Self;
    /// The largest integer that is not above `self`.
    fn floor(self) -> Self;
    /// The smallest integer that is not below `self`.
    fn ceil(self) -> Self;
    /// Zero with the sign of `self`.
    fn sign(self) -> Self;
    /// `self` with the opposite sign where the sign of `sign`, a result of [`SimdF32::sign`], is
    /// negative.
    fn flip(self, sign: Self) -> Self;
    /// `|self|` with the sign of `sign`.
    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        self.abs().flip(sign.sign())
    }

    /// `self == rhs`, false for `NaN`.
    fn cmp_eq(self, rhs: Self) -> Self::Mask;
    /// `self < rhs`, false for `NaN`.
    fn cmp_lt(self, rhs: Self) -> Self::Mask;
    /// `self <= rhs`, false for `NaN`.
    fn cmp_le(self, rhs: Self) -> Self::Mask;
    /// `self > rhs`, false for `NaN`.
    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> Self::Mask {
        rhs.cmp_lt(self)
    }
    /// `self >= rhs`, false for `NaN`.
    #[inline(always)]
    fn cmp_ge(self, rhs: Self) -> Self::Mask {
        rhs.cmp_le(self)
    }

    /// `a & b`.
    fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// `a | b`.
    fn or(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// `a ^ b`.
    fn xor(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// `!a`.
    fn not(a: Self::Mask) -> Self::Mask;
    /// Whether a lane is true.
    fn any(mask: Self::Mask) -> bool;
    /// One bit per lane.
    fn bitmask(mask: Self::Mask) -> u32;
    /// `t` where `mask` is true, and otherwise `f`.
    fn select(mask: Self::Mask, t: Self, f: Self) -> Self;

    /// `(k, m)` with `self = 2^k m` and `3/4 <= m < 3/2` for a positive normal number.
    fn split(self) -> (Self, Self);
    /// `2^self` for an integer in `[-126, 127]`.
    fn pow2i(self) -> Self;
    /// What an integer in `[-2^22, 2^22]` says about an angle after so many quarter turns: whether it is
    /// odd, and zeros with the signs of the sine and of the cosine of these turns.
    fn quarter_turns(self) -> (Self::Mask, Self, Self);

    /// Prepares [`SimdF32::pick`]. Lane `i` of the result will be lane `places[i]` of two vectors that
    /// follow each other. All places are below `2 * Self::LANES`.
    fn index(places: &[u32; WIDEST_SINGLE]) -> Self::Index;
    /// Lanes of two vectors.
    fn pick(two: [Self; 2], index: Self::Index) -> Self;
    /// Stores all lanes for which `mask` is true, one after the other. The places behind them, up to
    /// `Self::LANES`, have no particular values afterwards (panics if `slice` is shorter).
    fn pack(self, mask: Self::Mask, slice: &mut [f32]);
}

/// A vector of `f64` with operators and with a partner in single precision.
pub(crate) trait SimdMixed:
    SimdF64
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The vector in single precision.
    type Single: SimdF32;
    /// Vectors of `f64` that fill one vector of `f32`: two, or one for a single lane.
    const HALVES: usize;

    /// Rounds the first [`SimdMixed::HALVES`] vectors.
    fn narrow(parts: [Self; 2]) -> Self::Single;
    /// The part `half` of a vector in double precision.
    fn widen(single: Self::Single, half: usize) -> Self;
    /// The part `half` of a mask.
    fn widen_mask(mask: <Self::Single as SimdF32>::Mask, half: usize) -> Self::Mask;
    /// Runs a [`MixedStage`] — inlined away in release builds, and outlined into its own
    /// `#[target_feature]` stack frame under debug builds so multi-stage SIMD kernels stay well
    /// below the default thread stack limit.
    fn stage<T: MixedStage<Self>>(stage: T) -> T::Output;
}

/// A sub-stage inside a [`MixedKernel`] executed via [`SimdMixed::stage`]. Implementors must mark
/// `run` with `#[inline(always)]` so it compiles inside the target-feature wrapper.
pub(crate) trait MixedStage<S: SimdMixed> {
    /// Return value of the stage.
    type Output;

    /// Runs the stage with the vector `S`.
    fn run(self) -> Self::Output;
}

/// A kernel that uses both precisions. Implementors mark `run` with `#[inline(always)]`.
pub(crate) trait MixedKernel {
    /// Return value of the kernel.
    type Output;

    /// Runs the kernel with the vector `S` and its partner.
    fn run<S: SimdMixed>(self) -> Self::Output;
}

/// Runs a kernel with the active instruction set.
#[allow(unsafe_code)]
#[inline]
pub(crate) fn dispatch_mixed<K: MixedKernel>(kernel: K) -> K::Output {
    let isa = active_isa();
    // SAFETY: `active_isa()` only returns instruction sets verified via `host_supports(...)`.
    unsafe { dispatch_mixed_unchecked(isa, kernel) }
}

/// Runs a kernel with a single lane, compiled for the active instruction set. The results are the same
/// as those of [`dispatch_mixed`], bit for bit.
#[allow(unsafe_code)]
#[inline]
pub(crate) fn dispatch_mixed_single<K: MixedKernel>(kernel: K) -> K::Output {
    #[cfg(target_arch = "x86_64")]
    if matches!(active_isa(), CpuIsa::Avx512 | CpuIsa::Avx2Fma) {
        // SAFETY: as above, and AVX-512F includes AVX2 and FMA.
        return unsafe { run_mixed_single(kernel) };
    }
    kernel.run::<arch::scalar::ScalarF64>()
}

/// Runs a kernel with the instruction set `isa`.
///
/// # Safety
///
/// `host_supports(isa)` has to be true.
#[allow(unsafe_code)]
#[inline]
unsafe fn dispatch_mixed_unchecked<K: MixedKernel>(isa: CpuIsa, kernel: K) -> K::Output {
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the caller guarantees `host_supports(isa)`.
        CpuIsa::Avx512 => unsafe { run_mixed_avx512(kernel) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the caller guarantees `host_supports(isa)`.
        CpuIsa::Avx2Fma => unsafe { run_mixed_avx2(kernel) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: the caller guarantees `host_supports(isa)`.
        CpuIsa::Neon => unsafe { run_mixed_neon(kernel) },
        _ => kernel.run::<arch::scalar::ScalarF64>(),
    }
}

/// Runs a kernel with the instruction set `isa`, or with single lanes if this computer lacks it.
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) fn dispatch_mixed_isa<K: MixedKernel>(isa: CpuIsa, kernel: K) -> K::Output {
    if super::host_supports(isa) {
        // SAFETY: checked in the line above.
        unsafe { dispatch_mixed_unchecked(isa, kernel) }
    } else {
        kernel.run::<arch::scalar::ScalarF64>()
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn run_mixed_avx512<K: MixedKernel>(kernel: K) -> K::Output {
    kernel.run::<arch::avx512::Avx512F64>()
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_mixed_avx2<K: MixedKernel>(kernel: K) -> K::Output {
    kernel.run::<arch::avx2::Avx2F64>()
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_mixed_single<K: MixedKernel>(kernel: K) -> K::Output {
    kernel.run::<arch::scalar::ScalarF64>()
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn run_mixed_neon<K: MixedKernel>(kernel: K) -> K::Output {
    kernel.run::<arch::neon::NeonF64>()
}

/// Implements the operators of a vector with functions of it.
macro_rules! operators {
    ($name:ident: $add:path, $sub:path, $mul:path, $div:path, $neg:path) => {
        operators!($name, Add, add, $add);
        operators!($name, Sub, sub, $sub);
        operators!($name, Mul, mul, $mul);
        operators!($name, Div, div, $div);

        impl core::ops::Neg for $name {
            type Output = Self;

            #[inline(always)]
            fn neg(self) -> Self {
                $neg(self)
            }
        }
    };
    ($name:ident, $operator:ident, $method:ident, $function:path) => {
        impl core::ops::$operator for $name {
            type Output = Self;

            #[inline(always)]
            fn $method(self, rhs: Self) -> Self {
                $function(self, rhs)
            }
        }
    };
}
pub(super) use operators;

/// Implements the operators of a vector in double precision.
macro_rules! double_operators {
    ($name:ident) => {
        operators!($name: SimdF64::add, SimdF64::sub, SimdF64::mul, SimdF64::div, SimdF64::neg);
    };
}
pub(super) use double_operators;
