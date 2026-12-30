//! AArch64 2-lane NEON [`SimdF64`] backend.

#![allow(unsafe_code)]

use core::arch::aarch64::{
    float32x4_t, float64x2_t, uint8x16_t, uint8x16x2_t, uint32x4_t, uint64x2_t, vabsq_f32,
    vabsq_f64, vaddq_f32, vaddq_f64, vaddq_u32, vaddq_u64, vaddvq_u32, vandq_u32, vandq_u64,
    vbicq_u64, vbslq_f32, vbslq_f64, vbslq_u64, vceqq_f32, vceqq_f64, vcgeq_f64, vcgtq_f64,
    vcleq_f32, vcleq_f64, vcltq_f32, vcltq_f64, vcombine_f32, vcvt_f32_f64, vcvt_f64_f32,
    vcvt_high_f64_f32, vcvtq_f32_s32, vdivq_f32, vdivq_f64, vdupq_n_f32, vdupq_n_f64, vdupq_n_u32,
    vdupq_n_u64, veorq_u32, vfmaq_f32, vfmaq_f64, vfmsq_f32, vfmsq_f64, vget_low_f32,
    vgetq_lane_u64, vld1_f32, vld1q_f32, vld1q_f64, vld1q_u8, vld1q_u32, vld3q_f64, vmaxq_f64,
    vmaxvq_u32, vminq_f64, vminvq_u32, vmulq_f32, vmulq_f64, vmulq_u32, vmvnq_u32, vnegq_f32,
    vnegq_f64, vorrq_u32, vorrq_u64, vqtbl1q_u8, vqtbl2q_u8, vreinterpretq_f32_u8,
    vreinterpretq_f32_u32, vreinterpretq_f64_u64, vreinterpretq_s32_u32, vreinterpretq_u8_f32,
    vreinterpretq_u8_u32, vreinterpretq_u32_f32, vreinterpretq_u32_u64, vreinterpretq_u64_f64,
    vreinterpretq_u64_u32, vrndmq_f32, vrndnq_f32, vrndnq_f64, vrndpq_f32, vshlq_n_u32,
    vshlq_n_u64, vshrq_n_u32, vshrq_n_u64, vsqrtq_f32, vsqrtq_f64, vst1q_f32, vst1q_f64, vsubq_f32,
    vsubq_f64, vsubq_u32, vsubq_u64, vtstq_u32, vzip1q_u32, vzip2q_u32,
};

use crate::simd::SimdF64;
use crate::simd::single::{
    MixedStage, SimdF32, SimdMixed, WIDEST_SINGLE, double_operators, operators,
};

/// 2-lane `f64` AArch64 NEON SIMD vector.
#[derive(Copy, Clone)]
pub(crate) struct NeonF64(float64x2_t);

const LN_SPLIT_OFFSET: u64 = 0x0009_5F61_9980_C433;
const LN_EXP_MASK: u64 = 0x7FF0_0000_0000_0000;
const LN_ONE_BITS: u64 = 0x3FF0_0000_0000_0000;
const TWO52_BITS: u64 = 0x4330_0000_0000_0000;
const TWO52_PLUS_1023: f64 = 4_503_599_627_371_519.0;

impl SimdF64 for NeonF64 {
    const LANES: usize = 2;
    type Mask = uint64x2_t;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        // SAFETY: Only constructed inside `#[target_feature(enable = "neon")]`.
        unsafe { Self(vdupq_n_f64(v)) }
    }

    #[inline(always)]
    fn load_unaligned(slice: &[f64]) -> Self {
        assert!(slice.len() >= Self::LANES);
        // SAFETY: Bounds asserted above; NEON enabled by caller wrapper.
        unsafe { Self(vld1q_f64(slice.as_ptr())) }
    }

    #[inline(always)]
    fn load_f32_unaligned(slice: &[f32]) -> Self {
        assert!(slice.len() >= Self::LANES);
        // SAFETY: Bounds asserted above; loads 2 `f32` and widens to 2 `f64`.
        unsafe { Self(vcvt_f64_f32(vld1_f32(slice.as_ptr()))) }
    }

    #[inline(always)]
    fn load_deinterleave_3(pts: &[[f64; 3]]) -> (Self, Self, Self) {
        assert!(pts.len() >= Self::LANES);
        // SAFETY: `pts.len() >= 2` guarantees 6 contiguous `f64`s (48 bytes).
        // Single hardware `ld3` instruction on AArch64.
        unsafe {
            let t = vld3q_f64(pts.as_ptr().cast::<f64>());
            (Self(t.0), Self(t.1), Self(t.2))
        }
    }

    #[inline(always)]
    fn store_unaligned(self, slice: &mut [f64]) {
        assert!(slice.len() >= Self::LANES);
        // SAFETY: Bounds asserted above; NEON enabled by caller wrapper.
        unsafe { vst1q_f64(slice.as_mut_ptr(), self.0) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        unsafe { Self(vaddq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        unsafe { Self(vsubq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        unsafe { Self(vmulq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        unsafe { Self(vdivq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        unsafe { Self(vnegq_f64(self.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(vabsq_f64(self.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(vsqrtq_f64(self.0)) }
    }

    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        // ARM `vfmaq_f64(acc, a, b)` computes `acc + a * b`.
        unsafe { Self(vfmaq_f64(c.0, self.0, b.0)) }
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        // ARM `vfmsq_f64(acc, a, b)` computes `acc - a * b = -a * b + acc`.
        unsafe { Self(vfmsq_f64(c.0, self.0, b.0)) }
    }

    #[inline(always)]
    fn fmsub(self, b: Self, c: Self) -> Self {
        unsafe { Self(vfmaq_f64(vnegq_f64(c.0), self.0, b.0)) }
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        unsafe { Self(vminq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        unsafe { Self(vmaxq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn round_ties_even(self) -> Self {
        unsafe { Self(vrndnq_f64(self.0)) }
    }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        unsafe {
            let sign_mask = vdupq_n_u64(0x8000_0000_0000_0000);
            Self(vreinterpretq_f64_u64(vbslq_u64(
                sign_mask,
                vreinterpretq_u64_f64(sign.0),
                vreinterpretq_u64_f64(self.0),
            )))
        }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> Self::Mask {
        unsafe { vceqq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_ne(self, rhs: Self) -> Self::Mask {
        Self::mask_not(self.cmp_eq(rhs))
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> Self::Mask {
        unsafe { vcltq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_le(self, rhs: Self) -> Self::Mask {
        unsafe { vcleq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> Self::Mask {
        unsafe { vcgtq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_ge(self, rhs: Self) -> Self::Mask {
        unsafe { vcgeq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn mask_and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { vandq_u64(a, b) }
    }

    #[inline(always)]
    fn mask_or(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { vorrq_u64(a, b) }
    }

    #[inline(always)]
    fn mask_andnot(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // ARM `vbicq_u64(a, b)` computes `a & !b`.
        unsafe { vbicq_u64(a, b) }
    }

    #[inline(always)]
    fn mask_not(a: Self::Mask) -> Self::Mask {
        unsafe { vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(a))) }
    }

    #[inline(always)]
    fn select(mask: Self::Mask, t: Self, f: Self) -> Self {
        unsafe { Self(vbslq_f64(mask, t.0, f.0)) }
    }

    #[inline(always)]
    fn all_true(mask: Self::Mask) -> bool {
        unsafe { vminvq_u32(vreinterpretq_u32_u64(mask)) != 0 }
    }

    #[inline(always)]
    fn any_true(mask: Self::Mask) -> bool {
        unsafe { vmaxvq_u32(vreinterpretq_u32_u64(mask)) != 0 }
    }

    #[inline(always)]
    fn bitmask(mask: Self::Mask) -> u32 {
        unsafe {
            let lo = (vgetq_lane_u64::<0>(mask) & 1) as u32;
            let hi = ((vgetq_lane_u64::<1>(mask) & 1) as u32) << 1;
            lo | hi
        }
    }

    #[inline(always)]
    fn is_finite(self) -> Self::Mask {
        self.abs().cmp_lt(Self::splat(f64::INFINITY))
    }

    #[inline(always)]
    fn ln_pos_split(self) -> (Self, Self) {
        unsafe {
            let bits = vreinterpretq_u64_f64(self.0);
            let adj = vaddq_u64(bits, vdupq_n_u64(LN_SPLIT_OFFSET));
            let e_biased = vshrq_n_u64::<52>(adj);
            let k_f64 = vsubq_f64(
                vreinterpretq_f64_u64(vorrq_u64(e_biased, vdupq_n_u64(TWO52_BITS))),
                vdupq_n_f64(TWO52_PLUS_1023),
            );
            let exp_k = vsubq_u64(
                vandq_u64(adj, vdupq_n_u64(LN_EXP_MASK)),
                vdupq_n_u64(LN_ONE_BITS),
            );
            let m_f64 = vreinterpretq_f64_u64(vsubq_u64(bits, exp_k));
            (Self(k_f64), Self(m_f64))
        }
    }

    #[inline(always)]
    fn pow2i(self) -> Self {
        unsafe {
            let biased = vreinterpretq_u64_f64(vaddq_f64(self.0, vdupq_n_f64(TWO52_PLUS_1023)));
            Self(vreinterpretq_f64_u64(vshlq_n_u64::<52>(biased)))
        }
    }
}

/// The bytes of the lanes whose bits are set in a mask, lowest first.
static SET_LANES: [[u8; 16]; 16] = {
    let mut all = [[0; 16]; 16];
    let mut mask = 0;
    while mask < 16 {
        let (mut lane, mut count) = (0, 0);
        while lane < 4 {
            if mask >> lane & 1 == 1 {
                let mut byte = 0;
                while byte < 4 {
                    all[mask][4 * count + byte] = (4 * lane + byte) as u8;
                    byte += 1;
                }
                count += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    all
};

/// 4-lane `f32` AArch64 NEON SIMD vector.
#[derive(Copy, Clone)]
pub(crate) struct NeonF32(float32x4_t);

// SAFETY of all blocks: only used inside `#[target_feature(enable = "neon")]`, and the length of every
// slice is asserted.
impl NeonF32 {
    #[inline(always)]
    fn sum(self, rhs: Self) -> Self {
        unsafe { Self(vaddq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn difference(self, rhs: Self) -> Self {
        unsafe { Self(vsubq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn product(self, rhs: Self) -> Self {
        unsafe { Self(vmulq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn quotient(self, rhs: Self) -> Self {
        unsafe { Self(vdivq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn negative(self) -> Self {
        self.flip(Self::splat(-0.0))
    }
}

operators!(NeonF32: NeonF32::sum, NeonF32::difference, NeonF32::product, NeonF32::quotient, NeonF32::negative);

impl SimdF32 for NeonF32 {
    const LANES: usize = 4;
    type Mask = uint32x4_t;
    /// The places of all bytes.
    type Index = uint8x16_t;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        unsafe { Self(vdupq_n_f32(v)) }
    }

    #[inline(always)]
    fn load(slice: &[f32]) -> Self {
        assert!(slice.len() >= Self::LANES);
        unsafe { Self(vld1q_f32(slice.as_ptr())) }
    }

    #[inline(always)]
    fn store(self, slice: &mut [f32]) {
        assert!(slice.len() >= Self::LANES);
        unsafe { vst1q_f32(slice.as_mut_ptr(), self.0) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(vabsq_f32(self.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(vsqrtq_f32(self.0)) }
    }

    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        unsafe { Self(vfmaq_f32(c.0, self.0, b.0)) }
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        unsafe { Self(vfmsq_f32(c.0, self.0, b.0)) }
    }

    #[inline(always)]
    fn fmsub(self, b: Self, c: Self) -> Self {
        unsafe { Self(vfmaq_f32(vnegq_f32(c.0), self.0, b.0)) }
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        // `vminq_f32` treats `NaN` and zeros differently from other processors
        Self::select(self.cmp_lt(rhs), self, rhs)
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        Self::select(self.cmp_gt(rhs), self, rhs)
    }

    #[inline(always)]
    fn round(self) -> Self {
        unsafe { Self(vrndnq_f32(self.0)) }
    }

    #[inline(always)]
    fn floor(self) -> Self {
        unsafe { Self(vrndmq_f32(self.0)) }
    }

    #[inline(always)]
    fn ceil(self) -> Self {
        unsafe { Self(vrndpq_f32(self.0)) }
    }

    #[inline(always)]
    fn sign(self) -> Self {
        unsafe {
            let sign = vandq_u32(vreinterpretq_u32_f32(self.0), vdupq_n_u32(0x8000_0000));
            Self(vreinterpretq_f32_u32(sign))
        }
    }

    #[inline(always)]
    fn flip(self, sign: Self) -> Self {
        unsafe {
            Self(vreinterpretq_f32_u32(veorq_u32(
                vreinterpretq_u32_f32(self.0),
                vreinterpretq_u32_f32(sign.0),
            )))
        }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> Self::Mask {
        unsafe { vceqq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> Self::Mask {
        unsafe { vcltq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_le(self, rhs: Self) -> Self::Mask {
        unsafe { vcleq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { vandq_u32(a, b) }
    }

    #[inline(always)]
    fn or(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { vorrq_u32(a, b) }
    }

    #[inline(always)]
    fn xor(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { veorq_u32(a, b) }
    }

    #[inline(always)]
    fn not(a: Self::Mask) -> Self::Mask {
        unsafe { vmvnq_u32(a) }
    }

    #[inline(always)]
    fn any(mask: Self::Mask) -> bool {
        unsafe { vmaxvq_u32(mask) != 0 }
    }

    #[inline(always)]
    fn bitmask(mask: Self::Mask) -> u32 {
        const BITS: [u32; 4] = [1, 2, 4, 8];
        unsafe { vaddvq_u32(vandq_u32(mask, vld1q_u32(BITS.as_ptr()))) }
    }

    #[inline(always)]
    fn select(mask: Self::Mask, t: Self, f: Self) -> Self {
        unsafe { Self(vbslq_f32(mask, t.0, f.0)) }
    }

    #[inline(always)]
    fn split(self) -> (Self, Self) {
        unsafe {
            let bits = vreinterpretq_u32_f32(self.0);
            let raised = vaddq_u32(bits, vdupq_n_u32(0x0040_0000));
            let k = vsubq_u32(vshrq_n_u32::<23>(raised), vdupq_n_u32(127));
            let exponent = vsubq_u32(
                vandq_u32(raised, vdupq_n_u32(0x7F80_0000)),
                vdupq_n_u32(0x3F80_0000),
            );
            let m = vreinterpretq_f32_u32(vsubq_u32(bits, exponent));
            (Self(vcvtq_f32_s32(vreinterpretq_s32_u32(k))), Self(m))
        }
    }

    #[inline(always)]
    fn pow2i(self) -> Self {
        unsafe {
            let biased = vaddq_f32(self.0, vdupq_n_f32(12_583_039.0));
            Self(vreinterpretq_f32_u32(vshlq_n_u32::<23>(
                vreinterpretq_u32_f32(biased),
            )))
        }
    }

    #[inline(always)]
    fn quarter_turns(self) -> (Self::Mask, Self, Self) {
        unsafe {
            // The last bits of the sum are those of the integer
            let bits = vreinterpretq_u32_f32(vaddq_f32(self.0, vdupq_n_f32(12_582_912.0)));
            let one = vdupq_n_u32(1);
            let odd = vtstq_u32(bits, one);
            let top = vdupq_n_u32(0x8000_0000);
            let sine = vandq_u32(vshlq_n_u32::<30>(bits), top);
            let cosine = vandq_u32(vshlq_n_u32::<30>(vaddq_u32(bits, one)), top);
            (
                odd,
                Self(vreinterpretq_f32_u32(sine)),
                Self(vreinterpretq_f32_u32(cosine)),
            )
        }
    }

    #[inline(always)]
    fn index(places: &[u32; WIDEST_SINGLE]) -> Self::Index {
        unsafe {
            let first = vmulq_u32(vld1q_u32(places.as_ptr()), vdupq_n_u32(0x0404_0404));
            vreinterpretq_u8_u32(vaddq_u32(first, vdupq_n_u32(0x0302_0100)))
        }
    }

    #[inline(always)]
    fn pick(two: [Self; 2], index: Self::Index) -> Self {
        unsafe {
            let bytes = uint8x16x2_t(
                vreinterpretq_u8_f32(two[0].0),
                vreinterpretq_u8_f32(two[1].0),
            );
            Self(vreinterpretq_f32_u8(vqtbl2q_u8(bytes, index)))
        }
    }

    #[inline(always)]
    fn pack(self, mask: Self::Mask, slice: &mut [f32]) {
        let bytes = &SET_LANES[Self::bitmask(mask) as usize & 15];
        let packed = unsafe {
            let bytes = vld1q_u8(bytes.as_ptr());
            Self(vreinterpretq_f32_u8(vqtbl1q_u8(
                vreinterpretq_u8_f32(self.0),
                bytes,
            )))
        };
        packed.store(slice);
    }
}

double_operators!(NeonF64);

impl SimdMixed for NeonF64 {
    type Single = NeonF32;
    const HALVES: usize = 2;

    #[inline(always)]
    fn narrow([low, high]: [Self; 2]) -> NeonF32 {
        unsafe { NeonF32(vcombine_f32(vcvt_f32_f64(low.0), vcvt_f32_f64(high.0))) }
    }

    #[inline(always)]
    fn widen(single: NeonF32, half: usize) -> Self {
        unsafe {
            Self(if half == 0 {
                vcvt_f64_f32(vget_low_f32(single.0))
            } else {
                vcvt_high_f64_f32(single.0)
            })
        }
    }

    #[inline(always)]
    fn widen_mask(mask: uint32x4_t, half: usize) -> uint64x2_t {
        unsafe {
            vreinterpretq_u64_u32(if half == 0 {
                vzip1q_u32(mask, mask)
            } else {
                vzip2q_u32(mask, mask)
            })
        }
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
            #[target_feature(enable = "neon")]
            unsafe fn call<T: MixedStage<NeonF64>>(stage: T) -> T::Output {
                stage.run()
            }
            // SAFETY: Only reached from `run_mixed_neon`, which verified NEON support.
            unsafe { call(stage) }
        }
    }
}
