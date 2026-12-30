//! x86_64 8-lane AVX-512F + DQ [`SimdF64`] backend.

#![allow(unsafe_code)]

use core::arch::x86_64::{
    __m512, __m512d, __m512i, __mmask8, __mmask16, _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ,
    _CMP_LT_OQ, _CMP_NEQ_UQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _MM_FROUND_TO_NEG_INF,
    _MM_FROUND_TO_POS_INF, _mm256_loadu_ps, _mm512_add_epi32, _mm512_add_epi64, _mm512_add_pd,
    _mm512_add_ps, _mm512_and_pd, _mm512_and_ps, _mm512_and_si512, _mm512_andnot_pd,
    _mm512_andnot_ps, _mm512_castpd_si512, _mm512_castps_si512, _mm512_castps256_ps512,
    _mm512_castps512_ps256, _mm512_castsi512_pd, _mm512_castsi512_ps, _mm512_cmp_pd_mask,
    _mm512_cmp_ps_mask, _mm512_cvtepi32_ps, _mm512_cvtpd_ps, _mm512_cvtps_pd, _mm512_div_pd,
    _mm512_div_ps, _mm512_extractf32x8_ps, _mm512_fmadd_pd, _mm512_fmadd_ps, _mm512_fmsub_pd,
    _mm512_fmsub_ps, _mm512_fnmadd_pd, _mm512_fnmadd_ps, _mm512_insertf32x8, _mm512_loadu_pd,
    _mm512_loadu_ps, _mm512_loadu_si512, _mm512_mask_blend_pd, _mm512_mask_blend_ps,
    _mm512_maskz_compress_ps, _mm512_max_pd, _mm512_max_ps, _mm512_min_pd, _mm512_min_ps,
    _mm512_mul_pd, _mm512_mul_ps, _mm512_or_pd, _mm512_or_si512, _mm512_permutex2var_pd,
    _mm512_permutex2var_ps, _mm512_roundscale_pd, _mm512_roundscale_ps, _mm512_set_epi64,
    _mm512_set1_epi32, _mm512_set1_epi64, _mm512_set1_pd, _mm512_set1_ps, _mm512_slli_epi32,
    _mm512_slli_epi64, _mm512_sqrt_pd, _mm512_sqrt_ps, _mm512_srli_epi32, _mm512_srli_epi64,
    _mm512_storeu_pd, _mm512_storeu_ps, _mm512_sub_epi32, _mm512_sub_epi64, _mm512_sub_pd,
    _mm512_sub_ps, _mm512_test_epi32_mask, _mm512_xor_pd, _mm512_xor_ps,
};

use crate::simd::SimdF64;
use crate::simd::single::{
    MixedStage, SimdF32, SimdMixed, WIDEST_SINGLE, double_operators, operators,
};

/// 8-lane `f64` AVX-512F + DQ SIMD vector.
#[derive(Copy, Clone)]
pub(crate) struct Avx512F64(__m512d);

const LN_SPLIT_OFFSET: i64 = 0x0009_5F61_9980_C433;
const LN_EXP_MASK: i64 = 0x7FF0_0000_0000_0000;
const LN_ONE_BITS: i64 = 0x3FF0_0000_0000_0000;
const TWO52_BITS: i64 = 0x4330_0000_0000_0000;
const TWO52_PLUS_1023: f64 = 4_503_599_627_371_519.0;

impl SimdF64 for Avx512F64 {
    const LANES: usize = 8;
    type Mask = __mmask8;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        // SAFETY: Only constructed inside `#[target_feature(enable = "avx512f,avx512dq")]`.
        unsafe { Self(_mm512_set1_pd(v)) }
    }

    #[inline(always)]
    fn load_unaligned(slice: &[f64]) -> Self {
        assert!(slice.len() >= Self::LANES);
        // SAFETY: Bounds asserted above; AVX-512 enabled by caller wrapper.
        unsafe { Self(_mm512_loadu_pd(slice.as_ptr())) }
    }

    #[inline(always)]
    fn load_f32_unaligned(slice: &[f32]) -> Self {
        assert!(slice.len() >= Self::LANES);
        // SAFETY: Bounds asserted above; loads 8 `f32` and widens to 8 `f64`.
        unsafe { Self(_mm512_cvtps_pd(_mm256_loadu_ps(slice.as_ptr()))) }
    }

    #[inline(always)]
    fn load_deinterleave_3(pts: &[[f64; 3]]) -> (Self, Self, Self) {
        assert!(pts.len() >= Self::LANES);
        // SAFETY: `pts.len() >= 8` guarantees 24 contiguous `f64`s (192 bytes).
        // 3 wide 512-bit loads + 6 `vpermt2pd`: zero stack STLF stalls.
        unsafe {
            let ptr = pts.as_ptr().cast::<f64>();
            let v0 = _mm512_loadu_pd(ptr); // [x0,y0,z0,x1,y1,z1,x2,y2]
            let v1 = _mm512_loadu_pd(ptr.add(8)); // [z2,x3,y3,z3,x4,y4,z4,x5]
            let v2 = _mm512_loadu_pd(ptr.add(16)); // [y5,z5,x6,y6,z6,x7,y7,z7]

            let ix01 = _mm512_set_epi64(0, 0, 15, 12, 9, 6, 3, 0);
            let ix2 = _mm512_set_epi64(13, 10, 5, 4, 3, 2, 1, 0);
            let xs = _mm512_permutex2var_pd(_mm512_permutex2var_pd(v0, ix01, v1), ix2, v2);

            let iy01 = _mm512_set_epi64(0, 0, 0, 13, 10, 7, 4, 1);
            let iy2 = _mm512_set_epi64(14, 11, 8, 4, 3, 2, 1, 0);
            let ys = _mm512_permutex2var_pd(_mm512_permutex2var_pd(v0, iy01, v1), iy2, v2);

            let iz01 = _mm512_set_epi64(0, 0, 0, 14, 11, 8, 5, 2);
            let iz2 = _mm512_set_epi64(15, 12, 9, 4, 3, 2, 1, 0);
            let zs = _mm512_permutex2var_pd(_mm512_permutex2var_pd(v0, iz01, v1), iz2, v2);

            (Self(xs), Self(ys), Self(zs))
        }
    }

    #[inline(always)]
    fn store_unaligned(self, slice: &mut [f64]) {
        assert!(slice.len() >= Self::LANES);
        // SAFETY: Bounds asserted above; AVX-512 enabled by caller wrapper.
        unsafe { _mm512_storeu_pd(slice.as_mut_ptr(), self.0) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_add_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_sub_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_mul_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_div_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        unsafe { Self(_mm512_xor_pd(self.0, _mm512_set1_pd(-0.0))) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(_mm512_andnot_pd(_mm512_set1_pd(-0.0), self.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(_mm512_sqrt_pd(self.0)) }
    }

    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm512_fmadd_pd(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm512_fnmadd_pd(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn fmsub(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm512_fmsub_pd(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_min_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_max_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn round_ties_even(self) -> Self {
        unsafe {
            Self(_mm512_roundscale_pd::<
                { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
            >(self.0))
        }
    }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        unsafe {
            let sign_mask = _mm512_set1_pd(-0.0);
            Self(_mm512_or_pd(
                _mm512_andnot_pd(sign_mask, self.0),
                _mm512_and_pd(sign_mask, sign.0),
            ))
        }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> Self::Mask {
        unsafe { _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_ne(self, rhs: Self) -> Self::Mask {
        unsafe { _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> Self::Mask {
        unsafe { _mm512_cmp_pd_mask::<_CMP_LT_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_le(self, rhs: Self) -> Self::Mask {
        unsafe { _mm512_cmp_pd_mask::<_CMP_LE_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> Self::Mask {
        unsafe { _mm512_cmp_pd_mask::<_CMP_GT_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_ge(self, rhs: Self) -> Self::Mask {
        unsafe { _mm512_cmp_pd_mask::<_CMP_GE_OQ>(self.0, rhs.0) }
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
        // Intel `_mm512_mask_blend_pd(mask, false_val, true_val)`.
        unsafe { Self(_mm512_mask_blend_pd(mask, f.0, t.0)) }
    }

    #[inline(always)]
    fn all_true(mask: Self::Mask) -> bool {
        mask == 0xFF
    }

    #[inline(always)]
    fn any_true(mask: Self::Mask) -> bool {
        mask != 0
    }

    #[inline(always)]
    fn bitmask(mask: Self::Mask) -> u32 {
        u32::from(mask)
    }

    #[inline(always)]
    fn is_finite(self) -> Self::Mask {
        self.abs().cmp_lt(Self::splat(f64::INFINITY))
    }

    #[inline(always)]
    fn ln_pos_split(self) -> (Self, Self) {
        unsafe {
            let bits = _mm512_castpd_si512(self.0);
            let adj = _mm512_add_epi64(bits, _mm512_set1_epi64(LN_SPLIT_OFFSET));
            let e_biased = _mm512_srli_epi64::<52>(adj);
            let k_f64 = _mm512_sub_pd(
                _mm512_castsi512_pd(_mm512_or_si512(e_biased, _mm512_set1_epi64(TWO52_BITS))),
                _mm512_set1_pd(TWO52_PLUS_1023),
            );
            let exp_k = _mm512_sub_epi64(
                _mm512_and_si512(adj, _mm512_set1_epi64(LN_EXP_MASK)),
                _mm512_set1_epi64(LN_ONE_BITS),
            );
            let m_f64 = _mm512_castsi512_pd(_mm512_sub_epi64(bits, exp_k));
            (Self(k_f64), Self(m_f64))
        }
    }

    #[inline(always)]
    fn pow2i(self) -> Self {
        unsafe {
            let biased =
                _mm512_castpd_si512(_mm512_add_pd(self.0, _mm512_set1_pd(TWO52_PLUS_1023)));
            Self(_mm512_castsi512_pd(_mm512_slli_epi64::<52>(biased)))
        }
    }
}

/// 16-lane `f32` AVX-512F + DQ SIMD vector.
#[derive(Copy, Clone)]
pub(crate) struct Avx512F32(__m512);

// SAFETY of all blocks: only used inside `#[target_feature(enable = "avx512f,avx512dq")]`, and the
// length of every slice is asserted.
impl Avx512F32 {
    #[inline(always)]
    fn sum(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_add_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn difference(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_sub_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn product(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_mul_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn quotient(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_div_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn negative(self) -> Self {
        self.flip(Self::splat(-0.0))
    }
}

operators!(Avx512F32: Avx512F32::sum, Avx512F32::difference, Avx512F32::product, Avx512F32::quotient, Avx512F32::negative);

impl SimdF32 for Avx512F32 {
    const LANES: usize = 16;
    type Mask = __mmask16;
    type Index = __m512i;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        unsafe { Self(_mm512_set1_ps(v)) }
    }

    #[inline(always)]
    fn load(slice: &[f32]) -> Self {
        assert!(slice.len() >= Self::LANES);
        unsafe { Self(_mm512_loadu_ps(slice.as_ptr())) }
    }

    #[inline(always)]
    fn store(self, slice: &mut [f32]) {
        assert!(slice.len() >= Self::LANES);
        unsafe { _mm512_storeu_ps(slice.as_mut_ptr(), self.0) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(_mm512_andnot_ps(_mm512_set1_ps(-0.0), self.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(_mm512_sqrt_ps(self.0)) }
    }

    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm512_fmadd_ps(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm512_fnmadd_ps(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn fmsub(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm512_fmsub_ps(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_min_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_max_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn round(self) -> Self {
        const MODE: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
        unsafe { Self(_mm512_roundscale_ps::<MODE>(self.0)) }
    }

    #[inline(always)]
    fn floor(self) -> Self {
        const MODE: i32 = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC;
        unsafe { Self(_mm512_roundscale_ps::<MODE>(self.0)) }
    }

    #[inline(always)]
    fn ceil(self) -> Self {
        const MODE: i32 = _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC;
        unsafe { Self(_mm512_roundscale_ps::<MODE>(self.0)) }
    }

    #[inline(always)]
    fn sign(self) -> Self {
        unsafe { Self(_mm512_and_ps(_mm512_set1_ps(-0.0), self.0)) }
    }

    #[inline(always)]
    fn flip(self, sign: Self) -> Self {
        unsafe { Self(_mm512_xor_ps(self.0, sign.0)) }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> Self::Mask {
        unsafe { _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> Self::Mask {
        unsafe { _mm512_cmp_ps_mask::<_CMP_LT_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_le(self, rhs: Self) -> Self::Mask {
        unsafe { _mm512_cmp_ps_mask::<_CMP_LE_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        a & b
    }

    #[inline(always)]
    fn or(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        a | b
    }

    #[inline(always)]
    fn xor(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        a ^ b
    }

    #[inline(always)]
    fn not(a: Self::Mask) -> Self::Mask {
        !a
    }

    #[inline(always)]
    fn any(mask: Self::Mask) -> bool {
        mask != 0
    }

    #[inline(always)]
    fn bitmask(mask: Self::Mask) -> u32 {
        u32::from(mask)
    }

    #[inline(always)]
    fn select(mask: Self::Mask, t: Self, f: Self) -> Self {
        unsafe { Self(_mm512_mask_blend_ps(mask, f.0, t.0)) }
    }

    #[inline(always)]
    fn split(self) -> (Self, Self) {
        unsafe {
            let bits = _mm512_castps_si512(self.0);
            let raised = _mm512_add_epi32(bits, _mm512_set1_epi32(0x0040_0000));
            let k = _mm512_sub_epi32(_mm512_srli_epi32::<23>(raised), _mm512_set1_epi32(127));
            let exponent = _mm512_sub_epi32(
                _mm512_and_si512(raised, _mm512_set1_epi32(0x7F80_0000)),
                _mm512_set1_epi32(0x3F80_0000),
            );
            let m = _mm512_castsi512_ps(_mm512_sub_epi32(bits, exponent));
            (Self(_mm512_cvtepi32_ps(k)), Self(m))
        }
    }

    #[inline(always)]
    fn pow2i(self) -> Self {
        unsafe {
            let biased = _mm512_add_ps(self.0, _mm512_set1_ps(12_583_039.0));
            Self(_mm512_castsi512_ps(_mm512_slli_epi32::<23>(
                _mm512_castps_si512(biased),
            )))
        }
    }

    #[inline(always)]
    fn quarter_turns(self) -> (Self::Mask, Self, Self) {
        unsafe {
            // The last bits of the sum are those of the integer
            let bits = _mm512_add_ps(self.0, _mm512_set1_ps(12_582_912.0));
            let bits = _mm512_castps_si512(bits);
            let odd = _mm512_test_epi32_mask(bits, _mm512_set1_epi32(1));
            let top = _mm512_set1_epi32(i32::MIN);
            let sine = _mm512_and_si512(_mm512_slli_epi32::<30>(bits), top);
            let next = _mm512_add_epi32(bits, _mm512_set1_epi32(1));
            let cosine = _mm512_and_si512(_mm512_slli_epi32::<30>(next), top);
            (
                odd,
                Self(_mm512_castsi512_ps(sine)),
                Self(_mm512_castsi512_ps(cosine)),
            )
        }
    }

    #[inline(always)]
    fn index(places: &[u32; WIDEST_SINGLE]) -> Self::Index {
        unsafe { _mm512_loadu_si512(places.as_ptr().cast()) }
    }

    #[inline(always)]
    fn pick(two: [Self; 2], index: Self::Index) -> Self {
        unsafe { Self(_mm512_permutex2var_ps(two[0].0, index, two[1].0)) }
    }

    #[inline(always)]
    fn pack(self, mask: Self::Mask, slice: &mut [f32]) {
        Self(unsafe { _mm512_maskz_compress_ps(mask, self.0) }).store(slice);
    }
}

double_operators!(Avx512F64);

impl SimdMixed for Avx512F64 {
    type Single = Avx512F32;
    const HALVES: usize = 2;

    #[inline(always)]
    fn narrow([low, high]: [Self; 2]) -> Avx512F32 {
        unsafe {
            Avx512F32(_mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(_mm512_cvtpd_ps(low.0)),
                _mm512_cvtpd_ps(high.0),
            ))
        }
    }

    #[inline(always)]
    fn widen(single: Avx512F32, half: usize) -> Self {
        unsafe {
            Self(_mm512_cvtps_pd(if half == 0 {
                _mm512_castps512_ps256(single.0)
            } else {
                _mm512_extractf32x8_ps::<1>(single.0)
            }))
        }
    }

    #[inline(always)]
    fn widen_mask(mask: __mmask16, half: usize) -> __mmask8 {
        (mask >> (8 * half)) as __mmask8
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
            #[target_feature(enable = "avx512f,avx512dq")]
            unsafe fn call<T: MixedStage<Avx512F64>>(stage: T) -> T::Output {
                stage.run()
            }
            // SAFETY: Only reached from `run_mixed_avx512`, which verified AVX-512 support.
            unsafe { call(stage) }
        }
    }
}
