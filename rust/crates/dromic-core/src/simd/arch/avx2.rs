//! x86_64 4-lane AVX2 + FMA [`SimdF64`] backend.

#![allow(unsafe_code)]

use core::arch::x86_64::{
    __m256d, _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ, _CMP_NEQ_UQ,
    _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm_loadu_ps, _mm256_add_epi64, _mm256_add_pd,
    _mm256_and_pd, _mm256_and_si256, _mm256_andnot_pd, _mm256_blendv_pd, _mm256_castpd_si256,
    _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_cvtps_pd, _mm256_div_pd, _mm256_fmadd_pd,
    _mm256_fmsub_pd, _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_max_pd, _mm256_min_pd,
    _mm256_movemask_pd, _mm256_mul_pd, _mm256_or_pd, _mm256_or_si256, _mm256_permute2f128_pd,
    _mm256_round_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_shuffle_pd, _mm256_sqrt_pd,
    _mm256_srli_epi64, _mm256_storeu_pd, _mm256_sub_epi64, _mm256_sub_pd, _mm256_xor_pd,
};

use crate::simd::SimdF64;

/// 4-lane `f64` AVX2 + FMA SIMD vector.
#[derive(Copy, Clone)]
pub(crate) struct Avx2F64(__m256d);

const LN_SPLIT_OFFSET: i64 = 0x0009_5F61_9980_C433;
const LN_EXP_MASK: i64 = 0x7FF0_0000_0000_0000;
const LN_ONE_BITS: i64 = 0x3FF0_0000_0000_0000;
const TWO52_BITS: i64 = 0x4330_0000_0000_0000;
const TWO52_PLUS_1023: f64 = 4_503_599_627_371_519.0;

impl SimdF64 for Avx2F64 {
    const LANES: usize = 4;
    type Mask = __m256d;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        // SAFETY: Only constructed inside `#[target_feature(enable = "avx2,fma")]`.
        unsafe { Self(_mm256_set1_pd(v)) }
    }

    #[inline(always)]
    fn load_unaligned(slice: &[f64]) -> Self {
        assert!(slice.len() >= Self::LANES);
        // SAFETY: Bounds asserted above; AVX2 enabled by caller wrapper.
        unsafe { Self(_mm256_loadu_pd(slice.as_ptr())) }
    }

    #[inline(always)]
    fn load_f32_unaligned(slice: &[f32]) -> Self {
        assert!(slice.len() >= Self::LANES);
        // SAFETY: Bounds asserted above; loads 4 `f32` and widens to 4 `f64`.
        unsafe { Self(_mm256_cvtps_pd(_mm_loadu_ps(slice.as_ptr()))) }
    }

    #[inline(always)]
    fn load_deinterleave_3(pts: &[[f64; 3]]) -> (Self, Self, Self) {
        assert!(pts.len() >= Self::LANES);
        // SAFETY: `pts.len() >= 4` guarantees 12 contiguous `f64`s (96 bytes).
        // 3 wide 256-bit loads + 3 perm2f128 + 3 shufpd: zero stack STLF stalls.
        unsafe {
            let ptr = pts.as_ptr().cast::<f64>();
            let v0 = _mm256_loadu_pd(ptr); // [x0, y0 | z0, x1]
            let v1 = _mm256_loadu_pd(ptr.add(4)); // [y1, z1 | x2, y2]
            let v2 = _mm256_loadu_pd(ptr.add(8)); // [z2, x3 | y3, z3]

            let lo0_hi1 = _mm256_permute2f128_pd::<0x30>(v0, v1); // [x0, y0 | x2, y2]
            let hi0_lo2 = _mm256_permute2f128_pd::<0x21>(v0, v2); // [z0, x1 | z2, x3]
            let lo1_hi2 = _mm256_permute2f128_pd::<0x30>(v1, v2); // [y1, z1 | y3, z3]

            let xs = _mm256_shuffle_pd::<0b1010>(lo0_hi1, hi0_lo2); // [x0, x1 | x2, x3]
            let ys = _mm256_shuffle_pd::<0b0101>(lo0_hi1, lo1_hi2); // [y0, y1 | y2, y3]
            let zs = _mm256_shuffle_pd::<0b1010>(hi0_lo2, lo1_hi2); // [z0, z1 | z2, z3]
            (Self(xs), Self(ys), Self(zs))
        }
    }

    #[inline(always)]
    fn store_unaligned(self, slice: &mut [f64]) {
        assert!(slice.len() >= Self::LANES);
        // SAFETY: Bounds asserted above; AVX2 enabled by caller wrapper.
        unsafe { _mm256_storeu_pd(slice.as_mut_ptr(), self.0) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_add_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_sub_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_mul_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_div_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        unsafe { Self(_mm256_xor_pd(self.0, _mm256_set1_pd(-0.0))) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(_mm256_andnot_pd(_mm256_set1_pd(-0.0), self.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(_mm256_sqrt_pd(self.0)) }
    }

    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm256_fmadd_pd(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm256_fnmadd_pd(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn fmsub(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm256_fmsub_pd(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_min_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_max_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn round_ties_even(self) -> Self {
        unsafe {
            Self(_mm256_round_pd::<
                { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
            >(self.0))
        }
    }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        unsafe {
            let sign_mask = _mm256_set1_pd(-0.0);
            Self(_mm256_or_pd(
                _mm256_andnot_pd(sign_mask, self.0),
                _mm256_and_pd(sign_mask, sign.0),
            ))
        }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> Self::Mask {
        unsafe { _mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_ne(self, rhs: Self) -> Self::Mask {
        unsafe { _mm256_cmp_pd::<_CMP_NEQ_UQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> Self::Mask {
        unsafe { _mm256_cmp_pd::<_CMP_LT_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_le(self, rhs: Self) -> Self::Mask {
        unsafe { _mm256_cmp_pd::<_CMP_LE_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_gt(self, rhs: Self) -> Self::Mask {
        unsafe { _mm256_cmp_pd::<_CMP_GT_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_ge(self, rhs: Self) -> Self::Mask {
        unsafe { _mm256_cmp_pd::<_CMP_GE_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn mask_and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { _mm256_and_pd(a, b) }
    }

    #[inline(always)]
    fn mask_or(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { _mm256_or_pd(a, b) }
    }

    #[inline(always)]
    fn mask_andnot(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // Intel `_mm256_andnot_pd(x, y)` computes `(!x) & y`, so pass `(b, a)` for `a & !b`.
        unsafe { _mm256_andnot_pd(b, a) }
    }

    #[inline(always)]
    fn mask_not(a: Self::Mask) -> Self::Mask {
        unsafe { _mm256_xor_pd(a, _mm256_castsi256_pd(_mm256_set1_epi64x(-1))) }
    }

    #[inline(always)]
    fn select(mask: Self::Mask, t: Self, f: Self) -> Self {
        // Intel `_mm256_blendv_pd(false_val, true_val, mask)`.
        unsafe { Self(_mm256_blendv_pd(f.0, t.0, mask)) }
    }

    #[inline(always)]
    fn all_true(mask: Self::Mask) -> bool {
        unsafe { _mm256_movemask_pd(mask) == 0b1111 }
    }

    #[inline(always)]
    fn any_true(mask: Self::Mask) -> bool {
        unsafe { _mm256_movemask_pd(mask) != 0 }
    }

    #[inline(always)]
    fn bitmask(mask: Self::Mask) -> u32 {
        unsafe { _mm256_movemask_pd(mask) as u32 }
    }

    #[inline(always)]
    fn is_finite(self) -> Self::Mask {
        self.abs().cmp_lt(Self::splat(f64::INFINITY))
    }

    #[inline(always)]
    fn ln_pos_split(self) -> (Self, Self) {
        unsafe {
            let bits = _mm256_castpd_si256(self.0);
            let adj = _mm256_add_epi64(bits, _mm256_set1_epi64x(LN_SPLIT_OFFSET));
            let e_biased = _mm256_srli_epi64::<52>(adj);
            let k_f64 = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(e_biased, _mm256_set1_epi64x(TWO52_BITS))),
                _mm256_set1_pd(TWO52_PLUS_1023),
            );
            let exp_k = _mm256_sub_epi64(
                _mm256_and_si256(adj, _mm256_set1_epi64x(LN_EXP_MASK)),
                _mm256_set1_epi64x(LN_ONE_BITS),
            );
            let m_f64 = _mm256_castsi256_pd(_mm256_sub_epi64(bits, exp_k));
            (Self(k_f64), Self(m_f64))
        }
    }
}
