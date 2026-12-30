//! x86_64 4-lane AVX2 + FMA [`SimdF64`] backend.

#![allow(unsafe_code)]

use core::arch::x86_64::{
    __m256, __m256d, __m256i, _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ,
    _CMP_NEQ_UQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _MM_FROUND_TO_NEG_INF,
    _MM_FROUND_TO_POS_INF, _mm_loadu_ps, _mm_set1_epi64x, _mm256_add_epi32, _mm256_add_epi64,
    _mm256_add_pd, _mm256_add_ps, _mm256_and_pd, _mm256_and_ps, _mm256_and_si256, _mm256_andnot_pd,
    _mm256_andnot_ps, _mm256_blendv_pd, _mm256_blendv_ps, _mm256_castpd_si256, _mm256_castps_si256,
    _mm256_castps256_ps128, _mm256_castsi256_pd, _mm256_castsi256_ps, _mm256_castsi256_si128,
    _mm256_cmp_pd, _mm256_cmp_ps, _mm256_cvtepi32_epi64, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32,
    _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_div_pd, _mm256_div_ps, _mm256_extractf128_ps,
    _mm256_extracti128_si256, _mm256_fmadd_pd, _mm256_fmadd_ps, _mm256_fmsub_pd, _mm256_fmsub_ps,
    _mm256_fnmadd_pd, _mm256_fnmadd_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_loadu_si256,
    _mm256_max_pd, _mm256_max_ps, _mm256_min_pd, _mm256_min_ps, _mm256_movemask_pd,
    _mm256_movemask_ps, _mm256_mul_pd, _mm256_mul_ps, _mm256_or_pd, _mm256_or_ps, _mm256_or_si256,
    _mm256_permute2f128_pd, _mm256_permutevar8x32_ps, _mm256_round_pd, _mm256_round_ps,
    _mm256_set_m128, _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_set1_ps,
    _mm256_shuffle_pd, _mm256_slli_epi32, _mm256_slli_epi64, _mm256_sqrt_pd, _mm256_sqrt_ps,
    _mm256_srai_epi32, _mm256_srli_epi32, _mm256_srli_epi64, _mm256_storeu_pd, _mm256_storeu_ps,
    _mm256_sub_epi32, _mm256_sub_epi64, _mm256_sub_pd, _mm256_sub_ps, _mm256_xor_pd, _mm256_xor_ps,
};

use crate::simd::SimdF64;
use crate::simd::single::{
    MixedStage, SimdF32, SimdMixed, WIDEST_SINGLE, double_operators, operators,
};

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

    #[inline(always)]
    fn pow2i(self) -> Self {
        unsafe {
            let biased =
                _mm256_castpd_si256(_mm256_add_pd(self.0, _mm256_set1_pd(TWO52_PLUS_1023)));
            Self(_mm256_castsi256_pd(_mm256_slli_epi64::<52>(biased)))
        }
    }
}

/// The places of the set bits of a mask, one byte each, lowest first.
static SET_BITS: [u64; 256] = {
    let mut all = [0; 256];
    let mut mask = 0;
    while mask < 256 {
        let (mut bit, mut count) = (0, 0);
        while bit < 8 {
            if mask >> bit & 1 == 1 {
                all[mask] |= (bit as u64) << (8 * count);
                count += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    all
};

/// 8-lane `f32` AVX2 + FMA SIMD vector.
#[derive(Copy, Clone)]
pub(crate) struct Avx2F32(__m256);

// SAFETY of all blocks: only used inside `#[target_feature(enable = "avx2,fma")]`, and the length of
// every slice is asserted.
impl Avx2F32 {
    #[inline(always)]
    fn sum(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_add_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn difference(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_sub_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn product(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_mul_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn quotient(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_div_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn negative(self) -> Self {
        self.flip(Self::splat(-0.0))
    }
}

operators!(Avx2F32: Avx2F32::sum, Avx2F32::difference, Avx2F32::product, Avx2F32::quotient, Avx2F32::negative);

impl SimdF32 for Avx2F32 {
    const LANES: usize = 8;
    type Mask = __m256;
    /// The places, and as a mask whether they belong to the second vector.
    type Index = (__m256i, __m256);

    #[inline(always)]
    fn splat(v: f32) -> Self {
        unsafe { Self(_mm256_set1_ps(v)) }
    }

    #[inline(always)]
    fn load(slice: &[f32]) -> Self {
        assert!(slice.len() >= Self::LANES);
        unsafe { Self(_mm256_loadu_ps(slice.as_ptr())) }
    }

    #[inline(always)]
    fn store(self, slice: &mut [f32]) {
        assert!(slice.len() >= Self::LANES);
        unsafe { _mm256_storeu_ps(slice.as_mut_ptr(), self.0) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(_mm256_andnot_ps(_mm256_set1_ps(-0.0), self.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(_mm256_sqrt_ps(self.0)) }
    }

    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm256_fmadd_ps(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm256_fnmadd_ps(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn fmsub(self, b: Self, c: Self) -> Self {
        unsafe { Self(_mm256_fmsub_ps(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_min_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_max_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn round(self) -> Self {
        const MODE: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
        unsafe { Self(_mm256_round_ps::<MODE>(self.0)) }
    }

    #[inline(always)]
    fn floor(self) -> Self {
        const MODE: i32 = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC;
        unsafe { Self(_mm256_round_ps::<MODE>(self.0)) }
    }

    #[inline(always)]
    fn ceil(self) -> Self {
        const MODE: i32 = _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC;
        unsafe { Self(_mm256_round_ps::<MODE>(self.0)) }
    }

    #[inline(always)]
    fn sign(self) -> Self {
        unsafe { Self(_mm256_and_ps(_mm256_set1_ps(-0.0), self.0)) }
    }

    #[inline(always)]
    fn flip(self, sign: Self) -> Self {
        unsafe { Self(_mm256_xor_ps(self.0, sign.0)) }
    }

    #[inline(always)]
    fn cmp_eq(self, rhs: Self) -> Self::Mask {
        unsafe { _mm256_cmp_ps::<_CMP_EQ_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_lt(self, rhs: Self) -> Self::Mask {
        unsafe { _mm256_cmp_ps::<_CMP_LT_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn cmp_le(self, rhs: Self) -> Self::Mask {
        unsafe { _mm256_cmp_ps::<_CMP_LE_OQ>(self.0, rhs.0) }
    }

    #[inline(always)]
    fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { _mm256_and_ps(a, b) }
    }

    #[inline(always)]
    fn or(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { _mm256_or_ps(a, b) }
    }

    #[inline(always)]
    fn xor(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { _mm256_xor_ps(a, b) }
    }

    #[inline(always)]
    fn not(a: Self::Mask) -> Self::Mask {
        unsafe { _mm256_xor_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn any(mask: Self::Mask) -> bool {
        unsafe { _mm256_movemask_ps(mask) != 0 }
    }

    #[inline(always)]
    fn bitmask(mask: Self::Mask) -> u32 {
        unsafe { _mm256_movemask_ps(mask) as u32 }
    }

    #[inline(always)]
    fn select(mask: Self::Mask, t: Self, f: Self) -> Self {
        unsafe { Self(_mm256_blendv_ps(f.0, t.0, mask)) }
    }

    #[inline(always)]
    fn split(self) -> (Self, Self) {
        unsafe {
            let bits = _mm256_castps_si256(self.0);
            let raised = _mm256_add_epi32(bits, _mm256_set1_epi32(0x0040_0000));
            let k = _mm256_sub_epi32(_mm256_srli_epi32::<23>(raised), _mm256_set1_epi32(127));
            let exponent = _mm256_sub_epi32(
                _mm256_and_si256(raised, _mm256_set1_epi32(0x7F80_0000)),
                _mm256_set1_epi32(0x3F80_0000),
            );
            let m = _mm256_castsi256_ps(_mm256_sub_epi32(bits, exponent));
            (Self(_mm256_cvtepi32_ps(k)), Self(m))
        }
    }

    #[inline(always)]
    fn pow2i(self) -> Self {
        unsafe {
            let biased = _mm256_add_ps(self.0, _mm256_set1_ps(12_583_039.0));
            Self(_mm256_castsi256_ps(_mm256_slli_epi32::<23>(
                _mm256_castps_si256(biased),
            )))
        }
    }

    #[inline(always)]
    fn quarter_turns(self) -> (Self::Mask, Self, Self) {
        unsafe {
            // The last bits of the sum are those of the integer
            let bits = _mm256_add_ps(self.0, _mm256_set1_ps(12_582_912.0));
            let bits = _mm256_castps_si256(bits);
            let odd = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<31>(bits));
            let top = _mm256_set1_epi32(i32::MIN);
            let sine = _mm256_and_si256(_mm256_slli_epi32::<30>(bits), top);
            let next = _mm256_add_epi32(bits, _mm256_set1_epi32(1));
            let cosine = _mm256_and_si256(_mm256_slli_epi32::<30>(next), top);
            (
                _mm256_castsi256_ps(odd),
                Self(_mm256_castsi256_ps(sine)),
                Self(_mm256_castsi256_ps(cosine)),
            )
        }
    }

    #[inline(always)]
    fn index(places: &[u32; WIDEST_SINGLE]) -> Self::Index {
        unsafe {
            let places = _mm256_loadu_si256(places.as_ptr().cast());
            // The fourth bit becomes the sign
            let second = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(places));
            (places, second)
        }
    }

    #[inline(always)]
    fn pick(two: [Self; 2], (places, second): Self::Index) -> Self {
        unsafe {
            Self(_mm256_blendv_ps(
                _mm256_permutevar8x32_ps(two[0].0, places),
                _mm256_permutevar8x32_ps(two[1].0, places),
                second,
            ))
        }
    }

    #[inline(always)]
    fn pack(self, mask: Self::Mask, slice: &mut [f32]) {
        let places = SET_BITS[Self::bitmask(mask) as usize & 255];
        let packed = unsafe {
            let places = _mm256_cvtepu8_epi32(_mm_set1_epi64x(places as i64));
            Self(_mm256_permutevar8x32_ps(self.0, places))
        };
        packed.store(slice);
    }
}

double_operators!(Avx2F64);

impl SimdMixed for Avx2F64 {
    type Single = Avx2F32;
    const HALVES: usize = 2;

    #[inline(always)]
    fn narrow([low, high]: [Self; 2]) -> Avx2F32 {
        unsafe {
            Avx2F32(_mm256_set_m128(
                _mm256_cvtpd_ps(high.0),
                _mm256_cvtpd_ps(low.0),
            ))
        }
    }

    #[inline(always)]
    fn widen(single: Avx2F32, half: usize) -> Self {
        unsafe {
            Self(_mm256_cvtps_pd(if half == 0 {
                _mm256_castps256_ps128(single.0)
            } else {
                _mm256_extractf128_ps::<1>(single.0)
            }))
        }
    }

    #[inline(always)]
    fn widen_mask(mask: __m256, half: usize) -> __m256d {
        unsafe {
            let mask = _mm256_castps_si256(mask);
            _mm256_castsi256_pd(_mm256_cvtepi32_epi64(if half == 0 {
                _mm256_castsi256_si128(mask)
            } else {
                _mm256_extracti128_si256::<1>(mask)
            }))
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
            #[target_feature(enable = "avx2,fma")]
            unsafe fn call<T: MixedStage<Avx2F64>>(stage: T) -> T::Output {
                stage.run()
            }
            // SAFETY: Only reached from `run_mixed_avx2`, which verified AVX2+FMA support.
            unsafe { call(stage) }
        }
    }
}
