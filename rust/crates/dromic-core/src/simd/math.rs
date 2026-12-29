//! Bounded-domain Remez minimax SIMD transcendental math (`<= 0.55–0.70 ULP`, 100% safe Rust).
//!
//! All constants and polynomial tables are reproducibly derived and bit-for-bit verified
//! by `scripts/derive_simd_coeffs.py --check`. Every function is `#[inline(always)]` and
//! generic over [`SimdF64`] so LLVM emits pure register-only SIMD code under the active
//! runtime-dispatched ISA (`AVX-512` / `AVX2+FMA` / `NEON` / `Scalar`).
//!
//! The lean functions at the end serve the geodesic between two points, whose own rounding errors
//! are larger. They need fewer operations and reach `<= 0.9 ULP` for sine and cosine and
//! `<= 2.5 ULP` for azimuths.

use crate::simd::SimdF64;

// Compensated mathematical constants (verified bit-for-bit by scripts/derive_simd_coeffs.py --check)
pub(crate) const DEG2RAD_HI: f64 = 0.017453292519943295; // 0x3f91df46a2529d39
pub(crate) const DEG2RAD_LO: f64 = 2.9486522708701687e-19; // 0x3c15c1d8becdd291
pub(crate) const RAD2DEG_HI: f64 = 57.29577951308232; // 0x404ca5dc1a63c1f8
pub(crate) const RAD2DEG_LO: f64 = -1.9878495670576283e-15; // 0xbce1e7ab456405f9
#[allow(clippy::approx_constant)]
const PI_2_HI: f64 = 1.5707963267948966; // 0x3ff921fb54442d18
const PI_2_LO: f64 = 6.123233995736766e-17; // 0x3c91a62633145c07
#[allow(clippy::approx_constant)]
const PI_2_CW0: f64 = 1.5707963267341256; // 0x3ff921fb54400000
const PI_2_CW1: f64 = 6.077100506303966e-11; // 0x3dd0b4611a600000
const PI_2_CW2: f64 = 2.0222662487111665e-21; // 0x3ba3198a2e000000
const PI_2_CW3: f64 = 8.4784276603689e-32; // 0x397b839a252049c1
#[allow(clippy::approx_constant)]
const PI_4_HI: f64 = 0.7853981633974474; // 0x3fe921fb54442d10
const PI_4_LO: f64 = 9.18794589678809e-16; // 0x3cd08d313198a2e0
#[allow(clippy::approx_constant)]
const FRAC_2_PI: f64 = 0.6366197723675814; // 0x3fe45f306dc9c883
#[allow(clippy::approx_constant)]
const FRAC_PI_4: f64 = 0.7853981633974483; // 0x3fe921fb54442d18
const TAN_PI_8: f64 = 0.41421356237309503; // 0x3fda827999fcef32
const SIN_PI_8: f64 = 0.3826834323650898; // only separates two cases
const FRAC_1_SQRT_2_REST: f64 = -6.835808657661922e-17; // what the constant lacks, relative to it
pub(crate) const LN2_HI: f64 = 0.6931471805598903; // 0x3fe62e42fefa3800
pub(crate) const LN2_LO: f64 = 5.497923018708371e-14; // 0x3d2ef35793c76730
const SIN_C0_LO: f64 = -9.240279662722863e-18; // 0xbc654e7f95456ead
const ATAN_C0_LO: f64 = -1.6438318284292697e-15; // 0xbcdd9cd6151f849e
const ATAN_RAD_C0_LO: f64 = -1.742113410828236e-17; // 0xbc7415cfad499c9d

// Remez minimax polynomial tables (verified bit-for-bit by scripts/derive_simd_coeffs.py --check)
const SIN_COEFFS: [f64; 7] = [
    -0.16666666666666666,    // 0xbfc5555555555555
    0.008333333333333331,    // 0x3f81111111111110
    -0.00019841269841265068, // 0xbf2a01a01a019939
    2.7557319219340764e-06,  // 0x3ec71de3a5460ad4
    -2.5052106232946404e-08, // 0xbe5ae645412ea2f5
    1.6058531690866555e-10,  // 0x3de61217f2604f6f
    -7.586701001932047e-13,  // 0xbd6ab17e2596a5da
];

const COS_COEFFS: [f64; 6] = [
    0.041666666666666664,    // 0x3fa5555555555555
    -0.0013888888888887398,  // 0xbf56c16c16c16967
    2.480158729876704e-05,   // 0x3efa01a019f4ec90
    -2.7557317272344167e-07, // 0xbe927e4fa17f65f2
    2.087614638222748e-09,   // 0x3e21eeb69037a64a
    -1.1382639806406975e-11, // 0xbda907db46c8b550
];

const LN_COEFFS: [f64; 8] = [
    0.6666666666666666,  // 0x3fe5555555555555
    0.40000000000000885, // 0x3fd9999999999a39
    0.2857142857079862,  // 0x3fd2492492476948
    0.22222222392731736, // 0x3fcc71c7201b29eb
    0.18181795541302787, // 0x3fc745cf8e298a8e
    0.15386244628590015, // 0x3fc3b1c3bf70b427
    0.13268651407796006, // 0x3fc0fbdf274ae3f8
    0.13087807942792853, // 0x3fc0c09ce773ffc9
];

const ASINH_SMALL_COEFFS: [f64; 6] = [
    -0.16666666666666657,  // 0xbfc5555555555552
    0.07499999999956193,   // 0x3fb333333332b7e5
    -0.04464285681500618,  // 0xbfa6db6db40a7a08
    0.030381854653090994,  // 0x3f9f1c6bc081e54b
    -0.022361026464841834, // 0xbf96e5cf157c66df
    0.016714049921029463,  // 0x3f911d7ce72d9a0a
];

const ATAN_DEG_COEFFS: [f64; 12] = [
    -19.09859317102744,  // 0xc033193d66ed2bfa
    11.45915590261636,   // 0x4026eb167b830158
    -8.18511135898208,   // 0xc0205ec6ea81e46e
    6.366197720401534,   // 0x401976fc8903fa34
    -5.208707041566075,  // 0xc014d5b74c77e283
    4.407361344977478,   // 0x4011a123551954d4
    -3.8195830573034097, // 0xc00e8e818fdbca6c
    3.3684103109216728,  // 0x400af2811ae7579b
    -2.997053896926216,  // 0xc007f9f764bd2dfc
    2.608844098223362,   // 0x4004dee9a791db09
    -1.9831335693990757, // 0xbfffbaea4402b34f
    0.9356317653858751,  // 0x3fedf0b2072dcb65
];

const ATAN_RAD_COEFFS: [f64; 12] = [
    -0.3333333333333333,  // 0xbfd5555555555555
    0.19999999999999815,  // 0x3fc9999999999957
    -0.14285714285662485, // 0xbfc249249248dbab
    0.11111111105396415,  // 0x3fbc71c71c32f1ac
    -0.09090908764714113, // 0xbfb745d1665a8a09
    0.07692296679498263,  // 0x3fb3b1393ab21c4d
    -0.06666430040333575, // 0xbfb110e95e0b051b
    0.058789850483709105, // 0x3fae19b40a5419f0
    -0.05230845836108923, // 0xbfaac82c9bee1bd2
    0.04553291918522001,  // 0x3fa750173d9577f8
    -0.03461221029284134, // 0xbfa1b8b10e8003b0
    0.016329854892230634, // 0x3f90b8c602d79c0a
];

/// `asin(x) = x + x^3 P(x^2)` for `|x| <= sin(pi / 8)`
const ASIN_COEFFS: [f64; 10] = [
    0.16666666666666652,  // 0x3fc5555555555550
    0.07500000000018105,  // 0x3fb3333333336629
    0.044642857102622,    // 0x3fa6db6db682f358
    0.030381947908398033, // 0x3f9f1c72029f12cd
    0.022372007995857236, // 0x3f96e8b00ac0921a
    0.01735653523456693,  // 0x3f91c5e95cd13da1
    0.013907928302747539, // 0x3f8c7bc289b92ab2
    0.012077263734600423, // 0x3f88bbf6e61f48d6
    0.006899225207313198, // 0x3f7c425caa2160da
    0.01650707548166135,  // 0x3f90e73b1562a6ad
];

// Cube root: `((1 + s) / (1 - s))^(1/3) = 1 + s^2 * E(s^2) + s * O(s^2)`
const CBRT_EVEN_COEFFS: [f64; 8] = [
    0.2222222222222222,  // 0x3fcc71c71c71c71c
    0.15637860082305072, // 0x3fc40436c82a2496
    0.12467611644179784, // 0x3fbfeac622b5b615
    0.1054378577415365,  // 0x3fbafdf9b6c29c72
    0.09229441705638826, // 0x3fb7a09b5edc4e75
    0.08264942706595119, // 0x3fb528834a4809ac
    0.07479290499692597, // 0x3fb325a0b8ef440b
    0.07733904574512855, // 0x3fb3cc7de02dde6b
];

const CBRT_ODD_COEFFS: [f64; 8] = [
    0.6666666666666666,  // 0x3fe5555555555555
    0.2716049382716113,  // 0x3fd161f9add3c13d
    0.18381344306816594, // 0x3fc78732eb457ec0
    0.14316923356023367, // 0x3fc2535e93f7a09f
    0.1191638959704573,  // 0x3fbe81866c0e9b81
    0.10310320424574884, // 0x3fba64f8ba592a2a
    0.09100365964941166, // 0x3fb74c040e02b29d
    0.0921327330884044,  // 0x3fb79602c3817bb7
];

/// `(((1 + s) / (1 - s))^(1/3) + ((1 - s) / (1 + s))^(1/3) - 2) / (2 s^2)` in powers of `q = s^2` for
/// `-tan(pi / 8)^2 <= q <= 0.0295`. The cube root from both tables has a relative error below `2e-9`.
pub(crate) const CBRT_ROUGH_EVEN_COEFFS: [f64; 6] = [
    0.222_222_222_222_222_2,
    0.156_378_742_307_652_78,
    0.124_677_241_703_164_87,
    0.105_289_486_576_529_13,
    0.089_005_000_506_028_3,
    0.057_433_514_890_970_77,
];

/// `(((1 + s) / (1 - s))^(1/3) - ((1 - s) / (1 + s))^(1/3)) / (2 s)`, likewise.
pub(crate) const CBRT_ROUGH_ODD_COEFFS: [f64; 6] = [
    0.666_666_666_666_666_6,
    0.271_605_111_587_731_7,
    0.183_814_818_239_119,
    0.142_987_453_331_193_5,
    0.115_137_803_820_415_1,
    0.072_292_794_971_861_03,
];

/// Chebyshev points `cos((2j - 1) pi / 32)`, ascending (samples of `geometry::crossing_samples`).
pub(crate) const CHEB16_NODES: [f64; 16] = [
    -0.9951847266721969,  // 0xbfefd88da3d12526
    -0.9569403357322088,  // 0xbfee9f4156c62dda
    -0.881921264348355,   // 0xbfec38b2f180bdb1
    -0.773010453362737,   // 0xbfe8bc806b151741
    -0.6343932841636455,  // 0xbfe44cf325091dd6
    -0.47139673682599764, // 0xbfde2b5d3806f63b
    -0.2902846772544624,  // 0xbfd294062ed59f06
    -0.0980171403295606,  // 0xbfb917a6bc29b42c
    0.0980171403295606,   // 0x3fb917a6bc29b42c
    0.2902846772544624,   // 0x3fd294062ed59f06
    0.47139673682599764,  // 0x3fde2b5d3806f63b
    0.6343932841636455,   // 0x3fe44cf325091dd6
    0.773010453362737,    // 0x3fe8bc806b151741
    0.881921264348355,    // 0x3fec38b2f180bdb1
    0.9569403357322088,   // 0x3fee9f4156c62dda
    0.9951847266721969,   // 0x3fefd88da3d12526
];

/// Weights `(-1)^j sin((2j - 1) pi / 32)` of the crossing sums, in the order of `CHEB16_NODES`.
pub(crate) const CHEB16_WEIGHTS: [f64; 16] = [
    0.0980171403295606,   // 0x3fb917a6bc29b42c
    -0.2902846772544624,  // 0xbfd294062ed59f06
    0.47139673682599764,  // 0x3fde2b5d3806f63b
    -0.6343932841636455,  // 0xbfe44cf325091dd6
    0.773010453362737,    // 0x3fe8bc806b151741
    -0.881921264348355,   // 0xbfec38b2f180bdb1
    0.9569403357322088,   // 0x3fee9f4156c62dda
    -0.9951847266721969,  // 0xbfefd88da3d12526
    0.9951847266721969,   // 0x3fefd88da3d12526
    -0.9569403357322088,  // 0xbfee9f4156c62dda
    0.881921264348355,    // 0x3fec38b2f180bdb1
    -0.773010453362737,   // 0xbfe8bc806b151741
    0.6343932841636455,   // 0x3fe44cf325091dd6
    -0.47139673682599764, // 0xbfde2b5d3806f63b
    0.2902846772544624,   // 0x3fd294062ed59f06
    -0.0980171403295606,  // 0xbfb917a6bc29b42c
];

/// `2^(1/3)` and `2^(-1/3)`
#[allow(clippy::excessive_precision)]
const CBRT_2: f64 = 1.2599210498948732;
#[allow(clippy::excessive_precision)]
const INV_CBRT_2: f64 = 0.7937005259840998;

/// Lean single-word `(sin, cos)` for `|r_hi + r_lo| <= pi/4` (`<= 0.55 ULP`).
///
/// Avoids double-double tail outputs and cross-dependencies between `sin` and `cos`
/// while preserving `<= 0.54 ULP` across the entire interval and exact `(0.0, 1.0)` at `0.0`.
#[inline(always)]
fn sincos_rad_fast<S: SimdF64>(r_hi: S, r_lo: S) -> (S, S) {
    let w = r_hi.mul(r_hi);
    let w_err = r_hi.fmsub(r_hi, w);
    let r3 = r_hi.mul(w);
    let r3_err = r_hi.fma(w_err, r_hi.fmsub(w, r3));
    let r5 = r3.mul(w);
    let w2 = w.mul(w);
    let w3 = w2.mul(w);
    let w4 = w2.mul(w2);

    // Estrin evaluation of P_sin_tail(w) = S1 + S2*w + ... + S6*w^5 (6 terms, depth 3).
    let s12 = w.fma(S::splat(SIN_COEFFS[2]), S::splat(SIN_COEFFS[1]));
    let s34 = w.fma(S::splat(SIN_COEFFS[4]), S::splat(SIN_COEFFS[3]));
    let s56 = w.fma(S::splat(SIN_COEFFS[6]), S::splat(SIN_COEFFS[5]));
    let p_sin_tail = w4.fma(s56, w2.fma(s34, s12));

    // Estrin evaluation of P_cos_tail(w) = C1 + C2*w + ... + C5*w^4 (5 terms, depth 3).
    let c12 = w.fma(S::splat(COS_COEFFS[2]), S::splat(COS_COEFFS[1]));
    let c34 = w.fma(S::splat(COS_COEFFS[4]), S::splat(COS_COEFFS[3]));
    let p_cos_tail = w4.fma(S::splat(COS_COEFFS[5]), w2.fma(c34, c12));

    // Exact FastTwoSum for 1 - 0.5 * w and leading quartic term + w^2 * C0:
    let one = S::splat(1.0);
    let neg_half = S::splat(-0.5);
    let c_main = w.fma(neg_half, one);
    let c_main_lo = w.fma(neg_half, one.sub(c_main));
    let c0 = S::splat(COS_COEFFS[0]);
    let c_t4 = w2.mul(c0);
    let c_main2 = c_main.add(c_t4);
    let c_main2_lo = c_main.sub(c_main2).add(c_t4);

    // FastTwoSum + TwoProd for r_hi + r3 * S0:
    let s0 = S::splat(SIN_COEFFS[0]);
    let s_t3 = r3.mul(s0);
    let s_t3_lo = r3.fmsub(s0, s_t3);
    let s_main = r_hi.add(s_t3);
    let s_main_lo = r_hi.sub(s_main).add(s_t3);

    // r_lo is O(1e-17), so c_main2 (~0.02% rel) and s_main (~0.3% rel) suffice with < 0.001 ULP error.
    let s_rem = r5.fma(
        p_sin_tail,
        r3.fma(
            S::splat(SIN_C0_LO),
            r3_err.fma(s0, r_lo.fma(c_main2, s_main_lo.add(s_t3_lo))),
        ),
    );
    // Combined w_err derivative: d/dw(-0.5*w + C0*w^2) = 2*C0*w - 0.5 (1 FMA).
    let dcos_dw = w.fma(S::splat(2.0 * COS_COEFFS[0]), neg_half);
    let c_rem = w3.fma(
        p_cos_tail,
        w_err.fma(dcos_dw, r_lo.fnmadd(s_main, c_main_lo.add(c_main2_lo))),
    );

    (s_main.add(s_rem), c_main2.add(c_rem))
}

/// Evaluates `(sin_hi, sin_lo, cos_hi, cos_lo)` for `|r_hi + r_lo| <= pi/4`
/// for single-division compensated `tan_half_chi` (`<= 0.65 ULP`).
#[inline(always)]
fn sincos_rad_pair<S: SimdF64>(r_hi: S, r_lo: S) -> (S, S, S, S) {
    let w = r_hi.mul(r_hi);
    let w_err = r_hi.fmsub(r_hi, w);
    let r3 = r_hi.mul(w);
    let r3_err = r_hi.fma(w_err, r_hi.fmsub(w, r3));
    let r5 = r3.mul(w);
    let w2 = w.mul(w);
    let w3 = w2.mul(w);
    let w4 = w2.mul(w2);

    let s12 = w.fma(S::splat(SIN_COEFFS[2]), S::splat(SIN_COEFFS[1]));
    let s34 = w.fma(S::splat(SIN_COEFFS[4]), S::splat(SIN_COEFFS[3]));
    let s56 = w.fma(S::splat(SIN_COEFFS[6]), S::splat(SIN_COEFFS[5]));
    let p_sin_tail = w4.fma(s56, w2.fma(s34, s12));

    let c12 = w.fma(S::splat(COS_COEFFS[2]), S::splat(COS_COEFFS[1]));
    let c34 = w.fma(S::splat(COS_COEFFS[4]), S::splat(COS_COEFFS[3]));
    let p_cos_tail = w4.fma(S::splat(COS_COEFFS[5]), w2.fma(c34, c12));

    let one = S::splat(1.0);
    let neg_half = S::splat(-0.5);
    let c_main = w.fma(neg_half, one);
    let c_main_lo = w.fma(neg_half, one.sub(c_main));

    let s0 = S::splat(SIN_COEFFS[0]);
    let s_t3 = r3.mul(s0);
    let s_t3_lo = r3.fmsub(s0, s_t3);
    let s_main = r_hi.add(s_t3);
    let s_main_lo = r_hi.sub(s_main).add(s_t3);

    let s_rem = r5.fma(
        p_sin_tail,
        r3.fma(
            S::splat(SIN_C0_LO),
            r3_err.fma(s0, r_lo.fma(c_main, s_main_lo.add(s_t3_lo))),
        ),
    );
    let s_hi = s_main.add(s_rem);
    let s_lo = s_main.sub(s_hi).add(s_rem);

    let dcos_dw = w.fma(S::splat(2.0 * COS_COEFFS[0]), neg_half);
    let c_rem = w2.fma(
        S::splat(COS_COEFFS[0]),
        w3.fma(p_cos_tail, w_err.fma(dcos_dw, r_lo.fnmadd(r_hi, c_main_lo))),
    );
    let c_hi = c_main.add(c_rem);
    let c_lo = c_main.sub(c_hi).add(c_rem);

    (s_hi, s_lo, c_hi, c_lo)
}

/// Computes `(sin(x_deg), cos(x_deg))` for `|x_deg| <= 45.0` degrees (`<= 0.55 ULP`).
///
/// Uses compensated 2-word `DEG2RAD_HI + DEG2RAD_LO` scaling and preserves exact
/// `(0.0, 1.0)` at `x_deg == 0.0`.
#[inline(always)]
pub fn sincos_deg_r45<S: SimdF64>(x_deg: S) -> (S, S) {
    let d2r_hi = S::splat(DEG2RAD_HI);
    let d2r_lo = S::splat(DEG2RAD_LO);
    let r_hi = x_deg.mul(d2r_hi);
    let r_lo = x_deg.fma(d2r_lo, x_deg.fmsub(d2r_hi, r_hi));
    sincos_rad_fast(r_hi, r_lo)
}

/// Computes `(sin(x_rad), cos(x_rad))` for `|x_rad| <= pi / 4` radians (`<= 0.55 ULP`).
///
/// Preserves exact `(0.0, 1.0)` at `x_rad == 0.0`.
#[inline(always)]
pub fn sincos_rad_r45<S: SimdF64>(x_rad: S) -> (S, S) {
    sincos_rad_fast(x_rad, S::splat(0.0))
}

/// Computes `(sin(lat_deg), cos(lat_deg))` for latitude `|lat_deg| <= 90.0` degrees
/// via co-latitude reduction (`<= 0.55 ULP`).
///
/// Guarantees exact `(±1.0, 0.0)` at `±90.0` and canonicalizes `-0.0` to `+0.0`.
#[inline(always)]
pub fn sincosd_lat_simd<S: SimdF64>(lat_deg: S) -> (S, S) {
    let abs_lat = lat_deg.abs();
    let high = abs_lat.cmp_gt(S::splat(45.0));
    let ang = S::select(high, S::splat(90.0).sub(abs_lat), abs_lat);
    let (s0, c0) = sincos_deg_r45(ang);
    let s_abs = S::select(high, c0, s0);
    let c_val = S::select(high, s0, c0);
    (s_abs.copysign(lat_deg).add(S::splat(0.0)), c_val)
}

/// Computes `(sin(deg), cos(deg))` for `|deg| <= 360.0` degrees via exact quadrant
/// reduction (`<= 0.55 ULP`).
///
/// Exact at all multiples of `90°` and canonicalizes `-0.0` to `+0.0`.
#[inline(always)]
pub fn sincosd_simd<S: SimdF64>(deg: S) -> (S, S) {
    let q = deg.mul(S::splat(1.0 / 90.0)).round_ties_even();
    let d = q.fnmadd(S::splat(90.0), deg);
    let (s0, c0) = sincos_deg_r45(d);

    // Reduce q mod 4 into {-2, -1, 0, 1, 2} without integer casts:
    //   q & 3 == 0 => q_mod4 ==  0
    //   q & 3 == 1 => q_mod4 == +1  (odd)
    //   q & 3 == 2 => q_mod4 == ±2  (neg_q)
    //   q & 3 == 3 => q_mod4 == -1  (odd + neg_q)
    let q_mod4 = q
        .mul(S::splat(0.25))
        .round_ties_even()
        .fnmadd(S::splat(4.0), q);
    let zero = S::splat(0.0);
    let odd = q_mod4.abs().cmp_eq(S::splat(1.0));
    let neg_q = S::mask_or(q_mod4.cmp_lt(zero), q_mod4.cmp_eq(S::splat(2.0)));

    let s1 = S::select(odd, c0, s0);
    let c1 = S::select(odd, s0.neg(), c0);
    let s_out = S::select(neg_q, s1.neg(), s1).add(zero);
    let c_out = S::select(neg_q, c1.neg(), c1).add(zero);
    (s_out, c_out)
}

/// Computes `(tan_num, tan_den)` for `|x| < pi / 2` radians such that
/// `tan_num / tan_den == tan(x)` with `tan_den > 0.0` and the sign of `x` applied to `tan_num`.
///
/// Reuses `sincos_rad_fast` (`sin <= 0.51 ULP`, `cos <= 0.53 ULP`) with zero division so
/// batch rhumb kernels can fuse `((1/xc1) + (1/xc2)) * tan(0.5 * chi12)` into a single
/// hardware division `(xc1 + xc2) * tan_num / (xc1 * xc2 * tan_den)` (`ratio <= 1.5 ULP`).
#[inline(always)]
pub fn tan_half_chi_num_den<S: SimdF64>(x: S) -> (S, S) {
    let ax = x.abs();
    let hi = ax.cmp_gt(S::splat(FRAC_PI_4));
    let u_hi = S::select(hi, S::splat(PI_2_HI).sub(ax), ax);
    let u_lo = S::select(hi, S::splat(PI_2_LO), S::splat(0.0));

    let (s, c) = sincos_rad_fast(u_hi, u_lo);
    let num = S::select(hi, c, s);
    let den = S::select(hi, s, c);
    (num.copysign(x), den)
}

/// Computes `tan(x)` for `|x| < pi / 2` radians (`<= 0.65 ULP`, typically `<= 0.54 ULP`).
///
/// Folds `|x| > pi / 4` via compensated `PI_2_HI + PI_2_LO`, reuses `sincos_rad_pair`,
/// and finishes with a single hardware division plus 1-step residual refinement.
#[inline(always)]
pub fn tan_half_chi<S: SimdF64>(x: S) -> S {
    let ax = x.abs();
    let hi = ax.cmp_gt(S::splat(FRAC_PI_4));
    // For ax in (pi/4, pi/2), PI_2_HI - ax is exact by Sterbenz's Lemma.
    let u_hi = S::select(hi, S::splat(PI_2_HI).sub(ax), ax);
    let u_lo = S::select(hi, S::splat(PI_2_LO), S::splat(0.0));

    let (s_hi, s_lo, c_hi, c_lo) = sincos_rad_pair(u_hi, u_lo);
    let num = S::select(hi, c_hi, s_hi);
    let dnum = S::select(hi, c_lo, s_lo);
    let den = S::select(hi, s_hi, c_hi);
    let dden = S::select(hi, s_lo, c_lo);

    let inv_den = S::splat(1.0).div(den);
    let q = num.mul(inv_den);
    let err = q.fnmadd(dden, q.fnmadd(den, num).add(dnum));
    err.fma(inv_den, q).copysign(x)
}

/// Core `ln(2^k * m) + corr` reconstruction given precomputed `inv_den ≈ 1 / (m + 1)`.
#[inline(always)]
fn ln_pos_core<S: SimdF64>(k: S, u: S, den: S, den_lo: S, inv_den: S, corr: S) -> S {
    let two = S::splat(2.0);
    let zero = S::splat(0.0);

    let z = u.mul(inv_den);
    let z_lo = z.fnmadd(den_lo, z.fnmadd(den, u)).mul(inv_den);

    // Estrin evaluation of P_ln(z^2) (8 terms, depth 3):
    let w = z.mul(z);
    let z3 = z.mul(w);
    let w2 = w.mul(w);
    let w4 = w2.mul(w2);

    let l01 = w.fma(S::splat(LN_COEFFS[1]), S::splat(LN_COEFFS[0]));
    let l23 = w.fma(S::splat(LN_COEFFS[3]), S::splat(LN_COEFFS[2]));
    let l45 = w.fma(S::splat(LN_COEFFS[5]), S::splat(LN_COEFFS[4]));
    let l67 = w.fma(S::splat(LN_COEFFS[7]), S::splat(LN_COEFFS[6]));
    let l03 = w2.fma(l23, l01);
    let l47 = w2.fma(l67, l45);
    let p_ln = w4.fma(l47, l03);

    // k * LN2_HI is exact for all |k| <= 1024; FastTwoSum with 2*z (|hi| > |2*z| when k != 0):
    let hi = k.mul(S::splat(LN2_HI));
    let two_z = z.add(z);
    let s_hi = hi.add(two_z);
    let s_lo = S::select(k.cmp_eq(zero), zero, hi.sub(s_hi).add(two_z));

    let tail = k.fma(
        S::splat(LN2_LO),
        z3.fma(p_ln, two.fma(z_lo, s_lo.add(corr))),
    );
    s_hi.add(tail)
}

/// Computes `ln(v)` for finite positive normal `v > 0.0` (`<= 0.60 ULP`, typically `<= 0.53 ULP`).
///
/// Uses pure-register [`SimdF64::ln_pos_split`] with zero lookup tables and preserves
/// exact `ln_pos(1.0) == 0.0`.
#[inline(always)]
pub fn ln_pos<S: SimdF64>(v: S) -> S {
    let (k, m) = v.ln_pos_split();
    let one = S::splat(1.0);
    let two = S::splat(2.0);
    let u = m.sub(one);
    let den = two.add(u);
    let den_lo = two.sub(den).add(u);
    let inv_den = one.div(den);
    ln_pos_core(k, u, den, den_lo, inv_den, S::splat(0.0))
}

/// 6-term odd Remez minimax polynomial for `asinh(au)` on `0 <= au < 0.125`.
///
/// Standalone `#[inline(always)]` helper (never a closure!) so LLVM always compiles it
/// inside the caller's `#[target_feature]` function with zero outlining or `vzeroupper`.
#[inline(always)]
fn asinh_small_poly<S: SimdF64>(au: S, w: S) -> S {
    let u3 = au.mul(w);
    let w2 = w.mul(w);
    let w4 = w2.mul(w2);
    let h01 = w.fma(
        S::splat(ASINH_SMALL_COEFFS[1]),
        S::splat(ASINH_SMALL_COEFFS[0]),
    );
    let h23 = w.fma(
        S::splat(ASINH_SMALL_COEFFS[3]),
        S::splat(ASINH_SMALL_COEFFS[2]),
    );
    let h45 = w.fma(
        S::splat(ASINH_SMALL_COEFFS[5]),
        S::splat(ASINH_SMALL_COEFFS[4]),
    );
    let p_small = w4.fma(h45, w2.fma(h23, h01));
    u3.fma(p_small, au)
}

/// Computes `asinh(u)` for finite `|u| <= 1e150` (`<= 0.70 ULP`, typically `<= 0.53 ULP`).
///
/// Uses a fast-exiting 6-term odd Remez polynomial when all lanes have `|u| < 0.125`,
/// and a single-division (Montgomery batch-inverted) compensated `ln(|u| + sqrt(1 + u^2))`
/// for `|u| >= 0.125`.
#[inline(always)]
pub fn asinh_fast<S: SimdF64>(u: S) -> S {
    let au = u.abs();
    let is_small = au.cmp_lt(S::splat(0.125));
    let w = au.mul(au);

    if S::all_true(is_small) {
        return asinh_small_poly(au, w).copysign(u);
    }

    // General regime (|u| >= 0.125): compensated v = |u| + sqrt(1 + u^2)
    let one = S::splat(1.0);
    let two = S::splat(2.0);
    let zero = S::splat(0.0);
    let r = one.add(w);
    let s = r.sqrt();
    // Knuth TwoSum for 1 + u^2 = r + r_lo executes in parallel with `sqrt`:
    let au2_lo = au.fmsub(au, w);
    let vr = r.sub(one);
    let r_lo = one.sub(r.sub(vr)).add(w.sub(vr)).add(au2_lo);
    let d_r = s.fnmadd(s, r).add(r_lo);
    // Exact FastTwoSum for v + v_add_lo = s + |u| (since s >= |u| always):
    let v = s.add(au);
    let v_add_lo = s.sub(v).add(au);
    let two_s = s.add(s);
    // Guard against overflow in `(2*s*v) * den` for extreme |u| > 1e70 (where corr == 0 exact):
    let huge = au.cmp_gt(S::splat(1.0e70));
    let corr_den = S::select(huge, one, two_s.mul(v));
    let corr_num = S::select(huge, zero, two_s.fma(v_add_lo, d_r));

    // Montgomery batch inversion computes both `1 / (m + 1)` and `1 / (2*s*v)` from ONE `div`:
    let (k, m) = v.ln_pos_split();
    let u_m = m.sub(one);
    let den = two.add(u_m);
    let den_lo = two.sub(den).add(u_m);
    let inv_ab = one.div(den.mul(corr_den));
    let inv_den = corr_den.mul(inv_ab);
    let corr = corr_num.mul(den.mul(inv_ab));
    let large_abs = ln_pos_core(k, u_m, den, den_lo, inv_den, corr);

    // Branchless blend avoids a ~28% unpredictable branch on global latitude sweeps while
    // `asinh_small_poly` executes out-of-order inside the `sqrt`/`div` latency shadow.
    let small_abs = asinh_small_poly(au, w);
    S::select(is_small, small_abs, large_abs).copysign(u)
}

/// Evaluates `offset + (180/pi) * atan(u_hi + u_lo)` for `|u_hi + u_lo| <= sqrt(2) - 1`.
#[inline(always)]
fn atan_deg_eval<S: SimdF64>(u_hi: S, u_lo: S, offset: S, has_offset: S::Mask) -> S {
    let (s2_hi, tail) = atan_deg_parts(u_hi, u_lo, offset, has_offset);
    s2_hi.add(tail)
}

/// The two parts of [`atan_deg_eval`] before the last rounding.
#[inline(always)]
fn atan_deg_parts<S: SimdF64>(u_hi: S, u_lo: S, offset: S, has_offset: S::Mask) -> (S, S) {
    let w = u_hi.mul(u_hi);
    let u3 = u_hi.mul(w);
    let u5 = u3.mul(w);
    let w2 = w.mul(w);
    let w4 = w2.mul(w2);
    let w8 = w4.mul(w4);

    // Estrin evaluation of P_atan_tail(w) = T1 + T2*w + ... + T11*w^10 (11 terms, depth 4),
    // pulling T0 out so the leading cubic term avoids multi-level Estrin rounding.
    let a12 = w.fma(S::splat(ATAN_DEG_COEFFS[2]), S::splat(ATAN_DEG_COEFFS[1]));
    let a34 = w.fma(S::splat(ATAN_DEG_COEFFS[4]), S::splat(ATAN_DEG_COEFFS[3]));
    let a56 = w.fma(S::splat(ATAN_DEG_COEFFS[6]), S::splat(ATAN_DEG_COEFFS[5]));
    let a78 = w.fma(S::splat(ATAN_DEG_COEFFS[8]), S::splat(ATAN_DEG_COEFFS[7]));
    let a910 = w.fma(S::splat(ATAN_DEG_COEFFS[10]), S::splat(ATAN_DEG_COEFFS[9]));

    let a14 = w2.fma(a34, a12);
    let a58 = w2.fma(a78, a56);
    let a911 = w2.fma(S::splat(ATAN_DEG_COEFFS[11]), a910);
    let p_atan_tail = w8.fma(a911, w4.fma(a58, a14));

    // Compensated linear term: (RAD2DEG_HI + RAD2DEG_LO) * u_hi + RAD2DEG / (1 + u^2) * u_lo
    let r2d_hi = S::splat(RAD2DEG_HI);
    let r2d_lo = S::splat(RAD2DEG_LO);
    let one = S::splat(1.0);
    let zero = S::splat(0.0);
    let lin_hi = u_hi.mul(r2d_hi);
    let deriv_scale = w.fnmadd(one.sub(w), one); // 1 - w + w^2 ≈ 1/(1 + w)
    let lin_lo = u_hi.fma(
        r2d_lo,
        u_hi.fmsub(r2d_hi, lin_hi)
            .add(u_lo.mul(r2d_hi).mul(deriv_scale)),
    );

    // Exact FastTwoSum(offset, lin_hi): when has_offset is true, |offset| >= 45 > 23.73 >= |lin_hi|.
    let s_hi = offset.add(lin_hi);
    let s_lo = S::select(has_offset, offset.sub(s_hi).add(lin_hi), zero);

    // FastTwoSum for leading cubic term s_hi + u3 * T0 (|s_hi| >= 15*|t3| always):
    let t3 = u3.mul(S::splat(ATAN_DEG_COEFFS[0]));
    let s2_hi = s_hi.add(t3);
    let s2_lo = s_hi.sub(s2_hi).add(t3);

    let tail = u5.fma(
        p_atan_tail,
        u3.fma(S::splat(ATAN_C0_LO), lin_lo.add(s_lo).add(s2_lo)),
    );
    (s2_hi, tail)
}

/// Computes `atan(t)` in degrees for `t in [0.0, 1.0]` (`<= 0.60 ULP`, typically `<= 0.51 ULP`).
///
/// Splits at `sqrt(2) - 1`, preserves exact `0.0` at `t == 0.0` and exact `45.0` at `t == 1.0`.
#[inline(always)]
pub fn atan_deg_unit<S: SimdF64>(t: S) -> S {
    let one = S::splat(1.0);
    let zero = S::splat(0.0);
    let hi = t.cmp_gt(S::splat(TAN_PI_8));

    // Exact FastTwoSum for t - 1.0 and 1.0 + t (valid since 0 <= t <= 1.0):
    let num = t.sub(one);
    let num_lo = t.sub(num.add(one));
    let den = one.add(t);
    let den_lo = t.sub(den.sub(one));

    let inv_den = one.div(den);
    let u_red = num.mul(inv_den);
    let u_red_lo = u_red
        .fnmadd(den_lo, u_red.fnmadd(den, num).add(num_lo))
        .mul(inv_den);

    let u_hi = S::select(hi, u_red, t);
    let u_lo = S::select(hi, u_red_lo, zero);
    let offset = S::select(hi, S::splat(45.0), zero);
    atan_deg_eval(u_hi, u_lo, offset, hi)
}

/// Reduces `base + (if flip { -1 } else { 1 }) * atan(num / den)` in degrees, for `0 <= num <= den`,
/// to the arguments of [`atan_deg_eval`], with a single division.
#[inline(always)]
fn octant_ratio<S: SimdF64>(num_in: S, den_in: S, base: S, flip: S::Mask) -> (S, S, S, S::Mask) {
    let zero = S::splat(0.0);
    let one = S::splat(1.0);

    // Guard against overflow in `den + num` near `f64::MAX`.
    let huge = den_in.cmp_gt(S::splat(1.0e300));
    let scale = S::select(huge, S::splat(0.5), one);
    let num = num_in.mul(scale);
    let den = den_in.mul(scale);

    // Guard `den == 0` -> returns `base`.
    let den_zero = den.cmp_eq(zero);
    let den_safe = S::select(den_zero, one, den);
    let num_safe = S::select(den_zero, zero, num);

    let ratio = OctantRatio::new(num_safe, den_safe, base, flip);
    ratio.quotient(one.div(ratio.b))
}

/// The quotient of [`octant_ratio`] before the division by `b`, as the fraction
/// `(a + a_lo) / (b + b_lo)`.
#[derive(Copy, Clone)]
struct OctantRatio<S: SimdF64> {
    a: S,
    a_lo: S,
    b: S,
    b_lo: S,
    offset: S,
    flip: S::Mask,
}

impl<S: SimdF64> OctantRatio<S> {
    /// For `0 <= num <= den` and `0 < den < 1e300`.
    #[inline(always)]
    fn new(num: S, den: S, base: S, flip: S::Mask) -> Self {
        let zero = S::splat(0.0);
        let hi = num.cmp_gt(den.mul(S::splat(TAN_PI_8)));

        // Exact FastTwoSum for `num - den` and `den + num` (valid since den >= num >= 0):
        let diff = num.sub(den);
        let diff_lo = num.sub(diff.add(den));
        let sum = den.add(num);
        let sum_lo = num.sub(sum.sub(den));
        let step45 = S::select(flip, S::splat(-45.0), S::splat(45.0));
        Self {
            a: S::select(hi, diff, num),
            a_lo: S::select(hi, diff_lo, zero),
            b: S::select(hi, sum, den),
            b_lo: S::select(hi, sum_lo, zero),
            offset: S::select(hi, base.add(step45), base),
            flip,
        }
    }

    /// The arguments of [`atan_deg_eval`]. The remainder of the division makes up for the rounding
    /// errors of `inv_b`, which is about `1 / b`.
    #[inline(always)]
    fn quotient(&self, inv_b: S) -> (S, S, S, S::Mask) {
        let u_hi_raw = self.a.mul(inv_b);
        let u_lo_raw = u_hi_raw
            .fnmadd(self.b_lo, u_hi_raw.fnmadd(self.b, self.a).add(self.a_lo))
            .mul(inv_b);
        (
            S::select(self.flip, u_hi_raw.neg(), u_hi_raw),
            S::select(self.flip, u_lo_raw.neg(), u_lo_raw),
            self.offset,
            self.offset.cmp_ne(S::splat(0.0)),
        )
    }
}

/// `min(|y|, |x|)`, `max(|y|, |x|)`, the nearest multiple of 90 degrees, and the direction from there
/// for the angle `atan2(y, x)`, which counts from `whole` if it is negative.
#[inline(always)]
fn circle_octant<S: SimdF64>(y: S, x: S, whole: S) -> (S, S, S, S::Mask) {
    let zero = S::splat(0.0);
    let (ay, ax) = (y.abs(), x.abs());
    let swap = ay.cmp_gt(ax);
    let (x_neg, y_neg) = (x.cmp_lt(zero), y.cmp_lt(zero));
    let base = S::select(
        swap,
        S::splat(90.0),
        S::select(x_neg, S::splat(180.0), zero),
    );
    (
        S::select(swap, ax, ay),
        S::select(swap, ay, ax),
        S::select(y_neg, whole.sub(base), base),
        mask_xor::<S>(mask_xor::<S>(swap, x_neg), y_neg),
    )
}

/// The end of a geodesic in degrees from one division: the latitude `atan2(lat)`, the longitude
/// `atan2(turn) - missing`, and the azimuth `atan2(azi)` from 0 to 360.
///
/// The arguments are sines and cosines up to a common factor between `1e-9` and 1, and `missing` is a
/// small angle in radians. Every angle has a single final rounding, since the quotients are corrected
/// by their remainders (`<= 0.58 ULP` if `missing` is below half a percent of the longitude).
#[inline(always)]
pub(crate) fn end_angles<S: SimdF64>(lat: [S; 2], turn: [S; 2], missing: S, azi: [S; 2]) -> [S; 3] {
    let zero = S::splat(0.0);
    let (num, den, base, flip) = latitude_octant(lat[0], lat[1]);
    let first = OctantRatio::new(num, den, base, flip);
    let (num, den, base, flip) = circle_octant(turn[0], turn[1], zero);
    let second = OctantRatio::new(num, den, base, flip);
    let full = S::splat(360.0);
    let (num, den, base, flip) = circle_octant(azi[0], azi[1], full);
    let third = OctantRatio::new(num, den, base, flip);

    let both = first.b.mul(second.b);
    let inv = S::splat(1.0).div(both.mul(third.b));
    let other = inv.mul(third.b);
    let (u, u_lo, offset, has_offset) = first.quotient(other.mul(second.b));
    let lat = atan_deg_parts(u, u_lo, offset, has_offset);
    let (u, u_lo, offset, has_offset) = second.quotient(other.mul(first.b));
    let turn = atan_deg_parts(u, u_lo, offset, has_offset);
    let (u, u_lo, offset, has_offset) = third.quotient(inv.mul(both));
    let azi = atan_deg_parts(u, u_lo, offset, has_offset);
    let azi = azi.0.add(azi.1);
    [
        lat.0.add(lat.1).add(zero),
        turn.0.add(missing.fnmadd(S::splat(RAD2DEG_HI), turn.1)),
        S::select(azi.cmp_ge(full), zero, azi).add(zero),
    ]
}

/// Computes `base + (if flip { -1 } else { 1 }) * atan(num / den)` in degrees for
/// `0 <= num <= den` with a single division and a single final rounding (`<= 0.53 ULP`).
#[inline(always)]
fn atan_deg_ratio_octant<S: SimdF64>(num: S, den: S, base: S, flip: S::Mask) -> S {
    let (u_hi, u_lo, offset, has_offset) = octant_ratio(num, den, base, flip);
    atan_deg_eval(u_hi, u_lo, offset, has_offset)
}

#[inline(always)]
fn mask_xor<S: SimdF64>(a: S::Mask, b: S::Mask) -> S::Mask {
    S::mask_or(S::mask_andnot(a, b), S::mask_andnot(b, a))
}

/// Computes octant-reduced `atan2(y, x)` in degrees wrapped to `[0.0, 360.0)`.
///
/// Exact at all multiples of `45°` and canonicalizes `-0.0` to `+0.0`.
#[inline(always)]
pub fn atan2d_wrap360_simd<S: SimdF64>(y: S, x: S) -> S {
    let zero = S::splat(0.0);
    let ay = y.abs();
    let ax = x.abs();
    let swap = ay.cmp_gt(ax);
    let num = S::select(swap, ax, ay);
    let den = S::select(swap, ay, ax);

    let x_neg = x.cmp_lt(zero);
    let y_neg = y.cmp_lt(zero);
    let ninety = S::splat(90.0);
    let one_eighty = S::splat(180.0);
    let three_sixty = S::splat(360.0);

    let base_pos = S::select(swap, ninety, S::select(x_neg, one_eighty, zero));
    let neg_pos = mask_xor::<S>(swap, x_neg);

    let base = S::select(y_neg, three_sixty.sub(base_pos), base_pos);
    let flip = mask_xor::<S>(neg_pos, y_neg);

    let wrapped = atan_deg_ratio_octant(num, den, base, flip);
    S::select(wrapped.cmp_ge(three_sixty), zero, wrapped).add(zero)
}

/// Numerator, denominator, offset, and direction of `atan2(y, x)` in its octant, for `x >= 0`.
#[inline(always)]
fn latitude_octant<S: SimdF64>(y: S, x: S) -> (S, S, S, S::Mask) {
    let zero = S::splat(0.0);
    let ay = y.abs();
    let ax = x.abs();
    let swap = ay.cmp_gt(ax);
    let num = S::select(swap, ax, ay);
    let den = S::select(swap, ay, ax);

    let y_neg = y.cmp_lt(zero);
    let base = S::select(
        swap,
        S::select(y_neg, S::splat(-90.0), S::splat(90.0)),
        zero,
    );
    (num, den, base, mask_xor::<S>(swap, y_neg))
}

/// Computes octant-reduced `atan2(y, x)` in degrees for latitudes in `[-90.0, 90.0]` (`x >= 0`).
///
/// Exact at `0°`, `±45°`, and `±90°`, and canonicalizes `-0.0` to `+0.0`.
#[inline(always)]
pub fn atan2d_lat_simd<S: SimdF64>(y: S, x: S) -> S {
    let (num, den, base, flip) = latitude_octant(y, x);
    atan_deg_ratio_octant(num, den, base, flip).add(S::splat(0.0))
}

/// The latitude `atan2(y, x) + turn` in degrees, with a single final rounding. The angle `turn` is in
/// radians and as small as a rounding error.
#[inline(always)]
pub(crate) fn atan2d_lat_turned_simd<S: SimdF64>(y: S, x: S, turn: S) -> S {
    let (num, den, base, flip) = latitude_octant(y, x);
    let (u_hi, u_lo, offset, has_offset) = octant_ratio(num, den, base, flip);
    // The tangent `u` changes by `(1 + u^2) turn`
    let u_lo = u_lo.add(u_hi.fma(u_hi, S::splat(1.0)).mul(turn));
    atan_deg_eval(u_hi, u_lo, offset, has_offset).add(S::splat(0.0))
}

/// Computes `(sin(r), cos(r))` for tiny angles `|r| <= 0.10` radians (`<= 0.51 ULP`, 10 FMAs).
///
/// Ideal for Karney geodesic Clenshaw angle perturbations (`B11`, `B12 - B11`) and Newton steps.
#[inline(always)]
pub fn sincos_rad_small<S: SimdF64>(r: S) -> (S, S) {
    let w = r.mul(r);
    let r3 = r.mul(w);
    let one = S::splat(1.0);

    // Degree-9 odd Taylor for sin(r): error <= 0.10^11 / 11! = 2.5e-19 << 0.01 ULP
    let ps = w.fma(
        w.fma(
            w.fma(S::splat(1.0 / 362_880.0), S::splat(-1.0 / 5_040.0)),
            S::splat(1.0 / 120.0),
        ),
        S::splat(-1.0 / 6.0),
    );
    let s = r3.fma(ps, r);

    // Degree-10 even Taylor for cos(r): error <= 0.10^12 / 12! = 2.1e-21 << 0.001 ULP.
    let pc = w.fma(
        w.fma(
            w.fma(S::splat(-1.0 / 3_628_800.0), S::splat(1.0 / 40_320.0)),
            S::splat(-1.0 / 720.0),
        ),
        S::splat(1.0 / 24.0),
    );
    let c = w.fma(w.fma(pc, S::splat(-0.5)), one);
    (s, c)
}

/// Computes `(sin(x_rad), cos(x_rad))` for `|x_rad| <= 1e4` radians (`<= 0.55 ULP`).
///
/// Uses 4-word (152-bit) Cody-Waite reduction mod `pi / 2` followed by `sincos_rad_fast`
/// and branchless quadrant reconstruction.
#[inline(always)]
pub fn sincos_rad_simd<S: SimdF64>(x_rad: S) -> (S, S) {
    let q = x_rad.mul(S::splat(FRAC_2_PI)).round_ties_even();
    // PI_2_CW{0,1,2} each have 20 low mantissa bits zeroed -> exact products for |q| <= 2^20.
    let r1 = q.fnmadd(S::splat(PI_2_CW0), x_rad);
    // Exact Knuth TwoSum for r1 - q * PI_2_CW1
    let t1 = q.mul(S::splat(-PI_2_CW1));
    let r2 = r1.add(t1);
    let v1 = r2.sub(r1);
    let e1 = r1.sub(r2.sub(v1)).add(t1.sub(v1));
    // Exact Knuth TwoSum for r2 - q * PI_2_CW2
    let t2 = q.mul(S::splat(-PI_2_CW2));
    let r_hi = r2.add(t2);
    let v2 = r_hi.sub(r2);
    let e2 = r2.sub(r_hi.sub(v2)).add(t2.sub(v2));
    let r_lo = q.fnmadd(S::splat(PI_2_CW3), e1.add(e2));

    let (s0, c0) = sincos_rad_fast(r_hi, r_lo);

    let q_mod4 = q
        .mul(S::splat(0.25))
        .round_ties_even()
        .fnmadd(S::splat(4.0), q);
    let zero = S::splat(0.0);
    let odd = q_mod4.abs().cmp_eq(S::splat(1.0));
    let neg_q = S::mask_or(q_mod4.cmp_lt(zero), q_mod4.cmp_eq(S::splat(2.0)));

    let s1 = S::select(odd, c0, s0);
    let c1 = S::select(odd, s0.neg(), c0);
    let s_out = S::select(neg_q, s1.neg(), s1);
    let c_out = S::select(neg_q, c1.neg(), c1);
    (s_out, c_out)
}

/// Computes octant-reduced signed `atan2(y, x)` in degrees in `[-180.0, 180.0]`.
///
/// Exact at all multiples of `45°` and canonicalizes `-0.0` to `+0.0`.
#[inline(always)]
pub fn atan2d_simd<S: SimdF64>(y: S, x: S) -> S {
    let zero = S::splat(0.0);
    let ay = y.abs();
    let ax = x.abs();
    let swap = ay.cmp_gt(ax);
    let num = S::select(swap, ax, ay);
    let den = S::select(swap, ay, ax);

    let x_neg = x.cmp_lt(zero);
    let y_neg = y.cmp_lt(zero);
    let ninety = S::splat(90.0);
    let one_eighty = S::splat(180.0);

    let base_pos = S::select(swap, ninety, S::select(x_neg, one_eighty, zero));
    let neg_pos = mask_xor::<S>(swap, x_neg);

    let base = S::select(y_neg, base_pos.neg(), base_pos);
    let flip = mask_xor::<S>(neg_pos, y_neg);

    atan_deg_ratio_octant(num, den, base, flip).add(zero)
}

/// Evaluates `k_oct * (pi / 4) + atan(u_hi + u_lo)` in radians for `|u_hi + u_lo| <= sqrt(2) - 1`
/// and integer `k_oct in {-4..=4}` (`<= 0.56 ULP`).
#[inline(always)]
fn atan_rad_eval<S: SimdF64>(u_hi: S, u_lo: S, k_oct: S) -> S {
    let w = u_hi.mul(u_hi);
    let u3 = u_hi.mul(w);
    let u5 = u3.mul(w);
    let w2 = w.mul(w);
    let w4 = w2.mul(w2);
    let w8 = w4.mul(w4);

    let a12 = w.fma(S::splat(ATAN_RAD_COEFFS[2]), S::splat(ATAN_RAD_COEFFS[1]));
    let a34 = w.fma(S::splat(ATAN_RAD_COEFFS[4]), S::splat(ATAN_RAD_COEFFS[3]));
    let a56 = w.fma(S::splat(ATAN_RAD_COEFFS[6]), S::splat(ATAN_RAD_COEFFS[5]));
    let a78 = w.fma(S::splat(ATAN_RAD_COEFFS[8]), S::splat(ATAN_RAD_COEFFS[7]));
    let a910 = w.fma(S::splat(ATAN_RAD_COEFFS[10]), S::splat(ATAN_RAD_COEFFS[9]));

    let a14 = w2.fma(a34, a12);
    let a58 = w2.fma(a78, a56);
    let a911 = w2.fma(S::splat(ATAN_RAD_COEFFS[11]), a910);
    let p_atan_tail = w8.fma(a911, w4.fma(a58, a14));

    let one = S::splat(1.0);
    let zero = S::splat(0.0);
    let offset_hi = k_oct.mul(S::splat(PI_4_HI));
    let offset_lo = k_oct.mul(S::splat(PI_4_LO));
    let has_offset = k_oct.cmp_ne(zero);

    // Exact FastTwoSum(offset_hi, u_hi): when k_oct != 0, |offset_hi| >= 0.785 > 0.415 >= |u_hi|.
    let s_hi = offset_hi.add(u_hi);
    let s_lo = S::select(has_offset, offset_hi.sub(s_hi).add(u_hi), zero);

    // FastTwoSum for leading cubic term s_hi + u3 * (-1/3):
    let t3 = u3.mul(S::splat(ATAN_RAD_COEFFS[0]));
    let s2_hi = s_hi.add(t3);
    let s2_lo = s_hi.sub(s2_hi).add(t3);

    let deriv_scale = w.fnmadd(one.sub(w), one); // 1 - w + w^2 ≈ 1/(1 + w)
    let tail = u5.fma(
        p_atan_tail,
        u3.fma(
            S::splat(ATAN_RAD_C0_LO),
            u_lo.fma(deriv_scale, offset_lo.add(s_lo).add(s2_lo)),
        ),
    );
    s2_hi.add(tail)
}

/// Prepares `(a, a_lo, b, b_lo, k_oct, flip)` for `atan2_rad` before division by `b`.
#[inline(always)]
fn atan2_rad_prep<S: SimdF64>(y: S, x: S) -> (S, S, S, S, S, S::Mask) {
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let ay = y.abs();
    let ax = x.abs();
    let swap = ay.cmp_gt(ax);
    let num_in = S::select(swap, ax, ay);
    let den_in = S::select(swap, ay, ax);

    let huge = den_in.cmp_gt(S::splat(1.0e300));
    let scale = S::select(huge, S::splat(0.5), one);
    let num = num_in.mul(scale);
    let den = den_in.mul(scale);

    let den_zero = den.cmp_eq(zero);
    let den_safe = S::select(den_zero, one, den);
    let num_safe = S::select(den_zero, zero, num);

    let hi = num_safe.cmp_gt(den_safe.mul(S::splat(TAN_PI_8)));
    let diff = num_safe.sub(den_safe);
    let diff_lo = num_safe.sub(diff.add(den_safe));
    let sum = den_safe.add(num_safe);
    let sum_lo = num_safe.sub(sum.sub(den_safe));

    let a = S::select(hi, diff, num_safe);
    let a_lo = S::select(hi, diff_lo, zero);
    let b = S::select(hi, sum, den_safe);
    let b_lo = S::select(hi, sum_lo, zero);

    let x_neg = x.cmp_lt(zero);
    let y_neg = y.cmp_lt(zero);
    let base_pos = S::select(swap, S::splat(2.0), S::select(x_neg, S::splat(4.0), zero));
    let neg_pos = mask_xor::<S>(swap, x_neg);
    let base = S::select(y_neg, base_pos.neg(), base_pos);
    let flip = mask_xor::<S>(neg_pos, y_neg);

    let step = S::select(flip, S::splat(-1.0), one);
    let k_oct = S::select(hi, base.add(step), base);
    (a, a_lo, b, b_lo, k_oct, flip)
}

#[inline(always)]
fn atan2_rad_finish<S: SimdF64>(
    a: S,
    a_lo: S,
    b: S,
    b_lo: S,
    inv_b: S,
    k_oct: S,
    flip: S::Mask,
) -> S {
    let u_hi_raw = a.mul(inv_b);
    let u_lo_raw = u_hi_raw
        .fnmadd(b_lo, u_hi_raw.fnmadd(b, a).add(a_lo))
        .mul(inv_b);
    let u_hi = S::select(flip, u_hi_raw.neg(), u_hi_raw);
    let u_lo = S::select(flip, u_lo_raw.neg(), u_lo_raw);
    atan_rad_eval(u_hi, u_lo, k_oct)
}

/// Computes octant-reduced signed `atan2(y, x)` in radians in `[-pi, pi]` (`<= 0.60 ULP`).
#[inline(always)]
pub fn atan2_rad_simd<S: SimdF64>(y: S, x: S) -> S {
    let (a, a_lo, b, b_lo, k_oct, flip) = atan2_rad_prep(y, x);
    let inv_b = S::splat(1.0).div(b);
    atan2_rad_finish(a, a_lo, b, b_lo, inv_b, k_oct, flip)
}

/// Computes two independent `atan2(y1, x1)` and `atan2(y2, x2)` in radians using a **single**
/// hardware division via Montgomery batch inversion (`<= 0.60 ULP`).
///
/// Precondition: operands have magnitudes in `[1e-100, 1e100]` (or `0.0`), such as unit-circle
/// trig coordinates in Karney geodesic Newton iterations.
#[inline(always)]
pub fn atan2_rad_pair_simd<S: SimdF64>(y1: S, x1: S, y2: S, x2: S) -> (S, S) {
    let (a1, a1_lo, b1, b1_lo, k1, f1) = atan2_rad_prep(y1, x1);
    let (a2, a2_lo, b2, b2_lo, k2, f2) = atan2_rad_prep(y2, x2);
    let inv_b12 = S::splat(1.0).div(b1.mul(b2));
    let inv_b1 = b2.mul(inv_b12);
    let inv_b2 = b1.mul(inv_b12);
    (
        atan2_rad_finish(a1, a1_lo, b1, b1_lo, inv_b1, k1, f1),
        atan2_rad_finish(a2, a2_lo, b2, b2_lo, inv_b2, k2, f2),
    )
}

/// Estrin evaluation of `c[0] + c[1] x + ... + c[7] x^7` from `x`, `x2 = x^2`, and `x4 = x^4`.
#[inline(always)]
pub(crate) fn estrin8<S: SimdF64>(x: S, x2: S, x4: S, c: &[f64; 8]) -> S {
    let c01 = x.fma(S::splat(c[1]), S::splat(c[0]));
    let c23 = x.fma(S::splat(c[3]), S::splat(c[2]));
    let c45 = x.fma(S::splat(c[5]), S::splat(c[4]));
    let c67 = x.fma(S::splat(c[7]), S::splat(c[6]));
    x4.fma(x2.fma(c67, c45), x2.fma(c23, c01))
}

/// Computes `(x^(1/3), x^(-1/3))` for finite positive normal `x` with one division (`<= 2 ULP`).
///
/// With `x = 2^(3j + i) * m`, `i` in `{-1, 0, 1}`, `m` in `[sqrt(0.5), sqrt(2)]`, and `s = (m - 1) / (m + 1)`,
/// the root of `m` is `E + s * O` with two even polynomials, and its reciprocal is `E - s * O`.
#[inline(always)]
pub fn cbrt_pair<S: SimdF64>(x: S) -> (S, S) {
    let one = S::splat(1.0);
    let (k, m) = x.ln_pos_split();
    let s = m.sub(one).div(m.add(one));
    cbrt_from_split(k, s, s.mul(s))
}

/// Computes `(x^(1/3), x^(-1/3))` for `x = 2^k (1 + s) / (1 - s)` and `q = s^2`.
#[inline(always)]
pub(crate) fn cbrt_from_split<S: SimdF64>(k: S, s: S, q: S) -> (S, S) {
    let one = S::splat(1.0);
    let j = k.mul(S::splat(1.0 / 3.0)).round_ties_even();
    let i = j.fnmadd(S::splat(3.0), k);
    let q2 = q.mul(q);
    let q4 = q2.mul(q2);
    let odd = s.mul(estrin8(q, q2, q4, &CBRT_ODD_COEFFS));
    let even = q.mul(estrin8(q, q2, q4, &CBRT_EVEN_COEFFS));
    let root = one.add(odd.add(even));
    let inv = one.add(even.sub(odd));

    let up = i.cmp_gt(S::splat(0.5));
    let down = i.cmp_lt(S::splat(-0.5));
    let (c, ic) = (S::splat(CBRT_2), S::splat(INV_CBRT_2));
    let scale = S::select(up, c, S::select(down, ic, one)).mul(j.pow2i());
    let inv_scale = S::select(up, ic, S::select(down, c, one)).mul(j.neg().pow2i());
    (root.mul(scale), inv.mul(inv_scale))
}

/// Computes `ln(a / b) / 2` for positive `a`, `b` whose difference `diff = a - b` is known to full
/// relative precision, so that the result keeps its relative precision for `a` close to `b` (`<= 3 ULP`).
#[inline(always)]
pub fn half_ln_ratio<S: SimdF64>(a: S, b: S, diff: S) -> S {
    let one = S::splat(1.0);
    let zero = S::splat(0.0);
    let half = S::splat(0.5);
    let (k, m) = a.div(b).ln_pos_split();
    let same = k.cmp_eq(zero);
    let num = S::select(same, diff, m.sub(one));
    let den = S::select(same, a.add(b), m.add(one));
    let z = num.div(den);

    let w = z.mul(z);
    let w2 = w.mul(w);
    let w4 = w2.mul(w2);
    let p_ln = estrin8(w, w2, w4, &LN_COEFFS);

    let hk = k.mul(half);
    let tail = hk.fma(S::splat(LN2_LO), z.mul(w).mul(half).mul(p_ln));
    hk.mul(S::splat(LN2_HI)).add(z.add(tail))
}

/// Vectorized Karney Clenshaw summation for `sum_{k=1..=N} c[k - 1] * sin(2 * k * x)`.
///
/// Accepts precomputed `ar = 2 * (cosx - sinx) * (cosx + sinx) = 2 * cos(2 * x)` and
/// `sin2x = 2 * sinx * cosx` so multiple series (`C1`, `C2`, `C3`) reuse them with zero extra ops.
#[inline(always)]
pub fn clenshaw_sin2_simd<S: SimdF64, const N: usize>(sin2x: S, ar: S, c: &[S; N]) -> S {
    let mut y0 = c[N - 1];
    let mut y1 = S::splat(0.0);
    let mut i = N - 1;
    while i > 0 {
        i -= 1;
        let next = ar.fma(y0, c[i].sub(y1));
        y1 = y0;
        y0 = next;
    }
    sin2x.mul(y0)
}

/// Computes `sqrt(x^2 + y^2)` in pure SIMD for moderate operands `|x|, |y| <= 1e150`.
#[inline(always)]
pub fn hypot_unit_simd<S: SimdF64>(x: S, y: S) -> S {
    x.fma(x, y.mul(y)).sqrt()
}

/// Normalizes `(x, y)` to unit length `(x / r, y / r)` for moderate non-zero operands.
#[inline(always)]
pub fn norm2_simd<S: SimdF64>(x: S, y: S) -> (S, S) {
    let inv = S::splat(1.0).div(x.fma(x, y.mul(y)).sqrt());
    (x.mul(inv), y.mul(inv))
}

/// Normalizes two 2-D vectors `(x1, y1)` and `(x2, y2)` to unit length using a **single**
/// hardware division via Montgomery batch inversion.
#[inline(always)]
pub fn norm2_pair_simd<S: SimdF64>(x1: S, y1: S, x2: S, y2: S) -> (S, S, S, S) {
    let r1 = x1.fma(x1, y1.mul(y1)).sqrt();
    let r2 = x2.fma(x2, y2.mul(y2)).sqrt();
    let inv_r12 = S::splat(1.0).div(r1.mul(r2));
    let inv_r1 = r2.mul(inv_r12);
    let inv_r2 = r1.mul(inv_r12);
    (
        x1.mul(inv_r1),
        y1.mul(inv_r1),
        x2.mul(inv_r2),
        y2.mul(inv_r2),
    )
}

// ---------------------------------------------------------------------------
// Leaner functions for the geodesic between two points (`geodesic::inverse_samples`)
// ---------------------------------------------------------------------------

/// `t[i] + t[i + 1] w`.
#[inline(always)]
fn linear<S: SimdF64>(w: S, t: &[f64], i: usize) -> S {
    w.fma(S::splat(t[i + 1]), S::splat(t[i]))
}

/// `P(w)` in `sin(r) = r + r^3 P(r^2)`.
#[inline(always)]
fn sin_tail<S: SimdF64>(w: S, w2: S, w4: S) -> S {
    let high = w2.fma(S::splat(SIN_COEFFS[6]), linear(w, &SIN_COEFFS, 4));
    w4.fma(
        high,
        w2.fma(linear(w, &SIN_COEFFS, 2), linear(w, &SIN_COEFFS, 0)),
    )
}

/// `x` degrees in radians, as a number and its rounding error.
#[inline(always)]
fn radians<S: SimdF64>(x: S) -> (S, S) {
    let hi = S::splat(DEG2RAD_HI);
    let r = x.mul(hi);
    (r, x.fma(S::splat(DEG2RAD_LO), x.fmsub(hi, r)))
}

#[inline(always)]
fn sincos_lean<S: SimdF64>(r: S, r_lo: S) -> (S, S) {
    let (one, half) = (S::splat(1.0), S::splat(-0.5));
    let w = r.mul(r);
    let w_err = r.fmsub(r, w);
    let (w2, r3) = (w.mul(w), r.mul(w));
    let w4 = w2.mul(w2);
    let c_tail = w4.fma(
        linear(w, &COS_COEFFS, 4),
        w2.fma(linear(w, &COS_COEFFS, 2), linear(w, &COS_COEFFS, 0)),
    );
    let c_main = w.fma(half, one);
    let c_rest = w.fma(half, one.sub(c_main));
    let s = r.add(r3.fma(sin_tail(w, w2, w4), r_lo.mul(c_main)));
    let c = c_main.add(w2.fma(c_tail, w_err.fma(half, r_lo.fnmadd(r, c_rest))));
    (s, c)
}

/// Largest argument of the lean sine and cosine, `pi / 4`.
const LEAN_LIMIT: f64 = 0.785_398_163_397_449;
/// Their relative errors in exact arithmetic, which `paper/rounding_bound.py` proves, for a rest
/// `r_lo` of up to `7e-17`.
const LEAN_ERROR: f64 = 1e-17;
/// The same of the sine and of the cosine for a rest of up to `5.7e-16`.
const LEAN_SUM_ERROR: [f64; 2] = [2e-17, 7e-17];
/// Largest argument of the arcsine in [`arc_octant`], `sin(pi / 8)`, and its relative error.
const ARC_LIMIT: f64 = 0.382_683_432_365_091;
const ARC_ERROR: f64 = 3e-17;

/// Computes `(sin(x), cos(x))` for `|x| <= 45` degrees (`<= 0.8 ULP`).
///
/// It needs about two thirds of the operations of [`sincos_deg_r45`].
#[inline(always)]
pub(crate) fn sincos_deg_lean<S: SimdF64>(x: S) -> (S, S) {
    let (r, r_lo) = radians(x);
    let (s, c) = sincos_lean(r, r_lo);
    (
        s.approximates(r, LEAN_LIMIT, LEAN_ERROR),
        c.approximates(r, LEAN_LIMIT, LEAN_ERROR),
    )
}

/// Computes `(sin(r), cos(r))` for `|r| <= pi / 4` (`<= 0.8 ULP`).
#[inline(always)]
pub(crate) fn sincos_rad_lean<S: SimdF64>(r: S) -> (S, S) {
    let (s, c) = sincos_lean(r, S::splat(0.0));
    (
        s.approximates(r, LEAN_LIMIT, LEAN_ERROR),
        c.approximates(r, LEAN_LIMIT, LEAN_ERROR),
    )
}

/// Computes `(sin(x + lo), cos(x + lo))` for `|x| <= 45` degrees and a tiny `lo` (`<= 0.9 ULP`).
#[inline(always)]
pub(crate) fn sincos_deg_lean_sum<S: SimdF64>(x: S, lo: S) -> (S, S) {
    let (r, r_lo) = radians(x);
    let (s, c) = sincos_lean(r, lo.fma(S::splat(DEG2RAD_HI), r_lo));
    (
        s.approximates(r, LEAN_LIMIT, LEAN_SUM_ERROR[0]),
        c.approximates(r, LEAN_LIMIT, LEAN_SUM_ERROR[1]),
    )
}

/// Computes `sin(x)` for `|x| <= 45` degrees (`<= 0.8 ULP`).
#[inline(always)]
pub(crate) fn sin_deg_lean<S: SimdF64>(x: S) -> S {
    let (r, r_lo) = radians(x);
    let w = r.mul(r);
    let w2 = w.mul(w);
    let slope = w.fma(S::splat(-0.5), S::splat(1.0));
    r.add(r.mul(w).fma(sin_tail(w, w2, w2.mul(w2)), r_lo.mul(slope)))
        .approximates(r, LEAN_LIMIT, LEAN_ERROR)
}

/// Computes `sin(x + lo)` for `|x| <= 45` degrees and a tiny `lo` (`<= 0.9 ULP`).
#[inline(always)]
pub(crate) fn sin_deg_lean_sum<S: SimdF64>(x: S, lo: S) -> S {
    let (r, r_lo) = radians(x);
    let r_lo = lo.fma(S::splat(DEG2RAD_HI), r_lo);
    let w = r.mul(r);
    let w2 = w.mul(w);
    let slope = w.fma(S::splat(-0.5), S::splat(1.0));
    r.add(r.mul(w).fma(sin_tail(w, w2, w2.mul(w2)), r_lo.mul(slope)))
        .approximates(r, LEAN_LIMIT, LEAN_SUM_ERROR[0])
}

/// Computes `(k, r)` with `k pi / 4 + r = atan2(sin, cos)` and `|r| <= pi / 8` for a point on the
/// upper half of the unit circle. `k` is an integer from 0 to 4.
///
/// The arcsine takes the place of the arctangent, so that no division is needed. The error of the
/// arc is at most `6e-16 min(arc, 1)`.
#[inline(always)]
pub(crate) fn arc_octant<S: SimdF64>(sin: S, cos: S) -> (S, S) {
    let (zero, one) = (S::splat(0.0), S::splat(1.0));
    let size = cos.abs();
    let (num, den) = (sin.min(size), sin.max(size));
    let up = sin.cmp_gt(size);
    let left = cos.cmp_lt(zero);
    let half = num.cmp_gt(S::splat(SIN_PI_8));
    // The arcsine of x, or of (x - y) / sqrt(2)
    let part = S::select(half, num.sub(den), num);
    let scale = S::select(half, S::splat(core::f64::consts::FRAC_1_SQRT_2), one);
    let rest = S::select(half, S::splat(FRAC_1_SQRT_2_REST), zero);
    let x = part.mul(scale).at_most(ARC_LIMIT);
    let add = S::select(half, one, zero);
    // The angle is base +- (add pi / 4 + arcsin(x))
    let minus = mask_xor::<S>(up, left);
    let base = S::select(up, S::splat(2.0), S::select(left, S::splat(4.0), zero));
    let k = S::select(minus, base.sub(add), base.add(add));
    let w = x.mul(x);
    let w2 = w.mul(w);
    let w4 = w2.mul(w2);
    let c = &ASIN_COEFFS;
    let high = w4.fma(linear(w, c, 8), w2.fma(linear(w, c, 6), linear(w, c, 4)));
    let tail = w4.fma(high, w2.fma(linear(w, c, 2), linear(w, c, 0)));
    let r = part
        .fma(scale, x.mul(w.fma(tail, rest)))
        .approximates(x, ARC_LIMIT, ARC_ERROR);
    (k, S::select(minus, r.neg(), r))
}

/// An azimuth `offset +- atan(num / den)` before the division.
#[derive(Copy, Clone)]
pub(crate) struct AzimuthRatio<S: SimdF64> {
    num: S,
    den: S,
    offset: S,
    minus: S::Mask,
}

impl<S: SimdF64> AzimuthRatio<S> {
    /// The azimuth with the sine `y >= 0` and the cosine `x`, or the opposite one, `360 - azimuth`,
    /// where `west` holds.
    #[inline(always)]
    pub(crate) fn new(y: S, x: S, west: S::Mask) -> Self {
        let zero = S::splat(0.0);
        let size = x.abs();
        let (num, den) = (y.min(size), y.max(size));
        let up = y.cmp_gt(size);
        let left = x.cmp_lt(zero);
        let half = num.cmp_gt(den.mul(S::splat(TAN_PI_8)));
        let base = S::select(up, S::splat(90.0), S::select(left, S::splat(180.0), zero));
        let base = S::select(west, S::splat(360.0).sub(base), base);
        let minus = mask_xor::<S>(mask_xor::<S>(up, left), west);
        let step = S::select(half, S::splat(45.0), zero);
        Self {
            num: S::select(half, num.sub(den), num),
            den: S::select(half, num.add(den), den),
            offset: S::select(minus, base.sub(step), base.add(step)),
            minus,
        }
    }

    /// The reciprocals of two denominators by one division.
    #[inline(always)]
    pub(crate) fn reciprocals(first: &Self, second: &Self) -> [S; 2] {
        let inv = S::splat(1.0).div(first.den.mul(second.den));
        [inv.mul(second.den), inv.mul(first.den)]
    }

    /// The azimuth in degrees, `0 <= azimuth < 360` (`<= 2.5 ULP`).
    #[inline(always)]
    pub(crate) fn degrees(&self, reciprocal: S) -> S {
        let u = self.num.mul(reciprocal);
        let w = u.mul(u);
        let w2 = w.mul(w);
        let w4 = w2.mul(w2);
        let c = &ATAN_DEG_COEFFS;
        let high = w4.fma(
            w2.fma(linear(w, c, 10), linear(w, c, 8)),
            w2.fma(linear(w, c, 6), linear(w, c, 4)),
        );
        let tail = w4.fma(high, w2.fma(linear(w, c, 2), linear(w, c, 0)));
        let rest = u.mul(w).fma(tail, u.mul(S::splat(RAD2DEG_LO)));
        let part = u.fma(S::splat(RAD2DEG_HI), rest);
        let sum = self.offset.add(S::select(self.minus, part.neg(), part));
        S::select(sum.cmp_ge(S::splat(360.0)), S::splat(0.0), sum)
    }
}

// ---------------------------------------------------------------------------
// Functions for the way of a loxodrome from one parallel to another (`geometry::rhumb_lines`)
// ---------------------------------------------------------------------------

/// Computes `(exp(x), exp(x) - 1)` for `x = hi + lo` with `|hi| <= 700` and a tiny `lo` (`<= 1 ULP`).
#[inline(always)]
pub(crate) fn exp_pair<S: SimdF64>(hi: S, lo: S) -> (S, S) {
    // 1 / 2!, 1 / 3!, ..., 1 / 13!
    const LOW: [f64; 8] = [
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40_320.0,
        1.0 / 362_880.0,
    ];
    const HIGH: [f64; 4] = [
        1.0 / 3_628_800.0,
        1.0 / 39_916_800.0,
        1.0 / 479_001_600.0,
        1.0 / 6_227_020_800.0,
    ];
    let k = hi
        .mul(S::splat(core::f64::consts::LOG2_E))
        .round_ties_even();
    // The first product has no rounding error
    let r = k.fnmadd(S::splat(LN2_HI), hi);
    let r = r.sub(k.fmsub(S::splat(LN2_LO), lo));
    let r2 = r.mul(r);
    let r4 = r2.mul(r2);
    let high = r2.fma(linear(r, &HIGH, 2), linear(r, &HIGH, 0));
    let tail = r4.mul(r4).fma(high, estrin8(r, r2, r4, &LOW));
    let rest = r2.fma(tail, r);
    let up = k.pow2i();
    (up.fma(rest, up), up.fma(rest, up.sub(S::splat(1.0))))
}

/// An angle `atan2(y, x)` of the first quadrant before the division.
#[derive(Copy, Clone)]
pub(crate) struct ArcRatio<S: SimdF64> {
    num: S,
    num_lo: S,
    pub(crate) den: S,
    den_lo: S,
    k: S,
    minus: S::Mask,
}

impl<S: SimdF64> ArcRatio<S> {
    /// For `y + lo >= 0` with a tiny `lo`, and for `x > 0`.
    #[inline(always)]
    pub(crate) fn new(y: S, lo: S, x: S) -> Self {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let up = y.cmp_gt(x);
        let (num, den) = (y.min(x), y.max(x));
        let half = num.cmp_gt(den.mul(S::splat(TAN_PI_8)));
        // Difference and sum as two numbers each
        let (diff, sum) = (num.sub(den), num.add(den));
        let diff_lo = num.sub(diff.add(den)).add(S::select(up, lo.neg(), lo));
        let sum_lo = num.sub(sum.sub(den)).add(lo);
        let step = S::select(half, one, zero);
        Self {
            num: S::select(half, diff, num),
            num_lo: S::select(half, diff_lo, S::select(up, zero, lo)),
            den: S::select(half, sum, den),
            den_lo: S::select(half, sum_lo, S::select(up, lo, zero)),
            k: S::select(up, S::splat(2.0).sub(step), step),
            minus: up,
        }
    }

    /// `(k, r)` with the angle `k pi / 4 + r` and `|r| <= pi / 8`, from the reciprocal of `den`. The
    /// reciprocal may have an error of some ULP, and that of `r` stays below 1 ULP.
    #[inline(always)]
    pub(crate) fn angle(&self, reciprocal: S) -> (S, S) {
        let u = self.num.mul(reciprocal);
        let rest = u
            .fnmadd(self.den, self.num)
            .add(u.fnmadd(self.den_lo, self.num_lo))
            .mul(reciprocal);
        let w = u.mul(u);
        let w2 = w.mul(w);
        let w4 = w2.mul(w2);
        let c = &ATAN_RAD_COEFFS;
        let high = w4.fma(
            w2.fma(linear(w, c, 10), linear(w, c, 8)),
            w2.fma(linear(w, c, 6), linear(w, c, 4)),
        );
        let tail = w4.fma(high, w2.fma(linear(w, c, 2), linear(w, c, 0)));
        let r = u.add(u.mul(w).fma(tail, w.fnmadd(rest, rest)));
        (self.k, S::select(self.minus, r.neg(), r))
    }
}

// ---------------------------------------------------------------------------
// Functions for the evaluation next to a crossing (`geometry::evaluation`)
// ---------------------------------------------------------------------------

/// Computes `(sin(r), cos(r))` for `|r| <= pi / 4` with at most 26 significant digits, so that the
/// square of `r` is exact (`<= 0.8 ULP`).
#[inline(always)]
pub(crate) fn sincos_short<S: SimdF64>(r: S) -> (S, S) {
    let (one, half) = (S::splat(1.0), S::splat(-0.5));
    let w = r.mul(r);
    let w2 = w.mul(w);
    let w4 = w2.mul(w2);
    let c_tail = w4.fma(
        linear(w, &COS_COEFFS, 4),
        w2.fma(linear(w, &COS_COEFFS, 2), linear(w, &COS_COEFFS, 0)),
    );
    let c_main = w.fma(half, one);
    let c_rest = w.fma(half, one.sub(c_main));
    (
        r.mul(w).fma(sin_tail(w, w2, w4), r),
        c_main.add(w2.fma(c_tail, c_rest)),
    )
}

/// Sine and cosine of an angle after `q` more quarter turns, `q` an integer.
#[inline(always)]
pub(crate) fn after_quarter_turns<S: SimdF64>(q: S, sin: S, cos: S) -> (S, S) {
    // The rest of the division by 4 is one of -2, -1, 0, 1, 2
    let part = q
        .mul(S::splat(0.25))
        .round_ties_even()
        .fnmadd(S::splat(4.0), q);
    let odd = part.abs().cmp_eq(S::splat(1.0));
    let turned = S::mask_or(part.cmp_lt(S::splat(0.0)), part.cmp_eq(S::splat(2.0)));
    let sign = S::select(turned, S::splat(-1.0), S::splat(1.0));
    (
        S::select(odd, cos, sin).mul(sign),
        S::select(odd, sin.neg(), cos).mul(sign),
    )
}

/// Computes `(sin(x), cos(x))` for `x` degrees (`<= 0.8 ULP`).
#[inline(always)]
pub(crate) fn sincos_any_deg_lean<S: SimdF64>(x: S) -> (S, S) {
    let q = x.mul(S::splat(1.0 / 90.0)).round_ties_even();
    let (s, c) = sincos_deg_lean(q.fnmadd(S::splat(90.0), x));
    after_quarter_turns(q, s, c)
}

/// [`arc_octant`] for the point `(x + x_lo, y + y_lo)` with `y >= 0` at the distance `1 / inv` from the
/// origin. The small parts contain what the rounding of the coordinates has lost.
#[inline(always)]
pub(crate) fn arc_octant_sum<S: SimdF64>([y, y_lo]: [S; 2], [x, x_lo]: [S; 2], inv: S) -> (S, S) {
    let (zero, one) = (S::splat(0.0), S::splat(1.0));
    let size = x.abs();
    let (num, den) = (y.min(size), y.max(size));
    let up = y.cmp_gt(size);
    let left = x.cmp_lt(zero);
    let half = num.cmp_gt(den.mul(S::splat(TAN_PI_8)));
    let size_lo = S::select(left, x_lo.neg(), x_lo);
    let num_lo = S::select(up, size_lo, y_lo);
    let den_lo = S::select(up, y_lo, size_lo);
    let part = S::select(half, num.sub(den), num);
    let part_lo = S::select(half, num_lo.sub(den_lo), num_lo);
    let scale = S::select(half, S::splat(core::f64::consts::FRAC_1_SQRT_2), one);
    let rest = S::select(half, S::splat(FRAC_1_SQRT_2_REST), zero);
    let add = S::select(half, one, zero);
    let minus = mask_xor::<S>(up, left);
    let base = S::select(up, S::splat(2.0), S::select(left, S::splat(4.0), zero));
    let k = S::select(minus, base.sub(add), base.add(add));
    let factor = scale.mul(inv);
    let x = part.mul(factor);
    let w = x.mul(x);
    let w2 = w.mul(w);
    let w4 = w2.mul(w2);
    let c = &ASIN_COEFFS;
    let high = w4.fma(linear(w, c, 8), w2.fma(linear(w, c, 6), linear(w, c, 4)));
    let tail = w4.fma(high, w2.fma(linear(w, c, 2), linear(w, c, 0)));
    let r = x.add(part_lo.fma(factor, x.mul(w.fma(tail, rest))));
    (k, S::select(minus, r.neg(), r))
}

/// `P(v^2)` in `ln((1 + v) / (1 - v)) = 2 v + v^3 P(v^2)` for `|v| <= 0.172`, from `w = v^2`.
#[inline(always)]
pub(crate) fn ln_ratio_tail<S: SimdF64>(w: S) -> S {
    let w2 = w.mul(w);
    estrin8(w, w2, w2.mul(w2), &LN_COEFFS)
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{println, vec, vec::Vec};

    use super::*;
    use crate::simd::{CpuIsa, SimdKernel, active_isa, dispatch, dispatch_isa, host_supports};

    // -----------------------------------------------------------------------
    // 106-bit double-double reference oracle (zero external crates)
    // -----------------------------------------------------------------------
    #[derive(Copy, Clone, Debug)]
    struct Dd(f64, f64);

    impl Dd {
        const ZERO: Self = Self(0.0, 0.0);
        const ONE: Self = Self(1.0, 0.0);
        const TWO: Self = Self(2.0, 0.0);
        const PI_2: Self = Self(core::f64::consts::FRAC_PI_2, 6.123233995736766e-17);
        const LN2: Self = Self(core::f64::consts::LN_2, 2.3190468138462996e-17);
        const DEG2RAD: Self = Self(DEG2RAD_HI, DEG2RAD_LO);
        const RAD2DEG: Self = Self(RAD2DEG_HI, RAD2DEG_LO);

        #[inline]
        fn from_f64(x: f64) -> Self {
            Self(x, 0.0)
        }

        #[inline]
        fn quick_two_sum(a: f64, b: f64) -> Self {
            let s = a + b;
            let err = b - (s - a);
            Self(s, err)
        }

        #[inline]
        fn two_sum(a: f64, b: f64) -> Self {
            let s = a + b;
            let v = s - a;
            let err = (a - (s - v)) + (b - v);
            Self(s, err)
        }

        #[inline]
        fn two_prod(a: f64, b: f64) -> Self {
            let p = a * b;
            let err = a.mul_add(b, -p);
            Self(p, err)
        }

        #[inline]
        fn add(self, rhs: Self) -> Self {
            let s = Self::two_sum(self.0, rhs.0);
            let t = Self::two_sum(self.1, rhs.1);
            let c = s.1 + t.0;
            let v = Self::quick_two_sum(s.0, c);
            Self::quick_two_sum(v.0, v.1 + t.1)
        }

        #[inline]
        fn sub(self, rhs: Self) -> Self {
            self.add(Self(-rhs.0, -rhs.1))
        }

        #[inline]
        fn neg(self) -> Self {
            Self(-self.0, -self.1)
        }

        #[inline]
        fn mul(self, rhs: Self) -> Self {
            let p = Self::two_prod(self.0, rhs.0);
            let err = p.1 + self.0.mul_add(rhs.1, self.1 * rhs.0);
            Self::quick_two_sum(p.0, err)
        }

        #[inline]
        fn div(self, rhs: Self) -> Self {
            let q1 = self.0 / rhs.0;
            let r = self.sub(rhs.mul(Self::from_f64(q1)));
            let q2 = r.0 / rhs.0;
            let r2 = r.sub(rhs.mul(Self::from_f64(q2)));
            let q3 = r2.0 / rhs.0;
            let out = Self::quick_two_sum(q1, q2);
            out.add(Self::from_f64(q3))
        }

        #[inline]
        fn sqrt(self) -> Self {
            if self.0 == 0.0 {
                return Self::ZERO;
            }
            let x = self.0.sqrt();
            let ax = Self::from_f64(x);
            let diff = self.sub(ax.mul(ax));
            ax.add(diff.div(Self::from_f64(2.0 * x)))
        }
    }

    fn dd_sincos_small(r: Dd) -> (Dd, Dd) {
        let r2 = r.mul(r);
        let mut s = r;
        let mut s_term = r;
        let mut c = Dd::ONE;
        let mut c_term = Dd::ONE;
        for k in 1..=16 {
            let d1 = (2 * k - 1) as f64;
            let d2 = (2 * k) as f64;
            let d3 = (2 * k + 1) as f64;
            c_term = c_term.mul(r2).neg().div(Dd::from_f64(d1 * d2));
            c = c.add(c_term);
            s_term = s_term.mul(r2).neg().div(Dd::from_f64(d2 * d3));
            s = s.add(s_term);
        }
        (s, c)
    }

    fn dd_sin_cos_deg(deg: f64) -> (Dd, Dd) {
        let q = (deg / 90.0).round_ties_even();
        let d = deg - 90.0 * q;
        let r = Dd::from_f64(d).mul(Dd::DEG2RAD);
        let (s0, c0) = dd_sincos_small(r);
        let qi = (q as i64).rem_euclid(4);
        match qi {
            0 => (s0, c0),
            1 => (c0, s0.neg()),
            2 => (s0.neg(), c0.neg()),
            _ => (c0.neg(), s0),
        }
    }

    fn dd_tan(x: f64) -> Dd {
        let ax = x.abs();
        let out = if ax > FRAC_PI_4 {
            let u = Dd::PI_2.sub(Dd::from_f64(ax));
            let (s, c) = dd_sincos_small(u);
            c.div(s)
        } else {
            let (s, c) = dd_sincos_small(Dd::from_f64(ax));
            s.div(c)
        };
        if x < 0.0 { out.neg() } else { out }
    }

    fn dd_ln_pos_dd(v: Dd) -> Dd {
        let bits = v.0.to_bits();
        let adj = bits.wrapping_add(0x0009_5F61_9980_C433);
        let k = ((adj >> 52) as i64 - 1023) as f64;
        // Scale v by 2^(-k) exactly
        let scale = f64::from_bits(((1023 - k as i64) as u64) << 52);
        let m = Dd(v.0 * scale, v.1 * scale);
        let z = m.sub(Dd::ONE).div(m.add(Dd::ONE));
        let z2 = z.mul(z);
        let mut pow = z;
        let mut sum = z;
        for j in 1..=20 {
            pow = pow.mul(z2);
            sum = sum.add(pow.div(Dd::from_f64((2 * j + 1) as f64)));
        }
        Dd::from_f64(k).mul(Dd::LN2).add(Dd::TWO.mul(sum))
    }

    fn dd_asinh(u: f64) -> Dd {
        let au = u.abs();
        let abs_res = if au < 0.25 {
            let x = Dd::from_f64(au);
            let x2 = x.mul(x);
            let mut a = Dd::ONE;
            let mut pow = x;
            let mut sum = x;
            for k in 1..=18 {
                a = a
                    .mul(Dd::from_f64((2 * k - 1) as f64))
                    .neg()
                    .div(Dd::from_f64((2 * k) as f64));
                pow = pow.mul(x2);
                sum = sum.add(a.mul(pow).div(Dd::from_f64((2 * k + 1) as f64)));
            }
            sum
        } else {
            let x = Dd::from_f64(au);
            let s = Dd::ONE.add(x.mul(x)).sqrt();
            dd_ln_pos_dd(x.add(s))
        };
        if u < 0.0 { abs_res.neg() } else { abs_res }
    }

    fn dd_atan_deg_small(u: Dd) -> Dd {
        let u2 = u.mul(u);
        let mut pow = u;
        let mut sum = u;
        for k in 1..=36 {
            pow = pow.mul(u2).neg();
            sum = sum.add(pow.div(Dd::from_f64((2 * k + 1) as f64)));
        }
        sum.mul(Dd::RAD2DEG)
    }

    fn dd_atan_deg_ratio(num: f64, den: f64) -> Dd {
        if den == 0.0 || num == 0.0 {
            return Dd::ZERO;
        }
        let n = Dd::from_f64(num);
        let d = Dd::from_f64(den);
        if num > TAN_PI_8 * den {
            let u = n.sub(d).div(n.add(d));
            Dd::from_f64(45.0).add(dd_atan_deg_small(u))
        } else {
            dd_atan_deg_small(n.div(d))
        }
    }

    fn dd_atan2d_wrap360(y: f64, x: f64) -> Dd {
        let ay = y.abs();
        let ax = x.abs();
        let (swap, num, den) = if ay > ax {
            (true, ax, ay)
        } else {
            (false, ay, ax)
        };
        let ang = dd_atan_deg_ratio(num, den);
        let pos = if swap {
            if x < 0.0 {
                Dd::from_f64(90.0).add(ang)
            } else {
                Dd::from_f64(90.0).sub(ang)
            }
        } else if x < 0.0 {
            Dd::from_f64(180.0).sub(ang)
        } else {
            ang
        };
        let mut out = if y < 0.0 {
            Dd::from_f64(360.0).sub(pos)
        } else {
            pos
        };
        if out.0 >= 360.0 {
            out = Dd::ZERO;
        }
        out
    }

    /// The signed angle.
    fn dd_atan2d_signed(y: f64, x: f64) -> Dd {
        let angle = dd_atan2d_wrap360(y.abs(), x);
        if y < 0.0 {
            Dd(-angle.0, -angle.1)
        } else {
            angle
        }
    }

    fn dd_atan2d_lat(y: f64, x: f64) -> Dd {
        let ay = y.abs();
        let ax = x.abs();
        let pos = if ay > ax {
            Dd::from_f64(90.0).sub(dd_atan_deg_ratio(ax, ay))
        } else {
            dd_atan_deg_ratio(ay, ax)
        };
        if y < 0.0 { pos.neg() } else { pos }
    }

    /// True ULP distance between `got` and 106-bit reference `exact`.
    fn ulp_err(got: f64, exact: Dd) -> f64 {
        assert!(got.is_finite(), "non-finite result: {got}");
        let diff = Dd::from_f64(got).sub(exact);
        let abs_diff = (diff.0 + diff.1).abs();
        if abs_diff == 0.0 {
            return 0.0;
        }
        let mag = exact.0.abs();
        let ulp = if mag < f64::MIN_POSITIVE {
            f64::from_bits(1)
        } else {
            let exp_bits = mag.to_bits() & 0x7FF0_0000_0000_0000;
            let ulp_exp = exp_bits.saturating_sub(52_u64 << 52);
            if ulp_exp == 0 {
                f64::from_bits(1)
            } else {
                f64::from_bits(ulp_exp)
            }
        };
        abs_diff / ulp
    }

    // -----------------------------------------------------------------------
    // Helper batch runners over any `SimdF64` via `dispatch` & `dispatch_isa`
    // -----------------------------------------------------------------------
    macro_rules! def_unary_kernel {
        ($name:ident, $func:path) => {
            struct $name<'a> {
                xs: &'a [f64],
                out: &'a mut [f64],
            }
            impl SimdKernel for $name<'_> {
                type Output = ();
                #[inline(always)]
                fn run<S: SimdF64>(self) {
                    let lanes = S::LANES;
                    let n = self.xs.len();
                    let mut i = 0;
                    while i + lanes <= n {
                        let v = S::load_unaligned(&self.xs[i..]);
                        $func(v).store_unaligned(&mut self.out[i..]);
                        i += lanes;
                    }
                    if i < n {
                        let mut xbuf = [self.xs[i]; 8];
                        let mut obuf = [0.0_f64; 8];
                        let rem = n - i;
                        xbuf[..rem].copy_from_slice(&self.xs[i..]);
                        let v = S::load_unaligned(&xbuf);
                        $func(v).store_unaligned(&mut obuf);
                        self.out[i..].copy_from_slice(&obuf[..rem]);
                    }
                }
            }
        };
    }

    macro_rules! def_sincos_kernel {
        ($name:ident, $func:path) => {
            struct $name<'a> {
                xs: &'a [f64],
                sout: &'a mut [f64],
                cout: &'a mut [f64],
            }
            impl SimdKernel for $name<'_> {
                type Output = ();
                #[inline(always)]
                fn run<S: SimdF64>(self) {
                    let lanes = S::LANES;
                    let n = self.xs.len();
                    let mut i = 0;
                    while i + lanes <= n {
                        let v = S::load_unaligned(&self.xs[i..]);
                        let (s, c) = $func(v);
                        s.store_unaligned(&mut self.sout[i..]);
                        c.store_unaligned(&mut self.cout[i..]);
                        i += lanes;
                    }
                    if i < n {
                        let mut xbuf = [self.xs[i]; 8];
                        let mut sbuf = [0.0_f64; 8];
                        let mut cbuf = [0.0_f64; 8];
                        let rem = n - i;
                        xbuf[..rem].copy_from_slice(&self.xs[i..]);
                        let v = S::load_unaligned(&xbuf);
                        let (s, c) = $func(v);
                        s.store_unaligned(&mut sbuf);
                        c.store_unaligned(&mut cbuf);
                        self.sout[i..].copy_from_slice(&sbuf[..rem]);
                        self.cout[i..].copy_from_slice(&cbuf[..rem]);
                    }
                }
            }
        };
    }

    macro_rules! def_binary_kernel {
        ($name:ident, $func:path) => {
            struct $name<'a> {
                ys: &'a [f64],
                xs: &'a [f64],
                out: &'a mut [f64],
            }
            impl SimdKernel for $name<'_> {
                type Output = ();
                #[inline(always)]
                fn run<S: SimdF64>(self) {
                    let lanes = S::LANES;
                    let n = self.xs.len();
                    let mut i = 0;
                    while i + lanes <= n {
                        let vy = S::load_unaligned(&self.ys[i..]);
                        let vx = S::load_unaligned(&self.xs[i..]);
                        $func(vy, vx).store_unaligned(&mut self.out[i..]);
                        i += lanes;
                    }
                    if i < n {
                        let mut ybuf = [self.ys[i]; 8];
                        let mut xbuf = [self.xs[i]; 8];
                        let mut obuf = [0.0_f64; 8];
                        let rem = n - i;
                        ybuf[..rem].copy_from_slice(&self.ys[i..]);
                        xbuf[..rem].copy_from_slice(&self.xs[i..]);
                        let vy = S::load_unaligned(&ybuf);
                        let vx = S::load_unaligned(&xbuf);
                        $func(vy, vx).store_unaligned(&mut obuf);
                        self.out[i..].copy_from_slice(&obuf[..rem]);
                    }
                }
            }
        };
    }

    def_sincos_kernel!(SincosDegR45Kernel, sincos_deg_r45);
    def_sincos_kernel!(SincosRadR45Kernel, sincos_rad_r45);
    def_sincos_kernel!(SincosRadSmallKernel, sincos_rad_small);
    def_sincos_kernel!(SincosRadSimdKernel, sincos_rad_simd);
    def_sincos_kernel!(SincosdLatKernel, sincosd_lat_simd);
    def_sincos_kernel!(SincosdKernel, sincosd_simd);
    def_sincos_kernel!(TanHalfChiNumDenKernel, tan_half_chi_num_den);
    def_unary_kernel!(TanHalfChiKernel, tan_half_chi);
    def_unary_kernel!(LnPosKernel, ln_pos);
    def_unary_kernel!(AsinhFastKernel, asinh_fast);
    def_unary_kernel!(AtanDegUnitKernel, atan_deg_unit);
    def_binary_kernel!(Atan2dWrap360Kernel, atan2d_wrap360_simd);
    def_binary_kernel!(Atan2dLatKernel, atan2d_lat_simd);
    def_binary_kernel!(Atan2dKernel, atan2d_simd);
    def_binary_kernel!(Atan2RadKernel, atan2_rad_simd);
    def_sincos_kernel!(CbrtPairKernel, cbrt_pair);
    def_binary_kernel!(HalfLnShiftKernel, half_ln_shift);
    def_sincos_kernel!(Pow2iKernel, pow2i_pair);
    def_sincos_kernel!(SincosDegLeanKernel, sincos_deg_lean);
    def_unary_kernel!(SinDegLeanKernel, sin_deg_lean);
    def_binary_kernel!(SinDegLeanSumKernel, sin_deg_lean_sum);
    def_binary_kernel!(SineOfSumKernel, sine_of_sum);
    def_binary_kernel!(CosDegLeanSumKernel, cos_deg_lean_sum);
    def_binary_kernel!(ArcOctantKernel, arc_octant_sum);
    def_binary_kernel!(AzimuthEastKernel, azimuth_east);
    def_binary_kernel!(AzimuthWestKernel, azimuth_west);
    def_binary_kernel!(EndLatitudeKernel, end_latitude);
    def_binary_kernel!(EndLongitudeKernel, end_longitude);
    def_binary_kernel!(EndAzimuthKernel, end_azimuth);
    def_binary_kernel!(ExpKernel, exp_sum);
    def_binary_kernel!(ExpLessOneKernel, exp_less_one_sum);
    def_binary_kernel!(ArcRatioTurnsKernel, arc_ratio_turns);
    def_binary_kernel!(ArcRatioRestKernel, arc_ratio_rest);

    #[inline(always)]
    fn exp_sum<S: SimdF64>(x: S, lo: S) -> S {
        exp_pair(x, lo).0
    }

    #[inline(always)]
    fn exp_less_one_sum<S: SimdF64>(x: S, lo: S) -> S {
        exp_pair(x, lo).1
    }

    /// The size of the low part of the numerator relative to the high one.
    const LOW_PART: f64 = 3.0 / (1_u64 << 55) as f64;

    /// The angle from the reciprocal of the denominator with an error of some ULP.
    #[inline(always)]
    fn arc_ratio<S: SimdF64>(y: S, x: S) -> (S, S) {
        let ratio = ArcRatio::new(y, y.mul(S::splat(LOW_PART)), x);
        ratio.angle(S::splat(1.0 + 4.0 * f64::EPSILON).div(ratio.den))
    }

    #[inline(always)]
    fn arc_ratio_turns<S: SimdF64>(y: S, x: S) -> S {
        arc_ratio(y, x).0
    }

    #[inline(always)]
    fn arc_ratio_rest<S: SimdF64>(y: S, x: S) -> S {
        arc_ratio(y, x).1
    }

    #[inline(always)]
    fn sine_of_sum<S: SimdF64>(x: S, lo: S) -> S {
        sincos_deg_lean_sum(x, lo).0
    }

    #[inline(always)]
    fn cos_deg_lean_sum<S: SimdF64>(x: S, lo: S) -> S {
        sincos_deg_lean_sum(x, lo).1
    }

    /// The arc as one number.
    #[inline(always)]
    fn arc_octant_sum<S: SimdF64>(sin: S, cos: S) -> S {
        let (k, r) = arc_octant(sin, cos);
        k.fma(S::splat(FRAC_PI_4), r)
    }

    /// The azimuth of `(y, x)`, which shares its division with another one.
    #[inline(always)]
    fn azimuth_east<S: SimdF64>(y: S, x: S) -> S {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let no = one.cmp_lt(zero);
        let first = AzimuthRatio::new(y, x, no);
        let second = AzimuthRatio::new(S::splat(0.3), S::splat(-0.7), no);
        first.degrees(AzimuthRatio::reciprocals(&first, &second)[0])
    }

    /// The opposite azimuth, `(-y, x)`.
    #[inline(always)]
    fn azimuth_west<S: SimdF64>(y: S, x: S) -> S {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let first = AzimuthRatio::new(S::splat(0.3), S::splat(-0.7), one.cmp_lt(zero));
        let second = AzimuthRatio::new(y, x, zero.cmp_lt(one));
        second.degrees(AzimuthRatio::reciprocals(&first, &second)[1])
    }

    /// The size of the missing longitude relative to the sine of the longitude.
    const MISSING: f64 = 0.0034;

    /// The latitude, the longitude, and the azimuth for the same vector, up to different factors.
    #[inline(always)]
    fn ends<S: SimdF64>(y: S, x: S) -> [S; 3] {
        let (small, tiny) = (S::splat(0.37), S::splat(3e-9));
        let missing = y.mul(S::splat(MISSING));
        end_angles(
            [y, x.abs()],
            [y.mul(tiny), x.mul(tiny)],
            missing,
            [y.mul(small), x.mul(small)],
        )
    }

    #[inline(always)]
    fn end_latitude<S: SimdF64>(y: S, x: S) -> S {
        ends(y, x)[0]
    }

    #[inline(always)]
    fn end_longitude<S: SimdF64>(y: S, x: S) -> S {
        ends(y, x)[1]
    }

    #[inline(always)]
    fn end_azimuth<S: SimdF64>(y: S, x: S) -> S {
        ends(y, x)[2]
    }

    /// `ln(1 + d / b) / 2` by [`half_ln_ratio`].
    #[inline(always)]
    fn half_ln_shift<S: SimdF64>(d: S, b: S) -> S {
        half_ln_ratio(b.add(d), b, d)
    }

    /// `2^k` and `2^(-k)`.
    #[inline(always)]
    fn pow2i_pair<S: SimdF64>(k: S) -> (S, S) {
        (k.pow2i(), k.neg().pow2i())
    }

    fn sweep_count() -> usize {
        // 1,048,576 points in release mode; fast 32,768 points in debug builds.
        if cfg!(debug_assertions) {
            32_768
        } else {
            1_048_576
        }
    }

    #[test]
    fn test_simd_f64_primitives_and_isa_parity() {
        struct PrimTest;
        impl SimdKernel for PrimTest {
            type Output = ();
            #[inline(always)]
            fn run<S: SimdF64>(self) {
                let lanes = S::LANES;
                let a_arr = [1.5, -2.5, 3.25, -4.75, 0.5, -0.5, 2.5, -3.5];
                let b_arr = [2.0, 2.0, -1.0, 0.25, 1.5, -1.5, 2.0, -2.0];
                let f32_arr = [1.5_f32, -2.5, 3.25, -4.75, 0.5, -0.5, 2.5, -3.5];
                let mut out = [0.0_f64; 8];

                let a = S::load_unaligned(&a_arr);
                let b = S::load_unaligned(&b_arr);
                let af = S::load_f32_unaligned(&f32_arr);
                af.store_unaligned(&mut out);
                for j in 0..lanes {
                    assert_eq!(out[j].to_bits(), a_arr[j].to_bits());
                }

                // Pure-register 3-D AoS -> SoA deinterleaving
                let pts3: [[f64; 3]; 8] = [
                    [10.0, 100.0, 1000.0],
                    [20.0, 200.0, 2000.0],
                    [30.0, 300.0, 3000.0],
                    [40.0, 400.0, 4000.0],
                    [50.0, 500.0, 5000.0],
                    [60.0, 600.0, 6000.0],
                    [70.0, 700.0, 7000.0],
                    [80.0, 800.0, 8000.0],
                ];
                let (dx, dy, dz) = S::load_deinterleave_3(&pts3);
                let mut ox = [0.0_f64; 8];
                let mut oy = [0.0_f64; 8];
                let mut oz = [0.0_f64; 8];
                dx.store_unaligned(&mut ox);
                dy.store_unaligned(&mut oy);
                dz.store_unaligned(&mut oz);
                for (j, p) in pts3.iter().enumerate().take(lanes) {
                    assert_eq!(ox[j].to_bits(), p[0].to_bits());
                    assert_eq!(oy[j].to_bits(), p[1].to_bits());
                    assert_eq!(oz[j].to_bits(), p[2].to_bits());
                }

                // Round ties to even: 1.5->2, -2.5->-2, 3.25->3, -4.75->-5, 0.5->0, -0.5->-0, 2.5->2, -3.5->-4
                let exp_rnd = [2.0, -2.0, 3.0, -5.0, 0.0, -0.0, 2.0, -4.0];
                a.round_ties_even().store_unaligned(&mut out);
                for j in 0..lanes {
                    assert_eq!(out[j], exp_rnd[j]);
                    assert_eq!(out[j].is_sign_negative(), exp_rnd[j].is_sign_negative());
                }

                // FMA & fnmadd & fmsub
                a.fma(b, S::splat(1.0)).store_unaligned(&mut out);
                for j in 0..lanes {
                    assert_eq!(out[j], a_arr[j].mul_add(b_arr[j], 1.0));
                }
                a.fnmadd(b, S::splat(1.0)).store_unaligned(&mut out);
                for j in 0..lanes {
                    assert_eq!(out[j], (-a_arr[j]).mul_add(b_arr[j], 1.0));
                }

                // Masks: cmp_lt, mask_andnot (a & !b), mask_not, select, bitmask, all_true, any_true
                let m_pos = a.cmp_gt(S::splat(0.0));
                let m_gt2 = a.cmp_gt(S::splat(2.0));
                let m_andnot = S::mask_andnot(m_pos, m_gt2); // a > 0 && !(a > 2)
                let mut expected_bm = 0_u32;
                for (j, &val) in a_arr.iter().enumerate().take(lanes) {
                    if val > 0.0 && val <= 2.0 {
                        expected_bm |= 1_u32 << j;
                    }
                }
                assert_eq!(S::bitmask(m_andnot), expected_bm);
                let all_lanes_mask = (1_u32 << lanes) - 1;
                assert_eq!(S::any_true(m_andnot), expected_bm != 0);
                assert_eq!(S::all_true(m_andnot), expected_bm == all_lanes_mask);
                assert!(S::all_true(S::mask_or(m_pos, S::mask_not(m_pos))));
                assert!(!S::any_true(S::mask_and(m_pos, S::mask_not(m_pos))));

                // is_finite & NaN comparisons
                let edge_arr = [
                    1.0,
                    f64::NAN,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    0.0,
                    -0.0,
                    f64::MAX,
                    f64::MIN_POSITIVE,
                ];
                let ev = S::load_unaligned(&edge_arr);
                let fin_bm = S::bitmask(ev.is_finite());
                let mut exp_fin = 0_u32;
                for (j, &val) in edge_arr.iter().enumerate().take(lanes) {
                    if val.is_finite() {
                        exp_fin |= 1_u32 << j;
                    }
                }
                assert_eq!(fin_bm, exp_fin);
                // NaN != NaN must be true (unordered NEQ), NaN == NaN must be false
                let ne_bm = S::bitmask(ev.cmp_ne(ev));
                let eq_bm = S::bitmask(ev.cmp_eq(ev));
                for (j, &val) in edge_arr.iter().enumerate().take(lanes) {
                    assert_eq!((ne_bm >> j) & 1 == 1, val.is_nan());
                    assert_eq!((eq_bm >> j) & 1 == 1, !val.is_nan());
                }

                // ln_pos_split exactness across full normal exponent range
                let split_vals = [
                    f64::MIN_POSITIVE,
                    0.5,
                    core::f64::consts::FRAC_1_SQRT_2,
                    1.0,
                    core::f64::consts::SQRT_2,
                    f64::from_bits(core::f64::consts::SQRT_2.to_bits() + 1),
                    1.0e100,
                    f64::MAX,
                ];
                let sv = S::load_unaligned(&split_vals);
                let (kv, mv) = sv.ln_pos_split();
                let mut ks = [0.0_f64; 8];
                let mut ms = [0.0_f64; 8];
                kv.store_unaligned(&mut ks);
                mv.store_unaligned(&mut ms);
                for j in 0..lanes {
                    let k = ks[j];
                    let m = ms[j];
                    assert_eq!(k, k.trunc());
                    assert!(
                        (f64::from_bits(0x3FE6_A09E_667F_3BCC)
                            ..=f64::from_bits(0x3FF6_A09E_667F_3BCD))
                            .contains(&m),
                        "m out of range for {}: m={m}",
                        split_vals[j]
                    );
                    let ki = k as i32;
                    let recon = if ki > 1023 {
                        (m * 2.0_f64.powi(ki - 1)) * 2.0
                    } else if ki < -1022 {
                        (m * 2.0_f64.powi(ki + 1)) * 0.5
                    } else {
                        m * 2.0_f64.powi(ki)
                    };
                    assert_eq!(recon.to_bits(), split_vals[j].to_bits());
                }
            }
        }

        // Test via active runtime dispatch AND every host-supported ISA explicitly
        dispatch(PrimTest);
        for isa in [
            CpuIsa::Scalar,
            CpuIsa::Neon,
            CpuIsa::Avx2Fma,
            CpuIsa::Avx512,
        ] {
            if host_supports(isa) {
                dispatch_isa(isa, PrimTest);
            }
        }
        let active = active_isa();
        assert!(!active.as_str().is_empty());
        assert!(host_supports(active));
    }

    #[test]
    fn test_exact_corners() {
        // sincos_deg_r45 at 0.0 -> exact (0.0, 1.0)
        let mut s = [0.0_f64; 4];
        let mut c = [0.0_f64; 4];
        dispatch(SincosDegR45Kernel {
            xs: &[0.0, 0.0, 0.0, 0.0],
            sout: &mut s,
            cout: &mut c,
        });
        assert_eq!(s[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(c[0].to_bits(), 1.0_f64.to_bits());

        // sincosd_lat_simd at ±90, ±0
        let lats = [-90.0, -0.0, 0.0, 90.0];
        dispatch(SincosdLatKernel {
            xs: &lats,
            sout: &mut s,
            cout: &mut c,
        });
        assert_eq!(s[0].to_bits(), (-1.0_f64).to_bits());
        assert_eq!(c[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(s[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(c[1].to_bits(), 1.0_f64.to_bits());
        assert_eq!(s[2].to_bits(), 0.0_f64.to_bits());
        assert_eq!(c[2].to_bits(), 1.0_f64.to_bits());
        assert_eq!(s[3].to_bits(), 1.0_f64.to_bits());
        assert_eq!(c[3].to_bits(), 0.0_f64.to_bits());

        // sincosd_simd at all multiples of 90 in [-360, 360]
        let degs = [
            -360.0, -270.0, -180.0, -90.0, -0.0, 0.0, 90.0, 180.0, 270.0, 360.0,
        ];
        let exp_s: [f64; 10] = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0];
        let exp_c: [f64; 10] = [1.0, 0.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 0.0, 1.0];
        let mut ds = [0.0_f64; 10];
        let mut dc = [0.0_f64; 10];
        dispatch(SincosdKernel {
            xs: &degs,
            sout: &mut ds,
            cout: &mut dc,
        });
        for i in 0..degs.len() {
            assert_eq!(ds[i].to_bits(), exp_s[i].to_bits(), "sin({})", degs[i]);
            assert_eq!(dc[i].to_bits(), exp_c[i].to_bits(), "cos({})", degs[i]);
        }

        // ln_pos(1.0) == 0.0, asinh_fast(0.0) == 0.0
        let mut out = [0.0_f64; 4];
        dispatch(LnPosKernel {
            xs: &[1.0, 2.0, 0.5, 4.0],
            out: &mut out,
        });
        assert_eq!(out[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(out[1].to_bits(), core::f64::consts::LN_2.to_bits());

        dispatch(AsinhFastKernel {
            xs: &[0.0, -0.0, 0.125, -0.125],
            out: &mut out,
        });
        assert_eq!(out[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(out[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(out[2], -out[3]);

        // atan_deg_unit exact 0.0 at 0.0 and 45.0 at 1.0
        dispatch(AtanDegUnitKernel {
            xs: &[0.0, TAN_PI_8, 1.0, 0.5],
            out: &mut out,
        });
        assert_eq!(out[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(out[2].to_bits(), 45.0_f64.to_bits());

        // atan2d_wrap360_simd exact at all 8 multiples of 45 deg + axes
        let ys = [
            0.0, 1.0, 1.0, 1.0, 0.0, -1.0, -1.0, -1.0, -0.0, -1.0e-20, 0.0,
        ];
        let xs = [1.0, 1.0, 0.0, -1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0];
        let exp_a: [f64; 11] = [
            0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0, 0.0, 0.0, 0.0,
        ];
        let mut aout = [0.0_f64; 11];
        dispatch(Atan2dWrap360Kernel {
            ys: &ys,
            xs: &xs,
            out: &mut aout,
        });
        for i in 0..ys.len() {
            assert_eq!(
                aout[i].to_bits(),
                exp_a[i].to_bits(),
                "atan2d_wrap360({}, {})",
                ys[i],
                xs[i]
            );
        }

        // atan2d_lat_simd exact at 0, ±45, ±90
        let lys = [-1.0, -1.0, -0.0, 0.0, 1.0, 1.0];
        let lxs = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0];
        let exp_l: [f64; 6] = [-90.0, -45.0, 0.0, 0.0, 45.0, 90.0];
        let mut lout = [0.0_f64; 6];
        dispatch(Atan2dLatKernel {
            ys: &lys,
            xs: &lxs,
            out: &mut lout,
        });
        for i in 0..lys.len() {
            assert_eq!(
                lout[i].to_bits(),
                exp_l[i].to_bits(),
                "atan2d_lat({}, {})",
                lys[i],
                lxs[i]
            );
        }
    }

    #[test]
    fn test_ulp_sincos_deg_r45_and_rad_r45() {
        let n = sweep_count();
        let xs_deg: Vec<f64> = (0..n)
            .map(|i| 45.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let mut sout = vec![0.0_f64; n];
        let mut cout = vec![0.0_f64; n];
        dispatch(SincosDegR45Kernel {
            xs: &xs_deg,
            sout: &mut sout,
            cout: &mut cout,
        });

        let mut max_s_ulp = 0.0_f64;
        let mut max_c_ulp = 0.0_f64;
        let mut worst_sx = 0.0_f64;
        let mut worst_cx = 0.0_f64;
        for i in 0..n {
            let (es, ec) = dd_sin_cos_deg(xs_deg[i]);
            let us = ulp_err(sout[i], es);
            let uc = ulp_err(cout[i], ec);
            if us > max_s_ulp {
                max_s_ulp = us;
                worst_sx = xs_deg[i];
            }
            if uc > max_c_ulp {
                max_c_ulp = uc;
                worst_cx = xs_deg[i];
            }
        }
        println!(
            "[{:?}] sincos_deg_r45 max ULP: sin={max_s_ulp:.4} (@{worst_sx}), cos={max_c_ulp:.4} (@{worst_cx})",
            active_isa()
        );
        assert!(
            max_s_ulp <= 0.55 && max_c_ulp <= 0.55,
            "sincos_deg_r45 ULP exceeded on {:?}: sin={max_s_ulp:.4}, cos={max_c_ulp:.4}",
            active_isa()
        );

        let xs_rad: Vec<f64> = (0..n)
            .map(|i| -FRAC_PI_4 + (2.0 * FRAC_PI_4) * (i as f64) / ((n - 1) as f64))
            .collect();
        dispatch(SincosRadR45Kernel {
            xs: &xs_rad,
            sout: &mut sout,
            cout: &mut cout,
        });
        let mut max_sr_ulp = 0.0_f64;
        let mut max_cr_ulp = 0.0_f64;
        for i in 0..n {
            let (es, ec) = dd_sincos_small(Dd::from_f64(xs_rad[i]));
            max_sr_ulp = max_sr_ulp.max(ulp_err(sout[i], es));
            max_cr_ulp = max_cr_ulp.max(ulp_err(cout[i], ec));
        }
        println!(
            "[{:?}] sincos_rad_r45 max ULP: sin={max_sr_ulp:.4}, cos={max_cr_ulp:.4}",
            active_isa()
        );
        assert!(
            max_sr_ulp <= 0.55 && max_cr_ulp <= 0.55,
            "sincos_rad_r45 ULP exceeded on {:?}: sin={max_sr_ulp:.4}, cos={max_cr_ulp:.4}",
            active_isa()
        );
    }

    #[test]
    fn test_ulp_lean_functions_of_the_inverse_problem() {
        let n = sweep_count();
        let xs: Vec<f64> = (0..n)
            .map(|i| -45.0 + 90.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        // Second parts of up to half a unit in the last place of a longitude
        let los: Vec<f64> = (0..n)
            .map(|i| 2.8e-14 * ((i * 7919 % 2001) as f64 / 1000.0 - 1.0))
            .collect();
        let mut out = [vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        let mut sin = vec![0.0; n];
        let [s0, c0, s1, c1] = &mut out;
        dispatch(SincosDegLeanKernel {
            xs: &xs,
            sout: s0,
            cout: c0,
        });
        dispatch(SineOfSumKernel {
            ys: &xs,
            xs: &los,
            out: s1,
        });
        dispatch(CosDegLeanSumKernel {
            ys: &xs,
            xs: &los,
            out: c1,
        });
        dispatch(SinDegLeanKernel {
            xs: &xs,
            out: &mut sin,
        });
        let mut worst = [0.0_f64; 5];
        for i in 0..n {
            let (s, c) = dd_sin_cos_deg(xs[i]);
            let r = Dd::two_sum(xs[i], los[i]).mul(Dd::DEG2RAD);
            let (s_sum, c_sum) = dd_sincos_small(r);
            for (w, u) in worst.iter_mut().zip([
                ulp_err(out[0][i], s),
                ulp_err(out[1][i], c),
                ulp_err(out[2][i], s_sum),
                ulp_err(out[3][i], c_sum),
                ulp_err(sin[i], s),
            ]) {
                *w = w.max(u);
            }
        }
        println!("[{:?}] lean sin and cos max ULP: {worst:.4?}", active_isa());
        assert!(worst.iter().all(|w| *w <= 0.9), "{worst:?}");
        // The sine alone has the same bits as that of the pair
        dispatch(SinDegLeanSumKernel {
            ys: &xs,
            xs: &los,
            out: &mut sin,
        });
        assert_eq!(sin, out[2]);

        // Points on the upper half of the unit circle
        let angles: Vec<f64> = (0..n)
            .map(|i| 180.0 * ((i as f64) + 0.5) / (n as f64))
            .collect();
        let (ys, xs): (Vec<f64>, Vec<f64>) = angles
            .iter()
            .map(|a| {
                let (s, c) = dd_sin_cos_deg(*a);
                (s.0, c.0)
            })
            .unzip();
        let [arc, east, west, _] = &mut out;
        dispatch(ArcOctantKernel {
            ys: &ys,
            xs: &xs,
            out: arc,
        });
        dispatch(AzimuthEastKernel {
            ys: &ys,
            xs: &xs,
            out: east,
        });
        dispatch(AzimuthWestKernel {
            ys: &ys,
            xs: &xs,
            out: west,
        });
        let mut worst = [0.0_f64; 3];
        for i in 0..n {
            // The arc of the exact point, whose coordinates carry rounding errors of their own
            let exact = Dd::from_f64(angles[i]).mul(Dd::DEG2RAD);
            let error = Dd::from_f64(arc[i]).sub(exact).0.abs();
            worst[0] = worst[0].max(error / exact.0.min(1.0));
            worst[1] = worst[1].max(ulp_err(east[i], dd_atan2d_wrap360(ys[i], xs[i])));
            worst[2] = worst[2].max(ulp_err(west[i], dd_atan2d_wrap360(-ys[i], xs[i])));
        }
        println!(
            "[{:?}] arc: {:.2e}, azimuths max ULP: {:.4} and {:.4}",
            active_isa(),
            worst[0],
            worst[1],
            worst[2]
        );
        assert!(worst[0] <= 6e-16 && worst[1] <= 2.5 && worst[2] <= 2.5);

        // The axes and the diagonals are exact, and an azimuth never reaches 360 degrees
        let (ys, xs) = (
            [0.0, 1.0, 1.0, 1.0, 0.0, 1e-20],
            [2.0, 1.0, 0.0, -1.0, -3.0, 1.0],
        );
        let mut out = [0.0_f64; 6];
        dispatch(AzimuthEastKernel {
            ys: &ys,
            xs: &xs,
            out: &mut out,
        });
        assert_eq!(out[..5], [0.0, 45.0, 90.0, 135.0, 180.0]);
        dispatch(AzimuthWestKernel {
            ys: &ys,
            xs: &xs,
            out: &mut out,
        });
        assert_eq!(out, [0.0, 315.0, 270.0, 225.0, 180.0, 0.0]);
    }

    #[test]
    fn test_ulp_sincosd_lat_and_full() {
        let n = sweep_count();
        let lats: Vec<f64> = (0..n)
            .map(|i| -90.0 + 180.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let mut sout = vec![0.0_f64; n];
        let mut cout = vec![0.0_f64; n];
        dispatch(SincosdLatKernel {
            xs: &lats,
            sout: &mut sout,
            cout: &mut cout,
        });
        let mut max_s = 0.0_f64;
        let mut max_c = 0.0_f64;
        for i in 0..n {
            let (es, ec) = dd_sin_cos_deg(lats[i]);
            max_s = max_s.max(ulp_err(sout[i], es));
            max_c = max_c.max(ulp_err(cout[i], ec));
        }
        println!(
            "[{:?}] sincosd_lat_simd max ULP: sin={max_s:.4}, cos={max_c:.4}",
            active_isa()
        );
        assert!(
            max_s <= 0.55 && max_c <= 0.55,
            "sincosd_lat_simd ULP exceeded on {:?}: sin={max_s:.4}, cos={max_c:.4}",
            active_isa()
        );

        let degs: Vec<f64> = (0..n)
            .map(|i| -360.0 + 720.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        dispatch(SincosdKernel {
            xs: &degs,
            sout: &mut sout,
            cout: &mut cout,
        });
        let mut max_fs = 0.0_f64;
        let mut max_fc = 0.0_f64;
        for i in 0..n {
            let (es, ec) = dd_sin_cos_deg(degs[i]);
            max_fs = max_fs.max(ulp_err(sout[i], es));
            max_fc = max_fc.max(ulp_err(cout[i], ec));
        }
        println!(
            "[{:?}] sincosd_simd max ULP: sin={max_fs:.4}, cos={max_fc:.4}",
            active_isa()
        );
        assert!(
            max_fs <= 0.55 && max_fc <= 0.55,
            "sincosd_simd ULP exceeded on {:?}: sin={max_fs:.4}, cos={max_fc:.4}",
            active_isa()
        );
    }

    #[test]
    fn test_ulp_tan_half_chi() {
        let n = sweep_count();
        let bound = PI_2_HI - 1.0e-4;
        let xs: Vec<f64> = (0..n)
            .map(|i| -bound + (2.0 * bound) * (i as f64) / ((n - 1) as f64))
            .collect();
        let mut out = vec![0.0_f64; n];
        dispatch(TanHalfChiKernel {
            xs: &xs,
            out: &mut out,
        });
        let mut max_ulp = 0.0_f64;
        let mut worst_x = 0.0_f64;
        for i in 0..n {
            let u = ulp_err(out[i], dd_tan(xs[i]));
            if u > max_ulp {
                max_ulp = u;
                worst_x = xs[i];
            }
        }
        println!(
            "[{:?}] tan_half_chi max ULP: {max_ulp:.4} (@{worst_x})",
            active_isa()
        );
        assert!(
            max_ulp <= 0.65,
            "tan_half_chi ULP exceeded on {:?}: max={max_ulp:.4}",
            active_isa()
        );

        // Verify tan_half_chi_num_den: den > 0 everywhere, exact (0, 1) at 0, ratio <= 1.5 ULP
        let mut num_out = vec![0.0_f64; n];
        let mut den_out = vec![0.0_f64; n];
        dispatch(TanHalfChiNumDenKernel {
            xs: &xs,
            sout: &mut num_out,
            cout: &mut den_out,
        });
        let mut max_nd_ulp = 0.0_f64;
        for i in 0..n {
            assert!(den_out[i] > 0.0, "tan_den non-positive at {}", xs[i]);
            let ratio = num_out[i] / den_out[i];
            max_nd_ulp = max_nd_ulp.max(ulp_err(ratio, dd_tan(xs[i])));
        }
        println!(
            "[{:?}] tan_half_chi_num_den ratio max ULP: {max_nd_ulp:.4}",
            active_isa()
        );
        // Unrefined single-word sin/cos ratio from sincos_rad_fast (theoretical binade ceiling ~1.91 ULP near pi/4)
        assert!(
            max_nd_ulp <= 1.95,
            "tan_half_chi_num_den ratio ULP exceeded on {:?}: max={max_nd_ulp:.4}",
            active_isa()
        );
        let mut znum = [0.0_f64; 4];
        let mut zden = [0.0_f64; 4];
        dispatch(TanHalfChiNumDenKernel {
            xs: &[0.0, -0.0, 0.0, -0.0],
            sout: &mut znum,
            cout: &mut zden,
        });
        assert_eq!(znum[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(zden[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(znum[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(zden[1].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn test_ulp_ln_pos_and_asinh_fast() {
        let n = sweep_count();
        // Log-spaced sweep spanning [1e-15, 1e12] plus dense neighborhood around 1.0 and sqrt(2)
        let ln_xs: Vec<f64> = (0..n)
            .map(|i| {
                if i < n / 4 {
                    0.5 + 1.5 * (i as f64) / ((n / 4) as f64)
                } else {
                    let t = ((i - n / 4) as f64) / ((n - n / 4 - 1) as f64);
                    10.0_f64.powf(-15.0 + 27.0 * t)
                }
            })
            .collect();
        let mut out = vec![0.0_f64; n];
        dispatch(LnPosKernel {
            xs: &ln_xs,
            out: &mut out,
        });
        let mut max_ln = 0.0_f64;
        for i in 0..n {
            max_ln = max_ln.max(ulp_err(out[i], dd_ln_pos_dd(Dd::from_f64(ln_xs[i]))));
        }
        println!("[{:?}] ln_pos max ULP: {max_ln:.4}", active_isa());
        assert!(
            max_ln <= 0.60,
            "ln_pos ULP exceeded on {:?}: max={max_ln:.4}",
            active_isa()
        );

        // asinh_fast spanning [-1e12, 1e12] with dense coverage around 0 and the 0.125 seam
        let asinh_xs: Vec<f64> = (0..n)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                let mag = if i < n / 4 {
                    0.25 * (i as f64) / ((n / 4) as f64)
                } else {
                    let t = ((i - n / 4) as f64) / ((n - n / 4 - 1) as f64);
                    10.0_f64.powf(-15.0 + 27.0 * t)
                };
                sign * mag
            })
            .collect();
        dispatch(AsinhFastKernel {
            xs: &asinh_xs,
            out: &mut out,
        });
        let mut max_asinh = 0.0_f64;
        for i in 0..n {
            max_asinh = max_asinh.max(ulp_err(out[i], dd_asinh(asinh_xs[i])));
        }
        println!("[{:?}] asinh_fast max ULP: {max_asinh:.4}", active_isa());
        assert!(
            max_asinh <= 0.70,
            "asinh_fast ULP exceeded on {:?}: max={max_asinh:.4}",
            active_isa()
        );
    }

    #[test]
    fn test_ulp_atan_deg_unit_and_atan2d() {
        let n = sweep_count();
        let ts: Vec<f64> = (0..n).map(|i| (i as f64) / ((n - 1) as f64)).collect();
        let mut out = vec![0.0_f64; n];
        dispatch(AtanDegUnitKernel {
            xs: &ts,
            out: &mut out,
        });
        let mut max_atan = 0.0_f64;
        let mut worst_t = 0.0_f64;
        for i in 0..n {
            let u = ulp_err(out[i], dd_atan_deg_ratio(ts[i], 1.0));
            if u > max_atan {
                max_atan = u;
                worst_t = ts[i];
            }
        }
        println!(
            "[{:?}] atan_deg_unit max ULP: {max_atan:.4} (@{worst_t})",
            active_isa()
        );
        assert!(
            max_atan <= 0.60,
            "atan_deg_unit ULP exceeded on {:?}: max={max_atan:.4}",
            active_isa()
        );

        // Full-circle sweep for atan2d_wrap360_simd and half-plane sweep for atan2d_lat_simd
        let mut ys = Vec::with_capacity(n);
        let mut xs = Vec::with_capacity(n);
        for i in 0..n {
            let ang = -core::f64::consts::PI
                + (2.0 * core::f64::consts::PI) * (i as f64) / ((n - 1) as f64);
            let rad = if i % 7 == 0 {
                1.0e5
            } else {
                1.0 + (i % 13) as f64 * 0.37
            };
            ys.push(rad * ang.sin());
            xs.push(rad * ang.cos());
        }
        dispatch(Atan2dWrap360Kernel {
            ys: &ys,
            xs: &xs,
            out: &mut out,
        });
        let mut max_a2_360 = 0.0_f64;
        for i in 0..n {
            max_a2_360 = max_a2_360.max(ulp_err(out[i], dd_atan2d_wrap360(ys[i], xs[i])));
        }
        println!(
            "[{:?}] atan2d_wrap360_simd max ULP: {max_a2_360:.4}",
            active_isa()
        );
        assert!(
            max_a2_360 <= 0.60,
            "atan2d_wrap360_simd ULP exceeded on {:?}: max={max_a2_360:.4}",
            active_isa()
        );

        let lxs: Vec<f64> = xs.iter().map(|v| v.abs()).collect();
        dispatch(Atan2dLatKernel {
            ys: &ys,
            xs: &lxs,
            out: &mut out,
        });
        let mut max_a2_lat = 0.0_f64;
        for i in 0..n {
            max_a2_lat = max_a2_lat.max(ulp_err(out[i], dd_atan2d_lat(ys[i], lxs[i])));
        }
        println!(
            "[{:?}] atan2d_lat_simd max ULP: {max_a2_lat:.4}",
            active_isa()
        );
        assert!(
            max_a2_lat <= 0.60,
            "atan2d_lat_simd ULP exceeded on {:?}: max={max_a2_lat:.4}",
            active_isa()
        );
    }

    /// The three angles at the end of a geodesic, which share a division.
    #[test]
    fn test_ulp_end_angles() {
        let n = sweep_count();
        let (ys, xs): (Vec<f64>, Vec<f64>) = (0..n)
            .map(|i| {
                let (s, c) = dd_sin_cos_deg(-180.0 + 360.0 * (i as f64) / ((n - 1) as f64));
                (s.0, c.0)
            })
            .unzip();
        let mut out = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        let [lat, lon, azi] = &mut out;
        dispatch(EndLatitudeKernel {
            ys: &ys,
            xs: &xs,
            out: lat,
        });
        dispatch(EndLongitudeKernel {
            ys: &ys,
            xs: &xs,
            out: lon,
        });
        dispatch(EndAzimuthKernel {
            ys: &ys,
            xs: &xs,
            out: azi,
        });
        let mut worst = [0.0_f64; 3];
        for i in 0..n {
            let (y, x) = (ys[i], xs[i]);
            let scaled = |v: f64, by: f64| v * by;
            let turn = [scaled(y, 3e-9), scaled(x, 3e-9)];
            let missing = Dd::from_f64(y * MISSING).mul(Dd::RAD2DEG);
            let turned = dd_atan2d_signed(turn[0], turn[1]).sub(missing);
            for (w, u) in worst.iter_mut().zip([
                ulp_err(out[0][i], dd_atan2d_lat(y, x.abs())),
                ulp_err(out[1][i], turned),
                ulp_err(
                    out[2][i],
                    dd_atan2d_wrap360(scaled(y, 0.37), scaled(x, 0.37)),
                ),
            ]) {
                *w = w.max(u);
            }
        }
        println!("[{:?}] end angles max ULP: {worst:.4?}", active_isa());
        assert!(worst.iter().all(|w| *w <= 0.60), "{worst:?}");

        // The axes and the diagonals are exact, and an azimuth never reaches 360 degrees
        let (ys, xs) = (
            [0.0, 1.0, 1.0, 0.0, -1.0, -1e-20],
            [1.0, 1.0, 0.0, -1.0, 0.0, 1.0],
        );
        let mut out = [0.0_f64; 6];
        dispatch(EndAzimuthKernel {
            ys: &ys,
            xs: &xs,
            out: &mut out,
        });
        assert_eq!(out, [0.0, 45.0, 90.0, 180.0, 270.0, 0.0]);
        dispatch(EndLatitudeKernel {
            ys: &ys,
            xs: &xs,
            out: &mut out,
        });
        assert_eq!(out[..5], [0.0, 45.0, 90.0, 0.0, -90.0]);
    }

    #[test]
    fn test_cross_isa_bit_identity() {
        // Verify Scalar vs AVX2/AVX-512/NEON agree within 0 ULP (identical FMA & bit ops)
        let n = 1024;
        let xs: Vec<f64> = (0..n)
            .map(|i| -45.0 + 90.0 * (i as f64) / (n as f64))
            .collect();
        let pos: Vec<f64> = (0..n)
            .map(|i| 0.01 + 100.0 * (i as f64) / (n as f64))
            .collect();
        let mut s_ref = vec![0.0_f64; n];
        let mut c_ref = vec![0.0_f64; n];
        let mut ln_ref = vec![0.0_f64; n];
        let mut asinh_ref = vec![0.0_f64; n];
        let mut atan_ref = vec![0.0_f64; n];

        dispatch_isa(
            CpuIsa::Scalar,
            SincosDegR45Kernel {
                xs: &xs,
                sout: &mut s_ref,
                cout: &mut c_ref,
            },
        );
        dispatch_isa(
            CpuIsa::Scalar,
            LnPosKernel {
                xs: &pos,
                out: &mut ln_ref,
            },
        );
        dispatch_isa(
            CpuIsa::Scalar,
            AsinhFastKernel {
                xs: &xs,
                out: &mut asinh_ref,
            },
        );
        let unit: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
        dispatch_isa(
            CpuIsa::Scalar,
            AtanDegUnitKernel {
                xs: &unit,
                out: &mut atan_ref,
            },
        );

        for isa in [CpuIsa::Neon, CpuIsa::Avx2Fma, CpuIsa::Avx512] {
            if !host_supports(isa) {
                continue;
            }
            let mut s_cur = vec![0.0_f64; n];
            let mut c_cur = vec![0.0_f64; n];
            let mut ln_cur = vec![0.0_f64; n];
            let mut asinh_cur = vec![0.0_f64; n];
            let mut atan_cur = vec![0.0_f64; n];

            dispatch_isa(
                isa,
                SincosDegR45Kernel {
                    xs: &xs,
                    sout: &mut s_cur,
                    cout: &mut c_cur,
                },
            );
            dispatch_isa(
                isa,
                LnPosKernel {
                    xs: &pos,
                    out: &mut ln_cur,
                },
            );
            dispatch_isa(
                isa,
                AsinhFastKernel {
                    xs: &xs,
                    out: &mut asinh_cur,
                },
            );
            dispatch_isa(
                isa,
                AtanDegUnitKernel {
                    xs: &unit,
                    out: &mut atan_cur,
                },
            );

            for i in 0..n {
                assert_eq!(
                    s_cur[i].to_bits(),
                    s_ref[i].to_bits(),
                    "sin mismatch on {isa:?} at {i}"
                );
                assert_eq!(
                    c_cur[i].to_bits(),
                    c_ref[i].to_bits(),
                    "cos mismatch on {isa:?} at {i}"
                );
                assert_eq!(
                    ln_cur[i].to_bits(),
                    ln_ref[i].to_bits(),
                    "ln mismatch on {isa:?} at {i}"
                );
                assert_eq!(
                    asinh_cur[i].to_bits(),
                    asinh_ref[i].to_bits(),
                    "asinh mismatch on {isa:?} at {i}"
                );
                assert_eq!(
                    atan_cur[i].to_bits(),
                    atan_ref[i].to_bits(),
                    "atan mismatch on {isa:?} at {i}"
                );
            }
        }
    }

    #[test]
    fn test_ulp_cbrt_pair_and_half_ln_ratio() {
        let n = sweep_count();

        // 1. cbrt_pair over 200 binary orders of magnitude around 1
        let xs: Vec<f64> = (0..n)
            .map(|i| {
                let k = (i % 401) as f64 - 200.0;
                k.exp2() * (1.0 + (i as f64) / (n as f64))
            })
            .collect();
        let mut root = vec![0.0_f64; n];
        let mut inv = vec![0.0_f64; n];
        dispatch(CbrtPairKernel {
            xs: &xs,
            sout: &mut root,
            cout: &mut inv,
        });
        let (mut max_r, mut max_i) = (0.0_f64, 0.0_f64);
        let third = Dd::ONE.div(Dd::from_f64(3.0));
        for i in 0..n {
            // A correction in double-double arithmetic gives the reference
            let (x, r, v) = (
                Dd::from_f64(xs[i]),
                Dd::from_f64(root[i]),
                Dd::from_f64(inv[i]),
            );
            let dr = x.sub(r.mul(r).mul(r)).div(r.mul(r)).mul(third);
            let dv = Dd::ONE.sub(v.mul(v).mul(v).mul(x)).mul(v).mul(third);
            max_r = max_r.max(ulp_err(root[i], r.add(dr)));
            max_i = max_i.max(ulp_err(inv[i], v.add(dv)));
        }
        println!(
            "[{:?}] cbrt_pair max ULP: root={max_r:.4}, inverse root={max_i:.4}",
            active_isa()
        );
        assert!(
            max_r <= 2.0 && max_i <= 2.0,
            "cbrt_pair: {max_r:.4}, {max_i:.4}"
        );

        // 2. half_ln_ratio for a = b + d from |d| / b = 2^(-60) to 2^20, relative precision throughout
        let mut ds = Vec::with_capacity(n);
        let mut bs = Vec::with_capacity(n);
        for i in 0..n {
            let k = (i % 81) as f64 - 60.0;
            let b = 1.0 + (i % 1024) as f64 / 1024.0;
            let d = k.exp2() * (1.0 + (i as f64) / (n as f64));
            ds.push(if i % 2 == 1 && d < b { -d } else { d });
            bs.push(b);
        }
        let mut out = vec![0.0_f64; n];
        dispatch(HalfLnShiftKernel {
            ys: &ds,
            xs: &bs,
            out: &mut out,
        });
        let mut max_l = 0.0_f64;
        for i in 0..n {
            let z = Dd::from_f64(ds[i]).div(Dd::from_f64(bs[i]));
            let exact = if ds[i].abs() < 1e-3 * bs[i] {
                // ln(1 + z) = 2 atanh(z / (2 + z))
                let u = z.div(Dd::TWO.add(z));
                let w = u.mul(u);
                let mut sum = Dd::ZERO;
                for j in (0..8).rev() {
                    sum = sum
                        .mul(w)
                        .add(Dd::ONE.div(Dd::from_f64((2 * j + 1) as f64)));
                }
                sum.mul(u)
            } else {
                let twice = dd_ln_pos_dd(Dd::ONE.add(z));
                Dd(0.5 * twice.0, 0.5 * twice.1)
            };
            // The sum b + d is rounded; its error counts as part of the result
            max_l = max_l.max(ulp_err(out[i], exact));
        }
        println!("[{:?}] half_ln_ratio max ULP: {max_l:.4}", active_isa());
        assert!(max_l <= 3.0, "half_ln_ratio: {max_l:.4}");
    }

    #[test]
    fn test_ulp_exp_pair_and_arc_ratio() {
        let n = sweep_count();

        // 1. exp_pair for x + lo with sizes of x from 2^-60 to 80, and with both signs
        let xs: Vec<f64> = (0..n)
            .map(|i| {
                let part = i as f64 / n as f64;
                let size = if i % 2 == 0 {
                    ((i % 131) as f64 / 2.0 - 60.0).exp2() * (1.0 + part)
                } else {
                    80.0 * part
                };
                if i % 8 == 0 { -size } else { size }
            })
            .collect();
        let los: Vec<f64> = xs
            .iter()
            .enumerate()
            .map(|(i, x)| x * f64::EPSILON * ((i % 9) as f64 / 8.0 - 0.5))
            .collect();
        let (mut all, mut less) = (vec![0.0_f64; n], vec![0.0_f64; n]);
        dispatch(ExpKernel {
            ys: &xs,
            xs: &los,
            out: &mut all,
        });
        dispatch(ExpLessOneKernel {
            ys: &xs,
            xs: &los,
            out: &mut less,
        });
        let (mut max_e, mut max_l) = (0.0_f64, 0.0_f64);
        for i in 0..n {
            let k = (xs[i] / core::f64::consts::LN_2).round_ties_even();
            let r = Dd::from_f64(xs[i])
                .add(Dd::from_f64(los[i]))
                .sub(Dd::LN2.mul(Dd::from_f64(k)));
            // exp(r) - 1
            let mut sum = Dd::ZERO;
            for j in (1..=26).rev() {
                sum = sum.add(Dd::ONE).mul(r).div(Dd::from_f64(f64::from(j)));
            }
            let up = Dd::from_f64(k.exp2());
            let scaled = up.mul(sum);
            max_e = max_e.max(ulp_err(all[i], up.add(scaled)));
            max_l = max_l.max(ulp_err(less[i], up.sub(Dd::ONE).add(scaled)));
        }
        println!(
            "[{:?}] exp_pair max ULP: exp={max_e:.4}, exp-1={max_l:.4}",
            active_isa()
        );
        assert!(
            max_e <= 1.0 && max_l <= 2.0,
            "exp_pair: {max_e:.4}, {max_l:.4}"
        );

        // 2. ArcRatio for ratios from 2^-60 to 2^60
        let xs: Vec<f64> = (0..n).map(|i| 1.0 + (i % 1024) as f64 / 1024.0).collect();
        let ys: Vec<f64> = (0..n)
            .map(|i| {
                let part = i as f64 / n as f64;
                xs[i]
                    * if i % 2 == 0 {
                        ((i % 121) as f64 - 60.0).exp2() * (1.0 + part)
                    } else {
                        4.0 * part
                    }
            })
            .collect();
        let (mut turns, mut rest) = (vec![0.0_f64; n], vec![0.0_f64; n]);
        dispatch(ArcRatioTurnsKernel {
            ys: &ys,
            xs: &xs,
            out: &mut turns,
        });
        dispatch(ArcRatioRestKernel {
            ys: &ys,
            xs: &xs,
            out: &mut rest,
        });
        let mut max_r = 0.0_f64;
        for i in 0..n {
            let y = Dd::from_f64(ys[i]).add(Dd::from_f64(ys[i] * LOW_PART));
            let x = Dd::from_f64(xs[i]);
            // tan(angle - k pi / 4)
            let u = match turns[i] {
                0.0 => y.div(x),
                1.0 => y.sub(x).div(y.add(x)),
                2.0 => x.div(y).neg(),
                k => panic!("{k} for {:e} and {:e}", ys[i], xs[i]),
            };
            assert!(u.0.abs() <= TAN_PI_8 * (1.0 + 1e-15), "{:e}", u.0);
            max_r = max_r.max(ulp_err(rest[i], dd_atan_deg_small(u).div(Dd::RAD2DEG)));
        }
        println!("[{:?}] ArcRatio max ULP: {max_r:.4}", active_isa());
        assert!(max_r <= 1.0, "ArcRatio: {max_r:.4}");
    }

    #[test]
    fn test_pow2i_and_cross_isa_identity_of_cubic_kernels() {
        let ks: Vec<f64> = (-1022..=1022).map(f64::from).collect();
        let n = ks.len();
        let xs: Vec<f64> = ks.iter().map(|k| (0.1 * k).exp2() * 1.37).collect();
        let bs: Vec<f64> = ks.iter().map(|k| 1.5 + k / 2048.0).collect();
        let run = |isa: CpuIsa| {
            let mut out = vec![vec![0.0_f64; n]; 5];
            let [up, down, root, inv, ln] = &mut out[..] else {
                unreachable!()
            };
            dispatch_isa(
                isa,
                Pow2iKernel {
                    xs: &ks,
                    sout: up,
                    cout: down,
                },
            );
            dispatch_isa(
                isa,
                CbrtPairKernel {
                    xs: &xs,
                    sout: root,
                    cout: inv,
                },
            );
            dispatch_isa(
                isa,
                HalfLnShiftKernel {
                    ys: &xs,
                    xs: &bs,
                    out: ln,
                },
            );
            out
        };
        let scalar = run(CpuIsa::Scalar);
        for (i, &k) in ks.iter().enumerate() {
            assert_eq!(scalar[0][i], k.exp2(), "2^{k}");
            assert_eq!(scalar[1][i], (-k).exp2(), "2^-{k}");
        }
        for isa in [CpuIsa::Neon, CpuIsa::Avx2Fma, CpuIsa::Avx512] {
            if host_supports(isa) {
                for (a, b) in run(isa).iter().flatten().zip(scalar.iter().flatten()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "{isa:?}: {a:e} and {b:e}");
                }
            }
        }
    }

    #[test]
    fn test_ulp_geodesic_simd_primitives() {
        let n = sweep_count();

        // 1. sincos_rad_small on [-0.10, 0.10]
        let sm_xs: Vec<f64> = (0..n)
            .map(|i| -0.10 + 0.20 * (i as f64) / ((n - 1) as f64))
            .collect();
        let mut sout = vec![0.0_f64; n];
        let mut cout = vec![0.0_f64; n];
        dispatch(SincosRadSmallKernel {
            xs: &sm_xs,
            sout: &mut sout,
            cout: &mut cout,
        });
        let mut max_ss = 0.0_f64;
        let mut max_sc = 0.0_f64;
        for i in 0..n {
            let (es, ec) = dd_sincos_small(Dd::from_f64(sm_xs[i]));
            max_ss = max_ss.max(ulp_err(sout[i], es));
            max_sc = max_sc.max(ulp_err(cout[i], ec));
        }
        println!(
            "[{:?}] sincos_rad_small max ULP: sin={max_ss:.4}, cos={max_sc:.4}",
            active_isa()
        );
        assert!(max_ss <= 0.55 && max_sc <= 0.55);

        // 2. sincos_rad_simd on [-100.0, 100.0] (covers |s12| up to 6e8 m!)
        let rad_xs: Vec<f64> = (0..n)
            .map(|i| -100.0 + 200.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        dispatch(SincosRadSimdKernel {
            xs: &rad_xs,
            sout: &mut sout,
            cout: &mut cout,
        });
        let mut max_rs = 0.0_f64;
        let mut max_rc = 0.0_f64;
        for i in 0..n {
            let q = (rad_xs[i] * FRAC_2_PI).round_ties_even();
            let qd = Dd::from_f64(q);
            let r = Dd::from_f64(rad_xs[i]).sub(qd.mul(Dd::PI_2));
            let (s0, c0) = dd_sincos_small(r);
            let qi = (q as i64).rem_euclid(4);
            let (es, ec) = match qi {
                0 => (s0, c0),
                1 => (c0, s0.neg()),
                2 => (s0.neg(), c0.neg()),
                _ => (c0.neg(), s0),
            };
            max_rs = max_rs.max(ulp_err(sout[i], es));
            max_rc = max_rc.max(ulp_err(cout[i], ec));
        }
        println!(
            "[{:?}] sincos_rad_simd max ULP: sin={max_rs:.4}, cos={max_rc:.4}",
            active_isa()
        );
        assert!(
            max_rs <= 0.56 && max_rc <= 0.56,
            "sincos_rad_simd ULP exceeded: sin={max_rs:.4}, cos={max_rc:.4}"
        );

        // 3. atan2d_simd and atan2_rad_simd across full circle + exact corners
        let mut ys = Vec::with_capacity(n);
        let mut xs = Vec::with_capacity(n);
        for i in 0..n {
            let ang = -core::f64::consts::PI
                + (2.0 * core::f64::consts::PI) * (i as f64) / ((n - 1) as f64);
            let rad = 1.0 + (i % 11) as f64 * 0.29;
            ys.push(rad * ang.sin());
            xs.push(rad * ang.cos());
        }
        let mut out_deg = vec![0.0_f64; n];
        let mut out_rad = vec![0.0_f64; n];
        dispatch(Atan2dKernel {
            ys: &ys,
            xs: &xs,
            out: &mut out_deg,
        });
        dispatch(Atan2RadKernel {
            ys: &ys,
            xs: &xs,
            out: &mut out_rad,
        });
        let mut max_a2d = 0.0_f64;
        let mut max_a2r = 0.0_f64;
        for i in 0..n {
            let ay = ys[i].abs();
            let ax = xs[i].abs();
            let swap = ay > ax;
            let (num, den) = if swap { (ax, ay) } else { (ay, ax) };
            let ang_d = dd_atan_deg_ratio(num, den);
            let pos_d = if swap {
                if xs[i] < 0.0 {
                    Dd::from_f64(90.0).add(ang_d)
                } else {
                    Dd::from_f64(90.0).sub(ang_d)
                }
            } else if xs[i] < 0.0 {
                Dd::from_f64(180.0).sub(ang_d)
            } else {
                ang_d
            };
            let exact_d = if ys[i] < 0.0 { pos_d.neg() } else { pos_d };
            let exact_r = exact_d.mul(Dd::DEG2RAD);
            max_a2d = max_a2d.max(ulp_err(out_deg[i], exact_d));
            max_a2r = max_a2r.max(ulp_err(out_rad[i], exact_r));
        }
        println!(
            "[{:?}] atan2d_simd max ULP: {max_a2d:.4}; atan2_rad_simd max ULP: {max_a2r:.4}",
            active_isa()
        );
        assert!(max_a2d <= 0.60, "atan2d_simd max={max_a2d:.4}");
        assert!(max_a2r <= 0.60, "atan2_rad_simd max={max_a2r:.4}");

        // Exact octant corners for atan2d_simd
        let cy = [0.0, 1.0, 1.0, 1.0, 0.0, -1.0, -1.0, -1.0];
        let cx = [1.0, 1.0, 0.0, -1.0, -1.0, -1.0, 0.0, 1.0];
        let exp_d: [f64; 8] = [0.0, 45.0, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0];
        let mut cd = [0.0_f64; 8];
        dispatch(Atan2dKernel {
            ys: &cy,
            xs: &cx,
            out: &mut cd,
        });
        for i in 0..8 {
            assert_eq!(cd[i].to_bits(), exp_d[i].to_bits(), "atan2d corner {i}");
        }

        // 4. atan2_rad_pair_simd, clenshaw_sin2_simd, and norm2_pair_simd parity
        struct HelperCheck;
        impl SimdKernel for HelperCheck {
            type Output = ();
            #[inline(always)]
            fn run<S: SimdF64>(self) {
                let lanes = S::LANES;
                let y1 = [0.3, -0.7, 0.8, -0.2, 0.5, -0.9, 0.1, -0.6];
                let x1 = [0.9, 0.4, -0.6, -0.8, 0.5, -0.1, 0.99, 0.8];
                let y2 = [0.6, 0.1, 0.9, 0.4, 0.2, 0.8, 0.5, 0.7];
                let x2 = [0.8, -0.95, 0.3, -0.7, 0.98, -0.6, 0.86, 0.71];
                let (a1, a2) = atan2_rad_pair_simd(
                    S::load_unaligned(&y1),
                    S::load_unaligned(&x1),
                    S::load_unaligned(&y2),
                    S::load_unaligned(&x2),
                );
                let mut o1 = [0.0_f64; 8];
                let mut o2 = [0.0_f64; 8];
                a1.store_unaligned(&mut o1);
                a2.store_unaligned(&mut o2);
                for j in 0..lanes {
                    assert!((o1[j] - y1[j].atan2(x1[j])).abs() < 1.0e-15);
                    assert!((o2[j] - y2[j].atan2(x2[j])).abs() < 1.0e-15);
                }

                // norm2_pair_simd
                let (nx1, ny1, nx2, ny2) = norm2_pair_simd(
                    S::load_unaligned(&x1),
                    S::load_unaligned(&y1),
                    S::load_unaligned(&x2),
                    S::load_unaligned(&y2),
                );
                let mut ox1 = [0.0_f64; 8];
                let mut oy1 = [0.0_f64; 8];
                let mut ox2 = [0.0_f64; 8];
                let mut oy2 = [0.0_f64; 8];
                nx1.store_unaligned(&mut ox1);
                ny1.store_unaligned(&mut oy1);
                nx2.store_unaligned(&mut ox2);
                ny2.store_unaligned(&mut oy2);
                for j in 0..lanes {
                    assert!((ox1[j] * ox1[j] + oy1[j] * oy1[j] - 1.0).abs() < 1.0e-15);
                    assert!((ox2[j] * ox2[j] + oy2[j] * oy2[j] - 1.0).abs() < 1.0e-15);
                }

                // clenshaw_sin2_simd vs direct sum_{k=1..=6} c[k-1] * sin(2*k*x)
                let angs: [f64; 8] = [0.1, 0.5, 1.1, 2.0, -0.7, 1.5, 2.8, -1.9];
                let coeffs = [1.0e-3, -2.0e-6, 3.0e-9, -4.0e-12, 5.0e-15, -6.0e-18];
                let sx: Vec<f64> = angs.iter().map(|a| a.sin()).collect();
                let cx_v: Vec<f64> = angs.iter().map(|a| a.cos()).collect();
                let sv = S::load_unaligned(&sx);
                let cv = S::load_unaligned(&cx_v);
                let ar = cv.sub(sv).mul(cv.add(sv));
                let ar2 = ar.add(ar);
                let sin2x = sv.add(sv).mul(cv);
                let c_splat = [
                    S::splat(coeffs[0]),
                    S::splat(coeffs[1]),
                    S::splat(coeffs[2]),
                    S::splat(coeffs[3]),
                    S::splat(coeffs[4]),
                    S::splat(coeffs[5]),
                ];
                let res = clenshaw_sin2_simd(sin2x, ar2, &c_splat);
                res.store_unaligned(&mut o1);
                for (j, &a) in angs.iter().enumerate().take(lanes) {
                    let mut exact = 0.0;
                    for (k, &ck) in coeffs.iter().enumerate() {
                        exact += ck * (2.0 * (k + 1) as f64 * a).sin();
                    }
                    assert!((o1[j] - exact).abs() < 1.0e-16);
                }
            }
        }
        dispatch(HelperCheck);
    }
}
