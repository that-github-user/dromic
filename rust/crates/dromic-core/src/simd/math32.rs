//! Elementary functions in single precision.
//!
//! Their errors are a few units in the last place. This is sufficient to find a crossing and to know
//! whether others can compete with it, and nothing else depends on them.

use core::f32::consts::{FRAC_2_PI, FRAC_PI_2, LN_2, LOG2_E, PI};

use super::single::SimdF32;

/// `atan(x) / x` for `|x| <= 1`, a polynomial in `x^2`.
const ATAN: [f32; 8] = [
    9.999_999_4e-1,
    -3.333_209_5e-1,
    1.997_137_5e-1,
    -1.402_942e-1,
    9.942_759_6e-2,
    -5.990_471_7e-2,
    2.455_712_7e-2,
    -4.780_456e-3,
];
/// `ln(1 + u) / u` for `-1/4 <= u <= 1/2`.
const LN: [f32; 8] = [
    1.000_000_1,
    -5.000_025_6e-1,
    3.333_018_4e-1,
    -2.497_450_6e-1,
    2.009_260_2e-1,
    -1.738_714e-1,
    1.429_005_9e-1,
    -6.826_702e-2,
];
/// `cosh(r)` and `sinh(r) / r` for `|r| <= ln(2) / 2`, polynomials in `r^2`.
const COSH: [f32; 3] = [1.000_000_1, 4.999_886_8e-1, 4.191_755e-2];
const SINH: [f32; 3] = [1.0, 1.666_650_5e-1, 8.369_153e-3];
/// `(sin(r) / r - 1) / r^2` and `(cos(r) - 1 + r^2 / 2) / r^4` for `|r| <= pi / 4`, polynomials in
/// `r^2`.
const SIN: [f32; 4] = [
    -1.666_666_6e-1,
    8.333_331e-3,
    -1.984_087_4e-4,
    2.752_556_2e-6,
];
const COS: [f32; 4] = [
    4.166_663_8e-2,
    -1.388_839_7e-3,
    2.476_049_5e-5,
    -2.605_161_5e-7,
];
/// `ln((1 + v) / (1 - v)) / v` for `|v| <= 0.3`, a polynomial in `v^2`.
const LN_RATIO: [f32; 5] = [2.0, 6.666_67e-1, 3.999_061_6e-1, 2.923_684_7e-1, 2.2e-1];
/// `pi / 2` minus its value in single precision.
const FRAC_PI_2_REST: f32 = -4.371_139e-8;

/// A polynomial of degree 7.
#[inline(always)]
fn polynomial<F: SimdF32>(x: F, c: &[f32; 8]) -> F {
    let x2 = x * x;
    let x4 = x2 * x2;
    let a = x.fma(F::splat(c[1]), F::splat(c[0]));
    let b = x.fma(F::splat(c[3]), F::splat(c[2]));
    let d = x.fma(F::splat(c[5]), F::splat(c[4]));
    let e = x.fma(F::splat(c[7]), F::splat(c[6]));
    x4.fma(x2.fma(e, d), x2.fma(b, a))
}

/// The arctangent for `|x| <= 1`.
#[inline(always)]
pub(crate) fn atan_unit<F: SimdF32>(x: F) -> F {
    // Smaller squares change no digit, but their powers would be denormal numbers, which take long
    x * polynomial((x * x).max(F::splat(1e-9)), &ATAN)
}

/// The angle from the `x` axis to `(x, y)` with `x >= 0` and `y >= 0`.
#[inline(always)]
pub(crate) fn angle<F: SimdF32>(y: F, x: F) -> F {
    let steep = y.cmp_gt(x);
    let r = atan_unit(y.min(x) / y.max(x));
    F::select(steep, F::splat(FRAC_PI_2) - r, r)
}

/// The same with `y` of any sign.
#[inline(always)]
pub(crate) fn angle_right<F: SimdF32>(y: F, x: F) -> F {
    angle(y.abs(), x).copysign(y)
}

/// The same with `x` of any sign.
#[inline(always)]
pub(crate) fn angle_up<F: SimdF32>(y: F, x: F) -> F {
    let r = angle(y, x.abs());
    F::select(x.cmp_lt(F::splat(0.0)), F::splat(PI) - r, r)
}

/// The natural logarithm of a positive normal number.
#[inline(always)]
pub(crate) fn ln<F: SimdF32>(x: F) -> F {
    let (k, m) = x.split();
    let u = m - F::splat(1.0);
    k.fma(F::splat(LN_2), u * polynomial(u, &LN))
}

/// `e^x` and `e^-x` for `|x| <= 87`.
#[inline(always)]
pub(crate) fn exp_pair<F: SimdF32>(x: F) -> (F, F) {
    let n = (x * F::splat(LOG2_E)).round();
    let r = n.fnmadd(F::splat(LN_2), x);
    let y = r * r;
    let c = y
        .fma(F::splat(COSH[2]), F::splat(COSH[1]))
        .fma(y, F::splat(COSH[0]));
    let s = y
        .fma(F::splat(SINH[2]), F::splat(SINH[1]))
        .fma(y, F::splat(SINH[0]));
    let s = r * s;
    ((c + s) * n.pow2i(), (c - s) * (-n).pow2i())
}

/// `sinh(x)` and `e^x` for `|x| <= 87`, with a small relative error next to 0.
#[inline(always)]
pub(crate) fn sinh_exp<F: SimdF32>(x: F) -> (F, F) {
    let (up, down) = exp_pair(x);
    let y = x * x;
    let s = y
        .fma(F::splat(SINH[2]), F::splat(SINH[1]))
        .fma(y, F::splat(SINH[0]));
    let small = x.abs().cmp_lt(F::splat(0.34));
    (F::select(small, x * s, F::splat(0.5) * (up - down)), up)
}

/// Sine and cosine for `|x| <= 10`.
#[inline(always)]
pub(crate) fn sincos<F: SimdF32>(x: F) -> (F, F) {
    let q = (x * F::splat(FRAC_2_PI)).round();
    let r = q.fnmadd(F::splat(FRAC_PI_2), x);
    let r = q.fnmadd(F::splat(FRAC_PI_2_REST), r);
    let y = r * r;
    let s = y
        .fma(F::splat(SIN[3]), F::splat(SIN[2]))
        .fma(y, F::splat(SIN[1]))
        .fma(y, F::splat(SIN[0]));
    let s = (r * y).fma(s, r);
    let c = y
        .fma(F::splat(COS[3]), F::splat(COS[2]))
        .fma(y, F::splat(COS[1]))
        .fma(y, F::splat(COS[0]));
    let c = (y * y).fma(c, F::splat(0.5).fnmadd(y, F::splat(1.0)));
    let (odd, sine, cosine) = q.quarter_turns();
    (
        F::select(odd, c, s).flip(sine),
        F::select(odd, s, c).flip(cosine),
    )
}

/// `ln((1 + v) / (1 - v))` for `|v| < 1`, with a small relative error next to 0.
#[inline(always)]
pub(crate) fn ln_ratio<F: SimdF32>(v: F) -> F {
    let y = v * v;
    let r = y
        .fma(F::splat(LN_RATIO[4]), F::splat(LN_RATIO[3]))
        .fma(y, F::splat(LN_RATIO[2]))
        .fma(y, F::splat(LN_RATIO[1]))
        .fma(y, F::splat(LN_RATIO[0]));
    let r = v * r;
    let large = v.abs().cmp_gt(F::splat(0.3));
    if !F::any(large) {
        return r;
    }
    let one = F::splat(1.0);
    let other = ln((one + v.abs()) / (one - v.abs()));
    F::select(large, other.copysign(v), r)
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::simd::CpuIsa;
    use crate::simd::single::{MixedKernel, SimdMixed, WIDEST_SINGLE, dispatch_mixed_isa};

    const ISAS: [CpuIsa; 4] = [
        CpuIsa::Scalar,
        CpuIsa::Neon,
        CpuIsa::Avx2Fma,
        CpuIsa::Avx512,
    ];

    /// Numbers of all sizes, zeros, infinities and `NaN`.
    fn numbers(count: usize, seed: u32) -> Vec<f32> {
        let special = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            1.5,
            2.5,
            -2.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
            f32::MAX,
            8_388_607.5,
            -8_388_607.5,
            1e-40,
        ];
        let mut state = seed;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        (0..count)
            .map(|i| match i % 4 {
                0 => special[next() as usize % special.len()],
                1 => (next() as f32 / u32::MAX as f32 - 0.5) * 8.0,
                2 => (next() as f32 / u32::MAX as f32 - 0.5) * 1e-3,
                _ => f32::from_bits(next()),
            })
            // Arithmetic never returns the kind of `NaN` that signals
            .map(|x| if x.is_nan() { f32::NAN } else { x })
            .collect()
    }

    /// One bit pattern for all kinds of `NaN`.
    fn bits(x: f32) -> u32 {
        if x.is_nan() { f32::NAN } else { x }.to_bits()
    }

    /// All operations of the vectors, one after the other.
    struct Operations<'a>([&'a [f32]; 3], &'a mut Vec<Vec<u32>>);

    impl MixedKernel for Operations<'_> {
        type Output = ();

        #[inline(always)]
        fn run<S: SimdMixed>(self) {
            type V<S> = <S as SimdMixed>::Single;
            let lanes = <V<S>>::LANES;
            let Self([x, y, z], out) = self;
            let mut at = 0;
            while at < x.len() {
                let (a, b, c) = (
                    <V<S>>::load(&x[at..]),
                    <V<S>>::load(&y[at..]),
                    <V<S>>::load(&z[at..]),
                );
                let masks = [
                    a.cmp_eq(b),
                    a.cmp_lt(b),
                    a.cmp_le(b),
                    a.cmp_gt(b),
                    a.cmp_ge(b),
                    <V<S>>::and(a.cmp_lt(b), b.cmp_lt(c)),
                    <V<S>>::or(a.cmp_lt(b), b.cmp_lt(c)),
                    <V<S>>::xor(a.cmp_lt(b), b.cmp_lt(c)),
                    <V<S>>::not(a.cmp_lt(b)),
                ];
                let integer = a.abs().min(<V<S>>::splat(1e6)).copysign(a).round();
                let (odd, sine, cosine) = integer.quarter_turns();
                let (k, m) = a.abs().max(<V<S>>::splat(f32::MIN_POSITIVE)).split();
                let exponent = integer.min(<V<S>>::splat(127.0)).max(<V<S>>::splat(-126.0));
                let values = [
                    a + b,
                    a - b,
                    a * b,
                    a / b,
                    -a,
                    a.abs(),
                    a.abs().sqrt(),
                    a.fma(b, c),
                    a.fnmadd(b, c),
                    a.fmsub(b, c),
                    a.min(b),
                    a.max(b),
                    a.round(),
                    a.floor(),
                    a.ceil(),
                    a.sign(),
                    a.flip(b.sign()),
                    a.copysign(b),
                    <V<S>>::select(a.cmp_lt(b), a, c),
                    <V<S>>::select(odd, a, c),
                    sine,
                    cosine,
                    k,
                    m,
                    exponent.pow2i(),
                ];
                let mut row = [0.0; WIDEST_SINGLE];
                for (i, value) in values.into_iter().enumerate() {
                    value.store(&mut row);
                    out[i].extend(row[..lanes].iter().map(|&x| bits(x)));
                }
                for (i, mask) in masks.into_iter().enumerate() {
                    let found = <V<S>>::bitmask(mask);
                    assert_eq!(<V<S>>::any(mask), found != 0);
                    out[values.len() + i].extend((0..lanes).map(|lane| found >> lane & 1));
                }

                // The two halves in double precision, and back
                let mut wide = [S::splat(0.0); 2];
                for (half, to) in wide.iter_mut().enumerate().take(S::HALVES) {
                    *to = S::widen(a, half);
                    let mut row = [0.0; 8];
                    to.store_unaligned(&mut row);
                    let mask = S::bitmask(S::widen_mask(masks[1], half));
                    for (lane, value) in row[..S::LANES].iter().enumerate() {
                        let i = at + half * S::LANES + lane;
                        assert_eq!(bits(*value as f32), bits(x[i]));
                        assert_eq!(mask >> lane & 1 == 1, x[i] < y[i]);
                    }
                }
                S::narrow(wide).store(&mut row);
                for (lane, value) in row[..lanes].iter().enumerate() {
                    assert_eq!(bits(*value), bits(x[at + lane]));
                }

                // Lanes of two vectors in any order, and the lanes of a mask side by side
                let places: [u32; WIDEST_SINGLE] =
                    core::array::from_fn(|i| ((at + 7 * i + i * i) % (2 * lanes)) as u32);
                <V<S>>::pick([a, b], <V<S>>::index(&places)).store(&mut row);
                for lane in 0..lanes {
                    let place = places[lane] as usize;
                    let from = if place < lanes { x } else { y };
                    assert_eq!(bits(row[lane]), bits(from[at + place % lanes]));
                }
                a.pack(masks[1], &mut row);
                let wanted = (at..at + lanes).filter(|&i| x[i] < y[i]);
                for (value, i) in row.iter().zip(wanted) {
                    assert_eq!(bits(*value), bits(x[i]));
                }
                at += lanes;
            }
        }
    }

    #[test]
    fn all_instruction_sets_agree() {
        let count = 16 * if cfg!(miri) { 8 } else { 4096 };
        let lists = [1, 2, 3].map(|seed| numbers(count, 0x9E37_79B9_u32.wrapping_mul(seed)));
        let run = |isa| {
            let mut out = std::vec![Vec::new(); 34];
            let columns = lists.each_ref().map(|list| &list[..]);
            dispatch_mixed_isa(isa, Operations(columns, &mut out));
            out
        };
        let one_by_one = run(CpuIsa::Scalar);
        for isa in ISAS {
            for (i, (a, b)) in one_by_one.iter().zip(run(isa)).enumerate() {
                if let Some(place) = a.iter().zip(&b).position(|(a, b)| a != b) {
                    let input = lists.each_ref().map(|list| list[place]);
                    let (a, b, name) = (a[place], b[place], isa.as_str());
                    panic!("operation {i} of {input:?} with {name}: {b:#x} instead of {a:#x}");
                }
            }
        }
    }

    /// Function `which` of all numbers.
    struct Functions<'a>(usize, &'a [f32], &'a mut [f32]);

    impl MixedKernel for Functions<'_> {
        type Output = ();

        #[inline(always)]
        fn run<S: SimdMixed>(self) {
            type V<S> = <S as SimdMixed>::Single;
            let mut at = 0;
            while at < self.1.len() {
                let x = <V<S>>::load(&self.1[at..]);
                let one = <V<S>>::splat(1.0);
                let y = match self.0 {
                    0 => atan_unit(x),
                    1 => angle(x.abs(), one),
                    2 => angle_right(x, one),
                    3 => angle_up(one, x),
                    4 => ln(x.abs()),
                    5 => exp_pair(x).0,
                    6 => exp_pair(x).1,
                    7 => sincos(x).0,
                    8 => sincos(x).1,
                    _ => ln_ratio(x),
                };
                y.store(&mut self.2[at..]);
                at += <V<S>>::LANES;
            }
        }
    }

    #[test]
    fn functions_have_small_errors() {
        // Largest argument, the function, and the error relative to max(|result|, floor)
        type Case = (f32, fn(f64) -> f64, f64, f64);
        let cases: [Case; 10] = [
            (1.0, f64::atan, 0.0, 3e-7),
            (50.0, |x| x.abs().atan(), 0.0, 3e-7),
            (50.0, f64::atan, 0.0, 3e-7),
            (50.0, |x| 1.0_f64.atan2(x), 0.0, 3e-7),
            (50.0, |x| x.abs().ln(), 1.0, 3e-7),
            (60.0, f64::exp, 0.0, 6e-6),
            (60.0, |x| (-x).exp(), 0.0, 6e-6),
            (10.0, f64::sin, 1.0, 1.5e-7),
            (10.0, f64::cos, 1.0, 1.5e-7),
            (0.99, |x| 2.0 * x.atanh(), 0.0, 1.5e-6),
        ];
        let count = 16 * if cfg!(miri) { 4 } else { 8192 };
        for (which, (limit, exact, floor, error)) in cases.into_iter().enumerate() {
            let x: Vec<f32> = (0..count)
                .map(|i| limit * ((i as f32 + 0.37) / count as f32 * 2.0 - 1.0))
                .collect();
            let mut one_by_one = std::vec![0.0; count];
            dispatch_mixed_isa(CpuIsa::Scalar, Functions(which, &x, &mut one_by_one));
            let mut worst = 0.0_f64;
            for (&x, &y) in x.iter().zip(&one_by_one) {
                let wanted = exact(f64::from(x));
                worst = worst.max((f64::from(y) - wanted).abs() / wanted.abs().max(floor));
            }
            assert!(worst < error, "function {which}: {worst:e}");
            for isa in ISAS {
                let mut y = std::vec![0.0; count];
                dispatch_mixed_isa(isa, Functions(which, &x, &mut y));
                let same = y.iter().zip(&one_by_one).all(|(a, b)| bits(*a) == bits(*b));
                assert!(same, "function {which} with {}", isa.as_str());
            }
        }
    }
}
