//! Karney (2013) order-6 geodesic series rational tables and `const fn` evaluators.
//!
//! Upstream provenance and license:
//! - Ported from GeographicLib v2.4 `src/Geodesic.cpp` / `src/geodesic.c` (MIT License,
//!   Copyright (c) 2008-2024 Charles Karney).
//! - Formulas published in C. F. F. Karney, "Algorithms for geodesics,"
//!   Journal of Geodesy 87(1), 43-55 (2013), DOI 10.1007/s00190-012-0578-z.
//! - Independently derived symbolically from first principles and verified bit-for-bit
//!   by `scripts/derive_coeffs.py --check`.

use crate::constants::WGS84_N;

/// Polynomial coefficients of `(1 - eps) * A1 - 1 - eps` in `eps^2, eps^4, eps^6`.
///
/// `A1m1f(eps) = (eps + eps^2*(1/4 + eps^2*(1/64 + eps^2*(1/256)))) / (1 - eps)`.
pub const A1M1_EXACT: [(i64, i64); 3] = [(1, 4), (1, 64), (1, 256)];

/// Polynomial coefficients of `(1 + eps) * A2 - 1 + eps` in `eps^2, eps^4, eps^6`.
///
/// `A2m1f(eps) = (-eps + eps^2*(-3/4 + eps^2*(-7/64 + eps^2*(-11/256)))) / (1 + eps)`.
pub const A2M1_EXACT: [(i64, i64); 3] = [(-3, 4), (-7, 64), (-11, 256)];

/// Distance series `C1[l-1]` for `l = 1..=6`, powers `eps^l, eps^(l+2), ...` up to `eps^6`.
pub const C1_EXACT: [&[(i64, i64)]; 6] = [
    &[(-1, 2), (3, 16), (-1, 32)],
    &[(-1, 16), (1, 32), (-9, 2048)],
    &[(-1, 48), (3, 256)],
    &[(-5, 512), (3, 512)],
    &[(-7, 1280)],
    &[(-7, 2048)],
];

/// Reverted distance series `C1p[l-1]` for `l = 1..=6`, powers `eps^l, eps^(l+2), ...` up to `eps^6`.
pub const C1P_EXACT: [&[(i64, i64)]; 6] = [
    &[(1, 2), (-9, 32), (205, 1536)],
    &[(5, 16), (-37, 96), (1335, 4096)],
    &[(29, 96), (-75, 128)],
    &[(539, 1536), (-2391, 2560)],
    &[(3467, 7680)],
    &[(38081, 61440)],
];

/// Reduced-length series `C2[l-1]` for `l = 1..=6`, powers `eps^l, eps^(l+2), ...` up to `eps^6`.
pub const C2_EXACT: [&[(i64, i64)]; 6] = [
    &[(1, 2), (1, 16), (1, 32)],
    &[(3, 16), (1, 32), (35, 2048)],
    &[(5, 48), (5, 256)],
    &[(35, 512), (7, 512)],
    &[(63, 1280)],
    &[(77, 2048)],
];

/// Longitude scale `A3[q]` for `q = 0..=5` (`eps^q`), polynomial in `n^0..n^(5-q)`.
pub const A3_EXACT: [&[(i64, i64)]; 6] = [
    &[(1, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)],
    &[(-1, 2), (1, 2), (0, 1), (0, 1), (0, 1)],
    &[(-1, 4), (-1, 8), (3, 8), (0, 1)],
    &[(-1, 16), (-3, 16), (-1, 16)],
    &[(-3, 64), (-1, 32)],
    &[(-3, 128)],
];

/// `A3`-factored longitude series `C3[l-1][q-l]` for `l = 1..=5`, `q = l..=5` (`eps^q`),
/// polynomial in `n^0..n^(5-q)`.
///
/// `I3(sigma) = A3 * (sigma + sum_{l=1..=5} C3[l] * sin(2 * l * sigma))`.
pub const C3_EXACT: [&[&[(i64, i64)]]; 5] = [
    &[
        &[(1, 4), (-1, 4), (0, 1), (0, 1), (0, 1)],
        &[(1, 8), (0, 1), (-1, 8), (0, 1)],
        &[(3, 64), (3, 64), (-1, 64)],
        &[(5, 128), (1, 64)],
        &[(3, 128)],
    ],
    &[
        &[(1, 16), (-3, 32), (1, 32), (0, 1)],
        &[(3, 64), (-1, 32), (-3, 64)],
        &[(3, 128), (1, 128)],
        &[(5, 256)],
    ],
    &[
        &[(5, 192), (-3, 64), (5, 192)],
        &[(3, 128), (-5, 192)],
        &[(7, 512)],
    ],
    &[&[(7, 512), (-7, 256)], &[(7, 512)]],
    &[&[(21, 2560)]],
];

/// Area series `C4[l][q-l]` for `l = 0..=5`, `q = l..=5` (`eps^q`), polynomial in `n^0..n^(5-q)`.
///
/// `I4(sigma) = sum_{l=0..=5} C4[l] * cos((2 * l + 1) * sigma)`.
pub const C4_EXACT: [&[&[(i64, i64)]]; 6] = [
    &[
        &[(2, 3), (-4, 15), (8, 105), (4, 315), (16, 3465), (20, 9009)],
        &[(-1, 5), (16, 35), (-32, 105), (16, 385), (64, 15015)],
        &[(-2, 105), (-32, 315), (1088, 3465), (-1184, 5005)],
        &[(11, 315), (-368, 3465), (-32, 6435)],
        &[(4, 1155), (1088, 45045)],
        &[(97, 15015)],
    ],
    &[
        &[(1, 45), (-16, 315), (32, 945), (-16, 3465), (-64, 135135)],
        &[(-2, 105), (64, 945), (-128, 1485), (1984, 45045)],
        &[(-1, 105), (16, 2079), (5792, 135135)],
        &[(4, 1155), (-2944, 135135)],
        &[(1, 9009)],
    ],
    &[
        &[(4, 525), (-32, 1575), (64, 3465), (-32, 5005)],
        &[(-8, 1575), (128, 5775), (-256, 6825)],
        &[(-8, 1925), (1856, 225225)],
        &[(8, 10725)],
    ],
    &[
        &[(8, 2205), (-256, 24255), (512, 45045)],
        &[(-16, 8085), (1024, 105105)],
        &[(-136, 63063)],
    ],
    &[&[(64, 31185), (-512, 81081)], &[(-128, 135135)]],
    &[&[(128, 99099)]],
];

/// Evaluate a rational polynomial `sum_{i=0..len} (num_i / den_i) * x^i` via Horner's rule.
#[inline]
pub const fn eval_poly_exact(coeffs: &[(i64, i64)], x: f64) -> f64 {
    let mut acc = 0.0;
    let mut i = coeffs.len();
    while i > 0 {
        i -= 1;
        let (num, den) = coeffs[i];
        acc = acc * x + (num as f64) / (den as f64);
    }
    acc
}

/// Evaluate a float64 polynomial `sum_{i=0..len} c[i] * x^i` via Horner's rule.
#[inline]
pub const fn horner_f64(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0;
    let mut i = coeffs.len();
    while i > 0 {
        i -= 1;
        acc = acc * x + coeffs[i];
    }
    acc
}

/// Evaluate `A1 - 1` as a function of `eps` (Karney 2013 Eq. 17).
#[inline(always)]
pub const fn a1m1f(eps: f64) -> f64 {
    let eps2 = eps * eps;
    let t = eps2 * eval_poly_exact(&A1M1_EXACT, eps2);
    (t + eps) / (1.0 - eps)
}

/// Evaluate `A2 - 1` as a function of `eps` (Karney 2013 Eq. 42).
#[inline(always)]
pub const fn a2m1f(eps: f64) -> f64 {
    let eps2 = eps * eps;
    let t = eps2 * eval_poly_exact(&A2M1_EXACT, eps2);
    (t - eps) / (1.0 + eps)
}

/// Evaluate `C1[1..=6]` (stored 0-based at `out[0..6]`) as a function of `eps` (Karney 2013 Eq. 18).
#[inline(always)]
pub const fn c1f(eps: f64) -> [f64; 6] {
    let eps2 = eps * eps;
    let mut d = eps;
    let mut out = [0.0; 6];
    let mut l = 0;
    while l < 6 {
        out[l] = d * eval_poly_exact(C1_EXACT[l], eps2);
        d *= eps;
        l += 1;
    }
    out
}

/// Evaluate `C1p[1..=6]` (stored 0-based at `out[0..6]`) as a function of `eps` (Karney 2013 Eq. 21).
#[inline(always)]
pub const fn c1pf(eps: f64) -> [f64; 6] {
    let eps2 = eps * eps;
    let mut d = eps;
    let mut out = [0.0; 6];
    let mut l = 0;
    while l < 6 {
        out[l] = d * eval_poly_exact(C1P_EXACT[l], eps2);
        d *= eps;
        l += 1;
    }
    out
}

/// Evaluate `C2[1..=6]` (stored 0-based at `out[0..6]`) as a function of `eps` (Karney 2013 Eq. 43).
#[inline(always)]
pub const fn c2f(eps: f64) -> [f64; 6] {
    let eps2 = eps * eps;
    let mut d = eps;
    let mut out = [0.0; 6];
    let mut l = 0;
    while l < 6 {
        out[l] = d * eval_poly_exact(C2_EXACT[l], eps2);
        d *= eps;
        l += 1;
    }
    out
}

/// Precompute ellipsoid-dependent `A3x[0..6]` polynomial coefficients in `eps` for third flattening `n`.
pub const fn compute_a3x(n: f64) -> [f64; 6] {
    let mut out = [0.0; 6];
    let mut q = 0;
    while q < 6 {
        out[q] = eval_poly_exact(A3_EXACT[q], n);
        q += 1;
    }
    out
}

/// Precompute ellipsoid-dependent `C3x[0..15]` triangular coefficients in `eps` for third flattening `n`.
///
/// Layout: `l = 1` (`0..5`), `l = 2` (`5..9`), `l = 3` (`9..12`), `l = 4` (`12..14`), `l = 5` (`14..15`).
pub const fn compute_c3x(n: f64) -> [f64; 15] {
    let mut out = [0.0; 15];
    let mut o = 0;
    let mut l = 0;
    while l < 5 {
        let row = C3_EXACT[l];
        let mut j = 0;
        while j < row.len() {
            out[o] = eval_poly_exact(row[j], n);
            o += 1;
            j += 1;
        }
        l += 1;
    }
    out
}

/// Precompute ellipsoid-dependent `C4x[0..21]` triangular coefficients in `eps` for third flattening `n`.
///
/// Layout: `l = 0` (`0..6`), `l = 1` (`6..11`), `l = 2` (`11..15`), `l = 3` (`15..18`),
/// `l = 4` (`18..20`), `l = 5` (`20..21`).
pub const fn compute_c4x(n: f64) -> [f64; 21] {
    let mut out = [0.0; 21];
    let mut o = 0;
    let mut l = 0;
    while l < 6 {
        let row = C4_EXACT[l];
        let mut j = 0;
        while j < row.len() {
            out[o] = eval_poly_exact(row[j], n);
            o += 1;
            j += 1;
        }
        l += 1;
    }
    out
}

/// Evaluate `A3(eps)` from precomputed ellipsoid `a3x` table.
#[inline(always)]
pub const fn a3f(a3x: &[f64; 6], eps: f64) -> f64 {
    horner_f64(a3x, eps)
}

/// Evaluate `C3[1..=5]` (stored 0-based at `out[0..5]`) from precomputed `c3x` table.
#[inline(always)]
pub const fn c3f(c3x: &[f64; 15], eps: f64) -> [f64; 5] {
    let e2 = eps * eps;
    let e3 = e2 * eps;
    let e4 = e2 * e2;
    let e5 = e4 * eps;
    [
        eps * ((((c3x[4] * eps + c3x[3]) * eps + c3x[2]) * eps + c3x[1]) * eps + c3x[0]),
        e2 * (((c3x[8] * eps + c3x[7]) * eps + c3x[6]) * eps + c3x[5]),
        e3 * ((c3x[11] * eps + c3x[10]) * eps + c3x[9]),
        e4 * (c3x[13] * eps + c3x[12]),
        e5 * c3x[14],
    ]
}

/// Evaluate `C4[0..=5]` from precomputed `c4x` table.
#[inline(always)]
pub const fn c4f(c4x: &[f64; 21], eps: f64) -> [f64; 6] {
    let e2 = eps * eps;
    let e3 = e2 * eps;
    let e4 = e2 * e2;
    let e5 = e4 * eps;
    [
        (((((c4x[5] * eps + c4x[4]) * eps + c4x[3]) * eps + c4x[2]) * eps + c4x[1]) * eps + c4x[0]),
        eps * ((((c4x[10] * eps + c4x[9]) * eps + c4x[8]) * eps + c4x[7]) * eps + c4x[6]),
        e2 * (((c4x[14] * eps + c4x[13]) * eps + c4x[12]) * eps + c4x[11]),
        e3 * ((c4x[17] * eps + c4x[16]) * eps + c4x[15]),
        e4 * (c4x[19] * eps + c4x[18]),
        e5 * c4x[20],
    ]
}

/// Precomputed WGS84 `A3x` coefficients.
pub const WGS84_A3X: [f64; 6] = compute_a3x(WGS84_N);
/// Precomputed WGS84 `C3x` coefficients.
pub const WGS84_C3X: [f64; 15] = compute_c3x(WGS84_N);
/// Precomputed WGS84 `C4x` coefficients.
pub const WGS84_C4X: [f64; 21] = compute_c4x(WGS84_N);
