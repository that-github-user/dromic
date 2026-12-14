//! WGS84 ellipsoid constants and 6th-order auxiliary latitude series tables.
//!
//! Upstream provenance and license:
//! - Ported from GeographicLib v2.4 `src/AuxLatitude.cpp` (MIT License,
//!   Copyright (c) 2008-2024 Charles Karney).
//! - Formulas and rational tables published in C. F. F. Karney, "On auxiliary
//!   latitudes," Survey Review 56(395), 165-180 (2024), Appendix A
//!   (arXiv:2212.05818).
//! - Independently verified symbolically by `scripts/derive_coeffs.py --check`.
//!
//! # Example
//!
//! ```
//! use dromic_core::constants::{WGS84_A, WGS84_B, WGS84_N, WGS84_RQ, compute_rq};
//!
//! assert_eq!(WGS84_A, 6_378_137.0);
//! assert!(WGS84_B < WGS84_A);
//! assert!((compute_rq(WGS84_A, WGS84_N) - WGS84_RQ).abs() < 1e-12);
//! ```

use core::f64::consts::PI;

/// Radians per degree (`pi / 180`).
pub const DEG2RAD: f64 = PI / 180.0;
/// Degrees per radian (`180 / pi`).
pub const RAD2DEG: f64 = 180.0 / PI;
/// Tolerance (~8.88e-16 rad, ~5.65 nanometers on Earth) separating exact pole landing from overshoot.
pub const POLE_EPS: f64 = 4.0 * f64::EPSILON;
/// Maximum supported flattening magnitude `|f| <= 1/100` for O(n^6) nanometer accuracy.
pub const F_MAX: f64 = 0.01;

/// WGS84 equatorial semi-major axis in meters.
pub const WGS84_A: f64 = 6_378_137.0;
/// WGS84 inverse flattening `1 / f`.
pub const WGS84_INV_F: f64 = 298.257_223_563;
/// WGS84 flattening `f`.
pub const WGS84_F: f64 = 1.0 / WGS84_INV_F;
/// WGS84 polar semi-minor axis `b = a * (1 - f)` in meters.
pub const WGS84_B: f64 = WGS84_A * (1.0 - WGS84_F);
/// WGS84 first eccentricity squared `e^2 = f * (2 - f)`.
pub const WGS84_E2: f64 = WGS84_F * (2.0 - WGS84_F);
/// WGS84 `1 - e^2 = (1 - f)^2`.
pub const WGS84_ONE_M_E2: f64 = 1.0 - WGS84_E2;
/// WGS84 third flattening `n = f / (2 - f)`.
pub const WGS84_N: f64 = WGS84_F / (2.0 - WGS84_F);

/// Exact rational coefficients of `R_q / (a / (1 + n))` up to `O(n^6)`.
/// Karney (2024a) Eq. (24) / Bessel (1825).
pub const RQ_POLY_EXACT: [(i64, i64); 7] =
    [(1, 1), (0, 1), (1, 4), (0, 1), (1, 64), (0, 1), (1, 256)];

/// Compute rectifying radius `R_q = QuarterMeridian / (pi / 2)` in meters.
#[inline]
pub const fn compute_rq(a: f64, n: f64) -> f64 {
    let n2 = n * n;
    let n4 = n2 * n2;
    let n6 = n4 * n2;
    let n8 = n4 * n4;
    (a / (1.0 + n))
        * (1.0 + n2 * (1.0 / 4.0) + n4 * (1.0 / 64.0) + n6 * (1.0 / 256.0) + n8 * (25.0 / 16_384.0))
}

/// WGS84 rectifying radius `R_q = QuarterMeridian / (pi / 2)` in meters.
pub const WGS84_RQ: f64 = compute_rq(WGS84_A, WGS84_N);

/// Geodetic -> Conformal: `chi - phi = sum_{k=1..6} C_CHI_PHI[k-1] * sin(2*k*phi)`.
pub const C_CHI_PHI_EXACT: [&[(i64, i64)]; 6] = [
    &[(-2, 1), (2, 3), (4, 3), (-82, 45), (32, 45), (4642, 4725)],
    &[(5, 3), (-16, 15), (-13, 9), (904, 315), (-1522, 945)],
    &[(-26, 15), (34, 21), (8, 5), (-12686, 2835)],
    &[(1237, 630), (-12, 5), (-24832, 14175)],
    &[(-734, 315), (109598, 31185)],
    &[(444337, 155925)],
];

/// Conformal -> Geodetic: `phi - chi = sum_{k=1..6} C_PHI_CHI[k-1] * sin(2*k*chi)`.
pub const C_PHI_CHI_EXACT: [&[(i64, i64)]; 6] = [
    &[(2, 1), (-2, 3), (-2, 1), (116, 45), (26, 45), (-2854, 675)],
    &[(7, 3), (-8, 5), (-227, 45), (2704, 315), (2323, 945)],
    &[(56, 15), (-136, 35), (-1262, 105), (73814, 2835)],
    &[(4279, 630), (-332, 35), (-399572, 14175)],
    &[(4174, 315), (-144838, 6237)],
    &[(601676, 22275)],
];

/// Geodetic -> Rectifying: `mu - phi = sum_{k=1..6} C_MU_PHI[k-1] * sin(2*k*phi)`.
pub const C_MU_PHI_EXACT: [&[(i64, i64)]; 6] = [
    &[(-3, 2), (0, 1), (9, 16), (0, 1), (-3, 32), (0, 1)],
    &[(15, 16), (0, 1), (-15, 32), (0, 1), (135, 2048)],
    &[(-35, 48), (0, 1), (105, 256), (0, 1)],
    &[(315, 512), (0, 1), (-189, 512)],
    &[(-693, 1280), (0, 1)],
    &[(1001, 2048)],
];

/// Rectifying -> Geodetic: `phi - mu = sum_{k=1..6} C_PHI_MU[k-1] * sin(2*k*mu)`.
pub const C_PHI_MU_EXACT: [&[(i64, i64)]; 6] = [
    &[(3, 2), (0, 1), (-27, 32), (0, 1), (269, 512), (0, 1)],
    &[(21, 16), (0, 1), (-55, 32), (0, 1), (6759, 4096)],
    &[(151, 96), (0, 1), (-417, 128), (0, 1)],
    &[(1097, 512), (0, 1), (-15543, 2560)],
    &[(8011, 2560), (0, 1)],
    &[(293393, 61440)],
];

/// Conformal -> Rectifying (Krueger alpha): `mu - chi = sum_{k=1..6} C_MU_CHI[k-1] * sin(2*k*chi)`.
pub const C_MU_CHI_EXACT: [&[(i64, i64)]; 6] = [
    &[
        (1, 2),
        (-2, 3),
        (5, 16),
        (41, 180),
        (-127, 288),
        (7891, 37800),
    ],
    &[
        (13, 48),
        (-3, 5),
        (557, 1440),
        (281, 630),
        (-1983433, 1935360),
    ],
    &[(61, 240), (-103, 140), (15061, 26880), (167603, 181440)],
    &[(49561, 161280), (-179, 168), (6601661, 7257600)],
    &[(34729, 80640), (-3418889, 1995840)],
    &[(212378941, 319334400)],
];

/// Rectifying -> Conformal (Krueger -beta): `chi - mu = sum_{k=1..6} C_CHI_MU[k-1] * sin(2*k*mu)`.
pub const C_CHI_MU_EXACT: [&[(i64, i64)]; 6] = [
    &[
        (-1, 2),
        (2, 3),
        (-37, 96),
        (1, 360),
        (81, 512),
        (-96199, 604800),
    ],
    &[
        (-1, 48),
        (-1, 15),
        (437, 1440),
        (-46, 105),
        (1118711, 3870720),
    ],
    &[(-17, 480), (37, 840), (209, 4480), (-5569, 90720)],
    &[(-4397, 161280), (11, 504), (830251, 7257600)],
    &[(-4583, 161280), (108847, 3991680)],
    &[(-20648693, 638668800)],
];

/// Evaluate an exact rational coefficient triangle at third flattening `n` via Horner's rule.
///
/// Mirrors `dromic._constants._eval_horner_n` identically.
#[inline]
pub const fn eval_horner_n(table: &[&[(i64, i64)]; 6], n: f64) -> [f64; 6] {
    let mut result = [0.0; 6];
    let n2 = n * n;
    let n3 = n2 * n;
    let n4 = n2 * n2;
    let n5 = n4 * n;
    let n6 = n4 * n2;
    let pows = [n, n2, n3, n4, n5, n6];

    let mut k = 0;
    while k < 6 {
        let row = table[k];
        let mut acc = 0.0;
        let mut j = row.len();
        while j > 0 {
            j -= 1;
            let (num, den) = row[j];
            acc = acc * n + (num as f64) / (den as f64);
        }
        result[k] = acc * pows[k];
        k += 1;
    }
    result
}

/// WGS84 Geodetic -> Conformal Fourier coefficients.
pub const C_CHI_PHI: [f64; 6] = eval_horner_n(&C_CHI_PHI_EXACT, WGS84_N);
/// WGS84 Conformal -> Geodetic Fourier coefficients.
pub const C_PHI_CHI: [f64; 6] = eval_horner_n(&C_PHI_CHI_EXACT, WGS84_N);
/// WGS84 Geodetic -> Rectifying Fourier coefficients.
pub const C_MU_PHI: [f64; 6] = eval_horner_n(&C_MU_PHI_EXACT, WGS84_N);
/// WGS84 Rectifying -> Geodetic Fourier coefficients.
pub const C_PHI_MU: [f64; 6] = eval_horner_n(&C_PHI_MU_EXACT, WGS84_N);
/// WGS84 Conformal -> Rectifying Fourier coefficients.
pub const C_MU_CHI: [f64; 6] = eval_horner_n(&C_MU_CHI_EXACT, WGS84_N);
/// WGS84 Rectifying -> Conformal Fourier coefficients.
pub const C_CHI_MU: [f64; 6] = eval_horner_n(&C_CHI_MU_EXACT, WGS84_N);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgs84_derived_constants() {
        assert_eq!(WGS84_A, 6_378_137.0);
        assert!((WGS84_B - 6_356_752.314_245_179).abs() < 1e-9);
        assert!((WGS84_E2 - 0.006_694_379_990_141_316_5).abs() < 1e-18);
        assert!((WGS84_RQ - 6_367_449.145_823_415).abs() < 1e-9);
        // Quarter meridian = pi/2 * R_q ~= 10_001_965.729_312_723 m
        let qm = 0.5 * PI * WGS84_RQ;
        assert!((qm - 10_001_965.729_312_723).abs() < 1e-8);
    }

    #[test]
    fn wgs84_horner_tables_well_behaved() {
        // C_MU_PHI[0] ~= -3/2 * n
        assert!((C_MU_PHI[0] + 1.5 * WGS84_N).abs() < 1e-8);
        // C_CHI_PHI[0] ~= -2 * n
        assert!((C_CHI_PHI[0] + 2.0 * WGS84_N).abs() < 1e-5);
        // Series terms decay monotonically in magnitude for WGS84
        for tbl in [C_CHI_PHI, C_PHI_CHI, C_MU_PHI, C_PHI_MU, C_MU_CHI, C_CHI_MU] {
            for k in 1..6 {
                assert!(tbl[k].abs() < tbl[k - 1].abs());
            }
        }
    }
}
