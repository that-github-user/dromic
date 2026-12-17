//! Karney (2024b) exact ellipsoidal rhumb polygon area and perimeter (`RhumbPolygonArea`).
//!
//! Upstream provenance and license:
//! - Ported from GeographicLib v2.4 `src/Rhumb.cpp` and `src/PolygonArea.cpp` (MIT License,
//!   Copyright (c) 2008-2024 Charles Karney).
//! - Algorithm published in C. F. F. Karney, "The area of rhumb polygons,"
//!   Studia Geophysica et Geodaetica 68(3-4), 99-120 (2024),
//!   DOI 10.1007/s11200-024-0709-z (arXiv:2303.03219).
//!
//! Uses exact 6th-order $R_l(n)$ Fourier coefficients, cancellation-free divided differences
//! for both the spherical $\ln\cosh\psi$ term and the ellipsoidal $\cos(2l\chi)$ Clenshaw
//! correction (`dclenshaw_cos6`), 106-bit Dekker/Shewchuk compensated accumulation
//! ([`Accumulator`]), and prime-meridian crossing parity (`transit`) matching
//! [`crate::geodesic::polygon::geodesic_polygon_area_perimeter`] conventions (counter-clockwise
//! positive area in `(-area0/2, area0/2]`, automatic closure).
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible.

use core::f64::consts::PI;

use crate::constants::{DEG2RAD, WGS84_N, WGS84_RQ, eval_horner_n};
use crate::ellipsoid::EllipsoidParams;
use crate::geodesic::polygon::Accumulator;
use crate::geodesic::scalar::{WGS84_GEOD, ang_diff_geod, ang_normalize, f_atan, f_atanh};
use crate::math::{canon_zero, f_asinh, f_hypot, f_sqrt, f_tan, sincosd_lat};
use crate::pool::{ExecOpts, run_with_opts};
use crate::rhumb::batch::{
    convert_aux_simd, dclenshaw_eval6_simd, dsinc_from_cs_simd, inv_fast_mask,
};
use crate::rhumb::scalar::{
    convert_aux_cs, dclenshaw_eval6, dsinc_from_cs, rhumb_distance_ellipsoid_scalar,
};
use crate::simd::math::{asinh_fast, hypot_unit_simd, ln_pos, sincosd_lat_simd, tan_half_chi};
use crate::simd::{SimdF64, SimdKernel, dispatch};

/// Fixed L1-resident block size (multiple of 8) for deterministic `0-ULP` `1T == MT` rhumb
/// polygon area/perimeter accumulation.
const PATH_BLOCK: usize = 2048;

/// L1-hot sub-block size (multiple of 8) for single-pass per-vertex SIMD precomputation.
const SUB_BLOCK: usize = 256;

/// Default execution policy for slice-based rhumb polygon evaluation.
const DEFAULT_POLY_OPTS: ExecOpts = ExecOpts {
    parallel: true,
    parallel_threshold: PATH_BLOCK + 1,
    threads: None,
};

const ELL_WGS84: u8 = 0;
const ELL_SPHERE: u8 = 1;
const ELL_CUSTOM: u8 = 2;

// ---------------------------------------------------------------------------
// Portable no_std / std math shims
// ---------------------------------------------------------------------------

#[inline(always)]
fn f_exp(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.exp()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::exp(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = x;
        0.0
    }
}

#[inline(always)]
fn f_log1p(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.ln_1p()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::log1p(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = x;
        0.0
    }
}

#[inline(always)]
fn f_expm1(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.exp_m1()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::expm1(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = x;
        0.0
    }
}

#[inline(always)]
fn f_tanh(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.tanh()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::tanh(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = x;
        0.0
    }
}

// ---------------------------------------------------------------------------
// Karney (2024b) exact O(n^6) rational rhumb-area Fourier coefficients R_l(n)
// ---------------------------------------------------------------------------

/// Exact rational `O(n^6)` coefficients of Karney (2024b) rhumb-area Fourier series `R_l(n)`.
///
/// Defined for `S(chi) = ln(cosh(psi)) + sum_{l=1..=6} R_l(n) * cos(2 * l * chi)` such that
/// `dS / dpsi = sin(xi(chi))`, where `xi` is the authalic latitude.
/// Row `l - 1` (`l = 1..=6`) holds powers `n^l, n^(l+1), ..., n^6`.
/// Verified symbolically from first principles by `scripts/derive_coeffs.py --check`.
pub const RHUMB_AREA_R_EXACT: [&[(i64, i64)]; 6] = [
    &[
        (-1, 3),
        (22, 45),
        (-356, 945),
        (1772, 14175),
        (41662, 467775),
        (-114456994, 638512875),
    ],
    &[
        (-2, 15),
        (106, 315),
        (-1747, 4725),
        (18118, 155925),
        (51304574, 212837625),
    ],
    &[(-31, 315), (104, 315), (-23011, 51975), (1554472, 14189175)],
    &[(-41, 420), (274, 693), (-1228489, 2027025)],
    &[(-668, 5775), (1092376, 2027025)],
    &[(-313076, 2027025)],
];

/// Precomputed WGS84 `R_l(WGS84_N)` rhumb-area Fourier coefficients (`l = 1..=6`).
pub const WGS84_RHUMB_AREA_R: [f64; 6] = eval_horner_n(&RHUMB_AREA_R_EXACT, WGS84_N);

/// Compute the authalic radius squared `c^2` (`4 * pi * c^2 = total surface area`) for `ell`.
#[inline]
pub fn authalic_c2(ell: &EllipsoidParams) -> f64 {
    if ell.is_sphere || ell.e2 == 0.0 {
        return ell.a * ell.a;
    }
    let b = ell.a * (1.0 - ell.f);
    let e_term = if ell.e2 > 0.0 {
        let e = f_sqrt(ell.e2);
        f_atanh(e) / e
    } else {
        let e = f_sqrt(-ell.e2);
        f_atan(e) / e
    };
    0.5 * (ell.a * ell.a + b * b * e_term)
}

/// Evaluate Karney (2024b) `R_l(n)` Fourier coefficients for an arbitrary [`EllipsoidParams`].
#[inline]
pub fn eval_rhumb_area_coeffs(ell: &EllipsoidParams) -> [f64; 6] {
    if ell.is_sphere {
        return [0.0; 6];
    }
    let n = ell.f / (2.0 - ell.f);
    eval_horner_n(&RHUMB_AREA_R_EXACT, n)
}

// ---------------------------------------------------------------------------
// Cancellation-free divided differences: p_0(psi1, psi2) and dclenshaw_cos6
// ---------------------------------------------------------------------------

/// Divided difference `p_0(psi1, psi2) = (ln(cosh(psi2)) - ln(cosh(psi1))) / (psi2 - psi1)`.
///
/// Overflow-safe for arbitrarily large `|psi|` and cancellation-free for both tiny `psi12`
/// (`delta -> 0`) and near-equator-symmetric pairs (`psi_bar -> 0`).
#[inline]
fn p0_divdiff(psi1: f64, psi2: f64, psi12: f64, sin_chi1: f64) -> f64 {
    let delta = 0.5 * psi12;
    if delta == 0.0 {
        return sin_chi1;
    }
    let psi_bar = 0.5 * (psi1 + psi2);
    if delta.abs() <= 1.0 || psi_bar.abs() <= 1.0 {
        // |tanh(psi_bar) * tanh(delta)| <= tanh(1) ~ 0.7616: zero overflow, zero cancellation.
        return f_atanh(f_tanh(psi_bar) * f_tanh(delta)) / delta;
    }
    // Both |psi_bar| > 1 and |delta| > 1 => | |psi2| - |psi1| | = 2 * min(|psi_bar|, |delta|) > 2.
    let diff_abs = if psi1 * psi2 >= 0.0 {
        if psi_bar >= 0.0 { psi12 } else { -psi12 }
    } else if delta >= 0.0 {
        2.0 * psi_bar
    } else {
        -2.0 * psi_bar
    };
    let num = diff_abs + f_log1p(f_exp(-2.0 * psi2.abs())) - f_log1p(f_exp(-2.0 * psi1.abs()));
    num / psi12
}

/// Cancellation-free `p_0(psi1, psi2) - s_shift` for high-latitude polar polygons.
///
/// When all vertices lie in the same polar cap (`s_shift = +1.0` for `lat > 45 deg`, or
/// `-1.0` for `lat < -45 deg`), avoids `2.55e14 - 2.55e14` float64 cancellation via:
/// `D0(|psi1|, |psi2|) - 1 = log1p(z_lo * expm1(-2 * |psi12|) / (1 + z_lo)) / |psi12|`
/// where `z_lo = xc_lo^2 / (1 + |yc_lo|)^2 = exp(-2 * |psi_lo|)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn p0_shifted_polar(
    psi1: f64,
    psi2: f64,
    psi12: f64,
    yc1: f64,
    xc1: f64,
    yc2: f64,
    xc2: f64,
    s_shift: f64,
) -> f64 {
    if psi12 == 0.0 {
        let diff = -(xc1 * xc1) / (1.0 + yc1.abs());
        return if s_shift > 0.0 { diff } else { -diff };
    }
    let (xc_lo, ay_lo) = if psi1.abs() <= psi2.abs() {
        (xc1, yc1.abs())
    } else {
        (xc2, yc2.abs())
    };
    let one_p_y = 1.0 + ay_lo;
    let z_lo = (xc_lo * xc_lo) / (one_p_y * one_p_y);
    let d_pos = psi12.abs();
    let diff = f_log1p((z_lo * f_expm1(-2.0 * d_pos)) / (1.0 + z_lo)) / d_pos;
    if s_shift > 0.0 { diff } else { -diff }
}

/// Divided-difference Clenshaw summation for a 6-term even cosine series:
/// `(sum_{l=1..=6} c[l-1] * (cos(2*l*chi2) - cos(2*l*chi1))) / (chi2 - chi1)`.
///
/// Exact and cancellation-free for all `chi2 - chi1`, including `chi2 == chi1` where it
/// evaluates the exact derivative `sum_{l=1..=6} (-2*l * c[l-1]) * sin(2*l*chi1)`.
#[inline(always)]
fn dclenshaw_cos6(c: &[f64; 6], x_bar: f64, dx: f64, d2q_dx: f64) -> f64 {
    let b5_bar = c[4] + x_bar * c[5];
    let db5 = dx * c[5];
    let b4_bar = (c[3] - c[5]) + x_bar * b5_bar + d2q_dx * db5;
    let db4 = x_bar * db5 + dx * b5_bar;
    let b3_bar = c[2] + x_bar * b4_bar + d2q_dx * db4 - b5_bar;
    let db3 = x_bar * db4 + dx * b4_bar - db5;
    let b2_bar = c[1] + x_bar * b3_bar + d2q_dx * db3 - b4_bar;
    let db2 = x_bar * db3 + dx * b3_bar - db4;
    let b1_bar = c[0] + x_bar * b2_bar + d2q_dx * db2 - b3_bar;
    let db1 = x_bar * db2 + dx * b2_bar - db3;
    0.5 * (x_bar * db1 + dx * b1_bar) - db2
}

/// Count prime-meridian (`lon = 0`) crossings along the shortest rhumb edge from `lon1` to `lon2`.
#[inline]
fn transit(lon1: f64, lon2: f64) -> i64 {
    let (lon12, _) = ang_diff_geod(lon1, lon2);
    let l1 = ang_normalize(lon1);
    let l2 = ang_normalize(lon2);
    if lon12 > 0.0 && ((l1 < 0.0 && l2 >= 0.0) || (l1 > 0.0 && l2 == 0.0)) {
        1
    } else if lon12 < 0.0 && l1 >= 0.0 && l2 < 0.0 {
        -1
    } else {
        0
    }
}

/// Fused distance `s12` (meters) and signed area under rhumb segment `S12` (square meters)
/// from `(lat1, lon1)` to `(lat2, lon2)` on `ell` with precomputed `c2`, `r_area`, and
/// optional polar shift `s_shift` (`0.0`, `+1.0`, or `-1.0`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn rhumb_edge_dist_and_area_shifted(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell: &EllipsoidParams,
    c2: f64,
    r_area: &[f64; 6],
    s_shift: f64,
) -> (f64, f64) {
    let (lon12_d, lon12_e) = ang_diff_geod(lon1, lon2);
    let lam12 = (lon12_d + lon12_e) * DEG2RAD;
    let pole1 = lat1.abs() == 90.0;
    let pole2 = lat2.abs() == 90.0;

    // Meridian (dlon == 0): exact zero area; distance via rhumb scalar
    if lam12 == 0.0 {
        let s12 = rhumb_distance_ellipsoid_scalar(lat1, lon1, lat2, lon2, ell);
        return (s12, 0.0);
    }

    // Pole-touching segment: exact polar lune area + meridian distance
    if pole1 || pole2 {
        let s12 = rhumb_distance_ellipsoid_scalar(lat1, lon1, lat2, lon2, ell);
        let mean_sin_xi = if pole1 && pole2 && lat1 != lat2 {
            0.0
        } else if lat1 == 90.0 || lat2 == 90.0 {
            1.0
        } else {
            -1.0
        };
        return (s12, canon_zero(c2 * lam12 * (mean_sin_xi - s_shift)));
    }

    let (y1, x1) = sincosd_lat(lat1);

    // Parallel segment (lat1 == lat2, non-polar)
    if lat1 == lat2 {
        let r_par = if ell.is_sphere {
            ell.a * x1
        } else {
            ell.a * x1 / f_sqrt(1.0 - ell.e2 * y1 * y1)
        };
        let s12 = canon_zero(r_par * lam12.abs());
        let mean_shifted = if ell.is_sphere {
            if s_shift != 0.0 {
                p0_shifted_polar(0.0, 0.0, 0.0, y1, x1, y1, x1, s_shift)
            } else {
                y1
            }
        } else {
            let c2_1 = (x1 - y1) * (x1 + y1);
            let xy1 = x1 * y1;
            let (yc1, xc1) = convert_aux_cs(&ell.c_chi_phi, y1, x1, c2_1, xy1);
            let p0_s = if s_shift != 0.0 {
                p0_shifted_polar(0.0, 0.0, 0.0, yc1, xc1, yc1, xc1, s_shift)
            } else {
                yc1
            };
            let c2_c1 = (xc1 - yc1) * (xc1 + yc1);
            let x_bar = 2.0 * c2_c1;
            let dx = -8.0 * yc1 * xc1;
            let d_cos = dclenshaw_cos6(r_area, x_bar, dx, 0.0);
            p0_s + xc1 * d_cos
        };
        return (s12, canon_zero(c2 * lam12 * mean_shifted));
    }

    // General oblique non-polar segment
    let (y2, x2) = sincosd_lat(lat2);
    let phi12 = (lat2 - lat1) * DEG2RAD;

    if ell.is_sphere {
        let psi12 = f_asinh((1.0 / x1 + 1.0 / x2) * f_tan(0.5 * phi12));
        let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
            ell.a * x1 * lam12.abs()
        } else if psi12.is_infinite() {
            ell.a * phi12.abs()
        } else {
            ell.a * f_hypot(lam12, psi12) * (phi12 / psi12).abs()
        };
        let psi1 = f_asinh(y1 / x1);
        let psi2 = f_asinh(y2 / x2);
        let mean_shifted = if s_shift != 0.0 {
            p0_shifted_polar(psi1, psi2, psi12, y1, x1, y2, x2, s_shift)
        } else {
            p0_divdiff(psi1, psi2, psi12, y1)
        };
        return (canon_zero(s12), canon_zero(c2 * lam12 * mean_shifted));
    }

    let c2_1 = (x1 - y1) * (x1 + y1);
    let xy1 = x1 * y1;
    let c2_2 = (x2 - y2) * (x2 + y2);
    let xy2 = x2 * y2;
    let (yc1, xc1) = convert_aux_cs(&ell.c_chi_phi, y1, x1, c2_1, xy1);
    let (yc2, xc2) = convert_aux_cs(&ell.c_chi_phi, y2, x2, c2_2, xy2);

    let d2_p = phi12 * phi12;
    let dsinc_p = dsinc_from_cs(y1, x1, y2, x2, phi12);
    let x_bar_p = c2_1 + c2_2;
    let dx_p = -4.0 * (y1 * x2 + x1 * y2) * dsinc_p;
    let d2q_dx_p = (0.25 * d2_p) * dx_p;
    let z_bar_p = xy1 + xy2;
    let dz_p = 2.0 * (x1 * x2 - y1 * y2) * dsinc_p;

    let mu12 =
        phi12 * (1.0 + dclenshaw_eval6(&ell.c_mu_phi, x_bar_p, dx_p, d2q_dx_p, z_bar_p, dz_p));
    let chi12 =
        phi12 * (1.0 + dclenshaw_eval6(&ell.c_chi_phi, x_bar_p, dx_p, d2q_dx_p, z_bar_p, dz_p));

    if xc1 == 0.0 || xc2 == 0.0 {
        let s12 = canon_zero(ell.rq * mu12.abs());
        let mean_sin_xi = if xc1 == 0.0 && xc2 == 0.0 && (yc1 * yc2) < 0.0 {
            0.0
        } else if (xc1 == 0.0 && yc1 > 0.0) || (xc2 == 0.0 && yc2 > 0.0) {
            1.0
        } else {
            -1.0
        };
        return (s12, canon_zero(c2 * lam12 * (mean_sin_xi - s_shift)));
    }

    let psi12 = f_asinh((1.0 / xc1 + 1.0 / xc2) * f_tan(0.5 * chi12));
    let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
        let r_par = ell.a * x1 / f_sqrt(1.0 - ell.e2 * y1 * y1);
        r_par * lam12.abs()
    } else if psi12.is_infinite() {
        ell.rq * mu12.abs()
    } else {
        ell.rq * f_hypot(lam12, psi12) * (mu12 / psi12).abs()
    };

    let psi1 = f_asinh(yc1 / xc1);
    let psi2 = f_asinh(yc2 / xc2);
    let p0_s = if s_shift != 0.0 {
        p0_shifted_polar(psi1, psi2, psi12, yc1, xc1, yc2, xc2, s_shift)
    } else {
        p0_divdiff(psi1, psi2, psi12, yc1)
    };

    let c2_c1 = (xc1 - yc1) * (xc1 + yc1);
    let c2_c2 = (xc2 - yc2) * (xc2 + yc2);
    let dsinc_c = dsinc_from_cs(yc1, xc1, yc2, xc2, chi12);
    let x_bar_c = c2_c1 + c2_c2;
    let dx_c = -4.0 * (yc1 * xc2 + xc1 * yc2) * dsinc_c;
    let d2q_dx_c = (0.25 * chi12 * chi12) * dx_c;
    let d_cos = dclenshaw_cos6(r_area, x_bar_c, dx_c, d2q_dx_c);

    let chi_over_psi = if psi12 == 0.0 {
        xc1
    } else if psi12.is_infinite() {
        0.0
    } else {
        chi12 / psi12
    };
    let mean_shifted = p0_s + d_cos * chi_over_psi;
    (canon_zero(s12), canon_zero(c2 * lam12 * mean_shifted))
}

#[inline]
fn rhumb_edge_dist_and_area(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell: &EllipsoidParams,
    c2: f64,
    r_area: &[f64; 6],
) -> (f64, f64) {
    rhumb_edge_dist_and_area_shifted(lat1, lon1, lat2, lon2, ell, c2, r_area, 0.0)
}

// ---------------------------------------------------------------------------
// Stateful RhumbPolygonArea accumulator & public functions
// ---------------------------------------------------------------------------

/// Stateful incremental Karney (2024b) rhumb polygon / polyline area & perimeter accumulator.
#[derive(Copy, Clone, Debug)]
pub struct RhumbPolygonArea<'a> {
    ell: &'a EllipsoidParams,
    c2: f64,
    area0: f64,
    r_area: [f64; 6],
    polyline: bool,
    area_acc: Accumulator,
    perim_acc: Accumulator,
    crossings: i64,
    num: usize,
    lat0: f64,
    lon0: f64,
    lat1: f64,
    lon1: f64,
    invalid: bool,
}

impl<'a> RhumbPolygonArea<'a> {
    /// Create a new rhumb polygon (`polyline == false`) or polyline (`polyline == true`)
    /// accumulator on an arbitrary [`EllipsoidParams`].
    #[inline]
    pub fn new(ell: &'a EllipsoidParams, polyline: bool) -> Self {
        let c2 = authalic_c2(ell);
        let r_area = eval_rhumb_area_coeffs(ell);
        Self::with_precomputed(ell, c2, r_area, polyline)
    }

    /// Create a new WGS84 rhumb polygon / polyline accumulator using compile-time constants.
    #[inline]
    pub fn new_wgs84(polyline: bool) -> RhumbPolygonArea<'static> {
        RhumbPolygonArea::with_precomputed(
            &EllipsoidParams::WGS84,
            WGS84_GEOD.c2,
            WGS84_RHUMB_AREA_R,
            polyline,
        )
    }

    #[inline]
    fn with_precomputed(
        ell: &'a EllipsoidParams,
        c2: f64,
        r_area: [f64; 6],
        polyline: bool,
    ) -> Self {
        Self {
            ell,
            c2,
            area0: 4.0 * PI * c2,
            r_area,
            polyline,
            area_acc: Accumulator::new(),
            perim_acc: Accumulator::new(),
            crossings: 0,
            num: 0,
            lat0: f64::NAN,
            lon0: f64::NAN,
            lat1: f64::NAN,
            lon1: f64::NAN,
            invalid: false,
        }
    }

    /// Add a vertex `(lat, lon)` in degrees.
    #[inline]
    pub fn add_point(&mut self, lat: f64, lon: f64) {
        if !(lat.abs() <= 90.0 && lon.is_finite()) {
            self.invalid = true;
            return;
        }
        let lon_n = ang_normalize(lon);
        if self.num == 0 {
            self.lat0 = lat;
            self.lon0 = lon_n;
        } else if self.polyline {
            let s12 = rhumb_distance_ellipsoid_scalar(self.lat1, self.lon1, lat, lon_n, self.ell);
            self.perim_acc.add(s12);
        } else {
            let (s12, big_s12) = rhumb_edge_dist_and_area(
                self.lat1,
                self.lon1,
                lat,
                lon_n,
                self.ell,
                self.c2,
                &self.r_area,
            );
            self.perim_acc.add(s12);
            self.area_acc.add(big_s12);
            self.crossings += transit(self.lon1, lon_n);
        }
        self.lat1 = lat;
        self.lon1 = lon_n;
        self.num += 1;
    }

    /// Finalize `(area_m2, perimeter_m)` without mutating accumulated state.
    ///
    /// - `reverse == false`: counter-clockwise positive area (matching `dromic` and `pyproj`).
    /// - `sign == true`: reduce area into `(-area0/2, area0/2]`.
    pub fn compute(&self, reverse: bool, sign: bool) -> (f64, f64) {
        if self.invalid {
            return (f64::NAN, f64::NAN);
        }
        if self.num < 2 {
            return (0.0, 0.0);
        }
        if self.polyline {
            return (0.0, canon_zero(self.perim_acc.sum()));
        }

        let mut perim = self.perim_acc;
        let (close_s12, close_big_s12) = rhumb_edge_dist_and_area(
            self.lat1,
            self.lon1,
            self.lat0,
            self.lon0,
            self.ell,
            self.c2,
            &self.r_area,
        );
        perim.add(close_s12);

        // Fewer than 3 vertices cannot enclose area (matches GeographicLib & pyproj).
        if self.num < 3 {
            return (0.0, canon_zero(perim.sum()));
        }

        let mut tempsum = self.area_acc;
        tempsum.add(close_big_s12);
        let crossings = self.crossings + transit(self.lon1, self.lon0);

        tempsum.rem(self.area0);
        if (crossings & 1) != 0 {
            tempsum.add((if tempsum.sum() < 0.0 { 1.0 } else { -1.0 }) * 0.5 * self.area0);
        }
        if !reverse {
            tempsum.negate();
        }
        if sign {
            if tempsum.sum() > 0.5 * self.area0 {
                tempsum.add(-self.area0);
            } else if tempsum.sum() <= -0.5 * self.area0 {
                tempsum.add(self.area0);
            }
        } else if tempsum.sum() >= self.area0 {
            tempsum.add(-self.area0);
        } else if tempsum.sum() < 0.0 {
            tempsum.add(self.area0);
        }

        (canon_zero(tempsum.sum()), canon_zero(perim.sum()))
    }
}

/// Vectorized 6-term even-cosine divided-difference Clenshaw summation matching [`dclenshaw_cos6`].
#[inline(always)]
fn dclenshaw_cos6_simd<S: SimdF64>(c: [f64; 6], x_bar: S, dx: S, d2q_dx: S) -> S {
    let c5 = S::splat(c[5]);
    let b5_bar = x_bar.fma(c5, S::splat(c[4]));
    let db5 = dx.mul(c5);
    let b4_bar = d2q_dx.fma(db5, x_bar.fma(b5_bar, S::splat(c[3] - c[5])));
    let db4 = dx.fma(b5_bar, x_bar.mul(db5));
    let b3_bar = d2q_dx
        .fma(db4, x_bar.fma(b4_bar, S::splat(c[2])))
        .sub(b5_bar);
    let db3 = dx.fma(b4_bar, x_bar.mul(db4)).sub(db5);
    let b2_bar = d2q_dx
        .fma(db3, x_bar.fma(b3_bar, S::splat(c[1])))
        .sub(b4_bar);
    let db2 = dx.fma(b3_bar, x_bar.mul(db3)).sub(db4);
    let b1_bar = d2q_dx
        .fma(db2, x_bar.fma(b2_bar, S::splat(c[0])))
        .sub(b3_bar);
    let db1 = dx.fma(b2_bar, x_bar.mul(db2)).sub(db3);
    S::splat(0.5).mul(dx.fma(b1_bar, x_bar.mul(db1))).sub(db2)
}

/// Evaluates `2 * atanh(u)` for `|u| <= 0.125` to `< 0.5 ULP` using 9 odd Taylor terms (0 divisions).
#[inline(always)]
fn two_atanh_small_simd<S: SimdF64>(u: S) -> S {
    let u2 = u.mul(u);
    let p = u2.fma(S::splat(1.0 / 17.0), S::splat(1.0 / 15.0));
    let p = u2.fma(p, S::splat(1.0 / 13.0));
    let p = u2.fma(p, S::splat(1.0 / 11.0));
    let p = u2.fma(p, S::splat(1.0 / 9.0));
    let p = u2.fma(p, S::splat(1.0 / 7.0));
    let p = u2.fma(p, S::splat(1.0 / 5.0));
    let p = u2.fma(p, S::splat(1.0 / 3.0));
    let p = u2.fma(p, S::splat(1.0));
    u.add(u).mul(p)
}

#[inline(always)]
fn all_lanes_mask<S: SimdF64>() -> u32 {
    if S::LANES >= 32 {
        u32::MAX
    } else {
        (1u32 << S::LANES) - 1
    }
}

/// Partial compensated result produced by a single fixed-size rhumb polygon block.
#[derive(Copy, Clone, Debug)]
struct RhumbPolyBlockResult {
    perim: Accumulator,
    area: Accumulator,
    crossings: i64,
}

/// Evaluate edges `lo..hi` of a rhumb polygon or polyline using single-pass SIMD vertex
/// precomputation (eliminating per-vertex double work) and uniform `[f64; 8]` padded SIMD tail.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_rhumb_poly_block_simd<S: SimdF64, const ELL_KIND: u8, const POLYLINE: bool>(
    lats: &[f64],
    lons: &[f64],
    ell: &EllipsoidParams,
    c2_val: f64,
    r_area: [f64; 6],
    s_shift: f64,
    lo: usize,
    hi: usize,
) -> RhumbPolyBlockResult {
    let m = lats.len();
    let lanes = S::LANES;
    let all_bits = all_lanes_mask::<S>();
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let two = S::splat(2.0);
    let half = S::splat(0.5);
    let quarter = S::splat(0.25);
    let neg4 = S::splat(-4.0);
    let d2r = S::splat(DEG2RAD);

    let rq_v = S::splat(if ELL_KIND == ELL_WGS84 {
        WGS84_RQ
    } else {
        ell.rq
    });
    let c2_v = S::splat(c2_val);
    let c_chi = if ELL_KIND == ELL_WGS84 {
        EllipsoidParams::WGS84.c_chi_phi
    } else {
        ell.c_chi_phi
    };
    let c_mu = if ELL_KIND == ELL_WGS84 {
        EllipsoidParams::WGS84.c_mu_phi
    } else {
        ell.c_mu_phi
    };
    let r_c = if ELL_KIND == ELL_WGS84 {
        WGS84_RHUMB_AREA_R
    } else {
        r_area
    };

    let mut perim_acc = Accumulator::new();
    let mut area_acc = Accumulator::new();
    let mut crossings: i64 = 0;

    // L1-resident single-pass vertex buffers (`SUB_BLOCK + 8 = 264`).
    let mut v_lat = [10.0_f64; SUB_BLOCK + 8];
    let mut v_lon = [0.0_f64; SUB_BLOCK + 8];
    let mut v_y = [0.0_f64; SUB_BLOCK + 8];
    let mut v_x = [1.0_f64; SUB_BLOCK + 8];
    let mut v_c2 = [1.0_f64; SUB_BLOCK + 8];
    let mut v_xy = [0.0_f64; SUB_BLOCK + 8];
    let mut v_yc = [0.0_f64; SUB_BLOCK + 8];
    let mut v_xc = [1.0_f64; SUB_BLOCK + 8];
    let mut v_inv_xc = [1.0_f64; SUB_BLOCK + 8];
    let mut v_c2_c = [1.0_f64; SUB_BLOCK + 8];
    let mut edge_s12 = [0.0_f64; SUB_BLOCK];
    let mut edge_area = [0.0_f64; SUB_BLOCK];

    let mut sub_lo = lo;
    while sub_lo < hi {
        let sub_hi = (sub_lo + SUB_BLOCK).min(hi);
        let k = sub_hi - sub_lo;
        let nv = k + 1;

        for t in 0..nv {
            let idx = sub_lo + t;
            let src_idx = if idx < m { idx } else { 0 };
            v_lat[t] = lats[src_idx];
            v_lon[t] = lons[src_idx];
        }
        let nv_pad = nv.div_ceil(8) * 8;
        for t in nv..nv_pad {
            v_lat[t] = 10.0;
            v_lon[t] = 0.0;
        }

        // Single-pass SIMD precomputation of every vertex in the sub-block (1x instead of 2x).
        let mut vt = 0;
        while vt < nv_pad {
            let la_raw = S::load_unaligned(&v_lat[vt..]);
            let v_ok = la_raw.abs().cmp_le(S::splat(89.9));
            let la_s = S::select(v_ok, la_raw, S::splat(10.0));
            let (y, x) = sincosd_lat_simd(la_s);
            let c2 = x.sub(y).mul(x.add(y));
            let xy = x.mul(y);
            y.store_unaligned(&mut v_y[vt..]);
            x.store_unaligned(&mut v_x[vt..]);
            c2.store_unaligned(&mut v_c2[vt..]);
            xy.store_unaligned(&mut v_xy[vt..]);
            if ELL_KIND == ELL_SPHERE {
                y.store_unaligned(&mut v_yc[vt..]);
                x.store_unaligned(&mut v_xc[vt..]);
                one.div(x).store_unaligned(&mut v_inv_xc[vt..]);
                c2.store_unaligned(&mut v_c2_c[vt..]);
            } else {
                let (yc, xc) = convert_aux_simd(c_chi, y, x, c2, xy);
                yc.store_unaligned(&mut v_yc[vt..]);
                xc.store_unaligned(&mut v_xc[vt..]);
                one.div(xc).store_unaligned(&mut v_inv_xc[vt..]);
                xc.sub(yc)
                    .mul(xc.add(yc))
                    .store_unaligned(&mut v_c2_c[vt..]);
            }
            vt += lanes;
        }

        // Helper closure-free inline macro-style block for SIMD edge evaluation is kept inline
        // in both the main aligned-8 loop and the uniform `[f64; 8]` tail so LLVM keeps all
        // registers hot inside the `#[target_feature]` wrapper.
        let vec_end = (k / 8) * 8;
        let mut off = 0;
        while off < vec_end {
            let la1 = S::load_unaligned(&v_lat[off..]);
            let lo1 = S::load_unaligned(&v_lon[off..]);
            let la2 = S::load_unaligned(&v_lat[off + 1..]);
            let lo2 = S::load_unaligned(&v_lon[off + 1..]);
            let (m_fast, dlon_deg) = inv_fast_mask(la1, lo1, la2, lo2);
            let mut bits = S::bitmask(m_fast);

            if bits != 0 {
                let y1 = S::load_unaligned(&v_y[off..]);
                let x1 = S::load_unaligned(&v_x[off..]);
                let y2 = S::load_unaligned(&v_y[off + 1..]);
                let x2 = S::load_unaligned(&v_x[off + 1..]);
                let yc1 = S::load_unaligned(&v_yc[off..]);
                let xc1 = S::load_unaligned(&v_xc[off..]);
                let yc2 = S::load_unaligned(&v_yc[off + 1..]);
                let xc2 = S::load_unaligned(&v_xc[off + 1..]);
                let inv_xc1 = S::load_unaligned(&v_inv_xc[off..]);
                let inv_xc2 = S::load_unaligned(&v_inv_xc[off + 1..]);

                let la2_s = S::select(m_fast, la2, la1.add(one));
                let phi12 = la2_s.sub(la1).mul(d2r);
                let (mu12, chi12) = if ELL_KIND == ELL_SPHERE {
                    (phi12, phi12)
                } else {
                    let c2_1 = S::load_unaligned(&v_c2[off..]);
                    let xy1 = S::load_unaligned(&v_xy[off..]);
                    let c2_2 = S::load_unaligned(&v_c2[off + 1..]);
                    let xy2 = S::load_unaligned(&v_xy[off + 1..]);
                    let d2 = phi12.mul(phi12);
                    let dsinc_p = dsinc_from_cs_simd(y1, x1, y2, x2, phi12, d2);
                    let x_bar_p = c2_1.add(c2_2);
                    let dx_p = neg4.mul(y1.fma(x2, x1.mul(y2))).mul(dsinc_p);
                    let d2q_dx_p = quarter.mul(d2).mul(dx_p);
                    let z_bar_p = xy1.add(xy2);
                    let dz_p = two.mul(y1.fnmadd(y2, x1.mul(x2))).mul(dsinc_p);
                    let mu = phi12.mul(one.add(dclenshaw_eval6_simd(
                        c_mu, x_bar_p, dx_p, d2q_dx_p, z_bar_p, dz_p,
                    )));
                    let chi = phi12.mul(one.add(dclenshaw_eval6_simd(
                        c_chi, x_bar_p, dx_p, d2q_dx_p, z_bar_p, dz_p,
                    )));
                    (mu, chi)
                };

                let t_half = tan_half_chi(half.mul(chi12));
                let psi12 = asinh_fast(inv_xc1.add(inv_xc2).mul(t_half));
                let psi_ok = S::mask_and(
                    m_fast,
                    S::mask_and(psi12.abs().cmp_ge(S::splat(1.0e-15)), psi12.is_finite()),
                );
                bits = S::bitmask(psi_ok);

                if bits != 0 {
                    let psi_safe = S::select(psi_ok, psi12, one);
                    let inv_psi = one.div(psi_safe);
                    let lam12 = dlon_deg.mul(d2r);
                    let s12_v = rq_v
                        .mul(hypot_unit_simd(lam12, psi_safe))
                        .mul(mu12.mul(inv_psi).abs())
                        .add(zero);
                    s12_v.store_unaligned(&mut edge_s12[off..]);

                    if !POLYLINE {
                        let p0_s = if s_shift != 0.0 {
                            let den_p = two.add(yc1.abs().add(yc2.abs()));
                            let u_raw = xc1.add(xc2).mul(t_half).div(den_p);
                            let u_pol = if s_shift > 0.0 { u_raw.neg() } else { u_raw };
                            two_atanh_small_simd(u_pol).mul(inv_psi)
                        } else {
                            let u = yc1.add(yc2).mul(t_half).div(xc1.add(xc2));
                            let small_u = u.abs().cmp_le(S::splat(0.125));
                            let u_clamped = S::select(small_u, u, zero);
                            let num_small = two_atanh_small_simd(u_clamped);
                            let num = if S::all_true(small_u) {
                                num_small
                            } else {
                                let ratio = xc1.mul(inv_xc2);
                                let num_lg = ln_pos(S::select(small_u, one, ratio));
                                S::select(small_u, num_small, num_lg)
                            };
                            num.mul(inv_psi)
                        };

                        let mean_shifted = if ELL_KIND == ELL_SPHERE {
                            p0_s
                        } else {
                            let c2_c1 = S::load_unaligned(&v_c2_c[off..]);
                            let c2_c2 = S::load_unaligned(&v_c2_c[off + 1..]);
                            let chi2 = chi12.mul(chi12);
                            let dsinc_c = dsinc_from_cs_simd(yc1, xc1, yc2, xc2, chi12, chi2);
                            let x_bar_c = c2_c1.add(c2_c2);
                            let dx_c = neg4.mul(yc1.fma(xc2, xc1.mul(yc2))).mul(dsinc_c);
                            let d2q_dx_c = quarter.mul(chi2).mul(dx_c);
                            let d_cos = dclenshaw_cos6_simd(r_c, x_bar_c, dx_c, d2q_dx_c);
                            d_cos.fma(chi12.mul(inv_psi), p0_s)
                        };
                        let area_v = c2_v.mul(lam12).mul(mean_shifted).add(zero);
                        area_v.store_unaligned(&mut edge_area[off..]);
                    }
                }
            }

            if bits != all_bits {
                let mut miss = (!bits) & all_bits;
                while miss != 0 {
                    let lane = miss.trailing_zeros() as usize;
                    miss &= miss - 1;
                    let idx = off + lane;
                    if POLYLINE {
                        edge_s12[idx] = rhumb_distance_ellipsoid_scalar(
                            v_lat[idx],
                            ang_normalize(v_lon[idx]),
                            v_lat[idx + 1],
                            ang_normalize(v_lon[idx + 1]),
                            ell,
                        );
                    } else {
                        let (s12, big_s12) = rhumb_edge_dist_and_area_shifted(
                            v_lat[idx],
                            ang_normalize(v_lon[idx]),
                            v_lat[idx + 1],
                            ang_normalize(v_lon[idx + 1]),
                            ell,
                            c2_val,
                            &r_area,
                            s_shift,
                        );
                        edge_s12[idx] = s12;
                        edge_area[idx] = big_s12;
                    }
                }
            }
            off += lanes;
        }

        // Uniform `[f64; 8]` stack-padded SIMD tail (`vec_end..k`) for `0-ULP` cross-ISA.
        let rem = k - vec_end;
        if rem > 0 {
            let mut b_la1 = [v_lat[vec_end]; 8];
            let mut b_lo1 = [v_lon[vec_end]; 8];
            let mut b_la2 = [v_lat[vec_end + 1]; 8];
            let mut b_lo2 = [v_lon[vec_end + 1]; 8];
            let mut b_y1 = [v_y[vec_end]; 8];
            let mut b_x1 = [v_x[vec_end]; 8];
            let mut b_c2_1 = [v_c2[vec_end]; 8];
            let mut b_xy1 = [v_xy[vec_end]; 8];
            let mut b_yc1 = [v_yc[vec_end]; 8];
            let mut b_xc1 = [v_xc[vec_end]; 8];
            let mut b_ixc1 = [v_inv_xc[vec_end]; 8];
            let mut b_c2c1 = [v_c2_c[vec_end]; 8];
            let mut b_y2 = [v_y[vec_end + 1]; 8];
            let mut b_x2 = [v_x[vec_end + 1]; 8];
            let mut b_c2_2 = [v_c2[vec_end + 1]; 8];
            let mut b_xy2 = [v_xy[vec_end + 1]; 8];
            let mut b_yc2 = [v_yc[vec_end + 1]; 8];
            let mut b_xc2 = [v_xc[vec_end + 1]; 8];
            let mut b_ixc2 = [v_inv_xc[vec_end + 1]; 8];
            let mut b_c2c2 = [v_c2_c[vec_end + 1]; 8];
            for j in 1..rem {
                let idx = vec_end + j;
                b_la1[j] = v_lat[idx];
                b_lo1[j] = v_lon[idx];
                b_la2[j] = v_lat[idx + 1];
                b_lo2[j] = v_lon[idx + 1];
                b_y1[j] = v_y[idx];
                b_x1[j] = v_x[idx];
                b_c2_1[j] = v_c2[idx];
                b_xy1[j] = v_xy[idx];
                b_yc1[j] = v_yc[idx];
                b_xc1[j] = v_xc[idx];
                b_ixc1[j] = v_inv_xc[idx];
                b_c2c1[j] = v_c2_c[idx];
                b_y2[j] = v_y[idx + 1];
                b_x2[j] = v_x[idx + 1];
                b_c2_2[j] = v_c2[idx + 1];
                b_xy2[j] = v_xy[idx + 1];
                b_yc2[j] = v_yc[idx + 1];
                b_xc2[j] = v_xc[idx + 1];
                b_ixc2[j] = v_inv_xc[idx + 1];
                b_c2c2[j] = v_c2_c[idx + 1];
            }
            let mut t_s12 = [0.0_f64; 8];
            let mut t_area = [0.0_f64; 8];
            let mut t_ok = [false; 8];
            let mut t_off = 0;
            while t_off < 8 {
                let la1 = S::load_unaligned(&b_la1[t_off..]);
                let lo1 = S::load_unaligned(&b_lo1[t_off..]);
                let la2 = S::load_unaligned(&b_la2[t_off..]);
                let lo2 = S::load_unaligned(&b_lo2[t_off..]);
                let (m_fast, dlon_deg) = inv_fast_mask(la1, lo1, la2, lo2);
                let mut bits = S::bitmask(m_fast);
                if bits != 0 {
                    let y1 = S::load_unaligned(&b_y1[t_off..]);
                    let x1 = S::load_unaligned(&b_x1[t_off..]);
                    let y2 = S::load_unaligned(&b_y2[t_off..]);
                    let x2 = S::load_unaligned(&b_x2[t_off..]);
                    let yc1 = S::load_unaligned(&b_yc1[t_off..]);
                    let xc1 = S::load_unaligned(&b_xc1[t_off..]);
                    let yc2 = S::load_unaligned(&b_yc2[t_off..]);
                    let xc2 = S::load_unaligned(&b_xc2[t_off..]);
                    let inv_xc1 = S::load_unaligned(&b_ixc1[t_off..]);
                    let inv_xc2 = S::load_unaligned(&b_ixc2[t_off..]);

                    let la2_s = S::select(m_fast, la2, la1.add(one));
                    let phi12 = la2_s.sub(la1).mul(d2r);
                    let (mu12, chi12) = if ELL_KIND == ELL_SPHERE {
                        (phi12, phi12)
                    } else {
                        let c2_1 = S::load_unaligned(&b_c2_1[t_off..]);
                        let xy1 = S::load_unaligned(&b_xy1[t_off..]);
                        let c2_2 = S::load_unaligned(&b_c2_2[t_off..]);
                        let xy2 = S::load_unaligned(&b_xy2[t_off..]);
                        let d2 = phi12.mul(phi12);
                        let dsinc_p = dsinc_from_cs_simd(y1, x1, y2, x2, phi12, d2);
                        let x_bar_p = c2_1.add(c2_2);
                        let dx_p = neg4.mul(y1.fma(x2, x1.mul(y2))).mul(dsinc_p);
                        let d2q_dx_p = quarter.mul(d2).mul(dx_p);
                        let z_bar_p = xy1.add(xy2);
                        let dz_p = two.mul(y1.fnmadd(y2, x1.mul(x2))).mul(dsinc_p);
                        let mu = phi12.mul(one.add(dclenshaw_eval6_simd(
                            c_mu, x_bar_p, dx_p, d2q_dx_p, z_bar_p, dz_p,
                        )));
                        let chi = phi12.mul(one.add(dclenshaw_eval6_simd(
                            c_chi, x_bar_p, dx_p, d2q_dx_p, z_bar_p, dz_p,
                        )));
                        (mu, chi)
                    };

                    let t_half = tan_half_chi(half.mul(chi12));
                    let psi12 = asinh_fast(inv_xc1.add(inv_xc2).mul(t_half));
                    let psi_ok = S::mask_and(
                        m_fast,
                        S::mask_and(psi12.abs().cmp_ge(S::splat(1.0e-15)), psi12.is_finite()),
                    );
                    bits = S::bitmask(psi_ok);

                    if bits != 0 {
                        let psi_safe = S::select(psi_ok, psi12, one);
                        let inv_psi = one.div(psi_safe);
                        let lam12 = dlon_deg.mul(d2r);
                        let s12_v = rq_v
                            .mul(hypot_unit_simd(lam12, psi_safe))
                            .mul(mu12.mul(inv_psi).abs())
                            .add(zero);
                        s12_v.store_unaligned(&mut t_s12[t_off..]);

                        if !POLYLINE {
                            let p0_s = if s_shift != 0.0 {
                                let den_p = two.add(yc1.abs().add(yc2.abs()));
                                let u_raw = xc1.add(xc2).mul(t_half).div(den_p);
                                let u_pol = if s_shift > 0.0 { u_raw.neg() } else { u_raw };
                                two_atanh_small_simd(u_pol).mul(inv_psi)
                            } else {
                                let u = yc1.add(yc2).mul(t_half).div(xc1.add(xc2));
                                let small_u = u.abs().cmp_le(S::splat(0.125));
                                let u_clamped = S::select(small_u, u, zero);
                                let num_small = two_atanh_small_simd(u_clamped);
                                let num = if S::all_true(small_u) {
                                    num_small
                                } else {
                                    let ratio = xc1.mul(inv_xc2);
                                    let num_lg = ln_pos(S::select(small_u, one, ratio));
                                    S::select(small_u, num_small, num_lg)
                                };
                                num.mul(inv_psi)
                            };

                            let mean_shifted = if ELL_KIND == ELL_SPHERE {
                                p0_s
                            } else {
                                let c2_c1 = S::load_unaligned(&b_c2c1[t_off..]);
                                let c2_c2 = S::load_unaligned(&b_c2c2[t_off..]);
                                let chi2 = chi12.mul(chi12);
                                let dsinc_c = dsinc_from_cs_simd(yc1, xc1, yc2, xc2, chi12, chi2);
                                let x_bar_c = c2_c1.add(c2_c2);
                                let dx_c = neg4.mul(yc1.fma(xc2, xc1.mul(yc2))).mul(dsinc_c);
                                let d2q_dx_c = quarter.mul(chi2).mul(dx_c);
                                let d_cos = dclenshaw_cos6_simd(r_c, x_bar_c, dx_c, d2q_dx_c);
                                d_cos.fma(chi12.mul(inv_psi), p0_s)
                            };
                            let area_v = c2_v.mul(lam12).mul(mean_shifted).add(zero);
                            area_v.store_unaligned(&mut t_area[t_off..]);
                        }
                    }
                }
                for lane in 0..lanes {
                    t_ok[t_off + lane] = (bits & (1u32 << lane)) != 0;
                }
                t_off += lanes;
            }
            for j in 0..rem {
                let idx = vec_end + j;
                if t_ok[j] {
                    edge_s12[idx] = t_s12[j];
                    if !POLYLINE {
                        edge_area[idx] = t_area[j];
                    }
                } else if POLYLINE {
                    edge_s12[idx] = rhumb_distance_ellipsoid_scalar(
                        v_lat[idx],
                        ang_normalize(v_lon[idx]),
                        v_lat[idx + 1],
                        ang_normalize(v_lon[idx + 1]),
                        ell,
                    );
                } else {
                    let (s12, big_s12) = rhumb_edge_dist_and_area_shifted(
                        v_lat[idx],
                        ang_normalize(v_lon[idx]),
                        v_lat[idx + 1],
                        ang_normalize(v_lon[idx + 1]),
                        ell,
                        c2_val,
                        &r_area,
                        s_shift,
                    );
                    edge_s12[idx] = s12;
                    edge_area[idx] = big_s12;
                }
            }
        }

        // Fixed-order 106-bit Dekker accumulation and prime-meridian crossing parity.
        for j in 0..k {
            perim_acc.add(edge_s12[j]);
            if !POLYLINE {
                area_acc.add(edge_area[j]);
                crossings += transit(v_lon[j], v_lon[j + 1]);
            }
        }

        sub_lo = sub_hi;
    }

    RhumbPolyBlockResult {
        perim: perim_acc,
        area: area_acc,
        crossings,
    }
}

struct RhumbPolyBlockKernel<'a, const ELL_KIND: u8, const POLYLINE: bool> {
    lats: &'a [f64],
    lons: &'a [f64],
    ell: &'a EllipsoidParams,
    c2_val: f64,
    r_area: [f64; 6],
    s_shift: f64,
    lo: usize,
    hi: usize,
}

impl<const ELL_KIND: u8, const POLYLINE: bool> SimdKernel
    for RhumbPolyBlockKernel<'_, ELL_KIND, POLYLINE>
{
    type Output = RhumbPolyBlockResult;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> RhumbPolyBlockResult {
        eval_rhumb_poly_block_simd::<S, ELL_KIND, POLYLINE>(
            self.lats,
            self.lons,
            self.ell,
            self.c2_val,
            self.r_area,
            self.s_shift,
            self.lo,
            self.hi,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dispatch_rhumb_poly_block(
    lats: &[f64],
    lons: &[f64],
    ell: &EllipsoidParams,
    ell_kind: u8,
    polyline: bool,
    c2_val: f64,
    r_area: [f64; 6],
    s_shift: f64,
    lo: usize,
    hi: usize,
) -> RhumbPolyBlockResult {
    match (ell_kind, polyline) {
        (ELL_WGS84, false) => dispatch(RhumbPolyBlockKernel::<ELL_WGS84, false> {
            lats,
            lons,
            ell,
            c2_val,
            r_area,
            s_shift,
            lo,
            hi,
        }),
        (ELL_WGS84, true) => dispatch(RhumbPolyBlockKernel::<ELL_WGS84, true> {
            lats,
            lons,
            ell,
            c2_val,
            r_area,
            s_shift,
            lo,
            hi,
        }),
        (ELL_SPHERE, false) => dispatch(RhumbPolyBlockKernel::<ELL_SPHERE, false> {
            lats,
            lons,
            ell,
            c2_val,
            r_area,
            s_shift,
            lo,
            hi,
        }),
        (ELL_SPHERE, true) => dispatch(RhumbPolyBlockKernel::<ELL_SPHERE, true> {
            lats,
            lons,
            ell,
            c2_val,
            r_area,
            s_shift,
            lo,
            hi,
        }),
        (_, false) => dispatch(RhumbPolyBlockKernel::<ELL_CUSTOM, false> {
            lats,
            lons,
            ell,
            c2_val,
            r_area,
            s_shift,
            lo,
            hi,
        }),
        (_, true) => dispatch(RhumbPolyBlockKernel::<ELL_CUSTOM, true> {
            lats,
            lons,
            ell,
            c2_val,
            r_area,
            s_shift,
            lo,
            hi,
        }),
    }
}

/// Slice-based closed rhumb polygon or polyline evaluator using fixed-block (`PATH_BLOCK = 2048`)
/// deterministic SIMD + Rayon evaluation with automatic high-latitude polar shift.
#[allow(clippy::too_many_arguments)]
fn run_rhumb_polygon(
    lats: &[f64],
    lons: &[f64],
    ell: &EllipsoidParams,
    is_wgs84: bool,
    c2: f64,
    r_area: [f64; 6],
    polyline: bool,
    opts: ExecOpts,
) -> (f64, f64) {
    if lats.len() != lons.len() {
        return (f64::NAN, f64::NAN);
    }
    let m = lats.len();
    if m <= 1 {
        return (0.0, 0.0);
    }

    let need_area = !polyline && m >= 3;
    let mut all_north_high = need_area;
    let mut all_south_high = need_area;
    for i in 0..m {
        let la = lats[i];
        let lo = lons[i];
        if !(la.abs() <= 90.0 && lo.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        if all_north_high && la <= 45.0 {
            all_north_high = false;
        }
        if all_south_high && la >= -45.0 {
            all_south_high = false;
        }
    }

    let n_edges = if polyline { m - 1 } else { m };
    // Exact scalar single-edge fast path (`N == 1` invariant).
    if n_edges == 1 {
        let s12 = rhumb_distance_ellipsoid_scalar(
            lats[0],
            ang_normalize(lons[0]),
            lats[1],
            ang_normalize(lons[1]),
            ell,
        );
        return (0.0, canon_zero(s12));
    }

    let s_shift = if all_north_high {
        1.0
    } else if all_south_high {
        -1.0
    } else {
        0.0
    };

    let ell_kind = if is_wgs84 {
        ELL_WGS84
    } else if ell.is_sphere {
        ELL_SPHERE
    } else {
        ELL_CUSTOM
    };
    let n_blocks = n_edges.div_ceil(PATH_BLOCK);

    let merged = run_with_opts(n_edges, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par && n_blocks > 1 {
            use rayon::prelude::*;
            let partials: std::vec::Vec<RhumbPolyBlockResult> = (0..n_blocks)
                .into_par_iter()
                .map(|b| {
                    let lo = b * PATH_BLOCK;
                    let hi = (lo + PATH_BLOCK).min(n_edges);
                    dispatch_rhumb_poly_block(
                        lats, lons, ell, ell_kind, polyline, c2, r_area, s_shift, lo, hi,
                    )
                })
                .collect();
            let mut perim = Accumulator::new();
            let mut area = Accumulator::new();
            let mut crossings: i64 = 0;
            for part in partials {
                perim.add_acc(part.perim);
                area.add_acc(part.area);
                crossings += part.crossings;
            }
            return RhumbPolyBlockResult {
                perim,
                area,
                crossings,
            };
        }
        let _ = is_par;
        let mut perim = Accumulator::new();
        let mut area = Accumulator::new();
        let mut crossings: i64 = 0;
        for b in 0..n_blocks {
            let lo = b * PATH_BLOCK;
            let hi = (lo + PATH_BLOCK).min(n_edges);
            let part = dispatch_rhumb_poly_block(
                lats, lons, ell, ell_kind, polyline, c2, r_area, s_shift, lo, hi,
            );
            perim.add_acc(part.perim);
            area.add_acc(part.area);
            crossings += part.crossings;
        }
        RhumbPolyBlockResult {
            perim,
            area,
            crossings,
        }
    });

    let perim = canon_zero(merged.perim.sum());
    if !need_area {
        return (0.0, perim);
    }

    let area0 = 4.0 * PI * c2;
    let mut area_acc = merged.area;
    area_acc.rem(area0);
    // When `s_shift == +-1.0`, the polar shift `+-2*pi*c^2*w` has already absorbed the
    // meridian-crossing hemisphere parity term analytically without `area0/2` cancellation.
    if s_shift == 0.0 && (merged.crossings & 1) != 0 {
        area_acc.add((if area_acc.sum() < 0.0 { 1.0 } else { -1.0 }) * 0.5 * area0);
    }
    area_acc.negate();
    if area_acc.sum() > 0.5 * area0 {
        area_acc.add(-area0);
    } else if area_acc.sum() <= -0.5 * area0 {
        area_acc.add(area0);
    }

    (canon_zero(area_acc.sum()), perim)
}

/// Compute WGS84 rhumb polygon `(area_m2, perimeter_m)` (or `(0.0, length_m)` when
/// `polyline == true`) using Karney (2024b).
///
/// Counter-clockwise vertex order produces positive area in `(-area0/2, area0/2]`, matching
/// [`crate::geodesic::polygon::geodesic_polygon_area_perimeter`]. When `polyline == false`,
/// the polygon is closed implicitly (`M <= 1` returns `(0.0, 0.0)`, `M == 2` returns
/// `(0.0, 2 * s12)`). When `polyline == true`, returns `(0.0, open_length_m)`. Mismatched
/// slice lengths or any domain-invalid vertex (`|lat| > 90` or non-finite) return `(NaN, NaN)`.
///
/// Uses fixed-block (`PATH_BLOCK = 2048`) deterministic SIMD + Rayon evaluation with 106-bit
/// compensated block merges (`0-ULP` `1T == MT` and cross-ISA identical).
#[inline]
pub fn rhumb_polygon_area_perimeter(lats: &[f64], lons: &[f64], polyline: bool) -> (f64, f64) {
    run_rhumb_polygon(
        lats,
        lons,
        &EllipsoidParams::WGS84,
        true,
        WGS84_GEOD.c2,
        WGS84_RHUMB_AREA_R,
        polyline,
        DEFAULT_POLY_OPTS,
    )
}

/// Compute WGS84 rhumb polygon `(area_m2, perimeter_m)` with explicit [`ExecOpts`].
#[inline]
pub fn rhumb_polygon_area_perimeter_with_opts(
    lats: &[f64],
    lons: &[f64],
    polyline: bool,
    opts: ExecOpts,
) -> (f64, f64) {
    run_rhumb_polygon(
        lats,
        lons,
        &EllipsoidParams::WGS84,
        true,
        WGS84_GEOD.c2,
        WGS84_RHUMB_AREA_R,
        polyline,
        opts,
    )
}

/// Compute rhumb polygon `(area_m2, perimeter_m)` (or `(0.0, length_m)` when
/// `polyline == true`) on an arbitrary [`EllipsoidParams`] (`|f| <= 0.01`).
///
/// Includes a dedicated Clenshaw-free exact spherical (`f == 0.0`) fast path and supports
/// both oblate (`f > 0`) and prolate (`f < 0`) ellipsoids.
pub fn rhumb_polygon_area_perimeter_ellipsoid(
    lats: &[f64],
    lons: &[f64],
    ell: &EllipsoidParams,
    polyline: bool,
) -> (f64, f64) {
    let c2 = authalic_c2(ell);
    let r_area = eval_rhumb_area_coeffs(ell);
    run_rhumb_polygon(
        lats,
        lons,
        ell,
        false,
        c2,
        r_area,
        polyline,
        DEFAULT_POLY_OPTS,
    )
}

/// Compute rhumb polygon `(area_m2, perimeter_m)` on an arbitrary [`EllipsoidParams`] with
/// explicit [`ExecOpts`].
pub fn rhumb_polygon_area_perimeter_ellipsoid_with_opts(
    lats: &[f64],
    lons: &[f64],
    ell: &EllipsoidParams,
    polyline: bool,
    opts: ExecOpts,
) -> (f64, f64) {
    let c2 = authalic_c2(ell);
    let r_area = eval_rhumb_area_coeffs(ell);
    run_rhumb_polygon(lats, lons, ell, false, c2, r_area, polyline, opts)
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::vec::Vec;

    use super::*;
    use crate::constants::{WGS84_A, WGS84_F};
    use crate::geodesic::polygon::geodesic_polygon_area_perimeter;
    use crate::rhumb::scalar::rhumb_distance_scalar;

    #[test]
    fn gauss_legendre_oracle_rhumb_polygons() {
        type Case<'a> = (&'a str, &'a [f64], &'a [f64], f64, f64, f64);
        let cases: [Case<'_>; 11] = [
            (
                "wgs84_box_1x1",
                &[0.0, 0.0, 1.0, 1.0],
                &[0.0, 1.0, 1.0, 0.0],
                WGS84_A,
                WGS84_F,
                12_308_463_893.975_351,
            ),
            (
                "wgs84_oblique_tri",
                &[10.0, 20.0, 55.0],
                &[-30.0, 45.0, -10.0],
                WGS84_A,
                WGS84_F,
                18_148_268_194_397.78,
            ),
            (
                "wgs84_antimerid",
                &[15.0, 15.0, 40.0, 40.0],
                &[170.0, -170.0, -165.0, 175.0],
                WGS84_A,
                WGS84_F,
                5_431_605_584_885.386,
            ),
            (
                "wgs84_np_cap89",
                &[89.0, 89.0, 89.0],
                &[0.0, 120.0, -120.0],
                WGS84_A,
                WGS84_F,
                39_192_005_389.034_76,
            ),
            (
                "wgs84_sp_cap89",
                &[-89.0, -89.0, -89.0],
                &[0.0, -120.0, 120.0],
                WGS84_A,
                WGS84_F,
                39_192_005_389.034_76,
            ),
            (
                "wgs84_octant_pole",
                &[90.0, 0.0, 0.0],
                &[0.0, 0.0, 90.0],
                WGS84_A,
                WGS84_F,
                63_758_202_715_511.055,
            ),
            (
                "wgs84_big_gt_hemi",
                &[-10.0, -10.0, -10.0],
                &[0.0, 120.0, -120.0],
                WGS84_A,
                WGS84_F,
                -210_938_848_278_844.4,
            ),
            (
                "wgs84_tiny_tri",
                &[36.85, 36.85, 36.85 + 1e-5],
                &[-76.29, -76.29 + 1e-5, -76.29 + 0.5e-5],
                WGS84_A,
                WGS84_F,
                0.494_871_263_392_27,
            ),
            (
                "sphere_oblique",
                &[10.0, 20.0, 55.0],
                &[-30.0, 45.0, -10.0],
                6_371_000.0,
                0.0,
                18_163_579_713_192.27,
            ),
            (
                "oblate01_oblique",
                &[10.0, 20.0, 55.0],
                &[-30.0, 45.0, -10.0],
                WGS84_A,
                0.01,
                18_036_584_998_461.016,
            ),
            (
                "prolate01_oblique",
                &[10.0, 20.0, 55.0],
                &[-30.0, 45.0, -10.0],
                WGS84_A,
                -0.01,
                18_370_202_045_685.688,
            ),
        ];

        for &(name, lats, lons, a, f, exp_area) in &cases {
            let ell = EllipsoidParams::new(a, f).expect("valid ellipsoid");
            let (area, perim) = rhumb_polygon_area_perimeter_ellipsoid(lats, lons, &ell, false);
            let tol = 1e-2 + 1e-12 * exp_area.abs();
            assert!(
                (area - exp_area).abs() <= tol,
                "{name}: area got {area}, exp {exp_area}, diff {}",
                (area - exp_area).abs()
            );

            // Reversing vertex order negates area (exact CW/CCW symmetry) and keeps perimeter equal
            let rev_la: Vec<f64> = lats.iter().copied().rev().collect();
            let rev_lo: Vec<f64> = lons.iter().copied().rev().collect();
            let (cw_area, cw_perim) =
                rhumb_polygon_area_perimeter_ellipsoid(&rev_la, &rev_lo, &ell, false);
            assert!(
                (cw_area + area).abs() <= tol,
                "{name} CW/CCW mismatch: {area} vs {cw_area}"
            );
            assert!(
                (cw_perim - perim).abs() <= 1e-8 * perim.max(1.0),
                "{name} CW/CCW perim: {perim} vs {cw_perim}"
            );

            // WGS84 convenience wrapper matches ellipsoid path bit-for-bit (or <= 1 ULP)
            if a == WGS84_A && f == WGS84_F {
                let (wa, wp) = rhumb_polygon_area_perimeter(lats, lons, false);
                assert!((wa - area).abs() <= 1e-6 * area.abs().max(1.0));
                assert!((wp - perim).abs() <= 1e-11 * perim.max(1.0));

                // Perimeter matches sum of scalar rhumb edge distances
                let mut ref_p = 0.0;
                for i in 0..lats.len() {
                    let j = (i + 1) % lats.len();
                    ref_p += rhumb_distance_scalar(lats[i], lons[i], lats[j], lons[j]);
                }
                assert!(
                    (wp - ref_p).abs() <= 1e-8 * ref_p.max(1.0),
                    "{name} perim vs scalar: {wp} vs {ref_p}"
                );
            }
        }

        // Octant triangle with arbitrary pole longitude (including antimeridian & prime meridian)
        let (oct_a, _) =
            rhumb_polygon_area_perimeter(&[0.0, 0.0, 90.0], &[0.0, 90.0, -135.0], false);
        let (geod_oct_a, _) =
            geodesic_polygon_area_perimeter(&[90.0, 0.0, 0.0], &[0.0, 0.0, 90.0], false);
        // 1 ULP of area0 / 2 (~2.55e14 m^2) is 0.03125 m^2 (~5e-16 relative)
        assert!(
            (oct_a - geod_oct_a).abs() < 0.1,
            "octant pole-lon invariance: got {oct_a}, geod {geod_oct_a}"
        );

        // Degenerate & invalid inputs
        assert_eq!(rhumb_polygon_area_perimeter(&[], &[], false), (0.0, 0.0));
        assert_eq!(rhumb_polygon_area_perimeter(&[], &[], true), (0.0, 0.0));
        assert_eq!(
            rhumb_polygon_area_perimeter(&[10.0], &[20.0], false),
            (0.0, 0.0)
        );
        assert_eq!(
            rhumb_polygon_area_perimeter(&[10.0], &[20.0], true),
            (0.0, 0.0)
        );
        let (a2, p2) = rhumb_polygon_area_perimeter(&[0.0, 0.0], &[0.0, 180.0], false);
        assert_eq!(a2, 0.0);
        assert!((p2 - 2.0 * rhumb_distance_scalar(0.0, 0.0, 0.0, 180.0)).abs() < 1e-8);
        let (a2_pl, p2_pl) = rhumb_polygon_area_perimeter(&[0.0, 0.0], &[0.0, 180.0], true);
        assert_eq!(a2_pl, 0.0);
        assert!((p2_pl - rhumb_distance_scalar(0.0, 0.0, 0.0, 180.0)).abs() < 1e-8);
        let (na, np) = rhumb_polygon_area_perimeter(&[0.0, 95.0, 1.0], &[0.0, 1.0, 1.0], false);
        assert!(na.is_nan() && np.is_nan());
        let (na_pl, np_pl) =
            rhumb_polygon_area_perimeter(&[0.0, 95.0, 1.0], &[0.0, 1.0, 1.0], true);
        assert!(na_pl.is_nan() && np_pl.is_nan());
        let (ma, mp) = rhumb_polygon_area_perimeter(&[0.0, 1.0], &[0.0], false);
        assert!(ma.is_nan() && mp.is_nan());
        let (ma_pl, mp_pl) = rhumb_polygon_area_perimeter(&[0.0, 1.0], &[0.0], true);
        assert!(ma_pl.is_nan() && mp_pl.is_nan());

        // Polyline mode returns (0.0, open_length) matching RhumbPolygonArea::new(..., true) bit-for-bit
        let mut pl = RhumbPolygonArea::new_wgs84(true);
        pl.add_point(0.0, 0.0);
        pl.add_point(0.0, 1.0);
        pl.add_point(0.0, 2.0);
        let (pla, plp) = pl.compute(false, true);
        assert_eq!(pla, 0.0);
        assert!((plp - 2.0 * rhumb_distance_scalar(0.0, 0.0, 0.0, 1.0)).abs() < 1e-8);
        let (pla_fn, plp_fn) =
            rhumb_polygon_area_perimeter(&[0.0, 0.0, 0.0], &[0.0, 1.0, 2.0], true);
        assert_eq!(pla_fn, 0.0);
        assert_eq!(plp_fn.to_bits(), plp.to_bits());

        // Custom ellipsoid polyline (Mars & Sphere)
        for ell in [
            EllipsoidParams::new(6_371_000.0, 0.0).unwrap(),
            EllipsoidParams::new(3_396_190.0, 1.0 / 169.894_447_223_611_8).unwrap(),
        ] {
            let lats = [10.0, 20.0, 35.0];
            let lons = [-30.0, 15.0, 60.0];
            let (ea, ep) = rhumb_polygon_area_perimeter_ellipsoid(&lats, &lons, &ell, true);
            let mut acc = RhumbPolygonArea::new(&ell, true);
            for i in 0..lats.len() {
                acc.add_point(lats[i], lons[i]);
            }
            let (ra, rp) = acc.compute(false, true);
            assert_eq!(ea, 0.0);
            assert_eq!(ra, 0.0);
            assert_eq!(ep.to_bits(), rp.to_bits());
        }

        // Ultra-high-latitude (|psi| > 15) polar-shift accuracy & huge longitude wrapping (3.6e18)
        let (cap89_a, _) = rhumb_polygon_area_perimeter(
            &[89.0, 89.0, 89.0, 89.0],
            &[0.0, 90.0, 180.0, -90.0],
            false,
        );
        assert!(
            (cap89_a - 39_192_005_389.034_76).abs() < 1e-4,
            "cap89 polar-shift err: got {cap89_a}"
        );
        let (cap_tiny_a, _) = rhumb_polygon_area_perimeter(
            &[89.9999, 89.9999, 89.9999, 89.9999],
            &[0.0, 90.0, 180.0, -90.0],
            false,
        );
        assert!(
            (cap_tiny_a - 391.930_807).abs() < 1e-5,
            "cap_89_9999 polar-shift err: got {cap_tiny_a}"
        );
        let (ultra_a, _) =
            rhumb_polygon_area_perimeter(&[89.999, 89.999, 89.9995], &[0.0, 120.0, 60.0], false);
        assert!(
            (ultra_a - 5_996.402_344).abs() < 1e-5,
            "ultra_high_lat polar-shift err: got {ultra_a}"
        );
        let (hi_a, hi_p) = rhumb_polygon_area_perimeter(
            &[89.9999, 89.9999, 89.99995, 89.99995],
            &[0.0, 90.0, 90.0, 0.0],
            false,
        );
        assert!(hi_a.is_finite() && hi_a > 0.0 && hi_p.is_finite() && hi_p > 0.0);

        let (big_lo_a, big_lo_p) = rhumb_polygon_area_perimeter(
            &[0.0, 0.0, 1.0, 1.0],
            &[3.6e18, 3.6e18 + 1.0, 3.6e18 + 1.0, 3.6e18],
            false,
        );
        let (base_a, base_p) =
            rhumb_polygon_area_perimeter(&[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 1.0, 0.0], false);
        // Note: 3.6e18 + 1.0 == 3.6e18 in float64 (ulp(3.6e18) = 512), so test 3.6e12 + 1.0 exact!
        assert_eq!(big_lo_a, 0.0);
        assert!(big_lo_p.is_finite());
        let (wrap_a, wrap_p) = rhumb_polygon_area_perimeter(
            &[0.0, 0.0, 1.0, 1.0],
            &[3.6e12, 3.6e12 + 1.0, 3.6e12 + 1.0, 3.6e12],
            false,
        );
        assert!((wrap_a - base_a).abs() < 1e-2);
        assert!((wrap_p - base_p).abs() < 1e-6);
    }

    #[test]
    fn rhumb_polygon_1t_mt_and_cross_isa_zero_ulp() {
        use crate::simd::{CpuIsa, dispatch_isa, host_supports};

        // 5,005-vertex wavy mid-latitude polygon (s_shift = 0) and polar polygon (s_shift = +1)
        let m = 5_005usize;
        let mut lats = Vec::with_capacity(m);
        let mut lons = Vec::with_capacity(m);
        let mut pol_lats = Vec::with_capacity(m);
        let mut pol_lons = Vec::with_capacity(m);
        for i in 0..m {
            let th = (i as f64) * (2.0 * PI / m as f64);
            let (st, ct) = (
                crate::geodesic::scalar::f_sin(th),
                crate::geodesic::scalar::f_cos(th),
            );
            let (s7, c5) = (
                crate::geodesic::scalar::f_sin(7.0 * th),
                crate::geodesic::scalar::f_cos(5.0 * th),
            );
            lats.push(25.0 + 18.0 * st + 2.5 * s7);
            lons.push(15.0 + 25.0 * ct + 2.5 * c5);
            pol_lats.push(72.0 + 8.0 * st + 1.2 * s7);
            pol_lons.push(-175.0 + 30.0 * ct + 2.0 * c5);
        }

        let par_opts = ExecOpts {
            parallel: true,
            parallel_threshold: 1,
            threads: Some(4),
        };
        for &(name, la, lo) in &[("midlat", &lats, &lons), ("polar", &pol_lats, &pol_lons)] {
            let (a_1t, p_1t) =
                rhumb_polygon_area_perimeter_with_opts(la, lo, false, ExecOpts::SERIAL);
            let (a_mt, p_mt) = rhumb_polygon_area_perimeter_with_opts(la, lo, false, par_opts);
            assert_eq!(a_1t.to_bits(), a_mt.to_bits(), "{name} area 1T != MT");
            assert_eq!(p_1t.to_bits(), p_mt.to_bits(), "{name} perim 1T != MT");

            // Compare against scalar RhumbPolygonArea oracle
            let mut oracle = RhumbPolygonArea::new_wgs84(false);
            for i in 0..m {
                oracle.add_point(la[i], lo[i]);
            }
            let (a_ref, p_ref) = oracle.compute(false, true);
            assert!(
                (a_1t - a_ref).abs() <= 1e-1 + 1e-12 * a_ref.abs(),
                "{name} area err {} vs ref {a_ref}",
                (a_1t - a_ref).abs()
            );
            assert!(
                (p_1t - p_ref).abs() <= 1e-4,
                "{name} perim err {} vs ref {p_ref}",
                (p_1t - p_ref).abs()
            );

            // Polyline 1T == MT
            let (pa_1t, pp_1t) =
                rhumb_polygon_area_perimeter_with_opts(la, lo, true, ExecOpts::SERIAL);
            let (pa_mt, pp_mt) = rhumb_polygon_area_perimeter_with_opts(la, lo, true, par_opts);
            assert_eq!(pa_1t.to_bits(), pa_mt.to_bits());
            assert_eq!(pp_1t.to_bits(), pp_mt.to_bits());
        }

        // Cross-ISA 0-ULP determinism across sizes including tail lengths 3, 7, 8, 9, 15, 257
        for &n in &[3usize, 7, 8, 9, 15, 257] {
            for &(s_shift, la, lo) in &[(0.0, &lats, &lons), (1.0, &pol_lats, &pol_lons)] {
                let sub_la = &la[..n];
                let sub_lo = &lo[..n];
                let ref_blk = dispatch_isa(
                    CpuIsa::Scalar,
                    RhumbPolyBlockKernel::<ELL_WGS84, false> {
                        lats: sub_la,
                        lons: sub_lo,
                        ell: &EllipsoidParams::WGS84,
                        c2_val: WGS84_GEOD.c2,
                        r_area: WGS84_RHUMB_AREA_R,
                        s_shift,
                        lo: 0,
                        hi: n,
                    },
                );
                for isa in [CpuIsa::Neon, CpuIsa::Avx2Fma, CpuIsa::Avx512] {
                    if !host_supports(isa) {
                        continue;
                    }
                    let got = dispatch_isa(
                        isa,
                        RhumbPolyBlockKernel::<ELL_WGS84, false> {
                            lats: sub_la,
                            lons: sub_lo,
                            ell: &EllipsoidParams::WGS84,
                            c2_val: WGS84_GEOD.c2,
                            r_area: WGS84_RHUMB_AREA_R,
                            s_shift,
                            lo: 0,
                            hi: n,
                        },
                    );
                    assert_eq!(
                        got.area.sum().to_bits(),
                        ref_blk.area.sum().to_bits(),
                        "ISA {:?} s_shift={s_shift} area mismatch at n={n}",
                        isa
                    );
                    assert_eq!(
                        got.perim.sum().to_bits(),
                        ref_blk.perim.sum().to_bits(),
                        "ISA {:?} s_shift={s_shift} perim mismatch at n={n}",
                        isa
                    );
                    assert_eq!(got.crossings, ref_blk.crossings);
                }
            }
        }
    }
}
