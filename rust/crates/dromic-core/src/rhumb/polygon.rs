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

use crate::constants::{DEG2RAD, WGS84_N, eval_horner_n};
use crate::ellipsoid::EllipsoidParams;
use crate::geodesic::polygon::Accumulator;
use crate::geodesic::scalar::{WGS84_GEOD, ang_diff_geod, ang_normalize, f_atan, f_atanh};
use crate::math::{canon_zero, f_asinh, f_hypot, f_sqrt, f_tan, sincosd_lat};
use crate::rhumb::scalar::{
    convert_aux_cs, dclenshaw_eval6, dsinc_from_cs, rhumb_distance_ellipsoid_scalar,
};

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

/// Slice-based closed rhumb polygon evaluator with automatic high-latitude polar shift.
///
/// When all vertices lie strictly in `lat > 45 deg` (`s_shift = +1.0`) or `lat < -45 deg`
/// (`s_shift = -1.0`), applies Karney's polar shift analytically to eliminate `2.55e14 - 2.55e14`
/// cancellation on polar caps and tiny high-latitude polygons.
fn rhumb_polygon_slice(
    lats: &[f64],
    lons: &[f64],
    ell: &EllipsoidParams,
    c2: f64,
    r_area: &[f64; 6],
) -> (f64, f64) {
    if lats.len() != lons.len() {
        return (f64::NAN, f64::NAN);
    }
    let m = lats.len();
    if m <= 1 {
        return (0.0, 0.0);
    }

    let mut all_north_high = true;
    let mut all_south_high = true;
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

    let s_shift = if all_north_high {
        1.0
    } else if all_south_high {
        -1.0
    } else {
        0.0
    };

    let area0 = 4.0 * PI * c2;
    let mut area_acc = Accumulator::new();
    let mut perim_acc = Accumulator::new();
    let mut crossings: i64 = 0;

    let lat0 = lats[0];
    let lon0_n = ang_normalize(lons[0]);
    let mut lat1 = lat0;
    let mut lon1_n = lon0_n;

    for i in 0..m {
        let (lat2, lon2_n) = if i + 1 < m {
            (lats[i + 1], ang_normalize(lons[i + 1]))
        } else {
            (lat0, lon0_n)
        };
        let (s12, big_s12) =
            rhumb_edge_dist_and_area_shifted(lat1, lon1_n, lat2, lon2_n, ell, c2, r_area, s_shift);
        perim_acc.add(s12);
        if m >= 3 {
            area_acc.add(big_s12);
            crossings += transit(lon1_n, lon2_n);
        }
        lat1 = lat2;
        lon1_n = lon2_n;
    }

    let perim = canon_zero(perim_acc.sum());
    if m < 3 {
        return (0.0, perim);
    }

    area_acc.rem(area0);
    // When `s_shift == +-1.0`, the polar shift `+-2*pi*c^2*w` has already absorbed the
    // meridian-crossing hemisphere parity term analytically without `area0/2` cancellation.
    if s_shift == 0.0 && (crossings & 1) != 0 {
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

/// Slice-based rhumb polyline length evaluator (`(0.0, open_length_m)`).
fn rhumb_polyline_slice(lats: &[f64], lons: &[f64], ell: &EllipsoidParams) -> (f64, f64) {
    if lats.len() != lons.len() {
        return (f64::NAN, f64::NAN);
    }
    let m = lats.len();
    if m <= 1 {
        return (0.0, 0.0);
    }
    for i in 0..m {
        if !(lats[i].abs() <= 90.0 && lons[i].is_finite()) {
            return (f64::NAN, f64::NAN);
        }
    }
    let mut perim_acc = Accumulator::new();
    let mut lat1 = lats[0];
    let mut lon1_n = ang_normalize(lons[0]);
    for i in 1..m {
        let lat2 = lats[i];
        let lon2_n = ang_normalize(lons[i]);
        let s12 = rhumb_distance_ellipsoid_scalar(lat1, lon1_n, lat2, lon2_n, ell);
        perim_acc.add(s12);
        lat1 = lat2;
        lon1_n = lon2_n;
    }
    (0.0, canon_zero(perim_acc.sum()))
}

/// Compute WGS84 rhumb polygon `(area_m2, perimeter_m)` (or `(0.0, length_m)` when
/// `polyline == true`) using Karney (2024b).
///
/// Counter-clockwise vertex order produces positive area in `(-area0/2, area0/2]`, matching
/// [`crate::geodesic::polygon::geodesic_polygon_area_perimeter`]. When `polyline == false`,
/// the polygon is closed implicitly (`M <= 1` returns `(0.0, 0.0)`, `M == 2` returns
/// `(0.0, 2 * s12)`). When `polyline == true`, returns `(0.0, open_length_m)`. Mismatched
/// slice lengths or any domain-invalid vertex (`|lat| > 90` or non-finite) return `(NaN, NaN)`.
#[inline]
pub fn rhumb_polygon_area_perimeter(lats: &[f64], lons: &[f64], polyline: bool) -> (f64, f64) {
    if polyline {
        return rhumb_polyline_slice(lats, lons, &EllipsoidParams::WGS84);
    }
    rhumb_polygon_slice(
        lats,
        lons,
        &EllipsoidParams::WGS84,
        WGS84_GEOD.c2,
        &WGS84_RHUMB_AREA_R,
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
    if polyline {
        return rhumb_polyline_slice(lats, lons, ell);
    }
    let c2 = authalic_c2(ell);
    let r_area = eval_rhumb_area_coeffs(ell);
    rhumb_polygon_slice(lats, lons, ell, c2, &r_area)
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
}
