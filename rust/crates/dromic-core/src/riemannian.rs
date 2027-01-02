//! Exact WGS84 Riemannian statistics and moving-track optimization.
//!
//! Provides nanometer-accurate intrinsic ellipsoidal algorithms on WGS84:
//! - [`geodesic_mean_wgs84`]: Exact Fréchet / Karcher mean via Riemannian Newton–Raphson
//!   using exact geodesic scales (`m12`, `M21`) from [`crate::geodesic::scalar::geodesic_inverse_full_scalar`].
//! - [`geodesic_median_wgs84`]: Exact Riemannian geometric median (Fermat–Weber point) via
//!   Vardi–Zhang modified Weiszfeld with exact vertex-optimality detection and Riemannian
//!   Newton acceleration.
//! - [`geodesic_enclosing_circle_wgs84`]: Exact smallest geodesic circle enclosing a hemispheric
//!   point set via active-set minimax over exact 2-point midpoints and 3-point geodesic circumcenters.
//! - [`geodesic_cpa_scalar`] / [`rhumb_cpa_scalar`] (and Rayon batches): Exact Closest Point of
//!   Approach between two moving constant-speed geodesic or rhumb tracks over `[t_min, t_max]`,
//!   using the exact first-variation closing-speed derivative `D'(t)`.
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible.

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::vec::Vec;
use core::f64::consts::PI;

use crate::cartesian::{ecef_to_geodetic_scalar, geodetic_to_ecef_scalar};
use crate::constants::{WGS84_A, WGS84_B};
use crate::geodesic::scalar::{
    geodesic_direct_scalar, geodesic_distance_scalar, geodesic_inverse_full_scalar,
    geodesic_inverse_scalar,
};
use crate::math::{atan2d_wrap360, canon_zero, f_hypot, f_sqrt, sincosd, wrap_lon180};
#[cfg(feature = "rayon")]
use crate::pool::compute_tile_size;
use crate::pool::{ExecOpts, run_with_opts};
use crate::rhumb::scalar::rhumb_direct_scalar;

/// Compute the weighted WGS84 Fréchet / Karcher mean minimizing `sum w_i * d_geod(P, P_i)^2`.
///
/// Returns `(lat_deg, lon_deg, rms_dist_m)`. Returns `(NaN, NaN, NaN)` if input slices are
/// empty, have mismatched lengths, contain invalid coordinates (`|lat| > 90`, `NaN`, `±Inf`),
/// or have negative/zero total weight.
pub fn geodesic_mean_wgs84(
    lats: &[f64],
    lons: &[f64],
    weights: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> (f64, f64, f64) {
    let n = lats.len();
    if n == 0 || lons.len() != n {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if let Some(w) = weights
        && w.len() != n
    {
        return (f64::NAN, f64::NAN, f64::NAN);
    }

    // Validate inputs and compute weighted 3-D ECEF centroid as warm start.
    let mut w_sum = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    let mut first_pos: Option<(f64, f64)> = None;
    for i in 0..n {
        let la = lats[i];
        let lo = lons[i];
        if !(la.abs() <= 90.0 && lo.is_finite()) {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        let wi = match weights {
            Some(w) => w[i],
            None => 1.0,
        };
        if !(wi.is_finite() && wi >= 0.0) {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        if wi > 0.0 {
            if first_pos.is_none() {
                first_pos = Some((la, wrap_lon180(lo)));
            }
            let (x, y, z) = geodetic_to_ecef_scalar(la, lo, 0.0);
            cx += wi * x;
            cy += wi * y;
            cz += wi * z;
            w_sum += wi;
        }
    }
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if n == 1 {
        return (canon_zero(lats[0]), wrap_lon180(lons[0]), 0.0);
    }

    let c_norm = f_hypot(f_hypot(cx, cy), cz);
    let (mut lat, mut lon) = if c_norm > 1e-3 * w_sum {
        let (la, lo, _) = ecef_to_geodetic_scalar(cx / w_sum, cy / w_sum, cz / w_sum);
        (la, lo)
    } else {
        first_pos.unwrap_or((0.0, 0.0))
    };

    let eval_obj_gnorm = |la: f64, lo: f64| -> (f64, f64) {
        let mut acc = 0.0_f64;
        let mut gn = 0.0_f64;
        let mut ge = 0.0_f64;
        for i in 0..n {
            let wi = match weights {
                Some(w) => w[i],
                None => 1.0,
            };
            if wi > 0.0 {
                let (az, _, s) = geodesic_inverse_scalar(la, lo, lats[i], lons[i]);
                acc += wi * s * s;
                if s > 1e-12 {
                    let (sa, ca) = sincosd(az);
                    gn -= wi * s * ca;
                    ge -= wi * s * sa;
                }
            }
        }
        let inv_w = 1.0 / w_sum;
        (0.5 * acc * inv_w, f_hypot(gn * inv_w, ge * inv_w))
    };

    let tol_m = if tol.is_finite() && tol > 0.0 {
        tol
    } else {
        1e-9
    };
    let iters = max_iter.max(1);
    let (mut obj, _) = eval_obj_gnorm(lat, lon);

    for _ in 0..iters {
        // Accumulate exact Riemannian gradient g (meters) and 2x2 Hessian H in local (North, East).
        let mut gn = 0.0_f64;
        let mut ge = 0.0_f64;
        let mut hnn = 0.0_f64;
        let mut hne = 0.0_f64;
        let mut hee = 0.0_f64;

        for i in 0..n {
            let wi = match weights {
                Some(w) => w[i],
                None => 1.0,
            };
            if wi == 0.0 {
                continue;
            }
            let (azi1, _, s, _, m12, _, cap_m21, _) =
                geodesic_inverse_full_scalar(lat, lon, lats[i], lons[i]);
            if s <= 1e-12 {
                hnn += wi;
                hee += wi;
                continue;
            }
            let (sa, ca) = sincosd(azi1);
            // u = (ca, sa) in (N, E); v = (-sa, ca)
            gn -= wi * s * ca;
            ge -= wi * s * sa;
            let lam_perp = if m12.abs() > 1e-12 {
                (s * cap_m21 / m12).clamp(-10.0, 10.0)
            } else {
                1.0
            };
            hnn += wi * (ca * ca + lam_perp * sa * sa);
            hne += wi * ((1.0 - lam_perp) * ca * sa);
            hee += wi * (sa * sa + lam_perp * ca * ca);
        }
        let inv_w = 1.0 / w_sum;
        gn *= inv_w;
        ge *= inv_w;
        hnn *= inv_w;
        hne *= inv_w;
        hee *= inv_w;

        let g_norm = f_hypot(gn, ge);
        if g_norm <= tol_m {
            break;
        }

        // Solve 2x2 H * step = -g when H is safely positive definite, else gradient descent.
        let det = hnn * hee - hne * hne;
        let tr = hnn + hee;
        let (mut dn, mut de) = if hnn > 0.0 && hee > 0.0 && det > 1e-10 * tr * tr {
            (-(hee * gn - hne * ge) / det, -(-hne * gn + hnn * ge) / det)
        } else {
            (-gn, -ge)
        };
        let mut step_len = f_hypot(dn, de);
        let max_step = 0.5 * PI * WGS84_B;
        if step_len > max_step {
            let sc = max_step / step_len;
            dn *= sc;
            de *= sc;
            step_len = max_step;
        }
        if step_len <= tol_m {
            break;
        }

        // Ensure descent direction; fall back to -g if Newton step points uphill.
        if dn * gn + de * ge >= 0.0 {
            dn = -gn;
            de = -ge;
            step_len = g_norm.min(max_step);
        }

        let dir_azi = atan2d_wrap360(de, dn);
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let u_tol = 1e-13 * (1.0 + obj);
        for _ in 0..20 {
            let (cand_la, cand_lo, _) = geodesic_direct_scalar(lat, lon, dir_azi, alpha * step_len);
            let (cand_obj, cand_g_norm) = eval_obj_gnorm(cand_la, cand_lo);
            if cand_obj < obj || (cand_obj <= obj + u_tol && cand_g_norm < g_norm) {
                lat = cand_la;
                lon = cand_lo;
                obj = cand_obj;
                accepted = true;
                break;
            }
            alpha *= 0.5;
            if alpha * step_len <= tol_m * 0.1 {
                break;
            }
        }
        if !accepted || alpha * step_len <= tol_m {
            break;
        }
    }

    let rms = f_sqrt((2.0 * obj).max(0.0));
    (canon_zero(lat), wrap_lon180(lon), canon_zero(rms))
}

/// Compute the weighted WGS84 Riemannian geometric median minimizing `sum w_i * d_geod(P, P_i)`.
///
/// Uses Vardi–Zhang (2000) modified Riemannian Weiszfeld with exact vertex-optimality detection
/// and local Riemannian Newton acceleration for sub-nanometer convergence.
/// Returns `(lat_deg, lon_deg, mean_dist_m)`.
pub fn geodesic_median_wgs84(
    lats: &[f64],
    lons: &[f64],
    weights: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> (f64, f64, f64) {
    let n = lats.len();
    if n == 0 || lons.len() != n {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if let Some(w) = weights
        && w.len() != n
    {
        return (f64::NAN, f64::NAN, f64::NAN);
    }

    let mut w_sum = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    let mut first_pos: Option<(f64, f64)> = None;
    for i in 0..n {
        let la = lats[i];
        let lo = lons[i];
        if !(la.abs() <= 90.0 && lo.is_finite()) {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        let wi = match weights {
            Some(w) => w[i],
            None => 1.0,
        };
        if !(wi.is_finite() && wi >= 0.0) {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        if wi > 0.0 {
            if first_pos.is_none() {
                first_pos = Some((la, wrap_lon180(lo)));
            }
            let (x, y, z) = geodetic_to_ecef_scalar(la, lo, 0.0);
            cx += wi * x;
            cy += wi * y;
            cz += wi * z;
            w_sum += wi;
        }
    }
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if n == 1 {
        return (canon_zero(lats[0]), wrap_lon180(lons[0]), 0.0);
    }

    let c_norm = f_hypot(f_hypot(cx, cy), cz);
    let (mut lat, mut lon) = if c_norm > 1e-3 * w_sum {
        let (la, lo, _) = ecef_to_geodetic_scalar(cx / w_sum, cy / w_sum, cz / w_sum);
        (la, lo)
    } else {
        first_pos.unwrap_or((0.0, 0.0))
    };

    let eval_obj = |la: f64, lo: f64| -> f64 {
        let mut acc = 0.0_f64;
        for i in 0..n {
            let wi = match weights {
                Some(w) => w[i],
                None => 1.0,
            };
            if wi > 0.0 {
                acc += wi * geodesic_distance_scalar(la, lo, lats[i], lons[i]);
            }
        }
        acc / w_sum
    };

    let tol_m = if tol.is_finite() && tol > 0.0 {
        tol
    } else {
        1e-9
    };
    let iters = max_iter.max(1);
    let mut obj = eval_obj(lat, lon);

    for _ in 0..iters {
        let mut rn = 0.0_f64;
        let mut re = 0.0_f64;
        let mut denom = 0.0_f64;
        let mut w0 = 0.0_f64;
        let mut hnn = 0.0_f64;
        let mut hne = 0.0_f64;
        let mut hee = 0.0_f64;

        let mut nearest_idx: Option<usize> = None;
        let mut nearest_s = f64::INFINITY;
        for i in 0..n {
            let wi = match weights {
                Some(w) => w[i],
                None => 1.0,
            };
            if wi == 0.0 {
                continue;
            }
            let (azi1, _, s, _, m12, _, cap_m21, _) =
                geodesic_inverse_full_scalar(lat, lon, lats[i], lons[i]);
            if s <= 1e-11 {
                w0 += wi;
                continue;
            }
            if s < nearest_s {
                nearest_s = s;
                nearest_idx = Some(i);
            }
            let (sa, ca) = sincosd(azi1);
            rn += wi * ca;
            re += wi * sa;
            denom += wi / s;
            // Exact Riemannian Hessian of s_i along perpendicular v = (-sa, ca): (M21 / m12) * v v^T
            let curv = if m12.abs() > 1e-12 {
                (cap_m21 / m12).max(0.0)
            } else {
                1.0 / s
            };
            hnn += wi * curv * sa * sa;
            hne -= wi * curv * sa * ca;
            hee += wi * curv * ca * ca;
        }

        let r_norm = f_hypot(rn, re);
        // Exact KKT optimality at a data vertex (Vardi & Zhang 2000): ||R|| <= w0.
        if w0 > 0.0 && r_norm <= w0 * (1.0 + 1e-13) {
            break;
        }
        if r_norm == 0.0 || denom == 0.0 {
            break;
        }

        // Default Vardi-Zhang modified Weiszfeld step:
        let gamma = if w0 > 0.0 {
            (1.0 - w0 / r_norm).max(0.0)
        } else {
            1.0
        };
        let mut dn = gamma * rn / denom;
        let mut de = gamma * re / denom;

        // When smooth (w0 == 0) and H is well-conditioned, use exact Riemannian Newton H * d = R.
        if w0 == 0.0 {
            let det = hnn * hee - hne * hne;
            let tr = hnn + hee;
            if hnn > 0.0 && hee > 0.0 && det > 1e-12 * tr * tr {
                let ndn = (hee * rn - hne * re) / det;
                let nde = (-hne * rn + hnn * re) / det;
                if ndn * rn + nde * re > 0.0 {
                    dn = ndn;
                    de = nde;
                }
            }
        }

        let mut step_len = f_hypot(dn, de);
        let max_step = 0.5 * PI * WGS84_B;
        if step_len > max_step {
            let sc = max_step / step_len;
            dn *= sc;
            de *= sc;
            step_len = max_step;
        }
        if step_len <= tol_m {
            break;
        }

        let dir_azi = atan2d_wrap360(de, dn);
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let u_tol = 1e-13 * (1.0 + obj);
        for _ in 0..25 {
            let (cand_la, cand_lo, _) = geodesic_direct_scalar(lat, lon, dir_azi, alpha * step_len);
            let cand_obj = eval_obj(cand_la, cand_lo);
            let mut ok = cand_obj < obj;
            if !ok && w0 == 0.0 && cand_obj <= obj + u_tol {
                let (mut crn, mut cre) = (0.0_f64, 0.0_f64);
                let mut hit_v = false;
                for i in 0..n {
                    let wi = match weights {
                        Some(w) => w[i],
                        None => 1.0,
                    };
                    if wi == 0.0 {
                        continue;
                    }
                    let (az, _, s) = geodesic_inverse_scalar(cand_la, cand_lo, lats[i], lons[i]);
                    if s <= 1e-12 {
                        hit_v = true;
                        break;
                    }
                    let (sa, ca) = sincosd(az);
                    crn += wi * ca;
                    cre += wi * sa;
                }
                if !hit_v && f_hypot(crn, cre) < r_norm {
                    ok = true;
                }
            }
            if ok {
                lat = cand_la;
                lon = cand_lo;
                obj = cand_obj;
                accepted = true;
                break;
            }
            alpha *= 0.5;
            if alpha * step_len <= tol_m * 0.1 {
                break;
            }
        }
        if !accepted && let Some(idx) = nearest_idx {
            let v_obj = eval_obj(lats[idx], lons[idx]);
            if v_obj < obj {
                lat = lats[idx];
                lon = lons[idx];
                obj = v_obj;
                accepted = true;
            }
        }
        if !accepted || alpha * step_len <= tol_m {
            break;
        }
    }

    (canon_zero(lat), wrap_lon180(lon), canon_zero(obj))
}

/// Exact 2-point WGS84 geodesic circle `(center_lat, center_lon, radius_m)`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[inline]
fn circle_2pts(la1: f64, lo1: f64, la2: f64, lo2: f64) -> (f64, f64, f64) {
    let (azi1, _, s12) = geodesic_inverse_scalar(la1, lo1, la2, lo2);
    if s12 == 0.0 {
        return (canon_zero(la1), wrap_lon180(lo1), 0.0);
    }
    let (clat, clon, _) = geodesic_direct_scalar(la1, lo1, azi1, 0.5 * s12);
    (canon_zero(clat), wrap_lon180(clon), 0.5 * s12)
}

/// Exact 3-point WGS84 geodesic circumcircle `(center_lat, center_lon, radius_m)`, if well-posed.
#[cfg(any(feature = "std", feature = "alloc"))]
fn circle_3pts(p0: (f64, f64), p1: (f64, f64), p2: (f64, f64)) -> Option<(f64, f64, f64)> {
    // Warm-start from spherical circumcenter in 3-D ECEF.
    let (x0, y0, z0) = geodetic_to_ecef_scalar(p0.0, p0.1, 0.0);
    let (x1, y1, z1) = geodetic_to_ecef_scalar(p1.0, p1.1, 0.0);
    let (x2, y2, z2) = geodetic_to_ecef_scalar(p2.0, p2.1, 0.0);
    let (ax, ay, az) = (x1 - x0, y1 - y0, z1 - z0);
    let (bx, by, bz) = (x2 - x0, y2 - y0, z2 - z0);
    let mut nx = ay * bz - az * by;
    let mut ny = az * bx - ax * bz;
    let mut nz = ax * by - ay * bx;
    let norm = f_hypot(f_hypot(nx, ny), nz);
    if !norm.is_finite() || norm <= 1e-6 {
        return None;
    }
    if nx * x0 + ny * y0 + nz * z0 < 0.0 {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }
    let scale = WGS84_A / norm;
    let (mut lat, mut lon, _) = ecef_to_geodetic_scalar(nx * scale, ny * scale, nz * scale);

    // Exact 2-D Riemannian Newton solving d(O, p1) - d(O, p0) = 0 and d(O, p2) - d(O, p0) = 0.
    for _ in 0..14 {
        let (a0, _, d0) = geodesic_inverse_scalar(lat, lon, p0.0, p0.1);
        let (a1, _, d1) = geodesic_inverse_scalar(lat, lon, p1.0, p1.1);
        let (a2, _, d2) = geodesic_inverse_scalar(lat, lon, p2.0, p2.1);
        let f1 = d1 - d0;
        let f2 = d2 - d0;
        if f1.abs().max(f2.abs()) <= 1e-10 {
            let r = (d0 + d1 + d2) * (1.0 / 3.0);
            return Some((canon_zero(lat), wrap_lon180(lon), r));
        }
        let (s0, c0) = sincosd(a0);
        let (s1, c1) = sincosd(a1);
        let (s2, c2) = sincosd(a2);
        // grad_O (d(O, p_k) - d(O, p_0)) = u_0 - u_k in (North, East)
        let j00 = c0 - c1;
        let j01 = s0 - s1;
        let j10 = c0 - c2;
        let j11 = s0 - s2;
        let det = j00 * j11 - j01 * j10;
        if det.abs() < 1e-14 {
            return None;
        }
        let dn = -(j11 * f1 - j01 * f2) / det;
        let de = -(-j10 * f1 + j00 * f2) / det;
        let step = f_hypot(dn, de);
        if !(step.is_finite()) {
            return None;
        }
        let capped = step.min(0.25 * PI * WGS84_B);
        let dir = atan2d_wrap360(de, dn);
        let (nlat, nlon, _) = geodesic_direct_scalar(lat, lon, dir, capped);
        lat = nlat;
        lon = nlon;
        if step <= 1e-10 {
            break;
        }
    }
    let d0 = geodesic_distance_scalar(lat, lon, p0.0, p0.1);
    let d1 = geodesic_distance_scalar(lat, lon, p1.0, p1.1);
    let d2 = geodesic_distance_scalar(lat, lon, p2.0, p2.1);
    if (d1 - d0).abs().max((d2 - d0).abs()) <= 1e-5 {
        Some((canon_zero(lat), wrap_lon180(lon), d0.max(d1).max(d2)))
    } else {
        None
    }
}

/// Compute the smallest WGS84 geodesic circle `(center_lat, center_lon, radius_m)` enclosing
/// a finite hemispheric point set.
///
/// Uses deterministic active-set minimax over exact 2-point midpoints and 3-point geodesic
/// circumcenters. Returns `(NaN, NaN, NaN)` on empty or invalid inputs.
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn geodesic_enclosing_circle_wgs84(lats: &[f64], lons: &[f64]) -> (f64, f64, f64) {
    let n = lats.len();
    if n == 0 || lons.len() != n {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    for i in 0..n {
        if !(lats[i].abs() <= 90.0 && lons[i].is_finite()) {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
    }
    if n == 1 {
        return (canon_zero(lats[0]), wrap_lon180(lons[0]), 0.0);
    }
    if n == 2 {
        return circle_2pts(lats[0], lons[0], lats[1], lons[1]);
    }

    // 2-pass diameter warm start: point 0 -> farthest i0 -> farthest i1.
    let mut i0 = 0usize;
    let mut best_d = -1.0_f64;
    for i in 1..n {
        let d = geodesic_distance_scalar(lats[0], lons[0], lats[i], lons[i]);
        if d > best_d {
            best_d = d;
            i0 = i;
        }
    }
    let mut i1 = i0;
    best_d = -1.0;
    for i in 0..n {
        let d = geodesic_distance_scalar(lats[i0], lons[i0], lats[i], lons[i]);
        if d > best_d {
            best_d = d;
            i1 = i;
        }
    }

    let mut support: Vec<usize> = Vec::with_capacity(4);
    support.push(i0);
    if i1 != i0 {
        support.push(i1);
    }
    let (mut clat, mut clon, mut rad) = circle_2pts(lats[i0], lons[i0], lats[i1], lons[i1]);

    for _ in 0..64 {
        // Find farthest point from current center.
        let mut far_idx = 0usize;
        let mut far_d = -1.0_f64;
        for i in 0..n {
            let d = geodesic_distance_scalar(lats[i], lons[i], clat, clon);
            if d > far_d {
                far_d = d;
                far_idx = i;
            }
        }
        if far_d <= rad + 1e-7 * (1.0 + rad) {
            return (
                canon_zero(clat),
                wrap_lon180(clon),
                canon_zero(rad.max(far_d)),
            );
        }
        if support.contains(&far_idx) {
            return (canon_zero(clat), wrap_lon180(clon), canon_zero(far_d));
        }
        support.push(far_idx);

        // Among all 2-point and 3-point circles formed from `support` enclosing all of `support`,
        // pick the smallest-radius valid circle.
        let m = support.len();
        let mut best: Option<(f64, f64, f64, Vec<usize>)> = None;
        let covers_support = |la: f64, lo: f64, r: f64| -> bool {
            let tol = 1e-6 * (1.0 + r);
            support
                .iter()
                .all(|&idx| geodesic_distance_scalar(la, lo, lats[idx], lons[idx]) <= r + tol)
        };

        for a in 0..m {
            for b in (a + 1)..m {
                let (ia, ib) = (support[a], support[b]);
                let (la, lo, r) = circle_2pts(lats[ia], lons[ia], lats[ib], lons[ib]);
                if covers_support(la, lo, r) && best.as_ref().is_none_or(|cur| r < cur.2) {
                    best = Some((la, lo, r, alloc::vec![ia, ib]));
                }
            }
        }
        for a in 0..m {
            for b in (a + 1)..m {
                for c in (b + 1)..m {
                    let (ia, ib, ic) = (support[a], support[b], support[c]);
                    if let Some((la, lo, r)) = circle_3pts(
                        (lats[ia], lons[ia]),
                        (lats[ib], lons[ib]),
                        (lats[ic], lons[ic]),
                    ) && covers_support(la, lo, r)
                        && best.as_ref().is_none_or(|cur| r < cur.2)
                    {
                        best = Some((la, lo, r, alloc::vec![ia, ib, ic]));
                    }
                }
            }
        }

        if let Some((la, lo, r, new_sup)) = best {
            clat = la;
            clon = lo;
            rad = r;
            support = new_sup;
        } else {
            break;
        }
    }

    // Final exact enclosing radius at the settled center.
    let mut final_r = 0.0_f64;
    for i in 0..n {
        let d = geodesic_distance_scalar(lats[i], lons[i], clat, clon);
        if d > final_r {
            final_r = d;
        }
    }
    (canon_zero(clat), wrap_lon180(clon), canon_zero(final_r))
}

// ---------------------------------------------------------------------------
// Exact Closest Point of Approach (CPA) on WGS84 (Geodesic & Rhumb Tracks)
// ---------------------------------------------------------------------------

#[inline]
#[allow(clippy::too_many_arguments)]
fn cpa_core_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    speed1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    speed2: f64,
    t_min: f64,
    t_max: Option<f64>,
    is_rhumb: bool,
) -> (f64, f64, f64, f64, f64, f64) {
    let nan6 = (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    if !(lat1.abs() <= 90.0
        && lon1.is_finite()
        && azi1.is_finite()
        && speed1.is_finite()
        && speed1 >= 0.0
        && lat2.abs() <= 90.0
        && lon2.is_finite()
        && azi2.is_finite()
        && speed2.is_finite()
        && speed2 >= 0.0
        && t_min.is_finite())
    {
        return nan6;
    }

    let vmax = speed1.max(speed2);
    let t_hi = match t_max {
        Some(tm) => {
            if !tm.is_finite() || tm < t_min {
                return nan6;
            }
            tm
        }
        None => {
            if vmax == 0.0 {
                t_min
            } else {
                // Default horizon: half an Earth revolution of the faster craft (~20,037 km).
                t_min + (PI * WGS84_A) / vmax
            }
        }
    };

    let pos_at = |la0: f64, lo0: f64, az0: f64, v: f64, t: f64| -> (f64, f64, f64) {
        let s = v * t;
        if is_rhumb {
            let (la, lo) = rhumb_direct_scalar(la0, lo0, az0, s);
            (la, lo, az0)
        } else {
            geodesic_direct_scalar(la0, lo0, az0, s)
        }
    };

    // Evaluate distance D(t) and exact closing-speed derivative D'(t) via first variation formula:
    // D'(t) = -v1 * cos(theta1 - gamma1) + v2 * cos(theta2 - gamma2).
    let eval_at = |t: f64| -> (f64, f64, f64, f64, f64, f64) {
        let (la1, lo1, th1) = pos_at(lat1, lon1, azi1, speed1, t);
        let (la2, lo2, th2) = pos_at(lat2, lon2, azi2, speed2, t);
        if !(la1.is_finite() && lo1.is_finite() && la2.is_finite() && lo2.is_finite()) {
            return (f64::NAN, f64::NAN, la1, lo1, la2, lo2);
        }
        let (g1, g2, s) = geodesic_inverse_scalar(la1, lo1, la2, lo2);
        let (_, c1) = sincosd(th1 - g1);
        let (_, c2) = sincosd(th2 - g2);
        let dp = -speed1 * c1 + speed2 * c2;
        (s, dp, la1, lo1, la2, lo2)
    };

    if t_hi == t_min || vmax == 0.0 {
        let (d, _, la1, lo1, la2, lo2) = eval_at(t_min);
        if !d.is_finite() {
            return nan6;
        }
        return (canon_zero(t_min), canon_zero(d), la1, lo1, la2, lo2);
    }

    let span = t_hi - t_min;
    let max_travel = vmax * span;
    let samples = ((16.0 * max_travel / (PI * WGS84_A)) as usize).clamp(32, 512);
    let dt = span / (samples as f64);

    let mut best_t = t_min;
    let mut best_d = f64::INFINITY;
    let mut best_dp_abs = f64::INFINITY;
    let mut best_state = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);

    let mut update_best = |t: f64, d: f64, dp: f64, la1: f64, lo1: f64, la2: f64, lo2: f64| {
        if !d.is_finite() {
            return;
        }
        let dp_abs = dp.abs();
        let tol = 1e-11 * (1.0 + best_d.min(d));
        let better = if !best_d.is_finite() || d < best_d - tol {
            true
        } else if (d - best_d).abs() <= tol {
            dp_abs < best_dp_abs
        } else {
            false
        };
        if better {
            best_t = t;
            best_d = d;
            best_dp_abs = dp_abs;
            best_state = (la1, lo1, la2, lo2);
        }
    };

    let mut prev_t = t_min;
    let (mut prev_d, mut prev_dp, la1_0, lo1_0, la2_0, lo2_0) = eval_at(t_min);
    update_best(prev_t, prev_d, prev_dp, la1_0, lo1_0, la2_0, lo2_0);

    for k in 1..=samples {
        let cur_t = if k == samples {
            t_hi
        } else {
            t_min + (k as f64) * dt
        };
        let (cur_d, cur_dp, la1, lo1, la2, lo2) = eval_at(cur_t);
        update_best(cur_t, cur_d, cur_dp, la1, lo1, la2, lo2);

        // Any bracket with D'(a) <= 0 and D'(b) >= 0 contains a local minimum (including collisions).
        if prev_d.is_finite() && cur_d.is_finite() && prev_dp <= 0.0 && cur_dp >= 0.0 {
            let mut a = prev_t;
            let mut b = cur_t;
            let mut fa = prev_dp;
            let mut fb = cur_dp;
            for _ in 0..56 {
                let width = b - a;
                if width <= 1e-13 * (1.0 + a.abs().max(b.abs())) {
                    break;
                }
                let mid = 0.5 * (a + b);
                let denom = fb - fa;
                let t_sec = if denom > 0.0 {
                    a - fa * width / denom
                } else {
                    mid
                };
                let margin = 0.05 * width;
                let t_try = if t_sec > a + margin && t_sec < b - margin {
                    t_sec
                } else {
                    mid
                };
                let (dm, fm, mla1, mlo1, mla2, mlo2) = eval_at(t_try);
                update_best(t_try, dm, fm, mla1, mlo1, mla2, mlo2);
                if !dm.is_finite() {
                    break;
                }
                if dm <= 1e-11 || fm.abs() <= 1e-14 * vmax {
                    break;
                }
                if fm <= 0.0 {
                    a = t_try;
                    fa = fm;
                } else {
                    b = t_try;
                    fb = fm;
                }
            }
        }
        prev_t = cur_t;
        prev_d = cur_d;
        prev_dp = cur_dp;
    }

    if !best_d.is_finite() {
        return nan6;
    }
    (
        canon_zero(best_t),
        canon_zero(best_d),
        best_state.0,
        best_state.1,
        best_state.2,
        best_state.3,
    )
}

/// Exact WGS84 Closest Point of Approach between two constant-speed geodesic tracks.
///
/// Returns `(t_cpa_s, dist_m, lat1_cpa, lon1_cpa, lat2_cpa, lon2_cpa)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_cpa_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    speed1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    speed2: f64,
    t_min: f64,
    t_max: Option<f64>,
) -> (f64, f64, f64, f64, f64, f64) {
    cpa_core_scalar(
        lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min, t_max, false,
    )
}

/// Exact WGS84 Closest Point of Approach between two constant-speed rhumb-line tracks.
///
/// Returns `(t_cpa_s, dist_m, lat1_cpa, lon1_cpa, lat2_cpa, lon2_cpa)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_cpa_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    speed1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    speed2: f64,
    t_min: f64,
    t_max: Option<f64>,
) -> (f64, f64, f64, f64, f64, f64) {
    cpa_core_scalar(
        lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min, t_max, true,
    )
}

/// Rayon-parallel batch WGS84 Closest Point of Approach (geodesic or rhumb tracks).
#[allow(clippy::too_many_arguments)]
pub fn cpa_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    azi1: &[f64],
    speed1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    azi2: &[f64],
    speed2: &[f64],
    t_min: &[f64],
    t_max: Option<&[f64]>,
    is_rhumb: bool,
    out_t: &mut [f64],
    out_d: &mut [f64],
    out_la1: &mut [f64],
    out_lo1: &mut [f64],
    out_la2: &mut [f64],
    out_lo2: &mut [f64],
    opts: ExecOpts,
) {
    let n = out_t.len();
    assert_eq!(lat1.len(), n);
    assert_eq!(lon1.len(), n);
    assert_eq!(azi1.len(), n);
    assert_eq!(speed1.len(), n);
    assert_eq!(lat2.len(), n);
    assert_eq!(lon2.len(), n);
    assert_eq!(azi2.len(), n);
    assert_eq!(speed2.len(), n);
    assert_eq!(t_min.len(), n);
    if let Some(tm) = t_max {
        assert_eq!(tm.len(), n);
    }
    assert_eq!(out_d.len(), n);
    assert_eq!(out_la1.len(), n);
    assert_eq!(out_lo1.len(), n);
    assert_eq!(out_la2.len(), n);
    assert_eq!(out_lo2.len(), n);
    if n == 0 {
        return;
    }

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_t
                .par_chunks_mut(tile)
                .zip(out_d.par_chunks_mut(tile))
                .zip(out_la1.par_chunks_mut(tile))
                .zip(out_lo1.par_chunks_mut(tile))
                .zip(out_la2.par_chunks_mut(tile))
                .zip(out_lo2.par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c_idx, (((((ct, cd), cla1), clo1), cla2), clo2))| {
                    let lo = c_idx * tile;
                    for i in 0..ct.len() {
                        let k = lo + i;
                        let tm = t_max.map(|s| s[k]);
                        let (t, d, a1, o1, a2, o2) = cpa_core_scalar(
                            lat1[k], lon1[k], azi1[k], speed1[k], lat2[k], lon2[k], azi2[k],
                            speed2[k], t_min[k], tm, is_rhumb,
                        );
                        ct[i] = t;
                        cd[i] = d;
                        cla1[i] = a1;
                        clo1[i] = o1;
                        cla2[i] = a2;
                        clo2[i] = o2;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let tm = t_max.map(|s| s[i]);
            let (t, d, a1, o1, a2, o2) = cpa_core_scalar(
                lat1[i], lon1[i], azi1[i], speed1[i], lat2[i], lon2[i], azi2[i], speed2[i],
                t_min[i], tm, is_rhumb,
            );
            out_t[i] = t;
            out_d[i] = d;
            out_la1[i] = a1;
            out_lo1[i] = o1;
            out_la2[i] = a2;
            out_lo2[i] = o2;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frechet_mean_stationarity_and_symmetry() {
        // Symmetric square around (0, 0) -> exact mean (0, 0)
        let lats = [-10.0, -10.0, 10.0, 10.0];
        let lons = [-10.0, 10.0, -10.0, 10.0];
        let (mlat, mlon, rms) = geodesic_mean_wgs84(&lats, &lons, None, 1e-10, 50);
        assert!(mlat.abs() < 1e-11 && mlon.abs() < 1e-11 && rms > 1_500_000.0);

        // Asymmetric cluster: verify exact zero Riemannian gradient sum w_i s_i u_i = 0!
        let lats2 = [36.85, 50.80, 40.71, 48.85, 35.68];
        let lons2 = [-76.29, -1.09, -74.01, 2.35, -10.0];
        let weights = [1.0, 2.5, 0.7, 1.8, 3.0];
        let (la, lo, _) = geodesic_mean_wgs84(&lats2, &lons2, Some(&weights), 1e-10, 50);
        let (mut gn, mut ge) = (0.0, 0.0);
        for i in 0..lats2.len() {
            let (az, _, s) = geodesic_inverse_scalar(la, lo, lats2[i], lons2[i]);
            let (sa, ca) = sincosd(az);
            gn += weights[i] * s * ca;
            ge += weights[i] * s * sa;
        }
        assert!(f_hypot(gn, ge) < 1e-6, "non-zero gradient: ({gn}, {ge})");
    }

    #[test]
    fn geometric_median_interior_and_vertex_dominance() {
        // Vertex dominance: weight 10 at P0 dominates weights 1,1,1 -> exact median IS P0!
        let lats = [36.85, 50.80, 40.71, 48.85];
        let lons = [-76.29, -1.09, -74.01, 2.35];
        let w_dom = [10.0, 1.0, 1.0, 1.0];
        let (la, lo, _) = geodesic_median_wgs84(&lats, &lons, Some(&w_dom), 1e-10, 100);
        assert!((la - 36.85).abs() < 1e-11 && (lo - (-76.29)).abs() < 1e-11);

        // Interior unweighted median: verify exact KKT zero unit-vector sum!
        let (la2, lo2, mean_d) = geodesic_median_wgs84(&lats, &lons, None, 1e-10, 100);
        let (mut rn, mut re) = (0.0, 0.0);
        for i in 0..lats.len() {
            let (az, _, s) = geodesic_inverse_scalar(la2, lo2, lats[i], lons[i]);
            assert!(s > 0.0);
            let (sa, ca) = sincosd(az);
            rn += ca;
            re += sa;
        }
        assert!(f_hypot(rn, re) < 1e-8 && mean_d > 0.0);
    }

    #[cfg(any(feature = "std", feature = "alloc"))]
    #[test]
    fn enclosing_circle_covers_all_and_is_minimal() {
        let lats = [34.0, 40.7, 41.8, 29.7, 47.6, 25.8, 39.7];
        let lons = [-118.2, -74.0, -87.6, -95.4, -122.3, -80.2, -105.0];
        let (clat, clon, rad) = geodesic_enclosing_circle_wgs84(&lats, &lons);
        let mut on_boundary = 0usize;
        for i in 0..lats.len() {
            let d = geodesic_distance_scalar(clat, clon, lats[i], lons[i]);
            assert!(
                d <= rad + 1e-5,
                "point {i} outside circle: d={d} > rad={rad}"
            );
            if (rad - d).abs() < 1e-3 {
                on_boundary += 1;
            }
        }
        assert!(
            on_boundary >= 2,
            "expected >= 2 support points, got {on_boundary}"
        );

        // Perturbing the center in any cardinal direction by 100 m must increase max distance!
        for azi in [0.0, 90.0, 180.0, 270.0] {
            let (pla, plo, _) = geodesic_direct_scalar(clat, clon, azi, 100.0);
            let max_d = (0..lats.len())
                .map(|i| geodesic_distance_scalar(pla, plo, lats[i], lons[i]))
                .fold(0.0_f64, f64::max);
            assert!(max_d > rad, "not minimal along azi={azi}: {max_d} <= {rad}");
        }
    }

    #[test]
    fn cpa_exact_collision_and_miss() {
        // Symmetric collision: two vessels start at (0, -1) heading 45 deg and (0, +1) heading 315 deg
        // at identical speed 100 m/s -> exact collision (dist == 0)!
        let (t, d, la1, lo1, la2, lo2) = geodesic_cpa_scalar(
            0.0,
            -1.0,
            45.0,
            100.0,
            0.0,
            1.0,
            315.0,
            100.0,
            0.0,
            Some(5000.0),
        );
        assert!(t > 1_500.0 && t < 1_650.0, "t={t}");
        assert!(d < 1e-6, "expected exact collision, got d={d}");
        assert!((la1 - la2).abs() < 1e-10 && (lo1 - lo2).abs() < 1e-10);

        // Rhumb CPA miss: verify D(t_cpa) <= D(t_cpa +- 1 s)
        let (tr, dr, _, _, _, _) = rhumb_cpa_scalar(
            35.0,
            -75.0,
            70.0,
            20.0,
            36.0,
            -74.0,
            200.0,
            15.0,
            0.0,
            Some(10_000.0),
        );
        assert!(tr > 0.0 && tr < 10_000.0 && dr > 0.0);
        for dt in [-1.0, 1.0] {
            let (p1a, p1o) = rhumb_direct_scalar(35.0, -75.0, 70.0, 20.0 * (tr + dt));
            let (p2a, p2o) = rhumb_direct_scalar(36.0, -74.0, 200.0, 15.0 * (tr + dt));
            let dp = geodesic_distance_scalar(p1a, p1o, p2a, p2o);
            assert!(dp >= dr - 1e-9);
        }
    }
}
