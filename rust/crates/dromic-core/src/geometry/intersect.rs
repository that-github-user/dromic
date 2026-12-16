//! Native Rust WGS84 geodesic intersection and finite geodesic segment intersection solvers.
//!
//! Solves for the closest primary intersection minimizing `|s1| + |s2|` via analytic
//! unit-sphere seeding and step-clamped 2-D tangent Newton iteration over precomputed
//! `GeodLineState` trajectories, achieving `<= 8.7 nanometers` residual on well-conditioned
//! crossings.
//!
//! Preserved edge-case invariants:
//! - B3 3-D collinearity check `||n1 x n2|| <= 1e-12` (including poles with distinct longitudes).
//! - B4 scale-aware convergence `max(1e-9, 2e-15 * (|s1| + |s2|))` plus stagnation exit.
//! - 2-seed near-antipodal ambiguity fallback (for both infinite geodesics and finite segments).
//! - Finite segment endpoint tolerance `[-1e-6, leg_len + 1e-6]` clamped cleanly to `[0, leg_len]`.
//! - Grazing non-convergence (`residual > 1e-6 m`), invalid domain inputs, or degenerate legs
//!   return `(NaN, NaN, NaN, NaN)` without panicking.

use core::f64::consts::PI;

use crate::geodesic::scalar::{geodesic_distance_scalar, geodesic_inverse_scalar};
use crate::geometry::{R_MEAN_WGS84, Wgs84GeodLine};
use crate::math::{canon_zero, f_atan2, f_sqrt, rem360_ieee, sincosd, sincosd_lat, wrap_lon180};
use crate::pool::{ExecOpts, run_with_opts};

const MAX_STEP_M: f64 = 5_000_000.0;
const INTERSECT_RESIDUAL_MAX_M: f64 = 1e-6;
const PRIMARY_COST_EARLY_EXIT_M: f64 = 18_500_000.0;
const SEG_TOL_M: f64 = 1e-6;
const SEG_AMBIG_DIST_M: f64 = 0.45 * PI * R_MEAN_WGS84;
const COLLINEAR_CROSS_TOL: f64 = 1e-12;

/// Exact unit-sphere orthonormal frame `(v, t, n = v x t)` at `(lat_deg, lon_deg, az_deg)`.
///
/// Uses `sincosd_lat` and `sincosd` so poles (`cos(+-90) == 0`) and huge longitudes/azimuths
/// (e.g. `3.6e18` deg) retain full precision.
#[inline]
fn sphere_frame_scalar(lat_deg: f64, lon_deg: f64, az_deg: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let (sp, cp) = sincosd_lat(lat_deg);
    let (sl, cl) = sincosd(lon_deg);
    let (sa, ca) = sincosd(az_deg);

    let v = [cp * cl, cp * sl, sp];
    let enx = -sp * cl;
    let eny = -sp * sl;
    let enz = cp;
    let eex = -sl;
    let eey = cl;

    let t = [ca * enx + sa * eex, ca * eny + sa * eey, ca * enz];
    let n = [sa * enx - ca * eex, sa * eny - ca * eey, sa * enz];
    (v, t, n)
}

#[inline]
fn cross_norm(n1: [f64; 3], n2: [f64; 3]) -> ([f64; 3], f64) {
    let c = [
        n1[1] * n2[2] - n1[2] * n2[1],
        n1[2] * n2[0] - n1[0] * n2[2],
        n1[0] * n2[1] - n1[1] * n2[0],
    ];
    let norm = f_sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    (c, norm)
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// B3 3-D collinearity norm `||n1 x n2||` evaluated at two `(lat, lon, az)` states.
#[inline]
fn normals_cross_norm(la1: f64, lo1: f64, az1: f64, la2: f64, lo2: f64, az2: f64) -> f64 {
    let (_, _, n1) = sphere_frame_scalar(la1, lo1, az1);
    let (_, _, n2) = sphere_frame_scalar(la2, lo2, az2);
    cross_norm(n1, n2).1
}

/// Step-clamped 2-D tangent Newton with B4 scale-aware convergence & stagnation exit.
///
/// Returns `(residual_m, lat, lon, s1, s2)` or all `NaN`s on failure/collinearity.
#[inline]
fn intersect_newton_lines(
    line1: &Wgs84GeodLine,
    offset1: f64,
    line2: &Wgs84GeodLine,
    offset2: f64,
    mut u1: f64,
    mut u2: f64,
) -> (f64, f64, f64, f64, f64) {
    let mut prev_d = f64::INFINITY;

    for _ in 0..32 {
        let s1 = offset1 + u1;
        let s2 = offset2 + u2;
        let (x1la, x1lo, b1) = line1.position_scalar(s1);
        let (x2la, x2lo, b2) = line2.position_scalar(s2);
        let (a12, a2f, d_last) = geodesic_inverse_scalar(x1la, x1lo, x2la, x2lo);
        if !d_last.is_finite() {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }

        // B4 scale-aware float64 noise floor + stagnation safeguard
        let tol_d = (2e-15 * (s1.abs() + s2.abs())).max(1e-9);
        if d_last <= tol_d || (d_last <= 1e-7 && d_last >= prev_d) {
            if normals_cross_norm(x1la, x1lo, b1, x2la, x2lo, b2) <= COLLINEAR_CROSS_TOL {
                return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
            }
            return (d_last, x1la, x1lo, u1, u2);
        }
        prev_d = d_last;

        // Parallel transport tangent u2 from x2 back to x1 along geodesic x1 -> x2
        let (u1x, u1y) = sincosd(b1);
        let (u2x, u2y) = sincosd(b2 - (a2f - a12));
        let (sa12, ca12) = sincosd(a12);
        let px = d_last * sa12;
        let py = d_last * ca12;

        let det = -u1x * u2y + u2x * u1y;
        if det.abs() < 1e-14 {
            break;
        }
        let mut t1 = (-px * u2y + u2x * py) / det;
        let mut t2 = (u1x * py - u1y * px) / det;
        if !(t1.is_finite() && t2.is_finite()) {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }

        let max_t = t1.abs().max(t2.abs());
        if max_t > MAX_STEP_M {
            let sc = MAX_STEP_M / max_t;
            t1 *= sc;
            t2 *= sc;
        }
        u1 += t1;
        u2 += t2;
    }

    if u1.is_finite() && u2.is_finite() {
        let (x1la, x1lo, b1) = line1.position_scalar(offset1 + u1);
        let (x2la, x2lo, b2) = line2.position_scalar(offset2 + u2);
        let d_final = geodesic_distance_scalar(x1la, x1lo, x2la, x2lo);
        if d_final.is_finite()
            && d_final <= INTERSECT_RESIDUAL_MAX_M
            && normals_cross_norm(x1la, x1lo, b1, x2la, x2lo, b2) <= COLLINEAR_CROSS_TOL
        {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        return (d_final, x1la, x1lo, u1, u2);
    }
    (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
}

/// Find the closest primary intersection `(lat, lon, s1, s2)` of two infinite WGS84 geodesics.
///
/// Minimizes `|s1| + |s2|`. Returns `(NaN, NaN, NaN, NaN)` on invalid domain inputs,
/// collinear/coincident geodesics (`||n1 x n2|| <= 1e-12`), or grazing non-convergence
/// (`residual > 1e-6 m`).
#[inline]
pub fn geodesic_intersect_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
) -> (f64, f64, f64, f64) {
    if !(lat1.abs() <= 90.0
        && lat2.abs() <= 90.0
        && lon1.is_finite()
        && lon2.is_finite()
        && azi1.is_finite()
        && azi2.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let (v1, t1, n1) = sphere_frame_scalar(lat1, lon1, azi1);
    let (v2, t2, n2) = sphere_frame_scalar(lat2, lon2, azi2);
    let (c, nx) = cross_norm(n1, n2);

    // B3 coincident-start check using 3-D `||n1 x n2||` so poles with distinct lons work cleanly.
    let lo1_r = if (-180.0..=180.0).contains(&lon1) {
        lon1
    } else {
        rem360_ieee(lon1)
    };
    let lo2_r = if (-180.0..=180.0).contains(&lon2) {
        lon2
    } else {
        rem360_ieee(lon2)
    };
    if (lat1 - lat2).abs() < 1e-7
        && (lat1.abs() >= 89.999_999_9 || rem360_ieee(lo2_r - lo1_r).abs() < 1e-7)
    {
        let d0 = geodesic_distance_scalar(lat1, lon1, lat2, lon2);
        if d0 <= 1e-12 {
            if nx <= COLLINEAR_CROSS_TOL {
                return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
            }
            return (canon_zero(lat1), wrap_lon180(lon1), 0.0, 0.0);
        }
    }

    let (n_seeds, seeds) = if nx >= 1e-14 {
        let inv_nx = 1.0 / nx;
        let u = [c[0] * inv_nx, c[1] * inv_nx, c[2] * inv_nx];
        let d1t = dot3(u, t1);
        let d1v = dot3(u, v1);
        let d2t = dot3(u, t2);
        let d2v = dot3(u, v2);

        let s1_a = R_MEAN_WGS84 * f_atan2(d1t, d1v);
        let s2_a = R_MEAN_WGS84 * f_atan2(d2t, d2v);
        let s1_b = R_MEAN_WGS84 * f_atan2(-d1t, -d1v);
        let s2_b = R_MEAN_WGS84 * f_atan2(-d2t, -d2v);

        if s1_a.abs() + s2_a.abs() <= s1_b.abs() + s2_b.abs() {
            (2usize, [(s1_a, s2_a), (s1_b, s2_b)])
        } else {
            (2usize, [(s1_b, s2_b), (s1_a, s2_a)])
        }
    } else {
        (1usize, [(0.0, 0.0), (0.0, 0.0)])
    };

    let line1 = Wgs84GeodLine::new(lat1, lon1, azi1);
    let line2 = Wgs84GeodLine::new(lat2, lon2, azi2);

    let mut best: Option<(f64, f64, f64, f64, f64)> = None;
    for (idx_s, &(s1_0, s2_0)) in seeds[..n_seeds].iter().enumerate() {
        let (d_fin, x1la, x1lo, s1_r, s2_r) =
            intersect_newton_lines(&line1, 0.0, &line2, 0.0, s1_0, s2_0);
        if d_fin.is_finite() && d_fin <= INTERSECT_RESIDUAL_MAX_M {
            let cost = s1_r.abs() + s2_r.abs();
            if best.is_none_or(|b| cost < b.0) {
                best = Some((cost, x1la, x1lo, s1_r, s2_r));
            }
            if idx_s == 0 && cost <= PRIMARY_COST_EARLY_EXIT_M {
                break;
            }
        }
    }

    match best {
        Some((_, lat_r, lon_r, s1_r, s2_r)) => (
            canon_zero(lat_r),
            wrap_lon180(lon_r),
            canon_zero(s1_r),
            canon_zero(s2_r),
        ),
        None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
    }
}

/// Find the intersection `(lat, lon, s1, s2)` of two finite WGS84 geodesic segments.
///
/// Uses midpoint-centered 3-D spherical seeding with 2-seed near-antipodal fallback and
/// endpoint tolerance `[-1e-6, leg_len + 1e-6]` clamped to `[0, leg_len]`.
/// Returns `(NaN, NaN, NaN, NaN)` when disjoint, invalid, degenerate, or collinear.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_segment_intersect_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    lat4: f64,
    lon4: f64,
) -> (f64, f64, f64, f64) {
    if !(lat1.abs() <= 90.0
        && lat2.abs() <= 90.0
        && lat3.abs() <= 90.0
        && lat4.abs() <= 90.0
        && lon1.is_finite()
        && lon2.is_finite()
        && lon3.is_finite()
        && lon4.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let (az1, _, s12_a) = geodesic_inverse_scalar(lat1, lon1, lat2, lon2);
    let (az2, _, s12_b) = geodesic_inverse_scalar(lat3, lon3, lat4, lon4);
    if !(s12_a.is_finite()
        && s12_b.is_finite()
        && s12_a > 0.0
        && s12_b > 0.0
        && az1.is_finite()
        && az2.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let half_a = 0.5 * s12_a;
    let half_b = 0.5 * s12_b;
    let seg1_full = Wgs84GeodLine::new(lat1, lon1, az1);
    let seg2_full = Wgs84GeodLine::new(lat3, lon3, az2);
    let (m1_la, m1_lo, m1_az) = seg1_full.position_scalar(half_a);
    let (m2_la, m2_lo, m2_az) = seg2_full.position_scalar(half_b);

    let (v1, t1, n1) = sphere_frame_scalar(m1_la, m1_lo, m1_az);
    let (v2, t2, n2) = sphere_frame_scalar(m2_la, m2_lo, m2_az);
    let (c, nx) = cross_norm(n1, n2);

    let m1_lo_r = if (-180.0..=180.0).contains(&m1_lo) {
        m1_lo
    } else {
        rem360_ieee(m1_lo)
    };
    let m2_lo_r = if (-180.0..=180.0).contains(&m2_lo) {
        m2_lo
    } else {
        rem360_ieee(m2_lo)
    };
    if (m1_la - m2_la).abs() < 1e-7
        && (m1_la.abs() >= 89.999_999_9 || rem360_ieee(m2_lo_r - m1_lo_r).abs() < 1e-7)
    {
        let d0 = geodesic_distance_scalar(m1_la, m1_lo, m2_la, m2_lo);
        if d0 <= 1e-12 {
            if nx <= COLLINEAR_CROSS_TOL {
                return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
            }
            return (
                canon_zero(m1_la),
                wrap_lon180(m1_lo),
                canon_zero(half_a),
                canon_zero(half_b),
            );
        }
    }

    if nx < 1e-14 {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let inv_nx = 1.0 / nx;
    let u = [c[0] * inv_nx, c[1] * inv_nx, c[2] * inv_nx];
    let d1t = dot3(u, t1);
    let d1v = dot3(u, v1);
    let d2t = dot3(u, t2);
    let d2v = dot3(u, v2);

    let u1_a = R_MEAN_WGS84 * f_atan2(d1t, d1v);
    let u2_a = R_MEAN_WGS84 * f_atan2(d2t, d2v);
    let u1_b = R_MEAN_WGS84 * f_atan2(-d1t, -d1v);
    let u2_b = R_MEAN_WGS84 * f_atan2(-d2t, -d2v);

    let seeds = if u1_a.abs() + u2_a.abs() <= u1_b.abs() + u2_b.abs() {
        [(u1_a, u2_a), (u1_b, u2_b)]
    } else {
        [(u1_b, u2_b), (u1_a, u2_a)]
    };

    let mut best: Option<(f64, f64, f64, f64, f64)> = None;
    for (idx_s, &(u1_0, u2_0)) in seeds.iter().enumerate() {
        if idx_s == 1 && best.is_some() {
            break;
        }
        if idx_s == 1 && (u1_0.abs() > half_a + 300_000.0 || u2_0.abs() > half_b + 300_000.0) {
            continue;
        }
        let (d_fin, x1la, x1lo, u1_r, u2_r) =
            intersect_newton_lines(&seg1_full, half_a, &seg2_full, half_b, u1_0, u2_0);
        if d_fin.is_finite() && d_fin <= INTERSECT_RESIDUAL_MAX_M {
            let s1_r = u1_r + half_a;
            let s2_r = u2_r + half_b;
            if (-SEG_TOL_M..=s12_a + SEG_TOL_M).contains(&s1_r)
                && (-SEG_TOL_M..=s12_b + SEG_TOL_M).contains(&s2_r)
            {
                let s1_c = s1_r.clamp(0.0, s12_a);
                let s2_c = s2_r.clamp(0.0, s12_b);
                let cost = u1_r.abs() + u2_r.abs();
                if best.is_none_or(|b| cost < b.0) {
                    best = Some((cost, x1la, x1lo, s1_c, s2_c));
                }
                if idx_s == 0
                    && u1_r.abs().max(u2_r.abs()) <= SEG_AMBIG_DIST_M
                    && half_a.max(half_b) <= 8_500_000.0
                {
                    break;
                }
            }
        }
    }

    match best {
        Some((_, lat_r, lon_r, s1_c, s2_c)) => (
            canon_zero(lat_r),
            wrap_lon180(lon_r),
            canon_zero(s1_c),
            canon_zero(s2_c),
        ),
        None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
    }
}

/// Batch WGS84 geodesic intersection (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_intersect_batch(
    lat1: &[f64],
    lon1: &[f64],
    azi1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    azi2: &[f64],
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s1: &mut [f64],
    out_s2: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(azi1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(azi2.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s1.len())
        .min(out_s2.len());
    if n == 0 {
        return;
    }

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_lat[..n]
                .par_chunks_mut(tile)
                .zip(out_lon[..n].par_chunks_mut(tile))
                .zip(out_s1[..n].par_chunks_mut(tile))
                .zip(out_s2[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), s1_blk), s2_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, s1, s2) = geodesic_intersect_scalar(
                            lat1[i], lon1[i], azi1[i], lat2[i], lon2[i], azi2[i],
                        );
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        s1_blk[j] = s1;
                        s2_blk[j] = s2;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, s1, s2) =
                geodesic_intersect_scalar(lat1[i], lon1[i], azi1[i], lat2[i], lon2[i], azi2[i]);
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s1[i] = s1;
            out_s2[i] = s2;
        }
    });
}

/// Batch finite WGS84 geodesic segment intersection (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_segment_intersect_batch(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    lat3: &[f64],
    lon3: &[f64],
    lat4: &[f64],
    lon4: &[f64],
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s1: &mut [f64],
    out_s2: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(lat3.len())
        .min(lon3.len())
        .min(lat4.len())
        .min(lon4.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s1.len())
        .min(out_s2.len());
    if n == 0 {
        return;
    }

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_lat[..n]
                .par_chunks_mut(tile)
                .zip(out_lon[..n].par_chunks_mut(tile))
                .zip(out_s1[..n].par_chunks_mut(tile))
                .zip(out_s2[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), s1_blk), s2_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, s1, s2) = geodesic_segment_intersect_scalar(
                            lat1[i], lon1[i], lat2[i], lon2[i], lat3[i], lon3[i], lat4[i], lon4[i],
                        );
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        s1_blk[j] = s1;
                        s2_blk[j] = s2;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, s1, s2) = geodesic_segment_intersect_scalar(
                lat1[i], lon1[i], lat2[i], lon2[i], lat3[i], lon3[i], lat4[i], lon4[i],
            );
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s1[i] = s1;
            out_s2[i] = s2;
        }
    });
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{vec, vec::Vec};

    use super::*;
    use crate::geodesic::scalar::geodesic_direct_scalar;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            lo + (hi - lo) * u
        }
    }

    #[test]
    fn intersect_accuracy_b3_b4_and_edge_cases() {
        // Symmetric equator crossing
        let (lat, lon, s1, s2) = geodesic_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
        assert!((lat - 1.006_619_1).abs() < 1e-4);
        assert!((lon - 1.0).abs() < 1e-12);
        let (p1_la, p1_lo, _) = geodesic_direct_scalar(0.0, 0.0, 45.0, s1);
        let (p2_la, p2_lo, _) = geodesic_direct_scalar(0.0, 2.0, 315.0, s2);
        assert!(geodesic_distance_scalar(p1_la, p1_lo, p2_la, p2_lo) <= 8.7e-9);

        // 60 stratified crossings: residual <= 8.7 nanometers
        let mut rng = SplitMix64(2026_1212);
        let mut max_res = 0.0_f64;
        for _ in 0..60 {
            let tx = rng.uniform(-80.0, 80.0);
            let tlon = rng.uniform(-180.0, 180.0);
            let a1 = rng.uniform(0.0, 360.0);
            let delta = rng.uniform(10.0, 170.0);
            let a2 = (a1 + delta) % 360.0;
            let s1_true = rng.uniform(-4_000_000.0, 4_000_000.0);
            let s2_true = rng.uniform(-4_000_000.0, 4_000_000.0);

            let (la1, lo1, az1_at_1) = geodesic_direct_scalar(tx, tlon, a1, -s1_true);
            let (la2, lo2, az2_at_2) = geodesic_direct_scalar(tx, tlon, a2, -s2_true);
            let (ilat, ilon, rs1, rs2) =
                geodesic_intersect_scalar(la1, lo1, az1_at_1, la2, lo2, az2_at_2);

            assert!(ilat.is_finite() && ilon.is_finite());
            assert!((-180.0..180.0).contains(&ilon));
            let (q1_la, q1_lo, _) = geodesic_direct_scalar(la1, lo1, az1_at_1, rs1);
            let (q2_la, q2_lo, _) = geodesic_direct_scalar(la2, lo2, az2_at_2, rs2);
            let res_m = geodesic_distance_scalar(q1_la, q1_lo, q2_la, q2_lo);
            max_res = max_res.max(res_m);
            assert!(res_m <= 8.7e-9, "residual too large: {res_m} m");
            assert!(rs1.abs() + rs2.abs() <= s1_true.abs() + s2_true.abs() + 1e-3);
        }
        assert!(max_res <= 8.7e-9);

        // Coincident start across antimeridian -> canonical (lat1, -180.0, 0.0, 0.0)
        let (la_c, lo_c, s1_c, s2_c) =
            geodesic_intersect_scalar(35.0, 180.0, 30.0, 35.0, -180.0, 120.0);
        assert_eq!((la_c, lo_c, s1_c, s2_c), (35.0, -180.0, 0.0, 0.0));

        // B3: perpendicular meridians at North Pole intersect AT the pole
        let (lp, op, sp1, sp2) = geodesic_intersect_scalar(90.0, 0.0, 180.0, 90.0, 90.0, 180.0);
        assert_eq!(lp, 90.0);
        assert!(op.is_finite() && sp1 == 0.0 && sp2 == 0.0);

        // B3: collinear meridians at North Pole -> NaN
        let c_pole = geodesic_intersect_scalar(90.0, 0.0, 0.0, 90.0, 90.0, 90.0);
        assert!(c_pole.0.is_nan() && c_pole.1.is_nan() && c_pole.2.is_nan() && c_pole.3.is_nan());

        // B3: collinear equator and shifted oblique geodesic -> NaN
        let c_eq = geodesic_intersect_scalar(0.0, 0.0, 90.0, 0.0, 10.0, 90.0);
        assert!(c_eq.0.is_nan());
        let c_opp = geodesic_intersect_scalar(0.0, 0.0, 90.0, 0.0, 0.0, 270.0);
        assert!(c_opp.0.is_nan());
        let (ob_la, ob_lo, ob_az) = geodesic_direct_scalar(45.0, 0.0, 45.0, 100_000.0);
        let c_ob = geodesic_intersect_scalar(45.0, 0.0, 45.0, ob_la, ob_lo, ob_az);
        assert!(c_ob.0.is_nan());

        // Huge lon (3.6e18) and huge azimuths (360e12 + 45, 360e14)
        let r_i = geodesic_intersect_scalar(0.0, 0.0, 45.0, 0.0, 10.0, 315.0);
        let b_i = geodesic_intersect_scalar(0.0, 3.6e18, 360e12 + 45.0, 0.0, 10.0, 315.0);
        assert!((b_i.0 - r_i.0).abs() < 1e-11 && (b_i.1 - r_i.1).abs() < 1e-11);
        let r_z = geodesic_intersect_scalar(0.0, 0.0, 0.0, 10.0, 10.0, 270.0);
        let b_z = geodesic_intersect_scalar(0.0, 3.6e18, 360e14, 10.0, 10.0, 270.0);
        assert!((b_z.0 - r_z.0).abs() < 1e-11 && (b_z.1 - r_z.1).abs() < 1e-11);

        // B3: perpendicular vs collinear meridians at South Pole
        let (sp_l, sp_o, sp_s1, sp_s2) =
            geodesic_intersect_scalar(-90.0, 10.0, 0.0, -90.0, 100.0, 0.0);
        assert_eq!(sp_l, -90.0);
        assert!(sp_o.is_finite() && sp_s1 == 0.0 && sp_s2 == 0.0);
        let c_spole = geodesic_intersect_scalar(-90.0, 0.0, 0.0, -90.0, 90.0, 270.0);
        assert!(c_spole.0.is_nan());

        // Near-antipodal 2-seed primary selection (|s1| + |s2| > 18.5 Mm)
        let (na_la, na_lo, na_s1, na_s2) =
            geodesic_intersect_scalar(0.0, 0.0, 45.0, 0.0, 179.0, 315.0);
        assert!(na_la.is_finite() && na_lo.is_finite());
        let (q1a, q1o, _) = geodesic_direct_scalar(0.0, 0.0, 45.0, na_s1);
        let (q2a, q2o, _) = geodesic_direct_scalar(0.0, 179.0, 315.0, na_s2);
        assert!(geodesic_distance_scalar(q1a, q1o, q2a, q2o) <= 8.7e-9);

        // Domain invalid -> NaN
        let bad = geodesic_intersect_scalar(95.0, 0.0, 45.0, 0.0, 1.0, 315.0);
        assert!(bad.0.is_nan() && bad.1.is_nan() && bad.2.is_nan() && bad.3.is_nan());

        // Empty batch n == 0 must not panic
        geodesic_intersect_batch(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            ExecOpts::default(),
        );
        geodesic_segment_intersect_batch(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            ExecOpts::default(),
        );
    }

    #[test]
    fn segment_intersect_and_batch_1t_mt_determinism() {
        // 1. X-cross
        let (xl, xo, xs1, xs2) =
            geodesic_segment_intersect_scalar(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0);
        assert!(xl.abs() < 1e-12 && xo.abs() < 1e-12 && xs1 > 0.0 && xs2 > 0.0);

        // 2. Disjoint
        let d = geodesic_segment_intersect_scalar(0.0, 0.0, 0.0, 5.0, 10.0, 0.0, 10.0, 5.0);
        assert!(d.0.is_nan() && d.1.is_nan() && d.2.is_nan() && d.3.is_nan());

        // 3. T-endpoint
        let (tl, to, _, ts2) =
            geodesic_segment_intersect_scalar(0.0, -5.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0);
        assert!(tl.abs() < 1e-12 && to.abs() < 1e-12 && ts2.abs() < 1e-6);

        // 4. Antimeridian cross
        let (al, ao, _, _) =
            geodesic_segment_intersect_scalar(-5.0, 178.0, 5.0, -178.0, 5.0, 178.0, -5.0, -178.0);
        assert!(al.abs() < 1e-10 && (ao.abs() - 180.0).abs() < 1e-10);

        // 5. 15 Mm segment crossing near endpoint (2-seed fallback)
        let (az_l, _, _) = geodesic_inverse_scalar(0.0, 0.0, 0.0, 135.0);
        let (e_la, e_lo, _) = geodesic_direct_scalar(0.0, 0.0, az_l, 15_000_000.0);
        let (ll, lo, ls1, _) =
            geodesic_segment_intersect_scalar(0.0, 0.0, e_la, e_lo, -5.0, 130.0, 5.0, 130.0);
        assert!(ll.abs() < 1e-8 && (lo - 130.0).abs() < 1e-8 && ls1 > 14_000_000.0);

        // 6. 19.9 Mm near-antipodal segment
        let (na_la, na_lo, _) = geodesic_direct_scalar(0.0, 0.0, 90.0, 19_900_000.0);
        let (nl, no, _, _) =
            geodesic_segment_intersect_scalar(0.0, 0.0, na_la, na_lo, -5.0, 90.0, 5.0, 90.0);
        assert!(nl.abs() < 1e-8 && (no - 90.0).abs() < 1e-8);

        // 7. North Pole cross
        let (pl, _, _, _) =
            geodesic_segment_intersect_scalar(80.0, 0.0, 80.0, 180.0, 80.0, 90.0, 80.0, -90.0);
        assert!((pl - 90.0).abs() < 1e-9);

        // 8. Collinear overlap -> NaN
        let co = geodesic_segment_intersect_scalar(0.0, 0.0, 0.0, 10.0, 0.0, 5.0, 0.0, 15.0);
        assert!(co.0.is_nan());

        // 9. Batch 0-ULP 1T == MT parity (intersect & segment_intersect)
        let mut rng = SplitMix64(407);
        let n = 256;
        let la1: Vec<f64> = (0..n).map(|_| rng.uniform(-60.0, 60.0)).collect();
        let lo1: Vec<f64> = (0..n).map(|_| rng.uniform(-180.0, 180.0)).collect();
        let az1: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 360.0)).collect();
        let la2: Vec<f64> = (0..n).map(|_| rng.uniform(-60.0, 60.0)).collect();
        let lo2: Vec<f64> = (0..n).map(|_| rng.uniform(-180.0, 180.0)).collect();
        let az2: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 360.0)).collect();

        let (mut la_1t, mut lo_1t, mut s1_1t, mut s2_1t) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut la_mt, mut lo_mt, mut s1_mt, mut s2_mt) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let par_opts = ExecOpts {
            parallel: true,
            parallel_threshold: 16,
            threads: Some(4),
        };
        geodesic_intersect_batch(
            &la1,
            &lo1,
            &az1,
            &la2,
            &lo2,
            &az2,
            &mut la_1t,
            &mut lo_1t,
            &mut s1_1t,
            &mut s2_1t,
            ExecOpts::SERIAL,
        );
        geodesic_intersect_batch(
            &la1, &lo1, &az1, &la2, &lo2, &az2, &mut la_mt, &mut lo_mt, &mut s1_mt, &mut s2_mt,
            par_opts,
        );
        for i in 0..n {
            assert_eq!(la_1t[i].to_bits(), la_mt[i].to_bits());
            assert_eq!(lo_1t[i].to_bits(), lo_mt[i].to_bits());
            assert_eq!(s1_1t[i].to_bits(), s1_mt[i].to_bits());
            assert_eq!(s2_1t[i].to_bits(), s2_mt[i].to_bits());
        }

        let la3: Vec<f64> = (0..n).map(|_| rng.uniform(-60.0, 60.0)).collect();
        let lo3: Vec<f64> = (0..n).map(|_| rng.uniform(-180.0, 180.0)).collect();
        let la4: Vec<f64> = (0..n).map(|_| rng.uniform(-60.0, 60.0)).collect();
        let lo4: Vec<f64> = (0..n).map(|_| rng.uniform(-180.0, 180.0)).collect();
        geodesic_segment_intersect_batch(
            &la1,
            &lo1,
            &la2,
            &lo2,
            &la3,
            &lo3,
            &la4,
            &lo4,
            &mut la_1t,
            &mut lo_1t,
            &mut s1_1t,
            &mut s2_1t,
            ExecOpts::SERIAL,
        );
        geodesic_segment_intersect_batch(
            &la1, &lo1, &la2, &lo2, &la3, &lo3, &la4, &lo4, &mut la_mt, &mut lo_mt, &mut s1_mt,
            &mut s2_mt, par_opts,
        );
        for i in 0..n {
            assert_eq!(la_1t[i].to_bits(), la_mt[i].to_bits());
            assert_eq!(lo_1t[i].to_bits(), lo_mt[i].to_bits());
            assert_eq!(s1_1t[i].to_bits(), s1_mt[i].to_bits());
            assert_eq!(s2_1t[i].to_bits(), s2_mt[i].to_bits());
        }
    }
}
