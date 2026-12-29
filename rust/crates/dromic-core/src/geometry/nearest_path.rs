//! Full native Rust nearest-leg-on-polyline solvers (`geodesic_nearest_on_path` and
//! `rhumb_nearest_on_path`) with SIMD Prolate-Spheroid / Schur-Bow ECEF prefiltering.
//!
//! For every polyline leg connecting ECEF endpoints `a` and `b` with chord `c = ||b - a||_2`
//! and arc-length upper bound `L`:
//! - **Geodesic legs**: Schur's Bow Lemma with WGS84 minimum radius of curvature
//!   `R_min = b^2 / a` yields `L <= 2 * R_min * arcsin(c / (2 * R_min))` for `c <= 12.5 Mm`
//!   (zero inverse calls), and `delta = +inf` above `12.5 Mm` so trans-hemispheric legs are
//!   never pruned.
//! - **Rhumb legs**: Exact rhumb leg lengths `L` from `rhumb_leg_lengths_f64` yield
//!   `delta = 0.5 * sqrt(max(0, L^2 - c^2))`, handling spiraling high-latitude legs with
//!   provably **zero false eliminations**.
//!
//! Preserved edge-case safeguards:
//! - Longitudes reduced via `wrap_lon180` before ECEF trig (retains full precision at `3.6e18`).
//! - Wrap-equivalent / duplicate zero-length legs (e.g. `(30, 0) -> (30, 360)`) never poison
//!   with `NaN` — they fall back cleanly to exact `geodesic_distance_scalar(V_k, Q)` with
//!   `atd = 0.0`.
//! - Invalid query points or all-invalid polylines return `(-1, NaN, NaN)` without panicking.
//! - Exact deterministic tie-breaking (smaller leg index wins) guarantees `0-ULP`
//!   `scalar == batch == 1T == MT` and cross-ISA determinism.

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{vec, vec::Vec};

#[cfg(any(feature = "std", feature = "alloc"))]
use crate::constants::{WGS84_A, WGS84_B};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::geodesic::scalar::geodesic_distance_scalar;
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::geometry::geodesic_foot::{FromLeg, Leg};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::geometry::lanes::single;
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::geometry::rhumb_foot::{FromRhumbLeg, RhumbLeg};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::math::{canon_zero, f_asin, f_sqrt};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::nearest_rhumb::{PREFILTER_SLACK_M, latlon_to_ecef_wgs84};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::pool::{ExecOpts, run_with_opts};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::rhumb::matrix::rhumb_leg_lengths_f64;
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::simd::{SimdF64, SimdKernel, dispatch};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::spatial::SegmentBvh;

/// Minimum WGS84 radius of curvature `R_min = b^2 / a` in meters for Schur's Bow Lemma.
#[cfg(any(feature = "std", feature = "alloc"))]
const SCHUR_R_MIN: f64 = (WGS84_B * WGS84_B) / WGS84_A;
/// `2 * R_min` in meters (`~12.6709 Mm > 12.5 Mm`).
#[cfg(any(feature = "std", feature = "alloc"))]
const SCHUR_TWO_R_MIN: f64 = 2.0 * SCHUR_R_MIN;
/// Chord cutoff (`12.5 Mm`): legs longer than this receive `delta = +inf` (never pruned).
#[cfg(any(feature = "std", feature = "alloc"))]
const SCHUR_CHORD_CUTOFF: f64 = 12_500_000.0;

#[cfg(any(feature = "std", feature = "alloc"))]
struct PolylineEcef {
    m_legs: usize,
    leg_valid: Vec<bool>,
    ax: Vec<f64>,
    ay: Vec<f64>,
    az: Vec<f64>,
    ux: Vec<f64>,
    uy: Vec<f64>,
    uz: Vec<f64>,
    inv_c2: Vec<f64>,
    au: Vec<f64>,
    delta: Vec<f64>,
    invalid_pad: Vec<f64>,
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn build_polyline_ecef(
    lats: &[f64],
    lons: &[f64],
    rhumb_lengths: Option<&[f64]>,
) -> (PolylineEcef, bool) {
    let m_verts = lats.len();
    let m_legs = m_verts - 1;
    let mut v_valid = vec![false; m_verts];
    let mut vx = vec![0.0; m_verts];
    let mut vy = vec![0.0; m_verts];
    let mut vz = vec![0.0; m_verts];

    for i in 0..m_verts {
        let la = lats[i];
        let lo = lons[i];
        if la.abs() <= 90.0 && lo.is_finite() {
            v_valid[i] = true;
            let (x, y, z) = latlon_to_ecef_wgs84(la, lo);
            vx[i] = x;
            vy[i] = y;
            vz[i] = z;
        }
    }

    let mut leg_valid = vec![false; m_legs];
    let mut ax = vec![0.0; m_legs];
    let mut ay = vec![0.0; m_legs];
    let mut az = vec![0.0; m_legs];
    let mut ux = vec![0.0; m_legs];
    let mut uy = vec![0.0; m_legs];
    let mut uz = vec![0.0; m_legs];
    let mut inv_c2 = vec![0.0; m_legs];
    let mut au = vec![0.0; m_legs];
    let mut delta = vec![0.0; m_legs];
    let mut invalid_pad = vec![f64::INFINITY; m_legs];
    let mut any_valid = false;

    for k in 0..m_legs {
        if v_valid[k] && v_valid[k + 1] {
            any_valid = true;
            leg_valid[k] = true;
            invalid_pad[k] = 0.0;

            let x0 = vx[k];
            let y0 = vy[k];
            let z0 = vz[k];
            let dx = vx[k + 1] - x0;
            let dy = vy[k + 1] - y0;
            let dz = vz[k + 1] - z0;
            let c2 = dx * dx + dy * dy + dz * dz;

            ax[k] = x0;
            ay[k] = y0;
            az[k] = z0;
            ux[k] = dx;
            uy[k] = dy;
            uz[k] = dz;
            inv_c2[k] = if c2 > 0.0 { 1.0 / c2 } else { 0.0 };
            au[k] = x0 * dx + y0 * dy + z0 * dz;

            delta[k] = match rhumb_lengths {
                None => {
                    let c = f_sqrt(c2);
                    if c <= SCHUR_CHORD_CUTOFF {
                        let l_up = SCHUR_TWO_R_MIN * f_asin((c / SCHUR_TWO_R_MIN).min(1.0));
                        0.5 * f_sqrt((l_up * l_up - c2).max(0.0))
                    } else {
                        f64::INFINITY
                    }
                }
                Some(lens) => {
                    let l = lens[k];
                    if l.is_finite() {
                        0.5 * f_sqrt((l * l - c2).max(0.0))
                    } else {
                        f64::INFINITY
                    }
                }
            };
        }
    }

    (
        PolylineEcef {
            m_legs,
            leg_valid,
            ax,
            ay,
            az,
            ux,
            uy,
            uz,
            inv_c2,
            au,
            delta,
            invalid_pad,
        },
        any_valid,
    )
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct ChordLowerBoundKernel<'a> {
    poly: &'a PolylineEcef,
    qx: f64,
    qy: f64,
    qz: f64,
    d_lower: &'a mut [f64],
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl SimdKernel for ChordLowerBoundKernel<'_> {
    type Output = usize;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> usize {
        let m_legs = self.poly.m_legs;
        let lanes = S::LANES;
        let vec_end = (m_legs / lanes) * lanes;

        let qx_v = S::splat(self.qx);
        let qy_v = S::splat(self.qy);
        let qz_v = S::splat(self.qz);
        let zero = S::splat(0.0);
        let one = S::splat(1.0);

        let mut best_k0 = usize::MAX;
        let mut best_chord = f64::INFINITY;
        let mut best_v = S::splat(f64::INFINITY);
        let mut chord_buf = [0.0_f64; 8];

        for k in (0..vec_end).step_by(lanes) {
            let ux = S::load_unaligned(&self.poly.ux[k..]);
            let uy = S::load_unaligned(&self.poly.uy[k..]);
            let uz = S::load_unaligned(&self.poly.uz[k..]);
            let au = S::load_unaligned(&self.poly.au[k..]);
            let inv_c2 = S::load_unaligned(&self.poly.inv_c2[k..]);

            let qu = qx_v.fma(ux, qy_v.fma(uy, qz_v.mul(uz)));
            let t = qu.sub(au).mul(inv_c2).max(zero).min(one);

            let ax = S::load_unaligned(&self.poly.ax[k..]);
            let ay = S::load_unaligned(&self.poly.ay[k..]);
            let az = S::load_unaligned(&self.poly.az[k..]);
            let dx = qx_v.sub(t.fma(ux, ax));
            let dy = qy_v.sub(t.fma(uy, ay));
            let dz = qz_v.sub(t.fma(uz, az));

            let pad = S::load_unaligned(&self.poly.invalid_pad[k..]);
            let delta = S::load_unaligned(&self.poly.delta[k..]);
            let d_chord = dx.fma(dx, dy.fma(dy, dz.mul(dz))).sqrt().add(pad);
            d_chord.sub(delta).store_unaligned(&mut self.d_lower[k..]);

            if S::any_true(d_chord.cmp_lt(best_v)) {
                d_chord.store_unaligned(&mut chord_buf[..lanes]);
                for (lane, &dc) in chord_buf[..lanes].iter().enumerate() {
                    if dc < best_chord {
                        best_chord = dc;
                        best_k0 = k + lane;
                    }
                }
                best_v = S::splat(best_chord);
            }
        }

        for k in vec_end..m_legs {
            if !self.poly.leg_valid[k] {
                self.d_lower[k] = f64::INFINITY;
            } else {
                let ux = self.poly.ux[k];
                let uy = self.poly.uy[k];
                let uz = self.poly.uz[k];
                let inv_c2 = self.poly.inv_c2[k];
                let t = if inv_c2 > 0.0 {
                    let qu = self.qx * ux + self.qy * uy + self.qz * uz;
                    ((qu - self.poly.au[k]) * inv_c2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dx = self.qx - (self.poly.ax[k] + t * ux);
                let dy = self.qy - (self.poly.ay[k] + t * uy);
                let dz = self.qz - (self.poly.az[k] + t * uz);
                let d_chord = f_sqrt(dx * dx + dy * dy + dz * dz);
                self.d_lower[k] = d_chord - self.poly.delta[k];
                if d_chord < best_chord {
                    best_chord = d_chord;
                    best_k0 = k;
                }
            }
        }

        best_k0
    }
}

/// Evaluate clamped cross-track on a known-valid geodesic leg `k`, substituting exact vertex
/// distance when the leg is duplicate/wrap-equivalent zero-length (e.g. `(30, 0) -> (30, 360)`).
#[cfg(any(feature = "std", feature = "alloc"))]
#[inline]
fn eval_geod_leg_clamped(
    lats: &[f64],
    lons: &[f64],
    precomp: Option<&[Option<Leg<f64>>]>,
    k: usize,
    qla: f64,
    qlo: f64,
) -> (f64, f64) {
    let res = match precomp {
        Some(legs) => legs[k],
        None => Leg::between([lats[k], lons[k]], [lats[k + 1], lons[k + 1]]),
    };
    match res.map(|leg| single(FromLeg { leg, clamp: true }, [qla, qlo])) {
        Some([x, a]) if x.is_finite() => (x, a),
        _ => (
            canon_zero(geodesic_distance_scalar(lats[k], lons[k], qla, qlo)),
            0.0,
        ),
    }
}

/// Evaluate clamped cross-track on a known-valid rhumb leg `k`, substituting exact vertex
/// distance when the leg is duplicate/wrap-equivalent zero-length (e.g. `(30, 0) -> (30, 360)`).
#[cfg(any(feature = "std", feature = "alloc"))]
#[inline]
fn eval_rhumb_leg_clamped(
    lats: &[f64],
    lons: &[f64],
    precomp: Option<&[Option<RhumbLeg<f64>>]>,
    k: usize,
    qla: f64,
    qlo: f64,
) -> (f64, f64) {
    let res = match precomp {
        Some(legs) => legs[k],
        None => RhumbLeg::between([lats[k], lons[k]], [lats[k + 1], lons[k + 1]]),
    };
    match res.map(|leg| single(FromRhumbLeg { leg, clamp: true }, [qla, qlo])) {
        Some([x, a]) if x.is_finite() => (x, a),
        _ => (
            canon_zero(geodesic_distance_scalar(lats[k], lons[k], qla, qlo)),
            0.0,
        ),
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl PolylineEcef {
    /// Exact scalar chord lower bound `d_chord(Q, seg_k) - delta[k]` for valid leg `k`.
    #[inline(always)]
    fn leg_lower_bound(&self, k: usize, qx: f64, qy: f64, qz: f64) -> f64 {
        let ux = self.ux[k];
        let uy = self.uy[k];
        let uz = self.uz[k];
        let inv_c2 = self.inv_c2[k];
        let t = if inv_c2 > 0.0 {
            let qu = qx * ux + qy * uy + qz * uz;
            ((qu - self.au[k]) * inv_c2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dx = qx - (self.ax[k] + t * ux);
        let dy = qy - (self.ay[k] + t * uy);
        let dz = qz - (self.az[k] + t * uz);
        f_sqrt(dx * dx + dy * dy + dz * dz) - self.delta[k]
    }
}

/// Minimum `(m_legs, q_n)` threshold where building a 3-D ECEF [`SegmentBvh`] amortizes cleanly
/// over a linear SIMD chord scan.
#[cfg(any(feature = "std", feature = "alloc"))]
#[inline(always)]
const fn should_use_segment_bvh(m_legs: usize, q_n: usize) -> bool {
    (m_legs >= 64 && q_n >= 4) || (m_legs >= 256 && q_n >= 2)
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[inline]
fn solve_single_query_bvh<F>(
    poly: &PolylineEcef,
    bvh: &SegmentBvh,
    qla: f64,
    qlo: f64,
    eval_leg: F,
) -> (isize, f64, f64)
where
    F: Fn(usize) -> (f64, f64),
{
    if !(qla.abs() <= 90.0 && qlo.is_finite()) {
        return (-1, f64::NAN, f64::NAN);
    }
    let (qx, qy, qz) = latlon_to_ecef_wgs84(qla, qlo);
    bvh.query_nearest(
        qx,
        qy,
        qz,
        |k| poly.leg_lower_bound(k, qx, qy, qz),
        eval_leg,
    )
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[inline]
fn solve_single_query_prefiltered<F>(
    poly: &PolylineEcef,
    qla: f64,
    qlo: f64,
    d_lower: &mut [f64],
    eval_leg: F,
) -> (isize, f64, f64)
where
    F: Fn(usize) -> (f64, f64),
{
    if !(qla.abs() <= 90.0 && qlo.is_finite()) {
        return (-1, f64::NAN, f64::NAN);
    }
    let (qx, qy, qz) = latlon_to_ecef_wgs84(qla, qlo);
    let best_k0 = dispatch(ChordLowerBoundKernel {
        poly,
        qx,
        qy,
        qz,
        d_lower,
    });
    if best_k0 == usize::MAX {
        return (-1, f64::NAN, f64::NAN);
    }

    let (x0, a0) = eval_leg(best_k0);
    let mut best_idx = best_k0;
    let mut best_xtd = x0;
    let mut best_atd = a0;
    let mut best_d = x0.abs();
    let mut d_thresh = if best_d.is_finite() {
        best_d * (1.0 + 1e-9) + PREFILTER_SLACK_M
    } else {
        f64::INFINITY
    };

    for (k, &bound) in d_lower.iter().enumerate().take(poly.m_legs) {
        if k == best_k0 || !poly.leg_valid[k] || bound > d_thresh {
            continue;
        }
        let (xk, ak) = eval_leg(k);
        let dk = xk.abs();
        if !dk.is_finite() {
            continue;
        }
        if !best_d.is_finite() || dk < best_d || (dk == best_d && k < best_idx) {
            best_idx = k;
            best_xtd = xk;
            best_atd = ak;
            if dk < best_d || !best_d.is_finite() {
                best_d = dk;
                d_thresh = best_d * (1.0 + 1e-9) + PREFILTER_SLACK_M;
            }
        }
    }

    if !best_d.is_finite() {
        return (-1, f64::NAN, f64::NAN);
    }
    (best_idx as isize, best_xtd, best_atd)
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[inline]
fn solve_single_query_tiny<F>(
    leg_valid: &[bool],
    qla: f64,
    qlo: f64,
    eval_leg: F,
) -> (isize, f64, f64)
where
    F: Fn(usize) -> (f64, f64),
{
    if !(qla.abs() <= 90.0 && qlo.is_finite()) {
        return (-1, f64::NAN, f64::NAN);
    }
    let mut best_idx: isize = -1;
    let mut best_xtd = f64::NAN;
    let mut best_atd = f64::NAN;
    let mut best_d = f64::INFINITY;

    for (k, &valid) in leg_valid.iter().enumerate() {
        if !valid {
            continue;
        }
        let (xk, ak) = eval_leg(k);
        let dk = xk.abs();
        if !dk.is_finite() {
            continue;
        }
        if best_idx < 0 || dk < best_d {
            best_idx = k as isize;
            best_xtd = xk;
            best_atd = ak;
            best_d = dk;
        }
    }
    (best_idx, best_xtd, best_atd)
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn precompute_geod_legs(lats: &[f64], lons: &[f64], opts: ExecOpts) -> Vec<Option<Leg<f64>>> {
    let m_legs = lats.len() - 1;
    run_with_opts(m_legs, opts, |is_par, _nt| {
        #[cfg(feature = "rayon")]
        if is_par && m_legs >= 64 {
            use rayon::prelude::*;
            return (0..m_legs)
                .into_par_iter()
                .map(|k| Leg::between([lats[k], lons[k]], [lats[k + 1], lons[k + 1]]))
                .collect();
        }
        let _ = is_par;
        (0..m_legs)
            .map(|k| Leg::between([lats[k], lons[k]], [lats[k + 1], lons[k + 1]]))
            .collect()
    })
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn precompute_rhumb_legs(lats: &[f64], lons: &[f64], opts: ExecOpts) -> Vec<Option<RhumbLeg<f64>>> {
    let m_legs = lats.len() - 1;
    run_with_opts(m_legs, opts, |is_par, _nt| {
        #[cfg(feature = "rayon")]
        if is_par && m_legs >= 64 {
            use rayon::prelude::*;
            return (0..m_legs)
                .into_par_iter()
                .map(|k| RhumbLeg::between([lats[k], lons[k]], [lats[k + 1], lons[k + 1]]))
                .collect();
        }
        let _ = is_par;
        (0..m_legs)
            .map(|k| RhumbLeg::between([lats[k], lons[k]], [lats[k + 1], lons[k + 1]]))
            .collect()
    })
}

/// Find the closest finite WGS84 geodesic leg `(leg_idx, xtd_m, atd_m)` to scalar `(lat3, lon3)`.
///
/// Returns `(-1, NaN, NaN)` if the polyline has `< 2` vertices, all legs are invalid, or
/// the query point is domain-invalid.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn geodesic_nearest_on_path_scalar(
    lats: &[f64],
    lons: &[f64],
    lat3: f64,
    lon3: f64,
) -> (isize, f64, f64) {
    let mut idx = [-1_isize];
    let mut xtd = [f64::NAN];
    let mut atd = [f64::NAN];
    geodesic_nearest_on_path_batch(
        lats,
        lons,
        &[lat3],
        &[lon3],
        &mut idx,
        &mut xtd,
        &mut atd,
        ExecOpts::SERIAL,
    );
    (idx[0], xtd[0], atd[0])
}

/// Find the closest finite WGS84 geodesic leg `(leg_idx, xtd_m, atd_m)` for a batch of queries.
///
/// Guarantees provable zero false eliminations via Prolate-Spheroid / Schur-Bow SIMD ECEF
/// prefiltering and strict `0-ULP` `scalar == batch == 1T == MT`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_nearest_on_path_batch(
    lats: &[f64],
    lons: &[f64],
    q_lats: &[f64],
    q_lons: &[f64],
    out_idx: &mut [isize],
    out_xtd: &mut [f64],
    out_atd: &mut [f64],
    opts: ExecOpts,
) {
    let q_n = q_lats
        .len()
        .min(q_lons.len())
        .min(out_idx.len())
        .min(out_xtd.len())
        .min(out_atd.len());
    if q_n == 0 {
        return;
    }

    let m_verts = lats.len();
    if m_verts < 2 || lons.len() != m_verts {
        out_idx[..q_n].fill(-1);
        out_xtd[..q_n].fill(f64::NAN);
        out_atd[..q_n].fill(f64::NAN);
        return;
    }

    let m_legs = m_verts - 1;

    // Tiny polyline direct pass (M <= 5 vertices): skip ECEF setup overhead.
    if m_legs <= 4 {
        let mut leg_valid = [false; 4];
        let mut any_valid = false;
        for k in 0..m_legs {
            let v0 = lats[k].abs() <= 90.0 && lons[k].is_finite();
            let v1 = lats[k + 1].abs() <= 90.0 && lons[k + 1].is_finite();
            if v0 && v1 {
                leg_valid[k] = true;
                any_valid = true;
            }
        }
        if !any_valid {
            out_idx[..q_n].fill(-1);
            out_xtd[..q_n].fill(f64::NAN);
            out_atd[..q_n].fill(f64::NAN);
            return;
        }
        let precomp = if q_n >= 2 {
            Some(precompute_geod_legs(lats, lons, ExecOpts::SERIAL))
        } else {
            None
        };
        let precomp_ref = precomp.as_deref();
        let valid_slice = &leg_valid[..m_legs];
        let total_work = q_n.saturating_mul(m_legs);

        run_with_opts(total_work, opts, |is_par, nt| {
            #[cfg(feature = "rayon")]
            if is_par && q_n >= 4 {
                use rayon::prelude::*;
                let tile = (q_n / (4 * nt.max(1))).clamp(16, 256);
                out_idx[..q_n]
                    .par_chunks_mut(tile)
                    .zip(out_xtd[..q_n].par_chunks_mut(tile))
                    .zip(out_atd[..q_n].par_chunks_mut(tile))
                    .enumerate()
                    .for_each(|(c, ((i_blk, x_blk), a_blk))| {
                        let base = c * tile;
                        for j in 0..i_blk.len() {
                            let q = base + j;
                            let qla = q_lats[q];
                            let qlo = q_lons[q];
                            let (li, x, a) = solve_single_query_tiny(valid_slice, qla, qlo, |k| {
                                eval_geod_leg_clamped(lats, lons, precomp_ref, k, qla, qlo)
                            });
                            i_blk[j] = li;
                            x_blk[j] = x;
                            a_blk[j] = a;
                        }
                    });
                return;
            }
            let _ = (is_par, nt);
            for q in 0..q_n {
                let qla = q_lats[q];
                let qlo = q_lons[q];
                let (li, x, a) = solve_single_query_tiny(valid_slice, qla, qlo, |k| {
                    eval_geod_leg_clamped(lats, lons, precomp_ref, k, qla, qlo)
                });
                out_idx[q] = li;
                out_xtd[q] = x;
                out_atd[q] = a;
            }
        });
        return;
    }

    let (poly, any_valid) = build_polyline_ecef(lats, lons, None);
    if !any_valid {
        out_idx[..q_n].fill(-1);
        out_xtd[..q_n].fill(f64::NAN);
        out_atd[..q_n].fill(f64::NAN);
        return;
    }

    // Precompute legs only when query count amortizes O(M) inverse + line init.
    let precomp = if q_n >= 8 && q_n.saturating_mul(2) >= m_legs {
        Some(precompute_geod_legs(lats, lons, opts))
    } else {
        None
    };
    let precomp_ref = precomp.as_deref();

    let bvh = if should_use_segment_bvh(m_legs, q_n) {
        Some(SegmentBvh::build(
            &poly.leg_valid,
            &poly.ax,
            &poly.ay,
            &poly.az,
            &poly.ux,
            &poly.uy,
            &poly.uz,
            &poly.delta,
        ))
    } else {
        None
    };
    let bvh_ref = bvh.as_ref();

    let total_work = q_n.saturating_mul(m_legs);
    run_with_opts(total_work, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par && q_n >= 4 {
            use rayon::prelude::*;
            let tile = (q_n / (4 * nt.max(1))).clamp(1, 64);
            out_idx[..q_n]
                .par_chunks_mut(tile)
                .zip(out_xtd[..q_n].par_chunks_mut(tile))
                .zip(out_atd[..q_n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, ((i_blk, x_blk), a_blk))| {
                    let base = c * tile;
                    if let Some(tree) = bvh_ref {
                        for j in 0..i_blk.len() {
                            let q = base + j;
                            let qla = q_lats[q];
                            let qlo = q_lons[q];
                            let (li, x, a) = solve_single_query_bvh(&poly, tree, qla, qlo, |k| {
                                eval_geod_leg_clamped(lats, lons, precomp_ref, k, qla, qlo)
                            });
                            i_blk[j] = li;
                            x_blk[j] = x;
                            a_blk[j] = a;
                        }
                    } else {
                        let mut scratch = vec![0.0; m_legs];
                        for j in 0..i_blk.len() {
                            let q = base + j;
                            let qla = q_lats[q];
                            let qlo = q_lons[q];
                            let (li, x, a) = solve_single_query_prefiltered(
                                &poly,
                                qla,
                                qlo,
                                &mut scratch,
                                |k| eval_geod_leg_clamped(lats, lons, precomp_ref, k, qla, qlo),
                            );
                            i_blk[j] = li;
                            x_blk[j] = x;
                            a_blk[j] = a;
                        }
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        if let Some(tree) = bvh_ref {
            for q in 0..q_n {
                let qla = q_lats[q];
                let qlo = q_lons[q];
                let (li, x, a) = solve_single_query_bvh(&poly, tree, qla, qlo, |k| {
                    eval_geod_leg_clamped(lats, lons, precomp_ref, k, qla, qlo)
                });
                out_idx[q] = li;
                out_xtd[q] = x;
                out_atd[q] = a;
            }
        } else {
            let mut scratch = vec![0.0; m_legs];
            for q in 0..q_n {
                let qla = q_lats[q];
                let qlo = q_lons[q];
                let (li, x, a) =
                    solve_single_query_prefiltered(&poly, qla, qlo, &mut scratch, |k| {
                        eval_geod_leg_clamped(lats, lons, precomp_ref, k, qla, qlo)
                    });
                out_idx[q] = li;
                out_xtd[q] = x;
                out_atd[q] = a;
            }
        }
    });
}

/// Find the closest finite WGS84 rhumb leg `(leg_idx, xtd_m, atd_m)` to scalar `(lat3, lon3)`.
///
/// Returns `(-1, NaN, NaN)` if the polyline has `< 2` vertices, all legs are invalid, or
/// the query point is domain-invalid.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn rhumb_nearest_on_path_scalar(
    lats: &[f64],
    lons: &[f64],
    lat3: f64,
    lon3: f64,
) -> (isize, f64, f64) {
    let mut idx = [-1_isize];
    let mut xtd = [f64::NAN];
    let mut atd = [f64::NAN];
    rhumb_nearest_on_path_batch(
        lats,
        lons,
        &[lat3],
        &[lon3],
        &mut idx,
        &mut xtd,
        &mut atd,
        ExecOpts::SERIAL,
    );
    (idx[0], xtd[0], atd[0])
}

/// Full native Rust `rhumb_nearest_on_path` batch solver (SIMD sagitta prefilter + native
/// Rust candidate refinement, zero Python/pyproj round-trips).
///
/// Guarantees provable zero false eliminations (including spiraling high-latitude rhumb legs
/// and wrap-zero legs) and strict `0-ULP` `scalar == batch == 1T == MT`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_nearest_on_path_batch(
    lats: &[f64],
    lons: &[f64],
    q_lats: &[f64],
    q_lons: &[f64],
    out_idx: &mut [isize],
    out_xtd: &mut [f64],
    out_atd: &mut [f64],
    opts: ExecOpts,
) {
    let q_n = q_lats
        .len()
        .min(q_lons.len())
        .min(out_idx.len())
        .min(out_xtd.len())
        .min(out_atd.len());
    if q_n == 0 {
        return;
    }

    let m_verts = lats.len();
    if m_verts < 2 || lons.len() != m_verts {
        out_idx[..q_n].fill(-1);
        out_xtd[..q_n].fill(f64::NAN);
        out_atd[..q_n].fill(f64::NAN);
        return;
    }

    let m_legs = m_verts - 1;

    // Tiny polyline direct pass (M <= 5 vertices): skip ECEF setup overhead.
    if m_legs <= 4 {
        let mut leg_valid = [false; 4];
        let mut any_valid = false;
        for k in 0..m_legs {
            let v0 = lats[k].abs() <= 90.0 && lons[k].is_finite();
            let v1 = lats[k + 1].abs() <= 90.0 && lons[k + 1].is_finite();
            if v0 && v1 {
                leg_valid[k] = true;
                any_valid = true;
            }
        }
        if !any_valid {
            out_idx[..q_n].fill(-1);
            out_xtd[..q_n].fill(f64::NAN);
            out_atd[..q_n].fill(f64::NAN);
            return;
        }
        let precomp = if q_n >= 2 {
            Some(precompute_rhumb_legs(lats, lons, ExecOpts::SERIAL))
        } else {
            None
        };
        let precomp_ref = precomp.as_deref();
        let valid_slice = &leg_valid[..m_legs];
        let total_work = q_n.saturating_mul(m_legs);

        run_with_opts(total_work, opts, |is_par, nt| {
            #[cfg(feature = "rayon")]
            if is_par && q_n >= 4 {
                use rayon::prelude::*;
                let tile = (q_n / (4 * nt.max(1))).clamp(16, 256);
                out_idx[..q_n]
                    .par_chunks_mut(tile)
                    .zip(out_xtd[..q_n].par_chunks_mut(tile))
                    .zip(out_atd[..q_n].par_chunks_mut(tile))
                    .enumerate()
                    .for_each(|(c, ((i_blk, x_blk), a_blk))| {
                        let base = c * tile;
                        for j in 0..i_blk.len() {
                            let q = base + j;
                            let qla = q_lats[q];
                            let qlo = q_lons[q];
                            let (li, x, a) = solve_single_query_tiny(valid_slice, qla, qlo, |k| {
                                eval_rhumb_leg_clamped(lats, lons, precomp_ref, k, qla, qlo)
                            });
                            i_blk[j] = li;
                            x_blk[j] = x;
                            a_blk[j] = a;
                        }
                    });
                return;
            }
            let _ = (is_par, nt);
            for q in 0..q_n {
                let qla = q_lats[q];
                let qlo = q_lons[q];
                let (li, x, a) = solve_single_query_tiny(valid_slice, qla, qlo, |k| {
                    eval_rhumb_leg_clamped(lats, lons, precomp_ref, k, qla, qlo)
                });
                out_idx[q] = li;
                out_xtd[q] = x;
                out_atd[q] = a;
            }
        });
        return;
    }

    let mut leg_s = vec![0.0; m_legs];
    rhumb_leg_lengths_f64(lats, lons, &mut leg_s, opts);
    let (poly, any_valid) = build_polyline_ecef(lats, lons, Some(&leg_s));
    if !any_valid {
        out_idx[..q_n].fill(-1);
        out_xtd[..q_n].fill(f64::NAN);
        out_atd[..q_n].fill(f64::NAN);
        return;
    }

    let precomp = if q_n >= 8 && q_n.saturating_mul(2) >= m_legs {
        Some(precompute_rhumb_legs(lats, lons, opts))
    } else {
        None
    };
    let precomp_ref = precomp.as_deref();

    let bvh = if should_use_segment_bvh(m_legs, q_n) {
        Some(SegmentBvh::build(
            &poly.leg_valid,
            &poly.ax,
            &poly.ay,
            &poly.az,
            &poly.ux,
            &poly.uy,
            &poly.uz,
            &poly.delta,
        ))
    } else {
        None
    };
    let bvh_ref = bvh.as_ref();

    let total_work = q_n.saturating_mul(m_legs);
    run_with_opts(total_work, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par && q_n >= 4 {
            use rayon::prelude::*;
            let tile = (q_n / (4 * nt.max(1))).clamp(1, 64);
            out_idx[..q_n]
                .par_chunks_mut(tile)
                .zip(out_xtd[..q_n].par_chunks_mut(tile))
                .zip(out_atd[..q_n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, ((i_blk, x_blk), a_blk))| {
                    let base = c * tile;
                    if let Some(tree) = bvh_ref {
                        for j in 0..i_blk.len() {
                            let q = base + j;
                            let qla = q_lats[q];
                            let qlo = q_lons[q];
                            let (li, x, a) = solve_single_query_bvh(&poly, tree, qla, qlo, |k| {
                                eval_rhumb_leg_clamped(lats, lons, precomp_ref, k, qla, qlo)
                            });
                            i_blk[j] = li;
                            x_blk[j] = x;
                            a_blk[j] = a;
                        }
                    } else {
                        let mut scratch = vec![0.0; m_legs];
                        for j in 0..i_blk.len() {
                            let q = base + j;
                            let qla = q_lats[q];
                            let qlo = q_lons[q];
                            let (li, x, a) = solve_single_query_prefiltered(
                                &poly,
                                qla,
                                qlo,
                                &mut scratch,
                                |k| eval_rhumb_leg_clamped(lats, lons, precomp_ref, k, qla, qlo),
                            );
                            i_blk[j] = li;
                            x_blk[j] = x;
                            a_blk[j] = a;
                        }
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        if let Some(tree) = bvh_ref {
            for q in 0..q_n {
                let qla = q_lats[q];
                let qlo = q_lons[q];
                let (li, x, a) = solve_single_query_bvh(&poly, tree, qla, qlo, |k| {
                    eval_rhumb_leg_clamped(lats, lons, precomp_ref, k, qla, qlo)
                });
                out_idx[q] = li;
                out_xtd[q] = x;
                out_atd[q] = a;
            }
        } else {
            let mut scratch = vec![0.0; m_legs];
            for q in 0..q_n {
                let qla = q_lats[q];
                let qlo = q_lons[q];
                let (li, x, a) =
                    solve_single_query_prefiltered(&poly, qla, qlo, &mut scratch, |k| {
                        eval_rhumb_leg_clamped(lats, lons, precomp_ref, k, qla, qlo)
                    });
                out_idx[q] = li;
                out_xtd[q] = x;
                out_atd[q] = a;
            }
        }
    });
}

#[cfg(all(test, any(feature = "std", feature = "alloc")))]
mod tests {
    use core::f64::consts::PI;

    use super::*;
    use crate::geometry::cross_track::{geodesic_cross_track_scalar, rhumb_cross_track_scalar};
    use crate::math::wrap_lon180;

    #[test]
    fn nearest_on_path_tiny_duplicates_and_invalid() {
        let lats = [0.0, 0.0, 0.0, 2.0, 2.0];
        let lons = [0.0, 2.0, 2.0, 2.0, 4.0];

        let (idx0, xtd0, atd0) = geodesic_nearest_on_path_scalar(&lats, &lons, 0.5, 1.0);
        assert_eq!(idx0, 0);
        assert!(xtd0 < 0.0);
        assert!((atd0 - geodesic_distance_scalar(0.0, 0.0, 0.0, 1.0)).abs() <= 1e-6);

        let (idx2, xtd2, _) = geodesic_nearest_on_path_scalar(&lats, &lons, 1.0, 2.2);
        assert_eq!(idx2, 2);
        assert!(xtd2 > 0.0);

        // All-duplicate valid polyline returns exact vertex distance
        let (id_dup, x_dup, a_dup) =
            geodesic_nearest_on_path_scalar(&[10.0, 10.0], &[20.0, 20.0], 10.0, 21.0);
        assert_eq!(id_dup, 0);
        assert!((x_dup - geodesic_distance_scalar(10.0, 20.0, 10.0, 21.0)).abs() <= 1e-6);
        assert_eq!(a_dup, 0.0);

        let (rid_dup, rx_dup, ra_dup) =
            rhumb_nearest_on_path_scalar(&[10.0, 10.0], &[20.0, 20.0], 10.0, 21.0);
        assert_eq!(rid_dup, 0);
        assert!((rx_dup - geodesic_distance_scalar(10.0, 20.0, 10.0, 21.0)).abs() <= 1e-6);
        assert_eq!(ra_dup, 0.0);

        // Partial invalid vertex skips adjacent legs
        let (ip, xp, _) =
            geodesic_nearest_on_path_scalar(&[95.0, 0.0, 0.0], &[0.0, 0.0, 2.0], 0.5, 1.0);
        assert_eq!(ip, 1);
        assert!(xp.is_finite());

        // Invalid query, all-invalid polyline, or < 2 vertices -> (-1, NaN, NaN)
        let bad_q = geodesic_nearest_on_path_scalar(&lats, &lons, 95.0, 0.0);
        assert_eq!(bad_q.0, -1);
        assert!(bad_q.1.is_nan() && bad_q.2.is_nan());
        let bad_p = rhumb_nearest_on_path_scalar(&[95.0, -95.0], &[0.0, 1.0], 0.0, 0.0);
        assert_eq!(bad_p.0, -1);
        assert!(bad_p.1.is_nan() && bad_p.2.is_nan());
        let short_p = geodesic_nearest_on_path_scalar(&[0.0], &[0.0], 0.0, 0.0);
        assert_eq!(short_p.0, -1);
        assert!(short_p.1.is_nan() && short_p.2.is_nan());
    }

    #[test]
    fn nearest_on_path_zero_false_prunes_safeguards_and_1t_mt() {
        // M = 100 antimeridian + high-lat + duplicate vertex polyline
        let m = 100;
        let mut lats: Vec<f64> = (0..m)
            .map(|i| {
                let t = (i as f64) / ((m - 1) as f64);
                20.0 + 62.0 * (PI * t).sin()
            })
            .collect();
        let mut lons: Vec<f64> = (0..m)
            .map(|i| {
                let t = (i as f64) / ((m - 1) as f64);
                wrap_lon180(160.0 + 45.0 * t)
            })
            .collect();
        lats[25] = lats[24];
        lons[25] = lons[24];

        let q_lats = [35.0, 75.0, 81.5, 22.0, -10.0, 40.0, 60.0, 79.0, 50.0, 25.0];
        let q_lons = [
            179.9, -175.0, -165.0, 161.0, 170.0, 172.0, -179.0, -170.0, 175.0, 165.0,
        ];
        let qn = q_lats.len();
        let par_opts = ExecOpts {
            parallel: true,
            parallel_threshold: 16,
            threads: Some(4),
        };

        // Geodesic batch 1T == MT == scalar == brute force
        let (mut gi1, mut gx1, mut ga1) = (vec![-1; qn], vec![0.0; qn], vec![0.0; qn]);
        let (mut gim, mut gxm, mut gam) = (vec![-1; qn], vec![0.0; qn], vec![0.0; qn]);
        geodesic_nearest_on_path_batch(
            &lats,
            &lons,
            &q_lats,
            &q_lons,
            &mut gi1,
            &mut gx1,
            &mut ga1,
            ExecOpts::SERIAL,
        );
        geodesic_nearest_on_path_batch(
            &lats, &lons, &q_lats, &q_lons, &mut gim, &mut gxm, &mut gam, par_opts,
        );
        for q in 0..qn {
            assert_eq!(gi1[q], gim[q]);
            assert_eq!(gx1[q].to_bits(), gxm[q].to_bits());
            assert_eq!(ga1[q].to_bits(), gam[q].to_bits());
            let (si, sx, sa) = geodesic_nearest_on_path_scalar(&lats, &lons, q_lats[q], q_lons[q]);
            assert_eq!(gi1[q], si);
            assert_eq!(gx1[q].to_bits(), sx.to_bits());
            assert_eq!(ga1[q].to_bits(), sa.to_bits());

            // Exhaustive brute force
            let mut best_d = f64::INFINITY;
            for k in 0..(m - 1) {
                let (x, _) = geodesic_cross_track_scalar(
                    lats[k],
                    lons[k],
                    lats[k + 1],
                    lons[k + 1],
                    q_lats[q],
                    q_lons[q],
                    true,
                );
                let d = if x.is_finite() {
                    x.abs()
                } else {
                    geodesic_distance_scalar(lats[k], lons[k], q_lats[q], q_lons[q])
                };
                if d < best_d {
                    best_d = d;
                }
            }
            assert!((sx.abs() - best_d).abs() < 1e-6);
        }

        // Rhumb batch 1T == MT == scalar == brute force
        let (mut ri1, mut rx1, mut ra1) = (vec![-1; qn], vec![0.0; qn], vec![0.0; qn]);
        let (mut rim, mut rxm, mut ram) = (vec![-1; qn], vec![0.0; qn], vec![0.0; qn]);
        rhumb_nearest_on_path_batch(
            &lats,
            &lons,
            &q_lats,
            &q_lons,
            &mut ri1,
            &mut rx1,
            &mut ra1,
            ExecOpts::SERIAL,
        );
        rhumb_nearest_on_path_batch(
            &lats, &lons, &q_lats, &q_lons, &mut rim, &mut rxm, &mut ram, par_opts,
        );
        for q in 0..qn {
            assert_eq!(ri1[q], rim[q]);
            assert_eq!(rx1[q].to_bits(), rxm[q].to_bits());
            assert_eq!(ra1[q].to_bits(), ram[q].to_bits());
            let (si, sx, sa) = rhumb_nearest_on_path_scalar(&lats, &lons, q_lats[q], q_lons[q]);
            assert_eq!(ri1[q], si);
            assert_eq!(rx1[q].to_bits(), sx.to_bits());
            assert_eq!(ra1[q].to_bits(), sa.to_bits());

            let mut best_d = f64::INFINITY;
            for k in 0..(m - 1) {
                let (x, _) = rhumb_cross_track_scalar(
                    lats[k],
                    lons[k],
                    lats[k + 1],
                    lons[k + 1],
                    q_lats[q],
                    q_lons[q],
                    true,
                );
                let d = if x.is_finite() {
                    x.abs()
                } else {
                    geodesic_distance_scalar(lats[k], lons[k], q_lats[q], q_lons[q])
                };
                if d < best_d {
                    best_d = d;
                }
            }
            assert!((sx.abs() - best_d).abs() < 1e-5);
        }

        // Spiraling polar rhumb polyline (85..89.8N) -> 0 false prunes
        let p_lats: Vec<f64> = (0..20).map(|i| 85.0 + 4.8 * (i as f64) / 19.0).collect();
        let p_lons: Vec<f64> = (0..20)
            .map(|i| -170.0 + 340.0 * (i as f64) / 19.0)
            .collect();
        let (pr_i, pr_x, _) = rhumb_nearest_on_path_scalar(&p_lats, &p_lons, 88.5, 10.0);
        assert!((0..19).contains(&pr_i));
        let mut best_pd = f64::INFINITY;
        for k in 0..19 {
            let (x, _) = rhumb_cross_track_scalar(
                p_lats[k],
                p_lons[k],
                p_lats[k + 1],
                p_lons[k + 1],
                88.5,
                10.0,
                true,
            );
            if x.is_finite() && x.abs() < best_pd {
                best_pd = x.abs();
            }
        }
        assert!((pr_x.abs() - best_pd).abs() < 1e-4);

        // Safeguard 1: lon = 3.6e18 must NOT false-prune leg 0
        let la_big = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let lo_big = [3.6e18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (bi, bx, _) = geodesic_nearest_on_path_scalar(&la_big, &lo_big, 0.0, 0.0);
        assert_eq!(bi, 0);
        assert!(bx.abs() < 1e-6);
        let (rbi, rbx, _) = rhumb_nearest_on_path_scalar(&la_big, &lo_big, 0.0, 0.0);
        assert_eq!(rbi, 0);
        assert!(rbx.abs() < 1e-6);

        // Safeguard 2: wrap-equivalent zero-length leg (30, 0) -> (30, 360) must NOT poison with NaN
        let la_wrap = [30.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0];
        let lo_wrap = [0.0, 360.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (wi, wx, wa) = geodesic_nearest_on_path_scalar(&la_wrap, &lo_wrap, 29.99, 0.0);
        assert_eq!(wi, 0);
        assert!(wx.is_finite() && (wx.abs() - 1108.5).abs() < 5.0 && wa == 0.0);
        let (rwi, rwx, rwa) = rhumb_nearest_on_path_scalar(&la_wrap, &lo_wrap, 29.99, 0.0);
        assert_eq!(rwi, 0);
        assert!(rwx.is_finite() && (rwx.abs() - 1108.5).abs() < 5.0 && rwa == 0.0);

        // Safeguard 3: trans-hemispheric geodesic leg (> 12.5 Mm chord) never falsely pruned
        let la_th = [0.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0];
        let lo_th = [0.0, 170.0, 170.0, 170.0, 170.0, 170.0, 170.0];
        let (ti, tx, _) = geodesic_nearest_on_path_scalar(&la_th, &lo_th, 1.0, 85.0);
        assert_eq!(ti, 0);
        assert!((tx.abs() - geodesic_distance_scalar(0.0, 85.0, 1.0, 85.0)).abs() < 1e-4);

        // Safeguard 4: precomputed-leg batch (2 * q_n >= m_legs) matches on-demand scalar 0-ULP
        let sm_lats = &lats[..30];
        let sm_lons = &lons[..30];
        let big_qlat: Vec<f64> = (0..64).map(|i| 20.0 + 0.9 * (i as f64)).collect();
        let big_qlon: Vec<f64> = (0..64)
            .map(|i| wrap_lon180(160.0 + 0.7 * (i as f64)))
            .collect();
        let (mut bi1, mut bx1, mut ba1) = (vec![-1; 64], vec![0.0; 64], vec![0.0; 64]);
        let (mut bim, mut bxm, mut bam) = (vec![-1; 64], vec![0.0; 64], vec![0.0; 64]);
        geodesic_nearest_on_path_batch(
            sm_lats,
            sm_lons,
            &big_qlat,
            &big_qlon,
            &mut bi1,
            &mut bx1,
            &mut ba1,
            ExecOpts::SERIAL,
        );
        geodesic_nearest_on_path_batch(
            sm_lats, sm_lons, &big_qlat, &big_qlon, &mut bim, &mut bxm, &mut bam, par_opts,
        );
        for q in 0..64 {
            let (si, sx, sa) =
                geodesic_nearest_on_path_scalar(sm_lats, sm_lons, big_qlat[q], big_qlon[q]);
            assert_eq!(bi1[q], si);
            assert_eq!(bi1[q], bim[q]);
            assert_eq!(bx1[q].to_bits(), sx.to_bits());
            assert_eq!(bx1[q].to_bits(), bxm[q].to_bits());
            assert_eq!(ba1[q].to_bits(), sa.to_bits());
            assert_eq!(ba1[q].to_bits(), bam[q].to_bits());
        }
        rhumb_nearest_on_path_batch(
            sm_lats,
            sm_lons,
            &big_qlat,
            &big_qlon,
            &mut bi1,
            &mut bx1,
            &mut ba1,
            ExecOpts::SERIAL,
        );
        rhumb_nearest_on_path_batch(
            sm_lats, sm_lons, &big_qlat, &big_qlon, &mut bim, &mut bxm, &mut bam, par_opts,
        );
        for q in 0..64 {
            let (si, sx, sa) =
                rhumb_nearest_on_path_scalar(sm_lats, sm_lons, big_qlat[q], big_qlon[q]);
            assert_eq!(bi1[q], si);
            assert_eq!(bi1[q], bim[q]);
            assert_eq!(bx1[q].to_bits(), sx.to_bits());
            assert_eq!(bx1[q].to_bits(), bxm[q].to_bits());
            assert_eq!(ba1[q].to_bits(), sa.to_bits());
            assert_eq!(ba1[q].to_bits(), bam[q].to_bits());
        }
    }

    #[test]
    fn nearest_on_path_bvh_bit_identical_to_linear_with_ties_and_unbounded_legs() {
        // Large route (M = 400 >= 64) + duplicate/tie-break legs + trans-hemispheric leg + NaN vertex.
        let m = 400;
        let mut lats: Vec<f64> = (0..m)
            .map(|i| {
                let t = (i as f64) / ((m - 1) as f64);
                -50.0 + 110.0 * (3.0 * PI * t).sin() * 0.5 + 40.0 * t
            })
            .collect();
        let mut lons: Vec<f64> = (0..m)
            .map(|i| {
                let t = (i as f64) / ((m - 1) as f64);
                wrap_lon180(-150.0 + 330.0 * t)
            })
            .collect();
        // Inject exact duplicate leg (tie-break: smaller index must win), NaN vertex, and trans-hemispheric leg
        lats[51] = lats[50];
        lons[51] = lons[50];
        lats[120] = f64::NAN;
        lats[200] = 0.0;
        lons[200] = 0.0;
        lats[201] = 0.0;
        lons[201] = 170.0; // > 12.5 Mm chord -> unbounded geodesic leg
        // Inject exact symmetric tie between leg 300 and leg 310 around (10.0, 10.0)
        lats[300] = 10.0;
        lons[300] = 9.0;
        lats[301] = 10.0;
        lons[301] = 10.0;
        lats[310] = 10.0;
        lons[310] = 10.0;
        lats[311] = 10.0;
        lons[311] = 11.0;

        let mut rng: u64 = 0xabcd_1234_ef01_5678;
        let mut next_f64 = || -> f64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        let qn = 80;
        let mut q_lats = Vec::with_capacity(qn);
        let mut q_lons = Vec::with_capacity(qn);
        q_lats.push(10.0); // exact tie between leg 300 and 310 -> 300 must win
        q_lons.push(10.0);
        q_lats.push(1.0); // close to unbounded trans-hemispheric leg 200
        q_lons.push(85.0);
        q_lats.push(f64::NAN);
        q_lons.push(0.0);
        while q_lats.len() < qn {
            q_lats.push(-65.0 + 130.0 * next_f64());
            q_lons.push(-180.0 + 360.0 * next_f64());
        }

        let par_opts = ExecOpts {
            parallel: true,
            parallel_threshold: 16,
            threads: Some(4),
        };

        // Geodesic BVH batch vs linear scalar (q_n=1 takes linear scan) + 1T == MT
        let (mut gi1, mut gx1, mut ga1) = (vec![-1; qn], vec![0.0; qn], vec![0.0; qn]);
        let (mut gim, mut gxm, mut gam) = (vec![-1; qn], vec![0.0; qn], vec![0.0; qn]);
        geodesic_nearest_on_path_batch(
            &lats,
            &lons,
            &q_lats,
            &q_lons,
            &mut gi1,
            &mut gx1,
            &mut ga1,
            ExecOpts::SERIAL,
        );
        geodesic_nearest_on_path_batch(
            &lats, &lons, &q_lats, &q_lons, &mut gim, &mut gxm, &mut gam, par_opts,
        );
        for q in 0..qn {
            let (si, sx, sa) = geodesic_nearest_on_path_scalar(&lats, &lons, q_lats[q], q_lons[q]);
            assert_eq!(gi1[q], si, "geod BVH vs linear idx mismatch at q={q}");
            assert_eq!(gi1[q], gim[q], "geod BVH 1T!=MT idx at q={q}");
            if sx.is_nan() {
                assert!(gx1[q].is_nan() && gxm[q].is_nan() && ga1[q].is_nan() && gam[q].is_nan());
            } else {
                assert_eq!(
                    gx1[q].to_bits(),
                    sx.to_bits(),
                    "geod BVH xtd mismatch q={q}"
                );
                assert_eq!(gx1[q].to_bits(), gxm[q].to_bits());
                assert_eq!(
                    ga1[q].to_bits(),
                    sa.to_bits(),
                    "geod BVH atd mismatch q={q}"
                );
                assert_eq!(ga1[q].to_bits(), gam[q].to_bits());
            }
        }

        // Rhumb BVH batch vs linear scalar + 1T == MT
        let (mut ri1, mut rx1, mut ra1) = (vec![-1; qn], vec![0.0; qn], vec![0.0; qn]);
        let (mut rim, mut rxm, mut ram) = (vec![-1; qn], vec![0.0; qn], vec![0.0; qn]);
        rhumb_nearest_on_path_batch(
            &lats,
            &lons,
            &q_lats,
            &q_lons,
            &mut ri1,
            &mut rx1,
            &mut ra1,
            ExecOpts::SERIAL,
        );
        rhumb_nearest_on_path_batch(
            &lats, &lons, &q_lats, &q_lons, &mut rim, &mut rxm, &mut ram, par_opts,
        );
        for q in 0..qn {
            let (si, sx, sa) = rhumb_nearest_on_path_scalar(&lats, &lons, q_lats[q], q_lons[q]);
            assert_eq!(ri1[q], si, "rhumb BVH vs linear idx mismatch at q={q}");
            assert_eq!(ri1[q], rim[q], "rhumb BVH 1T!=MT idx at q={q}");
            if sx.is_nan() {
                assert!(rx1[q].is_nan() && rxm[q].is_nan() && ra1[q].is_nan() && ram[q].is_nan());
            } else {
                assert_eq!(
                    rx1[q].to_bits(),
                    sx.to_bits(),
                    "rhumb BVH xtd mismatch q={q}"
                );
                assert_eq!(rx1[q].to_bits(), rxm[q].to_bits());
                assert_eq!(
                    ra1[q].to_bits(),
                    sa.to_bits(),
                    "rhumb BVH atd mismatch q={q}"
                );
                assert_eq!(ra1[q].to_bits(), ram[q].to_bits());
            }
        }
    }
}
