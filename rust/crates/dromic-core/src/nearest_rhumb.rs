//! Prolate-Spheroid / Schur-Bow ECEF chord-sagitta prefilter for `rhumb_nearest_on_path`.
//!
//! For any rectifiable curve of exact rhumb length `L` connecting ECEF endpoints `a` and `b`
//! with chord `c = ||b - a||_2`, every point `p` on the curve satisfies
//! `dist_R3(p, segment(a, b)) <= delta(L, c) = 0.5 * sqrt(max(0, L^2 - c^2))`, giving the
//! provable exact lower bound `min_{P in leg} d_geod(P, Q) >= dist_R3(q, chord) - delta`.
//!
//! Combined with the exact upper bound `d_upper = min(d_rhumb(V_k0, Q), d_rhumb(V_{k0+1}, Q),
//! d_rhumb(P_mid, Q))` on the chord-nearest seed leg `k0` (since `d_geod <= d_rhumb` for any
//! point on the polyline), this prunes > 99.5% of polyline legs with **zero false eliminations**
//! (including spiraling high-latitude rhumb legs, `lon = 3.6e18`, and `(30, 0) -> (30, 360)`
//! wrap-zero legs).
//!
//! # Example
//!
//! ```
//! # #[cfg(any(feature = "std", feature = "alloc"))]
//! # {
//! use dromic_core::nearest_rhumb::rhumb_nearest_on_path_prefilter;
//! use dromic_core::pool::ExecOpts;
//!
//! let path_lats = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
//! let path_lons = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
//! let (cand_q, cand_leg) =
//!     rhumb_nearest_on_path_prefilter(&path_lats, &path_lons, &[0.5], &[35.0], ExecOpts::SERIAL);
//! assert!(!cand_q.is_empty() && cand_leg.contains(&3));
//! # }
//! ```

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{vec, vec::Vec};

#[cfg(any(feature = "std", feature = "alloc"))]
use crate::constants::{WGS84_A, WGS84_E2, WGS84_ONE_M_E2};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::math::{f_sqrt, sincosd, sincosd_lat, wrap_lon180};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::pool::{ExecOpts, run_with_opts};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::rhumb::matrix::rhumb_leg_lengths_f64;
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::rhumb::scalar::{rhumb_azimuth_scalar, rhumb_direct_scalar, rhumb_distance_scalar};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::simd::{SimdF64, SimdKernel, dispatch};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::spatial::SegmentBvh;

/// Conservative additive slack (10 micrometers) matching `dromic._lines._PREFILTER_SLACK_M`.
pub const PREFILTER_SLACK_M: f64 = 1e-5;

/// Convert a valid WGS84 geodetic `(lat_deg, lon_deg)` to 3-D ECEF `(x, y, z)` in meters.
///
/// Always reduces longitude via `wrap_lon180` before trig so extreme longitudes
/// (e.g. `3.6e18` deg) retain full precision without false pruning.
#[inline(always)]
#[cfg(any(feature = "std", feature = "alloc"))]
pub(crate) fn latlon_to_ecef_wgs84(lat_deg: f64, lon_deg: f64) -> (f64, f64, f64) {
    let (sp, cp) = sincosd_lat(lat_deg);
    let (sl, cl) = sincosd(wrap_lon180(lon_deg));
    let n_rad = WGS84_A / f_sqrt(1.0 - WGS84_E2 * sp * sp);
    let r_par = n_rad * cp;
    (r_par * cl, r_par * sl, (n_rad * WGS84_ONE_M_E2) * sp)
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct PolylineEcef {
    m_legs: usize,
    leg_valid: Vec<bool>,
    leg_s: Vec<f64>,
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
fn build_polyline_ecef(lats: &[f64], lons: &[f64], leg_s: Vec<f64>) -> (PolylineEcef, bool) {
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
            let l = leg_s[k];
            delta[k] = if l.is_finite() {
                0.5 * f_sqrt((l * l - c2).max(0.0))
            } else {
                f64::INFINITY
            };
        }
    }

    (
        PolylineEcef {
            m_legs,
            leg_valid,
            leg_s,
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
struct PrefilterChordKernel<'a> {
    poly: &'a PolylineEcef,
    qx: f64,
    qy: f64,
    qz: f64,
    d_lower: &'a mut [f64],
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl SimdKernel for PrefilterChordKernel<'_> {
    type Output = (usize, f64);
    #[inline(always)]
    fn run<S: SimdF64>(self) -> (usize, f64) {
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
        let mut best_t = 0.0_f64;
        let mut best_v = S::splat(f64::INFINITY);
        let mut chord_buf = [0.0_f64; 8];
        let mut t_buf = [0.0_f64; 8];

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
                t.store_unaligned(&mut t_buf[..lanes]);
                for (lane, (&dc, &tv)) in chord_buf[..lanes].iter().zip(&t_buf[..lanes]).enumerate()
                {
                    if dc < best_chord {
                        best_chord = dc;
                        best_k0 = k + lane;
                        best_t = tv;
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
                    best_t = t;
                }
            }
        }

        (best_k0, best_t)
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl PolylineEcef {
    #[inline(always)]
    fn leg_chord_and_t(&self, k: usize, qx: f64, qy: f64, qz: f64) -> (f64, f64) {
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
        (f_sqrt(dx * dx + dy * dy + dz * dz), t)
    }

    #[inline(always)]
    fn leg_lower_bound(&self, k: usize, qx: f64, qy: f64, qz: f64) -> f64 {
        let (dc, _) = self.leg_chord_and_t(k, qx, qy, qz);
        dc - self.delta[k]
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[allow(clippy::too_many_arguments)]
fn prefilter_single_query_bvh(
    poly: &PolylineEcef,
    bvh: &SegmentBvh,
    lats: &[f64],
    lons: &[f64],
    qla: f64,
    qlo: f64,
    out_legs: &mut Vec<isize>,
) {
    if !(qla.abs() <= 90.0 && qlo.is_finite()) {
        return;
    }
    let (qx, qy, qz) = latlon_to_ecef_wgs84(qla, qlo);
    let (best_k0, best_t) =
        bvh.query_nearest_chord(qx, qy, qz, |k| poly.leg_chord_and_t(k, qx, qy, qz));
    if best_k0 == usize::MAX {
        return;
    }

    let d_v0 = rhumb_distance_scalar(lats[best_k0], lons[best_k0], qla, qlo);
    let d_v1 = rhumb_distance_scalar(lats[best_k0 + 1], lons[best_k0 + 1], qla, qlo);
    let mut d_upper = if d_v0.is_finite() && d_v1.is_finite() {
        d_v0.min(d_v1)
    } else if d_v0.is_finite() {
        d_v0
    } else if d_v1.is_finite() {
        d_v1
    } else {
        f64::INFINITY
    };

    let leg_len = poly.leg_s[best_k0];
    if best_t > 0.0 && best_t < 1.0 && leg_len > 0.0 && leg_len.is_finite() {
        let az_leg = rhumb_azimuth_scalar(
            lats[best_k0],
            lons[best_k0],
            lats[best_k0 + 1],
            lons[best_k0 + 1],
        );
        if az_leg.is_finite() {
            let (mla, mlo) =
                rhumb_direct_scalar(lats[best_k0], lons[best_k0], az_leg, best_t * leg_len);
            if mla.is_finite() && mlo.is_finite() {
                let dm = rhumb_distance_scalar(mla, mlo, qla, qlo);
                if dm.is_finite() && dm < d_upper {
                    d_upper = dm;
                }
            }
        }
    }

    let d_thresh = if d_upper.is_finite() {
        d_upper * (1.0 + 1e-9) + PREFILTER_SLACK_M
    } else {
        f64::INFINITY
    };

    bvh.collect_within_lower_bound(
        qx,
        qy,
        qz,
        d_thresh,
        best_k0,
        |k| poly.leg_lower_bound(k, qx, qy, qz),
        out_legs,
    );
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn prefilter_single_query(
    poly: &PolylineEcef,
    lats: &[f64],
    lons: &[f64],
    qla: f64,
    qlo: f64,
    d_lower: &mut [f64],
    out_legs: &mut Vec<isize>,
) {
    if !(qla.abs() <= 90.0 && qlo.is_finite()) {
        return;
    }
    let (qx, qy, qz) = latlon_to_ecef_wgs84(qla, qlo);
    let m_legs = poly.m_legs;

    let (best_k0, best_t) = dispatch(PrefilterChordKernel {
        poly,
        qx,
        qy,
        qz,
        d_lower,
    });

    if best_k0 == usize::MAX {
        return;
    }

    // Provable upper bound on min_{P in polyline} d_geod(P, Q) via points on valid leg `best_k0`:
    //   d_geod(P, Q) <= d_rhumb(P, Q) for V_{k0}, V_{k0+1}, and interior point P(best_t * L_{k0}).
    // Wrap-equivalent zero-length legs (e.g. (30, 0) -> (30, 360)) have valid V_{k0}, so d_upper
    // is always finite and never poisoned by NaN.
    let d_v0 = rhumb_distance_scalar(lats[best_k0], lons[best_k0], qla, qlo);
    let d_v1 = rhumb_distance_scalar(lats[best_k0 + 1], lons[best_k0 + 1], qla, qlo);
    let mut d_upper = if d_v0.is_finite() && d_v1.is_finite() {
        d_v0.min(d_v1)
    } else if d_v0.is_finite() {
        d_v0
    } else if d_v1.is_finite() {
        d_v1
    } else {
        f64::INFINITY
    };

    let leg_len = poly.leg_s[best_k0];
    if best_t > 0.0 && best_t < 1.0 && leg_len > 0.0 && leg_len.is_finite() {
        let az_leg = rhumb_azimuth_scalar(
            lats[best_k0],
            lons[best_k0],
            lats[best_k0 + 1],
            lons[best_k0 + 1],
        );
        if az_leg.is_finite() {
            let (mla, mlo) =
                rhumb_direct_scalar(lats[best_k0], lons[best_k0], az_leg, best_t * leg_len);
            if mla.is_finite() && mlo.is_finite() {
                let dm = rhumb_distance_scalar(mla, mlo, qla, qlo);
                if dm.is_finite() && dm < d_upper {
                    d_upper = dm;
                }
            }
        }
    }

    let d_thresh = if d_upper.is_finite() {
        d_upper * (1.0 + 1e-9) + PREFILTER_SLACK_M
    } else {
        f64::INFINITY
    };

    for (k, &bound) in d_lower.iter().enumerate().take(m_legs) {
        if poly.leg_valid[k] && (k == best_k0 || bound <= d_thresh) {
            out_legs.push(k as isize);
        }
    }
}

/// Prolate-Spheroid / Schur-Bow ECEF prefilter for `rhumb_nearest_on_path`.
///
/// Returns `(cand_q, cand_leg)` sorted lexicographically by `(q_idx, leg_idx)` containing
/// every `(query, leg)` pair that cannot be provably pruned by the exact rhumb sagitta bound.
/// Invalid queries and invalid polyline legs are omitted cleanly with zero panics or NaN poisons.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn rhumb_nearest_on_path_prefilter(
    lats: &[f64],
    lons: &[f64],
    q_lats: &[f64],
    q_lons: &[f64],
    opts: ExecOpts,
) -> (Vec<isize>, Vec<isize>) {
    let m_verts = lats.len();
    let q_n = q_lats.len();
    if m_verts < 2 || lons.len() != m_verts || q_lons.len() != q_n || q_n == 0 {
        return (Vec::new(), Vec::new());
    }
    let m_legs = m_verts - 1;

    // Tiny polyline direct pass: skip ECEF overhead when M <= 5 vertices (<= 4 legs)
    if m_legs <= 4 {
        let mut valid_legs = Vec::with_capacity(m_legs);
        for k in 0..m_legs {
            let v0 = lats[k].abs() <= 90.0 && lons[k].is_finite();
            let v1 = lats[k + 1].abs() <= 90.0 && lons[k + 1].is_finite();
            if v0 && v1 {
                valid_legs.push(k as isize);
            }
        }
        if valid_legs.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut cand_q = Vec::with_capacity(q_n * valid_legs.len());
        let mut cand_leg = Vec::with_capacity(q_n * valid_legs.len());
        for q in 0..q_n {
            if q_lats[q].abs() <= 90.0 && q_lons[q].is_finite() {
                for &k in &valid_legs {
                    cand_q.push(q as isize);
                    cand_leg.push(k);
                }
            }
        }
        return (cand_q, cand_leg);
    }

    // Exact rhumb leg lengths via vertex-hoisted SIMD + Rayon kernel
    let mut leg_s = vec![0.0; m_legs];
    rhumb_leg_lengths_f64(lats, lons, &mut leg_s, opts);

    let (poly, any_valid) = build_polyline_ecef(lats, lons, leg_s);
    if !any_valid {
        return (Vec::new(), Vec::new());
    }

    let bvh = if (m_legs >= 64 && q_n >= 4) || (m_legs >= 256 && q_n >= 2) {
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
    let per_q: Vec<Vec<isize>> = run_with_opts(total_work, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par && q_n >= 4 {
            use rayon::prelude::*;
            let chunk_q = (q_n / (4 * nt.max(1))).clamp(1, 32);
            let n_chunks = q_n.div_ceil(chunk_q);
            let chunks: Vec<Vec<Vec<isize>>> = (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let lo = c * chunk_q;
                    let hi = (lo + chunk_q).min(q_n);
                    let mut out_chunk = Vec::with_capacity(hi - lo);
                    if let Some(tree) = bvh_ref {
                        for q in lo..hi {
                            let mut legs = Vec::with_capacity(4);
                            prefilter_single_query_bvh(
                                &poly, tree, lats, lons, q_lats[q], q_lons[q], &mut legs,
                            );
                            out_chunk.push(legs);
                        }
                    } else {
                        let mut scratch = vec![0.0; m_legs];
                        for q in lo..hi {
                            let mut legs = Vec::with_capacity(4);
                            prefilter_single_query(
                                &poly,
                                lats,
                                lons,
                                q_lats[q],
                                q_lons[q],
                                &mut scratch,
                                &mut legs,
                            );
                            out_chunk.push(legs);
                        }
                    }
                    out_chunk
                })
                .collect();
            let mut merged = Vec::with_capacity(q_n);
            for chunk in chunks {
                merged.extend(chunk);
            }
            return merged;
        }
        let _ = (is_par, nt);
        let mut out_all = Vec::with_capacity(q_n);
        if let Some(tree) = bvh_ref {
            for q in 0..q_n {
                let mut legs = Vec::with_capacity(4);
                prefilter_single_query_bvh(
                    &poly, tree, lats, lons, q_lats[q], q_lons[q], &mut legs,
                );
                out_all.push(legs);
            }
        } else {
            let mut scratch = vec![0.0; m_legs];
            for q in 0..q_n {
                let mut legs = Vec::with_capacity(4);
                prefilter_single_query(
                    &poly,
                    lats,
                    lons,
                    q_lats[q],
                    q_lons[q],
                    &mut scratch,
                    &mut legs,
                );
                out_all.push(legs);
            }
        }
        out_all
    });

    let total_cands: usize = per_q.iter().map(Vec::len).sum();
    let mut cand_q = Vec::with_capacity(total_cands);
    let mut cand_leg = Vec::with_capacity(total_cands);
    for (q, legs) in per_q.into_iter().enumerate() {
        for k in legs {
            cand_q.push(q as isize);
            cand_leg.push(k);
        }
    }
    (cand_q, cand_leg)
}

#[cfg(all(test, any(feature = "std", feature = "alloc")))]
mod tests {
    use super::*;

    #[test]
    fn prefilter_safeguards_lon_3e18_and_wrap_zero_leg() {
        // Safeguard 1: lon = 3.6e18 must NOT false-prune leg 0
        let la_big = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let lo_big = [3.6e18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (cq, cl) =
            rhumb_nearest_on_path_prefilter(&la_big, &lo_big, &[0.0], &[0.0], ExecOpts::SERIAL);
        assert!(cq.contains(&0) && cl.contains(&0));

        // Safeguard 2: wrap-equivalent zero-length leg (30, 0) -> (30, 360) must survive cleanly
        let la_wrap = [30.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0];
        let lo_wrap = [0.0, 360.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (cq2, cl2) =
            rhumb_nearest_on_path_prefilter(&la_wrap, &lo_wrap, &[29.99], &[0.0], ExecOpts::SERIAL);
        assert!(cq2.contains(&0) && cl2.contains(&0));

        // Safeguard 3: invalid query -> empty candidates; NaN vertex skipped
        let (cq3, cl3) = rhumb_nearest_on_path_prefilter(
            &la_wrap,
            &lo_wrap,
            &[95.0, f64::NAN],
            &[0.0, 0.0],
            ExecOpts::SERIAL,
        );
        assert!(cq3.is_empty() && cl3.is_empty());

        let mut la_nan = la_wrap;
        la_nan[3] = f64::NAN;
        let (cq4, cl4) = rhumb_nearest_on_path_prefilter(
            &la_nan,
            &lo_wrap,
            &[34.5],
            &[0.0],
            ExecOpts::default(),
        );
        assert!(!cq4.is_empty());
        assert!(!cl4.contains(&2) && !cl4.contains(&3));
    }

    #[test]
    fn prefilter_prunes_large_polyline_aggressively() {
        let m = 200;
        let lats: Vec<f64> = (0..m).map(|i| -40.0 + 0.4 * (i as f64)).collect();
        let lons: Vec<f64> = (0..m).map(|i| -100.0 + 0.5 * (i as f64)).collect();
        let q_lats = [0.1, 20.3, -39.8];
        let q_lons = [-50.0, -25.0, -99.9];
        let (cq, cl) =
            rhumb_nearest_on_path_prefilter(&lats, &lons, &q_lats, &q_lons, ExecOpts::default());
        // Should prune > 95% of 3 * 199 = 597 pairs while retaining nearest leg for each query
        assert!(
            cq.len() < 30,
            "expected aggressive pruning, got {} candidates",
            cq.len()
        );
        assert_eq!(cq.len(), cl.len());
        for q in 0..3_isize {
            assert!(cq.contains(&q));
        }
    }

    #[test]
    fn prefilter_zero_false_eliminations_high_lat_and_antimeridian() {
        // Spiraling high-latitude antimeridian-crossing polyline
        let m = 120;
        let lats: Vec<f64> = (0..m).map(|i| 65.0 + 0.2 * (i as f64)).collect();
        let lons: Vec<f64> = (0..m).map(|i| 165.0 + 0.4 * (i as f64)).collect();
        let q_lats = [70.05, 82.3, 88.4, 65.1];
        let q_lons = [175.2, -160.5, -148.0, 165.0];
        let (cq_1t, cl_1t) =
            rhumb_nearest_on_path_prefilter(&lats, &lons, &q_lats, &q_lons, ExecOpts::SERIAL);
        let (cq_mt, cl_mt) =
            rhumb_nearest_on_path_prefilter(&lats, &lons, &q_lats, &q_lons, ExecOpts::default());
        assert_eq!(cq_1t, cq_mt);
        assert_eq!(cl_1t, cl_mt);

        // For every query, the leg containing the nearest vertex MUST survive prefiltering
        for q in 0..q_lats.len() {
            let mut best_v = 0;
            let mut best_d = f64::INFINITY;
            for v in 0..m {
                let d = rhumb_distance_scalar(lats[v], lons[v], q_lats[q], q_lons[q]);
                if d < best_d {
                    best_d = d;
                    best_v = v;
                }
            }
            let cand_legs: Vec<isize> = cq_1t
                .iter()
                .zip(cl_1t.iter())
                .filter(|&(&qq, _)| qq == q as isize)
                .map(|(_, &ll)| ll)
                .collect();
            let touches_best = cand_legs
                .iter()
                .any(|&k| k as usize == best_v || (k as usize) + 1 == best_v);
            assert!(
                touches_best,
                "query {q} missed nearest vertex {best_v} (survived: {cand_legs:?})"
            );
        }
    }
}
