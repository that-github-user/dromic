//! Packed `RhumbPoint` (11-f64), `RhumbLine` (17-f64), and `RhumbPointTable` `(V, 11)` kernels.
//!
//! 100% binary-layout compatible with `dromic._lines` and `dromic._rhumb_numba`, enabling
//! zero-copy cross-backend interoperability (`"numpy"` <-> `"numba"` <-> `"rust"`).
//!
//! ## 11-`f64` `RhumbPoint` / `RhumbPointTable` row layout
//! `[lat, lon, in180, rem_lon, is_pole, yp, xp, inv_xc, c2, xy, r_par]`
//!
//! ## 17-`f64` `RhumbLine` state layout
//! `[lat1, lat1_valid, lon1_w, s_azi, c_azi, t_azi, ym1, xm1, inv_xc1, c2_m, xy_m, dist_n, dist_s, r_par1, is_pole1, is_merid, is_zonal]`
//!
//! # Example
//!
//! ```
//! use dromic_core::table::{
//!     pack_rhumb_line, pack_rhumb_point, rhumb_line_pos_scalar, rhumb_point_inverse,
//! };
//!
//! let p1 = pack_rhumb_point(36.85, -76.29);
//! let p2 = pack_rhumb_point(50.80, -1.09);
//! let (azi, s12) = rhumb_point_inverse(&p1, &p2);
//!
//! let line = pack_rhumb_line(36.85, -76.29, azi);
//! let (lat2, lon2) = rhumb_line_pos_scalar(s12, &line);
//! assert!((lat2 - 50.80).abs() < 1e-11 && (lon2 - (-1.09)).abs() < 1e-11);
//! ```

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{collections::BinaryHeap, vec::Vec};
#[cfg(any(feature = "std", feature = "alloc"))]
use core::cmp::Ordering;
use core::f64::consts::PI;
#[cfg(feature = "rayon")]
use std::sync::OnceLock;

use crate::constants::{
    C_CHI_MU, C_CHI_PHI, C_MU_PHI, C_PHI_MU, DEG2RAD, POLE_EPS, RAD2DEG, WGS84_A, WGS84_E2,
    WGS84_ONE_M_E2, WGS84_RQ,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::geodesic::scalar::geodesic_distance_scalar;
use crate::math::{
    add_lon_wrap180, ang_diff_prereduced, atan2d_lat, atan2d_wrap360, canon_zero, f_asinh, f_atan2,
    f_cos, f_hypot, f_sin, f_sqrt, f_tan, rem360_ieee, sincosd, sincosd_lat, wrap_lon180,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::nearest_rhumb::PREFILTER_SLACK_M;
#[cfg(feature = "rayon")]
use crate::pool::compute_tile_size;
use crate::pool::{ExecOpts, run_with_opts};
use crate::rhumb::batch::{
    FloatSlice, add_lon_wrap180_simd, convert_aux_cos_simd, convert_aux_simd, dclenshaw_eval6_simd,
    dsinc_from_cs_simd, sincos_rad_lt_pi2,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::rhumb::matrix::{
    SoaVertices, cdist_from_soa, pdist_condensed_from_soa, pdist_square_from_soa,
};
use crate::rhumb::scalar::{convert_aux_cos_cs, convert_aux_cs, dclenshaw_eval6, dsinc_from_cs};
use crate::simd::math::{asinh_fast, atan2d_lat_simd, sincosd_lat_simd, tan_half_chi_num_den};
use crate::simd::{SimdF64, SimdKernel, dispatch};

/// Number of `f64` elements per packed `RhumbPoint` / `RhumbPointTable` row.
pub const RHUMB_POINT_LEN: usize = 11;
/// Number of `f64` elements in a packed `RhumbLine` state vector.
pub const RHUMB_LINE_LEN: usize = 17;
/// Threshold `M * N >= 250_000` for SoA hoisted `table_cdist`.
pub const TABLE_CDIST_SOA_THRESHOLD: usize = 250_000;

// ---------------------------------------------------------------------------
// State packers (11-f64 RhumbPoint & 17-f64 RhumbLine)
// ---------------------------------------------------------------------------

/// Pack a single WGS84 `(lat, lon)` into the exact 11-`f64` `RhumbPoint` state vector.
#[inline]
pub fn pack_rhumb_point(lat: f64, lon: f64) -> [f64; RHUMB_POINT_LEN] {
    let la = canon_zero(lat);
    let lo = canon_zero(lon);
    if !(la.abs() <= 90.0 && lo.is_finite()) {
        return [
            la,
            lo,
            0.0,
            f64::NAN,
            0.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ];
    }
    let in180 = (-180.0..=180.0).contains(&lo);
    let rem_lon = if in180 {
        canon_zero(lo)
    } else {
        rem360_ieee(lo)
    };
    let is_pole = la.abs() == 90.0;
    let (yp, xp) = sincosd_lat(la);
    let c2 = (xp - yp) * (xp + yp);
    let xy = xp * yp;
    let xc = convert_aux_cos_cs(&C_CHI_PHI, yp, xp, c2, xy);
    let inv_xc = if xc != 0.0 { 1.0 / xc } else { f64::INFINITY };
    let r_par = WGS84_A * xp / f_sqrt(1.0 - WGS84_E2 * yp * yp);
    [
        la,
        lo,
        if in180 { 1.0 } else { 0.0 },
        rem_lon,
        if is_pole { 1.0 } else { 0.0 },
        yp,
        xp,
        inv_xc,
        c2,
        xy,
        r_par,
    ]
}

/// Pack WGS84 `(lat1, lon1, azi)` into the exact 17-`f64` `RhumbLine` state vector.
#[inline]
pub fn pack_rhumb_line(lat1: f64, lon1: f64, azi: f64) -> [f64; RHUMB_LINE_LEN] {
    let la1 = canon_zero(lat1);
    let lo1 = canon_zero(lon1);
    let az = canon_zero(azi);
    if !(la1.abs() <= 90.0 && lo1.is_finite() && az.is_finite()) {
        return [
            la1,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0.0,
            0.0,
            0.0,
        ];
    }
    let (s_azi, c_azi) = sincosd(az);
    let (yp, xp) = sincosd_lat(la1);
    let c2_p = (xp - yp) * (xp + yp);
    let xy_p = xp * yp;
    let (ym1, xm1) = convert_aux_cs(&C_MU_PHI, yp, xp, c2_p, xy_p);
    let c2_m = (xm1 - ym1) * (xm1 + ym1);
    let xy_m = xm1 * ym1;
    let xc1 = convert_aux_cos_cs(&C_CHI_MU, ym1, xm1, c2_m, xy_m);

    let colat_mu = f_atan2(xm1, ym1.abs());
    let (dist_n, dist_s) = if ym1 >= 0.0 {
        (colat_mu, PI - colat_mu)
    } else {
        (PI - colat_mu, colat_mu)
    };
    let r_par = WGS84_A * xp / f_sqrt(1.0 - WGS84_E2 * yp * yp);

    [
        la1,
        la1,
        wrap_lon180(lo1),
        s_azi,
        c_azi,
        if c_azi != 0.0 { s_azi / c_azi } else { 0.0 },
        ym1,
        xm1,
        if xc1 != 0.0 { 1.0 / xc1 } else { f64::INFINITY },
        c2_m,
        xy_m,
        dist_n,
        dist_s,
        r_par,
        if la1.abs() == 90.0 { 1.0 } else { 0.0 },
        if s_azi == 0.0 { 1.0 } else { 0.0 },
        if c_azi == 0.0 { 1.0 } else { 0.0 },
    ]
}

// ---------------------------------------------------------------------------
// RhumbLine scalar & batch evaluation over packed 17-f64 state
// ---------------------------------------------------------------------------

/// Evaluate `RhumbLine` position `(lat2, lon2)` for scalar `s12` (m) over a packed 17-`f64` state.
#[inline]
pub fn rhumb_line_pos_scalar(s12: f64, state: &[f64]) -> (f64, f64) {
    if state.len() != RHUMB_LINE_LEN {
        return (f64::NAN, f64::NAN);
    }
    let lat1_canon = state[1];
    if !lat1_canon.is_finite() || !s12.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let lon1_w = state[2];
    if s12 == 0.0 {
        return (lat1_canon, lon1_w);
    }

    let at_pole_start = state[14] != 0.0;
    let is_merid = state[15] != 0.0;
    let is_zonal = state[16] != 0.0;
    let s_azi = state[3];
    let r_par = state[13];

    if is_zonal {
        if at_pole_start {
            return (lat1_canon, f64::NAN);
        }
        let dlon_z = (s12 * s_azi / r_par) * RAD2DEG;
        if !dlon_z.is_finite() {
            return (lat1_canon, f64::NAN);
        }
        return (lat1_canon, add_lon_wrap180(lon1_w, dlon_z));
    }

    let c_azi = state[4];
    let dist_n = state[11];
    let dist_s = state[12];
    let mu12 = (s12 * c_azi) / WGS84_RQ;
    if mu12 > dist_n + POLE_EPS || -mu12 > dist_s + POLE_EPS {
        return (f64::NAN, f64::NAN);
    }

    if mu12 == 0.0 {
        if is_merid {
            return (lat1_canon, lon1_w);
        }
        if at_pole_start {
            return (lat1_canon, f64::NAN);
        }
        let dlon_z = (s12 * s_azi / r_par) * RAD2DEG;
        if !dlon_z.is_finite() {
            return (lat1_canon, f64::NAN);
        }
        return (lat1_canon, add_lon_wrap180(lon1_w, dlon_z));
    }

    let lat1 = state[0];
    if mu12 >= dist_n - POLE_EPS && (mu12 != 0.0 || lat1 == 90.0) {
        return (90.0, if is_merid { lon1_w } else { f64::NAN });
    }
    if -mu12 >= dist_s - POLE_EPS && (mu12 != 0.0 || lat1 == -90.0) {
        return (-90.0, if is_merid { lon1_w } else { f64::NAN });
    }

    let y_mu1 = state[6];
    let x_mu1 = state[7];
    let s_m = f_sin(mu12);
    let c_m = f_cos(mu12);
    let mut y_mu2 = y_mu1 * c_m + x_mu1 * s_m;
    let mut x_mu2 = (x_mu1 * c_m - y_mu1 * s_m).max(0.0);
    let inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2);
    y_mu2 *= inv_r;
    x_mu2 *= inv_r;

    let c2_mu2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2);
    let xy_mu2 = x_mu2 * y_mu2;
    let (y_phi2, x_phi2) = convert_aux_cs(&C_PHI_MU, y_mu2, x_mu2, c2_mu2, xy_mu2);
    let lat2 = atan2d_lat(y_phi2, x_phi2);

    if is_merid {
        return (lat2, lon1_w);
    }
    if at_pole_start {
        return (lat2, f64::NAN);
    }

    let xc2 = convert_aux_cos_cs(&C_CHI_MU, y_mu2, x_mu2, c2_mu2, xy_mu2);
    let d2 = mu12 * mu12;
    let dsinc = dsinc_from_cs(y_mu1, x_mu1, y_mu2, x_mu2, mu12);
    let x_bar = state[9] + c2_mu2;
    let dx = -4.0 * (y_mu1 * x_mu2 + x_mu1 * y_mu2) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = state[10] + xy_mu2;
    let dz = 2.0 * (x_mu1 * x_mu2 - y_mu1 * y_mu2) * dsinc;
    let d_mc = dclenshaw_eval6(&C_CHI_MU, x_bar, dx, d2q_dx, z_bar, dz);
    let chi12 = mu12 * (1.0 + d_mc);
    let psi12 = f_asinh((state[8] + 1.0 / xc2) * f_tan(0.5 * chi12));
    let dlon_deg = (psi12 * state[5]) * RAD2DEG;
    if !dlon_deg.is_finite() {
        return (lat2, f64::NAN);
    }
    (lat2, add_lon_wrap180(lon1_w, dlon_deg))
}

struct RhumbLinePosKernel<'a, T: FloatSlice + ?Sized> {
    s12: &'a T,
    state: &'a [f64],
    lo: usize,
    hi: usize,
    out_lat: &'a mut [f64],
    out_lon: &'a mut [f64],
}

impl<T: FloatSlice + ?Sized> SimdKernel for RhumbLinePosKernel<'_, T> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let n = self.hi - self.lo;
        // Fast SIMD path applies to oblique non-polar lines; meridional / zonal / polar lines
        // are already tiny closed-form scalar loops.
        let line_simd = self.state[0].abs() <= 89.9
            && self.state[14] == 0.0
            && self.state[15] == 0.0
            && self.state[16] == 0.0;
        if !line_simd {
            for k in 0..n {
                let (la, lo) = rhumb_line_pos_scalar(self.s12.get_f64(self.lo + k), self.state);
                self.out_lat[k] = la;
                self.out_lon[k] = lo;
            }
            return;
        }

        let lanes = S::LANES;
        let all_bits = if lanes >= 32 {
            u32::MAX
        } else {
            (1u32 << lanes) - 1
        };
        let vec_end = (n / lanes) * lanes;

        let zero = S::splat(0.0);
        let one = S::splat(1.0);
        let half = S::splat(0.5);
        let one_five = S::splat(1.5);
        let r2d = S::splat(RAD2DEG);
        let lon1_w = S::splat(self.state[2]);
        let c_azi_inv_rq = S::splat(self.state[4] / WGS84_RQ);
        let t_azi_r2d = S::splat(self.state[5] * RAD2DEG);
        let ym1 = S::splat(self.state[6]);
        let xm1 = S::splat(self.state[7]);
        let inv_xc1 = S::splat(self.state[8]);
        let c2_m1 = S::splat(self.state[9]);
        let xy_m1 = S::splat(self.state[10]);
        let max_pos_mu = S::splat((self.state[11] - 1e-3).min(1.55));
        let max_neg_mu = S::splat(-((self.state[12] - 1e-3).min(1.55)));
        let min_abs_mu = S::splat(1e-100);
        let max_dlon = S::splat(1e12);

        let mut off = 0;
        while off < vec_end {
            let base = self.lo + off;
            let dist = self.s12.load_simd::<S>(base);
            let mu12 = dist.mul(c_azi_inv_rq);
            let fast = S::mask_and(
                S::mask_and(dist.is_finite(), dist.cmp_ne(zero)),
                S::mask_and(
                    mu12.abs().cmp_ge(min_abs_mu),
                    S::mask_and(mu12.cmp_lt(max_pos_mu), mu12.cmp_gt(max_neg_mu)),
                ),
            );
            let bits = S::bitmask(fast);
            if bits == 0 {
                for k in 0..lanes {
                    let (la, lo) = rhumb_line_pos_scalar(self.s12.get_f64(base + k), self.state);
                    self.out_lat[off + k] = la;
                    self.out_lon[off + k] = lo;
                }
                off += lanes;
                continue;
            }

            let mu12_s = if bits == all_bits {
                mu12
            } else {
                S::select(fast, mu12, S::splat(0.01))
            };
            let (s_m, c_m) = sincos_rad_lt_pi2(mu12_s);
            let mut y_mu2 = xm1.fma(s_m, ym1.mul(c_m));
            let mut x_mu2 = ym1.fnmadd(s_m, xm1.mul(c_m)).max(zero);
            let norm2 = x_mu2.fma(x_mu2, y_mu2.mul(y_mu2));
            let inv_r = half.fnmadd(norm2, one_five);
            y_mu2 = y_mu2.mul(inv_r);
            x_mu2 = x_mu2.mul(inv_r);

            let half_mu12 = half.mul(mu12_s);
            let d2q = half_mu12.mul(half_mu12);
            let dsinc = dsinc_from_cs_simd(ym1, xm1, y_mu2, x_mu2, mu12_s, d2q.mul(S::splat(4.0)));

            let c2_m2 = x_mu2.sub(y_mu2).mul(x_mu2.add(y_mu2));
            let xy_m2 = x_mu2.mul(y_mu2);
            let (y_phi2, x_phi2) = convert_aux_simd(C_PHI_MU, y_mu2, x_mu2, c2_m2, xy_m2);
            atan2d_lat_simd(y_phi2, x_phi2).store_unaligned(&mut self.out_lat[off..]);

            let xc2 = convert_aux_cos_simd(C_CHI_MU, y_mu2, x_mu2, c2_m2, xy_m2);
            let sin_sum = ym1.fma(x_mu2, xm1.mul(y_mu2));
            let cos_sum = ym1.fnmadd(y_mu2, xm1.mul(x_mu2));
            let x_bar = c2_m1.add(c2_m2);
            let dx = S::splat(-4.0).mul(sin_sum).mul(dsinc);
            let d2q_dx = d2q.mul(dx);
            let z_bar = xy_m1.add(xy_m2);
            let dz = S::splat(2.0).mul(cos_sum).mul(dsinc);

            let d_mc = dclenshaw_eval6_simd(C_CHI_MU, x_bar, dx, d2q_dx, z_bar, dz);
            let half_chi12 = half_mu12.fma(d_mc, half_mu12);
            let (t_num, t_den) = tan_half_chi_num_den(half_chi12);
            let psi12 = asinh_fast(inv_xc1.fma(xc2, one).mul(t_num).div(xc2.mul(t_den)));
            let dlon_deg = psi12.mul(t_azi_r2d);
            let _ = r2d;
            let final_mask = S::mask_and(fast, dlon_deg.abs().cmp_lt(max_dlon));
            let final_bits = S::bitmask(final_mask);

            add_lon_wrap180_simd(lon1_w, dlon_deg).store_unaligned(&mut self.out_lon[off..]);

            if final_bits != all_bits {
                let mut bad = (!final_bits) & all_bits;
                while bad != 0 {
                    let k = bad.trailing_zeros() as usize;
                    let (la, lo) = rhumb_line_pos_scalar(self.s12.get_f64(base + k), self.state);
                    self.out_lat[off + k] = la;
                    self.out_lon[off + k] = lo;
                    bad &= bad - 1;
                }
            }
            off += lanes;
        }
        while off < n {
            let (la, lo) = rhumb_line_pos_scalar(self.s12.get_f64(self.lo + off), self.state);
            self.out_lat[off] = la;
            self.out_lon[off] = lo;
            off += 1;
        }
    }
}

fn run_line_pos_batch<T: FloatSlice + ?Sized>(
    s12: &T,
    state: &[f64],
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    opts: ExecOpts,
) {
    let n = s12.len().min(out_lat.len()).min(out_lon.len());
    if n == 0 {
        return;
    }
    if state.len() != RHUMB_LINE_LEN || !state[1].is_finite() {
        out_lat[..n].fill(f64::NAN);
        out_lon[..n].fill(f64::NAN);
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_lat[..n]
                .par_chunks_mut(tile)
                .zip(out_lon[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (la_blk, lo_blk))| {
                    let lo = c * tile;
                    let hi = lo + la_blk.len();
                    dispatch(RhumbLinePosKernel {
                        s12,
                        state,
                        lo,
                        hi,
                        out_lat: la_blk,
                        out_lon: lo_blk,
                    });
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch(RhumbLinePosKernel {
            s12,
            state,
            lo: 0,
            hi: n,
            out_lat: &mut out_lat[..n],
            out_lon: &mut out_lon[..n],
        });
    });
}

/// Evaluate `RhumbLine` batch positions for `f64` distances over a packed 17-`f64` state (SIMD + Rayon).
pub fn rhumb_line_pos_batch(
    s12: &[f64],
    state: &[f64],
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    opts: ExecOpts,
) {
    run_line_pos_batch(s12, state, out_lat, out_lon, opts);
}

/// Evaluate `RhumbLine` batch positions for `f32` distances (SIMD hardware-widened + Rayon).
pub fn rhumb_line_pos_batch_f32(
    s12: &[f32],
    state: &[f64],
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    opts: ExecOpts,
) {
    run_line_pos_batch(s12, state, out_lat, out_lon, opts);
}

// ---------------------------------------------------------------------------
// RhumbPoint scalar evaluation over packed 11-f64 states
// ---------------------------------------------------------------------------

#[inline(always)]
fn lam12_from_states(s1: &[f64], s2: &[f64]) -> f64 {
    let lo1 = s1[1];
    let lo2 = s2[1];
    if lo1 == lo2 {
        return 0.0;
    }
    if s1[2] != 0.0 && s2[2] != 0.0 {
        let d = lo2 - lo1;
        if d > -180.0 && d < 180.0 {
            return d * DEG2RAD;
        }
    }
    ang_diff_prereduced(lo1, lo2, -s1[3], s2[3]) * DEG2RAD
}

/// Scalar `RhumbPoint.inverse_to` over two packed 11-`f64` states.
#[inline]
pub fn rhumb_point_inverse(s1: &[f64], s2: &[f64]) -> (f64, f64) {
    if s1.len() != RHUMB_POINT_LEN || s2.len() != RHUMB_POINT_LEN {
        return (f64::NAN, f64::NAN);
    }
    if s1[3].is_nan() || s2[3].is_nan() {
        return (f64::NAN, f64::NAN);
    }
    let la1 = s1[0];
    let la2 = s2[0];
    let lam12 = lam12_from_states(s1, s2);
    let at_pole1 = s1[4] != 0.0;
    if at_pole1 && la1 == la2 {
        return (atan2d_wrap360(canon_zero(lam12), 0.0), 0.0);
    }
    let r_par1 = s1[10];
    if la1 == la2 {
        if lam12 == 0.0 {
            return (0.0, 0.0);
        }
        return (
            if lam12 > 0.0 { 90.0 } else { 270.0 },
            canon_zero(r_par1 * lam12.abs()),
        );
    }

    let phi12 = (la2 - la1) * DEG2RAD;
    let y1 = s1[5];
    let x1 = s1[6];
    let y2 = s2[5];
    let x2 = s2[6];
    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(y1, x1, y2, x2, phi12);
    let x_bar = s1[8] + s2[8];
    let dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = s1[9] + s2[9];
    let dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc;

    let mu12 = phi12 * (1.0 + dclenshaw_eval6(&C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz));
    if lam12 == 0.0 || at_pole1 || s2[4] != 0.0 {
        return (
            if phi12 > 0.0 { 0.0 } else { 180.0 },
            canon_zero(WGS84_RQ * mu12.abs()),
        );
    }

    let chi12 = phi12 * (1.0 + dclenshaw_eval6(&C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz));
    let psi12 = f_asinh((s1[7] + s2[7]) * f_tan(0.5 * chi12));
    let azi = if psi12 == 0.0 && lam12 == 0.0 {
        0.0
    } else {
        atan2d_wrap360(canon_zero(lam12), canon_zero(psi12))
    };

    let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
        r_par1 * lam12.abs()
    } else if psi12.is_infinite() {
        WGS84_RQ * mu12.abs()
    } else if psi12.abs() < 1e100 {
        WGS84_RQ * f_sqrt(lam12 * lam12 + psi12 * psi12) * (mu12 / psi12).abs()
    } else {
        WGS84_RQ * f_hypot(lam12, psi12) * (mu12 / psi12).abs()
    };
    (azi, canon_zero(s12))
}

/// Scalar `RhumbPoint.distance_to` over two packed 11-`f64` states.
#[inline]
pub fn rhumb_point_distance(s1: &[f64], s2: &[f64]) -> f64 {
    if s1.len() != RHUMB_POINT_LEN || s2.len() != RHUMB_POINT_LEN {
        return f64::NAN;
    }
    if s1[3].is_nan() || s2[3].is_nan() {
        return f64::NAN;
    }
    let la1 = s1[0];
    let la2 = s2[0];
    let at_pole1 = s1[4] != 0.0;
    if at_pole1 && la1 == la2 {
        return 0.0;
    }
    let lam12 = lam12_from_states(s1, s2);
    let r_par1 = s1[10];
    if la1 == la2 {
        return canon_zero(r_par1 * lam12.abs());
    }

    let phi12 = (la2 - la1) * DEG2RAD;
    let y1 = s1[5];
    let x1 = s1[6];
    let y2 = s2[5];
    let x2 = s2[6];
    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(y1, x1, y2, x2, phi12);
    let x_bar = s1[8] + s2[8];
    let dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = s1[9] + s2[9];
    let dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc;

    let mu12 = phi12 * (1.0 + dclenshaw_eval6(&C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz));
    if lam12 == 0.0 || at_pole1 || s2[4] != 0.0 {
        return canon_zero(WGS84_RQ * mu12.abs());
    }

    let chi12 = phi12 * (1.0 + dclenshaw_eval6(&C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz));
    let psi12 = f_asinh((s1[7] + s2[7]) * f_tan(0.5 * chi12));

    let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
        r_par1 * lam12.abs()
    } else if psi12.is_infinite() {
        WGS84_RQ * mu12.abs()
    } else if psi12.abs() < 1e100 {
        WGS84_RQ * f_sqrt(lam12 * lam12 + psi12 * psi12) * (mu12 / psi12).abs()
    } else {
        WGS84_RQ * f_hypot(lam12, psi12) * (mu12 / psi12).abs()
    };
    canon_zero(s12)
}

/// Scalar `RhumbPoint.azimuth_to` over two packed 11-`f64` states.
#[inline]
pub fn rhumb_point_azimuth(s1: &[f64], s2: &[f64]) -> f64 {
    if s1.len() != RHUMB_POINT_LEN || s2.len() != RHUMB_POINT_LEN {
        return f64::NAN;
    }
    if s1[3].is_nan() || s2[3].is_nan() {
        return f64::NAN;
    }
    let la1 = s1[0];
    let la2 = s2[0];
    let lam12 = lam12_from_states(s1, s2);
    if la1 == la2 {
        if lam12 > 0.0 {
            return 90.0;
        }
        if lam12 < 0.0 {
            return 270.0;
        }
        return 0.0;
    }
    if lam12 == 0.0 || s1[4] != 0.0 || s2[4] != 0.0 {
        return if la2 > la1 { 0.0 } else { 180.0 };
    }
    let phi12 = (la2 - la1) * DEG2RAD;
    let y1 = s1[5];
    let x1 = s1[6];
    let y2 = s2[5];
    let x2 = s2[6];
    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(y1, x1, y2, x2, phi12);
    let x_bar = s1[8] + s2[8];
    let dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = s1[9] + s2[9];
    let dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc;

    let chi12 = phi12 * (1.0 + dclenshaw_eval6(&C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz));
    let psi12 = f_asinh((s1[7] + s2[7]) * f_tan(0.5 * chi12));
    if psi12 == 0.0 && lam12 == 0.0 {
        return 0.0;
    }
    atan2d_wrap360(canon_zero(lam12), canon_zero(psi12))
}

// ---------------------------------------------------------------------------
// RhumbPointTable build, edges, 1->K, pdist, cdist
// ---------------------------------------------------------------------------

struct BuildTableKernel<'a> {
    lats: &'a [f64],
    lons: &'a [f64],
    lo: usize,
    hi: usize,
    out_state: &'a mut [f64],
}

impl SimdKernel for BuildTableKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let lanes = S::LANES;
        let all_bits = if lanes >= 32 {
            u32::MAX
        } else {
            (1u32 << lanes) - 1
        };
        let n = self.hi - self.lo;
        let vec_end = (n / lanes) * lanes;

        let zero = S::splat(0.0);
        let one = S::splat(1.0);
        let max_lat = S::splat(89.9);
        let max_lon = S::splat(360.0);
        let c180 = S::splat(180.0);
        let neg180 = S::splat(-180.0);
        let c360 = S::splat(360.0);
        let a_v = S::splat(WGS84_A);
        let e2_v = S::splat(WGS84_E2);

        let mut la_buf = [0.0_f64; 8];
        let mut lo_buf = [0.0_f64; 8];
        let mut in180_buf = [0.0_f64; 8];
        let mut rem_buf = [0.0_f64; 8];
        let mut yp_buf = [0.0_f64; 8];
        let mut xp_buf = [0.0_f64; 8];
        let mut ixc_buf = [0.0_f64; 8];
        let mut c2_buf = [0.0_f64; 8];
        let mut xy_buf = [0.0_f64; 8];
        let mut rpar_buf = [0.0_f64; 8];

        let mut off = 0;
        while off < vec_end {
            let base = self.lo + off;
            let la = S::load_unaligned(&self.lats[base..]);
            let lo = S::load_unaligned(&self.lons[base..]);
            let fast = S::mask_and(la.abs().cmp_le(max_lat), lo.abs().cmp_le(max_lon));
            let bits = S::bitmask(fast);
            if bits == 0 {
                for k in 0..lanes {
                    let dst = (off + k) * RHUMB_POINT_LEN;
                    self.out_state[dst..dst + RHUMB_POINT_LEN].copy_from_slice(&pack_rhumb_point(
                        self.lats[base + k],
                        self.lons[base + k],
                    ));
                }
                off += lanes;
                continue;
            }

            let la_s = if bits == all_bits {
                la
            } else {
                S::select(fast, la, zero)
            };
            let lo_s = if bits == all_bits {
                lo
            } else {
                S::select(fast, lo, zero)
            };
            let la_c = la_s.add(zero);
            let lo_c = lo_s.add(zero);

            let hi180 = lo_c.cmp_gt(c180);
            let lo180 = lo_c.cmp_lt(neg180);
            let in180_m = S::mask_not(S::mask_or(hi180, lo180));
            let in180_v = S::select(in180_m, one, zero);
            let rem_v = S::select(
                hi180,
                lo_c.sub(c360),
                S::select(lo180, lo_c.add(c360), lo_c),
            )
            .add(zero);

            let (yp, xp) = sincosd_lat_simd(la_c);
            let c2 = xp.sub(yp).mul(xp.add(yp));
            let xy = xp.mul(yp);
            let xc = convert_aux_cos_simd(C_CHI_PHI, yp, xp, c2, xy);
            let inv_xc = one.div(xc);
            let r_par = a_v.mul(xp).div(e2_v.fnmadd(yp.mul(yp), one).sqrt());

            la_c.store_unaligned(&mut la_buf[..lanes]);
            lo_c.store_unaligned(&mut lo_buf[..lanes]);
            in180_v.store_unaligned(&mut in180_buf[..lanes]);
            rem_v.store_unaligned(&mut rem_buf[..lanes]);
            yp.store_unaligned(&mut yp_buf[..lanes]);
            xp.store_unaligned(&mut xp_buf[..lanes]);
            inv_xc.store_unaligned(&mut ixc_buf[..lanes]);
            c2.store_unaligned(&mut c2_buf[..lanes]);
            xy.store_unaligned(&mut xy_buf[..lanes]);
            r_par.store_unaligned(&mut rpar_buf[..lanes]);

            for k in 0..lanes {
                let dst = (off + k) * RHUMB_POINT_LEN;
                let row = &mut self.out_state[dst..dst + RHUMB_POINT_LEN];
                row[0] = la_buf[k];
                row[1] = lo_buf[k];
                row[2] = in180_buf[k];
                row[3] = rem_buf[k];
                row[4] = 0.0;
                row[5] = yp_buf[k];
                row[6] = xp_buf[k];
                row[7] = ixc_buf[k];
                row[8] = c2_buf[k];
                row[9] = xy_buf[k];
                row[10] = rpar_buf[k];
            }

            if bits != all_bits {
                let mut bad = (!bits) & all_bits;
                while bad != 0 {
                    let k = bad.trailing_zeros() as usize;
                    let dst = (off + k) * RHUMB_POINT_LEN;
                    self.out_state[dst..dst + RHUMB_POINT_LEN].copy_from_slice(&pack_rhumb_point(
                        self.lats[base + k],
                        self.lons[base + k],
                    ));
                    bad &= bad - 1;
                }
            }
            off += lanes;
        }
        while off < n {
            let dst = off * RHUMB_POINT_LEN;
            self.out_state[dst..dst + RHUMB_POINT_LEN].copy_from_slice(&pack_rhumb_point(
                self.lats[self.lo + off],
                self.lons[self.lo + off],
            ));
            off += 1;
        }
    }
}

/// Build packed `(V, 11)` row-major vertex table into `out_state` (`len == V * 11`, SIMD + Rayon).
pub fn build_point_table(lats: &[f64], lons: &[f64], out_state: &mut [f64], opts: ExecOpts) {
    let v = lats
        .len()
        .min(lons.len())
        .min(out_state.len() / RHUMB_POINT_LEN);
    if v == 0 {
        return;
    }
    run_with_opts(v, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(v, 8, nt);
            out_state[..v * RHUMB_POINT_LEN]
                .par_chunks_mut(tile * RHUMB_POINT_LEN)
                .enumerate()
                .for_each(|(c, chunk)| {
                    let lo = c * tile;
                    let hi = lo + chunk.len() / RHUMB_POINT_LEN;
                    dispatch(BuildTableKernel {
                        lats,
                        lons,
                        lo,
                        hi,
                        out_state: chunk,
                    });
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch(BuildTableKernel {
            lats,
            lons,
            lo: 0,
            hi: v,
            out_state: &mut out_state[..v * RHUMB_POINT_LEN],
        });
    });
}

#[inline(always)]
fn row_slice(state: &[f64], idx: isize, v: usize) -> Option<&[f64]> {
    let u = idx as usize;
    if u < v {
        let off = u * RHUMB_POINT_LEN;
        Some(&state[off..off + RHUMB_POINT_LEN])
    } else {
        None
    }
}

/// Evaluate rhumb distances for indexed edges `(u_idx[k] -> v_idx[k])`.
pub fn table_distance_edges(
    state: &[f64],
    u_idx: &[isize],
    v_idx: &[isize],
    out: &mut [f64],
    opts: ExecOpts,
) {
    let v = state.len() / RHUMB_POINT_LEN;
    let e = u_idx.len().min(v_idx.len()).min(out.len());
    if e == 0 {
        return;
    }
    run_with_opts(e, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = crate::pool::compute_tile_size(e, 8, nt);
            out[..e]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, blk)| {
                    let base = c * tile;
                    for (k, slot) in blk.iter_mut().enumerate() {
                        let idx = base + k;
                        *slot = match (
                            row_slice(state, u_idx[idx], v),
                            row_slice(state, v_idx[idx], v),
                        ) {
                            (Some(su), Some(sv)) => rhumb_point_distance(su, sv),
                            _ => f64::NAN,
                        };
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..e {
            out[i] = match (row_slice(state, u_idx[i], v), row_slice(state, v_idx[i], v)) {
                (Some(su), Some(sv)) => rhumb_point_distance(su, sv),
                _ => f64::NAN,
            };
        }
    });
}

/// Evaluate `(azi, s12)` for indexed edges `(u_idx[k] -> v_idx[k])`.
pub fn table_inverse_edges(
    state: &[f64],
    u_idx: &[isize],
    v_idx: &[isize],
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let v = state.len() / RHUMB_POINT_LEN;
    let e = u_idx
        .len()
        .min(v_idx.len())
        .min(out_azi.len())
        .min(out_s12.len());
    if e == 0 {
        return;
    }
    run_with_opts(e, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = crate::pool::compute_tile_size(e, 8, nt);
            out_azi[..e]
                .par_chunks_mut(tile)
                .zip(out_s12[..e].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (az_blk, s_blk))| {
                    let base = c * tile;
                    for k in 0..az_blk.len() {
                        let idx = base + k;
                        let (az, s) = match (
                            row_slice(state, u_idx[idx], v),
                            row_slice(state, v_idx[idx], v),
                        ) {
                            (Some(su), Some(sv)) => rhumb_point_inverse(su, sv),
                            _ => (f64::NAN, f64::NAN),
                        };
                        az_blk[k] = az;
                        s_blk[k] = s;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..e {
            let (az, s) = match (row_slice(state, u_idx[i], v), row_slice(state, v_idx[i], v)) {
                (Some(su), Some(sv)) => rhumb_point_inverse(su, sv),
                _ => (f64::NAN, f64::NAN),
            };
            out_azi[i] = az;
            out_s12[i] = s;
        }
    });
}

/// Evaluate rhumb azimuths `[0, 360)` for indexed edges `(u_idx[k] -> v_idx[k])`.
pub fn table_azimuth_edges(
    state: &[f64],
    u_idx: &[isize],
    v_idx: &[isize],
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    let v = state.len() / RHUMB_POINT_LEN;
    let e = u_idx.len().min(v_idx.len()).min(out_azi.len());
    if e == 0 {
        return;
    }
    run_with_opts(e, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = crate::pool::compute_tile_size(e, 8, nt);
            out_azi[..e]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, blk)| {
                    let base = c * tile;
                    for (k, slot) in blk.iter_mut().enumerate() {
                        let idx = base + k;
                        *slot = match (
                            row_slice(state, u_idx[idx], v),
                            row_slice(state, v_idx[idx], v),
                        ) {
                            (Some(su), Some(sv)) => rhumb_point_azimuth(su, sv),
                            _ => f64::NAN,
                        };
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..e {
            out_azi[i] = match (row_slice(state, u_idx[i], v), row_slice(state, v_idx[i], v)) {
                (Some(su), Some(sv)) => rhumb_point_azimuth(su, sv),
                _ => f64::NAN,
            };
        }
    });
}

/// Evaluate `1 -> K` distances from packed 11-`f64` `u_state` to table vertices `v_idx`.
pub fn table_distance_1tok(
    u_state: &[f64],
    state: &[f64],
    v_idx: &[isize],
    out: &mut [f64],
    opts: ExecOpts,
) {
    let v = state.len() / RHUMB_POINT_LEN;
    let n = v_idx.len().min(out.len());
    if n == 0 {
        return;
    }
    if u_state.len() != RHUMB_POINT_LEN || u_state[3].is_nan() {
        out[..n].fill(f64::NAN);
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = crate::pool::compute_tile_size(n, 8, nt);
            out[..n]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, blk)| {
                    let base = c * tile;
                    for (k, slot) in blk.iter_mut().enumerate() {
                        *slot = match row_slice(state, v_idx[base + k], v) {
                            Some(sv) => rhumb_point_distance(u_state, sv),
                            None => f64::NAN,
                        };
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            out[i] = match row_slice(state, v_idx[i], v) {
                Some(sv) => rhumb_point_distance(u_state, sv),
                None => f64::NAN,
            };
        }
    });
}

/// Evaluate `1 -> K` `(azi, s12)` from packed 11-`f64` `u_state` to table vertices `v_idx`.
pub fn table_inverse_1tok(
    u_state: &[f64],
    state: &[f64],
    v_idx: &[isize],
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let v = state.len() / RHUMB_POINT_LEN;
    let n = v_idx.len().min(out_azi.len()).min(out_s12.len());
    if n == 0 {
        return;
    }
    if u_state.len() != RHUMB_POINT_LEN || u_state[3].is_nan() {
        out_azi[..n].fill(f64::NAN);
        out_s12[..n].fill(f64::NAN);
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = crate::pool::compute_tile_size(n, 8, nt);
            out_azi[..n]
                .par_chunks_mut(tile)
                .zip(out_s12[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (az_blk, s_blk))| {
                    let base = c * tile;
                    for k in 0..az_blk.len() {
                        let (az, s) = match row_slice(state, v_idx[base + k], v) {
                            Some(sv) => rhumb_point_inverse(u_state, sv),
                            None => (f64::NAN, f64::NAN),
                        };
                        az_blk[k] = az;
                        s_blk[k] = s;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (az, s) = match row_slice(state, v_idx[i], v) {
                Some(sv) => rhumb_point_inverse(u_state, sv),
                None => (f64::NAN, f64::NAN),
            };
            out_azi[i] = az;
            out_s12[i] = s;
        }
    });
}

/// Evaluate `1 -> K` azimuths from packed 11-`f64` `u_state` to table vertices `v_idx`.
pub fn table_azimuth_1tok(
    u_state: &[f64],
    state: &[f64],
    v_idx: &[isize],
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    let v = state.len() / RHUMB_POINT_LEN;
    let n = v_idx.len().min(out_azi.len());
    if n == 0 {
        return;
    }
    if u_state.len() != RHUMB_POINT_LEN || u_state[3].is_nan() {
        out_azi[..n].fill(f64::NAN);
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = crate::pool::compute_tile_size(n, 8, nt);
            out_azi[..n]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, blk)| {
                    let base = c * tile;
                    for (k, slot) in blk.iter_mut().enumerate() {
                        *slot = match row_slice(state, v_idx[base + k], v) {
                            Some(sv) => rhumb_point_azimuth(u_state, sv),
                            None => f64::NAN,
                        };
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            out_azi[i] = match row_slice(state, v_idx[i], v) {
                Some(sv) => rhumb_point_azimuth(u_state, sv),
                None => f64::NAN,
            };
        }
    });
}

/// Condensed upper-triangle pairwise distances directly from packed `(V, 11)` table state.
///
/// Uses zero-trig SoA extraction + multi-ISA SIMD when `M >= 8`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn table_pdist_condensed(state: &[f64], out_cond: &mut [f64], opts: ExecOpts) {
    let m = state.len() / RHUMB_POINT_LEN;
    let k_pairs = (m * m.saturating_sub(1)) / 2;
    if k_pairs == 0 || out_cond.len() < k_pairs {
        return;
    }
    if m >= 8 {
        let verts = SoaVertices::from_table_state(state);
        pdist_condensed_from_soa(&verts, out_cond, opts);
        return;
    }
    let mut pos = 0;
    for i in 0..m.saturating_sub(1) {
        let si = &state[i * RHUMB_POINT_LEN..(i + 1) * RHUMB_POINT_LEN];
        let row_len = m - 1 - i;
        if si[3].is_nan() {
            out_cond[pos..pos + row_len].fill(f64::NAN);
            pos += row_len;
            continue;
        }
        for j in (i + 1)..m {
            let sj = &state[j * RHUMB_POINT_LEN..(j + 1) * RHUMB_POINT_LEN];
            out_cond[pos] = rhumb_point_distance(si, sj);
            pos += 1;
        }
    }
}

/// Cache-blocked (64x64 tiled) in-place upper -> lower triangle mirror guaranteeing `0-ULP`
/// `mat[i, j] == mat[j, i]`, parallelized across balanced 64-row slabs under `rayon`.
#[inline]
pub(crate) fn mirror_upper_to_lower(mat: &mut [f64], m: usize, opts: ExecOpts) {
    const BLK: usize = 64;
    if m <= 1 {
        return;
    }

    #[cfg(feature = "rayon")]
    {
        let k_pairs = (m * m.saturating_sub(1)) / 2;
        if m >= 256 && opts.should_parallelize(k_pairs) {
            let done = run_with_opts(k_pairs, opts, |is_par, _| {
                if !is_par {
                    return false;
                }
                use rayon::prelude::*;
                let mut lowers: Vec<&mut [f64]> = Vec::with_capacity(m);
                let mut uppers: Vec<&[f64]> = Vec::with_capacity(m);
                for (r, row) in mat[..m * m].chunks_mut(m).enumerate() {
                    let (lo, up) = row.split_at_mut(r);
                    lowers.push(lo);
                    uppers.push(&*up);
                }
                let uppers_ref: &[&[f64]] = &uppers;
                let n_slabs = m.div_ceil(BLK);
                let mut slabs: Vec<(usize, &mut [&mut [f64]])> = Vec::with_capacity(n_slabs);
                let mut rem_lowers = lowers.as_mut_slice();
                for s in 0..n_slabs {
                    let take = BLK.min(rem_lowers.len());
                    let (head, tail) = rem_lowers.split_at_mut(take);
                    slabs.push((s * BLK, head));
                    rem_lowers = tail;
                }
                let half_slabs = slabs.len() / 2;
                let (left_slabs, right_slabs) = slabs.split_at_mut(half_slabs);
                let (mid_slab, right_rev) = if right_slabs.len() > half_slabs {
                    let (mid, rest) = right_slabs.split_at_mut(1);
                    (Some(&mut mid[0]), rest)
                } else {
                    (None, right_slabs)
                };

                let fill_slab = |j0: usize, slab: &mut [&mut [f64]]| {
                    let cols_j = slab.len();
                    let j1 = j0 + cols_j;
                    let mut tile = [[0.0_f64; BLK]; BLK];
                    let mut i0 = 0;
                    while i0 < j1 {
                        let i1 = (i0 + BLK).min(j1);
                        if i0 == j0 {
                            for (dj, row_j) in slab.iter_mut().enumerate().skip(1) {
                                let j = j0 + dj;
                                let dst = &mut row_j[j0..j];
                                for (di, slot) in dst.iter_mut().enumerate() {
                                    let i = j0 + di;
                                    *slot = uppers_ref[i][j - i];
                                }
                            }
                        } else {
                            let rows_i = i1 - i0;
                            for (di, upper_row) in uppers_ref[i0..i1].iter().enumerate() {
                                let i = i0 + di;
                                let src = &upper_row[j0 - i..j1 - i];
                                for (dj, &val) in src.iter().enumerate() {
                                    tile[dj][di] = val;
                                }
                            }
                            for (dj, row_j) in slab.iter_mut().enumerate() {
                                row_j[i0..i1].copy_from_slice(&tile[dj][..rows_i]);
                            }
                        }
                        i0 += BLK;
                    }
                };

                left_slabs
                    .par_iter_mut()
                    .zip(right_rev.par_iter_mut().rev())
                    .for_each(|((j0_a, slab_a), (j0_b, slab_b))| {
                        fill_slab(*j0_a, slab_a);
                        fill_slab(*j0_b, slab_b);
                    });
                if let Some((j0_m, slab_m)) = mid_slab {
                    fill_slab(*j0_m, slab_m);
                }
                true
            });
            if done {
                return;
            }
        }
    }
    let _ = opts;

    let mut tile = [[0.0_f64; BLK]; BLK];
    let mut i0 = 0;
    while i0 < m {
        let i1 = (i0 + BLK).min(m);
        let rows_i = i1 - i0;
        let mut j0 = i0;
        while j0 < m {
            let j1 = (j0 + BLK).min(m);
            let cols_j = j1 - j0;
            if i0 == j0 {
                for i in i0..i1 {
                    let row_i = i * m;
                    for j in (i + 1)..j1 {
                        mat[j * m + i] = mat[row_i + j];
                    }
                }
            } else {
                for di in 0..rows_i {
                    let src = &mat[(i0 + di) * m + j0..(i0 + di) * m + j1];
                    for dj in 0..cols_j {
                        tile[dj][di] = src[dj];
                    }
                }
                for (dj, tile_row) in tile.iter().enumerate().take(cols_j) {
                    let dst_off = (j0 + dj) * m + i0;
                    mat[dst_off..dst_off + rows_i].copy_from_slice(&tile_row[..rows_i]);
                }
            }
            j0 += BLK;
        }
        i0 += BLK;
    }
}

/// Square `(M, M)` symmetric pairwise distances directly from packed `(M, 11)` table state.
///
/// Guarantees `0-ULP` bitwise symmetry `out_mat[i * m + j] == out_mat[j * m + i]`.
/// Uses zero-trig SoA extraction + multi-ISA SIMD when `M >= 8`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn table_pdist_square(state: &[f64], out_mat: &mut [f64], opts: ExecOpts) {
    let m = state.len() / RHUMB_POINT_LEN;
    if m == 0 || out_mat.len() < m * m {
        return;
    }
    if m >= 8 {
        let verts = SoaVertices::from_table_state(state);
        pdist_square_from_soa(&verts, out_mat, opts);
        return;
    }
    for i in 0..m {
        let si = &state[i * RHUMB_POINT_LEN..(i + 1) * RHUMB_POINT_LEN];
        let base = i * m;
        if si[3].is_nan() {
            out_mat[base + i..base + m].fill(f64::NAN);
            continue;
        }
        out_mat[base + i] = 0.0;
        for j in (i + 1)..m {
            let sj = &state[j * RHUMB_POINT_LEN..(j + 1) * RHUMB_POINT_LEN];
            out_mat[base + j] = rhumb_point_distance(si, sj);
        }
    }
    mirror_upper_to_lower(&mut out_mat[..m * m], m, opts);
}

/// Pairwise `(M, N)` rhumb distances between two packed `(M, 11)` and `(N, 11)` table states.
///
/// Uses zero-trig SoA extraction + multi-ISA SIMD when `M * N >= 64 && N >= 4` (including all
/// `M * N >= TABLE_CDIST_SOA_THRESHOLD`).
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn table_cdist(state1: &[f64], state2: &[f64], out_mat: &mut [f64], opts: ExecOpts) {
    let m = state1.len() / RHUMB_POINT_LEN;
    let n = state2.len() / RHUMB_POINT_LEN;
    if m == 0 || n == 0 || out_mat.len() < m * n {
        return;
    }
    let total = m.saturating_mul(n);
    if total >= 64 && n >= 4 {
        let src = SoaVertices::from_table_state(state1);
        let dst = SoaVertices::from_table_state(state2);
        cdist_from_soa(&src, &dst, out_mat, opts);
        return;
    }
    run_with_opts(total, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            out_mat[..m * n]
                .par_chunks_mut(n)
                .enumerate()
                .for_each(|(i, row)| {
                    let si = &state1[i * RHUMB_POINT_LEN..(i + 1) * RHUMB_POINT_LEN];
                    if si[3].is_nan() {
                        row.fill(f64::NAN);
                        return;
                    }
                    for (j, slot) in row.iter_mut().enumerate() {
                        let sj = &state2[j * RHUMB_POINT_LEN..(j + 1) * RHUMB_POINT_LEN];
                        *slot = rhumb_point_distance(si, sj);
                    }
                });
            return;
        }
        let _ = is_par;
        for i in 0..m {
            let si = &state1[i * RHUMB_POINT_LEN..(i + 1) * RHUMB_POINT_LEN];
            let base = i * n;
            if si[3].is_nan() {
                out_mat[base..base + n].fill(f64::NAN);
                continue;
            }
            for j in 0..n {
                let sj = &state2[j * RHUMB_POINT_LEN..(j + 1) * RHUMB_POINT_LEN];
                out_mat[base + j] = rhumb_point_distance(si, sj);
            }
        }
    });
}

// ---------------------------------------------------------------------------
// ECEF construction, squared chord scans, within_radius, and binary-heap nearest_k
// ---------------------------------------------------------------------------

#[inline(always)]
fn build_ecef_row(row: &[f64], out: &mut [f64]) {
    let rem_lon = row[3];
    if rem_lon.is_nan() {
        out[0] = f64::NAN;
        out[1] = f64::NAN;
        out[2] = f64::NAN;
        return;
    }
    let yp = row[5];
    let r_par = row[10];
    let (s_lo, c_lo) = sincosd(rem_lon);
    let n_rad = WGS84_A / f_sqrt(1.0 - WGS84_E2 * yp * yp);
    out[0] = r_par * c_lo;
    out[1] = r_par * s_lo;
    out[2] = (n_rad * WGS84_ONE_M_E2) * yp;
}

/// Build `(V, 3)` WGS84 ECEF coordinates from packed `(V, 11)` table state.
///
/// Strictly uses pre-wrapped `state[i * 11 + 3]` (`rem_lon`) before trig so extreme
/// longitudes (`|lon| >= 1e12`) retain full precision without false pruning.
pub fn table_build_ecef(state: &[f64], out_ecef: &mut [f64], opts: ExecOpts) {
    let v = (state.len() / RHUMB_POINT_LEN).min(out_ecef.len() / 3);
    if v == 0 {
        return;
    }
    run_with_opts(v, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = crate::pool::compute_tile_size(v, 8, nt);
            out_ecef[..v * 3]
                .par_chunks_mut(tile * 3)
                .enumerate()
                .for_each(|(c, blk)| {
                    let base = c * tile;
                    for (k, xyz) in blk.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let off = (base + k) * RHUMB_POINT_LEN;
                        build_ecef_row(&state[off..off + RHUMB_POINT_LEN], xyz);
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for (i, xyz) in out_ecef[..v * 3]
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .enumerate()
        {
            let off = i * RHUMB_POINT_LEN;
            build_ecef_row(&state[off..off + RHUMB_POINT_LEN], xyz);
        }
    });
}

struct EcefDistSqKernel<'a> {
    pts: &'a [[f64; 3]],
    qx: f64,
    qy: f64,
    qz: f64,
    out_d2: &'a mut [f64],
}

impl SimdKernel for EcefDistSqKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let n = self.pts.len().min(self.out_d2.len());
        let lanes = S::LANES;
        let qx_v = S::splat(self.qx);
        let qy_v = S::splat(self.qy);
        let qz_v = S::splat(self.qz);

        let step = 2 * lanes;
        let vec2_end = (n / step) * step;
        let mut off = 0;
        while off < vec2_end {
            let (x0, y0, z0) = S::load_deinterleave_3(&self.pts[off..off + lanes]);
            let (x1, y1, z1) = S::load_deinterleave_3(&self.pts[off + lanes..off + step]);
            let dx0 = x0.sub(qx_v);
            let dy0 = y0.sub(qy_v);
            let dz0 = z0.sub(qz_v);
            let d2_0 = dx0.fma(dx0, dy0.fma(dy0, dz0.mul(dz0)));
            let dx1 = x1.sub(qx_v);
            let dy1 = y1.sub(qy_v);
            let dz1 = z1.sub(qz_v);
            let d2_1 = dx1.fma(dx1, dy1.fma(dy1, dz1.mul(dz1)));
            d2_0.store_unaligned(&mut self.out_d2[off..]);
            d2_1.store_unaligned(&mut self.out_d2[off + lanes..]);
            off += step;
        }
        while off < n {
            let p = self.pts[off];
            let dx = p[0] - self.qx;
            let dy = p[1] - self.qy;
            let dz = p[2] - self.qz;
            self.out_d2[off] = dx * dx + dy * dy + dz * dz;
            off += 1;
        }
    }
}

/// Compute squared 3-D ECEF chord distances from `(qx, qy, qz)` to every vertex in `(V, 3)` `ecef`.
pub fn table_ecef_dist_sq(
    ecef: &[f64],
    qx: f64,
    qy: f64,
    qz: f64,
    out_d2: &mut [f64],
    opts: ExecOpts,
) {
    let v = (ecef.len() / 3).min(out_d2.len());
    if v == 0 {
        return;
    }
    let pts = ecef[..v * 3].as_chunks::<3>().0;
    let ecef_opts = ExecOpts {
        parallel: opts.parallel && v >= 32_768,
        parallel_threshold: opts.parallel_threshold.max(32_768),
        threads: opts.threads,
    };
    run_with_opts(v, ecef_opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (v / (2 * nt.max(1))).clamp(20_480, 65_536);
            out_d2[..v]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, blk)| {
                    let lo = c * tile;
                    let hi = lo + blk.len();
                    dispatch(EcefDistSqKernel {
                        pts: &pts[lo..hi],
                        qx,
                        qy,
                        qz,
                        out_d2: blk,
                    });
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch(EcefDistSqKernel {
            pts,
            qx,
            qy,
            qz,
            out_d2: &mut out_d2[..v],
        });
    });
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct EcefWithinRadiusKernel<'a> {
    pts: &'a [[f64; 3]],
    base_idx: usize,
    qx: f64,
    qy: f64,
    qz: f64,
    r_guard_sq: f64,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl SimdKernel for EcefWithinRadiusKernel<'_> {
    type Output = Vec<isize>;
    #[inline(always)]
    fn run<S: SimdF64>(self) -> Vec<isize> {
        let n = self.pts.len();
        let lanes = S::LANES;
        let qx_v = S::splat(self.qx);
        let qy_v = S::splat(self.qy);
        let qz_v = S::splat(self.qz);
        let r2_v = S::splat(self.r_guard_sq);
        let mut local = Vec::new();

        let step = 2 * lanes;
        let vec2_end = (n / step) * step;
        let mut off = 0;
        while off < vec2_end {
            let (x0, y0, z0) = S::load_deinterleave_3(&self.pts[off..off + lanes]);
            let (x1, y1, z1) = S::load_deinterleave_3(&self.pts[off + lanes..off + step]);

            let dx0 = x0.sub(qx_v);
            let dy0 = y0.sub(qy_v);
            let dz0 = z0.sub(qz_v);
            let d2_0 = dx0.fma(dx0, dy0.fma(dy0, dz0.mul(dz0)));

            let dx1 = x1.sub(qx_v);
            let dy1 = y1.sub(qy_v);
            let dz1 = z1.sub(qz_v);
            let d2_1 = dx1.fma(dx1, dy1.fma(dy1, dz1.mul(dz1)));

            let bits0 = S::bitmask(d2_0.cmp_le(r2_v));
            let bits1 = S::bitmask(d2_1.cmp_le(r2_v));
            if (bits0 | bits1) != 0 {
                let mut b0 = bits0;
                while b0 != 0 {
                    let k = b0.trailing_zeros() as usize;
                    local.push((self.base_idx + off + k) as isize);
                    b0 &= b0 - 1;
                }
                let mut b1 = bits1;
                while b1 != 0 {
                    let k = b1.trailing_zeros() as usize;
                    local.push((self.base_idx + off + lanes + k) as isize);
                    b1 &= b1 - 1;
                }
            }
            off += step;
        }
        while off < n {
            let p = self.pts[off];
            let dx = p[0] - self.qx;
            let dy = p[1] - self.qy;
            let dz = p[2] - self.qz;
            if dx * dx + dy * dy + dz * dz <= self.r_guard_sq {
                local.push((self.base_idx + off) as isize);
            }
            off += 1;
        }
        local
    }
}

/// Cap medium-size ECEF scans (`<= 262_144` points) to a cached `<= 4`-thread pool so
/// 28+ extra workers on high-core hosts do not contend on a `~15 us` 4-way `rayon::join`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[inline]
fn ecef_small_threads(requested: Option<usize>) -> Option<usize> {
    #[cfg(feature = "rayon")]
    {
        static MAX_SMALL: OnceLock<usize> = OnceLock::new();
        let cap = *MAX_SMALL.get_or_init(|| {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
                .clamp(1, 4)
        });
        Some(requested.unwrap_or(cap).min(cap))
    }
    #[cfg(not(feature = "rayon"))]
    {
        requested
    }
}

/// Return ascending `isize` indices of vertices with 3-D ECEF `dist_sq <= r_guard_sq`.
///
/// `NaN` rows satisfy `(NaN <= r_guard_sq) == false` and are never emitted.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn table_within_radius_ecef_candidates(
    ecef: &[f64],
    qx: f64,
    qy: f64,
    qz: f64,
    r_guard_sq: f64,
    opts: ExecOpts,
) -> Vec<isize> {
    let v = ecef.len() / 3;
    if v == 0
        || r_guard_sq.is_nan()
        || r_guard_sq < 0.0
        || !(qx.is_finite() && qy.is_finite() && qz.is_finite())
    {
        return Vec::new();
    }
    let pts = ecef[..v * 3].as_chunks::<3>().0;
    let ecef_opts = ExecOpts {
        parallel: opts.parallel && v >= 40_960,
        parallel_threshold: opts.parallel_threshold.max(40_960),
        threads: if v <= 262_144 {
            ecef_small_threads(opts.threads)
        } else {
            opts.threads
        },
    };
    run_with_opts(v, ecef_opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            if v <= 262_144 {
                // 4-way binary join: zero outer Vec allocation, at most 4 workers woken even on 32c
                let q2 = v / 2;
                let q1 = q2 / 2;
                let q3 = q2 + (v - q2) / 2;
                let scan = |lo: usize, hi: usize| {
                    dispatch(EcefWithinRadiusKernel {
                        pts: &pts[lo..hi],
                        base_idx: lo,
                        qx,
                        qy,
                        qz,
                        r_guard_sq,
                    })
                };
                let ((mut c0, c1), (c2, c3)) = rayon::join(
                    || rayon::join(|| scan(0, q1), || scan(q1, q2)),
                    || rayon::join(|| scan(q2, q3), || scan(q3, v)),
                );
                if c1.is_empty() && c2.is_empty() && c3.is_empty() {
                    return c0;
                }
                c0.reserve(c1.len() + c2.len() + c3.len());
                c0.extend(c1);
                c0.extend(c2);
                c0.extend(c3);
                return c0;
            }
            use rayon::prelude::*;
            let tile = (v / (2 * nt.max(1))).clamp(32_768, 65_536);
            let n_chunks = v.div_ceil(tile);
            let chunks: Vec<Vec<isize>> = (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let lo = c * tile;
                    let hi = (lo + tile).min(v);
                    dispatch(EcefWithinRadiusKernel {
                        pts: &pts[lo..hi],
                        base_idx: lo,
                        qx,
                        qy,
                        qz,
                        r_guard_sq,
                    })
                })
                .collect();
            let total: usize = chunks.iter().map(Vec::len).sum();
            let mut out = Vec::with_capacity(total);
            for ch in chunks {
                out.extend(ch);
            }
            return out;
        }
        let _ = (is_par, nt);
        dispatch(EcefWithinRadiusKernel {
            pts,
            base_idx: 0,
            qx,
            qy,
            qz,
            r_guard_sq,
        })
    })
}

/// Fused ECEF-prefiltered exact rhumb `within_radius` query returning `(indices, distances)`.
///
/// Results are sorted deterministically by ascending `(dist, idx)`. Never returns `NaN` rows.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn table_within_radius_rhumb(
    state: &[f64],
    ecef: &[f64],
    lat: f64,
    lon: f64,
    radius_m: f64,
    opts: ExecOpts,
) -> (Vec<isize>, Vec<f64>) {
    let v = (state.len() / RHUMB_POINT_LEN).min(ecef.len() / 3);
    if v == 0 || !(lat.abs() <= 90.0 && lon.is_finite() && radius_m.is_finite() && radius_m >= 0.0)
    {
        return (Vec::new(), Vec::new());
    }
    let q_state = pack_rhumb_point(lat, lon);
    let mut q_xyz = [0.0_f64; 3];
    build_ecef_row(&q_state, &mut q_xyz);
    let r_guard = radius_m * (1.0 + 1e-11) + PREFILTER_SLACK_M;
    let r_guard_sq = r_guard * r_guard;
    let cands = table_within_radius_ecef_candidates(
        &ecef[..v * 3],
        q_xyz[0],
        q_xyz[1],
        q_xyz[2],
        r_guard_sq,
        opts,
    );
    if cands.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut hits: Vec<(f64, isize)> = Vec::with_capacity(cands.len());
    for idx in cands {
        let off = (idx as usize) * RHUMB_POINT_LEN;
        let d = rhumb_point_distance(&q_state, &state[off..off + RHUMB_POINT_LEN]);
        if d <= radius_m {
            hits.push((d, idx));
        }
    }
    hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut out_idx = Vec::with_capacity(hits.len());
    let mut out_d = Vec::with_capacity(hits.len());
    for (d, idx) in hits {
        out_idx.push(idx);
        out_d.push(d);
    }
    (out_idx, out_d)
}

/// Max-heap entry ordered by `(dist, idx)` so popping removes the worst (largest) candidate.
#[cfg(any(feature = "std", feature = "alloc"))]
#[derive(Copy, Clone, Debug)]
struct HeapItem {
    dist: f64,
    idx: usize,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.idx == other.idx
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl Eq for HeapItem {}

#[cfg(any(feature = "std", feature = "alloc"))]
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[inline]
fn push_top_k(heap: &mut BinaryHeap<HeapItem>, k: usize, dist: f64, idx: usize) {
    if !dist.is_finite() {
        return;
    }
    let item = HeapItem { dist, idx };
    if heap.len() < k {
        heap.push(item);
    } else if let Some(&worst) = heap.peek()
        && item < worst
    {
        heap.pop();
        heap.push(item);
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct EcefNearestKChunkKernel<'a> {
    pts: &'a [[f64; 3]],
    base_idx: usize,
    qx: f64,
    qy: f64,
    qz: f64,
    k: usize,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl SimdKernel for EcefNearestKChunkKernel<'_> {
    type Output = BinaryHeap<HeapItem>;
    #[inline(always)]
    fn run<S: SimdF64>(self) -> BinaryHeap<HeapItem> {
        let n = self.pts.len();
        let lanes = S::LANES;
        let qx_v = S::splat(self.qx);
        let qy_v = S::splat(self.qy);
        let qz_v = S::splat(self.qz);

        let mut h = BinaryHeap::with_capacity(self.k + 1);
        let mut thresh = f64::INFINITY;
        let mut thresh_v = S::splat(f64::INFINITY);
        let mut d2_buf0 = [0.0_f64; 8];
        let mut d2_buf1 = [0.0_f64; 8];

        let step = 2 * lanes;
        let vec2_end = (n / step) * step;
        let mut off = 0;
        while off < vec2_end {
            let (x0, y0, z0) = S::load_deinterleave_3(&self.pts[off..off + lanes]);
            let (x1, y1, z1) = S::load_deinterleave_3(&self.pts[off + lanes..off + step]);

            let dx0 = x0.sub(qx_v);
            let dy0 = y0.sub(qy_v);
            let dz0 = z0.sub(qz_v);
            let d2_0 = dx0.fma(dx0, dy0.fma(dy0, dz0.mul(dz0)));

            let dx1 = x1.sub(qx_v);
            let dy1 = y1.sub(qy_v);
            let dz1 = z1.sub(qz_v);
            let d2_1 = dx1.fma(dx1, dy1.fma(dy1, dz1.mul(dz1)));

            let bits0 = S::bitmask(d2_0.cmp_le(thresh_v));
            let bits1 = S::bitmask(d2_1.cmp_le(thresh_v));
            if (bits0 | bits1) != 0 {
                if bits0 != 0 {
                    d2_0.store_unaligned(&mut d2_buf0[..lanes]);
                    let mut b0 = bits0;
                    while b0 != 0 {
                        let lane = b0.trailing_zeros() as usize;
                        push_top_k(&mut h, self.k, d2_buf0[lane], self.base_idx + off + lane);
                        b0 &= b0 - 1;
                    }
                }
                if bits1 != 0 {
                    d2_1.store_unaligned(&mut d2_buf1[..lanes]);
                    let mut b1 = bits1;
                    while b1 != 0 {
                        let lane = b1.trailing_zeros() as usize;
                        push_top_k(
                            &mut h,
                            self.k,
                            d2_buf1[lane],
                            self.base_idx + off + lanes + lane,
                        );
                        b1 &= b1 - 1;
                    }
                }
                if h.len() == self.k
                    && let Some(top) = h.peek()
                {
                    thresh = top.dist;
                    thresh_v = S::splat(thresh);
                }
            }
            off += step;
        }
        while off < n {
            let p = self.pts[off];
            let dx = p[0] - self.qx;
            let dy = p[1] - self.qy;
            let dz = p[2] - self.qz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= thresh {
                push_top_k(&mut h, self.k, d2, self.base_idx + off);
                if h.len() == self.k
                    && let Some(top) = h.peek()
                {
                    thresh = top.dist;
                }
            }
            off += 1;
        }
        h
    }
}

/// Fused streaming-ECEF binary-max-heap exact rhumb `nearest_k` query.
///
/// Guarantees **zero false negatives**, deterministic ascending `(dist, idx)` tie-breaking,
/// zero `O(V)` temporary array allocations, and never returns `NaN` rows.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn table_nearest_k_rhumb(
    state: &[f64],
    ecef: &[f64],
    lat: f64,
    lon: f64,
    k: usize,
    opts: ExecOpts,
) -> (Vec<isize>, Vec<f64>) {
    let v = (state.len() / RHUMB_POINT_LEN).min(ecef.len() / 3);
    if k == 0 || v == 0 || !(lat.abs() <= 90.0 && lon.is_finite()) {
        return (Vec::new(), Vec::new());
    }
    let q_state = pack_rhumb_point(lat, lon);
    let mut q_xyz = [0.0_f64; 3];
    build_ecef_row(&q_state, &mut q_xyz);
    let (qx, qy, qz) = (q_xyz[0], q_xyz[1], q_xyz[2]);

    // If k >= v, evaluate all valid vertices directly without two-pass ECEF work
    if k >= v {
        let mut all: Vec<(f64, isize)> = Vec::with_capacity(v);
        for i in 0..v {
            let off = i * RHUMB_POINT_LEN;
            if state[off + 3].is_nan() {
                continue;
            }
            let d = rhumb_point_distance(&q_state, &state[off..off + RHUMB_POINT_LEN]);
            if d.is_finite() {
                all.push((d, i as isize));
            }
        }
        all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut out_idx = Vec::with_capacity(all.len());
        let mut out_d = Vec::with_capacity(all.len());
        for (d, idx) in all {
            out_idx.push(idx);
            out_d.push(d);
        }
        return (out_idx, out_d);
    }

    // Pass 1: streaming AVX2+FMA ECEF squared-chord top-k via L1-resident BinaryHeap
    let pts = ecef[..v * 3].as_chunks::<3>().0;
    let ecef_opts = ExecOpts {
        parallel: opts.parallel && v >= 40_960 && k <= 2_048,
        parallel_threshold: opts.parallel_threshold.max(40_960),
        threads: if v <= 262_144 {
            ecef_small_threads(opts.threads)
        } else {
            opts.threads
        },
    };
    let seed_heap: BinaryHeap<HeapItem> = run_with_opts(v, ecef_opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            if v <= 262_144 {
                let q2 = v / 2;
                let q1 = q2 / 2;
                let q3 = q2 + (v - q2) / 2;
                let scan = |lo: usize, hi: usize| {
                    dispatch(EcefNearestKChunkKernel {
                        pts: &pts[lo..hi],
                        base_idx: lo,
                        qx,
                        qy,
                        qz,
                        k,
                    })
                };
                let ((mut h0, h1), (h2, h3)) = rayon::join(
                    || rayon::join(|| scan(0, q1), || scan(q1, q2)),
                    || rayon::join(|| scan(q2, q3), || scan(q3, v)),
                );
                for item in h1.into_iter().chain(h2).chain(h3) {
                    push_top_k(&mut h0, k, item.dist, item.idx);
                }
                return h0;
            }
            use rayon::prelude::*;
            let tile = (v / (2 * nt.max(1))).clamp(32_768, 65_536);
            let n_chunks = v.div_ceil(tile);
            let locals: Vec<BinaryHeap<HeapItem>> = (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let lo = c * tile;
                    let hi = (lo + tile).min(v);
                    dispatch(EcefNearestKChunkKernel {
                        pts: &pts[lo..hi],
                        base_idx: lo,
                        qx,
                        qy,
                        qz,
                        k,
                    })
                })
                .collect();
            let mut merged = BinaryHeap::with_capacity(k + 1);
            for h in locals {
                for item in h {
                    push_top_k(&mut merged, k, item.dist, item.idx);
                }
            }
            return merged;
        }
        let _ = (is_par, nt);
        dispatch(EcefNearestKChunkKernel {
            pts,
            base_idx: 0,
            qx,
            qy,
            qz,
            k,
        })
    });

    let k_eff = seed_heap.len();
    if k_eff == 0 {
        return (Vec::new(), Vec::new());
    }

    // Evaluate exact rhumb distances on the k_eff ECEF seeds to establish provable r_max
    let mut seed_exact: Vec<(f64, isize)> = Vec::with_capacity(k_eff);
    let mut r_max = 0.0_f64;
    let mut all_seed_fin = true;
    for item in seed_heap {
        let off = item.idx * RHUMB_POINT_LEN;
        let d = rhumb_point_distance(&q_state, &state[off..off + RHUMB_POINT_LEN]);
        if d.is_finite() {
            if d > r_max {
                r_max = d;
            }
            seed_exact.push((d, item.idx as isize));
        } else {
            all_seed_fin = false;
        }
    }

    // If fewer than k valid vertices exist in the entire table, Pass 1 already collected all of them
    if k_eff < k {
        seed_exact.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut out_idx = Vec::with_capacity(seed_exact.len());
        let mut out_d = Vec::with_capacity(seed_exact.len());
        for (d, idx) in seed_exact {
            out_idx.push(idx);
            out_d.push(d);
        }
        return (out_idx, out_d);
    }

    // Pass 2: exact refinement over all vertices with ||P_i - Q||_ECEF <= r_max * (1 + 1e-11) + 1e-5
    let cands = if all_seed_fin && r_max.is_finite() {
        let r_guard = r_max * (1.0 + 1e-11) + PREFILTER_SLACK_M;
        table_within_radius_ecef_candidates(&ecef[..v * 3], qx, qy, qz, r_guard * r_guard, opts)
    } else {
        (0..v)
            .filter(|&i| !state[i * RHUMB_POINT_LEN + 3].is_nan())
            .map(|i| i as isize)
            .collect()
    };

    let mut exact_heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k_eff + 1);
    for idx in cands {
        let u = idx as usize;
        let off = u * RHUMB_POINT_LEN;
        let d = rhumb_point_distance(&q_state, &state[off..off + RHUMB_POINT_LEN]);
        push_top_k(&mut exact_heap, k_eff, d, u);
    }

    let mut sorted = exact_heap.into_sorted_vec();
    // `into_sorted_vec` produces ascending order by Ord (`(dist, idx)`)
    let mut out_idx = Vec::with_capacity(sorted.len());
    let mut out_d = Vec::with_capacity(sorted.len());
    for item in sorted.drain(..) {
        out_idx.push(item.idx as isize);
        out_d.push(item.dist);
    }
    (out_idx, out_d)
}

/// Fused SIMD-ECEF prefilter + exact WGS84 geodesic `within_radius` query.
///
/// Reuses the packed 11-`f64` `RhumbPointTable` state (`lat = row[0]`, wrapped `lon = row[3]`)
/// and `(V, 3)` ECEF cache. Because Euclidean 3D chord length never exceeds geodesic surface
/// distance on a convex ellipsoid, guarantees **zero false negatives**, deterministic ascending
/// `(dist, idx)` order, and never returns `NaN` rows.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn table_within_radius_geodesic(
    state: &[f64],
    ecef: &[f64],
    lat: f64,
    lon: f64,
    radius_m: f64,
    opts: ExecOpts,
) -> (Vec<isize>, Vec<f64>) {
    let v = (state.len() / RHUMB_POINT_LEN).min(ecef.len() / 3);
    if v == 0 || !(lat.abs() <= 90.0 && lon.is_finite() && radius_m.is_finite() && radius_m >= 0.0)
    {
        return (Vec::new(), Vec::new());
    }
    let q_state = pack_rhumb_point(lat, lon);
    let mut q_xyz = [0.0_f64; 3];
    build_ecef_row(&q_state, &mut q_xyz);
    let r_guard = radius_m * (1.0 + 1e-11) + PREFILTER_SLACK_M;
    let r_guard_sq = r_guard * r_guard;
    let cands = table_within_radius_ecef_candidates(
        &ecef[..v * 3],
        q_xyz[0],
        q_xyz[1],
        q_xyz[2],
        r_guard_sq,
        opts,
    );
    if cands.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let qla = q_state[0];
    let qlo = q_state[3];
    let mut hits: Vec<(f64, isize)> = run_with_opts(cands.len(), opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            return cands
                .par_iter()
                .filter_map(|&idx| {
                    let off = (idx as usize) * RHUMB_POINT_LEN;
                    let vlo = state[off + 3];
                    if vlo.is_nan() {
                        return None;
                    }
                    let d = geodesic_distance_scalar(qla, qlo, state[off], vlo);
                    if d <= radius_m { Some((d, idx)) } else { None }
                })
                .collect();
        }
        let _ = is_par;
        let mut h = Vec::with_capacity(cands.len());
        for &idx in &cands {
            let off = (idx as usize) * RHUMB_POINT_LEN;
            let vlo = state[off + 3];
            if vlo.is_nan() {
                continue;
            }
            let d = geodesic_distance_scalar(qla, qlo, state[off], vlo);
            if d <= radius_m {
                h.push((d, idx));
            }
        }
        h
    });

    hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut out_idx = Vec::with_capacity(hits.len());
    let mut out_d = Vec::with_capacity(hits.len());
    for (d, idx) in hits {
        out_idx.push(idx);
        out_d.push(d);
    }
    (out_idx, out_d)
}

/// Fused streaming-ECEF binary-max-heap exact WGS84 geodesic `nearest_k` query.
///
/// Guarantees **zero false negatives**, deterministic ascending `(dist, idx)` tie-breaking,
/// zero `O(V)` temporary array allocations, and never returns `NaN` rows.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn table_nearest_k_geodesic(
    state: &[f64],
    ecef: &[f64],
    lat: f64,
    lon: f64,
    k: usize,
    opts: ExecOpts,
) -> (Vec<isize>, Vec<f64>) {
    let v = (state.len() / RHUMB_POINT_LEN).min(ecef.len() / 3);
    if k == 0 || v == 0 || !(lat.abs() <= 90.0 && lon.is_finite()) {
        return (Vec::new(), Vec::new());
    }
    let q_state = pack_rhumb_point(lat, lon);
    let mut q_xyz = [0.0_f64; 3];
    build_ecef_row(&q_state, &mut q_xyz);
    let (qx, qy, qz) = (q_xyz[0], q_xyz[1], q_xyz[2]);
    let qla = q_state[0];
    let qlo = q_state[3];

    if k >= v {
        let mut all: Vec<(f64, isize)> = Vec::with_capacity(v);
        for i in 0..v {
            let off = i * RHUMB_POINT_LEN;
            let vlo = state[off + 3];
            if vlo.is_nan() {
                continue;
            }
            let d = geodesic_distance_scalar(qla, qlo, state[off], vlo);
            if d.is_finite() {
                all.push((d, i as isize));
            }
        }
        all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut out_idx = Vec::with_capacity(all.len());
        let mut out_d = Vec::with_capacity(all.len());
        for (d, idx) in all {
            out_idx.push(idx);
            out_d.push(d);
        }
        return (out_idx, out_d);
    }

    // Pass 1: streaming SIMD ECEF squared-chord top-k via L1-resident BinaryHeap
    let pts = ecef[..v * 3].as_chunks::<3>().0;
    let ecef_opts = ExecOpts {
        parallel: opts.parallel && v >= 40_960 && k <= 2_048,
        parallel_threshold: opts.parallel_threshold.max(40_960),
        threads: if v <= 262_144 {
            ecef_small_threads(opts.threads)
        } else {
            opts.threads
        },
    };
    let seed_heap: BinaryHeap<HeapItem> = run_with_opts(v, ecef_opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            if v <= 262_144 {
                let q2 = v / 2;
                let q1 = q2 / 2;
                let q3 = q2 + (v - q2) / 2;
                let scan = |lo: usize, hi: usize| {
                    dispatch(EcefNearestKChunkKernel {
                        pts: &pts[lo..hi],
                        base_idx: lo,
                        qx,
                        qy,
                        qz,
                        k,
                    })
                };
                let ((mut h0, h1), (h2, h3)) = rayon::join(
                    || rayon::join(|| scan(0, q1), || scan(q1, q2)),
                    || rayon::join(|| scan(q2, q3), || scan(q3, v)),
                );
                for item in h1.into_iter().chain(h2).chain(h3) {
                    push_top_k(&mut h0, k, item.dist, item.idx);
                }
                return h0;
            }
            use rayon::prelude::*;
            let tile = (v / (2 * nt.max(1))).clamp(32_768, 65_536);
            let n_chunks = v.div_ceil(tile);
            let locals: Vec<BinaryHeap<HeapItem>> = (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let lo = c * tile;
                    let hi = (lo + tile).min(v);
                    dispatch(EcefNearestKChunkKernel {
                        pts: &pts[lo..hi],
                        base_idx: lo,
                        qx,
                        qy,
                        qz,
                        k,
                    })
                })
                .collect();
            let mut merged = BinaryHeap::with_capacity(k + 1);
            for h in locals {
                for item in h {
                    push_top_k(&mut merged, k, item.dist, item.idx);
                }
            }
            return merged;
        }
        let _ = (is_par, nt);
        dispatch(EcefNearestKChunkKernel {
            pts,
            base_idx: 0,
            qx,
            qy,
            qz,
            k,
        })
    });

    let k_eff = seed_heap.len();
    if k_eff == 0 {
        return (Vec::new(), Vec::new());
    }

    // Evaluate exact geodesic distances on the k_eff ECEF seeds to establish provable r_max
    let mut seed_exact: Vec<(f64, isize)> = Vec::with_capacity(k_eff);
    let mut r_max = 0.0_f64;
    let mut all_seed_fin = true;
    for item in seed_heap {
        let off = item.idx * RHUMB_POINT_LEN;
        let vlo = state[off + 3];
        let d = if vlo.is_nan() {
            f64::NAN
        } else {
            geodesic_distance_scalar(qla, qlo, state[off], vlo)
        };
        if d.is_finite() {
            if d > r_max {
                r_max = d;
            }
            seed_exact.push((d, item.idx as isize));
        } else {
            all_seed_fin = false;
        }
    }

    if k_eff < k {
        seed_exact.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut out_idx = Vec::with_capacity(seed_exact.len());
        let mut out_d = Vec::with_capacity(seed_exact.len());
        for (d, idx) in seed_exact {
            out_idx.push(idx);
            out_d.push(d);
        }
        return (out_idx, out_d);
    }

    // Pass 2: exact geodesic refinement over all vertices with ||P_i - Q||_ECEF <= r_guard
    let cands = if all_seed_fin && r_max.is_finite() {
        let r_guard = r_max * (1.0 + 1e-11) + PREFILTER_SLACK_M;
        table_within_radius_ecef_candidates(&ecef[..v * 3], qx, qy, qz, r_guard * r_guard, opts)
    } else {
        (0..v)
            .filter(|&i| !state[i * RHUMB_POINT_LEN + 3].is_nan())
            .map(|i| i as isize)
            .collect()
    };

    let mut exact_heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k_eff + 1);
    for idx in cands {
        let u = idx as usize;
        let off = u * RHUMB_POINT_LEN;
        let vlo = state[off + 3];
        if vlo.is_nan() {
            continue;
        }
        let d = geodesic_distance_scalar(qla, qlo, state[off], vlo);
        push_top_k(&mut exact_heap, k_eff, d, u);
    }

    let mut sorted = exact_heap.into_sorted_vec();
    let mut out_idx = Vec::with_capacity(sorted.len());
    let mut out_d = Vec::with_capacity(sorted.len());
    for item in sorted.drain(..) {
        out_idx.push(item.idx as isize);
        out_d.push(item.dist);
    }
    (out_idx, out_d)
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::vec;

    use super::*;
    use crate::rhumb::scalar::{rhumb_direct_scalar, rhumb_inverse_scalar};

    #[test]
    fn packed_line_and_point_parity() {
        let line = pack_rhumb_line(37.5, -122.4, 42.5);
        let (la_l, lo_l) = rhumb_line_pos_scalar(500_000.0, &line);
        let (la_d, lo_d) = rhumb_direct_scalar(37.5, -122.4, 42.5, 500_000.0);
        assert!((la_l - la_d).abs() < 1e-13);
        assert!((lo_l - lo_d).abs() < 1e-13);

        let p1 = pack_rhumb_point(37.5, -122.4);
        let p2 = pack_rhumb_point(51.5, -0.1);
        let (az_p, s_p) = rhumb_point_inverse(&p1, &p2);
        let (az_s, s_s) = rhumb_inverse_scalar(37.5, -122.4, 51.5, -0.1);
        assert!((az_p - az_s).abs() < 1e-13);
        assert!((s_p - s_s).abs() < 1e-10);
        assert_eq!(rhumb_point_distance(&p1, &p2), s_p);
        assert_eq!(rhumb_point_azimuth(&p1, &p2), az_p);
    }

    #[cfg(any(feature = "std", feature = "alloc"))]
    #[test]
    fn table_pdist_symmetry_and_spatial_queries() {
        let lats = [0.0, 0.0, 1.0, 36.85, 90.0, 95.0, f64::NAN, 0.0];
        let lons = [0.0, 1.0, 1.0, -76.29, 0.0, 0.0, 0.0, 3.6e18];
        let v = lats.len();
        let mut state = vec![0.0; v * RHUMB_POINT_LEN];
        build_point_table(&lats, &lons, &mut state, ExecOpts::default());

        let mut ecef = vec![0.0; v * 3];
        table_build_ecef(&state, &mut ecef, ExecOpts::default());
        assert!(ecef[5 * 3].is_nan());
        assert!(ecef[6 * 3].is_nan());
        // Vertex 7 has (0.0, 3.6e18) == (0.0, 0.0)
        assert!((ecef[7 * 3] - ecef[0]).abs() < 1e-6);

        // Square pdist 0-ULP symmetry
        let mut mat = vec![0.0; v * v];
        table_pdist_square(&state, &mut mat, ExecOpts::default());
        for i in 0..v {
            for j in 0..v {
                let a = mat[i * v + j];
                let b = mat[j * v + i];
                if a.is_nan() {
                    assert!(b.is_nan());
                } else {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }

        // within_radius: must include vertex 0 and vertex 7 (lon=3.6e18) with dist 0, never NaN rows
        let (idx_r, d_r) =
            table_within_radius_rhumb(&state, &ecef, 0.0, 0.0, 200_000.0, ExecOpts::default());
        assert_eq!(idx_r, vec![0, 7, 1, 2]);
        assert_eq!(d_r[0], 0.0);
        assert_eq!(d_r[1], 0.0);
        assert!(d_r.iter().all(|x| x.is_finite()));

        // nearest_k: deterministic ascending tie-break (0 before 7), never returns invalid rows 5 or 6
        let (idx_k, d_k) = table_nearest_k_rhumb(&state, &ecef, 0.0, 0.0, 4, ExecOpts::default());
        assert_eq!(idx_k, vec![0, 7, 1, 2]);
        assert_eq!(d_k[0], 0.0);
        assert_eq!(d_k[1], 0.0);

        // Requesting k > n_valid returns only n_valid (6) valid vertices
        let (idx_all, _) = table_nearest_k_rhumb(&state, &ecef, 0.0, 0.0, 100, ExecOpts::default());
        assert_eq!(idx_all.len(), 6);
        assert!(!idx_all.contains(&5) && !idx_all.contains(&6));

        // Geodesic within_radius & nearest_k parity, tie-break & NaN exclusion
        let (gidx_r, gd_r) =
            table_within_radius_geodesic(&state, &ecef, 0.0, 0.0, 200_000.0, ExecOpts::default());
        assert_eq!(gidx_r, vec![0, 7, 1, 2]);
        assert_eq!(gd_r[0], 0.0);
        assert_eq!(gd_r[1], 0.0);
        assert!(gd_r.iter().all(|x| x.is_finite()));

        let (gidx_k, gd_k) =
            table_nearest_k_geodesic(&state, &ecef, 0.0, 0.0, 4, ExecOpts::default());
        assert_eq!(gidx_k, vec![0, 7, 1, 2]);
        assert_eq!(gd_k[0], 0.0);
        assert_eq!(gd_k[1], 0.0);
        let (gidx_all, _) =
            table_nearest_k_geodesic(&state, &ecef, 0.0, 0.0, 100, ExecOpts::default());
        assert_eq!(gidx_all.len(), 6);
        assert!(!gidx_all.contains(&5) && !gidx_all.contains(&6));
    }

    #[cfg(any(feature = "std", feature = "alloc"))]
    #[test]
    fn table_simd_build_line_batch_cdist_edges_and_1tok() {
        // Test SIMD build_point_table against scalar pack_rhumb_point across [-180, 180], [0, 360], poles, NaN
        let m = 43;
        let mut lats = Vec::with_capacity(m);
        let mut lons = Vec::with_capacity(m);
        for i in 0..m {
            lats.push((((i as f64) * 19.7) % 178.0) - 89.0);
            lons.push((((i as f64) * 41.3) % 720.0) - 360.0);
        }
        lats[0] = 90.0;
        lats[1] = -90.0;
        lats[2] = 95.0;
        lons[3] = 3.6e18;
        lons[4] = 180.0;
        lons[5] = -180.0;
        lons[6] = 360.0;

        let mut state = vec![0.0; m * RHUMB_POINT_LEN];
        build_point_table(&lats, &lons, &mut state, ExecOpts::default());
        for i in 0..m {
            let sc = pack_rhumb_point(lats[i], lons[i]);
            let row = &state[i * RHUMB_POINT_LEN..(i + 1) * RHUMB_POINT_LEN];
            for c in 0..RHUMB_POINT_LEN {
                if sc[c].is_nan() {
                    assert!(row[c].is_nan(), "row {i} col {c} expected NaN");
                } else if sc[c].is_infinite() {
                    assert_eq!(row[c], sc[c]);
                } else {
                    assert!(
                        (row[c] - sc[c]).abs() <= 1e-13 * sc[c].abs().max(1.0),
                        "row {i} col {c}: {} vs {}",
                        row[c],
                        sc[c]
                    );
                }
            }
        }

        // SoA SIMD table_pdist_square & table_pdist_condensed (m = 43 >= 8)
        let mut sq = vec![0.0; m * m];
        let mut cond = vec![0.0; m * (m - 1) / 2];
        table_pdist_square(&state, &mut sq, ExecOpts::default());
        table_pdist_condensed(&state, &mut cond, ExecOpts::default());
        let mut k = 0;
        for i in 0..m {
            for j in (i + 1)..m {
                if sq[i * m + j].is_nan() {
                    assert!(sq[j * m + i].is_nan() && cond[k].is_nan());
                } else {
                    assert_eq!(sq[i * m + j].to_bits(), sq[j * m + i].to_bits());
                    assert_eq!(sq[i * m + j].to_bits(), cond[k].to_bits());
                    let sc = rhumb_point_distance(
                        &state[i * RHUMB_POINT_LEN..(i + 1) * RHUMB_POINT_LEN],
                        &state[j * RHUMB_POINT_LEN..(j + 1) * RHUMB_POINT_LEN],
                    );
                    assert!((sq[i * m + j] - sc).abs() < 2.5e-8);
                }
                k += 1;
            }
        }

        // SoA SIMD table_cdist (m * m >= 64)
        let mut cmat = vec![0.0; m * m];
        table_cdist(&state, &state, &mut cmat, ExecOpts::default());
        for i in 0..m {
            for j in 0..m {
                if sq[i * m + j].is_nan() {
                    assert!(cmat[i * m + j].is_nan());
                } else {
                    assert!((cmat[i * m + j] - sq[i * m + j]).abs() < 2.5e-8);
                }
            }
        }

        // Edges & 1->K with out-of-bounds index -> NaN
        let u_idx = [0isize, 3, 4, -1, 999];
        let v_idx = [1isize, 5, 6, 0, 0];
        let mut ed_d = [0.0; 5];
        let mut ed_a = [0.0; 5];
        let mut ed_ia = [0.0; 5];
        let mut ed_is = [0.0; 5];
        table_distance_edges(&state, &u_idx, &v_idx, &mut ed_d, ExecOpts::SERIAL);
        table_azimuth_edges(&state, &u_idx, &v_idx, &mut ed_a, ExecOpts::SERIAL);
        table_inverse_edges(
            &state,
            &u_idx,
            &v_idx,
            &mut ed_ia,
            &mut ed_is,
            ExecOpts::SERIAL,
        );
        assert!(ed_d[3].is_nan() && ed_d[4].is_nan());
        for t in 0..3 {
            assert_eq!(ed_d[t].to_bits(), ed_is[t].to_bits());
            assert_eq!(ed_a[t].to_bits(), ed_ia[t].to_bits());
        }

        let u0 = pack_rhumb_point(36.85, -76.29);
        let mut o_d = [0.0; 5];
        let mut o_a = [0.0; 5];
        let mut o_ia = [0.0; 5];
        let mut o_is = [0.0; 5];
        table_distance_1tok(&u0, &state, &u_idx, &mut o_d, ExecOpts::SERIAL);
        table_azimuth_1tok(&u0, &state, &u_idx, &mut o_a, ExecOpts::SERIAL);
        table_inverse_1tok(&u0, &state, &u_idx, &mut o_ia, &mut o_is, ExecOpts::SERIAL);
        assert!(o_d[3].is_nan() && o_d[4].is_nan());
        for t in 0..3 {
            assert_eq!(o_d[t].to_bits(), o_is[t].to_bits());
            assert_eq!(o_a[t].to_bits(), o_ia[t].to_bits());
        }

        // SIMD rhumb_line_pos_batch (f64 & f32) parity + 1T == MT across oblique, zonal, meridional
        let line = pack_rhumb_line(37.5, -122.4, 42.5);
        let n_pos = 1031;
        let mut s_vals: Vec<f64> = (0..n_pos)
            .map(|i| -3_000_000.0 + (i as f64) * 6_000.0)
            .collect();
        s_vals[0] = 0.0;
        s_vals[1] = 25_000_000.0; // overshoot -> NaN
        s_vals[2] = f64::NAN;
        let mut la_1t = vec![0.0; n_pos];
        let mut lo_1t = vec![0.0; n_pos];
        let mut la_mt = vec![0.0; n_pos];
        let mut lo_mt = vec![0.0; n_pos];
        rhumb_line_pos_batch(&s_vals, &line, &mut la_1t, &mut lo_1t, ExecOpts::SERIAL);
        rhumb_line_pos_batch(&s_vals, &line, &mut la_mt, &mut lo_mt, ExecOpts::default());
        for i in 0..n_pos {
            assert_eq!(la_1t[i].to_bits(), la_mt[i].to_bits());
            assert_eq!(lo_1t[i].to_bits(), lo_mt[i].to_bits());
            let (sl, so) = rhumb_line_pos_scalar(s_vals[i], &line);
            if sl.is_nan() {
                assert!(la_1t[i].is_nan() && lo_1t[i].is_nan());
            } else {
                assert!((la_1t[i] - sl).abs() < 1e-11);
                let mut dlo = (lo_1t[i] - so).abs();
                if dlo > 180.0 {
                    dlo = 360.0 - dlo;
                }
                assert!(dlo < 1e-10);
            }
        }
        let s_f32: Vec<f32> = s_vals.iter().map(|&x| x as f32).collect();
        let mut la32 = vec![0.0; n_pos];
        let mut lo32 = vec![0.0; n_pos];
        rhumb_line_pos_batch_f32(&s_f32, &line, &mut la32, &mut lo32, ExecOpts::default());
        for i in 0..n_pos {
            let (sl, so) = rhumb_line_pos_scalar(f64::from(s_f32[i]), &line);
            if sl.is_nan() {
                assert!(la32[i].is_nan() && lo32[i].is_nan());
            } else {
                assert!((la32[i] - sl).abs() < 1e-11);
                let mut dlo = (lo32[i] - so).abs();
                if dlo > 180.0 {
                    dlo = 360.0 - dlo;
                }
                assert!(dlo < 1e-10);
            }
        }
    }

    #[cfg(any(feature = "std", feature = "alloc"))]
    #[test]
    fn table_ecef_simd_parallel_within_radius_and_nearest_k_parity() {
        // Exercises parallel AVX2+FMA EcefWithinRadiusKernel, EcefNearestKChunkKernel & EcefDistSqKernel (v >= 40_960)
        let v = 45_011;
        let mut lats = Vec::with_capacity(v);
        let mut lons = Vec::with_capacity(v);
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let mut next_f64 = || -> f64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        for _ in 0..v {
            lats.push(-75.0 + 150.0 * next_f64());
            lons.push(-180.0 + 360.0 * next_f64());
        }
        lats[17] = f64::NAN;
        lats[20_485] = 95.0;

        let mut state = vec![0.0; v * RHUMB_POINT_LEN];
        let mut ecef = vec![0.0; v * 3];
        build_point_table(&lats, &lons, &mut state, ExecOpts::default());
        table_build_ecef(&state, &mut ecef, ExecOpts::default());

        let qla = 36.85;
        let qlo = -76.29;
        let (ir_1t, dr_1t) =
            table_within_radius_rhumb(&state, &ecef, qla, qlo, 250_000.0, ExecOpts::SERIAL);
        let (ir_mt, dr_mt) =
            table_within_radius_rhumb(&state, &ecef, qla, qlo, 250_000.0, ExecOpts::default());
        assert_eq!(ir_1t, ir_mt);
        assert_eq!(dr_1t.len(), dr_mt.len());
        for (a, b) in dr_1t.iter().zip(dr_mt.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert!(!ir_1t.contains(&17) && !ir_1t.contains(&20_485));

        let (ik_1t, dk_1t) = table_nearest_k_rhumb(&state, &ecef, qla, qlo, 16, ExecOpts::SERIAL);
        let (ik_mt, dk_mt) =
            table_nearest_k_rhumb(&state, &ecef, qla, qlo, 16, ExecOpts::default());
        assert_eq!(ik_1t.len(), 16);
        assert_eq!(ik_1t, ik_mt);
        for (a, b) in dk_1t.iter().zip(dk_mt.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Geodesic parallel 1T == MT within_radius & nearest_k parity
        let (gir_1t, gdr_1t) =
            table_within_radius_geodesic(&state, &ecef, qla, qlo, 250_000.0, ExecOpts::SERIAL);
        let (gir_mt, gdr_mt) =
            table_within_radius_geodesic(&state, &ecef, qla, qlo, 250_000.0, ExecOpts::default());
        assert_eq!(gir_1t, gir_mt);
        for (a, b) in gdr_1t.iter().zip(gdr_mt.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert!(!gir_1t.contains(&17) && !gir_1t.contains(&20_485));

        let (gik_1t, gdk_1t) =
            table_nearest_k_geodesic(&state, &ecef, qla, qlo, 16, ExecOpts::SERIAL);
        let (gik_mt, gdk_mt) =
            table_nearest_k_geodesic(&state, &ecef, qla, qlo, 16, ExecOpts::default());
        assert_eq!(gik_1t.len(), 16);
        assert_eq!(gik_1t, gik_mt);
        for (a, b) in gdk_1t.iter().zip(gdk_mt.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // Check table_ecef_dist_sq 1T == MT
        let mut d2_1t = vec![0.0; v];
        let mut d2_mt = vec![0.0; v];
        table_ecef_dist_sq(&ecef, 1.0e6, -4.0e6, 3.8e6, &mut d2_1t, ExecOpts::SERIAL);
        table_ecef_dist_sq(&ecef, 1.0e6, -4.0e6, 3.8e6, &mut d2_mt, ExecOpts::default());
        for i in 0..v {
            if d2_1t[i].is_nan() {
                assert!(d2_mt[i].is_nan());
            } else {
                assert_eq!(d2_1t[i].to_bits(), d2_mt[i].to_bits());
            }
        }
    }

    #[test]
    fn mirror_upper_to_lower_tiled_serial_and_parallel_exact() {
        let par_opts = ExecOpts {
            parallel: true,
            parallel_threshold: 1,
            threads: None,
        };
        for &m in &[1usize, 2, 63, 64, 65, 129, 256, 300, 321] {
            let mut m_1t = vec![-1.0_f64; m * m];
            let mut m_mt = vec![-1.0_f64; m * m];
            for i in 0..m {
                m_1t[i * m + i] = (i as f64) * 0.5;
                m_mt[i * m + i] = (i as f64) * 0.5;
                for j in (i + 1)..m {
                    let val = (i as f64) * 1000.0 + (j as f64) + 0.125;
                    m_1t[i * m + j] = val;
                    m_mt[i * m + j] = val;
                }
            }
            mirror_upper_to_lower(&mut m_1t, m, ExecOpts::SERIAL);
            mirror_upper_to_lower(&mut m_mt, m, par_opts);
            for i in 0..m {
                for j in 0..m {
                    assert_eq!(
                        m_1t[i * m + j].to_bits(),
                        m_mt[i * m + j].to_bits(),
                        "mirror 1T!=MT at m={m} ({i},{j})"
                    );
                    assert_eq!(
                        m_mt[i * m + j].to_bits(),
                        m_mt[j * m + i].to_bits(),
                        "mirror not symmetric at m={m} ({i},{j})"
                    );
                }
            }
        }
    }
}
