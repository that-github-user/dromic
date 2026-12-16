//! SIMD-accelerated geodesic pairwise matrices (`cdist`, `pdist`) and polyline kernels
//! (`leg_lengths`, `path_length`).
//!
//! Guarantees:
//! - Full multi-ISA AVX2/AVX-512/NEON SIMD execution via broadcast-hoisted `1 -> K` row
//!   kernels (`geodesic::batch::geodesic_distance_1tok_*`) and elementwise batch kernels.
//! - `0-ULP` bitwise symmetry on square `pdist` (`mat[i, j].to_bits() == mat[j, i].to_bits()`),
//!   computing only the upper triangle `i < j` and mirroring in-place.
//! - `0-ULP` bitwise `1T == MT` determinism via fixed chunk geometry and deterministic
//!   fixed-block Neumaier summation on `path_length`.
//! - Lazy fork-safe Rayon execution via [`crate::pool::run_with_opts`] (`threads == Some(1)`
//!   never initializes Rayon).
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible.

use crate::geodesic::batch::{
    geodesic_distance_1tok_ellipsoid_f32, geodesic_distance_1tok_ellipsoid_f64,
    geodesic_distance_1tok_f32, geodesic_distance_1tok_f64, geodesic_distance_batch_f32,
    geodesic_distance_batch_f64, geodesic_distance_ellipsoid_batch_f32,
    geodesic_distance_ellipsoid_batch_f64,
};
use crate::geodesic::scalar::{GeodesicEllipsoid, WGS84_GEOD};
use crate::math::canon_zero;
use crate::pool::{ExecOpts, run_with_opts};
use crate::table::mirror_upper_to_lower;

/// Fixed L1-resident block size (multiple of 8) for deterministic `0-ULP` `1T == MT` `path_length`.
const PATH_BLOCK: usize = 2048;

#[inline(always)]
fn vertex_valid(lat: f64, lon: f64) -> bool {
    lat.abs() <= 90.0 && lon.is_finite()
}

/// Internal trait dispatching `f64` and `f32` slices to SIMD geodesic distance batch kernels.
trait GeodDistSlice: Sync {
    fn len_slice(&self) -> usize;
    fn get_f64(&self, idx: usize) -> f64;
    #[allow(clippy::too_many_arguments)]
    fn eval_1tok(
        lat1: f64,
        lon1: f64,
        lat2: &Self,
        lon2: &Self,
        j_start: usize,
        j_end: usize,
        ell: &GeodesicEllipsoid,
        is_wgs84: bool,
        out: &mut [f64],
    );
    #[allow(clippy::too_many_arguments)]
    fn eval_legs(
        lats: &Self,
        lons: &Self,
        lo: usize,
        hi: usize,
        ell: &GeodesicEllipsoid,
        is_wgs84: bool,
        out: &mut [f64],
        opts: ExecOpts,
    );
}

impl GeodDistSlice for [f64] {
    #[inline(always)]
    fn len_slice(&self) -> usize {
        self.len()
    }
    #[inline(always)]
    fn get_f64(&self, idx: usize) -> f64 {
        self[idx]
    }
    #[inline]
    fn eval_1tok(
        lat1: f64,
        lon1: f64,
        lat2: &Self,
        lon2: &Self,
        j_start: usize,
        j_end: usize,
        ell: &GeodesicEllipsoid,
        is_wgs84: bool,
        out: &mut [f64],
    ) {
        if is_wgs84 {
            geodesic_distance_1tok_f64(
                lat1,
                lon1,
                &lat2[j_start..j_end],
                &lon2[j_start..j_end],
                out,
                ExecOpts::SERIAL,
            );
        } else {
            geodesic_distance_1tok_ellipsoid_f64(
                lat1,
                lon1,
                &lat2[j_start..j_end],
                &lon2[j_start..j_end],
                ell,
                out,
                ExecOpts::SERIAL,
            );
        }
    }
    #[inline]
    fn eval_legs(
        lats: &Self,
        lons: &Self,
        lo: usize,
        hi: usize,
        ell: &GeodesicEllipsoid,
        is_wgs84: bool,
        out: &mut [f64],
        opts: ExecOpts,
    ) {
        if is_wgs84 {
            geodesic_distance_batch_f64(
                &lats[lo..hi],
                &lons[lo..hi],
                &lats[lo + 1..hi + 1],
                &lons[lo + 1..hi + 1],
                out,
                opts,
            );
        } else {
            geodesic_distance_ellipsoid_batch_f64(
                &lats[lo..hi],
                &lons[lo..hi],
                &lats[lo + 1..hi + 1],
                &lons[lo + 1..hi + 1],
                ell,
                out,
                opts,
            );
        }
    }
}

impl GeodDistSlice for [f32] {
    #[inline(always)]
    fn len_slice(&self) -> usize {
        self.len()
    }
    #[inline(always)]
    fn get_f64(&self, idx: usize) -> f64 {
        f64::from(self[idx])
    }
    #[inline]
    fn eval_1tok(
        lat1: f64,
        lon1: f64,
        lat2: &Self,
        lon2: &Self,
        j_start: usize,
        j_end: usize,
        ell: &GeodesicEllipsoid,
        is_wgs84: bool,
        out: &mut [f64],
    ) {
        if is_wgs84 {
            geodesic_distance_1tok_f32(
                lat1,
                lon1,
                &lat2[j_start..j_end],
                &lon2[j_start..j_end],
                out,
                ExecOpts::SERIAL,
            );
        } else {
            geodesic_distance_1tok_ellipsoid_f32(
                lat1,
                lon1,
                &lat2[j_start..j_end],
                &lon2[j_start..j_end],
                ell,
                out,
                ExecOpts::SERIAL,
            );
        }
    }
    #[inline]
    fn eval_legs(
        lats: &Self,
        lons: &Self,
        lo: usize,
        hi: usize,
        ell: &GeodesicEllipsoid,
        is_wgs84: bool,
        out: &mut [f64],
        opts: ExecOpts,
    ) {
        if is_wgs84 {
            geodesic_distance_batch_f32(
                &lats[lo..hi],
                &lons[lo..hi],
                &lats[lo + 1..hi + 1],
                &lons[lo + 1..hi + 1],
                out,
                opts,
            );
        } else {
            geodesic_distance_ellipsoid_batch_f32(
                &lats[lo..hi],
                &lons[lo..hi],
                &lats[lo + 1..hi + 1],
                &lons[lo + 1..hi + 1],
                ell,
                out,
                opts,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_cdist<T: GeodDistSlice + ?Sized>(
    la1: &T,
    lo1: &T,
    la2: &T,
    lo2: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    let m = la1.len_slice().min(lo1.len_slice());
    let n = la2.len_slice().min(lo2.len_slice());
    if m == 0 || n == 0 || out_mat.len() < m.saturating_mul(n) {
        return;
    }
    let total = m.saturating_mul(n);
    run_with_opts(total, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            out_mat[..m * n]
                .par_chunks_mut(n)
                .enumerate()
                .for_each(|(i, row)| {
                    T::eval_1tok(
                        la1.get_f64(i),
                        lo1.get_f64(i),
                        la2,
                        lo2,
                        0,
                        n,
                        ell,
                        is_wgs84,
                        row,
                    );
                });
            return;
        }
        let _ = is_par;
        for i in 0..m {
            T::eval_1tok(
                la1.get_f64(i),
                lo1.get_f64(i),
                la2,
                lo2,
                0,
                n,
                ell,
                is_wgs84,
                &mut out_mat[i * n..(i + 1) * n],
            );
        }
    });
}

fn run_pdist_square<T: GeodDistSlice + ?Sized>(
    lats: &T,
    lons: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    let m = lats.len_slice().min(lons.len_slice());
    if m == 0 || out_mat.len() < m.saturating_mul(m) {
        return;
    }
    let k_pairs = (m * m.saturating_sub(1)) / 2;
    run_with_opts(k_pairs, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let half = m / 2;
            let (top, rem) = out_mat[..m * m].split_at_mut(half * m);
            let (mid_slice, bot) = if m % 2 == 1 {
                let (mid, bot) = rem.split_at_mut(m);
                (Some(mid), bot)
            } else {
                (None, rem)
            };
            let eval_row = |i: usize, row: &mut [f64]| {
                let lai = lats.get_f64(i);
                let loi = lons.get_f64(i);
                row[i] = if vertex_valid(lai, loi) {
                    0.0
                } else {
                    f64::NAN
                };
                if i + 1 < m {
                    T::eval_1tok(
                        lai,
                        loi,
                        lats,
                        lons,
                        i + 1,
                        m,
                        ell,
                        is_wgs84,
                        &mut row[i + 1..m],
                    );
                }
            };
            top.par_chunks_mut(m)
                .zip(bot.par_chunks_mut(m).rev())
                .enumerate()
                .for_each(|(i, (row_a, row_b))| {
                    eval_row(i, row_a);
                    eval_row(m - 1 - i, row_b);
                });
            if let Some(mid_row) = mid_slice {
                eval_row(half, mid_row);
            }
            return;
        }
        let _ = is_par;
        for i in 0..m {
            let lai = lats.get_f64(i);
            let loi = lons.get_f64(i);
            let row = &mut out_mat[i * m..(i + 1) * m];
            row[i] = if vertex_valid(lai, loi) {
                0.0
            } else {
                f64::NAN
            };
            if i + 1 < m {
                T::eval_1tok(
                    lai,
                    loi,
                    lats,
                    lons,
                    i + 1,
                    m,
                    ell,
                    is_wgs84,
                    &mut row[i + 1..m],
                );
            }
        }
    });
    mirror_upper_to_lower(&mut out_mat[..m * m], m, opts);
}

fn run_pdist_condensed<T: GeodDistSlice + ?Sized>(
    lats: &T,
    lons: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_cond: &mut [f64],
    opts: ExecOpts,
) {
    let m = lats.len_slice().min(lons.len_slice());
    let k_pairs = (m * m.saturating_sub(1)) / 2;
    if k_pairs == 0 || out_cond.len() < k_pairs {
        return;
    }
    run_with_opts(k_pairs, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let mut rows: Vec<(usize, &mut [f64])> = Vec::with_capacity(m.saturating_sub(1));
            let mut rest = &mut out_cond[..k_pairs];
            for i in 0..m.saturating_sub(1) {
                let row_len = m - 1 - i;
                let (head, tail) = rest.split_at_mut(row_len);
                rows.push((i, head));
                rest = tail;
            }
            let n_rows = rows.len();
            let half = n_rows / 2;
            let (left, rem) = rows.split_at_mut(half);
            let (mid, right) = if n_rows % 2 == 1 {
                let (m_sl, r_sl) = rem.split_at_mut(1);
                (Some(&mut m_sl[0]), r_sl)
            } else {
                (None, rem)
            };
            let eval_row = |i: usize, row: &mut [f64]| {
                T::eval_1tok(
                    lats.get_f64(i),
                    lons.get_f64(i),
                    lats,
                    lons,
                    i + 1,
                    m,
                    ell,
                    is_wgs84,
                    row,
                );
            };
            left.par_iter_mut()
                .zip(right.par_iter_mut().rev())
                .for_each(|((i, row_a), (j, row_b))| {
                    eval_row(*i, row_a);
                    eval_row(*j, row_b);
                });
            if let Some((i, row_m)) = mid {
                eval_row(*i, row_m);
            }
            return;
        }
        let _ = is_par;
        let mut pos = 0;
        for i in 0..m.saturating_sub(1) {
            let row_len = m - 1 - i;
            T::eval_1tok(
                lats.get_f64(i),
                lons.get_f64(i),
                lats,
                lons,
                i + 1,
                m,
                ell,
                is_wgs84,
                &mut out_cond[pos..pos + row_len],
            );
            pos += row_len;
        }
    });
}

fn run_leg_lengths<T: GeodDistSlice + ?Sized>(
    lats: &T,
    lons: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out: &mut [f64],
    opts: ExecOpts,
) {
    let m = lats.len_slice().min(lons.len_slice());
    if m <= 1 {
        return;
    }
    let n_legs = (m - 1).min(out.len());
    if n_legs == 0 {
        return;
    }
    T::eval_legs(
        lats,
        lons,
        0,
        n_legs,
        ell,
        is_wgs84,
        &mut out[..n_legs],
        opts,
    );
}

/// Deterministic SIMD fixed-block Neumaier reduction (`0-ULP` `1T == MT`, L1-resident stack buffer).
#[inline]
fn neumaier_block<T: GeodDistSlice + ?Sized>(
    lats: &T,
    lons: &T,
    lo: usize,
    hi: usize,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
) -> (f64, f64) {
    let len = hi - lo;
    let mut buf = [0.0_f64; PATH_BLOCK];
    T::eval_legs(
        lats,
        lons,
        lo,
        hi,
        ell,
        is_wgs84,
        &mut buf[..len],
        ExecOpts::SERIAL,
    );
    let mut total = 0.0_f64;
    let mut comp = 0.0_f64;
    for &seg in &buf[..len] {
        if seg.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let t = total + seg;
        if total.abs() >= seg.abs() {
            comp += (total - t) + seg;
        } else {
            comp += (seg - t) + total;
        }
        total = t;
    }
    (total, comp)
}

#[inline]
fn combine_neumaier(total: &mut f64, comp: &mut f64, val: f64) {
    let t = *total + val;
    if total.abs() >= val.abs() {
        *comp += (*total - t) + val;
    } else {
        *comp += (val - t) + *total;
    }
    *total = t;
}

fn run_path_length<T: GeodDistSlice + ?Sized>(
    lats: &T,
    lons: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    opts: ExecOpts,
) -> f64 {
    let m = lats.len_slice().min(lons.len_slice());
    if m <= 1 {
        return 0.0;
    }
    let n_legs = m - 1;
    let n_blocks = n_legs.div_ceil(PATH_BLOCK);

    let (total, comp) = run_with_opts(n_legs, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par && n_blocks > 1 {
            use rayon::prelude::*;
            let partials: Vec<(f64, f64)> = (0..n_blocks)
                .into_par_iter()
                .map(|b| {
                    let lo = b * PATH_BLOCK;
                    let hi = (lo + PATH_BLOCK).min(n_legs);
                    neumaier_block(lats, lons, lo, hi, ell, is_wgs84)
                })
                .collect();
            let mut t = 0.0_f64;
            let mut c = 0.0_f64;
            for (bt, bc) in partials {
                if bt.is_nan() {
                    return (f64::NAN, f64::NAN);
                }
                combine_neumaier(&mut t, &mut c, bt);
                combine_neumaier(&mut t, &mut c, bc);
            }
            return (t, c);
        }
        let _ = is_par;
        let mut t = 0.0_f64;
        let mut c = 0.0_f64;
        for b in 0..n_blocks {
            let lo = b * PATH_BLOCK;
            let hi = (lo + PATH_BLOCK).min(n_legs);
            let (bt, bc) = neumaier_block(lats, lons, lo, hi, ell, is_wgs84);
            if bt.is_nan() {
                return (f64::NAN, f64::NAN);
            }
            combine_neumaier(&mut t, &mut c, bt);
            combine_neumaier(&mut t, &mut c, bc);
        }
        (t, c)
    });
    if total.is_nan() {
        return f64::NAN;
    }
    canon_zero(total + comp)
}

// ---------------------------------------------------------------------------
// Public APIs (WGS84 f64, f32 widening, and custom GeodesicEllipsoid)
// ---------------------------------------------------------------------------

/// Pairwise `(M, N)` WGS84 geodesic distance matrix (`f64`, SIMD-accelerated).
#[inline]
pub fn geodesic_cdist(
    lats1: &[f64],
    lons1: &[f64],
    lats2: &[f64],
    lons2: &[f64],
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    run_cdist(lats1, lons1, lats2, lons2, &WGS84_GEOD, true, out_mat, opts);
}

/// Pairwise `(M, N)` WGS84 geodesic distance matrix (`f64` alias).
#[inline]
pub fn geodesic_cdist_f64(
    lats1: &[f64],
    lons1: &[f64],
    lats2: &[f64],
    lons2: &[f64],
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    run_cdist(lats1, lons1, lats2, lons2, &WGS84_GEOD, true, out_mat, opts);
}

/// Pairwise `(M, N)` WGS84 geodesic distance matrix (`f32` widening).
#[inline]
pub fn geodesic_cdist_f32(
    lats1: &[f32],
    lons1: &[f32],
    lats2: &[f32],
    lons2: &[f32],
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    run_cdist(lats1, lons1, lats2, lons2, &WGS84_GEOD, true, out_mat, opts);
}

/// Pairwise `(M, N)` geodesic distance matrix on an arbitrary [`GeodesicEllipsoid`].
#[inline]
pub fn geodesic_cdist_ellipsoid_f64(
    lats1: &[f64],
    lons1: &[f64],
    lats2: &[f64],
    lons2: &[f64],
    ell: &GeodesicEllipsoid,
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    run_cdist(lats1, lons1, lats2, lons2, ell, false, out_mat, opts);
}

/// Square `(M, M)` symmetric pairwise WGS84 geodesic distances (`0-ULP` `mat[i, j] == mat[j, i]`).
#[inline]
pub fn geodesic_pdist_square(lats: &[f64], lons: &[f64], out_mat: &mut [f64], opts: ExecOpts) {
    run_pdist_square(lats, lons, &WGS84_GEOD, true, out_mat, opts);
}

/// Square `(M, M)` symmetric pairwise WGS84 geodesic distances (`f64` alias).
#[inline]
pub fn geodesic_pdist_square_f64(lats: &[f64], lons: &[f64], out_mat: &mut [f64], opts: ExecOpts) {
    run_pdist_square(lats, lons, &WGS84_GEOD, true, out_mat, opts);
}

/// Square `(M, M)` symmetric pairwise WGS84 geodesic distances (`f32` widening).
#[inline]
pub fn geodesic_pdist_square_f32(lats: &[f32], lons: &[f32], out_mat: &mut [f64], opts: ExecOpts) {
    run_pdist_square(lats, lons, &WGS84_GEOD, true, out_mat, opts);
}

/// Square `(M, M)` symmetric pairwise geodesic distances on an arbitrary [`GeodesicEllipsoid`].
#[inline]
pub fn geodesic_pdist_square_ellipsoid_f64(
    lats: &[f64],
    lons: &[f64],
    ell: &GeodesicEllipsoid,
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    run_pdist_square(lats, lons, ell, false, out_mat, opts);
}

/// Condensed upper-triangle pairwise WGS84 geodesic distances (`len == M * (M - 1) / 2`).
#[inline]
pub fn geodesic_pdist_condensed(lats: &[f64], lons: &[f64], out_cond: &mut [f64], opts: ExecOpts) {
    run_pdist_condensed(lats, lons, &WGS84_GEOD, true, out_cond, opts);
}

/// Condensed upper-triangle pairwise WGS84 geodesic distances (`f64` alias).
#[inline]
pub fn geodesic_pdist_condensed_f64(
    lats: &[f64],
    lons: &[f64],
    out_cond: &mut [f64],
    opts: ExecOpts,
) {
    run_pdist_condensed(lats, lons, &WGS84_GEOD, true, out_cond, opts);
}

/// Condensed upper-triangle pairwise WGS84 geodesic distances (`f32` widening).
#[inline]
pub fn geodesic_pdist_condensed_f32(
    lats: &[f32],
    lons: &[f32],
    out_cond: &mut [f64],
    opts: ExecOpts,
) {
    run_pdist_condensed(lats, lons, &WGS84_GEOD, true, out_cond, opts);
}

/// Condensed upper-triangle pairwise geodesic distances on an arbitrary [`GeodesicEllipsoid`].
#[inline]
pub fn geodesic_pdist_condensed_ellipsoid_f64(
    lats: &[f64],
    lons: &[f64],
    ell: &GeodesicEllipsoid,
    out_cond: &mut [f64],
    opts: ExecOpts,
) {
    run_pdist_condensed(lats, lons, ell, false, out_cond, opts);
}

/// Polyline WGS84 geodesic leg lengths (`f64`, writes `M - 1` distances).
#[inline]
pub fn geodesic_leg_lengths(lats: &[f64], lons: &[f64], out: &mut [f64], opts: ExecOpts) {
    run_leg_lengths(lats, lons, &WGS84_GEOD, true, out, opts);
}

/// Polyline WGS84 geodesic leg lengths (`f64` alias).
#[inline]
pub fn geodesic_leg_lengths_f64(lats: &[f64], lons: &[f64], out: &mut [f64], opts: ExecOpts) {
    run_leg_lengths(lats, lons, &WGS84_GEOD, true, out, opts);
}

/// Polyline WGS84 geodesic leg lengths (`f32` widening).
#[inline]
pub fn geodesic_leg_lengths_f32(lats: &[f32], lons: &[f32], out: &mut [f64], opts: ExecOpts) {
    run_leg_lengths(lats, lons, &WGS84_GEOD, true, out, opts);
}

/// Polyline geodesic leg lengths on an arbitrary [`GeodesicEllipsoid`].
#[inline]
pub fn geodesic_leg_lengths_ellipsoid_f64(
    lats: &[f64],
    lons: &[f64],
    ell: &GeodesicEllipsoid,
    out: &mut [f64],
    opts: ExecOpts,
) {
    run_leg_lengths(lats, lons, ell, false, out, opts);
}

/// Total WGS84 geodesic polyline length (`f64`, deterministic Neumaier sum, `0-ULP` `1T == MT`).
#[inline]
pub fn geodesic_path_length(lats: &[f64], lons: &[f64], opts: ExecOpts) -> f64 {
    run_path_length(lats, lons, &WGS84_GEOD, true, opts)
}

/// Total WGS84 geodesic polyline length (`f64` alias).
#[inline]
pub fn geodesic_path_length_f64(lats: &[f64], lons: &[f64], opts: ExecOpts) -> f64 {
    run_path_length(lats, lons, &WGS84_GEOD, true, opts)
}

/// Total WGS84 geodesic polyline length (`f32` widening).
#[inline]
pub fn geodesic_path_length_f32(lats: &[f32], lons: &[f32], opts: ExecOpts) -> f64 {
    run_path_length(lats, lons, &WGS84_GEOD, true, opts)
}

/// Total geodesic polyline length on an arbitrary [`GeodesicEllipsoid`].
#[inline]
pub fn geodesic_path_length_ellipsoid_f64(
    lats: &[f64],
    lons: &[f64],
    ell: &GeodesicEllipsoid,
    opts: ExecOpts,
) -> f64 {
    run_path_length(lats, lons, ell, false, opts)
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{vec, vec::Vec};

    use super::*;
    use crate::geodesic::scalar::geodesic_distance_scalar;

    #[test]
    fn pdist_symmetry_cdist_legs_and_path_length_1t_mt() {
        let lats = [
            0.0,
            0.0,
            1.0,
            36.85,
            90.0,
            95.0,
            f64::NAN,
            -75.0,
            37.5,
            51.5,
            -33.8,
            12.3,
            48.8,
        ];
        let lons = [
            0.0, 1.0, 1.0, -76.29, 0.0, 0.0, 0.0, 179.9, -122.4, -0.1, 151.2, 45.6, 2.35,
        ];
        let m = lats.len();

        let mut sq_1t = vec![0.0; m * m];
        let mut sq_mt = vec![0.0; m * m];
        let mut cond_1t = vec![0.0; m * (m - 1) / 2];
        let mut cond_mt = vec![0.0; m * (m - 1) / 2];
        let par_opts = ExecOpts {
            parallel: true,
            parallel_threshold: 1,
            threads: Some(2),
        };
        geodesic_pdist_square(&lats, &lons, &mut sq_1t, ExecOpts::SERIAL);
        geodesic_pdist_square(&lats, &lons, &mut sq_mt, par_opts);
        geodesic_pdist_condensed(&lats, &lons, &mut cond_1t, ExecOpts::SERIAL);
        geodesic_pdist_condensed(&lats, &lons, &mut cond_mt, par_opts);

        let mut k = 0;
        for i in 0..m {
            if vertex_valid(lats[i], lons[i]) {
                assert_eq!(sq_1t[i * m + i], 0.0);
            } else {
                assert!(sq_1t[i * m + i].is_nan());
            }
            for j in (i + 1)..m {
                let a = sq_1t[i * m + j];
                let b = sq_1t[j * m + i];
                let c = cond_1t[k];
                if a.is_nan() {
                    assert!(
                        b.is_nan()
                            && c.is_nan()
                            && sq_mt[i * m + j].is_nan()
                            && cond_mt[k].is_nan()
                    );
                } else {
                    assert_eq!(a.to_bits(), b.to_bits());
                    assert_eq!(a.to_bits(), c.to_bits());
                    assert_eq!(a.to_bits(), sq_mt[i * m + j].to_bits());
                    assert_eq!(a.to_bits(), cond_mt[k].to_bits());
                    let sc = geodesic_distance_scalar(lats[i], lons[i], lats[j], lons[j]);
                    assert!(
                        (a - sc).abs() < 15e-9,
                        "pair ({i},{j}): simd {a} vs scalar {sc}, diff {}",
                        (a - sc).abs()
                    );
                }
                k += 1;
            }
        }

        // cdist matches square pdist (<= 15 nanometers; exact 0-ULP on upper triangle)
        let mut cmat = vec![0.0; m * m];
        geodesic_cdist(&lats, &lons, &lats, &lons, &mut cmat, par_opts);
        for i in 0..m {
            for j in 0..m {
                let a = sq_1t[i * m + j];
                let b = cmat[i * m + j];
                if a.is_nan() {
                    assert!(b.is_nan());
                } else {
                    assert!((a - b).abs() < 15e-9, "cdist ({i},{j}): {a} vs {b}");
                }
            }
        }

        // path_length 0-ULP 1T == MT over > 4 blocks (9000 vertices)
        let n = 9000;
        let pl_la: Vec<f64> = (0..n).map(|i| -40.0 + (i as f64) * 0.008).collect();
        let pl_lo: Vec<f64> = (0..n).map(|i| -120.0 + (i as f64) * 0.025).collect();
        let len_1t = geodesic_path_length(&pl_la, &pl_lo, ExecOpts::SERIAL);
        let len_mt = geodesic_path_length(&pl_la, &pl_lo, par_opts);
        assert_eq!(len_1t.to_bits(), len_mt.to_bits());
        assert!(len_1t > 0.0);

        // leg_lengths + invalid vertex
        let mut legs = vec![0.0; m - 1];
        geodesic_leg_lengths(&lats, &lons, &mut legs, par_opts);
        assert!(legs[4].is_nan() && legs[5].is_nan() && legs[6].is_nan());
        assert!(geodesic_path_length(&lats, &lons, ExecOpts::SERIAL).is_nan());
        assert_eq!(
            geodesic_path_length(&[10.0], &[20.0], ExecOpts::SERIAL),
            0.0
        );
        assert_eq!(geodesic_path_length(&[], &[], ExecOpts::SERIAL), 0.0);
    }
}
