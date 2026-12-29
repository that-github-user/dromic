//! Runtime-dispatched multi-ISA SIMD batch geodesic solvers with masked IEEE scalar fallback and
//! lane-aligned Rayon parallelism.
//!
//! The inverse problem for `0 < f <= 1/290`, WGS84 included, is solved without iteration by
//! `geodesic::inverse_samples`. The inverse kernels here use Karney's method (2013) for all other
//! flattenings, and closed formulas on the sphere.
//!
//! Supports:
//! - Zero-copy `f64` AND hardware-widening `f32 -> f64` SIMD batches (`_f64` / `_f32`).
//! - WGS84 compile-time specialization, Clenshaw-free spherical (`f == 0.0`) SIMD fast paths,
//!   and arbitrary oblate/prolate [`GeodesicEllipsoid`] (`|f| <= 0.01`).
//! - Both `[-180, 180]` and `[0, 360)` NOAA/ERA5 longitude grids in the full SIMD fast path.
//! - Broadcast-hoisted `1 -> K` and `K -> 1` SIMD kernels (inverse, distance, azimuth, direct).
//! - `0-ULP` `1T == MT` determinism (via lane-aligned Rayon chunking) AND `0-ULP` cross-ISA
//!   determinism (`scalar == neon == avx2 == avx512`) for every slice length `n`.
//! - 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` compatible.

use crate::geodesic::inverse_samples::{
    InverseSeries, Pairs, Point, Results, SLOPES, single_point, solve_list,
};
use crate::geodesic::scalar::{
    GeodesicEllipsoid, WGS84_GEOD, geodesic_azimuth_ellipsoid_scalar,
    geodesic_direct_ellipsoid_scalar, geodesic_direct_scalar, geodesic_distance_ellipsoid_scalar,
    geodesic_inverse_ellipsoid_scalar, geodesic_inverse_full_ellipsoid_scalar,
};
use crate::geodesic::simd::{
    ELL_CUSTOM, ELL_SPHERE, ELL_WGS84, GeodSimdParams, MODE_ALL, MODE_AZI, MODE_BOTH, MODE_DIST,
    MODE_DIST_SLOPES, MODE_SLOPES, PrecompGeodDirectStart, PrecompGeodVertex,
    direct_1tok_lanes_simd, direct_lanes_simd, inverse_hoisted_lanes_simd, inverse_lanes_simd,
    precompute_direct_start_simd, precompute_vertex_simd,
};
#[cfg(feature = "rayon")]
use crate::pool::compute_tile_size;
use crate::pool::{ExecOpts, run_with_opts};
use crate::rhumb::batch::FloatSlice;
use crate::simd::{SimdF64, SimdKernel, dispatch};
use crate::with_slopes::{common, for_tiles};

#[inline(always)]
fn all_lanes_mask<S: SimdF64>() -> u32 {
    if S::LANES >= 32 {
        u32::MAX
    } else {
        (1u32 << S::LANES) - 1
    }
}

#[inline(always)]
fn inv_scalar_fallback(
    ell: &GeodesicEllipsoid,
    mode: u8,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
) -> (f64, f64, f64) {
    match mode {
        MODE_DIST => (
            0.0,
            0.0,
            geodesic_distance_ellipsoid_scalar(lat1, lon1, lat2, lon2, ell),
        ),
        MODE_AZI => (
            geodesic_azimuth_ellipsoid_scalar(lat1, lon1, lat2, lon2, ell),
            0.0,
            0.0,
        ),
        _ => geodesic_inverse_ellipsoid_scalar(lat1, lon1, lat2, lon2, ell),
    }
}

// ---------------------------------------------------------------------------
// Lists of pairs for the solution without iteration (`geodesic::inverse_samples`)
// ---------------------------------------------------------------------------

/// Pairs of two lists of points, from index `lo` on.
struct Elementwise<'a, T: FloatSlice + ?Sized> {
    lat1: &'a T,
    lon1: &'a T,
    lat2: &'a T,
    lon2: &'a T,
    lo: usize,
}

impl<T: FloatSlice + ?Sized> Pairs for Elementwise<'_, T> {
    #[inline(always)]
    fn get(&self, at: usize) -> [f64; 4] {
        let i = self.lo + at;
        [
            self.lat1.get_f64(i),
            self.lon1.get_f64(i),
            self.lat2.get_f64(i),
            self.lon2.get_f64(i),
        ]
    }

    #[inline(always)]
    fn load<S: SimdF64>(&self, at: usize, series: &InverseSeries) -> [Point<S>; 2] {
        let i = self.lo + at;
        [
            Point::new(self.lat1.load_simd(i), self.lon1.load_simd(i), series),
            Point::new(self.lat2.load_simd(i), self.lon2.load_simd(i), series),
        ]
    }
}

/// Pairs of a fixed point with the points of a list, from index `lo` on.
struct OneToMany<'a, T: FloatSlice + ?Sized> {
    fixed: Point<f64>,
    fixed_is_start: bool,
    lats: &'a T,
    lons: &'a T,
    lo: usize,
}

impl<T: FloatSlice + ?Sized> Pairs for OneToMany<'_, T> {
    #[inline(always)]
    fn get(&self, at: usize) -> [f64; 4] {
        let i = self.lo + at;
        let (lat, lon) = (self.lats.get_f64(i), self.lons.get_f64(i));
        if self.fixed_is_start {
            [self.fixed.lat, self.fixed.lon, lat, lon]
        } else {
            [lat, lon, self.fixed.lat, self.fixed.lon]
        }
    }

    #[inline(always)]
    fn load<S: SimdF64>(&self, at: usize, series: &InverseSeries) -> [Point<S>; 2] {
        let i = self.lo + at;
        let fixed = Point::splat(&self.fixed);
        let other = Point::new(self.lats.load_simd(i), self.lons.load_simd(i), series);
        if self.fixed_is_start {
            [fixed, other]
        } else {
            [other, fixed]
        }
    }
}

// ---------------------------------------------------------------------------
// Elementwise Inverse / Distance / Azimuth Chunk Kernels
// ---------------------------------------------------------------------------

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_inv_chunk_simd<S: SimdF64, T: FloatSlice + ?Sized, const ELL_KIND: u8, const MODE: u8>(
    lat1: &T,
    lon1: &T,
    lat2: &T,
    lon2: &T,
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    lo: usize,
    hi: usize,
    mut out_azi1: Option<&mut [f64]>,
    mut out_azi2: Option<&mut [f64]>,
    mut out_s12: Option<&mut [f64]>,
) {
    let lanes = S::LANES;
    debug_assert!(lanes <= 8);
    let all_bits = all_lanes_mask::<S>();
    let n = hi - lo;
    let vec_end = (n / lanes) * lanes;

    let mut off = 0usize;
    while off < vec_end {
        let base = lo + off;
        let la1 = lat1.load_simd::<S>(base);
        let lo1 = lon1.load_simd::<S>(base);
        let la2 = lat2.load_simd::<S>(base);
        let lo2 = lon2.load_simd::<S>(base);

        let (az1, az2, s12, ok) =
            inverse_lanes_simd::<S, ELL_KIND, MODE>(la1, lo1, la2, lo2, params);
        let ok_bits = S::bitmask(ok);

        if ok_bits == all_bits {
            if MODE != MODE_DIST
                && let Some(ref mut oa1) = out_azi1
            {
                az1.store_unaligned(&mut oa1[off..]);
            }
            if MODE == MODE_BOTH
                && let Some(ref mut oa2) = out_azi2
            {
                az2.store_unaligned(&mut oa2[off..]);
            }
            if MODE != MODE_AZI
                && let Some(ref mut os) = out_s12
            {
                s12.store_unaligned(&mut os[off..]);
            }
        } else {
            if ok_bits != 0 {
                if MODE != MODE_DIST
                    && let Some(ref mut oa1) = out_azi1
                {
                    az1.store_unaligned(&mut oa1[off..]);
                }
                if MODE == MODE_BOTH
                    && let Some(ref mut oa2) = out_azi2
                {
                    az2.store_unaligned(&mut oa2[off..]);
                }
                if MODE != MODE_AZI
                    && let Some(ref mut os) = out_s12
                {
                    s12.store_unaligned(&mut os[off..]);
                }
            }
            let mut bad = (!ok_bits) & all_bits;
            while bad != 0 {
                let k = bad.trailing_zeros() as usize;
                let idx = base + k;
                let (a1, a2, s) = inv_scalar_fallback(
                    ell,
                    MODE,
                    lat1.get_f64(idx),
                    lon1.get_f64(idx),
                    lat2.get_f64(idx),
                    lon2.get_f64(idx),
                );
                if MODE != MODE_DIST
                    && let Some(ref mut oa1) = out_azi1
                {
                    oa1[off + k] = a1;
                }
                if MODE == MODE_BOTH
                    && let Some(ref mut oa2) = out_azi2
                {
                    oa2[off + k] = a2;
                }
                if MODE != MODE_AZI
                    && let Some(ref mut os) = out_s12
                {
                    os[off + k] = s;
                }
                bad &= bad - 1;
            }
        }
        off += lanes;
    }

    // Uniform stack-padded SIMD tail (1..lanes-1 elements) preserving 0-ULP cross-ISA & 1T==MT.
    if off < n {
        let rem = n - off;
        let base = lo + off;
        let rem_mask = (1u32 << rem) - 1;
        let mut b_la1 = [lat1.get_f64(base); 8];
        let mut b_lo1 = [lon1.get_f64(base); 8];
        let mut b_la2 = [lat2.get_f64(base); 8];
        let mut b_lo2 = [lon2.get_f64(base); 8];
        for k in 1..rem {
            let idx = base + k;
            b_la1[k] = lat1.get_f64(idx);
            b_lo1[k] = lon1.get_f64(idx);
            b_la2[k] = lat2.get_f64(idx);
            b_lo2[k] = lon2.get_f64(idx);
        }
        let la1_v = S::load_unaligned(&b_la1);
        let lo1_v = S::load_unaligned(&b_lo1);
        let la2_v = S::load_unaligned(&b_la2);
        let lo2_v = S::load_unaligned(&b_lo2);

        let (az1, az2, s12, ok) =
            inverse_lanes_simd::<S, ELL_KIND, MODE>(la1_v, lo1_v, la2_v, lo2_v, params);
        let ok_bits = S::bitmask(ok) & rem_mask;
        if ok_bits != 0 {
            if MODE != MODE_DIST
                && let Some(ref mut oa1) = out_azi1
            {
                let mut tmp = [0.0_f64; 8];
                az1.store_unaligned(&mut tmp);
                oa1[off..n].copy_from_slice(&tmp[..rem]);
            }
            if MODE == MODE_BOTH
                && let Some(ref mut oa2) = out_azi2
            {
                let mut tmp = [0.0_f64; 8];
                az2.store_unaligned(&mut tmp);
                oa2[off..n].copy_from_slice(&tmp[..rem]);
            }
            if MODE != MODE_AZI
                && let Some(ref mut os) = out_s12
            {
                let mut tmp = [0.0_f64; 8];
                s12.store_unaligned(&mut tmp);
                os[off..n].copy_from_slice(&tmp[..rem]);
            }
        }
        let mut bad = (!ok_bits) & rem_mask;
        while bad != 0 {
            let k = bad.trailing_zeros() as usize;
            let (a1, a2, s) =
                inv_scalar_fallback(ell, MODE, b_la1[k], b_lo1[k], b_la2[k], b_lo2[k]);
            if MODE != MODE_DIST
                && let Some(ref mut oa1) = out_azi1
            {
                oa1[off + k] = a1;
            }
            if MODE == MODE_BOTH
                && let Some(ref mut oa2) = out_azi2
            {
                oa2[off + k] = a2;
            }
            if MODE != MODE_AZI
                && let Some(ref mut os) = out_s12
            {
                os[off + k] = s;
            }
            bad &= bad - 1;
        }
    }
}

struct InvBatchKernel<'a, T: FloatSlice + ?Sized, const ELL_KIND: u8, const MODE: u8> {
    lat1: &'a T,
    lon1: &'a T,
    lat2: &'a T,
    lon2: &'a T,
    ell: &'a GeodesicEllipsoid,
    params: &'a GeodSimdParams,
    lo: usize,
    hi: usize,
    out_azi1: Option<&'a mut [f64]>,
    out_azi2: Option<&'a mut [f64]>,
    out_s12: Option<&'a mut [f64]>,
}

impl<T: FloatSlice + ?Sized, const ELL_KIND: u8, const MODE: u8> SimdKernel
    for InvBatchKernel<'_, T, ELL_KIND, MODE>
{
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        eval_inv_chunk_simd::<S, T, ELL_KIND, MODE>(
            self.lat1,
            self.lon1,
            self.lat2,
            self.lon2,
            self.ell,
            self.params,
            self.lo,
            self.hi,
            self.out_azi1,
            self.out_azi2,
            self.out_s12,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_inv_chunk<T: FloatSlice + ?Sized, const MODE: u8>(
    lat1: &T,
    lon1: &T,
    lat2: &T,
    lon2: &T,
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    ell_kind: u8,
    lo: usize,
    hi: usize,
    out_azi1: Option<&mut [f64]>,
    out_azi2: Option<&mut [f64]>,
    out_s12: Option<&mut [f64]>,
) {
    if let Some(series) = &ell.inverse {
        let pairs = Elementwise {
            lat1,
            lon1,
            lat2,
            lon2,
            lo,
        };
        let out = Results::new([
            out_azi1.unwrap_or_default(),
            out_azi2.unwrap_or_default(),
            out_s12.unwrap_or_default(),
        ]);
        return solve_list::<_, MODE>(pairs, hi - lo, ell, series, out);
    }
    match ell_kind {
        ELL_SPHERE => dispatch(InvBatchKernel::<T, ELL_SPHERE, MODE> {
            lat1,
            lon1,
            lat2,
            lon2,
            ell,
            params,
            lo,
            hi,
            out_azi1,
            out_azi2,
            out_s12,
        }),
        _ => dispatch(InvBatchKernel::<T, ELL_CUSTOM, MODE> {
            lat1,
            lon1,
            lat2,
            lon2,
            ell,
            params,
            lo,
            hi,
            out_azi1,
            out_azi2,
            out_s12,
        }),
    }
}

#[inline(always)]
fn select_ell_kind(ell: &GeodesicEllipsoid, is_wgs84: bool) -> u8 {
    if is_wgs84 {
        ELL_WGS84
    } else if ell.is_sphere {
        ELL_SPHERE
    } else {
        ELL_CUSTOM
    }
}

#[allow(clippy::too_many_arguments)]
fn run_inv_batch<T: FloatSlice + ?Sized>(
    lat1: &T,
    lon1: &T,
    lat2: &T,
    lon2: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(out_azi1.len())
        .min(out_azi2.len())
        .min(out_s12.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        let (a1, a2, s) = geodesic_inverse_ellipsoid_scalar(
            lat1.get_f64(0),
            lon1.get_f64(0),
            lat2.get_f64(0),
            lon2.get_f64(0),
            ell,
        );
        out_azi1[0] = a1;
        out_azi2[0] = a2;
        out_s12[0] = s;
        return;
    }
    let ell_kind = select_ell_kind(ell, is_wgs84);
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            (
                out_azi1[..n].par_chunks_mut(tile),
                out_azi2[..n].par_chunks_mut(tile),
                out_s12[..n].par_chunks_mut(tile),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(c, (a1_blk, a2_blk, s_blk))| {
                    let lo = c * tile;
                    let hi = lo + s_blk.len();
                    dispatch_inv_chunk::<T, MODE_BOTH>(
                        lat1,
                        lon1,
                        lat2,
                        lon2,
                        ell,
                        &params,
                        ell_kind,
                        lo,
                        hi,
                        Some(a1_blk),
                        Some(a2_blk),
                        Some(s_blk),
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_inv_chunk::<T, MODE_BOTH>(
            lat1,
            lon1,
            lat2,
            lon2,
            ell,
            &params,
            ell_kind,
            0,
            n,
            Some(&mut out_azi1[..n]),
            Some(&mut out_azi2[..n]),
            Some(&mut out_s12[..n]),
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn run_dist_batch<T: FloatSlice + ?Sized>(
    lat1: &T,
    lon1: &T,
    lat2: &T,
    lon2: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(out_s12.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        out_s12[0] = geodesic_distance_ellipsoid_scalar(
            lat1.get_f64(0),
            lon1.get_f64(0),
            lat2.get_f64(0),
            lon2.get_f64(0),
            ell,
        );
        return;
    }
    let ell_kind = select_ell_kind(ell, is_wgs84);
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_s12[..n]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, s_blk)| {
                    let lo = c * tile;
                    let hi = lo + s_blk.len();
                    dispatch_inv_chunk::<T, MODE_DIST>(
                        lat1,
                        lon1,
                        lat2,
                        lon2,
                        ell,
                        &params,
                        ell_kind,
                        lo,
                        hi,
                        None,
                        None,
                        Some(s_blk),
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_inv_chunk::<T, MODE_DIST>(
            lat1,
            lon1,
            lat2,
            lon2,
            ell,
            &params,
            ell_kind,
            0,
            n,
            None,
            None,
            Some(&mut out_s12[..n]),
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn run_azi_batch<T: FloatSlice + ?Sized>(
    lat1: &T,
    lon1: &T,
    lat2: &T,
    lon2: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(out_azi1.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        out_azi1[0] = geodesic_azimuth_ellipsoid_scalar(
            lat1.get_f64(0),
            lon1.get_f64(0),
            lat2.get_f64(0),
            lon2.get_f64(0),
            ell,
        );
        return;
    }
    let ell_kind = select_ell_kind(ell, is_wgs84);
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_azi1[..n]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, a1_blk)| {
                    let lo = c * tile;
                    let hi = lo + a1_blk.len();
                    dispatch_inv_chunk::<T, MODE_AZI>(
                        lat1,
                        lon1,
                        lat2,
                        lon2,
                        ell,
                        &params,
                        ell_kind,
                        lo,
                        hi,
                        Some(a1_blk),
                        None,
                        None,
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_inv_chunk::<T, MODE_AZI>(
            lat1,
            lon1,
            lat2,
            lon2,
            ell,
            &params,
            ell_kind,
            0,
            n,
            Some(&mut out_azi1[..n]),
            None,
            None,
        );
    });
}

// ---------------------------------------------------------------------------
// Elementwise Direct Chunk Kernels
// ---------------------------------------------------------------------------

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_dir_chunk_simd<S: SimdF64, T: FloatSlice + ?Sized, const ELL_KIND: u8>(
    lat1: &T,
    lon1: &T,
    azi1: &T,
    s12: &T,
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    lo: usize,
    hi: usize,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
) {
    let lanes = S::LANES;
    debug_assert!(lanes <= 8);
    let all_bits = all_lanes_mask::<S>();
    let n = hi - lo;
    let vec_end = (n / lanes) * lanes;

    let mut off = 0usize;
    while off < vec_end {
        let base = lo + off;
        let la1 = lat1.load_simd::<S>(base);
        let lo1 = lon1.load_simd::<S>(base);
        let az1 = azi1.load_simd::<S>(base);
        let dist = s12.load_simd::<S>(base);

        let (la2, lo2, az2, ok) = direct_lanes_simd::<S, ELL_KIND>(la1, lo1, az1, dist, params);
        let ok_bits = S::bitmask(ok);

        if ok_bits == all_bits {
            la2.store_unaligned(&mut out_lat2[off..]);
            lo2.store_unaligned(&mut out_lon2[off..]);
            az2.store_unaligned(&mut out_azi2[off..]);
        } else {
            if ok_bits != 0 {
                la2.store_unaligned(&mut out_lat2[off..]);
                lo2.store_unaligned(&mut out_lon2[off..]);
                az2.store_unaligned(&mut out_azi2[off..]);
            }
            let mut bad = (!ok_bits) & all_bits;
            while bad != 0 {
                let k = bad.trailing_zeros() as usize;
                let idx = base + k;
                let (r_la, r_lo, r_az) = geodesic_direct_ellipsoid_scalar(
                    lat1.get_f64(idx),
                    lon1.get_f64(idx),
                    azi1.get_f64(idx),
                    s12.get_f64(idx),
                    ell,
                );
                out_lat2[off + k] = r_la;
                out_lon2[off + k] = r_lo;
                out_azi2[off + k] = r_az;
                bad &= bad - 1;
            }
        }
        off += lanes;
    }

    // Uniform stack-padded SIMD tail (1..lanes-1 elements) preserving 0-ULP cross-ISA & 1T==MT.
    if off < n {
        let rem = n - off;
        let base = lo + off;
        let rem_mask = (1u32 << rem) - 1;
        let mut b_la1 = [lat1.get_f64(base); 8];
        let mut b_lo1 = [lon1.get_f64(base); 8];
        let mut b_az1 = [azi1.get_f64(base); 8];
        let mut b_s12 = [s12.get_f64(base); 8];
        for k in 1..rem {
            let idx = base + k;
            b_la1[k] = lat1.get_f64(idx);
            b_lo1[k] = lon1.get_f64(idx);
            b_az1[k] = azi1.get_f64(idx);
            b_s12[k] = s12.get_f64(idx);
        }
        let la1_v = S::load_unaligned(&b_la1);
        let lo1_v = S::load_unaligned(&b_lo1);
        let az1_v = S::load_unaligned(&b_az1);
        let s12_v = S::load_unaligned(&b_s12);

        let (la2, lo2, az2, ok) =
            direct_lanes_simd::<S, ELL_KIND>(la1_v, lo1_v, az1_v, s12_v, params);
        let ok_bits = S::bitmask(ok) & rem_mask;
        if ok_bits != 0 {
            let mut tmp = [0.0_f64; 8];
            la2.store_unaligned(&mut tmp);
            out_lat2[off..n].copy_from_slice(&tmp[..rem]);
            lo2.store_unaligned(&mut tmp);
            out_lon2[off..n].copy_from_slice(&tmp[..rem]);
            az2.store_unaligned(&mut tmp);
            out_azi2[off..n].copy_from_slice(&tmp[..rem]);
        }
        let mut bad = (!ok_bits) & rem_mask;
        while bad != 0 {
            let k = bad.trailing_zeros() as usize;
            let (r_la, r_lo, r_az) =
                geodesic_direct_ellipsoid_scalar(b_la1[k], b_lo1[k], b_az1[k], b_s12[k], ell);
            out_lat2[off + k] = r_la;
            out_lon2[off + k] = r_lo;
            out_azi2[off + k] = r_az;
            bad &= bad - 1;
        }
    }
}

struct DirBatchKernel<'a, T: FloatSlice + ?Sized, const ELL_KIND: u8> {
    lat1: &'a T,
    lon1: &'a T,
    azi1: &'a T,
    s12: &'a T,
    ell: &'a GeodesicEllipsoid,
    params: &'a GeodSimdParams,
    lo: usize,
    hi: usize,
    out_lat2: &'a mut [f64],
    out_lon2: &'a mut [f64],
    out_azi2: &'a mut [f64],
}

impl<T: FloatSlice + ?Sized, const ELL_KIND: u8> SimdKernel for DirBatchKernel<'_, T, ELL_KIND> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        eval_dir_chunk_simd::<S, T, ELL_KIND>(
            self.lat1,
            self.lon1,
            self.azi1,
            self.s12,
            self.ell,
            self.params,
            self.lo,
            self.hi,
            self.out_lat2,
            self.out_lon2,
            self.out_azi2,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_dir_chunk<T: FloatSlice + ?Sized>(
    lat1: &T,
    lon1: &T,
    azi1: &T,
    s12: &T,
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    ell_kind: u8,
    lo: usize,
    hi: usize,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
) {
    match ell_kind {
        ELL_WGS84 => dispatch(DirBatchKernel::<T, ELL_WGS84> {
            lat1,
            lon1,
            azi1,
            s12,
            ell,
            params,
            lo,
            hi,
            out_lat2,
            out_lon2,
            out_azi2,
        }),
        ELL_SPHERE => dispatch(DirBatchKernel::<T, ELL_SPHERE> {
            lat1,
            lon1,
            azi1,
            s12,
            ell,
            params,
            lo,
            hi,
            out_lat2,
            out_lon2,
            out_azi2,
        }),
        _ => dispatch(DirBatchKernel::<T, ELL_CUSTOM> {
            lat1,
            lon1,
            azi1,
            s12,
            ell,
            params,
            lo,
            hi,
            out_lat2,
            out_lon2,
            out_azi2,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dir_batch<T: FloatSlice + ?Sized>(
    lat1: &T,
    lon1: &T,
    azi1: &T,
    s12: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(azi1.len())
        .min(s12.len())
        .min(out_lat2.len())
        .min(out_lon2.len())
        .min(out_azi2.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        let (la, lo) = (lat1.get_f64(0), lon1.get_f64(0));
        let (az, s) = (azi1.get_f64(0), s12.get_f64(0));
        let (r_la, r_lo, r_az) = if is_wgs84 {
            geodesic_direct_scalar(la, lo, az, s)
        } else {
            geodesic_direct_ellipsoid_scalar(la, lo, az, s, ell)
        };
        out_lat2[0] = r_la;
        out_lon2[0] = r_lo;
        out_azi2[0] = r_az;
        return;
    }
    let ell_kind = select_ell_kind(ell, is_wgs84);
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            (
                out_lat2[..n].par_chunks_mut(tile),
                out_lon2[..n].par_chunks_mut(tile),
                out_azi2[..n].par_chunks_mut(tile),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(c, (la_blk, lo_blk, az_blk))| {
                    let lo = c * tile;
                    let hi = lo + la_blk.len();
                    dispatch_dir_chunk::<T>(
                        lat1, lon1, azi1, s12, ell, &params, ell_kind, lo, hi, la_blk, lo_blk,
                        az_blk,
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_dir_chunk::<T>(
            lat1,
            lon1,
            azi1,
            s12,
            ell,
            &params,
            ell_kind,
            0,
            n,
            &mut out_lat2[..n],
            &mut out_lon2[..n],
            &mut out_azi2[..n],
        );
    });
}

// ---------------------------------------------------------------------------
// Broadcast-Hoisted 1 -> K & K -> 1 Kernels
// ---------------------------------------------------------------------------

struct PrecompVertexKernel<'a> {
    lat: f64,
    lon: f64,
    ell: &'a GeodesicEllipsoid,
}

impl SimdKernel for PrecompVertexKernel<'_> {
    type Output = PrecompGeodVertex;
    #[inline(always)]
    fn run<S: SimdF64>(self) -> PrecompGeodVertex {
        precompute_vertex_simd::<S>(self.lat, self.lon, self.ell)
    }
}

struct PrecompDirectStartKernel<'a> {
    lat1: f64,
    lon1: f64,
    ell: &'a GeodesicEllipsoid,
    is_wgs84: bool,
}

impl SimdKernel for PrecompDirectStartKernel<'_> {
    type Output = PrecompGeodDirectStart;
    #[inline(always)]
    fn run<S: SimdF64>(self) -> PrecompGeodDirectStart {
        precompute_direct_start_simd::<S>(self.lat1, self.lon1, self.ell, self.is_wgs84)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_hoisted_inv_chunk_simd<
    S: SimdF64,
    T: FloatSlice + ?Sized,
    const ELL_KIND: u8,
    const MODE: u8,
>(
    fixed: &PrecompGeodVertex,
    fixed_is_start: bool,
    lats: &T,
    lons: &T,
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    lo: usize,
    hi: usize,
    mut out_azi1: Option<&mut [f64]>,
    mut out_azi2: Option<&mut [f64]>,
    mut out_s12: Option<&mut [f64]>,
) {
    let n = hi - lo;
    if !fixed.fast {
        for off in 0..n {
            let idx = lo + off;
            let (la1, lo1, la2, lo2) = if fixed_is_start {
                (fixed.lat, fixed.lon, lats.get_f64(idx), lons.get_f64(idx))
            } else {
                (lats.get_f64(idx), lons.get_f64(idx), fixed.lat, fixed.lon)
            };
            let (a1, a2, s) = inv_scalar_fallback(ell, MODE, la1, lo1, la2, lo2);
            if MODE != MODE_DIST
                && let Some(ref mut oa1) = out_azi1
            {
                oa1[off] = a1;
            }
            if MODE == MODE_BOTH
                && let Some(ref mut oa2) = out_azi2
            {
                oa2[off] = a2;
            }
            if MODE != MODE_AZI
                && let Some(ref mut os) = out_s12
            {
                os[off] = s;
            }
        }
        return;
    }

    let lanes = S::LANES;
    debug_assert!(lanes <= 8);
    let all_bits = all_lanes_mask::<S>();
    let vec_end = (n / lanes) * lanes;

    let mut off = 0usize;
    while off < vec_end {
        let base = lo + off;
        let v_la = lats.load_simd::<S>(base);
        let v_lo = lons.load_simd::<S>(base);

        let (az1, az2, s12, ok) = inverse_hoisted_lanes_simd::<S, ELL_KIND, MODE>(
            fixed,
            fixed_is_start,
            v_la,
            v_lo,
            params,
        );
        let ok_bits = S::bitmask(ok);

        if ok_bits == all_bits {
            if MODE != MODE_DIST
                && let Some(ref mut oa1) = out_azi1
            {
                az1.store_unaligned(&mut oa1[off..]);
            }
            if MODE == MODE_BOTH
                && let Some(ref mut oa2) = out_azi2
            {
                az2.store_unaligned(&mut oa2[off..]);
            }
            if MODE != MODE_AZI
                && let Some(ref mut os) = out_s12
            {
                s12.store_unaligned(&mut os[off..]);
            }
        } else {
            if ok_bits != 0 {
                if MODE != MODE_DIST
                    && let Some(ref mut oa1) = out_azi1
                {
                    az1.store_unaligned(&mut oa1[off..]);
                }
                if MODE == MODE_BOTH
                    && let Some(ref mut oa2) = out_azi2
                {
                    az2.store_unaligned(&mut oa2[off..]);
                }
                if MODE != MODE_AZI
                    && let Some(ref mut os) = out_s12
                {
                    s12.store_unaligned(&mut os[off..]);
                }
            }
            let mut bad = (!ok_bits) & all_bits;
            while bad != 0 {
                let k = bad.trailing_zeros() as usize;
                let idx = base + k;
                let (la1, lo1, la2, lo2) = if fixed_is_start {
                    (fixed.lat, fixed.lon, lats.get_f64(idx), lons.get_f64(idx))
                } else {
                    (lats.get_f64(idx), lons.get_f64(idx), fixed.lat, fixed.lon)
                };
                let (a1, a2, s) = inv_scalar_fallback(ell, MODE, la1, lo1, la2, lo2);
                if MODE != MODE_DIST
                    && let Some(ref mut oa1) = out_azi1
                {
                    oa1[off + k] = a1;
                }
                if MODE == MODE_BOTH
                    && let Some(ref mut oa2) = out_azi2
                {
                    oa2[off + k] = a2;
                }
                if MODE != MODE_AZI
                    && let Some(ref mut os) = out_s12
                {
                    os[off + k] = s;
                }
                bad &= bad - 1;
            }
        }
        off += lanes;
    }

    // Uniform stack-padded SIMD tail (1..lanes-1 elements) preserving 0-ULP cross-ISA & 1T==MT.
    if off < n {
        let rem = n - off;
        let base = lo + off;
        let rem_mask = (1u32 << rem) - 1;
        let mut b_la = [lats.get_f64(base); 8];
        let mut b_lo = [lons.get_f64(base); 8];
        for k in 1..rem {
            let idx = base + k;
            b_la[k] = lats.get_f64(idx);
            b_lo[k] = lons.get_f64(idx);
        }
        let v_la = S::load_unaligned(&b_la);
        let v_lo = S::load_unaligned(&b_lo);

        let (az1, az2, s12, ok) = inverse_hoisted_lanes_simd::<S, ELL_KIND, MODE>(
            fixed,
            fixed_is_start,
            v_la,
            v_lo,
            params,
        );
        let ok_bits = S::bitmask(ok) & rem_mask;
        if ok_bits != 0 {
            if MODE != MODE_DIST
                && let Some(ref mut oa1) = out_azi1
            {
                let mut tmp = [0.0_f64; 8];
                az1.store_unaligned(&mut tmp);
                oa1[off..n].copy_from_slice(&tmp[..rem]);
            }
            if MODE == MODE_BOTH
                && let Some(ref mut oa2) = out_azi2
            {
                let mut tmp = [0.0_f64; 8];
                az2.store_unaligned(&mut tmp);
                oa2[off..n].copy_from_slice(&tmp[..rem]);
            }
            if MODE != MODE_AZI
                && let Some(ref mut os) = out_s12
            {
                let mut tmp = [0.0_f64; 8];
                s12.store_unaligned(&mut tmp);
                os[off..n].copy_from_slice(&tmp[..rem]);
            }
        }
        let mut bad = (!ok_bits) & rem_mask;
        while bad != 0 {
            let k = bad.trailing_zeros() as usize;
            let (la1, lo1, la2, lo2) = if fixed_is_start {
                (fixed.lat, fixed.lon, b_la[k], b_lo[k])
            } else {
                (b_la[k], b_lo[k], fixed.lat, fixed.lon)
            };
            let (a1, a2, s) = inv_scalar_fallback(ell, MODE, la1, lo1, la2, lo2);
            if MODE != MODE_DIST
                && let Some(ref mut oa1) = out_azi1
            {
                oa1[off + k] = a1;
            }
            if MODE == MODE_BOTH
                && let Some(ref mut oa2) = out_azi2
            {
                oa2[off + k] = a2;
            }
            if MODE != MODE_AZI
                && let Some(ref mut os) = out_s12
            {
                os[off + k] = s;
            }
            bad &= bad - 1;
        }
    }
}

struct HoistedInvKernel<'a, T: FloatSlice + ?Sized, const ELL_KIND: u8, const MODE: u8> {
    fixed: &'a PrecompGeodVertex,
    fixed_is_start: bool,
    lats: &'a T,
    lons: &'a T,
    ell: &'a GeodesicEllipsoid,
    params: &'a GeodSimdParams,
    lo: usize,
    hi: usize,
    out_azi1: Option<&'a mut [f64]>,
    out_azi2: Option<&'a mut [f64]>,
    out_s12: Option<&'a mut [f64]>,
}

impl<T: FloatSlice + ?Sized, const ELL_KIND: u8, const MODE: u8> SimdKernel
    for HoistedInvKernel<'_, T, ELL_KIND, MODE>
{
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        eval_hoisted_inv_chunk_simd::<S, T, ELL_KIND, MODE>(
            self.fixed,
            self.fixed_is_start,
            self.lats,
            self.lons,
            self.ell,
            self.params,
            self.lo,
            self.hi,
            self.out_azi1,
            self.out_azi2,
            self.out_s12,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_hoisted_inv_chunk<T: FloatSlice + ?Sized, const MODE: u8>(
    fixed: &PrecompGeodVertex,
    fixed_is_start: bool,
    lats: &T,
    lons: &T,
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    ell_kind: u8,
    lo: usize,
    hi: usize,
    out_azi1: Option<&mut [f64]>,
    out_azi2: Option<&mut [f64]>,
    out_s12: Option<&mut [f64]>,
) {
    if let Some(series) = &ell.inverse {
        let pairs = OneToMany {
            fixed: single_point(fixed.lat, fixed.lon, series),
            fixed_is_start,
            lats,
            lons,
            lo,
        };
        let out = Results::new([
            out_azi1.unwrap_or_default(),
            out_azi2.unwrap_or_default(),
            out_s12.unwrap_or_default(),
        ]);
        return solve_list::<_, MODE>(pairs, hi - lo, ell, series, out);
    }
    match ell_kind {
        ELL_SPHERE => dispatch(HoistedInvKernel::<T, ELL_SPHERE, MODE> {
            fixed,
            fixed_is_start,
            lats,
            lons,
            ell,
            params,
            lo,
            hi,
            out_azi1,
            out_azi2,
            out_s12,
        }),
        _ => dispatch(HoistedInvKernel::<T, ELL_CUSTOM, MODE> {
            fixed,
            fixed_is_start,
            lats,
            lons,
            ell,
            params,
            lo,
            hi,
            out_azi1,
            out_azi2,
            out_s12,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_hoisted_inv<T: FloatSlice + ?Sized>(
    fixed_lat: f64,
    fixed_lon: f64,
    fixed_is_start: bool,
    lats: &T,
    lons: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let n = lats
        .len()
        .min(lons.len())
        .min(out_azi1.len())
        .min(out_azi2.len())
        .min(out_s12.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        let (la1, lo1, la2, lo2) = if fixed_is_start {
            (fixed_lat, fixed_lon, lats.get_f64(0), lons.get_f64(0))
        } else {
            (lats.get_f64(0), lons.get_f64(0), fixed_lat, fixed_lon)
        };
        let (a1, a2, s) = geodesic_inverse_ellipsoid_scalar(la1, lo1, la2, lo2, ell);
        out_azi1[0] = a1;
        out_azi2[0] = a2;
        out_s12[0] = s;
        return;
    }
    let fixed = dispatch(PrecompVertexKernel {
        lat: fixed_lat,
        lon: fixed_lon,
        ell,
    });
    if !fixed.valid {
        out_azi1[..n].fill(f64::NAN);
        out_azi2[..n].fill(f64::NAN);
        out_s12[..n].fill(f64::NAN);
        return;
    }
    let ell_kind = select_ell_kind(ell, is_wgs84);
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            (
                out_azi1[..n].par_chunks_mut(tile),
                out_azi2[..n].par_chunks_mut(tile),
                out_s12[..n].par_chunks_mut(tile),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(c, (a1_blk, a2_blk, s_blk))| {
                    let lo = c * tile;
                    let hi = lo + s_blk.len();
                    dispatch_hoisted_inv_chunk::<T, MODE_BOTH>(
                        &fixed,
                        fixed_is_start,
                        lats,
                        lons,
                        ell,
                        &params,
                        ell_kind,
                        lo,
                        hi,
                        Some(a1_blk),
                        Some(a2_blk),
                        Some(s_blk),
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_hoisted_inv_chunk::<T, MODE_BOTH>(
            &fixed,
            fixed_is_start,
            lats,
            lons,
            ell,
            &params,
            ell_kind,
            0,
            n,
            Some(&mut out_azi1[..n]),
            Some(&mut out_azi2[..n]),
            Some(&mut out_s12[..n]),
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn run_hoisted_dist<T: FloatSlice + ?Sized>(
    fixed_lat: f64,
    fixed_lon: f64,
    fixed_is_start: bool,
    lats: &T,
    lons: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let n = lats.len().min(lons.len()).min(out_s12.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        let (la1, lo1, la2, lo2) = if fixed_is_start {
            (fixed_lat, fixed_lon, lats.get_f64(0), lons.get_f64(0))
        } else {
            (lats.get_f64(0), lons.get_f64(0), fixed_lat, fixed_lon)
        };
        out_s12[0] = geodesic_distance_ellipsoid_scalar(la1, lo1, la2, lo2, ell);
        return;
    }
    let fixed = dispatch(PrecompVertexKernel {
        lat: fixed_lat,
        lon: fixed_lon,
        ell,
    });
    if !fixed.valid {
        out_s12[..n].fill(f64::NAN);
        return;
    }
    let ell_kind = select_ell_kind(ell, is_wgs84);
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_s12[..n]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, s_blk)| {
                    let lo = c * tile;
                    let hi = lo + s_blk.len();
                    dispatch_hoisted_inv_chunk::<T, MODE_DIST>(
                        &fixed,
                        fixed_is_start,
                        lats,
                        lons,
                        ell,
                        &params,
                        ell_kind,
                        lo,
                        hi,
                        None,
                        None,
                        Some(s_blk),
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_hoisted_inv_chunk::<T, MODE_DIST>(
            &fixed,
            fixed_is_start,
            lats,
            lons,
            ell,
            &params,
            ell_kind,
            0,
            n,
            None,
            None,
            Some(&mut out_s12[..n]),
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn run_hoisted_azi<T: FloatSlice + ?Sized>(
    fixed_lat: f64,
    fixed_lon: f64,
    fixed_is_start: bool,
    lats: &T,
    lons: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    let n = lats.len().min(lons.len()).min(out_azi1.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        let (la1, lo1, la2, lo2) = if fixed_is_start {
            (fixed_lat, fixed_lon, lats.get_f64(0), lons.get_f64(0))
        } else {
            (lats.get_f64(0), lons.get_f64(0), fixed_lat, fixed_lon)
        };
        out_azi1[0] = geodesic_azimuth_ellipsoid_scalar(la1, lo1, la2, lo2, ell);
        return;
    }
    let fixed = dispatch(PrecompVertexKernel {
        lat: fixed_lat,
        lon: fixed_lon,
        ell,
    });
    if !fixed.valid {
        out_azi1[..n].fill(f64::NAN);
        return;
    }
    let ell_kind = select_ell_kind(ell, is_wgs84);
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_azi1[..n]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, a1_blk)| {
                    let lo = c * tile;
                    let hi = lo + a1_blk.len();
                    dispatch_hoisted_inv_chunk::<T, MODE_AZI>(
                        &fixed,
                        fixed_is_start,
                        lats,
                        lons,
                        ell,
                        &params,
                        ell_kind,
                        lo,
                        hi,
                        Some(a1_blk),
                        None,
                        None,
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_hoisted_inv_chunk::<T, MODE_AZI>(
            &fixed,
            fixed_is_start,
            lats,
            lons,
            ell,
            &params,
            ell_kind,
            0,
            n,
            Some(&mut out_azi1[..n]),
            None,
            None,
        );
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_dir_1tok_chunk_simd<S: SimdF64, T: FloatSlice + ?Sized, const ELL_KIND: u8>(
    start: &PrecompGeodDirectStart,
    azi1: &T,
    s12: &T,
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    lo: usize,
    hi: usize,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
) {
    let n = hi - lo;
    if !start.fast {
        for off in 0..n {
            let idx = lo + off;
            let (r_la, r_lo, r_az) = geodesic_direct_ellipsoid_scalar(
                start.lat1,
                start.lon1,
                azi1.get_f64(idx),
                s12.get_f64(idx),
                ell,
            );
            out_lat2[off] = r_la;
            out_lon2[off] = r_lo;
            out_azi2[off] = r_az;
        }
        return;
    }

    let lanes = S::LANES;
    debug_assert!(lanes <= 8);
    let all_bits = all_lanes_mask::<S>();
    let vec_end = (n / lanes) * lanes;

    let mut off = 0usize;
    while off < vec_end {
        let base = lo + off;
        let az = azi1.load_simd::<S>(base);
        let dist = s12.load_simd::<S>(base);

        let (la2, lo2, az2, ok) = direct_1tok_lanes_simd::<S, ELL_KIND>(start, az, dist, params);
        let ok_bits = S::bitmask(ok);

        if ok_bits == all_bits {
            la2.store_unaligned(&mut out_lat2[off..]);
            lo2.store_unaligned(&mut out_lon2[off..]);
            az2.store_unaligned(&mut out_azi2[off..]);
        } else {
            if ok_bits != 0 {
                la2.store_unaligned(&mut out_lat2[off..]);
                lo2.store_unaligned(&mut out_lon2[off..]);
                az2.store_unaligned(&mut out_azi2[off..]);
            }
            let mut bad = (!ok_bits) & all_bits;
            while bad != 0 {
                let k = bad.trailing_zeros() as usize;
                let idx = base + k;
                let (r_la, r_lo, r_az) = geodesic_direct_ellipsoid_scalar(
                    start.lat1,
                    start.lon1,
                    azi1.get_f64(idx),
                    s12.get_f64(idx),
                    ell,
                );
                out_lat2[off + k] = r_la;
                out_lon2[off + k] = r_lo;
                out_azi2[off + k] = r_az;
                bad &= bad - 1;
            }
        }
        off += lanes;
    }

    // Uniform stack-padded SIMD tail (1..lanes-1 elements) preserving 0-ULP cross-ISA & 1T==MT.
    if off < n {
        let rem = n - off;
        let base = lo + off;
        let rem_mask = (1u32 << rem) - 1;
        let mut b_az = [azi1.get_f64(base); 8];
        let mut b_s12 = [s12.get_f64(base); 8];
        for k in 1..rem {
            let idx = base + k;
            b_az[k] = azi1.get_f64(idx);
            b_s12[k] = s12.get_f64(idx);
        }
        let az_v = S::load_unaligned(&b_az);
        let s12_v = S::load_unaligned(&b_s12);

        let (la2, lo2, az2, ok) = direct_1tok_lanes_simd::<S, ELL_KIND>(start, az_v, s12_v, params);
        let ok_bits = S::bitmask(ok) & rem_mask;
        if ok_bits != 0 {
            let mut tmp = [0.0_f64; 8];
            la2.store_unaligned(&mut tmp);
            out_lat2[off..n].copy_from_slice(&tmp[..rem]);
            lo2.store_unaligned(&mut tmp);
            out_lon2[off..n].copy_from_slice(&tmp[..rem]);
            az2.store_unaligned(&mut tmp);
            out_azi2[off..n].copy_from_slice(&tmp[..rem]);
        }
        let mut bad = (!ok_bits) & rem_mask;
        while bad != 0 {
            let k = bad.trailing_zeros() as usize;
            let (r_la, r_lo, r_az) =
                geodesic_direct_ellipsoid_scalar(start.lat1, start.lon1, b_az[k], b_s12[k], ell);
            out_lat2[off + k] = r_la;
            out_lon2[off + k] = r_lo;
            out_azi2[off + k] = r_az;
            bad &= bad - 1;
        }
    }
}

struct Dir1ToKKernel<'a, T: FloatSlice + ?Sized, const ELL_KIND: u8> {
    start: &'a PrecompGeodDirectStart,
    azi1: &'a T,
    s12: &'a T,
    ell: &'a GeodesicEllipsoid,
    params: &'a GeodSimdParams,
    lo: usize,
    hi: usize,
    out_lat2: &'a mut [f64],
    out_lon2: &'a mut [f64],
    out_azi2: &'a mut [f64],
}

impl<T: FloatSlice + ?Sized, const ELL_KIND: u8> SimdKernel for Dir1ToKKernel<'_, T, ELL_KIND> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        eval_dir_1tok_chunk_simd::<S, T, ELL_KIND>(
            self.start,
            self.azi1,
            self.s12,
            self.ell,
            self.params,
            self.lo,
            self.hi,
            self.out_lat2,
            self.out_lon2,
            self.out_azi2,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_dir_1tok_chunk<T: FloatSlice + ?Sized>(
    start: &PrecompGeodDirectStart,
    azi1: &T,
    s12: &T,
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    ell_kind: u8,
    lo: usize,
    hi: usize,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
) {
    match ell_kind {
        ELL_WGS84 => dispatch(Dir1ToKKernel::<T, ELL_WGS84> {
            start,
            azi1,
            s12,
            ell,
            params,
            lo,
            hi,
            out_lat2,
            out_lon2,
            out_azi2,
        }),
        ELL_SPHERE => dispatch(Dir1ToKKernel::<T, ELL_SPHERE> {
            start,
            azi1,
            s12,
            ell,
            params,
            lo,
            hi,
            out_lat2,
            out_lon2,
            out_azi2,
        }),
        _ => dispatch(Dir1ToKKernel::<T, ELL_CUSTOM> {
            start,
            azi1,
            s12,
            ell,
            params,
            lo,
            hi,
            out_lat2,
            out_lon2,
            out_azi2,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dir_1tok<T: FloatSlice + ?Sized>(
    lat1: f64,
    lon1: f64,
    azi1: &T,
    s12: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    let n = azi1
        .len()
        .min(s12.len())
        .min(out_lat2.len())
        .min(out_lon2.len())
        .min(out_azi2.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        let (az, s) = (azi1.get_f64(0), s12.get_f64(0));
        let (r_la, r_lo, r_az) = if is_wgs84 {
            geodesic_direct_scalar(lat1, lon1, az, s)
        } else {
            geodesic_direct_ellipsoid_scalar(lat1, lon1, az, s, ell)
        };
        out_lat2[0] = r_la;
        out_lon2[0] = r_lo;
        out_azi2[0] = r_az;
        return;
    }
    let start = dispatch(PrecompDirectStartKernel {
        lat1,
        lon1,
        ell,
        is_wgs84,
    });
    if !start.valid {
        out_lat2[..n].fill(f64::NAN);
        out_lon2[..n].fill(f64::NAN);
        out_azi2[..n].fill(f64::NAN);
        return;
    }
    let ell_kind = select_ell_kind(ell, is_wgs84);
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            (
                out_lat2[..n].par_chunks_mut(tile),
                out_lon2[..n].par_chunks_mut(tile),
                out_azi2[..n].par_chunks_mut(tile),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(c, (la_blk, lo_blk, az_blk))| {
                    let lo = c * tile;
                    let hi = lo + la_blk.len();
                    dispatch_dir_1tok_chunk::<T>(
                        &start, azi1, s12, ell, &params, ell_kind, lo, hi, la_blk, lo_blk, az_blk,
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_dir_1tok_chunk::<T>(
            &start,
            azi1,
            s12,
            ell,
            &params,
            ell_kind,
            0,
            n,
            &mut out_lat2[..n],
            &mut out_lon2[..n],
            &mut out_azi2[..n],
        );
    });
}

// ---------------------------------------------------------------------------
// Public WGS84 Elementwise Batch APIs (`f64` & `f32`)
// ---------------------------------------------------------------------------

/// SIMD + Rayon WGS84 inverse geodesic batch over `f64` slices (`azi1`, `azi2` in `[0, 360)`, `s12` in meters).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_inv_batch(
        lat1,
        lon1,
        lat2,
        lon2,
        &WGS84_GEOD,
        true,
        out_azi1,
        out_azi2,
        out_s12,
        opts,
    );
}

/// Alias for [`geodesic_inverse_batch_f64`].
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn geodesic_inverse_batch(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    geodesic_inverse_batch_f64(lat1, lon1, lat2, lon2, out_azi1, out_azi2, out_s12, opts);
}

/// SIMD + Rayon WGS84 inverse geodesic batch widening `f32` inputs in-register.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_inv_batch(
        lat1,
        lon1,
        lat2,
        lon2,
        &WGS84_GEOD,
        true,
        out_azi1,
        out_azi2,
        out_s12,
        opts,
    );
}

/// SIMD + Rayon WGS84 distance-only geodesic batch over `f64` slices.
pub fn geodesic_distance_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_dist_batch(lat1, lon1, lat2, lon2, &WGS84_GEOD, true, out_s12, opts);
}

/// Alias for [`geodesic_distance_batch_f64`].
#[inline]
pub fn geodesic_distance_batch(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    geodesic_distance_batch_f64(lat1, lon1, lat2, lon2, out_s12, opts);
}

/// SIMD + Rayon WGS84 distance-only geodesic batch widening `f32` inputs in-register.
pub fn geodesic_distance_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_dist_batch(lat1, lon1, lat2, lon2, &WGS84_GEOD, true, out_s12, opts);
}

/// SIMD + Rayon WGS84 initial forward azimuth geodesic batch over `f64` slices (`[0, 360)`).
pub fn geodesic_azimuth_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_azi_batch(lat1, lon1, lat2, lon2, &WGS84_GEOD, true, out_azi1, opts);
}

/// Alias for [`geodesic_azimuth_batch_f64`].
#[inline]
pub fn geodesic_azimuth_batch(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    geodesic_azimuth_batch_f64(lat1, lon1, lat2, lon2, out_azi1, opts);
}

/// SIMD + Rayon WGS84 initial forward azimuth geodesic batch widening `f32` inputs in-register.
pub fn geodesic_azimuth_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_azi_batch(lat1, lon1, lat2, lon2, &WGS84_GEOD, true, out_azi1, opts);
}

/// SIMD + Rayon WGS84 direct geodesic batch over `f64` slices.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_direct_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    azi1: &[f64],
    s12: &[f64],
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_batch(
        lat1,
        lon1,
        azi1,
        s12,
        &WGS84_GEOD,
        true,
        out_lat2,
        out_lon2,
        out_azi2,
        opts,
    );
}

/// Alias for [`geodesic_direct_batch_f64`].
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn geodesic_direct_batch(
    lat1: &[f64],
    lon1: &[f64],
    azi1: &[f64],
    s12: &[f64],
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    geodesic_direct_batch_f64(lat1, lon1, azi1, s12, out_lat2, out_lon2, out_azi2, opts);
}

/// SIMD + Rayon WGS84 direct geodesic batch widening `f32` inputs in-register.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_direct_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    azi1: &[f32],
    s12: &[f32],
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_batch(
        lat1,
        lon1,
        azi1,
        s12,
        &WGS84_GEOD,
        true,
        out_lat2,
        out_lon2,
        out_azi2,
        opts,
    );
}

// ---------------------------------------------------------------------------
// Public Custom-Ellipsoid Elementwise Batch APIs (`f64` & `f32`)
// ---------------------------------------------------------------------------

/// SIMD + Rayon custom-ellipsoid inverse geodesic batch over `f64` slices.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_ellipsoid_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_inv_batch(
        lat1, lon1, lat2, lon2, ell, false, out_azi1, out_azi2, out_s12, opts,
    );
}

/// Alias for [`geodesic_inverse_ellipsoid_batch_f64`].
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn geodesic_inverse_ellipsoid_batch(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    geodesic_inverse_ellipsoid_batch_f64(
        lat1, lon1, lat2, lon2, ell, out_azi1, out_azi2, out_s12, opts,
    );
}

/// SIMD + Rayon custom-ellipsoid inverse geodesic batch widening `f32` inputs in-register.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_ellipsoid_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_inv_batch(
        lat1, lon1, lat2, lon2, ell, false, out_azi1, out_azi2, out_s12, opts,
    );
}

/// SIMD + Rayon custom-ellipsoid distance-only geodesic batch over `f64` slices.
pub fn geodesic_distance_ellipsoid_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    ell: &GeodesicEllipsoid,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_dist_batch(lat1, lon1, lat2, lon2, ell, false, out_s12, opts);
}

/// Alias for [`geodesic_distance_ellipsoid_batch_f64`].
#[inline]
pub fn geodesic_distance_ellipsoid_batch(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    ell: &GeodesicEllipsoid,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    geodesic_distance_ellipsoid_batch_f64(lat1, lon1, lat2, lon2, ell, out_s12, opts);
}

/// SIMD + Rayon custom-ellipsoid distance-only geodesic batch widening `f32` inputs in-register.
pub fn geodesic_distance_ellipsoid_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    ell: &GeodesicEllipsoid,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_dist_batch(lat1, lon1, lat2, lon2, ell, false, out_s12, opts);
}

/// SIMD + Rayon custom-ellipsoid initial azimuth geodesic batch over `f64` slices.
pub fn geodesic_azimuth_ellipsoid_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_azi_batch(lat1, lon1, lat2, lon2, ell, false, out_azi1, opts);
}

/// Alias for [`geodesic_azimuth_ellipsoid_batch_f64`].
#[inline]
pub fn geodesic_azimuth_ellipsoid_batch(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    geodesic_azimuth_ellipsoid_batch_f64(lat1, lon1, lat2, lon2, ell, out_azi1, opts);
}

/// SIMD + Rayon custom-ellipsoid initial azimuth geodesic batch widening `f32` inputs in-register.
pub fn geodesic_azimuth_ellipsoid_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_azi_batch(lat1, lon1, lat2, lon2, ell, false, out_azi1, opts);
}

/// SIMD + Rayon custom-ellipsoid direct geodesic batch over `f64` slices.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_direct_ellipsoid_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    azi1: &[f64],
    s12: &[f64],
    ell: &GeodesicEllipsoid,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_batch(
        lat1, lon1, azi1, s12, ell, false, out_lat2, out_lon2, out_azi2, opts,
    );
}

/// Alias for [`geodesic_direct_ellipsoid_batch_f64`].
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn geodesic_direct_ellipsoid_batch(
    lat1: &[f64],
    lon1: &[f64],
    azi1: &[f64],
    s12: &[f64],
    ell: &GeodesicEllipsoid,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    geodesic_direct_ellipsoid_batch_f64(
        lat1, lon1, azi1, s12, ell, out_lat2, out_lon2, out_azi2, opts,
    );
}

/// SIMD + Rayon custom-ellipsoid direct geodesic batch widening `f32` inputs in-register.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_direct_ellipsoid_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    azi1: &[f32],
    s12: &[f32],
    ell: &GeodesicEllipsoid,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_batch(
        lat1, lon1, azi1, s12, ell, false, out_lat2, out_lon2, out_azi2, opts,
    );
}

// ---------------------------------------------------------------------------
// Public Broadcast-Hoisted 1 -> K & K -> 1 APIs (WGS84 & Custom Ellipsoid)
// ---------------------------------------------------------------------------

/// Broadcast-hoisted `1 -> K` WGS84 inverse (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_1tok_f64(
    lat1: f64,
    lon1: f64,
    lat2: &[f64],
    lon2: &[f64],
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(
        lat1,
        lon1,
        true,
        lat2,
        lon2,
        &WGS84_GEOD,
        true,
        out_azi1,
        out_azi2,
        out_s12,
        opts,
    );
}

/// Broadcast-hoisted `1 -> K` WGS84 inverse (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_1tok_f32(
    lat1: f64,
    lon1: f64,
    lat2: &[f32],
    lon2: &[f32],
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(
        lat1,
        lon1,
        true,
        lat2,
        lon2,
        &WGS84_GEOD,
        true,
        out_azi1,
        out_azi2,
        out_s12,
        opts,
    );
}

/// Broadcast-hoisted `1 -> K` WGS84 distance (`f64`).
pub fn geodesic_distance_1tok_f64(
    lat1: f64,
    lon1: f64,
    lat2: &[f64],
    lon2: &[f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(
        lat1,
        lon1,
        true,
        lat2,
        lon2,
        &WGS84_GEOD,
        true,
        out_s12,
        opts,
    );
}

/// Broadcast-hoisted `1 -> K` WGS84 distance (`f32`).
pub fn geodesic_distance_1tok_f32(
    lat1: f64,
    lon1: f64,
    lat2: &[f32],
    lon2: &[f32],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(
        lat1,
        lon1,
        true,
        lat2,
        lon2,
        &WGS84_GEOD,
        true,
        out_s12,
        opts,
    );
}

/// Broadcast-hoisted `1 -> K` WGS84 azimuth (`f64`).
pub fn geodesic_azimuth_1tok_f64(
    lat1: f64,
    lon1: f64,
    lat2: &[f64],
    lon2: &[f64],
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(
        lat1,
        lon1,
        true,
        lat2,
        lon2,
        &WGS84_GEOD,
        true,
        out_azi1,
        opts,
    );
}

/// Broadcast-hoisted `1 -> K` WGS84 azimuth (`f32`).
pub fn geodesic_azimuth_1tok_f32(
    lat1: f64,
    lon1: f64,
    lat2: &[f32],
    lon2: &[f32],
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(
        lat1,
        lon1,
        true,
        lat2,
        lon2,
        &WGS84_GEOD,
        true,
        out_azi1,
        opts,
    );
}

/// Broadcast-hoisted `K -> 1` WGS84 inverse (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_kto1_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: f64,
    lon2: f64,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(
        lat2,
        lon2,
        false,
        lat1,
        lon1,
        &WGS84_GEOD,
        true,
        out_azi1,
        out_azi2,
        out_s12,
        opts,
    );
}

/// Broadcast-hoisted `K -> 1` WGS84 inverse (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_kto1_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: f64,
    lon2: f64,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(
        lat2,
        lon2,
        false,
        lat1,
        lon1,
        &WGS84_GEOD,
        true,
        out_azi1,
        out_azi2,
        out_s12,
        opts,
    );
}

/// Broadcast-hoisted `K -> 1` WGS84 distance (`f64`).
pub fn geodesic_distance_kto1_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: f64,
    lon2: f64,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(
        lat2,
        lon2,
        false,
        lat1,
        lon1,
        &WGS84_GEOD,
        true,
        out_s12,
        opts,
    );
}

/// Broadcast-hoisted `K -> 1` WGS84 distance (`f32`).
pub fn geodesic_distance_kto1_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: f64,
    lon2: f64,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(
        lat2,
        lon2,
        false,
        lat1,
        lon1,
        &WGS84_GEOD,
        true,
        out_s12,
        opts,
    );
}

/// Broadcast-hoisted `K -> 1` WGS84 azimuth (`f64`).
pub fn geodesic_azimuth_kto1_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: f64,
    lon2: f64,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(
        lat2,
        lon2,
        false,
        lat1,
        lon1,
        &WGS84_GEOD,
        true,
        out_azi1,
        opts,
    );
}

/// Broadcast-hoisted `K -> 1` WGS84 azimuth (`f32`).
pub fn geodesic_azimuth_kto1_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: f64,
    lon2: f64,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(
        lat2,
        lon2,
        false,
        lat1,
        lon1,
        &WGS84_GEOD,
        true,
        out_azi1,
        opts,
    );
}

/// Broadcast-hoisted `1 -> K` WGS84 direct (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_direct_1tok_f64(
    lat1: f64,
    lon1: f64,
    azi1: &[f64],
    s12: &[f64],
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_1tok(
        lat1,
        lon1,
        azi1,
        s12,
        &WGS84_GEOD,
        true,
        out_lat2,
        out_lon2,
        out_azi2,
        opts,
    );
}

/// Broadcast-hoisted `1 -> K` WGS84 direct (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_direct_1tok_f32(
    lat1: f64,
    lon1: f64,
    azi1: &[f32],
    s12: &[f32],
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_1tok(
        lat1,
        lon1,
        azi1,
        s12,
        &WGS84_GEOD,
        true,
        out_lat2,
        out_lon2,
        out_azi2,
        opts,
    );
}

/// Broadcast-hoisted `1 -> K` custom-ellipsoid inverse (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_1tok_ellipsoid_f64(
    lat1: f64,
    lon1: f64,
    lat2: &[f64],
    lon2: &[f64],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(
        lat1, lon1, true, lat2, lon2, ell, false, out_azi1, out_azi2, out_s12, opts,
    );
}

/// Broadcast-hoisted `1 -> K` custom-ellipsoid inverse (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_1tok_ellipsoid_f32(
    lat1: f64,
    lon1: f64,
    lat2: &[f32],
    lon2: &[f32],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(
        lat1, lon1, true, lat2, lon2, ell, false, out_azi1, out_azi2, out_s12, opts,
    );
}

/// Broadcast-hoisted `1 -> K` custom-ellipsoid distance (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_distance_1tok_ellipsoid_f64(
    lat1: f64,
    lon1: f64,
    lat2: &[f64],
    lon2: &[f64],
    ell: &GeodesicEllipsoid,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(lat1, lon1, true, lat2, lon2, ell, false, out_s12, opts);
}

/// Broadcast-hoisted `1 -> K` custom-ellipsoid distance (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_distance_1tok_ellipsoid_f32(
    lat1: f64,
    lon1: f64,
    lat2: &[f32],
    lon2: &[f32],
    ell: &GeodesicEllipsoid,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(lat1, lon1, true, lat2, lon2, ell, false, out_s12, opts);
}

/// Broadcast-hoisted `1 -> K` custom-ellipsoid azimuth (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_azimuth_1tok_ellipsoid_f64(
    lat1: f64,
    lon1: f64,
    lat2: &[f64],
    lon2: &[f64],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(lat1, lon1, true, lat2, lon2, ell, false, out_azi1, opts);
}

/// Broadcast-hoisted `1 -> K` custom-ellipsoid azimuth (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_azimuth_1tok_ellipsoid_f32(
    lat1: f64,
    lon1: f64,
    lat2: &[f32],
    lon2: &[f32],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(lat1, lon1, true, lat2, lon2, ell, false, out_azi1, opts);
}

/// Broadcast-hoisted `K -> 1` custom-ellipsoid inverse (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_kto1_ellipsoid_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: f64,
    lon2: f64,
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(
        lat2, lon2, false, lat1, lon1, ell, false, out_azi1, out_azi2, out_s12, opts,
    );
}

/// Broadcast-hoisted `K -> 1` custom-ellipsoid inverse (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_kto1_ellipsoid_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: f64,
    lon2: f64,
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(
        lat2, lon2, false, lat1, lon1, ell, false, out_azi1, out_azi2, out_s12, opts,
    );
}

/// Broadcast-hoisted `K -> 1` custom-ellipsoid distance (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_distance_kto1_ellipsoid_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: f64,
    lon2: f64,
    ell: &GeodesicEllipsoid,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(lat2, lon2, false, lat1, lon1, ell, false, out_s12, opts);
}

/// Broadcast-hoisted `K -> 1` custom-ellipsoid distance (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_distance_kto1_ellipsoid_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: f64,
    lon2: f64,
    ell: &GeodesicEllipsoid,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(lat2, lon2, false, lat1, lon1, ell, false, out_s12, opts);
}

/// Broadcast-hoisted `K -> 1` custom-ellipsoid azimuth (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_azimuth_kto1_ellipsoid_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: f64,
    lon2: f64,
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(lat2, lon2, false, lat1, lon1, ell, false, out_azi1, opts);
}

/// Broadcast-hoisted `K -> 1` custom-ellipsoid azimuth (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_azimuth_kto1_ellipsoid_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: f64,
    lon2: f64,
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(lat2, lon2, false, lat1, lon1, ell, false, out_azi1, opts);
}

/// Broadcast-hoisted `1 -> K` custom-ellipsoid direct (`f64`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_direct_1tok_ellipsoid_f64(
    lat1: f64,
    lon1: f64,
    azi1: &[f64],
    s12: &[f64],
    ell: &GeodesicEllipsoid,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_1tok(
        lat1, lon1, azi1, s12, ell, false, out_lat2, out_lon2, out_azi2, opts,
    );
}

/// Broadcast-hoisted `1 -> K` custom-ellipsoid direct (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_direct_1tok_ellipsoid_f32(
    lat1: f64,
    lon1: f64,
    azi1: &[f32],
    s12: &[f32],
    ell: &GeodesicEllipsoid,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    out_azi2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_1tok(
        lat1, lon1, azi1, s12, ell, false, out_lat2, out_lon2, out_azi2, opts,
    );
}

// ---------------------------------------------------------------------------
// Public Differential Inverse Batch APIs (`f64`, WGS84 & Custom Ellipsoid)
// ---------------------------------------------------------------------------

/// Rayon-parallelized full differential inverse geodesic batch on an arbitrary
/// [`GeodesicEllipsoid`].
///
/// Writes `(azi1, azi2, s12, a12, m12, big_m12, big_m21, big_s12)` per element with `0-ULP`
/// `1T == MT == scalar` determinism.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_full_ellipsoid_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    out_a12: &mut [f64],
    out_m12: &mut [f64],
    out_big_m12: &mut [f64],
    out_big_m21: &mut [f64],
    out_big_s12: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(out_azi1.len())
        .min(out_azi2.len())
        .min(out_s12.len())
        .min(out_a12.len())
        .min(out_m12.len())
        .min(out_big_m12.len())
        .min(out_big_m21.len())
        .min(out_big_s12.len());
    if n == 0 {
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            (
                out_azi1[..n].par_chunks_mut(tile),
                out_azi2[..n].par_chunks_mut(tile),
                out_s12[..n].par_chunks_mut(tile),
                out_a12[..n].par_chunks_mut(tile),
            )
                .into_par_iter()
                .zip(
                    (
                        out_m12[..n].par_chunks_mut(tile),
                        out_big_m12[..n].par_chunks_mut(tile),
                        out_big_m21[..n].par_chunks_mut(tile),
                        out_big_s12[..n].par_chunks_mut(tile),
                    )
                        .into_par_iter(),
                )
                .enumerate()
                .for_each(
                    |(c, ((az1_b, az2_b, s_b, a12_b), (m12_b, bm12_b, bm21_b, bs12_b)))| {
                        let base = c * tile;
                        if let Some(series) = &ell.inverse {
                            let pairs = Elementwise {
                                lat1,
                                lon1,
                                lat2,
                                lon2,
                                lo: base,
                            };
                            let n = s_b.len();
                            let out = Results::all([
                                az1_b, az2_b, s_b, a12_b, m12_b, bm12_b, bm21_b, bs12_b,
                            ]);
                            return solve_list::<_, MODE_ALL>(pairs, n, ell, series, out);
                        }
                        for k in 0..s_b.len() {
                            let idx = base + k;
                            let (a1, a2, s, a12, m12, bm12, bm21, bs12) =
                                geodesic_inverse_full_ellipsoid_scalar(
                                    lat1[idx], lon1[idx], lat2[idx], lon2[idx], ell,
                                );
                            az1_b[k] = a1;
                            az2_b[k] = a2;
                            s_b[k] = s;
                            a12_b[k] = a12;
                            m12_b[k] = m12;
                            bm12_b[k] = bm12;
                            bm21_b[k] = bm21;
                            bs12_b[k] = bs12;
                        }
                    },
                );
            return;
        }
        let _ = (is_par, nt);
        if let Some(series) = &ell.inverse {
            let pairs = Elementwise {
                lat1,
                lon1,
                lat2,
                lon2,
                lo: 0,
            };
            let out = Results::all([
                &mut out_azi1[..n],
                &mut out_azi2[..n],
                &mut out_s12[..n],
                &mut out_a12[..n],
                &mut out_m12[..n],
                &mut out_big_m12[..n],
                &mut out_big_m21[..n],
                &mut out_big_s12[..n],
            ]);
            return solve_list::<_, MODE_ALL>(pairs, n, ell, series, out);
        }
        for i in 0..n {
            let (a1, a2, s, a12, m12, bm12, bm21, bs12) =
                geodesic_inverse_full_ellipsoid_scalar(lat1[i], lon1[i], lat2[i], lon2[i], ell);
            out_azi1[i] = a1;
            out_azi2[i] = a2;
            out_s12[i] = s;
            out_a12[i] = a12;
            out_m12[i] = m12;
            out_big_m12[i] = bm12;
            out_big_m21[i] = bm21;
            out_big_s12[i] = bs12;
        }
    });
}

/// Rayon-parallelized full differential inverse geodesic batch on WGS84.
///
/// Writes `(azi1, azi2, s12, a12, m12, big_m12, big_m21, big_s12)` per element with `0-ULP`
/// `1T == MT == scalar` determinism.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_full_wgs84_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    out_a12: &mut [f64],
    out_m12: &mut [f64],
    out_big_m12: &mut [f64],
    out_big_m21: &mut [f64],
    out_big_s12: &mut [f64],
    opts: ExecOpts,
) {
    geodesic_inverse_full_ellipsoid_f64(
        lat1,
        lon1,
        lat2,
        lon2,
        &WGS84_GEOD,
        out_azi1,
        out_azi2,
        out_s12,
        out_a12,
        out_m12,
        out_big_m12,
        out_big_m21,
        out_big_s12,
        opts,
    );
}

// ---------------------------------------------------------------------------
// Results with Slopes (`f64`, Ellipsoids with `inverse`)
// ---------------------------------------------------------------------------

fn run_slopes<const MODE: u8, const N: usize>(
    points: [&[f64]; 4],
    ell: &GeodesicEllipsoid,
    out: [&mut [f64]; N],
    opts: ExecOpts,
    results: impl for<'a> Fn([&'a mut [f64]; N]) -> Results<'a> + Sync,
) {
    let Some(series) = &ell.inverse else {
        return;
    };
    let [lat1, lon1, lat2, lon2] = points;
    for_tiles(common(points, &out), out, opts, |lo, out| {
        let count = out[0].len();
        let pairs = Elementwise {
            lat1,
            lon1,
            lat2,
            lon2,
            lo,
        };
        solve_list::<_, MODE>(pairs, count, ell, series, results(out));
    });
}

/// Lengths of geodesics, and their slopes per degree of `lat1`, `lat2`, and `lon2`.
///
/// The points come as `lat1`, `lon1`, `lat2`, and `lon2` in degrees. The slope for `lon1` is the
/// opposite of that for `lon2`. Slopes that do not exist, for coincident points, are zero. The
/// function does nothing for ellipsoids without [`GeodesicEllipsoid::has_slopes`].
pub fn geodesic_distance_slopes_f64(
    points: [&[f64]; 4],
    ell: &GeodesicEllipsoid,
    out: [&mut [f64]; 4],
    opts: ExecOpts,
) {
    run_slopes::<MODE_DIST_SLOPES, 4>(points, ell, out, opts, |[s12, a, b, c]| {
        let mut slopes = [(); SLOPES].map(|()| &mut [][..]);
        [slopes[0], slopes[1], slopes[2]] = [a, b, c];
        Results::with_slopes([&mut [], &mut [], s12], slopes)
    });
}

/// Azimuths at both points and lengths of geodesics, and the slopes of the length, of the first, and
/// of the second azimuth, as in [`geodesic_distance_slopes_f64`].
pub fn geodesic_inverse_slopes_f64(
    points: [&[f64]; 4],
    ell: &GeodesicEllipsoid,
    out: [&mut [f64]; 3 + SLOPES],
    opts: ExecOpts,
) {
    run_slopes::<MODE_SLOPES, { 3 + SLOPES }>(points, ell, out, opts, |out| {
        let [azi1, azi2, s12, a, b, c, d, e, f, g, h, i] = out;
        Results::with_slopes([azi1, azi2, s12], [a, b, c, d, e, f, g, h, i])
    });
}

// ---------------------------------------------------------------------------
// Comprehensive Verification Suite
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{println, vec, vec::Vec};

    use super::*;
    use crate::geodesic::inverse_samples::List;
    use crate::geodesic::scalar::{geodesic_direct_scalar, geodesic_inverse_scalar};
    use crate::simd::{CpuIsa, dispatch_isa, host_supports};

    fn angle_err_deg(a: f64, b: f64) -> f64 {
        let mut d = (a - b).abs();
        if d > 180.0 {
            d = 360.0 - d;
        }
        d
    }

    struct StratifiedDataset {
        la1: Vec<f64>,
        lo1: Vec<f64>,
        la2: Vec<f64>,
        lo2: Vec<f64>,
        azi: Vec<f64>,
        s12: Vec<f64>,
    }

    fn build_stratified_dataset(n: usize) -> StratifiedDataset {
        let mut la1 = Vec::with_capacity(n);
        let mut lo1 = Vec::with_capacity(n);
        let mut la2 = Vec::with_capacity(n);
        let mut lo2 = Vec::with_capacity(n);
        let mut azi = Vec::with_capacity(n);
        let mut s12 = Vec::with_capacity(n);

        // Deterministic xorshift64* PRNG for reproducible stratified global + tactical coverage
        let mut st: u64 = 0xD801_C0DE_5EED_2026;
        let mut next_u01 = || -> f64 {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            ((st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };

        for i in 0..n {
            let stratum = i % 10;
            let (p_la1, p_lo1, p_la2, p_lo2, p_az, p_s) = match stratum {
                // Global oblique pairs across all 8 octants (|lat1| < |lat2| and |lat1| > |lat2|)
                0..=3 => (
                    next_u01() * 178.0 - 89.0,
                    next_u01() * 360.0 - 180.0,
                    next_u01() * 178.0 - 89.0,
                    next_u01() * 360.0 - 180.0,
                    next_u01() * 360.0,
                    1.0 + next_u01() * 20_000_000.0,
                ),
                // Tactical short legs (10 m to 10 km, small dlon)
                4 => {
                    let b_la = next_u01() * 170.0 - 85.0;
                    let b_lo = next_u01() * 360.0 - 180.0;
                    let d_la = (next_u01() - 0.5) * 0.1;
                    let d_lo = (next_u01() - 0.5) * 0.1;
                    (
                        b_la,
                        b_lo,
                        b_la + d_la,
                        b_lo + d_lo,
                        next_u01() * 360.0,
                        10.0 + next_u01() * 10_000.0,
                    )
                }
                // High latitudes (80 to 89.49 deg)
                5 => {
                    let s1 = if next_u01() < 0.5 { -1.0 } else { 1.0 };
                    let s2 = if next_u01() < 0.5 { -1.0 } else { 1.0 };
                    (
                        s1 * (80.0 + next_u01() * 9.45),
                        next_u01() * 360.0 - 180.0,
                        s2 * (80.0 + next_u01() * 9.45),
                        next_u01() * 360.0 - 180.0,
                        next_u01() * 360.0,
                        -5_000_000.0 + next_u01() * 10_000_000.0,
                    )
                }
                // [0, 360) NOAA / ERA5 longitude grid + antimeridian crossings
                6 => (
                    next_u01() * 170.0 - 85.0,
                    next_u01() * 360.0,
                    next_u01() * 170.0 - 85.0,
                    next_u01() * 360.0,
                    -360.0 + next_u01() * 720.0,
                    next_u01() * 80_000_000.0,
                ),
                // Equal latitudes (lat1 == lat2 or lat1 == -lat2)
                7 => {
                    let b_la = next_u01() * 170.0 - 85.0;
                    let sign = if next_u01() < 0.5 { 1.0 } else { -1.0 };
                    (
                        b_la,
                        next_u01() * 360.0 - 180.0,
                        sign * b_la,
                        next_u01() * 360.0 - 180.0,
                        next_u01() * 360.0,
                        next_u01() * 15_000_000.0,
                    )
                }
                // Near-antipodal (Astroid + boundary regime)
                8 => {
                    let b_la = next_u01() * 160.0 - 80.0;
                    let b_lo = next_u01() * 360.0 - 180.0;
                    (
                        b_la,
                        b_lo,
                        -b_la + (next_u01() - 0.5) * 4.0,
                        b_lo + 180.0 + (next_u01() - 0.5) * 4.0,
                        next_u01() * 360.0,
                        19_000_000.0 + next_u01() * 2_000_000.0,
                    )
                }
                // Near-equator & ultra-short (< 1 m)
                _ => {
                    let b_la = (next_u01() - 0.5) * 0.02;
                    let b_lo = next_u01() * 360.0 - 180.0;
                    (
                        b_la,
                        b_lo,
                        b_la + (next_u01() - 0.5) * 1e-5,
                        b_lo + (next_u01() - 0.5) * 1e-5,
                        next_u01() * 360.0,
                        next_u01() * 1.0,
                    )
                }
            };
            la1.push(p_la1);
            lo1.push(p_lo1);
            la2.push(p_la2);
            lo2.push(p_lo2);
            azi.push(p_az);
            s12.push(p_s);
        }

        // Inject pathological edge cases mixed across SIMD lanes (indices 0..24)
        let edges: [(f64, f64, f64, f64, f64, f64); 20] = [
            (90.0, 0.0, 45.0, 10.0, 180.0, 5_000_000.0), // North pole
            (-90.0, 0.0, 90.0, 0.0, 0.0, 20_003_931.458), // Pole to pole
            (0.0, 0.0, 0.0, 179.5, 90.0, 19_980_000.0),  // Equatorial near-antipodal
            (0.0, 0.0, 0.0, 180.0, 90.0, 20_000_000.0),  // Exact equatorial antipode
            (37.7749, -122.4194, 37.7749, -122.4194, 0.0, 0.0), // Coincident + s12=0
            (45.0, 10.0, 45.0, 10.0 + 1e-9, 90.0, 1e-4), // Sub-millimeter
            (10.0, 0.0, 50.0, 0.0, 0.0, 4_400_000.0),    // Exact meridian (|lat1|<|lat2|)
            (10.0, 0.0, 50.0, 180.0, 0.0, 13_300_000.0), // Meridian over North Pole
            (95.0, 0.0, 10.0, 10.0, 45.0, 1000.0),       // Invalid |lat1| > 90
            (10.0, f64::NAN, 20.0, 30.0, 45.0, 1000.0),  // NaN lon1
            (10.0, 20.0, 30.0, 40.0, f64::INFINITY, 1000.0), // Inf azi1
            (10.0, 20.0, 30.0, 40.0, 45.0, f64::NAN),    // NaN s12
            (-179.999, 179.999, 179.999, -179.999, 270.0, 1e9), // Huge s12 + invalid lat
            (30.0, -179.99, 30.01, 179.99, 90.0, 2.5e8), // Antimeridian + s12 > 1e8
            (1e-160, 0.0, 1e-160, 10.0, 90.0, 1000.0),   // Subnormal-squared lat1 + azi=90
            (45.0, 1000.0, 46.0, -2000.0, 1000.0, 500_000.0), // Out-of-360 wrap
            (0.0, 0.0, 0.0, 90.0, 90.0, 10_018_754.17),  // Pure equator
            (-40.0, 175.0, 40.0, -5.0, 315.0, 20_000_000.0), // Exact antipode
            (89.95, 0.0, -89.95, 179.9, 180.0, 1000.0),  // Near-pole
            (12.34, 250.5, 56.78, 355.25, 35.0, 4_500_000.0), // [0, 360) grid
        ];
        for (k, &(a, b, c, d, e, f)) in edges.iter().enumerate() {
            if k < n {
                la1[k] = a;
                lo1[k] = b;
                la2[k] = c;
                lo2[k] = d;
                azi[k] = e;
                s12[k] = f;
            }
        }
        StratifiedDataset {
            la1,
            lo1,
            la2,
            lo2,
            azi,
            s12,
        }
    }

    #[test]
    fn wgs84_simd_parity_1t_mt_and_modes() {
        let n = 4099; // prime / non-multiple of 8 to stress padded tail & Rayon tiles
        let StratifiedDataset {
            la1,
            lo1,
            la2,
            lo2,
            azi: azi_in,
            s12: s_in,
        } = build_stratified_dataset(n);

        let mut a1_1t = vec![0.0; n];
        let mut a2_1t = vec![0.0; n];
        let mut s_1t = vec![0.0; n];
        let mut a1_mt = vec![0.0; n];
        let mut a2_mt = vec![0.0; n];
        let mut s_mt = vec![0.0; n];
        let mut d_only = vec![0.0; n];
        let mut az_only = vec![0.0; n];

        geodesic_inverse_batch_f64(
            &la1,
            &lo1,
            &la2,
            &lo2,
            &mut a1_1t,
            &mut a2_1t,
            &mut s_1t,
            ExecOpts::SERIAL,
        );
        geodesic_inverse_batch_f64(
            &la1,
            &lo1,
            &la2,
            &lo2,
            &mut a1_mt,
            &mut a2_mt,
            &mut s_mt,
            ExecOpts::default(),
        );
        geodesic_distance_batch_f64(&la1, &lo1, &la2, &lo2, &mut d_only, ExecOpts::default());
        geodesic_azimuth_batch_f64(&la1, &lo1, &la2, &lo2, &mut az_only, ExecOpts::default());

        let mut max_s_err = 0.0_f64;
        let mut max_a1_err = 0.0_f64;
        let mut max_a2_err = 0.0_f64;
        for i in 0..n {
            // 0-ULP 1T == MT determinism
            assert_eq!(a1_1t[i].to_bits(), a1_mt[i].to_bits(), "a1 1T!=MT at {i}");
            assert_eq!(a2_1t[i].to_bits(), a2_mt[i].to_bits(), "a2 1T!=MT at {i}");
            assert_eq!(s_1t[i].to_bits(), s_mt[i].to_bits(), "s12 1T!=MT at {i}");
            // 0-ULP mode consistency
            assert_eq!(d_only[i].to_bits(), s_1t[i].to_bits(), "dist!=inv at {i}");
            assert_eq!(az_only[i].to_bits(), a1_1t[i].to_bits(), "azi!=inv at {i}");

            let (sc_a1, sc_a2, sc_s) = geodesic_inverse_scalar(la1[i], lo1[i], la2[i], lo2[i]);
            if sc_s.is_nan() {
                assert!(s_1t[i].is_nan() && a1_1t[i].is_nan() && a2_1t[i].is_nan());
            } else {
                let s_err = (s_1t[i] - sc_s).abs();
                let a1_err = angle_err_deg(a1_1t[i], sc_a1);
                let a2_err = angle_err_deg(a2_1t[i], sc_a2);
                max_s_err = max_s_err.max(s_err);
                max_a1_err = max_a1_err.max(a1_err);
                max_a2_err = max_a2_err.max(a2_err);
                assert!(
                    s_err < 1.0e-8,
                    "inv s12 err {s_err} m at {i} ({}, {}) -> ({}, {}): simd={} scalar={}",
                    la1[i],
                    lo1[i],
                    la2[i],
                    lo2[i],
                    s_1t[i],
                    sc_s
                );
                assert!(
                    a1_err < 1.0e-10,
                    "inv azi1 err {a1_err} deg at {i} ({}, {}) -> ({}, {}): simd={} scalar={} (s12={} sc_s={})",
                    la1[i],
                    lo1[i],
                    la2[i],
                    lo2[i],
                    a1_1t[i],
                    sc_a1,
                    s_1t[i],
                    sc_s
                );
                assert!(
                    a2_err < 1.0e-10,
                    "inv azi2 err {a2_err} deg at {i}: simd={} scalar={}",
                    a2_1t[i],
                    sc_a2
                );
            }
        }
        assert!(max_s_err < 1.0e-8, "max inv s12 err = {max_s_err} m");
        assert!(max_a1_err < 1.0e-10, "max inv azi1 err = {max_a1_err} deg");
        assert!(max_a2_err < 1.0e-10, "max inv azi2 err = {max_a2_err} deg");

        // Direct parity + 1T == MT determinism
        let mut dla_1t = vec![0.0; n];
        let mut dlo_1t = vec![0.0; n];
        let mut daz_1t = vec![0.0; n];
        let mut dla_mt = vec![0.0; n];
        let mut dlo_mt = vec![0.0; n];
        let mut daz_mt = vec![0.0; n];

        geodesic_direct_batch_f64(
            &la1,
            &lo1,
            &azi_in,
            &s_in,
            &mut dla_1t,
            &mut dlo_1t,
            &mut daz_1t,
            ExecOpts::SERIAL,
        );
        geodesic_direct_batch_f64(
            &la1,
            &lo1,
            &azi_in,
            &s_in,
            &mut dla_mt,
            &mut dlo_mt,
            &mut daz_mt,
            ExecOpts::default(),
        );

        let mut max_pos_err_m = 0.0_f64;
        for i in 0..n {
            assert_eq!(
                dla_1t[i].to_bits(),
                dla_mt[i].to_bits(),
                "dir lat 1T!=MT at {i}"
            );
            assert_eq!(
                dlo_1t[i].to_bits(),
                dlo_mt[i].to_bits(),
                "dir lon 1T!=MT at {i}"
            );
            assert_eq!(
                daz_1t[i].to_bits(),
                daz_mt[i].to_bits(),
                "dir azi 1T!=MT at {i}"
            );

            let (sc_la, sc_lo, sc_az) = geodesic_direct_scalar(la1[i], lo1[i], azi_in[i], s_in[i]);
            if sc_la.is_nan() {
                assert!(dla_1t[i].is_nan() && dlo_1t[i].is_nan() && daz_1t[i].is_nan());
            } else {
                // Measure Euclidean surface position error in meters via scalar inverse
                let (_, _, pos_err) = geodesic_inverse_scalar(dla_1t[i], dlo_1t[i], sc_la, sc_lo);
                max_pos_err_m = max_pos_err_m.max(pos_err);
                assert!(
                    pos_err < 1.0e-8,
                    "dir pos err {pos_err} m at {i} ({}, {}, {}, {}): simd=({},{},{}) sc=({},{},{})",
                    la1[i],
                    lo1[i],
                    azi_in[i],
                    s_in[i],
                    dla_1t[i],
                    dlo_1t[i],
                    daz_1t[i],
                    sc_la,
                    sc_lo,
                    sc_az
                );
                let az_err = angle_err_deg(daz_1t[i], sc_az);
                assert!(
                    az_err < 1.0e-10,
                    "dir azi2 err {az_err} deg at {i}: simd={} scalar={}",
                    daz_1t[i],
                    sc_az
                );
            }
        }
        assert!(
            max_pos_err_m < 1.0e-8,
            "max dir pos err = {max_pos_err_m} m"
        );
    }

    /// The kernel behind `geodesic_inverse_*_batch` on a given instruction set.
    fn inverse_on(
        isa: CpuIsa,
        ell: &GeodesicEllipsoid,
        [lat1, lon1, lat2, lon2]: [&[f64]; 4],
        [azi1, azi2, s12]: [&mut [f64]; 3],
    ) {
        let n = lat1.len();
        if let Some(series) = &ell.inverse {
            let pairs = Elementwise {
                lat1,
                lon1,
                lat2,
                lon2,
                lo: 0,
            };
            let out = Results::new([azi1, azi2, s12]);
            return dispatch_isa(
                isa,
                List::<_, MODE_BOTH> {
                    pairs,
                    n,
                    ell,
                    series,
                    out,
                },
            );
        }
        dispatch_isa(
            isa,
            InvBatchKernel::<[f64], ELL_CUSTOM, MODE_BOTH> {
                lat1,
                lon1,
                lat2,
                lon2,
                ell,
                params: &GeodSimdParams::from_geod(ell),
                lo: 0,
                hi: n,
                out_azi1: Some(azi1),
                out_azi2: Some(azi2),
                out_s12: Some(s12),
            },
        );
    }

    /// The same for the kernel behind `geodesic_inverse_1tok_*`.
    fn hoisted_inverse_on(
        isa: CpuIsa,
        ell: &GeodesicEllipsoid,
        [lat, lon]: [f64; 2],
        [lats, lons]: [&[f64]; 2],
        [azi1, azi2, s12]: [&mut [f64]; 3],
    ) {
        let n = lats.len();
        if let Some(series) = &ell.inverse {
            let pairs = OneToMany {
                fixed: single_point(lat, lon, series),
                fixed_is_start: true,
                lats,
                lons,
                lo: 0,
            };
            let out = Results::new([azi1, azi2, s12]);
            return dispatch_isa(
                isa,
                List::<_, MODE_BOTH> {
                    pairs,
                    n,
                    ell,
                    series,
                    out,
                },
            );
        }
        let fixed = dispatch_isa(isa, PrecompVertexKernel { lat, lon, ell });
        dispatch_isa(
            isa,
            HoistedInvKernel::<[f64], ELL_CUSTOM, MODE_BOTH> {
                fixed: &fixed,
                fixed_is_start: true,
                lats,
                lons,
                ell,
                params: &GeodSimdParams::from_geod(ell),
                lo: 0,
                hi: n,
                out_azi1: Some(azi1),
                out_azi2: Some(azi2),
                out_s12: Some(s12),
            },
        );
    }

    #[test]
    fn cross_isa_zero_ulp_determinism() {
        // Test every tail length N = 1..=17 plus prime length N = 131 across all host ISAs
        // for inverse, direct, hoisted inverse, and hoisted direct (0-ULP cross-ISA!).
        let max_n = 131;
        let StratifiedDataset {
            la1,
            lo1,
            la2,
            lo2,
            azi: azi_in,
            s12: s_in,
        } = build_stratified_dataset(max_n);
        let params = GeodSimdParams::WGS84;

        let mut isas = vec![CpuIsa::Scalar];
        if host_supports(CpuIsa::Avx2Fma) {
            isas.push(CpuIsa::Avx2Fma);
        }
        if host_supports(CpuIsa::Avx512) {
            isas.push(CpuIsa::Avx512);
        }
        if host_supports(CpuIsa::Neon) {
            isas.push(CpuIsa::Neon);
        }

        let lengths: [usize; 18] = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 131,
        ];
        // Without iteration, and with Karney's method
        let ellipsoids = [
            WGS84_GEOD,
            GeodesicEllipsoid::new(6_378_137.0, 1.0 / 200.0).unwrap(),
        ];
        for (ell, &n) in ellipsoids
            .iter()
            .flat_map(|ell| lengths.iter().map(move |n| (ell, n)))
        {
            let mut ref_a1 = vec![0.0; n];
            let mut ref_a2 = vec![0.0; n];
            let mut ref_s = vec![0.0; n];
            let mut ref_dla = vec![0.0; n];
            let mut ref_dlo = vec![0.0; n];
            let mut ref_daz = vec![0.0; n];
            let mut ref_ha1 = vec![0.0; n];
            let mut ref_ha2 = vec![0.0; n];
            let mut ref_hs = vec![0.0; n];
            let mut ref_hdla = vec![0.0; n];
            let mut ref_hdlo = vec![0.0; n];
            let mut ref_hdaz = vec![0.0; n];

            for (idx_isa, &isa) in isas.iter().enumerate() {
                let mut a1 = vec![0.0; n];
                let mut a2 = vec![0.0; n];
                let mut s = vec![0.0; n];
                let mut dla = vec![0.0; n];
                let mut dlo = vec![0.0; n];
                let mut daz = vec![0.0; n];
                let mut ha1 = vec![0.0; n];
                let mut ha2 = vec![0.0; n];
                let mut hs = vec![0.0; n];
                let mut hdla = vec![0.0; n];
                let mut hdlo = vec![0.0; n];
                let mut hdaz = vec![0.0; n];

                let start = dispatch_isa(
                    isa,
                    PrecompDirectStartKernel {
                        lat1: 51.5074,
                        lon1: -0.1278,
                        ell: &WGS84_GEOD,
                        is_wgs84: true,
                    },
                );

                inverse_on(
                    isa,
                    ell,
                    [&la1[..n], &lo1[..n], &la2[..n], &lo2[..n]],
                    [&mut a1, &mut a2, &mut s],
                );
                dispatch_isa(
                    isa,
                    DirBatchKernel::<[f64], ELL_WGS84> {
                        lat1: &la1[..n],
                        lon1: &lo1[..n],
                        azi1: &azi_in[..n],
                        s12: &s_in[..n],
                        ell: &WGS84_GEOD,
                        params: &params,
                        lo: 0,
                        hi: n,
                        out_lat2: &mut dla,
                        out_lon2: &mut dlo,
                        out_azi2: &mut daz,
                    },
                );
                hoisted_inverse_on(
                    isa,
                    ell,
                    [37.7749, -122.4194],
                    [&la2[..n], &lo2[..n]],
                    [&mut ha1, &mut ha2, &mut hs],
                );
                dispatch_isa(
                    isa,
                    Dir1ToKKernel::<[f64], ELL_WGS84> {
                        start: &start,
                        azi1: &azi_in[..n],
                        s12: &s_in[..n],
                        ell: &WGS84_GEOD,
                        params: &params,
                        lo: 0,
                        hi: n,
                        out_lat2: &mut hdla,
                        out_lon2: &mut hdlo,
                        out_azi2: &mut hdaz,
                    },
                );

                if idx_isa == 0 {
                    ref_a1 = a1;
                    ref_a2 = a2;
                    ref_s = s;
                    ref_dla = dla;
                    ref_dlo = dlo;
                    ref_daz = daz;
                    ref_ha1 = ha1;
                    ref_ha2 = ha2;
                    ref_hs = hs;
                    ref_hdla = hdla;
                    ref_hdlo = hdlo;
                    ref_hdaz = hdaz;
                } else {
                    for i in 0..n {
                        assert_eq!(
                            a1[i].to_bits(),
                            ref_a1[i].to_bits(),
                            "cross-ISA azi1 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            a2[i].to_bits(),
                            ref_a2[i].to_bits(),
                            "cross-ISA azi2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            s[i].to_bits(),
                            ref_s[i].to_bits(),
                            "cross-ISA s12 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            dla[i].to_bits(),
                            ref_dla[i].to_bits(),
                            "cross-ISA dir lat2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            dlo[i].to_bits(),
                            ref_dlo[i].to_bits(),
                            "cross-ISA dir lon2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            daz[i].to_bits(),
                            ref_daz[i].to_bits(),
                            "cross-ISA dir azi2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            ha1[i].to_bits(),
                            ref_ha1[i].to_bits(),
                            "cross-ISA hoisted azi1 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            ha2[i].to_bits(),
                            ref_ha2[i].to_bits(),
                            "cross-ISA hoisted azi2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            hs[i].to_bits(),
                            ref_hs[i].to_bits(),
                            "cross-ISA hoisted s12 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            hdla[i].to_bits(),
                            ref_hdla[i].to_bits(),
                            "cross-ISA 1tok lat2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            hdlo[i].to_bits(),
                            ref_hdlo[i].to_bits(),
                            "cross-ISA 1tok lon2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            hdaz[i].to_bits(),
                            ref_hdaz[i].to_bits(),
                            "cross-ISA 1tok azi2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                    }
                }
            }
        }

        // Verify 0-ULP 1T == MT determinism on n = 2049 (exercises a 1-element final Rayon chunk!).
        let m = 2049;
        let ds = build_stratified_dataset(m);
        let mut a1_1t = vec![0.0; m];
        let mut a2_1t = vec![0.0; m];
        let mut s_1t = vec![0.0; m];
        let mut a1_mt = vec![0.0; m];
        let mut a2_mt = vec![0.0; m];
        let mut s_mt = vec![0.0; m];
        geodesic_inverse_batch_f64(
            &ds.la1,
            &ds.lo1,
            &ds.la2,
            &ds.lo2,
            &mut a1_1t,
            &mut a2_1t,
            &mut s_1t,
            ExecOpts::SERIAL,
        );
        geodesic_inverse_batch_f64(
            &ds.la1,
            &ds.lo1,
            &ds.la2,
            &ds.lo2,
            &mut a1_mt,
            &mut a2_mt,
            &mut s_mt,
            ExecOpts {
                parallel: true,
                parallel_threshold: 16,
                threads: None,
            },
        );
        for i in 0..m {
            assert_eq!(a1_1t[i].to_bits(), a1_mt[i].to_bits(), "inv 1T!=MT at {i}");
            assert_eq!(a2_1t[i].to_bits(), a2_mt[i].to_bits(), "inv 1T!=MT at {i}");
            assert_eq!(s_1t[i].to_bits(), s_mt[i].to_bits(), "inv 1T!=MT at {i}");
        }
    }

    #[test]
    fn custom_ellipsoids_sphere_oblate_prolate_and_f32_and_hoisted() {
        let n = 259;
        let StratifiedDataset {
            la1,
            lo1,
            la2,
            lo2,
            azi: azi_in,
            s12: s_in,
        } = build_stratified_dataset(n);

        let ellipsoids = [
            GeodesicEllipsoid::new(6_371_000.0, 0.0).unwrap(), // exact sphere
            GeodesicEllipsoid::new(6_378_137.0, 0.01).unwrap(), // max oblate
            GeodesicEllipsoid::new(6_378_137.0, -0.01).unwrap(), // max prolate
            GeodesicEllipsoid::new(3_396_190.0, 1.0 / 169.8944472236118).unwrap(), // Mars
        ];

        for ell in &ellipsoids {
            let mut a1 = vec![0.0; n];
            let mut a2 = vec![0.0; n];
            let mut s = vec![0.0; n];
            let mut dla = vec![0.0; n];
            let mut dlo = vec![0.0; n];
            let mut daz = vec![0.0; n];

            geodesic_inverse_ellipsoid_batch_f64(
                &la1,
                &lo1,
                &la2,
                &lo2,
                ell,
                &mut a1,
                &mut a2,
                &mut s,
                ExecOpts::default(),
            );
            geodesic_direct_ellipsoid_batch_f64(
                &la1,
                &lo1,
                &azi_in,
                &s_in,
                ell,
                &mut dla,
                &mut dlo,
                &mut daz,
                ExecOpts::default(),
            );

            for i in 0..n {
                let (sc_a1, sc_a2, sc_s) =
                    geodesic_inverse_ellipsoid_scalar(la1[i], lo1[i], la2[i], lo2[i], ell);
                if sc_s.is_nan() {
                    assert!(s[i].is_nan());
                } else {
                    let err = (s[i] - sc_s).abs();
                    assert!(
                        err < 1.5e-8,
                        "ell(f={}) inv s12 err {err} m at {i}: {} vs {}",
                        ell.f,
                        s[i],
                        sc_s
                    );
                    let a1_e = angle_err_deg(a1[i], sc_a1);
                    let a2_e = angle_err_deg(a2[i], sc_a2);
                    assert!(
                        a1_e < 1e-10,
                        "ell(f={}) inv a1 err {a1_e} deg at {i} ({}, {}) -> ({}, {}): simd={} sc={} (s={} sc_s={})",
                        ell.f,
                        la1[i],
                        lo1[i],
                        la2[i],
                        lo2[i],
                        a1[i],
                        sc_a1,
                        s[i],
                        sc_s
                    );
                    assert!(
                        a2_e < 1e-10,
                        "ell(f={}) inv a2 err {a2_e} deg at {i} ({}, {}) -> ({}, {}): simd={} sc={}",
                        ell.f,
                        la1[i],
                        lo1[i],
                        la2[i],
                        lo2[i],
                        a2[i],
                        sc_a2
                    );
                }

                let (sc_la, sc_lo, sc_az) =
                    geodesic_direct_ellipsoid_scalar(la1[i], lo1[i], azi_in[i], s_in[i], ell);
                if sc_la.is_nan() {
                    assert!(dla[i].is_nan());
                } else {
                    let (_, _, pos_err) =
                        geodesic_inverse_ellipsoid_scalar(dla[i], dlo[i], sc_la, sc_lo, ell);
                    assert!(
                        pos_err < 1.5e-8,
                        "ell(f={}) dir pos err {pos_err} m at {i}",
                        ell.f
                    );
                    assert!(angle_err_deg(daz[i], sc_az) < 1e-10);
                }
            }
        }

        // f32 widening parity vs widened f64
        let la1_f32: Vec<f32> = la1.iter().map(|&v| v as f32).collect();
        let lo1_f32: Vec<f32> = lo1.iter().map(|&v| v as f32).collect();
        let la2_f32: Vec<f32> = la2.iter().map(|&v| v as f32).collect();
        let lo2_f32: Vec<f32> = lo2.iter().map(|&v| v as f32).collect();
        let la1_w: Vec<f64> = la1_f32.iter().map(|&v| f64::from(v)).collect();
        let lo1_w: Vec<f64> = lo1_f32.iter().map(|&v| f64::from(v)).collect();
        let la2_w: Vec<f64> = la2_f32.iter().map(|&v| f64::from(v)).collect();
        let lo2_w: Vec<f64> = lo2_f32.iter().map(|&v| f64::from(v)).collect();

        let mut s_f32 = vec![0.0; n];
        let mut s_w = vec![0.0; n];
        geodesic_distance_batch_f32(
            &la1_f32,
            &lo1_f32,
            &la2_f32,
            &lo2_f32,
            &mut s_f32,
            ExecOpts::SERIAL,
        );
        geodesic_distance_batch_f64(&la1_w, &lo1_w, &la2_w, &lo2_w, &mut s_w, ExecOpts::SERIAL);
        for i in 0..n {
            assert_eq!(
                s_f32[i].to_bits(),
                s_w[i].to_bits(),
                "f32 widening mismatch at {i}"
            );
        }

        // Broadcast-hoisted 1 -> K, K -> 1, and direct 1 -> K parity + invalid fixed vertex
        let mut h_a1 = vec![0.0; n];
        let mut h_a2 = vec![0.0; n];
        let mut h_s = vec![0.0; n];
        let mut h_d = vec![0.0; n];
        let mut h_az = vec![0.0; n];
        geodesic_inverse_1tok_f64(
            37.7749,
            -122.4194,
            &la2,
            &lo2,
            &mut h_a1,
            &mut h_a2,
            &mut h_s,
            ExecOpts::default(),
        );
        geodesic_distance_1tok_f64(
            37.7749,
            -122.4194,
            &la2,
            &lo2,
            &mut h_d,
            ExecOpts::default(),
        );
        geodesic_azimuth_1tok_f64(
            37.7749,
            -122.4194,
            &la2,
            &lo2,
            &mut h_az,
            ExecOpts::default(),
        );
        for i in 0..n {
            assert_eq!(h_d[i].to_bits(), h_s[i].to_bits());
            assert_eq!(h_az[i].to_bits(), h_a1[i].to_bits());
            let (sc_a1, sc_a2, sc_s) = geodesic_inverse_scalar(37.7749, -122.4194, la2[i], lo2[i]);
            if sc_s.is_nan() {
                assert!(h_s[i].is_nan());
            } else {
                assert!((h_s[i] - sc_s).abs() < 1e-8);
                assert!(angle_err_deg(h_a1[i], sc_a1) < 1e-10);
                assert!(angle_err_deg(h_a2[i], sc_a2) < 1e-10);
            }
        }

        // K -> 1 parity
        geodesic_inverse_kto1_f64(
            &la1,
            &lo1,
            -33.8688,
            151.2093,
            &mut h_a1,
            &mut h_a2,
            &mut h_s,
            ExecOpts::default(),
        );
        for i in 0..n {
            let (sc_a1, sc_a2, sc_s) = geodesic_inverse_scalar(la1[i], lo1[i], -33.8688, 151.2093);
            if sc_s.is_nan() {
                assert!(h_s[i].is_nan());
            } else {
                assert!((h_s[i] - sc_s).abs() < 1e-8);
                assert!(angle_err_deg(h_a1[i], sc_a1) < 1e-10);
                assert!(angle_err_deg(h_a2[i], sc_a2) < 1e-10);
            }
        }

        // Direct 1 -> K parity
        let mut h_la2 = vec![0.0; n];
        let mut h_lo2 = vec![0.0; n];
        let mut h_az2 = vec![0.0; n];
        geodesic_direct_1tok_f64(
            51.5074,
            -0.1278,
            &azi_in,
            &s_in,
            &mut h_la2,
            &mut h_lo2,
            &mut h_az2,
            ExecOpts::default(),
        );
        for i in 0..n {
            let (sc_la, sc_lo, sc_az) =
                geodesic_direct_scalar(51.5074, -0.1278, azi_in[i], s_in[i]);
            if sc_la.is_nan() {
                assert!(h_la2[i].is_nan());
            } else {
                let (_, _, pos_err) = geodesic_inverse_scalar(h_la2[i], h_lo2[i], sc_la, sc_lo);
                assert!(pos_err < 1e-8);
                assert!(angle_err_deg(h_az2[i], sc_az) < 1e-10);
            }
        }

        // Empty slices & invalid hoisted fixed vertex -> all NaN
        geodesic_distance_batch_f64(&[], &[], &[], &[], &mut [], ExecOpts::default());
        geodesic_direct_batch_f64(
            &[],
            &[],
            &[],
            &[],
            &mut [],
            &mut [],
            &mut [],
            ExecOpts::default(),
        );
        let mut nan_out = vec![0.0; 16];
        geodesic_distance_1tok_f64(
            95.0,
            0.0,
            &la2[..16],
            &lo2[..16],
            &mut nan_out,
            ExecOpts::default(),
        );
        assert!(nan_out.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn wgs84_simd_stress_and_throughput() {
        let n = if cfg!(debug_assertions) {
            1_024
        } else {
            65_536
        };
        let StratifiedDataset {
            la1,
            lo1,
            la2,
            lo2,
            azi,
            s12,
        } = build_stratified_dataset(n);

        // Verify stratified parity on all n pairs
        let mut a1 = vec![0.0; n];
        let mut a2 = vec![0.0; n];
        let mut s = vec![0.0; n];
        let mut d_la = vec![0.0; n];
        let mut d_lo = vec![0.0; n];
        let mut d_az = vec![0.0; n];

        geodesic_inverse_batch_f64(
            &la1,
            &lo1,
            &la2,
            &lo2,
            &mut a1,
            &mut a2,
            &mut s,
            ExecOpts::default(),
        );
        geodesic_direct_batch_f64(
            &la1,
            &lo1,
            &azi,
            &s12,
            &mut d_la,
            &mut d_lo,
            &mut d_az,
            ExecOpts::default(),
        );

        let mut max_inv_m = 0.0_f64;
        let mut max_inv_deg = 0.0_f64;
        let mut max_dir_m = 0.0_f64;
        for i in 0..n {
            let (sc_a1, sc_a2, sc_s) = geodesic_inverse_scalar(la1[i], lo1[i], la2[i], lo2[i]);
            if sc_s.is_nan() {
                assert!(s[i].is_nan());
            } else {
                max_inv_m = max_inv_m.max((s[i] - sc_s).abs());
                max_inv_deg = max_inv_deg
                    .max(angle_err_deg(a1[i], sc_a1))
                    .max(angle_err_deg(a2[i], sc_a2));
            }
            let (sc_la, sc_lo, _) = geodesic_direct_scalar(la1[i], lo1[i], azi[i], s12[i]);
            if sc_la.is_nan() {
                assert!(d_la[i].is_nan());
            } else {
                let (_, _, pe) = geodesic_inverse_scalar(d_la[i], d_lo[i], sc_la, sc_lo);
                max_dir_m = max_dir_m.max(pe);
            }
        }
        assert!(max_inv_m < 1.5e-8, "stress max inv s12 err = {max_inv_m} m");
        assert!(
            max_inv_deg < 1.0e-9,
            "stress max inv azi err = {max_inv_deg} deg"
        );
        assert!(max_dir_m < 1.5e-8, "stress max dir pos err = {max_dir_m} m");

        // Clean global workload for throughput reporting (same distribution as pyproj bench)
        let mut st: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_u01 = || -> f64 {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            ((st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        let b_la1: Vec<f64> = (0..n).map(|_| next_u01() * 170.0 - 85.0).collect();
        let b_lo1: Vec<f64> = (0..n).map(|_| next_u01() * 360.0 - 180.0).collect();
        let b_la2: Vec<f64> = (0..n).map(|_| next_u01() * 170.0 - 85.0).collect();
        let b_lo2: Vec<f64> = (0..n).map(|_| next_u01() * 360.0 - 180.0).collect();
        let b_az: Vec<f64> = (0..n).map(|_| next_u01() * 360.0).collect();
        let b_s: Vec<f64> = (0..n).map(|_| 1000.0 + next_u01() * 15_000_000.0).collect();

        let reps = if cfg!(debug_assertions) { 1 } else { 5 };
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            geodesic_inverse_batch_f64(
                &b_la1,
                &b_lo1,
                &b_la2,
                &b_lo2,
                &mut a1,
                &mut a2,
                &mut s,
                ExecOpts::SERIAL,
            );
        }
        let inv_1t = t0.elapsed().as_nanos() as f64 / (reps * n) as f64;

        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            geodesic_inverse_batch_f64(
                &b_la1,
                &b_lo1,
                &b_la2,
                &b_lo2,
                &mut a1,
                &mut a2,
                &mut s,
                ExecOpts::default(),
            );
        }
        let inv_mt = t0.elapsed().as_nanos() as f64 / (reps * n) as f64;

        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            geodesic_distance_batch_f64(&b_la1, &b_lo1, &b_la2, &b_lo2, &mut s, ExecOpts::SERIAL);
        }
        let dist_1t = t0.elapsed().as_nanos() as f64 / (reps * n) as f64;

        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            geodesic_direct_batch_f64(
                &b_la1,
                &b_lo1,
                &b_az,
                &b_s,
                &mut d_la,
                &mut d_lo,
                &mut d_az,
                ExecOpts::SERIAL,
            );
        }
        let dir_1t = t0.elapsed().as_nanos() as f64 / (reps * n) as f64;

        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            geodesic_direct_batch_f64(
                &b_la1,
                &b_lo1,
                &b_az,
                &b_s,
                &mut d_la,
                &mut d_lo,
                &mut d_az,
                ExecOpts::default(),
            );
        }
        let dir_mt = t0.elapsed().as_nanos() as f64 / (reps * n) as f64;

        let sphere = GeodesicEllipsoid::new(6_371_000.0, 0.0).unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            geodesic_inverse_ellipsoid_batch_f64(
                &b_la1,
                &b_lo1,
                &b_la2,
                &b_lo2,
                &sphere,
                &mut a1,
                &mut a2,
                &mut s,
                ExecOpts::SERIAL,
            );
        }
        let sph_inv_1t = t0.elapsed().as_nanos() as f64 / (reps * n) as f64;

        println!(
            "[geod_simd isa={} n={n}] max_err: inv={:.2} nanometers / {:.2e} deg, dir={:.2} nanometers | \
             inv_1t={inv_1t:.1} ns inv_mt={inv_mt:.1} ns dist_1t={dist_1t:.1} ns | \
             dir_1t={dir_1t:.1} ns dir_mt={dir_mt:.1} ns | sph_inv_1t={sph_inv_1t:.1} ns",
            crate::simd::active_isa().as_str(),
            max_inv_m * 1e9,
            max_inv_deg,
            max_dir_m * 1e9,
        );

        // Regression checks (#209): sub-kilometer short leg, s12 == 0.0, and tiny n < 8 == scalar!
        let short_la1 = [37.24209377; 16];
        let short_lo1 = [-91.59115434; 16];
        let short_la2 = [37.24209612; 16];
        let short_lo2 = [-91.59116567; 16];
        let mut s_a1 = [0.0; 16];
        let mut s_a2 = [0.0; 16];
        let mut s_d = [0.0; 16];
        geodesic_inverse_batch_f64(
            &short_la1,
            &short_lo1,
            &short_la2,
            &short_lo2,
            &mut s_a1,
            &mut s_a2,
            &mut s_d,
            ExecOpts::SERIAL,
        );
        let (ref_a1, ref_a2, ref_d) =
            geodesic_inverse_scalar(37.24209377, -91.59115434, 37.24209612, -91.59116567);
        for k in 0..16 {
            assert_eq!(
                s_a1[k].to_bits(),
                ref_a1.to_bits(),
                "short azi1 mismatch at {k}"
            );
            assert_eq!(
                s_a2[k].to_bits(),
                ref_a2.to_bits(),
                "short azi2 mismatch at {k}"
            );
            assert_eq!(
                s_d[k].to_bits(),
                ref_d.to_bits(),
                "short s12 mismatch at {k}"
            );
        }

        // Direct s12 == 0.0 in full SIMD vector falls back to exact scalar
        let zero_s = [0.0; 16];
        let az16 = [42.5; 16];
        let mut z_la = [0.0; 16];
        let mut z_lo = [0.0; 16];
        let mut z_az = [0.0; 16];
        geodesic_direct_1tok_f64(
            37.5,
            -122.4,
            &az16,
            &zero_s,
            &mut z_la,
            &mut z_lo,
            &mut z_az,
            ExecOpts::SERIAL,
        );
        let (sc_la, sc_lo, sc_az) = geodesic_direct_scalar(37.5, -122.4, 42.5, 0.0);
        for k in 0..16 {
            assert_eq!(z_la[k].to_bits(), sc_la.to_bits());
            assert_eq!(z_lo[k].to_bits(), sc_lo.to_bits());
            assert_eq!(z_az[k].to_bits(), sc_az.to_bits());
        }

        // N == 1 matches scalar bit-for-bit; N = 2..=17 runs uniform SIMD tail matching ScalarF64 to 0 ULP
        {
            let mut ta1 = [0.0; 1];
            let mut ta2 = [0.0; 1];
            let mut ts = [0.0; 1];
            geodesic_inverse_batch_f64(
                &b_la1[..1],
                &b_lo1[..1],
                &b_la2[..1],
                &b_lo2[..1],
                &mut ta1,
                &mut ta2,
                &mut ts,
                ExecOpts::SERIAL,
            );
            let (ra1, ra2, rd) = geodesic_inverse_scalar(b_la1[0], b_lo1[0], b_la2[0], b_lo2[0]);
            assert_eq!(ta1[0].to_bits(), ra1.to_bits());
            assert_eq!(ta2[0].to_bits(), ra2.to_bits());
            assert_eq!(ts[0].to_bits(), rd.to_bits());
        }
        for tiny_n in 2usize..=17 {
            let mut ta1 = vec![0.0; tiny_n];
            let mut ta2 = vec![0.0; tiny_n];
            let mut ts = vec![0.0; tiny_n];
            let mut sa1 = vec![0.0; tiny_n];
            let mut sa2 = vec![0.0; tiny_n];
            let mut ss = vec![0.0; tiny_n];
            geodesic_inverse_batch_f64(
                &b_la1[..tiny_n],
                &b_lo1[..tiny_n],
                &b_la2[..tiny_n],
                &b_lo2[..tiny_n],
                &mut ta1,
                &mut ta2,
                &mut ts,
                ExecOpts::SERIAL,
            );
            inverse_on(
                CpuIsa::Scalar,
                &WGS84_GEOD,
                [
                    &b_la1[..tiny_n],
                    &b_lo1[..tiny_n],
                    &b_la2[..tiny_n],
                    &b_lo2[..tiny_n],
                ],
                [&mut sa1, &mut sa2, &mut ss],
            );
            for k in 0..tiny_n {
                assert_eq!(ta1[k].to_bits(), sa1[k].to_bits());
                assert_eq!(ta2[k].to_bits(), sa2[k].to_bits());
                assert_eq!(ts[k].to_bits(), ss[k].to_bits());
                let (ra1, ra2, rd) =
                    geodesic_inverse_scalar(b_la1[k], b_lo1[k], b_la2[k], b_lo2[k]);
                assert_eq!(ts[k].to_bits(), rd.to_bits());
                assert_eq!(ta1[k].to_bits(), ra1.to_bits());
                assert_eq!(ta2[k].to_bits(), ra2.to_bits());
            }
        }
    }

    #[test]
    fn geodesic_inverse_full_batch_1t_mt_scalar_exact() {
        let n = 1029;
        let ds = build_stratified_dataset(n);
        let par_opts = ExecOpts {
            parallel: true,
            parallel_threshold: 16,
            threads: None,
        };

        let mut a1_1t = vec![0.0; n];
        let mut a2_1t = vec![0.0; n];
        let mut s_1t = vec![0.0; n];
        let mut a12_1t = vec![0.0; n];
        let mut m12_1t = vec![0.0; n];
        let mut bm12_1t = vec![0.0; n];
        let mut bm21_1t = vec![0.0; n];
        let mut bs12_1t = vec![0.0; n];

        let mut a1_mt = vec![0.0; n];
        let mut a2_mt = vec![0.0; n];
        let mut s_mt = vec![0.0; n];
        let mut a12_mt = vec![0.0; n];
        let mut m12_mt = vec![0.0; n];
        let mut bm12_mt = vec![0.0; n];
        let mut bm21_mt = vec![0.0; n];
        let mut bs12_mt = vec![0.0; n];

        geodesic_inverse_full_wgs84_f64(
            &ds.la1,
            &ds.lo1,
            &ds.la2,
            &ds.lo2,
            &mut a1_1t,
            &mut a2_1t,
            &mut s_1t,
            &mut a12_1t,
            &mut m12_1t,
            &mut bm12_1t,
            &mut bm21_1t,
            &mut bs12_1t,
            ExecOpts::SERIAL,
        );
        geodesic_inverse_full_wgs84_f64(
            &ds.la1,
            &ds.lo1,
            &ds.la2,
            &ds.lo2,
            &mut a1_mt,
            &mut a2_mt,
            &mut s_mt,
            &mut a12_mt,
            &mut m12_mt,
            &mut bm12_mt,
            &mut bm21_mt,
            &mut bs12_mt,
            par_opts,
        );
        for i in 0..n {
            let (ra1, ra2, rs, ra12, rm12, rbm12, rbm21, rbs12) =
                geodesic_inverse_full_ellipsoid_scalar(
                    ds.la1[i],
                    ds.lo1[i],
                    ds.la2[i],
                    ds.lo2[i],
                    &WGS84_GEOD,
                );
            assert_eq!(a1_1t[i].to_bits(), ra1.to_bits());
            assert_eq!(a2_1t[i].to_bits(), ra2.to_bits());
            assert_eq!(s_1t[i].to_bits(), rs.to_bits());
            assert_eq!(a12_1t[i].to_bits(), ra12.to_bits());
            assert_eq!(m12_1t[i].to_bits(), rm12.to_bits());
            assert_eq!(bm12_1t[i].to_bits(), rbm12.to_bits());
            assert_eq!(bm21_1t[i].to_bits(), rbm21.to_bits());
            assert_eq!(bs12_1t[i].to_bits(), rbs12.to_bits());
            assert_eq!(a1_mt[i].to_bits(), a1_1t[i].to_bits());
            assert_eq!(a2_mt[i].to_bits(), a2_1t[i].to_bits());
            assert_eq!(s_mt[i].to_bits(), s_1t[i].to_bits());
            assert_eq!(a12_mt[i].to_bits(), a12_1t[i].to_bits());
            assert_eq!(m12_mt[i].to_bits(), m12_1t[i].to_bits());
            assert_eq!(bm12_mt[i].to_bits(), bm12_1t[i].to_bits());
            assert_eq!(bm21_mt[i].to_bits(), bm21_1t[i].to_bits());
            assert_eq!(bs12_mt[i].to_bits(), bs12_1t[i].to_bits());
        }

        // Custom ellipsoid (Mars) + empty slice safety
        let mars = GeodesicEllipsoid::new(3_396_190.0, 1.0 / 169.894_447_223_611_8).unwrap();
        geodesic_inverse_full_ellipsoid_f64(
            &ds.la1[..32],
            &ds.lo1[..32],
            &ds.la2[..32],
            &ds.lo2[..32],
            &mars,
            &mut a1_mt[..32],
            &mut a2_mt[..32],
            &mut s_mt[..32],
            &mut a12_mt[..32],
            &mut m12_mt[..32],
            &mut bm12_mt[..32],
            &mut bm21_mt[..32],
            &mut bs12_mt[..32],
            par_opts,
        );
        for i in 0..32 {
            let (ra1, ra2, rs, ra12, rm12, rbm12, rbm21, rbs12) =
                geodesic_inverse_full_ellipsoid_scalar(
                    ds.la1[i], ds.lo1[i], ds.la2[i], ds.lo2[i], &mars,
                );
            assert_eq!(a1_mt[i].to_bits(), ra1.to_bits());
            assert_eq!(a2_mt[i].to_bits(), ra2.to_bits());
            assert_eq!(s_mt[i].to_bits(), rs.to_bits());
            assert_eq!(a12_mt[i].to_bits(), ra12.to_bits());
            assert_eq!(m12_mt[i].to_bits(), rm12.to_bits());
            assert_eq!(bm12_mt[i].to_bits(), rbm12.to_bits());
            assert_eq!(bm21_mt[i].to_bits(), rbm21.to_bits());
            assert_eq!(bs12_mt[i].to_bits(), rbs12.to_bits());
        }
        geodesic_inverse_full_wgs84_f64(
            &[],
            &[],
            &[],
            &[],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            ExecOpts::default(),
        );
    }
}
