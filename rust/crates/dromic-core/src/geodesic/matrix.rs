//! SIMD-accelerated geodesic pairwise matrices (`cdist`, `pdist`) and polyline kernels
//! (`leg_lengths`, `path_length`).
//!
//! Guarantees:
//! - The solution without iteration of `geodesic::inverse_samples` for `0 < f <= 1/290`, WGS84
//!   included. Latitude terms are computed once per point.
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

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{vec, vec::Vec};

#[cfg(not(any(feature = "std", feature = "alloc")))]
use crate::geodesic::batch::{
    geodesic_azimuth_1tok_ellipsoid_f64, geodesic_azimuth_1tok_f64,
    geodesic_distance_1tok_ellipsoid_f32, geodesic_distance_1tok_ellipsoid_f64,
    geodesic_distance_1tok_f32, geodesic_distance_1tok_f64, geodesic_inverse_1tok_ellipsoid_f64,
    geodesic_inverse_1tok_f64,
};
use crate::geodesic::batch::{
    geodesic_distance_batch_f32, geodesic_distance_batch_f64,
    geodesic_distance_ellipsoid_batch_f32, geodesic_distance_ellipsoid_batch_f64,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::geodesic::inverse_samples::{Buffers, InverseSeries, Pairs, Point, Results, solve};
use crate::geodesic::scalar::{GeodesicEllipsoid, WGS84_GEOD};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::geodesic::scalar::{
    geodesic_azimuth_ellipsoid_scalar, geodesic_distance_ellipsoid_scalar,
    geodesic_inverse_ellipsoid_scalar,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::geodesic::simd::{
    ELL_CUSTOM, ELL_EARTH, ELL_SPHERE, GeodSimdParams, MODE_AZI, MODE_BOTH, MODE_DIST,
    inverse_precomp_pair_lanes_simd, wrap180_fast_simd,
};
use crate::math::canon_zero;
use crate::pool::{ExecOpts, run_with_opts};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::rhumb::batch::FloatSlice;
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::simd::math::{norm2_simd, sincosd_lat_simd};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::simd::{SimdF64, SimdKernel, dispatch};
use crate::table::mirror_upper_to_lower;

/// Fixed L1-resident block size (multiple of 8) for deterministic `0-ULP` `1T == MT` `path_length`.
const PATH_BLOCK: usize = 2048;

#[cfg(any(test, not(any(feature = "std", feature = "alloc"))))]
#[inline(always)]
fn vertex_valid(lat: f64, lon: f64) -> bool {
    lat.abs() <= 90.0 && lon.is_finite()
}

/// Internal trait dispatching `f64` and `f32` slices to SIMD geodesic distance batch kernels.
trait GeodDistSlice: Sync {
    fn len_slice(&self) -> usize;
    #[cfg(not(any(feature = "std", feature = "alloc")))]
    fn get_f64(&self, idx: usize) -> f64;
    #[cfg(not(any(feature = "std", feature = "alloc")))]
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
    #[cfg(not(any(feature = "std", feature = "alloc")))]
    #[inline(always)]
    fn get_f64(&self, idx: usize) -> f64 {
        self[idx]
    }
    #[cfg(not(any(feature = "std", feature = "alloc")))]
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
    #[cfg(not(any(feature = "std", feature = "alloc")))]
    #[inline(always)]
    fn get_f64(&self, idx: usize) -> f64 {
        f64::from(self[idx])
    }
    #[cfg(not(any(feature = "std", feature = "alloc")))]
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

// ---------------------------------------------------------------------------
// Precomputed SoA Geodesic Vertex Cache (`GeodSoaVertices`) + SIMD Row Kernels
// ---------------------------------------------------------------------------

#[cfg(any(feature = "std", feature = "alloc"))]
#[inline(always)]
fn all_lanes_mask<S: SimdF64>() -> u32 {
    if S::LANES >= 32 {
        u32::MAX
    } else {
        (1u32 << S::LANES) - 1
    }
}

/// Structure-of-Arrays precomputed geodesic vertex cache eliminating `O(M * K)` redundant
/// latitude trigonometry, `norm2`, `dn`, and longitude wrapping in `cdist`, `pdist`, and
/// 2-D `(M, 1) x (1, K)` broadcasting.
///
/// For [`ELL_EARTH`], `sbet`, `cbet` and `dn` hold `s`, `c` and `r` of a [`Point`].
#[cfg(any(feature = "std", feature = "alloc"))]
pub(crate) struct GeodSoaVertices {
    pub len: usize,
    pub lat: Vec<f64>,
    pub lon: Vec<f64>,
    pub lon_w: Vec<f64>,
    pub sbet: Vec<f64>,
    pub cbet: Vec<f64>,
    pub dn: Vec<f64>,
    pub fast_f64: Vec<f64>,
    pub valid: Vec<u8>,
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct PrecompGeodSoaKernel<'a, T: FloatSlice + ?Sized, const ELL_KIND: u8> {
    lats: &'a T,
    lons: &'a T,
    ell: &'a GeodesicEllipsoid,
    lo: usize,
    hi: usize,
    out_lat: &'a mut [f64],
    out_lon: &'a mut [f64],
    out_lon_w: &'a mut [f64],
    out_sbet: &'a mut [f64],
    out_cbet: &'a mut [f64],
    out_dn: &'a mut [f64],
    out_fast: &'a mut [f64],
    out_valid: &'a mut [u8],
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: FloatSlice + ?Sized, const ELL_KIND: u8> SimdKernel
    for PrecompGeodSoaKernel<'_, T, ELL_KIND>
{
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        if ELL_KIND == ELL_EARTH {
            return self.run_earth::<S>();
        }
        let len = self.hi - self.lo;
        let lanes = S::LANES;
        let zero = S::splat(0.0);
        let one = S::splat(1.0);
        let f1_v = S::splat(self.ell.f1);
        let ep2_v = S::splat(self.ell.ep2);

        let vec_end = (len / 8) * 8;
        let mut off = 0;
        while off < vec_end {
            let idx = self.lo + off;
            let la = self.lats.load_simd::<S>(idx);
            let lo_v = self.lons.load_simd::<S>(idx);
            la.store_unaligned(&mut self.out_lat[off..]);
            lo_v.store_unaligned(&mut self.out_lon[off..]);

            let valid_m = S::mask_and(la.abs().cmp_le(S::splat(90.0)), lo_v.is_finite());
            let fast_m = S::mask_and(
                la.abs().cmp_le(S::splat(89.5)),
                lo_v.abs().cmp_le(S::splat(360.0)),
            );
            let vbits = S::bitmask(valid_m);
            for k in 0..lanes {
                self.out_valid[off + k] = u8::from((vbits & (1u32 << k)) != 0);
            }
            S::select(fast_m, one, zero).store_unaligned(&mut self.out_fast[off..]);

            let la_s = S::select(fast_m, la, S::splat(10.0));
            let lo_s = S::select(fast_m, lo_v, zero);
            let lw = wrap180_fast_simd(lo_s);
            let (sp, cp) = sincosd_lat_simd(la_s);
            let (sb, cb, dn) = if ELL_KIND == ELL_SPHERE {
                (sp, cp, one)
            } else {
                let (sb_v, cb_v) = norm2_simd(sp.mul(f1_v), cp);
                let dn_v = sb_v.mul(sb_v).fma(ep2_v, one).sqrt();
                (sb_v, cb_v, dn_v)
            };
            lw.store_unaligned(&mut self.out_lon_w[off..]);
            sb.store_unaligned(&mut self.out_sbet[off..]);
            cb.store_unaligned(&mut self.out_cbet[off..]);
            dn.store_unaligned(&mut self.out_dn[off..]);
            off += lanes;
        }

        let rem = len - vec_end;
        if rem > 0 {
            let mut b_la = [10.0_f64; 8];
            let mut b_lo = [0.0_f64; 8];
            for j in 0..rem {
                let idx = self.lo + vec_end + j;
                let la = self.lats.get_f64(idx);
                let lo_v = self.lons.get_f64(idx);
                self.out_lat[vec_end + j] = la;
                self.out_lon[vec_end + j] = lo_v;
                let ok_v = la.abs() <= 90.0 && lo_v.is_finite();
                let ok_f = la.abs() <= 89.5 && lo_v.abs() <= 360.0;
                self.out_valid[vec_end + j] = u8::from(ok_v);
                self.out_fast[vec_end + j] = if ok_f { 1.0 } else { 0.0 };
                if ok_f {
                    b_la[j] = la;
                    b_lo[j] = lo_v;
                }
            }
            let mut t_lw = [0.0_f64; 8];
            let mut t_sb = [0.0_f64; 8];
            let mut t_cb = [1.0_f64; 8];
            let mut t_dn = [1.0_f64; 8];
            let mut t_off = 0;
            while t_off < 8 {
                let la = S::load_unaligned(&b_la[t_off..]);
                let lo_v = S::load_unaligned(&b_lo[t_off..]);
                let lw = wrap180_fast_simd(lo_v);
                let (sp, cp) = sincosd_lat_simd(la);
                let (sb, cb, dn) = if ELL_KIND == ELL_SPHERE {
                    (sp, cp, one)
                } else {
                    let (sb_v, cb_v) = norm2_simd(sp.mul(f1_v), cp);
                    let dn_v = sb_v.mul(sb_v).fma(ep2_v, one).sqrt();
                    (sb_v, cb_v, dn_v)
                };
                lw.store_unaligned(&mut t_lw[t_off..]);
                sb.store_unaligned(&mut t_sb[t_off..]);
                cb.store_unaligned(&mut t_cb[t_off..]);
                dn.store_unaligned(&mut t_dn[t_off..]);
                t_off += lanes;
            }
            self.out_lon_w[vec_end..vec_end + rem].copy_from_slice(&t_lw[..rem]);
            self.out_sbet[vec_end..vec_end + rem].copy_from_slice(&t_sb[..rem]);
            self.out_cbet[vec_end..vec_end + rem].copy_from_slice(&t_cb[..rem]);
            self.out_dn[vec_end..vec_end + rem].copy_from_slice(&t_dn[..rem]);
        }
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: FloatSlice + ?Sized, const ELL_KIND: u8> PrecompGeodSoaKernel<'_, T, ELL_KIND> {
    /// The points of `geodesic::inverse_samples`.
    #[inline(always)]
    fn run_earth<S: SimdF64>(self) {
        let Some(series) = &self.ell.inverse else {
            return;
        };
        let len = self.hi - self.lo;
        let mut at = 0;
        while at < len {
            let count = (len - at).min(8);
            let (mut lat, mut lon) = ([0.0; 8], [0.0; 8]);
            for j in 0..count {
                lat[j] = self.lats.get_f64(self.lo + at + j);
                lon[j] = self.lons.get_f64(self.lo + at + j);
                self.out_valid[at + j] = u8::from(lat[j].abs() <= 90.0 && lon[j].is_finite());
            }
            let mut out = [[0.0; 8]; 3];
            let mut k = 0;
            while k < 8 {
                let p = Point::new(
                    S::load_unaligned(&lat[k..]),
                    S::load_unaligned(&lon[k..]),
                    series,
                );
                p.s.store_unaligned(&mut out[0][k..]);
                p.c.store_unaligned(&mut out[1][k..]);
                p.excess.store_unaligned(&mut out[2][k..]);
                k += S::LANES;
            }
            let end = at + count;
            self.out_lat[at..end].copy_from_slice(&lat[..count]);
            self.out_lon[at..end].copy_from_slice(&lon[..count]);
            self.out_sbet[at..end].copy_from_slice(&out[0][..count]);
            self.out_cbet[at..end].copy_from_slice(&out[1][..count]);
            self.out_dn[at..end].copy_from_slice(&out[2][..count]);
            at = end;
        }
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl GeodSoaVertices {
    pub fn build<T: FloatSlice + ?Sized>(
        lats: &T,
        lons: &T,
        ell: &GeodesicEllipsoid,
        ell_kind: u8,
        opts: ExecOpts,
    ) -> Self {
        let len = lats.len().min(lons.len());
        let mut out_lat = vec![0.0_f64; len];
        let mut out_lon = vec![0.0_f64; len];
        let mut out_lon_w = vec![0.0_f64; len];
        let mut out_sbet = vec![0.0_f64; len];
        let mut out_cbet = vec![1.0_f64; len];
        let mut out_dn = vec![1.0_f64; len];
        let mut out_fast = vec![0.0_f64; len];
        let mut out_valid = vec![0u8; len];

        if len > 0 {
            let run_slice = |lo: usize,
                             hi: usize,
                             la_s: &mut [f64],
                             lo_s: &mut [f64],
                             lw_s: &mut [f64],
                             sb_s: &mut [f64],
                             cb_s: &mut [f64],
                             dn_s: &mut [f64],
                             fa_s: &mut [f64],
                             va_s: &mut [u8]| {
                match ell_kind {
                    ELL_EARTH => dispatch(PrecompGeodSoaKernel::<T, ELL_EARTH> {
                        lats,
                        lons,
                        ell,
                        lo,
                        hi,
                        out_lat: la_s,
                        out_lon: lo_s,
                        out_lon_w: lw_s,
                        out_sbet: sb_s,
                        out_cbet: cb_s,
                        out_dn: dn_s,
                        out_fast: fa_s,
                        out_valid: va_s,
                    }),
                    ELL_SPHERE => dispatch(PrecompGeodSoaKernel::<T, ELL_SPHERE> {
                        lats,
                        lons,
                        ell,
                        lo,
                        hi,
                        out_lat: la_s,
                        out_lon: lo_s,
                        out_lon_w: lw_s,
                        out_sbet: sb_s,
                        out_cbet: cb_s,
                        out_dn: dn_s,
                        out_fast: fa_s,
                        out_valid: va_s,
                    }),
                    _ => dispatch(PrecompGeodSoaKernel::<T, ELL_CUSTOM> {
                        lats,
                        lons,
                        ell,
                        lo,
                        hi,
                        out_lat: la_s,
                        out_lon: lo_s,
                        out_lon_w: lw_s,
                        out_sbet: sb_s,
                        out_cbet: cb_s,
                        out_dn: dn_s,
                        out_fast: fa_s,
                        out_valid: va_s,
                    }),
                }
            };

            let _ = opts;
            run_slice(
                0,
                len,
                &mut out_lat,
                &mut out_lon,
                &mut out_lon_w,
                &mut out_sbet,
                &mut out_cbet,
                &mut out_dn,
                &mut out_fast,
                &mut out_valid,
            );
        }

        Self {
            len,
            lat: out_lat,
            lon: out_lon,
            lon_w: out_lon_w,
            sbet: out_sbet,
            cbet: out_cbet,
            dn: out_dn,
            fast_f64: out_fast,
            valid: out_valid,
        }
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn scalar_geod_pair<const MODE: u8>(
    la1: f64,
    lo1: f64,
    la2: f64,
    lo2: f64,
    ell: &GeodesicEllipsoid,
    out_a1: &mut Option<&mut [f64]>,
    out_a2: &mut Option<&mut [f64]>,
    out_s12: &mut Option<&mut [f64]>,
    off: usize,
) {
    match MODE {
        MODE_DIST => {
            if let Some(os) = out_s12 {
                os[off] = geodesic_distance_ellipsoid_scalar(la1, lo1, la2, lo2, ell);
            }
        }
        MODE_AZI => {
            if let Some(oa1) = out_a1 {
                oa1[off] = geodesic_azimuth_ellipsoid_scalar(la1, lo1, la2, lo2, ell);
            }
        }
        _ => {
            let (a1, a2, s) = geodesic_inverse_ellipsoid_scalar(la1, lo1, la2, lo2, ell);
            if let Some(oa1) = out_a1 {
                oa1[off] = a1;
            }
            if let Some(oa2) = out_a2 {
                oa2[off] = a2;
            }
            if let Some(os) = out_s12 {
                os[off] = s;
            }
        }
    }
}

/// Pairs of a point with the points of a vertex cache for [`ELL_EARTH`], from index `lo` on.
#[cfg(any(feature = "std", feature = "alloc"))]
struct RowPairs<'a> {
    first: Point<f64>,
    others: &'a GeodSoaVertices,
    lo: usize,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl Pairs for RowPairs<'_> {
    #[inline(always)]
    fn get(&self, at: usize) -> [f64; 4] {
        let j = self.lo + at;
        let (lat, lon) = (self.others.lat[j], self.others.lon[j]);
        [self.first.lat, self.first.lon, lat, lon]
    }

    #[inline(always)]
    fn load<S: SimdF64>(&self, at: usize, _: &InverseSeries) -> [Point<S>; 2] {
        let (j, v) = (self.lo + at, self.others);
        let other = Point {
            lat: S::load_unaligned(&v.lat[j..]),
            lon: S::load_unaligned(&v.lon[j..]),
            s: S::load_unaligned(&v.sbet[j..]),
            c: S::load_unaligned(&v.cbet[j..]),
            excess: S::load_unaligned(&v.dn[j..]),
        };
        [Point::splat(&self.first), other]
    }
}

/// Evaluates one row `src[i]` against `dst[j_start..j_end]` using precomputed SoA vertices and
/// a uniform `[f64; 8]` stack-padded SIMD tail (`0-ULP` cross-ISA and `1T == MT` deterministic).
#[cfg(any(feature = "std", feature = "alloc"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_geod_soa_row_simd<S: SimdF64, const ELL_KIND: u8, const MODE: u8>(
    src: &GeodSoaVertices,
    i: usize,
    dst: &GeodSoaVertices,
    j_start: usize,
    j_end: usize,
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    mut out_a1: Option<&mut [f64]>,
    mut out_a2: Option<&mut [f64]>,
    mut out_s12: Option<&mut [f64]>,
    buffers: &mut Buffers<S>,
) {
    let count = j_end - j_start;
    if count == 0 {
        return;
    }
    if src.valid[i] == 0 {
        if let Some(ref mut oa1) = out_a1 {
            oa1[..count].fill(f64::NAN);
        }
        if let Some(ref mut oa2) = out_a2 {
            oa2[..count].fill(f64::NAN);
        }
        if let Some(ref mut os) = out_s12 {
            os[..count].fill(f64::NAN);
        }
        return;
    }
    if ELL_KIND == ELL_EARTH
        && let Some(series) = &ell.inverse
    {
        let first = Point {
            lat: src.lat[i],
            lon: src.lon[i],
            s: src.sbet[i],
            c: src.cbet[i],
            excess: src.dn[i],
        };
        let row = RowPairs {
            first,
            others: dst,
            lo: j_start,
        };
        let mut out = Results::new([
            out_a1.unwrap_or_default(),
            out_a2.unwrap_or_default(),
            out_s12.unwrap_or_default(),
        ]);
        return solve::<S, _, MODE>(&row, count, ell, series, &mut out, buffers);
    }
    let la1_sc = src.lat[i];
    let lo1_sc = src.lon[i];
    if count == 1 || src.fast_f64[i] == 0.0 {
        for off in 0..count {
            let j = j_start + off;
            scalar_geod_pair::<MODE>(
                la1_sc,
                lo1_sc,
                dst.lat[j],
                dst.lon[j],
                ell,
                &mut out_a1,
                &mut out_a2,
                &mut out_s12,
                off,
            );
        }
        return;
    }

    let lanes = S::LANES;
    let all_bits = all_lanes_mask::<S>();
    let zero = S::splat(0.0);
    let la1_v = S::splat(la1_sc);
    let lw1_v = S::splat(src.lon_w[i]);
    let sb1_v = S::splat(src.sbet[i]);
    let cb1_v = S::splat(src.cbet[i]);
    let dn1_v = S::splat(src.dn[i]);

    let vec_end = (count / 8) * 8;
    let mut off = 0;
    while off < vec_end {
        let j = j_start + off;
        let la2 = S::load_unaligned(&dst.lat[j..]);
        let lw2 = S::load_unaligned(&dst.lon_w[j..]);
        let sb2 = S::load_unaligned(&dst.sbet[j..]);
        let cb2 = S::load_unaligned(&dst.cbet[j..]);
        let dn2 = S::load_unaligned(&dst.dn[j..]);
        let ef = S::load_unaligned(&dst.fast_f64[j..]).cmp_ne(zero);

        let (a1, a2, s12, ok) = inverse_precomp_pair_lanes_simd::<S, ELL_KIND, MODE>(
            la1_v, lw1_v, sb1_v, cb1_v, dn1_v, la2, lw2, sb2, cb2, dn2, ef, params,
        );
        let bits = S::bitmask(ok);
        if bits != 0 {
            if MODE != MODE_DIST
                && let Some(ref mut oa1) = out_a1
            {
                a1.store_unaligned(&mut oa1[off..]);
            }
            if MODE == MODE_BOTH
                && let Some(ref mut oa2) = out_a2
            {
                a2.store_unaligned(&mut oa2[off..]);
            }
            if MODE != MODE_AZI
                && let Some(ref mut os) = out_s12
            {
                s12.store_unaligned(&mut os[off..]);
            }
        }
        if bits != all_bits {
            let mut miss = (!bits) & all_bits;
            while miss != 0 {
                let k = miss.trailing_zeros() as usize;
                miss &= miss - 1;
                scalar_geod_pair::<MODE>(
                    la1_sc,
                    lo1_sc,
                    dst.lat[j + k],
                    dst.lon[j + k],
                    ell,
                    &mut out_a1,
                    &mut out_a2,
                    &mut out_s12,
                    off + k,
                );
            }
        }
        off += lanes;
    }

    // Uniform `[f64; 8]` stack-padded SIMD tail for `vec_end..count` (`0-ULP` cross-ISA).
    let rem = count - vec_end;
    if rem > 0 {
        let j0 = j_start + vec_end;
        let mut b_la2 = [dst.lat[j0]; 8];
        let mut b_lw2 = [dst.lon_w[j0]; 8];
        let mut b_sb2 = [dst.sbet[j0]; 8];
        let mut b_cb2 = [dst.cbet[j0]; 8];
        let mut b_dn2 = [dst.dn[j0]; 8];
        let mut b_ef = [dst.fast_f64[j0]; 8];
        for k in 1..rem {
            let j = j0 + k;
            b_la2[k] = dst.lat[j];
            b_lw2[k] = dst.lon_w[j];
            b_sb2[k] = dst.sbet[j];
            b_cb2[k] = dst.cbet[j];
            b_dn2[k] = dst.dn[j];
            b_ef[k] = dst.fast_f64[j];
        }
        let mut t_a1 = [0.0_f64; 8];
        let mut t_a2 = [0.0_f64; 8];
        let mut t_s12 = [0.0_f64; 8];
        let mut t_ok = [false; 8];
        let mut t_off = 0;
        while t_off < 8 {
            let la2 = S::load_unaligned(&b_la2[t_off..]);
            let lw2 = S::load_unaligned(&b_lw2[t_off..]);
            let sb2 = S::load_unaligned(&b_sb2[t_off..]);
            let cb2 = S::load_unaligned(&b_cb2[t_off..]);
            let dn2 = S::load_unaligned(&b_dn2[t_off..]);
            let ef = S::load_unaligned(&b_ef[t_off..]).cmp_ne(zero);
            let (a1, a2, s12, ok) = inverse_precomp_pair_lanes_simd::<S, ELL_KIND, MODE>(
                la1_v, lw1_v, sb1_v, cb1_v, dn1_v, la2, lw2, sb2, cb2, dn2, ef, params,
            );
            if MODE != MODE_DIST {
                a1.store_unaligned(&mut t_a1[t_off..]);
            }
            if MODE == MODE_BOTH {
                a2.store_unaligned(&mut t_a2[t_off..]);
            }
            if MODE != MODE_AZI {
                s12.store_unaligned(&mut t_s12[t_off..]);
            }
            let bits = S::bitmask(ok);
            for lane in 0..lanes {
                t_ok[t_off + lane] = (bits & (1u32 << lane)) != 0;
            }
            t_off += lanes;
        }
        for k in 0..rem {
            let idx = vec_end + k;
            if t_ok[k] {
                if MODE != MODE_DIST
                    && let Some(ref mut oa1) = out_a1
                {
                    oa1[idx] = t_a1[k];
                }
                if MODE == MODE_BOTH
                    && let Some(ref mut oa2) = out_a2
                {
                    oa2[idx] = t_a2[k];
                }
                if MODE != MODE_AZI
                    && let Some(ref mut os) = out_s12
                {
                    os[idx] = t_s12[k];
                }
            } else {
                scalar_geod_pair::<MODE>(
                    la1_sc,
                    lo1_sc,
                    dst.lat[j0 + k],
                    dst.lon[j0 + k],
                    ell,
                    &mut out_a1,
                    &mut out_a2,
                    &mut out_s12,
                    idx,
                );
            }
        }
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct GeodSoaCdistSerialKernel<'a, const ELL_KIND: u8, const MODE: u8> {
    src: &'a GeodSoaVertices,
    dst: &'a GeodSoaVertices,
    ell: &'a GeodesicEllipsoid,
    params: &'a GeodSimdParams,
    out_a1: Option<&'a mut [f64]>,
    out_a2: Option<&'a mut [f64]>,
    out_s12: Option<&'a mut [f64]>,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<const ELL_KIND: u8, const MODE: u8> SimdKernel
    for GeodSoaCdistSerialKernel<'_, ELL_KIND, MODE>
{
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(mut self) {
        let mut buffers = Buffers::<S>::new();
        let m = self.src.len;
        let k = self.dst.len;
        for i in 0..m {
            let lo = i * k;
            let hi = lo + k;
            let oa1 = self.out_a1.as_deref_mut().map(|s| &mut s[lo..hi]);
            let oa2 = self.out_a2.as_deref_mut().map(|s| &mut s[lo..hi]);
            let os = self.out_s12.as_deref_mut().map(|s| &mut s[lo..hi]);
            eval_geod_soa_row_simd::<S, ELL_KIND, MODE>(
                self.src,
                i,
                self.dst,
                0,
                k,
                self.ell,
                self.params,
                oa1,
                oa2,
                os,
                &mut buffers,
            );
        }
    }
}

#[cfg(feature = "rayon")]
struct GeodSoaRowKernel<'a, const ELL_KIND: u8, const MODE: u8> {
    src: &'a GeodSoaVertices,
    i: usize,
    dst: &'a GeodSoaVertices,
    j_start: usize,
    j_end: usize,
    ell: &'a GeodesicEllipsoid,
    params: &'a GeodSimdParams,
    out_a1: Option<&'a mut [f64]>,
    out_a2: Option<&'a mut [f64]>,
    out_s12: Option<&'a mut [f64]>,
}

#[cfg(feature = "rayon")]
impl<const ELL_KIND: u8, const MODE: u8> SimdKernel for GeodSoaRowKernel<'_, ELL_KIND, MODE> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let mut buffers = Buffers::<S>::new();
        eval_geod_soa_row_simd::<S, ELL_KIND, MODE>(
            self.src,
            self.i,
            self.dst,
            self.j_start,
            self.j_end,
            self.ell,
            self.params,
            self.out_a1,
            self.out_a2,
            self.out_s12,
            &mut buffers,
        );
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct GeodSoaPdistSquareSerialKernel<'a, const ELL_KIND: u8> {
    verts: &'a GeodSoaVertices,
    ell: &'a GeodesicEllipsoid,
    params: &'a GeodSimdParams,
    out_mat: &'a mut [f64],
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<const ELL_KIND: u8> SimdKernel for GeodSoaPdistSquareSerialKernel<'_, ELL_KIND> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let mut buffers = Buffers::<S>::new();
        let m = self.verts.len;
        for i in 0..m {
            let row = &mut self.out_mat[i * m..(i + 1) * m];
            row[i] = if self.verts.valid[i] == 0 {
                f64::NAN
            } else {
                0.0
            };
            if i + 1 < m {
                eval_geod_soa_row_simd::<S, ELL_KIND, MODE_DIST>(
                    self.verts,
                    i,
                    self.verts,
                    i + 1,
                    m,
                    self.ell,
                    self.params,
                    None,
                    None,
                    Some(&mut row[i + 1..m]),
                    &mut buffers,
                );
            }
        }
    }
}

#[cfg(feature = "rayon")]
struct GeodSoaPdistSquarePairKernel<'a, const ELL_KIND: u8> {
    verts: &'a GeodSoaVertices,
    ell: &'a GeodesicEllipsoid,
    params: &'a GeodSimdParams,
    i: usize,
    row_a: &'a mut [f64],
    j: usize,
    row_b: &'a mut [f64],
}

#[cfg(feature = "rayon")]
impl<const ELL_KIND: u8> SimdKernel for GeodSoaPdistSquarePairKernel<'_, ELL_KIND> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let mut buffers = Buffers::<S>::new();
        let m = self.verts.len;
        self.row_a[self.i] = if self.verts.valid[self.i] == 0 {
            f64::NAN
        } else {
            0.0
        };
        if self.i + 1 < m {
            eval_geod_soa_row_simd::<S, ELL_KIND, MODE_DIST>(
                self.verts,
                self.i,
                self.verts,
                self.i + 1,
                m,
                self.ell,
                self.params,
                None,
                None,
                Some(&mut self.row_a[self.i + 1..m]),
                &mut buffers,
            );
        }
        self.row_b[self.j] = if self.verts.valid[self.j] == 0 {
            f64::NAN
        } else {
            0.0
        };
        if self.j + 1 < m {
            eval_geod_soa_row_simd::<S, ELL_KIND, MODE_DIST>(
                self.verts,
                self.j,
                self.verts,
                self.j + 1,
                m,
                self.ell,
                self.params,
                None,
                None,
                Some(&mut self.row_b[self.j + 1..m]),
                &mut buffers,
            );
        }
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct GeodSoaPdistCondSerialKernel<'a, const ELL_KIND: u8> {
    verts: &'a GeodSoaVertices,
    ell: &'a GeodesicEllipsoid,
    params: &'a GeodSimdParams,
    out_cond: &'a mut [f64],
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<const ELL_KIND: u8> SimdKernel for GeodSoaPdistCondSerialKernel<'_, ELL_KIND> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let mut buffers = Buffers::<S>::new();
        let m = self.verts.len;
        let mut pos = 0;
        for i in 0..m.saturating_sub(1) {
            let row_len = m - 1 - i;
            eval_geod_soa_row_simd::<S, ELL_KIND, MODE_DIST>(
                self.verts,
                i,
                self.verts,
                i + 1,
                m,
                self.ell,
                self.params,
                None,
                None,
                Some(&mut self.out_cond[pos..pos + row_len]),
                &mut buffers,
            );
            pos += row_len;
        }
    }
}

#[cfg(feature = "rayon")]
struct GeodSoaPdistCondPairKernel<'a, const ELL_KIND: u8> {
    verts: &'a GeodSoaVertices,
    ell: &'a GeodesicEllipsoid,
    params: &'a GeodSimdParams,
    i: usize,
    row_a: &'a mut [f64],
    j: usize,
    row_b: &'a mut [f64],
}

#[cfg(feature = "rayon")]
impl<const ELL_KIND: u8> SimdKernel for GeodSoaPdistCondPairKernel<'_, ELL_KIND> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let mut buffers = Buffers::<S>::new();
        let m = self.verts.len;
        eval_geod_soa_row_simd::<S, ELL_KIND, MODE_DIST>(
            self.verts,
            self.i,
            self.verts,
            self.i + 1,
            m,
            self.ell,
            self.params,
            None,
            None,
            Some(self.row_a),
            &mut buffers,
        );
        eval_geod_soa_row_simd::<S, ELL_KIND, MODE_DIST>(
            self.verts,
            self.j,
            self.verts,
            self.j + 1,
            m,
            self.ell,
            self.params,
            None,
            None,
            Some(self.row_b),
            &mut buffers,
        );
    }
}

/// How the matrices of an ellipsoid are computed.
#[cfg(any(feature = "std", feature = "alloc"))]
fn matrix_kind(ell: &GeodesicEllipsoid) -> u8 {
    if ell.inverse.is_some() {
        ELL_EARTH
    } else if ell.is_sphere {
        ELL_SPHERE
    } else {
        ELL_CUSTOM
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[allow(clippy::too_many_arguments, unused_mut)]
fn run_cdist_soa_mode<const MODE: u8>(
    src: &GeodSoaVertices,
    dst: &GeodSoaVertices,
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    ell_kind: u8,
    mut out_a1: Option<&mut [f64]>,
    mut out_a2: Option<&mut [f64]>,
    mut out_s12: Option<&mut [f64]>,
    opts: ExecOpts,
) {
    let m = src.len;
    let k = dst.len;
    let total = m.saturating_mul(k);
    if total == 0 {
        return;
    }
    run_with_opts(total, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            match MODE {
                MODE_DIST => {
                    if let Some(os) = out_s12.as_deref_mut() {
                        os[..total].par_chunks_mut(k).enumerate().for_each(
                            |(i, row)| match ell_kind {
                                ELL_EARTH => dispatch(GeodSoaRowKernel::<ELL_EARTH, MODE_DIST> {
                                    src,
                                    i,
                                    dst,
                                    j_start: 0,
                                    j_end: k,
                                    ell,
                                    params,
                                    out_a1: None,
                                    out_a2: None,
                                    out_s12: Some(row),
                                }),
                                ELL_SPHERE => dispatch(GeodSoaRowKernel::<ELL_SPHERE, MODE_DIST> {
                                    src,
                                    i,
                                    dst,
                                    j_start: 0,
                                    j_end: k,
                                    ell,
                                    params,
                                    out_a1: None,
                                    out_a2: None,
                                    out_s12: Some(row),
                                }),
                                _ => dispatch(GeodSoaRowKernel::<ELL_CUSTOM, MODE_DIST> {
                                    src,
                                    i,
                                    dst,
                                    j_start: 0,
                                    j_end: k,
                                    ell,
                                    params,
                                    out_a1: None,
                                    out_a2: None,
                                    out_s12: Some(row),
                                }),
                            },
                        );
                    }
                }
                MODE_AZI => {
                    if let Some(oa1) = out_a1.as_deref_mut() {
                        oa1[..total]
                            .par_chunks_mut(k)
                            .enumerate()
                            .for_each(|(i, row)| match ell_kind {
                                ELL_EARTH => dispatch(GeodSoaRowKernel::<ELL_EARTH, MODE_AZI> {
                                    src,
                                    i,
                                    dst,
                                    j_start: 0,
                                    j_end: k,
                                    ell,
                                    params,
                                    out_a1: Some(row),
                                    out_a2: None,
                                    out_s12: None,
                                }),
                                ELL_SPHERE => dispatch(GeodSoaRowKernel::<ELL_SPHERE, MODE_AZI> {
                                    src,
                                    i,
                                    dst,
                                    j_start: 0,
                                    j_end: k,
                                    ell,
                                    params,
                                    out_a1: Some(row),
                                    out_a2: None,
                                    out_s12: None,
                                }),
                                _ => dispatch(GeodSoaRowKernel::<ELL_CUSTOM, MODE_AZI> {
                                    src,
                                    i,
                                    dst,
                                    j_start: 0,
                                    j_end: k,
                                    ell,
                                    params,
                                    out_a1: Some(row),
                                    out_a2: None,
                                    out_s12: None,
                                }),
                            });
                    }
                }
                _ => {
                    if let (Some(oa1), Some(oa2), Some(os)) = (
                        out_a1.as_deref_mut(),
                        out_a2.as_deref_mut(),
                        out_s12.as_deref_mut(),
                    ) {
                        oa1[..total]
                            .par_chunks_mut(k)
                            .zip(oa2[..total].par_chunks_mut(k))
                            .zip(os[..total].par_chunks_mut(k))
                            .enumerate()
                            .for_each(|(i, ((r1, r2), rs))| match ell_kind {
                                ELL_EARTH => dispatch(GeodSoaRowKernel::<ELL_EARTH, MODE_BOTH> {
                                    src,
                                    i,
                                    dst,
                                    j_start: 0,
                                    j_end: k,
                                    ell,
                                    params,
                                    out_a1: Some(r1),
                                    out_a2: Some(r2),
                                    out_s12: Some(rs),
                                }),
                                ELL_SPHERE => dispatch(GeodSoaRowKernel::<ELL_SPHERE, MODE_BOTH> {
                                    src,
                                    i,
                                    dst,
                                    j_start: 0,
                                    j_end: k,
                                    ell,
                                    params,
                                    out_a1: Some(r1),
                                    out_a2: Some(r2),
                                    out_s12: Some(rs),
                                }),
                                _ => dispatch(GeodSoaRowKernel::<ELL_CUSTOM, MODE_BOTH> {
                                    src,
                                    i,
                                    dst,
                                    j_start: 0,
                                    j_end: k,
                                    ell,
                                    params,
                                    out_a1: Some(r1),
                                    out_a2: Some(r2),
                                    out_s12: Some(rs),
                                }),
                            });
                    }
                }
            }
            return;
        }
        let _ = is_par;
        match ell_kind {
            ELL_EARTH => dispatch(GeodSoaCdistSerialKernel::<ELL_EARTH, MODE> {
                src,
                dst,
                ell,
                params,
                out_a1,
                out_a2,
                out_s12,
            }),
            ELL_SPHERE => dispatch(GeodSoaCdistSerialKernel::<ELL_SPHERE, MODE> {
                src,
                dst,
                ell,
                params,
                out_a1,
                out_a2,
                out_s12,
            }),
            _ => dispatch(GeodSoaCdistSerialKernel::<ELL_CUSTOM, MODE> {
                src,
                dst,
                ell,
                params,
                out_a1,
                out_a2,
                out_s12,
            }),
        }
    });
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[allow(clippy::too_many_arguments)]
fn run_cdist<T: FloatSlice + ?Sized>(
    la1: &T,
    lo1: &T,
    la2: &T,
    lo2: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    let m = la1.len().min(lo1.len());
    let n = la2.len().min(lo2.len());
    if m == 0 || n == 0 || out_mat.len() < m.saturating_mul(n) {
        return;
    }
    let ell_kind = matrix_kind(ell);
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    let src = GeodSoaVertices::build(la1, lo1, ell, ell_kind, opts);
    let dst = GeodSoaVertices::build(la2, lo2, ell, ell_kind, opts);
    run_cdist_soa_mode::<MODE_DIST>(
        &src,
        &dst,
        ell,
        &params,
        ell_kind,
        None,
        None,
        Some(&mut out_mat[..m * n]),
        opts,
    );
}

#[cfg(not(any(feature = "std", feature = "alloc")))]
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
    let _ = opts;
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
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn run_pdist_square<T: FloatSlice + ?Sized>(
    lats: &T,
    lons: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    let m = lats.len().min(lons.len());
    if m == 0 || out_mat.len() < m.saturating_mul(m) {
        return;
    }
    let ell_kind = matrix_kind(ell);
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    let verts = GeodSoaVertices::build(lats, lons, ell, ell_kind, opts);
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
            top.par_chunks_mut(m)
                .zip(bot.par_chunks_mut(m).rev())
                .enumerate()
                .for_each(|(i, (row_a, row_b))| {
                    let j = m - 1 - i;
                    match ell_kind {
                        ELL_EARTH => dispatch(GeodSoaPdistSquarePairKernel::<ELL_EARTH> {
                            verts: &verts,
                            ell,
                            params: &params,
                            i,
                            row_a,
                            j,
                            row_b,
                        }),
                        ELL_SPHERE => dispatch(GeodSoaPdistSquarePairKernel::<ELL_SPHERE> {
                            verts: &verts,
                            ell,
                            params: &params,
                            i,
                            row_a,
                            j,
                            row_b,
                        }),
                        _ => dispatch(GeodSoaPdistSquarePairKernel::<ELL_CUSTOM> {
                            verts: &verts,
                            ell,
                            params: &params,
                            i,
                            row_a,
                            j,
                            row_b,
                        }),
                    }
                });
            if let Some(mid_row) = mid_slice {
                let i = half;
                mid_row[i] = if verts.valid[i] == 0 { f64::NAN } else { 0.0 };
                if i + 1 < m {
                    match ell_kind {
                        ELL_EARTH => dispatch(GeodSoaRowKernel::<ELL_EARTH, MODE_DIST> {
                            src: &verts,
                            i,
                            dst: &verts,
                            j_start: i + 1,
                            j_end: m,
                            ell,
                            params: &params,
                            out_a1: None,
                            out_a2: None,
                            out_s12: Some(&mut mid_row[i + 1..m]),
                        }),
                        ELL_SPHERE => dispatch(GeodSoaRowKernel::<ELL_SPHERE, MODE_DIST> {
                            src: &verts,
                            i,
                            dst: &verts,
                            j_start: i + 1,
                            j_end: m,
                            ell,
                            params: &params,
                            out_a1: None,
                            out_a2: None,
                            out_s12: Some(&mut mid_row[i + 1..m]),
                        }),
                        _ => dispatch(GeodSoaRowKernel::<ELL_CUSTOM, MODE_DIST> {
                            src: &verts,
                            i,
                            dst: &verts,
                            j_start: i + 1,
                            j_end: m,
                            ell,
                            params: &params,
                            out_a1: None,
                            out_a2: None,
                            out_s12: Some(&mut mid_row[i + 1..m]),
                        }),
                    }
                }
            }
            return;
        }
        let _ = is_par;
        match ell_kind {
            ELL_EARTH => dispatch(GeodSoaPdistSquareSerialKernel::<ELL_EARTH> {
                verts: &verts,
                ell,
                params: &params,
                out_mat: &mut out_mat[..m * m],
            }),
            ELL_SPHERE => dispatch(GeodSoaPdistSquareSerialKernel::<ELL_SPHERE> {
                verts: &verts,
                ell,
                params: &params,
                out_mat: &mut out_mat[..m * m],
            }),
            _ => dispatch(GeodSoaPdistSquareSerialKernel::<ELL_CUSTOM> {
                verts: &verts,
                ell,
                params: &params,
                out_mat: &mut out_mat[..m * m],
            }),
        }
    });
    mirror_upper_to_lower(&mut out_mat[..m * m], m, opts);
}

#[cfg(not(any(feature = "std", feature = "alloc")))]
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
    mirror_upper_to_lower(&mut out_mat[..m * m], m, opts);
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn run_pdist_condensed<T: FloatSlice + ?Sized>(
    lats: &T,
    lons: &T,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_cond: &mut [f64],
    opts: ExecOpts,
) {
    let m = lats.len().min(lons.len());
    let k_pairs = (m * m.saturating_sub(1)) / 2;
    if k_pairs == 0 || out_cond.len() < k_pairs {
        return;
    }
    let ell_kind = matrix_kind(ell);
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    let verts = GeodSoaVertices::build(lats, lons, ell, ell_kind, opts);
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
            left.par_iter_mut()
                .zip(right.par_iter_mut().rev())
                .for_each(|((i, row_a), (j, row_b))| match ell_kind {
                    ELL_EARTH => dispatch(GeodSoaPdistCondPairKernel::<ELL_EARTH> {
                        verts: &verts,
                        ell,
                        params: &params,
                        i: *i,
                        row_a,
                        j: *j,
                        row_b,
                    }),
                    ELL_SPHERE => dispatch(GeodSoaPdistCondPairKernel::<ELL_SPHERE> {
                        verts: &verts,
                        ell,
                        params: &params,
                        i: *i,
                        row_a,
                        j: *j,
                        row_b,
                    }),
                    _ => dispatch(GeodSoaPdistCondPairKernel::<ELL_CUSTOM> {
                        verts: &verts,
                        ell,
                        params: &params,
                        i: *i,
                        row_a,
                        j: *j,
                        row_b,
                    }),
                });
            if let Some((i, row_m)) = mid {
                match ell_kind {
                    ELL_EARTH => dispatch(GeodSoaRowKernel::<ELL_EARTH, MODE_DIST> {
                        src: &verts,
                        i: *i,
                        dst: &verts,
                        j_start: *i + 1,
                        j_end: m,
                        ell,
                        params: &params,
                        out_a1: None,
                        out_a2: None,
                        out_s12: Some(row_m),
                    }),
                    ELL_SPHERE => dispatch(GeodSoaRowKernel::<ELL_SPHERE, MODE_DIST> {
                        src: &verts,
                        i: *i,
                        dst: &verts,
                        j_start: *i + 1,
                        j_end: m,
                        ell,
                        params: &params,
                        out_a1: None,
                        out_a2: None,
                        out_s12: Some(row_m),
                    }),
                    _ => dispatch(GeodSoaRowKernel::<ELL_CUSTOM, MODE_DIST> {
                        src: &verts,
                        i: *i,
                        dst: &verts,
                        j_start: *i + 1,
                        j_end: m,
                        ell,
                        params: &params,
                        out_a1: None,
                        out_a2: None,
                        out_s12: Some(row_m),
                    }),
                }
            }
            return;
        }
        let _ = is_par;
        match ell_kind {
            ELL_EARTH => dispatch(GeodSoaPdistCondSerialKernel::<ELL_EARTH> {
                verts: &verts,
                ell,
                params: &params,
                out_cond: &mut out_cond[..k_pairs],
            }),
            ELL_SPHERE => dispatch(GeodSoaPdistCondSerialKernel::<ELL_SPHERE> {
                verts: &verts,
                ell,
                params: &params,
                out_cond: &mut out_cond[..k_pairs],
            }),
            _ => dispatch(GeodSoaPdistCondSerialKernel::<ELL_CUSTOM> {
                verts: &verts,
                ell,
                params: &params,
                out_cond: &mut out_cond[..k_pairs],
            }),
        }
    });
}

#[cfg(not(any(feature = "std", feature = "alloc")))]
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
    let _ = opts;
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
}

#[allow(clippy::too_many_arguments)]
fn run_cdist_inverse_f64(
    la1: &[f64],
    lo1: &[f64],
    la2: &[f64],
    lo2: &[f64],
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let m = la1.len().min(lo1.len());
    let k = la2.len().min(lo2.len());
    let total = m.saturating_mul(k);
    if total == 0 || out_azi1.len() < total || out_azi2.len() < total || out_s12.len() < total {
        return;
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    {
        let ell_kind = matrix_kind(ell);
        let params = if is_wgs84 {
            GeodSimdParams::WGS84
        } else {
            GeodSimdParams::from_geod(ell)
        };
        let src = GeodSoaVertices::build(la1, lo1, ell, ell_kind, opts);
        let dst = GeodSoaVertices::build(la2, lo2, ell, ell_kind, opts);
        run_cdist_soa_mode::<MODE_BOTH>(
            &src,
            &dst,
            ell,
            &params,
            ell_kind,
            Some(&mut out_azi1[..total]),
            Some(&mut out_azi2[..total]),
            Some(&mut out_s12[..total]),
            opts,
        );
    }
    #[cfg(not(any(feature = "std", feature = "alloc")))]
    {
        for i in 0..m {
            let lo = i * k;
            let hi = lo + k;
            if is_wgs84 {
                geodesic_inverse_1tok_f64(
                    la1[i],
                    lo1[i],
                    &la2[..k],
                    &lo2[..k],
                    &mut out_azi1[lo..hi],
                    &mut out_azi2[lo..hi],
                    &mut out_s12[lo..hi],
                    opts,
                );
            } else {
                geodesic_inverse_1tok_ellipsoid_f64(
                    la1[i],
                    lo1[i],
                    &la2[..k],
                    &lo2[..k],
                    ell,
                    &mut out_azi1[lo..hi],
                    &mut out_azi2[lo..hi],
                    &mut out_s12[lo..hi],
                    opts,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_cdist_azimuth_f64(
    la1: &[f64],
    lo1: &[f64],
    la2: &[f64],
    lo2: &[f64],
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    let m = la1.len().min(lo1.len());
    let k = la2.len().min(lo2.len());
    let total = m.saturating_mul(k);
    if total == 0 || out_azi1.len() < total {
        return;
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    {
        let ell_kind = matrix_kind(ell);
        let params = if is_wgs84 {
            GeodSimdParams::WGS84
        } else {
            GeodSimdParams::from_geod(ell)
        };
        let src = GeodSoaVertices::build(la1, lo1, ell, ell_kind, opts);
        let dst = GeodSoaVertices::build(la2, lo2, ell, ell_kind, opts);
        run_cdist_soa_mode::<MODE_AZI>(
            &src,
            &dst,
            ell,
            &params,
            ell_kind,
            Some(&mut out_azi1[..total]),
            None,
            None,
            opts,
        );
    }
    #[cfg(not(any(feature = "std", feature = "alloc")))]
    {
        for i in 0..m {
            let lo = i * k;
            let hi = lo + k;
            if is_wgs84 {
                geodesic_azimuth_1tok_f64(
                    la1[i],
                    lo1[i],
                    &la2[..k],
                    &lo2[..k],
                    &mut out_azi1[lo..hi],
                    opts,
                );
            } else {
                geodesic_azimuth_1tok_ellipsoid_f64(
                    la1[i],
                    lo1[i],
                    &la2[..k],
                    &lo2[..k],
                    ell,
                    &mut out_azi1[lo..hi],
                    opts,
                );
            }
        }
    }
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

/// Pairwise `(M, N)` WGS84 geodesic inverse matrices `(azi1, azi2, s12)` using SoA vertex
/// hoisting and outer-row Rayon parallelism (`0-ULP` `1T == MT` and cross-ISA identical).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn geodesic_cdist_inverse_f64(
    lats1: &[f64],
    lons1: &[f64],
    lats2: &[f64],
    lons2: &[f64],
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_cdist_inverse_f64(
        lats1,
        lons1,
        lats2,
        lons2,
        &WGS84_GEOD,
        true,
        out_azi1,
        out_azi2,
        out_s12,
        opts,
    );
}

/// Pairwise `(M, N)` geodesic inverse matrices `(azi1, azi2, s12)` on an arbitrary
/// [`GeodesicEllipsoid`] using SoA vertex hoisting and outer-row Rayon parallelism.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn geodesic_cdist_inverse_ellipsoid_f64(
    lats1: &[f64],
    lons1: &[f64],
    lats2: &[f64],
    lons2: &[f64],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    out_azi2: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_cdist_inverse_f64(
        lats1, lons1, lats2, lons2, ell, false, out_azi1, out_azi2, out_s12, opts,
    );
}

/// Pairwise `(M, N)` WGS84 geodesic forward azimuth matrix (`azi1` in `[0, 360)`) using SoA
/// vertex hoisting and outer-row Rayon parallelism.
#[inline]
pub fn geodesic_cdist_azimuth_f64(
    lats1: &[f64],
    lons1: &[f64],
    lats2: &[f64],
    lons2: &[f64],
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_cdist_azimuth_f64(
        lats1,
        lons1,
        lats2,
        lons2,
        &WGS84_GEOD,
        true,
        out_azi1,
        opts,
    );
}

/// Pairwise `(M, N)` geodesic forward azimuth matrix on an arbitrary [`GeodesicEllipsoid`]
/// using SoA vertex hoisting and outer-row Rayon parallelism.
#[inline]
pub fn geodesic_cdist_azimuth_ellipsoid_f64(
    lats1: &[f64],
    lons1: &[f64],
    lats2: &[f64],
    lons2: &[f64],
    ell: &GeodesicEllipsoid,
    out_azi1: &mut [f64],
    opts: ExecOpts,
) {
    run_cdist_azimuth_f64(lats1, lons1, lats2, lons2, ell, false, out_azi1, opts);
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

        // cdist_inverse & cdist_azimuth 1T == MT 0-ULP + cross-ISA 0-ULP
        let mut a1_1t = vec![0.0; m * m];
        let mut a2_1t = vec![0.0; m * m];
        let mut s_1t = vec![0.0; m * m];
        let mut a1_mt = vec![0.0; m * m];
        let mut a2_mt = vec![0.0; m * m];
        let mut s_mt = vec![0.0; m * m];
        let mut az_mt = vec![0.0; m * m];
        geodesic_cdist_inverse_f64(
            &lats,
            &lons,
            &lats,
            &lons,
            &mut a1_1t,
            &mut a2_1t,
            &mut s_1t,
            ExecOpts::SERIAL,
        );
        geodesic_cdist_inverse_f64(
            &lats, &lons, &lats, &lons, &mut a1_mt, &mut a2_mt, &mut s_mt, par_opts,
        );
        geodesic_cdist_azimuth_f64(&lats, &lons, &lats, &lons, &mut az_mt, par_opts);
        for idx in 0..(m * m) {
            if s_1t[idx].is_nan() {
                assert!(s_mt[idx].is_nan() && a1_mt[idx].is_nan() && az_mt[idx].is_nan());
            } else {
                assert_eq!(a1_1t[idx].to_bits(), a1_mt[idx].to_bits());
                assert_eq!(a2_1t[idx].to_bits(), a2_mt[idx].to_bits());
                assert_eq!(s_1t[idx].to_bits(), s_mt[idx].to_bits());
                assert_eq!(a1_1t[idx].to_bits(), az_mt[idx].to_bits());
                assert_eq!(s_1t[idx].to_bits(), cmat[idx].to_bits());
            }
        }
    }

    #[cfg(any(feature = "std", feature = "alloc"))]
    #[test]
    fn geodesic_soa_matrix_cross_isa_zero_ulp() {
        use crate::simd::{CpuIsa, dispatch_isa, host_supports};
        let la1 = [10.0, -22.5, 48.8, 0.0, 72.1, -55.3, 33.7];
        let lo1 = [-75.0, 120.5, 2.35, 179.5, -170.0, 15.2, -118.4];
        let la2 = [-15.2, 35.6, 51.5, -33.8, 60.1, 12.3, -41.2, 28.5, 44.1];
        let lo2 = [139.7, -0.1, 151.2, 24.9, 45.6, -178.9, -80.2, 11.4, -58.3];
        let params = GeodSimdParams::WGS84;
        let src =
            GeodSoaVertices::build(&la1[..], &lo1[..], &WGS84_GEOD, ELL_EARTH, ExecOpts::SERIAL);
        let dst =
            GeodSoaVertices::build(&la2[..], &lo2[..], &WGS84_GEOD, ELL_EARTH, ExecOpts::SERIAL);
        let total = la1.len() * la2.len();
        let mut ref_a1 = vec![0.0; total];
        let mut ref_a2 = vec![0.0; total];
        let mut ref_s = vec![0.0; total];
        dispatch_isa(
            CpuIsa::Scalar,
            GeodSoaCdistSerialKernel::<ELL_EARTH, MODE_BOTH> {
                src: &src,
                dst: &dst,
                ell: &WGS84_GEOD,
                params: &params,
                out_a1: Some(&mut ref_a1),
                out_a2: Some(&mut ref_a2),
                out_s12: Some(&mut ref_s),
            },
        );
        for isa in [CpuIsa::Neon, CpuIsa::Avx2Fma, CpuIsa::Avx512] {
            if !host_supports(isa) {
                continue;
            }
            let mut got_a1 = vec![0.0; total];
            let mut got_a2 = vec![0.0; total];
            let mut got_s = vec![0.0; total];
            dispatch_isa(
                isa,
                GeodSoaCdistSerialKernel::<ELL_EARTH, MODE_BOTH> {
                    src: &src,
                    dst: &dst,
                    ell: &WGS84_GEOD,
                    params: &params,
                    out_a1: Some(&mut got_a1),
                    out_a2: Some(&mut got_a2),
                    out_s12: Some(&mut got_s),
                },
            );
            for idx in 0..total {
                assert_eq!(
                    got_a1[idx].to_bits(),
                    ref_a1[idx].to_bits(),
                    "{isa:?} a1[{idx}]"
                );
                assert_eq!(
                    got_a2[idx].to_bits(),
                    ref_a2[idx].to_bits(),
                    "{isa:?} a2[{idx}]"
                );
                assert_eq!(
                    got_s[idx].to_bits(),
                    ref_s[idx].to_bits(),
                    "{isa:?} s12[{idx}]"
                );
            }
        }
    }
}
