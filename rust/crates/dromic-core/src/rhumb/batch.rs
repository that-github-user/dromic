//! Runtime-dispatched multi-ISA SIMD batch rhumb solvers with masked IEEE fallback.
//!
//! Supports:
//! - Zero-copy `f64` AND hardware-widening `f32 -> f64` SIMD batches (`_f64` / `_f32`).
//! - Both `[-180, 180]` and `[0, 360)` NOAA/ERA5 longitude grids in the full SIMD fast path.
//! - Dedicated Clenshaw-free spherical (`f == 0.0`) SIMD fast paths for custom ellipsoids.
//! - Broadcast-hoisted `1 -> K` and `K -> 1` SIMD kernels.
//! - `0-ULP` `1T == MT` determinism (via lane-aligned Rayon chunking) AND `0-ULP` cross-ISA
//!   determinism (`scalar == neon == avx2 == avx512`) for every slice length `n`.

use crate::constants::{C_CHI_MU, C_CHI_PHI, C_MU_PHI, C_PHI_MU, DEG2RAD, RAD2DEG, WGS84_RQ};
use crate::ellipsoid::EllipsoidParams;
#[cfg(feature = "rayon")]
use crate::pool::compute_tile_size;
use crate::pool::{ExecOpts, run_with_opts};
use crate::rhumb::scalar::{
    INV6, INV20, INV24, INV42, INV120, PrecompWgs84DirectStart, PrecompWgs84Vertex,
    azi_from_precomp, dist_from_precomp, inv_from_precomp, rhumb_azimuth_ellipsoid_scalar,
    rhumb_azimuth_scalar, rhumb_direct_ellipsoid_scalar, rhumb_direct_scalar,
    rhumb_distance_ellipsoid_scalar, rhumb_distance_scalar, rhumb_inverse_ellipsoid_scalar,
    rhumb_inverse_scalar,
};
use crate::rhumb::slopes::Band;
use crate::simd::math::{
    asinh_fast, atan2d_lat_simd, atan2d_wrap360_simd, sincos_rad_r45, sincos_rad_simd,
    sincosd_lat_simd, sincosd_simd, tan_half_chi_num_den,
};
use crate::simd::{SimdF64, SimdKernel, dispatch};
use crate::table::{pack_rhumb_line, rhumb_line_pos_batch, rhumb_line_pos_batch_f32};

const PI_2_HI: f64 = core::f64::consts::FRAC_PI_2;
const PI_2_LO: f64 = 6.123_233_995_736_766e-17;
const FRAC_PI_4: f64 = core::f64::consts::FRAC_PI_4;

/// Contiguous `f64` or `f32` slice supporting zero-copy hardware-widening SIMD loads.
pub trait FloatSlice: Sync {
    /// Number of elements in the slice.
    fn len(&self) -> usize;
    /// Returns `true` if the slice has length 0.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Scalar read widened to `f64`.
    fn get_f64(&self, idx: usize) -> f64;
    /// Vector load of `S::LANES` elements starting at `offset`, widened to `f64`.
    fn load_simd<S: SimdF64>(&self, offset: usize) -> S;
}

impl FloatSlice for [f64] {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len()
    }
    #[inline(always)]
    fn get_f64(&self, idx: usize) -> f64 {
        self[idx]
    }
    #[inline(always)]
    fn load_simd<S: SimdF64>(&self, offset: usize) -> S {
        S::load_unaligned(&self[offset..])
    }
}

impl FloatSlice for [f32] {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len()
    }
    #[inline(always)]
    fn get_f64(&self, idx: usize) -> f64 {
        f64::from(self[idx])
    }
    #[inline(always)]
    fn load_simd<S: SimdF64>(&self, offset: usize) -> S {
        S::load_f32_unaligned(&self[offset..])
    }
}

// ---------------------------------------------------------------------------
// SIMD Clenshaw & trigonometric helpers (`#[inline(always)]` into target_feature)
// ---------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn convert_aux_simd<S: SimdF64>(c: [f64; 6], y: S, x: S, c2: S, xy: S) -> (S, S) {
    let one = S::splat(1.0);
    let u = c2.add(c2);
    let c6 = S::splat(c[5]);
    let b5 = u.fma(c6, S::splat(c[4]));
    let b4 = u.fma(b5, S::splat(c[3] - c[5]));
    let b3 = u.fma(b4, S::splat(c[2]).sub(b5));
    let b2 = u.fma(b3, S::splat(c[1]).sub(b4));
    let b1 = u.fma(b2, S::splat(c[0]).sub(b3));
    let d_eta = xy.add(xy).mul(b1);
    let d2 = d_eta.mul(d_eta);
    let sd = d_eta.mul(d2.fnmadd(d2.fnmadd(S::splat(INV120), S::splat(INV6)), one));
    let cd = d2.fnmadd(d2.fnmadd(S::splat(INV24), S::splat(0.5)), one);
    (x.fma(sd, y.mul(cd)), y.fnmadd(sd, x.mul(cd)))
}

#[inline(always)]
pub(crate) fn convert_aux_cos_simd<S: SimdF64>(c: [f64; 6], y: S, x: S, c2: S, xy: S) -> S {
    let one = S::splat(1.0);
    let u = c2.add(c2);
    let c6 = S::splat(c[5]);
    let b5 = u.fma(c6, S::splat(c[4]));
    let b4 = u.fma(b5, S::splat(c[3] - c[5]));
    let b3 = u.fma(b4, S::splat(c[2]).sub(b5));
    let b2 = u.fma(b3, S::splat(c[1]).sub(b4));
    let b1 = u.fma(b2, S::splat(c[0]).sub(b3));
    let d_eta = xy.add(xy).mul(b1);
    let d2 = d_eta.mul(d_eta);
    let sd = d_eta.mul(d2.fnmadd(d2.fnmadd(S::splat(INV120), S::splat(INV6)), one));
    let cd = d2.fnmadd(d2.fnmadd(S::splat(INV24), S::splat(0.5)), one);
    y.fnmadd(sd, x.mul(cd))
}

#[inline(always)]
pub(crate) fn dclenshaw_eval6_simd<S: SimdF64>(
    c: [f64; 6],
    x_bar: S,
    dx: S,
    d2q_dx: S,
    z_bar: S,
    dz: S,
) -> S {
    let c6 = S::splat(c[5]);
    let b5 = x_bar.fma(c6, S::splat(c[4]));
    let db5 = dx.mul(c6);
    let b4 = d2q_dx.fma(db5, x_bar.fma(b5, S::splat(c[3] - c[5])));
    let db4 = x_bar.fma(db5, dx.mul(b5));
    let b3 = d2q_dx.fma(db4, x_bar.fma(b4, S::splat(c[2]).sub(b5)));
    let db3 = x_bar.fma(db4, dx.mul(b4).sub(db5));
    let b2 = d2q_dx.fma(db3, x_bar.fma(b3, S::splat(c[1]).sub(b4)));
    let db2 = x_bar.fma(db3, dx.mul(b3).sub(db4));
    let b1 = d2q_dx.fma(db2, x_bar.fma(b2, S::splat(c[0]).sub(b3)));
    let db1 = x_bar.fma(db2, dx.mul(b2).sub(db3));
    z_bar.fma(db1, dz.mul(b1))
}

#[inline(always)]
pub(crate) fn dsinc_from_cs_simd<S: SimdF64>(y1: S, x1: S, y2: S, x2: S, delta: S, d2: S) -> S {
    let small = delta.abs().cmp_lt(S::splat(0.05));
    if !S::any_true(small) {
        return y1.fnmadd(x2, y2.mul(x1)).div(delta);
    }
    let one = S::splat(1.0);
    let dsinc_sm = d2.fnmadd(
        S::splat(INV6).mul(d2.fnmadd(S::splat(INV20).mul(d2.fnmadd(S::splat(INV42), one)), one)),
        one,
    );
    if S::all_true(small) {
        return dsinc_sm;
    }
    let dsinc_lg = y1.fnmadd(x2, y2.mul(x1)).div(delta);
    S::select(small, dsinc_sm, dsinc_lg)
}

/// Computes `(sin(r), cos(r))` for `|r| < pi / 2` radians (`<= 0.55 ULP`).
#[inline(always)]
pub(crate) fn sincos_rad_lt_pi2<S: SimdF64>(r: S) -> (S, S) {
    let ar = r.abs();
    let hi = ar.cmp_gt(S::splat(FRAC_PI_4));
    let u = S::select(hi, S::splat(PI_2_HI).sub(ar).add(S::splat(PI_2_LO)), ar);
    let (s0, c0) = sincos_rad_r45(u);
    let s_abs = S::select(hi, c0, s0);
    let c_val = S::select(hi, s0, c0);
    (s_abs.copysign(r), c_val)
}

/// Computes `(a1 * a2) / (b1 * b2)` with a single hardware division plus FMA product/quotient
/// residual refinement (`<= 0.51 ULP`, eliminating the `~3 ULP` uncompensated product+div drift).
#[inline(always)]
fn fused_ratio<S: SimdF64>(a1: S, a2: S, b1: S, b2: S) -> S {
    let a = a1.mul(a2);
    let a_lo = a1.fmsub(a2, a);
    let b = b1.mul(b2);
    let b_lo = b1.fmsub(b2, b);
    let inv_b = S::splat(1.0).div(b);
    let q = a.mul(inv_b);
    let err = q.fnmadd(b_lo, q.fnmadd(b, a).add(a_lo));
    err.fma(inv_b, q)
}

/// Fast-path mask and exact branchless antimeridian-wrapped `dlon` (deg) for inverse/dist/azi.
///
/// Accepts `|lat1|, |lat2| <= 89.9`, `|lat2 - lat1| >= 1e-98`, `|lon1|, |lon2| <= 360.0`
/// (both `[-180, 180]` and `[0, 360)` NOAA/ERA5 grids) across ALL non-zero non-exact-180°
/// longitude differences, including antimeridian crossings (`180 < |dl| < 360`), using
/// exact Sterbenz reductions and Knuth TwoSum (excluding only exact `|d| == 180` tie-breaks
/// and `dlon == 0` meridional legs).
#[inline(always)]
pub(crate) fn inv_fast_mask<S: SimdF64>(la1: S, lo1: S, la2: S, lo2: S) -> (S::Mask, S) {
    let (known, dlon) = lon_apart_simd(lo1, lo2);
    (S::mask_and(known, fast_band_mask(la1, la2, dlon)), dlon)
}

/// The lanes of [`inv_fast_mask`] as far as latitudes and a difference of longitudes tell.
#[inline(always)]
pub(crate) fn fast_band_mask<S: SimdF64>(la1: S, la2: S, dlon: S) -> S::Mask {
    let max_lat = S::splat(89.9);
    S::mask_and(
        S::mask_and(
            S::mask_and(la1.abs().cmp_le(max_lat), la2.abs().cmp_le(max_lat)),
            la2.sub(la1).abs().cmp_ge(S::splat(1e-98)),
        ),
        dlon.abs().cmp_gt(S::splat(0.0)),
    )
}

/// The difference of two longitudes in degrees, and the lanes where `|lon1|, |lon2| <= 360.0` and
/// where the difference is not exactly 180°.
#[inline(always)]
pub(crate) fn lon_apart_simd<S: SimdF64>(lo1: S, lo2: S) -> (S::Mask, S) {
    let c180 = S::splat(180.0);
    let neg180 = S::splat(-180.0);
    let c360 = S::splat(360.0);

    // Fast path for standard [-180, 180] longitude arrays: skip 360-prewrap and range check
    let in180 = S::mask_and(lo1.abs().cmp_le(c180), lo2.abs().cmp_le(c180));
    let (m_lo, l1, l2) = if S::all_true(in180) {
        (in180, lo1, lo2)
    } else {
        let m_lo = S::mask_and(lo1.abs().cmp_le(c360), lo2.abs().cmp_le(c360));
        // Exact by Sterbenz's Lemma for |lo| in (180, 360]
        let l1 = S::select(
            lo1.cmp_gt(c180),
            lo1.sub(c360),
            S::select(lo1.cmp_lt(neg180), lo1.add(c360), lo1),
        );
        let l2 = S::select(
            lo2.cmp_gt(c180),
            lo2.sub(c360),
            S::select(lo2.cmp_lt(neg180), lo2.add(c360), lo2),
        );
        (m_lo, l1, l2)
    };

    // Exact Knuth TwoSum for l2 - l1 = d + err
    let d = l2.sub(l1);
    let v = d.sub(l2);
    let err = l2.sub(d.sub(v)).sub(l1.add(v));

    // Exact Sterbenz shift for 180 < |d| <= 360 (exact |d| == 180 falls back to scalar tie-break)
    let d_shift = S::select(
        d.cmp_gt(c180),
        d.sub(c360),
        S::select(d.cmp_lt(neg180), d.add(c360), d),
    );
    let dlon = d_shift.add(err);
    let m_dlon = S::mask_and(d.abs().cmp_ne(c180), dlon.abs().cmp_lt(c180));
    (S::mask_and(m_lo, m_dlon), dlon)
}

#[inline(always)]
fn all_lanes_mask<S: SimdF64>() -> u32 {
    if S::LANES >= 32 {
        u32::MAX
    } else {
        (1u32 << S::LANES) - 1
    }
}

/// Wraps `lo1 + dlon_deg` into `[-180, 180)` for `|lo1| <= 360` and `|dlon_deg| < 1e12`.
#[inline(always)]
pub(crate) fn add_lon_wrap180_simd<S: SimdF64>(lo1: S, dlon_deg: S) -> S {
    let c180 = S::splat(180.0);
    let neg180 = S::splat(-180.0);
    let c360 = S::splat(360.0);
    let inv360 = S::splat(1.0 / 360.0);
    let zero = S::splat(0.0);

    // Pre-wrap |lo1| <= 360 into [-180, 180)
    let lo_hi = lo1.cmp_ge(c180);
    let lo_lo = lo1.cmp_lt(neg180);
    let base = S::select(lo_hi, lo1.sub(c360), S::select(lo_lo, lo1.add(c360), lo1));
    // Reduce |dlon_deg| < 1e12 modulo 360 into [-180, 180]
    let q = dlon_deg.mul(inv360).round_ties_even();
    let dl = q.fnmadd(c360, dlon_deg);

    let s0 = base.add(dl);
    let s_hi = s0.cmp_ge(c180);
    let s_lo = s0.cmp_lt(neg180);
    let s1 = S::select(s_hi, s0.sub(c360), S::select(s_lo, s0.add(c360), s0));
    S::select(s1.cmp_ge(c180), neg180, s1).add(zero)
}

// ---------------------------------------------------------------------------
// Core SIMD chunk evaluators (parameterized over EllipsoidParams / WGS84)
// ---------------------------------------------------------------------------

pub(crate) const MODE_BOTH: u8 = 0;
pub(crate) const MODE_DIST: u8 = 1;
pub(crate) const MODE_AZI: u8 = 2;

pub(crate) const ELL_WGS84: u8 = 0;
pub(crate) const ELL_SPHERE: u8 = 1;
pub(crate) const ELL_CUSTOM: u8 = 2;

#[derive(Copy, Clone, Eq, PartialEq)]
enum InvMode {
    Both,
    DistanceOnly,
    AzimuthOnly,
}

#[inline(always)]
pub(crate) fn inv_scalar_fallback_rhumb<const MODE: u8, const ELL_KIND: u8>(
    a1: f64,
    o1: f64,
    a2: f64,
    o2: f64,
    ell: &EllipsoidParams,
) -> (f64, f64) {
    if MODE == MODE_BOTH {
        if ELL_KIND == ELL_WGS84 {
            rhumb_inverse_scalar(a1, o1, a2, o2)
        } else {
            rhumb_inverse_ellipsoid_scalar(a1, o1, a2, o2, ell)
        }
    } else if MODE == MODE_DIST {
        let s = if ELL_KIND == ELL_WGS84 {
            rhumb_distance_scalar(a1, o1, a2, o2)
        } else {
            rhumb_distance_ellipsoid_scalar(a1, o1, a2, o2, ell)
        };
        (0.0, s)
    } else {
        let az = if ELL_KIND == ELL_WGS84 {
            rhumb_azimuth_scalar(a1, o1, a2, o2)
        } else {
            rhumb_azimuth_ellipsoid_scalar(a1, o1, a2, o2, ell)
        };
        (az, 0.0)
    }
}

#[inline(always)]
pub(crate) fn dir_scalar_fallback_rhumb<const ELL_KIND: u8>(
    lat1: f64,
    lon1: f64,
    azi: f64,
    s12: f64,
    ell: &EllipsoidParams,
) -> (f64, f64) {
    if ELL_KIND == ELL_WGS84 {
        rhumb_direct_scalar(lat1, lon1, azi, s12)
    } else {
        rhumb_direct_ellipsoid_scalar(lat1, lon1, azi, s12, ell)
    }
}

#[inline(always)]
fn inv_lanes_simd<const MODE: u8, const ELL_KIND: u8, S: SimdF64>(
    la1: S,
    lo1: S,
    la2: S,
    lo2: S,
    ell: &EllipsoidParams,
) -> (S, S, S::Mask) {
    let zero = S::splat(0.0);

    let (fast, dlon) = inv_fast_mask(la1, lo1, la2, lo2);
    if !S::any_true(fast) {
        return (zero, zero, fast);
    }
    let (la1_s, la2_s, dlon_s) = if S::all_true(fast) {
        (la1, la2, dlon)
    } else {
        (
            S::select(fast, la1, zero),
            S::select(fast, la2, S::splat(10.0)),
            S::select(fast, dlon, S::splat(10.0)),
        )
    };
    let (azi, s12, _) = between_simd::<MODE, false, ELL_KIND, S>(la1_s, la2_s, dlon_s, ell);
    (azi, s12, fast)
}

/// Azimuths and lengths of the rhumb lines between two latitudes whose ends lie `dlon` degrees of
/// longitude apart, and with `SLOPES` what their slopes come from.
#[inline(always)]
pub(crate) fn between_simd<const MODE: u8, const SLOPES: bool, const ELL_KIND: u8, S: SimdF64>(
    la1: S,
    la2: S,
    dlon: S,
    ell: &EllipsoidParams,
) -> (S, S, Band<S>) {
    let d2r = S::splat(DEG2RAD);
    let half = S::splat(0.5);
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let rq_v = if ELL_KIND == ELL_WGS84 {
        S::splat(WGS84_RQ)
    } else {
        S::splat(ell.rq)
    };
    let c_mp = if ELL_KIND == ELL_WGS84 {
        C_MU_PHI
    } else {
        ell.c_mu_phi
    };
    let c_cp = if ELL_KIND == ELL_WGS84 {
        C_CHI_PHI
    } else {
        ell.c_chi_phi
    };

    let lam12 = dlon.mul(d2r);
    let phi12 = la2.sub(la1).mul(d2r);
    let (y1, x1) = sincosd_lat_simd(la1);
    let (y2, x2) = sincosd_lat_simd(la2);
    let half_phi12 = half.mul(phi12);

    let (mu12, band) = if ELL_KIND == ELL_SPHERE {
        let (t_num, t_den) = tan_half_chi_num_den(half_phi12);
        let sinh_psi12 = x1.add(x2).mul(t_num).div(x1.mul(x2).mul(t_den));
        let band = Band {
            phi: [[y1, x1], [y2, x2]],
            chi: [[y1, x1], [y2, x2]],
            half_chi12: half_phi12,
            psi12: asinh_fast(sinh_psi12),
            sinh_psi12,
            excess: [zero, one],
        };
        (phi12, band)
    } else {
        // Launch dsinc division BEFORE convert_aux_cos_simd so its 14-cycle latency hides
        // behind both Clenshaw chains, then fuse (1/xc1 + 1/xc2) * (t_num / t_den) into 1 div.
        let d2q = half_phi12.mul(half_phi12);
        let dsinc = dsinc_from_cs_simd(y1, x1, y2, x2, phi12, d2q.mul(S::splat(4.0)));

        let c2_1 = x1.sub(y1).mul(x1.add(y1));
        let c2_2 = x2.sub(y2).mul(x2.add(y2));
        let xy1 = x1.mul(y1);
        let xy2 = x2.mul(y2);
        let ((yc1, xc1), (yc2, xc2)) = if SLOPES {
            (
                convert_aux_simd(c_cp, y1, x1, c2_1, xy1),
                convert_aux_simd(c_cp, y2, x2, c2_2, xy2),
            )
        } else {
            (
                (zero, convert_aux_cos_simd(c_cp, y1, x1, c2_1, xy1)),
                (zero, convert_aux_cos_simd(c_cp, y2, x2, c2_2, xy2)),
            )
        };
        let xc_sum = xc1.add(xc2);
        let xc_prod = xc1.mul(xc2);

        let sin_sum = y1.fma(x2, x1.mul(y2));
        let cos_sum = y1.fnmadd(y2, x1.mul(x2));
        let x_bar = c2_1.add(c2_2);
        let dx = S::splat(-4.0).mul(sin_sum).mul(dsinc);
        let d2q_dx = d2q.mul(dx);
        let z_bar = xy1.add(xy2);
        let dz = S::splat(2.0).mul(cos_sum).mul(dsinc);

        // Keep only half_phi12 live across Clenshaw (<= 12 YMM regs peak -> zero spills on AVX2)
        let (mu, d_mu) = if MODE != MODE_AZI {
            let d_mu = dclenshaw_eval6_simd(c_mp, x_bar, dx, d2q_dx, z_bar, dz);
            let half_mu = half_phi12.fma(d_mu, half_phi12);
            (half_mu.add(half_mu), d_mu)
        } else {
            (half_phi12, zero)
        };
        let d_chi = dclenshaw_eval6_simd(c_cp, x_bar, dx, d2q_dx, z_bar, dz);
        let half_chi12 = half_phi12.fma(d_chi, half_phi12);
        let (t_num, t_den) = tan_half_chi_num_den(half_chi12);
        let sinh_psi12 = xc_sum.mul(t_num).div(xc_prod.mul(t_den));
        let band = Band {
            phi: [[y1, x1], [y2, x2]],
            chi: [[yc1, xc1], [yc2, xc2]],
            half_chi12,
            psi12: asinh_fast(sinh_psi12),
            sinh_psi12,
            excess: [d_mu.sub(d_chi), one.add(d_chi)],
        };
        (mu, band)
    };
    let psi12 = band.psi12;

    let azi_v = if MODE == MODE_BOTH || MODE == MODE_AZI {
        atan2d_wrap360_simd(lam12, psi12)
    } else {
        zero
    };
    let s12_v = if MODE == MODE_BOTH || MODE == MODE_DIST {
        let hypot = lam12.fma(lam12, psi12.mul(psi12)).sqrt();
        let q_abs = mu12.div(psi12).abs();
        rq_v.mul(hypot).mul(q_abs)
    } else {
        zero
    };
    (azi_v, s12_v, band)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_inv_chunk_simd<const MODE: u8, const ELL_KIND: u8, S: SimdF64, T: FloatSlice + ?Sized>(
    lat1: &T,
    lon1: &T,
    lat2: &T,
    lon2: &T,
    ell: &EllipsoidParams,
    lo: usize,
    hi: usize,
    mut out_azi: Option<&mut [f64]>,
    mut out_s12: Option<&mut [f64]>,
) {
    let lanes = S::LANES;
    debug_assert!(lanes <= 8);
    let all_bits = all_lanes_mask::<S>();
    let n = hi - lo;
    let vec_end = (n / lanes) * lanes;

    let mut off = 0;
    while off < vec_end {
        let base = lo + off;
        let la1 = lat1.load_simd::<S>(base);
        let lo1 = lon1.load_simd::<S>(base);
        let la2 = lat2.load_simd::<S>(base);
        let lo2 = lon2.load_simd::<S>(base);

        let (azi_v, s12_v, fast) = inv_lanes_simd::<MODE, ELL_KIND, S>(la1, lo1, la2, lo2, ell);
        let bits = S::bitmask(fast);

        if bits != 0 {
            if (MODE == MODE_BOTH || MODE == MODE_AZI)
                && let Some(ref mut oa) = out_azi
            {
                azi_v.store_unaligned(&mut oa[off..]);
            }
            if (MODE == MODE_BOTH || MODE == MODE_DIST)
                && let Some(ref mut os) = out_s12
            {
                s12_v.store_unaligned(&mut os[off..]);
            }
        }
        if bits != all_bits {
            let mut bad = (!bits) & all_bits;
            while bad != 0 {
                let k = bad.trailing_zeros() as usize;
                let idx = base + k;
                let (az, s) = inv_scalar_fallback_rhumb::<MODE, ELL_KIND>(
                    lat1.get_f64(idx),
                    lon1.get_f64(idx),
                    lat2.get_f64(idx),
                    lon2.get_f64(idx),
                    ell,
                );
                if (MODE == MODE_BOTH || MODE == MODE_AZI)
                    && let Some(ref mut oa) = out_azi
                {
                    oa[off + k] = az;
                }
                if (MODE == MODE_BOTH || MODE == MODE_DIST)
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

        let (azi_v, s12_v, fast) =
            inv_lanes_simd::<MODE, ELL_KIND, S>(la1_v, lo1_v, la2_v, lo2_v, ell);
        let bits = S::bitmask(fast) & rem_mask;
        if bits != 0 {
            if (MODE == MODE_BOTH || MODE == MODE_AZI)
                && let Some(ref mut oa) = out_azi
            {
                let mut tmp = [0.0_f64; 8];
                azi_v.store_unaligned(&mut tmp);
                oa[off..n].copy_from_slice(&tmp[..rem]);
            }
            if (MODE == MODE_BOTH || MODE == MODE_DIST)
                && let Some(ref mut os) = out_s12
            {
                let mut tmp = [0.0_f64; 8];
                s12_v.store_unaligned(&mut tmp);
                os[off..n].copy_from_slice(&tmp[..rem]);
            }
        }
        let mut bad = (!bits) & rem_mask;
        while bad != 0 {
            let k = bad.trailing_zeros() as usize;
            let (az, s) = inv_scalar_fallback_rhumb::<MODE, ELL_KIND>(
                b_la1[k], b_lo1[k], b_la2[k], b_lo2[k], ell,
            );
            if (MODE == MODE_BOTH || MODE == MODE_AZI)
                && let Some(ref mut oa) = out_azi
            {
                oa[off + k] = az;
            }
            if (MODE == MODE_BOTH || MODE == MODE_DIST)
                && let Some(ref mut os) = out_s12
            {
                os[off + k] = s;
            }
            bad &= bad - 1;
        }
    }
}

/// End points of rhumb lines in all lanes.
#[derive(Copy, Clone)]
pub(crate) struct Along<S: SimdF64> {
    pub(crate) lat2: S,
    pub(crate) lon2: S,
    /// The lanes with right end points
    pub(crate) fast: S::Mask,
    /// Sine and cosine of the azimuth
    pub(crate) course: [S; 2],
    /// Length in units of the radius of the rectifying sphere
    pub(crate) way: S,
    pub(crate) band: Band<S>,
    /// The lanes with the right `band`
    pub(crate) regular: S::Mask,
}

impl<S: SimdF64> Along<S> {
    /// For lanes of which none can be solved.
    #[inline(always)]
    fn unsolved(none: S::Mask) -> Self {
        let zero = S::splat(0.0);
        Self {
            lat2: zero,
            lon2: zero,
            fast: none,
            course: [zero; 2],
            way: zero,
            band: Band::splat(0.0),
            regular: none,
        }
    }
}

/// End points of rhumb lines, and with `SLOPES` what their slopes come from.
///
/// Slopes leave out fewer lanes than the end points do, only those with an end at a pole and those
/// with an azimuth of more than one turn.
#[inline(always)]
pub(crate) fn dir_lanes_simd<const SLOPES: bool, const ELL_KIND: u8, S: SimdF64>(
    la1: S,
    lo1: S,
    az: S,
    dist: S,
    ell: &EllipsoidParams,
) -> Along<S> {
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let r2d = S::splat(RAD2DEG);
    let eps_pole = S::splat(1e-9);

    let m_in = S::mask_and(
        S::mask_and(
            la1.abs().cmp_le(S::splat(89.9)),
            lo1.abs().cmp_le(S::splat(360.0)),
        ),
        S::mask_and(
            az.abs().cmp_le(S::splat(360.0)),
            S::mask_and(dist.is_finite(), dist.cmp_ne(zero)),
        ),
    );
    let usable = if SLOPES {
        S::mask_and(
            S::mask_and(la1.abs().cmp_lt(S::splat(90.0)), lo1.is_finite()),
            S::mask_and(az.abs().cmp_le(S::splat(360.0)), dist.is_finite()),
        )
    } else {
        m_in
    };
    if !S::any_true(usable) {
        return Along::unsolved(usable);
    }
    let (la1_s, az_s, dist_s) = if S::all_true(usable) {
        (la1, az, dist)
    } else {
        (
            S::select(usable, la1, zero),
            S::select(usable, az, S::splat(45.0)),
            S::select(usable, dist, S::splat(1_000.0)),
        )
    };

    let start = start_simd::<ELL_KIND, S>(la1_s, az_s, dist_s, ell);
    let ([y_mu1, x_mu1], [s_azi, c_azi], mu12) = (start.mu, start.course, start.mu12);
    let abs_mu12 = mu12.abs();
    let near = abs_mu12.cmp_lt(S::splat(MAX_MU12));
    // Neither along a parallel nor along a meridian
    let fast = S::mask_and(
        S::mask_and(m_in, near),
        S::mask_and(
            abs_mu12.cmp_ge(S::splat(1e-100)),
            S::mask_and(s_azi.cmp_ne(zero), c_azi.cmp_ne(zero)),
        ),
    );
    let solved = if SLOPES {
        S::mask_and(usable, near)
    } else {
        fast
    };
    if !S::any_true(solved) {
        return Along::unsolved(solved);
    }
    let (start, lo1_s) = if S::all_true(solved) {
        (start, lo1)
    } else {
        let diagonal = S::splat(core::f64::consts::FRAC_1_SQRT_2);
        let start = Start {
            mu12: S::select(solved, mu12, S::splat(0.01)),
            mu: [
                S::select(solved, y_mu1, zero),
                S::select(solved, x_mu1, one),
            ],
            course: [
                S::select(solved, s_azi, diagonal),
                S::select(solved, c_azi, diagonal),
            ],
            ..start
        };
        (start, S::select(solved, lo1, zero))
    };

    // Collapse (s_azi, c_azi) -> t_azi early to hide its division and free 1 YMM reg
    // while keeping `(psi12 * t_azi) * RAD2DEG` rounding order identical to scalar.
    let t_azi = start.course[0].div(start.course[1]);
    let (lat2_v, x_mu2, band) = along_simd::<SLOPES, ELL_KIND, S>(&start, ell);
    let dlon_deg = band.psi12.mul(t_azi).mul(r2d);
    // The lines that end before the pole
    let regular = S::mask_and(solved, x_mu2.cmp_gt(eps_pole));
    let final_mask = S::mask_and(
        S::mask_and(fast, regular),
        dlon_deg.abs().cmp_lt(S::splat(1e12)),
    );
    let lon2_v = add_lon_wrap180_simd(lo1_s, dlon_deg);
    Along {
        lat2: lat2_v,
        lon2: lon2_v,
        fast: final_mask,
        course: start.course,
        way: start.way,
        band,
        regular,
    }
}

/// Largest difference of two rectifying latitudes for which the cosine of the second one tells
/// whether a line ends before the pole. It has to be less than half a turn.
const MAX_MU12: f64 = 3.0;

/// `sin(x)` and `cos(x)` for the difference of two rectifying latitudes.
#[inline(always)]
fn sincos_mu12<S: SimdF64>(x: S) -> (S, S) {
    let (s, c) = sincos_rad_lt_pi2(x);
    let long = x.abs().cmp_ge(S::splat(1.5));
    if !S::any_true(long) {
        return (s, c);
    }
    let (s_long, c_long) = sincos_rad_simd(x);
    (S::select(long, s_long, s), S::select(long, c_long, c))
}

/// Where a rhumb line starts, and where it goes.
#[derive(Copy, Clone)]
pub(crate) struct Start<S> {
    /// Sine and cosine of the latitude, and those of the rectifying latitude
    pub(crate) phi: [S; 2],
    pub(crate) mu: [S; 2],
    /// Sine and cosine of the azimuth
    pub(crate) course: [S; 2],
    /// Length in units of the radius of the rectifying sphere
    pub(crate) way: S,
    /// Difference of the rectifying latitudes
    pub(crate) mu12: S,
}

#[inline(always)]
pub(crate) fn start_simd<const ELL_KIND: u8, S: SimdF64>(
    la1: S,
    az: S,
    dist: S,
    ell: &EllipsoidParams,
) -> Start<S> {
    let inv_rq = if ELL_KIND == ELL_WGS84 {
        S::splat(1.0 / WGS84_RQ)
    } else {
        S::splat(1.0 / ell.rq)
    };
    let c_mp = if ELL_KIND == ELL_WGS84 {
        C_MU_PHI
    } else {
        ell.c_mu_phi
    };
    let (s_azi, c_azi) = sincosd_simd(az);
    let (y_phi1, x_phi1) = sincosd_lat_simd(la1);
    let (y_mu1, x_mu1) = if ELL_KIND == ELL_SPHERE {
        (y_phi1, x_phi1)
    } else {
        let c2_p1 = x_phi1.sub(y_phi1).mul(x_phi1.add(y_phi1));
        let xy_p1 = x_phi1.mul(y_phi1);
        convert_aux_simd(c_mp, y_phi1, x_phi1, c2_p1, xy_p1)
    };
    Start {
        phi: [y_phi1, x_phi1],
        mu: [y_mu1, x_mu1],
        course: [s_azi, c_azi],
        way: dist.mul(inv_rq),
        mu12: dist.mul(c_azi).mul(inv_rq),
    }
}

/// The latitude at the end of a rhumb line, the cosine of its rectifying latitude, and what lies
/// between both latitudes.
#[inline(always)]
pub(crate) fn along_simd<const SLOPES: bool, const ELL_KIND: u8, S: SimdF64>(
    start: &Start<S>,
    ell: &EllipsoidParams,
) -> (S, S, Band<S>) {
    let (phi1, [y_mu1, x_mu1], mu12) = (start.phi, start.mu, start.mu12);
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let half = S::splat(0.5);
    let one_five = S::splat(1.5);
    let c_pm = if ELL_KIND == ELL_WGS84 {
        C_PHI_MU
    } else {
        ell.c_phi_mu
    };
    let c_cm = if ELL_KIND == ELL_WGS84 {
        C_CHI_MU
    } else {
        ell.c_chi_mu
    };

    let (s_m, c_m) = sincos_mu12(mu12);
    let mut y_mu2 = x_mu1.fma(s_m, y_mu1.mul(c_m));
    let mut x_mu2 = y_mu1.fnmadd(s_m, x_mu1.mul(c_m)).max(zero);
    let norm2 = x_mu2.fma(x_mu2, y_mu2.mul(y_mu2));
    let inv_r = half.fnmadd(norm2, one_five);
    y_mu2 = y_mu2.mul(inv_r);
    x_mu2 = x_mu2.mul(inv_r);
    let half_mu12 = half.mul(mu12);

    let (lat2, band) = if ELL_KIND == ELL_SPHERE {
        let la2 = atan2d_lat_simd(y_mu2, x_mu2);
        let (t_num, t_den) = tan_half_chi_num_den(half_mu12);
        let sinh_psi12 = fused_ratio(x_mu1.add(x_mu2), t_num, x_mu1.mul(x_mu2), t_den);
        let band = Band {
            phi: [phi1, [y_mu2, x_mu2]],
            chi: [phi1, [y_mu2, x_mu2]],
            half_chi12: half_mu12,
            psi12: asinh_fast(sinh_psi12),
            sinh_psi12,
            excess: [zero, one],
        };
        (la2, band)
    } else {
        let d2q = half_mu12.mul(half_mu12);
        let dsinc = dsinc_from_cs_simd(y_mu1, x_mu1, y_mu2, x_mu2, mu12, d2q.mul(S::splat(4.0)));

        let c2_m2 = x_mu2.sub(y_mu2).mul(x_mu2.add(y_mu2));
        let xy_m2 = x_mu2.mul(y_mu2);
        let (y_phi2, x_phi2) = convert_aux_simd(c_pm, y_mu2, x_mu2, c2_m2, xy_m2);
        let la2 = atan2d_lat_simd(y_phi2, x_phi2);

        let c2_m1 = x_mu1.sub(y_mu1).mul(x_mu1.add(y_mu1));
        let xy_m1 = x_mu1.mul(y_mu1);
        let ((yc1, xc1), (yc2, xc2)) = if SLOPES {
            (
                convert_aux_simd(c_cm, y_mu1, x_mu1, c2_m1, xy_m1),
                convert_aux_simd(c_cm, y_mu2, x_mu2, c2_m2, xy_m2),
            )
        } else {
            (
                (zero, convert_aux_cos_simd(c_cm, y_mu1, x_mu1, c2_m1, xy_m1)),
                (zero, convert_aux_cos_simd(c_cm, y_mu2, x_mu2, c2_m2, xy_m2)),
            )
        };
        let xc_sum = xc1.add(xc2);
        let xc_prod = xc1.mul(xc2);

        let sin_sum = y_mu1.fma(x_mu2, x_mu1.mul(y_mu2));
        let cos_sum = y_mu1.fnmadd(y_mu2, x_mu1.mul(x_mu2));
        let x_bar = c2_m1.add(c2_m2);
        let dx = S::splat(-4.0).mul(sin_sum).mul(dsinc);
        let d2q_dx = d2q.mul(dx);
        let z_bar = xy_m1.add(xy_m2);
        let dz = S::splat(2.0).mul(cos_sum).mul(dsinc);

        let d_mc = dclenshaw_eval6_simd(c_cm, x_bar, dx, d2q_dx, z_bar, dz);
        let half_chi12 = half_mu12.fma(d_mc, half_mu12);
        let (t_num, t_den) = tan_half_chi_num_den(half_chi12);
        let sinh_psi12 = fused_ratio(xc_sum, t_num, xc_prod, t_den);
        let band = Band {
            phi: [phi1, [y_phi2, x_phi2]],
            chi: [[yc1, xc1], [yc2, xc2]],
            half_chi12,
            psi12: asinh_fast(sinh_psi12),
            sinh_psi12,
            excess: [d_mc.neg(), one.add(d_mc)],
        };
        (la2, band)
    };
    (lat2, x_mu2, band)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_dir_chunk_simd<const ELL_KIND: u8, S: SimdF64, T: FloatSlice + ?Sized>(
    lat1: &T,
    lon1: &T,
    azi: &T,
    s12: &T,
    ell: &EllipsoidParams,
    lo: usize,
    hi: usize,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
) {
    let lanes = S::LANES;
    debug_assert!(lanes <= 8);
    let all_bits = all_lanes_mask::<S>();
    let n = hi - lo;
    let vec_end = (n / lanes) * lanes;

    let mut off = 0;
    while off < vec_end {
        let base = lo + off;
        let la1 = lat1.load_simd::<S>(base);
        let lo1 = lon1.load_simd::<S>(base);
        let az = azi.load_simd::<S>(base);
        let dist = s12.load_simd::<S>(base);

        let end = dir_lanes_simd::<false, ELL_KIND, S>(la1, lo1, az, dist, ell);
        let (lat2_v, lon2_v) = (end.lat2, end.lon2);
        let final_bits = S::bitmask(end.fast);

        if final_bits != 0 {
            lat2_v.store_unaligned(&mut out_lat2[off..]);
            lon2_v.store_unaligned(&mut out_lon2[off..]);
        }
        if final_bits != all_bits {
            let mut bad = (!final_bits) & all_bits;
            while bad != 0 {
                let k = bad.trailing_zeros() as usize;
                let idx = base + k;
                let (la2, lo2) = dir_scalar_fallback_rhumb::<ELL_KIND>(
                    lat1.get_f64(idx),
                    lon1.get_f64(idx),
                    azi.get_f64(idx),
                    s12.get_f64(idx),
                    ell,
                );
                out_lat2[off + k] = la2;
                out_lon2[off + k] = lo2;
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
        let mut b_az = [azi.get_f64(base); 8];
        let mut b_s12 = [s12.get_f64(base); 8];
        for k in 1..rem {
            let idx = base + k;
            b_la1[k] = lat1.get_f64(idx);
            b_lo1[k] = lon1.get_f64(idx);
            b_az[k] = azi.get_f64(idx);
            b_s12[k] = s12.get_f64(idx);
        }
        let la1_v = S::load_unaligned(&b_la1);
        let lo1_v = S::load_unaligned(&b_lo1);
        let az_v = S::load_unaligned(&b_az);
        let s12_v = S::load_unaligned(&b_s12);

        let end = dir_lanes_simd::<false, ELL_KIND, S>(la1_v, lo1_v, az_v, s12_v, ell);
        let (lat2_v, lon2_v) = (end.lat2, end.lon2);
        let final_bits = S::bitmask(end.fast) & rem_mask;
        if final_bits != 0 {
            let mut tmp = [0.0_f64; 8];
            lat2_v.store_unaligned(&mut tmp);
            out_lat2[off..n].copy_from_slice(&tmp[..rem]);
            lon2_v.store_unaligned(&mut tmp);
            out_lon2[off..n].copy_from_slice(&tmp[..rem]);
        }
        let mut bad = (!final_bits) & rem_mask;
        while bad != 0 {
            let k = bad.trailing_zeros() as usize;
            let (la2, lo2) =
                dir_scalar_fallback_rhumb::<ELL_KIND>(b_la1[k], b_lo1[k], b_az[k], b_s12[k], ell);
            out_lat2[off + k] = la2;
            out_lon2[off + k] = lo2;
            bad &= bad - 1;
        }
    }
}

// ---------------------------------------------------------------------------
// SimdKernel dispatch wrappers (const-generic specialized for zero branch overhead)
// ---------------------------------------------------------------------------

struct InvChunkKernel<'a, const MODE: u8, const ELL_KIND: u8, T: FloatSlice + ?Sized> {
    lat1: &'a T,
    lon1: &'a T,
    lat2: &'a T,
    lon2: &'a T,
    ell: &'a EllipsoidParams,
    lo: usize,
    hi: usize,
    out_azi: Option<&'a mut [f64]>,
    out_s12: Option<&'a mut [f64]>,
}

impl<const MODE: u8, const ELL_KIND: u8, T: FloatSlice + ?Sized> SimdKernel
    for InvChunkKernel<'_, MODE, ELL_KIND, T>
{
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        eval_inv_chunk_simd::<MODE, ELL_KIND, S, T>(
            self.lat1,
            self.lon1,
            self.lat2,
            self.lon2,
            self.ell,
            self.lo,
            self.hi,
            self.out_azi,
            self.out_s12,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dispatch_inv_chunk<const MODE: u8, T: FloatSlice + ?Sized>(
    lat1: &T,
    lon1: &T,
    lat2: &T,
    lon2: &T,
    ell: &EllipsoidParams,
    is_wgs84: bool,
    lo: usize,
    hi: usize,
    out_azi: Option<&mut [f64]>,
    out_s12: Option<&mut [f64]>,
) {
    if is_wgs84 {
        dispatch(InvChunkKernel::<MODE, ELL_WGS84, T> {
            lat1,
            lon1,
            lat2,
            lon2,
            ell,
            lo,
            hi,
            out_azi,
            out_s12,
        });
    } else if ell.is_sphere {
        dispatch(InvChunkKernel::<MODE, ELL_SPHERE, T> {
            lat1,
            lon1,
            lat2,
            lon2,
            ell,
            lo,
            hi,
            out_azi,
            out_s12,
        });
    } else {
        dispatch(InvChunkKernel::<MODE, ELL_CUSTOM, T> {
            lat1,
            lon1,
            lat2,
            lon2,
            ell,
            lo,
            hi,
            out_azi,
            out_s12,
        });
    }
}

struct DirChunkKernel<'a, const ELL_KIND: u8, T: FloatSlice + ?Sized> {
    lat1: &'a T,
    lon1: &'a T,
    azi: &'a T,
    s12: &'a T,
    ell: &'a EllipsoidParams,
    lo: usize,
    hi: usize,
    out_lat2: &'a mut [f64],
    out_lon2: &'a mut [f64],
}

impl<const ELL_KIND: u8, T: FloatSlice + ?Sized> SimdKernel for DirChunkKernel<'_, ELL_KIND, T> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        eval_dir_chunk_simd::<ELL_KIND, S, T>(
            self.lat1,
            self.lon1,
            self.azi,
            self.s12,
            self.ell,
            self.lo,
            self.hi,
            self.out_lat2,
            self.out_lon2,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dispatch_dir_chunk<T: FloatSlice + ?Sized>(
    lat1: &T,
    lon1: &T,
    azi: &T,
    s12: &T,
    ell: &EllipsoidParams,
    is_wgs84: bool,
    lo: usize,
    hi: usize,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
) {
    if is_wgs84 {
        dispatch(DirChunkKernel::<ELL_WGS84, T> {
            lat1,
            lon1,
            azi,
            s12,
            ell,
            lo,
            hi,
            out_lat2,
            out_lon2,
        });
    } else if ell.is_sphere {
        dispatch(DirChunkKernel::<ELL_SPHERE, T> {
            lat1,
            lon1,
            azi,
            s12,
            ell,
            lo,
            hi,
            out_lat2,
            out_lon2,
        });
    } else {
        dispatch(DirChunkKernel::<ELL_CUSTOM, T> {
            lat1,
            lon1,
            azi,
            s12,
            ell,
            lo,
            hi,
            out_lat2,
            out_lon2,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn run_inv_batch<T: FloatSlice + ?Sized>(
    lat1: &T,
    lon1: &T,
    lat2: &T,
    lon2: &T,
    ell: &EllipsoidParams,
    is_wgs84: bool,
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(out_azi.len())
        .min(out_s12.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        let (az, s) = if is_wgs84 {
            rhumb_inverse_scalar(
                lat1.get_f64(0),
                lon1.get_f64(0),
                lat2.get_f64(0),
                lon2.get_f64(0),
            )
        } else {
            rhumb_inverse_ellipsoid_scalar(
                lat1.get_f64(0),
                lon1.get_f64(0),
                lat2.get_f64(0),
                lon2.get_f64(0),
                ell,
            )
        };
        out_azi[0] = az;
        out_s12[0] = s;
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_azi[..n]
                .par_chunks_mut(tile)
                .zip(out_s12[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (az_blk, s_blk))| {
                    let lo = c * tile;
                    let hi = lo + az_blk.len();
                    dispatch_inv_chunk::<MODE_BOTH, T>(
                        lat1,
                        lon1,
                        lat2,
                        lon2,
                        ell,
                        is_wgs84,
                        lo,
                        hi,
                        Some(az_blk),
                        Some(s_blk),
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_inv_chunk::<MODE_BOTH, T>(
            lat1,
            lon1,
            lat2,
            lon2,
            ell,
            is_wgs84,
            0,
            n,
            Some(&mut out_azi[..n]),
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
    ell: &EllipsoidParams,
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
        out_s12[0] = if is_wgs84 {
            rhumb_distance_scalar(
                lat1.get_f64(0),
                lon1.get_f64(0),
                lat2.get_f64(0),
                lon2.get_f64(0),
            )
        } else {
            rhumb_distance_ellipsoid_scalar(
                lat1.get_f64(0),
                lon1.get_f64(0),
                lat2.get_f64(0),
                lon2.get_f64(0),
                ell,
            )
        };
        return;
    }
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
                    dispatch_inv_chunk::<MODE_DIST, T>(
                        lat1,
                        lon1,
                        lat2,
                        lon2,
                        ell,
                        is_wgs84,
                        lo,
                        hi,
                        None,
                        Some(s_blk),
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_inv_chunk::<MODE_DIST, T>(
            lat1,
            lon1,
            lat2,
            lon2,
            ell,
            is_wgs84,
            0,
            n,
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
    ell: &EllipsoidParams,
    is_wgs84: bool,
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(out_azi.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        out_azi[0] = if is_wgs84 {
            rhumb_azimuth_scalar(
                lat1.get_f64(0),
                lon1.get_f64(0),
                lat2.get_f64(0),
                lon2.get_f64(0),
            )
        } else {
            rhumb_azimuth_ellipsoid_scalar(
                lat1.get_f64(0),
                lon1.get_f64(0),
                lat2.get_f64(0),
                lon2.get_f64(0),
                ell,
            )
        };
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_azi[..n]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, az_blk)| {
                    let lo = c * tile;
                    let hi = lo + az_blk.len();
                    dispatch_inv_chunk::<MODE_AZI, T>(
                        lat1,
                        lon1,
                        lat2,
                        lon2,
                        ell,
                        is_wgs84,
                        lo,
                        hi,
                        Some(az_blk),
                        None,
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_inv_chunk::<MODE_AZI, T>(
            lat1,
            lon1,
            lat2,
            lon2,
            ell,
            is_wgs84,
            0,
            n,
            Some(&mut out_azi[..n]),
            None,
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn run_dir_batch<T: FloatSlice + ?Sized>(
    lat1: &T,
    lon1: &T,
    azi: &T,
    s12: &T,
    ell: &EllipsoidParams,
    is_wgs84: bool,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(azi.len())
        .min(s12.len())
        .min(out_lat2.len())
        .min(out_lon2.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        let (la2, lo2) = if is_wgs84 {
            rhumb_direct_scalar(
                lat1.get_f64(0),
                lon1.get_f64(0),
                azi.get_f64(0),
                s12.get_f64(0),
            )
        } else {
            rhumb_direct_ellipsoid_scalar(
                lat1.get_f64(0),
                lon1.get_f64(0),
                azi.get_f64(0),
                s12.get_f64(0),
                ell,
            )
        };
        out_lat2[0] = la2;
        out_lon2[0] = lo2;
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_lat2[..n]
                .par_chunks_mut(tile)
                .zip(out_lon2[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (la_blk, lo_blk))| {
                    let lo = c * tile;
                    let hi = lo + la_blk.len();
                    dispatch_dir_chunk(lat1, lon1, azi, s12, ell, is_wgs84, lo, hi, la_blk, lo_blk);
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch_dir_chunk(
            lat1,
            lon1,
            azi,
            s12,
            ell,
            is_wgs84,
            0,
            n,
            &mut out_lat2[..n],
            &mut out_lon2[..n],
        );
    });
}

// ---------------------------------------------------------------------------
// Public WGS84 & Custom-Ellipsoid Elementwise Batch APIs (`f64` & `f32`)
// ---------------------------------------------------------------------------

/// SIMD + Rayon WGS84 inverse rhumb batch over `f64` slices.
pub fn rhumb_inverse_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_inv_batch(
        lat1,
        lon1,
        lat2,
        lon2,
        &EllipsoidParams::WGS84,
        true,
        out_azi,
        out_s12,
        opts,
    );
}

/// SIMD + Rayon WGS84 inverse rhumb batch widening `f32` inputs in-register to `f64`.
pub fn rhumb_inverse_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_inv_batch(
        lat1,
        lon1,
        lat2,
        lon2,
        &EllipsoidParams::WGS84,
        true,
        out_azi,
        out_s12,
        opts,
    );
}

/// SIMD + Rayon WGS84 distance-only rhumb batch over `f64` slices.
pub fn rhumb_distance_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_dist_batch(
        lat1,
        lon1,
        lat2,
        lon2,
        &EllipsoidParams::WGS84,
        true,
        out_s12,
        opts,
    );
}

/// SIMD + Rayon WGS84 distance-only rhumb batch widening `f32` inputs in-register.
pub fn rhumb_distance_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_dist_batch(
        lat1,
        lon1,
        lat2,
        lon2,
        &EllipsoidParams::WGS84,
        true,
        out_s12,
        opts,
    );
}

/// SIMD + Rayon WGS84 azimuth-only rhumb batch over `f64` slices.
pub fn rhumb_azimuth_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    run_azi_batch(
        lat1,
        lon1,
        lat2,
        lon2,
        &EllipsoidParams::WGS84,
        true,
        out_azi,
        opts,
    );
}

/// SIMD + Rayon WGS84 azimuth-only rhumb batch widening `f32` inputs in-register.
pub fn rhumb_azimuth_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    run_azi_batch(
        lat1,
        lon1,
        lat2,
        lon2,
        &EllipsoidParams::WGS84,
        true,
        out_azi,
        opts,
    );
}

/// SIMD + Rayon WGS84 direct rhumb batch over `f64` slices.
pub fn rhumb_direct_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    azi: &[f64],
    s12: &[f64],
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_batch(
        lat1,
        lon1,
        azi,
        s12,
        &EllipsoidParams::WGS84,
        true,
        out_lat2,
        out_lon2,
        opts,
    );
}

/// SIMD + Rayon WGS84 direct rhumb batch widening `f32` inputs in-register.
pub fn rhumb_direct_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    azi: &[f32],
    s12: &[f32],
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_batch(
        lat1,
        lon1,
        azi,
        s12,
        &EllipsoidParams::WGS84,
        true,
        out_lat2,
        out_lon2,
        opts,
    );
}

/// SIMD + Rayon custom-ellipsoid inverse rhumb batch over `f64` slices.
#[allow(clippy::too_many_arguments)]
pub fn rhumb_inverse_ellipsoid_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    ell: &EllipsoidParams,
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_inv_batch(lat1, lon1, lat2, lon2, ell, false, out_azi, out_s12, opts);
}

/// SIMD + Rayon custom-ellipsoid inverse rhumb batch widening `f32` inputs in-register.
#[allow(clippy::too_many_arguments)]
pub fn rhumb_inverse_ellipsoid_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    ell: &EllipsoidParams,
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_inv_batch(lat1, lon1, lat2, lon2, ell, false, out_azi, out_s12, opts);
}

/// SIMD + Rayon custom-ellipsoid distance-only rhumb batch over `f64` slices.
pub fn rhumb_distance_ellipsoid_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    ell: &EllipsoidParams,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_dist_batch(lat1, lon1, lat2, lon2, ell, false, out_s12, opts);
}

/// SIMD + Rayon custom-ellipsoid distance-only rhumb batch widening `f32` inputs.
pub fn rhumb_distance_ellipsoid_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    ell: &EllipsoidParams,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_dist_batch(lat1, lon1, lat2, lon2, ell, false, out_s12, opts);
}

/// SIMD + Rayon custom-ellipsoid azimuth-only rhumb batch over `f64` slices.
pub fn rhumb_azimuth_ellipsoid_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    ell: &EllipsoidParams,
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    run_azi_batch(lat1, lon1, lat2, lon2, ell, false, out_azi, opts);
}

/// SIMD + Rayon custom-ellipsoid azimuth-only rhumb batch widening `f32` inputs.
pub fn rhumb_azimuth_ellipsoid_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: &[f32],
    lon2: &[f32],
    ell: &EllipsoidParams,
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    run_azi_batch(lat1, lon1, lat2, lon2, ell, false, out_azi, opts);
}

/// SIMD + Rayon custom-ellipsoid direct rhumb batch over `f64` slices.
#[allow(clippy::too_many_arguments)]
pub fn rhumb_direct_ellipsoid_batch_f64(
    lat1: &[f64],
    lon1: &[f64],
    azi: &[f64],
    s12: &[f64],
    ell: &EllipsoidParams,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_batch(lat1, lon1, azi, s12, ell, false, out_lat2, out_lon2, opts);
}

/// SIMD + Rayon custom-ellipsoid direct rhumb batch widening `f32` inputs.
#[allow(clippy::too_many_arguments)]
pub fn rhumb_direct_ellipsoid_batch_f32(
    lat1: &[f32],
    lon1: &[f32],
    azi: &[f32],
    s12: &[f32],
    ell: &EllipsoidParams,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_batch(lat1, lon1, azi, s12, ell, false, out_lat2, out_lon2, opts);
}

// ---------------------------------------------------------------------------
// Broadcast-Hoisted SIMD 1 -> K & K -> 1 WGS84 Kernels
// ---------------------------------------------------------------------------

#[inline(always)]
fn hoisted_inv_lanes_simd<S: SimdF64>(
    fixed: &PrecompWgs84Vertex,
    fixed_is_start: bool,
    v_la: S,
    v_lo: S,
    mode: InvMode,
) -> (S, S, S::Mask) {
    let d2r = S::splat(DEG2RAD);
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let half = S::splat(0.5);
    let rq_v = S::splat(WGS84_RQ);
    let f_la = S::splat(fixed.lat);
    let f_lo = S::splat(fixed.lon);
    let f_y = S::splat(fixed.y);
    let f_x = S::splat(fixed.x);
    let f_c2 = S::splat(fixed.c2);
    let f_xy = S::splat(fixed.xy);
    let f_inv_xc = S::splat(fixed.inv_xc);

    let (la1, lo1, la2, lo2) = if fixed_is_start {
        (f_la, f_lo, v_la, v_lo)
    } else {
        (v_la, v_lo, f_la, f_lo)
    };
    let (fast, dlon) = inv_fast_mask(la1, lo1, la2, lo2);
    if !S::any_true(fast) {
        return (zero, zero, fast);
    }

    let safe_var_la = if fixed.lat >= 0.0 {
        S::splat(-10.0)
    } else {
        S::splat(10.0)
    };
    let (v_la_s, dlon_s) = if S::all_true(fast) {
        (v_la, dlon)
    } else {
        (
            S::select(fast, v_la, safe_var_la),
            S::select(fast, dlon, S::splat(10.0)),
        )
    };
    let phi12 = if fixed_is_start {
        v_la_s.sub(f_la)
    } else {
        f_la.sub(v_la_s)
    }
    .mul(d2r);
    let lam12 = dlon_s.mul(d2r);

    let (v_y, v_x) = sincosd_lat_simd(v_la_s);
    let (y1, x1, y2, x2) = if fixed_is_start {
        (f_y, f_x, v_y, v_x)
    } else {
        (v_y, v_x, f_y, f_x)
    };
    let half_phi12 = half.mul(phi12);
    let d2q = half_phi12.mul(half_phi12);
    let dsinc = dsinc_from_cs_simd(y1, x1, y2, x2, phi12, d2q.mul(S::splat(4.0)));

    let v_c2 = v_x.sub(v_y).mul(v_x.add(v_y));
    let v_xy = v_x.mul(v_y);
    let v_xc = convert_aux_cos_simd(C_CHI_PHI, v_y, v_x, v_c2, v_xy);

    let sin_sum = y1.fma(x2, x1.mul(y2));
    let cos_sum = y1.fnmadd(y2, x1.mul(x2));
    let x_bar = f_c2.add(v_c2);
    let dx = S::splat(-4.0).mul(sin_sum).mul(dsinc);
    let d2q_dx = d2q.mul(dx);
    let z_bar = f_xy.add(v_xy);
    let dz = S::splat(2.0).mul(cos_sum).mul(dsinc);

    let mu12 = if mode != InvMode::AzimuthOnly {
        let d_mu = dclenshaw_eval6_simd(C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz);
        let half_mu = half_phi12.fma(d_mu, half_phi12);
        half_mu.add(half_mu)
    } else {
        half_phi12
    };
    let d_chi = dclenshaw_eval6_simd(C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz);
    let half_chi12 = half_phi12.fma(d_chi, half_phi12);
    let (t_num, t_den) = tan_half_chi_num_den(half_chi12);
    let psi12 = asinh_fast(f_inv_xc.fma(v_xc, one).mul(t_num).div(v_xc.mul(t_den)));

    let azi_v = if mode != InvMode::DistanceOnly {
        atan2d_wrap360_simd(lam12, psi12)
    } else {
        zero
    };
    let s12_v = if mode != InvMode::AzimuthOnly {
        let hypot = lam12.fma(lam12, psi12.mul(psi12)).sqrt();
        rq_v.mul(hypot).mul(mu12.div(psi12).abs())
    } else {
        zero
    };
    (azi_v, s12_v, fast)
}

#[inline(always)]
fn hoisted_inv_scalar_fallback(
    fixed: &PrecompWgs84Vertex,
    fixed_is_start: bool,
    var_lat: f64,
    var_lon: f64,
    mode: InvMode,
) -> (f64, f64) {
    let v_var = PrecompWgs84Vertex::new(var_lat, var_lon);
    let (v1, v2) = if fixed_is_start {
        (fixed, &v_var)
    } else {
        (&v_var, fixed)
    };
    match mode {
        InvMode::Both => inv_from_precomp(v1, v2),
        InvMode::DistanceOnly => (0.0, dist_from_precomp(v1, v2)),
        InvMode::AzimuthOnly => (azi_from_precomp(v1, v2), 0.0),
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_hoisted_inv_chunk_simd<S: SimdF64, T: FloatSlice + ?Sized>(
    fixed: &PrecompWgs84Vertex,
    fixed_is_start: bool,
    lats: &T,
    lons: &T,
    mode: InvMode,
    lo: usize,
    hi: usize,
    mut out_azi: Option<&mut [f64]>,
    mut out_s12: Option<&mut [f64]>,
) {
    let lanes = S::LANES;
    debug_assert!(lanes <= 8);
    let all_bits = all_lanes_mask::<S>();
    let n = hi - lo;
    let vec_end = (n / lanes) * lanes;

    let fixed_fast = fixed.lat.abs() <= 89.9 && fixed.lon.abs() <= 360.0;
    if !fixed_fast {
        for off in 0..n {
            let idx = lo + off;
            let (az, s) = hoisted_inv_scalar_fallback(
                fixed,
                fixed_is_start,
                lats.get_f64(idx),
                lons.get_f64(idx),
                mode,
            );
            if let Some(ref mut oa) = out_azi {
                oa[off] = az;
            }
            if let Some(ref mut os) = out_s12 {
                os[off] = s;
            }
        }
        return;
    }

    let mut off = 0;
    while off < vec_end {
        let base = lo + off;
        let v_la = lats.load_simd::<S>(base);
        let v_lo = lons.load_simd::<S>(base);
        let (azi_v, s12_v, fast) =
            hoisted_inv_lanes_simd::<S>(fixed, fixed_is_start, v_la, v_lo, mode);
        let bits = S::bitmask(fast);

        if bits != 0 {
            if let Some(ref mut oa) = out_azi {
                azi_v.store_unaligned(&mut oa[off..]);
            }
            if let Some(ref mut os) = out_s12 {
                s12_v.store_unaligned(&mut os[off..]);
            }
        }
        if bits != all_bits {
            let mut bad = (!bits) & all_bits;
            while bad != 0 {
                let k = bad.trailing_zeros() as usize;
                let idx = base + k;
                let (az, s) = hoisted_inv_scalar_fallback(
                    fixed,
                    fixed_is_start,
                    lats.get_f64(idx),
                    lons.get_f64(idx),
                    mode,
                );
                if let Some(ref mut oa) = out_azi {
                    oa[off + k] = az;
                }
                if let Some(ref mut os) = out_s12 {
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
        let (azi_v, s12_v, fast) =
            hoisted_inv_lanes_simd::<S>(fixed, fixed_is_start, v_la, v_lo, mode);
        let bits = S::bitmask(fast) & rem_mask;
        if bits != 0 {
            if let Some(ref mut oa) = out_azi {
                let mut tmp = [0.0_f64; 8];
                azi_v.store_unaligned(&mut tmp);
                oa[off..n].copy_from_slice(&tmp[..rem]);
            }
            if let Some(ref mut os) = out_s12 {
                let mut tmp = [0.0_f64; 8];
                s12_v.store_unaligned(&mut tmp);
                os[off..n].copy_from_slice(&tmp[..rem]);
            }
        }
        let mut bad = (!bits) & rem_mask;
        while bad != 0 {
            let k = bad.trailing_zeros() as usize;
            let (az, s) =
                hoisted_inv_scalar_fallback(fixed, fixed_is_start, b_la[k], b_lo[k], mode);
            if let Some(ref mut oa) = out_azi {
                oa[off + k] = az;
            }
            if let Some(ref mut os) = out_s12 {
                os[off + k] = s;
            }
            bad &= bad - 1;
        }
    }
}

struct HoistedInvKernel<'a, T: FloatSlice + ?Sized> {
    fixed: &'a PrecompWgs84Vertex,
    fixed_is_start: bool,
    lats: &'a T,
    lons: &'a T,
    mode: InvMode,
    lo: usize,
    hi: usize,
    out_azi: Option<&'a mut [f64]>,
    out_s12: Option<&'a mut [f64]>,
}

impl<T: FloatSlice + ?Sized> SimdKernel for HoistedInvKernel<'_, T> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        eval_hoisted_inv_chunk_simd::<S, T>(
            self.fixed,
            self.fixed_is_start,
            self.lats,
            self.lons,
            self.mode,
            self.lo,
            self.hi,
            self.out_azi,
            self.out_s12,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_hoisted_inv<T: FloatSlice + ?Sized>(
    fixed_lat: f64,
    fixed_lon: f64,
    fixed_is_start: bool,
    lats: &T,
    lons: &T,
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let n = lats
        .len()
        .min(lons.len())
        .min(out_azi.len())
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
        let (az, s) = rhumb_inverse_scalar(la1, lo1, la2, lo2);
        out_azi[0] = az;
        out_s12[0] = s;
        return;
    }
    let fixed = PrecompWgs84Vertex::new(fixed_lat, fixed_lon);
    if !fixed.valid {
        out_azi[..n].fill(f64::NAN);
        out_s12[..n].fill(f64::NAN);
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_azi[..n]
                .par_chunks_mut(tile)
                .zip(out_s12[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (az_blk, s_blk))| {
                    let lo = c * tile;
                    let hi = lo + az_blk.len();
                    dispatch(HoistedInvKernel {
                        fixed: &fixed,
                        fixed_is_start,
                        lats,
                        lons,
                        mode: InvMode::Both,
                        lo,
                        hi,
                        out_azi: Some(az_blk),
                        out_s12: Some(s_blk),
                    });
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch(HoistedInvKernel {
            fixed: &fixed,
            fixed_is_start,
            lats,
            lons,
            mode: InvMode::Both,
            lo: 0,
            hi: n,
            out_azi: Some(&mut out_azi[..n]),
            out_s12: Some(&mut out_s12[..n]),
        });
    });
}

fn run_hoisted_dist<T: FloatSlice + ?Sized>(
    fixed_lat: f64,
    fixed_lon: f64,
    fixed_is_start: bool,
    lats: &T,
    lons: &T,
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
        out_s12[0] = rhumb_distance_scalar(la1, lo1, la2, lo2);
        return;
    }
    let fixed = PrecompWgs84Vertex::new(fixed_lat, fixed_lon);
    if !fixed.valid {
        out_s12[..n].fill(f64::NAN);
        return;
    }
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
                    dispatch(HoistedInvKernel {
                        fixed: &fixed,
                        fixed_is_start,
                        lats,
                        lons,
                        mode: InvMode::DistanceOnly,
                        lo,
                        hi,
                        out_azi: None,
                        out_s12: Some(s_blk),
                    });
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch(HoistedInvKernel {
            fixed: &fixed,
            fixed_is_start,
            lats,
            lons,
            mode: InvMode::DistanceOnly,
            lo: 0,
            hi: n,
            out_azi: None,
            out_s12: Some(&mut out_s12[..n]),
        });
    });
}

fn run_hoisted_azi<T: FloatSlice + ?Sized>(
    fixed_lat: f64,
    fixed_lon: f64,
    fixed_is_start: bool,
    lats: &T,
    lons: &T,
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    let n = lats.len().min(lons.len()).min(out_azi.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        let (la1, lo1, la2, lo2) = if fixed_is_start {
            (fixed_lat, fixed_lon, lats.get_f64(0), lons.get_f64(0))
        } else {
            (lats.get_f64(0), lons.get_f64(0), fixed_lat, fixed_lon)
        };
        out_azi[0] = rhumb_azimuth_scalar(la1, lo1, la2, lo2);
        return;
    }
    let fixed = PrecompWgs84Vertex::new(fixed_lat, fixed_lon);
    if !fixed.valid {
        out_azi[..n].fill(f64::NAN);
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_azi[..n]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, az_blk)| {
                    let lo = c * tile;
                    let hi = lo + az_blk.len();
                    dispatch(HoistedInvKernel {
                        fixed: &fixed,
                        fixed_is_start,
                        lats,
                        lons,
                        mode: InvMode::AzimuthOnly,
                        lo,
                        hi,
                        out_azi: Some(az_blk),
                        out_s12: None,
                    });
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch(HoistedInvKernel {
            fixed: &fixed,
            fixed_is_start,
            lats,
            lons,
            mode: InvMode::AzimuthOnly,
            lo: 0,
            hi: n,
            out_azi: Some(&mut out_azi[..n]),
            out_s12: None,
        });
    });
}

/// Broadcast-hoisted `1 -> K` WGS84 inverse (`f64`).
pub fn rhumb_inverse_1tok_f64(
    lat1: f64,
    lon1: f64,
    lat2: &[f64],
    lon2: &[f64],
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(lat1, lon1, true, lat2, lon2, out_azi, out_s12, opts);
}

/// Broadcast-hoisted `1 -> K` WGS84 inverse (`f32`).
pub fn rhumb_inverse_1tok_f32(
    lat1: f64,
    lon1: f64,
    lat2: &[f32],
    lon2: &[f32],
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(lat1, lon1, true, lat2, lon2, out_azi, out_s12, opts);
}

/// Broadcast-hoisted `1 -> K` WGS84 distance (`f64`).
pub fn rhumb_distance_1tok_f64(
    lat1: f64,
    lon1: f64,
    lat2: &[f64],
    lon2: &[f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(lat1, lon1, true, lat2, lon2, out_s12, opts);
}

/// Broadcast-hoisted `1 -> K` WGS84 distance (`f32`).
pub fn rhumb_distance_1tok_f32(
    lat1: f64,
    lon1: f64,
    lat2: &[f32],
    lon2: &[f32],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(lat1, lon1, true, lat2, lon2, out_s12, opts);
}

/// Broadcast-hoisted `1 -> K` WGS84 azimuth (`f64`).
pub fn rhumb_azimuth_1tok_f64(
    lat1: f64,
    lon1: f64,
    lat2: &[f64],
    lon2: &[f64],
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(lat1, lon1, true, lat2, lon2, out_azi, opts);
}

/// Broadcast-hoisted `1 -> K` WGS84 azimuth (`f32`).
pub fn rhumb_azimuth_1tok_f32(
    lat1: f64,
    lon1: f64,
    lat2: &[f32],
    lon2: &[f32],
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(lat1, lon1, true, lat2, lon2, out_azi, opts);
}

/// Broadcast-hoisted `K -> 1` WGS84 inverse (`f64`).
pub fn rhumb_inverse_kto1_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: f64,
    lon2: f64,
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(lat2, lon2, false, lat1, lon1, out_azi, out_s12, opts);
}

/// Broadcast-hoisted `K -> 1` WGS84 inverse (`f32`).
pub fn rhumb_inverse_kto1_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: f64,
    lon2: f64,
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_inv(lat2, lon2, false, lat1, lon1, out_azi, out_s12, opts);
}

/// Broadcast-hoisted `K -> 1` WGS84 distance (`f64`).
pub fn rhumb_distance_kto1_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: f64,
    lon2: f64,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(lat2, lon2, false, lat1, lon1, out_s12, opts);
}

/// Broadcast-hoisted `K -> 1` WGS84 distance (`f32`).
pub fn rhumb_distance_kto1_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: f64,
    lon2: f64,
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_dist(lat2, lon2, false, lat1, lon1, out_s12, opts);
}

/// Broadcast-hoisted `K -> 1` WGS84 azimuth (`f64`).
pub fn rhumb_azimuth_kto1_f64(
    lat1: &[f64],
    lon1: &[f64],
    lat2: f64,
    lon2: f64,
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(lat2, lon2, false, lat1, lon1, out_azi, opts);
}

/// Broadcast-hoisted `K -> 1` WGS84 azimuth (`f32`).
pub fn rhumb_azimuth_kto1_f32(
    lat1: &[f32],
    lon1: &[f32],
    lat2: f64,
    lon2: f64,
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    run_hoisted_azi(lat2, lon2, false, lat1, lon1, out_azi, opts);
}

// ---------------------------------------------------------------------------
// Broadcast-Hoisted Direct 1 -> K (hoisting start point once!)
// ---------------------------------------------------------------------------

#[inline(always)]
fn dir_1tok_lanes_simd<S: SimdF64>(
    start: &PrecompWgs84DirectStart,
    az: S,
    dist: S,
) -> (S, S, S::Mask) {
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let half = S::splat(0.5);
    let one_five = S::splat(1.5);
    let r2d = S::splat(RAD2DEG);
    let inv_rq = S::splat(1.0 / WGS84_RQ);
    let ym1_v = S::splat(start.y_mu1);
    let xm1_v = S::splat(start.x_mu1);
    let c2_m1_v = S::splat(start.c2_mu1);
    let xy_m1_v = S::splat(start.xy_mu1);
    let inv_xc1_v = S::splat(start.inv_xc1);
    let lo1_v = S::splat(start.lon1_w);

    let m_in = S::mask_and(
        az.abs().cmp_le(S::splat(360.0)),
        S::mask_and(dist.is_finite(), dist.cmp_ne(zero)),
    );
    if !S::any_true(m_in) {
        return (zero, zero, m_in);
    }
    let (az_s, dist_s) = if S::all_true(m_in) {
        (az, dist)
    } else {
        (
            S::select(m_in, az, S::splat(45.0)),
            S::select(m_in, dist, S::splat(1_000.0)),
        )
    };
    let (s_azi, c_azi) = sincosd_simd(az_s);
    let mu12 = dist_s.mul(c_azi).mul(inv_rq);
    let abs_mu12 = mu12.abs();
    let fast = S::mask_and(
        m_in,
        S::mask_and(
            S::mask_and(
                abs_mu12.cmp_lt(S::splat(MAX_MU12)),
                abs_mu12.cmp_ge(S::splat(1e-100)),
            ),
            S::mask_and(s_azi.cmp_ne(zero), c_azi.cmp_ne(zero)),
        ),
    );
    if !S::any_true(fast) {
        return (zero, zero, fast);
    }
    let (mu12_s, c_azi_s, s_azi_s) = if S::all_true(fast) {
        (mu12, c_azi, s_azi)
    } else {
        (
            S::select(fast, mu12, S::splat(0.01)),
            S::select(fast, c_azi, S::splat(core::f64::consts::FRAC_1_SQRT_2)),
            S::select(fast, s_azi, S::splat(core::f64::consts::FRAC_1_SQRT_2)),
        )
    };

    let t_azi = s_azi_s.div(c_azi_s);
    let (s_m, c_m) = sincos_mu12(mu12_s);
    let mut y_mu2 = xm1_v.fma(s_m, ym1_v.mul(c_m));
    let mut x_mu2 = ym1_v.fnmadd(s_m, xm1_v.mul(c_m)).max(zero);
    let inv_r = half.fnmadd(x_mu2.fma(x_mu2, y_mu2.mul(y_mu2)), one_five);
    y_mu2 = y_mu2.mul(inv_r);
    x_mu2 = x_mu2.mul(inv_r);

    let half_mu12 = half.mul(mu12_s);
    let d2q = half_mu12.mul(half_mu12);
    let dsinc = dsinc_from_cs_simd(ym1_v, xm1_v, y_mu2, x_mu2, mu12_s, d2q.mul(S::splat(4.0)));

    let c2_m2 = x_mu2.sub(y_mu2).mul(x_mu2.add(y_mu2));
    let xy_m2 = x_mu2.mul(y_mu2);
    let (y_phi2, x_phi2) = convert_aux_simd(C_PHI_MU, y_mu2, x_mu2, c2_m2, xy_m2);
    let lat2_v = atan2d_lat_simd(y_phi2, x_phi2);

    let xc2 = convert_aux_cos_simd(C_CHI_MU, y_mu2, x_mu2, c2_m2, xy_m2);
    let sin_sum = ym1_v.fma(x_mu2, xm1_v.mul(y_mu2));
    let cos_sum = ym1_v.fnmadd(y_mu2, xm1_v.mul(x_mu2));
    let x_bar = c2_m1_v.add(c2_m2);
    let dx = S::splat(-4.0).mul(sin_sum).mul(dsinc);
    let d2q_dx = d2q.mul(dx);
    let z_bar = xy_m1_v.add(xy_m2);
    let dz = S::splat(2.0).mul(cos_sum).mul(dsinc);

    let d_mc = dclenshaw_eval6_simd(C_CHI_MU, x_bar, dx, d2q_dx, z_bar, dz);
    let half_chi12 = half_mu12.fma(d_mc, half_mu12);
    let (t_num, t_den) = tan_half_chi_num_den(half_chi12);
    let psi12 = asinh_fast(fused_ratio(inv_xc1_v.fma(xc2, one), t_num, xc2, t_den));
    let dlon_deg = psi12.mul(t_azi).mul(r2d);
    // The lines that end before the pole
    let final_mask = S::mask_and(
        S::mask_and(fast, x_mu2.cmp_gt(S::splat(1e-9))),
        dlon_deg.abs().cmp_lt(S::splat(1e12)),
    );
    let lon2_v = add_lon_wrap180_simd(lo1_v, dlon_deg);
    (lat2_v, lon2_v, final_mask)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_dir_1tok_chunk_simd<S: SimdF64, T: FloatSlice + ?Sized>(
    start: &PrecompWgs84DirectStart,
    azi: &T,
    s12: &T,
    lo: usize,
    hi: usize,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
) {
    let lanes = S::LANES;
    debug_assert!(lanes <= 8);
    let all_bits = all_lanes_mask::<S>();
    let n = hi - lo;
    let vec_end = (n / lanes) * lanes;

    if start.lat1.abs() > 89.9 {
        for off in 0..n {
            let idx = lo + off;
            let (la2, lo2) = start.step(azi.get_f64(idx), s12.get_f64(idx));
            out_lat2[off] = la2;
            out_lon2[off] = lo2;
        }
        return;
    }

    let mut off = 0;
    while off < vec_end {
        let base = lo + off;
        let az = azi.load_simd::<S>(base);
        let dist = s12.load_simd::<S>(base);
        let (lat2_v, lon2_v, final_mask) = dir_1tok_lanes_simd::<S>(start, az, dist);
        let final_bits = S::bitmask(final_mask);

        if final_bits != 0 {
            lat2_v.store_unaligned(&mut out_lat2[off..]);
            lon2_v.store_unaligned(&mut out_lon2[off..]);
        }
        if final_bits != all_bits {
            let mut bad = (!final_bits) & all_bits;
            while bad != 0 {
                let k = bad.trailing_zeros() as usize;
                let idx = base + k;
                let (la2, lo2) = start.step(azi.get_f64(idx), s12.get_f64(idx));
                out_lat2[off + k] = la2;
                out_lon2[off + k] = lo2;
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
        let mut b_az = [azi.get_f64(base); 8];
        let mut b_s12 = [s12.get_f64(base); 8];
        for k in 1..rem {
            let idx = base + k;
            b_az[k] = azi.get_f64(idx);
            b_s12[k] = s12.get_f64(idx);
        }
        let az_v = S::load_unaligned(&b_az);
        let s12_v = S::load_unaligned(&b_s12);
        let (lat2_v, lon2_v, final_mask) = dir_1tok_lanes_simd::<S>(start, az_v, s12_v);
        let final_bits = S::bitmask(final_mask) & rem_mask;
        if final_bits != 0 {
            let mut tmp = [0.0_f64; 8];
            lat2_v.store_unaligned(&mut tmp);
            out_lat2[off..n].copy_from_slice(&tmp[..rem]);
            lon2_v.store_unaligned(&mut tmp);
            out_lon2[off..n].copy_from_slice(&tmp[..rem]);
        }
        let mut bad = (!final_bits) & rem_mask;
        while bad != 0 {
            let k = bad.trailing_zeros() as usize;
            let (la2, lo2) = start.step(b_az[k], b_s12[k]);
            out_lat2[off + k] = la2;
            out_lon2[off + k] = lo2;
            bad &= bad - 1;
        }
    }
}

struct Dir1ToKKernel<'a, T: FloatSlice + ?Sized> {
    start: &'a PrecompWgs84DirectStart,
    azi: &'a T,
    s12: &'a T,
    lo: usize,
    hi: usize,
    out_lat2: &'a mut [f64],
    out_lon2: &'a mut [f64],
}

impl<T: FloatSlice + ?Sized> SimdKernel for Dir1ToKKernel<'_, T> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        eval_dir_1tok_chunk_simd::<S, T>(
            self.start,
            self.azi,
            self.s12,
            self.lo,
            self.hi,
            self.out_lat2,
            self.out_lon2,
        );
    }
}

fn run_dir_1tok<T: FloatSlice + ?Sized>(
    lat1: f64,
    lon1: f64,
    azi: &T,
    s12: &T,
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    opts: ExecOpts,
) {
    let n = azi
        .len()
        .min(s12.len())
        .min(out_lat2.len())
        .min(out_lon2.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        let (la2, lo2) = rhumb_direct_scalar(lat1, lon1, azi.get_f64(0), s12.get_f64(0));
        out_lat2[0] = la2;
        out_lon2[0] = lo2;
        return;
    }
    let start = PrecompWgs84DirectStart::new(lat1, lon1);
    if !start.valid {
        out_lat2[..n].fill(f64::NAN);
        out_lon2[..n].fill(f64::NAN);
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, 8, nt);
            out_lat2[..n]
                .par_chunks_mut(tile)
                .zip(out_lon2[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (la_blk, lo_blk))| {
                    let lo = c * tile;
                    let hi = lo + la_blk.len();
                    dispatch(Dir1ToKKernel {
                        start: &start,
                        azi,
                        s12,
                        lo,
                        hi,
                        out_lat2: la_blk,
                        out_lon2: lo_blk,
                    });
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch(Dir1ToKKernel {
            start: &start,
            azi,
            s12,
            lo: 0,
            hi: n,
            out_lat2: &mut out_lat2[..n],
            out_lon2: &mut out_lon2[..n],
        });
    });
}

/// Broadcast-hoisted `1 -> K` WGS84 direct (`f64`).
pub fn rhumb_direct_1tok_f64(
    lat1: f64,
    lon1: f64,
    azi: &[f64],
    s12: &[f64],
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_1tok(lat1, lon1, azi, s12, out_lat2, out_lon2, opts);
}

/// Broadcast-hoisted `1 -> K` WGS84 direct (`f32`).
pub fn rhumb_direct_1tok_f32(
    lat1: f64,
    lon1: f64,
    azi: &[f32],
    s12: &[f32],
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    opts: ExecOpts,
) {
    run_dir_1tok(lat1, lon1, azi, s12, out_lat2, out_lon2, opts);
}

/// Broadcast-hoisted `1 -> K` WGS84 direct with constant azimuth (`f64`).
pub fn rhumb_direct_1tok_const_azi_f64(
    lat1: f64,
    lon1: f64,
    azi: f64,
    s12: &[f64],
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    opts: ExecOpts,
) {
    let state = pack_rhumb_line(lat1, lon1, azi);
    rhumb_line_pos_batch(s12, &state, out_lat2, out_lon2, opts);
}

/// Broadcast-hoisted `1 -> K` WGS84 direct with constant azimuth (`f32`).
pub fn rhumb_direct_1tok_const_azi_f32(
    lat1: f64,
    lon1: f64,
    azi: f64,
    s12: &[f32],
    out_lat2: &mut [f64],
    out_lon2: &mut [f64],
    opts: ExecOpts,
) {
    let state = pack_rhumb_line(lat1, lon1, azi);
    rhumb_line_pos_batch_f32(s12, &state, out_lat2, out_lon2, opts);
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{vec, vec::Vec};

    use super::*;

    #[test]
    fn simd_inverse_direct_parity_and_1t_mt_determinism() {
        let n = 4099; // non-multiple of 8 to test tail handling
        let mut la1 = Vec::with_capacity(n);
        let mut lo1 = Vec::with_capacity(n);
        let mut la2 = Vec::with_capacity(n);
        let mut lo2 = Vec::with_capacity(n);
        let mut azi_in = Vec::with_capacity(n);
        let mut s_in = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f64;
            la1.push(((t * 17.3) % 178.0) - 89.0);
            lo1.push(((t * 41.7) % 360.0) - 180.0);
            la2.push(((t * 23.1) % 178.0) - 89.0);
            lo2.push(((t * 53.9) % 360.0) - 180.0);
            azi_in.push((t * 37.1) % 360.0);
            s_in.push(100.0 + (t * 7919.0) % 5_000_000.0);
        }
        // Inject edge cases across lane boundaries
        la1[0] = 90.0;
        la2[0] = 90.0;
        la1[1] = 95.0;
        lo1[2] = f64::NAN;
        la1[3] = 45.0;
        la2[3] = 45.0;
        lo1[4] = -179.9;
        lo2[4] = 179.9;
        lo1[5] = 200.0;
        lo2[5] = 350.0; // [0, 360) NOAA grid in SIMD!
        la1[6] = 30.0;
        lo1[6] = 10.0;
        azi_in[6] = 90.0;
        s_in[6] = 1e300;
        la1[7] = 0.0;
        azi_in[7] = 0.0;
        s_in[7] = 20_000_000.0; // pole overshoot -> NaN

        let mut az_1t = vec![0.0; n];
        let mut s_1t = vec![0.0; n];
        let mut az_mt = vec![0.0; n];
        let mut s_mt = vec![0.0; n];
        let mut d_only = vec![0.0; n];
        let mut a_only = vec![0.0; n];

        rhumb_inverse_batch_f64(
            &la1,
            &lo1,
            &la2,
            &lo2,
            &mut az_1t,
            &mut s_1t,
            ExecOpts::SERIAL,
        );
        rhumb_inverse_batch_f64(
            &la1,
            &lo1,
            &la2,
            &lo2,
            &mut az_mt,
            &mut s_mt,
            ExecOpts::default(),
        );
        rhumb_distance_batch_f64(&la1, &lo1, &la2, &lo2, &mut d_only, ExecOpts::default());
        rhumb_azimuth_batch_f64(&la1, &lo1, &la2, &lo2, &mut a_only, ExecOpts::default());

        let mut max_s_err = 0.0_f64;
        let mut max_a_err = 0.0_f64;
        for i in 0..n {
            // Bit-exact 1T == MT determinism!
            assert_eq!(az_1t[i].to_bits(), az_mt[i].to_bits(), "az 1T!=MT at {i}");
            assert_eq!(s_1t[i].to_bits(), s_mt[i].to_bits(), "s12 1T!=MT at {i}");
            assert_eq!(d_only[i].to_bits(), s_1t[i].to_bits(), "dist!=inv at {i}");
            assert_eq!(a_only[i].to_bits(), az_1t[i].to_bits(), "azi!=inv at {i}");

            let (sc_az, sc_s) = rhumb_inverse_scalar(la1[i], lo1[i], la2[i], lo2[i]);
            if sc_s.is_nan() {
                assert!(s_1t[i].is_nan() && az_1t[i].is_nan());
            } else {
                max_s_err = max_s_err.max((s_1t[i] - sc_s).abs());
                let mut da = (az_1t[i] - sc_az).abs();
                if da > 180.0 {
                    da = 360.0 - da;
                }
                max_a_err = max_a_err.max(da);
            }
        }
        assert!(max_s_err < 2.5e-8, "max inverse s12 err = {max_s_err} m");
        assert!(max_a_err < 1e-11, "max inverse azi err = {max_a_err} deg");

        // Direct 1T == MT and scalar accuracy
        let mut dla_1t = vec![0.0; n];
        let mut dlo_1t = vec![0.0; n];
        let mut dla_mt = vec![0.0; n];
        let mut dlo_mt = vec![0.0; n];
        rhumb_direct_batch_f64(
            &la1,
            &lo1,
            &azi_in,
            &s_in,
            &mut dla_1t,
            &mut dlo_1t,
            ExecOpts::SERIAL,
        );
        rhumb_direct_batch_f64(
            &la1,
            &lo1,
            &azi_in,
            &s_in,
            &mut dla_mt,
            &mut dlo_mt,
            ExecOpts::default(),
        );
        for i in 0..n {
            assert_eq!(dla_1t[i].to_bits(), dla_mt[i].to_bits());
            assert_eq!(dlo_1t[i].to_bits(), dlo_mt[i].to_bits());
            let (sc_la, sc_lo) = rhumb_direct_scalar(la1[i], lo1[i], azi_in[i], s_in[i]);
            if sc_la.is_nan() {
                assert!(dla_1t[i].is_nan());
            } else {
                assert!((dla_1t[i] - sc_la).abs() < 1e-11, "direct lat err at {i}");
            }
            if sc_lo.is_nan() {
                assert!(dlo_1t[i].is_nan());
            } else {
                let mut dlo = (dlo_1t[i] - sc_lo).abs();
                if dlo > 180.0 {
                    dlo = 360.0 - dlo;
                }
                assert!(
                    dlo < 1e-10,
                    "direct lon err at {i}: {} vs {}",
                    dlo_1t[i],
                    sc_lo
                );
            }
        }

        // Sphere fast path SIMD parity
        let sphere = EllipsoidParams::new(6_371_000.0, 0.0).unwrap();
        let mut s_az = vec![0.0; 64];
        let mut s_d = vec![0.0; 64];
        rhumb_inverse_ellipsoid_batch_f64(
            &la1[..64],
            &lo1[..64],
            &la2[..64],
            &lo2[..64],
            &sphere,
            &mut s_az,
            &mut s_d,
            ExecOpts::SERIAL,
        );
        for i in 0..64 {
            let (ra, rs) = rhumb_inverse_ellipsoid_scalar(la1[i], lo1[i], la2[i], lo2[i], &sphere);
            if rs.is_nan() {
                assert!(s_d[i].is_nan() && s_az[i].is_nan());
            } else {
                assert!((s_d[i] - rs).abs() < 2.5e-8);
                assert!((s_az[i] - ra).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn f32_widening_hoisted_and_custom_ellipsoids() {
        let n = 523;
        let la1_f32: Vec<f32> = (0..n)
            .map(|i| (((i as f32) * 19.3) % 176.0) - 88.0)
            .collect();
        let lo1_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 37.7) % 359.0).collect(); // [0, 360) NOAA grid!
        let la2_f32: Vec<f32> = (0..n)
            .map(|i| (((i as f32) * 29.1) % 176.0) - 88.0)
            .collect();
        let lo2_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 43.9) % 359.0).collect();
        let az_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 31.3) % 360.0).collect();
        let s_f32: Vec<f32> = (0..n)
            .map(|i| 16.0 + ((i as f32) * 1319.0) % 2_000_000.0)
            .collect();

        // f32 widening batch inverse/distance/azimuth/direct vs f64 scalar on widened inputs
        let mut out_az = vec![0.0; n];
        let mut out_s = vec![0.0; n];
        let mut out_d = vec![0.0; n];
        let mut out_a = vec![0.0; n];
        rhumb_inverse_batch_f32(
            &la1_f32,
            &lo1_f32,
            &la2_f32,
            &lo2_f32,
            &mut out_az,
            &mut out_s,
            ExecOpts::default(),
        );
        rhumb_distance_batch_f32(
            &la1_f32,
            &lo1_f32,
            &la2_f32,
            &lo2_f32,
            &mut out_d,
            ExecOpts::default(),
        );
        rhumb_azimuth_batch_f32(
            &la1_f32,
            &lo1_f32,
            &la2_f32,
            &lo2_f32,
            &mut out_a,
            ExecOpts::default(),
        );
        for i in 0..n {
            assert_eq!(out_d[i].to_bits(), out_s[i].to_bits());
            assert_eq!(out_a[i].to_bits(), out_az[i].to_bits());
            let (ra, rs) = rhumb_inverse_scalar(
                f64::from(la1_f32[i]),
                f64::from(lo1_f32[i]),
                f64::from(la2_f32[i]),
                f64::from(lo2_f32[i]),
            );
            assert!((out_s[i] - rs).abs() < 2.5e-8);
            let mut da = (out_az[i] - ra).abs();
            if da > 180.0 {
                da = 360.0 - da;
            }
            assert!(da < 1e-11);
        }

        let mut d_la = vec![0.0; n];
        let mut d_lo = vec![0.0; n];
        rhumb_direct_batch_f32(
            &la1_f32,
            &lo1_f32,
            &az_f32,
            &s_f32,
            &mut d_la,
            &mut d_lo,
            ExecOpts::default(),
        );
        for i in 0..n {
            let (rl, ro) = rhumb_direct_scalar(
                f64::from(la1_f32[i]),
                f64::from(lo1_f32[i]),
                f64::from(az_f32[i]),
                f64::from(s_f32[i]),
            );
            if rl.is_nan() {
                assert!(d_la[i].is_nan(), "expected NaN lat at {i}, got {}", d_la[i]);
            } else {
                assert!(
                    (d_la[i] - rl).abs() < 1e-11,
                    "lat mismatch at {i}: {} vs {}",
                    d_la[i],
                    rl
                );
            }
            if ro.is_nan() {
                assert!(d_lo[i].is_nan(), "expected NaN lon at {i}, got {}", d_lo[i]);
            } else {
                let mut dlo = (d_lo[i] - ro).abs();
                if dlo > 180.0 {
                    dlo = 360.0 - dlo;
                }
                assert!(dlo < 1e-10, "lon mismatch at {i}: {} vs {}", d_lo[i], ro);
            }
        }

        // Broadcast-hoisted 1->K, K->1, direct 1->K, and direct 1->K const_azi (f64 & f32)
        let mut h_az = vec![0.0; n];
        let mut h_s = vec![0.0; n];
        let mut h_d = vec![0.0; n];
        let mut h_a = vec![0.0; n];
        rhumb_inverse_1tok_f32(
            36.85,
            -76.29,
            &la2_f32,
            &lo2_f32,
            &mut h_az,
            &mut h_s,
            ExecOpts::default(),
        );
        rhumb_distance_1tok_f32(
            36.85,
            -76.29,
            &la2_f32,
            &lo2_f32,
            &mut h_d,
            ExecOpts::default(),
        );
        rhumb_azimuth_1tok_f32(
            36.85,
            -76.29,
            &la2_f32,
            &lo2_f32,
            &mut h_a,
            ExecOpts::default(),
        );
        for i in 0..n {
            assert_eq!(h_d[i].to_bits(), h_s[i].to_bits());
            assert_eq!(h_a[i].to_bits(), h_az[i].to_bits());
            let (ra, rs) =
                rhumb_inverse_scalar(36.85, -76.29, f64::from(la2_f32[i]), f64::from(lo2_f32[i]));
            assert!((h_s[i] - rs).abs() < 2.5e-8);
            let mut da = (h_az[i] - ra).abs();
            if da > 180.0 {
                da = 360.0 - da;
            }
            assert!(da < 1e-11);
        }

        rhumb_inverse_kto1_f32(
            &la1_f32,
            &lo1_f32,
            36.85,
            -76.29,
            &mut h_az,
            &mut h_s,
            ExecOpts::default(),
        );
        rhumb_distance_kto1_f32(
            &la1_f32,
            &lo1_f32,
            36.85,
            -76.29,
            &mut h_d,
            ExecOpts::default(),
        );
        rhumb_azimuth_kto1_f32(
            &la1_f32,
            &lo1_f32,
            36.85,
            -76.29,
            &mut h_a,
            ExecOpts::default(),
        );
        for i in 0..n {
            assert_eq!(h_d[i].to_bits(), h_s[i].to_bits());
            assert_eq!(h_a[i].to_bits(), h_az[i].to_bits());
            let (ra, rs) =
                rhumb_inverse_scalar(f64::from(la1_f32[i]), f64::from(lo1_f32[i]), 36.85, -76.29);
            assert!((h_s[i] - rs).abs() < 2.5e-8);
            let mut da = (h_az[i] - ra).abs();
            if da > 180.0 {
                da = 360.0 - da;
            }
            assert!(da < 1e-11);
        }

        rhumb_direct_1tok_f32(
            36.85,
            -76.29,
            &az_f32,
            &s_f32,
            &mut d_la,
            &mut d_lo,
            ExecOpts::default(),
        );
        for i in 0..n {
            let (rl, ro) =
                rhumb_direct_scalar(36.85, -76.29, f64::from(az_f32[i]), f64::from(s_f32[i]));
            if rl.is_nan() {
                assert!(d_la[i].is_nan(), "expected NaN lat at {i}, got {}", d_la[i]);
            } else {
                assert!(
                    (d_la[i] - rl).abs() < 1e-11,
                    "lat mismatch at {i}: {} vs {}",
                    d_la[i],
                    rl
                );
            }
            if ro.is_nan() {
                assert!(d_lo[i].is_nan(), "expected NaN lon at {i}, got {}", d_lo[i]);
            } else {
                let mut dlo = (d_lo[i] - ro).abs();
                if dlo > 180.0 {
                    dlo = 360.0 - dlo;
                }
                assert!(dlo < 1e-10, "lon mismatch at {i}: {} vs {}", d_lo[i], ro);
            }
        }

        rhumb_direct_1tok_const_azi_f32(
            36.85,
            -76.29,
            57.5,
            &s_f32,
            &mut d_la,
            &mut d_lo,
            ExecOpts::default(),
        );
        for i in 0..n {
            let (rl, ro) = rhumb_direct_scalar(36.85, -76.29, 57.5, f64::from(s_f32[i]));
            if rl.is_nan() {
                assert!(d_la[i].is_nan(), "expected NaN lat at {i}, got {}", d_la[i]);
            } else {
                assert!(
                    (d_la[i] - rl).abs() < 1e-11,
                    "lat mismatch at {i}: {} vs {}",
                    d_la[i],
                    rl
                );
            }
            if ro.is_nan() {
                assert!(d_lo[i].is_nan(), "expected NaN lon at {i}, got {}", d_lo[i]);
            } else {
                let mut dlo = (d_lo[i] - ro).abs();
                if dlo > 180.0 {
                    dlo = 360.0 - dlo;
                }
                assert!(dlo < 1e-10, "lon mismatch at {i}: {} vs {}", d_lo[i], ro);
            }
        }

        // Custom ellipsoids: GRS80, Mars, Moon, FAI Sphere, prolate f=-1/300, max |f|=0.01
        let ellipsoids = [
            EllipsoidParams::from_inv_f(6_378_137.0, 298.257_222_101).unwrap(), // GRS80
            EllipsoidParams::from_inv_f(3_396_190.0, 169.894_447_223_611_8).unwrap(), // Mars
            EllipsoidParams::new(1_737_400.0, 0.0).unwrap(),                    // Moon
            EllipsoidParams::new(6_371_000.0, 0.0).unwrap(),                    // FAI Sphere
            EllipsoidParams::new(6_378_137.0, -1.0 / 300.0).unwrap(),           // Prolate
            EllipsoidParams::new(6_378_137.0, 0.01).unwrap(),                   // Extreme oblate
        ];
        for ell in &ellipsoids {
            let mut e_az = vec![0.0; 64];
            let mut e_s = vec![0.0; 64];
            let mut e_d = vec![0.0; 64];
            let mut e_a = vec![0.0; 64];
            let mut e_la = vec![0.0; 64];
            let mut e_lo = vec![0.0; 64];
            rhumb_inverse_ellipsoid_batch_f32(
                &la1_f32[..64],
                &lo1_f32[..64],
                &la2_f32[..64],
                &lo2_f32[..64],
                ell,
                &mut e_az,
                &mut e_s,
                ExecOpts::SERIAL,
            );
            rhumb_distance_ellipsoid_batch_f32(
                &la1_f32[..64],
                &lo1_f32[..64],
                &la2_f32[..64],
                &lo2_f32[..64],
                ell,
                &mut e_d,
                ExecOpts::SERIAL,
            );
            rhumb_azimuth_ellipsoid_batch_f32(
                &la1_f32[..64],
                &lo1_f32[..64],
                &la2_f32[..64],
                &lo2_f32[..64],
                ell,
                &mut e_a,
                ExecOpts::SERIAL,
            );
            rhumb_direct_ellipsoid_batch_f32(
                &la1_f32[..64],
                &lo1_f32[..64],
                &az_f32[..64],
                &s_f32[..64],
                ell,
                &mut e_la,
                &mut e_lo,
                ExecOpts::SERIAL,
            );
            for i in 0..64 {
                let (ra, rs) = rhumb_inverse_ellipsoid_scalar(
                    f64::from(la1_f32[i]),
                    f64::from(lo1_f32[i]),
                    f64::from(la2_f32[i]),
                    f64::from(lo2_f32[i]),
                    ell,
                );
                assert_eq!(e_d[i].to_bits(), e_s[i].to_bits());
                assert_eq!(e_a[i].to_bits(), e_az[i].to_bits());
                assert!((e_s[i] - rs).abs() < 2.5e-8);
                let mut da = (e_az[i] - ra).abs();
                if da > 180.0 {
                    da = 360.0 - da;
                }
                assert!(da < 1e-11);

                let (rl, ro) = rhumb_direct_ellipsoid_scalar(
                    f64::from(la1_f32[i]),
                    f64::from(lo1_f32[i]),
                    f64::from(az_f32[i]),
                    f64::from(s_f32[i]),
                    ell,
                );
                if rl.is_nan() {
                    assert!(e_la[i].is_nan(), "expected NaN ell lat at {i}");
                } else {
                    assert!(
                        (e_la[i] - rl).abs() < 1e-11,
                        "ell lat mismatch at {i}: {} vs {}",
                        e_la[i],
                        rl
                    );
                }
                if ro.is_nan() {
                    assert!(e_lo[i].is_nan(), "expected NaN ell lon at {i}");
                } else {
                    let mut dlo = (e_lo[i] - ro).abs();
                    if dlo > 180.0 {
                        dlo = 360.0 - dlo;
                    }
                    assert!(
                        dlo < 1e-10,
                        "ell lon mismatch at {i}: {} vs {}",
                        e_lo[i],
                        ro
                    );
                }
            }
        }

        // FAI Sphere s12 = 1e300 exact batch parity (30, 10, 90, 1e300) -> (30, -174)
        let fai = EllipsoidParams::new(6_371_000.0, 0.0).unwrap();
        let mut sla = [0.0; 8];
        let mut slo = [0.0; 8];
        rhumb_direct_ellipsoid_batch_f64(
            &[30.0; 8],
            &[10.0; 8],
            &[90.0; 8],
            &[1e300; 8],
            &fai,
            &mut sla,
            &mut slo,
            ExecOpts::SERIAL,
        );
        for k in 0..8 {
            assert_eq!(sla[k], 30.0);
            assert_eq!(slo[k], -174.0);
        }

        // Empty slices never panic
        let empty: [f64; 0] = [];
        let mut empty_out: [f64; 0] = [];
        let mut empty_out2: [f64; 0] = [];
        rhumb_inverse_batch_f64(
            &empty,
            &empty,
            &empty,
            &empty,
            &mut empty_out,
            &mut empty_out2,
            ExecOpts::default(),
        );
        rhumb_direct_batch_f64(
            &empty,
            &empty,
            &empty,
            &empty,
            &mut empty_out,
            &mut empty_out2,
            ExecOpts::default(),
        );
    }

    #[test]
    fn lane_independence_with_adversarial_neighbors() {
        // Putting NaN / Inf / >90 / +-1e308 / pole in adjacent lanes MUST NOT perturb valid lanes!
        let la1_clean = [36.85, 36.85, 36.85, 36.85, 36.85, 36.85, 36.85, 36.85];
        let lo1_clean = [-76.29; 8];
        let la2_clean = [51.50; 8];
        let lo2_clean = [-0.12; 8];
        let mut az_ref = [0.0; 8];
        let mut s_ref = [0.0; 8];
        rhumb_inverse_batch_f64(
            &la1_clean,
            &lo1_clean,
            &la2_clean,
            &lo2_clean,
            &mut az_ref,
            &mut s_ref,
            ExecOpts::SERIAL,
        );

        let la1_adv = [36.85, f64::NAN, 36.85, 95.0, 36.85, 90.0, 36.85, -90.0];
        let lo1_adv = [
            -76.29,
            0.0,
            -76.29,
            f64::INFINITY,
            -76.29,
            1e308,
            -76.29,
            -1e308,
        ];
        let la2_adv = [51.50, 10.0, 51.50, 20.0, 51.50, 90.0, 51.50, 0.0];
        let lo2_adv = [-0.12, 10.0, -0.12, 20.0, -0.12, 1e308, -0.12, 0.0];
        let mut az_adv = [0.0; 8];
        let mut s_adv = [0.0; 8];
        rhumb_inverse_batch_f64(
            &la1_adv,
            &lo1_adv,
            &la2_adv,
            &lo2_adv,
            &mut az_adv,
            &mut s_adv,
            ExecOpts::SERIAL,
        );
        for &idx in &[0usize, 2, 4, 6] {
            assert_eq!(az_adv[idx].to_bits(), az_ref[idx].to_bits());
            assert_eq!(s_adv[idx].to_bits(), s_ref[idx].to_bits());
        }
        assert!(az_adv[1].is_nan() && s_adv[1].is_nan());
        assert!(az_adv[3].is_nan() && s_adv[3].is_nan());
    }

    #[test]
    fn simd_antimeridian_and_noaa360_exact_parity() {
        // Explicit boundary cases across [-180, 180] and [0, 360) antimeridian crossings
        let cases: &[(f64, f64, f64, f64)] = &[
            (10.0, -179.9, 25.0, 179.9),
            (10.0, 179.9, 25.0, -179.9),
            (-30.0, -179.999_999_999_999_97, 40.0, 179.999_999_999_999_94),
            (-30.0, 179.999_999_999_999_94, 40.0, -179.999_999_999_999_97),
            (15.0, -180.0 + 1e-16, 20.0, 180.0),
            (15.0, -1e-17, 20.0, 180.0),
            (15.0, 1e-17, 20.0, 180.0),
            (15.0, 0.0, 20.0, 180.0),
            (15.0, 180.0, 20.0, 0.0),
            (15.0, -90.0, 20.0, 90.0),
            (15.0, 90.0, 20.0, -90.0),
            (15.0, -180.0, 20.0, 180.0),
            (15.0, 180.0, 20.0, -180.0),
            (15.0, 10.0, 20.0, 350.0),
            (15.0, 350.0, 20.0, 10.0),
            (15.0, 179.9, 20.0, 180.1),
            (15.0, 180.1, 20.0, 179.9),
            (15.0, 170.0, 20.0, 350.0),
            (15.0, -360.0, 20.0, 360.0),
            (-70.0, -170.0, 70.0, 170.0),
        ];
        let mut la1: Vec<f64> = cases.iter().map(|c| c.0).collect();
        let mut lo1: Vec<f64> = cases.iter().map(|c| c.1).collect();
        let mut la2: Vec<f64> = cases.iter().map(|c| c.2).collect();
        let mut lo2: Vec<f64> = cases.iter().map(|c| c.3).collect();

        // Append 4096 uniform global [-75, 75] x [-180, 180] pairs (~25% antimeridian wrap)
        let mut rng: u64 = 0x2026_0406_dead_beef;
        let mut next_f64 = || -> f64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        for _ in 0..4096 {
            la1.push(-75.0 + 150.0 * next_f64());
            lo1.push(-180.0 + 360.0 * next_f64());
            la2.push(-75.0 + 150.0 * next_f64());
            lo2.push(-180.0 + 360.0 * next_f64());
        }
        let n = la1.len();
        let mut az = vec![0.0; n];
        let mut s12 = vec![0.0; n];
        let mut d_only = vec![0.0; n];
        let mut a_only = vec![0.0; n];
        rhumb_inverse_batch_f64(
            &la1,
            &lo1,
            &la2,
            &lo2,
            &mut az,
            &mut s12,
            ExecOpts::default(),
        );
        rhumb_distance_batch_f64(&la1, &lo1, &la2, &lo2, &mut d_only, ExecOpts::default());
        rhumb_azimuth_batch_f64(&la1, &lo1, &la2, &lo2, &mut a_only, ExecOpts::default());

        for i in 0..n {
            assert_eq!(d_only[i].to_bits(), s12[i].to_bits(), "dist!=inv at {i}");
            assert_eq!(a_only[i].to_bits(), az[i].to_bits(), "azi!=inv at {i}");
            let (ra, rs) = rhumb_inverse_scalar(la1[i], lo1[i], la2[i], lo2[i]);
            assert!(
                (s12[i] - rs).abs() < 2.5e-8,
                "antimeridian s12 err at {i} ({}, {}, {}, {}): {} vs {} (diff {})",
                la1[i],
                lo1[i],
                la2[i],
                lo2[i],
                s12[i],
                rs,
                (s12[i] - rs).abs()
            );
            let mut da = (az[i] - ra).abs();
            if da > 180.0 {
                da = 360.0 - da;
            }
            assert!(
                da < 1e-11,
                "antimeridian azi err at {i} ({}, {}, {}, {}): {} vs {}",
                la1[i],
                lo1[i],
                la2[i],
                lo2[i],
                az[i],
                ra
            );
        }
    }

    #[test]
    fn direct_near_zonal_long_leg_precision() {
        // Exact long near-zonal 15.27 Mm leg regression + 2048 near-zonal long legs
        let mut la1 = vec![52.254_731; 8];
        let mut lo1 = vec![0.0; 8];
        let mut azi = vec![258.503_097; 8];
        let mut s12 = vec![15_266_949.3; 8];
        let mut rng: u64 = 0x2026_0405_cafe_babe;
        let mut next_f64 = || -> f64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        for _ in 0..2048 {
            la1.push(-60.0 + 120.0 * next_f64());
            lo1.push(-180.0 + 360.0 * next_f64());
            // Near-zonal azimuths within [75..105] or [255..285] deg
            let base_az = if next_f64() < 0.5 { 75.0 } else { 255.0 };
            azi.push(base_az + 30.0 * next_f64());
            s12.push(5_000_000.0 + 12_000_000.0 * next_f64());
        }
        let n = la1.len();
        let mut out_la = vec![0.0; n];
        let mut out_lo = vec![0.0; n];
        rhumb_direct_batch_f64(
            &la1,
            &lo1,
            &azi,
            &s12,
            &mut out_la,
            &mut out_lo,
            ExecOpts::SERIAL,
        );

        let mut max_drift_m = 0.0_f64;
        for i in 0..n {
            let (rl, ro) = rhumb_direct_scalar(la1[i], lo1[i], azi[i], s12[i]);
            if rl.is_nan() {
                assert!(out_la[i].is_nan());
                continue;
            }
            let drift = rhumb_distance_scalar(rl, ro, out_la[i], out_lo[i]);
            if i == 0 {
                assert!(
                    drift < 1.0e-8,
                    "idx0 15.27 Mm leg SIMD vs scalar drift too large: {:.3} nanometers",
                    drift * 1e9
                );
            }
            max_drift_m = max_drift_m.max(drift);
        }
        assert!(
            max_drift_m < 1.8e-8,
            "direct near-zonal SIMD vs scalar drift too large: {:.3} nanometers",
            max_drift_m * 1e9
        );
    }

    #[test]
    fn cross_isa_zero_ulp_determinism() {
        use crate::simd::{CpuIsa, dispatch_isa, host_supports};

        let max_n = 131;
        let mut la1 = Vec::with_capacity(max_n);
        let mut lo1 = Vec::with_capacity(max_n);
        let mut la2 = Vec::with_capacity(max_n);
        let mut lo2 = Vec::with_capacity(max_n);
        let mut azi_in = Vec::with_capacity(max_n);
        let mut s_in = Vec::with_capacity(max_n);
        for i in 0..max_n {
            let t = i as f64;
            la1.push(((t * 17.3) % 178.0) - 89.0);
            lo1.push(((t * 41.7) % 360.0) - 180.0);
            la2.push(((t * 23.1) % 178.0) - 89.0);
            lo2.push(((t * 53.9) % 360.0) - 180.0);
            azi_in.push((t * 37.1) % 360.0);
            s_in.push(100.0 + (t * 7919.0) % 5_000_000.0);
        }
        // Inject edge cases into the first 8 elements to stress padded tails (N = 1..=17)
        la1[0] = 36.85;
        lo1[0] = -76.29;
        la2[0] = 51.50;
        lo2[0] = -0.12;
        la1[2] = 90.0;
        la2[2] = -90.0;
        lo1[3] = f64::NAN;
        la1[4] = 45.0;
        la2[4] = 45.0;
        lo1[5] = 200.0;
        lo2[5] = 350.0;
        azi_in[6] = 90.0;
        s_in[6] = 1e300;
        azi_in[7] = 0.0;
        s_in[7] = 20_000_000.0;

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

        let fixed = PrecompWgs84Vertex::new(36.85, -76.29);
        let start = PrecompWgs84DirectStart::new(36.85, -76.29);
        let lengths: [usize; 18] = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 131,
        ];
        for &n in &lengths {
            let mut ref_az = vec![0.0; n];
            let mut ref_s = vec![0.0; n];
            let mut ref_dla = vec![0.0; n];
            let mut ref_dlo = vec![0.0; n];
            let mut ref_haz = vec![0.0; n];
            let mut ref_hs = vec![0.0; n];
            let mut ref_hdla = vec![0.0; n];
            let mut ref_hdlo = vec![0.0; n];

            for (idx_isa, &isa) in isas.iter().enumerate() {
                let mut az = vec![0.0; n];
                let mut s = vec![0.0; n];
                let mut dla = vec![0.0; n];
                let mut dlo = vec![0.0; n];
                let mut haz = vec![0.0; n];
                let mut hs = vec![0.0; n];
                let mut hdla = vec![0.0; n];
                let mut hdlo = vec![0.0; n];

                dispatch_isa(
                    isa,
                    InvChunkKernel::<MODE_BOTH, ELL_WGS84, [f64]> {
                        lat1: &la1[..n],
                        lon1: &lo1[..n],
                        lat2: &la2[..n],
                        lon2: &lo2[..n],
                        ell: &EllipsoidParams::WGS84,
                        lo: 0,
                        hi: n,
                        out_azi: Some(&mut az),
                        out_s12: Some(&mut s),
                    },
                );
                dispatch_isa(
                    isa,
                    DirChunkKernel::<ELL_WGS84, [f64]> {
                        lat1: &la1[..n],
                        lon1: &lo1[..n],
                        azi: &azi_in[..n],
                        s12: &s_in[..n],
                        ell: &EllipsoidParams::WGS84,
                        lo: 0,
                        hi: n,
                        out_lat2: &mut dla,
                        out_lon2: &mut dlo,
                    },
                );
                dispatch_isa(
                    isa,
                    HoistedInvKernel::<[f64]> {
                        fixed: &fixed,
                        fixed_is_start: true,
                        lats: &la2[..n],
                        lons: &lo2[..n],
                        mode: InvMode::Both,
                        lo: 0,
                        hi: n,
                        out_azi: Some(&mut haz),
                        out_s12: Some(&mut hs),
                    },
                );
                dispatch_isa(
                    isa,
                    Dir1ToKKernel::<[f64]> {
                        start: &start,
                        azi: &azi_in[..n],
                        s12: &s_in[..n],
                        lo: 0,
                        hi: n,
                        out_lat2: &mut hdla,
                        out_lon2: &mut hdlo,
                    },
                );

                if idx_isa == 0 {
                    ref_az = az;
                    ref_s = s;
                    ref_dla = dla;
                    ref_dlo = dlo;
                    ref_haz = haz;
                    ref_hs = hs;
                    ref_hdla = hdla;
                    ref_hdlo = hdlo;
                } else {
                    for i in 0..n {
                        assert_eq!(
                            az[i].to_bits(),
                            ref_az[i].to_bits(),
                            "rhumb inv azi mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            s[i].to_bits(),
                            ref_s[i].to_bits(),
                            "rhumb inv s12 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            dla[i].to_bits(),
                            ref_dla[i].to_bits(),
                            "rhumb dir lat2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            dlo[i].to_bits(),
                            ref_dlo[i].to_bits(),
                            "rhumb dir lon2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            haz[i].to_bits(),
                            ref_haz[i].to_bits(),
                            "rhumb hoisted azi mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            hs[i].to_bits(),
                            ref_hs[i].to_bits(),
                            "rhumb hoisted s12 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            hdla[i].to_bits(),
                            ref_hdla[i].to_bits(),
                            "rhumb 1tok lat2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                        assert_eq!(
                            hdlo[i].to_bits(),
                            ref_hdlo[i].to_bits(),
                            "rhumb 1tok lon2 mismatch ({:?} vs Scalar) at n={n} i={i}",
                            isa
                        );
                    }
                }
            }
        }

        // N == 1 public batch APIs match exact scalar bit-for-bit
        let mut az1 = [0.0; 1];
        let mut s1 = [0.0; 1];
        rhumb_inverse_batch_f64(
            &la1[..1],
            &lo1[..1],
            &la2[..1],
            &lo2[..1],
            &mut az1,
            &mut s1,
            ExecOpts::SERIAL,
        );
        let (sc_az, sc_s) = rhumb_inverse_scalar(la1[0], lo1[0], la2[0], lo2[0]);
        assert_eq!(az1[0].to_bits(), sc_az.to_bits());
        assert_eq!(s1[0].to_bits(), sc_s.to_bits());

        let mut dla1 = [0.0; 1];
        let mut dlo1 = [0.0; 1];
        rhumb_direct_batch_f64(
            &la1[..1],
            &lo1[..1],
            &azi_in[..1],
            &s_in[..1],
            &mut dla1,
            &mut dlo1,
            ExecOpts::SERIAL,
        );
        let (sc_la, sc_lo) = rhumb_direct_scalar(la1[0], lo1[0], azi_in[0], s_in[0]);
        assert_eq!(dla1[0].to_bits(), sc_la.to_bits());
        assert_eq!(dlo1[0].to_bits(), sc_lo.to_bits());

        // 0-ULP 1T == MT on n = 2049 (exercises a 1-element final Rayon chunk!)
        let m = 2049;
        let m_la1: Vec<f64> = (0..m)
            .map(|i| (((i as f64) * 17.3) % 178.0) - 89.0)
            .collect();
        let m_lo1: Vec<f64> = (0..m)
            .map(|i| (((i as f64) * 41.7) % 360.0) - 180.0)
            .collect();
        let m_la2: Vec<f64> = (0..m)
            .map(|i| (((i as f64) * 23.1) % 178.0) - 89.0)
            .collect();
        let m_lo2: Vec<f64> = (0..m)
            .map(|i| (((i as f64) * 53.9) % 360.0) - 180.0)
            .collect();
        let mut m_az_1t = vec![0.0; m];
        let mut m_s_1t = vec![0.0; m];
        let mut m_az_mt = vec![0.0; m];
        let mut m_s_mt = vec![0.0; m];
        rhumb_inverse_batch_f64(
            &m_la1,
            &m_lo1,
            &m_la2,
            &m_lo2,
            &mut m_az_1t,
            &mut m_s_1t,
            ExecOpts::SERIAL,
        );
        rhumb_inverse_batch_f64(
            &m_la1,
            &m_lo1,
            &m_la2,
            &m_lo2,
            &mut m_az_mt,
            &mut m_s_mt,
            ExecOpts {
                parallel: true,
                parallel_threshold: 16,
                threads: None,
            },
        );
        for i in 0..m {
            assert_eq!(
                m_az_1t[i].to_bits(),
                m_az_mt[i].to_bits(),
                "rhumb inv 1T!=MT at {i}"
            );
            assert_eq!(
                m_s_1t[i].to_bits(),
                m_s_mt[i].to_bits(),
                "rhumb inv 1T!=MT at {i}"
            );
        }
    }
}
