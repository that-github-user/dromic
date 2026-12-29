//! Multi-ISA SIMD Karney (2013) order-6 geodesic lane kernels (`AVX-512` / `AVX2+FMA` /
//! `NEON` / `Scalar`).
//!
//! All kernels are generic over [`SimdF64`] and marked `#[inline(always)]` with zero closures
//! so LLVM fully inlines every operation into the `#[target_feature]` dispatch wrapper in
//! [`crate::simd::dispatch`].
//!
//! `geodesic::batch`, `geodesic::matrix` and `geodesic::polygon` use the inverse kernels of this
//! module for flattenings outside of `0 < f <= 1/290` only. For those in between, WGS84 included,
//! `geodesic::inverse_samples` solves the inverse problem without iteration.
//!
//! Guarantees:
//! - 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` compatible.
//! - `< 15 nanometers` max error vs GeographicLib / `pyproj.Geod` (typically `< 1 nanometer`)
//!   across oblate (`f > 0`), spherical (`f == 0`), and prolate (`f < 0`) ellipsoids with
//!   `|f| <= 0.01`.
//! - Strict lane independence: every lane's bit-level result is completely independent of
//!   neighboring lanes, yielding `0-ULP` cross-ISA determinism (`scalar == neon == avx2 ==
//!   avx512`) and `0-ULP` `1T == MT` determinism.
//! - Masked fallback: any lane outside the fast SIMD domain (poles, antipodes / Karney
//!   `Astroid` conjugate points, exact meridians/equator, non-finite inputs, or unconverged
//!   iterations) returns `false` in its validity mask so the caller falls back seamlessly to
//!   [`crate::geodesic::scalar`].

use core::f64::consts::PI;

use crate::constants::{DEG2RAD, RAD2DEG};
use crate::geodesic::direct_sample::{DirectSeries, direct_sample};
use crate::geodesic::inverse_samples::{InverseSeries, Point};
use crate::geodesic::scalar::{GeodesicEllipsoid, WGS84_GEOD};
use crate::simd::SimdF64;
use crate::simd::math::{
    atan2_rad_pair_simd, atan2_rad_simd, atan2d_lat_simd, atan2d_wrap360_simd, clenshaw_sin2_simd,
    hypot_unit_simd, norm2_pair_simd, norm2_simd, sincos_rad_simd, sincos_rad_small,
    sincosd_lat_simd, sincosd_simd,
};

/// Specialization tag: compile-time WGS84 constants.
pub const ELL_WGS84: u8 = 0;
/// Specialization tag: exact Clenshaw-free sphere (`f == 0.0`).
pub const ELL_SPHERE: u8 = 1;
/// Specialization tag: general oblate or prolate ellipsoid (`|f| <= 0.01`).
pub const ELL_CUSTOM: u8 = 2;
/// Specialization tag: `0 < f <= 1/290`, solved without iteration by `geodesic::inverse_samples`.
pub(crate) const ELL_EARTH: u8 = 3;

/// Inverse mode tag: compute `(azi1, azi2, s12)`.
pub const MODE_BOTH: u8 = 0;
/// Inverse mode tag: compute distance `s12` only.
pub const MODE_DIST: u8 = 1;
/// Inverse mode tag: compute initial forward azimuth `azi1` only.
pub const MODE_AZI: u8 = 2;
/// Inverse mode tag: compute `(big_s12, 0.0, s12)` (distance and Karney signed area `S12`).
pub const MODE_DIST_AREA: u8 = 3;
/// Inverse mode tag: compute sine and cosine of `azi1`, and `s12`.
pub(crate) const MODE_START: u8 = 4;
/// Inverse mode tag: compute azimuths, distance, arc length, reduced length, scales, and `S12`.
pub(crate) const MODE_ALL: u8 = 5;
/// Inverse mode tag: compute distance and its slopes.
pub(crate) const MODE_DIST_SLOPES: u8 = 6;
/// Inverse mode tag: compute azimuths and distance, and the slopes of all three.
pub(crate) const MODE_SLOPES: u8 = 7;

/// Maximum lockstep Newton iterations in SIMD before falling back to scalar bisection.
const MAX_SIMD_ITERS: usize = 6;

/// Precomputed ellipsoid parameters laid out for zero-division SIMD geodesic evaluation.
#[derive(Copy, Clone, Debug)]
pub struct GeodSimdParams {
    /// Equatorial semi-major axis `a` in meters.
    pub a: f64,
    /// `1.0 / a`.
    pub inv_a: f64,
    /// Polar semi-minor axis `b = a * (1 - f)` in meters.
    pub b: f64,
    /// `1.0 / b`.
    pub inv_b: f64,
    /// Flattening `f`.
    pub f: f64,
    /// `1 - f`.
    pub f1: f64,
    /// Second eccentricity squared `e'^2`.
    pub ep2: f64,
    /// First eccentricity squared `e^2 = f * (2 - f)`.
    pub e2: f64,
    /// Authalic radius squared `c^2` (`4 * pi * c^2 = total surface area`).
    pub c2: f64,
    /// Short-line tolerance `etol2`.
    pub etol2: f64,
    /// Maximum `|s12|` in meters for the SIMD direct fast path (`4 * b`, keeping `|tau12| <= 4 rad`
    /// so `f64` arc rounding stays well under 10 nanometers on any ellipsoid).
    pub max_direct_s12: f64,
    /// Non-astroid margin `8 * |n| * pi` (tighter than Karney's `6 * |n| * pi`).
    pub astroid_k: f64,
    /// Precomputed `A3x[0..6]` polynomial coefficients in `eps`.
    pub a3x: [f64; 6],
    /// Precomputed `C3x[0..15]` triangular coefficients in `eps`.
    pub c3x: [f64; 15],
    /// Precomputed `C4x[0..21]` triangular area-series coefficients in `eps`.
    pub c4x: [f64; 21],
}

impl GeodSimdParams {
    /// Compile-time WGS84 SIMD parameters.
    pub const WGS84: Self = Self::from_geod(&WGS84_GEOD);

    /// Build SIMD parameters from a validated [`GeodesicEllipsoid`].
    #[inline(always)]
    pub const fn from_geod(ell: &GeodesicEllipsoid) -> Self {
        let abs_n = if ell.n < 0.0 { -ell.n } else { ell.n };
        Self {
            a: ell.a,
            inv_a: 1.0 / ell.a,
            b: ell.b,
            inv_b: 1.0 / ell.b,
            f: ell.f,
            f1: ell.f1,
            ep2: ell.ep2,
            e2: ell.e2,
            c2: ell.c2,
            etol2: ell.etol2,
            max_direct_s12: 4.0 * ell.b,
            astroid_k: 8.0 * abs_n * PI,
            a3x: ell.a3x,
            c3x: ell.c3x,
            c4x: ell.c4x,
        }
    }
}

/// Precomputed fixed vertex for broadcast-hoisted `1 -> K` and `K -> 1` SIMD inverse kernels.
#[derive(Copy, Clone, Debug)]
pub struct PrecompGeodVertex {
    /// Whether `|lat| <= 90` and `lon` is finite.
    pub valid: bool,
    /// Whether this vertex qualifies for the SIMD fast path (`|lat| <= 89.5 && |lon| <= 360`).
    pub fast: bool,
    /// Original latitude in degrees.
    pub lat: f64,
    /// Original longitude in degrees.
    pub lon: f64,
    /// Wrapped longitude in `[-180, 180]`.
    pub lon_w: f64,
    /// Reduced latitude `sin(beta)` computed with the exact `SimdF64` math pipeline.
    pub sbet: f64,
    /// Reduced latitude `cos(beta)` computed with the exact `SimdF64` math pipeline.
    pub cbet: f64,
    /// Ellipsoid metric factor `dn = sqrt(1 + ep2 * sbet^2)`.
    pub dn: f64,
}

/// Precomputed fixed start point for broadcast-hoisted `1 -> K` SIMD direct kernels.
#[derive(Copy, Clone, Debug)]
pub struct PrecompGeodDirectStart {
    /// Whether `|lat1| <= 90` and `lon1` is finite.
    pub valid: bool,
    /// Whether this start point qualifies for the SIMD fast path (`|lat1| <= 89.9 && |lon1| <= 360`,
    /// on WGS84 at all latitudes).
    pub fast: bool,
    /// Original start latitude in degrees.
    pub lat1: f64,
    /// Original start longitude in degrees.
    pub lon1: f64,
    /// Wrapped start longitude in `[-180, 180]`.
    pub lon1_w: f64,
    /// Reduced latitude `sin(beta1)` (or `sin(lat1)` on a sphere).
    pub sbet1: f64,
    /// Reduced latitude `cos(beta1)` (or `cos(lat1)` on a sphere).
    pub cbet1: f64,
}

// ---------------------------------------------------------------------------
// Internal branchless SIMD math helpers (zero closures, #[inline(always)])
// ---------------------------------------------------------------------------

#[inline(always)]
fn mask_xor<S: SimdF64>(a: S::Mask, b: S::Mask) -> S::Mask {
    S::mask_or(S::mask_andnot(a, b), S::mask_andnot(b, a))
}

/// Exact modulo-360 reduction into `[-180, 180]` for `|deg| <= 1e10`.
#[inline(always)]
pub(crate) fn wrap180_fast_simd<S: SimdF64>(deg: S) -> S {
    let q = deg.mul(S::splat(1.0 / 360.0)).round_ties_even();
    q.fnmadd(S::splat(360.0), deg)
}

/// TwoSum longitude addition `lo1 + dlon_deg` wrapped to `[-180, 180)` with canonical `+0.0`.
#[inline(always)]
pub(crate) fn add_lon_wrap180_simd<S: SimdF64>(lo1: S, dlon_deg: S) -> S {
    sum_wrap180_simd(wrap180_fast_simd(lo1), wrap180_fast_simd(dlon_deg))
}

/// `b + d` with a single rounding, wrapped to `[-180, 180)`, for sums of at most a few turns.
#[inline(always)]
pub(crate) fn sum_wrap180_simd<S: SimdF64>(b: S, d: S) -> S {
    let s = b.add(d);
    let v = s.sub(b);
    let err = b.sub(s.sub(v)).add(d.sub(v));
    let r = wrap180_fast_simd(s).add(err);

    let c180 = S::splat(180.0);
    let c360 = S::splat(360.0);
    let r = S::select(r.cmp_ge(c180), r.sub(c360), r);
    let r = S::select(r.cmp_lt(c180.neg()), r.add(c360), r);
    let r = S::select(r.cmp_ge(c180), c180.neg(), r);
    r.add(S::splat(0.0))
}

/// TwoSum shortest signed longitude difference `(lon2 - lon1) mod 360` as `(d, err)`
/// for `|lon1|, |lon2| <= 360.0` (supports both `[-180, 180]` and `[0, 360)` grids).
#[inline(always)]
pub(crate) fn ang_diff_fast_simd<S: SimdF64>(lon1: S, lon2: S) -> (S, S) {
    let a = wrap180_fast_simd(lon1).neg();
    let b = wrap180_fast_simd(lon2);
    let s = a.add(b);
    let v = s.sub(a);
    let t = a.sub(s.sub(v)).add(b.sub(v));
    let d = wrap180_fast_simd(s);
    (d, t)
}

/// TwoSum shortest signed longitude difference given pre-wrapped `lon1_w, lon2_w in [-180, 180]`.
#[inline(always)]
pub(crate) fn ang_diff_wrapped_simd<S: SimdF64>(lon1_w: S, lon2_w: S) -> (S, S) {
    let a = lon1_w.neg();
    let s = a.add(lon2_w);
    let v = s.sub(a);
    let t = a.sub(s.sub(v)).add(lon2_w.sub(v));
    let d = wrap180_fast_simd(s);
    (d, t)
}

/// Computes `(sin((lon12 + lon12_lo) deg), cos((lon12 + lon12_lo) deg))` for `lon12 in [0, 180]`
/// using a single `sincosd_lat_simd` call plus first-order `lon12_lo` TwoSum correction.
#[inline(always)]
fn sincos_lon12_simd<S: SimdF64>(lon12: S, lon12_lo: S) -> (S, S) {
    let gt90 = lon12.cmp_gt(S::splat(90.0));
    let arg = S::select(gt90, S::splat(180.0).sub(lon12), lon12);
    let (s0, c0) = sincosd_lat_simd(arg);
    let c1 = S::select(gt90, c0.neg(), c0);
    let dt = lon12_lo.mul(S::splat(DEG2RAD));
    let slam12 = c1.fma(dt, s0);
    let clam12 = s0.fnmadd(dt, c1);
    (slam12, clam12)
}

// ---------------------------------------------------------------------------
// Zero-division SIMD Karney (2013) order-6 polynomial evaluators
// ---------------------------------------------------------------------------

/// Evaluates `1 - 1 / (1 + A1m1(eps)) = eps + (1 - eps) * t1 * (1 - t1 + t1^2)` with zero
/// hardware divisions, preserving full 53-bit precision when computing `tau12` via FMA.
///
/// Exact to `0 ULP` for `|f| <= 0.01` (`|eps| <= 0.0051`, `t1 <= 6.5e-6`, `t1^4 <= 1.8e-21`).
#[inline(always)]
fn one_minus_inv_a1_simd<S: SimdF64>(eps: S, eps2: S) -> S {
    let one = S::splat(1.0);
    let t1 = eps2.mul(eps2.fma(
        eps2.fma(S::splat(1.0 / 256.0), S::splat(1.0 / 64.0)),
        S::splat(0.25),
    ));
    let poly = t1.fma(t1, one.sub(t1));
    one.sub(eps).mul(t1).fma(poly, eps)
}

/// Evaluates `(A1m1(eps), A2m1(eps))` simultaneously with zero hardware divisions.
///
/// Uses `1 / (1 +- eps) = (1 -+ eps) * (1 + eps^2) * (1 + eps^4) + O(eps^8)` (`eps^8 <= 4.5e-19`),
/// exact to `< 0.5 ULP` across all oblate and prolate ellipsoids with `|f| <= 0.01`.
#[inline(always)]
pub(crate) fn a1m1_a2m1_simd<S: SimdF64>(eps: S, eps2: S, eps4: S) -> (S, S) {
    let one = S::splat(1.0);
    let p_even = one.add(eps2).mul(one.add(eps4));

    let t1 = eps2.mul(eps2.fma(
        eps2.fma(S::splat(1.0 / 256.0), S::splat(1.0 / 64.0)),
        S::splat(0.25),
    ));
    let a1m1 = t1.add(eps).mul(one.add(eps).mul(p_even));

    let t2 = eps2.mul(eps2.fma(
        eps2.fma(S::splat(-11.0 / 256.0), S::splat(-7.0 / 64.0)),
        S::splat(-0.75),
    ));
    let a2m1 = t2.sub(eps).mul(one.sub(eps).mul(p_even));
    (a1m1, a2m1)
}

/// Evaluates Karney `C1[1..=6]` in SIMD from precomputed powers `eps..=eps^6`.
#[inline(always)]
pub(crate) fn c1f_simd<S: SimdF64>(eps: S, eps2: S, eps3: S, eps4: S, eps5: S, eps6: S) -> [S; 6] {
    [
        eps.mul(eps2.fma(
            eps2.fma(S::splat(-1.0 / 32.0), S::splat(3.0 / 16.0)),
            S::splat(-0.5),
        )),
        eps2.mul(eps2.fma(
            eps2.fma(S::splat(-9.0 / 2048.0), S::splat(1.0 / 32.0)),
            S::splat(-1.0 / 16.0),
        )),
        eps3.mul(eps2.fma(S::splat(3.0 / 256.0), S::splat(-1.0 / 48.0))),
        eps4.mul(eps2.fma(S::splat(3.0 / 512.0), S::splat(-5.0 / 512.0))),
        eps5.mul(S::splat(-7.0 / 1280.0)),
        eps6.mul(S::splat(-7.0 / 2048.0)),
    ]
}

/// Evaluates Karney reverted distance series `C1p[1..=6]` in SIMD.
#[inline(always)]
pub(crate) fn c1pf_simd<S: SimdF64>(eps: S, eps2: S, eps3: S, eps4: S, eps5: S, eps6: S) -> [S; 6] {
    [
        eps.mul(eps2.fma(
            eps2.fma(S::splat(205.0 / 1536.0), S::splat(-9.0 / 32.0)),
            S::splat(0.5),
        )),
        eps2.mul(eps2.fma(
            eps2.fma(S::splat(1335.0 / 4096.0), S::splat(-37.0 / 96.0)),
            S::splat(5.0 / 16.0),
        )),
        eps3.mul(eps2.fma(S::splat(-75.0 / 128.0), S::splat(29.0 / 96.0))),
        eps4.mul(eps2.fma(S::splat(-2391.0 / 2560.0), S::splat(539.0 / 1536.0))),
        eps5.mul(S::splat(3467.0 / 7680.0)),
        eps6.mul(S::splat(38081.0 / 61440.0)),
    ]
}

/// Evaluates fused `D[k] = a1 * C1[k] - a2 * C2[k]` (`a1 = 1 + A1m1`, `a2 = 1 + A2m1`)
/// for Karney's `J12 = (A1m1 - A2m1) * sig12 + Clenshaw(sig2, D) - Clenshaw(sig1, D)`.
///
/// Because `C1[k]` and `-C2[k]` have identical signs for all `k = 1..=6`, fusing them has
/// zero cancellation and eliminates an entire 6-term Clenshaw pair on every Newton iteration.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn d_series_simd<S: SimdF64>(
    a1: S,
    a2: S,
    eps: S,
    eps2: S,
    eps3: S,
    eps4: S,
    eps5: S,
    eps6: S,
) -> [S; 6] {
    let c1 = c1f_simd(eps, eps2, eps3, eps4, eps5, eps6);
    let c2_0 = eps.mul(eps2.fma(
        eps2.fma(S::splat(1.0 / 32.0), S::splat(1.0 / 16.0)),
        S::splat(0.5),
    ));
    let c2_1 = eps2.mul(eps2.fma(
        eps2.fma(S::splat(35.0 / 2048.0), S::splat(1.0 / 32.0)),
        S::splat(3.0 / 16.0),
    ));
    let c2_2 = eps3.mul(eps2.fma(S::splat(5.0 / 256.0), S::splat(5.0 / 48.0)));
    let c2_3 = eps4.mul(eps2.fma(S::splat(7.0 / 512.0), S::splat(35.0 / 512.0)));
    let c2_4 = eps5.mul(S::splat(63.0 / 1280.0));
    let c2_5 = eps6.mul(S::splat(77.0 / 2048.0));
    [
        a2.fnmadd(c2_0, a1.mul(c1[0])),
        a2.fnmadd(c2_1, a1.mul(c1[1])),
        a2.fnmadd(c2_2, a1.mul(c1[2])),
        a2.fnmadd(c2_3, a1.mul(c1[3])),
        a2.fnmadd(c2_4, a1.mul(c1[4])),
        a2.fnmadd(c2_5, a1.mul(c1[5])),
    ]
}

/// Evaluates Karney `A3(eps)` via Estrin's scheme for low FMA latency.
#[inline(always)]
fn c4f_simd<S: SimdF64>(c4x: &[f64; 21], eps: S, eps2: S, eps3: S, eps4: S, eps5: S) -> [S; 6] {
    let p0 = eps.fma(
        eps.fma(
            eps.fma(
                eps.fma(
                    eps.fma(S::splat(c4x[5]), S::splat(c4x[4])),
                    S::splat(c4x[3]),
                ),
                S::splat(c4x[2]),
            ),
            S::splat(c4x[1]),
        ),
        S::splat(c4x[0]),
    );
    let p1 = eps.fma(
        eps.fma(
            eps.fma(
                eps.fma(S::splat(c4x[10]), S::splat(c4x[9])),
                S::splat(c4x[8]),
            ),
            S::splat(c4x[7]),
        ),
        S::splat(c4x[6]),
    );
    let p2 = eps.fma(
        eps.fma(
            eps.fma(S::splat(c4x[14]), S::splat(c4x[13])),
            S::splat(c4x[12]),
        ),
        S::splat(c4x[11]),
    );
    let p3 = eps.fma(
        eps.fma(S::splat(c4x[17]), S::splat(c4x[16])),
        S::splat(c4x[15]),
    );
    let p4 = eps.fma(S::splat(c4x[19]), S::splat(c4x[18]));
    [
        p0,
        eps.mul(p1),
        eps2.mul(p2),
        eps3.mul(p3),
        eps4.mul(p4),
        eps5.mul(S::splat(c4x[20])),
    ]
}

/// Vectorized Karney odd-cosine Clenshaw series: `sum_{k=0..=5} c[k] * cos((2 * k + 1) * x)`.
#[inline(always)]
fn clenshaw_cos_odd_simd<S: SimdF64>(cosx: S, ar: S, c: &[S; 6]) -> S {
    let mut y0 = c[5];
    let mut y1 = S::splat(0.0);
    let mut i = 5;
    while i > 0 {
        i -= 1;
        let y_new = ar.fma(y0, c[i].sub(y1));
        y1 = y0;
        y0 = y_new;
    }
    cosx.mul(y0.sub(y1))
}

/// Constants of the area between a geodesic and the equator.
#[derive(Copy, Clone)]
pub(crate) struct AreaSeries<'a> {
    pub(crate) ep2: f64,
    /// `a^2 e^2`
    pub(crate) a2e2: f64,
    pub(crate) c2: f64,
    pub(crate) c4x: &'a [f64; 21],
}

impl<'a> AreaSeries<'a> {
    #[inline(always)]
    pub(crate) fn new(ell: &'a GeodesicEllipsoid) -> Self {
        Self {
            ep2: ell.ep2,
            a2e2: ell.a * ell.a * ell.e2,
            c2: ell.c2,
            c4x: &ell.c4x,
        }
    }
}

/// Area between the equator and a geodesic to the east (Karney 2013, Eqs. (59) and (63)), positive
/// in the north.
///
/// The arguments are sine and cosine of the azimuth at the equator, of the arcs from the equator to
/// both end points, and of the arc between them.
#[inline(always)]
pub(crate) fn area_simd<S: SimdF64>(
    [salp0, calp0]: [S; 2],
    [ssig1, csig1, ssig2, csig2]: [S; 4],
    [ssig12, csig12]: [S; 2],
    series: &AreaSeries<'_>,
) -> S {
    let (zero, one, two) = (S::splat(0.0), S::splat(1.0), S::splat(2.0));
    let k2 = calp0.mul(calp0).mul(S::splat(series.ep2));
    let d_eps = two.mul(one.add(one.add(k2).sqrt())).add(k2);
    let le_zero = csig12.cmp_le(zero);
    let one_p_cs = S::select(le_zero, one, one.add(csig12));
    let inv_pair = one.div(d_eps.mul(one_p_cs));
    let eps = k2.mul(one_p_cs.mul(inv_pair));
    let inv_1p_cs = d_eps.mul(inv_pair);

    let e2 = eps.mul(eps);
    let e3 = e2.mul(eps);
    let e4 = e2.mul(e2);
    let e5 = e4.mul(eps);
    let c4 = c4f_simd(series.c4x, eps, e2, e3, e4, e5);

    let ar1_h = csig1.sub(ssig1).mul(csig1.add(ssig1));
    let ar1 = ar1_h.add(ar1_h);
    let ar2_h = csig2.sub(ssig2).mul(csig2.add(ssig2));
    let ar2 = ar2_h.add(ar2_h);
    let b41 = clenshaw_cos_odd_simd(csig1, ar1, &c4);
    let b42 = clenshaw_cos_odd_simd(csig2, ar2, &c4);
    let a4 = S::splat(series.a2e2).mul(calp0).mul(salp0);
    let s12_series = a4.mul(b42.sub(b41));

    let s_neg = csig1.mul(one.sub(csig12)).add(ssig12.mul(ssig1));
    let s_pos = ssig12.mul(csig1.mul(ssig12).mul(inv_1p_cs).add(ssig1));
    let salp12 = calp0.mul(salp0).mul(S::select(le_zero, s_neg, s_pos));
    let calp12 = salp0.mul(salp0).add(calp0.mul(calp0).mul(csig1.mul(csig2)));
    S::splat(series.c2).fma(atan2_rad_simd(salp12, calp12), s12_series)
}

#[inline(always)]
pub(crate) fn a3f_simd<S: SimdF64>(a3x: &[f64; 6], eps: S, eps2: S, eps4: S) -> S {
    let p01 = eps.fma(S::splat(a3x[1]), S::splat(a3x[0]));
    let p23 = eps.fma(S::splat(a3x[3]), S::splat(a3x[2]));
    let p45 = eps.fma(S::splat(a3x[5]), S::splat(a3x[4]));
    eps4.fma(p45, eps2.fma(p23, p01))
}

/// Evaluates Karney `C3[1..=5]` via Estrin's scheme from precomputed `c3x`.
#[inline(always)]
pub(crate) fn c3f_simd<S: SimdF64>(
    c3x: &[f64; 15],
    eps: S,
    eps2: S,
    eps3: S,
    eps4: S,
    eps5: S,
) -> [S; 5] {
    let r0_01 = eps.fma(S::splat(c3x[1]), S::splat(c3x[0]));
    let r0_23 = eps.fma(S::splat(c3x[3]), S::splat(c3x[2]));
    let r0 = eps4.fma(S::splat(c3x[4]), eps2.fma(r0_23, r0_01));

    let r1_01 = eps.fma(S::splat(c3x[6]), S::splat(c3x[5]));
    let r1_23 = eps.fma(S::splat(c3x[8]), S::splat(c3x[7]));
    let r1 = eps2.fma(r1_23, r1_01);

    let r2 = eps2.fma(
        S::splat(c3x[11]),
        eps.fma(S::splat(c3x[10]), S::splat(c3x[9])),
    );
    let r3 = eps.fma(S::splat(c3x[13]), S::splat(c3x[12]));
    [
        eps.mul(r0),
        eps2.mul(r1),
        eps3.mul(r2),
        eps4.mul(r3),
        eps5.mul(S::splat(c3x[14])),
    ]
}

// ---------------------------------------------------------------------------
// Direct SIMD Lane Kernels (Sphere + Ellipsoid + Hoisted 1 -> K)
// ---------------------------------------------------------------------------

/// What a direct problem finds out about the geodesic, for the slopes of its results.
#[derive(Copy, Clone)]
pub(crate) struct Course<S> {
    /// Sine and cosine of the azimuth at the start and at the equator
    pub(crate) azi1: [S; 2],
    pub(crate) azi0: [S; 2],
    /// Sine and cosine of the reduced latitudes of both ends
    pub(crate) beta: [[S; 2]; 2],
    /// `k^2 = e'^2 cos(azi0)^2` and Karney's small parameter `eps` that belongs to it
    pub(crate) k2: S,
    pub(crate) eps: S,
    /// Sine and cosine of the arcs from the equator to both ends
    pub(crate) sigma: [[S; 2]; 2],
    /// Arc between both ends, and its sine and cosine
    pub(crate) sigma12: S,
    pub(crate) turn12: [S; 2],
}

impl<S: SimdF64> Course<S> {
    #[inline(always)]
    fn splat(x: f64) -> Self {
        let x = S::splat(x);
        Self {
            azi1: [x; 2],
            azi0: [x; 2],
            beta: [[x; 2]; 2],
            k2: x,
            eps: x,
            sigma: [[x; 2]; 2],
            sigma12: x,
            turn12: [x; 2],
        }
    }
}

impl Course<f64> {
    /// The same geodesic in all lanes.
    #[inline(always)]
    pub(crate) fn in_all_lanes<S: SimdF64>(&self) -> Course<S> {
        let two = |x: [f64; 2]| [S::splat(x[0]), S::splat(x[1])];
        Course {
            azi1: two(self.azi1),
            azi0: two(self.azi0),
            beta: [two(self.beta[0]), two(self.beta[1])],
            k2: S::splat(self.k2),
            eps: S::splat(self.eps),
            sigma: [two(self.sigma[0]), two(self.sigma[1])],
            sigma12: S::splat(self.sigma12),
            turn12: two(self.turn12),
        }
    }
}

/// Evaluates one SIMD vector of direct geodesic problems (`(lat2, lon2, azi2, ok_mask)`).
///
/// Specializes at compile time over `ELL_KIND`:
/// - `ELL_WGS84`: compile-time WGS84 constants.
/// - `ELL_SPHERE`: Clenshaw-free spherical fast path (`f == 0.0`).
/// - `ELL_CUSTOM`: general oblate/prolate ellipsoid (`|f| <= 0.01`).
#[inline(always)]
pub fn direct_lanes_simd<S: SimdF64, const ELL_KIND: u8>(
    lat1: S,
    lon1: S,
    azi1: S,
    s12: S,
    params: &GeodSimdParams,
) -> (S, S, S, S::Mask) {
    let limit = longest_direct::<ELL_KIND>(params);
    let ([lat2, lon2, azi2], ok, _) =
        direct_course_simd::<S, ELL_KIND>(lat1, lon1, azi1, s12, limit, params);
    (lat2, lon2, azi2, ok)
}

/// Largest latitude in degrees of a start that vectors of lanes can have in the direct problem. The
/// formulas for WGS84 hold up to the poles.
#[inline(always)]
const fn highest_start(is_wgs84: bool) -> f64 {
    if is_wgs84 { 90.0 } else { 89.9 }
}

/// Length in meters up to which vectors of lanes give the results of the direct problem.
#[inline(always)]
pub(crate) fn longest_direct<const ELL_KIND: u8>(params: &GeodSimdParams) -> f64 {
    if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.max_direct_s12
    } else {
        params.max_direct_s12
    }
}

/// The results of [`direct_lanes_simd`], and the course of the geodesics.
///
/// Lanes with lengths beyond `limit` are left out.
#[inline(always)]
pub(crate) fn direct_course_simd<S: SimdF64, const ELL_KIND: u8>(
    lat1: S,
    lon1: S,
    azi1: S,
    s12: S,
    limit: f64,
    params: &GeodSimdParams,
) -> ([S; 3], S::Mask, Course<S>) {
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let m_in = S::mask_and(
        S::mask_and(
            lat1.abs()
                .cmp_le(S::splat(highest_start(ELL_KIND == ELL_WGS84))),
            lon1.abs().cmp_le(S::splat(360.0)),
        ),
        S::mask_and(
            azi1.abs().cmp_le(S::splat(360.0)),
            S::mask_and(s12.cmp_ne(zero), s12.abs().cmp_le(S::splat(limit))),
        ),
    );
    if !S::any_true(m_in) {
        return ([zero; 3], m_in, Course::splat(0.0));
    }

    let (lat1_s, lon1_s, azi1_s, s12_s) = if S::all_true(m_in) {
        (lat1, lon1, azi1, s12)
    } else {
        (
            S::select(m_in, lat1, S::splat(10.0)),
            S::select(m_in, lon1, zero),
            S::select(m_in, azi1, S::splat(45.0)),
            S::select(m_in, s12, S::splat(1_000.0)),
        )
    };

    let (salp1, calp1) = sincosd_simd(azi1_s);
    if ELL_KIND == ELL_WGS84 {
        let p = Point::new(lat1_s, lon1_s, &InverseSeries::WGS84);
        return direct_sample(
            [p.s, p.c],
            lon1_s,
            [salp1, calp1],
            s12_s,
            m_in,
            &DirectSeries::WGS84,
        );
    }
    let (sphi1, cphi1) = sincosd_lat_simd(lat1_s);

    if ELL_KIND == ELL_SPHERE {
        return direct_sphere_from_trig::<S>(
            sphi1,
            cphi1,
            lon1_s,
            salp1,
            calp1,
            s12_s,
            m_in,
            params.a,
            params.inv_a,
        );
    }

    let f_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.f
    } else {
        params.f
    };
    let f1_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.f1
    } else {
        params.f1
    };
    let b_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.b
    } else {
        params.b
    };
    let inv_b_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.inv_b
    } else {
        params.inv_b
    };
    let ep2_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.ep2
    } else {
        params.ep2
    };
    let a3x = if ELL_KIND == ELL_WGS84 {
        &GeodSimdParams::WGS84.a3x
    } else {
        &params.a3x
    };
    let c3x = if ELL_KIND == ELL_WGS84 {
        &GeodSimdParams::WGS84.c3x
    } else {
        &params.c3x
    };

    let f1 = S::splat(f1_val);
    let sbet1_raw = sphi1.mul(f1);
    let csig1_raw_0 = calp1.mul(cphi1);
    let eq_ew = S::mask_and(sbet1_raw.cmp_eq(zero), csig1_raw_0.cmp_eq(zero));
    let csig1_raw = S::select(eq_ew, one, csig1_raw_0);

    // Guard against subnormal-squared underflow (e.g. |lat1| = 1e-160, azi1 = 90)
    let r2_sq = sbet1_raw.fma(sbet1_raw, csig1_raw.mul(csig1_raw));
    let m_r2 = S::mask_and(m_in, r2_sq.cmp_ge(S::splat(1.0e-100)));
    let csig1_safe = S::select(m_r2, csig1_raw, one);

    // Single vdivpd normalizes both (sbet1, cbet1) and (ssig1, csig1) simultaneously!
    let (sbet1, cbet1, ssig1, csig1) = norm2_pair_simd(sbet1_raw, cphi1, sbet1_raw, csig1_safe);

    direct_ellipsoid_core::<S>(
        sbet1, cbet1, ssig1, csig1, lon1_s, salp1, calp1, s12_s, m_r2, f_val, f1_val, b_val,
        inv_b_val, ep2_val, a3x, c3x,
    )
}

/// Broadcast-hoisted `1 -> K` direct SIMD kernel using precomputed `(sbet1, cbet1, lon1_w)`.
#[inline(always)]
pub fn direct_1tok_lanes_simd<S: SimdF64, const ELL_KIND: u8>(
    start: &PrecompGeodDirectStart,
    azi1: S,
    s12: S,
    params: &GeodSimdParams,
) -> (S, S, S, S::Mask) {
    let zero = S::splat(0.0);
    let one = S::splat(1.0);

    let max_s12_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.max_direct_s12
    } else {
        params.max_direct_s12
    };
    let m_in = S::mask_and(
        azi1.abs().cmp_le(S::splat(360.0)),
        S::mask_and(s12.cmp_ne(zero), s12.abs().cmp_le(S::splat(max_s12_val))),
    );
    if !S::any_true(m_in) {
        return (zero, zero, zero, m_in);
    }

    let (azi1_s, s12_s) = if S::all_true(m_in) {
        (azi1, s12)
    } else {
        (
            S::select(m_in, azi1, S::splat(45.0)),
            S::select(m_in, s12, S::splat(1_000.0)),
        )
    };

    let (salp1, calp1) = sincosd_simd(azi1_s);
    let sbet1 = S::splat(start.sbet1);
    let cbet1 = S::splat(start.cbet1);
    let lon1_w = S::splat(start.lon1_w);

    if ELL_KIND == ELL_WGS84 {
        let ([lat2, lon2, azi2], ok, _) = direct_sample(
            [sbet1, cbet1],
            lon1_w,
            [salp1, calp1],
            s12_s,
            m_in,
            &DirectSeries::WGS84,
        );
        return (lat2, lon2, azi2, ok);
    }
    if ELL_KIND == ELL_SPHERE {
        let ([lat2, lon2, azi2], ok, _) = direct_sphere_from_trig::<S>(
            sbet1,
            cbet1,
            lon1_w,
            salp1,
            calp1,
            s12_s,
            m_in,
            params.a,
            params.inv_a,
        );
        return (lat2, lon2, azi2, ok);
    }

    let csig1_raw_0 = calp1.mul(cbet1);
    let eq_ew = S::mask_and(sbet1.cmp_eq(zero), csig1_raw_0.cmp_eq(zero));
    let csig1_raw = S::select(eq_ew, one, csig1_raw_0);
    let r2_sq = sbet1.fma(sbet1, csig1_raw.mul(csig1_raw));
    let m_r2 = S::mask_and(m_in, r2_sq.cmp_ge(S::splat(1.0e-100)));
    let csig1_safe = S::select(m_r2, csig1_raw, one);
    let (ssig1, csig1) = norm2_simd(sbet1, csig1_safe);

    let f_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.f
    } else {
        params.f
    };
    let f1_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.f1
    } else {
        params.f1
    };
    let b_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.b
    } else {
        params.b
    };
    let inv_b_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.inv_b
    } else {
        params.inv_b
    };
    let ep2_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.ep2
    } else {
        params.ep2
    };
    let a3x = if ELL_KIND == ELL_WGS84 {
        &GeodSimdParams::WGS84.a3x
    } else {
        &params.a3x
    };
    let c3x = if ELL_KIND == ELL_WGS84 {
        &GeodSimdParams::WGS84.c3x
    } else {
        &params.c3x
    };

    let ([lat2, lon2, azi2], ok, _) = direct_ellipsoid_core::<S>(
        sbet1, cbet1, ssig1, csig1, lon1_w, salp1, calp1, s12_s, m_r2, f_val, f1_val, b_val,
        inv_b_val, ep2_val, a3x, c3x,
    );
    (lat2, lon2, azi2, ok)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn direct_sphere_from_trig<S: SimdF64>(
    sbet1: S,
    cbet1: S,
    lon1: S,
    salp1: S,
    calp1: S,
    s12: S,
    m_in: S::Mask,
    a_val: f64,
    inv_a: f64,
) -> ([S; 3], S::Mask, Course<S>) {
    let zero = S::splat(0.0);
    let one = S::splat(1.0);

    let salp0 = salp1.mul(cbet1);
    let calp0 = hypot_unit_simd(calp1, salp1.mul(sbet1));

    let csig1_raw_0 = calp1.mul(cbet1);
    let eq_ew = S::mask_and(sbet1.cmp_eq(zero), csig1_raw_0.cmp_eq(zero));
    let csig1_raw = S::select(eq_ew, one, csig1_raw_0);
    let r2_sq = sbet1.fma(sbet1, csig1_raw.mul(csig1_raw));
    let m_r2 = S::mask_and(m_in, r2_sq.cmp_ge(S::splat(1.0e-100)));
    let csig1_safe = S::select(m_r2, csig1_raw, one);
    let (ssig1, csig1) = norm2_simd(sbet1, csig1_safe);

    let somg1 = salp0.mul(ssig1);
    let comg1 = csig1;

    // 1-FMA residual refinement gives exact 0.5-ULP s12 / a with zero hardware division
    let inv_a_v = S::splat(inv_a);
    let sig0 = s12.mul(inv_a_v);
    let sig12 = sig0.fnmadd(S::splat(a_val), s12).fma(inv_a_v, sig0);
    let (ssig12, csig12) = sincos_rad_simd(sig12);

    let ssig2 = ssig1.fma(csig12, csig1.mul(ssig12));
    let csig2 = ssig1.fnmadd(ssig12, csig1.mul(csig12));

    let sbet2 = calp0.mul(ssig2);
    let cbet2 = hypot_unit_simd(salp0, calp0.mul(csig2));
    let ok = S::mask_and(m_r2, cbet2.cmp_gt(S::splat(1.0e-9)));

    let lat2 = atan2d_lat_simd(sbet2, cbet2);
    let somg2 = salp0.mul(ssig2);
    let comg2 = csig2;
    let omg12 = atan2_rad_simd(
        comg2.fnmadd(somg1, somg2.mul(comg1)),
        comg2.fma(comg1, somg2.mul(somg1)),
    );
    let lon2 = add_lon_wrap180_simd(lon1, omg12.mul(S::splat(RAD2DEG)));
    let azi2 = atan2d_wrap360_simd(salp0, calp0.mul(csig2));
    let course = Course {
        azi1: [salp1, calp1],
        azi0: [salp0, calp0],
        beta: [[sbet1, cbet1], [sbet2, cbet2]],
        k2: zero,
        eps: zero,
        sigma: [[ssig1, csig1], [ssig2, csig2]],
        sigma12: sig12,
        turn12: [ssig12, csig12],
    };
    ([lat2, lon2, azi2], ok, course)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn direct_ellipsoid_core<S: SimdF64>(
    sbet1: S,
    cbet1: S,
    ssig1: S,
    csig1: S,
    lon1: S,
    salp1: S,
    calp1: S,
    s12: S,
    m_in: S::Mask,
    f_val: f64,
    f1_val: f64,
    b_val: f64,
    inv_b_val: f64,
    ep2_val: f64,
    a3x: &[f64; 6],
    c3x: &[f64; 15],
) -> ([S; 3], S::Mask, Course<S>) {
    let one = S::splat(1.0);
    let two = S::splat(2.0);
    let f1 = S::splat(f1_val);

    let salp0 = salp1.mul(cbet1);
    let calp0 = hypot_unit_simd(calp1, salp1.mul(sbet1));

    let somg1 = salp0.mul(ssig1);
    let comg1 = csig1;

    let k2 = calp0.mul(calp0).mul(S::splat(ep2_val));
    let eps = k2.div(two.mul(one.add(one.add(k2).sqrt())).add(k2));
    let eps2 = eps.mul(eps);
    let eps3 = eps2.mul(eps);
    let eps4 = eps2.mul(eps2);
    let eps5 = eps4.mul(eps);
    let eps6 = eps4.mul(eps2);

    // Zero-division compensated tau12 = s12 / (b * (1 + A1m1)) accurate to 0.501 ULP up to 1e8 m!
    let delta_inv_a1 = one_minus_inv_a1_simd(eps, eps2);
    let inv_b_v = S::splat(inv_b_val);
    let tau0_hi = s12.mul(inv_b_v);
    let tau0_lo = tau0_hi.fnmadd(S::splat(b_val), s12).mul(inv_b_v);
    let tau12 = delta_inv_a1.fnmadd(tau0_hi, tau0_lo).add(tau0_hi);

    let sin2_1 = ssig1.add(ssig1).mul(csig1);
    let ar1_h = csig1.sub(ssig1).mul(csig1.add(ssig1));
    let ar1 = ar1_h.add(ar1_h);

    let c1 = c1f_simd(eps, eps2, eps3, eps4, eps5, eps6);
    let b11 = clenshaw_sin2_simd(sin2_1, ar1, &c1);

    // |b11| <= 0.0026 rad << 0.10 rad -> 10-FMA sincos_rad_small (0.51 ULP)
    let (sb11, cb11) = sincos_rad_small(b11);
    let stau1 = ssig1.fma(cb11, csig1.mul(sb11));
    let ctau1 = ssig1.fnmadd(sb11, csig1.mul(cb11));

    // Only ONE full-range sincos_rad_simd call in the entire direct solver!
    let (st, ct) = sincos_rad_simd(tau12);
    let stau2 = stau1.fma(ct, ctau1.mul(st));
    let ctau2 = stau1.fnmadd(st, ctau1.mul(ct));

    let sin2_tau2 = stau2.add(stau2).mul(ctau2);
    let ar_tau2_h = ctau2.sub(stau2).mul(ctau2.add(stau2));
    let ar_tau2 = ar_tau2_h.add(ar_tau2_h);

    let c1p = c1pf_simd(eps, eps2, eps3, eps4, eps5, eps6);
    let b12p = clenshaw_sin2_simd(sin2_tau2, ar_tau2, &c1p);

    // sig12 = tau12 + (b12p + b11); |dsig| <= 0.0055 << 0.10 -> sincos_rad_small + rotation!
    let dsig = b12p.add(b11);
    let sig12 = tau12.add(dsig);
    let (sd, cd) = sincos_rad_small(dsig);
    let ssig12 = st.fma(cd, ct.mul(sd));
    let csig12 = st.fnmadd(sd, ct.mul(cd));

    let ssig2 = ssig1.fma(csig12, csig1.mul(ssig12));
    let csig2 = ssig1.fnmadd(ssig12, csig1.mul(csig12));

    let sbet2 = calp0.mul(ssig2);
    let cbet2 = hypot_unit_simd(salp0, calp0.mul(csig2));
    let ok = S::mask_and(m_in, cbet2.cmp_gt(S::splat(1.0e-9)));

    let c3 = c3f_simd(c3x, eps, eps2, eps3, eps4, eps5);
    let b31 = clenshaw_sin2_simd(sin2_1, ar1, &c3);
    let sin2_2 = ssig2.add(ssig2).mul(csig2);
    let ar2_h = csig2.sub(ssig2).mul(csig2.add(ssig2));
    let ar2 = ar2_h.add(ar2_h);
    let b32 = clenshaw_sin2_simd(sin2_2, ar2, &c3);
    let b312 = b32.sub(b31);

    let a3 = a3f_simd(a3x, eps, eps2, eps4);
    let a3c = S::splat(-f_val).mul(salp0).mul(a3);

    let somg2 = salp0.mul(ssig2);
    let comg2 = csig2;
    let omg12 = atan2_rad_simd(
        comg2.fnmadd(somg1, somg2.mul(comg1)),
        comg2.fma(comg1, somg2.mul(somg1)),
    );
    let lam12 = a3c.fma(sig12.add(b312), omg12);

    let lat2 = atan2d_lat_simd(sbet2, f1.mul(cbet2));
    let lon2 = add_lon_wrap180_simd(lon1, lam12.mul(S::splat(RAD2DEG)));
    let azi2 = atan2d_wrap360_simd(salp0, calp0.mul(csig2));
    let course = Course {
        azi1: [salp1, calp1],
        azi0: [salp0, calp0],
        beta: [[sbet1, cbet1], [sbet2, cbet2]],
        k2,
        eps,
        sigma: [[ssig1, csig1], [ssig2, csig2]],
        sigma12: sig12,
        turn12: [ssig12, csig12],
    };
    ([lat2, lon2, azi2], ok, course)
}

// ---------------------------------------------------------------------------
// Inverse SIMD Lane Kernels (Sphere + Ellipsoid + Hoisted 1 -> K / K -> 1)
// ---------------------------------------------------------------------------

/// Evaluates one SIMD vector of inverse geodesic problems (`(azi1, azi2, s12, ok_mask)`).
///
/// Specializes at compile time over `ELL_KIND` (`ELL_WGS84`, `ELL_SPHERE`, `ELL_CUSTOM`) and
/// `MODE` (`MODE_BOTH`, `MODE_DIST`, `MODE_AZI`).
#[inline(always)]
pub fn inverse_lanes_simd<S: SimdF64, const ELL_KIND: u8, const MODE: u8>(
    lat1: S,
    lon1: S,
    lat2: S,
    lon2: S,
    params: &GeodSimdParams,
) -> (S, S, S, S::Mask) {
    let zero = S::splat(0.0);

    let (lon12_raw, lon12_lo_raw) = ang_diff_fast_simd(lon1, lon2);
    let lonsign0_neg = lon12_raw.cmp_lt(zero);
    let lon12 = lon12_raw.abs();
    let lon12_lo = S::select(lonsign0_neg, lon12_lo_raw.neg(), lon12_lo_raw);

    let max_lon12 = if ELL_KIND == ELL_SPHERE {
        S::splat(179.9)
    } else {
        S::splat(179.0)
    };
    let m_in = S::mask_and(
        S::mask_and(
            S::mask_and(
                lat1.abs().cmp_le(S::splat(89.5)),
                lat2.abs().cmp_le(S::splat(89.5)),
            ),
            S::mask_and(
                lon1.abs().cmp_le(S::splat(360.0)),
                lon2.abs().cmp_le(S::splat(360.0)),
            ),
        ),
        S::mask_and(
            S::mask_and(lon12.cmp_ge(S::splat(1.0e-5)), lon12.cmp_le(max_lon12)),
            S::mask_or(
                lat1.abs().cmp_ge(S::splat(1.0e-6)),
                lat2.abs().cmp_ge(S::splat(1.0e-6)),
            ),
        ),
    );
    if !S::any_true(m_in) {
        return (zero, zero, zero, m_in);
    }

    let (lat1_s, lat2_s, lon12_s, lon12_lo_s) = if S::all_true(m_in) {
        (lat1, lat2, lon12, lon12_lo)
    } else {
        (
            S::select(m_in, lat1, S::splat(10.0)),
            S::select(m_in, lat2, S::splat(20.0)),
            S::select(m_in, lon12, S::splat(15.0)),
            S::select(m_in, lon12_lo, zero),
        )
    };

    let swapp = lat1_s.abs().cmp_lt(lat2_s.abs());
    let la1 = S::select(swapp, lat2_s, lat1_s);
    let la2 = S::select(swapp, lat1_s, lat2_s);
    let latsign_neg = la1.cmp_ge(zero);
    let la1_c = S::select(latsign_neg, la1.neg(), la1);
    let la2_c = S::select(latsign_neg, la2.neg(), la2);

    let (sp1, cp1) = sincosd_lat_simd(la1_c);
    let (sp2, cp2) = sincosd_lat_simd(la2_c);

    if ELL_KIND == ELL_SPHERE {
        return inverse_sphere_core::<S, MODE>(
            sp1,
            cp1,
            sp2,
            cp2,
            lon12_s,
            lon12_lo_s,
            swapp,
            lonsign0_neg,
            latsign_neg,
            m_in,
            params.a,
        );
    }

    let f1_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.f1
    } else {
        params.f1
    };
    let ep2_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.ep2
    } else {
        params.ep2
    };
    let f1 = S::splat(f1_val);
    let ep2 = S::splat(ep2_val);
    let one = S::splat(1.0);

    let (sbet1, cbet1, sbet2, cbet2) = norm2_pair_simd(sp1.mul(f1), cp1, sp2.mul(f1), cp2);
    let dn1 = sbet1.mul(sbet1).fma(ep2, one).sqrt();
    let dn2 = sbet2.mul(sbet2).fma(ep2, one).sqrt();

    inverse_ellipsoid_core::<S, ELL_KIND, MODE>(
        sbet1,
        cbet1,
        dn1,
        sbet2,
        cbet2,
        dn2,
        lon12_s,
        lon12_lo_s,
        swapp,
        lonsign0_neg,
        latsign_neg,
        m_in,
        params,
    )
}

/// Broadcast-hoisted `1 -> K` or `K -> 1` SIMD inverse kernel reusing precomputed
/// `(sbet, cbet, dn, lon_w)` for the fixed vertex.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn inverse_hoisted_lanes_simd<S: SimdF64, const ELL_KIND: u8, const MODE: u8>(
    fixed: &PrecompGeodVertex,
    fixed_is_start: bool,
    var_lat: S,
    var_lon: S,
    params: &GeodSimdParams,
) -> (S, S, S, S::Mask) {
    let zero = S::splat(0.0);
    let f_lat = S::splat(fixed.lat);
    let f_lon_w = S::splat(fixed.lon_w);
    let v_lon_w = wrap180_fast_simd(var_lon);

    let (lon12_raw, lon12_lo_raw) = if fixed_is_start {
        ang_diff_wrapped_simd(f_lon_w, v_lon_w)
    } else {
        ang_diff_wrapped_simd(v_lon_w, f_lon_w)
    };
    let lonsign0_neg = lon12_raw.cmp_lt(zero);
    let lon12 = lon12_raw.abs();
    let lon12_lo = S::select(lonsign0_neg, lon12_lo_raw.neg(), lon12_lo_raw);

    let max_lon12 = if ELL_KIND == ELL_SPHERE {
        S::splat(179.9)
    } else {
        S::splat(179.0)
    };
    let m_in = S::mask_and(
        S::mask_and(
            var_lat.abs().cmp_le(S::splat(89.5)),
            var_lon.abs().cmp_le(S::splat(360.0)),
        ),
        S::mask_and(
            S::mask_and(lon12.cmp_ge(S::splat(1.0e-5)), lon12.cmp_le(max_lon12)),
            S::mask_or(
                f_lat.abs().cmp_ge(S::splat(1.0e-6)),
                var_lat.abs().cmp_ge(S::splat(1.0e-6)),
            ),
        ),
    );
    if !S::any_true(m_in) {
        return (zero, zero, zero, m_in);
    }

    let safe_vlat = if fixed.lat >= 0.0 {
        S::splat(-10.0)
    } else {
        S::splat(10.0)
    };
    let (vlat_s, lon12_s, lon12_lo_s) = if S::all_true(m_in) {
        (var_lat, lon12, lon12_lo)
    } else {
        (
            S::select(m_in, var_lat, safe_vlat),
            S::select(m_in, lon12, S::splat(15.0)),
            S::select(m_in, lon12_lo, zero),
        )
    };

    let (lat1_s, lat2_s) = if fixed_is_start {
        (f_lat, vlat_s)
    } else {
        (vlat_s, f_lat)
    };

    let swapp = lat1_s.abs().cmp_lt(lat2_s.abs());
    let la1 = S::select(swapp, lat2_s, lat1_s);
    let latsign_neg = la1.cmp_ge(zero);

    let (v_sp, v_cp) = sincosd_lat_simd(vlat_s);
    let f_sb = S::splat(fixed.sbet);
    let f_cb = S::splat(fixed.cbet);

    if ELL_KIND == ELL_SPHERE {
        let (sb1_0, cb1_0, sb2_0, cb2_0) = if fixed_is_start {
            (f_sb, f_cb, v_sp, v_cp)
        } else {
            (v_sp, v_cp, f_sb, f_cb)
        };
        let sb1_sw = S::select(swapp, sb2_0, sb1_0);
        let cb1 = S::select(swapp, cb2_0, cb1_0);
        let sb2_sw = S::select(swapp, sb1_0, sb2_0);
        let cb2 = S::select(swapp, cb1_0, cb2_0);
        let sb1 = S::select(latsign_neg, sb1_sw.neg(), sb1_sw);
        let sb2 = S::select(latsign_neg, sb2_sw.neg(), sb2_sw);
        return inverse_sphere_core::<S, MODE>(
            sb1,
            cb1,
            sb2,
            cb2,
            lon12_s,
            lon12_lo_s,
            swapp,
            lonsign0_neg,
            latsign_neg,
            m_in,
            params.a,
        );
    }

    let f1_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.f1
    } else {
        params.f1
    };
    let ep2_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.ep2
    } else {
        params.ep2
    };
    let one = S::splat(1.0);
    let ep2 = S::splat(ep2_val);
    let (v_sb, v_cb) = norm2_simd(v_sp.mul(S::splat(f1_val)), v_cp);
    let v_dn = v_sb.mul(v_sb).fma(ep2, one).sqrt();
    let f_dn = S::splat(fixed.dn);

    let (sb1_0, cb1_0, dn1_0, sb2_0, cb2_0, dn2_0) = if fixed_is_start {
        (f_sb, f_cb, f_dn, v_sb, v_cb, v_dn)
    } else {
        (v_sb, v_cb, v_dn, f_sb, f_cb, f_dn)
    };
    let sb1_sw = S::select(swapp, sb2_0, sb1_0);
    let cb1 = S::select(swapp, cb2_0, cb1_0);
    let dn1 = S::select(swapp, dn2_0, dn1_0);
    let sb2_sw = S::select(swapp, sb1_0, sb2_0);
    let cb2 = S::select(swapp, cb1_0, cb2_0);
    let dn2 = S::select(swapp, dn1_0, dn2_0);
    let sbet1 = S::select(latsign_neg, sb1_sw.neg(), sb1_sw);
    let sbet2 = S::select(latsign_neg, sb2_sw.neg(), sb2_sw);

    inverse_ellipsoid_core::<S, ELL_KIND, MODE>(
        sbet1,
        cb1,
        dn1,
        sbet2,
        cb2,
        dn2,
        lon12_s,
        lon12_lo_s,
        swapp,
        lonsign0_neg,
        latsign_neg,
        m_in,
        params,
    )
}

/// Pair-precomputed SIMD inverse geodesic kernel consuming SoA-hoisted `(lat, lon_w, sbet, cbet, dn)`
/// for **both** endpoints with zero per-pair latitude trig, `norm2`, `dn`, or longitude wrapping.
///
/// Used by `GeodSoaVertices` matrices (`cdist`, `pdist`, 2-D broadcasting) and fixed-block SIMD
/// geodesic polygon evaluation (`MODE_DIST_AREA` / `MODE_DIST`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn inverse_precomp_pair_lanes_simd<S: SimdF64, const ELL_KIND: u8, const MODE: u8>(
    lat1: S,
    lon1_w: S,
    sbet1_in: S,
    cbet1_in: S,
    dn1_in: S,
    lat2: S,
    lon2_w: S,
    sbet2_in: S,
    cbet2_in: S,
    dn2_in: S,
    endpoints_fast: S::Mask,
    params: &GeodSimdParams,
) -> (S, S, S, S::Mask) {
    let zero = S::splat(0.0);
    let (lon12_raw, lon12_lo_raw) = ang_diff_wrapped_simd(lon1_w, lon2_w);
    let lonsign0_neg = lon12_raw.cmp_lt(zero);
    let lon12 = lon12_raw.abs();
    let lon12_lo = S::select(lonsign0_neg, lon12_lo_raw.neg(), lon12_lo_raw);

    let max_lon12 = if ELL_KIND == ELL_SPHERE {
        S::splat(179.9)
    } else {
        S::splat(179.0)
    };
    let m_in = S::mask_and(
        endpoints_fast,
        S::mask_and(
            S::mask_and(lon12.cmp_ge(S::splat(1.0e-5)), lon12.cmp_le(max_lon12)),
            S::mask_or(
                lat1.abs().cmp_ge(S::splat(1.0e-6)),
                lat2.abs().cmp_ge(S::splat(1.0e-6)),
            ),
        ),
    );
    if !S::any_true(m_in) {
        return (zero, zero, zero, m_in);
    }

    let (lat1_s, lat2_s, lon12_s, lon12_lo_s, sb1_0, cb1_0, dn1_0, sb2_0, cb2_0, dn2_0) =
        if S::all_true(m_in) {
            (
                lat1, lat2, lon12, lon12_lo, sbet1_in, cbet1_in, dn1_in, sbet2_in, cbet2_in, dn2_in,
            )
        } else {
            let one = S::splat(1.0);
            (
                S::select(m_in, lat1, S::splat(10.0)),
                S::select(m_in, lat2, S::splat(20.0)),
                S::select(m_in, lon12, S::splat(15.0)),
                S::select(m_in, lon12_lo, zero),
                S::select(m_in, sbet1_in, S::splat(0.1730689340982297)),
                S::select(m_in, cbet1_in, S::splat(0.9849097136540519)),
                S::select(m_in, dn1_in, one),
                S::select(m_in, sbet2_in, S::splat(0.3409588936404493)),
                S::select(m_in, cbet2_in, S::splat(0.9400782057071001)),
                S::select(m_in, dn2_in, one),
            )
        };

    let swapp = lat1_s.abs().cmp_lt(lat2_s.abs());
    let la1 = S::select(swapp, lat2_s, lat1_s);
    let latsign_neg = la1.cmp_ge(zero);

    let sb1_sw = S::select(swapp, sb2_0, sb1_0);
    let cb1 = S::select(swapp, cb2_0, cb1_0);
    let sb2_sw = S::select(swapp, sb1_0, sb2_0);
    let cb2 = S::select(swapp, cb1_0, cb2_0);
    let sbet1 = S::select(latsign_neg, sb1_sw.neg(), sb1_sw);
    let sbet2 = S::select(latsign_neg, sb2_sw.neg(), sb2_sw);

    if ELL_KIND == ELL_SPHERE {
        return inverse_sphere_core::<S, MODE>(
            sbet1,
            cb1,
            sbet2,
            cb2,
            lon12_s,
            lon12_lo_s,
            swapp,
            lonsign0_neg,
            latsign_neg,
            m_in,
            params.a,
        );
    }

    let dn1 = S::select(swapp, dn2_0, dn1_0);
    let dn2 = S::select(swapp, dn1_0, dn2_0);
    inverse_ellipsoid_core::<S, ELL_KIND, MODE>(
        sbet1,
        cb1,
        dn1,
        sbet2,
        cb2,
        dn2,
        lon12_s,
        lon12_lo_s,
        swapp,
        lonsign0_neg,
        latsign_neg,
        m_in,
        params,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn inverse_sphere_core<S: SimdF64, const MODE: u8>(
    sbet1: S,
    cbet1: S,
    sbet2: S,
    cbet2: S,
    lon12: S,
    lon12_lo: S,
    swapp: S::Mask,
    lonsign0_neg: S::Mask,
    latsign_neg: S::Mask,
    m_in: S::Mask,
    a_val: f64,
) -> (S, S, S, S::Mask) {
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let (slam12, clam12) = sincos_lon12_simd(lon12, lon12_lo);

    let sbet12 = cbet2.fnmadd(sbet1, sbet2.mul(cbet1));
    let sbet12a = cbet2.fma(sbet1, sbet2.mul(cbet1));
    let salp1 = cbet2.mul(slam12);
    let slam12_sq = slam12.mul(slam12);
    let pos_c = clam12.cmp_ge(zero);
    let inv_1pc = one.div(one.add(clam12.abs()));
    let term = slam12_sq.mul(inv_1pc);
    let calp1 = S::select(
        pos_c,
        cbet2.mul(sbet1).fma(term, sbet12),
        cbet2.mul(sbet1).fnmadd(term, sbet12a),
    );

    let hypot_sq = salp1.fma(salp1, calp1.mul(calp1));
    // Require sin(sig12) >= 1e-4 (~637 m on Earth) so sub-kilometer azimuths match 1-word pyproj
    let ok = S::mask_and(m_in, hypot_sq.cmp_ge(S::splat(1.0e-8)));

    let (ssig12, csig12, s12) = if MODE != MODE_AZI {
        let ss = hypot_sq.sqrt();
        let cs = cbet1.mul(cbet2).fma(clam12, sbet1.mul(sbet2));
        let sig12 = atan2_rad_simd(ss, cs);
        (ss, cs, sig12.mul(S::splat(a_val)).add(zero))
    } else {
        (zero, one, zero)
    };

    if MODE == MODE_DIST_AREA {
        let t2 = S::select(pos_c, term, one.sub(clam12));
        let calp2 = cbet1.mul(sbet2).fnmadd(t2, sbet12);

        let inv_r = one.div(S::select(ok, ssig12, one));
        let sa1_u = salp1.mul(inv_r);
        let ca1_u = calp1.mul(inv_r);
        let ca2_u = calp2.mul(inv_r);
        let salp0 = sa1_u.mul(cbet1);
        let calp0 = hypot_unit_simd(ca1_u, sa1_u.mul(sbet1));
        let (ssig1, csig1, _ssig2, csig2) =
            norm2_pair_simd(sbet1, ca1_u.mul(cbet1), sbet2, ca2_u.mul(cbet2));

        let le_zero = csig12.cmp_le(zero);
        let one_p_cs = S::select(le_zero, one, one.add(csig12));
        let s_neg = csig1.mul(one.sub(csig12)).add(ssig12.mul(ssig1));
        let s_pos = ssig12.mul(csig1.mul(ssig12).div(one_p_cs).add(ssig1));
        let salp12 = calp0.mul(salp0).mul(S::select(le_zero, s_neg, s_pos));
        let calp12 = salp0.mul(salp0).add(calp0.mul(calp0).mul(csig1.mul(csig2)));
        let total = S::splat(a_val * a_val).mul(atan2_rad_simd(salp12, calp12));
        let neg_area = mask_xor::<S>(lonsign0_neg, latsign_neg);
        let big_s12 = S::select(neg_area, total.neg(), total).add(zero);
        return (big_s12, zero, s12, ok);
    }

    let (azi1, azi2) = if MODE != MODE_DIST {
        let salp2 = cbet1.mul(slam12);
        let t2 = S::select(pos_c, term, one.sub(clam12));
        let calp2 = cbet1.mul(sbet2).fnmadd(t2, sbet12);

        let ca_neg = mask_xor::<S>(swapp, latsign_neg);
        let sa1_0 = S::select(swapp, salp2, salp1);
        let ca1_0 = S::select(swapp, calp2, calp1);
        let sa1 = S::select(lonsign0_neg, sa1_0.neg(), sa1_0);
        let ca1 = S::select(ca_neg, ca1_0.neg(), ca1_0);
        let a1 = atan2d_wrap360_simd(sa1, ca1);

        let a2 = if MODE == MODE_BOTH {
            let sa2_0 = S::select(swapp, salp1, salp2);
            let ca2_0 = S::select(swapp, calp1, calp2);
            let sa2 = S::select(lonsign0_neg, sa2_0.neg(), sa2_0);
            let ca2 = S::select(ca_neg, ca2_0.neg(), ca2_0);
            atan2d_wrap360_simd(sa2, ca2)
        } else {
            zero
        };
        (a1, a2)
    } else {
        (zero, zero)
    };

    (azi1, azi2, s12, ok)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn inverse_ellipsoid_core<S: SimdF64, const ELL_KIND: u8, const MODE: u8>(
    sbet1: S,
    cbet1: S,
    dn1: S,
    sbet2_in: S,
    cbet2_in: S,
    dn2: S,
    lon12: S,
    lon12_lo: S,
    swapp: S::Mask,
    lonsign0_neg: S::Mask,
    latsign_neg: S::Mask,
    m_in: S::Mask,
    params: &GeodSimdParams,
) -> (S, S, S, S::Mask) {
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let two = S::splat(2.0);

    let a_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.a
    } else {
        params.a
    };
    let b_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.b
    } else {
        params.b
    };
    let f_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.f
    } else {
        params.f
    };
    let f1_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.f1
    } else {
        params.f1
    };
    let ep2_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.ep2
    } else {
        params.ep2
    };
    let etol2_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.etol2
    } else {
        params.etol2
    };
    let astroid_k_val = if ELL_KIND == ELL_WGS84 {
        GeodSimdParams::WGS84.astroid_k
    } else {
        params.astroid_k
    };
    let a3x = if ELL_KIND == ELL_WGS84 {
        &GeodSimdParams::WGS84.a3x
    } else {
        &params.a3x
    };
    let c3x = if ELL_KIND == ELL_WGS84 {
        &GeodSimdParams::WGS84.c3x
    } else {
        &params.c3x
    };

    let f1 = S::splat(f1_val);
    let ep2 = S::splat(ep2_val);

    // Exact Karney equal-latitude symmetry snapping
    let high_lat = cbet1.cmp_lt(sbet1.neg());
    let eq_cbet = S::mask_and(high_lat, cbet2_in.cmp_eq(cbet1));
    let sbet2 = S::select(eq_cbet, sbet1.copysign(sbet2_in), sbet2_in);
    let eq_sbet = S::mask_and(S::mask_not(high_lat), sbet2.abs().cmp_eq(sbet1.neg()));
    let cbet2 = S::select(eq_sbet, cbet1, cbet2_in);

    // Precompute loop-invariant inv_cbet2 & cancellation-free (dn2 - dn1) in ONE vdivpd!
    let dn_sum = dn1.add(dn2);
    let inv_both = one.div(cbet2.mul(dn_sum));
    let inv_cbet2 = dn_sum.mul(inv_both);
    let inv_dn_sum = cbet2.mul(inv_both);
    let dn2_m_dn1 = ep2
        .mul(sbet2.sub(sbet1))
        .mul(sbet2.add(sbet1))
        .mul(inv_dn_sum);

    // Always >= 0 since |lat1_c| >= |lat2_c| -> cbet2 >= cbet1 and -sbet1 >= |sbet2|
    let cbet_diff_prod = S::select(
        high_lat,
        cbet2.sub(cbet1).mul(cbet2.add(cbet1)),
        sbet1.sub(sbet2).mul(sbet1.add(sbet2)),
    )
    .max(zero);

    let (slam12, clam12) = sincos_lon12_simd(lon12, lon12_lo);
    let lam12 = lon12.mul(S::splat(DEG2RAD));

    // Karney InverseStart (spherical + optional shortline refinement)
    let sbet12 = cbet2.fnmadd(sbet1, sbet2.mul(cbet1));
    let cbet12 = cbet2.fma(cbet1, sbet2.mul(sbet1));
    let sbet12a = cbet2.fma(sbet1, sbet2.mul(cbet1));
    let shortline = S::mask_and(
        cbet12.cmp_ge(zero),
        S::mask_and(
            sbet12.cmp_lt(S::splat(0.5)),
            cbet2.mul(lam12).cmp_lt(S::splat(0.5)),
        ),
    );

    let (somg12, comg12) = if S::any_true(shortline) {
        let sbm = sbet1.add(sbet2);
        let cbm = cbet1.add(cbet2);
        let sbm2 = sbm.mul(sbm);
        let denom = S::select(shortline, cbm.fma(cbm, sbm2), one);
        let sbetm2 = sbm2.div(denom);
        let dnm = ep2.fma(sbetm2, one).sqrt();
        let omg12_s = S::select(shortline, lam12.div(f1.mul(dnm)), zero);
        let (so_s, co_s) = sincos_rad_simd(omg12_s);
        (
            S::select(shortline, so_s, slam12),
            S::select(shortline, co_s, clam12),
        )
    } else {
        (slam12, clam12)
    };

    let salp1_raw = cbet2.mul(somg12);
    let pos_c = comg12.cmp_ge(zero);
    let somg12_sq = somg12.mul(somg12);
    let t_div = somg12_sq.div(one.add(comg12.abs()));
    let calp1_raw = S::select(
        pos_c,
        cbet2.mul(sbet1).fma(t_div, sbet12),
        cbet2.mul(sbet1).fnmadd(t_div, sbet12a),
    );
    let ssig12_0 = hypot_unit_simd(salp1_raw, calp1_raw);
    let csig12_0 = cbet1.mul(cbet2).fma(comg12, sbet1.mul(sbet2));

    // Guard legs < ~637 m (sin(sig12) < 1e-4 rad) so 0.5-ULP compensated DEG2RAD vs 1-word
    // pyproj DEG2RAD never exceeds ~1.5e-10 deg on sub-kilometer legs.
    let min_ssig = if etol2_val > 1.0e-4 {
        etol2_val
    } else {
        1.0e-4
    };
    let not_tiny_short = ssig12_0.cmp_ge(S::splat(min_ssig));
    let not_astroid = S::mask_or(
        csig12_0.cmp_ge(zero),
        ssig12_0.cmp_ge(S::splat(astroid_k_val).mul(cbet1).mul(cbet1)),
    );
    let valid = S::mask_and(
        m_in,
        S::mask_and(
            not_tiny_short,
            S::mask_and(not_astroid, salp1_raw.cmp_gt(S::splat(1.0e-12))),
        ),
    );
    if !S::any_true(valid) {
        return (zero, zero, zero, valid);
    }

    let inv_r0 = one.div(S::select(valid, ssig12_0, one));
    let mut salp1 = S::select(
        valid,
        salp1_raw.mul(inv_r0),
        S::splat(core::f64::consts::FRAC_1_SQRT_2),
    );
    let mut calp1 = S::select(
        valid,
        calp1_raw.mul(inv_r0),
        S::splat(core::f64::consts::FRAC_1_SQRT_2),
    );

    let mut active = valid;
    let mut done = zero.cmp_ne(zero); // all false

    // Frozen per-lane converged snapshots (strictly lane-independent)
    let mut f_salp1 = salp1;
    let mut f_calp1 = calp1;
    let mut f_sig12 = zero;
    let mut f_sin2_1 = zero;
    let mut f_ar1 = zero;
    let mut f_sin2_2 = zero;
    let mut f_ar2 = zero;
    let mut f_eps = zero;
    let mut f_a1m1 = zero;
    let mut f_salp0 = zero;
    let mut f_v = zero;

    let neg_f = S::splat(-f_val);
    let cc2_min_ok = cbet2.mul(S::splat(1.0e-12));
    let cc2_fast_ok = cbet2.mul(S::splat(1.0e-5));

    let mut iter = 0usize;
    while iter < MAX_SIMD_ITERS {
        let salp0 = salp1.mul(cbet1);
        let calp0 = hypot_unit_simd(calp1, salp1.mul(sbet1));

        let cc1 = calp1.mul(cbet1);
        let cc2 = cc1.fma(cc1, cbet_diff_prod).sqrt();

        // 3-way Montgomery batch inversion: (r1, r2, d_eps) in ONE vdivpd!
        let r1 = sbet1.fma(sbet1, cc1.mul(cc1)).sqrt();
        let r2 = sbet2.fma(sbet2, cc2.mul(cc2)).sqrt();
        let k2 = calp0.mul(calp0).mul(ep2);
        let d_eps = two.mul(one.add(one.add(k2).sqrt())).add(k2);

        let r12 = r1.mul(r2);
        let inv_all = one.div(r12.mul(d_eps));
        let inv_r12 = d_eps.mul(inv_all);
        let inv_r1 = r2.mul(inv_r12);
        let inv_r2 = r1.mul(inv_r12);
        let eps = k2.mul(r12.mul(inv_all));

        let ssig1 = sbet1.mul(inv_r1);
        let csig1 = cc1.mul(inv_r1);
        let ssig2 = sbet2.mul(inv_r2);
        let csig2 = cc2.mul(inv_r2);

        let somg1 = salp0.mul(sbet1);
        let somg2 = salp0.mul(sbet2);

        let ssig12_raw = ssig1.fnmadd(csig2, csig1.mul(ssig2));
        let ssig12 = ssig12_raw.max(zero);
        let csig12 = csig1.fma(csig2, ssig1.mul(ssig2));

        let somg12 = somg1.fnmadd(cc2, cc1.mul(somg2)).max(zero);
        let comg12 = cc1.fma(cc2, somg1.mul(somg2));
        let seta = comg12.fnmadd(slam12, somg12.mul(clam12));
        let ceta = comg12.fma(clam12, somg12.mul(slam12));

        // 2-way Montgomery batch inversion for (eta, sig12) in ONE vdivpd!
        let (eta, sig12) = atan2_rad_pair_simd(seta, ceta, ssig12, csig12);

        let eps2 = eps.mul(eps);
        let eps3 = eps2.mul(eps);
        let eps4 = eps2.mul(eps2);
        let eps5 = eps4.mul(eps);
        let eps6 = eps4.mul(eps2);

        let sin2_1 = ssig1.add(ssig1).mul(csig1);
        let ar1_h = csig1.sub(ssig1).mul(csig1.add(ssig1));
        let ar1 = ar1_h.add(ar1_h);

        let sin2_2 = ssig2.add(ssig2).mul(csig2);
        let ar2_h = csig2.sub(ssig2).mul(csig2.add(ssig2));
        let ar2 = ar2_h.add(ar2_h);

        // Longitude series C3 + A3
        let c3 = c3f_simd(c3x, eps, eps2, eps3, eps4, eps5);
        let b312 = clenshaw_sin2_simd(sin2_2, ar2, &c3).sub(clenshaw_sin2_simd(sin2_1, ar1, &c3));
        let a3 = a3f_simd(a3x, eps, eps2, eps4);
        let domg12 = neg_f.mul(a3).mul(salp0).mul(sig12.add(b312));
        let v = eta.add(domg12);

        // Derivative m12b using fused D = (1 + A1m1)*C1 - (1 + A2m1)*C2 (1 Clenshaw pair, 0 divs!)
        let (a1m1, a2m1) = a1m1_a2m1_simd(eps, eps2, eps4);
        let a1 = one.add(a1m1);
        let a2 = one.add(a2m1);
        let d_c = d_series_simd(a1, a2, eps, eps2, eps3, eps4, eps5, eps6);
        let ab1_m_ab2 =
            clenshaw_sin2_simd(sin2_2, ar2, &d_c).sub(clenshaw_sin2_simd(sin2_1, ar1, &d_c));
        let j12 = a1m1.sub(a2m1).fma(sig12, ab1_m_ab2);
        let m12b = csig1
            .mul(csig2)
            .fnmadd(j12, dn2.fma(ssig12_raw, dn2_m_dn1.mul(ssig1.mul(csig2))));

        // Homogeneous Newton rotation (1 vdivpd, 0 trig)
        let den_t = f1.mul(m12b);
        let num_t = v.neg().mul(cc2);
        let num_abs = num_t.abs();
        let v_abs = v.abs();

        let nsalp1_raw = den_t.fma(salp1, num_t.mul(calp1));
        let ncalp1_raw = num_t.fnmadd(salp1, den_t.mul(calp1));

        let step_ok = S::mask_and(
            S::mask_and(
                den_t.cmp_gt(S::splat(1.0e-15)),
                num_abs.cmp_lt(den_t.mul(S::splat(0.5))),
            ),
            S::mask_and(cc2.cmp_gt(cc2_min_ok), nsalp1_raw.cmp_gt(zero)),
        );

        let (nsalp1, ncalp1) = norm2_simd(
            S::select(step_ok, nsalp1_raw, salp1),
            S::select(step_ok, ncalp1_raw, calp1),
        );

        let tight_conv = S::mask_and(
            v_abs.cmp_le(S::splat(1.0e-13)),
            num_abs.cmp_le(den_t.mul(S::splat(1.0e-12))),
        );
        let fast_conv = S::mask_and(
            cc2.cmp_ge(cc2_fast_ok),
            S::mask_and(
                v_abs.cmp_le(S::splat(1.0e-10)),
                num_abs.cmp_le(den_t.mul(S::splat(1.0e-10))),
            ),
        );
        let conv_now = S::mask_and(step_ok, S::mask_or(tight_conv, fast_conv));
        let newly_done = S::mask_and(active, conv_now);

        if S::any_true(newly_done) {
            f_salp1 = S::select(newly_done, nsalp1, f_salp1);
            f_calp1 = S::select(newly_done, ncalp1, f_calp1);
            if MODE != MODE_AZI {
                f_sig12 = S::select(newly_done, sig12, f_sig12);
                f_sin2_1 = S::select(newly_done, sin2_1, f_sin2_1);
                f_ar1 = S::select(newly_done, ar1, f_ar1);
                f_sin2_2 = S::select(newly_done, sin2_2, f_sin2_2);
                f_ar2 = S::select(newly_done, ar2, f_ar2);
                f_eps = S::select(newly_done, eps, f_eps);
                f_a1m1 = S::select(newly_done, a1m1, f_a1m1);
                f_salp0 = S::select(newly_done, salp0, f_salp0);
                f_v = S::select(newly_done, v, f_v);
            }
            done = S::mask_or(done, newly_done);
        }

        // Keep only lanes that are still active, had a valid step, and did not converge yet
        active = S::mask_and(active, S::mask_andnot(step_ok, conv_now));
        if !S::any_true(active) {
            break;
        }
        salp1 = S::select(active, nsalp1, salp1);
        calp1 = S::select(active, ncalp1, calp1);
        iter += 1;
    }

    if !S::any_true(done) {
        return (zero, zero, zero, done);
    }

    // Distance with Clairaut/Gauss first-order residual correction:
    // s12 = b * (1 + A1m1) * (sig12 + B12 - B11) - a * salp0 * v + O(a * |v * dalp1|)
    let s12 = if MODE != MODE_AZI {
        let e2 = f_eps.mul(f_eps);
        let e3 = e2.mul(f_eps);
        let e4 = e2.mul(e2);
        let e5 = e4.mul(f_eps);
        let e6 = e4.mul(e2);
        let c1 = c1f_simd(f_eps, e2, e3, e4, e5, e6);
        let b1 =
            clenshaw_sin2_simd(f_sin2_2, f_ar2, &c1).sub(clenshaw_sin2_simd(f_sin2_1, f_ar1, &c1));
        let sig_p_b1 = f_sig12.add(b1);
        let s12b = f_a1m1.fma(sig_p_b1, sig_p_b1);
        let s12_base = S::splat(b_val).mul(s12b);
        S::splat(a_val).mul(f_salp0).fnmadd(f_v, s12_base).add(zero)
    } else {
        zero
    };

    if MODE == MODE_DIST_AREA {
        let e2_val = if ELL_KIND == ELL_WGS84 {
            GeodSimdParams::WGS84.e2
        } else {
            params.e2
        };
        let c2_val = if ELL_KIND == ELL_WGS84 {
            GeodSimdParams::WGS84.c2
        } else {
            params.c2
        };
        let c4x = if ELL_KIND == ELL_WGS84 {
            &GeodSimdParams::WGS84.c4x
        } else {
            &params.c4x
        };

        let f_cc1 = f_calp1.mul(cbet1);
        let f_cc2 = f_cc1.fma(f_cc1, cbet_diff_prod).sqrt();
        let salp0 = f_salp1.mul(cbet1);
        let calp0 = hypot_unit_simd(f_calp1, f_salp1.mul(sbet1));

        let (ssig1, csig1, ssig2, csig2) = norm2_pair_simd(sbet1, f_cc1, sbet2, f_cc2);
        let ssig12 = ssig1.fnmadd(csig2, csig1.mul(ssig2)).max(zero);
        let csig12 = csig1.fma(csig2, ssig1.mul(ssig2));

        let area = AreaSeries {
            ep2: ep2_val,
            a2e2: a_val * a_val * e2_val,
            c2: c2_val,
            c4x,
        };
        let total = area_simd(
            [salp0, calp0],
            [ssig1, csig1, ssig2, csig2],
            [ssig12, csig12],
            &area,
        );
        let neg_area = mask_xor::<S>(lonsign0_neg, latsign_neg);
        let big_s12 = S::select(neg_area, total.neg(), total).add(zero);
        return (big_s12, zero, s12, done);
    }

    // Azimuths from post-Newton quadratic-precision (f_salp1, f_calp1) & (f_salp2, f_calp2)
    let (azi1, azi2) = if MODE != MODE_DIST {
        let f_salp2 = f_salp1.mul(cbet1).mul(inv_cbet2);
        let f_cc1 = f_calp1.mul(cbet1);
        let f_calp2 = f_cc1.fma(f_cc1, cbet_diff_prod).sqrt().mul(inv_cbet2);

        let ca_neg = mask_xor::<S>(swapp, latsign_neg);

        let sa1_0 = S::select(swapp, f_salp2, f_salp1);
        let ca1_0 = S::select(swapp, f_calp2, f_calp1);
        let sa1 = S::select(lonsign0_neg, sa1_0.neg(), sa1_0);
        let ca1 = S::select(ca_neg, ca1_0.neg(), ca1_0);
        if MODE == MODE_START {
            return (sa1, ca1, s12, done);
        }
        let a1 = atan2d_wrap360_simd(sa1, ca1);

        let a2 = if MODE == MODE_BOTH {
            let sa2_0 = S::select(swapp, f_salp1, f_salp2);
            let ca2_0 = S::select(swapp, f_calp1, f_calp2);
            let sa2 = S::select(lonsign0_neg, sa2_0.neg(), sa2_0);
            let ca2 = S::select(ca_neg, ca2_0.neg(), ca2_0);
            atan2d_wrap360_simd(sa2, ca2)
        } else {
            zero
        };
        (a1, a2)
    } else {
        (zero, zero)
    };

    (azi1, azi2, s12, done)
}

// ---------------------------------------------------------------------------
// Precomputed Vertex Constructors (using SimdF64 for 0-ULP cross-ISA parity)
// ---------------------------------------------------------------------------

/// Evaluates `(sbet, cbet, dn, lon_w)` via `S: SimdF64` so precomputed hoisted vertices are
/// bit-identical to elementwise SIMD loads across every ISA.
#[inline(always)]
pub(crate) fn precompute_vertex_simd<S: SimdF64>(
    lat: f64,
    lon: f64,
    ell: &GeodesicEllipsoid,
) -> PrecompGeodVertex {
    let valid = lat.abs() <= 90.0 && lon.is_finite();
    if !valid {
        return PrecompGeodVertex {
            valid: false,
            fast: false,
            lat,
            lon,
            lon_w: f64::NAN,
            sbet: f64::NAN,
            cbet: f64::NAN,
            dn: f64::NAN,
        };
    }
    let fast = lat.abs() <= 89.5 && lon.abs() <= 360.0;
    if !fast {
        return PrecompGeodVertex {
            valid: true,
            fast: false,
            lat,
            lon,
            lon_w: 0.0,
            sbet: 0.0,
            cbet: 1.0,
            dn: 1.0,
        };
    }
    let (sp, cp) = sincosd_lat_simd(S::splat(lat));
    let (sb, cb, dn) = if ell.is_sphere {
        (sp, cp, S::splat(1.0))
    } else {
        let (sb_v, cb_v) = norm2_simd(sp.mul(S::splat(ell.f1)), cp);
        let dn_v = sb_v.mul(sb_v).fma(S::splat(ell.ep2), S::splat(1.0)).sqrt();
        (sb_v, cb_v, dn_v)
    };
    let lw = wrap180_fast_simd(S::splat(lon));
    let mut buf = [0.0_f64; 8];
    sb.store_unaligned(&mut buf);
    let sbet = buf[0];
    cb.store_unaligned(&mut buf);
    let cbet = buf[0];
    dn.store_unaligned(&mut buf);
    let dn_f = buf[0];
    lw.store_unaligned(&mut buf);
    let lon_w = buf[0];
    PrecompGeodVertex {
        valid: true,
        fast: true,
        lat,
        lon,
        lon_w,
        sbet,
        cbet,
        dn: dn_f,
    }
}

/// Evaluates `(sbet1, cbet1, lon1_w)` via `S: SimdF64` for broadcast-hoisted `1 -> K` direct.
#[inline(always)]
pub(crate) fn precompute_direct_start_simd<S: SimdF64>(
    lat1: f64,
    lon1: f64,
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
) -> PrecompGeodDirectStart {
    let valid = lat1.abs() <= 90.0 && lon1.is_finite();
    if !valid {
        return PrecompGeodDirectStart {
            valid: false,
            fast: false,
            lat1,
            lon1,
            lon1_w: f64::NAN,
            sbet1: f64::NAN,
            cbet1: f64::NAN,
        };
    }
    let fast = lat1.abs() <= highest_start(is_wgs84) && lon1.abs() <= 360.0;
    if !fast {
        return PrecompGeodDirectStart {
            valid: true,
            fast: false,
            lat1,
            lon1,
            lon1_w: 0.0,
            sbet1: 0.0,
            cbet1: 1.0,
        };
    }
    let (sb, cb) = if is_wgs84 {
        let p = Point::new(S::splat(lat1), S::splat(lon1), &InverseSeries::WGS84);
        (p.s, p.c)
    } else {
        let (sp, cp) = sincosd_lat_simd(S::splat(lat1));
        if ell.is_sphere {
            (sp, cp)
        } else {
            norm2_simd(sp.mul(S::splat(ell.f1)), cp)
        }
    };
    let lw = wrap180_fast_simd(S::splat(lon1));
    let mut buf = [0.0_f64; 8];
    sb.store_unaligned(&mut buf);
    let sbet1 = buf[0];
    cb.store_unaligned(&mut buf);
    let cbet1 = buf[0];
    lw.store_unaligned(&mut buf);
    let lon1_w = buf[0];
    PrecompGeodDirectStart {
        valid: true,
        fast: true,
        lat1,
        lon1,
        lon1_w,
        sbet1,
        cbet1,
    }
}
