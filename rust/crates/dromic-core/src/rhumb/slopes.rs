//! Slopes of rhumb lines: how azimuths, lengths, and end points change with the given numbers.
//!
//! All slopes are closed formulas of the numbers that the results come from
//! (`docs/derivation.md`, Section 5.6). They hold for parallels, meridians, and the equator as for
//! all other lines, and for lines of any length. Slopes that do not exist are zero, and so are those
//! for invalid numbers.
//!
//! # Example
//!
//! ```
//! use dromic_core::EllipsoidParams;
//! use dromic_core::pool::ExecOpts;
//! use dromic_core::rhumb::slopes::rhumb_distance_slopes_f64;
//!
//! // Along the parallel 60° N, and what a degree more of each coordinate changes
//! let points: [&[f64]; 4] = [&[60.0], &[0.0], &[60.0], &[1.0]];
//! let [mut s12, mut lat1, mut lat2, mut lon2] = [[0.0]; 4];
//! let out = [&mut s12[..], &mut lat1[..], &mut lat2[..], &mut lon2[..]];
//! rhumb_distance_slopes_f64(points, &EllipsoidParams::WGS84, out, ExecOpts::SERIAL);
//! assert!((s12[0] - 55_800.0).abs() < 1.0 && (lon2[0] - s12[0]).abs() < 1e-9);
//! assert!((lat1[0] - lat2[0]).abs() < 1e-9 && lat1[0] < 0.0);
//! ```

use crate::constants::{
    C_MU_CHI, C_MU_CHI_EXACT, DEG2RAD, RAD2DEG, WGS84_A, WGS84_E2, WGS84_RQ, eval_horner_n,
};
use crate::ellipsoid::EllipsoidParams;
use crate::math::{f_sqrt, rem360_ieee, sincosd, sincosd_lat};
use crate::pool::ExecOpts;
use crate::rhumb::batch::{
    ELL_CUSTOM, ELL_SPHERE, ELL_WGS84, MODE_AZI, MODE_BOTH, MODE_DIST, along_simd, between_simd,
    dir_lanes_simd, dir_scalar_fallback_rhumb, fast_band_mask, inv_scalar_fallback_rhumb,
    lon_apart_simd, start_simd,
};
use crate::rhumb::scalar::lon12_deg;
use crate::simd::{SimdF64, SimdKernel, dispatch_single};
use crate::with_slopes::{WithSlopes, evaluate, first};

/// `(1 - x / tan(x)) / x^2` as a polynomial of `x^2`.
const COTANGENT: [f64; 10] = [
    1.0 / 3.0,
    1.0 / 45.0,
    2.0 / 945.0,
    1.0 / 4725.0,
    2.0 / 93555.0,
    1382.0 / 638_512_875.0,
    4.0 / 18_243_225.0,
    3617.0 / 162_820_783_125.0,
    87734.0 / 38_979_295_480_125.0,
    349_222.0 / 1_531_329_465_290_625.0,
];

/// `(sinh(x) / x - 1) / x^2` as a polynomial of `x^2`.
const HYPERBOLIC_SINE: [f64; 9] = [
    1.0 / 6.0,
    1.0 / 120.0,
    1.0 / 5040.0,
    1.0 / 362_880.0,
    1.0 / 39_916_800.0,
    1.0 / 6_227_020_800.0,
    1.0 / 1_307_674_368_000.0,
    1.0 / 355_687_428_096_000.0,
    1.0 / 121_645_100_408_832_000.0,
];

/// The latitudes of both ends of a rhumb line, as their sines and cosines, and their differences.
#[derive(Copy, Clone)]
pub(crate) struct Band<S> {
    /// Geographic latitudes
    pub(crate) phi: [[S; 2]; 2],
    /// Conformal latitudes
    pub(crate) chi: [[S; 2]; 2],
    /// Half the difference of the conformal latitudes
    pub(crate) half_chi12: S,
    /// Difference of the isometric latitudes
    pub(crate) psi12: S,
    pub(crate) sinh_psi12: S,
    /// Numerator and denominator of `mu12 / chi12 - 1`. The difference `mu12` is that of the
    /// rectifying latitudes.
    pub(crate) excess: [S; 2],
}

impl<S: SimdF64> Band<S> {
    #[inline(always)]
    pub(crate) fn splat(x: f64) -> Self {
        let x = S::splat(x);
        Self {
            phi: [[x; 2]; 2],
            chi: [[x; 2]; 2],
            half_chi12: x,
            psi12: x,
            sinh_psi12: x,
            excess: [x; 2],
        }
    }
}

/// What the slopes need to know of an ellipsoid.
#[derive(Copy, Clone)]
pub(crate) struct Body {
    pub(crate) a: f64,
    e2: f64,
    /// Radius of the rectifying sphere
    pub(crate) rq: f64,
    /// `2 l c_l`, `4 l^2 c_l`, and `4 l^3 c_l / 3` with the coefficients `c_l` of
    /// `mu - chi = sum_l c_l sin(2 l chi)`
    radius: [f64; 6],
    bend: [f64; 6],
    twist: [f64; 6],
}

impl Body {
    pub(crate) const WGS84: Self = Self::new(WGS84_A, WGS84_E2, WGS84_RQ, C_MU_CHI);

    const fn new(a: f64, e2: f64, rq: f64, c: [f64; 6]) -> Self {
        let (mut radius, mut bend, mut twist) = ([0.0; 6], [0.0; 6], [0.0; 6]);
        let mut i = 0;
        while i < 6 {
            let l = (i + 1) as f64;
            radius[i] = 2.0 * l * c[i];
            bend[i] = 4.0 * l * l * c[i];
            twist[i] = 4.0 * l * l * l * c[i] / 3.0;
            i += 1;
        }
        Self {
            a,
            e2,
            rq,
            radius,
            bend,
            twist,
        }
    }

    pub(crate) fn of(ell: &EllipsoidParams) -> Self {
        let c = eval_horner_n(&C_MU_CHI_EXACT, ell.f / (2.0 - ell.f));
        Self::new(ell.a, ell.e2, ell.rq, c)
    }

    /// `d mu / d phi`, the radius of curvature of the meridian over that of the rectifying sphere.
    pub(crate) fn meridian(&self, sin_phi: f64) -> f64 {
        let w2 = 1.0 - self.e2 * sin_phi * sin_phi;
        self.a * (1.0 - self.e2) / (self.rq * w2 * f_sqrt(w2))
    }
}

/// The constants of [`Body::WGS84`] are known when the kernels are compiled.
#[inline(always)]
pub(crate) fn constants<const ELL_KIND: u8>(body: &Body) -> &Body {
    if ELL_KIND == ELL_WGS84 {
        &Body::WGS84
    } else {
        body
    }
}

#[inline(always)]
fn polynomial<S: SimdF64, const N: usize>(c: &[f64; N], x: S) -> S {
    let mut i = N - 1;
    let mut y = S::splat(c[i]);
    while i > 0 {
        i -= 1;
        y = y.fma(x, S::splat(c[i]));
    }
    y
}

/// `sum_l c[l - 1] cos(l x)` for `u = 2 cos(x)`.
#[inline(always)]
fn cosines<S: SimdF64>(c: &[f64; 6], u: S) -> S {
    let (mut b0, mut b1) = (S::splat(c[5]), S::splat(0.0));
    let mut i = 5;
    while i > 0 {
        i -= 1;
        let b = u.fma(b0, S::splat(c[i]).sub(b1));
        (b0, b1) = (b, b0);
    }
    S::splat(0.5).mul(u).fmsub(b0, b1)
}

/// Radii in units of that of the rectifying sphere.
#[derive(Copy, Clone)]
pub(crate) struct Radii<S> {
    /// Radii of the parallels through both ends
    pub(crate) ends: [S; 2],
    /// Length of the line over its length in Mercator's map of a sphere with radius 1
    pub(crate) mean: S,
    /// `(mean - ends[0]) / psi12` and `(ends[1] - mean) / psi12`, without the loss of digits of
    /// these differences
    pub(crate) growth: [S; 2],
}

impl<S: SimdF64> Radii<S> {
    #[inline(always)]
    pub(crate) fn new<const ELL_KIND: u8>(band: &Band<S>, body: &Body) -> Self {
        let (zero, one, half) = (S::splat(0.0), S::splat(1.0), S::splat(0.5));
        let [[y1, x1], [y2, x2]] = band.chi;
        let (psi, half_chi) = (band.psi12, band.half_chi12);
        let inv_sum = one.div(x1.add(x2));
        // Harmonic mean `h` of the cosines
        let h = x1.add(x1).mul(x2).mul(inv_sum);

        // `sinh(psi) / psi`, the mean cosine `q = chi / psi`, and `(q - h) / psi`
        let near = psi.abs().cmp_lt(one);
        let (mut grow, mut q, mut bulge) = (one, h, zero);
        if S::any_true(near) {
            let (p2, h2) = (psi.mul(psi), half_chi.mul(half_chi));
            let a = polynomial(&COTANGENT, h2);
            let b = polynomial(&HYPERBOLIC_SINE, p2);
            grow = b.fma(p2, one);
            q = h.mul(grow).mul(a.fnmadd(h2, one));
            let quarter = S::splat(0.25).mul(q).mul(q);
            bulge = h.mul(psi).mul(a.mul(quarter).fnmadd(grow, b));
        }
        if !S::all_true(near) {
            let inv_psi = one.div(S::select(near, one, psi));
            let mean = half_chi.add(half_chi).mul(inv_psi);
            grow = S::select(near, grow, band.sinh_psi12.mul(inv_psi));
            q = S::select(near, q, mean);
            bulge = S::select(near, bulge, mean.sub(h).mul(inv_psi));
        }

        // On a sphere
        let both = half.mul(h).mul(grow).mul(y1.add(y2)).mul(inv_sum);
        let growth1 = x1.fnmadd(both, bulge);
        let growth2 = x2.fma(both, bulge).neg();
        if ELL_KIND == ELL_SPHERE {
            return Self {
                ends: [x1, x2],
                mean: q,
                growth: [growth1, growth2],
            };
        }

        // `d mu / d chi - 1` at both ends, and `mu12 / chi12 - 1`
        let u1 = S::splat(2.0).mul(x1.sub(y1)).mul(x1.add(y1));
        let u2 = S::splat(2.0).mul(x2.sub(y2)).mul(x2.add(y2));
        let (p1, p2) = (cosines(&body.radius, u1), cosines(&body.radius, u2));
        let p = band.excess[0].div(band.excess[1]);

        // `(p1 - p2) / chi12` and `(2 p - p1 - p2) / chi12`
        let chi = half_chi.add(half_chi);
        let short = chi.abs().cmp_lt(S::splat(SHORT));
        let (mut turn, mut arch) = (zero, zero);
        if S::any_true(short) {
            let (sin, cos) = (y1.fma(x2, x1.mul(y2)), y1.fnmadd(y2, x1.mul(x2)));
            (turn, arch) = short_differences(sin, cos, chi, body);
        }
        if !S::all_true(short) {
            let inv_chi = one.div(S::select(short, one, chi));
            turn = S::select(short, turn, p1.sub(p2).mul(inv_chi));
            arch = S::select(short, arch, p.sub(p1).add(p.sub(p2)).mul(inv_chi));
        }
        let half_q2 = half.mul(q).mul(q);
        Self {
            ends: [p1.fma(x1, x1), p2.fma(x2, x2)],
            mean: p.fma(q, q),
            growth: [
                p1.fma(growth1, growth1).add(half_q2.mul(arch.sub(turn))),
                p2.fma(growth2, growth2).sub(half_q2.mul(arch.add(turn))),
            ],
        }
    }
}

/// Differences of the conformal latitudes in radians below which series take the place of divided
/// differences.
const SHORT: f64 = 0.02;

/// `(p1 - p2) / chi12` and `(2 p - p1 - p2) / chi12` in [`Radii::new`] for small differences `chi`.
///
/// `sin` and `cos` belong to the sum of the conformal latitudes.
#[inline(always)]
fn short_differences<S: SimdF64>(sin: S, cos: S, chi: S, body: &Body) -> (S, S) {
    let (zero, one) = (S::splat(0.0), S::splat(1.0));
    let u = cos.add(cos);
    let x = chi.mul(chi);
    // `1 - t / 6 + t^2 / 120` and `1 - t / 10 + t^2 / 280` for `t = (l chi)^2`
    let (x6, x20, x10, x28) = (
        x.mul(S::splat(1.0 / 6.0)),
        x.mul(S::splat(1.0 / 20.0)),
        x.mul(S::splat(0.1)),
        x.mul(S::splat(1.0 / 28.0)),
    );
    let (mut a0, mut a1, mut b0, mut b1) = (zero, zero, zero, zero);
    let mut i = 6;
    while i > 0 {
        let l2 = S::splat((i * i) as f64);
        i -= 1;
        let first = l2.mul(x6).fnmadd(l2.fnmadd(x20, one), one);
        let second = l2.mul(x10).fnmadd(l2.fnmadd(x28, one), one);
        let a = u.fma(a0, S::splat(body.bend[i]).fmsub(first, a1));
        let b = u.fma(b0, S::splat(body.twist[i]).fmsub(second, b1));
        (a0, a1, b0, b1) = (a, a0, b, b0);
    }
    (sin.mul(a0), chi.mul(cos.fmsub(b0, b1)))
}

/// `d psi / d phi` at both latitudes.
#[inline(always)]
pub(crate) fn rates<S: SimdF64>(band: &Band<S>, body: &Body) -> [S; 2] {
    let [[y1, x1], [y2, x2]] = band.phi;
    let (e2, one) = (S::splat(body.e2), S::splat(1.0));
    let first = e2.mul(y1).fnmadd(y1, one).mul(x1);
    let second = e2.mul(y2).fnmadd(y2, one).mul(x2);
    let inv = one.sub(e2).div(first.mul(second));
    [inv.mul(second), inv.mul(first)]
}

/// Slopes of the lengths and of the azimuths for `lat1`, `lat2`, and `lon2`, per degree.
///
/// The longitudes are `lam12` radians apart. Slopes for coincident points are zero.
#[inline(always)]
fn pair_slopes<const MODE: u8, const ELL_KIND: u8, S: SimdF64>(
    band: &Band<S>,
    lam12: S,
    body: &Body,
) -> [S; 6] {
    let (zero, one) = (S::splat(0.0), S::splat(1.0));
    let body = constants::<ELL_KIND>(body);
    let psi = band.psi12;
    let [k1, k2] = rates(band, body);
    let square = lam12.fma(lam12, psi.mul(psi));
    let apart = square.cmp_gt(S::splat(NEARLY_NOTHING));
    let inv = S::select(apart, one.div(square.sqrt()), zero);

    let mut slopes = [zero; 6];
    if MODE != MODE_AZI {
        let radii = Radii::new::<ELL_KIND>(band, body);
        let scale = inv.mul(S::splat(body.rq * DEG2RAD));
        let lam2 = lam12.mul(lam12);
        let [r1, r2] = radii.ends;
        let [d1, d2] = radii.growth;
        slopes[0] = lam2.fmsub(d1, r1.mul(psi)).mul(k1).mul(scale);
        slopes[1] = lam2.fma(d2, r2.mul(psi)).mul(k2).mul(scale);
        slopes[2] = radii.mean.mul(lam12).mul(scale);
    }
    if MODE != MODE_DIST {
        let (sin, cos) = (lam12.mul(inv), psi.mul(inv));
        slopes[3] = k1.mul(sin).mul(inv);
        slopes[4] = k2.mul(sin).mul(inv).neg();
        slopes[5] = cos.mul(inv);
    }
    slopes
}

/// Squares of distances in Mercator's map up to which points are coincident.
const NEARLY_NOTHING: f64 = 1e-280;

/// Slopes of the latitude and the longitude of an end point for `lat1`, the azimuth (both per
/// degree), and the length (in degrees per meter).
///
/// `way` is the length in units of the radius of the rectifying sphere, and `sin` and `cos` belong to
/// the azimuth.
#[inline(always)]
fn end_slopes<const ELL_KIND: u8, S: SimdF64>(
    band: &Band<S>,
    [sin, cos]: [S; 2],
    way: S,
    body: &Body,
) -> [S; 6] {
    let body = constants::<ELL_KIND>(body);
    let [k1, k2] = rates(band, body);
    let radii = Radii::new::<ELL_KIND>(band, body);
    let [r1, r2] = radii.ends;
    let [d1, d2] = radii.growth;
    let (m1, m2) = (k1.mul(r1), k2.mul(r2));
    // One division for three
    let product = m2.mul(r2);
    let inv = S::splat(1.0).div(product.mul(radii.mean));
    let (inv_mean, inv_product) = (inv.mul(product), inv.mul(radii.mean));
    let (inv_m2, inv_r2) = (inv_product.mul(r2), inv_product.mul(m2));

    let per_meter = S::splat(RAD2DEG / body.rq);
    let side = way.mul(sin);
    let lam = side.mul(inv_mean);
    let along = d2.mul(inv_r2);
    [
        m1.mul(inv_m2),
        side.mul(inv_m2).neg(),
        cos.mul(inv_m2).mul(per_meter),
        lam.mul(k1).mul(d1.add(d2)).mul(inv_r2).neg(),
        lam.mul(lam).fma(along, band.psi12),
        sin.mul(inv_r2).mul(per_meter),
    ]
}

// ---------------------------------------------------------------------------
// Lists of lines between points
// ---------------------------------------------------------------------------

/// Azimuths, lengths, or both, with their slopes.
struct Between<'a, const MODE: u8, const ELL_KIND: u8> {
    ell: &'a EllipsoidParams,
    body: Body,
}

/// The place of the `i`-th result among the azimuth, the length, and the slopes of
/// [`pair_slopes`].
const fn place(mode: u8, i: usize) -> usize {
    match mode {
        MODE_DIST => i + 1,
        MODE_AZI if i > 0 => i + 4,
        _ => i,
    }
}

impl<const MODE: u8, const ELL_KIND: u8, const N: usize> WithSlopes<4, N>
    for Between<'_, MODE, ELL_KIND>
{
    #[inline(always)]
    fn lanes<S: SimdF64>(&self, [la1, lo1, la2, lo2]: [S; 4]) -> ([S; N], [S::Mask; 2]) {
        let zero = S::splat(0.0);
        let (known, dlon) = lon_apart_simd(lo1, lo2);
        let fast = S::mask_and(known, fast_band_mask(la1, la2, dlon));
        let limit = S::splat(90.0);
        let below = S::mask_and(la1.abs().cmp_lt(limit), la2.abs().cmp_lt(limit));
        let regular = S::mask_and(known, below);
        let mut results = [zero; N];
        if !S::any_true(regular) {
            return (results, [fast, regular]);
        }
        let (la1, la2, dlon) = if S::all_true(regular) {
            (la1, la2, dlon)
        } else {
            (
                S::select(regular, la1, zero),
                S::select(regular, la2, S::splat(10.0)),
                S::select(regular, dlon, S::splat(10.0)),
            )
        };
        let (azi, s12, band) = between_simd::<MODE, true, ELL_KIND, S>(la1, la2, dlon, self.ell);
        let lam12 = dlon.mul(S::splat(DEG2RAD));
        let slopes = pair_slopes::<MODE, ELL_KIND, S>(&band, lam12, &self.body);
        let mut i = 0;
        while i < N {
            results[i] = match place(MODE, i) {
                0 => azi,
                1 => s12,
                k => slopes[k - 2],
            };
            i += 1;
        }
        (results, [fast, regular])
    }

    fn finish(&self, x: [f64; 4], right: [bool; 2], results: &mut [f64; N]) {
        let [lat1, lon1, lat2, lon2] = x;
        let mut values = [0.0; 2];
        if !right[0] {
            (values[0], values[1]) =
                inv_scalar_fallback_rhumb::<MODE, ELL_KIND>(lat1, lon1, lat2, lon2, self.ell);
        }
        let mut slopes = [0.0; 6];
        if !right[1] {
            slopes = self.special_slopes(x);
        }
        for (i, result) in results.iter_mut().enumerate() {
            match place(MODE, i) {
                k @ 0..2 if !right[0] => *result = values[k],
                k @ 2.. if !right[1] => *result = slopes[k - 2],
                _ => {}
            }
        }
    }
}

impl<const MODE: u8, const ELL_KIND: u8> Between<'_, MODE, ELL_KIND> {
    /// Slopes for poles, for longitudes beyond 360° or exactly 180° apart, and for invalid numbers.
    fn special_slopes(&self, [lat1, lon1, lat2, lon2]: [f64; 4]) -> [f64; 6] {
        if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
            return [0.0; 6];
        }
        let ((y1, x1), (y2, x2)) = (sincosd_lat(lat1), sincosd_lat(lat2));
        if x1 != 0.0 && x2 != 0.0 {
            return dispatch_single(Pair::<MODE, ELL_KIND> {
                x: [lat1, lat2, lon12_deg(lon1, lon2)],
                ell: self.ell,
                body: &self.body,
            });
        }
        // All lines to a pole are meridians
        let mut slopes = [0.0; 6];
        if lat1 != lat2 {
            let scale = (self.body.rq * DEG2RAD).copysign(lat2 - lat1);
            slopes[0] = -scale * self.body.meridian(y1);
            slopes[1] = scale * self.body.meridian(y2);
        }
        slopes
    }
}

/// The slopes for a single pair of points, given by the latitudes and the difference of the
/// longitudes.
struct Pair<'a, const MODE: u8, const ELL_KIND: u8> {
    x: [f64; 3],
    ell: &'a EllipsoidParams,
    body: &'a Body,
}

impl<const MODE: u8, const ELL_KIND: u8> SimdKernel for Pair<'_, MODE, ELL_KIND> {
    type Output = [f64; 6];

    #[inline(always)]
    fn run<S: SimdF64>(self) -> [f64; 6] {
        let [la1, la2, dlon] = [
            S::splat(self.x[0]),
            S::splat(self.x[1]),
            S::splat(self.x[2]),
        ];
        let (_, _, band) = between_simd::<MODE, true, ELL_KIND, S>(la1, la2, dlon, self.ell);
        let lam12 = dlon.mul(S::splat(DEG2RAD));
        first(pair_slopes::<MODE, ELL_KIND, S>(&band, lam12, self.body))
    }
}

fn between<const MODE: u8, const N: usize>(
    points: [&[f64]; 4],
    ell: &EllipsoidParams,
    out: [&mut [f64]; N],
    opts: ExecOpts,
) {
    if *ell == EllipsoidParams::WGS84 {
        let body = Body::WGS84;
        evaluate(&Between::<MODE, ELL_WGS84> { ell, body }, points, out, opts);
    } else if ell.is_sphere {
        let body = Body::of(ell);
        evaluate(
            &Between::<MODE, ELL_SPHERE> { ell, body },
            points,
            out,
            opts,
        );
    } else {
        let body = Body::of(ell);
        evaluate(
            &Between::<MODE, ELL_CUSTOM> { ell, body },
            points,
            out,
            opts,
        );
    }
}

/// Lengths of rhumb lines, and their slopes per degree of `lat1`, `lat2`, and `lon2`.
///
/// The points come as `lat1`, `lon1`, `lat2`, and `lon2` in degrees. The slope for `lon1` is the
/// opposite of that for `lon2`.
pub fn rhumb_distance_slopes_f64(
    points: [&[f64]; 4],
    ell: &EllipsoidParams,
    out: [&mut [f64]; 4],
    opts: ExecOpts,
) {
    between::<MODE_DIST, 4>(points, ell, out, opts);
}

/// Azimuths of rhumb lines, and their slopes as in [`rhumb_distance_slopes_f64`].
pub fn rhumb_azimuth_slopes_f64(
    points: [&[f64]; 4],
    ell: &EllipsoidParams,
    out: [&mut [f64]; 4],
    opts: ExecOpts,
) {
    between::<MODE_AZI, 4>(points, ell, out, opts);
}

/// Azimuths and lengths of rhumb lines, the slopes of the lengths, and those of the azimuths, as in
/// [`rhumb_distance_slopes_f64`].
pub fn rhumb_inverse_slopes_f64(
    points: [&[f64]; 4],
    ell: &EllipsoidParams,
    out: [&mut [f64]; 8],
    opts: ExecOpts,
) {
    between::<MODE_BOTH, 8>(points, ell, out, opts);
}

// ---------------------------------------------------------------------------
// Lists of end points
// ---------------------------------------------------------------------------

/// End points with their slopes.
struct Ends<'a, const ELL_KIND: u8> {
    ell: &'a EllipsoidParams,
    body: Body,
}

impl<const ELL_KIND: u8> WithSlopes<4, 8> for Ends<'_, ELL_KIND> {
    #[inline(always)]
    fn lanes<S: SimdF64>(&self, [la1, lo1, az, dist]: [S; 4]) -> ([S; 8], [S::Mask; 2]) {
        let end = dir_lanes_simd::<true, ELL_KIND, S>(la1, lo1, az, dist, self.ell);
        let [a, b, c, d, e, f] =
            end_slopes::<ELL_KIND, S>(&end.band, end.course, end.way, &self.body);
        (
            [end.lat2, end.lon2, a, b, c, d, e, f],
            [end.fast, end.regular],
        )
    }

    fn finish(&self, x: [f64; 4], right: [bool; 2], results: &mut [f64; 8]) {
        let [lat1, lon1, azi, s12] = x;
        let (lat2, lon2) = dir_scalar_fallback_rhumb::<ELL_KIND>(lat1, lon1, azi, s12, self.ell);
        if !right[0] {
            (results[0], results[1]) = (lat2, lon2);
        }
        if !right[1] {
            results[2..].copy_from_slice(&self.special_slopes(x, lat2));
        }
    }
}

impl<const ELL_KIND: u8> Ends<'_, ELL_KIND> {
    /// Slopes for lines from, to, or next to a pole, for azimuths of more than one turn, and for
    /// invalid numbers.
    fn special_slopes(&self, [lat1, _, azi, s12]: [f64; 4], lat2: f64) -> [f64; 6] {
        // The latitude does not grow beyond that of a pole
        if lat2.is_nan() || (lat2.abs() == 90.0 && lat1 != lat2) {
            return [0.0; 6];
        }
        let body = &self.body;
        if lat1.abs() < 90.0 {
            return dispatch_single(End::<ELL_KIND> {
                x: [lat1, rem360_ieee(azi), s12],
                ell: self.ell,
                body,
            });
        }
        // A line winds around a pole infinitely often. Only the latitude has slopes there.
        let (sin, cos) = sincosd(azi);
        let [m1, m2] = [lat1, lat2].map(|lat| body.meridian(sincosd_lat(lat).0));
        [
            m1 / m2,
            -(s12 * sin) / (body.rq * m2),
            cos * RAD2DEG / (body.rq * m2),
            0.0,
            0.0,
            0.0,
        ]
    }
}

/// The slopes for a single line, given by its first latitude, its azimuth, and its length.
struct End<'a, const ELL_KIND: u8> {
    x: [f64; 3],
    ell: &'a EllipsoidParams,
    body: &'a Body,
}

impl<const ELL_KIND: u8> SimdKernel for End<'_, ELL_KIND> {
    type Output = [f64; 6];

    #[inline(always)]
    fn run<S: SimdF64>(self) -> [f64; 6] {
        let [la1, az, dist] = [
            S::splat(self.x[0]),
            S::splat(self.x[1]),
            S::splat(self.x[2]),
        ];
        let start = start_simd::<ELL_KIND, S>(la1, az, dist, self.ell);
        let (_, _, band) = along_simd::<true, ELL_KIND, S>(&start, self.ell);
        first(end_slopes::<ELL_KIND, S>(
            &band,
            start.course,
            start.way,
            self.body,
        ))
    }
}

/// End points of rhumb lines, and their slopes for `lat1`, the azimuth (both per degree), and the
/// length (in degrees per meter), first those of the latitude.
///
/// The lines come as `lat1`, `lon1`, the azimuth in degrees, and the length in meters. The slopes
/// for `lon1` are 0 and 1.
pub fn rhumb_direct_slopes_f64(
    lines: [&[f64]; 4],
    ell: &EllipsoidParams,
    out: [&mut [f64]; 8],
    opts: ExecOpts,
) {
    if *ell == EllipsoidParams::WGS84 {
        let body = Body::WGS84;
        evaluate(&Ends::<ELL_WGS84> { ell, body }, lines, out, opts);
    } else if ell.is_sphere {
        let body = Body::of(ell);
        evaluate(&Ends::<ELL_SPHERE> { ell, body }, lines, out, opts);
    } else {
        let body = Body::of(ell);
        evaluate(&Ends::<ELL_CUSTOM> { ell, body }, lines, out, opts);
    }
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{vec, vec::Vec};

    use super::*;
    use crate::rhumb::batch::{
        rhumb_azimuth_batch_f64, rhumb_azimuth_ellipsoid_batch_f64, rhumb_direct_batch_f64,
        rhumb_direct_ellipsoid_batch_f64, rhumb_distance_batch_f64,
        rhumb_distance_ellipsoid_batch_f64, rhumb_inverse_batch_f64,
        rhumb_inverse_ellipsoid_batch_f64,
    };
    use crate::simd::CpuIsa;
    use crate::with_slopes::evaluate_on;

    const ISAS: [CpuIsa; 4] = [
        CpuIsa::Scalar,
        CpuIsa::Neon,
        CpuIsa::Avx2Fma,
        CpuIsa::Avx512,
    ];

    fn columns(rows: &[[f64; 4]]) -> [Vec<f64>; 4] {
        core::array::from_fn(|k| rows.iter().map(|row| row[k]).collect())
    }

    /// The results for each row, by one of the functions of this module.
    fn solved<const N: usize>(
        rows: &[[f64; 4]],
        solve: impl Fn([&[f64]; 4], [&mut [f64]; N]),
    ) -> Vec<[f64; N]> {
        let x = columns(rows);
        let mut out: [Vec<f64>; N] = core::array::from_fn(|_| vec![7.0; rows.len()]);
        solve(
            x.each_ref().map(|x| &x[..]),
            out.each_mut().map(|x| &mut x[..]),
        );
        (0..rows.len())
            .map(|i| core::array::from_fn(|k| out[k][i]))
            .collect()
    }

    fn inverse(rows: &[[f64; 4]], ell: &EllipsoidParams) -> Vec<[f64; 8]> {
        solved(rows, |x, out| {
            rhumb_inverse_slopes_f64(x, ell, out, ExecOpts::SERIAL);
        })
    }

    fn direct(rows: &[[f64; 4]], ell: &EllipsoidParams) -> Vec<[f64; 8]> {
        solved(rows, |x, out| {
            rhumb_direct_slopes_f64(x, ell, out, ExecOpts::SERIAL);
        })
    }

    /// The largest difference of two triples over the largest value, with the last ones in `units`.
    fn gap(got: &[f64], want: &[f64], units: [f64; 3]) -> f64 {
        let largest = |x: [f64; 3]| x.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
        let error = core::array::from_fn(|k| (got[k] - want[k]) * units[k]);
        largest(error) / largest(core::array::from_fn(|k| want[k] * units[k]))
    }

    /// Pairs of points of all kinds.
    const PAIRS: [[f64; 4]; 20] = [
        [40.64, -73.78, 51.47, -0.46],
        [10.0, 20.0, 10.001, 20.002],
        [10.0, 20.0, 10.0, 50.0],
        [10.0, 20.0, 45.0, 20.0],
        [-30.0, 179.0, 12.0, -178.0],
        [0.0, 5.0, 0.0, 25.0],
        [89.95, 5.0, 20.0, 25.0],
        [89.95, 5.0, 89.95, 25.0],
        [20.0, 5.0, 30.0, 185.0],
        [20.0, 185.0, 30.0, 5.0],
        [20.0, 725.0, 30.0, 25.0],
        [20.0, 5.0, 20.0, 5.0],
        [90.0, 5.0, 20.0, 25.0],
        [20.0, 5.0, -90.0, 25.0],
        [90.0, 5.0, 90.0, 25.0],
        [-90.0, 5.0, 90.0, 25.0],
        [95.0, 5.0, 20.0, 25.0],
        [20.0, f64::NAN, 20.0, 25.0],
        [20.0, 5.0, 20.0, f64::INFINITY],
        [-60.0, -170.0, 71.0, 160.0],
    ];

    /// Lines of all kinds.
    const LINES: [[f64; 4]; 20] = [
        [40.64, -73.78, 50.0, 3e6],
        [10.0, 20.0, 220.0, 300.0],
        [10.0, 20.0, 90.0, 5e5],
        [10.0, 20.0, 180.0, 5e5],
        [60.0, 20.0, 190.0, 1.2e7],
        [-80.0, 20.0, 10.0, 1.7e7],
        [30.0, 20.0, 70.0, -1e6],
        [30.0, 20.0, 430.0, 1e6],
        [30.0, 740.0, 70.0, 1e6],
        [30.0, 20.0, 70.0, 0.0],
        [89.95, 20.0, 170.0, 1e5],
        [90.0, 20.0, 180.0, 1e6],
        [90.0, 20.0, 135.0, 1e6],
        [-90.0, 20.0, 30.0, 0.0],
        [0.0, 20.0, 0.0, 10_001_965.729_312_723],
        [50.0, 20.0, 10.0, 1e7],
        [95.0, 20.0, 10.0, 1e6],
        [5.0, 20.0, f64::NAN, 1e6],
        [5.0, 20.0, 10.0, f64::INFINITY],
        [-60.0, -170.0, 300.0, 4e6],
    ];

    fn bodies() -> [EllipsoidParams; 5] {
        let new = |a, f| EllipsoidParams::new(a, f).unwrap();
        [
            EllipsoidParams::WGS84,
            new(WGS84_A, 0.0),
            new(WGS84_A, 1.0 / 300.0),
            new(1.0, 0.01),
            new(6.4e6, -0.008),
        ]
    }

    #[test]
    fn slopes_between_points_are_exact() {
        // From differences with 50 digits: slopes of the length, and of the azimuth
        let exact: [([f64; 4], [f64; 6]); 8] = [
            // anywhere
            (
                [
                    -11.773495266668448,
                    -90.05564498053486,
                    -83.18945363077547,
                    37.501738862806775,
                ],
                [
                    115566.16239236388,
                    101130.32377347823,
                    34464.89505859224,
                    0.19204385054311235,
                    -1.5954564156203994,
                    -0.22178553002343687,
                ],
            ),
            // anywhere
            (
                [
                    60.188420359580164,
                    105.16806096583048,
                    -81.13039575101699,
                    -101.04256078610962,
                ],
                [
                    79377.39132754465,
                    45681.170568699716,
                    40355.547857706915,
                    0.2431809986349761,
                    -0.7852791971096159,
                    -0.17450397421369315,
                ],
            ),
            // up to 10 km
            (
                [
                    -25.82647642588077,
                    157.20223116538762,
                    -25.866701417888866,
                    157.25389387697643,
                ],
                [
                    72274.95266660475,
                    -72242.34143370662,
                    75988.91574894053,
                    704.1019799552059,
                    -704.3440816980476,
                    -548.3135358268796,
                ],
            ),
            // up to 1 m
            (
                [
                    -81.3186494589392,
                    -138.67019175530797,
                    -81.31865197206675,
                    -138.67019116604615,
                ],
                [
                    111598.369581375,
                    -111598.36955597915,
                    596.3320485526624,
                    805983.7382221782,
                    -805983.9698259211,
                    -3437419.776992215,
                ],
            ),
            // same latitude
            (
                [
                    -69.00744967154083,
                    83.67938021197034,
                    -69.00744967154083,
                    -162.59380106271155,
                ],
                [
                    103359.45606761388,
                    103359.45606761388,
                    39996.69023069336,
                    1.4050838117174138,
                    -1.4050838117174138,
                    0.0,
                ],
            ),
            // nearly the same latitude
            (
                [
                    20.65653652471549,
                    -102.44949858929111,
                    20.65653657683676,
                    50.718025846756944,
                ],
                [
                    -52203.15423212286,
                    -52203.15420623829,
                    104206.38698416043,
                    0.3974281521470226,
                    -0.3974281522849213,
                    1.3524054617509827e-10,
                ],
            ),
            // same longitude
            (
                [
                    63.687504250741426,
                    94.05135691674127,
                    -21.662549887483152,
                    94.05135691674127,
                ],
                [
                    111472.48638812172,
                    -110725.74766484674,
                    0.0,
                    0.0,
                    0.0,
                    -0.5457090007840469,
                ],
            ),
            // from the equator
            (
                [
                    0.0,
                    84.05057569982478,
                    -1.4282130270014761,
                    -17.858890280584006,
                ],
                [
                    2356.245524807108,
                    94.88829235992065,
                    -111297.2534881491,
                    -0.5583503972739333,
                    0.5585262322297746,
                    -0.007825838401442277,
                ],
            ),
        ];
        let rows: Vec<_> = exact.iter().map(|x| x.0).collect();
        for (found, (row, want)) in inverse(&rows, &EllipsoidParams::WGS84).iter().zip(&exact) {
            for first in [0, 3] {
                let error = gap(&found[2 + first..], &want[first..], [1.0; 3]);
                assert!(error <= 2e-15, "{row:?}, {first}: {error:e}");
            }
        }
    }

    #[test]
    fn slopes_of_end_points_are_exact() {
        // From differences with 50 digits: slopes of the latitude, and of the longitude
        let exact: [([f64; 4], [f64; 6]); 7] = [
            // anywhere
            (
                [
                    39.77424812120009,
                    -90.05564498053486,
                    56.78737287869056,
                    67576.04151399966,
                ],
                [
                    0.9999423265680306,
                    -0.008886772596601972,
                    4.933032176840699e-06,
                    0.00962919988410435,
                    0.007515871322813372,
                    9.812889918307018e-06,
                ],
            ),
            // up to 10 km
            (
                [
                    -25.82647642588077,
                    157.20223116538762,
                    252.4043099528747,
                    5619.906551246021,
                ],
                [
                    0.9999978890943872,
                    0.0008439435370120378,
                    -2.728678259016589e-06,
                    0.00044905210592861524,
                    -0.0002955596205455316,
                    -9.508228441811404e-06,
                ],
            ),
            // up to 1 m
            (
                [
                    -81.3186494589392,
                    -138.67019175530797,
                    266.86654464018466,
                    0.30907387551753956,
                ],
                [
                    0.9999999999920353,
                    4.823476067233807e-08,
                    -4.895021701684529e-07,
                    2.0922764958132e-06,
                    -1.7491405597483986e-08,
                    -5.923141976185352e-05,
                ],
            ),
            // north, east, south, or west
            (
                [
                    -0.35786809392441654,
                    -153.75924155177273,
                    0.0,
                    1349610.3388744136,
                ],
                [
                    0.9995772691512985,
                    0.0,
                    9.039868180469177e-06,
                    0.0,
                    0.2130689540863625,
                    0.0,
                ],
            ),
            // north, east, south, or west
            (
                [
                    39.77424812120009,
                    -90.05564498053486,
                    0.0,
                    67576.04151399966,
                ],
                [
                    0.9998946237104924,
                    0.0,
                    9.005601594862277e-06,
                    0.0,
                    0.013827597754427599,
                    0.0,
                ],
            ),
            // from the equator
            (
                [
                    0.0,
                    -102.44949858929111,
                    260.2201058801641,
                    1157483.0001697016,
                ],
                [
                    0.9999903320232293,
                    0.18004290923228033,
                    -1.536180562386159e-06,
                    0.002757570834846179,
                    -0.03050019552561569,
                    -8.856841939143828e-06,
                ],
            ),
            // without length
            (
                [
                    -81.3186494589392,
                    -138.67019175530797,
                    266.86654464018466,
                    0.0,
                ],
                [
                    1.0,
                    0.0,
                    -4.895021701723517e-07,
                    0.0,
                    0.0,
                    -5.923141873767963e-05,
                ],
            ),
        ];
        let rows: Vec<_> = exact.iter().map(|x| x.0).collect();
        for (found, (row, want)) in direct(&rows, &EllipsoidParams::WGS84).iter().zip(&exact) {
            for first in [0, 3] {
                let error = gap(&found[2 + first..], &want[first..], [1.0, 1.0, 1.1e5]);
                assert!(error <= 2e-15, "{row:?}, {first}: {error:e}");
            }
        }
    }

    #[test]
    fn slopes_match_differences_on_all_ellipsoids() {
        let step = 1e-5;
        for ell in bodies() {
            for (rows, is_direct) in [(PAIRS, false), (LINES, true)] {
                let solve = if is_direct { direct } else { inverse };
                let scale = if is_direct { ell.a / WGS84_A } else { 1.0 };
                for (at, mut row) in rows.into_iter().enumerate() {
                    // Not for points on opposite meridians, and for lines that have no slopes or
                    // that end at a pole
                    if (11..19).contains(&at) || !is_direct && (8..10).contains(&at) {
                        continue;
                    }
                    row[3] *= scale;
                    let found = solve(&[row], &ell)[0];
                    for (place, input) in [(0, 0), (1, 2), (2, 3)] {
                        let h = if is_direct && input == 3 {
                            step * ell.a
                        } else {
                            step
                        };
                        let moved = [h, -h].map(|h| {
                            let mut x = row;
                            x[input] += h;
                            solve(&[x], &ell)[0]
                        });
                        for value in [0, 1] {
                            // The slopes of the length come before those of the azimuth
                            let first = if (value == 1) == is_direct { 5 } else { 2 };
                            let mut change = moved[0][value] - moved[1][value];
                            let mut slope = found[first + place] * 2.0 * h;
                            if is_direct || value == 0 {
                                change -= 360.0 * (change / 360.0).round();
                            } else {
                                change /= ell.a;
                                slope /= ell.a;
                            }
                            let size = slope.abs().max(1e-6);
                            assert!(
                                (change - slope).abs() <= 1e-4 * size,
                                "{row:?} on {}, {}: result {value}, argument {input}: {change:e} \
                                 and {slope:e}",
                                ell.a,
                                ell.f
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn special_lines_have_the_slopes_that_exist() {
        let ell = EllipsoidParams::WGS84;
        let found = inverse(&PAIRS, &ell);
        // Coincident points, points at the same pole, and invalid ones
        for at in [11, 14, 16, 17, 18] {
            assert_eq!(found[at][2..], [0.0; 6], "{:?}", PAIRS[at]);
        }
        // Meridians to one or both poles
        let polar = 111_693.979_957_7;
        assert!((found[12][2] - polar).abs() < 1e-3 && found[12][3] < -1.1e5);
        assert!((found[13][3] + polar).abs() < 1e-3 && found[13][2] > 1.1e5);
        assert!((found[15][2] + polar).abs() < 1e-3 && (found[15][3] - polar).abs() < 1e-3);
        for at in [12, 13, 15] {
            assert_eq!(found[at][4..], [0.0; 4], "{:?}", PAIRS[at]);
        }
        let found = direct(&LINES, &ell);
        // Lines to a pole, beyond it, and invalid ones
        for at in [14, 15, 16, 17, 18] {
            assert_eq!(found[at][2..], [0.0; 6], "{:?}", LINES[at]);
        }
        // From a pole, only the latitude has slopes
        for at in [11, 12, 13] {
            assert!((found[at][2] - 1.0).abs() < 3e-4, "{:?}", LINES[at]);
            assert_eq!(found[at][5..], [0.0; 3], "{:?}", LINES[at]);
        }
    }

    /// The same bits, or both not a number.
    fn same<const N: usize>(a: &[[f64; N]], b: &[[f64; N]]) -> bool {
        let equal = |x: &f64, y: &f64| x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan();
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(a, b)| a.iter().zip(b).all(|(x, y)| equal(x, y)))
    }

    #[test]
    fn values_are_those_without_slopes() {
        for ell in bodies() {
            for n in [1, 2, 3, 20] {
                let wgs84 = ell == EllipsoidParams::WGS84;
                let opts = ExecOpts::SERIAL;
                let values: Vec<[f64; 2]> = solved(&PAIRS[..n], |[a, b, c, d], [azi, s12]| {
                    if wgs84 {
                        rhumb_inverse_batch_f64(a, b, c, d, azi, s12, opts);
                    } else {
                        rhumb_inverse_ellipsoid_batch_f64(a, b, c, d, &ell, azi, s12, opts);
                    }
                });
                let azimuths: Vec<[f64; 1]> = solved(&PAIRS[..n], |[a, b, c, d], [azi]| {
                    if wgs84 {
                        rhumb_azimuth_batch_f64(a, b, c, d, azi, opts);
                    } else {
                        rhumb_azimuth_ellipsoid_batch_f64(a, b, c, d, &ell, azi, opts);
                    }
                });
                let lengths: Vec<[f64; 1]> = solved(&PAIRS[..n], |[a, b, c, d], [s12]| {
                    if wgs84 {
                        rhumb_distance_batch_f64(a, b, c, d, s12, opts);
                    } else {
                        rhumb_distance_ellipsoid_batch_f64(a, b, c, d, &ell, s12, opts);
                    }
                });
                let ends: Vec<[f64; 2]> = solved(&LINES[..n], |[a, b, c, d], [lat, lon]| {
                    if wgs84 {
                        rhumb_direct_batch_f64(a, b, c, d, lat, lon, opts);
                    } else {
                        rhumb_direct_ellipsoid_batch_f64(a, b, c, d, &ell, lat, lon, opts);
                    }
                });
                let both = inverse(&PAIRS[..n], &ell);
                let first =
                    |rows: &[[f64; 8]]| -> Vec<_> { rows.iter().map(|x| [x[0], x[1]]).collect() };
                assert!(same(&first(&both), &values));
                assert!(same(&first(&direct(&LINES[..n], &ell)), &ends));
                // One result alone has the slopes that it has together with the other one
                let alone: Vec<[f64; 4]> = solved(&PAIRS[..n], |x, out| {
                    rhumb_azimuth_slopes_f64(x, &ell, out, opts);
                });
                let want: Vec<_> = both.iter().map(|x| [x[0], x[5], x[6], x[7]]).collect();
                assert!(n == 1 || same(&alone, &want));
                assert!(
                    alone
                        .iter()
                        .zip(&azimuths)
                        .all(|(a, b)| same(&[[a[0]]], &[*b]))
                );
                let alone: Vec<[f64; 4]> = solved(&PAIRS[..n], |x, out| {
                    rhumb_distance_slopes_f64(x, &ell, out, opts);
                });
                let want: Vec<_> = both.iter().map(|x| [x[1], x[2], x[3], x[4]]).collect();
                assert!(n == 1 || same(&alone, &want));
                assert!(
                    alone
                        .iter()
                        .zip(&lengths)
                        .all(|(a, b)| same(&[[a[0]]], &[*b]))
                );
            }
        }
    }

    #[test]
    fn slopes_do_not_depend_on_the_list() {
        for ell in bodies() {
            let body = if ell == EllipsoidParams::WGS84 {
                Body::WGS84
            } else {
                Body::of(&ell)
            };
            for isa in ISAS {
                for shift in 0..9 {
                    let turned = |rows: [[f64; 4]; 20]| -> Vec<_> {
                        (0..47).map(|i| rows[(i + shift) % 20]).collect()
                    };
                    let rows = turned(PAIRS);
                    let want: Vec<_> = rows.iter().map(|x| inverse(&[*x, *x], &ell)[0]).collect();
                    let found: Vec<[f64; 8]> = solved(&rows, |x, out| {
                        if ell == EllipsoidParams::WGS84 {
                            let f = Between::<MODE_BOTH, ELL_WGS84> { ell: &ell, body };
                            evaluate_on(isa, &f, x, out);
                        } else if ell.is_sphere {
                            let f = Between::<MODE_BOTH, ELL_SPHERE> { ell: &ell, body };
                            evaluate_on(isa, &f, x, out);
                        } else {
                            let f = Between::<MODE_BOTH, ELL_CUSTOM> { ell: &ell, body };
                            evaluate_on(isa, &f, x, out);
                        }
                    });
                    assert!(same(&found, &want), "{}", isa.as_str());
                    let rows = turned(LINES);
                    let want: Vec<_> = rows.iter().map(|x| direct(&[*x, *x], &ell)[0]).collect();
                    let found: Vec<[f64; 8]> = solved(&rows, |x, out| {
                        if ell == EllipsoidParams::WGS84 {
                            evaluate_on(isa, &Ends::<ELL_WGS84> { ell: &ell, body }, x, out);
                        } else if ell.is_sphere {
                            evaluate_on(isa, &Ends::<ELL_SPHERE> { ell: &ell, body }, x, out);
                        } else {
                            evaluate_on(isa, &Ends::<ELL_CUSTOM> { ell: &ell, body }, x, out);
                        }
                    });
                    assert!(same(&found, &want), "{}", isa.as_str());
                }
            }
        }
    }

    #[test]
    fn threads_change_nothing() {
        let rows: Vec<_> = (0..5000).map(|i| PAIRS[i * 7 % 20]).collect();
        let opts = ExecOpts {
            threads: Some(2),
            ..ExecOpts::default()
        };
        let ell = EllipsoidParams::WGS84;
        let found: Vec<[f64; 8]> = solved(&rows, |x, out| {
            rhumb_inverse_slopes_f64(x, &ell, out, opts);
        });
        assert!(same(&found, &inverse(&rows, &ell)));
        // Slices of different lengths have as many elements as the shortest one
        let (lat, lon) = ([10.0; 5], [20.0; 3]);
        let mut out = [[1.0; 4]; 4];
        let slices = out.each_mut().map(|x| &mut x[..]);
        rhumb_distance_slopes_f64([&lat, &lon, &lat, &lat], &ell, slices, opts);
        assert!(out.iter().all(|x| x[3] == 1.0) && out[0][2] > 1e6);
        rhumb_distance_slopes_f64([&[]; 4], &ell, [(); 4].map(|()| &mut [][..]), opts);
    }
}
