//! Crossings of many geodesics and loxodromes in lockstep.
//!
//! Every crossing requires the same operations: there is no iteration whose length depends on the
//! data. This module therefore assigns one pair of lines to each lane of the vector registers. A
//! block of pairs passes through three stages.
//!
//! 1. *Setup*: the special arcs of the geodesic (node, vertex, critical arc, start latitude of the
//!    loxodrome) with their sheet coordinates `K` and costs `|s_geod| + |s_rhumb|`.
//! 2. *First-Integer Rule*: `K` is monotone on each piece between two critical arcs, so the integers
//!    between its end values are the sheets that cross the piece.
//!    - Closest crossing: on pieces between all special arcs the cost is monotone as well. The first
//!      integer from the cheaper end is the only candidate, and the cost of this end is a lower
//!      bound. The candidate with the smallest bound is computed for every pair, and then all others
//!      whose bound is below the best cost.
//!    - Next crossing: the first integer ahead of the given arc.
//!    - Segments: the longitudes of the loxodrome segment leave at most one integer per piece.
//! 3. *Crossings*: two uses of the quotient of two sums whose samples merge (see [`solve`]).
//!
//! The quotient `sum_j w_j x_j / (Y_j - Y*) / sum_j w_j / (Y_j - Y*)` gives the crossing from samples
//! of a function `Y` of the arc (see [`super::crossing_samples`]). If samples merge, the sums turn into
//! residues, and they depend on Taylor coefficients of `Y` instead of further samples. In the
//! coordinate `z` with `tan(chi / 2) = tan(alpha_0 / 2) sinh(z)`, `chi` the arc from the vertex, the
//! rates of longitude and isometric latitude are quotients of short sums of hyperbolic functions, and
//! their Taylor coefficients follow without elementary functions.
//!
//! - *First use*: the piece ends at two of the special arcs, where the curves are known. Five samples
//!   merge at each end. This gives the crossing to `1e-3` rad or better, usually to `1e-9` rad.
//! - The curves are evaluated once at this place, from differences to the starts of both lines, so that
//!   the rounding errors are proportional to the distances.
//! - *Second use*: seven samples merge at this place. The result certifies itself: the bound for
//!   functions that are real only at real points contains nothing but the distance in `F` to the
//!   crossing, its rate, and its distance to the critical values. If the checks at the end of
//!   [`solve`] hold, the error on WGS84 is below `2e-17` rad before rounding.
//!
//! Pairs outside of the general case (meridians, parallels, the equator, near contacts, distant
//! crossings) and results that fail these checks are reported in a bit mask and left to the scalar
//! solver. A single pair uses one lane. The operations and their order are the same, and so are the
//! results.
//!
//! The large stages are inlined only in optimized builds. Without optimization every intermediate
//! vector has a place of its own on the stack, and a single function would need megabytes. The
//! vector code contains no closures, because these are compiled without the vector instructions
//! unless the compiler inlines them.

use core::f64::consts::{FRAC_2_PI, FRAC_PI_2, FRAC_PI_4, LN_2, PI, TAU};

use super::crossing_samples::{atanh_ratio, sine_difference, two_sum};
use super::rhumb_geodesic::{GeodRhumbHit, SegmentIntersections};
use crate::constants::{DEG2RAD, RAD2DEG};
use crate::ellipsoid::EllipsoidParams;
use crate::geodesic::inverse_samples::{InverseSeries, inverse_samples_simd};
use crate::geodesic::scalar::GeodesicEllipsoid;
use crate::geodesic::simd::{
    ELL_CUSTOM, GeodSimdParams, MODE_START, a1m1_a2m1_simd, a3f_simd, ang_diff_wrapped_simd,
    c1f_simd, c1pf_simd, c3f_simd, inverse_lanes_simd, wrap180_fast_simd,
};
use crate::rhumb::batch::{convert_aux_simd, dclenshaw_eval6_simd, dsinc_from_cs_simd};
use crate::simd::math::{
    CBRT_ROUGH_EVEN_COEFFS, CBRT_ROUGH_ODD_COEFFS, RAD2DEG_LO, asinh_fast, atan2_rad_pair_simd,
    atan2_rad_simd, atan2d_lat_turned_simd, clenshaw_sin2_simd, estrin8, half_ln_ratio,
    norm2_pair_simd, norm2_simd, sincos_rad_simd, sincosd_lat_simd, sincosd_simd,
};
use crate::simd::{SimdF64, SimdKernel, dispatch, dispatch_single};

/// Pairs per block.
pub(super) const BLOCK: usize = 64;
/// Half revolutions of the geodesic that are searched, counted from the one with its start.
const HALF_TURNS: [f64; 5] = [-2.0, -1.0, 0.0, 1.0, 2.0];
/// Pieces between the special arcs of these half revolutions and the start: six in the half
/// revolution with the start, and five in all others.
const PIECES: usize = 26;
/// Pieces of the three inner half revolutions, from which the first candidate is taken.
const INNER: core::ops::Range<usize> = 5..21;
/// Half revolutions that a forward query visits. The sheet coordinate changes by nearly one in two of
/// them, so three are sufficient behind the one with the start.
const TURNS_AHEAD: usize = 4;
/// Distance (rad) beyond the ends of a geodesic segment up to which crossings are computed.
const SEGMENT_PAD: f64 = 1e-6;
/// Half revolutions that a segment can touch, and the pieces between their special arcs.
const SEGMENT_TURNS: usize = 2;
const SEGMENT_PIECES: usize = 4 * SEGMENT_TURNS;
/// Half revolutions up to which the start of a forward query may be away.
const FAR_TURNS: f64 = 1000.0;
/// Scale of the cubic equation below which a pair is left to the scalar solver. Close to triple
/// contact it is the difference of nearly equal numbers.
const TRIPLE: f64 = 1e-12;
/// Longest piece of a geodesic, in the coordinate `z`, whose crossing follows from its two ends.
const PIECE_MAX: f64 = 3.0;
/// Distance from the vertex, in `z`, below which a critical arc ends the pieces on both of its sides.
const NEXT_TO_VERTEX: f64 = 0.5;
/// Largest distance in `F` from the first result to the crossing, divided by the rate of `F` there.
const STEP_MAX: f64 = 1.4e-3;
/// Smallest ratio of the distances in `F` from the first result to the critical values at the ends of
/// its piece and to the crossing.
const CLEARANCE: f64 = 512.0;
/// Low part of `pi`.
const PI_LO: f64 = 1.224_646_799_147_353_2e-16;
/// Low part of `pi / 180`.
const DEG2RAD_LO: f64 = 2.948_652_270_870_168_7e-19;

// ---------------------------------------------------------------------------
// Lanes
// ---------------------------------------------------------------------------

/// `W` columns with one entry per pair.
type Columns<const W: usize, const N: usize> = [[f64; N]; W];

/// Fields of [`Pair`].
const FIELDS: usize = 52;

/// A structure of vectors that can be stored in columns, one column per field.
macro_rules! lanes {
    ($(#[$doc:meta])* $name:ident [$width:expr] { $($(#[$field_doc:meta])* $field:ident,)* }) => {
        $(#[$doc])*
        #[derive(Copy, Clone)]
        struct $name<S> {
            $($(#[$field_doc])* $field: S,)*
        }

        impl<S: SimdF64> $name<S> {
            #[inline(always)]
            fn store<const N: usize>(&self, to: &mut Columns<$width, N>, at: usize) {
                let values: [S; $width] = [$(self.$field,)*];
                let mut i = 0;
                while i < $width {
                    values[i].store_unaligned(&mut to[i][at..]);
                    i += 1;
                }
            }

            #[inline(always)]
            fn load<const N: usize>(from: &Columns<$width, N>, at: usize) -> Self {
                let mut values = [S::splat(0.0); $width];
                let mut i = 0;
                while i < $width {
                    values[i] = S::load_unaligned(&from[i][at..]);
                    i += 1;
                }
                let [$($field,)*] = values;
                Self { $($field,)* }
            }
        }
    };
}

lanes! {
    /// Constants of one oblique geodesic and one oblique or meridional loxodrome.
    ///
    /// The pair is reflected so that the geodesic runs eastward and starts on a northward half
    /// revolution, and arcs are counted from the node next to its start.
    Pair[FIELDS] {
        /// `-1` if longitudes or latitudes are reflected.
        east,
        north,
        /// `sin(alpha_0) > 0` and `cos(alpha_0)`.
        s0,
        c0,
        /// Start of the geodesic: longitude (deg), arc and longitude from the node.
        lon1,
        start_x,
        start_lam,
        /// Its sine and cosine of the arc, and the ellipsoidal part of its longitude.
        start_s,
        start_c,
        start_ell,
        /// Series of the geodesic.
        a1,
        b11,
        c1_1,
        c1_2,
        c1_3,
        c1_4,
        c1_5,
        c1_6,
        a3,
        c3_1,
        c3_2,
        c3_3,
        c3_4,
        c3_5,
        /// Loxodrome: sine and cosine of its bearing and of its start latitude, not reflected.
        s_r,
        c_r,
        y_r,
        x_r,
        /// Loxodrome in the reflected picture: tangent of the bearing, longitude from the start of
        /// the geodesic, isometric latitude.
        tan,
        lam0,
        lam0_lo,
        psi0,
        /// Vertex and critical arc.
        lam_v,
        psi_v,
        lam_c,
        psi_c,
        /// Ellipsoidal part of the isometric latitude at the vertex.
        vertex_psi,
        /// `2 tan(alpha_0 / 2)` and `k = tan(alpha_0 / 2)^2`.
        t2,
        k,
        /// Function `Y`: 0 for `F` itself, 1 and 2 for the cubic root below and above triple contact.
        variable,
        /// Scale of the cubic equation, and its reciprocal.
        scale,
        inv_scale,
        /// Critical arc: `z`, `exp(z)`, `sinh(z)`, and `cos(beta)^2`.
        z_c,
        exp_c,
        critical_s,
        critical_b,
        /// Node: `z`, `exp(z)`, `exp(-z)`, and `sinh(z)`.
        z_n,
        exp_n,
        exp_v,
        node_s,
        /// `F` from the origin of the cubic equation, at the vertex and at the node beyond it.
        offset_vertex,
        offset_node,
    }
}

/// Starting points and bearings of the two lines, the bearings by sine and cosine.
struct Lines<S> {
    lat_g: S,
    lon_g: S,
    sa_g: S,
    ca_g: S,
    lat_r: S,
    lon_r: S,
    sa_r: S,
    ca_r: S,
}

/// What the First-Integer Rule needs besides [`Pair`].
struct Search<S: SimdF64> {
    has_critical: S::Mask,
    has_level: S::Mask,
    /// Direction from the node to the arc at the start latitude of the loxodrome, on a northward
    /// half revolution.
    level_sign: S,
    /// Arcs, lengths and rectifying latitudes of the special points.
    x_c: S,
    s_c: S,
    mu_c: S,
    x_l: S,
    lam_l: S,
    s_l: S,
    mu_v: S,
    /// Length and longitude per half revolution, minus `pi` for the longitude.
    s_half: S,
    lam_excess: S,
    /// Start of the geodesic, start of the loxodrome.
    s_start: S,
    k_start: S,
    cost_start: S,
    mu0: S,
    /// Meters of loxodrome per radian of rectifying latitude.
    m_per_mu: S,
    /// Distance between neighboring sheets at the critical arc (m).
    sheet_width: S,
    /// Expansion parameter of the series of the geodesic.
    eps: S,
}

/// Constants of the ellipsoid.
#[derive(Copy, Clone)]
pub(super) struct Shape<'a> {
    pub ell: &'a EllipsoidParams,
    pub geod: &'a GeodesicEllipsoid,
    /// Series of the isometric latitude.
    pub iso: &'a [f64; 8],
    /// Solution of the inverse geodesic problem.
    pub inverse: Inverse<'a>,
}

/// How the geodesic between two end points is found, with the constants of the ellipsoid.
#[derive(Copy, Clone)]
pub(super) enum Inverse<'a> {
    /// Without iteration, for the flattenings of the Earth's ellipsoids and the sphere.
    Samples(&'a InverseSeries),
    /// By Karney's method, for all other flattenings.
    Newton(&'a GeodSimdParams),
}

// ---------------------------------------------------------------------------
// Elementary functions
// ---------------------------------------------------------------------------

/// Integral of the isometric latitude's ellipsoidal part, `x` = sine of the reduced latitude.
#[inline(always)]
fn iso_series<S: SimdF64>(iso: &[f64; 8], x: S) -> S {
    let w = x.mul(x);
    let w2 = w.mul(w);
    x.mul(estrin8(w, w2, w2.mul(w2), iso))
}

/// Sine and cosine of the rectifying latitude from those of the geodetic latitude.
#[inline(always)]
fn rectifying<S: SimdF64>(c_mu_phi: [f64; 6], y: S, x: S) -> (S, S) {
    convert_aux_simd(c_mu_phi, y, x, x.sub(y).mul(x.add(y)), x.mul(y))
}

/// Natural logarithm of `2^k (1 + s) / (1 - s)`, `|s| <= 0.172`, with an error of `3e-8`.
#[inline(always)]
fn ln_rough<S: SimdF64>(k: S, s: S) -> S {
    let w = s.mul(s);
    let high = w.fma(S::splat(1.0 / 7.0), S::splat(0.2));
    let sum = w.fma(w.fma(high, S::splat(1.0 / 3.0)), S::splat(1.0));
    k.fma(S::splat(LN_2), s.add(s).mul(sum))
}

/// Largest integer that is not larger than `x`, and smallest one that is not smaller.
#[inline(always)]
fn floor<S: SimdF64>(x: S) -> S {
    let r = x.round_ties_even();
    S::select(r.cmp_gt(x), r.sub(S::splat(1.0)), r)
}

#[inline(always)]
fn ceil<S: SimdF64>(x: S) -> S {
    let r = x.round_ties_even();
    S::select(r.cmp_lt(x), r.add(S::splat(1.0)), r)
}

/// `(-1)^m` for an integer `m`.
#[inline(always)]
fn sign_of_parity<S: SimdF64>(m: S) -> S {
    let odd = m
        .mul(S::splat(0.5))
        .round_ties_even()
        .fnmadd(S::splat(2.0), m);
    odd.abs().fnmadd(S::splat(2.0), S::splat(1.0))
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

/// The two lines from `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r`, and a mask of usable bearings.
#[inline(always)]
fn lines<S: SimdF64>(input: &[S; 6]) -> (Lines<S>, S::Mask) {
    let [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r] = *input;
    let (sa_g, ca_g) = sincosd_simd(wrap180_fast_simd(azi_g));
    let (sa_r, ca_r) = sincosd_simd(wrap180_fast_simd(azi_r));
    let far = S::splat(1e6);
    let usable = S::mask_and(azi_g.abs().cmp_lt(far), azi_r.abs().cmp_lt(far));
    let lines = Lines {
        lat_g,
        lon_g,
        sa_g,
        ca_g,
        lat_r,
        lon_r,
        sa_r,
        ca_r,
    };
    (lines, usable)
}

/// Constants of the pairs, and a mask of those in the general case.
#[cfg_attr(not(debug_assertions), inline(always))]
fn setup<S: SimdF64>(lines: &Lines<S>, shape: &Shape) -> (Pair<S>, Search<S>, S::Mask) {
    let (ell, geod) = (shape.ell, shape.geod);
    let (zero, one, two) = (S::splat(0.0), S::splat(1.0), S::splat(2.0));
    let (lat_g, lon_g, sa1, ca1) = (lines.lat_g, lines.lon_g, lines.sa_g, lines.ca_g);
    let (lat_r, lon_r, s_r, c_r) = (lines.lat_r, lines.lon_r, lines.sa_r, lines.ca_r);

    // Positions
    let lon1 = wrap180_fast_simd(lon_g);
    let (y_g, x_g) = sincosd_lat_simd(lat_g);
    let (y_r, x_r) = sincosd_lat_simd(lat_r);
    let f1 = S::splat(geod.f1);
    let (sb1, cb1, sb_r, cb_r) = norm2_pair_simd(f1.mul(y_g), x_g, f1.mul(y_r), x_r);

    // Clairaut's constant, and the start of the geodesic on the auxiliary sphere
    let sin0 = sa1.mul(cb1);
    let v = sa1.mul(sb1);
    let c0 = ca1.fma(ca1, v.mul(v)).sqrt();
    let s0 = sin0.abs();
    let (ss1, cs1) = norm2_simd(sb1, cb1.mul(ca1));

    // Series of the geodesic
    let k2 = c0.mul(c0).mul(S::splat(geod.ep2));
    let eps = k2.div(two.mul(one.add(one.add(k2).sqrt())).add(k2));
    let eps2 = eps.mul(eps);
    let eps3 = eps2.mul(eps);
    let eps4 = eps2.mul(eps2);
    let (eps5, eps6) = (eps4.mul(eps), eps4.mul(eps2));
    let b = S::splat(geod.b);
    let a1 = b.fma(a1m1_a2m1_simd(eps, eps2, eps4).0, b);
    let c1 = c1f_simd(eps, eps2, eps3, eps4, eps5, eps6);
    let c3 = c3f_simd(&geod.c3x, eps, eps2, eps3, eps4, eps5);
    let a3 = S::splat(-geod.f)
        .mul(s0)
        .mul(a3f_simd(&geod.a3x, eps, eps2, eps4));

    // Reflection
    let east = S::select(sin0.cmp_ge(zero), one, one.neg());
    let north = S::select(cs1.cmp_ge(zero), one, one.neg());
    let (s_abs, c_abs) = (s_r.abs(), c_r.abs());
    let inv_c0 = one.div(c0);
    let tan = east.mul(north).mul(s_r.div(c_r));
    let slope = tan.abs();
    let (d, d_lo) = ang_diff_wrapped_simd(lon1, wrap180_fast_simd(lon_r));
    let d2r = S::splat(DEG2RAD);
    let dl = d.mul(d2r);
    let dl_lo = d
        .fmsub(d2r, dl)
        .add(d.fma(S::splat(DEG2RAD_LO), d_lo.mul(d2r)));
    let sum = dl.add(dl_lo);
    let lam0 = east.mul(sum);
    let lam0_lo = east.mul(dl_lo.sub(sum.sub(dl)));

    // Critical arc: cos(sigma_c) = (s0 |c_r|) / (c0 |s_r|), with an error-free difference
    let (num, den) = (s0.mul(c_abs), c0.mul(s_abs));
    let gap = den
        .sub(num)
        .add(c0.fmsub(s_abs, den).sub(s0.fmsub(c_abs, num)));
    let has_critical = gap.cmp_gt(zero);
    let inv_den = one.div(S::select(has_critical, den, one));
    let ss_c = S::select(has_critical, gap.mul(den.add(num)), zero)
        .sqrt()
        .mul(inv_den);
    let cs_c = S::select(has_critical, num.mul(inv_den), one);
    let sb_c = c0.mul(ss_c);
    let cc = c0.mul(cs_c);
    let cb_c = cc.fma(cc, s0.mul(s0)).sqrt();

    // Arc at the start latitude of the loxodrome
    let has_level = S::mask_and(cb_r.cmp_gt(s0), sb_r.cmp_ne(zero));
    let ss_l = sb_r.abs().mul(inv_c0);
    let cs_l = cb_r.sub(s0).mul(cb_r.add(s0)).max(zero).sqrt().mul(inv_c0);

    // Longitudes and lengths from the node
    let (start_s, start_c) = (north.mul(ss1), cs1.abs());
    let (start_x, start_lam, start_series, start_b1) =
        along_geodesic(start_s, start_c, s0, a3, &c1, &c3);
    let (x_c, lam_c, _, b1_c) = along_geodesic(ss_c, cs_c, s0, a3, &c1, &c3);
    let (x_l, lam_l, _, b1_l) = along_geodesic(ss_l, cs_l, s0, a3, &c1, &c3);
    let quarter = S::splat(FRAC_PI_2);
    let lam_v = a3.fma(quarter, quarter);

    // Isometric and rectifying latitudes
    let inv_s0 = one.div(s0);
    let iso = shape.iso;
    let psi_r = asinh_fast(f1.mul(y_r).div(x_r)).sub(iso_series(iso, sb_r));
    let vertex_psi = iso_series(iso, c0);
    let psi_v = asinh_fast(c0.mul(inv_s0)).sub(vertex_psi);
    let critical_psi = iso_series(iso, sb_c);
    let psi_c = asinh_fast(sb_c.div(cb_c)).sub(critical_psi);
    let (yv, xv, yc, xc) = norm2_pair_simd(c0, f1.mul(s0), sb_c, f1.mul(cb_c));
    let (yv, xv) = rectifying(ell.c_mu_phi, yv, xv);
    let (yc, xc) = rectifying(ell.c_mu_phi, yc, xc);
    let (mu_v, mu_c) = atan2_rad_pair_simd(yv, xv, yc, xc);
    let (ys, xs) = rectifying(ell.c_mu_phi, y_g, x_g);
    let (yr, xr) = rectifying(ell.c_mu_phi, y_r, x_r);
    let (mu_g, mu_r) = atan2_rad_pair_simd(ys, xs, yr, xr);
    let psi0 = north.mul(psi_r);
    let mu0 = north.mul(mu_r);
    let m_per_mu = S::splat(ell.rq).div(c_abs);

    // Sheet coordinate at the start of the geodesic, from the difference of the latitudes
    let e2 = S::splat(ell.e2);
    let sd = y_g.fmsub(x_r, x_g.mul(y_r));
    let cd = y_g.fma(y_r, x_g.mul(x_r));
    let dy = sine_difference([y_r, x_r], [y_g, x_g], [sd, cd]);
    let v = dy.div(e2.mul(y_r).fnmadd(y_g, one));
    let ev = e2.mul(v);
    let psi12 = asinh_fast(dy.div(x_g.mul(x_r))).sub(ev.mul(atanh_ratio(ev.mul(v))));
    let inv_tau = S::splat(1.0 / TAU);
    let k_start = tan.mul(north).fma(psi12, lam0).neg().mul(inv_tau);
    let cost_start = m_per_mu.mul(mu_g.sub(mu_r).abs());

    // The two standard quarter turns, tan(chi / 2) = sqrt(k) sinh(z)
    let t = s0.div(one.add(c0));
    let k = t.mul(t);
    let node_s = one.add(c0).mul(inv_s0);
    let root = one.add(one.add(k).sqrt());
    let exp_n = root.mul(node_s);

    // The function Y
    let limit = S::splat(FRAC_2_PI).mul(asinh_fast(s0.mul(inv_c0)));
    let monotone = S::mask_andnot(slope.cmp_gt(limit), has_critical);
    let scale = S::select(
        has_critical,
        slope.mul(psi_c).sub(lam_c).abs(),
        S::select(
            monotone,
            imaginary_critical_value(slope, s0, c0, a3, &c3, iso),
            one,
        ),
    )
    .max(S::splat(1e-60));
    let variable = S::select(has_critical, two, S::select(monotone, one, zero));

    // Critical arc: tan(chi_c / 2) = sin(chi_c) / (1 + cos(chi_c)), chi_c = pi / 2 - sigma_c
    let critical_s = cs_c.div(one.add(ss_c)).mul(node_s);
    let exp_c = critical_s.add(critical_s.fma(critical_s, one).sqrt());

    // Reciprocals and logarithms, which need no high accuracy
    let ((k_n, m_n), (k_c, m_c)) = (exp_n.ln_pos_split(), exp_c.ln_pos_split());
    let (den_n, den_c) = (m_n.add(one), m_c.add(one));
    let (d12, d34) = (den_n.mul(den_c), root.mul(scale));
    let inv = one.div(d12.mul(d34));
    let (i12, i34) = (d34.mul(inv), d12.mul(inv));
    let z_n = ln_rough(k_n, m_n.sub(one).mul(den_c.mul(i12)));
    let z_c = ln_rough(k_c, m_c.sub(one).mul(den_n.mul(i12)));

    let pair = Pair {
        east,
        north,
        s0,
        c0,
        lon1,
        start_x,
        start_lam,
        start_s,
        start_c,
        start_ell: a3.mul(start_series),
        a1,
        b11: start_b1,
        c1_1: c1[0],
        c1_2: c1[1],
        c1_3: c1[2],
        c1_4: c1[3],
        c1_5: c1[4],
        c1_6: c1[5],
        a3,
        c3_1: c3[0],
        c3_2: c3[1],
        c3_3: c3[2],
        c3_4: c3[3],
        c3_5: c3[4],
        s_r,
        c_r,
        y_r,
        x_r,
        tan,
        lam0,
        lam0_lo,
        psi0,
        lam_v,
        psi_v,
        lam_c,
        psi_c,
        vertex_psi,
        t2: two.mul(t),
        k,
        variable,
        scale,
        inv_scale: root.mul(i34),
        z_c,
        exp_c,
        critical_s,
        critical_b: cb_c.mul(cb_c),
        z_n,
        exp_n,
        // 1 / exp(z) = sqrt(k) / (1 + sqrt(1 + k))
        exp_v: t.mul(scale.mul(i34)),
        node_s,
        offset_vertex: slope.fnmadd(psi_v.sub(psi_c), lam_v.sub(lam_c)),
        offset_node: slope.fma(psi_c, two.fmsub(lam_v, lam_c)),
    };
    let search = Search {
        has_critical,
        has_level,
        level_sign: S::select(y_r.cmp_gt(zero), north, north.neg()),
        x_c,
        s_c: a1.mul(x_c.add(b1_c)),
        mu_c,
        x_l,
        lam_l,
        s_l: a1.mul(x_l.add(b1_l)),
        mu_v,
        s_half: a1.mul(S::splat(PI)),
        lam_excess: a3.mul(S::splat(PI)),
        s_start: a1.mul(start_x.add(start_b1)),
        k_start,
        cost_start,
        mu0,
        m_per_mu,
        sheet_width: S::splat(TAU * ell.a).mul(c_abs).mul(cb_c),
        eps,
    };

    // General case
    let far = S::splat(1e6);
    let tol = S::splat(super::rhumb_geodesic::SPECIAL_GEOD_TOL);
    let mut general = S::mask_and(c0.cmp_gt(tol), s0.cmp_gt(tol));
    general = S::mask_and(general, c_r.cmp_ne(zero));
    general = S::mask_and(general, lat_g.abs().cmp_le(S::splat(90.0)));
    general = S::mask_and(general, lat_r.abs().cmp_lt(S::splat(90.0)));
    general = S::mask_and(general, lon_g.abs().cmp_lt(far));
    general = S::mask_and(general, lon_r.abs().cmp_lt(far));
    let coincident = S::mask_and(lat_g.cmp_eq(lat_r), dl.cmp_eq(zero));
    general = S::mask_andnot(general, coincident);
    general = S::mask_andnot(
        general,
        S::mask_and(variable.cmp_ne(zero), scale.cmp_lt(S::splat(TRIPLE))),
    );
    (pair, search, general)
}

/// Arc, longitude, the series part of the longitude, and `B1` from sine and cosine of the arc.
#[inline(always)]
fn along_geodesic<S: SimdF64>(
    ss: S,
    cs: S,
    s0: S,
    a3: S,
    c1: &[S; 6],
    c3: &[S; 5],
) -> (S, S, S, S) {
    let two = S::splat(2.0);
    let (x, omg) = atan2_rad_pair_simd(ss, cs, s0.mul(ss), cs);
    let s2 = two.mul(ss).mul(cs);
    let ar = two.mul(cs.sub(ss)).mul(cs.add(ss));
    let series = x.add(clenshaw_sin2_simd(s2, ar, c3));
    (
        x,
        a3.fma(series, omg),
        series,
        clenshaw_sin2_simd(s2, ar, c1),
    )
}

/// `F / i` at the critical arcs `sigma = +-i y`, `cosh(y) = tan(alpha_0) / |T|`, of a flat
/// loxodrome (see `QuarterTurn::imaginary_critical_value`).
#[inline(always)]
fn imaginary_critical_value<S: SimdF64>(
    slope: S,
    s0: S,
    c0: S,
    a3: S,
    c3: &[S; 5],
    iso: &[f64; 8],
) -> S {
    let (one, half) = (S::splat(1.0), S::splat(0.5));
    let r = slope.mul(c0);
    // th = tanh(y) = sqrt(1 - rho^2), rho = r / s0
    let root = s0.sub(r).mul(s0.add(r)).max(S::splat(0.0)).sqrt();
    let inv = one.div(s0.mul(r));
    let inv_s0 = r.mul(inv);
    let inv_r = s0.mul(inv);
    let rho = r.mul(inv_s0);
    let th = root.mul(inv_s0);
    let th1 = one.add(th);
    let ops = one.add(s0);
    let inv2 = one.div(th1.mul(ops));
    let below = rho.mul(inv2.mul(ops)); // exp(-y)
    let above = th1.mul(s0).mul(inv_r); // exp(y)
    let one_minus_th = rho.mul(below);
    let y = half_ln_ratio(th1, one_minus_th, th.add(th));
    // atanh(s0 th), 1 - s0 th = (1 - s0) + s0 (1 - th) without cancellation
    let st = s0.mul(th);
    let gap = c0.mul(c0).fma(inv2.mul(th1), s0.mul(one_minus_th));
    let lam_sphere = half_ln_ratio(one.add(st), gap, st.add(st));
    // Longitude: atanh(s0 th) + a3 (y + sum C3 sinh(2 l y))
    let (up, down) = (above.mul(above), below.mul(below));
    let (mut p, mut q) = (up, down);
    let mut series = y;
    let mut l = 0;
    while l < 5 {
        series = c3[l].mul(half).fma(p.sub(q), series);
        p = p.mul(up);
        q = q.mul(down);
        l += 1;
    }
    // Isometric latitude: atan(z) - sum iso (-1)^i z^(2i+1), z = c0 sinh(y)
    let z = th.mul(s0).mul(c0).mul(inv_r);
    let w = z.mul(z).neg();
    let w2 = w.mul(w);
    let poly = estrin8(w, w2, w2.mul(w2), iso);
    let psi = atan2_rad_simd(z, one).sub(z.mul(poly));
    slope.fnmadd(psi, a3.fma(series, lam_sphere))
}

// ---------------------------------------------------------------------------
// First-Integer Rule
// ---------------------------------------------------------------------------

/// Candidates of a block of pairs, by piece of the geodesic.
struct Table<const N: usize> {
    /// Lower bound of the cost, infinite without a candidate.
    bound: Columns<PIECES, N>,
    /// Sheet.
    sheet: Columns<PIECES, N>,
    /// Direction from the node of the half revolution, doubled beyond the critical arc.
    side: Columns<PIECES, N>,
}

/// End point of a piece: arc from the node of the half revolution, sheet coordinate, and cost.
#[derive(Copy, Clone)]
struct Knot<S> {
    x: S,
    k: S,
    cost: S,
}

/// The special arc `[x, lam, psi, s, mu]` ahead of (`sign = 1`) or behind (`sign = -1`) a node with
/// the longitude `lam` and the length `s`.
#[inline(always)]
fn knot<S: SimdF64>(p: &Pair<S>, q: &Search<S>, lam: S, s: S, sign: S, arc: [S; 5]) -> Knot<S> {
    let [x, lam_x, psi, s_x, mu] = arc;
    Knot {
        x: sign.mul(x),
        k: p.tan
            .fnmadd(psi.sub(p.psi0), sign.fma(lam_x, lam))
            .mul(S::splat(1.0 / TAU)),
        cost: q.m_per_mu.fma(mu.sub(q.mu0).abs(), sign.fma(s_x, s).abs()),
    }
}

#[inline(always)]
fn either<S: SimdF64>(mask: S::Mask, a: &Knot<S>, b: &Knot<S>) -> Knot<S> {
    Knot {
        x: S::select(mask, a.x, b.x),
        k: S::select(mask, a.k, b.k),
        cost: S::select(mask, a.cost, b.cost),
    }
}

/// Finds the candidates of all pieces. Returns the pairs that may have a point of contact, and the
/// cost up to which the search is complete.
#[cfg_attr(not(debug_assertions), inline(always))]
fn candidates<S: SimdF64, const N: usize>(
    p: &Pair<S>,
    q: &Search<S>,
    table: &mut Table<N>,
    at: usize,
) -> (S::Mask, S) {
    let (zero, one, half) = (S::splat(0.0), S::splat(1.0), S::splat(0.5));
    let (pi, quarter) = (S::splat(PI), S::splat(FRAC_PI_2));
    let mut contact = zero.cmp_lt(zero);
    let start = Knot {
        x: p.start_x,
        k: q.k_start,
        cost: q.cost_start,
    };
    let mut last = Knot {
        x: zero,
        k: zero,
        cost: zero,
    };
    let mut piece = 0;
    let mut turn = 0;
    while turn < HALF_TURNS.len() {
        let m = S::splat(HALF_TURNS[turn]);
        let parity = S::splat(if turn % 2 == 0 { 1.0 } else { -1.0 });
        // Longitude and length of the node of this half revolution
        let lam = m
            .mul(pi)
            .add(m.fma(q.lam_excess, p.start_lam.add(p.lam0).neg()));
        let s = m.fmsub(q.s_half, q.s_start);
        let node = knot(p, q, lam, s, one, [zero; 5]);
        let (psi_c, mu_c) = (parity.mul(p.psi_c), parity.mul(q.mu_c));
        let after = knot(p, q, lam, s, one, [q.x_c, p.lam_c, psi_c, q.s_c, mu_c]);
        let before = knot(
            p,
            q,
            lam,
            s,
            one.neg(),
            [q.x_c, p.lam_c, psi_c.neg(), q.s_c, mu_c.neg()],
        );
        let (psi_v, mu_v) = (parity.mul(p.psi_v), parity.mul(q.mu_v));
        let vertex = knot(
            p,
            q,
            lam,
            s,
            one,
            [quarter, p.lam_v, psi_v, half.mul(q.s_half), mu_v],
        );
        let level = knot(
            p,
            q,
            lam,
            s,
            parity.mul(q.level_sign),
            [q.x_l, q.lam_l, p.psi0, q.s_l, q.mu0],
        );
        let level = either::<S>(q.has_level, &level, &vertex);
        if turn == 0 {
            // The previous vertex
            last = knot(
                p,
                q,
                lam,
                s,
                one.neg(),
                [
                    quarter,
                    p.lam_v,
                    psi_v.neg(),
                    half.mul(q.s_half),
                    mu_v.neg(),
                ],
            );
        }

        // Ascending order
        let (i1, i2, i3) = (
            level.x.cmp_lt(before.x),
            level.x.cmp_lt(zero),
            level.x.cmp_lt(after.x),
        );
        let list = [
            either::<S>(i1, &level, &before),
            either::<S>(i1, &before, &either::<S>(i2, &level, &node)),
            either::<S>(i2, &node, &either::<S>(i3, &level, &after)),
            either::<S>(i3, &after, &level),
            vertex,
        ];
        let mut sorted = [start; 6];
        let count = if turn == HALF_TURNS.len() / 2 {
            let mut below = start.x.cmp_lt(list[0].x);
            sorted[0] = either::<S>(below, &start, &list[0]);
            let mut i = 1;
            while i < 5 {
                let here = start.x.cmp_lt(list[i].x);
                sorted[i] = either::<S>(below, &list[i - 1], &either::<S>(here, &start, &list[i]));
                below = here;
                i += 1;
            }
            sorted[5] = either::<S>(below, &list[4], &start);
            6
        } else {
            sorted[..5].copy_from_slice(&list);
            5
        };

        let mut i = 0;
        while i < count {
            let (a, b) = (last, sorted[i]);
            // First integer from the cheaper end
            let ahead = a.cost.cmp_le(b.cost);
            let from = S::select(ahead, a.k, b.k);
            let to = S::select(ahead, b.k, a.k);
            let rising = to.cmp_gt(from);
            let n = S::select(rising, ceil(from), floor(from));
            let crossed = S::cmp_ge(S::select(rising, to.sub(n), n.sub(to)), zero);
            let crossed = S::mask_and(
                crossed,
                n.abs().cmp_le(S::splat(super::rhumb_geodesic::MAX_SHEET_K)),
            );
            let middle = half.mul(a.x.add(b.x));
            let outer = S::mask_and(q.has_critical, middle.abs().cmp_ge(q.x_c));
            let direction = S::select(middle.cmp_ge(zero), one, one.neg());
            let side = S::select(outer, direction.add(direction), direction);
            S::select(crossed, a.cost.min(b.cost), S::splat(f64::INFINITY))
                .store_unaligned(&mut table.bound[piece][at..]);
            n.store_unaligned(&mut table.sheet[piece][at..]);
            side.store_unaligned(&mut table.side[piece][at..]);
            last = b;
            piece += 1;
            i += 1;
        }
        last.x = last.x.sub(pi);

        // Extrema of K next to an integer
        let gap = before
            .k
            .sub(before.k.round_ties_even())
            .abs()
            .min(after.k.sub(after.k.round_ties_even()).abs());
        contact = S::mask_or(
            contact,
            gap.mul(q.sheet_width)
                .cmp_le(S::splat(2.0 * super::rhumb_geodesic::TANGENT_SNAP_TOL_M)),
        );
        turn += 1;
    }
    let contact = S::mask_and(contact, q.has_critical);

    // The search ends at the vertices next to these half revolutions
    let reach = S::splat(0.5 * HALF_TURNS.len() as f64).fmsub(q.s_half, q.s_start.abs());
    let beyond = q.m_per_mu.fmsub(q.mu0.abs().sub(q.mu_v), one).max(zero);
    (contact, reach.add(beyond))
}

/// Half revolution, and arc from its node, at the length `s` from the start of the geodesic, by the
/// reverted series of the length.
#[inline(always)]
fn arc_at<S: SimdF64>(p: &Pair<S>, q: &Search<S>, s: S) -> (S, S) {
    let two = S::splat(2.0);
    let quarter = S::splat(FRAC_PI_2);
    let eps = q.eps;
    let eps2 = eps.mul(eps);
    let (eps3, eps4) = (eps2.mul(eps), eps2.mul(eps2));
    let c1p = c1pf_simd(eps, eps2, eps3, eps4, eps4.mul(eps), eps4.mul(eps2));
    let tau = p.start_x.add(p.b11).add(s.div(p.a1));
    let m = tau.mul(S::splat(1.0 / PI)).round_ties_even();
    let tau = m.fma(S::splat(PI_LO), m.fnmadd(S::splat(PI), tau));
    let (ss, cs) = sincos_rad_simd(tau);
    let series = clenshaw_sin2_simd(
        two.mul(ss).mul(cs),
        two.mul(cs.sub(ss)).mul(cs.add(ss)),
        &c1p,
    );
    (m, tau.add(series).max(quarter.neg()).min(quarter))
}

/// Longitude and isometric latitude, both from the node of a northward half revolution, at the arc
/// `x`, a bound of the rate of the sheet coordinate, and the cosine of the reduced latitude.
#[inline(always)]
fn point_at<S: SimdF64>(p: &Pair<S>, x: S, iso: &[f64; 8]) -> (S, S, S, S) {
    let zero = S::splat(0.0);
    let c1 = [p.c1_1, p.c1_2, p.c1_3, p.c1_4, p.c1_5, p.c1_6];
    let c3 = [p.c3_1, p.c3_2, p.c3_3, p.c3_4, p.c3_5];
    let (ss, cs) = sincos_rad_simd(x);
    let cs = cs.max(zero);
    let (_, lam, _, _) = along_geodesic(ss, cs, p.s0, p.a3, &c1, &c3);
    let (sb, cc) = (p.c0.mul(ss), p.c0.mul(cs));
    let cb = cc.fma(cc, p.s0.mul(p.s0)).sqrt();
    let inv_cb = S::splat(1.0).div(cb);
    let psi = asinh_fast(sb.mul(inv_cb)).sub(iso_series(iso, sb));
    // The rate of K along the arc is at most (s0 + |T| c0 cos(sigma)) / cos(beta)^2
    let rate = p.tan.abs().fma(cc, p.s0).mul(inv_cb.mul(inv_cb));
    (lam, psi, rate, cb)
}

/// Sheet coordinate at the longitude `lam` from the start of the loxodrome and the isometric
/// latitude `psi`.
#[inline(always)]
fn sheet<S: SimdF64>(p: &Pair<S>, lam: S, psi: S) -> S {
    p.tan.fnmadd(psi.sub(p.psi0), lam).mul(S::splat(1.0 / TAU))
}

/// Longitude of the node of the half revolution `m`, from the start of the loxodrome.
#[inline(always)]
fn node_longitude<S: SimdF64>(p: &Pair<S>, q: &Search<S>, m: S) -> S {
    let start = p.start_lam.add(p.lam0).neg();
    m.fma(S::splat(PI), m.fma(q.lam_excess, start))
}

/// Sheet coordinate, and longitude from the start of the loxodrome, at the arc `x` from the node of
/// the half revolution `m`.
#[inline(always)]
fn sheet_at<S: SimdF64>(p: &Pair<S>, q: &Search<S>, m: S, x: S, iso: &[f64; 8]) -> (S, S) {
    let (lam, psi, _, _) = point_at(p, x, iso);
    let lam = node_longitude(p, q, m).add(lam);
    (sheet(p, lam, sign_of_parity(m).mul(psi)), lam)
}

/// Crossings of a forward query, given by half revolution, side, and sheet.
struct Ahead<S: SimdF64> {
    /// The first crossing that is certainly ahead.
    first: [S; 3],
    /// The crossing next to the start of the query, for the pairs in `near`, and the pairs whose
    /// start is close to a critical arc, a vertex, or a node.
    start: [S; 3],
    near: S::Mask,
    close: [S::Mask; 3],
    /// Pairs that the rule decides.
    sure: S::Mask,
}

/// First crossings at or beyond the length `s` along the geodesic.
///
/// `K` is monotone between two critical arcs, so the first integer ahead of the start of a piece is
/// its first crossing. If `K` is an integer at `s` itself, apart from rounding, the crossing next to
/// this point has to be computed too, because its length decides whether it belongs to the query.
#[cfg_attr(not(debug_assertions), inline(always))]
fn first_ahead<S: SimdF64>(p: &Pair<S>, q: &Search<S>, s: S, shape: &Shape) -> Ahead<S> {
    let (zero, one) = (S::splat(0.0), S::splat(1.0));
    let quarter = S::splat(FRAC_PI_2);
    let (m0, x) = arc_at(p, q, s);
    let (lam_x, psi_x, rate, cb_x) = point_at(p, x, shape.iso);
    let first_parity = sign_of_parity(m0);
    let k_x = sheet(
        p,
        node_longitude(p, q, m0).add(lam_x),
        first_parity.mul(psi_x),
    );
    // Rounding errors of `K` and of the arc
    let guard = S::splat(4e-16)
        .fma(p.tan.abs(), S::splat(2e-15).fma(rate, S::splat(1e-12)))
        .mul(m0.abs().fma(S::splat(4.0), S::splat(4.0)));
    let n_x = k_x.round_ties_even();
    let near = k_x.sub(n_x).abs().cmp_le(guard);
    let outer = S::mask_and(q.has_critical, x.abs().cmp_ge(q.x_c));
    let side_x = S::select(outer, S::splat(2.0), one).copysign(x);
    // The windows of the samples are as narrow as cos(beta) next to a pole. The other side of a
    // vertex or of a critical arc is close only in this scale, apart from rounding errors of the arc
    let little = S::splat(1e-4);
    let rounding = m0.abs().fma(S::splat(4e-15), S::splat(4e-15));
    let next_to = little.mul(cb_x).max(rounding);
    let close = [
        S::mask_and(q.has_critical, x.abs().sub(q.x_c).abs().cmp_le(next_to)),
        quarter.sub(x.abs()).cmp_le(next_to),
        x.abs().cmp_le(little),
    ];
    let mut sure = m0.abs().cmp_le(S::splat(FAR_TURNS));

    // Extrema of K closer to an integer than this may be points of contact
    let tolerance = m0.abs().fma(
        S::splat(4e-9),
        S::splat(2.0 * super::rhumb_geodesic::TANGENT_SNAP_TOL_M),
    );
    let nowhere = zero.cmp_lt(zero);
    let (mut touching, mut found) = (nowhere, nowhere);
    let (mut m_first, mut side, mut n) = (m0, one, zero);
    let mut last = zero;
    let mut turn = 0;
    while turn < TURNS_AHEAD {
        let m = m0.add(S::splat(turn as f64));
        let parity = if turn % 2 == 0 {
            first_parity
        } else {
            first_parity.neg()
        };
        let lam = node_longitude(p, q, m);
        let (psi_c, psi_v) = (parity.mul(p.psi_c), parity.mul(p.psi_v));
        if turn == 0 {
            last = sheet(p, lam.sub(p.lam_v), psi_v.neg());
        }
        let ends = [
            (q.x_c.neg(), sheet(p, lam.sub(p.lam_c), psi_c.neg()), -2.0),
            (zero, sheet(p, lam, zero), -1.0),
            (q.x_c, sheet(p, lam.add(p.lam_c), psi_c), 1.0),
            (quarter, sheet(p, lam.add(p.lam_v), psi_v), 2.0),
        ];
        let mut begin = quarter.neg();
        let mut i = 0;
        while i < 4 {
            let (end, k, direction) = ends[i];
            let mut from = last;
            let mut visible = S::mask_not(found);
            let mut skip = nowhere;
            if turn == 0 {
                let here = begin.cmp_le(x);
                from = S::select(here, k_x, from);
                visible = S::mask_and(visible, end.cmp_gt(x));
                skip = S::mask_and(here, near);
            }
            if i % 2 == 0 {
                let gap = k.sub(k.round_ties_even()).abs();
                let mut contact = S::mask_and(gap.mul(q.sheet_width).cmp_le(tolerance), visible);
                if turn == 0 {
                    // The one next to the start may lie behind it
                    let behind = gap.mul(q.sheet_width).cmp_le(tolerance);
                    contact = S::mask_or(contact, S::mask_and(near, behind));
                }
                touching = S::mask_or(touching, contact);
            }
            let rising = k.cmp_gt(from);
            let integer = S::select(rising, ceil(from), floor(from));
            let next = S::select(rising, n_x.add(one), n_x.sub(one));
            let integer = S::select(skip, next, integer);
            let crossed = S::select(rising, k.sub(integer), integer.sub(k)).cmp_ge(zero);
            let new = S::mask_and(crossed, visible);
            m_first = S::select(new, m, m_first);
            side = S::select(new, S::splat(direction), side);
            n = S::select(new, integer, n);
            found = S::mask_or(found, new);
            last = k;
            begin = end;
            i += 1;
        }
        turn += 1;
        if !S::any_true(S::mask_not(found)) {
            break;
        }
    }
    sure = S::mask_andnot(sure, S::mask_and(touching, q.has_critical));
    sure = S::mask_and(
        sure,
        n.abs().cmp_le(S::splat(super::rhumb_geodesic::MAX_SHEET_K)),
    );
    Ahead {
        first: [m_first, side, n],
        start: [m0, side_x, n_x],
        near,
        close,
        sure: S::mask_and(sure, found),
    }
}

/// Sheets that can cross a segment of the length `len_g` with a loxodrome segment of the longitude
/// difference `span`: masks of the pieces with a sheet, the sheets, and the half revolution of the
/// first piece. The last mask has the pairs that the rule does not decide.
///
/// The longitudes of both segments admit at most one sheet per piece, apart from rounding.
#[cfg_attr(not(debug_assertions), inline(always))]
fn sheets_of_segment<S: SimdF64>(
    p: &Pair<S>,
    q: &Search<S>,
    len_g: S,
    span: S,
    shape: &Shape,
) -> ([S::Mask; SEGMENT_PIECES], [S; SEGMENT_PIECES], S, S::Mask) {
    let (zero, one) = (S::splat(0.0), S::splat(1.0));
    let (pi, quarter) = (S::splat(PI), S::splat(FRAC_PI_2));
    let pad = S::splat(SEGMENT_PAD);
    let inv_tau = S::splat(1.0 / TAU);

    // Both ends of the geodesic, moved outward
    let x = p.start_x.sub(pad);
    let before = x.cmp_lt(quarter.neg());
    let (m_lo, x_lo) = (
        S::select(before, one.neg(), zero),
        S::select(before, x.add(pi), x),
    );
    let (m, x) = arc_at(p, q, len_g);
    let x = x.add(pad);
    let behind = x.cmp_gt(quarter);
    let (m_hi, x_hi) = (
        S::select(behind, m.add(one), m),
        S::select(behind, x.sub(pi), x),
    );
    let (k_lo, lam_lo) = sheet_at(p, q, m_lo, x_lo, shape.iso);
    let (k_hi, lam_hi) = sheet_at(p, q, m_hi, x_hi, shape.iso);
    let mut undecided = m_hi.cmp_gt(m_lo.add(S::splat(SEGMENT_TURNS as f64 - 1.0)));

    // Longitudes of the loxodrome in the reflected picture
    let span = p.east.mul(span);
    let lam_pad = S::splat(2.0 * super::rhumb_geodesic::SEG_TOL_M / shape.ell.a)
        .div(p.s0)
        .min(S::splat(TAU));
    let (lo, hi) = (span.min(zero).sub(lam_pad), span.max(zero).add(lam_pad));
    let tolerance = S::splat(2.0 * super::rhumb_geodesic::TANGENT_SNAP_TOL_M);

    let nowhere = zero.cmp_lt(zero);
    let mut crossed = [nowhere; SEGMENT_PIECES];
    let mut sheets = [zero; SEGMENT_PIECES];
    let first_parity = sign_of_parity(m_lo);
    let mut turn = 0;
    while turn < SEGMENT_TURNS {
        let m = m_lo.add(S::splat(turn as f64));
        let (last, inside) = (m.cmp_eq(m_hi), m.cmp_le(m_hi));
        let parity = if turn % 2 == 0 {
            first_parity
        } else {
            first_parity.neg()
        };
        let node = node_longitude(p, q, m);
        let (psi_c, psi_v) = (parity.mul(p.psi_c), parity.mul(p.psi_v));
        let knots = [
            (quarter.neg(), node.sub(p.lam_v), psi_v.neg()),
            (q.x_c.neg(), node.sub(p.lam_c), psi_c.neg()),
            (zero, node, zero),
            (q.x_c, node.add(p.lam_c), psi_c),
            (quarter, node.add(p.lam_v), psi_v),
        ];
        let mut i = 0;
        let mut begin = (knots[0].0, sheet(p, knots[0].1, knots[0].2), knots[0].1);
        while i < 4 {
            let end = (
                knots[i + 1].0,
                sheet(p, knots[i + 1].1, knots[i + 1].2),
                knots[i + 1].1,
            );
            let ((xa, mut ka, mut la), (xb, mut kb, mut lb)) = (begin, end);
            begin = end;
            let mut visible = S::mask_and(inside, S::mask_not(S::mask_and(last, xa.cmp_gt(x_hi))));
            if turn == 0 {
                visible = S::mask_and(visible, xb.cmp_ge(x_lo));
            }
            if i % 2 == 0 {
                let gap = kb.sub(kb.round_ties_even()).abs();
                let near = gap.mul(q.sheet_width).cmp_le(tolerance);
                undecided = S::mask_or(
                    undecided,
                    S::mask_and(near, S::mask_and(visible, q.has_critical)),
                );
            }
            if turn == 0 {
                let cut = xa.cmp_lt(x_lo);
                (ka, la) = (S::select(cut, k_lo, ka), S::select(cut, lam_lo, la));
            }
            let cut = S::mask_and(last, xb.cmp_gt(x_hi));
            (kb, lb) = (S::select(cut, k_hi, kb), S::select(cut, lam_hi, lb));

            // The crossing has the longitude Lambda - lambda_0 - 2 pi n on the loxodrome
            let n_min = ceil(la.sub(hi).mul(inv_tau));
            let n_max = floor(lb.sub(lo).mul(inv_tau));
            let rising = kb.cmp_gt(ka);
            let first = S::select(rising, ceil(ka).max(n_min), floor(ka).min(n_max));
            let final_sheet = S::select(rising, floor(kb).min(n_max), ceil(kb).max(n_min));
            let further = S::select(rising, final_sheet.sub(first), first.sub(final_sheet));
            let piece = 4 * turn + i;
            crossed[piece] = S::mask_and(visible, further.cmp_ge(zero));
            sheets[piece] = first;
            undecided = S::mask_or(undecided, S::mask_and(visible, further.cmp_ge(one)));
            i += 1;
        }
        turn += 1;
    }
    (crossed, sheets, m_lo, undecided)
}

// ---------------------------------------------------------------------------
// Crossings
// ---------------------------------------------------------------------------

/// `F` of the crossing on the sheet `n`, from a special arc of the half revolution `m` that is given
/// by its longitude from the node and by its isometric latitude. Only the two largest terms need an
/// exact sum.
#[inline(always)]
fn from_special_arc<S: SimdF64>(p: &Pair<S>, m: S, lam: S, psi: S, n: S) -> S {
    let pi = S::splat(PI);
    let half_turns = n.fnmadd(S::splat(2.0), m);
    let (turns, climb) = (half_turns.mul(pi), p.tan.mul(psi.sub(p.psi0)));
    let low = half_turns.fma(S::splat(PI_LO), half_turns.fmsub(pi, turns));
    let (sum, error) = two_sum(turns, climb.neg());
    let rest = lam
        .sub(p.start_lam)
        .add(m.fma(p.a3.mul(pi), low.sub(p.lam0_lo)));
    sum.sub(p.lam0).add(rest.add(error))
}

/// `F` at a point of the half revolution `m`, given by its differences from the starts of both lines:
/// longitude on the auxiliary sphere, ellipsoidal part of the longitude, and isometric latitude.
#[inline(always)]
fn from_both_starts<S: SimdF64>(p: &Pair<S>, m: S, omg: S, lam_ell: S, psi: S, n: S) -> S {
    let pi = S::splat(PI);
    let half_turns = n.fnmadd(S::splat(2.0), m);
    let mut sum = half_turns.mul(pi);
    let climb = p.tan.mul(psi);
    let mut low = half_turns
        .fma(S::splat(PI_LO), half_turns.fmsub(pi, sum))
        .sub(p.tan.fmsub(psi, climb))
        .sub(p.lam0_lo)
        .add(m.fma(p.a3.mul(pi), lam_ell));
    let terms = [omg, p.lam0.neg(), climb.neg()];
    let mut i = 0;
    while i < 3 {
        let (next, error) = two_sum(sum, terms[i]);
        low = low.add(error);
        sum = next;
        i += 1;
    }
    sum.add(low)
}

/// A place on a quarter turn: `z`, `exp(z)`, `sinh(z)`, `cosh(z)`, the value of `F` from the origin of
/// the cubic equation, and `cos(beta)^2`.
#[derive(Copy, Clone)]
struct Place<S> {
    z: S,
    e: S,
    s: S,
    c: S,
    u: S,
    b: S,
}

impl<S: SimdF64> Place<S> {
    #[inline(always)]
    fn either(mask: S::Mask, a: &Self, b: &Self) -> Self {
        Self {
            z: S::select(mask, a.z, b.z),
            e: S::select(mask, a.e, b.e),
            s: S::select(mask, a.s, b.s),
            c: S::select(mask, a.c, b.c),
            u: S::select(mask, a.u, b.u),
            b: S::select(mask, a.b, b.b),
        }
    }

    /// The place in the middle between two others. It is at least 1 away from the vertex, where a few
    /// terms of the series in `exp(-|z|)` suffice for an error below `3e-5`.
    #[inline(always)]
    fn between(q: &Pair<S>, a: &Self, b: &Self, iso: &[f64; 8]) -> Self {
        let (one, half, two) = (S::splat(1.0), S::splat(0.5), S::splat(2.0));
        let third = S::splat(1.0 / 3.0);
        let z = half.mul(a.z.add(b.z));
        let e = a.e.mul(b.e).sqrt();
        let inv = one.div(e);
        let (s, c) = (half.mul(e.sub(inv)), half.mul(e.add(inv)));

        // Isometric latitude on the sphere: ln(cosh(z)) - ln(1 + k^2 sinh(z)^2) / 2
        let small = e.min(inv);
        let x = small.mul(small);
        let log = x.mul(x.fma(x.fma(x.fma(S::splat(-0.25), third), half.neg()), one));
        let ks = q.k.mul(s);
        let y = ks.mul(ks);
        let near = z.abs().sub(S::splat(LN_2)).add(log);
        let psi = near.sub(half.mul(y).mul(half.fnmadd(y, one)));

        // Longitude on the sphere: atan(sinh(z)) + atan(k sinh(z))
        let seventh = S::splat(-1.0 / 7.0);
        let far = small.mul(x.fma(x.fma(x.fma(seventh, S::splat(0.2)), third.neg()), one));
        let slow = ks.mul(y.fma(S::splat(0.2).fmsub(y, third), one));
        let lam = two.fnmadd(far, S::splat(FRAC_PI_2)).copysign(z).add(slow);

        // Leading terms of the ellipsoid
        let ks2 = ks.mul(s);
        let sb = q.c0.mul(one.sub(ks2).div(one.add(ks2)));
        let sb2 = sb.mul(sb);
        let series = sb.mul(sb2.fma(S::splat(iso[1]), S::splat(iso[0])));
        let t = half.mul(q.t2).mul(s);
        let t2 = t.mul(t);
        let chi = two.mul(t).mul(t2.fma(
            t2.fma(S::splat(0.0796), S::splat(-0.2886)),
            S::splat(0.9952),
        ));
        let climb = q.tan.abs().mul(psi.sub(q.vertex_psi.sub(series)));
        Self {
            z,
            e,
            s,
            c,
            u: climb.sub(q.a3.fma(chi, lam)).add(q.offset_vertex),
            b: one.sub(sb2),
        }
    }
}

/// A piece of the geodesic without another crossing of the same sheet.
struct Piece<S: SimdF64> {
    /// Both ends. `special` marks a critical arc at the second one.
    first: Place<S>,
    second: Place<S>,
    special: S::Mask,
    /// `z` of the second end minus `z` of the first one.
    length: S,
    /// `F` of the crossing from the origin of the cubic equation.
    target: S,
}

/// Direction of a quarter turn in the reflected picture.
struct Quarter<S: SimdF64> {
    /// `1` if the quarter turn begins at its node, and `-1` if it ends there.
    dir: S,
    /// `1` on the quarter turns with a critical arc, or where it would be for steeper loxodromes.
    plus: S,
    /// Parity of the half revolution.
    parity: S,
    /// Between the node and the critical arc.
    inner: S::Mask,
}

/// The piece with the crossing on the sheet `n`.
///
/// A crossing lies between two of the special arcs of its quarter turn: vertex, critical arc, and
/// node. If the critical arc is close to the vertex, it ends the pieces on both of its sides, and the
/// other one reaches to the node beyond the vertex. Pieces longer than [`PIECE_MAX`] are halved.
#[inline(always)]
fn piece<S: SimdF64>(q: &Pair<S>, m: S, side: S, n: S, iso: &[f64; 8]) -> (Quarter<S>, Piece<S>) {
    let (zero, one, two) = (S::splat(0.0), S::splat(1.0), S::splat(2.0));
    let ahead = side.cmp_gt(zero);
    let dir = S::select(ahead, one, one.neg());
    let vertex = S::select(ahead, m, m.sub(one));
    let (parity, parity_v) = (sign_of_parity(m), sign_of_parity(vertex));
    let upward = one.copysign(q.tan);
    let plus = parity.mul(upward);
    let folded = plus.cmp_gt(zero);
    let double = q.variable.cmp_eq(two);
    let critical = S::mask_and(folded, double);
    let inner = S::mask_and(side.abs().cmp_lt(S::splat(1.5)), critical);

    let sign = parity_v.mul(upward).neg();
    let seen = sign.mul(from_special_arc(
        q,
        S::select(critical, m, vertex),
        S::select(critical, dir.mul(q.lam_c), q.lam_v),
        S::select(
            critical,
            dir.mul(parity).mul(q.psi_c),
            parity_v.mul(q.psi_v),
        ),
        n,
    ));
    let target = S::select(critical, seen.abs(), seen.add(q.offset_vertex));

    let close = S::mask_and(double, q.z_c.cmp_lt(S::splat(NEXT_TO_VERTEX)));
    let close = S::mask_andnot(close, inner);
    let beyond = S::mask_or(close, S::mask_not(folded));
    let there = S::select(beyond, one.neg(), one);
    let node = Place {
        z: there.mul(q.z_n),
        e: S::select(beyond, q.exp_v, q.exp_n),
        s: there.mul(q.node_s),
        c: q.exp_n.sub(q.node_s),
        u: S::select(beyond, q.offset_node, S::select(double, q.scale, zero)),
        b: one,
    };
    let start = Place {
        z: zero,
        e: one,
        s: zero,
        c: one,
        u: q.offset_vertex,
        b: q.s0.mul(q.s0),
    };
    let contact = Place {
        z: q.z_c,
        e: q.exp_c,
        s: q.critical_s,
        c: q.exp_c.sub(q.critical_s),
        u: zero,
        b: q.critical_b,
    };
    let mut special = S::mask_or(critical, close);
    let mut first = Place::either(S::mask_or(inner, close), &node, &start);
    let mut second = Place::either(special, &contact, &node);
    let mut length = second.z.sub(first.z);
    loop {
        let long = length.abs().cmp_gt(S::splat(PIECE_MAX));
        if !S::any_true(long) {
            break;
        }
        let middle = Place::between(q, &first, &second, iso);
        let past = target
            .sub(middle.u)
            .mul(second.u.sub(middle.u))
            .cmp_gt(zero);
        first = Place::either(S::mask_and(long, past), &middle, &first);
        let before = S::mask_andnot(long, past);
        second = Place::either(before, &middle, &second);
        special = S::mask_andnot(special, before);
        length = second.z.sub(first.z);
    }
    let quarter = Quarter {
        dir,
        plus,
        parity,
        inner,
    };
    let piece = Piece {
        first,
        second,
        special,
        length,
        target,
    };
    (quarter, piece)
}

/// The function `Y`, a root `t` of `t^3 / 3 - t = 2 g / 3` above and of `t^3 / 3 + t = 2 g / 3` below
/// triple contact. `g` is `F` divided by its value at the critical arc, both from the node.
struct Cubic<S: SimdF64> {
    monotone: S::Mask,
    with_root: S::Mask,
    /// `g = inv_scale F - origin`.
    inv_scale: S,
    origin: S,
    /// `F = factor (t^3 / 3 + shift t)`, plus `t` if `Y` is `F` itself.
    factor: S,
    shift: S,
    plain: S,
}

/// The number `(1 + s) / (1 - s) 2^e`, `s = num / den`, whose cube root gives the root of a cubic
/// equation. If there are three real roots, it is a power of `exp(3 i theta)`, `cos(3 theta) = g`.
struct CubeArgument<S: SimdF64> {
    num: S,
    den: S,
    exponent: S,
    three: S::Mask,
    first: S::Mask,
    second: S::Mask,
}

impl<S: SimdF64> Cubic<S> {
    #[inline(always)]
    fn of(q: &Pair<S>) -> Self {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let monotone = q.variable.cmp_eq(one);
        let double = q.variable.cmp_eq(S::splat(2.0));
        let with_root = S::mask_or(double, monotone);
        Self {
            monotone,
            with_root,
            inv_scale: q.inv_scale,
            origin: S::select(double, one, zero),
            factor: S::select(with_root, S::splat(1.5).mul(q.scale), zero),
            shift: S::select(double, one.neg(), one),
            plain: S::select(with_root, zero, one),
        }
    }

    #[inline(always)]
    fn argument(&self, u: S) -> CubeArgument<S> {
        let one = S::splat(1.0);
        let g = u.fmsub(self.inv_scale, self.origin);
        let g2 = g.mul(g);
        let root = S::select(self.monotone, g2.add(one), g2.sub(one).abs()).sqrt();
        let three = S::mask_andnot(g.cmp_le(one), self.monotone);
        let (exponent, m) = S::select(three, one, g.add(root)).ln_pos_split();
        // Turn the angle to one of at most pi / 4
        let size = g.abs();
        let first = root.cmp_gt(size);
        let (x, y) = (
            S::select(first, root, size),
            S::select(first, g, root.copysign(g.neg())),
        );
        CubeArgument {
            num: S::select(three, y, m.sub(one)),
            den: S::select(three, x, m).add(one),
            exponent,
            three,
            first,
            second: S::mask_andnot(g.cmp_gt(S::splat(0.0)), first),
        }
    }

    /// `Y` at the value `u` of `F` from the reciprocal of `den`, with a relative error of `1e-8`.
    /// `inner` selects the root between `-1` and `1`.
    #[inline(always)]
    fn root(&self, a: &CubeArgument<S>, inv_den: S, u: S, inner: S::Mask) -> S {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let s = a.num.mul(inv_den);
        let square = s.mul(s);
        let q = S::select(a.three, square.neg(), square);
        let q2 = q.mul(q);
        let even = one.add(q.mul(estrin6(q, q2, &CBRT_ROUGH_EVEN_COEFFS)));
        let odd = s.mul(estrin6(q, q2, &CBRT_ROUGH_ODD_COEFFS));

        // c - 1 / c or c + 1 / c, with the cube root c of the number
        let j = a.exponent.mul(S::splat(1.0 / 3.0)).round_ties_even();
        let i = j.fnmadd(S::splat(3.0), a.exponent);
        let (up, down) = (i.cmp_gt(S::splat(0.5)), i.cmp_lt(S::splat(-0.5)));
        let (c, ic) = (
            S::splat(1.259_921_049_894_873_2),
            S::splat(0.793_700_525_984_099_8),
        );
        let scale = S::select(up, c, S::select(down, ic, one)).mul(j.pow2i());
        let inv_scale = S::select(up, ic, S::select(down, c, one)).mul(j.neg().pow2i());
        let c = even.add(odd).mul(scale);
        let ic = even.sub(odd).mul(inv_scale);
        let single = S::select(self.monotone, c.sub(ic), c.add(ic));

        // 2 cos(theta) for the angle in the range of the piece
        const R3: f64 = 1.732_050_807_568_877_2;
        let side = S::select(inner, S::splat(-R3), S::splat(R3));
        let x = S::select(
            a.first,
            S::select(inner, zero, S::splat(R3)),
            S::select(a.second, S::select(inner, one.neg(), S::splat(2.0)), one),
        );
        let y = S::select(
            a.first,
            S::select(inner, S::splat(-2.0), one),
            S::select(S::mask_andnot(a.second, inner), zero, side),
        );
        let root = S::select(a.three, x.fma(even, y.mul(odd)), single);
        S::select(self.with_root, root, u)
    }
}

/// Polynomial of degree 5.
#[inline(always)]
fn estrin6<S: SimdF64>(x: S, x2: S, c: &[f64; 6]) -> S {
    let c01 = x.fma(S::splat(c[1]), S::splat(c[0]));
    let c23 = x.fma(S::splat(c[3]), S::splat(c[2]));
    let c45 = x.fma(S::splat(c[5]), S::splat(c[4]));
    x2.fma(x2.fma(c45, c23), c01)
}

/// Rates of longitude and isometric latitude in `z` on the auxiliary sphere: Taylor coefficients of
/// the numerators and of the denominator at one place, without the factors `1 + k` and `1 - k^2`.
struct Rates<S> {
    /// `1 + k sinh(z)^2`
    longitude: [S; 5],
    /// `sinh(z)`
    latitude: [S; 5],
    /// `cosh(z) (1 + k^2 sinh(z)^2) = (1 - k^2 / 4) cosh(z) + k^2 / 4 cosh(3 z)`
    denominator: [S; 5],
}

impl<S: SimdF64> Rates<S> {
    #[inline(always)]
    fn at(k: S, s: S, c: S) -> Self {
        let (one, half, three) = (S::splat(1.0), S::splat(0.5), S::splat(3.0));
        let (sixth, last) = (S::splat(1.0 / 6.0), S::splat(1.0 / 24.0));
        let k2 = S::splat(0.25).mul(k).mul(k);
        let s2 = s.mul(s);
        let four = S::splat(4.0).mul(s2);
        let (ks, kc) = (k.add(k).mul(s).mul(c), k.mul(S::splat(2.0).fma(s2, one)));
        let (c3, s3) = (k2.mul(c).mul(four.add(one)), k2.mul(s).mul(four.add(three)));
        let (c1, s1) = (k2.fnmadd(c, c), k2.fnmadd(s, s));
        Self {
            longitude: [
                k.fma(s2, one),
                ks,
                kc,
                S::splat(2.0 / 3.0).mul(ks),
                S::splat(1.0 / 3.0).mul(kc),
            ],
            latitude: [s, c, half.mul(s), sixth.mul(c), last.mul(s)],
            denominator: [
                c1.add(c3),
                three.fma(s3, s1),
                half.mul(S::splat(9.0).fma(c3, c1)),
                sixth.mul(S::splat(27.0).fma(s3, s1)),
                last.mul(S::splat(81.0).fma(c3, c1)),
            ],
        }
    }

    /// Quotient of a numerator and the denominator, whose first coefficient has the reciprocal `inv`.
    #[inline(always)]
    fn quotient(&self, n: &[S; 5], inv: S) -> [S; 5] {
        let d = &self.denominator;
        let g0 = n[0].mul(inv);
        let g1 = g0.fnmadd(d[1], n[1]).mul(inv);
        let g2 = g1.fnmadd(d[1], g0.fnmadd(d[2], n[2])).mul(inv);
        let g3 = g2.fnmadd(d[1], g1.fnmadd(d[2], g0.fnmadd(d[3], n[3])));
        let g3 = g3.mul(inv);
        let g4 = g2.fnmadd(d[2], g1.fnmadd(d[3], g0.fnmadd(d[4], n[4])));
        let g4 = g3.fnmadd(d[1], g4).mul(inv);
        [g0, g1, g2, g3, g4]
    }

    /// The same with one more coefficient, where `next` is the one of the numerator.
    #[inline(always)]
    fn long_quotient(&self, n: &[S; 5], next: S, inv: S) -> [S; 6] {
        let d = &self.denominator;
        let [g0, g1, g2, g3, g4] = self.quotient(n, inv);
        let d5 = S::splat(0.075).fnmadd(d[1], S::splat(0.5).mul(d[3]));
        let g5 = g2.fnmadd(d[3], g1.fnmadd(d[4], g0.fnmadd(d5, next)));
        let g5 = g4.fnmadd(d[1], g3.fnmadd(d[2], g5)).mul(inv);
        [g0, g1, g2, g3, g4, g5]
    }
}

/// `sqrt(1 - x)` for small `x`, with an error of `x^4 / 25`.
#[inline(always)]
fn root_rough<S: SimdF64>(x: S) -> S {
    let high = x.fma(S::splat(1.0 / 16.0), S::splat(0.125));
    x.fnmadd(x.fma(high, S::splat(0.5)), S::splat(1.0))
}

/// Five merged samples at one end of the unit interval, as seen from there: with `d = Y_0 - Y*` and
/// the Taylor coefficients `v` of `Y`, the coefficients of `x^4` and `x^3` in
/// `d^5 (1 - x)^(-5) / (Y(x) - Y*)`, and `d^5`.
#[inline(always)]
fn merged<S: SimdF64>(d: S, v: [S; 4]) -> (S, S, S) {
    let d2 = d.mul(d);
    let (b2, b3, b4) = (v[1].mul(d), v[2].mul(d2), v[3].mul(d2).mul(d));
    let c1 = v[0].neg();
    let c2 = v[0].fma(c1, b2).neg();
    let c3 = v[0].fma(c2, b2.fma(c1, b3)).neg();
    let c4 = v[0].fma(c3, b2.fma(c2, b3.fma(c1, b4))).neg();
    let (five, fifteen) = (S::splat(5.0), S::splat(15.0));
    let (many, most) = (S::splat(35.0), S::splat(70.0));
    let high = d.fma(d.fma(most, many.mul(c1)), fifteen.mul(c2));
    let high = d.fma(d.fma(high, five.mul(c3)), c4);
    let low = d.fma(d.fma(d.fma(many, fifteen.mul(c1)), five.mul(c2)), c3);
    (high, d.mul(low), d2.mul(d2).mul(d))
}

/// First use of the quotient of two sums, with five merged samples at each end of the piece. Returns
/// `exp(z)` for a place next to the crossing.
#[inline(always)]
fn from_ends<S: SimdF64>(q: &Pair<S>, p: &Piece<S>, inner: S::Mask, e2: f64) -> S {
    let (zero, one, two) = (S::splat(0.0), S::splat(1.0), S::splat(2.0));
    let half = S::splat(0.5);
    let (a, b, special, length) = (&p.first, &p.second, p.special, p.length);
    let cubic = Cubic::of(q);
    let (ta, tb, t) = (
        cubic.argument(a.u),
        cubic.argument(b.u),
        cubic.argument(p.target),
    );
    let (ra, rb) = (Rates::at(q.k, a.s, a.c), Rates::at(q.k, b.s, b.c));

    // One division for the roots and the rates
    let (d01, d23) = (ta.den.mul(tb.den), t.den.mul(ra.denominator[0]));
    let inv = one.div(d01.mul(d23).mul(rb.denominator[0]));
    let ib = d01.mul(d23).mul(inv);
    let rest = rb.denominator[0].mul(inv);
    let (i01, i23) = (rest.mul(d23), rest.mul(d01));
    let ya = cubic.root(&ta, i01.mul(tb.den), a.u, inner);
    let yb = cubic.root(&tb, i01.mul(ta.den), b.u, inner);
    let y = cubic.root(&t, i23.mul(ra.denominator[0]), p.target, inner);
    let ia = i23.mul(t.den);

    // Taylor coefficients of F, in units of the length of the piece. The factor w changes slowly
    let steep = q.tan.abs().mul(one.sub(q.k));
    let mut na = [zero; 5];
    let mut nb = [zero; 5];
    let mut i = 0;
    while i < 5 {
        na[i] = steep.fmsub(ra.latitude[i], ra.longitude[i]);
        nb[i] = steep.fmsub(rb.latitude[i], rb.longitude[i]);
        i += 1;
    }
    nb[0] = S::select(special, zero, nb[0]);
    let (ga, gb) = (ra.quotient(&na, ia), rb.quotient(&nb, ib));
    let e2 = S::splat(e2);
    let base = one.add(q.k).mul(length);
    let (wa, wb) = (
        base.mul(root_rough(e2.mul(a.b))),
        base.mul(root_rough(e2.mul(b.b))),
    );
    let square = length.mul(length);
    let (l1, l2) = (half.mul(length), S::splat(1.0 / 3.0).mul(square));
    let l3 = half.mul(l1).mul(square);
    let l4 = S::splat(0.2).mul(square).mul(square);
    let (fa1, fa2) = (wa.mul(ga[0]), wa.mul(l1).mul(ga[1]));
    let (fa3, fa4) = (wa.mul(l2).mul(ga[2]), wa.mul(l3).mul(ga[3]));
    let (fb1, fb2) = (wb.mul(gb[0]), wb.mul(l1).mul(gb[1]));
    let (fb3, fb4) = (wb.mul(l2).mul(gb[2]), wb.mul(l3).mul(gb[3]));
    let fb5 = wb.mul(l4).mul(gb[4]);

    // Taylor coefficients of Y, from those of the cubic polynomial. Its first one vanishes at a
    // critical arc, where the first one of Y is a square root
    let h = cubic.factor;
    let p3 = h.mul(S::splat(1.0 / 3.0));
    let (pa1, pa2) = (h.fma(ya.fma(ya, cubic.shift), cubic.plain), h.mul(ya));
    let (pb1, pb2) = (
        h.fma(yb.fma(yb, cubic.shift), cubic.plain),
        S::select(special, h, h.mul(yb)),
    );
    let contact = fb2
        .mul(cubic.inv_scale)
        .mul(S::splat(2.0 / 3.0))
        .max(zero)
        .sqrt();
    let contact = S::select(inner, contact, contact.neg());
    let db = S::select(special, two.mul(h).mul(contact), pb1);
    let inv = one.div(pa1.mul(db));
    let (ia, ib) = (db.mul(inv), pa1.mul(inv));

    let a1 = fa1.mul(ia);
    let a11 = a1.mul(a1);
    let a2 = pa2.fnmadd(a11, fa2).mul(ia);
    let a12 = a1.mul(a2);
    let a3 = two.mul(pa2).fnmadd(a12, fa3);
    let a3 = p3.mul(a1).fnmadd(a11, a3).mul(ia);
    let a4 = pa2.fnmadd(two.mul(a1).fma(a3, a2.mul(a2)), fa4);
    let a4 = h.mul(a1).fnmadd(a12, a4).mul(ia);

    let b1 = S::select(special, contact, fb1.mul(ib));
    let b11 = b1.mul(b1);
    let b2 = S::select(special, p3.mul(b1).fnmadd(b11, fb3), pb2.fnmadd(b11, fb2));
    let b2 = b2.mul(ib);
    let (b12, b22) = (b1.mul(b2), b2.mul(b2));
    let b3 = S::select(
        special,
        h.mul(b1).fnmadd(b12, pb2.fnmadd(b22, fb4)),
        p3.mul(b1).fnmadd(b11, two.mul(pb2).fnmadd(b12, fb3)),
    );
    let b3 = b3.mul(ib);
    let b13 = b1.mul(b3);
    let b4 = S::select(
        special,
        h.mul(b1)
            .fnmadd(b13.add(b22), two.mul(pb2).fnmadd(b2.mul(b3), fb5)),
        h.mul(b1).fnmadd(b12, pb2.fnmadd(two.fma(b13, b22), fb4)),
    );
    let b4 = b4.mul(ib);

    // Distances of the crossing from both ends
    let (da, na, wa) = merged(ya.sub(y), [a1, a2, a3, a4]);
    let (db, nb, wb) = merged(yb.sub(y), [b1.neg(), b2, b3.neg(), b4]);
    let inv = one.div(db.fmsub(wa, da.mul(wb)));
    let x = db.sub(nb).fmsub(wa, na.mul(wb)).mul(inv);
    let x1 = nb.fmsub(wa, da.sub(na).mul(wb)).mul(inv);

    // exp(z) from the closer end, as the fourth power of a polynomial
    let early = x.abs().cmp_lt(x1.abs());
    let v = S::select(early, x, x1.neg())
        .mul(length)
        .mul(S::splat(0.25));
    let high = v.fma(S::splat(1.0 / 120.0), S::splat(1.0 / 24.0));
    let high = v.fma(v.fma(high, S::splat(1.0 / 6.0)), half);
    let e = v.fma(v.fma(high, one), one);
    let e = e.mul(e);
    let e = S::select(early, a.e, b.e).mul(e.mul(e));
    S::select(e.is_finite(), e, b.e)
}

/// Sine and cosine of an angle, scaled to `ss^2 + cs^2 = 1`.
#[inline(always)]
fn normalized<S: SimdF64>([ss, cs]: [S; 2]) -> [S; 2] {
    let excess = S::splat(0.5).mul(cs.fma(cs, ss.fmsub(ss, S::splat(1.0))));
    [excess.fnmadd(ss, ss), excess.fnmadd(cs, cs)]
}

/// Latitude of a point of the geodesic, and its differences from the start of the loxodrome.
struct Latitude<S> {
    /// `cos(beta)`, `w = sqrt(1 - e^2 cos(beta)^2)`, and `1 / w`.
    cbet: S,
    w: S,
    inv_w: S,
    /// `w` times sine and cosine of the latitude, and of its difference from the start latitude.
    y: S,
    x: S,
    sine: S,
    cosine: S,
    /// Difference of the isometric latitudes.
    psi12: S,
}

impl<S: SimdF64> Latitude<S> {
    /// At the arc `(ss, cs)` from a node. `north` is `-1` on southward half revolutions.
    #[inline(always)]
    fn at(p: &Pair<S>, north: S, [ss, cs]: [S; 2], shape: &Shape) -> Self {
        let one = S::splat(1.0);
        let e2 = S::splat(shape.ell.e2);
        let (sbet, c0c) = (north.mul(p.c0).mul(ss), p.c0.mul(cs));
        let cb2 = c0c.fma(c0c, p.s0.mul(p.s0));
        let cbet = cb2.sqrt();
        let w = e2.fnmadd(cb2, one).sqrt();
        let (y, x) = (sbet, S::splat(shape.geod.f1).mul(cbet));
        // Difference of two products with a small relative error, and the rounding error of `y`
        let product = x.mul(p.y_r);
        let rest = north.mul(p.c0.fmsub(ss, north.mul(y)));
        let rest = rest.fma(p.x_r, x.fnmadd(p.y_r, product));
        let sine = y.fmsub(p.x_r, product).add(rest);
        let cosine = y.fma(p.y_r, x.mul(p.x_r));
        // The sine of this latitude minus that of the start, as in `sine_difference`, divided by both
        // cosines
        let sum = w.fma(p.x_r, x);
        let (d1, d2) = (p.x_r.mul(x), e2.mul(p.y_r).fnmadd(y, w));
        let opposite = y.mul(p.y_r).cmp_lt(S::splat(0.0));
        let above = S::select(opposite, w.fnmadd(p.y_r, y), sine.mul(sum));
        let below = S::select(opposite, d1, w.add(cosine).mul(d1));
        let sphere = above.div(below);
        let inv = one.div(w.mul(d2));
        let v = sphere.mul(d1).mul(w.mul(inv));
        let ev = e2.mul(v);
        Self {
            cbet,
            w,
            inv_w: d2.mul(inv),
            y,
            x,
            sine,
            cosine,
            psi12: asinh_fast(sphere).sub(ev.mul(atanh_ratio(ev.mul(v)))),
        }
    }
}

/// Taylor coefficients `1, ..., 6` of longitude or isometric latitude from its rate `factor g w`.
#[inline(always)]
fn integrated<S: SimdF64>(g: &[S; 6], w: &[S; 4], factor: S) -> [S; 6] {
    let c1 = w[0].mul(g[0]);
    let c2 = w[0].fma(g[1], w[1].mul(g[0]));
    let c3 = w[0].fma(g[2], w[1].fma(g[1], w[2].mul(g[0])));
    let c4 = w[2].fma(g[1], w[3].mul(g[0]));
    let c4 = w[0].fma(g[3], w[1].fma(g[2], c4));
    let c5 = w[2].fma(g[2], w[3].mul(g[1]));
    let c5 = w[0].fma(g[4], w[1].fma(g[3], c5));
    let c6 = w[0].fma(g[5], w[1].fma(g[4], w[2].mul(g[3])));
    [
        factor.mul(c1),
        factor.mul(S::splat(0.5)).mul(c2),
        factor.mul(S::splat(1.0 / 3.0)).mul(c3),
        factor.mul(S::splat(0.25)).mul(c4),
        factor.mul(S::splat(0.2)).mul(c5),
        factor.mul(S::splat(1.0 / 6.0)).mul(c6),
    ]
}

/// Second use of the quotient, with seven merged samples at one place: the step to the crossing from
/// the Taylor coefficients `f` of `F` and from the value `d` of `F` at the crossing, both from this
/// place.
#[inline(always)]
fn from_place<S: SimdF64>(f: [S; 6], d: S) -> S {
    let d2 = d.mul(d);
    let (d3, d4) = (d2.mul(d), d2.mul(d2));
    let (b2, b3, b4) = (f[1].mul(d), f[2].mul(d2), f[3].mul(d3));
    let (b5, b6) = (f[4].mul(d4), f[5].mul(d4.mul(d)));
    let a1 = f[0];
    let a2 = f[0].fma(a1, b2);
    let a3 = f[0].fma(a2, b2.fma(a1, b3));
    let a4 = f[0].fma(a3, b2.fma(a2, b3.fma(a1, b4)));
    let a5 = f[0].fma(a4, b2.fma(a3, b3.fma(a2, b4.fma(a1, b5))));
    let a6 = b3.fma(a3, b4.fma(a2, b5.fma(a1, b6)));
    let a6 = f[0].fma(a5, b2.fma(a4, a6));
    d.mul(a5).div(a6)
}

/// Position and both lengths of a crossing. `valid` marks the points that lie on both curves.
struct Hits<S: SimdF64> {
    lat: S,
    lon: S,
    s_g: S,
    s_r: S,
    valid: S::Mask,
}

/// The crossings on the sheets `n`, on the quarter turns that begin at the nodes of the half
/// revolutions `m` in the direction of `side`, and a mask of those whose accuracy is certain.
///
/// The quotient of two sums serves twice: first with samples that merge in the two ends of the
/// piece, where the curves are known in closed form, and then with samples that merge in the first
/// result. The curves are evaluated there once.
#[cfg_attr(not(debug_assertions), inline(always))]
fn solve<S: SimdF64>(q: &Pair<S>, m: S, side: S, n: S, shape: &Shape) -> (Hits<S>, S::Mask) {
    let (zero, one, two) = (S::splat(0.0), S::splat(1.0), S::splat(2.0));
    let half = S::splat(0.5);
    let (quarter, piece) = piece(q, m, side, n, shape.iso);
    let e = from_ends(q, &piece, quarter.inner, shape.ell.e2);
    let inv = one.div(e);
    let (s0, c0) = (half.mul(e.sub(inv)), half.mul(e.add(inv)));

    // Sine and cosine of the arcs from the vertex, `tan(chi / 2) = sqrt(k) sinh(z)`, and from the node
    let (dir, plus) = (quarter.dir, quarter.plus);
    let rates = Rates::at(q.k, s0, c0);
    let [u, d] = [rates.longitude[0], rates.denominator[0]];
    let inv = one.div(u.mul(d));
    let (iu, id) = (d.mul(inv), u.mul(inv));
    let (sx, cx) = (q.t2.mul(s0).mul(iu), two.sub(u).mul(iu));
    let [ss, cs] = normalized([dir.mul(cx), plus.mul(sx)]);

    // F of the crossing from this place. Longitude and latitude are taken as differences from the
    // starts of both lines, so that the rounding errors are proportional to the distances
    let ([sine, cosine], [sine_l, cosine_l]) = from_start(q, ss, cs);
    let (arc, omg) = atan2_rad_pair_simd(sine, cosine, sine_l, cosine_l);
    let arc = unwrap(arc, dir.mul(S::splat(FRAC_PI_4)).sub(q.start_x));
    let omg = unwrap(omg, arc);
    let c3 = [q.c3_1, q.c3_2, q.c3_3, q.c3_4, q.c3_5];
    let doubled = [two.mul(ss).mul(cs), two.mul(cs.sub(ss)).mul(cs.add(ss))];
    let b3 = clenshaw_sin2_simd(doubled[0], doubled[1], &c3);
    let lam_ell = q.a3.fmsub(q.start_x.add(arc).add(b3), q.start_ell);
    let north = q.north.mul(quarter.parity);
    let latitude = Latitude::at(q, north, [ss, cs], shape);
    let psi = q.north.mul(latitude.psi12);
    let sign = dir.mul(plus).neg();
    let change = sign.mul(from_both_starts(q, m, omg, lam_ell, psi, n));

    // Taylor coefficients in z of the factor w of the rates: w^2 = 1 - e^2 + (e c0 cos(chi))^2, and
    // chi' = 2 sqrt(k) cosh(z) / (1 + k sinh(z)^2)
    let rate = q.t2.mul(c0).mul(iu);
    let ic = id.mul(q.k.mul(q.k).fma(s0.mul(s0), one));
    let turn = rates.longitude[1].mul(iu);
    let bend = s0.fmsub(ic, turn);
    let twist = turn.fmsub(turn, two.mul(rates.longitude[2]).mul(iu));
    let twist = bend.fma(bend, ic.fma(ic, twist));
    let (s2, c2) = (two.mul(sx).mul(cx), cx.fmsub(cx, sx.mul(sx)));
    let small = S::splat(-shape.ell.e2).mul(q.c0).mul(q.c0).mul(rate);
    let part = half.mul(latitude.inv_w).mul(small);
    let w1 = part.mul(s2);
    let w2 = c2.fma(rate, half.mul(s2).mul(bend));
    let w2 = part.mul(w2).sub(half.mul(latitude.inv_w).mul(w1).mul(w1));
    let w3 = S::splat(2.0 / 3.0).mul(s2).mul(rate).mul(rate);
    let w3 = c2
        .mul(rate)
        .mul(bend)
        .add(S::splat(1.0 / 6.0).mul(s2).mul(twist))
        .sub(w3);
    let w = [latitude.w, w1, w2, part.mul(w3)];

    // Taylor coefficients of both coordinates, of F, and the step to the crossing
    let opk = one.add(q.k);
    let next_lon = S::splat(2.0 / 15.0).mul(rates.longitude[1]);
    let next_lat = S::splat(1.0 / 120.0).mul(c0);
    let g_lon = rates.long_quotient(&rates.longitude, next_lon, id);
    let g_lat = rates.long_quotient(&rates.latitude, next_lat, id);
    let lon = integrated(&g_lon, &w, opk);
    let lat = integrated(&g_lat, &w, opk.mul(one.sub(q.k)));
    let slope = q.tan.abs();
    let mut f = [zero; 6];
    let mut i = 0;
    while i < 6 {
        f[i] = slope.fmsub(lat[i], lon[i]);
        i += 1;
    }
    let step = from_place(f, change);
    // The step is certain if F changes little up to the crossing, compared with its rate, which must
    // have the sign of the piece, and with the distance to the critical values at the ends of the
    // piece. Without a critical arc these values are imaginary, and flat loxodromes have none
    let gap = change.abs();
    let rate = S::select(quarter.inner, f[0], f[0].neg());
    let here = piece.target.sub(change);
    let other = two.fmsub(q.scale, here);
    let here = here.abs();
    let here = S::select(quarter.inner, here.min(other), here);
    let here = S::select(q.variable.cmp_eq(one), here.max(q.scale), here);
    let clear = S::splat(CLEARANCE).mul(gap).cmp_le(here);
    let clear = S::mask_or(clear, q.variable.cmp_eq(zero));
    let sure = S::mask_and(gap.cmp_le(S::splat(STEP_MAX).mul(rate)), clear);

    // The crossing: the arc by its difference, sine and cosine by a rotation
    let sixth = S::splat(1.0 / 6.0);
    let high = step.fma(c0.mul(S::splat(1.0 / 120.0)), s0.mul(S::splat(1.0 / 24.0)));
    let high = step.fma(step.fma(high, c0.mul(sixth)), s0.mul(half));
    let ds = step.mul(step.fma(high, c0));
    let between = q.k.fma(s0.mul(s0.add(ds)), one);
    let t = sign.mul(half).mul(q.t2).mul(ds).div(between);
    let t2 = t.mul(t);
    let sine = two.mul(t).mul(t2.fma(t2.sub(one), one));
    let [ss, cs] = normalized([
        t.fnmadd(ss, cs).fma(sine, ss),
        t.fma(cs, ss).fnmadd(sine, cs),
    ]);
    let series = t2.fma(S::splat(0.2), S::splat(-1.0 / 3.0));
    let arc = two.mul(t).fma(t2.fma(series, one), arc);
    let high = step.fma(step.fma(lon[4], lon[3]), lon[2]);
    let dlon = step.mul(step.fma(step.fma(high, lon[1]), lon[0]));
    let rest = m.fma(q.a3.mul(S::splat(PI)), lam_ell).add(sign.mul(dlon));
    let dlam_g = two_sum(omg, rest);
    let hits = position(q, m, n, north, [ss, cs], arc, dlam_g, shape);
    (hits, sure)
}

/// Differences of the rectifying and of the isometric latitude between two latitudes, without
/// cancellation. The latitudes are given by sine and cosine, and their difference by sine, cosine,
/// and its value.
#[inline(always)]
fn latitude_differences<S: SimdF64>(
    ell: &EllipsoidParams,
    [y1, x1]: [S; 2],
    [y2, x2]: [S; 2],
    [sd, cd, phi12]: [S; 3],
) -> (S, S) {
    let one = S::splat(1.0);
    let e2 = S::splat(ell.e2);
    let dy = sine_difference([y1, x1], [y2, x2], [sd, cd]);
    let v = dy.div(e2.mul(y1).fnmadd(y2, one));
    let ev = e2.mul(v);
    let psi12 = asinh_fast(dy.div(x1.mul(x2))).sub(ev.mul(atanh_ratio(ev.mul(v))));
    (rectifying_difference(ell, [y1, x1], [y2, x2], phi12), psi12)
}

/// Difference of the rectifying latitudes alone (see [`latitude_differences`]).
#[inline(always)]
fn rectifying_difference<S: SimdF64>(
    ell: &EllipsoidParams,
    [y1, x1]: [S; 2],
    [y2, x2]: [S; 2],
    phi12: S,
) -> S {
    let two = S::splat(2.0);
    let d2 = phi12.mul(phi12);
    let dsinc = dsinc_from_cs_simd(y1, x1, y2, x2, phi12, d2);
    let x_bar = x1.sub(y1).mul(x1.add(y1)).add(x2.sub(y2).mul(x2.add(y2)));
    let dx = S::splat(-4.0).mul(y1.fma(x2, x1.mul(y2))).mul(dsinc);
    let dz = two.mul(x1.fmsub(x2, y1.mul(y2))).mul(dsinc);
    let z_bar = x1.mul(y1).add(x2.mul(y2));
    let d2q_dx = S::splat(0.25).mul(d2).mul(dx);
    phi12.fma(
        dclenshaw_eval6_simd(ell.c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz),
        phi12,
    )
}

/// Sine and cosine of the arc from the start of the geodesic to the arc `(ss, cs)` from its node,
/// and the products of which the longitude difference on the auxiliary sphere is the angle.
#[inline(always)]
fn from_start<S: SimdF64>(p: &Pair<S>, ss: S, cs: S) -> ([S; 2], [S; 2]) {
    // Difference of two products with a small relative error
    let product = cs.mul(p.start_s);
    let error = cs.fnmadd(p.start_s, product);
    let sine = ss.fmsub(p.start_c, product).add(error);
    let both = ss.mul(p.start_s);
    let cosine = cs.fma(p.start_c, both);
    (
        [sine, cosine],
        [p.s0.mul(sine), cs.fma(p.start_c, p.s0.mul(p.s0).mul(both))],
    )
}

/// The angle `angle` plus the multiple of `2 pi` that brings it next to `about`.
#[inline(always)]
fn unwrap<S: SimdF64>(angle: S, about: S) -> S {
    let turns = about.sub(angle).mul(S::splat(1.0 / TAU)).round_ties_even();
    turns.fma(S::splat(TAU), angle)
}

/// Position and both lengths of the crossings.
///
/// `(ss, cs)` are sine and cosine of the arc from the node of the half revolution `m`, and `north` is
/// `-1` on southward half revolutions. `arc` and `dlam_g` are arc and longitude from the start of the
/// geodesic without the half revolutions, and `dlam_lo` is the part of the longitude below its last
/// digit.
///
/// The latitude is computed anew here, so the distance of the point from the loxodrome shows the
/// rounding errors of two independent evaluations. Half of this distance is taken off, which leaves
/// the mean of both.
#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
fn position<S: SimdF64>(
    p: &Pair<S>,
    m: S,
    n: S,
    north: S,
    [ssig, csig]: [S; 2],
    arc: S,
    (dlam_g, dlam_lo): (S, S),
    shape: &Shape,
) -> Hits<S> {
    let ell = shape.ell;
    let (zero, one, two) = (S::splat(0.0), S::splat(1.0), S::splat(2.0));
    let (pi, pi_lo) = (S::splat(PI), S::splat(PI_LO));
    let c1 = [p.c1_1, p.c1_2, p.c1_3, p.c1_4, p.c1_5, p.c1_6];
    let (s_r, c_r) = (p.s_r, p.c_r);

    // Longitude and latitude, as differences from the start of the loxodrome
    let half_turns = two.fnmadd(n, m);
    let turn = half_turns.mul(pi);
    let turn_lo = half_turns.fma(pi_lo, half_turns.fmsub(pi, turn));
    let (near, error) = two_sum(dlam_g, p.lam0.neg());
    let (sum, low) = two_sum(turn, near);
    let low = low.add(error).add(turn_lo.sub(p.lam0_lo).add(dlam_lo));
    let to = Latitude::at(p, north, [ssig, csig], shape);
    let psi12 = to.psi12;

    // Distance from the loxodrome on the Mercator map, and its rate along the geodesic
    let east = p.east.mul(c_r);
    let climb = s_r.mul(psi12);
    let miss = east
        .fmsub(sum, climb)
        .add(east.fmsub(low, s_r.fmsub(psi12, climb)));
    let along = north.mul(p.c0).mul(csig);
    let rate = east.fmsub(p.s0, s_r.mul(along));
    // The part of it that the correction takes off, unless the curves are almost tangent
    let part = S::select(
        S::splat(4.0).mul(miss.abs()).cmp_lt(rate.mul(rate)),
        S::splat(-0.5).mul(miss).div(rate),
        zero,
    );

    // Length of the geodesic
    let s2 = two.mul(ssig).mul(csig);
    let ar = two.mul(csig.sub(ssig)).mul(csig.add(ssig));
    let b1 = clenshaw_sin2_simd(s2, ar, &c1);
    let turns = m.mul(pi);
    let r_par = S::splat(ell.a).mul(to.cbet);
    let (length, rest) = two_sum(turns, arc);
    let rest = rest.add(m.fma(pi_lo, m.fmsub(pi, turns)));
    let rest = p.a1.mul(rest.add(b1.sub(p.b11)));
    let s_g = p.a1.fma(length, r_par.fma(to.cbet.mul(part), rest));

    // Length of the loxodrome, by the better conditioned of two expressions: from the latitudes, or
    // from the longitudes and the mean radius `rq mu12 / psi12` of the parallels between them
    let phi12 = atan2_rad_simd(to.sine, to.cosine);
    let there = [to.y.mul(to.inv_w), to.x.mul(to.inv_w)];
    let mu12 = rectifying_difference(ell, [p.y_r, p.x_r], there, phi12);
    let radius = S::splat(ell.rq);
    let meridian = radius.mul(mu12);
    let close = S::mask_or(phi12.abs().cmp_lt(S::splat(1e-12)), psi12.cmp_eq(zero));
    let limit = two.mul(r_par).mul(s_r.mul(s_r));
    let latitude = S::select(
        close,
        c_r.abs().sub(s_r.abs()),
        limit.fnmadd(psi12.abs(), meridian.abs()),
    );
    let latitude = S::mask_or(latitude.cmp_ge(zero), s_r.cmp_eq(zero));

    // Numerator and denominator with their rounding errors, so that the quotient has only one
    let meridian_lo = radius.fmsub(mu12, meridian);
    let factor = S::select(close, r_par, meridian);
    let factor_lo = S::select(close, zero, meridian_lo);
    let (gain, gain_lo) = (p.east.mul(sum), p.east.mul(low));
    let above = factor.mul(gain);
    let above_lo = factor
        .fmsub(gain, above)
        .add(factor.fma(gain_lo, factor_lo.mul(gain)));
    let den = S::select(close, one, psi12);
    let below = den.mul(s_r);
    let below_lo = S::select(latitude, zero, den.fmsub(s_r, below));
    let below = S::select(latitude, c_r, below);
    let above = S::select(latitude, meridian, above);
    let above_lo = S::select(latitude, meridian_lo, above_lo);
    let change = p.east.mul(p.s0).mul(den);
    let change = r_par.mul(part).mul(S::select(latitude, along, change));
    let inv = one.div(below);
    let quotient = above.mul(inv);
    let rest = quotient
        .fnmadd(below, above)
        .add(quotient.fnmadd(below_lo, above_lo.add(change)));
    let s_rhumb = rest.fma(inv, quotient);

    // Longitude in degrees, with one rounding
    let per_radian = S::splat(RAD2DEG);
    let odd = m.sub(two.mul(m.mul(S::splat(0.5)).round_ties_even())).abs();
    let degrees = dlam_g.mul(per_radian);
    let rest = p.s0.fma(part, dlam_lo).mul(per_radian);
    let rest = dlam_g
        .fma(S::splat(RAD2DEG_LO), dlam_g.fmsub(per_radian, degrees))
        .add(rest);
    let lon = longitude_from(
        p.lon1,
        [p.east.mul(degrees), p.east.mul(rest)],
        S::splat(180.0).mul(odd),
    );
    // Latitude: `d phi = (1 - f) cos(beta) / w^3 d psi`
    let turned = along.mul(part).mul(to.x);
    let turned = turned.mul(to.inv_w).mul(to.inv_w.mul(to.inv_w));
    let lat = atan2d_lat_turned_simd(to.y, to.x, turned);

    let (s_g, s_r) = (s_g.add(zero), s_rhumb.add(zero));
    let limit = S::splat(super::rhumb_geodesic::INTERSECT_RESIDUAL_MAX_M)
        .max(S::splat(super::rhumb_geodesic::SCALE_RESIDUAL_FACTOR).mul(s_g.abs().add(s_r.abs())));
    let valid = S::mask_and(
        miss.abs().mul(r_par).cmp_le(limit),
        S::mask_and(lat.is_finite(), lon.is_finite()),
    );
    Hits {
        lat,
        lon,
        s_g,
        s_r,
        valid,
    }
}

/// `lon1 + turn + (angle + low)` from -180 to 180, with one rounding. `turn` is 0 or 180.
#[inline(always)]
fn longitude_from<S: SimdF64>(lon1: S, [angle, low]: [S; 2], turn: S) -> S {
    let full = S::splat(360.0);
    let part = |x: S| {
        x.mul(S::splat(1.0 / 360.0))
            .round_ties_even()
            .fnmadd(full, x)
    };
    let (sum, error) = two_sum(part(lon1), part(angle));
    let (sum, error2) = two_sum(sum, turn);
    let lon = part(sum).add(error.add(error2).add(low));
    let half = S::splat(180.0);
    let lon = S::select(lon.cmp_ge(half), lon.sub(full), lon);
    let lon = S::select(lon.cmp_lt(half.neg()), lon.add(full), lon);
    S::select(lon.cmp_ge(half), half.neg(), lon).add(S::splat(0.0))
}

// ---------------------------------------------------------------------------
// Blocks of pairs
// ---------------------------------------------------------------------------

/// Which crossing of a pair is kept.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Goal {
    /// The one with the smallest `|s_geod| + |s_rhumb|`.
    Closest,
    /// The one with the smallest `s_geod` at or beyond `s_geod_min`.
    Ahead,
    /// The one with the smallest `s_geod` on both segments.
    OnSegments,
}

/// Up to `N` pairs of lines and the memory for the search of their crossings. `N` is a
/// multiple of eight and at most 64, or one for a single pair.
pub(super) struct Block<const N: usize> {
    /// Lanes of the vector registers.
    lanes: usize,
    /// `lat_g`, `lon_g`, `azi_g`, `lat_r`, `lon_r`, `azi_r`, and `s_geod_min` of forward queries, or
    /// the end points of two segments.
    input: Columns<8, N>,
    pairs: Columns<FIELDS, N>,
    table: Table<N>,
    /// Half revolution, side, and sheet of the first crossing.
    first: Columns<3, N>,
    /// Smallest cost so far, rounding error of the costs of the special arcs, and cost up to which
    /// the search is complete.
    best: [f64; N],
    slack: [f64; N],
    limit: [f64; N],
    /// Segments: sine and cosine of the bearings of the geodesic and of the loxodrome, longitude
    /// difference (rad) of the loxodrome, and both lengths.
    ends: Columns<7, N>,
    goal: Goal,
    /// Agreement (m) of the two solvers for a crossing that lies closer than this in front of
    /// `s_geod_min`, and otherwise infinity.
    unsure: [f64; N],
    /// All crossings on both segments of a single pair.
    all: SegmentIntersections,
    /// `lat`, `lon`, `s_geod`, `s_rhumb`
    out: Columns<4, N>,
    /// Pairs with a crossing whose accuracy is not certain.
    doubtful: u64,
}

/// Lanes of the active instruction set.
struct LaneCount;

impl SimdKernel for LaneCount {
    type Output = usize;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> usize {
        S::LANES
    }
}

/// Setup and candidates of the pairs from `at` on.
struct SetupKernel<'a, const N: usize> {
    block: &'a mut Block<N>,
    at: usize,
    shape: Shape<'a>,
}

impl<const N: usize> SimdKernel for SetupKernel<'_, N> {
    /// Pairs that are left to the scalar solver, and pairs without a first crossing.
    type Output = [u32; 2];

    #[inline(always)]
    fn run<S: SimdF64>(self) -> [u32; 2] {
        let (block, at) = (self.block, self.at);
        let infinity = S::splat(f64::INFINITY);
        let mut input = [S::splat(0.0); 6];
        let mut i = 0;
        while i < 6 {
            input[i] = S::load_unaligned(&block.input[i][at..]);
            i += 1;
        }
        let (lines, usable) = lines(&input);
        let (pair, search, general) = setup(&lines, &self.shape);
        let general = S::mask_and(general, usable);
        let table = &mut block.table;
        let (contact, limit) = candidates(&pair, &search, table, at);
        let slack = S::splat(1e-15).mul(S::splat(self.shape.ell.a).add(search.m_per_mu));
        limit.sub(slack).store_unaligned(&mut block.limit[at..]);
        slack.store_unaligned(&mut block.slack[at..]);
        infinity.store_unaligned(&mut block.best[at..]);
        pair.store(&mut block.pairs, at);

        // Candidate with the smallest lower bound
        let (mut bound, mut n, mut side, mut m) =
            (infinity, S::splat(0.0), S::splat(1.0), S::splat(0.0));
        let mut chosen = S::splat(-1.0);
        let mut i = INNER.start;
        while i < INNER.end {
            let b = S::load_unaligned(&table.bound[i][at..]);
            let less = b.cmp_lt(bound);
            bound = S::select(less, b, bound);
            n = S::select(less, S::load_unaligned(&table.sheet[i][at..]), n);
            side = S::select(less, S::load_unaligned(&table.side[i][at..]), side);
            m = S::select(less, S::splat(turn_of(i)), m);
            chosen = S::select(less, S::splat(i as f64), chosen);
            i += 1;
        }
        m.store_unaligned(&mut block.first[0][at..]);
        side.store_unaligned(&mut block.first[1][at..]);
        n.store_unaligned(&mut block.first[2][at..]);
        // It is done after the first step
        let mut i = INNER.start;
        while i < INNER.end {
            let b = S::load_unaligned(&table.bound[i][at..]);
            let done = chosen.cmp_eq(S::splat(i as f64));
            S::select(done, infinity, b).store_unaligned(&mut table.bound[i][at..]);
            i += 1;
        }
        [
            S::bitmask(S::mask_or(S::mask_not(general), contact)),
            S::bitmask(bound.cmp_eq(infinity)),
        ]
    }
}

/// Setup of the pairs from `at` on, and their first crossings at or beyond `s_geod_min`.
struct ForwardKernel<'a, const N: usize> {
    block: &'a mut Block<N>,
    at: usize,
    shape: Shape<'a>,
    /// Half revolution, side, and sheet of the crossings next to `s_geod_min`, and the pairs for which
    /// this is close to a critical arc, a vertex, or a node.
    start: &'a mut Columns<3, 8>,
    close: &'a mut [u32; 3],
}

impl<const N: usize> SimdKernel for ForwardKernel<'_, N> {
    /// Pairs that are left to the scalar solver, and pairs with a crossing next to `s_geod_min`.
    type Output = [u32; 2];

    #[inline(always)]
    fn run<S: SimdF64>(self) -> [u32; 2] {
        let (block, at) = (self.block, self.at);
        let mut input = [S::splat(0.0); 6];
        let mut i = 0;
        while i < 6 {
            input[i] = S::load_unaligned(&block.input[i][at..]);
            i += 1;
        }
        let (lines, usable) = lines(&input);
        let (pair, search, general) = setup(&lines, &self.shape);
        let general = S::mask_and(general, usable);
        let from = S::load_unaligned(&block.input[6][at..])
            .sub(S::splat(super::rhumb_geodesic::NEXT_BOUND_TOL_M));
        let ahead = first_ahead(&pair, &search, from, &self.shape);
        let mut i = 0;
        while i < 3 {
            ahead.first[i].store_unaligned(&mut block.first[i][at..]);
            ahead.start[i].store_unaligned(&mut self.start[i]);
            self.close[i] = S::bitmask(ahead.close[i]);
            i += 1;
        }
        pair.store(&mut block.pairs, at);
        S::splat(f64::INFINITY).store_unaligned(&mut block.best[at..]);
        [
            S::bitmask(S::mask_not(S::mask_and(general, ahead.sure))),
            S::bitmask(ahead.near),
        ]
    }
}

/// Pairs of segments that may meet according to their longitudes.
///
/// Both curves have monotone longitudes. The conditions on the geodesic keep it at least 97 m away
/// from the poles, where the margin of 0.06 degrees still measures 10 cm and exceeds all tolerances.
struct LongitudeKernel<'a, const N: usize> {
    input: &'a Columns<8, N>,
    at: usize,
}

impl<const N: usize> SimdKernel for LongitudeKernel<'_, N> {
    type Output = u32;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> u32 {
        let half = S::splat(0.5);
        let mut lat = [half; 4];
        let mut lon = [half; 4];
        let mut apart = half.cmp_gt(S::splat(0.0));
        let mut i = 0;
        while i < 4 {
            lat[i] = S::load_unaligned(&self.input[2 * i][self.at..]).abs();
            let degrees = S::load_unaligned(&self.input[2 * i + 1][self.at..]);
            apart = S::mask_and(apart, degrees.abs().cmp_lt(S::splat(1e6)));
            lon[i] = wrap180_fast_simd(degrees);
            i += 1;
        }
        let (d_g, d_r) = (
            ang_diff_wrapped_simd(lon[0], lon[1]).0,
            ang_diff_wrapped_simd(lon[2], lon[3]).0,
        );
        // Distance of the middles of both ranges on the circle
        let starts = ang_diff_wrapped_simd(lon[0], lon[2]).0;
        let middles = half.fma(d_r.sub(d_g), starts).abs();
        let middles = middles.min(S::splat(360.0).sub(middles));
        let (w_g, w_r) = (d_g.abs(), d_r.abs());
        let reach = half.fma(w_g.add(w_r), S::splat(0.06));
        apart = S::mask_and(apart, middles.cmp_gt(reach));
        apart = S::mask_and(apart, lat[0].max(lat[1]).cmp_le(S::splat(89.9)));
        apart = S::mask_and(apart, lat[2].max(lat[3]).cmp_lt(S::splat(90.0)));
        apart = S::mask_and(apart, w_g.cmp_le(S::splat(179.0)));
        apart = S::mask_and(apart, w_r.cmp_lt(S::splat(180.0)));
        S::bitmask(S::mask_not(apart))
    }
}

/// Bearings and lengths of the pairs of segments from `at` on.
struct EndsKernel<'a, const N: usize> {
    block: &'a mut Block<N>,
    at: usize,
    shape: Shape<'a>,
}

impl<const N: usize> SimdKernel for EndsKernel<'_, N> {
    /// Pairs that are left to the scalar solver.
    type Output = u32;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> u32 {
        let (block, at) = (self.block, self.at);
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let mut input = [zero; 8];
        let mut i = 0;
        while i < 8 {
            input[i] = S::load_unaligned(&block.input[i][at..]);
            i += 1;
        }
        let [lat_g, lon_g, lat_g2, lon_g2, lat_r, lon_r, lat_r2, lon_r2] = input;

        // The geodesic: inverse problem
        let (sa_g, ca_g, len_g, solved) = match self.shape.inverse {
            Inverse::Samples(series) => inverse_samples_simd(lat_g, lon_g, lat_g2, lon_g2, series),
            Inverse::Newton(params) => inverse_lanes_simd::<S, ELL_CUSTOM, MODE_START>(
                lat_g, lon_g, lat_g2, lon_g2, params,
            ),
        };

        // The loxodrome: bearing from the differences of longitude and isometric latitude
        let (y1, x1) = sincosd_lat_simd(lat_r);
        let (y2, x2) = sincosd_lat_simd(lat_r2);
        let sd = y2.fmsub(x1, x2.mul(y1));
        let cd = y2.fma(y1, x2.mul(x1));
        let phi12 = atan2_rad_simd(sd, cd);
        let (mu12, psi12) =
            latitude_differences(self.shape.ell, [y1, x1], [y2, x2], [sd, cd, phi12]);
        let (lon_g, lon_g2) = (wrap180_fast_simd(lon_g), wrap180_fast_simd(lon_g2));
        let (lon_r, lon_r2) = (wrap180_fast_simd(lon_r), wrap180_fast_simd(lon_r2));
        let (d, d_lo) = ang_diff_wrapped_simd(lon_r, lon_r2);
        let d2r = S::splat(DEG2RAD);
        let span = d.fma(d2r, d_lo.mul(d2r));
        let inv = one.div(span.fma(span, psi12.mul(psi12)).sqrt());
        let (sa_r, ca_r) = (span.mul(inv), psi12.mul(inv));
        let len_r = S::splat(self.shape.ell.rq).mul(mu12.div(ca_r).abs());

        let ends = &mut block.ends;
        sa_g.store_unaligned(&mut ends[0][at..]);
        ca_g.store_unaligned(&mut ends[1][at..]);
        sa_r.store_unaligned(&mut ends[2][at..]);
        ca_r.store_unaligned(&mut ends[3][at..]);
        span.store_unaligned(&mut ends[4][at..]);
        len_g.store_unaligned(&mut ends[5][at..]);
        len_r.store_unaligned(&mut ends[6][at..]);

        // Parallels, loxodromes over half a turn, whose direction depends on the given longitudes,
        // and end points that both segments share
        let mut whole = S::mask_and(solved, phi12.abs().cmp_gt(S::splat(1e-9)));
        whole = S::mask_and(whole, lat_r2.abs().cmp_lt(S::splat(90.0)));
        whole = S::mask_and(whole, d.abs().cmp_lt(S::splat(180.0)));
        let same_lon = [
            ang_diff_wrapped_simd(lon_g, lon_r).0.cmp_eq(zero),
            ang_diff_wrapped_simd(lon_g, lon_r2).0.cmp_eq(zero),
            ang_diff_wrapped_simd(lon_g2, lon_r).0.cmp_eq(zero),
            ang_diff_wrapped_simd(lon_g2, lon_r2).0.cmp_eq(zero),
        ];
        let same_lat = [
            lat_g.cmp_eq(lat_r),
            lat_g.cmp_eq(lat_r2),
            lat_g2.cmp_eq(lat_r),
            lat_g2.cmp_eq(lat_r2),
        ];
        let mut i = 0;
        while i < 4 {
            whole = S::mask_andnot(whole, S::mask_and(same_lon[i], same_lat[i]));
            i += 1;
        }
        S::bitmask(S::mask_not(whole))
    }
}

/// Setup of the pairs of segments from `at` on, and the sheets that can cross them.
struct SegmentKernel<'a, const N: usize> {
    block: &'a mut Block<N>,
    at: usize,
    shape: Shape<'a>,
    /// Pairs with a crossing on each piece.
    crossed: &'a mut [u32; SEGMENT_PIECES],
}

impl<const N: usize> SimdKernel for SegmentKernel<'_, N> {
    /// Pairs that are left to the scalar solver.
    type Output = u32;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> u32 {
        let (block, at) = (self.block, self.at);
        let (input, ends) = (&block.input, &block.ends);
        let lines = Lines {
            lat_g: S::load_unaligned(&input[0][at..]),
            lon_g: S::load_unaligned(&input[1][at..]),
            sa_g: S::load_unaligned(&ends[0][at..]),
            ca_g: S::load_unaligned(&ends[1][at..]),
            lat_r: S::load_unaligned(&input[4][at..]),
            lon_r: S::load_unaligned(&input[5][at..]),
            sa_r: S::load_unaligned(&ends[2][at..]),
            ca_r: S::load_unaligned(&ends[3][at..]),
        };
        let (span, len_g) = (
            S::load_unaligned(&ends[4][at..]),
            S::load_unaligned(&ends[5][at..]),
        );
        let (pair, search, general) = setup(&lines, &self.shape);
        let (crossed, sheets, m_lo, undecided) =
            sheets_of_segment(&pair, &search, len_g, span, &self.shape);
        let mut i = 0;
        while i < SEGMENT_PIECES {
            self.crossed[i] = S::bitmask(crossed[i]);
            sheets[i].store_unaligned(&mut block.table.sheet[i][at..]);
            i += 1;
        }
        m_lo.store_unaligned(&mut block.first[0][at..]);
        pair.store(&mut block.pairs, at);
        S::splat(f64::INFINITY).store_unaligned(&mut block.best[at..]);
        S::bitmask(S::mask_or(undecided, S::mask_not(general)))
    }
}

/// Crossings of the pairs from `at` on, given by half revolution, side, and sheet.
struct SolveKernel<'a, const N: usize> {
    pairs: &'a Columns<FIELDS, N>,
    request: &'a Columns<3, N>,
    at: usize,
    shape: Shape<'a>,
    /// `lat`, `lon`, `s_geod`, `s_rhumb`
    out: &'a mut Columns<4, 8>,
}

impl<const N: usize> SimdKernel for SolveKernel<'_, N> {
    /// Lanes with a valid crossing, and lanes whose accuracy is certain.
    type Output = [u32; 2];

    #[inline(always)]
    fn run<S: SimdF64>(self) -> [u32; 2] {
        let (hits, sure) = solve(
            &Pair::load(self.pairs, self.at),
            S::load_unaligned(&self.request[0][self.at..]),
            S::load_unaligned(&self.request[1][self.at..]),
            S::load_unaligned(&self.request[2][self.at..]),
            &self.shape,
        );
        hits.lat.store_unaligned(&mut self.out[0]);
        hits.lon.store_unaligned(&mut self.out[1]);
        hits.s_g.store_unaligned(&mut self.out[2]);
        hits.s_r.store_unaligned(&mut self.out[3]);
        [S::bitmask(hits.valid), S::bitmask(sure)]
    }
}

/// Pieces with a candidate that can be cheaper than the best crossing so far.
struct ScanKernel<'a, const N: usize> {
    block: &'a Block<N>,
    at: usize,
    cheaper: &'a mut [u32; PIECES],
}

impl<const N: usize> SimdKernel for ScanKernel<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let at = self.at;
        let limit = S::load_unaligned(&self.block.best[at..])
            .add(S::load_unaligned(&self.block.slack[at..]));
        let mut i = 0;
        while i < PIECES {
            let bound = S::load_unaligned(&self.block.table.bound[i][at..]);
            self.cheaper[i] = S::bitmask(bound.cmp_lt(limit));
            i += 1;
        }
    }
}

/// Half revolution that contains a piece.
#[inline(always)]
fn turn_of(piece: usize) -> f64 {
    // The half revolution in the middle has six pieces, all others have five
    HALF_TURNS[(piece - (piece >= INNER.start + 10) as usize) / 5]
}

/// Crossings that wait until all lanes are full: pair, half revolution, side, and sheet.
struct Queue {
    list: [(usize, [f64; 3]); 8],
    len: usize,
}

impl Queue {
    const EMPTY: Self = Self {
        list: [(0, [0.0; 3]); 8],
        len: 0,
    };
}

/// Indices of the set bits.
#[inline]
fn ones(mut bits: u64) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        let i = bits.trailing_zeros() as usize;
        bits &= bits.wrapping_sub(1);
        (i < 64).then_some(i)
    })
}

impl<const N: usize> Block<N> {
    pub fn new() -> Self {
        Self {
            lanes: Self::dispatch(LaneCount),
            input: [[0.0; N]; 8],
            pairs: [[0.0; N]; FIELDS],
            table: Table {
                bound: [[0.0; N]; PIECES],
                sheet: [[0.0; N]; PIECES],
                side: [[0.0; N]; PIECES],
            },
            first: [[0.0; N]; 3],
            best: [0.0; N],
            slack: [0.0; N],
            limit: [0.0; N],
            ends: [[0.0; N]; 7],
            goal: Goal::Closest,
            unsure: [f64::INFINITY; N],
            all: SegmentIntersections::EMPTY,
            out: [[0.0; N]; 4],
            doubtful: 0,
        }
    }

    /// Runs a kernel on `self.lanes` pairs.
    #[inline]
    fn dispatch<K: SimdKernel>(kernel: K) -> K::Output {
        if N == 1 {
            dispatch_single(kernel)
        } else {
            dispatch(kernel)
        }
    }

    /// Loads the inputs of up to `N` pairs. Returns the mask of the lanes in use.
    fn fill<const W: usize>(&mut self, input: [&[f64]; W]) -> u64 {
        let len = input[0].len().min(N);
        for (column, values) in self.input.iter_mut().zip(input) {
            column[..len].copy_from_slice(&values[..len]);
            // Lanes beyond the end repeat the last pair
            column[len..].fill(values[len - 1]);
        }
        self.doubtful = 0;
        u64::MAX >> (64 - len)
    }

    /// Computes the crossings of the pairs from `at` on that are given by `first`, and keeps those of
    /// the lanes `wanted`.
    fn solve_first(&mut self, at: usize, shape: Shape, wanted: u32) {
        let mut values = [[0.0; 8]; 4];
        let state = Self::dispatch(SolveKernel {
            pairs: &self.pairs,
            request: &self.first,
            at,
            shape,
            out: &mut values,
        });
        self.keep(&values, state, wanted, at..at + self.lanes);
    }

    /// Computes the closest crossings of up to `N` pairs `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r`.
    /// Bit `i` of the result is set if the pair `i` is left to the scalar solver.
    pub fn nearest(&mut self, input: [&[f64]; 6], shape: Shape) -> u64 {
        let len = input[0].len().min(N);
        let used = self.fill(input);
        self.goal = Goal::Closest;

        // First crossing of every pair
        let mut rest = 0_u64;
        for at in (0..len).step_by(self.lanes) {
            let [left, without] = Self::dispatch(SetupKernel {
                block: self,
                at,
                shape,
            });
            rest |= u64::from(left) << at;
            self.solve_first(at, shape, !(left | without));
        }

        // All other candidates that can be cheaper
        let mut queue = Queue::EMPTY;
        let open = used & !rest;
        let mut cheaper = [0; PIECES];
        for at in (0..len).step_by(self.lanes) {
            Self::dispatch(ScanKernel {
                block: self,
                at,
                cheaper: &mut cheaper,
            });
            for (piece, lanes) in cheaper.into_iter().enumerate() {
                for i in ones(u64::from(lanes) << at & open) {
                    let request = [
                        turn_of(piece),
                        self.table.side[piece][i],
                        self.table.sheet[piece][i],
                    ];
                    self.push(&mut queue, i, request, shape);
                }
            }
        }
        self.flush(&mut queue, shape);

        // Pairs whose search has not reached far enough
        for i in 0..len {
            if self.best[i] > self.limit[i] || self.limit[i].is_nan() {
                rest |= 1 << i;
            }
        }
        (rest | self.doubtful) & used
    }

    /// Computes the first crossings at or beyond `s_geod_min` of up to `N` pairs `lat_g, lon_g,
    /// azi_g, lat_r, lon_r, azi_r, s_geod_min`. Bit `i` of the result is set if the pair `i` is left
    /// to the scalar solver.
    pub fn forward(&mut self, input: [&[f64]; 7], shape: Shape) -> u64 {
        let len = input[0].len().min(N);
        let used = self.fill(input);
        self.goal = Goal::Ahead;
        self.unsure = [f64::INFINITY; N];
        let mut rest = 0;
        let mut queue = Queue::EMPTY;
        let (mut start, mut close) = ([[0.0; 8]; 3], [0; 3]);
        for at in (0..len).step_by(self.lanes) {
            let [left, near] = Self::dispatch(ForwardKernel {
                block: self,
                at,
                shape,
                start: &mut start,
                close: &mut close,
            });
            rest |= u64::from(left) << at;
            self.solve_first(at, shape, !left);
            // The crossing next to `s_geod_min` counts if its length reaches this value. Next to the
            // end of a piece it is computed from both sides, as in the query that may have found it
            for i in ones(u64::from(near & !left) << at & used) {
                let lane = i - at;
                let [m, side, n] = start.map(|column| column[lane]);
                let dir = 1.0_f64.copysign(side);
                let sides = [
                    (true, [m, side, n]),
                    (close[0] >> lane & 1 == 1, [m, 3.0 * dir - side, n]),
                    (close[1] >> lane & 1 == 1, [m + dir, -2.0 * dir, n]),
                    (close[2] >> lane & 1 == 1, [m, -side, n]),
                ];
                for (_, request) in sides.into_iter().filter(|side| side.0) {
                    self.push(&mut queue, i, request, shape);
                }
            }
        }
        self.flush(&mut queue, shape);
        for i in 0..len {
            // Without a crossing, or with one in front of `s_geod_min` and none next to it
            let best = self.best[i];
            if best == f64::INFINITY || best - self.input[6][i] > self.unsure[i] {
                rest |= 1 << i;
            }
        }
        (rest | self.doubtful) & used
    }

    /// Computes the first common points of up to `N` pairs of segments `lat_g1, lon_g1, lat_g2,
    /// lon_g2, lat_r1, lon_r1, lat_r2, lon_r2`. Bit `i` of the result is set if the pair `i` is left
    /// to the scalar solver.
    pub fn segments(&mut self, input: [&[f64]; 8], shape: Shape) -> u64 {
        const NONE: f64 = f64::NAN;
        let len = input[0].len().min(N);
        let used = self.fill(input);
        let mut open = 0;
        for at in (0..len).step_by(self.lanes) {
            let kernel = LongitudeKernel {
                input: &self.input,
                at,
            };
            open |= u64::from(Self::dispatch(kernel)) << at;
        }

        // The pairs that may meet move together
        let mut place = [0; 64];
        let mut count = 0;
        for i in ones(open & used) {
            place[count] = i;
            for column in &mut self.input {
                column[count] = column[i];
            }
            count += 1;
        }
        let end = count.next_multiple_of(self.lanes);
        for column in &mut self.input {
            let last = column[count.max(1) - 1];
            column[count..end].fill(last);
        }

        self.goal = Goal::OnSegments;
        self.all = SegmentIntersections::EMPTY;
        let mut rest = 0;
        let mut queue = Queue::EMPTY;
        let mut crossed = [0; SEGMENT_PIECES];
        for at in (0..count).step_by(self.lanes) {
            let special = Self::dispatch(EndsKernel {
                block: self,
                at,
                shape,
            });
            let left = Self::dispatch(SegmentKernel {
                block: self,
                at,
                shape,
                crossed: &mut crossed,
            });
            let left = left | special;
            rest |= u64::from(left) << at;
            for (piece, lanes) in crossed.into_iter().enumerate() {
                for lane in ones(u64::from(lanes & !left)) {
                    let i = at + lane;
                    if i >= count {
                        break;
                    }
                    let request = [
                        self.first[0][i] + (piece / 4) as f64,
                        [-2.0, -1.0, 1.0, 2.0][piece % 4],
                        self.table.sheet[piece][i],
                    ];
                    self.push(&mut queue, i, request, shape);
                }
            }
        }
        self.flush(&mut queue, shape);
        rest |= self.doubtful;

        // Back to the places of the pairs
        let mut left = 0;
        for i in (0..len).rev() {
            if count > 0 && place[count - 1] == i {
                count -= 1;
                left |= (rest >> count & 1) << i;
                let found = self.best[count] < f64::INFINITY;
                for column in &mut self.out {
                    column[i] = if found { column[count] } else { NONE };
                }
            } else {
                for column in &mut self.out {
                    column[i] = NONE;
                }
            }
        }
        left
    }

    /// All common points of the last pair of segments, for `N = 1`.
    pub fn all_on_segments(&self) -> SegmentIntersections {
        self.all
    }

    /// Keeps the valid crossings of the lanes `wanted` that are cheaper than the best ones so far.
    /// Among crossings of equal cost, the one further ahead counts.
    #[inline]
    fn keep(
        &mut self,
        values: &Columns<4, 8>,
        [valid, sure]: [u32; 2],
        wanted: u32,
        pairs: impl Iterator<Item = usize>,
    ) {
        const TOL: f64 = super::rhumb_geodesic::SEG_TOL_M;
        for (lane, i) in pairs.enumerate() {
            if wanted >> lane & 1 == 0 {
                continue;
            }
            if sure >> lane & 1 == 0 {
                self.doubtful |= 1 << i;
                continue;
            }
            if valid >> lane & 1 == 0 {
                continue;
            }
            let [lat, lon, mut s_g, mut s_r] = values.map(|column| column[lane]);
            let cost = match self.goal {
                Goal::Closest => s_g.abs() + s_r.abs(),
                Goal::Ahead => {
                    let min = self.input[6][i];
                    if s_g < min - super::rhumb_geodesic::NEXT_BOUND_TOL_M {
                        // Another solver may have found this crossing with other rounding errors
                        let agreement = 10.0 * super::rhumb_geodesic::residual_limit(s_g, s_r);
                        if s_g > min - agreement {
                            self.unsure[i] = agreement;
                        }
                        continue;
                    }
                    s_g = s_g.max(min) + 0.0;
                    s_g
                }
                Goal::OnSegments => {
                    let (len_g, len_r) = (self.ends[5][i], self.ends[6][i]);
                    if !((-TOL..=len_g + TOL).contains(&s_g) && (-TOL..=len_r + TOL).contains(&s_r))
                    {
                        continue;
                    }
                    (s_g, s_r) = (s_g.clamp(0.0, len_g) + 0.0, s_r.clamp(0.0, len_r) + 0.0);
                    if N == 1 {
                        self.all.insert(GeodRhumbHit {
                            lat,
                            lon,
                            s_geod: s_g,
                            s_rhumb: s_r,
                        });
                    }
                    s_g
                }
            };
            if cost < self.best[i] || cost == self.best[i] && s_g > self.out[2][i] {
                self.best[i] = cost;
                for (column, value) in self.out.iter_mut().zip([lat, lon, s_g, s_r]) {
                    column[i] = value;
                }
            }
        }
    }

    #[inline]
    fn push(&mut self, queue: &mut Queue, pair: usize, request: [f64; 3], shape: Shape) {
        queue.list[queue.len] = (pair, request);
        queue.len += 1;
        if queue.len == self.lanes {
            self.flush(queue, shape);
        }
    }

    /// Computes the crossings in a queue.
    fn flush(&mut self, queue: &mut Queue, shape: Shape) {
        if queue.len == 0 {
            return;
        }
        if N == 1 {
            let request = queue.list[0].1.map(|value| [value; N]);
            let mut values = [[0.0; 8]; 4];
            let state = Self::dispatch(SolveKernel {
                pairs: &self.pairs,
                request: &request,
                at: 0,
                shape,
                out: &mut values,
            });
            self.keep(&values, state, 1, 0..1);
            queue.len = 0;
            return;
        }
        let mut pairs = [[0.0; 8]; FIELDS];
        let mut request = [[0.0; 8]; 3];
        for lane in 0..self.lanes {
            // Empty lanes repeat the last crossing
            let (i, crossing) = queue.list[lane.min(queue.len - 1)];
            for (to, from) in pairs.iter_mut().zip(&self.pairs) {
                to[lane] = from[i];
            }
            for (to, from) in request.iter_mut().zip(crossing) {
                to[lane] = from;
            }
        }
        let mut values = [[0.0; 8]; 4];
        let state = Self::dispatch(SolveKernel {
            pairs: &pairs,
            request: &request,
            at: 0,
            shape,
            out: &mut values,
        });
        let list = queue.list;
        let pairs = list[..queue.len].iter().map(|&(i, _)| i);
        self.keep(&values, state, u32::MAX, pairs);
        queue.len = 0;
    }

    /// Result of the pair `i`.
    #[inline]
    pub fn get(&self, i: usize) -> (f64, f64, f64, f64) {
        (
            self.out[0][i],
            self.out[1][i],
            self.out[2][i],
            self.out[3][i],
        )
    }
}
