//! Crossings of a geodesic and a loxodrome from fixed samples of the geodesic, without iteration.
//!
//! # Problem
//!
//! In the ellipsoidal Mercator plane a loxodrome is a straight line with slope `T = tan(alpha_r)`.
//! Along an oblique geodesic, the unwrapped longitude `Lambda` and the isometric latitude `psi` are
//! functions of the arc `sigma` on the auxiliary sphere. The crossings on the sheet `n` are
//! therefore the solutions of
//!
//! ```text
//! F(sigma) = (Lambda - Lambda_1) - lambda_0 - T (psi - psi_0) - 2 pi n = 0 .
//! ```
//!
//! Every quarter turn between a node (crossing of the equator) and a vertex (northernmost or
//! southernmost point) is a mirror image of one of two standard quarter turns: [`Side::Folded`]
//! contains the critical arc `cos(sigma_c) = tan(alpha_0) / |T|` if there is one, and
//! [`Side::Plain`] never does.
//!
//! # Formula
//!
//! With `chi = |sigma - vertex|` and `tan(chi / 2) = tan(alpha_0 / 2) sinh(u)`, each standard
//! quarter turn is the interval `0 <= u <= log(cot(alpha_0 / 4))`. It is divided into equal windows
//! of length at most [`WINDOW_MAX`], and each window has [`SAMPLES`] Chebyshev points in the
//! coordinate `tanh((u - u_0) / 2)`. Let `Y` be a function of `F` that is real only at real points
//! of the geodesic. The crossing with the known value `Y = y*` is the quotient of two sums over the
//! fixed points,
//!
//! ```text
//! chi* = sum_j w_j chi_j / (Y_j - y*)  /  sum_j w_j / (Y_j - y*) .
//! ```
//!
//! The root `tau` of the cubic equation `tau^3 / 3 - zeta tau = F + const`, whose two critical
//! values are those of `F`, has this property for every oblique loxodrome. For
//! `|T| <= (2 / pi) atanh(sin(alpha_0))` the function `F` itself has it, too. There `Y = F`, which
//! needs neither a critical value nor a cube root. For all other loxodromes `Y = tau`.
//!
//! The companion paper *Crossings of a Loxodrome and a Geodesic* proves this and one error bound for
//! all oblique geodesics and loxodromes, points of tangency included. With 16 points per window the
//! bound is `5.9e-17` rad for `|f| <= 0.01` and `2.5e-17` rad for `|f| <= 1/290`, WGS84 included.
//! A proof assistant has verified both bounds (`paper/formal`).
//!
//! Differences `Y_j - y*` are evaluated as `(F_j - F*) / Q[Y_j, y*]` with the divided difference
//! `Q[a, b] = (a^2 + a b + b^2) / 3 - zeta`, so that only differences of `F` are rounded. The
//! values of `F` are measured from the nearest of three reference points (vertex, node, critical
//! arc) by addition theorems that keep their relative precision.
//!
//! All vector code uses eight fixed accumulators, so that every instruction set gives the same
//! bits.

use core::f64::consts::{FRAC_2_PI, FRAC_PI_2, PI, TAU};

use crate::constants::{DEG2RAD, RAD2DEG};
use crate::ellipsoid::EllipsoidParams;
use crate::geodesic::line::GeodLineState;
use crate::geodesic::scalar::{f_atanh, norm2};
use crate::math::{ang_diff, f_asinh, f_atan2, f_cos, f_rint, f_sin, f_sqrt, sincosd_lat};
use crate::rhumb::batch::{
    add_lon_wrap180_simd, convert_aux_simd, dclenshaw_eval6_simd, dsinc_from_cs_simd,
};
use crate::simd::math::{
    CHEB16_NODES, CHEB16_WEIGHTS, asinh_fast, atan2_rad_pair_simd, atan2_rad_simd, atan2d_lat_simd,
    cbrt_pair, clenshaw_sin2_simd, estrin8, half_ln_ratio, norm2_simd, sincos_rad_r45,
    sincos_rad_simd,
};
use crate::simd::{SimdF64, SimdKernel, dispatch};

use super::rhumb_geodesic::{
    GeodRhumbHit, f_ceil, f_exp, f_ln, psi_diff_exact_from_sc, residual_limit, two_prod,
};

/// Fixed samples per window.
const SAMPLES: usize = 16;
/// Longest window in the coordinate `u`.
const WINDOW_MAX: f64 = 0.45;
/// Most windows per quarter turn (`sin(alpha_0) = 1e-15` needs 80), rounded up to whole vectors.
const MAX_WINDOWS: usize = 88;
/// Windows kept in memory per side.
const SLOTS: usize = 8;
/// Smallest scale of the cubic equation, which stands for a triple contact.
const MIN_SCALE: f64 = 1e-60;
/// Low part of `pi`.
const PI_LO: f64 = 1.224_646_799_147_353_2e-16;

/// `e^2 c_i` in `psi = atanh(x) - sum_i e^2 c_i x^(2i+1)`, `x = sin(beta)`: the integral of
/// `1 / (1 + sqrt(1 - e^2 (1 - x^2)))`.
pub(super) const fn isometric_series(e2: f64) -> [f64; 8] {
    // 1 / (1 + sqrt(1 - z)) = sum_n K[n] z^n
    const K: [f64; 8] = [
        1.0 / 2.0,
        1.0 / 8.0,
        1.0 / 16.0,
        5.0 / 128.0,
        7.0 / 256.0,
        21.0 / 1024.0,
        33.0 / 2048.0,
        429.0 / 32768.0,
    ];
    let mut out = [0.0; 8];
    let mut power = [0.0; 9]; // (e^2 (1 - y))^n in powers of y = x^2
    power[0] = 1.0;
    let mut n = 0;
    while n < 8 {
        let mut i = 0;
        while i <= n {
            out[i] += K[n] * power[i];
            i += 1;
        }
        i = n + 1;
        while i > 0 {
            power[i] = e2 * (power[i] - power[i - 1]);
            i -= 1;
        }
        power[0] *= e2;
        n += 1;
    }
    let mut i = 0;
    while i < 8 {
        out[i] = e2 * out[i] / ((2 * i + 1) as f64);
        i += 1;
    }
    out
}

/// Special arcs of a pair as indices of [`CrossingPair::arcs`].
pub(super) const NODE: usize = 0;
pub(super) const CRITICAL: usize = 1;
/// Arc at the start latitude of the loxodrome.
pub(super) const LEVEL: usize = 2;
pub(super) const VERTEX: usize = 3;
/// Start of the geodesic.
const START: usize = 4;
/// Latitudes of the start of the loxodrome (its other values have no meaning).
const RHUMB: usize = 5;

/// A point of the geodesic, described from the node of a northern half revolution.
#[derive(Copy, Clone, Debug, Default)]
pub(super) struct Arc {
    /// Arc on the auxiliary sphere (rad).
    pub x: f64,
    /// Unwrapped longitude (rad).
    pub lam: f64,
    /// Isometric latitude.
    pub psi: f64,
    /// Length of the geodesic (m).
    pub s: f64,
    /// Rectifying latitude (rad).
    pub mu: f64,
    /// Sine and cosine of the reduced latitude.
    pub sbet: f64,
    pub cbet: f64,
    /// `x + sum_l C3_l sin(2 l x)`, and the ellipsoidal part of `psi`.
    lam_series: f64,
    psi_series: f64,
}

/// A crossing on the quarter turn that begins at the node of the half revolution `m` and goes
/// forward (`ahead`) or backward along the geodesic: angle from the vertex, and sheet.
#[derive(Copy, Clone, Debug, Default)]
pub(super) struct Crossing {
    pub m: i64,
    pub ahead: bool,
    pub chi: f64,
    pub n: f64,
}

/// One oblique geodesic and one oblique or meridional loxodrome.
///
/// The pair is reflected so that the geodesic runs eastward and starts on a northward half
/// revolution, and the arc is counted from the node next to its start.
pub(super) struct CrossingPair {
    /// `-1` if longitudes or latitudes are reflected.
    pub east: f64,
    pub north: f64,
    /// `sin(alpha_0) > 0` and `cos(alpha_0)`.
    pub s0: f64,
    c0: f64,
    /// Node, critical arc, level arc, vertex, start of the geodesic, start of the loxodrome.
    pub arcs: [Arc; 8],
    /// The loxodrome is steep enough in the Mercator plane to have a critical arc `F' = 0`.
    pub has_critical: bool,
    /// The geodesic reaches the start latitude of the loxodrome.
    pub has_level: bool,
    /// Longitude per half revolution minus `pi`.
    lam_excess: f64,
    /// Length per half revolution (m).
    pub s_half: f64,
    /// Signed tangent of the bearing in the reflected picture.
    pub tan: f64,
    /// Start of the loxodrome: longitude from the start of the geodesic, isometric and rectifying
    /// latitude.
    pub lam0: f64,
    psi0: f64,
    pub mu0: f64,
    /// Meters of loxodrome per radian of rectifying latitude.
    pub m_per_mu: f64,
    /// Sheet coordinate `K = F(n = 0) / (2 pi)` at the start of the geodesic.
    pub k_start: f64,
    /// Series and constants of the geodesic.
    lon1: f64,
    f1: f64,
    a1: f64,
    b11: f64,
    a3: f64,
    c1: [f64; 6],
    c3: [f64; 5],
    iso: [f64; 8],
    /// Loxodrome: sine and cosine of its bearing and of its start latitude, not reflected.
    s_r: f64,
    c_r: f64,
    pub y_r: f64,
    pub x_r: f64,
    /// Ellipsoid.
    a: f64,
    e2: f64,
    rq: f64,
    c_mu_phi: [f64; 6],
}

/// Which of the two standard quarter turns.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Side {
    /// The quarter turn on which longitude and isometric latitude contribute to `F` with opposite
    /// signs.
    Folded = 0,
    /// The quarter turn on which they contribute with equal signs.
    Plain = 1,
}

/// The function `Y` that is real only at real points of the geodesic.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Variable {
    /// `F` itself.
    Residual,
    /// The cubic root for `|T| < tan(alpha_0)`, measured from the node.
    CubicMonotone,
    /// The cubic root for `|T| > tan(alpha_0)`, measured from the critical arc.
    CubicFolded,
}

/// Reference point from which the values of `F` in a window are measured.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Place {
    Vertex,
    Node,
    Critical,
}

/// Constants of a reference point `p = tan(chi / 2) / tan(alpha_0 / 2)` in the addition theorems.
#[derive(Copy, Clone, Default)]
struct Reference {
    p: f64,
    a: f64,
    b: f64,
    c: f64,
    ellipsoidal_lam: f64,
    ellipsoidal_psi: f64,
}

/// Constants of the two standard quarter turns of one pair.
struct QuarterTurn {
    c0: f64,
    /// `2 tan(alpha_0 / 2)`, and `k = tan(alpha_0 / 2)^2` with the combinations that the addition
    /// theorems need.
    t2: f64,
    k: f64,
    one_plus_k: f64,
    one_minus_k2: f64,
    /// `|T|`.
    tan: f64,
    /// Ellipsoidal series of longitude (alternating signs, because `chi` counts from the vertex)
    /// and `psi`.
    a3: f64,
    c3: [f64; 5],
    iso: [f64; 8],
    variable: Variable,
    /// `(2/3) |zeta|^(3/2)`, the distance between the node and a critical value of `F`.
    scale: f64,
    /// Critical arc.
    pc: f64,
    vertex: Reference,
    node: Reference,
    critical: Reference,
    /// `Y`-origin minus reference, for the vertex and for the node of either side.
    offset_vertex: f64,
    offset_node: [f64; 2],
    /// Number of windows and `tanh(length / 4)`, `exp(length / 2)`.
    windows: usize,
    half: f64,
    growth: f64,
    /// Window that contains the critical arc.
    critical_window: isize,
}

/// Samples of one window.
#[repr(C, align(64))]
#[derive(Copy, Clone)]
struct Window {
    /// `F` measured from the reference point.
    v: [f64; SAMPLES],
    /// Normalized cubic variable.
    y: [f64; SAMPLES],
    /// Angle from the vertex.
    chi: [f64; SAMPLES],
    place: Place,
    offset: f64,
}

impl Window {
    const EMPTY: Self = Self {
        v: [0.0; SAMPLES],
        y: [0.0; SAMPLES],
        chi: [0.0; SAMPLES],
        place: Place::Vertex,
        offset: 0.0,
    };
}

/// Working memory: the sampled windows of the current pair. One instance serves any number of
/// pairs.
pub(super) struct CrossingSamples {
    turn: QuarterTurn,
    windows: [[Window; SLOTS]; 2],
    /// Index of the window in each slot plus one, or zero.
    tags: [[u32; SLOTS]; 2],
    /// `exp(u)` at the left end of each window.
    edges: [f64; MAX_WINDOWS],
    /// Monotone function of `F` at the inner ends of the windows.
    keys: [[f64; MAX_WINDOWS]; 2],
    keyed: [bool; 2],
}

// ---------------------------------------------------------------------------
// Vector kernels
// ---------------------------------------------------------------------------

/// `|T| (psi_v - psi) -+ (Lambda_v - Lambda)` at `p = n / d` minus its value at the reference, and
/// `chi`.
#[inline(always)]
fn residual_from<S: SimdF64>(q: &QuarterTurn, r: &Reference, n: S, d: S) -> (S, S) {
    let one = S::splat(1.0);
    let k = S::splat(q.k);
    let p = S::splat(r.p);
    let (n2, d2, nd) = (n.mul(n), d.mul(d), n.mul(d));
    let dp = p.fnmadd(d, n);
    let e = k.fnmadd(n2, d2);
    let g = k.fma(n2, d2);

    // Longitude on the sphere: atan(p) + atan(k p) minus its value at the reference
    let y = S::splat(q.one_plus_k)
        .mul(dp)
        .mul(S::splat(q.k * r.p).fma(n, d));
    let x = e.fma(
        S::splat(r.a),
        S::splat(q.one_plus_k * q.one_plus_k * r.p).mul(nd),
    );
    let sx_g = S::splat(q.t2).mul(nd);
    let (dom, chi) = atan2_rad_pair_simd(y, x, sx_g, e);

    // Isometric latitude on the sphere: (1/2) ln((1 + p^2) / (1 + k^2 p^2)) minus its value at the
    // reference
    let dpsi = half_ln_ratio(
        d2.add(n2).mul(S::splat(r.b)),
        S::splat(q.k * q.k).fma(n2, d2).mul(S::splat(r.c)),
        S::splat(q.one_minus_k2).mul(dp).mul(p.fma(d, n)),
    );

    // Ellipsoidal terms
    let inv = one.div(g);
    let (sx, cx) = (sx_g.mul(inv), e.mul(inv));
    let two = S::splat(2.0);
    let ar = two.mul(cx.sub(sx)).mul(cx.add(sx));
    let c3 = [
        S::splat(q.c3[0]),
        S::splat(q.c3[1]),
        S::splat(q.c3[2]),
        S::splat(q.c3[3]),
        S::splat(q.c3[4]),
    ];
    let lam = chi.add(clenshaw_sin2_simd(two.mul(sx).mul(cx), ar, &c3));
    let psi = isometric_correction(&q.iso, S::splat(q.c0).mul(cx));

    let dpsi = dpsi.add(psi.sub(S::splat(r.ellipsoidal_psi)));
    let dlam = S::splat(q.a3).fma(lam.sub(S::splat(r.ellipsoidal_lam)), dom);
    (S::splat(q.tan).fmsub(dpsi, dlam), chi)
}

/// Root `r` of `r^3 + 3 r = 2 g`, `g >= 0`.
#[inline(always)]
fn cubic_monotone<S: SimdF64>(g: S) -> S {
    let (c, ic) = cbrt_pair(g.add(g.fma(g, S::splat(1.0)).sqrt()));
    c.sub(ic)
}

/// Root `d` of `d^2 (d + 3) = 4 v2`, `v2 >= 0`: `-1 <= d <= 0` for `inner`, and `d >= 0` otherwise.
#[inline(always)]
fn cubic_folded<S: SimdF64>(v2: S, inner: S::Mask) -> S {
    let (one, two) = (S::splat(1.0), S::splat(2.0));
    let v2 = v2.max(S::splat(0.0));
    let far = v2.cmp_gt(one);
    let v = v2.sqrt();
    // d = 4 sin(theta) sin(pi/3 -+ theta), sin(3 theta) = v
    let near = v2.min(one);
    let theta = atan2_rad_simd(near.sqrt(), one.sub(near).sqrt()).mul(S::splat(1.0 / 3.0));
    let (s, c) = sincos_rad_r45(theta);
    let rc = S::splat(1.732_050_807_568_877_2).mul(c);
    let (s2, plus, minus) = (two.mul(s), rc.add(s), rc.sub(s));
    let d = S::select(inner, s2.mul(plus).neg(), s2.mul(minus));
    if !S::any_true(far) {
        return d;
    }
    // d = w + 1/w - 1, w = (v + sqrt(v^2 - 1))^(2/3)
    let (r, ir) = cbrt_pair(S::select(
        far,
        v.add(v2.sub(one).max(S::splat(0.0)).sqrt()),
        one,
    ));
    S::select(far, r.fma(r, ir.mul(ir)).sub(one), d)
}

/// Normalized cubic variable at the distance `u` from its origin.
#[inline(always)]
fn cubic_variable<S: SimdF64>(q: &QuarterTurn, u: S, inner: S::Mask) -> S {
    if q.variable == Variable::CubicFolded {
        cubic_folded(u.mul(S::splat(0.5 / q.scale)), inner)
    } else {
        cubic_monotone(u.mul(S::splat(1.0 / q.scale)))
    }
}

/// Fills one window.
struct FillKernel<'a> {
    turn: &'a QuarterTurn,
    reference: &'a Reference,
    /// `exp(u)` in the middle of the window.
    middle: f64,
    side: Side,
    window: &'a mut Window,
}

impl SimdKernel for FillKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let q = self.turn;
        let one = S::splat(1.0);
        let (e2, e) = (
            S::splat(self.middle * self.middle),
            S::splat(2.0 * self.middle),
        );
        let w = self.window;
        let mut j = 0;
        while j < SAMPLES {
            // p = sinh(u) with exp(u - u_0) = (1 + x) / (1 - x)
            let x = S::splat(q.half).mul(S::load_unaligned(&CHEB16_NODES[j..]));
            let (up, down) = (one.add(x), one.sub(x));
            let n = e2.mul(up).fmsub(up, down.mul(down));
            let d = e.mul(up).mul(down);
            let signed = if self.side == Side::Plain { n.neg() } else { n };
            let (v, chi) = residual_from(q, self.reference, signed, d);
            v.store_unaligned(&mut w.v[j..]);
            chi.abs().store_unaligned(&mut w.chi[j..]);
            if q.variable != Variable::Residual {
                let inner = signed.cmp_gt(S::splat(q.pc).mul(d));
                cubic_variable(q, v.add(S::splat(w.offset)), inner).store_unaligned(&mut w.y[j..]);
            }
            j += S::LANES;
        }
    }
}

/// Monotone function of `F` at the inner ends of the windows of one side.
struct KeyKernel<'a> {
    turn: &'a QuarterTurn,
    edges: &'a [f64; MAX_WINDOWS],
    side: Side,
    keys: &'a mut [f64; MAX_WINDOWS],
}

impl SimdKernel for KeyKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let q = self.turn;
        let folded = self.side == Side::Folded && q.variable == Variable::CubicFolded;
        let reference = if folded { &q.critical } else { &q.vertex };
        let one = S::splat(1.0);
        let mut j = 0;
        while j < q.windows {
            // p = sinh(u) = (r^2 - 1) / (2 r) at r = exp(u)
            let r = S::load_unaligned(&self.edges[j..]);
            let n = r.fmsub(r, one);
            let d = r.add(r);
            let signed = if self.side == Side::Plain { n.neg() } else { n };
            let (v, _) = residual_from(q, reference, signed, d);
            let key = if folded {
                S::select(signed.cmp_gt(S::splat(q.pc).mul(d)), v, v.neg())
            } else if self.side == Side::Folded {
                v.neg()
            } else {
                v
            };
            key.store_unaligned(&mut self.keys[j..]);
            j += S::LANES;
        }
    }
}

/// The quotient of the two sums.
struct QuotientKernel<'a> {
    turn: &'a QuarterTurn,
    window: &'a Window,
    /// `F` at the crossing, measured from the reference point of the window.
    v: f64,
    inner: bool,
}

impl SimdKernel for QuotientKernel<'_> {
    type Output = f64;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> f64 {
        let (q, w) = (self.turn, self.window);
        let zero = S::splat(0.0);
        let v = S::splat(self.v);
        let inner = S::splat(if self.inner { 1.0 } else { 0.0 }).cmp_gt(zero);
        let y = if q.variable == Variable::Residual {
            zero
        } else {
            cubic_variable(q, v.add(S::splat(w.offset)), inner)
        };
        let origin = w.chi[SAMPLES / 2];
        let mut sums = [[0.0_f64; 8]; 2];
        let mut i = 0;
        while i < 8 {
            let (a, ra) = quotient_term(q, w, v, y, origin, i);
            let (b, rb) = quotient_term(q, w, v, y, origin, i + 8);
            a.add(b).store_unaligned(&mut sums[0][i..]);
            ra.add(rb).store_unaligned(&mut sums[1][i..]);
            i += S::LANES;
        }
        let sum = |s: &[f64; 8]| ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
        origin + sum(&sums[1]) / sum(&sums[0])
    }
}

/// `w_j / (Y_j - y*)`, up to a common factor, and its product with `chi_j - origin`.
#[inline(always)]
fn quotient_term<S: SimdF64>(
    q: &QuarterTurn,
    w: &Window,
    v: S,
    y: S,
    origin: f64,
    j: usize,
) -> (S, S) {
    let zero = S::splat(0.0);
    let third = S::splat(1.0 / 3.0);
    let dv = S::load_unaligned(&w.v[j..]).sub(v);
    let weight = S::load_unaligned(&CHEB16_WEIGHTS[j..]);
    let (num, den) = match q.variable {
        Variable::Residual => (weight, dv),
        Variable::CubicMonotone => {
            let yj = S::load_unaligned(&w.y[j..]);
            let quadratic = yj.fma(yj.add(y), y.mul(y));
            (weight.mul(third.fma(quadratic, S::splat(1.0))), dv)
        }
        Variable::CubicFolded => {
            // On the same side of the critical arc by the divided difference, otherwise directly
            let yj = S::load_unaligned(&w.y[j..]);
            let same = yj.mul(y).cmp_gt(zero);
            let total = yj.add(y);
            let divided = third.fma(yj.fma(total, y.mul(y)), total);
            (
                weight.mul(S::select(
                    same,
                    S::splat(1.5 * q.scale).mul(divided),
                    S::splat(1.0),
                )),
                S::select(same, dv, yj.sub(y)),
            )
        }
    };
    let h = num.div(S::select(den.cmp_eq(zero), S::splat(1e-200), den));
    let dz = S::load_unaligned(&w.chi[j..]).sub(S::splat(origin));
    (h, h.mul(dz))
}

/// `psi`-series, `x` = sine of the reduced latitude.
#[inline(always)]
fn isometric_correction<S: SimdF64>(iso: &[f64; 8], x: S) -> S {
    let w = x.mul(x);
    let w2 = w.mul(w);
    x.mul(estrin8(w, w2, w2.mul(w2), iso))
}

#[inline(always)]
fn splat_all<S: SimdF64, const N: usize>(c: &[f64; N]) -> [S; N] {
    let mut out = [S::splat(0.0); N];
    let mut i = 0;
    while i < N {
        out[i] = S::splat(c[i]);
        i += 1;
    }
    out
}

/// Evaluates eight arcs at once from sine and cosine of the arc and of the reduced latitude.
struct ArcKernel<'a> {
    pair: &'a CrossingPair,
    ssig: &'a [f64; 8],
    csig: &'a [f64; 8],
    sbet: &'a [f64; 8],
    cbet: &'a [f64; 8],
    /// `x`, `lam`, `psi`, `s`, `mu`, `lam_series`, `psi_series`
    out: &'a mut [[f64; 8]; 7],
}

impl SimdKernel for ArcKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let p = self.pair;
        let two = S::splat(2.0);
        let (c1, c3) = (splat_all::<S, 6>(&p.c1), splat_all::<S, 5>(&p.c3));
        let mut j = 0;
        while j < 8 {
            let ssig = S::load_unaligned(&self.ssig[j..]);
            let csig = S::load_unaligned(&self.csig[j..]);
            let sbet = S::load_unaligned(&self.sbet[j..]);
            let cbet = S::load_unaligned(&self.cbet[j..]);
            let (x, omg) = atan2_rad_pair_simd(ssig, csig, S::splat(p.s0).mul(ssig), csig);
            let s2 = two.mul(ssig).mul(csig);
            let ar = two.mul(csig.sub(ssig)).mul(csig.add(ssig));
            let lam_series = x.add(clenshaw_sin2_simd(s2, ar, &c3));
            let s_series = x.add(clenshaw_sin2_simd(s2, ar, &c1));
            let psi_series = isometric_correction(&p.iso, sbet);
            let (y, c) = norm2_simd(sbet, S::splat(p.f1).mul(cbet));
            let (ym, xm) = convert_aux_simd(p.c_mu_phi, y, c, c.sub(y).mul(c.add(y)), c.mul(y));
            let values = [
                x,
                S::splat(p.a3).fma(lam_series, omg),
                asinh_fast(sbet.div(cbet)).sub(psi_series),
                S::splat(p.a1).mul(s_series),
                atan2_rad_simd(ym, xm),
                lam_series,
                psi_series,
            ];
            let mut i = 0;
            while i < 7 {
                values[i].store_unaligned(&mut self.out[i][j..]);
                i += 1;
            }
            j += S::LANES;
        }
    }
}

/// Position and both lengths of up to eight crossings, and their distance from the loxodrome.
struct HitKernel<'a> {
    pair: &'a CrossingPair,
    len: usize,
    chi: &'a [f64; 8],
    n: &'a [f64; 8],
    m: &'a [f64; 8],
    /// Direction from the node, and sign of the latitude in the half revolution.
    dir: &'a [f64; 8],
    sign: &'a [f64; 8],
    /// `lat`, `lon`, `s_geod`, `s_rhumb`, signed distance from the loxodrome
    out: &'a mut [[f64; 8]; 5],
}

impl SimdKernel for HitKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let p = self.pair;
        let start = &p.arcs[START];
        let (zero, one, two) = (S::splat(0.0), S::splat(1.0), S::splat(2.0));
        let (pi, pi_lo) = (S::splat(PI), S::splat(PI_LO));
        let (c1, c3) = (splat_all::<S, 6>(&p.c1), splat_all::<S, 5>(&p.c3));
        let (y1, x1) = (S::splat(p.y_r), S::splat(p.x_r));
        let (s_r, c_r) = (S::splat(p.s_r), S::splat(p.c_r));
        let (east, rq) = (S::splat(p.east), S::splat(p.rq));
        let mut j = 0;
        while j < self.len {
            let chi = S::load_unaligned(&self.chi[j..]);
            let m = S::load_unaligned(&self.m[j..]);
            let dir = S::load_unaligned(&self.dir[j..]);
            let sign = S::load_unaligned(&self.sign[j..]);

            // Arc from the node and from the start
            let (sc, cc) = sincos_rad_simd(chi);
            let x = dir.mul(S::splat(FRAC_PI_2).sub(chi).add(S::splat(0.5 * PI_LO)));
            let (ssig, csig) = (dir.mul(cc), sc);
            let turns = m.mul(pi);
            let (d, d_lo) = two_sum(x, S::splat(-start.x));
            let (sum, low) = two_sum(turns, d);
            let low = low.add(d_lo).add(m.fma(pi_lo, m.fmsub(pi, turns)));
            let s2 = two.mul(ssig).mul(csig);
            let ar = two.mul(csig.sub(ssig)).mul(csig.add(ssig));
            let b1 = clenshaw_sin2_simd(s2, ar, &c1);
            let b3 = clenshaw_sin2_simd(s2, ar, &c3);
            let a1 = S::splat(p.a1);
            let s_g = a1.fma(sum, a1.mul(low.add(b1.sub(S::splat(p.b11)))));

            // Latitude, and its difference from the start of the loxodrome
            let sbet = sign.mul(S::splat(p.c0)).mul(ssig);
            let c0c = S::splat(p.c0).mul(csig);
            let cbet = c0c.fma(c0c, S::splat(p.s0 * p.s0)).sqrt();
            let (y2, x2) = norm2_simd(sbet, S::splat(p.f1).mul(cbet));
            let sd = y2.fmsub(x1, x2.mul(y1));
            let cd = y2.fma(y1, x2.mul(x1));
            let (omg, phi12) = atan2_rad_pair_simd(S::splat(p.s0).mul(ssig), csig, sd, cd);

            // Longitude from the node, and from both starts
            let lam = S::splat(p.a3)
                .fma(x.add(b3), omg)
                .add(m.mul(S::splat(p.lam_excess)));
            let dlam_g = lam.sub(S::splat(start.lam));
            let half_turns = two.fnmadd(S::load_unaligned(&self.n[j..]), m);
            let turn = half_turns.mul(pi);
            let turn_lo = half_turns.fma(pi_lo, half_turns.fmsub(pi, turn));
            let dlam = east.mul(turn.add(dlam_g.sub(S::splat(p.lam0))).add(turn_lo));

            // Differences of rectifying and isometric latitude without cancellation
            let d2 = phi12.mul(phi12);
            let dsinc = dsinc_from_cs_simd(y1, x1, y2, x2, phi12, d2);
            let x_bar = S::splat((p.x_r - p.y_r) * (p.x_r + p.y_r)).add(x2.sub(y2).mul(x2.add(y2)));
            let dx = S::splat(-4.0).mul(y1.fma(x2, x1.mul(y2))).mul(dsinc);
            let dz = two.mul(x1.fmsub(x2, y1.mul(y2))).mul(dsinc);
            let z_bar = S::splat(p.x_r * p.y_r).add(x2.mul(y2));
            let d2q_dx = S::splat(0.25).mul(d2).mul(dx);
            let mu12 = phi12.fma(
                dclenshaw_eval6_simd(p.c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz),
                phi12,
            );
            let by_latitude = rq.mul(mu12).div(c_r);
            let (s_rhumb, miss) = if p.s_r == 0.0 {
                (by_latitude, c_r.mul(dlam))
            } else {
                let dy = sine_difference([y1, x1], [y2, x2], [sd, cd]);
                let v = dy.div(S::splat(p.e2).mul(y1).fnmadd(y2, one));
                let psi12 = asinh_fast(dy.div(x1.mul(x2))).sub(
                    S::splat(p.e2)
                        .mul(v)
                        .mul(atanh_ratio(S::splat(p.e2).mul(v).mul(v))),
                );
                // Radius of the parallel, and mean radius between the two latitudes
                let r_par = S::splat(p.a).mul(cbet);
                let close = phi12.abs().cmp_lt(S::splat(1e-12));
                let close = S::mask_or(close, psi12.cmp_eq(zero));
                let r_bar = S::select(close, r_par, rq.mul(mu12.div(S::select(close, one, psi12))));
                let by_longitude = r_bar.mul(dlam.div(s_r));
                // The better conditioned of the two expressions for the length
                let latitude = S::select(
                    close,
                    S::splat(p.c_r.abs() - p.s_r.abs()),
                    two.mul(r_par).mul(s_r.mul(s_r)).fnmadd(one, r_bar.abs()),
                )
                .cmp_ge(zero);
                (
                    S::select(latitude, by_latitude, by_longitude),
                    c_r.fmsub(dlam, s_r.mul(psi12)),
                )
            };

            // Degrees
            let half =
                S::splat(180.0).mul(m.sub(two.mul(m.mul(S::splat(0.5)).round_ties_even())).abs());
            let lon = add_lon_wrap180_simd(
                S::splat(p.lon1),
                east.mul(dlam_g.fma(S::splat(RAD2DEG), half)),
            );
            atan2d_lat_simd(y2, x2).store_unaligned(&mut self.out[0][j..]);
            lon.store_unaligned(&mut self.out[1][j..]);
            s_g.add(zero).store_unaligned(&mut self.out[2][j..]);
            s_rhumb.add(zero).store_unaligned(&mut self.out[3][j..]);
            miss.mul(S::splat(p.a).mul(cbet))
                .store_unaligned(&mut self.out[4][j..]);
            j += S::LANES;
        }
    }
}

/// `y2 - y1` for the sines of two latitudes, from the sine and cosine of the difference between the
/// latitudes. No digits are lost for close latitudes. For latitudes on both sides of the equator the
/// plain difference is accurate, and `1 + cd` is not if they are next to opposite poles.
#[inline(always)]
pub(super) fn sine_difference<S: SimdF64>(
    [y1, x1]: [S; 2],
    [y2, x2]: [S; 2],
    [sd, cd]: [S; 2],
) -> S {
    let close = sd.div(S::splat(1.0).add(cd)).mul(x1.add(x2));
    S::select(y1.mul(y2).cmp_lt(S::splat(0.0)), y2.sub(y1), close)
}

/// The sum of two numbers and its rounding error.
#[inline(always)]
pub(super) fn two_sum<S: SimdF64>(a: S, b: S) -> (S, S) {
    let sum = a.add(b);
    let back = sum.sub(a);
    (sum, a.sub(sum.sub(back)).add(b.sub(back)))
}

/// `atanh(sqrt(q)) / sqrt(q)`, continued to `q < 0`, for `|q| <= 0.08`.
#[inline(always)]
pub(super) fn atanh_ratio<S: SimdF64>(q: S) -> S {
    const LOW: [f64; 8] = [
        1.0,
        1.0 / 3.0,
        1.0 / 5.0,
        1.0 / 7.0,
        1.0 / 9.0,
        1.0 / 11.0,
        1.0 / 13.0,
        1.0 / 15.0,
    ];
    const HIGH: [f64; 8] = [
        1.0 / 17.0,
        1.0 / 19.0,
        1.0 / 21.0,
        1.0 / 23.0,
        1.0 / 25.0,
        1.0 / 27.0,
        1.0 / 29.0,
        1.0 / 31.0,
    ];
    let q2 = q.mul(q);
    let q4 = q2.mul(q2);
    q4.mul(q4)
        .fma(estrin8(q, q2, q4, &HIGH), estrin8(q, q2, q4, &LOW))
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

impl CrossingPair {
    /// Reflects the pair and evaluates its special arcs. Requires `sin(alpha_0)`, `cos(alpha_0)`,
    /// and `c_r = cos(alpha_r)` different from zero.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        line: &GeodLineState,
        lat_g: f64,
        lat_r: f64,
        lon_r: f64,
        s_r: f64,
        c_r: f64,
        ell: &EllipsoidParams,
        iso: &[f64; 8],
    ) -> Self {
        let east = if line.salp0 >= 0.0 { 1.0 } else { -1.0 };
        let north = if line.csig1 >= 0.0 { 1.0 } else { -1.0 };
        let (s0, c0) = (line.salp0.abs(), line.calp0);
        let (a1, b11, a3, b31_free) = if line.is_sphere {
            (line.a, 0.0, 0.0, true)
        } else {
            (line.b * (1.0 + line.a1m1), line.b11, east * line.a3c, false)
        };
        let (y_r, x_r) = sincosd_lat(lat_r);
        let mut pair = Self {
            east,
            north,
            s0,
            c0,
            arcs: [Arc::default(); 8],
            has_critical: false,
            has_level: false,
            lam_excess: a3 * PI,
            s_half: a1 * PI,
            tan: east * north * (s_r / c_r),
            lam0: east * ang_diff(line.lon1, lon_r) * DEG2RAD,
            psi0: 0.0,
            mu0: 0.0,
            m_per_mu: ell.rq / c_r.abs(),
            k_start: 0.0,
            lon1: line.lon1_norm,
            f1: line.f1,
            a1,
            b11,
            a3,
            c1: if b31_free { [0.0; 6] } else { line.c1a },
            c3: if b31_free { [0.0; 5] } else { line.c3a },
            iso: *iso,
            s_r,
            c_r,
            y_r,
            x_r,
            a: ell.a,
            e2: ell.e2,
            rq: ell.rq,
            c_mu_phi: ell.c_mu_phi,
        };

        let (mut ssig, mut csig) = ([0.0; 8], [1.0; 8]);
        // cos(sigma_c) = (s0 |c_r|) / (c0 |s_r|), with an error-free difference near triple contact
        let (num, num_lo) = two_prod(s0, c_r.abs());
        let (den, den_lo) = two_prod(c0, s_r.abs());
        let gap = (den - num) + (den_lo - num_lo);
        if gap > 0.0 {
            pair.has_critical = true;
            ssig[CRITICAL] = f_sqrt(gap * (den + num)) / den;
            csig[CRITICAL] = num / den;
        }
        let (sbet_r, cbet_r) = norm2(line.f1 * y_r, x_r);
        if cbet_r > s0 && sbet_r != 0.0 {
            pair.has_level = true;
            ssig[LEVEL] = sbet_r.abs() / c0;
            csig[LEVEL] = f_sqrt((cbet_r - s0) * (cbet_r + s0)) / c0;
        }
        (ssig[VERTEX], csig[VERTEX]) = (1.0, 0.0);
        (ssig[START], csig[START]) = (north * line.ssig1, line.csig1.abs());
        pair.fill_arcs(&ssig, &csig, Some((sbet_r, cbet_r)));

        // The start of the loxodrome in the reflected picture; a meridian needs no isometric
        // latitude
        let rhumb = pair.arcs[RHUMB];
        pair.mu0 = north * rhumb.mu;
        let mut dpsi = 0.0;
        if s_r != 0.0 {
            pair.psi0 = north * rhumb.psi;
            if lat_g != lat_r {
                dpsi = if pair.tan.abs() < 1e6 {
                    pair.arcs[START].psi - pair.psi0
                } else {
                    let (y_g, x_g) = sincosd_lat(lat_g);
                    let phi12 = f_atan2(y_g * x_r - x_g * y_r, x_g * x_r + y_g * y_r);
                    north * psi_diff_exact_from_sc(y_r, x_r, y_g, x_g, phi12, ell)
                };
            }
        }
        pair.k_start = -(pair.lam0 + pair.tan * dpsi) / TAU;
        // The level arc has exactly the start latitude, so that the length of the loxodrome
        // vanishes there
        pair.arcs[LEVEL].psi = pair.psi0.abs();
        pair.arcs[LEVEL].mu = pair.mu0.abs();
        pair
    }

    /// Evaluates the arcs with the given sines and cosines.
    fn fill_arcs(&mut self, ssig: &[f64; 8], csig: &[f64; 8], rhumb: Option<(f64, f64)>) {
        let (mut sbet, mut cbet) = ([0.0; 8], [1.0; 8]);
        for i in 0..8 {
            sbet[i] = self.c0 * ssig[i];
            let c = self.c0 * csig[i];
            cbet[i] = f_sqrt(self.s0 * self.s0 + c * c);
        }
        if let Some((s, c)) = rhumb {
            (sbet[RHUMB], cbet[RHUMB]) = (s, c);
        }
        let mut out = [[0.0; 8]; 7];
        dispatch(ArcKernel {
            pair: self,
            ssig,
            csig,
            sbet: &sbet,
            cbet: &cbet,
            out: &mut out,
        });
        for (i, arc) in self.arcs.iter_mut().enumerate() {
            *arc = Arc {
                x: out[0][i],
                lam: out[1][i],
                psi: out[2][i],
                s: out[3][i],
                mu: out[4][i],
                sbet: sbet[i],
                cbet: cbet[i],
                lam_series: out[5][i],
                psi_series: out[6][i],
            };
        }
    }

    /// Points of the geodesic at two arcs from its start: half revolution and values from its node.
    pub fn points(&self, sig12: [f64; 2]) -> [(i64, Arc); 2] {
        let (mut ssig, mut csig) = ([0.0; 8], [1.0; 8]);
        let mut m = [0; 2];
        for i in 0..2 {
            if sig12[i].is_finite() {
                let x = self.arcs[START].x + sig12[i];
                let turns = f_rint(x / PI);
                let offset = (x - turns * PI) - turns * PI_LO;
                (ssig[i], csig[i]) = (f_sin(offset), f_cos(offset).max(0.0));
                m[i] = turns as i64;
            }
        }
        let mut at = Self {
            arcs: [Arc::default(); 8],
            ..*self
        };
        at.fill_arcs(&ssig, &csig, None);
        [(m[0], at.arcs[0]), (m[1], at.arcs[1])]
    }

    /// Start of the geodesic, seen from its node.
    pub fn start(&self) -> &Arc {
        &self.arcs[START]
    }

    /// Position and both lengths of up to eight crossings. The second array contains their
    /// distances from the loxodrome (m) according to the closed-form equations of both curves.
    ///
    /// Next to a triple crossing the samples can miss a crossing by some micrometers. The distance from
    /// the loxodrome then leads to a better place. No crossing is lost in this way.
    pub fn hits(&self, crossings: &[Crossing]) -> ([GeodRhumbHit; 8], [f64; 8]) {
        let (mut hits, mut gaps) = self.positions(crossings);
        for (j, crossing) in crossings.iter().enumerate() {
            let mut crossing = *crossing;
            for _ in 0..3 {
                let limit = residual_limit(hits[j].s_geod, hits[j].s_rhumb);
                if gaps[j].is_nan() || gaps[j].abs() <= limit {
                    break;
                }
                let Some(chi) = self.closer(&crossing, gaps[j]) else {
                    break;
                };
                crossing.chi = chi;
                let (hit, gap) = self.positions(core::slice::from_ref(&crossing));
                if gap[0].is_nan() || gap[0].abs() >= gaps[j].abs() {
                    break;
                }
                (hits[j], gaps[j]) = (hit[0], gap[0]);
            }
            gaps[j] = gaps[j].abs();
        }
        (hits, gaps)
    }

    /// The angle from the vertex at which the geodesic meets the loxodrome, from a point at the signed
    /// distance `gap` (m) from it. As in Theorem 9 the step is the quotient of two Taylor coefficients of
    /// the reciprocal of the distance. Returns `None` if the step would be large.
    fn closer(&self, c: &Crossing, gap: f64) -> Option<f64> {
        let dir = if c.ahead { 1.0 } else { -1.0 };
        // Sine and cosine of the arc from the node
        let (sin, cos) = (dir * f_cos(c.chi), f_sin(c.chi));
        let (c0, s0) = (self.c0, self.s0);
        let square = c0 * cos * (c0 * cos) + s0 * s0;
        let cosine = f_sqrt(square);
        // The distance on the Mercator map and its Taylor coefficients in the arc
        let climb = self.s_r * self.north * parity(c.m) * c0;
        let rate = self.c_r * self.east * s0 - climb * cos;
        let change = -2.0 * c0 * c0 * sin * cos;
        let w = f_sqrt(1.0 - self.e2 * square) / square;
        let first = w * rate;
        let second = 0.5 * w * (climb * sin - rate * change / square);
        let to = -gap / (self.a * cosine);
        let step = to * first / (first * first + second * to);
        (step.abs() <= 1e-3 * cosine).then_some(c.chi - dir * step)
    }

    /// The results of [`Self::hits`] for exactly these angles, with signed distances.
    fn positions(&self, crossings: &[Crossing]) -> ([GeodRhumbHit; 8], [f64; 8]) {
        let mut input = [[0.0; 8]; 5];
        for (j, c) in crossings.iter().enumerate() {
            input[0][j] = c.chi;
            input[1][j] = c.n;
            input[2][j] = c.m as f64;
            input[3][j] = if c.ahead { 1.0 } else { -1.0 };
            input[4][j] = self.north * parity(c.m);
        }
        let mut out = [[0.0; 8]; 5];
        dispatch(HitKernel {
            pair: self,
            len: crossings.len(),
            chi: &input[0],
            n: &input[1],
            m: &input[2],
            dir: &input[3],
            sign: &input[4],
            out: &mut out,
        });
        let mut hits = [GeodRhumbHit::NAN; 8];
        for (j, hit) in hits[..crossings.len()].iter_mut().enumerate() {
            *hit = GeodRhumbHit {
                lat: out[0][j],
                lon: out[1][j],
                s_geod: out[2][j],
                s_rhumb: out[3][j],
            };
        }
        (hits, out[4])
    }

    /// `F` at a point given by its half revolution `m`, longitude from the node, and isometric
    /// latitude. Whole turns are removed before anything is rounded.
    pub fn residual(&self, m: i64, lam: f64, psi: f64, n: f64) -> f64 {
        let half_turns = m as f64 - 2.0 * n;
        let (mut sum, mut low) = two_prod(half_turns, PI);
        low += half_turns * PI_LO;
        for term in [
            lam,
            -self.arcs[START].lam,
            -self.lam0,
            -self.tan * (psi - self.psi0),
            m as f64 * self.lam_excess,
        ] {
            let next = sum + term;
            let back = next - sum;
            low += (sum - (next - back)) + (term - back);
            sum = next;
        }
        sum + low
    }

    /// Unwrapped longitude from the start of the geodesic.
    pub fn longitude(&self, m: i64, lam: f64) -> f64 {
        (m as f64 * (PI + self.lam_excess) - self.arcs[START].lam) + lam
    }

    /// Sheet coordinate `K`: the loxodrome crosses the point on the sheet `n = K`.
    pub fn sheet(&self, m: i64, lam: f64, psi: f64) -> f64 {
        ((self.longitude(m, lam) - self.lam0) - self.tan * (psi - self.psi0)) * (1.0 / TAU)
    }

    /// Standard quarter turn of the half revolution `m`.
    pub fn side(&self, m: i64) -> Side {
        if (parity(m) > 0.0) == (self.tan >= 0.0) {
            Side::Folded
        } else {
            Side::Plain
        }
    }

    /// Point of contact at the critical arc on the given side of the node.
    pub fn contact(&self, m: i64, ahead: bool, n: f64) -> Crossing {
        Crossing {
            m,
            ahead,
            chi: FRAC_PI_2 - self.arcs[CRITICAL].x,
            n,
        }
    }
}

/// `(-1)^m`.
#[inline(always)]
pub(super) fn parity(m: i64) -> f64 {
    if m & 1 == 0 { 1.0 } else { -1.0 }
}

impl QuarterTurn {
    const EMPTY: Self = Self {
        c0: 0.0,
        t2: 0.0,
        k: 0.0,
        one_plus_k: 0.0,
        one_minus_k2: 0.0,
        tan: 0.0,
        a3: 0.0,
        c3: [0.0; 5],
        iso: [0.0; 8],
        variable: Variable::Residual,
        scale: 1.0,
        pc: 0.0,
        vertex: Reference::EMPTY,
        node: Reference::EMPTY,
        critical: Reference::EMPTY,
        offset_vertex: 0.0,
        offset_node: [0.0; 2],
        windows: 1,
        half: 0.0,
        growth: 1.0,
        critical_window: 0,
    };

    fn new(pair: &CrossingPair) -> Self {
        let (s0, c0) = (pair.s0, pair.c0);
        let t = s0 / (1.0 + c0);
        let k = t * t;
        let one_plus_c0 = 1.0 + c0;
        let c = &pair.c3;
        let tan = pair.tan.abs();
        let vertex = &pair.arcs[VERTEX];

        // Windows of equal length on 0 <= u <= log(cot(alpha_0 / 4))
        let length = f_ln((1.0 + f_sqrt(1.0 + k)) / t);
        let windows = (f_ceil(length / WINDOW_MAX) as usize).clamp(1, MAX_WINDOWS);
        let growth = f_exp(0.5 * length / windows as f64);

        let mut q = Self {
            c0,
            t2: 2.0 * t,
            k,
            one_plus_k: 1.0 + k,
            one_minus_k2: 4.0 * c0 / (one_plus_c0 * one_plus_c0),
            tan,
            a3: pair.a3,
            c3: [-c[0], c[1], -c[2], c[3], -c[4]],
            iso: pair.iso,
            windows,
            half: (growth - 1.0) / (growth + 1.0),
            growth,
            ..Self::EMPTY
        };
        q.vertex.ellipsoidal_psi = vertex.psi_series;
        q.node = Reference {
            p: 1.0 / t,
            a: 0.0,
            b: 1.0 + k,
            c: 1.0 + 1.0 / k,
            ellipsoidal_lam: FRAC_PI_2,
            ellipsoidal_psi: 0.0,
        };

        let quarter = vertex.lam;
        if pair.has_critical {
            let arc = &pair.arcs[CRITICAL];
            q.variable = Variable::CubicFolded;
            q.scale = (tan * arc.psi - arc.lam).abs().max(MIN_SCALE);
            // tan(chi_c / 2) = sin(chi_c) / (1 + cos(chi_c)), chi_c = pi / 2 - sigma_c
            let (ssig, csig) = (arc.sbet / c0, s0 / (tan * c0));
            let half_tan = csig / (1.0 + ssig);
            q.pc = half_tan / t;
            q.critical = Reference {
                p: q.pc,
                a: (1.0 - half_tan) * (1.0 + half_tan),
                b: 1.0 + k * half_tan * half_tan,
                c: 1.0 + q.pc * q.pc,
                ellipsoidal_lam: FRAC_PI_2 - arc.lam_series,
                ellipsoidal_psi: arc.psi_series,
            };
            q.offset_vertex = (quarter - arc.lam) - tan * (vertex.psi - arc.psi);
            q.offset_node = [
                tan * arc.psi - arc.lam,
                tan * arc.psi + (2.0 * quarter - arc.lam),
            ];
        } else if tan > FRAC_2_PI * f_asinh(s0 / c0) {
            q.variable = Variable::CubicMonotone;
            q.scale = q.imaginary_critical_value(s0).max(MIN_SCALE);
            q.offset_vertex = quarter - tan * vertex.psi;
            q.offset_node = [0.0, 2.0 * quarter];
        }
        q
    }

    /// `F / i` at the critical arcs `sigma = +-i y`, `cosh(y) = tan(alpha_0) / |T|`, of a flat
    /// loxodrome.
    ///
    /// Near triple contact it is a small difference of small numbers, so every term keeps its
    /// relative precision.
    fn imaginary_critical_value(&self, s0: f64) -> f64 {
        let r = self.tan * self.c0;
        let rho = r / s0;
        let th = f_sqrt(((s0 - r) * (s0 + r)).max(0.0)) / s0;
        // y = atanh(th), and atanh(s0 th) with 1 - s0 th = (1 - s0) + s0 (1 - th) free of
        // cancellation
        let e = (1.0 + th) / rho;
        let (y, lam_sphere) = if th < 0.5 {
            (f_atanh(th), f_atanh(s0 * th))
        } else {
            let gap = self.c0 * self.c0 / (1.0 + s0) + s0 * (rho * rho / (1.0 + th));
            (f_ln(e), 0.5 * f_ln((1.0 + s0 * th) / gap))
        };
        // longitude: atanh(s0 th) + a3 (y + sum c3 sinh(2 l y)); the signs of the stored c3
        // alternate
        let mut series = y;
        let (e2, mut power, mut sign) = (e * e, 1.0, -1.0);
        for c in &self.c3 {
            power *= e2;
            series += sign * c * 0.5 * (power - 1.0 / power);
            sign = -sign;
        }
        // isometric latitude: atan(z) - sum iso (-1)^i z^(2i+1), z = c0 sinh(y)
        let z = th * s0 / self.tan;
        let mut poly = 0.0;
        for c in self.iso.iter().rev() {
            poly = c - poly * z * z;
        }
        lam_sphere + self.a3 * series - self.tan * (f_atan2(z, 1.0) - z * poly)
    }
}

impl Reference {
    const EMPTY: Self = Self {
        p: 0.0,
        a: 1.0,
        b: 1.0,
        c: 1.0,
        ellipsoidal_lam: 0.0,
        ellipsoidal_psi: 0.0,
    };

    /// The mirror image on the other side of the vertex.
    fn mirrored(&self) -> Self {
        Self {
            p: -self.p,
            ellipsoidal_lam: -self.ellipsoidal_lam,
            ..*self
        }
    }
}

// ---------------------------------------------------------------------------
// Crossings
// ---------------------------------------------------------------------------

impl CrossingSamples {
    /// Empty working memory.
    pub const fn new() -> Self {
        Self {
            turn: QuarterTurn::EMPTY,
            windows: [[Window::EMPTY; SLOTS]; 2],
            tags: [[0; SLOTS]; 2],
            edges: [1.0; MAX_WINDOWS],
            keys: [[0.0; MAX_WINDOWS]; 2],
            keyed: [false; 2],
        }
    }

    /// Discards all samples and prepares the quarter turns of a new pair.
    pub(super) fn start(&mut self, pair: &CrossingPair) {
        self.turn = QuarterTurn::new(pair);
        self.tags = [[0; SLOTS]; 2];
        self.keyed = [false; 2];
        let q = &mut self.turn;
        let ratio = q.growth * q.growth;
        let mut r = 1.0;
        q.critical_window = 0;
        for (i, edge) in self.edges[..q.windows].iter_mut().enumerate() {
            *edge = r;
            // the critical arc lies beyond this end if sinh(u) = (r - 1/r) / 2 is smaller
            if r * r - 1.0 < 2.0 * r * q.pc {
                q.critical_window = i as isize;
            }
            r *= ratio;
        }
    }

    /// The crossing on the sheet `n`, on the quarter turn that begins at the node of the half
    /// revolution `m` and goes forward (`ahead`) or backward along the geodesic. `inner` selects
    /// the part between the node and the critical arc, where there is one.
    pub(super) fn crossing(
        &mut self,
        pair: &CrossingPair,
        m: i64,
        ahead: bool,
        inner: bool,
        n: f64,
    ) -> Crossing {
        let side = pair.side(m);
        let dir = if ahead { 1.0 } else { -1.0 };
        let vertex = if ahead { m } else { m - 1 };
        let sign = -parity(vertex) * if pair.tan >= 0.0 { 1.0 } else { -1.0 };
        let folded = side == Side::Folded && self.turn.variable == Variable::CubicFolded;
        let at = |place: Place| -> f64 {
            sign * match place {
                Place::Vertex => {
                    let arc = &pair.arcs[VERTEX];
                    pair.residual(vertex, arc.lam, parity(vertex) * arc.psi, n)
                }
                Place::Node => pair.residual(m, 0.0, 0.0, n),
                Place::Critical => {
                    let arc = &pair.arcs[CRITICAL];
                    pair.residual(m, dir * arc.lam, dir * parity(m) * arc.psi, n)
                }
            }
        };

        // Window, from a function of F that grows with the distance from the vertex
        let (seen, value) = if folded {
            (Place::Critical, at(Place::Critical))
        } else {
            (Place::Vertex, at(Place::Vertex))
        };
        let key = if folded {
            if inner { value.abs() } else { -value.abs() }
        } else if side == Side::Folded {
            -value
        } else {
            value
        };
        let index = self.find(side, key);
        let window = self.window(side, index);
        let v = if window.place == seen {
            value
        } else {
            at(window.place)
        };
        let chi = dispatch(QuotientKernel {
            turn: &self.turn,
            window: &self.windows[side as usize][index % SLOTS],
            v,
            inner: folded && inner,
        });
        Crossing { m, ahead, chi, n }
    }

    /// Index of the window whose ends enclose the key.
    fn find(&mut self, side: Side, key: f64) -> usize {
        let i = side as usize;
        if !self.keyed[i] {
            dispatch(KeyKernel {
                turn: &self.turn,
                edges: &self.edges,
                side,
                keys: &mut self.keys[i],
            });
            self.keyed[i] = true;
        }
        let inner_ends = &self.keys[i][1..self.turn.windows];
        inner_ends.iter().take_while(|&&k| k < key).count()
    }

    /// The samples of a window, computed at its first use.
    fn window(&mut self, side: Side, index: usize) -> &Window {
        let (i, slot) = (side as usize, index % SLOTS);
        if self.tags[i][slot] != index as u32 + 1 {
            self.tags[i][slot] = index as u32 + 1;
            let q = &self.turn;
            let folded = side == Side::Folded && q.variable == Variable::CubicFolded;
            let place = if folded && (index as isize - q.critical_window).abs() <= 1 {
                Place::Critical
            } else if 2 * index < q.windows {
                Place::Vertex
            } else {
                Place::Node
            };
            let (reference, offset) = match place {
                Place::Critical => (q.critical, 0.0),
                Place::Vertex => (q.vertex, q.offset_vertex),
                Place::Node if side == Side::Folded => (q.node, q.offset_node[0]),
                Place::Node => (q.node.mirrored(), q.offset_node[1]),
            };
            let window = &mut self.windows[i][slot];
            window.place = place;
            window.offset = offset;
            dispatch(FillKernel {
                turn: q,
                reference: &reference,
                middle: self.edges[index] * q.growth,
                side,
                window,
            });
        }
        &self.windows[i][slot]
    }
}

impl Default for CrossingSamples {
    fn default() -> Self {
        Self::new()
    }
}
