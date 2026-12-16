//! Native Rust WGS84 geodesic and rhumb cross-track / along-track solvers (`(xtd, atd)`).
//!
//! Conventions & preserved edge-case invariants:
//! - `xtd` (meters) is signed WGS84 geodesic distance from the reference line/segment to
//!   the query point: **positive to starboard (right)**, **negative to port (left)**,
//!   canonical `+0.0`.
//! - `atd` (meters) is signed along-track distance along the reference geodesic or rhumb line
//!   from `(lat1, lon1)` to the closest intercept point, canonical `+0.0`.
//! - Coincident with P1 -> `(0.0, 0.0)`; coincident with P2 -> `(0.0, s12)`.
//! - Invalid domain inputs or zero-length/degenerate legs -> `(NaN, NaN)`.
//! - `clamp = true`: intercepts outside `[0, s12]` always compare BOTH endpoints
//!   (`min(d_geod(P1, P3), d_geod(P2, P3))`) for the trans-oceanic nearer-endpoint safeguard.
//! - Rhumb cross-track B2 polar pullback: oblique rhumb spirals pull back `1e-12 rad`
//!   (~6 micrometers) in rectifying latitude so polar anchors remain finite and never drop.

use crate::constants::{DEG2RAD, WGS84_RQ};
use crate::geodesic::scalar::{geodesic_distance_scalar, geodesic_inverse_scalar};
use crate::geometry::{R_MEAN_WGS84, Wgs84GeodLine};
use crate::math::{ang_diff, canon_zero, f_atan2, f_cos, f_sin, rem360_ieee};
use crate::pool::{ExecOpts, run_with_opts};
use crate::rhumb::scalar::{PrecompWgs84Vertex, inv_from_precomp, rhumb_inverse_scalar};
use crate::table::{RHUMB_LINE_LEN, pack_rhumb_line, rhumb_line_pos_scalar};

const XTD_SCAN_POINTS: [f64; 8] = [
    -20_000_000.0,
    -15_000_000.0,
    -10_000_000.0,
    -5_000_000.0,
    5_000_000.0,
    10_000_000.0,
    15_000_000.0,
    20_000_000.0,
];

const MAX_STEP_M: f64 = 5_000_000.0;

#[inline(always)]
fn wrap_daz_180(az_p3: f64, az_line: f64) -> f64 {
    let mut d = az_p3 - az_line;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d
}

// ---------------------------------------------------------------------------
// Pre-solved Geodesic Leg (hoisted for 1->K cross-track & nearest_on_path)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
pub(crate) struct GeodLeg {
    pub(crate) lat1: f64,
    pub(crate) lon1: f64,
    pub(crate) lat2: f64,
    pub(crate) lon2: f64,
    pub(crate) az1: f64,
    pub(crate) s12: f64,
    line: Wgs84GeodLine,
}

impl GeodLeg {
    #[inline]
    pub(crate) fn from_endpoints(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> Option<Self> {
        if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
            return None;
        }
        let (az1, _, s12) = geodesic_inverse_scalar(lat1, lon1, lat2, lon2);
        if !(s12 > 0.0 && s12.is_finite() && az1.is_finite()) {
            return None;
        }
        let line = Wgs84GeodLine::new(lat1, lon1, az1);
        Some(Self {
            lat1,
            lon1,
            lat2,
            lon2,
            az1,
            s12,
            line,
        })
    }

    #[inline(always)]
    fn eval(&self, s: f64, lat3: f64, lon3: f64) -> (f64, f64, f64) {
        let (plat, plon, az_line) = self.line.position_scalar(s);
        let (az_p3, _, r) = geodesic_inverse_scalar(plat, plon, lat3, lon3);
        if r == 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let d_az = wrap_daz_180(az_p3, az_line);
        (r, d_az, f_cos(d_az * DEG2RAD))
    }

    #[inline]
    pub(crate) fn cross_track(&self, lat3: f64, lon3: f64, clamp: bool) -> (f64, f64) {
        if !(lat3.abs() <= 90.0 && lon3.is_finite()) {
            return (f64::NAN, f64::NAN);
        }

        let (az13, _, s13) = geodesic_inverse_scalar(self.lat1, self.lon1, lat3, lon3);
        if s13 == 0.0 {
            return (0.0, 0.0);
        }
        if lat3 == self.lat2 && (self.lat2.abs() == 90.0 || ang_diff(self.lon2, lon3) == 0.0) {
            return (0.0, canon_zero(self.s12));
        }

        let d_az0 = rem360_ieee(az13 - self.az1);
        let cos0 = f_cos(d_az0 * DEG2RAD);
        let sig13 = s13 / R_MEAN_WGS84;
        let s_sph = R_MEAN_WGS84 * f_atan2(f_sin(sig13) * cos0, f_cos(sig13));

        let (mut s, mut r, mut d_az, mut f) = if s13 < 5_000_000.0 {
            let (r0, daz0, f0) = self.eval(s_sph, lat3, lon3);
            if r0 > s13 + 1e-9 {
                let mut best = (0.0, s13, d_az0, cos0);
                for sc in XTD_SCAN_POINTS {
                    let (rc, dazc, fc) = self.eval(sc, lat3, lon3);
                    if rc < best.1 {
                        best = (sc, rc, dazc, fc);
                    }
                }
                best
            } else {
                (s_sph, r0, daz0, f0)
            }
        } else {
            let (r0, daz0, f0) = self.eval(s_sph, lat3, lon3);
            let mut best = (s_sph, r0, daz0, f0);
            if s13 < best.1 {
                best = (0.0, s13, d_az0, cos0);
            }
            for sc in XTD_SCAN_POINTS {
                let (rc, dazc, fc) = self.eval(sc, lat3, lon3);
                if rc < best.1 {
                    best = (sc, rc, dazc, fc);
                }
            }
            best
        };

        if r == 0.0 {
            if !clamp || (0.0 <= s && s <= self.s12) {
                return (0.0, canon_zero(s));
            }
            let d2_on = geodesic_distance_scalar(self.lat2, self.lon2, lat3, lon3);
            if s13 <= d2_on {
                return (canon_zero(s13), 0.0);
            }
            return (canon_zero(d2_on), canon_zero(self.s12));
        }

        // Safeguarded spherical Newton + secant/bisection on f(s) = cos(d_az) = -dr/ds.
        let mut s_pos = if f > 0.0 { s } else { f64::NAN };
        let mut s_neg = if f < 0.0 { s } else { f64::NAN };
        let mut prev_s = f64::NAN;
        let mut prev_f = f64::NAN;

        for _ in 0..32 {
            if r == 0.0 || f.abs() <= 1e-15 || (r < 5_000_000.0 && (r * f).abs() <= 1e-10) {
                break;
            }

            let mut step = f64::NAN;
            if prev_s.is_finite() && prev_f != f && s != prev_s {
                let slope = (f - prev_f) / (s - prev_s);
                if slope < -1e-15 {
                    step = -f / slope;
                }
            }

            if !step.is_finite() {
                let sig = r / R_MEAN_WGS84;
                let c_sig = f_cos(sig);
                step = if c_sig > 0.1 {
                    R_MEAN_WGS84 * f_atan2(f_sin(sig) * f, c_sig)
                } else {
                    r * f
                };
            }

            step = step.clamp(-MAX_STEP_M, MAX_STEP_M);

            let mut s_new = s + step;
            if s_pos.is_finite()
                && s_neg.is_finite()
                && s_pos < s_neg
                && !(s_pos < s_new && s_new < s_neg)
            {
                s_new = 0.5 * (s_pos + s_neg);
                step = s_new - s;
            }

            if step.abs() <= 1e-10 {
                break;
            }

            let (r_new, daz_new, f_new) = self.eval(s_new, lat3, lon3);
            if !r_new.is_finite() {
                break;
            }

            if f_new > 0.0
                && (!s_pos.is_finite() || (s_new > s_pos && (!s_neg.is_finite() || s_new < s_neg)))
            {
                s_pos = s_new;
            } else if f_new < 0.0
                && (!s_neg.is_finite() || (s_new < s_neg && (!s_pos.is_finite() || s_new > s_pos)))
            {
                s_neg = s_new;
            }

            if r_new < r || (r_new <= r + 1e-9 * r.max(1.0) && f_new.abs() < f.abs()) {
                prev_s = s;
                prev_f = f;
                s = s_new;
                r = r_new;
                d_az = daz_new;
                f = f_new;
            } else {
                let s_try = if s_pos.is_finite() && s_neg.is_finite() && s_pos < s_neg {
                    0.5 * (s_pos + s_neg)
                } else {
                    s + 0.5 * step
                };
                if (s_try - s).abs() <= 1e-10 {
                    break;
                }
                let (r_try, daz_try, f_try) = self.eval(s_try, lat3, lon3);
                if !r_try.is_finite() {
                    break;
                }
                if f_try > 0.0
                    && (!s_pos.is_finite()
                        || (s_try > s_pos && (!s_neg.is_finite() || s_try < s_neg)))
                {
                    s_pos = s_try;
                } else if f_try < 0.0
                    && (!s_neg.is_finite()
                        || (s_try < s_neg && (!s_pos.is_finite() || s_try > s_pos)))
                {
                    s_neg = s_try;
                }
                if r_try < r || (r_try <= r + 1e-9 * r.max(1.0) && f_try.abs() < f.abs()) {
                    prev_s = s;
                    prev_f = f;
                    s = s_try;
                    r = r_try;
                    d_az = daz_try;
                    f = f_try;
                } else {
                    prev_s = s_try;
                    prev_f = f_try;
                }
            }
        }

        let xtd = if r == 0.0 {
            0.0
        } else {
            canon_zero(if d_az >= 0.0 { r } else { -r })
        };
        let atd = canon_zero(s);

        if clamp && (atd < 0.0 || atd > self.s12) {
            // Trans-oceanic safeguard: always compare BOTH segment endpoints.
            let d2 = geodesic_distance_scalar(self.lat2, self.lon2, lat3, lon3);
            let (d_min, atd_c) = if s13 <= d2 {
                (s13, 0.0)
            } else {
                (d2, canon_zero(self.s12))
            };
            if d_min == 0.0 {
                return (0.0, atd_c);
            }
            let xtd_c = if xtd != 0.0 {
                d_min.copysign(xtd)
            } else {
                d_min
            };
            return (canon_zero(xtd_c), atd_c);
        }

        (xtd, atd)
    }
}

/// Compute scalar signed WGS84 geodesic cross-track and along-track distance `(xtd, atd)`.
#[inline]
pub fn geodesic_cross_track_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    clamp: bool,
) -> (f64, f64) {
    match GeodLeg::from_endpoints(lat1, lon1, lat2, lon2) {
        Some(leg) => leg.cross_track(lat3, lon3, clamp),
        None => (f64::NAN, f64::NAN),
    }
}

/// Hoisted `1 -> K` WGS84 geodesic cross-track sharing one reference leg across all queries.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_cross_track_hoisted(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: &[f64],
    lon3: &[f64],
    clamp: bool,
    out_xtd: &mut [f64],
    out_atd: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat3
        .len()
        .min(lon3.len())
        .min(out_xtd.len())
        .min(out_atd.len());
    if n == 0 {
        return;
    }

    let Some(leg) = GeodLeg::from_endpoints(lat1, lon1, lat2, lon2) else {
        out_xtd[..n].fill(f64::NAN);
        out_atd[..n].fill(f64::NAN);
        return;
    };

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_xtd[..n]
                .par_chunks_mut(tile)
                .zip(out_atd[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (x_blk, a_blk))| {
                    let base = c * tile;
                    for j in 0..x_blk.len() {
                        let i = base + j;
                        let (x, a) = leg.cross_track(lat3[i], lon3[i], clamp);
                        x_blk[j] = x;
                        a_blk[j] = a;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (x, a) = leg.cross_track(lat3[i], lon3[i], clamp);
            out_xtd[i] = x;
            out_atd[i] = a;
        }
    });
}

/// General `N`-to-`N` WGS84 geodesic cross-track batch (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_cross_track_batch(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    lat3: &[f64],
    lon3: &[f64],
    clamp: bool,
    out_xtd: &mut [f64],
    out_atd: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(lat3.len())
        .min(lon3.len())
        .min(out_xtd.len())
        .min(out_atd.len());
    if n == 0 {
        return;
    }

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_xtd[..n]
                .par_chunks_mut(tile)
                .zip(out_atd[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (x_blk, a_blk))| {
                    let base = c * tile;
                    for j in 0..x_blk.len() {
                        let i = base + j;
                        let (x, a) = geodesic_cross_track_scalar(
                            lat1[i], lon1[i], lat2[i], lon2[i], lat3[i], lon3[i], clamp,
                        );
                        x_blk[j] = x;
                        a_blk[j] = a;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (x, a) = geodesic_cross_track_scalar(
                lat1[i], lon1[i], lat2[i], lon2[i], lat3[i], lon3[i], clamp,
            );
            out_xtd[i] = x;
            out_atd[i] = a;
        }
    });
}

// ---------------------------------------------------------------------------
// Pre-solved Rhumb Leg (hoisted for 1->K cross-track & nearest_on_path)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
pub(crate) struct RhumbLeg {
    pub(crate) lat1: f64,
    pub(crate) lon1: f64,
    pub(crate) lat2: f64,
    pub(crate) lon2: f64,
    pub(crate) azi: f64,
    pub(crate) s12: f64,
    state: [f64; RHUMB_LINE_LEN],
    v1: PrecompWgs84Vertex,
}

impl RhumbLeg {
    #[inline]
    pub(crate) fn from_endpoints(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> Option<Self> {
        if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
            return None;
        }
        let (azi, s12) = rhumb_inverse_scalar(lat1, lon1, lat2, lon2);
        if !(s12 > 0.0 && s12.is_finite() && azi.is_finite()) {
            return None;
        }
        let state = pack_rhumb_line(lat1, lon1, azi);
        if !state[1].is_finite() {
            return None;
        }
        let v1 = PrecompWgs84Vertex::new(lat1, lon1);
        Some(Self {
            lat1,
            lon1,
            lat2,
            lon2,
            azi,
            s12,
            state,
            v1,
        })
    }

    /// B2 polar pullback bounds `[s_pole_lo, s_pole_hi]` along the rhumb line.
    ///
    /// Meridional lines reach exact poles with finite longitude; oblique spirals pull back
    /// by `1e-12 rad` (~6 micrometers) in rectifying latitude so polar anchors always
    /// evaluate to finite `(lat, lon)`.
    #[inline]
    fn pole_bounds(&self) -> (f64, f64) {
        let c_azi = self.state[4];
        let is_merid = self.state[15] != 0.0;
        let mut dn = self.state[11];
        let mut ds = self.state[12];
        if !is_merid {
            dn = (dn - 1e-12).max(0.0);
            ds = (ds - 1e-12).max(0.0);
        }
        if c_azi > 0.0 {
            (-(ds * WGS84_RQ) / c_azi, (dn * WGS84_RQ) / c_azi)
        } else {
            (-(dn * WGS84_RQ) / (-c_azi), (ds * WGS84_RQ) / (-c_azi))
        }
    }

    #[inline(always)]
    fn eval(&self, s: f64, lat3: f64, lon3: f64) -> (f64, f64, f64) {
        let (plat, plon) = rhumb_line_pos_scalar(s, &self.state);
        if !(plat.is_finite() && plon.is_finite()) {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        let (az_p3, _, r) = geodesic_inverse_scalar(plat, plon, lat3, lon3);
        if r == 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let d_az = rem360_ieee(az_p3 - self.azi);
        (r, d_az, f_cos(d_az * DEG2RAD))
    }

    #[inline]
    fn clamp_result(&self, lat3: f64, lon3: f64, xtd: f64) -> (f64, f64) {
        let d1 = geodesic_distance_scalar(self.lat1, self.lon1, lat3, lon3);
        let d2 = geodesic_distance_scalar(self.lat2, self.lon2, lat3, lon3);
        let (d_min, atd_c) = if d1 <= d2 {
            (d1, 0.0)
        } else {
            (d2, canon_zero(self.s12))
        };
        if d_min == 0.0 {
            return (0.0, atd_c);
        }
        let xtd_c = if xtd != 0.0 {
            d_min.copysign(xtd)
        } else {
            d_min
        };
        (canon_zero(xtd_c), atd_c)
    }

    /// Full 5-anchor + bracketed bisection fallback solver for far/polar/steep rhumb lanes.
    fn cross_track_full(
        &self,
        lat3: f64,
        lon3: f64,
        az13: f64,
        s13: f64,
        clamp: bool,
    ) -> (f64, f64) {
        let (mut s_pole_lo, mut s_pole_hi) = self.pole_bounds();
        let p_hi = rhumb_line_pos_scalar(s_pole_hi, &self.state);
        if !(p_hi.0.is_finite() && p_hi.1.is_finite()) {
            s_pole_hi *= 1.0 - 1e-12;
        }
        let p_lo = rhumb_line_pos_scalar(s_pole_lo, &self.state);
        if !(p_lo.0.is_finite() && p_lo.1.is_finite()) {
            s_pole_lo *= 1.0 - 1e-12;
        }

        let s_seed = (s13 * f_cos((az13 - self.azi) * DEG2RAD)).clamp(s_pole_lo, s_pole_hi);
        let (r0, daz0, f0) = self.eval(s_seed, lat3, lon3);
        let mut best = if r0.is_finite() {
            (s_seed, r0, daz0, f0)
        } else {
            let (r_zero, daz_zero, f_zero) = self.eval(0.0, lat3, lon3);
            (0.0, r_zero, daz_zero, f_zero)
        };

        for sc in [0.0, 0.5 * self.s12, self.s12, s_pole_lo, s_pole_hi] {
            if sc < s_pole_lo || sc > s_pole_hi {
                continue;
            }
            let (rc, dazc, fc) = self.eval(sc, lat3, lon3);
            if rc.is_finite() && (!best.1.is_finite() || rc < best.1) {
                best = (sc, rc, dazc, fc);
            }
        }

        let (mut s, mut r_cur, mut d_az, mut f) = best;
        if r_cur == 0.0 {
            if !clamp || (0.0 <= s && s <= self.s12) {
                return (0.0, canon_zero(s));
            }
            return self.clamp_result(lat3, lon3, 0.0);
        }

        let mut s_pos = if f > 0.0 { s } else { f64::NAN };
        let mut s_neg = if f < 0.0 { s } else { f64::NAN };
        let mut prev_s = f64::NAN;
        let mut prev_f = f64::NAN;

        for _ in 0..36 {
            if r_cur == 0.0
                || f.abs() <= 1e-14
                || (r_cur < 5_000_000.0 && (r_cur * f).abs() <= (1e-15 * r_cur).max(1e-10))
            {
                break;
            }
            if (s >= s_pole_hi && f > 0.0) || (s <= s_pole_lo && f < 0.0) {
                break;
            }

            let mut step = f64::NAN;
            if prev_s.is_finite() && prev_f != f && s != prev_s {
                let slope = (f - prev_f) / (s - prev_s);
                if slope < -1e-15 {
                    step = -f / slope;
                }
            }
            if !step.is_finite() {
                let sig = r_cur / R_MEAN_WGS84;
                let c_sig = f_cos(sig);
                step = if c_sig > 0.1 {
                    R_MEAN_WGS84 * f_atan2(f_sin(sig) * f, c_sig)
                } else {
                    r_cur * f
                };
            }
            step = step.clamp(-MAX_STEP_M, MAX_STEP_M);

            let mut s_new = (s + step).clamp(s_pole_lo, s_pole_hi);
            if s_pos.is_finite()
                && s_neg.is_finite()
                && s_pos < s_neg
                && !(s_pos < s_new && s_new < s_neg)
            {
                s_new = 0.5 * (s_pos + s_neg);
            }
            step = s_new - s;
            if step.abs() <= 1e-10 {
                break;
            }

            let (mut r_new, mut daz_new, mut f_new) = self.eval(s_new, lat3, lon3);
            if !r_new.is_finite() {
                s_new = s + 0.5 * step;
                let retry = self.eval(s_new, lat3, lon3);
                r_new = retry.0;
                daz_new = retry.1;
                f_new = retry.2;
                if !r_new.is_finite() {
                    break;
                }
            }

            if f_new > 0.0
                && (!s_pos.is_finite() || (s_new > s_pos && (!s_neg.is_finite() || s_new < s_neg)))
            {
                s_pos = s_new;
            } else if f_new < 0.0
                && (!s_neg.is_finite() || (s_new < s_neg && (!s_pos.is_finite() || s_new > s_pos)))
            {
                s_neg = s_new;
            }

            if r_new < r_cur || (r_new <= r_cur + 1e-9 * r_cur.max(1.0) && f_new.abs() < f.abs()) {
                prev_s = s;
                prev_f = f;
                s = s_new;
                r_cur = r_new;
                d_az = daz_new;
                f = f_new;
            } else {
                let s_try = if s_pos.is_finite() && s_neg.is_finite() && s_pos < s_neg {
                    0.5 * (s_pos + s_neg)
                } else {
                    s + 0.5 * step
                };
                if (s_try - s).abs() <= 1e-10 {
                    break;
                }
                let (r_try, daz_try, f_try) = self.eval(s_try, lat3, lon3);
                if !r_try.is_finite() {
                    break;
                }
                if f_try > 0.0
                    && (!s_pos.is_finite()
                        || (s_try > s_pos && (!s_neg.is_finite() || s_try < s_neg)))
                {
                    s_pos = s_try;
                } else if f_try < 0.0
                    && (!s_neg.is_finite()
                        || (s_try < s_neg && (!s_pos.is_finite() || s_try > s_pos)))
                {
                    s_neg = s_try;
                }
                if r_try < r_cur
                    || (r_try <= r_cur + 1e-9 * r_cur.max(1.0) && f_try.abs() < f.abs())
                {
                    prev_s = s;
                    prev_f = f;
                    s = s_try;
                    r_cur = r_try;
                    d_az = daz_try;
                    f = f_try;
                } else {
                    prev_s = s_try;
                    prev_f = f_try;
                }
            }
        }

        let xtd = if r_cur == 0.0 {
            0.0
        } else {
            canon_zero(if d_az >= 0.0 { r_cur } else { -r_cur })
        };
        let atd = canon_zero(s);

        if clamp && (atd < 0.0 || atd > self.s12) {
            return self.clamp_result(lat3, lon3, xtd);
        }
        (xtd, atd)
    }

    #[inline]
    pub(crate) fn cross_track(&self, lat3: f64, lon3: f64, clamp: bool) -> (f64, f64) {
        if !(lat3.abs() <= 90.0 && lon3.is_finite()) {
            return (f64::NAN, f64::NAN);
        }

        if lat3 == self.lat1 && (self.lat1.abs() == 90.0 || ang_diff(self.lon1, lon3) == 0.0) {
            return (0.0, 0.0);
        }
        if lat3 == self.lat2 && (self.lat2.abs() == 90.0 || ang_diff(self.lon2, lon3) == 0.0) {
            return (0.0, canon_zero(self.s12));
        }

        // Exact analytic zonal (constant-latitude parallel) fast path
        if self.state[16] != 0.0 {
            let dlon_13 = ang_diff(self.lon1, lon3);
            let s = self.state[13] * (dlon_13 * DEG2RAD) * self.state[3];
            let (az_p3, _, r) = geodesic_inverse_scalar(self.lat1, lon3, lat3, lon3);
            let d_az = rem360_ieee(az_p3 - self.azi);
            let xtd = if r == 0.0 {
                0.0
            } else {
                canon_zero(if d_az >= 0.0 { r } else { -r })
            };
            let atd = canon_zero(s);
            if clamp && (atd < 0.0 || atd > self.s12) {
                return self.clamp_result(lat3, lon3, xtd);
            }
            return (xtd, atd);
        }

        let (s_pole_lo, s_pole_hi) = self.pole_bounds();
        let v3 = PrecompWgs84Vertex::new(lat3, lon3);
        let (az13, s13) = inv_from_precomp(&self.v1, &v3);
        let s_seed = (s13 * f_cos((az13 - self.azi) * DEG2RAD)).clamp(s_pole_lo, s_pole_hi);
        let (best_r, best_daz, best_f) = self.eval(s_seed, lat3, lon3);

        if !best_r.is_finite()
            || s13 >= 4_500_000.0
            || self.s12 >= 4_500_000.0
            || self.state[4].abs() < 0.15
            || self.lat1.abs() > 88.0
            || self.lat2.abs() > 88.0
            || lat3.abs() > 88.0
            || best_r > s13 + 1e-7
        {
            return self.cross_track_full(lat3, lon3, az13, s13, clamp);
        }

        let mut s = s_seed;
        let mut r_cur = best_r;
        let mut d_az = best_daz;
        let mut f = best_f;

        if r_cur == 0.0 {
            if !clamp || (0.0 <= s && s <= self.s12) {
                return (0.0, canon_zero(s));
            }
            return self.clamp_result(lat3, lon3, 0.0);
        }

        let mut s_pos = if f > 0.0 { s } else { f64::NAN };
        let mut s_neg = if f < 0.0 { s } else { f64::NAN };
        let mut prev_s = f64::NAN;
        let mut prev_f = f64::NAN;

        for _ in 0..36 {
            if r_cur == 0.0
                || f.abs() <= 1e-14
                || (r_cur < 5_000_000.0 && (r_cur * f).abs() <= (1e-15 * r_cur).max(1e-10))
            {
                break;
            }
            if (s >= s_pole_hi && f > 0.0) || (s <= s_pole_lo && f < 0.0) {
                break;
            }

            let mut step = f64::NAN;
            if prev_s.is_finite() && prev_f != f && s != prev_s {
                let slope = (f - prev_f) / (s - prev_s);
                if slope < -1e-15 {
                    step = -f / slope;
                }
            }
            if !step.is_finite() {
                let sig = r_cur / R_MEAN_WGS84;
                let c_sig = f_cos(sig);
                step = if c_sig > 0.1 {
                    R_MEAN_WGS84 * f_atan2(f_sin(sig) * f, c_sig)
                } else {
                    r_cur * f
                };
            }
            step = step.clamp(-MAX_STEP_M, MAX_STEP_M);

            let mut s_new = (s + step).clamp(s_pole_lo, s_pole_hi);
            if s_pos.is_finite()
                && s_neg.is_finite()
                && s_pos < s_neg
                && !(s_pos < s_new && s_new < s_neg)
            {
                s_new = 0.5 * (s_pos + s_neg);
            }
            step = s_new - s;
            if step.abs() <= 1e-10 {
                break;
            }

            let (r_new, daz_new, f_new) = self.eval(s_new, lat3, lon3);
            if !r_new.is_finite() {
                return self.cross_track_full(lat3, lon3, az13, s13, clamp);
            }

            if f_new > 0.0
                && (!s_pos.is_finite() || (s_new > s_pos && (!s_neg.is_finite() || s_new < s_neg)))
            {
                s_pos = s_new;
            } else if f_new < 0.0
                && (!s_neg.is_finite() || (s_new < s_neg && (!s_pos.is_finite() || s_new > s_pos)))
            {
                s_neg = s_new;
            }

            if r_new < r_cur || (r_new <= r_cur + 1e-9 * r_cur.max(1.0) && f_new.abs() < f.abs()) {
                prev_s = s;
                prev_f = f;
                s = s_new;
                r_cur = r_new;
                d_az = daz_new;
                f = f_new;
            } else if (r_cur * f).abs() <= 1e-7 {
                break;
            } else {
                return self.cross_track_full(lat3, lon3, az13, s13, clamp);
            }
        }

        let xtd = if r_cur == 0.0 {
            0.0
        } else {
            canon_zero(if d_az >= 0.0 { r_cur } else { -r_cur })
        };
        let atd = canon_zero(s);

        if clamp && (atd < 0.0 || atd > self.s12) {
            return self.clamp_result(lat3, lon3, xtd);
        }
        (xtd, atd)
    }
}

/// Compute scalar signed WGS84 geodesic cross-track and rhumb along-track `(xtd, atd)`.
#[inline]
pub fn rhumb_cross_track_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    clamp: bool,
) -> (f64, f64) {
    match RhumbLeg::from_endpoints(lat1, lon1, lat2, lon2) {
        Some(leg) => leg.cross_track(lat3, lon3, clamp),
        None => (f64::NAN, f64::NAN),
    }
}

/// Hoisted `1 -> K` WGS84 rhumb cross-track sharing one precomputed rhumb leg across all queries.
#[allow(clippy::too_many_arguments)]
pub fn rhumb_cross_track_hoisted(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: &[f64],
    lon3: &[f64],
    clamp: bool,
    out_xtd: &mut [f64],
    out_atd: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat3
        .len()
        .min(lon3.len())
        .min(out_xtd.len())
        .min(out_atd.len());
    if n == 0 {
        return;
    }

    let Some(leg) = RhumbLeg::from_endpoints(lat1, lon1, lat2, lon2) else {
        out_xtd[..n].fill(f64::NAN);
        out_atd[..n].fill(f64::NAN);
        return;
    };

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_xtd[..n]
                .par_chunks_mut(tile)
                .zip(out_atd[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (x_blk, a_blk))| {
                    let base = c * tile;
                    for j in 0..x_blk.len() {
                        let i = base + j;
                        let (x, a) = leg.cross_track(lat3[i], lon3[i], clamp);
                        x_blk[j] = x;
                        a_blk[j] = a;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (x, a) = leg.cross_track(lat3[i], lon3[i], clamp);
            out_xtd[i] = x;
            out_atd[i] = a;
        }
    });
}

/// General `N`-to-`N` WGS84 rhumb cross-track batch (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn rhumb_cross_track_batch(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    lat3: &[f64],
    lon3: &[f64],
    clamp: bool,
    out_xtd: &mut [f64],
    out_atd: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(lat3.len())
        .min(lon3.len())
        .min(out_xtd.len())
        .min(out_atd.len());
    if n == 0 {
        return;
    }

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_xtd[..n]
                .par_chunks_mut(tile)
                .zip(out_atd[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (x_blk, a_blk))| {
                    let base = c * tile;
                    for j in 0..x_blk.len() {
                        let i = base + j;
                        let (x, a) = rhumb_cross_track_scalar(
                            lat1[i], lon1[i], lat2[i], lon2[i], lat3[i], lon3[i], clamp,
                        );
                        x_blk[j] = x;
                        a_blk[j] = a;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (x, a) = rhumb_cross_track_scalar(
                lat1[i], lon1[i], lat2[i], lon2[i], lat3[i], lon3[i], clamp,
            );
            out_xtd[i] = x;
            out_atd[i] = a;
        }
    });
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{vec, vec::Vec};

    use super::*;
    use crate::geodesic::scalar::geodesic_direct_scalar;
    use crate::rhumb::scalar::{rhumb_direct_scalar, rhumb_distance_scalar};

    #[test]
    fn geodesic_cross_track_signs_clamping_and_1t_mt() {
        // Equator starboard (+) vs port (-)
        let (xs, as_) = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, -1.0, 5.0, false);
        assert!((xs - 110_574.388_557_798_78).abs() < 1e-4);
        assert!((as_ - 556_597.453_966_367_9).abs() < 1e-4);
        let (xp, ap) = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, 5.0, false);
        assert!((xp + xs).abs() < 1e-6);
        assert!((ap - as_).abs() < 1e-6);

        // Coincident endpoints + canonical +0.0
        let (x0, a0) = geodesic_cross_track_scalar(10.0, 20.0, 15.0, 25.0, 10.0, 20.0, false);
        assert_eq!(x0.to_bits(), 0.0_f64.to_bits());
        assert_eq!(a0.to_bits(), 0.0_f64.to_bits());
        let s12_t = geodesic_distance_scalar(10.0, 20.0, 15.0, 25.0);
        let (x2, a2) = geodesic_cross_track_scalar(10.0, 20.0, 15.0, 25.0, 15.0, 25.0, false);
        assert_eq!(x2.to_bits(), 0.0_f64.to_bits());
        assert!((a2 - s12_t).abs() < 1e-9);

        // Degenerate / invalid -> (NaN, NaN)
        let (xd, ad) = geodesic_cross_track_scalar(10.0, 20.0, 10.0, 20.0, 11.0, 21.0, false);
        assert!(xd.is_nan() && ad.is_nan());
        let (xi, ai) = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 95.0, 5.0, false);
        assert!(xi.is_nan() && ai.is_nan());

        // Trans-oceanic clamp safeguard: (0, 0) -> (0, 135), query (0, -170) clamps to P2!
        let s_trans = geodesic_distance_scalar(0.0, 0.0, 0.0, 135.0);
        let d_p2 = geodesic_distance_scalar(0.0, 135.0, 0.0, -170.0);
        let (xc, ac) = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 135.0, 0.0, -170.0, true);
        assert!((xc.abs() - d_p2).abs() <= 1e-6);
        assert!((ac - s_trans).abs() <= 1e-6);

        // Orthogonality on oblique trans-Atlantic leg
        let (xo, ao) =
            geodesic_cross_track_scalar(36.85, -76.29, 50.11, -5.53, 45.20, -42.10, false);
        let (az_leg, _, _) = geodesic_inverse_scalar(36.85, -76.29, 50.11, -5.53);
        let (fla, flo, az_foot) = geodesic_direct_scalar(36.85, -76.29, az_leg, ao);
        let (az_f3, _, dist_f3) = geodesic_inverse_scalar(fla, flo, 45.20, -42.10);
        assert!((xo.abs() - dist_f3).abs() <= 1e-6);
        assert!(f_cos((az_f3 - az_foot) * DEG2RAD).abs() <= 1e-11);

        // Hoisted & general batch 0-ULP 1T == MT == scalar
        let q_lats: Vec<f64> = (0..128).map(|i| -5.0 + 0.08 * (i as f64)).collect();
        let q_lons: Vec<f64> = (0..128).map(|i| -2.0 + 0.12 * (i as f64)).collect();
        let (mut hx1, mut ha1) = (vec![0.0; 128], vec![0.0; 128]);
        let (mut hxm, mut ham) = (vec![0.0; 128], vec![0.0; 128]);
        let par_opts = ExecOpts {
            parallel: true,
            parallel_threshold: 16,
            threads: Some(4),
        };
        geodesic_cross_track_hoisted(
            0.0,
            0.0,
            0.0,
            10.0,
            &q_lats,
            &q_lons,
            true,
            &mut hx1,
            &mut ha1,
            ExecOpts::SERIAL,
        );
        geodesic_cross_track_hoisted(
            0.0, 0.0, 0.0, 10.0, &q_lats, &q_lons, true, &mut hxm, &mut ham, par_opts,
        );
        for i in 0..128 {
            assert_eq!(hx1[i].to_bits(), hxm[i].to_bits());
            assert_eq!(ha1[i].to_bits(), ham[i].to_bits());
            let (sx, sa) =
                geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, q_lats[i], q_lons[i], true);
            assert_eq!(hx1[i].to_bits(), sx.to_bits());
            assert_eq!(ha1[i].to_bits(), sa.to_bits());
        }

        // General N-to-N batch 0-ULP 1T == MT == scalar + n == 0 empty guard
        let la1_v: Vec<f64> = (0..128).map(|i| -20.0 + 0.3 * (i as f64)).collect();
        let lo1_v: Vec<f64> = (0..128).map(|i| -40.0 + 0.5 * (i as f64)).collect();
        let la2_v: Vec<f64> = (0..128).map(|i| -10.0 + 0.3 * (i as f64)).collect();
        let lo2_v: Vec<f64> = (0..128).map(|i| -30.0 + 0.5 * (i as f64)).collect();
        let (mut gx1, mut ga1) = (vec![0.0; 128], vec![0.0; 128]);
        let (mut gxm, mut gam) = (vec![0.0; 128], vec![0.0; 128]);
        geodesic_cross_track_batch(
            &la1_v,
            &lo1_v,
            &la2_v,
            &lo2_v,
            &q_lats,
            &q_lons,
            true,
            &mut gx1,
            &mut ga1,
            ExecOpts::SERIAL,
        );
        geodesic_cross_track_batch(
            &la1_v, &lo1_v, &la2_v, &lo2_v, &q_lats, &q_lons, true, &mut gxm, &mut gam, par_opts,
        );
        for i in 0..128 {
            assert_eq!(gx1[i].to_bits(), gxm[i].to_bits());
            assert_eq!(ga1[i].to_bits(), gam[i].to_bits());
        }
        geodesic_cross_track_hoisted(
            0.0,
            0.0,
            0.0,
            10.0,
            &[],
            &[],
            false,
            &mut [],
            &mut [],
            par_opts,
        );
        geodesic_cross_track_batch(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            false,
            &mut [],
            &mut [],
            par_opts,
        );
    }

    #[test]
    fn rhumb_cross_track_b2_polar_orthogonality_clamp_and_1t_mt() {
        // Bug B2 regression: SF -> Tokyo vs (-69.96, -122.58), clamp=false (~2,237.4 km)
        let (x_b2, a_b2) = rhumb_cross_track_scalar(
            37.7749, -122.4194, 35.6762, 139.6503, -69.96, -122.58, false,
        );
        assert!(x_b2.is_finite() && a_b2.is_finite());
        assert!(
            x_b2.abs() < 2_500_000.0,
            "B2 polar drop: |xtd| = {}",
            x_b2.abs()
        );

        // Orthogonality across zonal, meridional, oblique, high-lat antimeridian
        let cases = [
            (0.0, 0.0, 0.0, 10.0, 1.0, 5.0),
            (45.0, -30.0, 45.0, -10.0, 46.5, -22.0),
            (45.0, -30.0, 45.0, -10.0, 43.0, -15.0),
            (10.0, 20.0, 50.0, 20.0, 30.0, 22.0),
            (36.85, -76.29, 50.11, -5.53, 45.20, -42.10),
            (72.0, -175.0, 78.0, 170.0, 75.0, -179.0),
        ];
        for (la1, lo1, la2, lo2, la3, lo3) in cases {
            let (xtd, atd) = rhumb_cross_track_scalar(la1, lo1, la2, lo2, la3, lo3, false);
            assert!(xtd.is_finite() && atd.is_finite());
            let (azi_line, _) = rhumb_inverse_scalar(la1, lo1, la2, lo2);
            let (fla, flo) = rhumb_direct_scalar(la1, lo1, azi_line, atd);
            let (az_f3, _, dist_f3) = geodesic_inverse_scalar(fla, flo, la3, lo3);
            assert!((xtd.abs() - dist_f3).abs() <= 1e-6);
            if dist_f3 > 1e-3 {
                assert!(f_cos((az_f3 - azi_line) * DEG2RAD).abs() <= 1e-11);
            }
        }

        // Trans-oceanic clamp safeguard
        let s_trans = rhumb_distance_scalar(0.0, 0.0, 0.0, 135.0);
        let d_p2 = geodesic_distance_scalar(0.0, 135.0, 0.0, -170.0);
        let (rx_c, ra_c) = rhumb_cross_track_scalar(0.0, 0.0, 0.0, 135.0, 0.0, -170.0, true);
        assert!((rx_c.abs() - d_p2).abs() <= 1e-6);
        assert!((ra_c - s_trans).abs() <= 1e-6);

        // Huge longitude precision (|lon| > 1e12)
        let shift = 360.0 * 1e12;
        let (xr, ar) = rhumb_cross_track_scalar(30.0, 10.0, 30.0, 20.0, 31.0, 15.0, false);
        let (xb, ab) = rhumb_cross_track_scalar(
            30.0,
            10.0 + shift,
            30.0,
            20.0 + shift,
            31.0,
            15.0 + shift,
            false,
        );
        assert!((xb - xr).abs() < 1e-4 && (ab - ar).abs() < 1e-4);

        // Hoisted & general batch 0-ULP 1T == MT
        let q_lats: Vec<f64> = (0..128).map(|i| 35.0 + 0.04 * (i as f64)).collect();
        let q_lons: Vec<f64> = (0..128).map(|i| -78.0 + 0.05 * (i as f64)).collect();
        let (mut hx1, mut ha1) = (vec![0.0; 128], vec![0.0; 128]);
        let (mut hxm, mut ham) = (vec![0.0; 128], vec![0.0; 128]);
        let par_opts = ExecOpts {
            parallel: true,
            parallel_threshold: 16,
            threads: Some(4),
        };
        rhumb_cross_track_hoisted(
            36.85,
            -76.29,
            39.0,
            -74.0,
            &q_lats,
            &q_lons,
            false,
            &mut hx1,
            &mut ha1,
            ExecOpts::SERIAL,
        );
        rhumb_cross_track_hoisted(
            36.85, -76.29, 39.0, -74.0, &q_lats, &q_lons, false, &mut hxm, &mut ham, par_opts,
        );
        for i in 0..128 {
            assert_eq!(hx1[i].to_bits(), hxm[i].to_bits());
            assert_eq!(ha1[i].to_bits(), ham[i].to_bits());
        }

        // General N-to-N rhumb cross-track batch 0-ULP 1T == MT + n == 0 guard
        let la1_v: Vec<f64> = (0..128).map(|i| -20.0 + 0.3 * (i as f64)).collect();
        let lo1_v: Vec<f64> = (0..128).map(|i| -40.0 + 0.5 * (i as f64)).collect();
        let la2_v: Vec<f64> = (0..128).map(|i| -10.0 + 0.3 * (i as f64)).collect();
        let lo2_v: Vec<f64> = (0..128).map(|i| -30.0 + 0.5 * (i as f64)).collect();
        let (mut rx1, mut ra1) = (vec![0.0; 128], vec![0.0; 128]);
        let (mut rxm, mut ram) = (vec![0.0; 128], vec![0.0; 128]);
        rhumb_cross_track_batch(
            &la1_v,
            &lo1_v,
            &la2_v,
            &lo2_v,
            &q_lats,
            &q_lons,
            true,
            &mut rx1,
            &mut ra1,
            ExecOpts::SERIAL,
        );
        rhumb_cross_track_batch(
            &la1_v, &lo1_v, &la2_v, &lo2_v, &q_lats, &q_lons, true, &mut rxm, &mut ram, par_opts,
        );
        for i in 0..128 {
            assert_eq!(rx1[i].to_bits(), rxm[i].to_bits());
            assert_eq!(ra1[i].to_bits(), ram[i].to_bits());
        }
        rhumb_cross_track_hoisted(
            0.0,
            0.0,
            0.0,
            10.0,
            &[],
            &[],
            false,
            &mut [],
            &mut [],
            par_opts,
        );
        rhumb_cross_track_batch(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            false,
            &mut [],
            &mut [],
            par_opts,
        );
    }
}
