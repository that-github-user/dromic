//! Precomputed Karney (2013) geodesic line (`GeodLineState`) and uniform sampling kernels.
//!
//! Hoists all start-point trigonometry and `C1`/`C1p`/`C3` Clenshaw tables once per geodesic
//! line, enabling fast repeated `position_scalar(s12)` evaluations (e.g. inside geometry
//! root-finders and `geodesic_intermediate`) and zero-copy packed `[f64; GEOD_LINE_LEN]`
//! state interop with Python (`dromic.GeodesicLine`).
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible.

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{vec, vec::Vec};

use crate::constants::RAD2DEG;
use crate::geodesic::constants::{a1m1f, a3f, c1f, c1pf, c3f};
use crate::geodesic::scalar::{
    GeodesicEllipsoid, OUT_AZIMUTH, OUT_DISTANCE, TINY, WGS84_GEOD, ang_normalize, ang_round,
    atan2dx, azi_to_dromic, f_atan2, f_cos, f_hypot, f_sin, f_sqrt, gen_inverse_ellipsoid,
    lon_to_dromic, norm2, sin_cos_series, sincosdx,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::math::f_ceil;
use crate::math::{canon_zero, wrap_lon180, wrap360};
use crate::pool::{ExecOpts, run_with_opts};

/// Number of `f64` elements in a packed geodesic line state buffer.
pub const GEOD_LINE_LEN: usize = 36;

/// Precomputed Karney (2013) geodesic line state for fast repeated distance evaluations.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GeodLineState {
    /// Whether the start point and azimuth are domain-valid.
    pub valid: bool,
    /// `true` iff the underlying ellipsoid is an exact sphere (`f == 0.0`).
    pub is_sphere: bool,
    /// Equatorial semi-major axis `a` in meters.
    pub a: f64,
    /// Flattening `f`.
    pub f: f64,
    /// `1 - f`.
    pub f1: f64,
    /// Polar semi-minor axis `b = a * (1 - f)` in meters.
    pub b: f64,
    /// Start latitude in degrees.
    pub lat1: f64,
    /// Start longitude in degrees.
    pub lon1: f64,
    /// Normalized start longitude `ang_normalize(lon1)` in `(-180, 180]`.
    pub lon1_norm: f64,
    /// Initial forward azimuth in degrees.
    pub azi1: f64,
    /// Sine of initial azimuth `sin(alpha1)`.
    pub salp1: f64,
    /// Cosine of initial azimuth `cos(alpha1)`.
    pub calp1: f64,
    /// Sine of equatorial crossing azimuth `sin(alpha0)`.
    pub salp0: f64,
    /// Cosine of equatorial crossing azimuth `cos(alpha0)`.
    pub calp0: f64,
    /// Sine of initial auxiliary sphere arc `sin(sigma1)`.
    pub ssig1: f64,
    /// Cosine of initial auxiliary sphere arc `cos(sigma1)`.
    pub csig1: f64,
    /// Sine of initial auxiliary sphere longitude `sin(omega1)` (unit-normalized).
    pub somg1: f64,
    /// Cosine of initial auxiliary sphere longitude `cos(omega1)` (unit-normalized).
    pub comg1: f64,
    /// Sine of initial scaled arc `sin(tau1)`.
    pub stau1: f64,
    /// Cosine of initial scaled arc `cos(tau1)`.
    pub ctau1: f64,
    /// `k^2 = ep2 * calp0^2`.
    pub k2: f64,
    /// `A1 - 1`.
    pub a1m1: f64,
    /// Precomputed `1 / (b * (1 + A1m1))`.
    pub inv_b_a1: f64,
    /// Initial distance series offset `B1(sigma1)`.
    pub b11: f64,
    /// Longitude correction factor `-f * salp0 * A3(eps)`.
    pub a3c: f64,
    /// Initial longitude series offset `B3(sigma1)`.
    pub b31: f64,
    /// Forward distance series `C1[1..=6]` (used only if `|f| > 0.01`).
    pub c1a: [f64; 6],
    /// Reverted distance series `C1p[1..=6]`.
    pub c1pa: [f64; 6],
    /// Longitude series `C3[1..=5]`.
    pub c3a: [f64; 5],
}

impl GeodLineState {
    /// Invalid (all-`NaN`) line sentinel.
    #[inline]
    pub const fn invalid(lat1: f64, lon1: f64, azi1: f64) -> Self {
        Self {
            valid: false,
            is_sphere: false,
            a: f64::NAN,
            f: f64::NAN,
            f1: f64::NAN,
            b: f64::NAN,
            lat1,
            lon1,
            lon1_norm: f64::NAN,
            azi1,
            salp1: f64::NAN,
            calp1: f64::NAN,
            salp0: f64::NAN,
            calp0: f64::NAN,
            ssig1: f64::NAN,
            csig1: f64::NAN,
            somg1: f64::NAN,
            comg1: f64::NAN,
            stau1: f64::NAN,
            ctau1: f64::NAN,
            k2: f64::NAN,
            a1m1: f64::NAN,
            inv_b_a1: f64::NAN,
            b11: f64::NAN,
            a3c: f64::NAN,
            b31: f64::NAN,
            c1a: [f64::NAN; 6],
            c1pa: [f64::NAN; 6],
            c3a: [f64::NAN; 5],
        }
    }

    /// Construct a WGS84 geodesic line from `(lat1, lon1, azi1)` in degrees.
    #[inline]
    pub fn new(lat1: f64, lon1: f64, azi1: f64) -> Self {
        Self::new_ellipsoid(lat1, lon1, azi1, &WGS84_GEOD)
    }

    /// Construct a geodesic line on an arbitrary [`GeodesicEllipsoid`].
    #[inline]
    pub fn new_ellipsoid(lat1: f64, lon1: f64, azi1: f64, ell: &GeodesicEllipsoid) -> Self {
        let la1 = canon_zero(lat1);
        let lo1 = canon_zero(lon1);
        let az1 = canon_zero(azi1);
        if !(la1.abs() <= 90.0 && lo1.is_finite() && az1.is_finite()) {
            return Self::invalid(la1, lo1, az1);
        }
        let azi1_r = ang_round(ang_normalize(azi1));
        let (salp1, calp1) = sincosdx(azi1_r);
        Self::from_sincos_unchecked(lat1, lon1, az1, salp1, calp1, ell)
    }

    /// Construct a WGS84 geodesic line directly from `(lat1, lon1)` to `(lat2, lon2)` and return `(line, s12)`.
    #[inline]
    pub fn from_inverse(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> (Self, f64) {
        Self::from_inverse_ellipsoid(lat1, lon1, lat2, lon2, &WGS84_GEOD)
    }

    /// Construct a geodesic line from `(lat1, lon1)` to `(lat2, lon2)` on `ell` and return `(line, s12)`.
    #[inline]
    pub fn from_inverse_ellipsoid(
        lat1: f64,
        lon1: f64,
        lat2: f64,
        lon2: f64,
        ell: &GeodesicEllipsoid,
    ) -> (Self, f64) {
        let inv = gen_inverse_ellipsoid(ell, lat1, lon1, lat2, lon2, OUT_DISTANCE | OUT_AZIMUTH);
        if inv.s12.is_nan() {
            return (
                Self::invalid(canon_zero(lat1), canon_zero(lon1), f64::NAN),
                f64::NAN,
            );
        }
        let az1 = azi_to_dromic(inv.azi1);
        let line = Self::from_sincos_unchecked(lat1, lon1, az1, inv.salp1, inv.calp1, ell);
        (line, inv.s12)
    }

    /// Construct a geodesic line directly from unit azimuth `(salp1, calp1)` without trig round-trip.
    #[inline]
    pub fn from_sincos_azi(
        lat1: f64,
        lon1: f64,
        salp1: f64,
        calp1: f64,
        ell: &GeodesicEllipsoid,
    ) -> Self {
        let la1 = canon_zero(lat1);
        let lo1 = canon_zero(lon1);
        if !(la1.abs() <= 90.0 && lo1.is_finite() && salp1.is_finite() && calp1.is_finite()) {
            return Self::invalid(la1, lo1, f64::NAN);
        }
        let (sa, ca) = norm2(salp1, calp1);
        let az1 = azi_to_dromic(atan2dx(sa, ca));
        Self::from_sincos_unchecked(lat1, lon1, az1, sa, ca, ell)
    }

    #[inline]
    fn from_sincos_unchecked(
        lat1: f64,
        lon1: f64,
        azi1_canon: f64,
        salp1: f64,
        calp1: f64,
        ell: &GeodesicEllipsoid,
    ) -> Self {
        let (mut sbet1, mut cbet1) = sincosdx(ang_round(lat1));
        if !ell.is_sphere {
            sbet1 *= ell.f1;
            (sbet1, cbet1) = norm2(sbet1, cbet1);
        }
        cbet1 = cbet1.max(TINY);

        let salp0 = salp1 * cbet1;
        let calp0 = f_hypot(calp1, salp1 * sbet1);

        let ssig1 = sbet1;
        let somg1 = salp0 * sbet1;
        let csig1 = if sbet1 != 0.0 || calp1 != 0.0 {
            cbet1 * calp1
        } else {
            1.0
        };
        let comg1 = csig1;
        let (ssig1, csig1) = norm2(ssig1, csig1);
        let (somg1, comg1) = norm2(somg1, comg1);

        let lon1_norm = ang_normalize(lon1);

        if ell.is_sphere {
            return Self {
                valid: true,
                is_sphere: true,
                a: ell.a,
                f: 0.0,
                f1: 1.0,
                b: ell.a,
                lat1: canon_zero(lat1),
                lon1: canon_zero(lon1),
                lon1_norm,
                azi1: azi1_canon,
                salp1,
                calp1,
                salp0,
                calp0,
                ssig1,
                csig1,
                somg1,
                comg1,
                stau1: ssig1,
                ctau1: csig1,
                k2: 0.0,
                a1m1: 0.0,
                inv_b_a1: 1.0 / ell.a,
                b11: 0.0,
                a3c: 0.0,
                b31: 0.0,
                c1a: [0.0; 6],
                c1pa: [0.0; 6],
                c3a: [0.0; 5],
            };
        }

        let k2 = calp0 * calp0 * ell.ep2;
        let eps = k2 / (2.0 * (1.0 + f_sqrt(1.0 + k2)) + k2);
        let a1m1 = a1m1f(eps);
        let c1a = c1f(eps);
        let b11 = sin_cos_series(true, ssig1, csig1, &c1a);
        let s = f_sin(b11);
        let c = f_cos(b11);
        let stau1 = ssig1 * c + csig1 * s;
        let ctau1 = csig1 * c - ssig1 * s;
        let c1pa = c1pf(eps);
        let c3a = c3f(&ell.c3x, eps);
        let a3c = -ell.f * salp0 * a3f(&ell.a3x, eps);
        let b31 = sin_cos_series(true, ssig1, csig1, &c3a);
        let inv_b_a1 = 1.0 / (ell.b * (1.0 + a1m1));

        Self {
            valid: true,
            is_sphere: false,
            a: ell.a,
            f: ell.f,
            f1: ell.f1,
            b: ell.b,
            lat1: canon_zero(lat1),
            lon1: canon_zero(lon1),
            lon1_norm,
            azi1: azi1_canon,
            salp1,
            calp1,
            salp0,
            calp0,
            ssig1,
            csig1,
            somg1,
            comg1,
            stau1,
            ctau1,
            k2,
            a1m1,
            inv_b_a1,
            b11,
            a3c,
            b31,
            c1a,
            c1pa,
            c3a,
        }
    }

    /// Evaluate `(lat2, lon2, azi2)` at signed distance `s12` (meters) along this geodesic line.
    ///
    /// Returns `lat2` in `[-90, 90]`, `lon2` in `[-180, 180)`, forward `azi2` in `[0, 360)`,
    /// canonical `+0.0`, and `(NaN, NaN, NaN)` when invalid or `s12` is non-finite.
    #[inline]
    pub fn position_scalar(&self, s12: f64) -> (f64, f64, f64) {
        if !self.valid || !s12.is_finite() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        if s12 == 0.0 {
            return (
                canon_zero(self.lat1),
                wrap_lon180(self.lon1),
                wrap360(self.azi1),
            );
        }
        let (lat2, lon2, csig2) = self.eval_pos_inner(s12);
        let azi2 = azi_to_dromic(atan2dx(self.salp0, self.calp0 * csig2));
        (lat2, lon2, azi2)
    }

    /// Evaluate `(lat2, lon2)` at signed distance `s12` (meters), skipping `azi2` `atan2dx`.
    #[inline]
    pub fn position_latlon_scalar(&self, s12: f64) -> (f64, f64) {
        if !self.valid || !s12.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        if s12 == 0.0 {
            return (canon_zero(self.lat1), wrap_lon180(self.lon1));
        }
        let (lat2, lon2, _) = self.eval_pos_inner(s12);
        (lat2, lon2)
    }

    #[inline(always)]
    fn eval_pos_inner(&self, s12: f64) -> (f64, f64, f64) {
        if self.is_sphere {
            let sig12 = s12 * self.inv_b_a1;
            let ssig12 = f_sin(sig12);
            let csig12 = f_cos(sig12);
            let ssig2 = self.ssig1 * csig12 + self.csig1 * ssig12;
            let mut csig2 = self.csig1 * csig12 - self.ssig1 * ssig12;
            let sbet2 = self.calp0 * ssig2;
            let mut cbet2 = f_hypot(self.salp0, self.calp0 * csig2);
            if cbet2 == 0.0 {
                cbet2 = TINY;
                csig2 = TINY;
            }
            let lat2 = canon_zero(atan2dx(sbet2, cbet2));
            let somg2 = self.salp0 * ssig2;
            let comg2 = csig2;
            let omg12 = f_atan2(
                somg2 * self.comg1 - comg2 * self.somg1,
                comg2 * self.comg1 + somg2 * self.somg1,
            );
            let lon12 = omg12 * RAD2DEG;
            let lon2 = lon_to_dromic(ang_normalize(self.lon1_norm + ang_normalize(lon12)));
            return (lat2, lon2, csig2);
        }

        let tau12 = s12 * self.inv_b_a1;
        let st = f_sin(tau12);
        let ct = f_cos(tau12);
        let b12 = -sin_cos_series(
            true,
            self.stau1 * ct + self.ctau1 * st,
            self.ctau1 * ct - self.stau1 * st,
            &self.c1pa,
        );
        let mut sig12 = tau12 - (b12 - self.b11);
        let mut ssig12 = f_sin(sig12);
        let mut csig12 = f_cos(sig12);

        if self.f.abs() > 0.01 {
            let ssig2 = self.ssig1 * csig12 + self.csig1 * ssig12;
            let csig2 = self.csig1 * csig12 - self.ssig1 * ssig12;
            let b12_ref = sin_cos_series(true, ssig2, csig2, &self.c1a);
            let serr = (1.0 + self.a1m1) * (sig12 + (b12_ref - self.b11)) - s12 / self.b;
            sig12 -= serr / f_sqrt(1.0 + self.k2 * ssig2 * ssig2);
            ssig12 = f_sin(sig12);
            csig12 = f_cos(sig12);
        }

        let ssig2 = self.ssig1 * csig12 + self.csig1 * ssig12;
        let mut csig2 = self.csig1 * csig12 - self.ssig1 * ssig12;
        let sbet2 = self.calp0 * ssig2;
        let mut cbet2 = f_hypot(self.salp0, self.calp0 * csig2);
        if cbet2 == 0.0 {
            cbet2 = TINY;
            csig2 = TINY;
        }
        let lat2 = canon_zero(atan2dx(sbet2, self.f1 * cbet2));
        let somg2 = self.salp0 * ssig2;
        let comg2 = csig2;
        let omg12 = f_atan2(
            somg2 * self.comg1 - comg2 * self.somg1,
            comg2 * self.comg1 + somg2 * self.somg1,
        );
        let b312 = sin_cos_series(true, ssig2, csig2, &self.c3a) - self.b31;
        let lam12 = omg12 + self.a3c * (sig12 + b312);
        let lon12 = lam12 * RAD2DEG;
        let lon2 = lon_to_dromic(ang_normalize(self.lon1_norm + ang_normalize(lon12)));
        (lat2, lon2, csig2)
    }

    /// Pack into a fixed `GEOD_LINE_LEN` (`36`) `f64` array for zero-copy Python interop.
    #[inline]
    pub fn to_packed(&self) -> [f64; GEOD_LINE_LEN] {
        [
            if self.valid { 1.0 } else { 0.0 },
            if self.is_sphere { 1.0 } else { 0.0 },
            self.f,
            self.f1,
            self.b,
            self.lat1,
            self.lon1,
            self.lon1_norm,
            self.azi1,
            self.salp1,
            self.calp1,
            self.salp0,
            self.calp0,
            self.ssig1,
            self.csig1,
            self.somg1,
            self.comg1,
            self.stau1,
            self.ctau1,
            self.k2,
            self.a1m1,
            self.inv_b_a1,
            self.b11,
            self.a3c,
            self.b31,
            self.c1pa[0],
            self.c1pa[1],
            self.c1pa[2],
            self.c1pa[3],
            self.c1pa[4],
            self.c1pa[5],
            self.c3a[0],
            self.c3a[1],
            self.c3a[2],
            self.c3a[3],
            self.c3a[4],
        ]
    }

    /// Reconstruct from a packed `GEOD_LINE_LEN`-`f64` slice (`a = b / f1`).
    ///
    /// Returns `None` if `buf.len() < GEOD_LINE_LEN`.
    #[inline]
    pub fn from_packed(buf: &[f64]) -> Option<Self> {
        if buf.len() < GEOD_LINE_LEN {
            return None;
        }
        // Note: `c3a[4]` is stored at index 35 and `a` is derived from `b / f1`
        // so all 5 `c3a` and all 6 `c1pa` coefficients fit without loss in 36 f64s.
        let valid = buf[0] == 1.0;
        let is_sphere = buf[1] == 1.0;
        let f = buf[2];
        let f1 = buf[3];
        let b = buf[4];
        let a = if f1 != 0.0 { b / f1 } else { b };
        Some(Self {
            valid,
            is_sphere,
            a,
            f,
            f1,
            b,
            lat1: buf[5],
            lon1: buf[6],
            lon1_norm: buf[7],
            azi1: buf[8],
            salp1: buf[9],
            calp1: buf[10],
            salp0: buf[11],
            calp0: buf[12],
            ssig1: buf[13],
            csig1: buf[14],
            somg1: buf[15],
            comg1: buf[16],
            stau1: buf[17],
            ctau1: buf[18],
            k2: buf[19],
            a1m1: buf[20],
            inv_b_a1: buf[21],
            b11: buf[22],
            a3c: buf[23],
            b31: buf[24],
            c1a: [0.0; 6],
            c1pa: [buf[25], buf[26], buf[27], buf[28], buf[29], buf[30]],
            c3a: [buf[31], buf[32], buf[33], buf[34], buf[35]],
        })
    }

    /// Evaluate batch positions `(out_lat, out_lon, out_azi2)` for `s12: &[f64]` with `0-ULP` `1T == MT`.
    pub fn position_batch(
        &self,
        s12: &[f64],
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        out_azi2: &mut [f64],
        opts: ExecOpts,
    ) {
        let n = s12
            .len()
            .min(out_lat.len())
            .min(out_lon.len())
            .min(out_azi2.len());
        if n == 0 {
            return;
        }
        if !self.valid {
            out_lat[..n].fill(f64::NAN);
            out_lon[..n].fill(f64::NAN);
            out_azi2[..n].fill(f64::NAN);
            return;
        }
        let line = *self;
        run_with_opts(n, opts, |is_par, nt| {
            #[cfg(feature = "rayon")]
            if is_par {
                use rayon::prelude::*;
                let tile = crate::pool::compute_tile_size(n, 8, nt);
                out_lat[..n]
                    .par_chunks_mut(tile)
                    .zip(out_lon[..n].par_chunks_mut(tile))
                    .zip(out_azi2[..n].par_chunks_mut(tile))
                    .enumerate()
                    .for_each(|(c, ((la_c, lo_c), az_c))| {
                        let base = c * tile;
                        for k in 0..la_c.len() {
                            let (la, lo, az) = line.position_scalar(s12[base + k]);
                            la_c[k] = la;
                            lo_c[k] = lo;
                            az_c[k] = az;
                        }
                    });
                return;
            }
            let _ = (is_par, nt);
            for k in 0..n {
                let (la, lo, az) = line.position_scalar(s12[k]);
                out_lat[k] = la;
                out_lon[k] = lo;
                out_azi2[k] = az;
            }
        });
    }

    /// Evaluate batch positions for `s12: &[f32]` (widened to `f64`) with `0-ULP` `1T == MT`.
    pub fn position_batch_f32(
        &self,
        s12: &[f32],
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        out_azi2: &mut [f64],
        opts: ExecOpts,
    ) {
        let n = s12
            .len()
            .min(out_lat.len())
            .min(out_lon.len())
            .min(out_azi2.len());
        if n == 0 {
            return;
        }
        if !self.valid {
            out_lat[..n].fill(f64::NAN);
            out_lon[..n].fill(f64::NAN);
            out_azi2[..n].fill(f64::NAN);
            return;
        }
        let line = *self;
        run_with_opts(n, opts, |is_par, nt| {
            #[cfg(feature = "rayon")]
            if is_par {
                use rayon::prelude::*;
                let tile = crate::pool::compute_tile_size(n, 8, nt);
                out_lat[..n]
                    .par_chunks_mut(tile)
                    .zip(out_lon[..n].par_chunks_mut(tile))
                    .zip(out_azi2[..n].par_chunks_mut(tile))
                    .enumerate()
                    .for_each(|(c, ((la_c, lo_c), az_c))| {
                        let base = c * tile;
                        for k in 0..la_c.len() {
                            let (la, lo, az) = line.position_scalar(f64::from(s12[base + k]));
                            la_c[k] = la;
                            lo_c[k] = lo;
                            az_c[k] = az;
                        }
                    });
                return;
            }
            let _ = (is_par, nt);
            for k in 0..n {
                let (la, lo, az) = line.position_scalar(f64::from(s12[k]));
                out_lat[k] = la;
                out_lon[k] = lo;
                out_azi2[k] = az;
            }
        });
    }

    /// Sample `n_points` uniformly spaced `(lats, lons)` every `step_m` meters along this line.
    ///
    /// - If `include_start == true`: samples at `0, step_m, ..., (n_points - 1) * step_m`.
    /// - If `include_start == false`: samples at `step_m, 2 * step_m, ..., n_points * step_m`.
    pub fn sample_uniform(
        &self,
        n_points: usize,
        step_m: f64,
        include_start: bool,
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        opts: ExecOpts,
    ) {
        let n = n_points.min(out_lat.len()).min(out_lon.len());
        if n == 0 {
            return;
        }
        if !self.valid || !step_m.is_finite() {
            out_lat[..n].fill(f64::NAN);
            out_lon[..n].fill(f64::NAN);
            return;
        }
        if step_m == 0.0 {
            let (la0, lo0) = self.position_latlon_scalar(0.0);
            out_lat[..n].fill(la0);
            out_lon[..n].fill(lo0);
            return;
        }
        let line = *self;
        let idx_offset: usize = usize::from(!include_start);
        run_with_opts(n, opts, |is_par, nt| {
            #[cfg(feature = "rayon")]
            if is_par {
                use rayon::prelude::*;
                let tile = crate::pool::compute_tile_size(n, 8, nt);
                out_lat[..n]
                    .par_chunks_mut(tile)
                    .zip(out_lon[..n].par_chunks_mut(tile))
                    .enumerate()
                    .for_each(|(c, (la_c, lo_c))| {
                        let base = c * tile;
                        for k in 0..la_c.len() {
                            let s = ((base + k + idx_offset) as f64) * step_m;
                            let (la, lo) = line.position_latlon_scalar(s);
                            la_c[k] = la;
                            lo_c[k] = lo;
                        }
                    });
                return;
            }
            let _ = (is_par, nt);
            for k in 0..n {
                let s = ((k + idx_offset) as f64) * step_m;
                let (la, lo) = line.position_latlon_scalar(s);
                out_lat[k] = la;
                out_lon[k] = lo;
            }
        });
    }
}

/// Pack WGS84 `(lat1, lon1, azi1)` into a fixed `GEOD_LINE_LEN`-`f64` array.
#[inline]
pub fn pack_geodesic_line(lat1: f64, lon1: f64, azi1: f64) -> [f64; GEOD_LINE_LEN] {
    pack_geodesic_line_ellipsoid(lat1, lon1, azi1, &WGS84_GEOD)
}

/// Pack `(lat1, lon1, azi1)` on an arbitrary ellipsoid into a fixed `GEOD_LINE_LEN`-`f64` array.
#[inline]
pub fn pack_geodesic_line_ellipsoid(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    ell: &GeodesicEllipsoid,
) -> [f64; GEOD_LINE_LEN] {
    GeodLineState::new_ellipsoid(lat1, lon1, azi1, ell).to_packed()
}

/// Pack a WGS84 geodesic line directly from `(lat1, lon1)` to `(lat2, lon2)` without an
/// intermediate azimuth trig round-trip, returning `(packed_state, s12, azi1, azi2)`.
///
/// Both `azi1` and `azi2` are canonical forward azimuths in `[0, 360)`. On invalid inputs,
/// returns `(invalid_packed_state, NaN, NaN, NaN)`.
#[inline]
pub fn pack_geodesic_line_from_inverse(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
) -> ([f64; GEOD_LINE_LEN], f64, f64, f64) {
    pack_geodesic_line_from_inverse_ellipsoid(lat1, lon1, lat2, lon2, &WGS84_GEOD)
}

/// Pack a geodesic line on `ell` directly from `(lat1, lon1)` to `(lat2, lon2)` without an
/// intermediate azimuth trig round-trip, returning `(packed_state, s12, azi1, azi2)`.
///
/// Both `azi1` and `azi2` are canonical forward azimuths in `[0, 360)`. On invalid inputs,
/// returns `(invalid_packed_state, NaN, NaN, NaN)`.
#[inline]
pub fn pack_geodesic_line_from_inverse_ellipsoid(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell: &GeodesicEllipsoid,
) -> ([f64; GEOD_LINE_LEN], f64, f64, f64) {
    let inv = gen_inverse_ellipsoid(ell, lat1, lon1, lat2, lon2, OUT_DISTANCE | OUT_AZIMUTH);
    if inv.s12.is_nan() {
        return (
            GeodLineState::invalid(canon_zero(lat1), canon_zero(lon1), f64::NAN).to_packed(),
            f64::NAN,
            f64::NAN,
            f64::NAN,
        );
    }
    let az1 = azi_to_dromic(inv.azi1);
    let az2 = azi_to_dromic(inv.azi2);
    let line = GeodLineState::from_sincos_unchecked(lat1, lon1, az1, inv.salp1, inv.calp1, ell);
    (line.to_packed(), inv.s12, az1, az2)
}

/// Evaluate `(lat2, lon2, azi2)` at distance `s12` from a packed `GEOD_LINE_LEN`-`f64` state.
#[inline]
pub fn geodesic_line_pos_packed_scalar(s12: f64, state: &[f64]) -> (f64, f64, f64) {
    match GeodLineState::from_packed(state) {
        Some(line) => line.position_scalar(s12),
        None => (f64::NAN, f64::NAN, f64::NAN),
    }
}

/// Sample equally spaced points along the WGS84 geodesic between `(lat1, lon1)` and `(lat2, lon2)`.
///
/// Mirrors `dromic.geodesic_intermediate`:
/// - Exactly one of `n_points` or `max_del_s` must be `Some(...)`.
/// - Included endpoints are pinned exactly to canonical `(lat1, wrap_lon180(lon1))` and
///   `(lat2, wrap_lon180(lon2))`.
/// - Domain-invalid endpoints return `NaN` arrays of length `n_points.unwrap_or(1)`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_intermediate(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    n_points: Option<usize>,
    max_del_s: Option<f64>,
    include_start: bool,
    include_end: bool,
    opts: ExecOpts,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    geodesic_intermediate_ellipsoid(
        lat1,
        lon1,
        lat2,
        lon2,
        n_points,
        max_del_s,
        include_start,
        include_end,
        &WGS84_GEOD,
        opts,
    )
}

/// Sample equally spaced points along a geodesic on an arbitrary [`GeodesicEllipsoid`].
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_intermediate_ellipsoid(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    n_points: Option<usize>,
    max_del_s: Option<f64>,
    include_start: bool,
    include_end: bool,
    ell: &GeodesicEllipsoid,
    opts: ExecOpts,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    if n_points.is_some() == max_del_s.is_some() {
        return Err("Exactly one of n_points or max_del_s must be given.");
    }
    if let Some(ds) = max_del_s
        && !(ds.is_finite() && ds > 0.0)
    {
        return Err("max_del_s must be a finite float > 0.");
    }
    if n_points == Some(1) && include_start && include_end {
        return Err("n_points must be >= 2 when both include_start and include_end are True.");
    }
    if n_points == Some(0) {
        return Ok((Vec::new(), Vec::new()));
    }

    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
        let k = n_points.unwrap_or(1);
        return Ok((vec![f64::NAN; k], vec![f64::NAN; k]));
    }

    let initial_idx = usize::from(!include_start);
    let terminus_idx = usize::from(!include_end);
    let (line, s12) = GeodLineState::from_inverse_ellipsoid(lat1, lon1, lat2, lon2, ell);

    let (npts, step_m) = if let Some(n) = n_points {
        let n_segs = n - 1 + initial_idx + terminus_idx;
        let step = if n_segs == 0 {
            0.0
        } else {
            s12 / (n_segs as f64)
        };
        (n, step)
    } else {
        let ds_max = max_del_s.unwrap_or(1.0);
        if s12 == 0.0 {
            let n = 2usize.saturating_sub(initial_idx + terminus_idx);
            (n, 0.0)
        } else {
            let n_segs_f = f_ceil(s12 / ds_max);
            if !(n_segs_f.is_finite() && n_segs_f <= (usize::MAX as f64)) {
                return Err("max_del_s produces too many segments.");
            }
            let n_segs = (n_segs_f as usize).max(1);
            let n = (n_segs + 1).saturating_sub(initial_idx + terminus_idx);
            (n, s12 / (n_segs as f64))
        }
    };

    if npts == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut lats = vec![0.0; npts];
    let mut lons = vec![0.0; npts];
    line.sample_uniform(npts, step_m, include_start, &mut lats, &mut lons, opts);

    if include_start {
        lats[0] = canon_zero(lat1);
        lons[0] = wrap_lon180(lon1);
    }
    if include_end {
        lats[npts - 1] = canon_zero(lat2);
        lons[npts - 1] = wrap_lon180(lon2);
    }

    Ok((lats, lons))
}
