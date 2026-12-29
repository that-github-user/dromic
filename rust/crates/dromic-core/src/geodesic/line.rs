//! Precomputed Karney (2013) geodesic line (`GeodLineState`) and uniform sampling kernels.
//!
//! Hoists all start-point trigonometry and `C1`/`C1p`/`C3` Clenshaw tables once per geodesic
//! line, enabling fast repeated `position_scalar(s12)` evaluations (e.g. inside geometry
//! root-finders and `geodesic_intermediate`) and zero-copy packed `[f64; GEOD_LINE_LEN]`
//! state interop with Python (`dromic.GeodesicLine`).
//!
//! On WGS84 the points come from the formulas of `geodesic_direct` (`direct_sample.rs`), with the
//! same results bit for bit.
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible.

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{vec, vec::Vec};

use crate::constants::{RAD2DEG, WGS84_F};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::error::DromicError;
use crate::geodesic::constants::{a1m1f, a3f, c1f, c1pf, c3f};
use crate::geodesic::direct_sample::{DirectSeries, Origin};
use crate::geodesic::inverse_samples::{InverseSeries, Point, first};
use crate::geodesic::scalar::{
    GeodesicEllipsoid, TINY, WGS84_GEOD, ang_normalize, ang_round, atan2dx, azi_to_dromic, f_atan2,
    f_cos, f_hypot, f_sin, f_sqrt, inverse_ends, lon_to_dromic, norm2, sin_cos_series, sincosdx,
};
use crate::geodesic::simd::add_lon_wrap180_simd;
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::math::f_ceil;
use crate::math::{canon_zero, wrap_lon180, wrap360};
#[cfg(feature = "rayon")]
use crate::pool::compute_tile_size;
use crate::pool::{ExecOpts, run_with_opts};
use crate::rhumb::batch::FloatSlice;
use crate::simd::math::{
    atan2_rad_simd, atan2d_lat_simd, atan2d_wrap360_simd, clenshaw_sin2_simd, hypot_unit_simd,
    sincos_rad_simd, sincos_rad_small, sincosd_simd,
};
use crate::simd::{SimdF64, SimdKernel, dispatch, dispatch_single};

/// Number of `f64` elements in a packed geodesic line state buffer.
pub const GEOD_LINE_LEN: usize = 36;

/// Precomputed Karney (2013) geodesic line state for fast repeated distance evaluations.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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
        let (salp1, calp1) = if is_wgs84(ell.f, ell.b) && az1.abs() <= 360.0 {
            dispatch_single(Course(az1))
        } else {
            sincosdx(ang_round(ang_normalize(azi1)))
        };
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
        let inv = inverse_ends(ell, lat1, lon1, lat2, lon2);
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
        if self.has_sample()
            && let Some([lat2, lon2, azi2]) = dispatch_single(PositionKernel::<true>(self, s12))
        {
            return (lat2, lon2, azi2);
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
        if self.has_sample()
            && let Some([lat2, lon2, _]) = dispatch_single(PositionKernel::<false>(self, s12))
        {
            return (lat2, lon2);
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

    /// Whether the points come from the formulas of `geodesic_direct` for WGS84.
    #[inline(always)]
    fn has_sample(&self) -> bool {
        self.valid
            && is_wgs84(self.f, self.b)
            && self.lon1.abs() <= 360.0
            && self.azi1.abs() <= 360.0
    }

    /// Returns `true` iff this geodesic line qualifies for the fast SIMD evaluation domain.
    #[inline(always)]
    fn can_simd(&self) -> bool {
        if is_wgs84(self.f, self.b) {
            return self.has_sample();
        }
        self.valid
            && self.lat1.abs() <= 89.9
            && self.f.abs() <= 0.01
            && self.b > 0.0
            && self.b.is_finite()
            && self.inv_b_a1.is_finite()
            && self.lon1_norm.abs() <= 180.0
    }

    /// Evaluate batch positions `(out_lat, out_lon, out_azi2)` for `s12: &[f64]` with `0-ULP`
    /// cross-ISA (`Scalar == NEON == AVX2 == AVX-512`) and `1T == MT` determinism.
    ///
    /// Uses exact scalar evaluation for `n == 1` and uniform stack-padded SIMD for `n >= 2`.
    pub fn position_batch(
        &self,
        s12: &[f64],
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        out_azi2: &mut [f64],
        opts: ExecOpts,
    ) {
        self.run_position_batch(s12, out_lat, out_lon, out_azi2, opts);
    }

    /// Evaluate batch positions for `s12: &[f32]` (hardware-widened to `f64`) with `0-ULP`
    /// cross-ISA and `1T == MT` determinism.
    pub fn position_batch_f32(
        &self,
        s12: &[f32],
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        out_azi2: &mut [f64],
        opts: ExecOpts,
    ) {
        self.run_position_batch(s12, out_lat, out_lon, out_azi2, opts);
    }

    fn run_position_batch<T: FloatSlice + ?Sized>(
        &self,
        s12: &T,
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
        if n == 1 {
            let (la, lo, az) = self.position_scalar(s12.get_f64(0));
            out_lat[0] = la;
            out_lon[0] = lo;
            out_azi2[0] = az;
            return;
        }
        let line = *self;
        let use_simd = line.can_simd();
        run_with_opts(n, opts, |is_par, nt| {
            #[cfg(feature = "rayon")]
            if is_par {
                use rayon::prelude::*;
                let tile = compute_tile_size(n, 8, nt);
                out_lat[..n]
                    .par_chunks_mut(tile)
                    .zip(out_lon[..n].par_chunks_mut(tile))
                    .zip(out_azi2[..n].par_chunks_mut(tile))
                    .enumerate()
                    .for_each(|(c, ((la_c, lo_c), az_c))| {
                        let lo = c * tile;
                        let hi = lo + la_c.len();
                        if use_simd {
                            dispatch(GeodLinePosKernel {
                                line: &line,
                                s12,
                                lo,
                                hi,
                                out_lat: la_c,
                                out_lon: lo_c,
                                out_azi2: az_c,
                            });
                        } else {
                            for k in 0..la_c.len() {
                                let (la, lo_v, az) = line.position_scalar(s12.get_f64(lo + k));
                                la_c[k] = la;
                                lo_c[k] = lo_v;
                                az_c[k] = az;
                            }
                        }
                    });
                return;
            }
            let _ = (is_par, nt);
            if use_simd {
                dispatch(GeodLinePosKernel {
                    line: &line,
                    s12,
                    lo: 0,
                    hi: n,
                    out_lat: &mut out_lat[..n],
                    out_lon: &mut out_lon[..n],
                    out_azi2: &mut out_azi2[..n],
                });
            } else {
                for k in 0..n {
                    let (la, lo_v, az) = line.position_scalar(s12.get_f64(k));
                    out_lat[k] = la;
                    out_lon[k] = lo_v;
                    out_azi2[k] = az;
                }
            }
        });
    }

    /// Sample `n_points` uniformly spaced `(lats, lons)` every `step_m` meters along this line
    /// (multi-ISA SIMD + Rayon, `0-ULP` cross-ISA and `1T == MT`).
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
        let idx_offset: usize = usize::from(!include_start);
        if n == 1 {
            let s = (idx_offset as f64) * step_m;
            let (la, lo) = self.position_latlon_scalar(s);
            out_lat[0] = la;
            out_lon[0] = lo;
            return;
        }
        let line = *self;
        let use_simd = line.can_simd();
        run_with_opts(n, opts, |is_par, nt| {
            #[cfg(feature = "rayon")]
            if is_par {
                use rayon::prelude::*;
                let tile = compute_tile_size(n, 8, nt);
                out_lat[..n]
                    .par_chunks_mut(tile)
                    .zip(out_lon[..n].par_chunks_mut(tile))
                    .enumerate()
                    .for_each(|(c, (la_c, lo_c))| {
                        let lo = c * tile;
                        let hi = lo + la_c.len();
                        if use_simd {
                            dispatch(GeodLineUniformKernel {
                                line: &line,
                                step_m,
                                idx_offset,
                                lo,
                                hi,
                                out_lat: la_c,
                                out_lon: lo_c,
                            });
                        } else {
                            for k in 0..la_c.len() {
                                let s = ((lo + k + idx_offset) as f64) * step_m;
                                let (la, lo_v) = line.position_latlon_scalar(s);
                                la_c[k] = la;
                                lo_c[k] = lo_v;
                            }
                        }
                    });
                return;
            }
            let _ = (is_par, nt);
            if use_simd {
                dispatch(GeodLineUniformKernel {
                    line: &line,
                    step_m,
                    idx_offset,
                    lo: 0,
                    hi: n,
                    out_lat: &mut out_lat[..n],
                    out_lon: &mut out_lon[..n],
                });
            } else {
                for k in 0..n {
                    let s = ((k + idx_offset) as f64) * step_m;
                    let (la, lo_v) = line.position_latlon_scalar(s);
                    out_lat[k] = la;
                    out_lon[k] = lo_v;
                }
            }
        });
    }
}

#[inline(always)]
fn line_all_lanes_mask<S: SimdF64>() -> u32 {
    if S::LANES >= 32 {
        u32::MAX
    } else {
        (1u32 << S::LANES) - 1
    }
}

/// Whether an ellipsoid with this flattening and this polar semi-axis is WGS84.
#[inline(always)]
fn is_wgs84(f: f64, b: f64) -> bool {
    f == WGS84_F && b == WGS84_GEOD.b
}

/// Sine and cosine of an azimuth, with the same bits as in `geodesic_direct`.
struct Course(f64);

impl SimdKernel for Course {
    type Output = (f64, f64);

    #[inline(always)]
    fn run<S: SimdF64>(self) -> (f64, f64) {
        let (sin, cos) = sincosd_simd(S::splat(self.0));
        (first(sin), first(cos))
    }
}

/// The point at one distance on a line with [`GeodLineState::has_sample`].
struct PositionKernel<'a, const NEED_AZI: bool>(&'a GeodLineState, f64);

impl<const NEED_AZI: bool> SimdKernel for PositionKernel<'_, NEED_AZI> {
    type Output = Option<[f64; 3]>;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> Self::Output {
        let Self(line, s12) = self;
        let start = line_start(line);
        let (lat, lon, azi, ok) = line_pos_lanes_simd::<S, NEED_AZI>(line, &start, S::splat(s12));
        S::all_true(ok).then(|| [lat, lon, azi].map(first))
    }
}

/// The start of a line for the formulas of WGS84.
#[inline(always)]
fn line_start<S: SimdF64>(line: &GeodLineState) -> Origin<S> {
    let p = Point::new(
        S::splat(line.lat1),
        S::splat(line.lon1),
        &InverseSeries::WGS84,
    );
    let azimuth = [S::splat(line.salp1), S::splat(line.calp1)];
    Origin::new([p.s, p.c], azimuth, &DirectSeries::WGS84)
}

/// Core lane-independent SIMD geodesic line position kernel reusing hoisted `GeodLineState`.
///
/// Uses a single full-range `sincos_rad_simd(tau12)` plus 10-FMA `sincos_rad_small(dsig)`
/// rotation (mirroring `geodesic::simd::direct_ellipsoid_core`) with zero start-point trig
/// and zero polynomial coefficient recomputation.
#[inline(always)]
fn line_pos_lanes_simd<S: SimdF64, const NEED_AZI: bool>(
    line: &GeodLineState,
    start: &Origin<S>,
    s12: S,
) -> (S, S, S, S::Mask) {
    let zero = S::splat(0.0);
    let max_s12 = S::splat(4.0 * line.b);
    let m_in = S::mask_and(s12.cmp_ne(zero), s12.abs().cmp_le(max_s12));
    if !S::any_true(m_in) {
        return (zero, zero, zero, m_in);
    }

    let s12_s = if S::all_true(m_in) {
        s12
    } else {
        S::select(m_in, s12, S::splat(1_000.0))
    };

    if is_wgs84(line.f, line.b) {
        let ([lat2, lon2, azi2], ok, _) =
            start.end(S::splat(line.lon1), s12_s, m_in, &DirectSeries::WGS84);
        return (lat2, lon2, azi2, ok);
    }

    let ssig1 = S::splat(line.ssig1);
    let csig1 = S::splat(line.csig1);
    let salp0 = S::splat(line.salp0);
    let calp0 = S::splat(line.calp0);
    let somg1 = S::splat(line.somg1);
    let comg1 = S::splat(line.comg1);
    let lon1_norm = S::splat(line.lon1_norm);
    let inv_b_a1 = S::splat(line.inv_b_a1);
    let r2d = S::splat(RAD2DEG);

    if line.is_sphere {
        let sig12 = s12_s.mul(inv_b_a1);
        let (ssig12, csig12) = sincos_rad_simd(sig12);

        let ssig2 = ssig1.fma(csig12, csig1.mul(ssig12));
        let csig2 = ssig1.fnmadd(ssig12, csig1.mul(csig12));

        let sbet2 = calp0.mul(ssig2);
        let cbet2 = hypot_unit_simd(salp0, calp0.mul(csig2));
        let ok = S::mask_and(m_in, cbet2.cmp_gt(S::splat(1.0e-9)));

        let lat2 = atan2d_lat_simd(sbet2, cbet2);
        let somg2 = salp0.mul(ssig2);
        let comg2 = csig2;
        let omg12 = atan2_rad_simd(
            comg2.fnmadd(somg1, somg2.mul(comg1)),
            comg2.fma(comg1, somg2.mul(somg1)),
        );
        let lon2 = add_lon_wrap180_simd(lon1_norm, omg12.mul(r2d));
        let azi2 = if NEED_AZI {
            atan2d_wrap360_simd(salp0, calp0.mul(csig2))
        } else {
            zero
        };
        return (lat2, lon2, azi2, ok);
    }

    let tau12 = s12_s.mul(inv_b_a1);
    let (st, ct) = sincos_rad_simd(tau12);

    let stau1 = S::splat(line.stau1);
    let ctau1 = S::splat(line.ctau1);
    let stau2 = stau1.fma(ct, ctau1.mul(st));
    let ctau2 = stau1.fnmadd(st, ctau1.mul(ct));

    let sin2_tau2 = stau2.add(stau2).mul(ctau2);
    let ar_tau2_h = ctau2.sub(stau2).mul(ctau2.add(stau2));
    let ar_tau2 = ar_tau2_h.add(ar_tau2_h);

    let c1pa = [
        S::splat(line.c1pa[0]),
        S::splat(line.c1pa[1]),
        S::splat(line.c1pa[2]),
        S::splat(line.c1pa[3]),
        S::splat(line.c1pa[4]),
        S::splat(line.c1pa[5]),
    ];
    let b12p = clenshaw_sin2_simd(sin2_tau2, ar_tau2, &c1pa);

    // sig12 = tau12 + (b12p + b11); |dsig| <= 0.0055 << 0.10 -> 10-FMA sincos_rad_small + rotation
    let dsig = b12p.add(S::splat(line.b11));
    let sig12 = tau12.add(dsig);
    let (sd, cd) = sincos_rad_small(dsig);
    let ssig12 = st.fma(cd, ct.mul(sd));
    let csig12 = st.fnmadd(sd, ct.mul(cd));

    let ssig2 = ssig1.fma(csig12, csig1.mul(ssig12));
    let csig2 = ssig1.fnmadd(ssig12, csig1.mul(csig12));

    let sbet2 = calp0.mul(ssig2);
    let cbet2 = hypot_unit_simd(salp0, calp0.mul(csig2));
    let ok = S::mask_and(m_in, cbet2.cmp_gt(S::splat(1.0e-9)));

    let sin2_2 = ssig2.add(ssig2).mul(csig2);
    let ar2_h = csig2.sub(ssig2).mul(csig2.add(ssig2));
    let ar2 = ar2_h.add(ar2_h);
    let c3a = [
        S::splat(line.c3a[0]),
        S::splat(line.c3a[1]),
        S::splat(line.c3a[2]),
        S::splat(line.c3a[3]),
        S::splat(line.c3a[4]),
    ];
    let b32 = clenshaw_sin2_simd(sin2_2, ar2, &c3a);
    let b312 = b32.sub(S::splat(line.b31));

    let somg2 = salp0.mul(ssig2);
    let comg2 = csig2;
    let omg12 = atan2_rad_simd(
        comg2.fnmadd(somg1, somg2.mul(comg1)),
        comg2.fma(comg1, somg2.mul(somg1)),
    );
    let lam12 = S::splat(line.a3c).fma(sig12.add(b312), omg12);

    let lat2 = atan2d_lat_simd(sbet2, S::splat(line.f1).mul(cbet2));
    let lon2 = add_lon_wrap180_simd(lon1_norm, lam12.mul(r2d));
    let azi2 = if NEED_AZI {
        atan2d_wrap360_simd(salp0, calp0.mul(csig2))
    } else {
        zero
    };
    (lat2, lon2, azi2, ok)
}

struct GeodLinePosKernel<'a, T: FloatSlice + ?Sized> {
    line: &'a GeodLineState,
    s12: &'a T,
    lo: usize,
    hi: usize,
    out_lat: &'a mut [f64],
    out_lon: &'a mut [f64],
    out_azi2: &'a mut [f64],
}

impl<T: FloatSlice + ?Sized> SimdKernel for GeodLinePosKernel<'_, T> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let lanes = S::LANES;
        debug_assert!(lanes <= 8);
        let all_bits = line_all_lanes_mask::<S>();
        let n = self.hi - self.lo;
        let vec_end = (n / lanes) * lanes;
        let start = line_start(self.line);

        let mut off = 0;
        while off < vec_end {
            let base = self.lo + off;
            let dist = self.s12.load_simd::<S>(base);
            let (lat_v, lon_v, azi_v, ok) = line_pos_lanes_simd::<S, true>(self.line, &start, dist);
            let bits = S::bitmask(ok);

            if bits != 0 {
                lat_v.store_unaligned(&mut self.out_lat[off..]);
                lon_v.store_unaligned(&mut self.out_lon[off..]);
                azi_v.store_unaligned(&mut self.out_azi2[off..]);
            }
            if bits != all_bits {
                let mut bad = (!bits) & all_bits;
                while bad != 0 {
                    let k = bad.trailing_zeros() as usize;
                    let (la, lo_v, az) = self.line.position_scalar(self.s12.get_f64(base + k));
                    self.out_lat[off + k] = la;
                    self.out_lon[off + k] = lo_v;
                    self.out_azi2[off + k] = az;
                    bad &= bad - 1;
                }
            }
            off += lanes;
        }

        // Uniform stack-padded SIMD tail (1..lanes-1 elements) preserving 0-ULP cross-ISA & 1T==MT.
        if off < n {
            let rem = n - off;
            let base = self.lo + off;
            let rem_mask = (1u32 << rem) - 1;
            let mut b_s12 = [self.s12.get_f64(base); 8];
            for (k, slot) in b_s12.iter_mut().enumerate().take(rem).skip(1) {
                *slot = self.s12.get_f64(base + k);
            }
            let dist = S::load_unaligned(&b_s12);
            let (lat_v, lon_v, azi_v, ok) = line_pos_lanes_simd::<S, true>(self.line, &start, dist);
            let bits = S::bitmask(ok) & rem_mask;
            if bits != 0 {
                let mut tmp = [0.0_f64; 8];
                lat_v.store_unaligned(&mut tmp);
                self.out_lat[off..n].copy_from_slice(&tmp[..rem]);
                lon_v.store_unaligned(&mut tmp);
                self.out_lon[off..n].copy_from_slice(&tmp[..rem]);
                azi_v.store_unaligned(&mut tmp);
                self.out_azi2[off..n].copy_from_slice(&tmp[..rem]);
            }
            let mut bad = (!bits) & rem_mask;
            while bad != 0 {
                let k = bad.trailing_zeros() as usize;
                let (la, lo_v, az) = self.line.position_scalar(b_s12[k]);
                self.out_lat[off + k] = la;
                self.out_lon[off + k] = lo_v;
                self.out_azi2[off + k] = az;
                bad &= bad - 1;
            }
        }
    }
}

struct GeodLineUniformKernel<'a> {
    line: &'a GeodLineState,
    step_m: f64,
    idx_offset: usize,
    lo: usize,
    hi: usize,
    out_lat: &'a mut [f64],
    out_lon: &'a mut [f64],
}

impl SimdKernel for GeodLineUniformKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let lanes = S::LANES;
        debug_assert!(lanes <= 8);
        let all_bits = line_all_lanes_mask::<S>();
        let n = self.hi - self.lo;
        let vec_end = (n / lanes) * lanes;

        const LANE_OFFSETS: [f64; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let lane_off_v = S::load_unaligned(&LANE_OFFSETS);
        let step_v = S::splat(self.step_m);
        let start = line_start(self.line);

        let mut off = 0;
        while off < vec_end {
            let base = self.lo + off;
            let k_v = S::splat((base + self.idx_offset) as f64).add(lane_off_v);
            let dist = k_v.mul(step_v);
            let (lat_v, lon_v, _, ok) = line_pos_lanes_simd::<S, false>(self.line, &start, dist);
            let bits = S::bitmask(ok);

            if bits != 0 {
                lat_v.store_unaligned(&mut self.out_lat[off..]);
                lon_v.store_unaligned(&mut self.out_lon[off..]);
            }
            if bits != all_bits {
                let mut bad = (!bits) & all_bits;
                while bad != 0 {
                    let k = bad.trailing_zeros() as usize;
                    let s = ((base + k + self.idx_offset) as f64) * self.step_m;
                    let (la, lo_v) = self.line.position_latlon_scalar(s);
                    self.out_lat[off + k] = la;
                    self.out_lon[off + k] = lo_v;
                    bad &= bad - 1;
                }
            }
            off += lanes;
        }

        // Uniform stack-padded SIMD tail (1..lanes-1 elements) preserving 0-ULP cross-ISA & 1T==MT.
        if off < n {
            let rem = n - off;
            let base = self.lo + off;
            let rem_mask = (1u32 << rem) - 1;
            let s0 = ((base + self.idx_offset) as f64) * self.step_m;
            let mut b_s12 = [s0; 8];
            for (k, slot) in b_s12.iter_mut().enumerate().take(rem).skip(1) {
                *slot = ((base + k + self.idx_offset) as f64) * self.step_m;
            }
            let dist = S::load_unaligned(&b_s12);
            let (lat_v, lon_v, _, ok) = line_pos_lanes_simd::<S, false>(self.line, &start, dist);
            let bits = S::bitmask(ok) & rem_mask;
            if bits != 0 {
                let mut tmp = [0.0_f64; 8];
                lat_v.store_unaligned(&mut tmp);
                self.out_lat[off..n].copy_from_slice(&tmp[..rem]);
                lon_v.store_unaligned(&mut tmp);
                self.out_lon[off..n].copy_from_slice(&tmp[..rem]);
            }
            let mut bad = (!bits) & rem_mask;
            while bad != 0 {
                let k = bad.trailing_zeros() as usize;
                let (la, lo_v) = self.line.position_latlon_scalar(b_s12[k]);
                self.out_lat[off + k] = la;
                self.out_lon[off + k] = lo_v;
                bad &= bad - 1;
            }
        }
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
    let inv = inverse_ends(ell, lat1, lon1, lat2, lon2);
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
) -> Result<(Vec<f64>, Vec<f64>), DromicError> {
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
) -> Result<(Vec<f64>, Vec<f64>), DromicError> {
    if n_points.is_some() == max_del_s.is_some() {
        return Err(DromicError::AmbiguousSampleSpec);
    }
    if let Some(ds) = max_del_s
        && !(ds.is_finite() && ds > 0.0)
    {
        return Err(DromicError::InvalidMaxStep { max_del_s: ds });
    }
    if n_points == Some(1) && include_start && include_end {
        return Err(DromicError::TooFewSamplePoints { n_points: 1 });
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
                return Err(DromicError::TooManySegments);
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

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{vec, vec::Vec};

    use super::*;
    use crate::simd::{CpuIsa, dispatch_isa, host_supports};

    #[test]
    fn geod_line_simd_cross_isa_zero_ulp_1t_mt_and_parity() {
        let ell_grs80 = GeodesicEllipsoid::new(6_378_137.0, 1.0 / 298.257_222_101).unwrap();
        let ell_sphere = GeodesicEllipsoid::new(6_371_000.0, 0.0).unwrap();
        let ell_prolate = GeodesicEllipsoid::new(6_378_137.0, -0.01).unwrap();
        let ell_oblate = GeodesicEllipsoid::new(6_378_137.0, 0.01).unwrap();

        let lines = [
            GeodLineState::new(36.85, -76.29, 42.5),
            GeodLineState::new(-12.3, 179.5, 115.0),
            GeodLineState::new(0.0, 0.0, 0.0),     // meridional
            GeodLineState::new(0.0, 0.0, 90.0),    // equatorial
            GeodLineState::new(90.0, 10.0, 120.0), // polar start -> scalar fallback
            GeodLineState::new_ellipsoid(48.85, 2.35, 312.7, &ell_grs80),
            GeodLineState::new_ellipsoid(-33.86, 151.2, 67.3, &ell_sphere),
            GeodLineState::new_ellipsoid(25.0, -80.0, 210.0, &ell_prolate),
            GeodLineState::new_ellipsoid(10.0, 20.0, 50.0, &ell_oblate),
        ];

        let mut rng: u64 = 0xdead_beef_1357_9bdf;
        let mut next_f64 = || -> f64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };

        let max_n = 4_099;
        let mut s_vals = Vec::with_capacity(max_n);
        for i in 0..max_n {
            let s = match i {
                0 => 0.0,
                1 => f64::NAN,
                2 => f64::INFINITY,
                3 => f64::NEG_INFINITY,
                4 => 35_000_000.0, // > 4*b -> scalar fallback
                5 => -35_000_000.0,
                6 => 1e-6,
                _ => -19_000_000.0 + 38_000_000.0 * next_f64(),
            };
            s_vals.push(s);
        }

        let isas = [
            CpuIsa::Scalar,
            CpuIsa::Neon,
            CpuIsa::Avx2Fma,
            CpuIsa::Avx512,
        ];

        for line in &lines {
            // N == 1 exact scalar bit-identity
            let mut la1 = [0.0; 1];
            let mut lo1 = [0.0; 1];
            let mut az1 = [0.0; 1];
            line.position_batch(&[500_000.0], &mut la1, &mut lo1, &mut az1, ExecOpts::SERIAL);
            let (sla, slo, saz) = line.position_scalar(500_000.0);
            assert_eq!(la1[0].to_bits(), sla.to_bits());
            assert_eq!(lo1[0].to_bits(), slo.to_bits());
            assert_eq!(az1[0].to_bits(), saz.to_bits());

            line.sample_uniform(1, 100_000.0, false, &mut la1, &mut lo1, ExecOpts::SERIAL);
            let (ula, ulo) = line.position_latlon_scalar(100_000.0);
            assert_eq!(la1[0].to_bits(), ula.to_bits());
            assert_eq!(lo1[0].to_bits(), ulo.to_bits());

            // Cross-ISA 0-ULP determinism for N = 2..=17 and N = 4099
            if line.can_simd() {
                let mut lens: Vec<usize> = (2..=17).collect();
                lens.push(max_n);
                for &n in &lens {
                    let (mut ref_la, mut ref_lo, mut ref_az) =
                        (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                    dispatch_isa(
                        CpuIsa::Scalar,
                        GeodLinePosKernel {
                            line,
                            s12: &s_vals[..n],
                            lo: 0,
                            hi: n,
                            out_lat: &mut ref_la,
                            out_lon: &mut ref_lo,
                            out_azi2: &mut ref_az,
                        },
                    );
                    let (mut uref_la, mut uref_lo) = (vec![0.0; n], vec![0.0; n]);
                    dispatch_isa(
                        CpuIsa::Scalar,
                        GeodLineUniformKernel {
                            line,
                            step_m: 12_345.67,
                            idx_offset: 0,
                            lo: 0,
                            hi: n,
                            out_lat: &mut uref_la,
                            out_lon: &mut uref_lo,
                        },
                    );

                    for &isa in &isas {
                        if !host_supports(isa) {
                            continue;
                        }
                        let (mut la, mut lo, mut az) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                        dispatch_isa(
                            isa,
                            GeodLinePosKernel {
                                line,
                                s12: &s_vals[..n],
                                lo: 0,
                                hi: n,
                                out_lat: &mut la,
                                out_lon: &mut lo,
                                out_azi2: &mut az,
                            },
                        );
                        let (mut ula, mut ulo) = (vec![0.0; n], vec![0.0; n]);
                        dispatch_isa(
                            isa,
                            GeodLineUniformKernel {
                                line,
                                step_m: 12_345.67,
                                idx_offset: 0,
                                lo: 0,
                                hi: n,
                                out_lat: &mut ula,
                                out_lon: &mut ulo,
                            },
                        );
                        for k in 0..n {
                            if ref_la[k].is_nan() {
                                assert!(la[k].is_nan() && lo[k].is_nan() && az[k].is_nan());
                            } else {
                                assert_eq!(ref_la[k].to_bits(), la[k].to_bits());
                                assert_eq!(ref_lo[k].to_bits(), lo[k].to_bits());
                                assert_eq!(ref_az[k].to_bits(), az[k].to_bits());
                            }
                            if uref_la[k].is_nan() {
                                assert!(ula[k].is_nan() && ulo[k].is_nan());
                            } else {
                                assert_eq!(uref_la[k].to_bits(), ula[k].to_bits());
                                assert_eq!(uref_lo[k].to_bits(), ulo[k].to_bits());
                            }
                        }
                    }
                }
            }

            // 1T == MT bitwise + parity vs position_scalar
            let par_opts = ExecOpts {
                parallel: true,
                parallel_threshold: 64,
                threads: Some(4),
            };
            let (mut la_1t, mut lo_1t, mut az_1t) =
                (vec![0.0; max_n], vec![0.0; max_n], vec![0.0; max_n]);
            let (mut la_mt, mut lo_mt, mut az_mt) =
                (vec![0.0; max_n], vec![0.0; max_n], vec![0.0; max_n]);
            line.position_batch(
                &s_vals,
                &mut la_1t,
                &mut lo_1t,
                &mut az_1t,
                ExecOpts::SERIAL,
            );
            line.position_batch(&s_vals, &mut la_mt, &mut lo_mt, &mut az_mt, par_opts);

            for k in 0..max_n {
                let (sla, slo, saz) = line.position_scalar(s_vals[k]);
                if sla.is_nan() {
                    assert!(la_1t[k].is_nan() && la_mt[k].is_nan());
                    assert!(lo_1t[k].is_nan() && lo_mt[k].is_nan());
                    assert!(az_1t[k].is_nan() && az_mt[k].is_nan());
                } else {
                    assert_eq!(la_1t[k].to_bits(), la_mt[k].to_bits());
                    assert_eq!(lo_1t[k].to_bits(), lo_mt[k].to_bits());
                    assert_eq!(az_1t[k].to_bits(), az_mt[k].to_bits());
                    assert!((la_1t[k] - sla).abs() < 1e-11, "lat diff at k={k}");
                    let mut dlo = (lo_1t[k] - slo).abs();
                    if dlo > 180.0 {
                        dlo = 360.0 - dlo;
                    }
                    assert!(dlo < 1e-11, "lon diff at k={k}: {} vs {}", lo_1t[k], slo);
                    let mut daz = (az_1t[k] - saz).abs();
                    if daz > 180.0 {
                        daz = 360.0 - daz;
                    }
                    assert!(daz < 1e-11, "azi diff at k={k}: {} vs {}", az_1t[k], saz);
                }
            }

            // f32 widening batch 1T == MT
            let s_f32: Vec<f32> = s_vals.iter().map(|&x| x as f32).collect();
            let (mut la32_1, mut lo32_1, mut az32_1) =
                (vec![0.0; max_n], vec![0.0; max_n], vec![0.0; max_n]);
            let (mut la32_m, mut lo32_m, mut az32_m) =
                (vec![0.0; max_n], vec![0.0; max_n], vec![0.0; max_n]);
            line.position_batch_f32(
                &s_f32,
                &mut la32_1,
                &mut lo32_1,
                &mut az32_1,
                ExecOpts::SERIAL,
            );
            line.position_batch_f32(&s_f32, &mut la32_m, &mut lo32_m, &mut az32_m, par_opts);
            for k in 0..max_n {
                if la32_1[k].is_nan() {
                    assert!(la32_m[k].is_nan());
                } else {
                    assert_eq!(la32_1[k].to_bits(), la32_m[k].to_bits());
                    assert_eq!(lo32_1[k].to_bits(), lo32_m[k].to_bits());
                    assert_eq!(az32_1[k].to_bits(), az32_m[k].to_bits());
                }
            }

            // sample_uniform 1T == MT + parity vs position_latlon_scalar
            let (mut ula_1, mut ulo_1) = (vec![0.0; max_n], vec![0.0; max_n]);
            let (mut ula_m, mut ulo_m) = (vec![0.0; max_n], vec![0.0; max_n]);
            line.sample_uniform(
                max_n,
                4_500.0,
                true,
                &mut ula_1,
                &mut ulo_1,
                ExecOpts::SERIAL,
            );
            line.sample_uniform(max_n, 4_500.0, true, &mut ula_m, &mut ulo_m, par_opts);
            for k in 0..max_n {
                assert_eq!(ula_1[k].to_bits(), ula_m[k].to_bits());
                assert_eq!(ulo_1[k].to_bits(), ulo_m[k].to_bits());
                let (sla, slo) = line.position_latlon_scalar((k as f64) * 4_500.0);
                assert!((ula_1[k] - sla).abs() < 1e-11);
                let mut dlo = (ulo_1[k] - slo).abs();
                if dlo > 180.0 {
                    dlo = 360.0 - dlo;
                }
                assert!(dlo < 1e-11);
            }
        }

        // geodesic_intermediate 1T == MT
        #[cfg(any(feature = "std", feature = "alloc"))]
        {
            let par_opts = ExecOpts {
                parallel: true,
                parallel_threshold: 64,
                threads: Some(4),
            };
            let (ila1, ilo1) = geodesic_intermediate(
                36.85,
                -76.29,
                50.80,
                -1.09,
                Some(2_053),
                None,
                true,
                true,
                ExecOpts::SERIAL,
            )
            .unwrap();
            let (ilam, ilom) = geodesic_intermediate(
                36.85,
                -76.29,
                50.80,
                -1.09,
                Some(2_053),
                None,
                true,
                true,
                par_opts,
            )
            .unwrap();
            assert_eq!(ila1.len(), 2_053);
            for k in 0..2_053 {
                assert_eq!(ila1[k].to_bits(), ilam[k].to_bits());
                assert_eq!(ilo1[k].to_bits(), ilom[k].to_bits());
            }
        }
    }
}
