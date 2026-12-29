//! Exact scalar WGS84 & arbitrary-ellipsoid rhumb line kernels (100% safe Rust).
//!
//! Ported from GeographicLib v2.4 (MIT License, Copyright (c) 2008-2024 Charles Karney):
//! - `src/Rhumb.cpp`: `Rhumb::GenInverse` and `RhumbLine::GenPosition`.
//! - `src/AuxLatitude.cpp`, `src/DAuxLatitude.cpp`: 6th-order auxiliary latitude series
//!   and divided-difference Clenshaw summation.

use core::f64::consts::PI;

use crate::constants::{
    C_CHI_MU, C_CHI_PHI, C_MU_PHI, C_PHI_MU, DEG2RAD, POLE_EPS, RAD2DEG, WGS84_A, WGS84_E2,
    WGS84_RQ,
};
use crate::ellipsoid::EllipsoidParams;
use crate::math::{
    add_lon_wrap180, ang_diff_prereduced, atan2d_lat, atan2d_wrap360, canon_zero, f_asinh, f_atan2,
    f_cos, f_hypot, f_sin, f_sqrt, f_tan, rem360_ieee, sincosd, sincosd_lat, wrap_lon180,
};

pub(crate) const INV6: f64 = 1.0 / 6.0;
pub(crate) const INV20: f64 = 1.0 / 20.0;
pub(crate) const INV24: f64 = 1.0 / 24.0;
pub(crate) const INV42: f64 = 1.0 / 42.0;
pub(crate) const INV120: f64 = 1.0 / 120.0;

// ---------------------------------------------------------------------------
// 6th-order Clenshaw & divided-difference Clenshaw building blocks
// ---------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn convert_aux_cs(c: &[f64; 6], y: f64, x: f64, c2_ang: f64, s2_ang: f64) -> (f64, f64) {
    let u = 2.0 * c2_ang;
    let b5 = u * c[5] + c[4];
    let b4 = u * b5 + (c[3] - c[5]);
    let b3 = u * b4 - b5 + c[2];
    let b2 = u * b3 - b4 + c[1];
    let b1 = u * b2 - b3 + c[0];
    let d_eta = (2.0 * s2_ang) * b1;
    let d2 = d_eta * d_eta;
    let s_d = d_eta * (1.0 - d2 * (INV6 - d2 * INV120));
    let c_d = 1.0 - d2 * (0.5 - d2 * INV24);
    (y * c_d + x * s_d, x * c_d - y * s_d)
}

#[inline(always)]
pub(crate) fn convert_aux_cos_cs(c: &[f64; 6], y: f64, x: f64, c2_ang: f64, s2_ang: f64) -> f64 {
    let u = 2.0 * c2_ang;
    let b5 = u * c[5] + c[4];
    let b4 = u * b5 + (c[3] - c[5]);
    let b3 = u * b4 - b5 + c[2];
    let b2 = u * b3 - b4 + c[1];
    let b1 = u * b2 - b3 + c[0];
    let d_eta = (2.0 * s2_ang) * b1;
    let d2 = d_eta * d_eta;
    let s_d = d_eta * (1.0 - d2 * (INV6 - d2 * INV120));
    let c_d = 1.0 - d2 * (0.5 - d2 * INV24);
    x * c_d - y * s_d
}

#[inline(always)]
pub(crate) fn dclenshaw_eval6(
    c: &[f64; 6],
    x_bar: f64,
    dx: f64,
    d2q_dx: f64,
    z_bar: f64,
    dz: f64,
) -> f64 {
    let b5_bar = c[4] + x_bar * c[5];
    let db5 = dx * c[5];
    let b4_bar = (c[3] - c[5]) + x_bar * b5_bar + d2q_dx * db5;
    let db4 = x_bar * db5 + dx * b5_bar;
    let b3_bar = c[2] + x_bar * b4_bar + d2q_dx * db4 - b5_bar;
    let db3 = x_bar * db4 + dx * b4_bar - db5;
    let b2_bar = c[1] + x_bar * b3_bar + d2q_dx * db3 - b4_bar;
    let db2 = x_bar * db3 + dx * b3_bar - db4;
    let b1_bar = c[0] + x_bar * b2_bar + d2q_dx * db2 - b3_bar;
    let db1 = x_bar * db2 + dx * b2_bar - db3;
    z_bar * db1 + dz * b1_bar
}

#[inline(always)]
pub(crate) fn dsinc_from_cs(y1: f64, x1: f64, y2: f64, x2: f64, delta: f64) -> f64 {
    let d2 = delta * delta;
    if delta.abs() < 0.05 {
        1.0 - (d2 * INV6) * (1.0 - (d2 * INV20) * (1.0 - d2 * INV42))
    } else {
        (y2 * x1 - y1 * x2) / delta
    }
}

#[inline(always)]
fn lam12_rad(lo1: f64, lo2: f64) -> f64 {
    lon12_deg(lo1, lo2) * DEG2RAD
}

/// The difference of two finite longitudes in degrees, from -180 to 180.
#[inline(always)]
pub(crate) fn lon12_deg(lo1: f64, lo2: f64) -> f64 {
    if lo1 == lo2 {
        return 0.0;
    }
    if lo1.abs() <= 180.0 && lo2.abs() <= 180.0 {
        let d = lo2 - lo1;
        if d > -180.0 && d < 180.0 {
            return d;
        }
        return ang_diff_prereduced(lo1, lo2, -lo1, lo2);
    }
    let a = if lo1.abs() <= 180.0 {
        -lo1
    } else {
        rem360_ieee(-lo1)
    };
    let b = if lo2.abs() <= 180.0 {
        lo2
    } else {
        rem360_ieee(lo2)
    };
    ang_diff_prereduced(lo1, lo2, a, b)
}

// ---------------------------------------------------------------------------
// Precomputed WGS84 vertex for hoisted 1->K / K->1 / cdist / pdist
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
pub(crate) struct PrecompWgs84Vertex {
    pub valid: bool,
    pub lat: f64,
    pub lon: f64,
    pub in180: bool,
    pub rem_lon: f64,
    pub is_pole: bool,
    pub y: f64,
    pub x: f64,
    pub c2: f64,
    pub xy: f64,
    pub xc: f64,
    pub inv_xc: f64,
    pub r_par: f64,
}

impl PrecompWgs84Vertex {
    #[inline]
    pub fn new(lat: f64, lon: f64) -> Self {
        let la = canon_zero(lat);
        let lo = canon_zero(lon);
        if !(la.abs() <= 90.0 && lo.is_finite()) {
            return Self {
                valid: false,
                lat: la,
                lon: lo,
                in180: false,
                rem_lon: f64::NAN,
                is_pole: false,
                y: f64::NAN,
                x: f64::NAN,
                c2: f64::NAN,
                xy: f64::NAN,
                xc: f64::NAN,
                inv_xc: f64::NAN,
                r_par: f64::NAN,
            };
        }
        let in180 = lo.abs() <= 180.0;
        let rem_lon = if in180 {
            canon_zero(lo)
        } else {
            rem360_ieee(lo)
        };
        let is_pole = la.abs() == 90.0;
        let (y, x) = sincosd_lat(la);
        let c2 = (x - y) * (x + y);
        let xy = x * y;
        let xc = convert_aux_cos_cs(&C_CHI_PHI, y, x, c2, xy);
        let inv_xc = if xc != 0.0 { 1.0 / xc } else { f64::INFINITY };
        let r_par = WGS84_A * x / f_sqrt(1.0 - WGS84_E2 * y * y);
        Self {
            valid: true,
            lat: la,
            lon: lo,
            in180,
            rem_lon,
            is_pole,
            y,
            x,
            c2,
            xy,
            xc,
            inv_xc,
            r_par,
        }
    }
}

#[inline(always)]
pub(crate) fn lam12_from_precomp(v1: &PrecompWgs84Vertex, v2: &PrecompWgs84Vertex) -> f64 {
    if v1.lon == v2.lon {
        return 0.0;
    }
    if v1.in180 && v2.in180 {
        let d = v2.lon - v1.lon;
        if d > -180.0 && d < 180.0 {
            return d * DEG2RAD;
        }
    }
    ang_diff_prereduced(v1.lon, v2.lon, -v1.rem_lon, v2.rem_lon) * DEG2RAD
}

#[inline]
pub(crate) fn inv_from_precomp(v1: &PrecompWgs84Vertex, v2: &PrecompWgs84Vertex) -> (f64, f64) {
    if !(v1.valid && v2.valid) {
        return (f64::NAN, f64::NAN);
    }
    let lam12 = lam12_from_precomp(v1, v2);
    if v1.lat == v2.lat {
        if v1.is_pole {
            return (atan2d_wrap360(canon_zero(lam12), 0.0), 0.0);
        }
        if lam12 == 0.0 {
            return (0.0, 0.0);
        }
        let azi = if lam12 > 0.0 { 90.0 } else { 270.0 };
        return (azi, canon_zero(v1.r_par * lam12.abs()));
    }
    let phi12 = (v2.lat - v1.lat) * DEG2RAD;
    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(v1.y, v1.x, v2.y, v2.x, phi12);
    let x_bar = v1.c2 + v2.c2;
    let dx = -4.0 * (v1.y * v2.x + v1.x * v2.y) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = v1.xy + v2.xy;
    let dz = 2.0 * (v1.x * v2.x - v1.y * v2.y) * dsinc;

    let d_mu = dclenshaw_eval6(&C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz);
    let mu12 = phi12 * (1.0 + d_mu);

    if lam12 == 0.0 || v1.is_pole || v2.is_pole || v1.xc == 0.0 || v2.xc == 0.0 {
        let azi = if phi12 > 0.0 { 0.0 } else { 180.0 };
        return (azi, canon_zero(WGS84_RQ * mu12.abs()));
    }

    let d_chi = dclenshaw_eval6(&C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz);
    let chi12 = phi12 * (1.0 + d_chi);
    let psi12 = f_asinh((v1.inv_xc + v2.inv_xc) * f_tan(0.5 * chi12));

    let azi = if psi12 == 0.0 && lam12 == 0.0 {
        0.0
    } else {
        atan2d_wrap360(canon_zero(lam12), canon_zero(psi12))
    };

    let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
        v1.r_par * lam12.abs()
    } else if psi12.is_infinite() {
        WGS84_RQ * mu12.abs()
    } else if psi12.abs() < 1e100 {
        WGS84_RQ * f_sqrt(lam12 * lam12 + psi12 * psi12) * (mu12 / psi12).abs()
    } else {
        WGS84_RQ * f_hypot(lam12, psi12) * (mu12 / psi12).abs()
    };
    (azi, canon_zero(s12))
}

#[inline]
pub(crate) fn dist_from_precomp(v1: &PrecompWgs84Vertex, v2: &PrecompWgs84Vertex) -> f64 {
    if !(v1.valid && v2.valid) {
        return f64::NAN;
    }
    if v1.lat == v2.lat {
        if v1.is_pole || v1.lon == v2.lon {
            return 0.0;
        }
        let lam12 = lam12_from_precomp(v1, v2);
        return canon_zero(v1.r_par * lam12.abs());
    }
    let lam12 = lam12_from_precomp(v1, v2);
    let phi12 = (v2.lat - v1.lat) * DEG2RAD;
    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(v1.y, v1.x, v2.y, v2.x, phi12);
    let x_bar = v1.c2 + v2.c2;
    let dx = -4.0 * (v1.y * v2.x + v1.x * v2.y) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = v1.xy + v2.xy;
    let dz = 2.0 * (v1.x * v2.x - v1.y * v2.y) * dsinc;

    let d_mu = dclenshaw_eval6(&C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz);
    let mu12 = phi12 * (1.0 + d_mu);

    if lam12 == 0.0 || v1.is_pole || v2.is_pole || v1.xc == 0.0 || v2.xc == 0.0 {
        return canon_zero(WGS84_RQ * mu12.abs());
    }

    let d_chi = dclenshaw_eval6(&C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz);
    let chi12 = phi12 * (1.0 + d_chi);
    let psi12 = f_asinh((v1.inv_xc + v2.inv_xc) * f_tan(0.5 * chi12));

    let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
        v1.r_par * lam12.abs()
    } else if psi12.is_infinite() {
        WGS84_RQ * mu12.abs()
    } else if psi12.abs() < 1e100 {
        WGS84_RQ * f_sqrt(lam12 * lam12 + psi12 * psi12) * (mu12 / psi12).abs()
    } else {
        WGS84_RQ * f_hypot(lam12, psi12) * (mu12 / psi12).abs()
    };
    canon_zero(s12)
}

#[inline]
pub(crate) fn azi_from_precomp(v1: &PrecompWgs84Vertex, v2: &PrecompWgs84Vertex) -> f64 {
    if !(v1.valid && v2.valid) {
        return f64::NAN;
    }
    let lam12 = lam12_from_precomp(v1, v2);
    if v1.lat == v2.lat {
        if lam12 > 0.0 {
            return 90.0;
        }
        if lam12 < 0.0 {
            return 270.0;
        }
        return 0.0;
    }
    let phi12 = (v2.lat - v1.lat) * DEG2RAD;
    if lam12 == 0.0 || v1.is_pole || v2.is_pole || v1.xc == 0.0 || v2.xc == 0.0 {
        return if phi12 > 0.0 { 0.0 } else { 180.0 };
    }
    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(v1.y, v1.x, v2.y, v2.x, phi12);
    let x_bar = v1.c2 + v2.c2;
    let dx = -4.0 * (v1.y * v2.x + v1.x * v2.y) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = v1.xy + v2.xy;
    let dz = 2.0 * (v1.x * v2.x - v1.y * v2.y) * dsinc;

    let d_chi = dclenshaw_eval6(&C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz);
    let chi12 = phi12 * (1.0 + d_chi);
    let psi12 = f_asinh((v1.inv_xc + v2.inv_xc) * f_tan(0.5 * chi12));
    if psi12 == 0.0 && lam12 == 0.0 {
        return 0.0;
    }
    atan2d_wrap360(canon_zero(lam12), canon_zero(psi12))
}

// ---------------------------------------------------------------------------
// Public WGS84 Scalar Rhumb Solvers
// ---------------------------------------------------------------------------

/// Solve scalar WGS84 inverse rhumb problem returning `(azi_deg, s12_m)`.
///
/// `azi_deg` is in `[0, 360)` clockwise from true North; returns `(NaN, NaN)` on invalid domain.
#[inline]
pub fn rhumb_inverse_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> (f64, f64) {
    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let lam12 = lam12_rad(lon1, lon2);

    if lat1 == lat2 {
        if lam12 == 0.0 {
            return (0.0, 0.0);
        }
        let abs1 = lat1.abs();
        if abs1 == 90.0 {
            return (if lam12 > 0.0 { 90.0 } else { 270.0 }, 0.0);
        }
        let (y1, x1) = sincosd_lat(lat1);
        let r_par = WGS84_A * x1 / f_sqrt(1.0 - WGS84_E2 * y1 * y1);
        let azi = if lam12 > 0.0 { 90.0 } else { 270.0 };
        return (azi, canon_zero(r_par * lam12.abs()));
    }

    let phi12 = (lat2 - lat1) * DEG2RAD;
    let (y1, x1) = sincosd_lat(lat1);
    let (y2, x2) = sincosd_lat(lat2);
    let c2_1 = (x1 - y1) * (x1 + y1);
    let c2_2 = (x2 - y2) * (x2 + y2);
    let xy1 = x1 * y1;
    let xy2 = x2 * y2;

    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(y1, x1, y2, x2, phi12);
    let x_bar = c2_1 + c2_2;
    let dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = xy1 + xy2;
    let dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc;

    let mu12 = phi12 * (1.0 + dclenshaw_eval6(&C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz));
    if lam12 == 0.0 || x1 == 0.0 || x2 == 0.0 {
        return (
            if phi12 > 0.0 { 0.0 } else { 180.0 },
            canon_zero(WGS84_RQ * mu12.abs()),
        );
    }

    let xc1 = convert_aux_cos_cs(&C_CHI_PHI, y1, x1, c2_1, xy1);
    let xc2 = convert_aux_cos_cs(&C_CHI_PHI, y2, x2, c2_2, xy2);
    if xc1 == 0.0 || xc2 == 0.0 {
        return (
            if phi12 > 0.0 { 0.0 } else { 180.0 },
            canon_zero(WGS84_RQ * mu12.abs()),
        );
    }
    let chi12 = phi12 * (1.0 + dclenshaw_eval6(&C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz));
    let psi12 = f_asinh((1.0 / xc1 + 1.0 / xc2) * f_tan(0.5 * chi12));

    let azi = if psi12 == 0.0 && lam12 == 0.0 {
        0.0
    } else {
        atan2d_wrap360(canon_zero(lam12), canon_zero(psi12))
    };

    let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
        let r_par = WGS84_A * x1 / f_sqrt(1.0 - WGS84_E2 * y1 * y1);
        r_par * lam12.abs()
    } else if psi12.is_infinite() {
        WGS84_RQ * mu12.abs()
    } else if psi12.abs() < 1e100 {
        WGS84_RQ * f_sqrt(lam12 * lam12 + psi12 * psi12) * (mu12 / psi12).abs()
    } else {
        WGS84_RQ * f_hypot(lam12, psi12) * (mu12 / psi12).abs()
    };
    (azi, canon_zero(s12))
}

/// Solve scalar WGS84 rhumb distance `s12` in meters (skips `atan2d`).
#[inline]
pub fn rhumb_distance_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
        return f64::NAN;
    }
    if lat1 == lat2 && (lon1 == lon2 || lat1.abs() == 90.0) {
        return 0.0;
    }
    let lam12 = lam12_rad(lon1, lon2);
    let (y1, x1) = sincosd_lat(lat1);
    if lat1 == lat2 {
        let r_par = WGS84_A * x1 / f_sqrt(1.0 - WGS84_E2 * y1 * y1);
        return canon_zero(r_par * lam12.abs());
    }

    let phi12 = (lat2 - lat1) * DEG2RAD;
    let (y2, x2) = sincosd_lat(lat2);
    let c2_1 = (x1 - y1) * (x1 + y1);
    let c2_2 = (x2 - y2) * (x2 + y2);
    let xy1 = x1 * y1;
    let xy2 = x2 * y2;

    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(y1, x1, y2, x2, phi12);
    let x_bar = c2_1 + c2_2;
    let dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = xy1 + xy2;
    let dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc;

    let mu12 = phi12 * (1.0 + dclenshaw_eval6(&C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz));
    if lam12 == 0.0 || x1 == 0.0 || x2 == 0.0 {
        return canon_zero(WGS84_RQ * mu12.abs());
    }

    let xc1 = convert_aux_cos_cs(&C_CHI_PHI, y1, x1, c2_1, xy1);
    let xc2 = convert_aux_cos_cs(&C_CHI_PHI, y2, x2, c2_2, xy2);
    if xc1 == 0.0 || xc2 == 0.0 {
        return canon_zero(WGS84_RQ * mu12.abs());
    }
    let chi12 = phi12 * (1.0 + dclenshaw_eval6(&C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz));
    let psi12 = f_asinh((1.0 / xc1 + 1.0 / xc2) * f_tan(0.5 * chi12));

    let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
        let r_par = WGS84_A * x1 / f_sqrt(1.0 - WGS84_E2 * y1 * y1);
        r_par * lam12.abs()
    } else if psi12.is_infinite() {
        WGS84_RQ * mu12.abs()
    } else if psi12.abs() < 1e100 {
        WGS84_RQ * f_sqrt(lam12 * lam12 + psi12 * psi12) * (mu12 / psi12).abs()
    } else {
        WGS84_RQ * f_hypot(lam12, psi12) * (mu12 / psi12).abs()
    };
    canon_zero(s12)
}

/// Solve scalar WGS84 rhumb azimuth in `[0, 360)` degrees (skips `C_MU_PHI` Clenshaw).
#[inline]
pub fn rhumb_azimuth_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
        return f64::NAN;
    }
    let lam12 = lam12_rad(lon1, lon2);
    if lat1 == lat2 {
        if lam12 > 0.0 {
            return 90.0;
        }
        if lam12 < 0.0 {
            return 270.0;
        }
        return 0.0;
    }
    let phi12 = (lat2 - lat1) * DEG2RAD;
    if lam12 == 0.0 || lat1.abs() == 90.0 || lat2.abs() == 90.0 {
        return if phi12 > 0.0 { 0.0 } else { 180.0 };
    }

    let (y1, x1) = sincosd_lat(lat1);
    let (y2, x2) = sincosd_lat(lat2);
    let c2_1 = (x1 - y1) * (x1 + y1);
    let c2_2 = (x2 - y2) * (x2 + y2);
    let xy1 = x1 * y1;
    let xy2 = x2 * y2;
    let xc1 = convert_aux_cos_cs(&C_CHI_PHI, y1, x1, c2_1, xy1);
    let xc2 = convert_aux_cos_cs(&C_CHI_PHI, y2, x2, c2_2, xy2);
    if xc1 == 0.0 || xc2 == 0.0 {
        return if phi12 > 0.0 { 0.0 } else { 180.0 };
    }

    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(y1, x1, y2, x2, phi12);
    let x_bar = c2_1 + c2_2;
    let dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = xy1 + xy2;
    let dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc;

    let chi12 = phi12 * (1.0 + dclenshaw_eval6(&C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz));
    let psi12 = f_asinh((1.0 / xc1 + 1.0 / xc2) * f_tan(0.5 * chi12));
    if psi12 == 0.0 && lam12 == 0.0 {
        return 0.0;
    }
    atan2d_wrap360(canon_zero(lam12), canon_zero(psi12))
}

/// Solve scalar WGS84 direct rhumb problem returning `(lat2_deg, lon2_deg)`.
///
/// `lat2` is in `[-90, 90]`, `lon2` is in `[-180, 180)`; pole overshoot returns `(NaN, NaN)`.
#[inline]
pub fn rhumb_direct_scalar(lat1: f64, lon1: f64, azi: f64, s12: f64) -> (f64, f64) {
    if !(lat1.abs() <= 90.0 && lon1.is_finite() && azi.is_finite() && s12.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let (s_azi, c_azi) = sincosd(azi);
    let (y_phi1, x_phi1) = sincosd_lat(lat1);
    let c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1);
    let xy_p1 = x_phi1 * y_phi1;
    let (y_mu1, x_mu1) = convert_aux_cs(&C_MU_PHI, y_phi1, x_phi1, c2_p1, xy_p1);

    let mu12 = (s12 * c_azi) / WGS84_RQ;
    let abs_mu12 = mu12.abs();

    // Fast chord pole-bound path: arcsin(x_mu1) >= x_mu1 guarantees no pole landing/overshoot
    if abs_mu12 < x_mu1 - 1e-9 && mu12 != 0.0 && s12 != 0.0 && s_azi != 0.0 {
        let s_m = f_sin(mu12);
        let c_m = f_cos(mu12);
        let mut y_mu2 = y_mu1 * c_m + x_mu1 * s_m;
        let mut x_mu2 = (x_mu1 * c_m - y_mu1 * s_m).max(0.0);
        let inv_r = 1.5 - 0.5 * (x_mu2 * x_mu2 + y_mu2 * y_mu2);
        y_mu2 *= inv_r;
        x_mu2 *= inv_r;

        let c2_m2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2);
        let xy_m2 = x_mu2 * y_mu2;
        let (y_phi2, x_phi2) = convert_aux_cs(&C_PHI_MU, y_mu2, x_mu2, c2_m2, xy_m2);
        let lat2 = atan2d_lat(y_phi2, x_phi2);

        let c2_m1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1);
        let xy_m1 = x_mu1 * y_mu1;
        let xc1 = convert_aux_cos_cs(&C_CHI_MU, y_mu1, x_mu1, c2_m1, xy_m1);
        let xc2 = convert_aux_cos_cs(&C_CHI_MU, y_mu2, x_mu2, c2_m2, xy_m2);

        let d2m = mu12 * mu12;
        let dsinc = dsinc_from_cs(y_mu1, x_mu1, y_mu2, x_mu2, mu12);
        let x_bar = c2_m1 + c2_m2;
        let dx = -4.0 * (y_mu1 * x_mu2 + x_mu1 * y_mu2) * dsinc;
        let d2q_dx = (0.25 * d2m) * dx;
        let z_bar = xy_m1 + xy_m2;
        let dz = 2.0 * (x_mu1 * x_mu2 - y_mu1 * y_mu2) * dsinc;

        let chi12 = mu12 * (1.0 + dclenshaw_eval6(&C_CHI_MU, x_bar, dx, d2q_dx, z_bar, dz));
        let psi12 = f_asinh((1.0 / xc1 + 1.0 / xc2) * f_tan(0.5 * chi12));
        let dlon_deg = (psi12 * (s_azi / c_azi)) * RAD2DEG;
        return (lat2, add_lon_wrap180(lon1, dlon_deg));
    }

    let colat_mu = f_atan2(x_mu1, y_mu1.abs());
    let (dist_n, dist_s) = if y_mu1 >= 0.0 {
        (colat_mu, PI - colat_mu)
    } else {
        (PI - colat_mu, colat_mu)
    };

    if mu12 > dist_n + POLE_EPS || -mu12 > dist_s + POLE_EPS {
        return (f64::NAN, f64::NAN);
    }

    let at_north = (mu12 >= dist_n - POLE_EPS) && (mu12 != 0.0 || lat1 == 90.0);
    let at_south = (-mu12 >= dist_s - POLE_EPS) && (mu12 != 0.0 || lat1 == -90.0);
    let at_pole_end = at_north || at_south;
    let at_pole_start = x_phi1 == 0.0;

    let (y_mu2, x_mu2, c2_m2, xy_m2, lat2) = if at_north {
        (1.0, 0.0, -1.0, 0.0, 90.0)
    } else if at_south {
        (-1.0, 0.0, -1.0, 0.0, -90.0)
    } else if mu12 == 0.0 {
        (
            y_mu1,
            x_mu1,
            (x_mu1 - y_mu1) * (x_mu1 + y_mu1),
            x_mu1 * y_mu1,
            canon_zero(lat1),
        )
    } else {
        let s_m = f_sin(mu12);
        let c_m = f_cos(mu12);
        let mut ym2 = y_mu1 * c_m + x_mu1 * s_m;
        let mut xm2 = (x_mu1 * c_m - y_mu1 * s_m).max(0.0);
        let inv_r = 1.5 - 0.5 * (xm2 * xm2 + ym2 * ym2);
        ym2 *= inv_r;
        xm2 *= inv_r;
        let c2m2 = (xm2 - ym2) * (xm2 + ym2);
        let xym2 = xm2 * ym2;
        let (y_phi2, x_phi2) = convert_aux_cs(&C_PHI_MU, ym2, xm2, c2m2, xym2);
        (ym2, xm2, c2m2, xym2, atan2d_lat(y_phi2, x_phi2))
    };

    let lon2 = if s12 == 0.0 || s_azi == 0.0 {
        wrap_lon180(lon1)
    } else if at_pole_start || at_pole_end {
        f64::NAN
    } else if mu12 == 0.0 {
        let r_par = WGS84_A * x_phi1 / f_sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1);
        let dlon_deg = (s12 * s_azi / r_par) * RAD2DEG;
        add_lon_wrap180(lon1, dlon_deg)
    } else {
        let c2_m1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1);
        let xy_m1 = x_mu1 * y_mu1;
        let xc1 = convert_aux_cos_cs(&C_CHI_MU, y_mu1, x_mu1, c2_m1, xy_m1);
        let xc2 = convert_aux_cos_cs(&C_CHI_MU, y_mu2, x_mu2, c2_m2, xy_m2);
        let d2m = mu12 * mu12;
        let dsinc = dsinc_from_cs(y_mu1, x_mu1, y_mu2, x_mu2, mu12);
        let x_bar = c2_m1 + c2_m2;
        let dx = -4.0 * (y_mu1 * x_mu2 + x_mu1 * y_mu2) * dsinc;
        let d2q_dx = (0.25 * d2m) * dx;
        let z_bar = xy_m1 + xy_m2;
        let dz = 2.0 * (x_mu1 * x_mu2 - y_mu1 * y_mu2) * dsinc;
        let chi12 = mu12 * (1.0 + dclenshaw_eval6(&C_CHI_MU, x_bar, dx, d2q_dx, z_bar, dz));
        let psi12 = f_asinh((1.0 / xc1 + 1.0 / xc2) * f_tan(0.5 * chi12));
        let dlon_deg = (psi12 * (s_azi / c_azi)) * RAD2DEG;
        add_lon_wrap180(lon1, dlon_deg)
    };
    (lat2, lon2)
}

// ---------------------------------------------------------------------------
// Precomputed WGS84 direct start state (for 1->K hoisted direct)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
pub(crate) struct PrecompWgs84DirectStart {
    pub valid: bool,
    pub lat1: f64,
    pub lon1_w: f64,
    pub y_mu1: f64,
    pub x_mu1: f64,
    pub dist_n: f64,
    pub dist_s: f64,
    pub c2_mu1: f64,
    pub xy_mu1: f64,
    pub inv_xc1: f64,
    pub r_par1: f64,
    pub at_pole_start: bool,
}

impl PrecompWgs84DirectStart {
    #[inline]
    pub fn new(lat1: f64, lon1: f64) -> Self {
        let la1 = canon_zero(lat1);
        if !(la1.abs() <= 90.0 && lon1.is_finite()) {
            return Self {
                valid: false,
                lat1: f64::NAN,
                lon1_w: f64::NAN,
                y_mu1: f64::NAN,
                x_mu1: f64::NAN,
                dist_n: f64::NAN,
                dist_s: f64::NAN,
                c2_mu1: f64::NAN,
                xy_mu1: f64::NAN,
                inv_xc1: f64::NAN,
                r_par1: f64::NAN,
                at_pole_start: false,
            };
        }
        let (y_phi1, x_phi1) = sincosd_lat(la1);
        let c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1);
        let xy_p1 = x_phi1 * y_phi1;
        let (y_mu1, x_mu1) = convert_aux_cs(&C_MU_PHI, y_phi1, x_phi1, c2_p1, xy_p1);
        let colat_mu = f_atan2(x_mu1, y_mu1.abs());
        let (dist_n, dist_s) = if y_mu1 >= 0.0 {
            (colat_mu, PI - colat_mu)
        } else {
            (PI - colat_mu, colat_mu)
        };
        let c2_mu1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1);
        let xy_mu1 = x_mu1 * y_mu1;
        let xc1 = convert_aux_cos_cs(&C_CHI_MU, y_mu1, x_mu1, c2_mu1, xy_mu1);
        let inv_xc1 = if xc1 != 0.0 { 1.0 / xc1 } else { f64::INFINITY };
        let r_par1 = WGS84_A * x_phi1 / f_sqrt(1.0 - WGS84_E2 * y_phi1 * y_phi1);
        Self {
            valid: true,
            lat1: la1,
            lon1_w: wrap_lon180(lon1),
            y_mu1,
            x_mu1,
            dist_n,
            dist_s,
            c2_mu1,
            xy_mu1,
            inv_xc1,
            r_par1,
            at_pole_start: x_phi1 == 0.0,
        }
    }

    #[inline]
    pub fn step(&self, azi: f64, s12: f64) -> (f64, f64) {
        if !(self.valid && azi.is_finite() && s12.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        if s12 == 0.0 {
            return (self.lat1, self.lon1_w);
        }
        let (s_azi, c_azi) = sincosd(azi);
        let mu12 = (s12 * c_azi) / WGS84_RQ;
        if mu12 > self.dist_n + POLE_EPS || -mu12 > self.dist_s + POLE_EPS {
            return (f64::NAN, f64::NAN);
        }
        let at_north = (mu12 >= self.dist_n - POLE_EPS) && (mu12 != 0.0 || self.lat1 == 90.0);
        let at_south = (-mu12 >= self.dist_s - POLE_EPS) && (mu12 != 0.0 || self.lat1 == -90.0);
        let at_pole_end = at_north || at_south;

        let (y_mu2, x_mu2, c2_m2, xy_m2, lat2) = if at_north {
            (1.0, 0.0, -1.0, 0.0, 90.0)
        } else if at_south {
            (-1.0, 0.0, -1.0, 0.0, -90.0)
        } else if mu12 == 0.0 {
            (self.y_mu1, self.x_mu1, self.c2_mu1, self.xy_mu1, self.lat1)
        } else {
            let s_m = f_sin(mu12);
            let c_m = f_cos(mu12);
            let mut ym2 = self.y_mu1 * c_m + self.x_mu1 * s_m;
            let mut xm2 = (self.x_mu1 * c_m - self.y_mu1 * s_m).max(0.0);
            let inv_r = 1.5 - 0.5 * (xm2 * xm2 + ym2 * ym2);
            ym2 *= inv_r;
            xm2 *= inv_r;
            let c2m2 = (xm2 - ym2) * (xm2 + ym2);
            let xym2 = xm2 * ym2;
            let (y_phi2, x_phi2) = convert_aux_cs(&C_PHI_MU, ym2, xm2, c2m2, xym2);
            (ym2, xm2, c2m2, xym2, atan2d_lat(y_phi2, x_phi2))
        };

        let lon2 = if s_azi == 0.0 {
            self.lon1_w
        } else if self.at_pole_start || at_pole_end {
            f64::NAN
        } else if mu12 == 0.0 {
            let dlon_deg = (s12 * s_azi / self.r_par1) * RAD2DEG;
            add_lon_wrap180(self.lon1_w, dlon_deg)
        } else {
            let xc2 = convert_aux_cos_cs(&C_CHI_MU, y_mu2, x_mu2, c2_m2, xy_m2);
            let d2m = mu12 * mu12;
            let dsinc = dsinc_from_cs(self.y_mu1, self.x_mu1, y_mu2, x_mu2, mu12);
            let x_bar = self.c2_mu1 + c2_m2;
            let dx = -4.0 * (self.y_mu1 * x_mu2 + self.x_mu1 * y_mu2) * dsinc;
            let d2q_dx = (0.25 * d2m) * dx;
            let z_bar = self.xy_mu1 + xy_m2;
            let dz = 2.0 * (self.x_mu1 * x_mu2 - self.y_mu1 * y_mu2) * dsinc;
            let chi12 = mu12 * (1.0 + dclenshaw_eval6(&C_CHI_MU, x_bar, dx, d2q_dx, z_bar, dz));
            let psi12 = f_asinh((self.inv_xc1 + 1.0 / xc2) * f_tan(0.5 * chi12));
            let dlon_deg = (psi12 * (s_azi / c_azi)) * RAD2DEG;
            add_lon_wrap180(self.lon1_w, dlon_deg)
        };
        (lat2, lon2)
    }
}

// ---------------------------------------------------------------------------
// Public Custom-Ellipsoid Scalar Rhumb Solvers (with Clenshaw-free Sphere path)
// ---------------------------------------------------------------------------

/// Solve scalar inverse rhumb problem `(azi_deg, s12_m)` on an arbitrary ellipsoid.
#[inline]
pub fn rhumb_inverse_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell: &EllipsoidParams,
) -> (f64, f64) {
    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let lam12 = lam12_rad(lon1, lon2);
    let (y1, x1) = sincosd_lat(lat1);

    if lat1 == lat2 {
        if lam12 == 0.0 {
            return (0.0, 0.0);
        }
        if x1 == 0.0 {
            return (if lam12 > 0.0 { 90.0 } else { 270.0 }, 0.0);
        }
        let r_par = if ell.is_sphere {
            ell.a * x1
        } else {
            ell.a * x1 / f_sqrt(1.0 - ell.e2 * y1 * y1)
        };
        let azi = if lam12 > 0.0 { 90.0 } else { 270.0 };
        return (azi, canon_zero(r_par * lam12.abs()));
    }

    let (y2, x2) = sincosd_lat(lat2);
    let phi12 = (lat2 - lat1) * DEG2RAD;

    if ell.is_sphere {
        let mu12 = phi12;
        if lam12 == 0.0 || x1 == 0.0 || x2 == 0.0 {
            return (
                if phi12 > 0.0 { 0.0 } else { 180.0 },
                canon_zero(ell.rq * mu12.abs()),
            );
        }
        let psi12 = f_asinh((1.0 / x1 + 1.0 / x2) * f_tan(0.5 * phi12));
        let azi = if psi12 == 0.0 && lam12 == 0.0 {
            0.0
        } else {
            atan2d_wrap360(canon_zero(lam12), canon_zero(psi12))
        };
        let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
            (ell.a * x1) * lam12.abs()
        } else if psi12.is_infinite() {
            ell.rq * mu12.abs()
        } else if psi12.abs() < 1e100 {
            ell.rq * f_sqrt(lam12 * lam12 + psi12 * psi12) * (mu12 / psi12).abs()
        } else {
            ell.rq * f_hypot(lam12, psi12) * (mu12 / psi12).abs()
        };
        return (azi, canon_zero(s12));
    }

    let c2_1 = (x1 - y1) * (x1 + y1);
    let c2_2 = (x2 - y2) * (x2 + y2);
    let xy1 = x1 * y1;
    let xy2 = x2 * y2;
    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(y1, x1, y2, x2, phi12);
    let x_bar = c2_1 + c2_2;
    let dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = xy1 + xy2;
    let dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc;

    let mu12 = phi12 * (1.0 + dclenshaw_eval6(&ell.c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz));
    if lam12 == 0.0 || x1 == 0.0 || x2 == 0.0 {
        return (
            if phi12 > 0.0 { 0.0 } else { 180.0 },
            canon_zero(ell.rq * mu12.abs()),
        );
    }

    let xc1 = convert_aux_cos_cs(&ell.c_chi_phi, y1, x1, c2_1, xy1);
    let xc2 = convert_aux_cos_cs(&ell.c_chi_phi, y2, x2, c2_2, xy2);
    if xc1 == 0.0 || xc2 == 0.0 {
        return (
            if phi12 > 0.0 { 0.0 } else { 180.0 },
            canon_zero(ell.rq * mu12.abs()),
        );
    }
    let chi12 = phi12 * (1.0 + dclenshaw_eval6(&ell.c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz));
    let psi12 = f_asinh((1.0 / xc1 + 1.0 / xc2) * f_tan(0.5 * chi12));

    let azi = if psi12 == 0.0 && lam12 == 0.0 {
        0.0
    } else {
        atan2d_wrap360(canon_zero(lam12), canon_zero(psi12))
    };
    let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
        let r_par = ell.a * x1 / f_sqrt(1.0 - ell.e2 * y1 * y1);
        r_par * lam12.abs()
    } else if psi12.is_infinite() {
        ell.rq * mu12.abs()
    } else if psi12.abs() < 1e100 {
        ell.rq * f_sqrt(lam12 * lam12 + psi12 * psi12) * (mu12 / psi12).abs()
    } else {
        ell.rq * f_hypot(lam12, psi12) * (mu12 / psi12).abs()
    };
    (azi, canon_zero(s12))
}

/// Solve scalar rhumb distance `s12` (m) on an arbitrary ellipsoid.
#[inline]
pub fn rhumb_distance_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell: &EllipsoidParams,
) -> f64 {
    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
        return f64::NAN;
    }
    if lat1 == lat2 && (lon1 == lon2 || lat1.abs() == 90.0) {
        return 0.0;
    }
    let lam12 = lam12_rad(lon1, lon2);
    let (y1, x1) = sincosd_lat(lat1);
    if lat1 == lat2 {
        let r_par = if ell.is_sphere {
            ell.a * x1
        } else {
            ell.a * x1 / f_sqrt(1.0 - ell.e2 * y1 * y1)
        };
        return canon_zero(r_par * lam12.abs());
    }

    let (y2, x2) = sincosd_lat(lat2);
    let phi12 = (lat2 - lat1) * DEG2RAD;

    if ell.is_sphere {
        if lam12 == 0.0 || x1 == 0.0 || x2 == 0.0 {
            return canon_zero(ell.rq * phi12.abs());
        }
        let psi12 = f_asinh((1.0 / x1 + 1.0 / x2) * f_tan(0.5 * phi12));
        let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
            (ell.a * x1) * lam12.abs()
        } else if psi12.is_infinite() {
            ell.rq * phi12.abs()
        } else if psi12.abs() < 1e100 {
            ell.rq * f_sqrt(lam12 * lam12 + psi12 * psi12) * (phi12 / psi12).abs()
        } else {
            ell.rq * f_hypot(lam12, psi12) * (phi12 / psi12).abs()
        };
        return canon_zero(s12);
    }

    let c2_1 = (x1 - y1) * (x1 + y1);
    let c2_2 = (x2 - y2) * (x2 + y2);
    let xy1 = x1 * y1;
    let xy2 = x2 * y2;
    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(y1, x1, y2, x2, phi12);
    let x_bar = c2_1 + c2_2;
    let dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = xy1 + xy2;
    let dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc;

    let mu12 = phi12 * (1.0 + dclenshaw_eval6(&ell.c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz));
    if lam12 == 0.0 || x1 == 0.0 || x2 == 0.0 {
        return canon_zero(ell.rq * mu12.abs());
    }

    let xc1 = convert_aux_cos_cs(&ell.c_chi_phi, y1, x1, c2_1, xy1);
    let xc2 = convert_aux_cos_cs(&ell.c_chi_phi, y2, x2, c2_2, xy2);
    if xc1 == 0.0 || xc2 == 0.0 {
        return canon_zero(ell.rq * mu12.abs());
    }
    let chi12 = phi12 * (1.0 + dclenshaw_eval6(&ell.c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz));
    let psi12 = f_asinh((1.0 / xc1 + 1.0 / xc2) * f_tan(0.5 * chi12));

    let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
        let r_par = ell.a * x1 / f_sqrt(1.0 - ell.e2 * y1 * y1);
        r_par * lam12.abs()
    } else if psi12.is_infinite() {
        ell.rq * mu12.abs()
    } else if psi12.abs() < 1e100 {
        ell.rq * f_sqrt(lam12 * lam12 + psi12 * psi12) * (mu12 / psi12).abs()
    } else {
        ell.rq * f_hypot(lam12, psi12) * (mu12 / psi12).abs()
    };
    canon_zero(s12)
}

/// Solve scalar rhumb azimuth `[0, 360)` on an arbitrary ellipsoid.
#[inline]
pub fn rhumb_azimuth_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell: &EllipsoidParams,
) -> f64 {
    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
        return f64::NAN;
    }
    let lam12 = lam12_rad(lon1, lon2);
    if lat1 == lat2 {
        if lam12 > 0.0 {
            return 90.0;
        }
        if lam12 < 0.0 {
            return 270.0;
        }
        return 0.0;
    }
    let phi12 = (lat2 - lat1) * DEG2RAD;
    if lam12 == 0.0 || lat1.abs() == 90.0 || lat2.abs() == 90.0 {
        return if phi12 > 0.0 { 0.0 } else { 180.0 };
    }

    let (y1, x1) = sincosd_lat(lat1);
    let (y2, x2) = sincosd_lat(lat2);
    let psi12 = if ell.is_sphere {
        f_asinh((1.0 / x1 + 1.0 / x2) * f_tan(0.5 * phi12))
    } else {
        let c2_1 = (x1 - y1) * (x1 + y1);
        let c2_2 = (x2 - y2) * (x2 + y2);
        let xy1 = x1 * y1;
        let xy2 = x2 * y2;
        let xc1 = convert_aux_cos_cs(&ell.c_chi_phi, y1, x1, c2_1, xy1);
        let xc2 = convert_aux_cos_cs(&ell.c_chi_phi, y2, x2, c2_2, xy2);
        if xc1 == 0.0 || xc2 == 0.0 {
            return if phi12 > 0.0 { 0.0 } else { 180.0 };
        }
        let d2 = phi12 * phi12;
        let dsinc = dsinc_from_cs(y1, x1, y2, x2, phi12);
        let x_bar = c2_1 + c2_2;
        let dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc;
        let d2q_dx = (0.25 * d2) * dx;
        let z_bar = xy1 + xy2;
        let dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc;
        let chi12 = phi12 * (1.0 + dclenshaw_eval6(&ell.c_chi_phi, x_bar, dx, d2q_dx, z_bar, dz));
        f_asinh((1.0 / xc1 + 1.0 / xc2) * f_tan(0.5 * chi12))
    };
    if psi12 == 0.0 && lam12 == 0.0 {
        return 0.0;
    }
    atan2d_wrap360(canon_zero(lam12), canon_zero(psi12))
}

/// Solve scalar direct rhumb problem `(lat2_deg, lon2_deg)` on an arbitrary ellipsoid.
#[inline]
pub fn rhumb_direct_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    azi: f64,
    s12: f64,
    ell: &EllipsoidParams,
) -> (f64, f64) {
    if !(lat1.abs() <= 90.0 && lon1.is_finite() && azi.is_finite() && s12.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let (s_azi, c_azi) = sincosd(azi);
    let (y_phi1, x_phi1) = sincosd_lat(lat1);

    let (y_mu1, x_mu1) = if ell.is_sphere {
        (y_phi1, x_phi1)
    } else {
        let c2_p1 = (x_phi1 - y_phi1) * (x_phi1 + y_phi1);
        let xy_p1 = x_phi1 * y_phi1;
        convert_aux_cs(&ell.c_mu_phi, y_phi1, x_phi1, c2_p1, xy_p1)
    };

    let mu12 = (s12 * c_azi) / ell.rq;
    let colat_mu = f_atan2(x_mu1, y_mu1.abs());
    let (dist_n, dist_s) = if y_mu1 >= 0.0 {
        (colat_mu, PI - colat_mu)
    } else {
        (PI - colat_mu, colat_mu)
    };

    if mu12 > dist_n + POLE_EPS || -mu12 > dist_s + POLE_EPS {
        return (f64::NAN, f64::NAN);
    }

    let at_north = (mu12 >= dist_n - POLE_EPS) && (mu12 != 0.0 || lat1 == 90.0);
    let at_south = (-mu12 >= dist_s - POLE_EPS) && (mu12 != 0.0 || lat1 == -90.0);
    let at_pole_end = at_north || at_south;

    let (y_mu2, x_mu2, lat2) = if at_north {
        (1.0, 0.0, 90.0)
    } else if at_south {
        (-1.0, 0.0, -90.0)
    } else if mu12 == 0.0 {
        (y_mu1, x_mu1, canon_zero(lat1))
    } else {
        let s_m = f_sin(mu12);
        let c_m = f_cos(mu12);
        let mut ym2 = y_mu1 * c_m + x_mu1 * s_m;
        let mut xm2 = (x_mu1 * c_m - y_mu1 * s_m).max(0.0);
        let inv_r = 1.5 - 0.5 * (xm2 * xm2 + ym2 * ym2);
        ym2 *= inv_r;
        xm2 *= inv_r;
        let la2 = if ell.is_sphere {
            atan2d_lat(ym2, xm2)
        } else {
            let c2_m2 = (xm2 - ym2) * (xm2 + ym2);
            let xy_m2 = xm2 * ym2;
            let (y_phi2, x_phi2) = convert_aux_cs(&ell.c_phi_mu, ym2, xm2, c2_m2, xy_m2);
            atan2d_lat(y_phi2, x_phi2)
        };
        (ym2, xm2, la2)
    };

    let lon2 = if s12 == 0.0 || s_azi == 0.0 {
        wrap_lon180(lon1)
    } else if x_phi1 == 0.0 || at_pole_end {
        f64::NAN
    } else if mu12 == 0.0 {
        let r_par1 = if ell.is_sphere {
            ell.a * x_phi1
        } else {
            ell.a * x_phi1 / f_sqrt(1.0 - ell.e2 * y_phi1 * y_phi1)
        };
        let dlon_deg = (s12 * s_azi / r_par1) * RAD2DEG;
        add_lon_wrap180(lon1, dlon_deg)
    } else if ell.is_sphere {
        let psi12 = f_asinh((1.0 / x_mu1 + 1.0 / x_mu2) * f_tan(0.5 * mu12));
        let dlon_deg = (psi12 * (s_azi / c_azi)) * RAD2DEG;
        add_lon_wrap180(lon1, dlon_deg)
    } else {
        let c2_m1 = (x_mu1 - y_mu1) * (x_mu1 + y_mu1);
        let xy_m1 = x_mu1 * y_mu1;
        let c2_m2 = (x_mu2 - y_mu2) * (x_mu2 + y_mu2);
        let xy_m2 = x_mu2 * y_mu2;
        let xc1 = convert_aux_cos_cs(&ell.c_chi_mu, y_mu1, x_mu1, c2_m1, xy_m1);
        let xc2 = convert_aux_cos_cs(&ell.c_chi_mu, y_mu2, x_mu2, c2_m2, xy_m2);
        let d2m = mu12 * mu12;
        let dsinc = dsinc_from_cs(y_mu1, x_mu1, y_mu2, x_mu2, mu12);
        let x_bar = c2_m1 + c2_m2;
        let dx = -4.0 * (y_mu1 * x_mu2 + x_mu1 * y_mu2) * dsinc;
        let d2q_dx = (0.25 * d2m) * dx;
        let z_bar = xy_m1 + xy_m2;
        let dz = 2.0 * (x_mu1 * x_mu2 - y_mu1 * y_mu2) * dsinc;
        let chi12 = mu12 * (1.0 + dclenshaw_eval6(&ell.c_chi_mu, x_bar, dx, d2q_dx, z_bar, dz));
        let psi12 = f_asinh((1.0 / xc1 + 1.0 / xc2) * f_tan(0.5 * chi12));
        let dlon_deg = (psi12 * (s_azi / c_azi)) * RAD2DEG;
        add_lon_wrap180(lon1, dlon_deg)
    };
    (lat2, lon2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgs84_known_legs_and_edge_cases() {
        // Equator 1 deg
        let (az, s) = rhumb_inverse_scalar(0.0, 0.0, 0.0, 1.0);
        assert_eq!(az, 90.0);
        assert!((s - 111_319.490_793_273_57).abs() < 1e-9);
        assert_eq!(rhumb_distance_scalar(0.0, 0.0, 0.0, 1.0), s);
        assert_eq!(rhumb_azimuth_scalar(0.0, 0.0, 0.0, 1.0), az);

        // Coincident, poles, antimeridian, invalid
        assert_eq!(rhumb_inverse_scalar(30.0, 10.0, 30.0, 10.0), (0.0, 0.0));
        assert_eq!(rhumb_inverse_scalar(90.0, 0.0, 90.0, 90.0), (90.0, 0.0));
        assert_eq!(rhumb_inverse_scalar(90.0, 0.0, 90.0, -90.0), (270.0, 0.0));
        assert_eq!(rhumb_inverse_scalar(90.0, 0.0, 90.0, 0.0), (0.0, 0.0));

        let (az_np, s_np) = rhumb_inverse_scalar(0.0, 0.0, 90.0, 45.0);
        assert_eq!(az_np, 0.0);
        assert!((s_np - 10_001_965.729_312_723).abs() < 1e-8);

        let (az_bad, s_bad) = rhumb_inverse_scalar(95.0, 0.0, 0.0, 0.0);
        assert!(az_bad.is_nan() && s_bad.is_nan());

        // Direct round-trip & huge s12 = 1e300 wrap
        let (az_sf, s_sf) = rhumb_inverse_scalar(37.5, -122.4, 51.5, -0.1);
        let (la2, lo2) = rhumb_direct_scalar(37.5, -122.4, az_sf, s_sf);
        assert!((la2 - 51.5).abs() < 1e-12);
        assert!((lo2 - (-0.1)).abs() < 1e-12);

        let (la_big, lo_big) = rhumb_direct_scalar(30.0, 10.0, 90.0, 1e300);
        assert_eq!(la_big, 30.0);
        assert_eq!(lo_big, 10.0);

        // Pole landing & overshoot
        let (la_land, lo_land) = rhumb_direct_scalar(0.0, 10.0, 0.0, s_np);
        assert_eq!(la_land, 90.0);
        assert_eq!(lo_land, 10.0);
        let (la_over, lo_over) = rhumb_direct_scalar(0.0, 10.0, 0.0, s_np + 1.0);
        assert!(la_over.is_nan() && lo_over.is_nan());
    }

    #[test]
    fn custom_ellipsoid_matches_wgs84_and_sphere() {
        let w = EllipsoidParams::WGS84;
        let (a1, s1) = rhumb_inverse_scalar(36.85, -76.29, 50.80, -1.09);
        let (a2, s2) = rhumb_inverse_ellipsoid_scalar(36.85, -76.29, 50.80, -1.09, &w);
        assert_eq!(a1, a2);
        assert_eq!(s1, s2);

        let sphere = EllipsoidParams::new(6_371_000.0, 0.0).unwrap();
        let (az_s, d_s) = rhumb_inverse_ellipsoid_scalar(0.0, 0.0, 0.0, 90.0, &sphere);
        assert_eq!(az_s, 90.0);
        assert!((d_s - 0.5 * PI * 6_371_000.0).abs() < 1e-9);
        let (la2, lo2) = rhumb_direct_ellipsoid_scalar(30.0, 10.0, 90.0, 1e300, &sphere);
        assert_eq!(la2, 30.0);
        assert_eq!(lo2, -174.0);
    }
}
