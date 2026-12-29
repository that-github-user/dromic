//! Distances `(xtd, atd)` of a point from a WGS84 geodesic or loxodrome and along it.
//!
//! The nearest point of the line comes from a fixed number of samples, see the notes in
//! `geodesic_foot.rs` and `rhumb_foot.rs`. There is no iteration and no convergence criterion.
//!
//! Conventions:
//! - `xtd` is the length in meters of the geodesic from the line to the point, positive to the right
//!   (starboard) of the direction from the first point of the segment to the second one, and negative
//!   to the left. `atd` is the length along the line from the first point of the segment to the nearest
//!   point, negative behind the first point.
//! - The first point itself has the result `(0, 0)`, the second one `(0, s12)` with the length `s12` of
//!   the segment. Coordinates that are not valid and segments without length give `NaN`.
//! - With `clamp = true` the nearest point belongs to the segment. If this is one of its ends, `xtd` is
//!   the distance from there, with the sign of the side where the point lies.
//! - A geodesic counts for half a revolution in both directions. Of an oblique loxodrome, which turns
//!   about the poles infinitely often, the turns next to the segment count, and all turns if a pole is
//!   nearer than those. A loxodrome ends `1e-12` radians (6 micrometers) before the poles.

use crate::geometry::geodesic_foot::{CrossTrack, FromLeg, Leg};
use crate::geometry::lanes::{map, single};
use crate::geometry::rhumb_foot::{FromRhumbLeg, RhumbCrossTrack, RhumbLeg};
use crate::pool::ExecOpts;

/// Distances `(xtd, atd)` in meters of the point `(lat3, lon3)` from the WGS84 geodesic through the first
/// two points and along it, see the conventions of this module.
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
    single(CrossTrack { clamp }, [lat1, lon1, lat2, lon2, lat3, lon3]).into()
}

/// [`geodesic_cross_track_scalar`] for one segment and a list of points, with the same results bit for
/// bit, for any number of threads.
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
    if let Some(leg) = Leg::between([lat1, lon1], [lat2, lon2]) {
        map(
            FromLeg { leg, clamp },
            [lat3, lon3],
            [out_xtd, out_atd],
            opts,
        );
    } else {
        let n = lat3.len().min(lon3.len());
        let n = n.min(out_xtd.len()).min(out_atd.len());
        out_xtd[..n].fill(f64::NAN);
        out_atd[..n].fill(f64::NAN);
    }
}

/// [`geodesic_cross_track_scalar`] for lists, with the same results bit for bit, for any number of
/// threads.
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
    map(
        CrossTrack { clamp },
        [lat1, lon1, lat2, lon2, lat3, lon3],
        [out_xtd, out_atd],
        opts,
    );
}

/// Distances `(xtd, atd)` in meters of the point `(lat3, lon3)` from the WGS84 loxodrome through the first
/// two points and along it, see the conventions of this module.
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
    single(
        RhumbCrossTrack { clamp },
        [lat1, lon1, lat2, lon2, lat3, lon3],
    )
    .into()
}

/// [`rhumb_cross_track_scalar`] for one segment and a list of points, with the same results bit for
/// bit, for any number of threads.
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
    if let Some(leg) = RhumbLeg::between([lat1, lon1], [lat2, lon2]) {
        map(
            FromRhumbLeg { leg, clamp },
            [lat3, lon3],
            [out_xtd, out_atd],
            opts,
        );
    } else {
        let n = lat3.len().min(lon3.len());
        let n = n.min(out_xtd.len()).min(out_atd.len());
        out_xtd[..n].fill(f64::NAN);
        out_atd[..n].fill(f64::NAN);
    }
}

/// [`rhumb_cross_track_scalar`] for lists, with the same results bit for bit, for any number of
/// threads.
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
    map(
        RhumbCrossTrack { clamp },
        [lat1, lon1, lat2, lon2, lat3, lon3],
        [out_xtd, out_atd],
        opts,
    );
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{vec, vec::Vec};

    use super::*;
    use crate::constants::DEG2RAD;
    use crate::geodesic::scalar::{
        geodesic_direct_scalar, geodesic_distance_scalar, geodesic_inverse_scalar,
    };
    use crate::math::f_cos;
    use crate::rhumb::scalar::{rhumb_direct_scalar, rhumb_distance_scalar, rhumb_inverse_scalar};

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
