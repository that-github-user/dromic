//! Karney (2013) geodesic polygon area and perimeter (`GeodPolygonArea`).
//!
//! Upstream provenance and license:
//! - Ported from GeographicLib v2.4 `src/PolygonArea.cpp` / `src/geodesic.c` (MIT License,
//!   Copyright (c) 2008-2024 Charles Karney).
//! - Uses 106-bit Dekker/Shewchuk compensated accumulation (`Accumulator`) for both signed
//!   area and perimeter, plus Karney's prime-meridian crossing parity (`transit`) for
//!   pole-enclosing and antimeridian-spanning polygons.
//! - Matches `pyproj.Geod.polygon_area_perimeter` conventions: counter-clockwise positive
//!   area reduced into `(-area0/2, area0/2]`, `M <= 1 -> (0.0, 0.0)`, invalid vertex -> `(NaN, NaN)`.
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible.

use crate::geodesic::scalar::{
    GeodesicEllipsoid, OUT_AREA, OUT_DISTANCE, WGS84_GEOD, ang_diff_geod, ang_normalize,
    gen_inverse_ellipsoid,
};
use crate::math::{canon_zero, two_sum};

#[cfg(feature = "std")]
#[inline(always)]
fn f_round_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// IEEE-754 remainder `x - round_ties_even(x / y) * y` for finite `y > 0`.
#[inline]
fn rem_ieee_pos(x: f64, y: f64) -> f64 {
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::remainder(x, y)
    }
    #[cfg(feature = "std")]
    {
        if !x.is_finite() || !y.is_finite() || y <= 0.0 {
            return f64::NAN;
        }
        let q = f_round_even(x / y);
        let mut r = (-q).mul_add(y, x);
        let half = 0.5 * y;
        if r > half {
            r -= y;
        } else if r < -half {
            r += y;
        }
        r
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = (x, y);
        0.0
    }
}

/// 106-bit Dekker/Shewchuk compensated floating-point accumulator (GeographicLib `Accumulator`).
#[derive(Copy, Clone, Debug, Default)]
pub struct Accumulator {
    s0: f64,
    s1: f64,
}

impl Accumulator {
    /// Create a zero accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self { s0: 0.0, s1: 0.0 }
    }

    /// Add `y` with full 106-bit compensation.
    #[inline]
    pub fn add(&mut self, y: f64) {
        let (z, u) = two_sum(y, self.s1);
        let (s0, s1) = two_sum(z, self.s0);
        if s0 == 0.0 {
            self.s0 = u;
            self.s1 = 0.0;
        } else {
            self.s0 = s0;
            self.s1 = s1 + u;
        }
    }

    /// Negate accumulated sum in place.
    #[inline]
    pub fn negate(&mut self) {
        self.s0 = -self.s0;
        self.s1 = -self.s1;
    }

    /// Reduce accumulated sum modulo `y > 0` into `[-y/2, y/2]`.
    #[inline]
    pub fn rem(&mut self, y: f64) {
        self.s0 = rem_ieee_pos(self.s0, y);
        self.add(0.0);
    }

    /// Leading `f64` sum.
    #[inline]
    pub const fn sum(&self) -> f64 {
        self.s0
    }
}

/// Count prime-meridian (`lon = 0`) crossings along the shortest geodesic from `lon1` to `lon2`.
///
/// Returns `+1` for an eastward crossing, `-1` for a westward crossing, and `0` otherwise.
#[inline]
fn transit(lon1: f64, lon2: f64) -> i64 {
    let (lon12, _) = ang_diff_geod(lon1, lon2);
    let l1 = ang_normalize(lon1);
    let l2 = ang_normalize(lon2);
    if lon12 > 0.0 && ((l1 < 0.0 && l2 >= 0.0) || (l1 > 0.0 && l2 == 0.0)) {
        1
    } else if lon12 < 0.0 && l1 >= 0.0 && l2 < 0.0 {
        -1
    } else {
        0
    }
}

/// Stateful incremental Karney (2013) geodesic polygon / polyline area & perimeter accumulator.
#[derive(Copy, Clone, Debug)]
pub struct GeodPolygonArea<'a> {
    ell: &'a GeodesicEllipsoid,
    area0: f64,
    polyline: bool,
    area_acc: Accumulator,
    perim_acc: Accumulator,
    crossings: i64,
    num: usize,
    lat0: f64,
    lon0: f64,
    lat1: f64,
    lon1: f64,
    invalid: bool,
}

impl<'a> GeodPolygonArea<'a> {
    /// Create a new polygon (`polyline == false`) or polyline (`polyline == true`) accumulator.
    #[inline]
    pub fn new(ell: &'a GeodesicEllipsoid, polyline: bool) -> Self {
        Self {
            ell,
            area0: ell.total_area(),
            polyline,
            area_acc: Accumulator::new(),
            perim_acc: Accumulator::new(),
            crossings: 0,
            num: 0,
            lat0: f64::NAN,
            lon0: f64::NAN,
            lat1: f64::NAN,
            lon1: f64::NAN,
            invalid: false,
        }
    }

    /// Add a vertex `(lat, lon)` in degrees.
    #[inline]
    pub fn add_point(&mut self, lat: f64, lon: f64) {
        if !(lat.abs() <= 90.0 && lon.is_finite()) {
            self.invalid = true;
            return;
        }
        let lon_n = ang_normalize(lon);
        if self.num == 0 {
            self.lat0 = lat;
            self.lon0 = lon_n;
        } else {
            let mask = if self.polyline {
                OUT_DISTANCE
            } else {
                OUT_DISTANCE | OUT_AREA
            };
            let inv = gen_inverse_ellipsoid(self.ell, self.lat1, self.lon1, lat, lon_n, mask);
            self.perim_acc.add(inv.s12);
            if !self.polyline {
                self.area_acc.add(inv.big_s12);
                self.crossings += transit(self.lon1, lon_n);
            }
        }
        self.lat1 = lat;
        self.lon1 = lon_n;
        self.num += 1;
    }

    /// Finalize `(area_m2, perimeter_m)` without mutating accumulated state.
    ///
    /// - `reverse == false`: counter-clockwise positive area (matching `pyproj` and `dromic`).
    /// - `sign == true`: reduce area into `(-area0/2, area0/2]`.
    pub fn compute(&self, reverse: bool, sign: bool) -> (f64, f64) {
        if self.invalid {
            return (f64::NAN, f64::NAN);
        }
        if self.num < 2 {
            return (0.0, 0.0);
        }
        if self.polyline {
            return (0.0, canon_zero(self.perim_acc.sum()));
        }

        let mut perim = self.perim_acc;
        let mut tempsum = self.area_acc;
        let inv = gen_inverse_ellipsoid(
            self.ell,
            self.lat1,
            self.lon1,
            self.lat0,
            self.lon0,
            OUT_DISTANCE | OUT_AREA,
        );
        perim.add(inv.s12);
        tempsum.add(inv.big_s12);
        let crossings = self.crossings + transit(self.lon1, self.lon0);

        tempsum.rem(self.area0);
        if (crossings & 1) != 0 {
            tempsum.add((if tempsum.sum() < 0.0 { 1.0 } else { -1.0 }) * 0.5 * self.area0);
        }
        if !reverse {
            tempsum.negate();
        }
        if sign {
            if tempsum.sum() > 0.5 * self.area0 {
                tempsum.add(-self.area0);
            } else if tempsum.sum() <= -0.5 * self.area0 {
                tempsum.add(self.area0);
            }
        } else if tempsum.sum() >= self.area0 {
            tempsum.add(-self.area0);
        } else if tempsum.sum() < 0.0 {
            tempsum.add(self.area0);
        }

        (canon_zero(tempsum.sum()), canon_zero(perim.sum()))
    }
}

/// Compute WGS84 geodesic polygon `(area_m2, perimeter_m)` (or `(0.0, length_m)` when `polyline == true`).
///
/// Counter-clockwise vertex order produces positive area in `(-area0/2, area0/2]`, matching
/// `pyproj.Geod.polygon_area_perimeter`. `M <= 1` returns `(0.0, 0.0)`; mismatched slice lengths
/// or any domain-invalid vertex return `(NaN, NaN)`.
#[inline]
pub fn geodesic_polygon_area_perimeter(lats: &[f64], lons: &[f64], polyline: bool) -> (f64, f64) {
    geodesic_polygon_area_perimeter_ellipsoid(lats, lons, &WGS84_GEOD, polyline)
}

/// Compute geodesic polygon `(area_m2, perimeter_m)` on an arbitrary [`GeodesicEllipsoid`].
pub fn geodesic_polygon_area_perimeter_ellipsoid(
    lats: &[f64],
    lons: &[f64],
    ell: &GeodesicEllipsoid,
    polyline: bool,
) -> (f64, f64) {
    if lats.len() != lons.len() {
        return (f64::NAN, f64::NAN);
    }
    let m = lats.len();
    if m <= 1 {
        return (0.0, 0.0);
    }
    let mut poly = GeodPolygonArea::new(ell, polyline);
    for i in 0..m {
        poly.add_point(lats[i], lons[i]);
        if poly.invalid {
            return (f64::NAN, f64::NAN);
        }
    }
    poly.compute(false, true)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn pyproj_oracle_polygon_area_perimeter() {
        type PolyCase<'a> = (&'a str, &'a [f64], &'a [f64], f64, f64);
        let cases: [PolyCase<'_>; 14] = [
            (
                "ccw_1x1",
                &[0.0, 0.0, 1.0, 1.0],
                &[0.0, 1.0, 1.0, 0.0],
                12_308_778_361.469_452,
                443_770.917_248_301_96,
            ),
            (
                "cw_1x1",
                &[0.0, 1.0, 1.0, 0.0],
                &[0.0, 0.0, 1.0, 1.0],
                -12_308_778_361.469_452,
                443_770.917_248_301_96,
            ),
            (
                "antimerid",
                &[0.0, 0.0, 1.0, 1.0],
                &[179.0, -179.0, -179.0, 179.0],
                24_619_443_759.277_203,
                666_393.054_798_880_1,
            ),
            (
                "np_ccw",
                &[89.0, 89.0, 89.0],
                &[0.0, 120.0, -120.0],
                16_207_615_128.343_75,
                580_370.979_751_023_9,
            ),
            (
                "np_cw",
                &[89.0, 89.0, 89.0],
                &[0.0, -120.0, 120.0],
                -16_207_615_128.343_75,
                580_370.979_751_023_9,
            ),
            (
                "sp_ccw",
                &[-89.0, -89.0, -89.0],
                &[0.0, -120.0, 120.0],
                16_207_615_128.343_75,
                580_370.979_751_023_9,
            ),
            (
                "sp_cw",
                &[-89.0, -89.0, -89.0],
                &[0.0, 120.0, -120.0],
                -16_207_615_128.343_75,
                580_370.979_751_023_9,
            ),
            (
                "big_hemi",
                &[0.0, 0.0, 0.0],
                &[0.0, 120.0, -120.0],
                255_032_810_862_044.22,
                40_075_016.685_578_48,
            ),
            (
                "big_gt_hemi",
                &[-10.0, -10.0, -10.0],
                &[0.0, 120.0, -120.0],
                -183_887_675_016_593.8,
                39_092_082.834_075_66,
            ),
            (
                "prime_0_180",
                &[0.0, 45.0, 45.0, 0.0],
                &[0.0, 0.0, 180.0, 180.0],
                0.0,
                40_007_862.917_250_894,
            ),
            (
                "pole_vtx",
                &[90.0, 0.0, 0.0],
                &[0.0, 0.0, 90.0],
                63_758_202_715_511.055,
                30_022_685.630_020_067,
            ),
            ("2pts", &[0.0, 1.0], &[0.0, 1.0], 0.0, 313_799.136_582_680_5),
            ("1pt", &[0.0], &[0.0], 0.0, 0.0),
            ("0pts", &[], &[], 0.0, 0.0),
        ];

        for &(name, lats, lons, exp_area, exp_perim) in &cases {
            let (area, perim) = geodesic_polygon_area_perimeter(lats, lons, false);
            let area_tol = 1e-3 + 1e-11 * exp_area.abs();
            let perim_tol = 15e-9;
            assert!(
                (area - exp_area).abs() <= area_tol,
                "{name}: area got {area}, exp {exp_area}, diff {}",
                (area - exp_area).abs()
            );
            assert!(
                (perim - exp_perim).abs() <= perim_tol,
                "{name}: perim got {perim}, exp {exp_perim}, diff {}",
                (perim - exp_perim).abs()
            );
        }

        // Polyline mode returns (0.0, open_length)
        let (pa, pp) = geodesic_polygon_area_perimeter(&[0.0, 0.0, 0.0], &[0.0, 1.0, 2.0], true);
        assert_eq!(pa, 0.0);
        assert!((pp - 222_638.981_586_547_14).abs() < 1e-8);

        // Sphere & prolate ellipsoids
        let sphere = GeodesicEllipsoid::new(6_371_000.0, 0.0).unwrap();
        let (sa, sp) = geodesic_polygon_area_perimeter_ellipsoid(
            &[0.0, 0.0, 10.0, 10.0],
            &[0.0, 10.0, 10.0, 0.0],
            &sphere,
            false,
        );
        assert!((sa - 1_233_200_832_227.867).abs() < 1e-1);
        assert!((sp - 4_430_862.023_926_792).abs() < 15e-9);
        let (sna, snp) = geodesic_polygon_area_perimeter_ellipsoid(
            &[80.0, 80.0, 80.0],
            &[0.0, 120.0, -120.0],
            &sphere,
            false,
        );
        assert!((sna - 1_620_539_190_892.5).abs() < 1.0);
        assert!((snp - 5_770_459.676_514_776).abs() < 15e-9);

        let prolate = GeodesicEllipsoid::new(6_378_137.0, -0.005).unwrap();
        let (ra, rp) = geodesic_polygon_area_perimeter_ellipsoid(
            &[0.0, 0.0, 10.0, 10.0],
            &[0.0, 10.0, 10.0, 0.0],
            &prolate,
            false,
        );
        assert!((ra - 1_248_073_460_167.912_6).abs() < 1.0);
        assert!((rp - 4_457_638.332_613_965_5).abs() < 15e-9);
        let (rna, rnp) = geodesic_polygon_area_perimeter_ellipsoid(
            &[80.0, 80.0, 80.0],
            &[0.0, 120.0, -120.0],
            &prolate,
            false,
        );
        assert!((rna - 1_608_537_101_709.781_2).abs() < 1.0);
        assert!((rnp - 5_749_045.349_709_45).abs() < 15e-9);

        // Invalid vertex -> (NaN, NaN)
        let (ia, ip) = geodesic_polygon_area_perimeter(&[0.0, 95.0, 1.0], &[0.0, 1.0, 1.0], false);
        assert!(ia.is_nan() && ip.is_nan());
    }
}
