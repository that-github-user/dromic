//! Slopes of the direct problem: how the end of a geodesic changes with its start, its azimuth, and
//! its length.
//!
//! The slopes are closed formulas with the reduced length and the geodesic scales
//! (`docs/derivation.md`, Section 5.6). They come from the numbers that the direct problem computes
//! anyway, and hold for all ellipsoids.
//!
//! # Example
//!
//! ```
//! use dromic_core::geodesic::direct_slopes::geodesic_direct_slopes_f64;
//! use dromic_core::geodesic::scalar::WGS84_GEOD;
//! use dromic_core::pool::ExecOpts;
//!
//! // 1000 km to the north from the equator, and what a meter more changes
//! let lines: [&[f64]; 4] = [&[0.0], &[0.0], &[0.0], &[1e6]];
//! let mut columns = [[0.0]; 12];
//! let out = columns.each_mut().map(|x| &mut x[..]);
//! geodesic_direct_slopes_f64(lines, &WGS84_GEOD, out, ExecOpts::SERIAL);
//! let [lat2, _, _, _, _, per_meter, ..] = columns;
//! assert!((lat2[0] - 9.0429).abs() < 1e-4 && (per_meter[0] * 110_600.0 - 1.0).abs() < 1e-3);
//! ```

use crate::constants::RAD2DEG;
use crate::geodesic::scalar::{
    GeodesicEllipsoid, WGS84_GEOD, direct_course, geodesic_direct_ellipsoid_scalar,
    geodesic_direct_scalar,
};
use crate::geodesic::simd::{
    Course, ELL_CUSTOM, ELL_SPHERE, ELL_WGS84, GeodSimdParams, a1m1_a2m1_simd, d_series_simd,
    direct_course_simd, longest_direct,
};
use crate::pool::ExecOpts;
use crate::simd::math::clenshaw_sin2_simd;
use crate::simd::{SimdF64, SimdKernel, dispatch_single};
use crate::with_slopes::{WithSlopes, evaluate, first};

/// `sum_l c[l - 1] sin(2 l x)` for the sine and the cosine of `x`.
#[inline(always)]
fn waves<S: SimdF64>(c: &[S; 6], [sin, cos]: [S; 2]) -> S {
    let half = cos.sub(sin).mul(cos.add(sin));
    clenshaw_sin2_simd(sin.add(sin).mul(cos), half.add(half), c)
}

/// The constants of [`WGS84_GEOD`] are known when the kernels are compiled.
#[inline(always)]
pub(crate) fn constants<const ELL_KIND: u8>(ell: &GeodesicEllipsoid) -> &GeodesicEllipsoid {
    if ELL_KIND == ELL_WGS84 {
        &WGS84_GEOD
    } else {
        ell
    }
}

/// How the end of a geodesic moves with its start.
#[derive(Copy, Clone)]
pub(crate) struct Spread<S> {
    /// Reduced length over the polar semi-axis. The end moves across the geodesic by this if the
    /// start turns by 1 rad.
    pub(crate) length: S,
    /// The geodesic scales `M12` and `M21`. The end moves across the geodesic by the first one if the
    /// start moves by 1 to the same side.
    pub(crate) scale12: S,
    scale21: S,
    /// The slope of `-M12` for the length, times the polar semi-axis
    turn: S,
}

impl<S: SimdF64> Spread<S> {
    #[inline(always)]
    pub(crate) fn new<const ELL_KIND: u8>(way: &Course<S>) -> Self {
        let one = S::splat(1.0);
        let [[s1, c1], [s2, c2]] = way.sigma;
        let [sin, cos] = way.turn12;
        if ELL_KIND == ELL_SPHERE {
            return Self {
                length: sin,
                scale12: cos,
                scale21: cos,
                turn: sin,
            };
        }
        // Karney 2013, Eq. (40): `J(sigma2) - J(sigma1)`
        let eps = way.eps;
        let eps2 = eps.mul(eps);
        let (eps3, eps4) = (eps2.mul(eps), eps2.mul(eps2));
        let (eps5, eps6) = (eps4.mul(eps), eps4.mul(eps2));
        let (a1m1, a2m1) = a1m1_a2m1_simd(eps, eps2, eps4);
        let c = d_series_simd(
            one.add(a1m1),
            one.add(a2m1),
            eps,
            eps2,
            eps3,
            eps4,
            eps5,
            eps6,
        );
        let both = waves(&c, way.sigma[1]).sub(waves(&c, way.sigma[0]));
        let j = a1m1.sub(a2m1).fma(way.sigma12, both);

        // `sqrt(1 + k^2 sin(sigma)^2)` at both ends, and the difference of these roots
        let dn1 = way.k2.mul(s1).fma(s1, one).sqrt();
        let dn2 = way.k2.mul(s2).fma(s2, one).sqrt();
        let (sum, product) = (dn1.add(dn2), dn1.mul(dn2));
        let inv = one.div(sum.mul(product));
        let (inv_sum, inv_product) = (inv.mul(product), inv.mul(sum));
        let rise = way.k2.mul(sin).mul(s1.fma(c2, c1.mul(s2))).mul(inv_sum);

        let level = dn1.mul(sin);
        Self {
            length: rise.mul(c1).fma(s2, c1.mul(c2).fnmadd(j, level)),
            scale12: rise
                .fma(s2, c2.mul(j).neg())
                .mul(s1)
                .mul(dn2.mul(inv_product))
                .add(cos),
            scale21: rise
                .fma(s1, c1.mul(j).neg())
                .mul(s2)
                .mul(dn1.mul(inv_product))
                .fnmadd(one, cos),
            turn: rise
                .mul(c2)
                .fnmadd(s1, s1.mul(s2).fnmadd(j, level))
                .mul(inv_product),
        }
    }
}

/// Slopes of the latitude, the longitude, and the azimuth at the end of a geodesic, each for `lat1`,
/// `azi1` (both per degree), and the length (in degrees per meter).
#[inline(always)]
fn end_slopes<const ELL_KIND: u8, S: SimdF64>(way: &Course<S>, ell: &GeodesicEllipsoid) -> [S; 9] {
    let ell = constants::<ELL_KIND>(ell);
    let one = S::splat(1.0);
    let c2 = way.sigma[1][1];
    let [salp1, calp1] = way.azi1;
    let [salp0, calp0] = way.azi0;
    let [[sbet1, _], [sbet2, cbet2]] = way.beta;
    let Spread {
        length,
        scale12,
        scale21,
        turn,
    } = Spread::new::<ELL_KIND>(way);

    // Radii of curvature of the meridian over `a (1 - f)^2`, as third powers
    let (f1, ep2) = (S::splat(ell.f1), S::splat(ell.ep2));
    let w1 = ep2.mul(sbet1).fma(sbet1, one).sqrt();
    let w2 = ep2.mul(sbet2).fma(sbet2, one).sqrt();
    let inv = one.div(w2.mul(cbet2));
    let (inv_w2, inv_cbet2) = (inv.mul(cbet2), inv.mul(w2));
    let radius1 = w1.mul(w1).mul(w1);
    let inv_radius2 = inv_w2.mul(inv_w2).mul(inv_w2);

    let (salp2, calp2) = (salp0.mul(inv_cbet2), calp0.mul(c2).mul(inv_cbet2));
    // Motion of the end along and across the geodesic when the start moves to the north
    let across = salp1.mul(scale12);
    let north = calp1.fma(calp2, across.mul(salp2));
    let east = calp1.fma(salp2, across.mul(calp2).neg());
    let per_meter = RAD2DEG / ell.a;
    let lat = [
        radius1.mul(inv_radius2).mul(north),
        length
            .mul(salp2)
            .mul(inv_radius2)
            .mul(S::splat(-1.0 / ell.f1)),
        calp2
            .mul(inv_radius2)
            .mul(S::splat(per_meter / (ell.f1 * ell.f1))),
    ];
    let lon = [
        f1.mul(f1).mul(radius1).mul(east).mul(inv_cbet2),
        f1.mul(length).mul(calp2).mul(inv_cbet2),
        salp2.mul(inv_cbet2).mul(S::splat(per_meter)),
    ];
    // The azimuth turns against the meridians, and with them
    let sin_phi2 = sbet2.mul(inv_w2).mul(S::splat(1.0 / ell.f1));
    let azi = [
        sin_phi2.fma(lon[0], f1.mul(radius1).mul(salp1).mul(turn)),
        sin_phi2.fma(lon[1], scale21),
        sin_phi2.mul(lon[2]),
    ];
    [
        lat[0], lat[1], lat[2], lon[0], lon[1], lon[2], azi[0], azi[1], azi[2],
    ]
}

/// Ends of geodesics with their slopes.
struct Ends<'a, const ELL_KIND: u8> {
    ell: &'a GeodesicEllipsoid,
    params: GeodSimdParams,
}

impl<const ELL_KIND: u8> WithSlopes<4, 12> for Ends<'_, ELL_KIND> {
    #[inline(always)]
    fn lanes<S: SimdF64>(&self, [lat1, lon1, azi1, s12]: [S; 4]) -> ([S; 12], [S::Mask; 2]) {
        let limit = longest_direct::<ELL_KIND>(&self.params);
        let ([lat2, lon2, azi2], ok, way) =
            direct_course_simd::<S, ELL_KIND>(lat1, lon1, azi1, s12, limit, &self.params);
        let [a, b, c, d, e, f, g, h, i] = end_slopes::<ELL_KIND, S>(&way, self.ell);
        ([lat2, lon2, azi2, a, b, c, d, e, f, g, h, i], [ok; 2])
    }

    fn finish(&self, x: [f64; 4], right: [bool; 2], results: &mut [f64; 12]) {
        let [lat1, lon1, azi1, s12] = x;
        if !right[0] {
            (results[0], results[1], results[2]) = if ELL_KIND == ELL_WGS84 {
                geodesic_direct_scalar(lat1, lon1, azi1, s12)
            } else {
                geodesic_direct_ellipsoid_scalar(lat1, lon1, azi1, s12, self.ell)
            };
        }
        if !right[1] {
            results[3..].copy_from_slice(&special_slopes::<ELL_KIND>(x, self.ell));
        }
    }
}

/// Cosines of the reduced latitude up to which a point is a pole.
pub(crate) const AT_POLE: f64 = 1e-15;

/// Slopes for lines without length or of more than half a turn, for starts and ends next to a pole,
/// for angles of more than a turn, and for invalid numbers.
fn special_slopes<const ELL_KIND: u8>(
    [lat1, lon1, azi1, s12]: [f64; 4],
    ell: &GeodesicEllipsoid,
) -> [f64; 9] {
    if !(lat1.abs() <= 90.0 && lon1.is_finite() && azi1.is_finite() && s12.is_finite()) {
        return [0.0; 9];
    }
    let (_, way) = direct_course(lat1, lon1, azi1, s12, ell);
    if way.beta[1][1] < AT_POLE {
        return [0.0; 9];
    }
    dispatch_single(End::<ELL_KIND> { way: &way, ell })
}

/// The slopes for a single geodesic.
struct End<'a, const ELL_KIND: u8> {
    way: &'a Course<f64>,
    ell: &'a GeodesicEllipsoid,
}

impl<const ELL_KIND: u8> SimdKernel for End<'_, ELL_KIND> {
    type Output = [f64; 9];

    #[inline(always)]
    fn run<S: SimdF64>(self) -> [f64; 9] {
        first(end_slopes::<ELL_KIND, S>(
            &self.way.in_all_lanes(),
            self.ell,
        ))
    }
}

/// Ends of geodesics as latitude, longitude, and azimuth, and the slopes of each of them for `lat1`,
/// `azi1` (both per degree), and the length (in degrees per meter).
///
/// The geodesics come as `lat1`, `lon1`, and `azi1` in degrees, and their lengths in meters. The
/// slopes for `lon1` are 0, 1, and 0. If a geodesic ends at a pole, all slopes are zero, and so are
/// those for invalid numbers.
pub fn geodesic_direct_slopes_f64(
    lines: [&[f64]; 4],
    ell: &GeodesicEllipsoid,
    out: [&mut [f64]; 12],
    opts: ExecOpts,
) {
    let params = GeodSimdParams::from_geod(ell);
    if ell.a == WGS84_GEOD.a && ell.f == WGS84_GEOD.f {
        evaluate(&Ends::<ELL_WGS84> { ell, params }, lines, out, opts);
    } else if ell.is_sphere {
        evaluate(&Ends::<ELL_SPHERE> { ell, params }, lines, out, opts);
    } else {
        evaluate(&Ends::<ELL_CUSTOM> { ell, params }, lines, out, opts);
    }
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{vec, vec::Vec};

    use super::*;
    use crate::constants::WGS84_A;
    use crate::geodesic::batch::{geodesic_direct_batch_f64, geodesic_direct_ellipsoid_batch_f64};
    use crate::simd::CpuIsa;
    use crate::with_slopes::evaluate_on;

    /// The results for each row, by a function for slices.
    fn solved<const N: usize>(
        rows: &[[f64; 4]],
        solve: impl Fn([&[f64]; 4], [&mut [f64]; N]),
    ) -> Vec<[f64; N]> {
        let x: [Vec<f64>; 4] = core::array::from_fn(|k| rows.iter().map(|x| x[k]).collect());
        let mut out: [Vec<f64>; N] = core::array::from_fn(|_| vec![7.0; rows.len()]);
        solve(
            x.each_ref().map(|x| &x[..]),
            out.each_mut().map(|x| &mut x[..]),
        );
        (0..rows.len())
            .map(|i| core::array::from_fn(|k| out[k][i]))
            .collect()
    }

    fn direct(rows: &[[f64; 4]], ell: &GeodesicEllipsoid) -> Vec<[f64; 12]> {
        solved(rows, |x, out| {
            geodesic_direct_slopes_f64(x, ell, out, ExecOpts::SERIAL);
        })
    }

    /// Geodesics of all kinds. The last five have no slopes.
    const LINES: [[f64; 4]; 22] = [
        [40.64, -73.78, 50.0, 3e6],
        [10.0, 20.0, 220.0, 300.0],
        [0.0, 20.0, 90.0, 5e5],
        [0.0, 20.0, 270.0, 5e5],
        [10.0, 20.0, 180.0, 5e5],
        [60.0, 20.0, 190.0, 1.2e7],
        [50.0, 20.0, 0.0, 1e7],
        [30.0, 20.0, 70.0, -1e6],
        [30.0, 20.0, 430.0, 1e6],
        [30.0, 740.0, 70.0, 1e6],
        [30.0, 20.0, 70.0, 1e8],
        [30.0, 20.0, 70.0, 0.0],
        [89.95, 20.0, 170.0, 1e5],
        [-89.95, 20.0, 17.0, 1e5],
        [-60.0, -170.0, 300.0, 4e6],
        [90.0, 20.0, 135.0, 1e6],
        [-90.0, 20.0, 30.0, 1e6],
        [90.0, 20.0, 30.0, 0.0],
        [0.0, 20.0, 0.0, 10_001_965.729_312_723],
        [95.0, 20.0, 10.0, 1e6],
        [5.0, 20.0, f64::NAN, 1e6],
        [5.0, 20.0, 10.0, f64::INFINITY],
    ];

    fn bodies() -> [GeodesicEllipsoid; 5] {
        let new = |a, f| GeodesicEllipsoid::new(a, f).unwrap();
        [
            WGS84_GEOD,
            new(WGS84_A, 0.0),
            new(WGS84_A, 1.0 / 300.0),
            new(1.0, 0.01),
            new(6.4e6, -0.008),
        ]
    }

    #[test]
    fn slopes_are_exact() {
        // From differences with 50 digits: slopes of the latitude, the longitude, and the azimuth
        let exact: [([f64; 4], [f64; 9]); 7] = [
            // anywhere
            (
                [
                    39.77424812120009,
                    -90.05564498053486,
                    56.78737287869056,
                    67576.04151399966,
                ],
                [
                    0.9998755314484641,
                    -0.008929591062962627,
                    4.876914627934918e-06,
                    0.009708532411731738,
                    0.0074906232096859605,
                    9.860079300925478e-06,
                    0.015105777029331358,
                    1.0047692675863809,
                    6.351863406867284e-06,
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
                    0.9999974536317126,
                    0.0008440521314208468,
                    -2.7251812615385705e-06,
                    0.0004492338244163875,
                    -0.00029538908279278604,
                    -9.509452350111837e-06,
                    -0.001035176318969495,
                    1.0001283666976093,
                    4.145054578004816e-06,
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
                    0.9999999999919842,
                    4.823476150636568e-08,
                    -4.894993458876763e-07,
                    2.0922765324124456e-06,
                    -1.74913552884756e-08,
                    -5.9231420786021515e-05,
                    -2.116532821075472e-06,
                    1.0000000172909569,
                    5.8552810508849744e-05,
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
                    0.21455329232283724,
                    0.0,
                    0.0,
                    1.0215963008470306,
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
                    0.013889202663992297,
                    0.0,
                    0.0,
                    1.008942511248447,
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
                    0.9839240881234925,
                    0.17913443328688328,
                    -1.511499672182555e-06,
                    0.005457447147919141,
                    -0.030177975396250282,
                    -8.860989476755115e-06,
                    -0.1780204180275156,
                    0.9843993657703801,
                    2.734741498234559e-07,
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
                    0.0,
                    1.0,
                    5.855280846036825e-05,
                ],
            ),
        ];
        let rows: Vec<_> = exact.iter().map(|x| x.0).collect();
        for (found, (row, want)) in direct(&rows, &WGS84_GEOD).iter().zip(&exact) {
            for first in [0, 3, 6] {
                let units = [1.0, 1.0, 1.1e5];
                let mut sizes = [0.0_f64; 2];
                for (k, unit) in units.iter().enumerate() {
                    let error = (found[3 + first + k] - want[first + k]).abs() * unit;
                    sizes = [
                        sizes[0].max(error),
                        sizes[1].max(want[first + k].abs() * unit),
                    ];
                }
                assert!(sizes[0] <= 2e-15 * sizes[1], "{row:?}, {first}: {sizes:?}");
            }
        }
    }

    #[test]
    fn slopes_match_differences_on_all_ellipsoids() {
        for ell in bodies() {
            for mut row in LINES.into_iter().take(15) {
                row[3] *= ell.a / WGS84_A;
                let found = direct(&[row], &ell)[0];
                for (place, input) in [(0, 0), (1, 2), (2, 3)] {
                    let h = if input == 3 { 1e-5 * ell.a } else { 1e-5 };
                    let moved = [h, -h].map(|h| {
                        let mut x = row;
                        x[input] += h;
                        direct(&[x], &ell)[0]
                    });
                    for value in 0..3 {
                        let change = moved[0][value] - moved[1][value];
                        let change = change - 360.0 * (change / 360.0).round();
                        let slope = found[3 + 3 * value + place] * 2.0 * h;
                        assert!(
                            (change - slope).abs() <= 1e-4 * slope.abs().max(1e-6),
                            "{row:?} on {}, {}: result {value}, argument {input}: {change:e} and \
                             {slope:e}",
                            ell.a,
                            ell.f
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn poles_and_invalid_numbers() {
        for ell in bodies() {
            let mut rows = LINES;
            for row in &mut rows {
                row[3] *= ell.a / WGS84_A;
            }
            // Only for WGS84, this is the length of a quarter of a meridian
            rows[18][3] = LINES[18][3];
            let found = direct(&rows, &ell);
            for at in if ell.f == WGS84_GEOD.f {
                17..22
            } else {
                19..22
            } {
                assert_eq!(found[at][3..], [0.0; 9], "{:?}", rows[at]);
            }
            // From a pole, the azimuth decides on the meridian
            assert!((found[15][7] + 1.0).abs() < 1e-14 && (found[16][7] - 1.0).abs() < 1e-14);
            assert!(found[15][10].abs() < 1e-14 && found[16][10].abs() < 1e-14);
            assert!(found[15][3] > 0.6 && found[16][3] > 0.8);
        }
    }

    /// The same bits, or both not a number.
    fn same(a: &[f64], b: &[f64]) -> bool {
        let equal = |x: &f64, y: &f64| x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan();
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| equal(x, y))
    }

    #[test]
    fn values_are_those_without_slopes() {
        for ell in bodies() {
            for n in [1, 2, 3, 22] {
                let want: Vec<[f64; 3]> = solved(&LINES[..n], |[a, b, c, d], [lat, lon, azi]| {
                    let opts = ExecOpts::SERIAL;
                    if ell.a == WGS84_A && ell.f == WGS84_GEOD.f {
                        geodesic_direct_batch_f64(a, b, c, d, lat, lon, azi, opts);
                    } else {
                        geodesic_direct_ellipsoid_batch_f64(a, b, c, d, &ell, lat, lon, azi, opts);
                    }
                });
                let found = direct(&LINES[..n], &ell);
                assert!(found.iter().zip(&want).all(|(a, b)| same(&a[..3], b)));
            }
        }
    }

    #[test]
    fn slopes_do_not_depend_on_the_list() {
        for ell in bodies() {
            let params = GeodSimdParams::from_geod(&ell);
            for shift in 0..9 {
                let rows: Vec<_> = (0..47).map(|i| LINES[(i + shift) % 22]).collect();
                let want: Vec<_> = rows.iter().map(|x| direct(&[*x, *x], &ell)[0]).collect();
                for isa in [
                    CpuIsa::Scalar,
                    CpuIsa::Neon,
                    CpuIsa::Avx2Fma,
                    CpuIsa::Avx512,
                ] {
                    let found: Vec<[f64; 12]> = solved(&rows, |x, out| {
                        if ell.a == WGS84_A && ell.f == WGS84_GEOD.f {
                            let ends = Ends::<ELL_WGS84> { ell: &ell, params };
                            evaluate_on(isa, &ends, x, out);
                        } else if ell.is_sphere {
                            let ends = Ends::<ELL_SPHERE> { ell: &ell, params };
                            evaluate_on(isa, &ends, x, out);
                        } else {
                            let ends = Ends::<ELL_CUSTOM> { ell: &ell, params };
                            evaluate_on(isa, &ends, x, out);
                        }
                    });
                    let alike = found.iter().zip(&want).all(|(a, b)| same(a, b));
                    assert!(alike, "{}", isa.as_str());
                }
            }
        }
    }
}
