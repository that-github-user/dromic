//! Slopes of crossings: how the crossing of a geodesic and a rhumb line moves with both lines.
//!
//! Let `theta` be the angle at the crossing, from the first line to the second one. If the first
//! line moves across itself there by a small distance `w`, to its right, the crossing moves by
//! `w / sin(theta)` along the second line. If the second line moves by `w` across itself, the
//! crossing moves by `-w / sin(theta)` along the first one. The reduced length and the scale of a
//! geodesic tell how far it moves across itself, and lengths in Mercator's map tell this for a rhumb
//! line (`docs/derivation.md`, Section 6.3.10).
//!
//! All slopes are closed formulas. They do not depend on the way in which the crossing was found.
//! Slopes that do not exist are zero, and so are those of missing crossings.
//!
//! # Example
//!
//! ```
//! use dromic_core::EllipsoidParams;
//! use dromic_core::geometry::{
//!     CROSSING_SLOPES, geodesic_rhumb_intersect_scalar, geodesic_rhumb_slopes_f64,
//! };
//! use dromic_core::pool::ExecOpts;
//!
//! // The meridian 0° from the equator, and the parallel 50° N from 10° W
//! let (lat, _, s_g, s_r) = geodesic_rhumb_intersect_scalar(0.0, 0.0, 0.0, 50.0, -10.0, 90.0);
//! let lines: [&[f64]; 6] = [&[0.0], &[0.0], &[s_g], &[50.0], &[90.0], &[s_r]];
//! let mut columns = [[0.0]; CROSSING_SLOPES];
//! let out = columns.each_mut().map(|x| &mut x[..]);
//! geodesic_rhumb_slopes_f64(lines, &EllipsoidParams::WGS84, out, ExecOpts::SERIAL);
//! // A parallel that lies 1° farther north moves the crossing by 1° to the north, and the
//! // geodesic gets 111 km longer.
//! assert!((lat - 50.0).abs() < 1e-12 && (columns[3][0] - 1.0).abs() < 1e-12);
//! assert!((columns[13][0] - 111_229.0).abs() < 1.0);
//! ```

use crate::constants::DEG2RAD;
use crate::ellipsoid::EllipsoidParams;
use crate::geodesic::direct_slopes::{AT_POLE, Spread, constants as geodesic_constants};
use crate::geodesic::scalar::{GeodesicEllipsoid, WGS84_GEOD, direct_course};
use crate::geodesic::simd::{
    Course, ELL_CUSTOM, ELL_SPHERE, ELL_WGS84, GeodSimdParams, direct_course_simd,
};
use crate::math::{rem360_ieee, sincosd};
use crate::pool::ExecOpts;
use crate::rhumb::batch::{along_simd, dir_lanes_simd, start_simd};
use crate::rhumb::slopes::{Band, Body, Radii, constants as rhumb_constants, rates};
use crate::simd::{SimdF64, SimdKernel, dispatch_single};
use crate::with_slopes::{WithSlopes, evaluate, first};

/// The number of slopes of a crossing.
///
/// The latitude and the longitude of the crossing, the length of the geodesic, and that of the rhumb
/// line have five slopes each. They are those for the latitude, the longitude, and the azimuth of
/// the geodesic, and for the latitude and the azimuth of the rhumb line. A change of the longitude of
/// the rhumb line has the opposite effect of the same change for the geodesic, except for the
/// longitude of the crossing. The last number is the opposite of its slope.
pub const CROSSING_SLOPES: usize = 21;

/// Arcs in radians up to which geodesics are solved in vectors of lanes.
const LONGEST_ARC: f64 = 100.0;

/// One of two lines at their crossing. Lengths are in units of the equatorial radius.
#[derive(Copy, Clone)]
struct Line<S> {
    /// Sine and cosine of the azimuth
    course: [S; 2],
    /// How far the line moves across itself, to its right, per radian of the latitude, the
    /// longitude, and the azimuth at its start
    shift: [S; 3],
    /// How the length of the line changes at the same time, if the crossing only moves across it
    stretch: [S; 3],
}

impl<S: SimdF64> Line<S> {
    /// A geodesic, the inverse radius of curvature of the meridian at the crossing, and the inverse
    /// radius of the parallel there.
    #[inline(always)]
    fn geodesic<const ELL_KIND: u8>(way: &Course<S>, ell: &GeodesicEllipsoid) -> (Self, [S; 2]) {
        let ell = geodesic_constants::<ELL_KIND>(ell);
        let one = S::splat(1.0);
        let [salp1, calp1] = way.azi1;
        let [salp0, calp0] = way.azi0;
        let [[sbet1, cbet1], [sbet2, cbet2]] = way.beta;
        let spread = Spread::new::<ELL_KIND>(way);

        let (f1, ep2) = (S::splat(ell.f1), S::splat(ell.ep2));
        let w1 = ep2.mul(sbet1).fma(sbet1, one).sqrt();
        let w2 = ep2.mul(sbet2).fma(sbet2, one).sqrt();
        let inv = one.div(w2.mul(cbet2));
        let (inv_w2, inv_cbet2) = (inv.mul(cbet2), inv.mul(w2));
        let meridian1 = f1.mul(f1).mul(w1).mul(w1).mul(w1);
        let inv_meridian2 = inv_w2
            .mul(inv_w2)
            .mul(inv_w2)
            .mul(S::splat(1.0 / (ell.f1 * ell.f1)));

        let course = [
            salp0.mul(inv_cbet2),
            calp0.mul(way.sigma[1][1]).mul(inv_cbet2),
        ];
        let line = Self {
            course,
            shift: [
                spread.scale12.mul(salp1).mul(meridian1).neg(),
                cbet2.mul(course[1]),
                f1.mul(spread.length),
            ],
            stretch: [
                calp1.mul(meridian1).neg(),
                salp1.mul(cbet1).neg(),
                S::splat(0.0),
            ],
        };
        (line, [inv_meridian2, inv_cbet2])
    }

    /// A rhumb line. `way` is its length in units of the radius of the rectifying sphere.
    #[inline(always)]
    fn rhumb<const ELL_KIND: u8>(band: &Band<S>, course: [S; 2], way: S, body: &Body) -> Self {
        let body = rhumb_constants::<ELL_KIND>(body);
        let [sin, cos] = course;
        let [k1, _] = rates(band, body);
        let radii = Radii::new::<ELL_KIND>(band, body);
        let unit = S::splat(body.rq / body.a);
        let ([r1, r2], [d1, d2]) = (radii.ends, radii.growth);
        // Length in Mercator's map
        let length = way.div(radii.mean);
        let radius = r2.mul(unit);
        let turned = d1.add(d2).mul(length.mul(sin)).mul(sin);
        Self {
            course,
            shift: [
                radius.mul(sin).mul(k1).neg(),
                radius.mul(cos),
                radius.mul(length),
            ],
            stretch: [
                turned.sub(r1.mul(cos)).mul(k1).mul(unit),
                radius.mul(sin).neg(),
                d2.mul(length).mul(length).mul(sin).mul(unit).neg(),
            ],
        }
    }
}

/// The slopes for two lines, zero where they touch.
///
/// `radii` holds the inverse radii of curvature of the meridian and of the parallel at the crossing.
#[inline(always)]
fn meet<S: SimdF64>(
    first: &Line<S>,
    second: &Line<S>,
    radii: [S; 2],
    a: f64,
) -> [S; CROSSING_SLOPES] {
    let (zero, one) = (S::splat(0.0), S::splat(1.0));
    let ([s1, c1], [s2, c2]) = (first.course, second.course);
    let sin = s2.fmsub(c1, c2.mul(s1));
    let cos = c2.fma(c1, s2.mul(s1));
    let apart = sin.cmp_ne(zero);
    let inv = one.div(S::select(apart, sin, one));
    let per_degree = S::splat(a * DEG2RAD);

    let mut slopes = [zero; CROSSING_SLOPES];
    let mut k = 0;
    while k < 5 {
        // The first line pushes the crossing along the second one, and the other way round
        let (own, other, i) = if k < 3 {
            (first, second, k)
        } else {
            (second, first, 2 * (k - 3))
        };
        let way = own.shift[i].mul(if k < 3 { inv } else { inv.neg() });
        let [sin_other, cos_other] = other.course;
        let along = way.fma(cos, own.stretch[i]).mul(per_degree);
        let across = way.mul(per_degree);
        slopes[k] = way.mul(cos_other).mul(radii[0]);
        slopes[k + 5] = way.mul(sin_other).mul(radii[1]);
        (slopes[k + 10], slopes[k + 15]) = if k < 3 {
            (along, across)
        } else {
            (across, along)
        };
        k += 1;
    }
    slopes[20] = s1.mul(c2).mul(inv);
    slopes.map(|x| S::select(apart, x, zero))
}

/// Crossings with their slopes, and without values.
struct Crossings<'a, const ELL_KIND: u8> {
    ell: &'a EllipsoidParams,
    geod: &'a GeodesicEllipsoid,
    params: GeodSimdParams,
    body: Body,
}

impl<const ELL_KIND: u8> WithSlopes<6, CROSSING_SLOPES> for Crossings<'_, ELL_KIND> {
    #[inline(always)]
    fn lanes<S: SimdF64>(&self, x: [S; 6]) -> ([S; CROSSING_SLOPES], [S::Mask; 2]) {
        let [lat_g, azi_g, s_g, lat_r, azi_r, s_r] = x;
        let zero = S::splat(0.0);
        // Several turns around the ellipsoid. Slopes are not as sensitive to the length as positions.
        let limit = LONGEST_ARC * self.params.b;
        let (_, fits, way) =
            direct_course_simd::<S, ELL_KIND>(lat_g, zero, azi_g, s_g, limit, &self.params);
        if !S::any_true(fits) {
            return ([zero; CROSSING_SLOPES], [fits; 2]);
        }
        let end = dir_lanes_simd::<true, ELL_KIND, S>(lat_r, zero, azi_r, s_r, self.ell);
        let (geodesic, radii) = Line::geodesic::<ELL_KIND>(&way, self.geod);
        let rhumb = Line::rhumb::<ELL_KIND>(&end.band, end.course, end.way, &self.body);
        let right = S::mask_and(fits, end.regular);
        (meet(&geodesic, &rhumb, radii, self.body.a), [right; 2])
    }

    fn finish(&self, x: [f64; 6], right: [bool; 2], results: &mut [f64; CROSSING_SLOPES]) {
        if !right[1] {
            *results = self.special_slopes(x);
        }
    }
}

impl<const ELL_KIND: u8> Crossings<'_, ELL_KIND> {
    /// Slopes for geodesics without length or of many turns, for starts and ends next to a pole, for
    /// azimuths of more than one turn, and for missing crossings.
    fn special_slopes(&self, x: [f64; 6]) -> [f64; CROSSING_SLOPES] {
        let [lat_g, azi_g, s_g, lat_r, azi_r, s_r] = x;
        let nothing = [0.0; CROSSING_SLOPES];
        if !(x.iter().all(|x| x.is_finite()) && lat_g.abs() <= 90.0 && lat_r.abs() <= 90.0) {
            return nothing;
        }
        let (_, way) = direct_course(lat_g, 0.0, azi_g, s_g, self.geod);
        if way.beta[1][1] < AT_POLE {
            return nothing;
        }
        // A rhumb line that starts at a pole is a meridian, and only its longitude and its length
        // have slopes. It leads the crossing like the same meridian from another start.
        let from_pole = lat_r.abs() == 90.0;
        let line = if from_pole {
            [0.0, rem360_ieee(azi_r), 0.0]
        } else {
            [lat_r, rem360_ieee(azi_r), s_r]
        };
        let mut slopes = dispatch_single(One {
            way: &way,
            line,
            of: self,
        });
        if from_pole {
            for of_result in slopes[..20].as_chunks_mut::<5>().0 {
                [of_result[3], of_result[4]] = [0.0; 2];
            }
            let radius = self.body.meridian(1.0) * self.body.rq;
            slopes[18] = -radius * sincosd(azi_r).1 * DEG2RAD;
        }
        if slopes.iter().all(|x| x.is_finite()) {
            slopes
        } else {
            nothing
        }
    }
}

/// The slopes for a single crossing. The rhumb line is given by its first latitude, its azimuth, and
/// its length.
struct One<'a, const ELL_KIND: u8> {
    way: &'a Course<f64>,
    line: [f64; 3],
    of: &'a Crossings<'a, ELL_KIND>,
}

impl<const ELL_KIND: u8> SimdKernel for One<'_, ELL_KIND> {
    type Output = [f64; CROSSING_SLOPES];

    #[inline(always)]
    fn run<S: SimdF64>(self) -> [f64; CROSSING_SLOPES] {
        let of = self.of;
        let [lat, azi, length] = [
            S::splat(self.line[0]),
            S::splat(self.line[1]),
            S::splat(self.line[2]),
        ];
        let start = start_simd::<ELL_KIND, S>(lat, azi, length, of.ell);
        let (_, _, band) = along_simd::<true, ELL_KIND, S>(&start, of.ell);
        let (geodesic, radii) = Line::geodesic::<ELL_KIND>(&self.way.in_all_lanes::<S>(), of.geod);
        let rhumb = Line::rhumb::<ELL_KIND>(&band, start.course, start.way, &of.body);
        first(meet(&geodesic, &rhumb, radii, of.body.a))
    }
}

/// Slopes of the crossings of geodesics and rhumb lines, in the order of [`CROSSING_SLOPES`].
///
/// The geodesics come as the latitudes and azimuths at their starts and their lengths to the
/// crossings, and then the rhumb lines in the same way. These lengths may be negative. All slopes
/// are per degree, those of the lengths in meters. If a crossing is missing (`NaN`), its slopes are
/// zero.
pub fn geodesic_rhumb_slopes_f64(
    lines: [&[f64]; 6],
    ell: &EllipsoidParams,
    out: [&mut [f64]; CROSSING_SLOPES],
    opts: ExecOpts,
) {
    if *ell == EllipsoidParams::WGS84 {
        let geod = &WGS84_GEOD;
        let params = GeodSimdParams::WGS84;
        let body = Body::WGS84;
        let crossings = Crossings::<ELL_WGS84> {
            ell,
            geod,
            params,
            body,
        };
        evaluate(&crossings, lines, out, opts);
        return;
    }
    let geod = &GeodesicEllipsoid::from_ellipsoid_params(ell);
    let params = GeodSimdParams::from_geod(geod);
    let body = Body::of(ell);
    if ell.is_sphere {
        let crossings = Crossings::<ELL_SPHERE> {
            ell,
            geod,
            params,
            body,
        };
        evaluate(&crossings, lines, out, opts);
    } else {
        let crossings = Crossings::<ELL_CUSTOM> {
            ell,
            geod,
            params,
            body,
        };
        evaluate(&crossings, lines, out, opts);
    }
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{vec, vec::Vec};

    use super::*;
    use crate::constants::WGS84_A;
    use crate::geometry::geodesic_rhumb_intersect_ellipsoid_scalar;
    use crate::simd::CpuIsa;
    use crate::with_slopes::evaluate_on;

    /// Slopes for each row, by a function for slices.
    fn solved(
        rows: &[[f64; 6]],
        solve: impl Fn([&[f64]; 6], [&mut [f64]; CROSSING_SLOPES]),
    ) -> Vec<[f64; CROSSING_SLOPES]> {
        let x: [Vec<f64>; 6] = core::array::from_fn(|k| rows.iter().map(|x| x[k]).collect());
        let mut out: [Vec<f64>; CROSSING_SLOPES] = core::array::from_fn(|_| vec![7.0; rows.len()]);
        solve(
            x.each_ref().map(|x| &x[..]),
            out.each_mut().map(|x| &mut x[..]),
        );
        (0..rows.len())
            .map(|i| core::array::from_fn(|k| out[k][i]))
            .collect()
    }

    fn slopes(rows: &[[f64; 6]], ell: &EllipsoidParams) -> Vec<[f64; CROSSING_SLOPES]> {
        solved(rows, |x, out| {
            geodesic_rhumb_slopes_f64(x, ell, out, ExecOpts::SERIAL);
        })
    }

    /// The slopes of all four results for all six coordinates.
    fn table(x: &[f64; CROSSING_SLOPES]) -> [[f64; 6]; 4] {
        core::array::from_fn(|i| {
            let [a, b, c, d, e] = core::array::from_fn(|k| x[5 * i + k]);
            [a, b, c, d, if i == 1 { -x[20] } else { -b }, e]
        })
    }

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
    #[allow(clippy::type_complexity)]
    fn slopes_are_exact() {
        // Closed formulas in 45-digit arithmetic, which agree with differences of exact crossings:
        // slopes of the latitude, the longitude, and both lengths for `lat_g`, `lon_g`, `azi_g`,
        // `lat_r`, `lon_r`, and `azi_r`
        let exact: [([f64; 6], [[f64; 6]; 4]); 8] = [
            // closest, anywhere
            (
                [
                    35.0,
                    45.0,
                    1406722.839778815,
                    45.0,
                    135.0,
                    256301.5646206595,
                ],
                [
                    [
                        0.4917050712710639,
                        -0.3148716903523896,
                        -0.15644124088644298,
                        0.4438003194999455,
                        0.3148716903523896,
                        -0.024915062344362342,
                    ],
                    [
                        -0.6739973494384962,
                        0.4316056455593007,
                        0.21443948387143044,
                        0.8011313936176263,
                        0.5683943544406993,
                        -0.04497571935166554,
                    ],
                    [
                        -88917.10986650559,
                        -57845.66395385923,
                        3331.231001769967,
                        81531.38224550575,
                        57845.66395385923,
                        -4577.192449878492,
                    ],
                    [
                        -77256.22168136777,
                        49472.3331776276,
                        24579.89533194904,
                        87434.59306834164,
                        -49472.3331776276,
                        -558.6758622996185,
                    ],
                ],
            ),
            // closest, southern
            (
                [
                    -41.25,
                    291.75,
                    5427211.652096669,
                    -12.125,
                    17.5,
                    -90450.7504094866,
                ],
                [
                    [
                        0.6552406557150804,
                        0.729422991609188,
                        0.8070611772732311,
                        0.2337281445247214,
                        -0.729422991609188,
                        0.011108545517163752,
                    ],
                    [
                        0.2106013422795526,
                        0.2344443370273099,
                        0.25939807878674437,
                        -0.24530609357713856,
                        0.7655556629726901,
                        -0.01165881803272114,
                    ],
                    [
                        -7043.721225682861,
                        115821.1847771652,
                        42013.256734976545,
                        37112.44494076178,
                        -115821.1847771652,
                        1763.866669613169,
                    ],
                    [
                        76006.89442552958,
                        84611.92972571148,
                        93617.8382109178,
                        -88879.63165368604,
                        -84611.92972571148,
                        790.8232999650045,
                    ],
                ],
            ),
            // a parallel
            (
                [
                    30.0,
                    62.0,
                    2427446.7745986604,
                    38.0,
                    90.0,
                    4792477.714945292,
                ],
                [
                    [0.0, 0.0, 0.0, 0.9999999999999999, 0.0, -0.753578113364284],
                    [
                        -4.250889032818049,
                        1.0,
                        1.934634764801707,
                        5.037181904466389,
                        0.0,
                        -3.795910036240494,
                    ],
                    [
                        -414185.20598190476,
                        0.0,
                        164816.04116780244,
                        456139.0432323879,
                        0.0,
                        -343736.39963085257,
                    ],
                    [
                        -373366.0453373231,
                        87832.46103458195,
                        169923.73259559355,
                        377350.1744122461,
                        -87832.46103458195,
                        -308883.4764300679,
                    ],
                ],
            ),
            // a meridian
            (
                [
                    52.0,
                    100.0,
                    2885709.412014121,
                    -20.0,
                    0.0,
                    6802624.797131299,
                ],
                [
                    [
                        1.0964630241274909,
                        0.5459460452327379,
                        -0.5413789628438418,
                        0.0,
                        -0.5459460452327379,
                        -0.6255979990265536,
                    ],
                    [0.0, 0.0, 0.0, 0.0, 1.0, 1.1458971165545484],
                    [
                        -52196.202179930944,
                        -103244.35916437152,
                        35311.8252928832,
                        0.0,
                        103244.35916437152,
                        118307.4134669755,
                    ],
                    [
                        121775.99607472398,
                        60634.16822849712,
                        -60126.93634303913,
                        -110704.28810608517,
                        -60634.16822849712,
                        -69480.51853771826,
                    ],
                ],
            ),
            // the equator as a geodesic
            (
                [
                    0.0,
                    90.0,
                    2299469.6746533127,
                    25.0,
                    200.0,
                    2943573.364269525,
                ],
                [
                    [0.9352836697211341, 0.0, -0.3550894841641177, 0.0, 0.0, 0.0],
                    [
                        0.33813654622204653,
                        0.0,
                        -0.12837680765967266,
                        -0.39938580733618606,
                        1.0,
                        -0.5073995007102547,
                    ],
                    [
                        37641.18814403443,
                        -111319.49079327357,
                        -14290.840858340784,
                        -44459.4247027247,
                        111319.49079327357,
                        -56483.45404782681,
                    ],
                    [
                        -110055.4715228945,
                        0.0,
                        41783.62338364721,
                        117882.04319375826,
                        0.0,
                        18698.987884933238,
                    ],
                ],
            ),
            // the same start
            (
                [20.0, 40.0, 0.0, 20.0, 75.0, 0.0],
                [
                    [
                        -0.29004970357774795,
                        0.32675451183215287,
                        0.0,
                        1.2900497035777478,
                        -0.32675451183215287,
                        0.0,
                    ],
                    [
                        -1.1451365492253562,
                        1.2900497035777478,
                        0.0,
                        1.1451365492253562,
                        -0.29004970357774795,
                        0.0,
                    ],
                    [
                        -186430.48107570392,
                        47220.6618594473,
                        0.0,
                        186430.48107570392,
                        -47220.6618594473,
                        0.0,
                    ],
                    [
                        -124062.53155457175,
                        139762.22500744232,
                        0.0,
                        124062.53155457175,
                        -139762.22500744232,
                        0.0,
                    ],
                ],
            ),
            // a spiral
            (
                [10.0, 15.0, 5904164.22462602, 60.0, 89.9, -1432170.6665002],
                [
                    [
                        -0.00031269744142171555,
                        0.0008756324394124573,
                        0.0016190948683906085,
                        1.0017120859817712,
                        -0.0008756324394124573,
                        0.22466511928337715,
                    ],
                    [
                        -0.35747855115152355,
                        1.0010309465893235,
                        1.8509639384882628,
                        1.1793894470377897,
                        -0.0010309465893234733,
                        0.26451479872143924,
                    ],
                    [
                        -117012.98238111599,
                        113.27385909200784,
                        52679.70701136344,
                        129583.81687457403,
                        -113.27385909200784,
                        29063.20496950784,
                    ],
                    [
                        -19960.83868981193,
                        55895.42976498681,
                        103353.8724989479,
                        109071.38160357901,
                        -55895.42976498681,
                        19660.28748550823,
                    ],
                ],
            ),
            // a small angle
            (
                [
                    15.0,
                    50.0,
                    -7659929.901563159,
                    15.5,
                    50.25,
                    -7744956.505299774,
                ],
                [
                    [
                        1.3046816729459758,
                        -2.2174981886713563,
                        4.4563719569490985,
                        -2.749674040620777,
                        2.2174981886713563,
                        -4.356423182103656,
                    ],
                    [
                        1.7889591667227775,
                        -3.0405989400136564,
                        6.110507741485327,
                        -5.010299476534086,
                        4.040598940013656,
                        -7.938026277444567,
                    ],
                    [
                        152985.23057703706,
                        -463294.356725899,
                        765483.548425625,
                        -574480.0479943507,
                        463294.356725899,
                        -910172.6829313907,
                    ],
                    [
                        226152.93720712862,
                        -384380.14346222865,
                        772465.5203256237,
                        -649675.2349116608,
                        384380.14346222865,
                        -917670.7057202928,
                    ],
                ],
            ),
        ];
        let rows: Vec<_> = exact.iter().map(|x| x.0).collect();
        for (found, (row, want)) in slopes(&rows, &EllipsoidParams::WGS84).iter().zip(&exact) {
            for (i, (found, want)) in table(found).iter().zip(want).enumerate() {
                let size = want.iter().fold(0.0_f64, |size, x| size.max(x.abs()));
                for (a, b) in found.iter().zip(want) {
                    assert!(
                        (a - b).abs() <= 2e-15 * size,
                        "{row:?}, result {i}: {found:?} and {want:?}"
                    );
                }
            }
        }
    }

    /// Geodesics by latitude, longitude, and azimuth, and rhumb lines in the same way.
    const PAIRS: [[f64; 6]; 14] = [
        [35.0, -70.0, 45.0, 45.0, -60.0, 135.0],
        [-41.25, 12.5, 291.75, -12.125, -33.0, 17.5],
        [30.0, 10.0, 62.0, 38.0, -20.0, 90.0],
        [30.0, 10.0, 62.0, -38.0, -20.0, 270.0],
        [52.0, 5.0, 100.0, -20.0, 40.0, 0.0],
        [52.0, 5.0, 100.0, 20.0, -40.0, 180.0],
        [0.0, 0.0, 90.0, 25.0, 30.0, 200.0],
        [10.0, 0.0, 15.0, 60.0, 50.0, 89.0],
        [50.0, 20.0, 0.0, 10.0, 60.0, 300.0],
        [-60.0, 20.0, 180.0, 10.0, 60.0, 30.0],
        [60.0, 20.0, 1.0, 70.0, 60.0, 260.0],
        [0.0, 20.0, 40.0, 0.0, 60.0, 90.0],
        [20.0, 720.0, 400.0, 20.0, -330.0, 435.0],
        [70.0, 20.0, 88.0, 65.0, 25.0, 100.0],
    ];

    #[test]
    fn slopes_match_differences_on_all_ellipsoids() {
        for ell in bodies() {
            for x in PAIRS {
                let cross = |x: [f64; 6]| {
                    let (lat, lon, s_g, s_r) = geodesic_rhumb_intersect_ellipsoid_scalar(
                        x[0], x[1], x[2], x[3], x[4], x[5], &ell,
                    );
                    [lat, lon, s_g / ell.a, s_r / ell.a]
                };
                let [_, _, s_g, s_r] = cross(x).map(|y| y * ell.a);
                let row = [x[0], x[2], s_g, x[3], x[5], s_r];
                let found = table(&slopes(&[row], &ell)[0]);
                for k in 0..6 {
                    let h = 1e-6;
                    let [up, down] = [h, -h].map(|h| {
                        let mut x = x;
                        x[k] += h;
                        cross(x)
                    });
                    for i in 0..4 {
                        let change = up[i] - down[i];
                        let change = change - 360.0 * (change / 360.0).round();
                        let size = if i < 2 { 1.0 } else { ell.a };
                        let slope = found[i][k] * 2.0 * h / size;
                        assert!(
                            (change - slope).abs() <= 1e-4 * slope.abs().max(1e-7),
                            "{x:?} on {}, {}: result {i}, argument {k}: {change:e} and {slope:e}",
                            ell.a,
                            ell.f
                        );
                    }
                }
            }
        }
    }

    /// Lines of all kinds. The last six have no crossing, or a crossing without slopes.
    const LINES: [[f64; 6]; 23] = [
        [35.0, 45.0, 1.4e6, 45.0, 135.0, 2.5e5],
        [-41.0, 291.0, 5.4e6, -12.0, 17.0, -9e4],
        [30.0, 62.0, 2.4e6, 38.0, 90.0, 4.8e6],
        [30.0, 62.0, 2.4e6, 38.0, 270.0, -4.8e6],
        [52.0, 100.0, 2.9e6, -20.0, 0.0, 6.8e6],
        [0.0, 90.0, 2.3e6, 25.0, 200.0, 2.9e6],
        [20.0, 40.0, 0.0, 20.0, 75.0, 0.0],
        [10.0, 15.0, 5.9e6, 60.0, 89.9, -1.4e6],
        [10.0, 15.0, -5.9e6, -60.0, 89.999_999, 1.2e14],
        [50.0, 0.0, 1e7, 10.0, 300.0, 7e6],
        [30.0, 70.0, 1e8, 30.0, 45.0, 3e6],
        [30.0, 70.0, -1e9, 30.0, 45.0, 3e6],
        [30.0, 430.0, 1e6, 30.0, -500.0, 3e6],
        [89.95, 170.0, 1e5, 80.0, 45.0, 3e5],
        [90.0, 135.0, 1e6, 50.0, 45.0, 3e6],
        [-90.0, 30.0, 1e6, -50.0, 145.0, 3e6],
        [60.0, 100.0, 1e6, 90.0, 180.0, 3e6],
        [35.0, 45.0, f64::NAN, 45.0, 135.0, f64::NAN],
        [95.0, 45.0, 1e6, 45.0, 135.0, 1e6],
        [35.0, 45.0, 1e6, 45.0, f64::INFINITY, 1e6],
        [35.0, 0.0, 1e6, 20.0, 0.0, 1e6],
        [0.0, 90.0, 1e6, 0.0, 270.0, 1e6],
        [0.0, 0.0, 10_001_965.729_312_723, 30.0, 0.0, 6e6],
    ];

    #[test]
    fn missing_crossings_contacts_and_poles() {
        let found = slopes(&LINES, &EllipsoidParams::WGS84);
        for (i, (line, found)) in LINES.iter().zip(&found).enumerate() {
            assert!(found.iter().all(|x| x.is_finite()), "{line:?}: {found:?}");
            assert_eq!(found.iter().all(|x| *x == 0.0), i > 16, "{line:?}");
        }
        // From a pole, only the longitude and the length of a rhumb line have slopes
        let ([lat, lon, s_g, s_r], pole) = (table(&found[16]), LINES[16]);
        assert_eq!(
            [lat[3], lat[5], lon[3], lon[5], s_g[3], s_g[5], s_r[5]],
            [0.0; 7]
        );
        assert!((s_r[3] - 111_693.98).abs() < 0.01 && lon[4] == 1.0);
        // The geodesic moves this crossing as it moves that with the same meridian from 70° N
        let line = [pole[0], pole[1], pole[2], 70.0, 180.0, 1e6];
        let other = table(&slopes(&[line], &EllipsoidParams::WGS84)[0]);
        for (a, b) in [lat, lon, s_g, s_r].iter().zip(&other) {
            for (a, b) in a.iter().zip(b).take(3) {
                assert!((a - b).abs() <= 2e-15 * b.abs(), "{a} and {b}");
            }
        }
    }

    /// Calls a function for all crossings on an ellipsoid.
    fn on(isa: CpuIsa, ell: &EllipsoidParams, rows: &[[f64; 6]]) -> Vec<[f64; CROSSING_SLOPES]> {
        let geod = &GeodesicEllipsoid::from_ellipsoid_params(ell);
        let (params, body) = (GeodSimdParams::from_geod(geod), Body::of(ell));
        solved(rows, |x, out| {
            if *ell == EllipsoidParams::WGS84 {
                let (geod, params, body) = (&WGS84_GEOD, GeodSimdParams::WGS84, Body::WGS84);
                evaluate_on(
                    isa,
                    &Crossings::<ELL_WGS84> {
                        ell,
                        geod,
                        params,
                        body,
                    },
                    x,
                    out,
                );
            } else if ell.is_sphere {
                evaluate_on(
                    isa,
                    &Crossings::<ELL_SPHERE> {
                        ell,
                        geod,
                        params,
                        body,
                    },
                    x,
                    out,
                );
            } else {
                evaluate_on(
                    isa,
                    &Crossings::<ELL_CUSTOM> {
                        ell,
                        geod,
                        params,
                        body,
                    },
                    x,
                    out,
                );
            }
        })
    }

    #[test]
    fn slopes_do_not_depend_on_the_list() {
        let same = |a: &[f64; CROSSING_SLOPES], b: &[f64; CROSSING_SLOPES]| {
            a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        for ell in bodies() {
            let want = LINES.map(|x| slopes(&[x], &ell)[0]);
            for shift in 0..9 {
                let places: Vec<_> = (0..47).map(|i| (5 * i + shift) % LINES.len()).collect();
                let rows: Vec<_> = places.iter().map(|&i| LINES[i]).collect();
                for isa in [
                    CpuIsa::Scalar,
                    CpuIsa::Neon,
                    CpuIsa::Avx2Fma,
                    CpuIsa::Avx512,
                ] {
                    let found = on(isa, &ell, &rows);
                    for (found, &i) in found.iter().zip(&places) {
                        assert!(
                            same(found, &want[i]),
                            "{:?}: {found:?}, {:?}",
                            LINES[i],
                            want[i]
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn threads_change_nothing() {
        let rows: Vec<_> = (0..5000).map(|i| LINES[(7 * i) % LINES.len()]).collect();
        let ell = EllipsoidParams::WGS84;
        let opts = ExecOpts {
            threads: Some(3),
            parallel: true,
            parallel_threshold: 1,
        };
        let found = solved(&rows, |x, out| {
            geodesic_rhumb_slopes_f64(x, &ell, out, opts)
        });
        assert_eq!(found, slopes(&rows, &ell));
    }
}
