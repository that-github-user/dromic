//! End point of a geodesic on WGS84 from a single place.
//!
//! On the auxiliary sphere the geodesic is a great circle, and the direct problem asks for the arc
//! `sigma` that belongs to the given length,
//!
//! ```text
//! s = a I(sigma),   I(sigma) = int w d sigma,   w^2 = 1 - e^2 cos(beta)^2.
//! ```
//!
//! Karney (2013) solves this equation by a trigonometric series for its inverse function. Here one
//! place takes the role of the series. Let `u` be the arc for which a circle around the mean value of
//! `w` has the length `s`. It differs from `sigma` by less than 0.0018. The solution is the value of
//! the inverse function of `I` at `s / a`, and all its derivatives at `I(u)` have closed forms, since
//! `w^2` is a linear function of `z = sin(beta)^2`. Taylor's formula with the powers up to the fourth
//! gives `sigma - u` with an error below `1e-17`:
//!
//! ```text
//! sigma - u = q + b2 q^2 + b3 q^3 + b4 q^4,   q = (s / a - I(u)) / w(u).
//! ```
//!
//! The longitude follows from the integral of `1 / (1 + w)` at `sigma`. Both integrals come from
//! polynomials in `z` and a recurrence, as in [`super::inverse_samples`]. The defect
//! `s / a - I(u)` contains only small terms, so that the arc has hardly any rounding error of its own.

use crate::simd::SimdF64;
use crate::simd::math::{end_angles, hypot_unit_simd, sincos_rad_simd};

use super::inverse_samples::{ArcIntegral, DEGREE, InverseSeries, powers_of_w, quartic, rotation};
use super::simd::{Course, sum_wrap180_simd, wrap180_fast_simd};

/// Constants of the direct problem on one ellipsoid.
#[derive(Copy, Clone, Debug)]
pub(crate) struct DirectSeries {
    a: f64,
    inv_a: f64,
    f1: f64,
    e2: f64,
    ep2: f64,
    /// `1 / m - 1` for the mean value `m` of `w`, by powers of `chi = cos(alpha_0)^2`. Three terms
    /// are enough for the place `u`.
    stretch: [f64; 3],
    /// Integral of `w - 1`.
    length: ArcIntegral,
    /// Integral of `1 / (1 + w)`.
    longitude: ArcIntegral,
    /// `(1 / w - 1) / y` for `y = cos(beta)^2`.
    inverse: [f64; DEGREE + 1],
}

impl DirectSeries {
    /// WGS84.
    pub(crate) const WGS84: Self = Self::new(&InverseSeries::WGS84);

    const fn new(series: &InverseSeries) -> Self {
        let mut length = powers_of_w(series.e2)[1];
        length[0] = 0.0;
        let length = ArcIntegral::new(&length, DEGREE);
        let [m0, m1, m2, ..] = length.a;
        let t = 1.0 / (1.0 + m0);
        Self {
            a: series.a,
            inv_a: 1.0 / series.a,
            f1: series.f1,
            e2: series.e2,
            ep2: series.ep2,
            stretch: [-m0 * t, -m1 * t * t, (m1 * m1 * t - m2) * t * t],
            length,
            longitude: series.longitude,
            inverse: series.excess,
        }
    }
}

/// A point of a geodesic: `sin(beta)`, `cos(beta) cos(alpha)`, and `z = sin(beta)^2`.
#[derive(Copy, Clone)]
struct Place<S> {
    s: S,
    g: S,
    z: S,
}

impl<S: SimdF64> Place<S> {
    #[inline(always)]
    fn new(s: S, g: S) -> Self {
        Self { s, g, z: s.mul(s) }
    }

    /// The point after an arc with this sine and this cosine.
    #[inline(always)]
    fn after(&self, sin: S, cos: S) -> Self {
        Self::new(
            self.s.fma(cos, self.g.mul(sin)),
            self.s.fnmadd(sin, self.g.mul(cos)),
        )
    }

    /// The point after a tiny arc with this sine and this versed sine.
    #[inline(always)]
    fn beside(&self, sin: S, versine: S) -> Self {
        Self::new(
            self.s.add(self.g.fmsub(sin, self.s.mul(versine))),
            self.g.sub(self.s.fma(sin, self.g.mul(versine))),
        )
    }

    /// `sin(beta) cos(beta) cos(alpha) h(z)`, the part of an integral that belongs to this end.
    #[inline(always)]
    fn end(&self, powers: &[S; DEGREE]) -> S {
        self.s.mul(self.g).mul(quartic(self.z, powers))
    }
}

/// What all points of a geodesic share.
#[derive(Copy, Clone)]
pub(crate) struct Origin<S> {
    /// Sine and cosine of the reduced latitude and of the azimuth
    beta: [S; 2],
    azimuth: [S; 2],
    salp0: S,
    /// `cos(alpha_0)^2`
    chi: S,
    start: Place<S>,
    /// `1 / m - 1`
    stretch: S,
    length: Part<S>,
    longitude: Part<S>,
}

/// One of the two integrals on a geodesic.
#[derive(Copy, Clone)]
struct Part<S> {
    powers: [S; DEGREE],
    mean: S,
    /// The part that belongs to the start
    start: S,
}

impl<S: SimdF64> Part<S> {
    #[inline(always)]
    fn new(integral: &ArcIntegral, start: &Place<S>, chi: S) -> Self {
        let chi2 = chi.mul(chi);
        let powers = integral.powers_of_z(chi, chi2);
        Self {
            powers,
            mean: integral.mean(chi, chi2),
            start: start.end(&powers),
        }
    }

    /// Half of the difference of both ends.
    #[inline(always)]
    fn between(&self, end: &Place<S>) -> S {
        end.end(&self.powers).sub(self.start)
    }
}

impl<S: SimdF64> Origin<S> {
    /// From the sines and cosines of the reduced latitude and of the azimuth.
    #[inline(always)]
    pub(crate) fn new(beta: [S; 2], azimuth: [S; 2], series: &DirectSeries) -> Self {
        let ([sbet1, cbet1], [salp1, calp1]) = (beta, azimuth);
        let across = salp1.mul(sbet1);
        let chi = calp1.fma(calp1, across.mul(across));
        let start = Place::new(sbet1, cbet1.mul(calp1));
        let [n0, n1, n2] = series.stretch.map(S::splat);
        Self {
            beta,
            azimuth,
            salp0: salp1.mul(cbet1),
            chi,
            start,
            stretch: chi.fma(chi.fma(n2, n1), n0),
            length: Part::new(&series.length, &start, chi),
            longitude: Part::new(&series.longitude, &start, chi),
        }
    }

    /// End points `[lat2, lon2, azi2]` after the lengths `s12`, the lanes that have one, and the
    /// course of the geodesics.
    ///
    /// The length is limited to about two revolutions. End points next to a pole are left out.
    #[inline(always)]
    pub(crate) fn end(
        &self,
        lon1: S,
        s12: S,
        given: S::Mask,
        series: &DirectSeries,
    ) -> ([S; 3], S::Mask, Course<S>) {
        let (one, two) = (S::splat(1.0), S::splat(2.0));
        let e2 = S::splat(series.e2);
        let ([sbet1, cbet1], [salp1, calp1]) = (self.beta, self.azimuth);
        let Self {
            salp0, chi, start, ..
        } = *self;

        // The length in units of a as the sum of two numbers, and the place
        let inv_a = S::splat(series.inv_a);
        let t = s12.mul(inv_a);
        let rest = t.fnmadd(S::splat(series.a), s12).mul(inv_a);
        let u = t.fma(self.stretch, t);
        let (su, cu) = sincos_rad_simd(u);
        let place = start.after(su, cu);

        // s / a - I(u). The first difference is exact.
        let ends = self.length.between(&place);
        let defect = t
            .sub(u)
            .add(two.fmsub(ends, self.length.mean.mul(u)).add(rest));

        // Derivatives of w, divided by w
        let y = one.sub(place.z);
        let c = &series.inverse;
        let pair = |k: usize| y.fma(S::splat(c[k + 1]), S::splat(c[k]));
        let y2 = y.mul(y);
        let more = y.mul(y2.fma(y2.fma(pair(4), pair(2)), pair(0)));
        let inv_w = more.add(one);
        let scale = e2.mul(inv_w.mul(inv_w));
        let d1 = scale.mul(place.s.mul(place.g));
        let d2 = scale.mul(place.g.fmsub(place.g, place.z)).sub(d1.mul(d1));

        // Taylor's formula for the inverse function
        let q = defect.fma(more, defect);
        let half = S::splat(0.5);
        let sixth = S::splat(1.0 / 6.0);
        let b2 = half.mul(d1).neg();
        let b3 = half.fmsub(d1.mul(d1), sixth.mul(d2));
        let b4 = d1.mul(d2.fma(S::splat(13.0 / 24.0), sixth));
        let turn = q.mul(q).fma(q.fma(q.fma(b4, b3), b2), q);

        // The end point
        let (st, vt) = rotation(turn);
        let end = place.beside(st, vt);
        let ssig12 = su.add(cu.fmsub(st, su.mul(vt)));
        let csig12 = cu.sub(su.fma(st, cu.mul(vt)));
        let sigma12 = u.add(turn);
        let cbet2 = hypot_unit_simd(salp0, end.g);
        let good = S::mask_and(given, cbet2.cmp_gt(S::splat(1.0e-9)));

        // Difference of the longitudes on the auxiliary sphere and on the ellipsoid
        let ends = self.longitude.between(&end);
        let missing = self.longitude.mean.fmsub(sigma12, two.mul(ends));
        let [lat2, lambda12, azi2] = end_angles(
            [end.s, S::splat(series.f1).mul(cbet2)],
            [
                ssig12.mul(salp1),
                cbet1.fmsub(csig12, sbet1.mul(calp1).mul(ssig12)),
            ],
            e2.mul(salp0).mul(missing),
            [salp0, end.g],
        );
        let lon2 = sum_wrap180_simd(wrap180_fast_simd(lon1), lambda12);

        // For the slopes. On the equator the arc begins at the first point.
        let zero = S::splat(0.0);
        let calp0 = chi.sqrt();
        let oblique = chi.cmp_ge(S::splat(1.0e-100));
        let inv = one.div(S::select(oblique, calp0, one));
        let on = |p: &Place<S>, other: [S; 2]| {
            [
                S::select(oblique, p.s.mul(inv), other[0]),
                S::select(oblique, p.g.mul(inv), other[1]),
            ]
        };
        let k2 = chi.mul(S::splat(series.ep2));
        let course = Course {
            azi1: [salp1, calp1],
            azi0: [salp0, calp0],
            beta: [[sbet1, cbet1], [end.s, cbet2]],
            k2,
            eps: k2.div(two.mul(one.add(one.add(k2).sqrt())).add(k2)),
            sigma: [on(&start, [zero, one]), on(&end, [ssig12, csig12])],
            sigma12,
            turn12: [ssig12, csig12],
        };
        ([lat2, lon2, azi2], good, course)
    }
}

/// End points of geodesics: [`Origin::new`] and [`Origin::end`].
#[inline(always)]
pub(crate) fn direct_sample<S: SimdF64>(
    beta: [S; 2],
    lon1: S,
    azimuth: [S; 2],
    s12: S,
    given: S::Mask,
    series: &DirectSeries,
) -> ([S; 3], S::Mask, Course<S>) {
    Origin::new(beta, azimuth, series).end(lon1, s12, given, series)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geodesic::inverse_samples::{InverseSeries, first, single_point};
    use crate::geodesic::scalar::{WGS84_GEOD, geodesic_direct_ellipsoid_scalar};
    use crate::simd::math::sincosd_simd;
    use crate::simd::{CpuIsa, SimdKernel, dispatch_isa, host_supports};

    /// One problem in every lane.
    struct Kernel([f64; 4]);

    impl SimdKernel for Kernel {
        type Output = ([f64; 3], bool, [f64; 6]);

        fn run<S: SimdF64>(self) -> Self::Output {
            let [lat1, lon1, azi1, s12] = self.0;
            let p = single_point(lat1, lon1, &InverseSeries::WGS84);
            let (salp1, calp1) = sincosd_simd(S::splat(azi1));
            let (x, good, c) = direct_sample(
                [S::splat(p.s), S::splat(p.c)],
                S::splat(lon1),
                [salp1, calp1],
                S::splat(s12),
                S::splat(0.0).cmp_eq(S::splat(0.0)),
                &DirectSeries::WGS84,
            );
            let [[s1, c1], [s2, c2]] = c.sigma;
            let course = [s1, c1, s2, c2, c.sigma12, c.eps].map(first);
            (x.map(first), S::all_true(good), course)
        }
    }

    /// Distance between two points that are close to each other, in meters.
    fn gap(x: &[f64; 3], lat: f64, lon: f64) -> f64 {
        let turn = (x[1] - lon + 540.0).rem_euclid(360.0) - 180.0;
        let east = turn.to_radians() * lat.to_radians().cos();
        6.4e6 * (x[0] - lat).to_radians().hypot(east)
    }

    fn problems() -> impl Iterator<Item = [f64; 4]> {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / 9_007_199_254_740_992.0
        };
        (0..20_000).map(move |k| {
            let lat = (2.0 * next() - 1.0).asin().to_degrees();
            let (lon, azi) = (360.0 * next() - 180.0, 720.0 * next() - 360.0);
            let size = 10f64.powf(9.0 * next() - 1.6);
            let s12 = if next() < 0.5 { size } else { -size };
            match k % 8 {
                0 => [0.0, lon, azi, s12],
                1 => [0.0, lon, 90.0, s12],
                2 => [lat, lon, 0.0, s12],
                3 => [lat, lon, 90.0 * (8.0 * next() - 4.0).round(), s12],
                4 => [lat * 1e-9, lon, 90.0 + 1e-9 * azi, s12],
                5 => [lat, lon, azi, 2.5e7 * (2.0 * next() - 1.0)],
                6 if next() < 0.2 => [90f64.copysign(lat), lon, azi, s12],
                6 => [(90.0 - lat.abs() * 1e-3).copysign(lat), lon, azi, s12],
                _ => [lat, lon, azi, s12],
            }
        })
    }

    #[test]
    fn agrees_with_the_series() {
        for x in problems() {
            let (found, good, _) = dispatch_isa(CpuIsa::Scalar, Kernel(x));
            if !good {
                continue;
            }
            let (lat2, lon2, azi2) =
                geodesic_direct_ellipsoid_scalar(x[0], x[1], x[2], x[3], &WGS84_GEOD);
            assert!(
                gap(&found, lat2, lon2) < 1.5e-8,
                "{x:?}: {found:?} {lat2} {lon2}"
            );
            // The azimuth turns quickly next to a pole
            let turn = (found[2] - azi2 + 540.0).rem_euclid(360.0) - 180.0;
            let limit = 2e-13 / lat2.to_radians().cos().max(1e-9);
            assert!(turn.abs() < limit, "{x:?}: {found:?} {azi2}");
        }
    }

    #[test]
    fn keeps_the_equator_and_meridians() {
        for lon in [-170.0, 0.0, 30.0] {
            for s12 in [1.0, 1e3, 1e6, 9e6] {
                let (x, good, course) = dispatch_isa(CpuIsa::Scalar, Kernel([0.0, lon, 90.0, s12]));
                assert!(good && x[0] == 0.0 && x[2] == 90.0, "{x:?}");
                assert!(
                    gap(&x, 0.0, lon + (s12 / 6_378_137.0).to_degrees()) < 5e-9,
                    "{x:?}"
                );
                assert_eq!(course[..2], [0.0, 1.0]);
                let (x, good, _) = dispatch_isa(CpuIsa::Scalar, Kernel([-40.0, lon, 0.0, s12]));
                assert!(good && x[1] == lon && x[2] == 0.0, "{x:?}");
            }
        }
    }

    #[test]
    fn has_the_same_results_on_all_instruction_sets() {
        for x in problems().take(4_000) {
            let expected = dispatch_isa(CpuIsa::Scalar, Kernel(x));
            for isa in [CpuIsa::Avx2Fma, CpuIsa::Avx512, CpuIsa::Neon] {
                if host_supports(isa) {
                    assert_eq!(dispatch_isa(isa, Kernel(x)), expected, "{x:?}");
                }
            }
        }
    }
}
