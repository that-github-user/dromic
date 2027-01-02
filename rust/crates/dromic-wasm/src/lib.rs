//! Minimal zero-dependency WebAssembly bridge over `dromic-core` for the interactive
//! GitHub Pages explorer (`docs/explorer.md`).
//!
//! Compiles with `#![no_std]` + `libm` on `wasm32-unknown-unknown` (no `wasm-bindgen`,
//! no allocator, no external runtime dependencies). Results are written into a fixed
//! static `f64` scratch buffer exposed via [`dromic_buf_ptr`] so JavaScript reads them
//! directly as a `Float64Array` view over WebAssembly linear memory.

#![cfg_attr(target_arch = "wasm32", no_std)]

use core::cell::UnsafeCell;
use core::f64::consts::{PI, TAU};

use dromic_core::cartesian::{
    geodetic_horizon_ellipsoid_scalar, geodetic_horizon_scalar,
    geodetic_line_of_sight_ellipsoid_scalar, geodetic_line_of_sight_scalar,
    geodetic_to_aer_ellipsoid_scalar, geodetic_to_aer_scalar,
    ray_ellipsoid_intersect_ellipsoid_scalar, ray_ellipsoid_intersect_scalar,
};
use dromic_core::constants::{DEG2RAD, RAD2DEG, WGS84_A, WGS84_F};
use dromic_core::ellipsoid::Ellipsoid;
use dromic_core::geodesic::line::GeodLineState;
use dromic_core::geodesic::scalar::{geodesic_direct_scalar, geodesic_inverse_scalar};
use dromic_core::geometry::{
    GeodRhumbHit, GeodesicHit, geodesic_intersect_scalar, geodesic_intersections_within_into,
    geodesic_rhumb_intersect_ellipsoid_scalar, geodesic_rhumb_intersect_next_ellipsoid_scalar,
    geodesic_rhumb_intersect_next_scalar, geodesic_rhumb_intersect_scalar,
    geodesic_rhumb_intersections_within_ellipsoid_into, geodesic_rhumb_intersections_within_into,
    geodesic_rhumb_segment_intersections_ellipsoid_scalar,
    geodesic_rhumb_segment_intersections_scalar, geodesic_segment_intersect_scalar,
};
use dromic_core::math::{atan2d, sincosd, wrap_lon180};
use dromic_core::rhumb::scalar::rhumb_direct_scalar;
use dromic_core::riemannian::{geodesic_cpa_scalar, rhumb_cpa_scalar};

/// Capacity of the shared `f64` output scratch buffer (`4096 * 8 = 32 KiB`).
const BUF_LEN: usize = 4096;
/// Maximum number of curve sample points returned in one call (`2 * 1024 <= BUF_LEN`).
const MAX_SAMPLES: usize = 1024;
/// Maximum number of hits returned by `within` (`5 * 128 <= BUF_LEN`).
const MAX_WITHIN_HITS: usize = 128;

struct ScratchBuf(UnsafeCell<[f64; BUF_LEN]>);

// SAFETY: `wasm32-unknown-unknown` is strictly single-threaded; host tests serialize access.
unsafe impl Sync for ScratchBuf {}

static SCRATCH: ScratchBuf = ScratchBuf(UnsafeCell::new([0.0; BUF_LEN]));

#[inline]
fn write_buf(idx: usize, val: f64) {
    if idx < BUF_LEN {
        // SAFETY: single-threaded WASM linear memory; no overlapping `&mut` aliases exist.
        unsafe {
            (*SCRATCH.0.get())[idx] = val;
        }
    }
}

#[inline]
fn make_ellipsoid(a: f64, f: f64) -> Option<Ellipsoid> {
    if a == WGS84_A && f == WGS84_F {
        Some(Ellipsoid::WGS84)
    } else {
        Ellipsoid::new(a, f).ok()
    }
}

#[inline]
fn is_wgs84(a: f64, f: f64) -> bool {
    a == WGS84_A && f == WGS84_F
}

/// Independently verify how closely the reported crossing `(hit_lat, hit_lon)` lies to
/// both the geodesic and the loxodrome (meters).
///
/// For very long multi-wrap arc lengths (`|s_rhumb| ~ 10^8..10^10 m`), `f64` quantization
/// of the returned arc length `s` itself introduces an unavoidable *along-track* offset of
/// `O(|s| * f64::EPSILON)` when re-evaluating `direct(s)`. Whenever the direct point sits
/// within that along-track rounding envelope, we project onto the curve normal so the
/// metric reports the true orthogonal distance from `(hit_lat, hit_lon)` to each curve
/// without masking any genuine macroscopic discrepancy.
#[inline]
#[allow(clippy::too_many_arguments)]
fn crossing_gap_m(
    ell: &Ellipsoid,
    hit_lat: f64,
    hit_lon: f64,
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod: f64,
    s_rhumb: f64,
) -> f64 {
    let away_from_pole = hit_lat.abs() < 89.999;

    let (glat, glon, gazi2) = ell.geodesic_direct(lat_g, lon_g, azi_g, s_geod);
    let (az_g, _, d_g) = ell.geodesic_inverse(hit_lat, hit_lon, glat, glon);
    let gap_g = if away_from_pole
        && d_g > 0.0
        && d_g.is_finite()
        && az_g.is_finite()
        && gazi2.is_finite()
        && d_g <= 256.0 * s_geod.abs() * f64::EPSILON + 1e-5
    {
        (d_g * sincosd(az_g - gazi2).0).abs().min(d_g)
    } else {
        d_g
    };

    let (rlat, rlon) = ell.rhumb_direct(lat_r, lon_r, azi_r, s_rhumb);
    let (az_r, _, d_r) = ell.geodesic_inverse(hit_lat, hit_lon, rlat, rlon);
    let gap_r = if away_from_pole
        && d_r > 0.0
        && d_r.is_finite()
        && az_r.is_finite()
        && d_r <= 256.0 * s_rhumb.abs() * f64::EPSILON + 1e-5
    {
        (d_r * sincosd(az_r - azi_r).0).abs().min(d_r)
    } else {
        d_r
    };

    if !(gap_g.is_finite() && gap_r.is_finite()) {
        f64::NAN
    } else {
        gap_g.max(gap_r)
    }
}

/// Independently verify how closely the reported crossing `(hit_lat, hit_lon)` lies to
/// both geodesics (meters), projecting out `O(|s| * eps)` along-track quantization noise.
#[inline]
#[allow(clippy::too_many_arguments)]
fn geodesic_crossing_gap_m(
    ell: &Ellipsoid,
    hit_lat: f64,
    hit_lon: f64,
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    s1: f64,
    s2: f64,
) -> f64 {
    let away_from_pole = hit_lat.abs() < 89.999;

    let (g1_lat, g1_lon, g1_azi2) = ell.geodesic_direct(lat1, lon1, azi1, s1);
    let (az1, _, d1) = ell.geodesic_inverse(hit_lat, hit_lon, g1_lat, g1_lon);
    let gap1 = if away_from_pole
        && d1 > 0.0
        && d1.is_finite()
        && az1.is_finite()
        && g1_azi2.is_finite()
        && d1 <= 256.0 * s1.abs() * f64::EPSILON + 1e-5
    {
        (d1 * sincosd(az1 - g1_azi2).0).abs().min(d1)
    } else {
        d1
    };

    let (g2_lat, g2_lon, g2_azi2) = ell.geodesic_direct(lat2, lon2, azi2, s2);
    let (az2, _, d2) = ell.geodesic_inverse(hit_lat, hit_lon, g2_lat, g2_lon);
    let gap2 = if away_from_pole
        && d2 > 0.0
        && d2.is_finite()
        && az2.is_finite()
        && g2_azi2.is_finite()
        && d2 <= 256.0 * s2.abs() * f64::EPSILON + 1e-5
    {
        (d2 * sincosd(az2 - g2_azi2).0).abs().min(d2)
    } else {
        d2
    };

    if !(gap1.is_finite() && gap2.is_finite()) {
        f64::NAN
    } else {
        gap1.max(gap2)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn f_sqrt(x: f64) -> f64 {
    x.sqrt()
}

#[cfg(target_arch = "wasm32")]
#[inline]
fn f_sqrt(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return if x == 0.0 { x } else { f64::NAN };
    }
    let mut y = f64::from_bits((x.to_bits() >> 1) + (0x3ff0_0000_0000_0000 >> 1));
    for _ in 0..6 {
        y = 0.5 * (y + x / y);
    }
    y
}

#[inline]
fn f_hypot(x: f64, y: f64) -> f64 {
    let ax = x.abs();
    let ay = y.abs();
    let (hi, lo) = if ax >= ay { (ax, ay) } else { (ay, ax) };
    if hi == 0.0 {
        0.0
    } else {
        let r = lo / hi;
        hi * f_sqrt(1.0 + r * r)
    }
}

/// 16-point Gauss–Legendre quadrature nodes and weights on `[0, 1]`.
const GL16_NODES: [f64; 16] = [
    5.299_532_504_175_031e-3,
    2.771_248_846_338_37e-2,
    6.718_439_880_608_412e-2,
    1.222_977_958_224_985e-1,
    1.910_618_777_986_781e-1,
    2.709_916_111_713_863e-1,
    3.591_982_246_103_705e-1,
    4.524_937_450_811_813e-1,
    5.475_062_549_188_188e-1,
    6.408_017_753_896_295e-1,
    7.290_083_888_286_136e-1,
    8.089_381_222_013_219e-1,
    8.777_022_041_775_016e-1,
    9.328_156_011_939_159e-1,
    9.722_875_115_366_163e-1,
    9.947_004_674_958_25e-1,
];

const GL16_WEIGHTS: [f64; 16] = [
    1.357_622_970_587_708_8e-2,
    3.112_676_196_932_373e-2,
    4.757_925_584_124_63e-2,
    6.231_448_562_776_703_5e-2,
    7.479_799_440_828_835e-2,
    8.457_825_969_750_132e-2,
    9.130_170_752_246_182e-2,
    9.472_530_522_753_432e-2,
    9.472_530_522_753_432e-2,
    9.130_170_752_246_182e-2,
    8.457_825_969_750_132e-2,
    7.479_799_440_828_835e-2,
    6.231_448_562_776_703_5e-2,
    4.757_925_584_124_63e-2,
    3.112_676_196_932_373e-2,
    1.357_622_970_587_708_8e-2,
];

/// Exact Clairaut geodesic on an ellipsoid of revolution with arbitrary flattening `f < 1`
/// (including deep prolate ellipsoids such as `f = -1.5`, `b/a = 2.5`).
#[derive(Copy, Clone)]
struct ArbGeodesic {
    f: f64,
    e2: f64,
    s0: f64,
    c0: f64,
    sig0: f64,
}

impl ArbGeodesic {
    fn new(lat_deg: f64, azi_deg: f64, f: f64) -> Self {
        let (s_phi, c_phi) = sincosd(lat_deg);
        let one_minus_f = 1.0 - f;
        let sb_raw = one_minus_f * s_phi;
        let norm = f_hypot(sb_raw, c_phi);
        let sb = sb_raw / norm;
        let cb = c_phi / norm;
        let (sa, ca) = sincosd(azi_deg);
        let s0 = cb * sa;
        let c0 = f_hypot(sb, cb * ca);
        let sig0 = atan2d(sb, cb * ca) * DEG2RAD;
        Self {
            f,
            e2: f * (2.0 - f),
            s0,
            c0,
            sig0,
        }
    }

    /// Evaluate `(lat_deg, dlon_deg_unwrapped, dist_over_a)` at auxiliary-sphere arc `dsig` from start.
    fn eval(&self, dsig: f64) -> (f64, f64, f64) {
        let nsteps = if dsig == 0.0 {
            0usize
        } else {
            let raw = (dsig.abs() / 0.85) as usize + 1;
            raw.max(1)
        };
        let mut dlon_rad = 0.0;
        let mut dist_a = 0.0;
        if nsteps > 0 {
            let h = dsig / (nsteps as f64);
            let dir = self.s0 * h;
            for k in 0..nsteps {
                let a = self.sig0 + (k as f64) * h;
                let b = a + h;
                let (sa, ca) = sincosd(a * RAD2DEG);
                let (sb, cb) = sincosd(b * RAD2DEG);
                let om_a = atan2d(self.s0 * sa, ca) * DEG2RAD;
                let om_b = atan2d(self.s0 * sb, cb) * DEG2RAD;
                let mut dom = om_b - om_a;
                if dir > 0.0 {
                    while dom < 0.0 {
                        dom += TAU;
                    }
                    while dom > PI + 1e-9 {
                        dom -= TAU;
                    }
                } else if dir < 0.0 {
                    while dom > 0.0 {
                        dom -= TAU;
                    }
                    while dom < -PI - 1e-9 {
                        dom += TAU;
                    }
                }
                let mut lost = 0.0;
                let mut seg_len = 0.0;
                for j in 0..16 {
                    let sig = a + h * GL16_NODES[j];
                    let (ss, _) = sincosd(sig * RAD2DEG);
                    let cs = self.c0 * ss;
                    let d = (1.0 - cs * cs).max(0.0);
                    let w = f_sqrt((1.0 - self.e2 * d).max(1e-30));
                    let wt = GL16_WEIGHTS[j];
                    lost += wt / (1.0 + w);
                    seg_len += wt * w;
                }
                dlon_rad += dom - self.e2 * self.s0 * h * lost;
                dist_a += h * seg_len;
            }
        }
        let sig1 = self.sig0 + dsig;
        let (s1, c1) = sincosd(sig1 * RAD2DEG);
        let sb = self.c0 * s1;
        let cb = f_hypot(self.s0, self.c0 * c1);
        let lat_deg = atan2d(sb, (1.0 - self.f) * cb);
        (lat_deg, dlon_rad * RAD2DEG, dist_a)
    }

    /// Auxiliary arc `dsig > 0` to the forward cut point (`PI` for oblate/sphere; `|dlon| = 180 deg` for prolate).
    fn forward_cut_arc(&self) -> f64 {
        if self.f >= 0.0 {
            return PI;
        }
        let mut lo = 0.0;
        let mut hi = 2.0 * PI;
        for _ in 0..54 {
            let mid = 0.5 * (lo + hi);
            let (_, dl, _) = self.eval(mid);
            if dl.abs() < 180.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// Invert `dist_over_a(dsig) = target_dist` for `dsig >= 0`.
    fn arc_for_dist(&self, target_dist: f64, dsig_hi: f64) -> f64 {
        let mut lo = 0.0;
        let mut hi = dsig_hi.max(1e-6);
        while self.eval(hi).2 < target_dist && hi < 20.0 {
            hi *= 1.5;
        }
        for _ in 0..54 {
            let mid = 0.5 * (lo + hi);
            if self.eval(mid).2 < target_dist {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

/// Base pointer of the shared `f64` scratch buffer in linear memory.
#[unsafe(no_mangle)]
pub extern "C" fn dromic_buf_ptr() -> *const f64 {
    SCRATCH.0.get().cast::<f64>()
}

/// Solve the geodesic inverse problem on `(a, f)`.
/// Writes `[azi1, azi2, s12]` into `buf[0..3]`. Returns `1` on finite output, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn dromic_geodesic_inverse(
    a: f64,
    f: f64,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
) -> i32 {
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let (azi1, azi2, s12) = ell.geodesic_inverse(lat1, lon1, lat2, lon2);
    write_buf(0, azi1);
    write_buf(1, azi2);
    write_buf(2, s12);
    i32::from(s12.is_finite())
}

/// Solve the geodesic direct problem on `(a, f)`.
/// Writes `[lat2, lon2, azi2]` into `buf[0..3]`. Returns `1` on finite output, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn dromic_geodesic_direct(
    a: f64,
    f: f64,
    lat1: f64,
    lon1: f64,
    azi1: f64,
    s12: f64,
) -> i32 {
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let (lat2, lon2, azi2) = ell.geodesic_direct(lat1, lon1, azi1, s12);
    write_buf(0, lat2);
    write_buf(1, lon2);
    write_buf(2, azi2);
    i32::from(lat2.is_finite() && lon2.is_finite())
}

/// Return exact ellipsoidal geodesic distance in meters on `(a, f)`.
#[unsafe(no_mangle)]
pub extern "C" fn dromic_geodesic_distance(
    a: f64,
    f: f64,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
) -> f64 {
    match make_ellipsoid(a, f) {
        Some(ell) => ell.geodesic_distance(lat1, lon1, lat2, lon2),
        None => f64::NAN,
    }
}

/// Solve the rhumb-line inverse problem on `(a, f)`.
/// Writes `[azi, s12]` into `buf[0..2]`. Returns `1` on finite output, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn dromic_rhumb_inverse(
    a: f64,
    f: f64,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
) -> i32 {
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let (azi, s12) = ell.rhumb_inverse(lat1, lon1, lat2, lon2);
    write_buf(0, azi);
    write_buf(1, s12);
    i32::from(s12.is_finite())
}

/// Solve the rhumb-line direct problem on `(a, f)`.
/// Writes `[lat2, lon2]` into `buf[0..2]`. Returns `1` on finite output, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn dromic_rhumb_direct(
    a: f64,
    f: f64,
    lat1: f64,
    lon1: f64,
    azi: f64,
    s12: f64,
) -> i32 {
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let (lat2, lon2) = ell.rhumb_direct(lat1, lon1, azi, s12);
    write_buf(0, lat2);
    write_buf(1, lon2);
    i32::from(lat2.is_finite() && lon2.is_finite())
}

/// Sample `n` evenly spaced points along a geodesic line (`s in [s_start, s_end]`).
/// Writes `[lat0, lon0, lat1, lon1, ...]` into `buf[0..2*n]`. Returns point count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_sample_geodesic(
    a: f64,
    f: f64,
    lat1: f64,
    lon1: f64,
    azi1: f64,
    s_start: f64,
    s_end: f64,
    n: i32,
) -> i32 {
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let count = (n.max(2) as usize).min(MAX_SAMPLES);
    let line = GeodLineState::new_ellipsoid(lat1, lon1, azi1, ell.geodesic_params());
    let denom = (count - 1) as f64;
    let span = s_end - s_start;
    for i in 0..count {
        let s = s_start + span * (i as f64 / denom);
        let (lat, lon, _) = line.position_scalar(s);
        write_buf(2 * i, lat);
        write_buf(2 * i + 1, lon);
    }
    count as i32
}

/// Sample `n` evenly spaced points along a rhumb line (`s in [s_start, s_end]`).
/// Writes `[lat0, lon0, lat1, lon1, ...]` into `buf[0..2*n]`. Returns point count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_sample_rhumb(
    a: f64,
    f: f64,
    lat1: f64,
    lon1: f64,
    azi: f64,
    s_start: f64,
    s_end: f64,
    n: i32,
) -> i32 {
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let count = (n.max(2) as usize).min(MAX_SAMPLES);
    let denom = (count - 1) as f64;
    let span = s_end - s_start;
    for i in 0..count {
        let s = s_start + span * (i as f64 / denom);
        let (lat, lon) = ell.rhumb_direct(lat1, lon1, azi, s);
        write_buf(2 * i, lat);
        write_buf(2 * i + 1, lon);
    }
    count as i32
}

/// Compute all `0..=6` crossings between a finite geodesic segment and a finite rhumb segment.
/// Writes `[lat, lon, s_geod, s_rhumb, gap_m]` per hit into `buf[0..5*count]`. Returns hit count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_geodesic_rhumb_segment_intersections(
    a: f64,
    f: f64,
    gla1: f64,
    glo1: f64,
    gla2: f64,
    glo2: f64,
    rla1: f64,
    rlo1: f64,
    rla2: f64,
    rlo2: f64,
) -> i32 {
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let hits = if is_wgs84(a, f) {
        geodesic_rhumb_segment_intersections_scalar(gla1, glo1, gla2, glo2, rla1, rlo1, rla2, rlo2)
    } else {
        geodesic_rhumb_segment_intersections_ellipsoid_scalar(
            gla1,
            glo1,
            gla2,
            glo2,
            rla1,
            rlo1,
            rla2,
            rlo2,
            ell.rhumb_params(),
        )
    };
    let (azi_g, _, _) = ell.geodesic_inverse(gla1, glo1, gla2, glo2);
    let (azi_r, _) = ell.rhumb_inverse(rla1, rlo1, rla2, rlo2);
    let slice = hits.as_slice();
    for (i, h) in slice.iter().enumerate() {
        let gap = crossing_gap_m(
            &ell, h.lat, h.lon, gla1, glo1, azi_g, rla1, rlo1, azi_r, h.s_geod, h.s_rhumb,
        );
        let base = 5 * i;
        write_buf(base, h.lat);
        write_buf(base + 1, h.lon);
        write_buf(base + 2, h.s_geod);
        write_buf(base + 3, h.s_rhumb);
        write_buf(base + 4, gap);
    }
    slice.len() as i32
}

/// Compute the globally closest unbounded geodesic–rhumb crossing minimizing `|s_g| + |s_r|`.
/// Writes `[lat, lon, s_geod, s_rhumb, gap_m]` into `buf[0..5]`. Returns `1` if found, `0` else.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_geodesic_rhumb_intersect(
    a: f64,
    f: f64,
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
) -> i32 {
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let (lat, lon, sg, sr) = if is_wgs84(a, f) {
        geodesic_rhumb_intersect_scalar(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r)
    } else {
        geodesic_rhumb_intersect_ellipsoid_scalar(
            lat_g,
            lon_g,
            azi_g,
            lat_r,
            lon_r,
            azi_r,
            ell.rhumb_params(),
        )
    };
    if !(lat.is_finite() && lon.is_finite()) {
        return 0;
    }
    let gap = crossing_gap_m(
        &ell, lat, lon, lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, sg, sr,
    );
    write_buf(0, lat);
    write_buf(1, lon);
    write_buf(2, sg);
    write_buf(3, sr);
    write_buf(4, gap);
    1
}

/// Compute the next forward geodesic–rhumb crossing with `s_geod >= s_geod_min`.
/// Writes `[lat, lon, s_geod, s_rhumb, gap_m]` into `buf[0..5]`. Returns `1` if found, `0` else.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_geodesic_rhumb_intersect_next(
    a: f64,
    f: f64,
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
) -> i32 {
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let (lat, lon, sg, sr) = if is_wgs84(a, f) {
        geodesic_rhumb_intersect_next_scalar(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min)
    } else {
        geodesic_rhumb_intersect_next_ellipsoid_scalar(
            lat_g,
            lon_g,
            azi_g,
            lat_r,
            lon_r,
            azi_r,
            s_geod_min,
            ell.rhumb_params(),
        )
    };
    if !(lat.is_finite() && lon.is_finite()) {
        return 0;
    }
    let gap = crossing_gap_m(
        &ell, lat, lon, lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, sg, sr,
    );
    write_buf(0, lat);
    write_buf(1, lon);
    write_buf(2, sg);
    write_buf(3, sr);
    write_buf(4, gap);
    1
}

/// Enumerate up to `max_hits <= 128` crossings with `s_geod in [s_geod_min, s_geod_max]`.
/// Writes `[lat, lon, s_geod, s_rhumb, gap_m]` per hit into `buf[0..5*count]`. Returns hit count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_geodesic_rhumb_intersections_within(
    a: f64,
    f: f64,
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
    s_geod_max: f64,
    max_hits: i32,
) -> i32 {
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let cap = (max_hits.max(1) as usize).min(MAX_WITHIN_HITS);
    let mut hits = [GeodRhumbHit::NAN; MAX_WITHIN_HITS];
    let n = if is_wgs84(a, f) {
        geodesic_rhumb_intersections_within_into(
            lat_g,
            lon_g,
            azi_g,
            lat_r,
            lon_r,
            azi_r,
            s_geod_min,
            s_geod_max,
            None,
            &mut hits[..cap],
        )
    } else {
        geodesic_rhumb_intersections_within_ellipsoid_into(
            lat_g,
            lon_g,
            azi_g,
            lat_r,
            lon_r,
            azi_r,
            s_geod_min,
            s_geod_max,
            None,
            ell.rhumb_params(),
            &mut hits[..cap],
        )
    };
    for (i, h) in hits[..n].iter().enumerate() {
        let gap = crossing_gap_m(
            &ell, h.lat, h.lon, lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, h.s_geod, h.s_rhumb,
        );
        let base = 5 * i;
        write_buf(base, h.lat);
        write_buf(base + 1, h.lon);
        write_buf(base + 2, h.s_geod);
        write_buf(base + 3, h.s_rhumb);
        write_buf(base + 4, gap);
    }
    n as i32
}

/// Compute the closest crossing of two unbounded WGS84 geodesics minimizing `|s1| + |s2|`.
/// Writes `[lat, lon, s1, s2, gap_m]` into `buf[0..5]`. Returns `1` if found, `0` otherwise.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_geodesic_intersect(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
) -> i32 {
    let (lat, lon, s1, s2) = geodesic_intersect_scalar(lat1, lon1, azi1, lat2, lon2, azi2);
    if !(lat.is_finite() && lon.is_finite()) {
        return 0;
    }
    let gap = geodesic_crossing_gap_m(
        &Ellipsoid::WGS84,
        lat,
        lon,
        lat1,
        lon1,
        azi1,
        lat2,
        lon2,
        azi2,
        s1,
        s2,
    );
    write_buf(0, lat);
    write_buf(1, lon);
    write_buf(2, s1);
    write_buf(3, s2);
    write_buf(4, gap);
    1
}

/// Compute the crossing of two finite WGS84 geodesic segments.
/// Writes `[lat, lon, s1, s2, gap_m]` into `buf[0..5]`. Returns `1` if found, `0` otherwise.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_geodesic_segment_intersect(
    la1: f64,
    lo1: f64,
    la2: f64,
    lo2: f64,
    lb1: f64,
    lb2: f64,
    lb3: f64,
    lb4: f64,
) -> i32 {
    let (lat, lon, s1, s2) =
        geodesic_segment_intersect_scalar(la1, lo1, la2, lo2, lb1, lb2, lb3, lb4);
    if !(lat.is_finite() && lon.is_finite()) {
        return 0;
    }
    let (azi1, _, _) = Ellipsoid::WGS84.geodesic_inverse(la1, lo1, la2, lo2);
    let (azi2, _, _) = Ellipsoid::WGS84.geodesic_inverse(lb1, lb2, lb3, lb4);
    let gap = geodesic_crossing_gap_m(
        &Ellipsoid::WGS84,
        lat,
        lon,
        la1,
        lo1,
        azi1,
        lb1,
        lb2,
        azi2,
        s1,
        s2,
    );
    write_buf(0, lat);
    write_buf(1, lon);
    write_buf(2, s1);
    write_buf(3, s2);
    write_buf(4, gap);
    1
}

/// Enumerate up to `max_hits <= 128` crossings of two WGS84 geodesics without a search.
/// Writes `[lat, lon, s1, s2, gap_m]` per hit into `buf[0..5*count]`. Returns hit count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_geodesic_intersections_within(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    s1_min: f64,
    s1_max: f64,
    s2_min: f64,
    s2_max: f64,
    sum_max: f64,
    max_hits: i32,
) -> i32 {
    let cap = (max_hits.max(1) as usize).min(MAX_WITHIN_HITS);
    let sum_lim = if sum_max > 0.0 && sum_max.is_finite() {
        sum_max
    } else {
        f64::INFINITY
    };
    let mut hits = [GeodesicHit::NAN; MAX_WITHIN_HITS];
    let n = geodesic_intersections_within_into(
        lat1,
        lon1,
        azi1,
        lat2,
        lon2,
        azi2,
        [s1_min, s1_max],
        [s2_min, s2_max],
        sum_lim,
        &mut hits[..cap],
    );
    for (i, h) in hits[..n].iter().enumerate() {
        let gap = geodesic_crossing_gap_m(
            &Ellipsoid::WGS84,
            h.lat,
            h.lon,
            lat1,
            lon1,
            azi1,
            lat2,
            lon2,
            azi2,
            h.s1,
            h.s2,
        );
        let base = 5 * i;
        write_buf(base, h.lat);
        write_buf(base + 1, h.lon);
        write_buf(base + 2, h.s1);
        write_buf(base + 3, h.s2);
        write_buf(base + 4, gap);
    }
    n as i32
}

/// Sample `n` evenly spaced points in auxiliary arc `[dsig_start, dsig_end]` along an
/// exact arbitrary-flattening geodesic (`f < 1`, e.g. `f = -1.5` for Karney's conjecture demo).
/// Writes `[lat0, lon0, ...]` into `buf[0..2*n]`. Returns point count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_sample_arbitrary_geodesic(
    f: f64,
    lat0: f64,
    lon0: f64,
    azi0: f64,
    dsig_start: f64,
    dsig_end: f64,
    n: i32,
) -> i32 {
    if !(f.is_finite() && f < 0.99 && lat0.is_finite() && lon0.is_finite() && azi0.is_finite()) {
        return 0;
    }
    let count = (n.max(2) as usize).min(MAX_SAMPLES);
    let g = ArbGeodesic::new(lat0, azi0, f);
    let denom = (count - 1) as f64;
    let span = dsig_end - dsig_start;
    for i in 0..count {
        let dsig = dsig_start + span * (i as f64 / denom);
        let (lat, dlon, _) = g.eval(dsig);
        write_buf(2 * i, lat);
        write_buf(2 * i + 1, wrap_lon180(lon0 + dlon));
    }
    count as i32
}

/// Evaluate Karney's (2024) segment conjecture on an ellipsoid with axis ratio `b_over_a = 1 - f`
/// (`b_over_a in [0.8, 2.8]`, covering WGS84 `0.9966`, Sphere `1.0`, sharp theorem bound `2.0`,
/// and counterexample `2.5`).
///
/// Two unique shortest-path segments start at common crossing `Q = (lat_q, lon_q)` with
/// opposite-sense azimuths (`azi1` eastward, `azi2` westward) and lengths `L_i = frac * c_i`.
/// Finds the competing off-segment crossing `R` closest to the segment midpoints and writes
/// 23 `f64` values into `buf[0..23]`:
/// `[lat_r, lon_r, d1_a, d2_a, gap_deg, c1_a, c2_a, l1_a, l2_a, cost_q, cost_r,
///   e1_lat, e1_lon, e2_lat, e2_lon, m1_lat, m1_lon, m2_lat, m2_lon, dsig_l1, dsig_l2, u_r, v_r]`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_karney_demo(
    b_over_a: f64,
    lat_q: f64,
    lon_q: f64,
    azi1: f64,
    azi2: f64,
    frac: f64,
) -> i32 {
    if !(b_over_a.is_finite() && (0.8..=2.8).contains(&b_over_a)) {
        return 0;
    }
    let f = 1.0 - b_over_a;
    let g1 = ArbGeodesic::new(lat_q, azi1, f);
    let g2 = ArbGeodesic::new(lat_q, azi2, f);
    if g1.s0 * g2.s0 >= -1e-6 {
        return 0;
    }
    // Sign of dlon1 - dlon2 for forward motion (+360 if g1 east / g2 west, -360 if reversed).
    let target_diff = if g1.s0 > 0.0 { 360.0 } else { -360.0 };
    let dsig_c1 = g1.forward_cut_arc();
    let dsig_c2 = g2.forward_cut_arc();
    let (_, _, c1) = g1.eval(dsig_c1);
    let (_, _, c2) = g2.eval(dsig_c2);
    let cl_frac = frac.clamp(0.1, 0.999);
    let l1 = cl_frac * c1;
    let l2 = cl_frac * c2;
    let dsig_l1 = g1.arc_for_dist(l1, dsig_c1);
    let dsig_l2 = g2.arc_for_dist(l2, dsig_c2);
    let (e1_lat, e1_dl, _) = g1.eval(dsig_l1);
    let (e2_lat, e2_dl, _) = g2.eval(dsig_l2);
    let (m1_lat, m1_dl, _) = g1.eval(g1.arc_for_dist(0.5 * l1, dsig_l1));
    let (m2_lat, m2_dl, _) = g2.eval(g2.arc_for_dist(0.5 * l2, dsig_l2));

    // Helper: solve dlon2(v) = dlon1 - target_diff for v in [0.15, 7.2].
    let solve_v = |dlon1: f64| -> Option<f64> {
        let want = dlon1 - target_diff;
        let lo0 = 0.15;
        let hi0 = 7.2;
        let d_lo = g2.eval(lo0).1;
        let d_hi = g2.eval(hi0).1;
        let decreasing = g2.s0 < 0.0;
        if decreasing {
            if d_lo < want || d_hi > want {
                return None;
            }
        } else if d_lo > want || d_hi < want {
            return None;
        }
        let mut lo = lo0;
        let mut hi = hi0;
        for _ in 0..36 {
            let mid = 0.5 * (lo + hi);
            let dm = g2.eval(mid).1;
            if (decreasing && dm > want) || (!decreasing && dm < want) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(0.5 * (lo + hi))
    };

    // Scan u in [0.25, 6.0] to bracket all competing forward crossings R (dlon1 - dlon2 = +-360 deg).
    let steps = 120usize;
    let u_min = 0.25;
    let u_max = 6.0;
    let mut prev_u = 0.0;
    let mut prev_diff = f64::NAN;
    let mut best_cost_r = f64::INFINITY;
    let mut best = [f64::NAN; 7]; // [lat_r, lon_r, d1, d2, gap_deg, u_r, v_r]

    for i in 0..=steps {
        let u = u_min + (u_max - u_min) * (i as f64 / steps as f64);
        let (la1, dl1, _) = g1.eval(u);
        let Some(v) = solve_v(dl1) else {
            prev_diff = f64::NAN;
            continue;
        };
        let (la2, _, _) = g2.eval(v);
        let diff = la1 - la2;
        if prev_diff.is_finite() && prev_diff * diff <= 0.0 {
            let mut ua = prev_u;
            let mut ub = u;
            let mut fa = prev_diff;
            for _ in 0..28 {
                let um = 0.5 * (ua + ub);
                let (lam1, dlm1, _) = g1.eval(um);
                let Some(vm) = solve_v(dlm1) else { break };
                let fm = lam1 - g2.eval(vm).0;
                if fa * fm <= 0.0 {
                    ub = um;
                } else {
                    ua = um;
                    fa = fm;
                }
            }
            let mut ur = 0.5 * (ua + ub);
            let Some(mut vr) = solve_v(g1.eval(ur).1) else {
                prev_u = u;
                prev_diff = diff;
                continue;
            };
            // Polish (ur, vr) with 2D Newton steps to ~1e-13 deg.
            let eps = 1e-6;
            for _ in 0..8 {
                let (la1n, dl1n, _) = g1.eval(ur);
                let (la2n, dl2n, _) = g2.eval(vr);
                let f1 = la1n - la2n;
                let f2 = (dl1n - dl2n) - target_diff;
                if f1.abs() < 1e-13 && f2.abs() < 1e-13 {
                    break;
                }
                let (la1p, dl1p, _) = g1.eval(ur + eps);
                let (la2p, dl2p, _) = g2.eval(vr + eps);
                let j11 = (la1p - la1n) / eps;
                let j12 = -(la2p - la2n) / eps;
                let j21 = (dl1p - dl1n) / eps;
                let j22 = -(dl2p - dl2n) / eps;
                let det = j11 * j22 - j12 * j21;
                if det.abs() < 1e-18 {
                    break;
                }
                ur -= (j22 * f1 - j12 * f2) / det;
                vr -= (-j21 * f1 + j11 * f2) / det;
            }
            if ur > 0.1 && vr > 0.1 {
                let (lar1, dlr1, d1) = g1.eval(ur);
                let (lar2, dlr2, d2) = g2.eval(vr);
                let gap_deg = f_hypot(lar1 - lar2, (dlr1 - dlr2) - target_diff);
                let cost_r = (d1 - 0.5 * l1).abs() + (d2 - 0.5 * l2).abs();
                if gap_deg < 1e-6 && cost_r < best_cost_r {
                    best_cost_r = cost_r;
                    best = [
                        0.5 * (lar1 + lar2),
                        wrap_lon180(lon_q + dlr1),
                        d1,
                        d2,
                        gap_deg,
                        ur,
                        vr,
                    ];
                }
            }
        }
        prev_u = u;
        prev_diff = diff;
    }

    if !best_cost_r.is_finite() {
        return 0;
    }
    let cost_q = 0.5 * (l1 + l2);
    write_buf(0, best[0]);
    write_buf(1, best[1]);
    write_buf(2, best[2]);
    write_buf(3, best[3]);
    write_buf(4, best[4]);
    write_buf(5, c1);
    write_buf(6, c2);
    write_buf(7, l1);
    write_buf(8, l2);
    write_buf(9, cost_q);
    write_buf(10, best_cost_r);
    write_buf(11, e1_lat);
    write_buf(12, wrap_lon180(lon_q + e1_dl));
    write_buf(13, e2_lat);
    write_buf(14, wrap_lon180(lon_q + e2_dl));
    write_buf(15, m1_lat);
    write_buf(16, wrap_lon180(lon_q + m1_dl));
    write_buf(17, m2_lat);
    write_buf(18, wrap_lon180(lon_q + m2_dl));
    write_buf(19, dsig_l1);
    write_buf(20, dsig_l2);
    write_buf(21, best[5]);
    write_buf(22, best[6]);
    1
}

/// Evaluate WGS84 Closest Point of Approach (CPA) for two constant-speed moving crafts
/// along either geodesic (`is_rhumb == 0`) or rhumb-line (`is_rhumb != 0`) tracks, together
/// with their live separation and closing rate at elapsed time `t_now` (seconds).
///
/// Writes 13 `f64` values into `buf[0..13]`:
/// `[t_cpa_s, dist_cpa_m, la1_cpa, lo1_cpa, la2_cpa, lo2_cpa,
///   la1_now, lo1_now, la2_now, lo2_now, dist_now_m, d_dot_mps, g1_azi_now]`.
/// Returns `1` on finite solution, `0` otherwise.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_cpa_demo(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    speed1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    speed2: f64,
    t_max: f64,
    t_now: f64,
    is_rhumb: i32,
) -> i32 {
    let tm = if t_max > 0.0 && t_max.is_finite() {
        Some(t_max)
    } else {
        None
    };
    let rhumb = is_rhumb != 0;
    let (t_cpa, dist_cpa, la1_cpa, lo1_cpa, la2_cpa, lo2_cpa) = if rhumb {
        rhumb_cpa_scalar(lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, 0.0, tm)
    } else {
        geodesic_cpa_scalar(lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, 0.0, tm)
    };
    if !(t_cpa.is_finite() && dist_cpa.is_finite()) {
        return 0;
    }

    let t_eval = if t_now.is_finite() && t_now >= 0.0 {
        if let Some(hi) = tm {
            t_now.min(hi)
        } else {
            t_now
        }
    } else {
        t_cpa
    };

    let (la1_now, lo1_now, th1) = if rhumb {
        let (la, lo) = rhumb_direct_scalar(lat1, lon1, azi1, speed1 * t_eval);
        (la, lo, azi1)
    } else {
        geodesic_direct_scalar(lat1, lon1, azi1, speed1 * t_eval)
    };
    let (la2_now, lo2_now, th2) = if rhumb {
        let (la, lo) = rhumb_direct_scalar(lat2, lon2, azi2, speed2 * t_eval);
        (la, lo, azi2)
    } else {
        geodesic_direct_scalar(lat2, lon2, azi2, speed2 * t_eval)
    };
    let (g1, g2, dist_now) = geodesic_inverse_scalar(la1_now, lo1_now, la2_now, lo2_now);
    let (_, c1) = sincosd(th1 - g1);
    let (_, c2) = sincosd(th2 - g2);
    let d_dot = -speed1 * c1 + speed2 * c2;

    write_buf(0, t_cpa);
    write_buf(1, dist_cpa);
    write_buf(2, la1_cpa);
    write_buf(3, lo1_cpa);
    write_buf(4, la2_cpa);
    write_buf(5, lo2_cpa);
    write_buf(6, la1_now);
    write_buf(7, lo1_now);
    write_buf(8, la2_now);
    write_buf(9, lo2_now);
    write_buf(10, dist_now);
    write_buf(11, d_dot);
    write_buf(12, g1);
    1
}

/// Evaluate exact 3-D ellipsoidal line-of-sight, local AER look angles, geometric horizon,
/// and ray-ellipsoid occlusion pierce point on `(a, f)` between observer `(lat1, lon1, h1)`
/// and target `(lat2, lon2, h2)` (altitudes in meters).
///
/// Writes 14 `f64` values into `buf[0..14]`:
/// `[visible (1/0), clearance_m, slant_range_m, azi_deg, elev_deg, ground_dist_m,
///   h1_slant_m, h1_ground_m, h1_dip_deg, h2_ground_m, g_azi1_deg, p_lat, p_lon, p_slant_m]`.
/// Returns `1` on finite solution, `0` otherwise.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn dromic_los_demo(
    a: f64,
    f: f64,
    lat1: f64,
    lon1: f64,
    h1: f64,
    lat2: f64,
    lon2: f64,
    h2: f64,
) -> i32 {
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let wgs = is_wgs84(a, f);
    let (visible, clearance_m, slant_range_m) = if wgs {
        geodetic_line_of_sight_scalar(lat1, lon1, h1, lat2, lon2, h2)
    } else {
        geodetic_line_of_sight_ellipsoid_scalar(lat1, lon1, h1, lat2, lon2, h2, ell.rhumb_params())
    };
    if !(clearance_m.is_finite() && slant_range_m.is_finite()) {
        return 0;
    }

    let (azi_deg, elev_deg, _) = if wgs {
        geodetic_to_aer_scalar(lat2, lon2, h2, lat1, lon1, h1)
    } else {
        geodetic_to_aer_ellipsoid_scalar(lat2, lon2, h2, lat1, lon1, h1, ell.rhumb_params())
    };
    let (g_azi1, g_azi2, ground_dist_m) = ell.geodesic_inverse(lat1, lon1, lat2, lon2);
    let h_azi1 = if azi_deg.is_finite() { azi_deg } else { g_azi1 };
    let h_azi2 = if g_azi2.is_finite() {
        (g_azi2 + 180.0) % 360.0
    } else {
        0.0
    };
    let (h1_slant, h1_ground, h1_dip) = if h1 >= 0.0 {
        if wgs {
            geodetic_horizon_scalar(lat1, lon1, h1, h_azi1)
        } else {
            geodetic_horizon_ellipsoid_scalar(
                lat1,
                lon1,
                h1,
                h_azi1,
                ell.rhumb_params(),
                ell.geodesic_params(),
            )
        }
    } else {
        (0.0, 0.0, 0.0)
    };
    let (_, h2_ground, _) = if h2 >= 0.0 {
        if wgs {
            geodetic_horizon_scalar(lat2, lon2, h2, h_azi2)
        } else {
            geodetic_horizon_ellipsoid_scalar(
                lat2,
                lon2,
                h2,
                h_azi2,
                ell.rhumb_params(),
                ell.geodesic_params(),
            )
        }
    } else {
        (0.0, 0.0, 0.0)
    };

    // Pierce point on ellipsoid when occluded; otherwise observer horizon point along target azimuth.
    let (p_lat, p_lon, p_slant) = if !visible && azi_deg.is_finite() && elev_deg.is_finite() {
        let (rlat, rlon, rdist) = if wgs {
            ray_ellipsoid_intersect_scalar(lat1, lon1, h1, azi_deg, elev_deg)
        } else {
            ray_ellipsoid_intersect_ellipsoid_scalar(
                lat1,
                lon1,
                h1,
                azi_deg,
                elev_deg,
                ell.rhumb_params(),
            )
        };
        if rlat.is_finite() && rlon.is_finite() && rdist.is_finite() {
            (rlat, rlon, rdist)
        } else {
            let (hla, hlo, _) = ell.geodesic_direct(lat1, lon1, g_azi1, h1_ground);
            (hla, hlo, h1_slant)
        }
    } else if h1_ground.is_finite() && h1_ground > 0.0 && g_azi1.is_finite() {
        let (hla, hlo, _) = ell.geodesic_direct(lat1, lon1, g_azi1, h1_ground);
        (hla, hlo, h1_slant)
    } else {
        (lat1, lon1, 0.0)
    };

    write_buf(0, if visible { 1.0 } else { 0.0 });
    write_buf(1, clearance_m);
    write_buf(2, slant_range_m);
    write_buf(3, azi_deg);
    write_buf(4, elev_deg);
    write_buf(5, ground_dist_m);
    write_buf(6, h1_slant);
    write_buf(7, h1_ground);
    write_buf(8, h1_dip);
    write_buf(9, h2_ground);
    write_buf(10, g_azi1);
    write_buf(11, p_lat);
    write_buf(12, p_lon);
    write_buf(13, p_slant);
    1
}

/// Sample the exact closed ellipsoidal geometric horizon contour around observer `(lat, lon, h)`
/// at `n` azimuths around `0..360°`. Writes `n + 1` closed `[lat, lon]` pairs into `buf`.
/// Returns the number of points written (`0` if `h <= 0` or invalid).
#[unsafe(no_mangle)]
pub extern "C" fn dromic_horizon_ring(a: f64, f: f64, lat: f64, lon: f64, h: f64, n: i32) -> i32 {
    if !(lat.abs() <= 90.0 && lon.is_finite() && h.is_finite() && h > 0.0) {
        return 0;
    }
    let Some(ell) = make_ellipsoid(a, f) else {
        return 0;
    };
    let wgs = is_wgs84(a, f);
    let steps = (n.max(16) as usize).min(360);
    let inv = 360.0 / (steps as f64);
    for i in 0..=steps {
        let azi = if i == steps { 0.0 } else { (i as f64) * inv };
        let (_, ground_m, _) = if wgs {
            geodetic_horizon_scalar(lat, lon, h, azi)
        } else {
            geodetic_horizon_ellipsoid_scalar(
                lat,
                lon,
                h,
                azi,
                ell.rhumb_params(),
                ell.geodesic_params(),
            )
        };
        if !ground_m.is_finite() {
            return 0;
        }
        let (h_lat, h_lon, _) = ell.geodesic_direct(lat, lon, azi, ground_m);
        write_buf(2 * i, h_lat);
        write_buf(2 * i + 1, h_lon);
    }
    (steps + 1) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_buf(n: usize) -> Vec<f64> {
        let ptr = dromic_buf_ptr();
        // SAFETY: tests run with `--test-threads=1` or disjointly; `n <= BUF_LEN`.
        unsafe { core::slice::from_raw_parts(ptr, n).to_vec() }
    }

    #[test]
    fn wasm_exports_cover_segments_closest_and_within() {
        let n = dromic_geodesic_rhumb_segment_intersections(
            WGS84_A, WGS84_F, -45.0, -70.0, 45.0, 70.0, -50.0, -70.0, 50.0, 70.0,
        );
        assert_eq!(n, 3);
        let out = read_buf(15);
        assert!(out[5].abs() < 1e-12 && out[6].abs() < 1e-12); // middle crossing at (0, 0)
        for i in 0..3 {
            assert!(out[5 * i + 4] < 1e-7, "gap {} too large", out[5 * i + 4]);
        }

        let found =
            dromic_geodesic_rhumb_intersect(WGS84_A, WGS84_F, 0.0, 0.0, 70.0, 25.0, 0.0, 90.001);
        assert_eq!(found, 1);
        let closest = read_buf(5);
        assert!((closest[0] - 20.0566).abs() < 1e-3);
        // 847-wrap spiral (s_rhumb ~ 3.14e10 m): true orthogonal curve gap stays sub-15 nm.
        assert!(closest[4] < 1.5e-8, "spiral gap {} too large", closest[4]);

        // Multi-wrap within-range enumeration (12 crossings across ~13 wraps, s_rhumb up to 471 Mm).
        let mw = dromic_geodesic_rhumb_intersections_within(
            WGS84_A,
            WGS84_F,
            -2.2,
            40.7,
            70.0,
            24.2,
            0.0,
            90.33,
            0.0,
            40_000_000.0,
            12,
        );
        assert_eq!(mw, 12);
        let mw_out = read_buf(12 * 5);
        for i in 0..12 {
            assert!(
                mw_out[5 * i + 4] < 1.5e-8,
                "multi-wrap hit #{} gap {} too large",
                i + 1,
                mw_out[5 * i + 4]
            );
        }

        let w = dromic_geodesic_rhumb_intersections_within(
            WGS84_A,
            WGS84_F,
            0.0,
            0.0,
            45.0,
            10.0,
            0.0,
            90.0,
            0.0,
            45_000_000.0,
            16,
        );
        assert_eq!(w, 3);

        let pts = dromic_sample_geodesic(WGS84_A, WGS84_F, 0.0, 0.0, 45.0, 0.0, 1_000_000.0, 32);
        assert_eq!(pts, 32);
        let g = read_buf(64);
        assert!((g[0] - 0.0).abs() < 1e-12 && g[62] > 5.0);

        // Two-geodesic v1.2.0 exports: closest, segment, and search-free within
        let g_ok = dromic_geodesic_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
        assert_eq!(g_ok, 1);
        let g_hit = read_buf(5);
        assert!((g_hit[1] - 1.0).abs() < 1e-6 && g_hit[4] < 1.5e-8);

        let gs_ok = dromic_geodesic_segment_intersect(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0);
        assert_eq!(gs_ok, 1);
        let gs_hit = read_buf(5);
        assert!(gs_hit[0].abs() < 1e-12 && gs_hit[1].abs() < 1e-12 && gs_hit[4] < 1.5e-8);

        let gw = dromic_geodesic_intersections_within(
            0.0, 0.0, 45.0, 0.0, 2.0, 315.0, 0.0, 6e7, 0.0, 6e7, 8e7, 16,
        );
        assert_eq!(gw, 4);
        let gw_out = read_buf(20);
        for i in 0..4 {
            assert!(
                gw_out[5 * i + 4] < 1.5e-8,
                "geodesic within hit #{} gap {} too large",
                i + 1,
                gw_out[5 * i + 4]
            );
        }

        // Karney conjecture demo: holds on WGS84, Sphere, and sharp bound b/a = 2.0;
        // breaks on prolate b/a = 2.5 (f = -1.5) matching paper/two_geodesics.tex!
        for ba in [1.0 - WGS84_F, 1.0, 1.5, 2.0] {
            assert_eq!(dromic_karney_demo(ba, 15.0, 0.0, 120.0, -70.0, 0.9955), 1);
            let k = read_buf(23);
            assert!(
                k[10] > k[9],
                "conjecture should hold at b/a={ba}: cost_q={} cost_r={}",
                k[9],
                k[10]
            );
        }
        assert_eq!(dromic_karney_demo(2.5, 15.0, 0.0, 120.0, -70.0, 0.9955), 1);
        let k = read_buf(23);
        assert!((k[0] - 1.09).abs() < 0.02, "R lat {}", k[0]);
        assert!((k[1] - 96.64).abs() < 0.02, "R lon {}", k[1]);
        assert!((k[9] - 3.275).abs() < 0.005, "cost Q {}", k[9]);
        assert!((k[10] - 3.135).abs() < 0.005, "cost R {}", k[10]);
        assert!(
            k[10] < k[9],
            "counterexample at b/a=2.5 must have cost_r < cost_q"
        );

        let apts = dromic_sample_arbitrary_geodesic(-1.5, 15.0, 0.0, 120.0, 0.0, k[19], 32);
        assert_eq!(apts, 32);

        // Closest Point of Approach (CPA) v1.3.0 export
        assert_eq!(
            dromic_cpa_demo(
                40.7, -74.0, 58.0, 250.0, 51.5, -0.1, 278.0, 240.0, 25200.0, 7200.0, 0
            ),
            1
        );
        let cpa = read_buf(13);
        assert!((cpa[0] - 11512.286).abs() < 0.05, "t_cpa {}", cpa[0]);
        assert!((cpa[1] - 155001.53).abs() < 1.0, "dist_cpa {}", cpa[1]);
        assert!(
            cpa[10] > cpa[1],
            "dist_now should exceed dist_cpa before CPA"
        );
        assert!(
            cpa[11] < 0.0,
            "should be closing before CPA, got {}",
            cpa[11]
        );

        // 3D Horizon & Line-of-Sight v1.3.0 exports (occluded at 200 km, visible at 420 km)
        assert_eq!(
            dromic_los_demo(
                WGS84_A, WGS84_F, 40.7, -74.0, 200_000.0, 18.5, -66.1, 10_000.0
            ),
            1
        );
        let los_occ = read_buf(14);
        assert_eq!(los_occ[0], 0.0, "200 km should be occluded");
        assert!(los_occ[1] < -40_000.0, "clearance {}", los_occ[1]);
        assert!(los_occ[13] < los_occ[2], "pierce range < slant range");

        assert_eq!(
            dromic_los_demo(
                WGS84_A, WGS84_F, 40.7, -74.0, 420_000.0, 18.5, -66.1, 10_000.0
            ),
            1
        );
        let los_vis = read_buf(14);
        assert_eq!(los_vis[0], 1.0, "420 km ISS altitude should be visible");
        assert!(los_vis[1] > 1_400.0, "clearance {}", los_vis[1]);
        assert!(los_vis[4] > los_vis[8], "elev > horizon dip when visible");

        let ring_n = dromic_horizon_ring(WGS84_A, WGS84_F, 40.7, -74.0, 420_000.0, 72);
        assert_eq!(ring_n, 73);
        let ring = read_buf(146);
        assert!((ring[0] - ring[144]).abs() < 1e-12 && (ring[1] - ring[145]).abs() < 1e-12);
    }
}
