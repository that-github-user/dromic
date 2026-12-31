//! Minimal zero-dependency WebAssembly bridge over `dromic-core` for the interactive
//! GitHub Pages explorer (`docs/explorer.md`).
//!
//! Compiles with `#![no_std]` + `libm` on `wasm32-unknown-unknown` (no `wasm-bindgen`,
//! no allocator, no external runtime dependencies). Results are written into a fixed
//! static `f64` scratch buffer exposed via [`dromic_buf_ptr`] so JavaScript reads them
//! directly as a `Float64Array` view over WebAssembly linear memory.

#![cfg_attr(target_arch = "wasm32", no_std)]

use core::cell::UnsafeCell;

use dromic_core::constants::{WGS84_A, WGS84_F};
use dromic_core::ellipsoid::Ellipsoid;
use dromic_core::geodesic::line::GeodLineState;
use dromic_core::geometry::{
    GeodRhumbHit, geodesic_rhumb_intersect_ellipsoid_scalar,
    geodesic_rhumb_intersect_next_ellipsoid_scalar, geodesic_rhumb_intersect_next_scalar,
    geodesic_rhumb_intersect_scalar, geodesic_rhumb_intersections_within_ellipsoid_into,
    geodesic_rhumb_intersections_within_into,
    geodesic_rhumb_segment_intersections_ellipsoid_scalar,
    geodesic_rhumb_segment_intersections_scalar,
};
use dromic_core::math::sincosd;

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
    }
}
