//! Karney (2013) geodesic polygon area and perimeter (`GeodPolygonArea`).
//!
//! Upstream provenance and license:
//! - Ported from GeographicLib v2.4 `src/PolygonArea.cpp` / `src/geodesic.c` (MIT License,
//!   Copyright (c) 2008-2024 Charles Karney).
//! - Edges come from `geodesic::inverse_samples` for `0 < f <= 1/290`, WGS84 included, and from
//!   Karney's method for all other flattenings.
//! - Uses 106-bit Dekker/Shewchuk compensated accumulation (`Accumulator`) for both signed
//!   area and perimeter, plus Karney's prime-meridian crossing parity (`transit`) for
//!   pole-enclosing and antimeridian-spanning polygons.
//! - Matches `pyproj.Geod.polygon_area_perimeter` conventions: counter-clockwise positive
//!   area reduced into `(-area0/2, area0/2]`, `M <= 1 -> (0.0, 0.0)`, invalid vertex -> `(NaN, NaN)`.
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible.

use crate::geodesic::inverse_samples::{
    Buffers, FEW, InverseSeries, Pairs, Point, Results, solve, solve_few,
};
use crate::geodesic::scalar::{
    GeodesicEllipsoid, OUT_AREA, OUT_DISTANCE, WGS84_GEOD, ang_diff_geod, ang_normalize,
    gen_inverse_ellipsoid, geodesic_distance_ellipsoid_scalar,
};
use crate::geodesic::simd::{
    ELL_CUSTOM, ELL_EARTH, ELL_SPHERE, GeodSimdParams, MODE_DIST, MODE_DIST_AREA,
    inverse_precomp_pair_lanes_simd, wrap180_fast_simd,
};
use crate::math::{canon_zero, two_sum};
use crate::pool::{ExecOpts, run_with_opts};
use crate::simd::math::{norm2_simd, sincosd_lat_simd};
use crate::simd::{SimdF64, SimdKernel, dispatch};

/// Fixed L1-resident block size (multiple of 8) for deterministic `0-ULP` `1T == MT` polygon
/// area/perimeter accumulation.
const PATH_BLOCK: usize = 2048;

/// L1-hot sub-block size (multiple of 8) for single-pass per-vertex SIMD precomputation.
const SUB_BLOCK: usize = 256;

/// Default execution policy for slice-based polygon evaluation: strictly inline serial for
/// single-block polygons (`<= PATH_BLOCK` edges) and Rayon across blocks beyond that.
const DEFAULT_POLY_OPTS: ExecOpts = ExecOpts {
    parallel: true,
    parallel_threshold: PATH_BLOCK + 1,
    threads: None,
};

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

    /// Merge another compensated accumulator into `self` with full 106-bit compensation.
    #[inline]
    pub fn add_acc(&mut self, other: Self) {
        self.add(other.s0);
        self.add(other.s1);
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

/// Partial compensated result produced by a single fixed-size polygon block.
#[derive(Copy, Clone, Debug)]
struct GeodPolyBlockResult {
    perim: Accumulator,
    area: Accumulator,
    crossings: i64,
    invalid: bool,
}

#[inline(always)]
fn all_lanes_mask<S: SimdF64>() -> u32 {
    if S::LANES >= 32 {
        u32::MAX
    } else {
        (1u32 << S::LANES) - 1
    }
}

/// Edges between consecutive vertices for `geodesic::inverse_samples`.
struct Edges<'a> {
    lat: &'a [f64],
    lon: &'a [f64],
    /// `s`, `c` and `excess` of a [`Point`]
    s: &'a [f64],
    c: &'a [f64],
    excess: &'a [f64],
}

impl Edges<'_> {
    #[inline(always)]
    fn vertices<S: SimdF64>(&self, at: usize) -> Point<S> {
        Point {
            lat: S::load_unaligned(&self.lat[at..]),
            lon: S::load_unaligned(&self.lon[at..]),
            s: S::load_unaligned(&self.s[at..]),
            c: S::load_unaligned(&self.c[at..]),
            excess: S::load_unaligned(&self.excess[at..]),
        }
    }
}

impl Pairs for Edges<'_> {
    #[inline(always)]
    fn get(&self, at: usize) -> [f64; 4] {
        [
            self.lat[at],
            self.lon[at],
            self.lat[at + 1],
            self.lon[at + 1],
        ]
    }

    #[inline(always)]
    fn load<S: SimdF64>(&self, at: usize, _: &InverseSeries) -> [Point<S>; 2] {
        [self.vertices(at), self.vertices(at + 1)]
    }
}

/// Evaluate edges `lo..hi` of a geodesic polygon or polyline using single-pass SIMD vertex
/// precomputation and uniform `[f64; 8]` padded SIMD tail (`0-ULP` cross-ISA deterministic).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_geod_poly_block_simd<S: SimdF64, const ELL_KIND: u8, const POLYLINE: bool>(
    lats: &[f64],
    lons: &[f64],
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    lo: usize,
    hi: usize,
) -> GeodPolyBlockResult {
    let m = lats.len();
    let lanes = S::LANES;
    let all_bits = all_lanes_mask::<S>();
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let f1_v = S::splat(params.f1);
    let ep2_v = S::splat(params.ep2);

    let mut perim_acc = Accumulator::new();
    let mut area_acc = Accumulator::new();
    let mut crossings: i64 = 0;

    // L1-resident per-sub-block vertex buffers (257 vertices padded to 264 = 33 * 8).
    let mut v_lat = [10.0_f64; SUB_BLOCK + 8];
    let mut v_lon = [0.0_f64; SUB_BLOCK + 8];
    let mut v_lon_w = [0.0_f64; SUB_BLOCK + 8];
    let mut v_sbet = [0.0_f64; SUB_BLOCK + 8];
    let mut v_cbet = [1.0_f64; SUB_BLOCK + 8];
    let mut v_dn = [1.0_f64; SUB_BLOCK + 8];
    let mut v_fast = [0.0_f64; SUB_BLOCK + 8];
    let mut edge_s12 = [0.0_f64; SUB_BLOCK];
    let mut edge_area = [0.0_f64; SUB_BLOCK];
    let mut buffers = None;

    let mask_scalar = if POLYLINE {
        OUT_DISTANCE
    } else {
        OUT_DISTANCE | OUT_AREA
    };

    let mut sub_lo = lo;
    while sub_lo < hi {
        let sub_hi = (sub_lo + SUB_BLOCK).min(hi);
        let k = sub_hi - sub_lo;
        let nv = k + 1;

        // Gather `nv` vertices once for this sub-block and validate domain.
        for t in 0..nv {
            let idx = sub_lo + t;
            let src_idx = if idx < m { idx } else { 0 };
            let la = lats[src_idx];
            let lo_v = lons[src_idx];
            if !(la.abs() <= 90.0 && lo_v.is_finite()) {
                return GeodPolyBlockResult {
                    perim: Accumulator::new(),
                    area: Accumulator::new(),
                    crossings: 0,
                    invalid: true,
                };
            }
            v_lat[t] = la;
            v_lon[t] = lo_v;
            v_fast[t] = if la.abs() <= 89.5 && lo_v.abs() <= 360.0 {
                1.0
            } else {
                0.0
            };
        }
        let nv_pad = nv.div_ceil(8) * 8;
        for t in nv..nv_pad {
            v_lat[t] = 10.0;
            v_lon[t] = 0.0;
            v_fast[t] = 0.0;
        }

        if ELL_KIND == ELL_EARTH
            && let Some(series) = &ell.inverse
        {
            let mut vt = 0;
            while vt < nv_pad {
                let point = Point::new(
                    S::load_unaligned(&v_lat[vt..]),
                    S::load_unaligned(&v_lon[vt..]),
                    series,
                );
                point.s.store_unaligned(&mut v_sbet[vt..]);
                point.c.store_unaligned(&mut v_cbet[vt..]);
                point.excess.store_unaligned(&mut v_dn[vt..]);
                vt += lanes;
            }
            let edges = Edges {
                lat: &v_lat,
                lon: &v_lon,
                s: &v_sbet,
                c: &v_cbet,
                excess: &v_dn,
            };
            let mut out = Results::with_area(&mut edge_s12, &mut edge_area);
            if hi - lo > FEW && buffers.is_none() {
                buffers = Some(Buffers::<S>::new());
            }
            match (&mut buffers, POLYLINE) {
                (Some(w), true) => solve::<S, _, MODE_DIST>(&edges, k, ell, series, &mut out, w),
                (Some(w), false) => {
                    solve::<S, _, MODE_DIST_AREA>(&edges, k, ell, series, &mut out, w);
                }
                (None, true) => solve_few::<_, MODE_DIST>(&edges, k, ell, series, &mut out),
                (None, false) => solve_few::<_, MODE_DIST_AREA>(&edges, k, ell, series, &mut out),
            }
        } else {
            // Single-pass SIMD precomputation of `(lon_w, sbet, cbet, dn)` for all `nv` vertices.
            let mut vt = 0;
            while vt < nv_pad {
                let la_v = S::load_unaligned(&v_lat[vt..]);
                let lo_v = S::load_unaligned(&v_lon[vt..]);
                let f_mask = S::load_unaligned(&v_fast[vt..]).cmp_ne(zero);
                let la_s = S::select(f_mask, la_v, S::splat(10.0));
                let lo_s = S::select(f_mask, lo_v, zero);
                let lw = wrap180_fast_simd(lo_s);
                let (sp, cp) = sincosd_lat_simd(la_s);
                let (sb, cb, dn) = if ELL_KIND == ELL_SPHERE {
                    (sp, cp, one)
                } else {
                    let (sb_v, cb_v) = norm2_simd(sp.mul(f1_v), cp);
                    let dn_v = sb_v.mul(sb_v).fma(ep2_v, one).sqrt();
                    (sb_v, cb_v, dn_v)
                };
                lw.store_unaligned(&mut v_lon_w[vt..]);
                sb.store_unaligned(&mut v_sbet[vt..]);
                cb.store_unaligned(&mut v_cbet[vt..]);
                dn.store_unaligned(&mut v_dn[vt..]);
                vt += lanes;
            }

            // Main aligned-8 SIMD edge loop (`0..vec_end`).
            let vec_end = (k / 8) * 8;
            let mut off = 0;
            while off < vec_end {
                let la1 = S::load_unaligned(&v_lat[off..]);
                let lw1 = S::load_unaligned(&v_lon_w[off..]);
                let sb1 = S::load_unaligned(&v_sbet[off..]);
                let cb1 = S::load_unaligned(&v_cbet[off..]);
                let dn1 = S::load_unaligned(&v_dn[off..]);
                let la2 = S::load_unaligned(&v_lat[off + 1..]);
                let lw2 = S::load_unaligned(&v_lon_w[off + 1..]);
                let sb2 = S::load_unaligned(&v_sbet[off + 1..]);
                let cb2 = S::load_unaligned(&v_cbet[off + 1..]);
                let dn2 = S::load_unaligned(&v_dn[off + 1..]);
                let ef = S::load_unaligned(&v_fast[off..])
                    .mul(S::load_unaligned(&v_fast[off + 1..]))
                    .cmp_ne(zero);

                let (area_v, _, s12_v, ok) = if POLYLINE {
                    inverse_precomp_pair_lanes_simd::<S, ELL_KIND, MODE_DIST>(
                        la1, lw1, sb1, cb1, dn1, la2, lw2, sb2, cb2, dn2, ef, params,
                    )
                } else {
                    inverse_precomp_pair_lanes_simd::<S, ELL_KIND, MODE_DIST_AREA>(
                        la1, lw1, sb1, cb1, dn1, la2, lw2, sb2, cb2, dn2, ef, params,
                    )
                };

                let bits = S::bitmask(ok);
                if bits == all_bits {
                    s12_v.store_unaligned(&mut edge_s12[off..]);
                    if !POLYLINE {
                        area_v.store_unaligned(&mut edge_area[off..]);
                    }
                } else {
                    if bits != 0 {
                        s12_v.store_unaligned(&mut edge_s12[off..]);
                        if !POLYLINE {
                            area_v.store_unaligned(&mut edge_area[off..]);
                        }
                    }
                    let mut miss = (!bits) & all_bits;
                    while miss != 0 {
                        let lane = miss.trailing_zeros() as usize;
                        miss &= miss - 1;
                        let idx = off + lane;
                        let inv = gen_inverse_ellipsoid(
                            ell,
                            v_lat[idx],
                            ang_normalize(v_lon[idx]),
                            v_lat[idx + 1],
                            ang_normalize(v_lon[idx + 1]),
                            mask_scalar,
                        );
                        edge_s12[idx] = inv.s12;
                        if !POLYLINE {
                            edge_area[idx] = inv.big_s12;
                        }
                    }
                }
                off += lanes;
            }

            // Uniform `[f64; 8]` stack-padded SIMD tail for `vec_end..k` (`0-ULP` cross-ISA).
            let rem = k - vec_end;
            if rem > 0 {
                let mut b_la1 = [v_lat[vec_end]; 8];
                let mut b_lw1 = [v_lon_w[vec_end]; 8];
                let mut b_sb1 = [v_sbet[vec_end]; 8];
                let mut b_cb1 = [v_cbet[vec_end]; 8];
                let mut b_dn1 = [v_dn[vec_end]; 8];
                let mut b_la2 = [v_lat[vec_end + 1]; 8];
                let mut b_lw2 = [v_lon_w[vec_end + 1]; 8];
                let mut b_sb2 = [v_sbet[vec_end + 1]; 8];
                let mut b_cb2 = [v_cbet[vec_end + 1]; 8];
                let mut b_dn2 = [v_dn[vec_end + 1]; 8];
                let mut b_ef = [v_fast[vec_end] * v_fast[vec_end + 1]; 8];
                for j in 1..rem {
                    let idx = vec_end + j;
                    b_la1[j] = v_lat[idx];
                    b_lw1[j] = v_lon_w[idx];
                    b_sb1[j] = v_sbet[idx];
                    b_cb1[j] = v_cbet[idx];
                    b_dn1[j] = v_dn[idx];
                    b_la2[j] = v_lat[idx + 1];
                    b_lw2[j] = v_lon_w[idx + 1];
                    b_sb2[j] = v_sbet[idx + 1];
                    b_cb2[j] = v_cbet[idx + 1];
                    b_dn2[j] = v_dn[idx + 1];
                    b_ef[j] = v_fast[idx] * v_fast[idx + 1];
                }
                let mut t_s12 = [0.0_f64; 8];
                let mut t_area = [0.0_f64; 8];
                let mut t_ok = [false; 8];
                let mut t_off = 0;
                while t_off < 8 {
                    let la1 = S::load_unaligned(&b_la1[t_off..]);
                    let lw1 = S::load_unaligned(&b_lw1[t_off..]);
                    let sb1 = S::load_unaligned(&b_sb1[t_off..]);
                    let cb1 = S::load_unaligned(&b_cb1[t_off..]);
                    let dn1 = S::load_unaligned(&b_dn1[t_off..]);
                    let la2 = S::load_unaligned(&b_la2[t_off..]);
                    let lw2 = S::load_unaligned(&b_lw2[t_off..]);
                    let sb2 = S::load_unaligned(&b_sb2[t_off..]);
                    let cb2 = S::load_unaligned(&b_cb2[t_off..]);
                    let dn2 = S::load_unaligned(&b_dn2[t_off..]);
                    let ef = S::load_unaligned(&b_ef[t_off..]).cmp_ne(zero);

                    let (area_v, _, s12_v, ok) = if POLYLINE {
                        inverse_precomp_pair_lanes_simd::<S, ELL_KIND, MODE_DIST>(
                            la1, lw1, sb1, cb1, dn1, la2, lw2, sb2, cb2, dn2, ef, params,
                        )
                    } else {
                        inverse_precomp_pair_lanes_simd::<S, ELL_KIND, MODE_DIST_AREA>(
                            la1, lw1, sb1, cb1, dn1, la2, lw2, sb2, cb2, dn2, ef, params,
                        )
                    };
                    s12_v.store_unaligned(&mut t_s12[t_off..]);
                    if !POLYLINE {
                        area_v.store_unaligned(&mut t_area[t_off..]);
                    }
                    let bits = S::bitmask(ok);
                    for lane in 0..lanes {
                        t_ok[t_off + lane] = (bits & (1u32 << lane)) != 0;
                    }
                    t_off += lanes;
                }
                for j in 0..rem {
                    let idx = vec_end + j;
                    if t_ok[j] {
                        edge_s12[idx] = t_s12[j];
                        if !POLYLINE {
                            edge_area[idx] = t_area[j];
                        }
                    } else {
                        let inv = gen_inverse_ellipsoid(
                            ell,
                            v_lat[idx],
                            ang_normalize(v_lon[idx]),
                            v_lat[idx + 1],
                            ang_normalize(v_lon[idx + 1]),
                            mask_scalar,
                        );
                        edge_s12[idx] = inv.s12;
                        if !POLYLINE {
                            edge_area[idx] = inv.big_s12;
                        }
                    }
                }
            }
        }

        // Fixed-order 106-bit Dekker accumulation and prime-meridian crossing parity.
        for j in 0..k {
            perim_acc.add(edge_s12[j]);
            if !POLYLINE {
                area_acc.add(edge_area[j]);
                crossings += transit(v_lon[j], v_lon[j + 1]);
            }
        }

        sub_lo = sub_hi;
    }

    GeodPolyBlockResult {
        perim: perim_acc,
        area: area_acc,
        crossings,
        invalid: false,
    }
}

struct GeodPolyBlockKernel<'a, const ELL_KIND: u8, const POLYLINE: bool> {
    lats: &'a [f64],
    lons: &'a [f64],
    ell: &'a GeodesicEllipsoid,
    params: &'a GeodSimdParams,
    lo: usize,
    hi: usize,
}

impl<const ELL_KIND: u8, const POLYLINE: bool> SimdKernel
    for GeodPolyBlockKernel<'_, ELL_KIND, POLYLINE>
{
    type Output = GeodPolyBlockResult;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> GeodPolyBlockResult {
        eval_geod_poly_block_simd::<S, ELL_KIND, POLYLINE>(
            self.lats,
            self.lons,
            self.ell,
            self.params,
            self.lo,
            self.hi,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dispatch_geod_poly_block(
    lats: &[f64],
    lons: &[f64],
    ell: &GeodesicEllipsoid,
    params: &GeodSimdParams,
    ell_kind: u8,
    polyline: bool,
    lo: usize,
    hi: usize,
) -> GeodPolyBlockResult {
    match (ell_kind, polyline) {
        (ELL_EARTH, false) => dispatch(GeodPolyBlockKernel::<ELL_EARTH, false> {
            lats,
            lons,
            ell,
            params,
            lo,
            hi,
        }),
        (ELL_EARTH, true) => dispatch(GeodPolyBlockKernel::<ELL_EARTH, true> {
            lats,
            lons,
            ell,
            params,
            lo,
            hi,
        }),
        (ELL_SPHERE, false) => dispatch(GeodPolyBlockKernel::<ELL_SPHERE, false> {
            lats,
            lons,
            ell,
            params,
            lo,
            hi,
        }),
        (ELL_SPHERE, true) => dispatch(GeodPolyBlockKernel::<ELL_SPHERE, true> {
            lats,
            lons,
            ell,
            params,
            lo,
            hi,
        }),
        (_, false) => dispatch(GeodPolyBlockKernel::<ELL_CUSTOM, false> {
            lats,
            lons,
            ell,
            params,
            lo,
            hi,
        }),
        (_, true) => dispatch(GeodPolyBlockKernel::<ELL_CUSTOM, true> {
            lats,
            lons,
            ell,
            params,
            lo,
            hi,
        }),
    }
}

fn run_geod_polygon(
    lats: &[f64],
    lons: &[f64],
    ell: &GeodesicEllipsoid,
    is_wgs84: bool,
    polyline: bool,
    opts: ExecOpts,
) -> (f64, f64) {
    if lats.len() != lons.len() {
        return (f64::NAN, f64::NAN);
    }
    let m = lats.len();
    if m <= 1 {
        return (0.0, 0.0);
    }
    let n_edges = if polyline { m - 1 } else { m };
    // Exact scalar single-edge fast path (`N == 1` invariant).
    if n_edges == 1 {
        let (la0, lo0, la1, lo1) = (lats[0], lons[0], lats[1], lons[1]);
        if !(la0.abs() <= 90.0 && lo0.is_finite() && la1.abs() <= 90.0 && lo1.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        let s12 = geodesic_distance_ellipsoid_scalar(la0, lo0, la1, lo1, ell);
        return (0.0, canon_zero(s12));
    }

    let ell_kind = if ell.inverse.is_some() {
        ELL_EARTH
    } else if ell.is_sphere {
        ELL_SPHERE
    } else {
        ELL_CUSTOM
    };
    let params = if is_wgs84 {
        GeodSimdParams::WGS84
    } else {
        GeodSimdParams::from_geod(ell)
    };
    let n_blocks = n_edges.div_ceil(PATH_BLOCK);

    let merged = run_with_opts(n_edges, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par && n_blocks > 1 {
            use rayon::prelude::*;
            let partials: std::vec::Vec<GeodPolyBlockResult> = (0..n_blocks)
                .into_par_iter()
                .map(|b| {
                    let lo = b * PATH_BLOCK;
                    let hi = (lo + PATH_BLOCK).min(n_edges);
                    dispatch_geod_poly_block(lats, lons, ell, &params, ell_kind, polyline, lo, hi)
                })
                .collect();
            let mut perim = Accumulator::new();
            let mut area = Accumulator::new();
            let mut crossings: i64 = 0;
            for part in partials {
                if part.invalid {
                    return GeodPolyBlockResult {
                        perim: Accumulator::new(),
                        area: Accumulator::new(),
                        crossings: 0,
                        invalid: true,
                    };
                }
                perim.add_acc(part.perim);
                area.add_acc(part.area);
                crossings += part.crossings;
            }
            return GeodPolyBlockResult {
                perim,
                area,
                crossings,
                invalid: false,
            };
        }
        let _ = is_par;
        let mut perim = Accumulator::new();
        let mut area = Accumulator::new();
        let mut crossings: i64 = 0;
        for b in 0..n_blocks {
            let lo = b * PATH_BLOCK;
            let hi = (lo + PATH_BLOCK).min(n_edges);
            let part =
                dispatch_geod_poly_block(lats, lons, ell, &params, ell_kind, polyline, lo, hi);
            if part.invalid {
                return GeodPolyBlockResult {
                    perim: Accumulator::new(),
                    area: Accumulator::new(),
                    crossings: 0,
                    invalid: true,
                };
            }
            perim.add_acc(part.perim);
            area.add_acc(part.area);
            crossings += part.crossings;
        }
        GeodPolyBlockResult {
            perim,
            area,
            crossings,
            invalid: false,
        }
    });

    if merged.invalid {
        return (f64::NAN, f64::NAN);
    }
    let perim = canon_zero(merged.perim.sum());
    if polyline || m < 3 {
        return (0.0, perim);
    }

    let area0 = ell.total_area();
    let mut tempsum = merged.area;
    tempsum.rem(area0);
    if (merged.crossings & 1) != 0 {
        tempsum.add((if tempsum.sum() < 0.0 { 1.0 } else { -1.0 }) * 0.5 * area0);
    }
    tempsum.negate();
    if tempsum.sum() > 0.5 * area0 {
        tempsum.add(-area0);
    } else if tempsum.sum() <= -0.5 * area0 {
        tempsum.add(area0);
    }

    (canon_zero(tempsum.sum()), perim)
}

/// Compute WGS84 geodesic polygon `(area_m2, perimeter_m)` (or `(0.0, length_m)` when `polyline == true`).
///
/// Counter-clockwise vertex order produces positive area in `(-area0/2, area0/2]`, matching
/// `pyproj.Geod.polygon_area_perimeter`. `M <= 1` returns `(0.0, 0.0)`; mismatched slice lengths
/// or any domain-invalid vertex return `(NaN, NaN)`.
///
/// Uses fixed-block (`PATH_BLOCK = 2048`) deterministic SIMD + Rayon evaluation with 106-bit
/// compensated block merges (`0-ULP` `1T == MT` and cross-ISA identical).
#[inline]
pub fn geodesic_polygon_area_perimeter(lats: &[f64], lons: &[f64], polyline: bool) -> (f64, f64) {
    run_geod_polygon(lats, lons, &WGS84_GEOD, true, polyline, DEFAULT_POLY_OPTS)
}

/// Compute WGS84 geodesic polygon `(area_m2, perimeter_m)` with explicit [`ExecOpts`].
#[inline]
pub fn geodesic_polygon_area_perimeter_with_opts(
    lats: &[f64],
    lons: &[f64],
    polyline: bool,
    opts: ExecOpts,
) -> (f64, f64) {
    run_geod_polygon(lats, lons, &WGS84_GEOD, true, polyline, opts)
}

/// Compute geodesic polygon `(area_m2, perimeter_m)` on an arbitrary [`GeodesicEllipsoid`].
#[inline]
pub fn geodesic_polygon_area_perimeter_ellipsoid(
    lats: &[f64],
    lons: &[f64],
    ell: &GeodesicEllipsoid,
    polyline: bool,
) -> (f64, f64) {
    run_geod_polygon(lats, lons, ell, false, polyline, DEFAULT_POLY_OPTS)
}

/// Compute geodesic polygon `(area_m2, perimeter_m)` on an arbitrary [`GeodesicEllipsoid`] with
/// explicit [`ExecOpts`].
#[inline]
pub fn geodesic_polygon_area_perimeter_ellipsoid_with_opts(
    lats: &[f64],
    lons: &[f64],
    ell: &GeodesicEllipsoid,
    polyline: bool,
    opts: ExecOpts,
) -> (f64, f64) {
    run_geod_polygon(lats, lons, ell, false, polyline, opts)
}

#[cfg(test)]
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

    #[test]
    fn geodesic_polygon_1t_mt_and_cross_isa_zero_ulp() {
        use crate::simd::{CpuIsa, dispatch_isa, host_supports};
        #[cfg(not(feature = "std"))]
        use std::vec::Vec;

        // Build a 5,005-vertex wavy polygon spanning 3 fixed blocks (2048 + 2048 + 909)
        let m = 5_005usize;
        let mut lats = Vec::with_capacity(m);
        let mut lons = Vec::with_capacity(m);
        for i in 0..m {
            let th = (i as f64) * (2.0 * core::f64::consts::PI / m as f64);
            let (st, ct) = (
                crate::geodesic::scalar::f_sin(th),
                crate::geodesic::scalar::f_cos(th),
            );
            let (s7, c5) = (
                crate::geodesic::scalar::f_sin(7.0 * th),
                crate::geodesic::scalar::f_cos(5.0 * th),
            );
            lats.push(25.0 + 18.0 * st + 2.5 * s7);
            lons.push(15.0 + 25.0 * ct + 2.5 * c5);
        }

        let par_opts = ExecOpts {
            parallel: true,
            parallel_threshold: 1,
            threads: Some(4),
        };
        let (a_1t, p_1t) =
            geodesic_polygon_area_perimeter_with_opts(&lats, &lons, false, ExecOpts::SERIAL);
        let (a_mt, p_mt) = geodesic_polygon_area_perimeter_with_opts(&lats, &lons, false, par_opts);
        assert_eq!(a_1t.to_bits(), a_mt.to_bits(), "area 1T != MT");
        assert_eq!(p_1t.to_bits(), p_mt.to_bits(), "perim 1T != MT");

        // Compare against stateful scalar Karney oracle
        let mut oracle = GeodPolygonArea::new(&WGS84_GEOD, false);
        for i in 0..m {
            oracle.add_point(lats[i], lons[i]);
        }
        let (a_ref, p_ref) = oracle.compute(false, true);
        let area_err = (a_1t - a_ref).abs();
        let perim_err = (p_1t - p_ref).abs();
        assert!(
            area_err <= 1e-2 + 1e-11 * a_ref.abs(),
            "area err {area_err} vs ref {a_ref}"
        );
        assert!(perim_err <= 1e-4, "perim err {perim_err} vs ref {p_ref}");

        // Polyline 1T == MT
        let (pa_1t, pp_1t) =
            geodesic_polygon_area_perimeter_with_opts(&lats, &lons, true, ExecOpts::SERIAL);
        let (pa_mt, pp_mt) =
            geodesic_polygon_area_perimeter_with_opts(&lats, &lons, true, par_opts);
        assert_eq!(pa_1t.to_bits(), pa_mt.to_bits());
        assert_eq!(pp_1t.to_bits(), pp_mt.to_bits());

        // Cross-ISA 0-ULP determinism across sizes including tail lengths 3, 7, 8, 9, 257
        let params = GeodSimdParams::WGS84;
        for &n in &[3usize, 7, 8, 9, 15, 257] {
            let sub_la = &lats[..n];
            let sub_lo = &lons[..n];
            let ref_blk = dispatch_isa(
                CpuIsa::Scalar,
                GeodPolyBlockKernel::<ELL_EARTH, false> {
                    lats: sub_la,
                    lons: sub_lo,
                    ell: &WGS84_GEOD,
                    params: &params,
                    lo: 0,
                    hi: n,
                },
            );
            for isa in [CpuIsa::Neon, CpuIsa::Avx2Fma, CpuIsa::Avx512] {
                if !host_supports(isa) {
                    continue;
                }
                let got = dispatch_isa(
                    isa,
                    GeodPolyBlockKernel::<ELL_EARTH, false> {
                        lats: sub_la,
                        lons: sub_lo,
                        ell: &WGS84_GEOD,
                        params: &params,
                        lo: 0,
                        hi: n,
                    },
                );
                assert_eq!(
                    got.area.sum().to_bits(),
                    ref_blk.area.sum().to_bits(),
                    "ISA {:?} area mismatch at n={n}",
                    isa
                );
                assert_eq!(
                    got.perim.sum().to_bits(),
                    ref_blk.perim.sum().to_bits(),
                    "ISA {:?} perim mismatch at n={n}",
                    isa
                );
                assert_eq!(got.crossings, ref_blk.crossings);
            }
        }
    }
}
