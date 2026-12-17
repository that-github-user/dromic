//! SoA vertex-hoisted SIMD matrix & polyline kernels (`cdist`, `pdist`, `leg_lengths`, `path_length`).
//!
//! Precomputes per-vertex trigonometry & `C_CHI_PHI` conformal cosine ONCE in Structure-of-Arrays
//! (SoA) layout, eliminating `O(M*N)` redundant `sin`/`cos`/Clenshaw work and maximizing SIMD
//! cache throughput. Square `pdist` computes only the upper triangle and mirrors in-place for
//! guaranteed `0-ULP` bitwise symmetry (`mat[i, j] == mat[j, i]`).

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{vec, vec::Vec};

#[cfg(any(feature = "std", feature = "alloc"))]
use crate::constants::{C_CHI_PHI, C_MU_PHI, DEG2RAD, WGS84_RQ};
#[cfg(feature = "rayon")]
use crate::pool::compute_tile_size;
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::pool::{ExecOpts, run_with_opts};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::rhumb::batch::{
    FloatSlice, convert_aux_cos_simd, dclenshaw_eval6_simd, dsinc_from_cs_simd, inv_fast_mask,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::rhumb::scalar::{
    PrecompWgs84Vertex, azi_from_precomp, dist_from_precomp, inv_from_precomp,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::simd::math::{asinh_fast, atan2d_wrap360_simd, sincosd_lat_simd, tan_half_chi_num_den};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::simd::{SimdF64, SimdKernel, dispatch};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::table::mirror_upper_to_lower;

// ---------------------------------------------------------------------------
// Precomputed SoA WGS84 vertex arrays (built in SIMD, L1/L2 friendly)
// ---------------------------------------------------------------------------

#[cfg(any(feature = "std", feature = "alloc"))]
pub(crate) struct SoaVertices {
    pub len: usize,
    pub lat: Vec<f64>,
    pub lon: Vec<f64>,
    pub y: Vec<f64>,
    pub x: Vec<f64>,
    pub c2: Vec<f64>,
    pub xy: Vec<f64>,
    pub inv_xc: Vec<f64>,
    pub valid: Vec<u8>,
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct PrecompSoaKernel<'a, T: FloatSlice + ?Sized> {
    lats: &'a T,
    lons: &'a T,
    lo: usize,
    hi: usize,
    lat: &'a mut [f64],
    lon: &'a mut [f64],
    y: &'a mut [f64],
    x: &'a mut [f64],
    c2: &'a mut [f64],
    xy: &'a mut [f64],
    inv_xc: &'a mut [f64],
    valid: &'a mut [u8],
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: FloatSlice + ?Sized> SimdKernel for PrecompSoaKernel<'_, T> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let lanes = S::LANES;
        let all_bits = if lanes >= 32 {
            u32::MAX
        } else {
            (1u32 << lanes) - 1
        };
        let n = self.hi - self.lo;
        let vec_end = (n / lanes) * lanes;
        let zero = S::splat(0.0);
        let one = S::splat(1.0);
        let max_lat = S::splat(89.9);

        let mut off = 0;
        while off < vec_end {
            let base = self.lo + off;
            let la = self.lats.load_simd::<S>(base);
            let lo = self.lons.load_simd::<S>(base);
            let fast = S::mask_and(la.abs().cmp_le(max_lat), lo.is_finite());
            let bits = S::bitmask(fast);
            if bits == 0 {
                for k in 0..lanes {
                    let v = PrecompWgs84Vertex::new(
                        self.lats.get_f64(base + k),
                        self.lons.get_f64(base + k),
                    );
                    self.lat[off + k] = v.lat;
                    self.lon[off + k] = v.lon;
                    self.y[off + k] = v.y;
                    self.x[off + k] = v.x;
                    self.c2[off + k] = v.c2;
                    self.xy[off + k] = v.xy;
                    self.inv_xc[off + k] = v.inv_xc;
                    self.valid[off + k] = u8::from(v.valid);
                }
                off += lanes;
                continue;
            }
            let la_s = if bits == all_bits {
                la
            } else {
                S::select(fast, la, zero)
            };
            let (yv, xv) = sincosd_lat_simd(la_s);
            let c2v = xv.sub(yv).mul(xv.add(yv));
            let xyv = xv.mul(yv);
            let xcv = convert_aux_cos_simd(C_CHI_PHI, yv, xv, c2v, xyv);
            let inv_xcv = one.div(xcv);

            la.add(zero).store_unaligned(&mut self.lat[off..]);
            lo.add(zero).store_unaligned(&mut self.lon[off..]);
            yv.store_unaligned(&mut self.y[off..]);
            xv.store_unaligned(&mut self.x[off..]);
            c2v.store_unaligned(&mut self.c2[off..]);
            xyv.store_unaligned(&mut self.xy[off..]);
            inv_xcv.store_unaligned(&mut self.inv_xc[off..]);
            for k in 0..lanes {
                self.valid[off + k] = 1;
            }
            if bits != all_bits {
                let mut bad = (!bits) & all_bits;
                while bad != 0 {
                    let k = bad.trailing_zeros() as usize;
                    let v = PrecompWgs84Vertex::new(
                        self.lats.get_f64(base + k),
                        self.lons.get_f64(base + k),
                    );
                    self.lat[off + k] = v.lat;
                    self.lon[off + k] = v.lon;
                    self.y[off + k] = v.y;
                    self.x[off + k] = v.x;
                    self.c2[off + k] = v.c2;
                    self.xy[off + k] = v.xy;
                    self.inv_xc[off + k] = v.inv_xc;
                    self.valid[off + k] = u8::from(v.valid);
                    bad &= bad - 1;
                }
            }
            off += lanes;
        }
        while off < n {
            let v = PrecompWgs84Vertex::new(
                self.lats.get_f64(self.lo + off),
                self.lons.get_f64(self.lo + off),
            );
            self.lat[off] = v.lat;
            self.lon[off] = v.lon;
            self.y[off] = v.y;
            self.x[off] = v.x;
            self.c2[off] = v.c2;
            self.xy[off] = v.xy;
            self.inv_xc[off] = v.inv_xc;
            self.valid[off] = u8::from(v.valid);
            off += 1;
        }
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl SoaVertices {
    pub fn build<T: FloatSlice + ?Sized>(lats: &T, lons: &T, opts: ExecOpts) -> Self {
        let len = lats.len().min(lons.len());
        let mut lat = vec![0.0; len];
        let mut lon = vec![0.0; len];
        let mut y = vec![0.0; len];
        let mut x = vec![0.0; len];
        let mut c2 = vec![0.0; len];
        let mut xy = vec![0.0; len];
        let mut inv_xc = vec![0.0; len];
        let mut valid = vec![0u8; len];
        if len > 0 {
            run_with_opts(len, opts, |is_par, nt| {
                #[cfg(feature = "rayon")]
                if is_par {
                    use rayon::prelude::*;
                    let tile = compute_tile_size(len, 8, nt);
                    lat.par_chunks_mut(tile)
                        .zip(lon.par_chunks_mut(tile))
                        .zip(y.par_chunks_mut(tile))
                        .zip(x.par_chunks_mut(tile))
                        .zip(c2.par_chunks_mut(tile))
                        .zip(xy.par_chunks_mut(tile))
                        .zip(inv_xc.par_chunks_mut(tile))
                        .zip(valid.par_chunks_mut(tile))
                        .enumerate()
                        .for_each(
                            |(c, (((((((la_b, lo_b), y_b), x_b), c2_b), xy_b), ixc_b), val_b))| {
                                let lo = c * tile;
                                let hi = lo + la_b.len();
                                dispatch(PrecompSoaKernel {
                                    lats,
                                    lons,
                                    lo,
                                    hi,
                                    lat: la_b,
                                    lon: lo_b,
                                    y: y_b,
                                    x: x_b,
                                    c2: c2_b,
                                    xy: xy_b,
                                    inv_xc: ixc_b,
                                    valid: val_b,
                                });
                            },
                        );
                    return;
                }
                let _ = (is_par, nt);
                dispatch(PrecompSoaKernel {
                    lats,
                    lons,
                    lo: 0,
                    hi: len,
                    lat: &mut lat,
                    lon: &mut lon,
                    y: &mut y,
                    x: &mut x,
                    c2: &mut c2,
                    xy: &mut xy,
                    inv_xc: &mut inv_xc,
                    valid: &mut valid,
                });
            });
        }
        Self {
            len,
            lat,
            lon,
            y,
            x,
            c2,
            xy,
            inv_xc,
            valid,
        }
    }

    /// Build SoA vertices directly from packed `(V, 11)` `RhumbPointTable` state (zero trig!).
    pub fn from_table_state(state: &[f64]) -> Self {
        let len = state.len() / 11;
        let mut lat = Vec::with_capacity(len);
        let mut lon = Vec::with_capacity(len);
        let mut y = Vec::with_capacity(len);
        let mut x = Vec::with_capacity(len);
        let mut c2 = Vec::with_capacity(len);
        let mut xy = Vec::with_capacity(len);
        let mut inv_xc = Vec::with_capacity(len);
        let mut valid = Vec::with_capacity(len);
        for row in state[..len * 11].as_chunks::<11>().0 {
            lat.push(row[0]);
            lon.push(row[1]);
            y.push(row[5]);
            x.push(row[6]);
            inv_xc.push(row[7]);
            c2.push(row[8]);
            xy.push(row[9]);
            valid.push(u8::from(!row[3].is_nan()));
        }
        Self {
            len,
            lat,
            lon,
            y,
            x,
            c2,
            xy,
            inv_xc,
            valid,
        }
    }

    #[inline]
    pub fn vertex(&self, i: usize) -> PrecompWgs84Vertex {
        PrecompWgs84Vertex::new(self.lat[i], self.lon[i])
    }
}

// ---------------------------------------------------------------------------
// SIMD SoA Row Evaluator (1 fixed vertex vs contiguous range `j_start..j_end`)
// ---------------------------------------------------------------------------

#[cfg(any(feature = "std", feature = "alloc"))]
#[derive(Copy, Clone, Eq, PartialEq)]
enum RowMode {
    Distance,
    Inverse,
    Azimuth,
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_soa_row_simd<S: SimdF64>(
    src: &SoaVertices,
    i: usize,
    dst: &SoaVertices,
    j_start: usize,
    j_end: usize,
    mode: RowMode,
    mut out_azi: Option<&mut [f64]>,
    mut out_s12: Option<&mut [f64]>,
) {
    let count = j_end - j_start;
    if count == 0 {
        return;
    }
    if src.valid[i] == 0 {
        if let Some(ref mut oa) = out_azi {
            oa[..count].fill(f64::NAN);
        }
        if let Some(ref mut os) = out_s12 {
            os[..count].fill(f64::NAN);
        }
        return;
    }

    let la1_sc = src.lat[i];
    let lo1_sc = src.lon[i];
    let src_fast = la1_sc.abs() <= 89.9 && lo1_sc.abs() <= 360.0;
    let mut v1_lazy: Option<PrecompWgs84Vertex> = None;

    if !src_fast {
        let v1 = v1_lazy.get_or_insert_with(|| PrecompWgs84Vertex::new(la1_sc, lo1_sc));
        for off in 0..count {
            let j = j_start + off;
            let v2 = dst.vertex(j);
            match mode {
                RowMode::Distance => {
                    if let Some(ref mut os) = out_s12 {
                        os[off] = dist_from_precomp(v1, &v2);
                    }
                }
                RowMode::Inverse => {
                    let (az, s) = inv_from_precomp(v1, &v2);
                    if let Some(ref mut oa) = out_azi {
                        oa[off] = az;
                    }
                    if let Some(ref mut os) = out_s12 {
                        os[off] = s;
                    }
                }
                RowMode::Azimuth => {
                    if let Some(ref mut oa) = out_azi {
                        oa[off] = azi_from_precomp(v1, &v2);
                    }
                }
            }
        }
        return;
    }

    let lanes = S::LANES;
    let all_bits = if lanes >= 32 {
        u32::MAX
    } else {
        (1u32 << lanes) - 1
    };
    if count == 1 {
        let v1 = v1_lazy.get_or_insert_with(|| PrecompWgs84Vertex::new(la1_sc, lo1_sc));
        let v2 = dst.vertex(j_start);
        match mode {
            RowMode::Distance => {
                if let Some(ref mut os) = out_s12 {
                    os[0] = dist_from_precomp(v1, &v2);
                }
            }
            RowMode::Inverse => {
                let (az, s) = inv_from_precomp(v1, &v2);
                if let Some(ref mut oa) = out_azi {
                    oa[0] = az;
                }
                if let Some(ref mut os) = out_s12 {
                    os[0] = s;
                }
            }
            RowMode::Azimuth => {
                if let Some(ref mut oa) = out_azi {
                    oa[0] = azi_from_precomp(v1, &v2);
                }
            }
        }
        return;
    }
    let vec_end = (count / 8) * 8;

    let d2r = S::splat(DEG2RAD);
    let one = S::splat(1.0);
    let half = S::splat(0.5);
    let zero = S::splat(0.0);
    let rq_v = S::splat(WGS84_RQ);
    let la1_v = S::splat(la1_sc);
    let lo1_v = S::splat(lo1_sc);
    let y1_v = S::splat(src.y[i]);
    let x1_v = S::splat(src.x[i]);
    let c2_1_v = S::splat(src.c2[i]);
    let xy1_v = S::splat(src.xy[i]);
    let inv_xc1_v = S::splat(src.inv_xc[i]);
    let safe_la2 = if la1_sc >= 0.0 {
        S::splat(-10.0)
    } else {
        S::splat(10.0)
    };

    let mut off = 0;
    while off < vec_end {
        let j = j_start + off;
        let la2 = S::load_unaligned(&dst.lat[j..]);
        let lo2 = S::load_unaligned(&dst.lon[j..]);
        let (fast, dlon) = inv_fast_mask(la1_v, lo1_v, la2, lo2);
        let bits = S::bitmask(fast);
        if bits == 0 {
            let v1 = v1_lazy.get_or_insert_with(|| PrecompWgs84Vertex::new(la1_sc, lo1_sc));
            for k in 0..lanes {
                let v2 = dst.vertex(j + k);
                match mode {
                    RowMode::Distance => {
                        if let Some(ref mut os) = out_s12 {
                            os[off + k] = dist_from_precomp(v1, &v2);
                        }
                    }
                    RowMode::Inverse => {
                        let (az, s) = inv_from_precomp(v1, &v2);
                        if let Some(ref mut oa) = out_azi {
                            oa[off + k] = az;
                        }
                        if let Some(ref mut os) = out_s12 {
                            os[off + k] = s;
                        }
                    }
                    RowMode::Azimuth => {
                        if let Some(ref mut oa) = out_azi {
                            oa[off + k] = azi_from_precomp(v1, &v2);
                        }
                    }
                }
            }
            off += lanes;
            continue;
        }

        let y2 = S::load_unaligned(&dst.y[j..]);
        let x2 = S::load_unaligned(&dst.x[j..]);
        let c2_2 = S::load_unaligned(&dst.c2[j..]);
        let xy2 = S::load_unaligned(&dst.xy[j..]);
        let inv_xc2 = S::load_unaligned(&dst.inv_xc[j..]);

        let (la2_s, dlon_s, y2_s, x2_s, c2_2_s, xy2_s, ixc2_s) = if bits == all_bits {
            (la2, dlon, y2, x2, c2_2, xy2, inv_xc2)
        } else {
            (
                S::select(fast, la2, safe_la2),
                S::select(fast, dlon, S::splat(10.0)),
                S::select(fast, y2, zero),
                S::select(fast, x2, one),
                S::select(fast, c2_2, one),
                S::select(fast, xy2, zero),
                S::select(fast, inv_xc2, one),
            )
        };

        let phi12 = la2_s.sub(la1_v).mul(d2r);
        let lam12 = dlon_s.mul(d2r);
        let d2 = phi12.mul(phi12);
        let dsinc = dsinc_from_cs_simd(y1_v, x1_v, y2_s, x2_s, phi12, d2);
        let sin_sum = y1_v.fma(x2_s, x1_v.mul(y2_s));
        let cos_sum = y1_v.fnmadd(y2_s, x1_v.mul(x2_s));
        let x_bar = c2_1_v.add(c2_2_s);
        let dx = S::splat(-4.0).mul(sin_sum).mul(dsinc);
        let d2q_dx = S::splat(0.25).mul(d2).mul(dx);
        let z_bar = xy1_v.add(xy2_s);
        let dz = S::splat(2.0).mul(cos_sum).mul(dsinc);

        let mu12 = if mode != RowMode::Azimuth {
            phi12.mul(one.add(dclenshaw_eval6_simd(C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz)))
        } else {
            phi12
        };
        let chi12 = phi12.mul(one.add(dclenshaw_eval6_simd(
            C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz,
        )));
        let (t_num, t_den) = tan_half_chi_num_den(half.mul(chi12));
        let psi12 = asinh_fast(inv_xc1_v.add(ixc2_s).mul(t_num).div(t_den));

        if let Some(ref mut oa) = out_azi {
            atan2d_wrap360_simd(lam12.add(zero), psi12.add(zero)).store_unaligned(&mut oa[off..]);
        }
        if let Some(ref mut os) = out_s12 {
            let hypot = lam12.fma(lam12, psi12.mul(psi12)).sqrt();
            rq_v.mul(hypot)
                .mul(mu12.div(psi12).abs())
                .add(zero)
                .store_unaligned(&mut os[off..]);
        }

        if bits != all_bits {
            let v1 = v1_lazy.get_or_insert_with(|| PrecompWgs84Vertex::new(la1_sc, lo1_sc));
            let mut bad = (!bits) & all_bits;
            while bad != 0 {
                let k = bad.trailing_zeros() as usize;
                let v2 = dst.vertex(j + k);
                match mode {
                    RowMode::Distance => {
                        if let Some(ref mut os) = out_s12 {
                            os[off + k] = dist_from_precomp(v1, &v2);
                        }
                    }
                    RowMode::Inverse => {
                        let (az, s) = inv_from_precomp(v1, &v2);
                        if let Some(ref mut oa) = out_azi {
                            oa[off + k] = az;
                        }
                        if let Some(ref mut os) = out_s12 {
                            os[off + k] = s;
                        }
                    }
                    RowMode::Azimuth => {
                        if let Some(ref mut oa) = out_azi {
                            oa[off + k] = azi_from_precomp(v1, &v2);
                        }
                    }
                }
                bad &= bad - 1;
            }
        }
        off += lanes;
    }

    // Uniform `[f64; 8]` stack-padded SIMD tail (`0-ULP` cross-ISA determinism for `count >= 2`).
    let rem = count - vec_end;
    if rem > 0 {
        let j0 = j_start + vec_end;
        let mut b_la2 = [dst.lat[j0]; 8];
        let mut b_lo2 = [dst.lon[j0]; 8];
        let mut b_y2 = [dst.y[j0]; 8];
        let mut b_x2 = [dst.x[j0]; 8];
        let mut b_c2 = [dst.c2[j0]; 8];
        let mut b_xy = [dst.xy[j0]; 8];
        let mut b_ixc = [dst.inv_xc[j0]; 8];
        for k in 1..rem {
            let j = j0 + k;
            b_la2[k] = dst.lat[j];
            b_lo2[k] = dst.lon[j];
            b_y2[k] = dst.y[j];
            b_x2[k] = dst.x[j];
            b_c2[k] = dst.c2[j];
            b_xy[k] = dst.xy[j];
            b_ixc[k] = dst.inv_xc[j];
        }
        let mut t_azi = [0.0_f64; 8];
        let mut t_s12 = [0.0_f64; 8];
        let mut t_ok = [false; 8];
        let mut t_off = 0;
        while t_off < 8 {
            let la2 = S::load_unaligned(&b_la2[t_off..]);
            let lo2 = S::load_unaligned(&b_lo2[t_off..]);
            let (fast, dlon) = inv_fast_mask(la1_v, lo1_v, la2, lo2);
            let bits = S::bitmask(fast);
            if bits != 0 {
                let y2 = S::load_unaligned(&b_y2[t_off..]);
                let x2 = S::load_unaligned(&b_x2[t_off..]);
                let c2_2 = S::load_unaligned(&b_c2[t_off..]);
                let xy2 = S::load_unaligned(&b_xy[t_off..]);
                let ixc2 = S::load_unaligned(&b_ixc[t_off..]);
                let (la2_s, dlon_s, y2_s, x2_s, c2_2_s, xy2_s, ixc2_s) = if bits == all_bits {
                    (la2, dlon, y2, x2, c2_2, xy2, ixc2)
                } else {
                    (
                        S::select(fast, la2, safe_la2),
                        S::select(fast, dlon, one),
                        S::select(fast, y2, zero),
                        S::select(fast, x2, one),
                        S::select(fast, c2_2, one),
                        S::select(fast, xy2, zero),
                        S::select(fast, ixc2, one),
                    )
                };
                let lam12 = dlon_s.mul(d2r);
                let phi12 = la2_s.sub(la1_v).mul(d2r);
                let d2 = phi12.mul(phi12);
                let dsinc = dsinc_from_cs_simd(y1_v, x1_v, y2_s, x2_s, phi12, d2);
                let sin_sum = y1_v.fma(x2_s, x1_v.mul(y2_s));
                let cos_sum = x1_v.mul(x2_s).sub(y1_v.mul(y2_s));
                let x_bar = c2_1_v.add(c2_2_s);
                let dx = S::splat(-4.0).mul(sin_sum).mul(dsinc);
                let d2q_dx = S::splat(0.25).mul(d2).mul(dx);
                let z_bar = xy1_v.add(xy2_s);
                let dz = S::splat(2.0).mul(cos_sum).mul(dsinc);

                let mu12 = if mode != RowMode::Azimuth {
                    phi12.mul(one.add(dclenshaw_eval6_simd(C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz)))
                } else {
                    phi12
                };
                let chi12 = phi12.mul(one.add(dclenshaw_eval6_simd(
                    C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz,
                )));
                let (t_num, t_den) = tan_half_chi_num_den(half.mul(chi12));
                let psi12 = asinh_fast(inv_xc1_v.add(ixc2_s).mul(t_num).div(t_den));

                if mode != RowMode::Distance {
                    atan2d_wrap360_simd(lam12.add(zero), psi12.add(zero))
                        .store_unaligned(&mut t_azi[t_off..]);
                }
                if mode != RowMode::Azimuth {
                    let hypot = lam12.fma(lam12, psi12.mul(psi12)).sqrt();
                    rq_v.mul(hypot)
                        .mul(mu12.div(psi12).abs())
                        .add(zero)
                        .store_unaligned(&mut t_s12[t_off..]);
                }
            }
            for lane in 0..lanes {
                t_ok[t_off + lane] = (bits & (1u32 << lane)) != 0;
            }
            t_off += lanes;
        }
        for k in 0..rem {
            let idx = vec_end + k;
            if t_ok[k] {
                if let Some(ref mut oa) = out_azi {
                    oa[idx] = t_azi[k];
                }
                if let Some(ref mut os) = out_s12 {
                    os[idx] = t_s12[k];
                }
            } else {
                let v1 = v1_lazy.get_or_insert_with(|| PrecompWgs84Vertex::new(la1_sc, lo1_sc));
                let v2 = dst.vertex(j0 + k);
                match mode {
                    RowMode::Distance => {
                        if let Some(ref mut os) = out_s12 {
                            os[idx] = dist_from_precomp(v1, &v2);
                        }
                    }
                    RowMode::Inverse => {
                        let (az, s) = inv_from_precomp(v1, &v2);
                        if let Some(ref mut oa) = out_azi {
                            oa[idx] = az;
                        }
                        if let Some(ref mut os) = out_s12 {
                            os[idx] = s;
                        }
                    }
                    RowMode::Azimuth => {
                        if let Some(ref mut oa) = out_azi {
                            oa[idx] = azi_from_precomp(v1, &v2);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(feature = "rayon")]
struct SoaRowKernel<'a> {
    src: &'a SoaVertices,
    i: usize,
    dst: &'a SoaVertices,
    j_start: usize,
    j_end: usize,
    mode: RowMode,
    out_azi: Option<&'a mut [f64]>,
    out_s12: Option<&'a mut [f64]>,
}

#[cfg(feature = "rayon")]
impl SimdKernel for SoaRowKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        eval_soa_row_simd::<S>(
            self.src,
            self.i,
            self.dst,
            self.j_start,
            self.j_end,
            self.mode,
            self.out_azi,
            self.out_s12,
        );
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct SoaCdistSerialKernel<'a> {
    src: &'a SoaVertices,
    dst: &'a SoaVertices,
    mode: RowMode,
    out_azi: Option<&'a mut [f64]>,
    out_s12: Option<&'a mut [f64]>,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl SimdKernel for SoaCdistSerialKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(mut self) {
        let m = self.src.len;
        let n = self.dst.len;
        for i in 0..m {
            let row_az = self
                .out_azi
                .as_deref_mut()
                .map(|buf| &mut buf[i * n..(i + 1) * n]);
            let row_s = self
                .out_s12
                .as_deref_mut()
                .map(|buf| &mut buf[i * n..(i + 1) * n]);
            eval_soa_row_simd::<S>(self.src, i, self.dst, 0, n, self.mode, row_az, row_s);
        }
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct SoaPdistCondensedSerialKernel<'a> {
    verts: &'a SoaVertices,
    out_cond: &'a mut [f64],
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl SimdKernel for SoaPdistCondensedSerialKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let m = self.verts.len;
        let mut pos = 0;
        for i in 0..m.saturating_sub(1) {
            let row_len = m - 1 - i;
            eval_soa_row_simd::<S>(
                self.verts,
                i,
                self.verts,
                i + 1,
                m,
                RowMode::Distance,
                None,
                Some(&mut self.out_cond[pos..pos + row_len]),
            );
            pos += row_len;
        }
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct SoaPdistSquareSerialKernel<'a> {
    verts: &'a SoaVertices,
    out_mat: &'a mut [f64],
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl SimdKernel for SoaPdistSquareSerialKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let m = self.verts.len;
        for i in 0..m {
            let base = i * m;
            self.out_mat[base + i] = if self.verts.valid[i] == 0 {
                f64::NAN
            } else {
                0.0
            };
            if i + 1 < m {
                eval_soa_row_simd::<S>(
                    self.verts,
                    i,
                    self.verts,
                    i + 1,
                    m,
                    RowMode::Distance,
                    None,
                    Some(&mut self.out_mat[base + i + 1..base + m]),
                );
            }
        }
    }
}

#[cfg(feature = "rayon")]
struct SoaPdistCondensedPairKernel<'a> {
    verts: &'a SoaVertices,
    i: usize,
    row_a: &'a mut [f64],
    j: usize,
    row_b: &'a mut [f64],
}

#[cfg(feature = "rayon")]
impl SimdKernel for SoaPdistCondensedPairKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let m = self.verts.len;
        eval_soa_row_simd::<S>(
            self.verts,
            self.i,
            self.verts,
            self.i + 1,
            m,
            RowMode::Distance,
            None,
            Some(self.row_a),
        );
        eval_soa_row_simd::<S>(
            self.verts,
            self.j,
            self.verts,
            self.j + 1,
            m,
            RowMode::Distance,
            None,
            Some(self.row_b),
        );
    }
}

#[cfg(feature = "rayon")]
struct SoaPdistSquarePairKernel<'a> {
    verts: &'a SoaVertices,
    i: usize,
    row_a: &'a mut [f64],
    j: usize,
    row_b: &'a mut [f64],
}

#[cfg(feature = "rayon")]
impl SimdKernel for SoaPdistSquarePairKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let m = self.verts.len;
        self.row_a[self.i] = if self.verts.valid[self.i] == 0 {
            f64::NAN
        } else {
            0.0
        };
        if self.i + 1 < m {
            eval_soa_row_simd::<S>(
                self.verts,
                self.i,
                self.verts,
                self.i + 1,
                m,
                RowMode::Distance,
                None,
                Some(&mut self.row_a[self.i + 1..m]),
            );
        }
        self.row_b[self.j] = if self.verts.valid[self.j] == 0 {
            f64::NAN
        } else {
            0.0
        };
        if self.j + 1 < m {
            eval_soa_row_simd::<S>(
                self.verts,
                self.j,
                self.verts,
                self.j + 1,
                m,
                RowMode::Distance,
                None,
                Some(&mut self.row_b[self.j + 1..m]),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Public Matrix & Polyline APIs
// ---------------------------------------------------------------------------

/// Compute `(M, N)` pairwise WGS84 rhumb distances from SoA precomputed vertices.
#[cfg(any(feature = "std", feature = "alloc"))]
pub(crate) fn cdist_from_soa(
    src: &SoaVertices,
    dst: &SoaVertices,
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    let m = src.len;
    let n = dst.len;
    if m == 0 || n == 0 || out_mat.len() < m * n {
        return;
    }
    let total = m.saturating_mul(n);
    run_with_opts(total, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            out_mat[..m * n]
                .par_chunks_mut(n)
                .enumerate()
                .for_each(|(i, row)| {
                    dispatch(SoaRowKernel {
                        src,
                        i,
                        dst,
                        j_start: 0,
                        j_end: n,
                        mode: RowMode::Distance,
                        out_azi: None,
                        out_s12: Some(row),
                    });
                });
            return;
        }
        let _ = is_par;
        dispatch(SoaCdistSerialKernel {
            src,
            dst,
            mode: RowMode::Distance,
            out_azi: None,
            out_s12: Some(&mut out_mat[..m * n]),
        });
    });
}

/// Pairwise `(M, N)` WGS84 rhumb distance matrix (`f64`, precomputes vertex arrays once in SIMD).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_cdist_f64(
    lats1: &[f64],
    lons1: &[f64],
    lats2: &[f64],
    lons2: &[f64],
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    let src = SoaVertices::build(lats1, lons1, opts);
    let dst = SoaVertices::build(lats2, lons2, opts);
    cdist_from_soa(&src, &dst, out_mat, opts);
}

/// Pairwise `(M, N)` WGS84 rhumb distance matrix (`f32` widening).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_cdist_f32(
    lats1: &[f32],
    lons1: &[f32],
    lats2: &[f32],
    lons2: &[f32],
    out_mat: &mut [f64],
    opts: ExecOpts,
) {
    let src = SoaVertices::build(lats1, lons1, opts);
    let dst = SoaVertices::build(lats2, lons2, opts);
    cdist_from_soa(&src, &dst, out_mat, opts);
}

/// Pairwise `(M, N)` WGS84 rhumb inverse `(azi, s12)` matrices (`f64`, `(M, 1) x (1, K)` hoisting).
#[cfg(any(feature = "std", feature = "alloc"))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_cdist_inverse_f64(
    lats1: &[f64],
    lons1: &[f64],
    lats2: &[f64],
    lons2: &[f64],
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let src = SoaVertices::build(lats1, lons1, opts);
    let dst = SoaVertices::build(lats2, lons2, opts);
    cdist_inverse_from_soa(&src, &dst, out_azi, out_s12, opts);
}

/// Pairwise `(M, N)` WGS84 rhumb inverse `(azi, s12)` matrices (`f32` widening).
#[cfg(any(feature = "std", feature = "alloc"))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_cdist_inverse_f32(
    lats1: &[f32],
    lons1: &[f32],
    lats2: &[f32],
    lons2: &[f32],
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let src = SoaVertices::build(lats1, lons1, opts);
    let dst = SoaVertices::build(lats2, lons2, opts);
    cdist_inverse_from_soa(&src, &dst, out_azi, out_s12, opts);
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn cdist_inverse_from_soa(
    src: &SoaVertices,
    dst: &SoaVertices,
    out_azi: &mut [f64],
    out_s12: &mut [f64],
    opts: ExecOpts,
) {
    let m = src.len;
    let n = dst.len;
    if m == 0 || n == 0 || out_azi.len() < m * n || out_s12.len() < m * n {
        return;
    }
    let total = m.saturating_mul(n);
    run_with_opts(total, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            out_azi[..m * n]
                .par_chunks_mut(n)
                .zip(out_s12[..m * n].par_chunks_mut(n))
                .enumerate()
                .for_each(|(i, (az_row, s_row))| {
                    dispatch(SoaRowKernel {
                        src,
                        i,
                        dst,
                        j_start: 0,
                        j_end: n,
                        mode: RowMode::Inverse,
                        out_azi: Some(az_row),
                        out_s12: Some(s_row),
                    });
                });
            return;
        }
        let _ = is_par;
        dispatch(SoaCdistSerialKernel {
            src,
            dst,
            mode: RowMode::Inverse,
            out_azi: Some(&mut out_azi[..m * n]),
            out_s12: Some(&mut out_s12[..m * n]),
        });
    });
}

/// Pairwise `(M, N)` WGS84 rhumb azimuth matrix (`f64`, `(M, 1) x (1, K)` hoisting).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_cdist_azimuth_f64(
    lats1: &[f64],
    lons1: &[f64],
    lats2: &[f64],
    lons2: &[f64],
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    let src = SoaVertices::build(lats1, lons1, opts);
    let dst = SoaVertices::build(lats2, lons2, opts);
    cdist_azimuth_from_soa(&src, &dst, out_azi, opts);
}

/// Pairwise `(M, N)` WGS84 rhumb azimuth matrix (`f32` widening).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_cdist_azimuth_f32(
    lats1: &[f32],
    lons1: &[f32],
    lats2: &[f32],
    lons2: &[f32],
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    let src = SoaVertices::build(lats1, lons1, opts);
    let dst = SoaVertices::build(lats2, lons2, opts);
    cdist_azimuth_from_soa(&src, &dst, out_azi, opts);
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn cdist_azimuth_from_soa(
    src: &SoaVertices,
    dst: &SoaVertices,
    out_azi: &mut [f64],
    opts: ExecOpts,
) {
    let m = src.len;
    let n = dst.len;
    if m == 0 || n == 0 || out_azi.len() < m * n {
        return;
    }
    let total = m.saturating_mul(n);
    run_with_opts(total, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            out_azi[..m * n]
                .par_chunks_mut(n)
                .enumerate()
                .for_each(|(i, az_row)| {
                    dispatch(SoaRowKernel {
                        src,
                        i,
                        dst,
                        j_start: 0,
                        j_end: n,
                        mode: RowMode::Azimuth,
                        out_azi: Some(az_row),
                        out_s12: None,
                    });
                });
            return;
        }
        let _ = is_par;
        dispatch(SoaCdistSerialKernel {
            src,
            dst,
            mode: RowMode::Azimuth,
            out_azi: Some(&mut out_azi[..m * n]),
            out_s12: None,
        });
    });
}

/// Condensed upper-triangle pairwise WGS84 rhumb distances (`len == M*(M-1)/2`).
#[cfg(any(feature = "std", feature = "alloc"))]
pub(crate) fn pdist_condensed_from_soa(verts: &SoaVertices, out_cond: &mut [f64], opts: ExecOpts) {
    let m = verts.len;
    let k_pairs = (m * m.saturating_sub(1)) / 2;
    if k_pairs == 0 || out_cond.len() < k_pairs {
        return;
    }
    run_with_opts(k_pairs, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let mut rows: Vec<(usize, &mut [f64])> = Vec::with_capacity(m.saturating_sub(1));
            let mut rest = &mut out_cond[..k_pairs];
            for i in 0..m.saturating_sub(1) {
                let row_len = m - 1 - i;
                let (head, tail) = rest.split_at_mut(row_len);
                rows.push((i, head));
                rest = tail;
            }
            let n_rows = rows.len();
            let half = n_rows / 2;
            let (left, rem) = rows.split_at_mut(half);
            let (mid, right) = if n_rows % 2 == 1 {
                let (m_sl, r_sl) = rem.split_at_mut(1);
                (Some(&mut m_sl[0]), r_sl)
            } else {
                (None, rem)
            };
            left.par_iter_mut()
                .zip(right.par_iter_mut().rev())
                .for_each(|((i, row_a), (j, row_b))| {
                    dispatch(SoaPdistCondensedPairKernel {
                        verts,
                        i: *i,
                        row_a,
                        j: *j,
                        row_b,
                    });
                });
            if let Some((i, row_m)) = mid {
                dispatch(SoaRowKernel {
                    src: verts,
                    i: *i,
                    dst: verts,
                    j_start: *i + 1,
                    j_end: m,
                    mode: RowMode::Distance,
                    out_azi: None,
                    out_s12: Some(row_m),
                });
            }
            return;
        }
        let _ = is_par;
        dispatch(SoaPdistCondensedSerialKernel {
            verts,
            out_cond: &mut out_cond[..k_pairs],
        });
    });
}

/// Square `(M, M)` symmetric pairwise WGS84 rhumb distances (`0-ULP` `mat[i,j] == mat[j,i]`).
#[cfg(any(feature = "std", feature = "alloc"))]
pub(crate) fn pdist_square_from_soa(verts: &SoaVertices, out_mat: &mut [f64], opts: ExecOpts) {
    let m = verts.len;
    if m == 0 || out_mat.len() < m * m {
        return;
    }
    let k_pairs = (m * m.saturating_sub(1)) / 2;
    run_with_opts(k_pairs, opts, |is_par, _| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let half = m / 2;
            let (top, rem) = out_mat[..m * m].split_at_mut(half * m);
            let (mid_slice, bot) = if m % 2 == 1 {
                let (mid, bot) = rem.split_at_mut(m);
                (Some(mid), bot)
            } else {
                (None, rem)
            };
            top.par_chunks_mut(m)
                .zip(bot.par_chunks_mut(m).rev())
                .enumerate()
                .for_each(|(i, (row_a, row_b))| {
                    let j = m - 1 - i;
                    dispatch(SoaPdistSquarePairKernel {
                        verts,
                        i,
                        row_a,
                        j,
                        row_b,
                    });
                });
            if let Some(mid_row) = mid_slice {
                let i = half;
                mid_row[i] = if verts.valid[i] == 0 { f64::NAN } else { 0.0 };
                if i + 1 < m {
                    dispatch(SoaRowKernel {
                        src: verts,
                        i,
                        dst: verts,
                        j_start: i + 1,
                        j_end: m,
                        mode: RowMode::Distance,
                        out_azi: None,
                        out_s12: Some(&mut mid_row[i + 1..m]),
                    });
                }
            }
            return;
        }
        let _ = is_par;
        dispatch(SoaPdistSquareSerialKernel {
            verts,
            out_mat: &mut out_mat[..m * m],
        });
    });
    mirror_upper_to_lower(&mut out_mat[..m * m], m, opts);
}

/// Condensed upper-triangle pairwise WGS84 rhumb distances (`f64`).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_pdist_condensed_f64(lats: &[f64], lons: &[f64], out_cond: &mut [f64], opts: ExecOpts) {
    let verts = SoaVertices::build(lats, lons, opts);
    pdist_condensed_from_soa(&verts, out_cond, opts);
}

/// Condensed upper-triangle pairwise WGS84 rhumb distances (`f32` widening).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_pdist_condensed_f32(lats: &[f32], lons: &[f32], out_cond: &mut [f64], opts: ExecOpts) {
    let verts = SoaVertices::build(lats, lons, opts);
    pdist_condensed_from_soa(&verts, out_cond, opts);
}

/// Square `(M, M)` symmetric pairwise WGS84 rhumb distances (`f64`, guaranteed `0-ULP` symmetry).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_pdist_square_f64(lats: &[f64], lons: &[f64], out_mat: &mut [f64], opts: ExecOpts) {
    let verts = SoaVertices::build(lats, lons, opts);
    pdist_square_from_soa(&verts, out_mat, opts);
}

/// Square `(M, M)` symmetric pairwise WGS84 rhumb distances (`f32` widening, guaranteed `0-ULP` symmetry).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_pdist_square_f32(lats: &[f32], lons: &[f32], out_mat: &mut [f64], opts: ExecOpts) {
    let verts = SoaVertices::build(lats, lons, opts);
    pdist_square_from_soa(&verts, out_mat, opts);
}

// ---------------------------------------------------------------------------
// Vertex-hoisted Polyline `leg_lengths` & Neumaier-summed `path_length`
// ---------------------------------------------------------------------------

#[cfg(any(feature = "std", feature = "alloc"))]
struct LegChunkKernel<'a> {
    verts: &'a SoaVertices,
    lo: usize,
    hi: usize,
    out: &'a mut [f64],
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl SimdKernel for LegChunkKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let lanes = S::LANES;
        let all_bits = if lanes >= 32 {
            u32::MAX
        } else {
            (1u32 << lanes) - 1
        };
        let n = self.hi - self.lo;
        let vec_end = (n / lanes) * lanes;

        let d2r = S::splat(DEG2RAD);
        let one = S::splat(1.0);
        let half = S::splat(0.5);
        let zero = S::splat(0.0);
        let rq_v = S::splat(WGS84_RQ);

        let mut off = 0;
        while off < vec_end {
            let base = self.lo + off;
            let la1 = S::load_unaligned(&self.verts.lat[base..]);
            let lo1 = S::load_unaligned(&self.verts.lon[base..]);
            let la2 = S::load_unaligned(&self.verts.lat[base + 1..]);
            let lo2 = S::load_unaligned(&self.verts.lon[base + 1..]);

            let (fast, dlon) = inv_fast_mask(la1, lo1, la2, lo2);
            let bits = S::bitmask(fast);
            if bits == 0 {
                for k in 0..lanes {
                    let v1 = self.verts.vertex(base + k);
                    let v2 = self.verts.vertex(base + k + 1);
                    self.out[off + k] = dist_from_precomp(&v1, &v2);
                }
                off += lanes;
                continue;
            }

            let y1 = S::load_unaligned(&self.verts.y[base..]);
            let x1 = S::load_unaligned(&self.verts.x[base..]);
            let c2_1 = S::load_unaligned(&self.verts.c2[base..]);
            let xy1 = S::load_unaligned(&self.verts.xy[base..]);
            let ixc1 = S::load_unaligned(&self.verts.inv_xc[base..]);

            let y2 = S::load_unaligned(&self.verts.y[base + 1..]);
            let x2 = S::load_unaligned(&self.verts.x[base + 1..]);
            let c2_2 = S::load_unaligned(&self.verts.c2[base + 1..]);
            let xy2 = S::load_unaligned(&self.verts.xy[base + 1..]);
            let ixc2 = S::load_unaligned(&self.verts.inv_xc[base + 1..]);

            let (
                la1_s,
                la2_s,
                dlon_s,
                y1_s,
                x1_s,
                c2_1_s,
                xy1_s,
                ixc1_s,
                y2_s,
                x2_s,
                c2_2_s,
                xy2_s,
                ixc2_s,
            ) = if bits == all_bits {
                (
                    la1, la2, dlon, y1, x1, c2_1, xy1, ixc1, y2, x2, c2_2, xy2, ixc2,
                )
            } else {
                (
                    S::select(fast, la1, zero),
                    S::select(fast, la2, S::splat(10.0)),
                    S::select(fast, dlon, S::splat(10.0)),
                    S::select(fast, y1, zero),
                    S::select(fast, x1, one),
                    S::select(fast, c2_1, one),
                    S::select(fast, xy1, zero),
                    S::select(fast, ixc1, one),
                    S::select(fast, y2, zero),
                    S::select(fast, x2, one),
                    S::select(fast, c2_2, one),
                    S::select(fast, xy2, zero),
                    S::select(fast, ixc2, one),
                )
            };

            let phi12 = la2_s.sub(la1_s).mul(d2r);
            let lam12 = dlon_s.mul(d2r);
            let d2 = phi12.mul(phi12);
            let dsinc = dsinc_from_cs_simd(y1_s, x1_s, y2_s, x2_s, phi12, d2);
            let sin_sum = y1_s.fma(x2_s, x1_s.mul(y2_s));
            let cos_sum = y1_s.fnmadd(y2_s, x1_s.mul(x2_s));
            let x_bar = c2_1_s.add(c2_2_s);
            let dx = S::splat(-4.0).mul(sin_sum).mul(dsinc);
            let d2q_dx = S::splat(0.25).mul(d2).mul(dx);
            let z_bar = xy1_s.add(xy2_s);
            let dz = S::splat(2.0).mul(cos_sum).mul(dsinc);

            let mu12 =
                phi12.mul(one.add(dclenshaw_eval6_simd(C_MU_PHI, x_bar, dx, d2q_dx, z_bar, dz)));
            let chi12 = phi12.mul(one.add(dclenshaw_eval6_simd(
                C_CHI_PHI, x_bar, dx, d2q_dx, z_bar, dz,
            )));
            let (t_num, t_den) = tan_half_chi_num_den(half.mul(chi12));
            let psi12 = asinh_fast(ixc1_s.add(ixc2_s).mul(t_num).div(t_den));
            let hypot = lam12.fma(lam12, psi12.mul(psi12)).sqrt();
            rq_v.mul(hypot)
                .mul(mu12.div(psi12).abs())
                .add(zero)
                .store_unaligned(&mut self.out[off..]);

            if bits != all_bits {
                let mut bad = (!bits) & all_bits;
                while bad != 0 {
                    let k = bad.trailing_zeros() as usize;
                    let v1 = self.verts.vertex(base + k);
                    let v2 = self.verts.vertex(base + k + 1);
                    self.out[off + k] = dist_from_precomp(&v1, &v2);
                    bad &= bad - 1;
                }
            }
            off += lanes;
        }
        while off < n {
            let v1 = self.verts.vertex(self.lo + off);
            let v2 = self.verts.vertex(self.lo + off + 1);
            self.out[off] = dist_from_precomp(&v1, &v2);
            off += 1;
        }
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn run_leg_lengths<T: FloatSlice + ?Sized>(lats: &T, lons: &T, out: &mut [f64], opts: ExecOpts) {
    let m = lats.len().min(lons.len());
    if m <= 1 {
        return;
    }
    let n_legs = (m - 1).min(out.len());
    if n_legs == 0 {
        return;
    }
    let verts = SoaVertices::build(lats, lons, opts);
    run_with_opts(n_legs, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n_legs, 8, nt);
            out[..n_legs]
                .par_chunks_mut(tile)
                .enumerate()
                .for_each(|(c, blk)| {
                    let lo = c * tile;
                    let hi = lo + blk.len();
                    dispatch(LegChunkKernel {
                        verts: &verts,
                        lo,
                        hi,
                        out: blk,
                    });
                });
            return;
        }
        let _ = (is_par, nt);
        dispatch(LegChunkKernel {
            verts: &verts,
            lo: 0,
            hi: n_legs,
            out: &mut out[..n_legs],
        });
    });
}

/// Vertex-hoisted SIMD polyline leg lengths (`f64`, writes `M - 1` distances).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_leg_lengths_f64(lats: &[f64], lons: &[f64], out: &mut [f64], opts: ExecOpts) {
    run_leg_lengths(lats, lons, out, opts);
}

/// Vertex-hoisted SIMD polyline leg lengths (`f32` widening, writes `M - 1` distances).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_leg_lengths_f32(lats: &[f32], lons: &[f32], out: &mut [f64], opts: ExecOpts) {
    run_leg_lengths(lats, lons, out, opts);
}

/// Vertex-hoisted Neumaier-compensated total WGS84 rhumb polyline length (`f64`).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_path_length_f64(lats: &[f64], lons: &[f64], opts: ExecOpts) -> f64 {
    let m = lats.len().min(lons.len());
    if m <= 1 {
        return 0.0;
    }
    let mut legs = vec![0.0; m - 1];
    run_leg_lengths(lats, lons, &mut legs, opts);
    neumaier_sum(&legs)
}

/// Vertex-hoisted Neumaier-compensated total WGS84 rhumb polyline length (`f32` widening).
#[cfg(any(feature = "std", feature = "alloc"))]
pub fn rhumb_path_length_f32(lats: &[f32], lons: &[f32], opts: ExecOpts) -> f64 {
    let m = lats.len().min(lons.len());
    if m <= 1 {
        return 0.0;
    }
    let mut legs = vec![0.0; m - 1];
    run_leg_lengths(lats, lons, &mut legs, opts);
    neumaier_sum(&legs)
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[inline]
fn neumaier_sum(vals: &[f64]) -> f64 {
    let mut total = 0.0_f64;
    let mut comp = 0.0_f64;
    for &seg in vals {
        if seg.is_nan() {
            return f64::NAN;
        }
        let t = total + seg;
        if total.abs() >= seg.abs() {
            comp += (total - t) + seg;
        } else {
            comp += (seg - t) + total;
        }
        total = t;
    }
    let out = total + comp;
    if out == 0.0 { 0.0 } else { out }
}

#[cfg(all(test, any(feature = "std", feature = "alloc")))]
mod tests {
    use super::*;
    use crate::rhumb::scalar::rhumb_distance_scalar;

    #[test]
    fn pdist_cdist_legs_and_path_length() {
        let lats = [0.0, 10.0, 25.0, 45.0, 89.95, 90.0, 95.0, -30.0, -70.0];
        let lons = [0.0, 15.0, -170.0, 175.0, 10.0, 0.0, 0.0, 200.0, 350.0];
        let m = lats.len();

        let mut mat = vec![0.0; m * m];
        let mut cond = vec![0.0; m * (m - 1) / 2];
        rhumb_pdist_square_f64(&lats, &lons, &mut mat, ExecOpts::default());
        rhumb_pdist_condensed_f64(&lats, &lons, &mut cond, ExecOpts::default());

        let mut k = 0;
        for i in 0..m {
            if lats[i].abs() <= 90.0 {
                assert_eq!(mat[i * m + i], 0.0);
            } else {
                assert!(mat[i * m + i].is_nan());
            }
            for j in (i + 1)..m {
                // Guaranteed 0-ULP symmetry
                let a = mat[i * m + j];
                let b = mat[j * m + i];
                if a.is_nan() {
                    assert!(b.is_nan() && cond[k].is_nan());
                } else {
                    assert_eq!(a.to_bits(), b.to_bits());
                    assert_eq!(a.to_bits(), cond[k].to_bits());
                    let sc = rhumb_distance_scalar(lats[i], lons[i], lats[j], lons[j]);
                    assert!((a - sc).abs() < 2.5e-8);
                }
                k += 1;
            }
        }

        // cdist matches square pdist
        let mut cmat = vec![0.0; m * m];
        rhumb_cdist_f64(&lats, &lons, &lats, &lons, &mut cmat, ExecOpts::default());
        for i in 0..m {
            for j in 0..m {
                if mat[i * m + j].is_nan() {
                    assert!(cmat[i * m + j].is_nan());
                } else {
                    assert!((cmat[i * m + j] - mat[i * m + j]).abs() < 2.5e-8);
                }
            }
        }

        // leg_lengths & path_length on valid subset (0-ULP 1T == MT!)
        let valid_la = &lats[..6];
        let valid_lo = &lons[..6];
        let mut legs = vec![0.0; 5];
        rhumb_leg_lengths_f64(valid_la, valid_lo, &mut legs, ExecOpts::default());
        let plen_1t = rhumb_path_length_f64(valid_la, valid_lo, ExecOpts::SERIAL);
        let plen_mt = rhumb_path_length_f64(valid_la, valid_lo, ExecOpts::default());
        assert_eq!(plen_1t.to_bits(), plen_mt.to_bits());
        let expected_sum: f64 = (0..5)
            .map(|i| {
                rhumb_distance_scalar(valid_la[i], valid_lo[i], valid_la[i + 1], valid_lo[i + 1])
            })
            .sum();
        assert!((plen_1t - expected_sum).abs() < 1e-6);

        // f32 matrix & polyline widening parity + 1T == MT on larger batch
        let n_big = 1029;
        let la_f32: Vec<f32> = (0..n_big)
            .map(|i| (((i as f32) * 13.7) % 176.0) - 88.0)
            .collect();
        let lo_f32: Vec<f32> = (0..n_big).map(|i| ((i as f32) * 29.3) % 359.0).collect();
        let mut legs_1t = vec![0.0; n_big - 1];
        let mut legs_mt = vec![0.0; n_big - 1];
        rhumb_leg_lengths_f32(&la_f32, &lo_f32, &mut legs_1t, ExecOpts::SERIAL);
        rhumb_leg_lengths_f32(&la_f32, &lo_f32, &mut legs_mt, ExecOpts::default());
        for i in 0..(n_big - 1) {
            assert_eq!(legs_1t[i].to_bits(), legs_mt[i].to_bits());
        }
        assert_eq!(
            rhumb_path_length_f32(&la_f32, &lo_f32, ExecOpts::SERIAL).to_bits(),
            rhumb_path_length_f32(&la_f32, &lo_f32, ExecOpts::default()).to_bits()
        );

        let mut c_az = vec![0.0; 16 * 12];
        let mut c_s = vec![0.0; 16 * 12];
        let mut c_ao = vec![0.0; 16 * 12];
        let mut c_d = vec![0.0; 16 * 12];
        rhumb_cdist_inverse_f32(
            &la_f32[..16],
            &lo_f32[..16],
            &la_f32[16..28],
            &lo_f32[16..28],
            &mut c_az,
            &mut c_s,
            ExecOpts::default(),
        );
        rhumb_cdist_azimuth_f32(
            &la_f32[..16],
            &lo_f32[..16],
            &la_f32[16..28],
            &lo_f32[16..28],
            &mut c_ao,
            ExecOpts::default(),
        );
        rhumb_cdist_f32(
            &la_f32[..16],
            &lo_f32[..16],
            &la_f32[16..28],
            &lo_f32[16..28],
            &mut c_d,
            ExecOpts::default(),
        );
        for k in 0..(16 * 12) {
            assert_eq!(c_d[k].to_bits(), c_s[k].to_bits());
            assert_eq!(c_ao[k].to_bits(), c_az[k].to_bits());
        }

        let mut sq_f32 = vec![0.0; 24 * 24];
        let mut co_f32 = vec![0.0; 24 * 23 / 2];
        rhumb_pdist_square_f32(
            &la_f32[..24],
            &lo_f32[..24],
            &mut sq_f32,
            ExecOpts::default(),
        );
        rhumb_pdist_condensed_f32(
            &la_f32[..24],
            &lo_f32[..24],
            &mut co_f32,
            ExecOpts::default(),
        );
        let mut idx = 0;
        for i in 0..24 {
            assert_eq!(sq_f32[i * 24 + i], 0.0);
            for j in (i + 1)..24 {
                assert_eq!(sq_f32[i * 24 + j].to_bits(), sq_f32[j * 24 + i].to_bits());
                assert_eq!(sq_f32[i * 24 + j].to_bits(), co_f32[idx].to_bits());
                idx += 1;
            }
        }
    }
}
