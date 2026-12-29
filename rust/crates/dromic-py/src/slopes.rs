//! PyO3 bindings for the results of geodesics and rhumb lines together with their slopes, and for the
//! slopes of their crossings.

#![allow(unsafe_code)]

use dromic_core::EllipsoidParams;
use dromic_core::constants::{WGS84_A, WGS84_F};
use dromic_core::geodesic::batch::{geodesic_distance_slopes_f64, geodesic_inverse_slopes_f64};
use dromic_core::geodesic::direct_slopes::geodesic_direct_slopes_f64;
use dromic_core::geometry::geodesic_rhumb_slopes_f64;
use dromic_core::pool::ExecOpts;
use dromic_core::rhumb::slopes::{
    rhumb_azimuth_slopes_f64, rhumb_direct_slopes_f64, rhumb_distance_slopes_f64,
    rhumb_inverse_slopes_f64,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::array::{
    FloatInput, alloc_f64_dyn, broadcast_shape_many, make_exec_opts, maybe_detach, out_as_slice_mut,
};
use crate::ellipsoid::extract_ellipsoid;
use crate::geodesic::get_or_build_geod_ell;

/// The work for one element, compared with that of a rhumb line without slopes.
const WORK: usize = 4;

/// Calls `solve` with `K` broadcast arguments and new arrays for its `N` results.
fn solved<'py, const K: usize, const N: usize>(
    py: Python<'py>,
    x: [&Bound<'py, PyAny>; K],
    opts: ExecOpts,
    solve: impl FnOnce([&[f64]; K], [&mut [f64]; N], ExecOpts) + Send,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut inputs: [_; K] = core::array::from_fn(|_| FloatInput::Scalar(0.0));
    for (input, x) in inputs.iter_mut().zip(x) {
        *input = FloatInput::from_py(py, x)?;
    }
    let (shape, n) = broadcast_shape_many(&inputs.each_ref().map(|x| x.shape()))?;
    let out: [_; N] = core::array::from_fn(|_| alloc_f64_dyn(py, &shape));
    if n > 0 {
        let x = inputs.each_ref().map(|x| x.materialize_f64(&shape, n, &[]));
        let x = x.each_ref().map(|x| x.as_slice());
        // SAFETY: the arrays are new, and nothing else refers to them
        let slices = out
            .each_ref()
            .map(|out| unsafe { out_as_slice_mut(out, n) });
        let work = n.saturating_mul(WORK);
        maybe_detach(py, work, opts.parallel, opts.parallel_threshold, || {
            solve(x, slices, opts);
        });
    }
    PyTuple::new(py, out)
}

/// Lengths of geodesics with their slopes per degree of `lat1`, `lat2`, and `lon2`.
///
/// The slope for `lon1` is the opposite of that for `lon2`. With `azimuths`, the results are both
/// azimuths, the length, and the slopes of the length and of each azimuth. The flattening of the
/// ellipsoid has to be positive and at most 1/290.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, azimuths, a=WGS84_A, f=WGS84_F, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_slopes_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    azimuths: bool,
    a: f64,
    f: f64,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let ell = get_or_build_geod_ell(a, f)?;
    if !ell.has_slopes() {
        return Err(PyValueError::new_err(
            "Slopes need a flattening of more than 0 and at most 1/290.",
        ));
    }
    let points = [lat1, lon1, lat2, lon2];
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    if azimuths {
        solved(py, points, opts, |x, out, opts| {
            geodesic_inverse_slopes_f64(x, &ell, out, opts);
        })
    } else {
        solved(py, points, opts, |x, out, opts| {
            geodesic_distance_slopes_f64(x, &ell, out, opts);
        })
    }
}

/// Ends of geodesics as `(lat2, lon2, azi2)`, and the slopes of each of these results for `lat1`,
/// `azi1` (both per degree), and `s12` (in degrees per meter).
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi1, s12, a=WGS84_A, f=WGS84_F, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_direct_slopes_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi1: &Bound<'py, PyAny>,
    s12: &Bound<'py, PyAny>,
    a: f64,
    f: f64,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let ell = get_or_build_geod_ell(a, f)?;
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    solved(py, [lat1, lon1, azi1, s12], opts, |x, out, opts| {
        geodesic_direct_slopes_f64(x, &ell, out, opts);
    })
}

/// The ellipsoid in a packed buffer, or WGS84.
fn body(ell_buf: Option<&Bound<'_, PyAny>>) -> PyResult<EllipsoidParams> {
    ell_buf.map_or(Ok(EllipsoidParams::WGS84), extract_ellipsoid)
}

/// Azimuths, lengths, or both of rhumb lines, the slopes of the lengths per degree of `lat1`,
/// `lat2`, and `lon2`, and those of the azimuths.
///
/// The slope for `lon1` is the opposite of that for `lon2`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, azimuths, lengths, ell_buf=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_slopes_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    azimuths: bool,
    lengths: bool,
    ell_buf: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let ell = body(ell_buf)?;
    let points = [lat1, lon1, lat2, lon2];
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    match (azimuths, lengths) {
        (true, true) => solved(py, points, opts, |x, out, opts| {
            rhumb_inverse_slopes_f64(x, &ell, out, opts);
        }),
        (true, false) => solved(py, points, opts, |x, out, opts| {
            rhumb_azimuth_slopes_f64(x, &ell, out, opts);
        }),
        (false, true) => solved(py, points, opts, |x, out, opts| {
            rhumb_distance_slopes_f64(x, &ell, out, opts);
        }),
        (false, false) => Err(PyValueError::new_err(
            "Either the azimuths or the lengths have to be wanted.",
        )),
    }
}

/// Ends of rhumb lines as `(lat2, lon2)`, and the slopes of each of these results for `lat1`, `azi`
/// (both per degree), and `s12` (in degrees per meter).
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi, s12, ell_buf=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_direct_slopes_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi: &Bound<'py, PyAny>,
    s12: &Bound<'py, PyAny>,
    ell_buf: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let ell = body(ell_buf)?;
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    solved(py, [lat1, lon1, azi, s12], opts, |x, out, opts| {
        rhumb_direct_slopes_f64(x, &ell, out, opts);
    })
}

/// How the crossings of geodesics and rhumb lines move with both lines.
///
/// `s_geod` and `s_rhumb` are the lengths from the starts of the lines to their crossings. The
/// latitude and the longitude of the crossing and both lengths have five slopes each, those for
/// `lat_g`, `lon_g`, `azi_g`, `lat_r`, and `azi_r` per degree. A change of `lon_r` has the opposite
/// effect of the same change of `lon_g`, except for the longitude of the crossing. The last result is
/// the opposite of its slope.
#[pyfunction]
#[pyo3(signature = (lat_g, azi_g, s_geod, lat_r, azi_r, s_rhumb, ell_buf=None, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_slopes_batch<'py>(
    py: Python<'py>,
    lat_g: &Bound<'py, PyAny>,
    azi_g: &Bound<'py, PyAny>,
    s_geod: &Bound<'py, PyAny>,
    lat_r: &Bound<'py, PyAny>,
    azi_r: &Bound<'py, PyAny>,
    s_rhumb: &Bound<'py, PyAny>,
    ell_buf: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let ell = body(ell_buf)?;
    let lines = [lat_g, azi_g, s_geod, lat_r, azi_r, s_rhumb];
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    solved(py, lines, opts, |x, out, opts| {
        geodesic_rhumb_slopes_f64(x, &ell, out, opts);
    })
}
