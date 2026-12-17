//! Zero-copy NumPy array extraction, N-D broadcasting, broadcast-hoisting detection,
//! strict `out=` validation, and alias-safe buffer management for `dromic-py`.

#![allow(unsafe_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use numpy::ndarray::IxDyn;
use numpy::npyffi::{
    self, _PyArray_GET_ITEM_DATA, _PyDataType_GET_ITEM_DATA, NPY_ARRAY_ALIGNED,
    NPY_ARRAY_C_CONTIGUOUS, NPY_ARRAY_WRITEABLE, NPY_TYPES, PyArrayObject,
};
use numpy::{
    Element, PyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

static DEFAULT_RHUMB_PARALLEL: AtomicBool = AtomicBool::new(true);
static DEFAULT_RHUMB_PARALLEL_THRESHOLD: AtomicUsize = AtomicUsize::new(2048);
static DEFAULT_GEOD_PARALLEL: AtomicBool = AtomicBool::new(true);
static DEFAULT_GEOD_PARALLEL_THRESHOLD: AtomicUsize = AtomicUsize::new(1024);
static PYARRAY_TYPE: OnceLock<usize> = OnceLock::new();
static F64_DESCR: OnceLock<usize> = OnceLock::new();

/// Update process-wide default rhumb parallel config used by zero-overhead 4-arg
/// `_rhumb_*_fast` entry points (called from Python whenever global rhumb settings change).
#[inline]
pub fn set_default_parallel_opts(parallel: bool, parallel_threshold: usize) {
    DEFAULT_RHUMB_PARALLEL_THRESHOLD.store(parallel_threshold.max(1), Ordering::Release);
    DEFAULT_RHUMB_PARALLEL.store(parallel, Ordering::Release);
}

/// Update process-wide default geodesic parallel config used by zero-overhead 4-arg
/// `_geodesic_*_fast` entry points (called from Python whenever global geodesic settings change).
#[inline]
pub fn set_default_geod_parallel_opts(parallel: bool, parallel_threshold: usize) {
    DEFAULT_GEOD_PARALLEL_THRESHOLD.store(parallel_threshold.max(1), Ordering::Release);
    DEFAULT_GEOD_PARALLEL.store(parallel, Ordering::Release);
}

/// Read process-wide default rhumb `ExecOpts` with two atomic loads (~1 ns).
#[inline(always)]
pub fn default_exec_opts() -> dromic_core::pool::ExecOpts {
    let parallel = DEFAULT_RHUMB_PARALLEL.load(Ordering::Acquire);
    let parallel_threshold = DEFAULT_RHUMB_PARALLEL_THRESHOLD.load(Ordering::Acquire);
    dromic_core::pool::ExecOpts {
        parallel,
        parallel_threshold,
        threads: None,
    }
}

/// Read process-wide default geodesic `ExecOpts` with two atomic loads (~1 ns).
#[inline(always)]
pub fn default_geod_exec_opts() -> dromic_core::pool::ExecOpts {
    let parallel = DEFAULT_GEOD_PARALLEL.load(Ordering::Acquire);
    let parallel_threshold = DEFAULT_GEOD_PARALLEL_THRESHOLD.load(Ordering::Acquire);
    dromic_core::pool::ExecOpts {
        parallel,
        parallel_threshold,
        threads: None,
    }
}

#[inline(always)]
fn pyarray_type_ptr(py: Python<'_>) -> *mut pyo3::ffi::PyTypeObject {
    *PYARRAY_TYPE.get_or_init(|| {
        // SAFETY: `PyArray_Type` is a static NumPy C type object valid for the process lifetime.
        unsafe { npyffi::get_type_object(py, npyffi::NpyTypes::PyArray_Type) as usize }
    }) as *mut pyo3::ffi::PyTypeObject
}

#[inline(always)]
fn f64_descr_ptr(py: Python<'_>) -> *mut npyffi::PyArray_Descr {
    *F64_DESCR.get_or_init(|| {
        // SAFETY: Built-in `NPY_DOUBLE` descriptor is a process-lifetime singleton; holding one
        // owned reference keeps it alive forever, and callers `Py_INCREF` before passing it to
        // ref-stealing NumPy C-API functions (`PyArray_NewFromDescr`).
        unsafe {
            npyffi::PY_ARRAY_API.PyArray_DescrFromType(py, NPY_TYPES::NPY_DOUBLE as std::ffi::c_int)
                as usize
        }
    }) as *mut npyffi::PyArray_Descr
}

#[inline(always)]
fn is_native_byteorder(bo: u8) -> bool {
    #[cfg(target_endian = "little")]
    {
        bo == b'=' || bo == b'|' || bo == b'<'
    }
    #[cfg(target_endian = "big")]
    {
        bo == b'=' || bo == b'|' || bo == b'>'
    }
}

/// Ultra-fast raw `PyArrayObject` classification for 4 inputs without NumPy C-API dtype calls.
pub enum Matched4<'a> {
    F64(&'a [f64], &'a [f64], &'a [f64], &'a [f64]),
    F32(&'a [f32], &'a [f32], &'a [f32], &'a [f32]),
    AllZeroD(f64, f64, f64, f64),
    Fallback,
}

/// Classify 4 Python objects via direct `PyArrayObject` struct inspection (~15 CPU cycles).
///
/// Matches exact `numpy.ndarray` (excluding subclasses like `MaskedArray`) that are either:
/// - All 1-D, equal length `n`, C-contiguous, aligned, native-endian `f64` or `f32`, or
/// - All 0-D, aligned, native-endian `f64` or `f32`.
#[inline]
pub fn inspect_4_fast<'a>(
    py: Python<'a>,
    a: &'a Bound<'a, PyAny>,
    b: &'a Bound<'a, PyAny>,
    c: &'a Bound<'a, PyAny>,
    d: &'a Bound<'a, PyAny>,
) -> Matched4<'a> {
    let arr_ty = pyarray_type_ptr(py);
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let pc = c.as_ptr();
    let pd = d.as_ptr();
    // SAFETY: `pa..pd` are valid live `PyObject*` borrowed for lifetime `'a`.
    unsafe {
        if pyo3::ffi::Py_TYPE(pa) != arr_ty
            || pyo3::ffi::Py_TYPE(pb) != arr_ty
            || pyo3::ffi::Py_TYPE(pc) != arr_ty
            || pyo3::ffi::Py_TYPE(pd) != arr_ty
        {
            return Matched4::Fallback;
        }
        let fa = _PyArray_GET_ITEM_DATA(pa.cast::<PyArrayObject>());
        let fb = _PyArray_GET_ITEM_DATA(pb.cast::<PyArrayObject>());
        let fc = _PyArray_GET_ITEM_DATA(pc.cast::<PyArrayObject>());
        let fd = _PyArray_GET_ITEM_DATA(pd.cast::<PyArrayObject>());
        let nd_a = (*fa).nd;
        if nd_a == 1 && (*fb).nd == 1 && (*fc).nd == 1 && (*fd).nd == 1 {
            let n = *(*fa).dimensions as usize;
            if *(*fb).dimensions as usize != n
                || *(*fc).dimensions as usize != n
                || *(*fd).dimensions as usize != n
            {
                return Matched4::Fallback;
            }
            let req = NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED;
            if ((*fa).flags & (*fb).flags & (*fc).flags & (*fd).flags & req) != req {
                return Matched4::Fallback;
            }
            let da_ptr = (*fa).descr;
            let da = _PyDataType_GET_ITEM_DATA(da_ptr);
            let tn = (*da).type_num;
            if !is_native_byteorder((*da).byteorder as u8) {
                return Matched4::Fallback;
            }
            if (*fb).descr != da_ptr || (*fc).descr != da_ptr || (*fd).descr != da_ptr {
                let db = _PyDataType_GET_ITEM_DATA((*fb).descr);
                let dc = _PyDataType_GET_ITEM_DATA((*fc).descr);
                let dd = _PyDataType_GET_ITEM_DATA((*fd).descr);
                if (*db).type_num != tn
                    || (*dc).type_num != tn
                    || (*dd).type_num != tn
                    || !is_native_byteorder((*db).byteorder as u8)
                    || !is_native_byteorder((*dc).byteorder as u8)
                    || !is_native_byteorder((*dd).byteorder as u8)
                {
                    return Matched4::Fallback;
                }
            }
            if tn == NPY_TYPES::NPY_DOUBLE as std::ffi::c_int {
                if n == 0 {
                    return Matched4::F64(&[], &[], &[], &[]);
                }
                let p_a = (*fa).data.cast::<f64>();
                let p_b = (*fb).data.cast::<f64>();
                let p_c = (*fc).data.cast::<f64>();
                let p_d = (*fd).data.cast::<f64>();
                if !(p_a.is_aligned() && p_b.is_aligned() && p_c.is_aligned() && p_d.is_aligned()) {
                    return Matched4::Fallback;
                }
                return Matched4::F64(
                    std::slice::from_raw_parts(p_a, n),
                    std::slice::from_raw_parts(p_b, n),
                    std::slice::from_raw_parts(p_c, n),
                    std::slice::from_raw_parts(p_d, n),
                );
            }
            if tn == NPY_TYPES::NPY_FLOAT as std::ffi::c_int {
                if n == 0 {
                    return Matched4::F32(&[], &[], &[], &[]);
                }
                let p_a = (*fa).data.cast::<f32>();
                let p_b = (*fb).data.cast::<f32>();
                let p_c = (*fc).data.cast::<f32>();
                let p_d = (*fd).data.cast::<f32>();
                if !(p_a.is_aligned() && p_b.is_aligned() && p_c.is_aligned() && p_d.is_aligned()) {
                    return Matched4::Fallback;
                }
                return Matched4::F32(
                    std::slice::from_raw_parts(p_a, n),
                    std::slice::from_raw_parts(p_b, n),
                    std::slice::from_raw_parts(p_c, n),
                    std::slice::from_raw_parts(p_d, n),
                );
            }
            return Matched4::Fallback;
        }
        if nd_a == 0 && (*fb).nd == 0 && (*fc).nd == 0 && (*fd).nd == 0 {
            let read0 = |f: *mut npyffi::PyArrayObject_fields| -> Option<f64> {
                let d = _PyDataType_GET_ITEM_DATA((*f).descr);
                if !is_native_byteorder((*d).byteorder as u8) {
                    return None;
                }
                let tn = (*d).type_num;
                if tn == NPY_TYPES::NPY_DOUBLE as std::ffi::c_int {
                    Some((*f).data.cast::<f64>().read_unaligned())
                } else if tn == NPY_TYPES::NPY_FLOAT as std::ffi::c_int {
                    Some(f64::from((*f).data.cast::<f32>().read_unaligned()))
                } else {
                    None
                }
            };
            if let (Some(va), Some(vb), Some(vc), Some(vd)) =
                (read0(fa), read0(fb), read0(fc), read0(fd))
            {
                return Matched4::AllZeroD(va, vb, vc, vd);
            }
        }
        Matched4::Fallback
    }
}

/// Fast non-aliasing 1-D `out=` check for a single `f64` output array of length `n`.
/// Returns `Some((arr, data_ptr))` iff `out_obj` is an exact 1-D C-contiguous aligned writeable
/// native `f64` ndarray of length `n` whose byte range is disjoint from all `in_ranges`.
/// Returns `None` on any mismatch or overlap so callers fall back to full `validate_out1`.
#[inline]
pub fn try_out1_1d_disjoint<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    n: usize,
    in_ranges: [(usize, usize); 4],
) -> Option<(Bound<'py, PyArrayDyn<f64>>, *mut f64)> {
    let arr_ty = pyarray_type_ptr(py);
    let po = out_obj.as_ptr();
    unsafe {
        if pyo3::ffi::Py_TYPE(po) != arr_ty {
            return None;
        }
        let fo = _PyArray_GET_ITEM_DATA(po.cast::<PyArrayObject>());
        if (*fo).nd != 1 || *(*fo).dimensions as usize != n {
            return None;
        }
        let req = NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_WRITEABLE;
        if ((*fo).flags & req) != req {
            return None;
        }
        let d = _PyDataType_GET_ITEM_DATA((*fo).descr);
        if (*d).type_num != NPY_TYPES::NPY_DOUBLE as std::ffi::c_int
            || !is_native_byteorder((*d).byteorder as u8)
        {
            return None;
        }
        let ptr = (*fo).data.cast::<f64>();
        if ptr.is_null() || !ptr.is_aligned() {
            return None;
        }
        if n > 0 {
            let o0 = ptr as usize;
            let o1 = o0.saturating_add(n.saturating_mul(8));
            for (a0, a1) in in_ranges {
                if o0 < a1 && a0 < o1 {
                    return None;
                }
            }
        }
        let arr = out_obj.clone().cast_into_unchecked::<PyArrayDyn<f64>>();
        Some((arr, ptr))
    }
}

/// Pair of validated non-aliasing 1-D `f64` output arrays with raw write pointers.
pub type Out2Disjoint<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    *mut f64,
    Bound<'py, PyArrayDyn<f64>>,
    *mut f64,
);

/// Fast non-aliasing 1-D `out=(o0, o1)` check for two `f64` output arrays of length `n`.
/// Returns `None` on any mismatch, overlap between `o0`/`o1`, or overlap with `in_ranges`
/// so callers fall back to full `validate_out2` + alias-copy handling.
#[inline]
pub fn try_out2_1d_disjoint<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    n: usize,
    in_ranges: [(usize, usize); 4],
) -> Option<Out2Disjoint<'py>> {
    let tup = out_obj.cast::<PyTuple>().ok()?;
    if tup.len() != 2 {
        return None;
    }
    let item0 = tup.get_item(0).ok()?;
    let item1 = tup.get_item(1).ok()?;
    if item0.as_ptr() == item1.as_ptr() {
        return None;
    }
    let (a0, p0) = try_out1_1d_disjoint(py, &item0, n, in_ranges)?;
    let (a1, p1) = try_out1_1d_disjoint(py, &item1, n, in_ranges)?;
    if n > 0 {
        let s0 = p0 as usize;
        let e0 = s0.saturating_add(n.saturating_mul(8));
        let s1 = p1 as usize;
        let e1 = s1.saturating_add(n.saturating_mul(8));
        if s0 < e1 && s1 < e0 {
            return None;
        }
    }
    Some((a0, p0, a1, p1))
}

/// Triple of validated non-aliasing 1-D `f64` output arrays with raw write pointers.
pub type Out3Disjoint<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    *mut f64,
    Bound<'py, PyArrayDyn<f64>>,
    *mut f64,
    Bound<'py, PyArrayDyn<f64>>,
    *mut f64,
);

/// Fast non-aliasing 1-D `out=(o0, o1, o2)` check for three `f64` output arrays of length `n`.
/// Returns `None` on any mismatch, pairwise overlap, or overlap with `in_ranges`
/// so callers fall back to full `validate_out3` + alias-copy handling.
#[inline]
pub fn try_out3_1d_disjoint<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    n: usize,
    in_ranges: [(usize, usize); 4],
) -> Option<Out3Disjoint<'py>> {
    let tup = out_obj.cast::<PyTuple>().ok()?;
    if tup.len() != 3 {
        return None;
    }
    let item0 = tup.get_item(0).ok()?;
    let item1 = tup.get_item(1).ok()?;
    let item2 = tup.get_item(2).ok()?;
    let p0_obj = item0.as_ptr();
    let p1_obj = item1.as_ptr();
    let p2_obj = item2.as_ptr();
    if p0_obj == p1_obj || p0_obj == p2_obj || p1_obj == p2_obj {
        return None;
    }
    let (a0, p0) = try_out1_1d_disjoint(py, &item0, n, in_ranges)?;
    let (a1, p1) = try_out1_1d_disjoint(py, &item1, n, in_ranges)?;
    let (a2, p2) = try_out1_1d_disjoint(py, &item2, n, in_ranges)?;
    if n > 0 {
        let bytes = n.saturating_mul(8);
        let r = [
            (p0 as usize, (p0 as usize).saturating_add(bytes)),
            (p1 as usize, (p1 as usize).saturating_add(bytes)),
            (p2 as usize, (p2 as usize).saturating_add(bytes)),
        ];
        if (r[0].0 < r[1].1 && r[1].0 < r[0].1)
            || (r[0].0 < r[2].1 && r[2].0 < r[0].1)
            || (r[1].0 < r[2].1 && r[2].0 < r[1].1)
        {
            return None;
        }
    }
    Some((a0, p0, a1, p1, a2, p2))
}

/// Compute contiguous byte range `[start, end)` for a typed slice.
#[inline(always)]
pub fn slice_byte_range<T>(s: &[T]) -> (usize, usize) {
    let start = s.as_ptr() as usize;
    let end = start.saturating_add(std::mem::size_of_val(s));
    (start, end)
}

/// Threshold above which single-threaded batches release the GIL via `py.detach`.
/// Below this (when running single-threaded), skipping `py.detach` avoids
/// acquire/release overhead on tiny `N = 10..1024` calls.
pub const DETACH_SERIAL_MIN_N: usize = 4096;

/// Release the GIL when executing in parallel or on large batches; run inline for tiny
/// single-threaded calls to minimize `N = 10, 100` latency.
#[inline]
pub fn maybe_detach<R: Send>(
    py: Python<'_>,
    n: usize,
    parallel: bool,
    parallel_threshold: usize,
    f: impl FnOnce() -> R + Send,
) -> R {
    let will_parallel = parallel && n >= parallel_threshold;
    if will_parallel || n >= DETACH_SERIAL_MIN_N {
        py.detach(f)
    } else {
        f()
    }
}

/// Resolve effective parallel flag from `(threads, parallel)` matching `dromic` semantics:
/// `threads == Some(1)` forces serial; `threads == Some(k > 1)` enables parallel;
/// `threads == None` honors `parallel`.
#[inline]
pub fn resolve_parallel(threads: Option<usize>, parallel: bool) -> bool {
    match threads {
        Some(1) => false,
        Some(_) => true,
        None => parallel,
    }
}

/// Mark a NumPy array read-only (`arr.flags.writeable = False`).
#[inline]
pub fn set_array_readonly<T: Element, D: numpy::ndarray::Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
) {
    // SAFETY: Clearing the WRITEABLE flag on a freshly created NumPy array we own
    // is the standard NumPy C-API operation (`PyArray_CLEARFLAGS`).
    unsafe {
        let fields = _PyArray_GET_ITEM_DATA(arr.as_array_ptr());
        (*fields).flags &= !NPY_ARRAY_WRITEABLE;
    }
}

/// Check whether a NumPy array has the `NPY_ARRAY_WRITEABLE` flag set.
#[inline]
pub fn is_array_writeable<T: Element, D: numpy::ndarray::Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
) -> bool {
    // SAFETY: `arr.as_array_ptr()` is a valid non-null `PyArrayObject*` while `arr` is alive.
    unsafe { ((*_PyArray_GET_ITEM_DATA(arr.as_array_ptr())).flags & NPY_ARRAY_WRITEABLE) != 0 }
}

/// Check whether a NumPy array has `NPY_ARRAY_ALIGNED` set and its data pointer satisfies
/// Rust's alignment requirement for `T`.
#[inline]
pub fn is_array_aligned<T: Element, D: numpy::ndarray::Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
) -> bool {
    // SAFETY: `arr.as_array_ptr()` is a valid non-null `PyArrayObject*` while `arr` is alive.
    let flag =
        unsafe { ((*_PyArray_GET_ITEM_DATA(arr.as_array_ptr())).flags & NPY_ARRAY_ALIGNED) != 0 };
    let ptr = arr.data();
    flag && !ptr.is_null() && ptr.is_aligned()
}

/// Copy `len` contiguous `T` elements from a potentially unaligned pointer into an aligned `Vec<T>`.
///
/// # Safety
/// `src` must point to `len * size_of::<T>()` initialized readable bytes.
#[inline]
pub unsafe fn copy_unaligned_vec<T: Copy>(src: *const T, len: usize) -> Vec<T> {
    let mut out = Vec::<T>::with_capacity(len);
    if len > 0 {
        // SAFETY: Byte-level copy has alignment 1 and never constructs misaligned `&[T]`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.cast::<u8>(),
                out.as_mut_ptr().cast::<u8>(),
                len * std::mem::size_of::<T>(),
            );
            out.set_len(len);
        }
    }
    out
}

/// Append `len` contiguous `f64` elements from a potentially unaligned pointer into `dst`.
///
/// # Safety
/// `src` must point to `len * 8` initialized readable bytes.
#[inline]
unsafe fn extend_unaligned_f64(src: *const f64, len: usize, dst: &mut Vec<f64>) {
    if len == 0 {
        return;
    }
    let old_len = dst.len();
    dst.reserve(len);
    // SAFETY: Byte-level copy has alignment 1 and never constructs misaligned `&[f64]`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            src.cast::<u8>(),
            dst.as_mut_ptr().add(old_len).cast::<u8>(),
            len * std::mem::size_of::<f64>(),
        );
        dst.set_len(old_len + len);
    }
}

/// Append `len` contiguous `f32` elements (widened to `f64`) from a potentially unaligned pointer.
///
/// # Safety
/// `src` must point to `len * 4` initialized readable bytes.
#[inline]
unsafe fn extend_unaligned_f32_to_f64(src: *const f32, len: usize, dst: &mut Vec<f64>) {
    if len == 0 {
        return;
    }
    if src.is_aligned() {
        let s = unsafe { std::slice::from_raw_parts(src, len) };
        dst.extend(s.iter().map(|&v| f64::from(v)));
    } else {
        let base = src.cast::<u8>();
        dst.reserve(len);
        for i in 0..len {
            let v = unsafe { base.add(i * 4).cast::<f32>().read_unaligned() };
            dst.push(f64::from(v));
        }
    }
}

/// Format a Rust slice of dimensions as a Python tuple string, e.g. `(3,)` or `(3, 4)`.
pub fn format_shape(shape: &[usize]) -> String {
    match shape.len() {
        0 => "()".to_owned(),
        1 => format!("({},)", shape[0]),
        _ => {
            let mut s = String::from("(");
            for (i, &d) in shape.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&d.to_string());
            }
            s.push(')');
            s
        }
    }
}

/// Compute the exact half-open byte interval `[start, end)` covered by a NumPy array
/// (identical to `numpy.lib.array_utils.byte_bounds`), handling negative and zero strides.
/// Returns `None` if the array has zero elements.
#[inline]
pub fn compute_byte_bounds(
    data: *const u8,
    shape: &[usize],
    strides: &[isize],
    itemsize: usize,
) -> Option<(usize, usize)> {
    if itemsize == 0 || shape.contains(&0) {
        return None;
    }
    let mut lo: isize = 0;
    let mut hi: isize = 0;
    for (&dim, &stride) in shape.iter().zip(strides.iter()) {
        if dim > 1 {
            let span = (dim as isize - 1).saturating_mul(stride);
            if span < 0 {
                lo = lo.saturating_add(span);
            } else {
                hi = hi.saturating_add(span);
            }
        }
    }
    let base = data as usize;
    let start = base.wrapping_add_signed(lo);
    let end = base.wrapping_add_signed(hi).saturating_add(itemsize);
    Some((start, end))
}

/// Compute the half-open byte range `[start, end)` for a typed `PyArray`.
#[inline]
pub fn typed_byte_bounds<T: Element, D: numpy::ndarray::Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
) -> Option<(usize, usize)> {
    let data = arr.data() as *const u8;
    compute_byte_bounds(data, arr.shape(), arr.strides(), std::mem::size_of::<T>())
}

/// Return `true` iff two optional half-open byte intervals overlap.
#[inline]
pub fn bounds_overlap(a: Option<(usize, usize)>, b: Option<(usize, usize)>) -> bool {
    match (a, b) {
        (Some((a0, a1)), Some((b0, b1))) => a0 < b1 && b0 < a1,
        _ => false,
    }
}

/// Return `true` iff `a` overlaps any interval in `outs`.
#[inline]
pub fn overlaps_any(a: Option<(usize, usize)>, outs: &[Option<(usize, usize)>]) -> bool {
    outs.iter().any(|&ob| bounds_overlap(a, ob))
}

/// Allocate an uninitialized C-contiguous `f64` NumPy array of `shape`.
#[inline]
pub fn alloc_f64_dyn<'py>(py: Python<'py>, shape: &[usize]) -> Bound<'py, PyArrayDyn<f64>> {
    // SAFETY: Caller populates every element before exposing the array to Python.
    unsafe { PyArrayDyn::<f64>::new(py, IxDyn(shape), false) }
}

/// Allocate an uninitialized C-contiguous 1-D `f64` NumPy array of length `n`.
/// Uses cached `PyArray_Type` and `NPY_DOUBLE` descriptor pointers to eliminate
/// per-call `PyArray_DescrFromType` and `PyOnceLock` C-API lookup overhead.
#[inline]
pub fn alloc_f64_1d<'py>(py: Python<'py>, n: usize) -> Bound<'py, PyArray1<f64>> {
    let mut dim: npyffi::npy_intp = n as npyffi::npy_intp;
    let arr_ty = pyarray_type_ptr(py);
    let descr = f64_descr_ptr(py);
    // SAFETY: `PyArray_NewFromDescr` steals one reference to `descr`; we increment the refcount
    // first. Caller populates all `n` elements before exposing the array to Python.
    unsafe {
        pyo3::ffi::Py_INCREF(descr.cast());
        let ptr = npyffi::PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            arr_ty,
            descr,
            1,
            &raw mut dim,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
        );
        Bound::from_owned_ptr(py, ptr).cast_into_unchecked()
    }
}

/// Pair of dynamic `f64` NumPy arrays returned by 2-output kernels.
pub type F64ArrayPair<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>);

/// Triple of dynamic `f64` NumPy arrays returned by 3-output geodesic kernels.
pub type F64ArrayTriple<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
);

/// Quadruple of dynamic `f64` NumPy arrays returned by 4-output intersection kernels.
pub type F64ArrayQuad<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
);

/// 8-tuple of dynamic `f64` NumPy arrays returned by full differential geodesic inverse batches.
pub type F64ArrayOctet<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
);

/// Triple `(leg_idx, xtd, atd)` returned by native `*_nearest_on_path` batch kernels.
pub type NearestPathTriple<'py> = (
    Bound<'py, PyArray1<isize>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Pair of 1-D `isize` (`intp`) and `f64` NumPy arrays returned by spatial queries.
pub type IdxDistPair<'py> = (Bound<'py, PyArray1<isize>>, Bound<'py, PyArray1<f64>>);

/// Pair of 1-D `isize` (`intp`) NumPy arrays returned by candidate prefilters.
pub type IdxPair<'py> = (Bound<'py, PyArray1<isize>>, Bound<'py, PyArray1<isize>>);

/// Allocate an uninitialized C-contiguous 1-D `isize` (`np.intp`) NumPy array of length `n`.
#[inline]
pub fn alloc_isize_1d<'py>(py: Python<'py>, n: usize) -> Bound<'py, PyArray1<isize>> {
    // SAFETY: Caller populates all `n` elements before exposing the array to Python.
    unsafe { PyArray1::<isize>::new(py, [n], false) }
}

/// Obtain a mutable `&mut [isize]` slice to a newly allocated 1-D `PyArray1<isize>`.
///
/// # Safety
/// Caller MUST ensure `arr` is C-contiguous, writeable, and disjoint from all active slices.
#[inline]
#[allow(clippy::mut_from_ref)]
pub unsafe fn out_isize_1d_as_slice_mut<'a>(
    arr: &'a Bound<'_, PyArray1<isize>>,
    len: usize,
) -> &'a mut [isize] {
    if len == 0 {
        return &mut [];
    }
    let ptr = arr.data();
    assert!(
        ptr.is_aligned(),
        "out_isize_1d_as_slice_mut requires aligned isize buffer"
    );
    unsafe { std::slice::from_raw_parts_mut(ptr, len) }
}

/// Allocate an uninitialized C-contiguous 2-D `f64` NumPy array of shape `(rows, cols)`.
#[inline]
pub fn alloc_f64_2d<'py>(py: Python<'py>, rows: usize, cols: usize) -> Bound<'py, PyArray2<f64>> {
    // SAFETY: Caller populates every element before exposing the array to Python.
    unsafe { PyArray2::<f64>::new(py, [rows, cols], false) }
}

/// Validate a single `out=` buffer; `dtype_type_error` selects `TypeError` (geodesic /
/// cross-track convention) vs `ValueError` (rhumb convention) on non-`float64` dtypes.
fn validate_out1_impl<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
    dtype_type_error: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let untyped = out_obj.cast::<PyUntypedArray>().map_err(|_| {
        let ty_name = out_obj
            .get_type()
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|_| "unknown".to_owned());
        PyTypeError::new_err(format!("out must be a numpy.ndarray, got {ty_name}."))
    })?;
    let f64_dt = f64::get_dtype(py);
    if !untyped.dtype().is_equiv_to(&f64_dt) {
        let msg = format!("out must have dtype float64, got {}.", untyped.dtype());
        return Err(if dtype_type_error {
            PyTypeError::new_err(msg)
        } else {
            PyValueError::new_err(msg)
        });
    }
    let arr = out_obj.cast::<PyArrayDyn<f64>>().map_err(|_| {
        let msg = "out must have native float64 dtype.";
        if dtype_type_error {
            PyTypeError::new_err(msg)
        } else {
            PyValueError::new_err(msg)
        }
    })?;
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err("out must be C-contiguous."));
    }
    if !is_array_writeable(arr) {
        return Err(PyValueError::new_err("out must be writeable."));
    }
    if arr.shape() != expected_shape {
        return Err(PyValueError::new_err(format!(
            "out shape {} does not match expected shape {}.",
            format_shape(arr.shape()),
            format_shape(expected_shape)
        )));
    }
    Ok(arr.clone())
}

/// Validate a single `out=` buffer matching `dromic._rhumb_numpy._validate_out1`.
pub fn validate_out1<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    validate_out1_impl(py, out_obj, expected_shape, false)
}

/// Validate a single `out=` buffer matching `dromic._geodesic._check_out_array` (`TypeError` on dtype).
pub fn validate_out1_geod<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    validate_out1_impl(py, out_obj, expected_shape, true)
}

fn validate_out2_impl<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
    dtype_type_error: bool,
) -> PyResult<F64ArrayPair<'py>> {
    let (item0, item1) = if let Ok(tup) = out_obj.cast::<PyTuple>() {
        if tup.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "out must contain exactly 2 arrays, got {}.",
                tup.len()
            )));
        }
        (tup.get_item(0)?, tup.get_item(1)?)
    } else if let Ok(lst) = out_obj.cast::<PyList>() {
        if lst.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "out must contain exactly 2 arrays, got {}.",
                lst.len()
            )));
        }
        (lst.get_item(0)?, lst.get_item(1)?)
    } else {
        return Err(PyTypeError::new_err(
            "out must be a 2-tuple of float64 ndarrays.",
        ));
    };
    let out0 = validate_out1_impl(py, &item0, expected_shape, dtype_type_error)?;
    let out1 = validate_out1_impl(py, &item1, expected_shape, dtype_type_error)?;
    if out0.as_ptr() == out1.as_ptr()
        || bounds_overlap(typed_byte_bounds(&out0), typed_byte_bounds(&out1))
    {
        return Err(PyValueError::new_err(
            "out buffers must not share memory with each other.",
        ));
    }
    Ok((out0, out1))
}

/// Validate a 2-tuple (or 2-list) `out=(out0, out1)` matching `dromic._rhumb_numpy._validate_out2`.
pub fn validate_out2<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
) -> PyResult<F64ArrayPair<'py>> {
    validate_out2_impl(py, out_obj, expected_shape, false)
}

/// Validate a 2-tuple (or 2-list) `out=(out0, out1)` matching `dromic._geodesic._check_out_tuple`.
pub fn validate_out2_geod<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
) -> PyResult<F64ArrayPair<'py>> {
    validate_out2_impl(py, out_obj, expected_shape, true)
}

/// Validate a 3-tuple (or 3-list) `out=(out0, out1, out2)` matching `_geodesic._check_out_tuple`.
pub fn validate_out3<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
) -> PyResult<F64ArrayTriple<'py>> {
    let (item0, item1, item2) = if let Ok(tup) = out_obj.cast::<PyTuple>() {
        if tup.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "out must contain exactly 3 arrays, got {}.",
                tup.len()
            )));
        }
        (tup.get_item(0)?, tup.get_item(1)?, tup.get_item(2)?)
    } else if let Ok(lst) = out_obj.cast::<PyList>() {
        if lst.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "out must contain exactly 3 arrays, got {}.",
                lst.len()
            )));
        }
        (lst.get_item(0)?, lst.get_item(1)?, lst.get_item(2)?)
    } else {
        return Err(PyTypeError::new_err(
            "out must be a 3-tuple of float64 ndarrays.",
        ));
    };
    let out0 = validate_out1_impl(py, &item0, expected_shape, true)?;
    let out1 = validate_out1_impl(py, &item1, expected_shape, true)?;
    let out2 = validate_out1_impl(py, &item2, expected_shape, true)?;
    let b0 = typed_byte_bounds(&out0);
    let b1 = typed_byte_bounds(&out1);
    let b2 = typed_byte_bounds(&out2);
    if out0.as_ptr() == out1.as_ptr()
        || out0.as_ptr() == out2.as_ptr()
        || out1.as_ptr() == out2.as_ptr()
        || bounds_overlap(b0, b1)
        || bounds_overlap(b0, b2)
        || bounds_overlap(b1, b2)
    {
        return Err(PyValueError::new_err(
            "out buffers must not share memory with each other.",
        ));
    }
    Ok((out0, out1, out2))
}

/// Compute NumPy broadcast shape of an arbitrary slice of shapes and total element count.
pub fn broadcast_shape_many(shapes: &[&[usize]]) -> PyResult<(Vec<usize>, usize)> {
    if shapes.is_empty() {
        return Ok((Vec::new(), 1));
    }
    let first = shapes[0];
    if shapes[1..].iter().all(|&s| s == first) {
        let mut n: usize = 1;
        for &d in first {
            n = n
                .checked_mul(d)
                .ok_or_else(|| PyValueError::new_err("Broadcast output size overflows usize."))?;
        }
        return Ok((first.to_vec(), n));
    }
    let ndim = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; ndim];
    for &s in shapes {
        let off = ndim - s.len();
        for (i, &d) in s.iter().enumerate() {
            let cur = out[off + i];
            if cur == 1 {
                out[off + i] = d;
            } else if d != 1 && d != cur {
                return Err(PyValueError::new_err(
                    "shape mismatch: objects cannot be broadcast to a single shape.",
                ));
            }
        }
    }
    let mut n: usize = 1;
    for &d in &out {
        n = n
            .checked_mul(d)
            .ok_or_else(|| PyValueError::new_err("Broadcast output size overflows usize."))?;
    }
    Ok((out, n))
}

/// Alignment-safe mutable view over a validated C-contiguous writeable `f64` NumPy output array.
///
/// Borrows `&mut [f64]` directly (zero-copy) when aligned, or stages into an aligned `Vec<f64>`
/// and copies the bytes back via `ptr::copy_nonoverlapping` (`*mut u8`, alignment 1) on drop
/// when the underlying NumPy buffer is unaligned.
pub enum OutBuf<'a> {
    Direct(&'a mut [f64]),
    Staged { dst: *mut u8, buf: Vec<f64> },
}

impl<'a> OutBuf<'a> {
    /// Create an alignment-safe mutable view over a validated C-contiguous writeable `PyArrayDyn<f64>`.
    ///
    /// # Safety
    /// Caller MUST ensure:
    /// 1. `arr` is C-contiguous and writeable (verified by `validate_out1` or newly allocated)
    ///    and has at least `len` elements.
    /// 2. No active shared or mutable Rust references alias `arr`'s backing memory (all aliased
    ///    inputs must already have been copied into owned `Vec`s, and multiple outputs proven disjoint).
    #[inline]
    pub unsafe fn from_dyn(arr: &'a Bound<'_, PyArrayDyn<f64>>, len: usize) -> Self {
        if len == 0 {
            return Self::Direct(&mut []);
        }
        let ptr = arr.data();
        if ptr.is_aligned() {
            // SAFETY: Verified aligned, C-contiguous, writeable, and disjoint.
            Self::Direct(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
        } else {
            Self::Staged {
                dst: ptr.cast::<u8>(),
                buf: vec![0.0; len],
            }
        }
    }

    /// Create an alignment-safe mutable view over a validated C-contiguous writeable 1-D `PyArray1<f64>`.
    ///
    /// # Safety
    /// Caller MUST ensure `arr` is C-contiguous, writeable, has at least `len` elements, and is
    /// disjoint from all active shared/mutable borrows.
    #[inline]
    pub unsafe fn from_1d(arr: &'a Bound<'_, PyArray1<f64>>, len: usize) -> Self {
        if len == 0 {
            return Self::Direct(&mut []);
        }
        let ptr = arr.data();
        if ptr.is_aligned() {
            // SAFETY: Verified aligned, C-contiguous, writeable, and disjoint.
            Self::Direct(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
        } else {
            Self::Staged {
                dst: ptr.cast::<u8>(),
                buf: vec![0.0; len],
            }
        }
    }

    /// Borrow the aligned mutable `&mut [f64]` slice for kernel execution.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        match self {
            Self::Direct(s) => s,
            Self::Staged { buf, .. } => buf.as_mut_slice(),
        }
    }
}

impl Drop for OutBuf<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Self::Staged { dst, buf } = self {
            // SAFETY: `dst` points to `buf.len() * 8` valid writeable bytes of the validated
            // C-contiguous `out=` array; `u8` copy has alignment 1.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf.as_ptr().cast::<u8>(),
                    *dst,
                    buf.len() * std::mem::size_of::<f64>(),
                );
            }
        }
    }
}

/// Obtain a mutable `&mut [f64]` slice to a freshly allocated, aligned, C-contiguous `PyArrayDyn<f64>`.
///
/// For user-provided `out=` arrays (which may be unaligned), use [`OutBuf::from_dyn`] instead.
///
/// # Safety
/// Caller MUST ensure:
/// 1. `arr` is aligned, C-contiguous, and writeable (e.g., freshly allocated via `alloc_f64_dyn`).
/// 2. No active shared or mutable Rust references alias `arr`'s backing memory.
#[inline]
#[allow(clippy::mut_from_ref)]
pub unsafe fn out_as_slice_mut<'a>(
    arr: &'a Bound<'_, PyArrayDyn<f64>>,
    len: usize,
) -> &'a mut [f64] {
    if len == 0 {
        return &mut [];
    }
    let ptr = arr.data();
    assert!(
        ptr.is_aligned(),
        "out_as_slice_mut requires aligned f64 buffer; use OutBuf::from_dyn for user out="
    );
    // SAFETY: Checked by caller invariants and alignment assertion above.
    unsafe { std::slice::from_raw_parts_mut(ptr, len) }
}

/// Zero-copy scalar, `f64`, or `f32` NumPy input handle.
pub enum FloatInput<'py> {
    Scalar(f64),
    F64(Bound<'py, PyArrayDyn<f64>>),
    F32(Bound<'py, PyArrayDyn<f32>>),
}

impl<'py> FloatInput<'py> {
    /// Extract a `FloatInput` with zero copies for native `float64`/`float32` ndarrays and
    /// Python/NumPy scalar numbers (avoiding `py.import("numpy")` on mixed scalar+array calls),
    /// falling back to `numpy.asarray(obj, dtype=float64)` for other dtypes or array-likes.
    #[inline]
    pub fn from_py(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(a) = obj.cast::<PyArrayDyn<f64>>() {
            return Ok(Self::F64(a.clone()));
        }
        if let Ok(a) = obj.cast::<PyArrayDyn<f32>>() {
            return Ok(Self::F32(a.clone()));
        }
        if !obj.is_instance_of::<PyUntypedArray>()
            && let Ok(v) = obj.extract::<f64>()
        {
            return Ok(Self::Scalar(v));
        }
        let np = py.import("numpy")?;
        let coerced = np.call_method1("asarray", (obj, f64::get_dtype(py)))?;
        let arr = coerced
            .cast::<PyArrayDyn<f64>>()
            .map_err(|_| PyTypeError::new_err("Failed to coerce input to float64 ndarray."))?;
        Ok(Self::F64(arr.clone()))
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Scalar(_) => &[],
            Self::F64(a) => a.shape(),
            Self::F32(a) => a.shape(),
        }
    }

    #[inline]
    pub fn strides(&self) -> &[isize] {
        match self {
            Self::Scalar(_) => &[],
            Self::F64(a) => a.strides(),
            Self::F32(a) => a.strides(),
        }
    }

    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape().len()
    }

    #[inline]
    pub fn size(&self) -> usize {
        match self {
            Self::Scalar(_) => 1,
            Self::F64(a) => a.len(),
            Self::F32(a) => a.len(),
        }
    }

    #[inline]
    pub fn is_f32(&self) -> bool {
        matches!(self, Self::F32(_))
    }

    #[inline]
    pub fn is_c_contiguous(&self) -> bool {
        match self {
            Self::Scalar(_) => true,
            Self::F64(a) => a.is_c_contiguous(),
            Self::F32(a) => a.is_c_contiguous(),
        }
    }

    #[inline]
    pub fn is_aligned(&self) -> bool {
        match self {
            Self::Scalar(_) => true,
            Self::F64(a) => is_array_aligned(a),
            Self::F32(a) => is_array_aligned(a),
        }
    }

    #[inline]
    pub fn byte_bounds(&self) -> Option<(usize, usize)> {
        match self {
            Self::Scalar(_) => None,
            Self::F64(a) => typed_byte_bounds(a),
            Self::F32(a) => typed_byte_bounds(a),
        }
    }

    /// True if this input is a scalar / 0-D / size-1 / stride-0 broadcast constant.
    #[inline]
    pub fn is_constant(&self) -> bool {
        if matches!(self, Self::Scalar(_)) {
            return true;
        }
        let sz = self.size();
        sz == 1 || (sz > 0 && self.strides().iter().all(|&s| s == 0))
    }

    /// Read element `[0, 0, ...]` as `f64` (caller guarantees `size() > 0`).
    #[inline]
    pub fn first_f64(&self) -> f64 {
        match self {
            Self::Scalar(v) => *v,
            Self::F64(a) => unsafe { a.data().read_unaligned() },
            Self::F32(a) => unsafe { f64::from(a.data().read_unaligned()) },
        }
    }

    /// Borrow `&[f64]` directly if aligned C-contiguous `f64` and disjoint from `out_bounds`,
    /// otherwise copy into an owned aligned `Vec<f64>`. Requires `self.shape() == out_shape` or
    /// broadcasts `self` to `out_shape`.
    pub fn materialize_f64<'a>(
        &'a self,
        out_shape: &[usize],
        out_len: usize,
        out_bounds: &[Option<(usize, usize)>],
    ) -> CowSlice<'a, f64> {
        if out_len == 0 {
            return CowSlice::Borrowed(&[]);
        }
        if let Self::Scalar(v) = self {
            return if out_len == 1 {
                CowSlice::Borrowed(std::slice::from_ref(v))
            } else {
                CowSlice::Owned(vec![*v; out_len])
            };
        }
        let same_shape = self.shape() == out_shape;
        let aliased = overlaps_any(self.byte_bounds(), out_bounds);
        if same_shape
            && self.is_c_contiguous()
            && self.is_aligned()
            && !aliased
            && let Self::F64(a) = self
        {
            // SAFETY: `a` is aligned C-contiguous `f64` of length `out_len` and disjoint from outputs.
            let slice = unsafe { std::slice::from_raw_parts(a.data(), out_len) };
            return CowSlice::Borrowed(slice);
        }
        let mut buf = take_scratch_f64(out_len);
        if same_shape && self.is_c_contiguous() {
            match self {
                Self::Scalar(_) => unreachable!(),
                Self::F64(a) => {
                    // SAFETY: `a` is C-contiguous of length `out_len`; bytewise copy is alignment-safe.
                    unsafe { extend_unaligned_f64(a.data(), out_len, &mut buf) };
                }
                Self::F32(a) => {
                    // SAFETY: `a` is C-contiguous of length `out_len`; alignment-safe widening read.
                    unsafe { extend_unaligned_f32_to_f64(a.data(), out_len, &mut buf) };
                }
            }
            return CowSlice::Pooled(buf, return_scratch_f64);
        }
        if self.is_constant() {
            buf.resize(out_len, self.first_f64());
            return CowSlice::Pooled(buf, return_scratch_f64);
        }
        // Fast detached + Rayon 1-D strided gather/deinterleave (e.g. `pts[:, 0]` / `pts[:, 1]`
        // with stride 16, negative strides `arr[::-1]`, or unaligned strided views).
        // Uses thread-local pooled scratch buffers to avoid repeated Windows `VirtualAlloc`
        // page-fault overhead on >512 KiB buffers.
        if same_shape && out_shape.len() == 1 {
            let gather_opts = dromic_core::pool::ExecOpts {
                parallel: default_exec_opts().parallel,
                parallel_threshold: 32_768,
                threads: None,
            };
            let dst_addr = buf.as_mut_ptr() as usize;
            match self {
                Self::Scalar(_) => unreachable!(),
                Self::F64(a) => {
                    let base_addr = a.data() as usize;
                    let st0 = a.strides()[0];
                    let py = a.py();
                    maybe_detach(
                        py,
                        out_len,
                        gather_opts.parallel,
                        gather_opts.parallel_threshold,
                        || {
                            // SAFETY: `a` remains alive across `detach`; `buf` has capacity
                            // `out_len` and disjoint chunks `[lo..hi)` are written exactly once.
                            unsafe {
                                gather_strided_1d_f64(
                                    base_addr,
                                    st0,
                                    dst_addr,
                                    out_len,
                                    gather_opts,
                                );
                            }
                        },
                    );
                }
                Self::F32(a) => {
                    let base_addr = a.data() as usize;
                    let st0 = a.strides()[0];
                    let py = a.py();
                    maybe_detach(
                        py,
                        out_len,
                        gather_opts.parallel,
                        gather_opts.parallel_threshold,
                        || {
                            // SAFETY: `a` remains alive across `detach`; `buf` has capacity
                            // `out_len` and disjoint chunks `[lo..hi)` are written exactly once.
                            unsafe {
                                gather_strided_1d_f32_to_f64(
                                    base_addr,
                                    st0,
                                    dst_addr,
                                    out_len,
                                    gather_opts,
                                );
                            }
                        },
                    );
                }
            }
            // SAFETY: every index `0..out_len` was initialized above.
            unsafe { buf.set_len(out_len) };
            return CowSlice::Pooled(buf, return_scratch_f64);
        }
        broadcast_copy_to_f64(self, out_shape, out_len, &mut buf);
        CowSlice::Pooled(buf, return_scratch_f64)
    }

    /// Borrow `&[f32]` directly if aligned C-contiguous `f32`, same shape, and disjoint from
    /// `out_bounds`, otherwise copy into an owned aligned `Vec<f32>`. Caller guarantees
    /// `self.is_f32()`, `self.shape() == out_shape`, and `self.is_c_contiguous()`.
    #[inline]
    pub fn borrow_or_copy_f32<'a>(
        &'a self,
        out_len: usize,
        out_bounds: &[Option<(usize, usize)>],
    ) -> CowSlice<'a, f32> {
        let Self::F32(a) = self else {
            unreachable!("borrow_or_copy_f32 called on non-F32 input");
        };
        if out_len == 0 {
            return CowSlice::Borrowed(&[]);
        }
        if is_array_aligned(a) && !overlaps_any(typed_byte_bounds(a), out_bounds) {
            // SAFETY: `a` is aligned C-contiguous `f32` of length `out_len` and disjoint from outputs.
            let s = unsafe { std::slice::from_raw_parts(a.data(), out_len) };
            CowSlice::Borrowed(s)
        } else {
            // SAFETY: `a` is C-contiguous `f32` of length `out_len`; bytewise copy is alignment-safe.
            CowSlice::Owned(unsafe { copy_unaligned_vec(a.data(), out_len) })
        }
    }

    /// Extract a length-`m` vector if this input varies ONLY along axis 0 of `(m, k)`
    /// (i.e. shape `(m, 1)` or `(m, k)` with `strides[1] == 0`, or a constant).
    pub fn extract_axis0_f64(
        &self,
        m: usize,
        out_bounds: &[Option<(usize, usize)>],
    ) -> Option<CowSlice<'_, f64>> {
        if m == 0 {
            return Some(CowSlice::Borrowed(&[]));
        }
        let sh = self.shape();
        let st = self.strides();
        if self.is_constant() {
            return Some(CowSlice::Owned(vec![self.first_f64(); m]));
        }
        if sh.len() == 2 && sh[0] == m && (sh[1] == 1 || st[1] == 0) {
            let stride0 = st[0];
            if let Self::F64(a) = self
                && stride0 == 8
                && !a.data().is_null()
                && a.data().is_aligned()
                && !overlaps_any(typed_byte_bounds(a), out_bounds)
            {
                // SAFETY: aligned pointer, stride 8 bytes along axis 0, length m, disjoint from outputs.
                let s = unsafe { std::slice::from_raw_parts(a.data(), m) };
                return Some(CowSlice::Borrowed(s));
            }
            let mut buf = Vec::with_capacity(m);
            match self {
                Self::Scalar(_) => unreachable!(),
                Self::F64(a) => {
                    let base = a.data() as *const u8;
                    for i in 0..m {
                        let ptr = unsafe { base.offset((i as isize) * stride0).cast::<f64>() };
                        buf.push(unsafe { ptr.read_unaligned() });
                    }
                }
                Self::F32(a) => {
                    let base = a.data() as *const u8;
                    for i in 0..m {
                        let ptr = unsafe { base.offset((i as isize) * stride0).cast::<f32>() };
                        buf.push(f64::from(unsafe { ptr.read_unaligned() }));
                    }
                }
            }
            return Some(CowSlice::Owned(buf));
        }
        None
    }

    /// Extract a length-`k` vector if this input varies ONLY along axis 1 of `(m, k)`
    /// (i.e. shape `(k,)`, `(1, k)`, `(m, k)` with `strides[0] == 0`, or a constant).
    pub fn extract_axis1_f64(
        &self,
        k: usize,
        out_bounds: &[Option<(usize, usize)>],
    ) -> Option<CowSlice<'_, f64>> {
        if k == 0 {
            return Some(CowSlice::Borrowed(&[]));
        }
        let sh = self.shape();
        let st = self.strides();
        if self.is_constant() {
            return Some(CowSlice::Owned(vec![self.first_f64(); k]));
        }
        let stride_k = if sh.len() == 1 && sh[0] == k {
            st[0]
        } else if sh.len() == 2 && sh[1] == k && (sh[0] == 1 || st[0] == 0) {
            st[1]
        } else {
            return None;
        };
        if let Self::F64(a) = self
            && stride_k == 8
            && !a.data().is_null()
            && a.data().is_aligned()
            && !overlaps_any(typed_byte_bounds(a), out_bounds)
        {
            // SAFETY: aligned pointer, stride 8 bytes along axis 1, length k, disjoint from outputs.
            let s = unsafe { std::slice::from_raw_parts(a.data(), k) };
            return Some(CowSlice::Borrowed(s));
        }
        let mut buf = Vec::with_capacity(k);
        match self {
            Self::Scalar(_) => unreachable!(),
            Self::F64(a) => {
                let base = a.data() as *const u8;
                for j in 0..k {
                    let ptr = unsafe { base.offset((j as isize) * stride_k).cast::<f64>() };
                    buf.push(unsafe { ptr.read_unaligned() });
                }
            }
            Self::F32(a) => {
                let base = a.data() as *const u8;
                for j in 0..k {
                    let ptr = unsafe { base.offset((j as isize) * stride_k).cast::<f32>() };
                    buf.push(f64::from(unsafe { ptr.read_unaligned() }));
                }
            }
        }
        Some(CowSlice::Owned(buf))
    }
}

/// Borrowed-or-owned contiguous slice (Send + Sync for `py.detach`).
/// Maximum number of cached `f64` scratch buffers per thread (4 covers all 4 inputs of a batch call).
const MAX_POOLED_F64_BUFFERS: usize = 4;
/// Maximum element capacity per cached scratch buffer (`1_048_576` = 8 MiB).
const MAX_POOLED_F64_CAP: usize = 1_048_576;

thread_local! {
    static SCRATCH_F64_POOL: std::cell::RefCell<Vec<Vec<f64>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn take_scratch_f64(min_cap: usize) -> Vec<f64> {
    if min_cap <= MAX_POOLED_F64_CAP
        && let Ok(Some(mut v)) = SCRATCH_F64_POOL.try_with(|cell| {
            let mut pool = cell.try_borrow_mut().ok()?;
            // Prefer a buffer that already has >= `min_cap` capacity to avoid realloc/page-fault.
            if let Some(pos) = pool.iter().position(|b| b.capacity() >= min_cap) {
                Some(pool.swap_remove(pos))
            } else {
                pool.pop()
            }
        })
    {
        v.clear();
        if v.capacity() < min_cap {
            v.reserve_exact(min_cap - v.len());
        }
        return v;
    }
    Vec::with_capacity(min_cap)
}

#[inline]
fn return_scratch_f64(mut v: Vec<f64>) {
    let cap = v.capacity();
    if cap > 0 && cap <= MAX_POOLED_F64_CAP {
        v.clear();
        let _ = SCRATCH_F64_POOL.try_with(|cell| {
            if let Ok(mut pool) = cell.try_borrow_mut()
                && pool.len() < MAX_POOLED_F64_BUFFERS
            {
                pool.push(v);
            }
        });
    }
}

/// Borrowed, owned, or thread-local pooled contiguous slice (eliminates redundant copies and
/// repeated OS page faults on large strided inputs).
pub enum CowSlice<'a, T> {
    Borrowed(&'a [T]),
    Owned(Vec<T>),
    Pooled(Vec<T>, fn(Vec<T>)),
}

impl<'a, T> CowSlice<'a, T> {
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) | Self::Pooled(v, _) => v.as_slice(),
        }
    }
}

impl<T> Drop for CowSlice<'_, T> {
    #[inline]
    fn drop(&mut self) {
        if let Self::Pooled(v, ret) = self {
            let taken = std::mem::take(v);
            ret(taken);
        }
    }
}

/// Compute NumPy broadcast shape of 4 shapes and total element count.
pub fn broadcast_shape4(
    s0: &[usize],
    s1: &[usize],
    s2: &[usize],
    s3: &[usize],
) -> PyResult<(Vec<usize>, usize)> {
    // Fast path: identical shapes (99% case)
    if s0 == s1 && s0 == s2 && s0 == s3 {
        let mut n: usize = 1;
        for &d in s0 {
            n = n
                .checked_mul(d)
                .ok_or_else(|| PyValueError::new_err("Broadcast output size overflows usize."))?;
        }
        return Ok((s0.to_vec(), n));
    }
    let ndim = s0.len().max(s1.len()).max(s2.len()).max(s3.len());
    let mut out = vec![1usize; ndim];
    for s in [s0, s1, s2, s3] {
        let off = ndim - s.len();
        for (i, &d) in s.iter().enumerate() {
            let cur = out[off + i];
            if cur == 1 {
                out[off + i] = d;
            } else if d != 1 && d != cur {
                return Err(PyValueError::new_err(format!(
                    "shape mismatch: objects cannot be broadcast to a single shape ({}, {}, {}, {}).",
                    format_shape(s0),
                    format_shape(s1),
                    format_shape(s2),
                    format_shape(s3),
                )));
            }
        }
    }
    let mut n: usize = 1;
    for &d in &out {
        n = n
            .checked_mul(d)
            .ok_or_else(|| PyValueError::new_err("Broadcast output size overflows usize."))?;
    }
    Ok((out, n))
}

/// Alignment-safe 1-D strided `f64` gather/deinterleave into uninitialized `dst_addr[0..len]`.
///
/// Specializes stride `16` (interleaved `(N, 2)` slices `pts[:, 0]` / `pts[:, 1]`) with a 4x-unrolled
/// loop that LLVM vectorizes cleanly, and runs in parallel across Rayon chunks for large `len`
/// (all loads use `read_unaligned` to uphold v0.8.0 alignment-safety guarantees).
///
/// # Safety
/// `base_addr + i * st0` must be readable as 8 bytes for all `0 <= i < len`, and `dst_addr` must
/// point to writable, aligned `f64` storage of at least `len` elements disjoint from the source.
#[inline]
unsafe fn gather_strided_1d_f64(
    base_addr: usize,
    st0: isize,
    dst_addr: usize,
    len: usize,
    opts: dromic_core::pool::ExecOpts,
) {
    dromic_core::pool::for_each_aligned_chunk(len, 64, opts, move |lo, hi| {
        let base = base_addr as *const u8;
        let dst = dst_addr as *mut f64;
        if st0 == 16 {
            let mut i = lo;
            let end4 = lo + ((hi - lo) & !3);
            while i < end4 {
                unsafe {
                    let p = base.add(i * 16);
                    dst.add(i).write(p.cast::<f64>().read_unaligned());
                    dst.add(i + 1)
                        .write(p.add(16).cast::<f64>().read_unaligned());
                    dst.add(i + 2)
                        .write(p.add(32).cast::<f64>().read_unaligned());
                    dst.add(i + 3)
                        .write(p.add(48).cast::<f64>().read_unaligned());
                }
                i += 4;
            }
            while i < hi {
                unsafe {
                    dst.add(i)
                        .write(base.add(i * 16).cast::<f64>().read_unaligned());
                }
                i += 1;
            }
        } else {
            for i in lo..hi {
                unsafe {
                    let p = base.offset((i as isize) * st0).cast::<f64>();
                    dst.add(i).write(p.read_unaligned());
                }
            }
        }
    });
}

/// Alignment-safe 1-D strided `f32 -> f64` gather/deinterleave into uninitialized `dst_addr[0..len]`.
///
/// # Safety
/// `base_addr + i * st0` must be readable as 4 bytes for all `0 <= i < len`, and `dst_addr` must
/// point to writable, aligned `f64` storage of at least `len` elements disjoint from the source.
#[inline]
unsafe fn gather_strided_1d_f32_to_f64(
    base_addr: usize,
    st0: isize,
    dst_addr: usize,
    len: usize,
    opts: dromic_core::pool::ExecOpts,
) {
    dromic_core::pool::for_each_aligned_chunk(len, 64, opts, move |lo, hi| {
        let base = base_addr as *const u8;
        let dst = dst_addr as *mut f64;
        if st0 == 8 {
            let mut i = lo;
            let end4 = lo + ((hi - lo) & !3);
            while i < end4 {
                unsafe {
                    let p = base.add(i * 8);
                    dst.add(i)
                        .write(f64::from(p.cast::<f32>().read_unaligned()));
                    dst.add(i + 1)
                        .write(f64::from(p.add(8).cast::<f32>().read_unaligned()));
                    dst.add(i + 2)
                        .write(f64::from(p.add(16).cast::<f32>().read_unaligned()));
                    dst.add(i + 3)
                        .write(f64::from(p.add(24).cast::<f32>().read_unaligned()));
                }
                i += 4;
            }
            while i < hi {
                unsafe {
                    dst.add(i)
                        .write(f64::from(base.add(i * 8).cast::<f32>().read_unaligned()));
                }
                i += 1;
            }
        } else {
            for i in lo..hi {
                unsafe {
                    let p = base.offset((i as isize) * st0).cast::<f32>();
                    dst.add(i).write(f64::from(p.read_unaligned()));
                }
            }
        }
    });
}

/// Materialize an arbitrary strided / negative-strided / broadcast `FloatInput` into `dst`
/// in C-contiguous order matching `out_shape`.
fn broadcast_copy_to_f64(
    inp: &FloatInput<'_>,
    out_shape: &[usize],
    out_len: usize,
    dst: &mut Vec<f64>,
) {
    debug_assert!(out_len > 0);
    if let FloatInput::Scalar(v) = inp {
        dst.resize(dst.len() + out_len, *v);
        return;
    }
    let ndim = out_shape.len();
    let in_sh = inp.shape();
    let in_st = inp.strides();
    let off = ndim - in_sh.len();

    let mut eff_strides = vec![0isize; ndim];
    for i in 0..in_sh.len() {
        eff_strides[off + i] = if in_sh[i] == 1 && out_shape[off + i] > 1 {
            0
        } else {
            in_st[i]
        };
    }

    // Fast 1-D strided loop (e.g., arr[::-1], arr[::2], unaligned)
    if ndim == 1 {
        let st0 = eff_strides[0];
        match inp {
            FloatInput::Scalar(_) => unreachable!(),
            FloatInput::F64(a) => {
                let base = a.data() as *const u8;
                for i in 0..out_len {
                    let p = unsafe { base.offset((i as isize) * st0).cast::<f64>() };
                    dst.push(unsafe { p.read_unaligned() });
                }
            }
            FloatInput::F32(a) => {
                let base = a.data() as *const u8;
                for i in 0..out_len {
                    let p = unsafe { base.offset((i as isize) * st0).cast::<f32>() };
                    dst.push(f64::from(unsafe { p.read_unaligned() }));
                }
            }
        }
        return;
    }

    // General N-D odometer with tight inner loop over the last dimension
    let inner_len = out_shape[ndim - 1];
    let inner_stride = eff_strides[ndim - 1];
    let outer_dims = &out_shape[..ndim - 1];
    let outer_strides = &eff_strides[..ndim - 1];
    let outer_count = out_len / inner_len;
    let mut idx = vec![0usize; outer_dims.len()];

    match inp {
        FloatInput::Scalar(_) => unreachable!(),
        FloatInput::F64(a) => {
            let base = a.data() as *const u8;
            let mut outer_byte_off: isize = 0;
            for _ in 0..outer_count {
                let row_ptr = unsafe { base.offset(outer_byte_off) };
                if inner_stride == 8 {
                    unsafe { extend_unaligned_f64(row_ptr.cast::<f64>(), inner_len, dst) };
                } else if inner_stride == 0 {
                    let v = unsafe { row_ptr.cast::<f64>().read_unaligned() };
                    dst.resize(dst.len() + inner_len, v);
                } else {
                    for j in 0..inner_len {
                        let p =
                            unsafe { row_ptr.offset((j as isize) * inner_stride).cast::<f64>() };
                        dst.push(unsafe { p.read_unaligned() });
                    }
                }
                // Advance odometer
                for d in (0..outer_dims.len()).rev() {
                    idx[d] += 1;
                    outer_byte_off += outer_strides[d];
                    if idx[d] < outer_dims[d] {
                        break;
                    }
                    outer_byte_off -= (idx[d] as isize) * outer_strides[d];
                    idx[d] = 0;
                }
            }
        }
        FloatInput::F32(a) => {
            let base = a.data() as *const u8;
            let mut outer_byte_off: isize = 0;
            for _ in 0..outer_count {
                let row_ptr = unsafe { base.offset(outer_byte_off) };
                if inner_stride == 4 {
                    unsafe { extend_unaligned_f32_to_f64(row_ptr.cast::<f32>(), inner_len, dst) };
                } else if inner_stride == 0 {
                    let v = f64::from(unsafe { row_ptr.cast::<f32>().read_unaligned() });
                    dst.resize(dst.len() + inner_len, v);
                } else {
                    for j in 0..inner_len {
                        let p =
                            unsafe { row_ptr.offset((j as isize) * inner_stride).cast::<f32>() };
                        dst.push(f64::from(unsafe { p.read_unaligned() }));
                    }
                }
                for d in (0..outer_dims.len()).rev() {
                    idx[d] += 1;
                    outer_byte_off += outer_strides[d];
                    if idx[d] < outer_dims[d] {
                        break;
                    }
                    outer_byte_off -= (idx[d] as isize) * outer_strides[d];
                    idx[d] = 0;
                }
            }
        }
    }
}

/// Extract a fixed-length `[f64; N]` buffer from a 1-D NumPy array (e.g., 11-f64 `RhumbPoint`,
/// 17-f64 `RhumbLine`, 29-f64 `Ellipsoid`), alignment-safe for both C-contiguous and strided arrays.
#[inline]
pub fn extract_fixed_f64<const N: usize>(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; N]> {
    let arr = obj.cast::<PyArray1<f64>>().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a 1-D float64 numpy.ndarray."))
    })?;
    if arr.len() != N {
        return Err(PyValueError::new_err(format!(
            "{name} must have length {N}, got {}.",
            arr.len()
        )));
    }
    let mut out = [0.0f64; N];
    if arr.is_c_contiguous() {
        // SAFETY: C-contiguous `f64` of length `N`; bytewise copy has alignment 1.
        unsafe {
            std::ptr::copy_nonoverlapping(
                arr.data().cast::<u8>(),
                out.as_mut_ptr().cast::<u8>(),
                N * std::mem::size_of::<f64>(),
            );
        }
    } else {
        let base = arr.data() as *const u8;
        let stride = arr.strides()[0];
        for (i, slot) in out.iter_mut().enumerate() {
            let p = unsafe { base.offset((i as isize) * stride).cast::<f64>() };
            *slot = unsafe { p.read_unaligned() };
        }
    }
    Ok(out)
}

/// Extract a contiguous `(M, 2)` coordinate pair into `(lats, lons)` `Vec<f64>`s,
/// validating shape and safely copying before any aliased `out=` write.
pub fn extract_coords_2d(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let inp = FloatInput::from_py(py, obj)?;
    let sh = inp.shape();
    if sh.len() != 2 || sh[1] != 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (N, 2) of (lat, lon) pairs, got {}.",
            format_shape(sh)
        )));
    }
    let m = sh[0];
    let mut lats = Vec::with_capacity(m);
    let mut lons = Vec::with_capacity(m);
    if m == 0 {
        return Ok((lats, lons));
    }
    let st = inp.strides();
    let s0 = st[0];
    let s1 = st[1];
    match &inp {
        FloatInput::Scalar(_) => unreachable!(),
        FloatInput::F64(a) => {
            if a.is_c_contiguous() && is_array_aligned(a) {
                let raw = unsafe { std::slice::from_raw_parts(a.data(), m * 2) };
                for &[la, lo] in raw.as_chunks::<2>().0 {
                    lats.push(la);
                    lons.push(lo);
                }
            } else {
                let base = a.data() as *const u8;
                for i in 0..m {
                    let row = unsafe { base.offset((i as isize) * s0) };
                    lats.push(unsafe { row.cast::<f64>().read_unaligned() });
                    lons.push(unsafe { row.offset(s1).cast::<f64>().read_unaligned() });
                }
            }
        }
        FloatInput::F32(a) => {
            let base = a.data() as *const u8;
            for i in 0..m {
                let row = unsafe { base.offset((i as isize) * s0) };
                lats.push(f64::from(unsafe { row.cast::<f32>().read_unaligned() }));
                lons.push(f64::from(unsafe {
                    row.offset(s1).cast::<f32>().read_unaligned()
                }));
            }
        }
    }
    Ok((lats, lons))
}

/// Extract a 2-D `f64` array of shape `(V, COLS)` (e.g. `(V, 11)` table state or `(V, 3)` ECEF),
/// returning `(arr, V, is_c_contiguous)`.
pub fn extract_table_2d<'py, const COLS: usize>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<(Bound<'py, PyArray2<f64>>, usize, bool)> {
    let arr = obj.cast::<PyArray2<f64>>().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a 2-D float64 numpy.ndarray."))
    })?;
    let sh = arr.shape();
    if sh[1] != COLS {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (V, {COLS}), got {}.",
            format_shape(sh)
        )));
    }
    Ok((arr.clone(), sh[0], arr.is_c_contiguous()))
}

/// Borrow or materialize a `(V, COLS)` `PyArray2<f64>` as a flat `CowSlice<f64>` of length `V * COLS`.
pub fn borrow_or_copy_2d<'a, const COLS: usize>(
    arr: &'a Bound<'_, PyArray2<f64>>,
    v: usize,
    is_c: bool,
) -> CowSlice<'a, f64> {
    if v == 0 {
        return CowSlice::Borrowed(&[]);
    }
    if is_c && is_array_aligned(arr) {
        let s = unsafe { std::slice::from_raw_parts(arr.data(), v * COLS) };
        return CowSlice::Borrowed(s);
    }
    if is_c {
        return CowSlice::Owned(unsafe { copy_unaligned_vec(arr.data(), v * COLS) });
    }
    let mut out = Vec::with_capacity(v * COLS);
    let base = arr.data() as *const u8;
    let st = arr.strides();
    let s0 = st[0];
    let s1 = st[1];
    for i in 0..v {
        let row = unsafe { base.offset((i as isize) * s0) };
        for c in 0..COLS {
            let p = unsafe { row.offset((c as isize) * s1).cast::<f64>() };
            out.push(unsafe { p.read_unaligned() });
        }
    }
    CowSlice::Owned(out)
}

/// Validate an existing 1-D C-contiguous writeable `f64` output slice of exact length `n`
/// (used by in-place `table_*_edges` / `table_*_1tok` calls).
pub fn validate_out_1d_f64<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    n: usize,
    name: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let untyped = out_obj
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a numpy.ndarray.")))?;
    let f64_dt = f64::get_dtype(py);
    if !untyped.dtype().is_equiv_to(&f64_dt) {
        return Err(PyValueError::new_err(format!(
            "{name} must have dtype float64, got {}.",
            untyped.dtype()
        )));
    }
    let arr = out_obj
        .cast::<PyArray1<f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1-D float64 ndarray.")))?;
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous."
        )));
    }
    if !is_array_writeable(arr) {
        return Err(PyValueError::new_err(format!("{name} must be writeable.")));
    }
    if arr.len() != n {
        return Err(PyValueError::new_err(format!(
            "{name} length {} does not match expected length {n}.",
            arr.len()
        )));
    }
    Ok(arr.clone())
}

/// Construct `dromic_core::pool::ExecOpts` with consistent `threads` precedence.
#[inline]
pub fn make_exec_opts(
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> dromic_core::pool::ExecOpts {
    dromic_core::pool::ExecOpts {
        parallel: resolve_parallel(threads, parallel),
        parallel_threshold: parallel_threshold.max(1),
        threads,
    }
}

/// Zero-copy read of a fixed-length `N`-element 1-D `f64` buffer when aligned and C-contiguous,
/// with stack-allocated unaligned/strided fallback (zero heap allocation).
#[inline]
pub fn with_fixed_f64<const N: usize, R>(
    obj: &Bound<'_, PyAny>,
    name: &str,
    f: impl FnOnce(&[f64]) -> R,
) -> PyResult<R> {
    let py = obj.py();
    let p = obj.as_ptr();
    // Ultra-fast raw `PyArrayObject` path (~5 CPU cycles, 0 NumPy C-API calls) for exact 1-D
    // aligned C-contiguous native `float64` state buffers (`RhumbPoint`, `RhumbLine`, `EllipsoidParams`).
    unsafe {
        if pyo3::ffi::Py_TYPE(p) == pyarray_type_ptr(py) {
            let fa = _PyArray_GET_ITEM_DATA(p.cast::<PyArrayObject>());
            let req = NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED;
            if (*fa).nd == 1 && *(*fa).dimensions as usize == N && ((*fa).flags & req) == req {
                let d = _PyDataType_GET_ITEM_DATA((*fa).descr);
                if (*d).type_num == NPY_TYPES::NPY_DOUBLE as std::ffi::c_int
                    && is_native_byteorder((*d).byteorder as u8)
                {
                    let ptr = (*fa).data.cast::<f64>();
                    if N == 0 {
                        return Ok(f(&[]));
                    }
                    if !ptr.is_null() && ptr.is_aligned() {
                        let s = std::slice::from_raw_parts(ptr, N);
                        return Ok(f(s));
                    }
                }
            }
        }
    }
    let arr = obj.cast::<PyArray1<f64>>().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a 1-D float64 numpy.ndarray."))
    })?;
    if arr.len() != N {
        return Err(PyValueError::new_err(format!(
            "{name} must have length {N}, got {}.",
            arr.len()
        )));
    }
    if arr.is_c_contiguous() && is_array_aligned(arr) {
        // SAFETY: Aligned C-contiguous `f64` of exact length `N`.
        let s = unsafe { std::slice::from_raw_parts(arr.data(), N) };
        return Ok(f(s));
    }
    let mut tmp = [0.0f64; N];
    if arr.is_c_contiguous() {
        // SAFETY: C-contiguous `f64` of length `N`; bytewise copy has alignment 1.
        unsafe {
            std::ptr::copy_nonoverlapping(
                arr.data().cast::<u8>(),
                tmp.as_mut_ptr().cast::<u8>(),
                N * std::mem::size_of::<f64>(),
            );
        }
    } else {
        let base = arr.data() as *const u8;
        let stride = arr.strides()[0];
        for (i, slot) in tmp.iter_mut().enumerate() {
            let p = unsafe { base.offset((i as isize) * stride).cast::<f64>() };
            *slot = unsafe { p.read_unaligned() };
        }
    }
    Ok(f(&tmp))
}

/// Extract a 1-D `isize` (`np.intp`) array handle (zero-copy when already `np.intp`).
#[inline]
pub fn extract_isize_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyArray1<isize>>> {
    if let Ok(a) = obj.cast::<PyArray1<isize>>() {
        return Ok(a.clone());
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, isize::get_dtype(py)))?;
    let arr = coerced
        .cast::<PyArray1<isize>>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a 1-D intp index array.")))?;
    Ok(arr.clone())
}

/// Borrow `&[isize]` zero-copy if aligned C-contiguous and disjoint from `out_bounds`, else copy.
#[inline]
pub fn borrow_or_copy_isize_1d<'a>(
    arr: &'a Bound<'_, PyArray1<isize>>,
    out_bounds: &[Option<(usize, usize)>],
) -> CowSlice<'a, isize> {
    let n = arr.len();
    if n == 0 {
        return CowSlice::Borrowed(&[]);
    }
    if arr.is_c_contiguous()
        && is_array_aligned(arr)
        && !overlaps_any(typed_byte_bounds(arr), out_bounds)
    {
        let s = unsafe { std::slice::from_raw_parts(arr.data(), n) };
        return CowSlice::Borrowed(s);
    }
    if arr.is_c_contiguous() {
        return CowSlice::Owned(unsafe { copy_unaligned_vec(arr.data(), n) });
    }
    let mut out = Vec::with_capacity(n);
    let base = arr.data() as *const u8;
    let stride = arr.strides()[0];
    for i in 0..n {
        let p = unsafe { base.offset((i as isize) * stride).cast::<isize>() };
        out.push(unsafe { p.read_unaligned() });
    }
    CowSlice::Owned(out)
}

/// Obtain a mutable `&mut [f64]` slice to a freshly allocated, aligned, C-contiguous 1-D `PyArray1<f64>`.
///
/// For user-provided `out=` arrays (which may be unaligned), use [`OutBuf::from_1d`] instead.
///
/// # Safety
/// Caller MUST ensure `arr` is aligned, C-contiguous, writeable, and disjoint from all active slices.
#[inline]
#[allow(clippy::mut_from_ref)]
pub unsafe fn out_1d_as_slice_mut<'a>(
    arr: &'a Bound<'_, PyArray1<f64>>,
    len: usize,
) -> &'a mut [f64] {
    if len == 0 {
        return &mut [];
    }
    let ptr = arr.data();
    assert!(
        ptr.is_aligned(),
        "out_1d_as_slice_mut requires aligned f64 buffer; use OutBuf::from_1d for user out="
    );
    unsafe { std::slice::from_raw_parts_mut(ptr, len) }
}

/// Silence unused import lint if `npyffi` is accessed via constants only.
#[allow(dead_code)]
fn _check_npyffi_available() {
    let _ = npyffi::NPY_ARRAY_WRITEABLE;
}
