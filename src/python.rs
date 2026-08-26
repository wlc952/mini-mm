//! Feature-gated PyO3 bindings, mirroring sglang-mm's `common` python
//! module: every heavy call runs inside `py.detach(...)` so the GIL is
//! released and other Python threads keep running during preprocessing.

use numpy::{IntoPyArray, PyArray, PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::{fetch, image_ops};

fn arr3_to_vec(arr: &numpy::PyReadonlyArray3<'_, u8>) -> PyResult<(Vec<u8>, usize, usize, usize)> {
    let shape = arr.shape();
    let (h, w, c) = (shape[0], shape[1], shape[2]);
    if c != 3 {
        return Err(PyValueError::new_err(format!(
            "expected HWC RGB array with 3 channels, got {c}"
        )));
    }
    let data = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("array must be C-contiguous"))?
        .to_vec();
    Ok((data, h, w, c))
}

#[pyfunction]
fn fetch_bytes<'py>(py: Python<'py>, source: String) -> PyResult<Bound<'py, PyBytes>> {
    let data = py
        .detach(move || fetch::load_bytes(&source))
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &data))
}

#[pyfunction]
fn content_hash(py: Python<'_>, data: Vec<u8>) -> u64 {
    py.detach(move || image_ops::content_hash_u64(&data))
}

#[pyfunction]
fn decode_rgb<'py>(py: Python<'py>, data: Vec<u8>) -> PyResult<(usize, usize, Bound<'py, PyArray1<u8>>)> {
    let (rgb, h, w) = py
        .detach(move || image_ops::decode_rgb(&data))
        .map_err(PyValueError::new_err)?;
    Ok((h, w, rgb.into_pyarray(py)))
}

/// Resize an HWC u8 array via the sglang-mm ported resampler (row-parallel,
/// PIL-bit-exact). Returns flat HWC u8 of size out_h x out_w.
#[pyfunction]
fn resize_rgb<'py>(
    py: Python<'py>,
    arr: numpy::PyReadonlyArray3<'py, u8>,
    out_w: usize,
    out_h: usize,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let (data, h, w, _) = arr3_to_vec(&arr)?;
    let out = py.detach(move || crate::resize::resize_lanczos_rgb(&data, h, w, out_h, out_w));
    Ok(out.into_pyarray(py))
}

/// Decode + resize + normalize in one FFI call. Returns CHW f32 [3,h,w].
/// Resize and normalize are the sglang-mm ported kernels (PIL-bit-exact).
#[pyfunction]
#[pyo3(signature = (data, out_w, out_h, mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]))]
fn preprocess<'py>(
    py: Python<'py>,
    data: Vec<u8>,
    out_w: usize,
    out_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> PyResult<Bound<'py, PyArray<f32, numpy::Ix3>>> {
    let flat = py
        .detach(move || image_ops::preprocess(&data, out_h, out_w, &mean, &std))
        .map_err(PyValueError::new_err)?;
    let arr = flat.into_pyarray(py);
    arr.reshape([3, out_h, out_w])
        .map_err(PyValueError::new_err)
}

/// Batch decode + resize + normalize on the crate's rayon pool. The whole
/// batch runs inside one py.detach, so other Python threads keep running
/// while all images preprocess in parallel.
#[cfg(feature = "parallel")]
#[pyfunction]
#[pyo3(signature = (items, out_w, out_h, mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]))]
fn preprocess_batch<'py>(
    py: Python<'py>,
    items: Vec<Vec<u8>>,
    out_w: usize,
    out_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> PyResult<Vec<Bound<'py, PyArray<f32, numpy::Ix3>>>> {
    let results = py
        .detach(move || crate::par::preprocess_batch(&items, out_h, out_w, &mean, &std));
    results
        .into_iter()
        .map(|r| {
            let flat = r.map_err(PyValueError::new_err)?;
            let arr = flat.into_pyarray(py);
            arr.reshape([3, out_h, out_w]).map_err(PyValueError::new_err)
        })
        .collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fetch_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(content_hash, m)?)?;
    m.add_function(wrap_pyfunction!(decode_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(resize_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess, m)?)?;
    #[cfg(feature = "parallel")]
    m.add_function(wrap_pyfunction!(preprocess_batch, m)?)?;
    Ok(())
}
