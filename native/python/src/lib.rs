//! Thin adapter between Python arrays and the interpreter-independent CPU library.
use doparc_core as core;
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn ridge_path(
    py: Python<'_>,
    weights: PyReadonlyArray2<'_, f32>,
    drift: Vec<i32>,
    costs: Vec<f32>,
    penalty: f32,
) -> PyResult<Vec<usize>> {
    let array = weights.as_array();
    let bins = array.nrows();
    // Reject oversized strided inputs before copying them.
    if !(1..=255).contains(&drift.len()) || array.len() > (64 << 20) / drift.len() {
        return Err(PyValueError::new_err("invalid or oversized ridge grid"));
    }
    let values: Vec<f32> = array.t().iter().copied().collect();
    py.detach(move || core::ridge_path(&values, bins, &drift, &costs, penalty))
        .map_err(PyValueError::new_err)
}

type Samples<'py> = (Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<i64>>);

#[pyfunction]
fn gather<'py>(
    py: Python<'py>,
    ratios: PyReadonlyArray2<'py, f64>,
    frequencies: PyReadonlyArray1<'py, f64>,
    power: PyReadonlyArray2<'py, f32>,
    first_hz: f64,
    spacing: f64,
) -> PyResult<Samples<'py>> {
    let (values, counts) = core::gather(
        ratios.as_array(),
        frequencies.as_array(),
        power.as_array(),
        first_hz,
        spacing,
    )
    .map_err(PyValueError::new_err)?;
    Ok((values.into_pyarray(py), counts.into_pyarray(py)))
}

/// Accept one 8 kHz mono window. No reader, clock or device state crosses this boundary.
#[pyfunction]
#[pyo3(signature=(samples, recover_short=false))]
fn scan_json(
    py: Python<'_>,
    samples: PyReadonlyArray1<'_, f32>,
    recover_short: bool,
) -> PyResult<String> {
    let view = samples.as_array();
    if view.len() > 210 * core::SAMPLE_RATE {
        return Err(PyValueError::new_err("split longer inputs into windows"));
    }
    let pcm = view.to_vec();
    let scan = py
        .detach(move || core::scan(&pcm, recover_short))
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&scan).map_err(|_| PyValueError::new_err("invalid scan output"))
}

#[pymodule]
fn dopgeo_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("API_VERSION", 1)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_function(wrap_pyfunction!(ridge_path, module)?)?;
    module.add_function(wrap_pyfunction!(gather, module)?)?;
    module.add_function(wrap_pyfunction!(scan_json, module)?)?;
    Ok(())
}
