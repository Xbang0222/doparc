//! Optional CPU loops. Model parameters and all scoring decisions live in dopgeo.

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod ridge;

#[pyfunction]
fn ridge_path(
    py: Python<'_>,
    weights: PyReadonlyArray2<'_, f32>,
    drift: Vec<i32>,
    costs: Vec<f32>,
    penalty: f32,
) -> PyResult<Vec<usize>> {
    let array = weights.as_array();
    let (bins, steps) = array.dim();
    let states = drift.len();
    if bins == 0
        || steps == 0
        || states == 0
        || states > 255
        || !drift.contains(&0)
        || costs.len() != states
        || !penalty.is_finite()
        || penalty < 0.0
        || array.len() > (64 << 20) / states
        || costs
            .iter()
            .chain(array.iter())
            .any(|v| !v.is_finite() || v.abs() > 1e12)
    {
        return Err(PyValueError::new_err("invalid or oversized ridge grid"));
    }
    // Time-major and fully owned so that the interpreter is free during decoding.
    let values: Vec<f32> = array.t().iter().copied().collect();
    Ok(py.detach(move || ridge::decode(&values, bins, &drift, &costs, penalty)))
}

type Samples<'py> = (Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<i64>>);

/// Fuse discretisation, rejection and lookup. Let NumPy keep its original sum order.
#[pyfunction]
fn gather<'py>(
    py: Python<'py>,
    ratios: PyReadonlyArray2<'py, f64>,
    frequencies: PyReadonlyArray1<'py, f64>,
    power: PyReadonlyArray2<'py, f32>,
    first_hz: f64,
    spacing: f64,
) -> PyResult<Samples<'py>> {
    let ratios = ratios.as_array();
    let frequencies = frequencies.as_array();
    let power = power.as_array();
    let (points, times) = ratios.dim();
    let pitches = frequencies.len();
    if times == 0
        || pitches == 0
        || times != power.ncols()
        || power.nrows() == 0
        || !spacing.is_finite()
        || spacing <= 0.0
        || !first_hz.is_finite()
        || ratios.len() > (8 << 20) / pitches
    {
        return Err(PyValueError::new_err("invalid or oversized power lookup"));
    }
    let mut values = Array3::<f32>::zeros((points, pitches, times));
    let mut counts = Array2::<i64>::zeros((points, pitches));
    for (p, row) in ratios.outer_iter().enumerate() {
        for (s, &f) in frequencies.iter().enumerate() {
            let mut count = 0_i64;
            for (t, &r) in row.iter().enumerate() {
                // Keep the exact double expression. The halfway convention matches np.rint.
                let bin = ((r * f - first_hz) / spacing).round_ties_even();
                if bin >= 0.0 && bin < power.nrows() as f64 {
                    values[[p, s, t]] = power[[bin as usize, t]];
                    count += 1;
                }
            }
            counts[[p, s]] = count;
        }
    }
    Ok((values.into_pyarray(py), counts.into_pyarray(py)))
}

#[pymodule]
fn dopgeo_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("API_VERSION", 1)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_function(wrap_pyfunction!(ridge_path, module)?)?;
    module.add_function(wrap_pyfunction!(gather, module)?)?;
    Ok(())
}
