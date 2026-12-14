//! Python bindings for `milk-rs`.
//!
//! One function per entry point, taking and returning plain numpy arrays. The
//! hand-written `milk_rs` Python package on top validates the input and wraps
//! the arrays in dataclasses. The core runs inside `Python::detach`, so other
//! Python threads keep going.

#![warn(missing_docs)]

mod convert;
mod error;
mod pool;

use manifolds_rs::prelude::Fa2OptimParams;
use milk_rs::prelude as core;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::convert::{flat, ids, rebuild_tree};
use crate::error::{CoreErr, MilkError};

///////////
// Types //
///////////

/// An int64 array of ids or counts
type Ids<'py> = Bound<'py, PyArray1<i64>>;

/// `(parent, representative, group_size, iteration, threshold)` per node
type TreeArrays<'py> = (Ids<'py>, Ids<'py>, Ids<'py>, Ids<'py>, Bound<'py, PyAny>);

/// `(threshold, reps, assignment)`
type LevelArrays<'py> = (f64, Ids<'py>, Ids<'py>);

/// `(node, parent, coords)`
type LayoutArrays<'py> = (Ids<'py>, Ids<'py>, Bound<'py, PyAny>);

/// Expand `$body` with `$a` bound to the array as `$array<f32>` or
/// `$array<f64>`, whichever matches its dtype.
macro_rules! by_dtype {
    ($x:ident as $array:ident, $name:literal, |$a:ident| $body:expr) => {
        if let Ok($a) = $x.extract::<$array<'_, f32>>() {
            $body
        } else if let Ok($a) = $x.extract::<$array<'_, f64>>() {
            $body
        } else {
            Err(PyTypeError::new_err(concat!(
                $name,
                " must be a float32 or float64 array"
            )))
        }
    };
}

//////////////////
// Entry points //
//////////////////

/// Run MILK to completion.
///
/// ### Params
///
/// * `x` - C-contiguous `(n, dim)` array, float32 or float64
/// * `metric` - `"euclidean"`, `"cosine"` or `"correlation"`
/// * `percentile` - Radius percentile in percent
/// * `sample_size` - Stop once this many objects or fewer remain
/// * `n_pairs` - Pairs sampled for the radius, `None` for all
/// * `seed` - Seed for pair sampling
/// * `verbose` - `0` quiet, `1` normal, `2` detailed
///
/// ### Returns
///
/// One array per node attribute.
#[pyfunction]
#[pyo3(signature = (x, *, metric, percentile, sample_size, n_pairs, seed, verbose))]
#[allow(clippy::too_many_arguments)]
fn milk_tree<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    metric: &str,
    percentile: f64,
    sample_size: usize,
    n_pairs: Option<usize>,
    seed: u64,
    verbose: usize,
) -> PyResult<TreeArrays<'py>> {
    let metric = core::parse_milk_dist(metric).map_err(CoreErr)?;
    let params = Some(core::LevelParams::new(n_pairs, seed));
    let verbosity = core::parse_annsearch_verbosity(verbose);
    by_dtype!(x as PyReadonlyArray2, "x", |a| {
        let (data, n, dim) = flat(&a)?;
        let (parent, v) = py
            .detach(|| {
                pool::run(|| {
                    core::milk_tree(
                        data,
                        n,
                        dim,
                        metric,
                        percentile,
                        sample_size,
                        params,
                        verbosity,
                    )
                })
                .map(|tree| (tree.parent_array(), tree.vertices()))
            })
            .map_err(CoreErr)?;
        Ok((
            ids(py, &parent),
            ids(py, &v.representative),
            ids(py, &v.group_size),
            ids(py, &v.iteration),
            v.threshold.into_pyarray(py).into_any(),
        ))
    })
}

/// Run one MILK level.
///
/// ### Params
///
/// * `x` - C-contiguous `(n, dim)` array, float32 or float64
/// * `metric` - `"euclidean"`, `"cosine"` or `"correlation"`
/// * `percentile` - Radius percentile in percent
/// * `n_pairs` - Pairs sampled for the radius, `None` for all
/// * `seed` - Seed for pair sampling
/// * `verbose` - `0` quiet, `1` normal, `2` detailed
///
/// ### Returns
///
/// The radius, the representatives and the group of every object.
#[pyfunction]
#[pyo3(signature = (x, *, metric, percentile, n_pairs, seed, verbose))]
// The f64 arm converts f64 to f64.
#[allow(clippy::too_many_arguments, clippy::useless_conversion)]
fn milk_level<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    metric: &str,
    percentile: f64,
    n_pairs: Option<usize>,
    seed: u64,
    verbose: usize,
) -> PyResult<LevelArrays<'py>> {
    let metric = core::parse_milk_dist(metric).map_err(CoreErr)?;
    let params = Some(core::LevelParams::new(n_pairs, seed));
    let verbosity = core::parse_annsearch_verbosity(verbose);
    by_dtype!(x as PyReadonlyArray2, "x", |a| {
        let (data, n, dim) = flat(&a)?;
        let level = py
            .detach(|| {
                pool::run(|| core::milk_level(data, n, dim, metric, percentile, params, verbosity))
            })
            .map_err(CoreErr)?;
        Ok((
            f64::from(level.threshold),
            ids(py, &level.reps),
            ids(py, &level.assignment),
        ))
    })
}

/// Lay out a tree in 2D. The dtype of `threshold` picks the precision.
///
/// ### Params
///
/// * `n_leaves` - Number of cells
/// * `parent` - Parent id per node, negative for roots
/// * `representative` - Cell index per node
/// * `iteration` - Level per node, 0 for leaves
/// * `threshold` - Radius per node, float32 or float64
/// * `n_epochs` - Epochs for the coarsest stage
/// * `refine_epochs` - Epochs for every finer stage
/// * `max_nodes` - Largest number of nodes to lay out, `None` for all
/// * `seed` - Seed of the random start
/// * `verbose` - `0` quiet, `1` normal, `2` detailed
///
/// ### Returns
///
/// Tree node and parent row of every row, and the `(rows, 2)` coordinates.
#[pyfunction]
#[pyo3(signature = (
    n_leaves, parent, representative, iteration, threshold,
    *, n_epochs, refine_epochs, max_nodes, seed, verbose
))]
#[allow(clippy::too_many_arguments)]
fn milk_layout<'py>(
    py: Python<'py>,
    n_leaves: usize,
    parent: PyReadonlyArray1<'py, i64>,
    representative: PyReadonlyArray1<'py, i64>,
    iteration: PyReadonlyArray1<'py, i64>,
    threshold: &Bound<'py, PyAny>,
    n_epochs: usize,
    refine_epochs: usize,
    max_nodes: Option<usize>,
    seed: u64,
    verbose: usize,
) -> PyResult<LayoutArrays<'py>> {
    let (parent, representative) = (parent.as_slice()?, representative.as_slice()?);
    let iteration = iteration.as_slice()?;
    let verbosity = core::parse_annsearch_verbosity(verbose);
    by_dtype!(threshold as PyReadonlyArray1, "threshold", |a| {
        let tree = rebuild_tree(n_leaves, parent, representative, iteration, a.as_slice()?)
            .map_err(|e| PyValueError::new_err(format!("not a valid MILK tree: {e}")))?;
        let fa2 = Fa2OptimParams {
            n_epochs,
            ..Default::default()
        };
        let params = core::LayoutParams::new(fa2, refine_epochs, max_nodes, seed);
        let layout = py
            .detach(|| pool::run(|| core::milk_layout(&tree, Some(params), verbosity)))
            .map_err(CoreErr)?;
        let coords: Bound<'py, PyArray2<_>> = layout
            .coords
            .into_pyarray(py)
            .reshape([layout.node.len(), 2])?;
        Ok((
            ids(py, &layout.node),
            ids(py, &layout.parent),
            coords.into_any(),
        ))
    })
}

////////////
// Module //
////////////

/// Assemble the extension module.
///
/// ### Params
///
/// * `m` - The module being initialised
///
/// ### Returns
///
/// Nothing, or the first registration error.
#[pymodule]
fn _milk(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("__core_version__", milk_rs::VERSION)?;
    m.add("MilkError", m.py().get_type::<MilkError>())?;
    m.add_function(wrap_pyfunction!(pool::set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(pool::num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(milk_tree, m)?)?;
    m.add_function(wrap_pyfunction!(milk_level, m)?)?;
    m.add_function(wrap_pyfunction!(milk_layout, m)?)?;
    Ok(())
}
