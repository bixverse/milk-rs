//! numpy in, numpy out, and the flat node arrays back into a [`MilkTree`].

use milk_rs::prelude::{MilkFloat, MilkLevel, MilkTree, NO_NODE};
use numpy::{Element, IntoPyArray, PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Borrow a C-contiguous 2-D array as `(data, n_rows, n_cols)`.
///
/// ### Params
///
/// * `a` - Read-only view of a 2-D numpy array
///
/// ### Returns
///
/// The row-major data and its shape, or an error if the array is not
/// C-contiguous.
pub(crate) fn flat<'a, T: Element>(
    a: &'a PyReadonlyArray2<'_, T>,
) -> PyResult<(&'a [T], usize, usize)> {
    let data = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be C-contiguous"))?;
    Ok((data, a.shape()[0], a.shape()[1]))
}

/// Ids as an int64 array, with [`NO_NODE`] as `-1`.
///
/// ### Params
///
/// * `py` - Attached interpreter token
/// * `ids` - Ids or counts
///
/// ### Returns
///
/// The numpy array.
pub(crate) fn ids<'py>(py: Python<'py>, ids: &[u32]) -> Bound<'py, PyArray1<i64>> {
    ids.iter()
        .map(|&i| if i == NO_NODE { -1 } else { i as i64 })
        .collect::<Vec<_>>()
        .into_pyarray(py)
}

/// Inverse of [`MilkTree::parent_array`] and [`MilkTree::vertices`].
///
/// The arrays come from Python, so nothing about them is taken on trust: the
/// layout indexes by parent and would panic on a broken tree.
///
/// ### Params
///
/// * `n_leaves` - Number of cells
/// * `parent` - Parent id per node, negative for roots
/// * `representative` - Cell index per node
/// * `iteration` - Level per node, 0 for leaves
/// * `threshold` - Radius per node
///
/// ### Returns
///
/// The tree, or a message saying what is wrong with the arrays.
pub(crate) fn rebuild_tree<T: MilkFloat>(
    n_leaves: usize,
    parent: &[i64],
    representative: &[i64],
    iteration: &[i64],
    threshold: &[T],
) -> Result<MilkTree<T>, &'static str> {
    let n = parent.len();
    if [representative.len(), iteration.len(), threshold.len()] != [n; 3] {
        return Err("node arrays differ in length");
    }
    // First node of every level, the leaves included.
    let starts: Vec<usize> = (0..n)
        .filter(|&i| i == 0 || iteration[i] != iteration[i - 1])
        .collect();
    let in_order = starts
        .iter()
        .enumerate()
        .all(|(level, &s)| iteration[s] == level as i64);
    if n == 0 || !in_order || starts.get(1).copied().unwrap_or(n) != n_leaves {
        return Err("nodes are not ordered by level");
    }
    if representative
        .iter()
        .any(|&r| r < 0 || r as usize >= n_leaves)
    {
        return Err("representatives must be cell indices");
    }

    let end = |level: usize| starts.get(level + 1).copied().unwrap_or(n);
    let mut levels = Vec::with_capacity(starts.len() - 1);
    for level in 1..starts.len() {
        let (below, start, stop) = (starts[level - 1], starts[level], end(level));
        let parents = parent[below..start]
            .iter()
            .map(|&p| match usize::try_from(p) {
                Ok(p) if (start..stop).contains(&p) => Ok((p - start) as u32),
                _ => Err("every parent must sit one level above its child"),
            })
            .collect::<Result<_, _>>()?;
        levels.push(MilkLevel {
            threshold: threshold[start],
            reps: representative[start..stop]
                .iter()
                .map(|&r| r as u32)
                .collect(),
            parent: parents,
        });
    }
    if parent[starts[starts.len() - 1]..].iter().any(|&p| p >= 0) {
        return Err("the nodes of the top level must be roots");
    }
    Ok(MilkTree { n_leaves, levels })
}
