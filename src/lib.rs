//! MILK - recursive greedy radius-cover clustering into a tree
//!
//! Rust port of MILK (Kiyota, Lee, Yao and Yachie, bioRxiv 2026). Each level
//! picks a radius as a low percentile of the pairwise distance distribution,
//! covers the objects greedily with representatives, moves each representative
//! to the group member nearest the group centroid and re-sweeps. Recursing on
//! the representatives yields the tree.
//!
//! Deliberate divergences from the Julia reference: the sweep runs in true
//! input order (the reference walks a `Dict` in hash order, so its result
//! depends on the cell id strings), the radius is estimated from sampled pairs
//! rather than all pairs, there is no partitioning and merging, medoid linkage
//! is the only linkage, `spread` and `specificity` aren't computed, and there
//! is no representative cache (in the reference it never reaches the medoid
//! step, so the trees don't depend on it). A zero-norm or constant row has
//! cosine or correlation distance 1 to anything, where the reference gives NaN.
//! Results are therefore not bit-identical to the reference. Original code:
//! [milk](https://github.com/yachielab/milk)

#![warn(missing_docs)]

pub mod errors;
#[cfg(feature = "layout")]
pub mod layout;
pub mod level;
pub mod prelude;
pub mod tree;
pub mod utils;

/// Crate version, so a dependent can report the numerics version it built
/// against.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
