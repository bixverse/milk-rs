//! Force-directed 2D layout of a MILK tree.
//!
//! Single-level force-directed methods fold large trees over themselves, which
//! is why sfdp coarsens the graph first and refines from coarse to fine. A MILK
//! tree already is such a coarsening, so the levels drive the same scheme here:
//! lay out the top of the tree, put each child next to its parent, refine with
//! ForceAtlas2, repeat down to the leaves.
//!
//! Single-child chains carry no information for a layout and are collapsed
//! first. The remaining nodes are ordered by the level at which they split off
//! their parent, so every coarse graph is a prefix of the next one.

use std::cmp::Reverse;
use std::f64::consts::PI;
use std::time::Instant;

use ann_search_rs::Verbosity;
use manifolds_rs::forceatlas2_from_graph;
use manifolds_rs::prelude::{CoordinateList, Fa2OptimParams, ManifoldsFloat};

use crate::errors::MilkErrors;
use crate::tree::{MilkTree, NO_NODE};
use crate::utils::traits::MilkFloat;

/// Nodes the first stage should have at least. Small enough that ForceAtlas2
/// untangles a random start. Untuned.
const COARSE_NODES: usize = 256;

/// Growth in nodes from which a tree level gets its own refinement. Levels that
/// add less are laid out together with the next one.
const STAGE_GROWTH: usize = 2;

/// Radius of the disc children start in, in units of the current mean edge
/// length. Below one, so siblings start closer to their parent than to the
/// neighbouring branch. Untuned.
const CHILD_DISC: f64 = 0.5;

////////////
// Params //
////////////

/// Parameters for [`milk_layout`]
#[derive(Clone, Debug)]
pub struct LayoutParams<T> {
    /// ForceAtlas2 parameters. `n_epochs` applies to the coarsest stage, which
    /// starts from a random layout
    pub fa2: Fa2OptimParams<T>,
    /// Epochs for every finer stage, which starts from the stage above.
    /// Default 100.
    pub refine_epochs: usize,
    /// Largest number of nodes to lay out; whole tree levels are dropped from
    /// the bottom until the rest fits. `None` keeps all. Default `None`.
    pub max_nodes: Option<usize>,
    /// Seed of the random start. Default 42.
    pub seed: u64,
}

impl<T: ManifoldsFloat> LayoutParams<T> {
    /// Create new layout parameters.
    ///
    /// ### Params
    ///
    /// * `fa2` - ForceAtlas2 parameters, `n_epochs` for the coarsest stage
    /// * `refine_epochs` - Epochs for every finer stage
    /// * `max_nodes` - Largest number of nodes to lay out; `None` for all
    /// * `seed` - Seed of the random start
    ///
    /// ### Returns
    ///
    /// The parameters.
    pub fn new(
        fa2: Fa2OptimParams<T>,
        refine_epochs: usize,
        max_nodes: Option<usize>,
        seed: u64,
    ) -> Self {
        Self {
            fa2,
            refine_epochs,
            max_nodes,
            seed,
        }
    }
}

impl<T: ManifoldsFloat> Default for LayoutParams<T> {
    fn default() -> Self {
        Self::new(Fa2OptimParams::default(), 100, None, 42)
    }
}

////////////
// Result //
////////////

/// 2D layout of the collapsed tree, parents before their children
#[derive(Clone, Debug)]
pub struct MilkLayout<T> {
    /// Node id of each row, as in [`MilkTree::parent_array`]. A collapsed chain
    /// is represented by its lowest node.
    pub node: Vec<u32>,
    /// Row of each row's parent, [`NO_NODE`] for roots
    pub parent: Vec<u32>,
    /// Flat row-major coordinates, `rows x 2`
    pub coords: Vec<T>,
}

/// Tree without single-child nodes, ordered from coarse to fine
struct CollapsedTree {
    /// Node id of each row
    node: Vec<u32>,
    /// Row of each row's parent, `NO_NODE` for roots; always an earlier row
    parent: Vec<u32>,
    /// Row count after each tree level, ascending. Each prefix is a subtree.
    ends: Vec<usize>,
}

/// Collapse single-child nodes and order the rest from coarse to fine.
///
/// ### Params
///
/// * `tree` - MILK tree
///
/// ### Returns
///
/// The collapsed tree.
fn collapse<T: MilkFloat>(tree: &MilkTree<T>) -> CollapsedTree {
    let full = tree.parent_array();
    let iteration = tree.vertices().iteration;
    let mut n_children = vec![0u32; full.len()];
    for &p in full.iter().filter(|&&p| p != NO_NODE) {
        n_children[p as usize] += 1;
    }

    // Every kept node with its kept parent and the level its chain reaches.
    let mut kept: Vec<(u32, u32, u32)> = Vec::new();
    for i in (0..full.len()).filter(|&i| n_children[i] != 1) {
        let mut top = i;
        let mut p = full[i];
        while p != NO_NODE && n_children[p as usize] == 1 {
            top = p as usize;
            p = full[top];
        }
        kept.push((i as u32, p, iteration[top]));
    }
    // A chain ends one level below its parent, so parents sort first.
    kept.sort_by_key(|&(_, _, top)| Reverse(top));

    let mut row = vec![NO_NODE; full.len()];
    for (r, &(i, _, _)) in kept.iter().enumerate() {
        row[i as usize] = r as u32;
    }
    let ends = (1..=kept.len())
        .filter(|&r| r == kept.len() || kept[r].2 != kept[r - 1].2)
        .collect();
    CollapsedTree {
        node: kept.iter().map(|k| k.0).collect(),
        parent: kept
            .iter()
            .map(|&(_, p, _)| if p == NO_NODE { p } else { row[p as usize] })
            .collect(),
        ends,
    }
}

/// Pick the row counts to refine at.
///
/// ### Params
///
/// * `ends` - Row count after each tree level, ascending, at least one
///
/// ### Returns
///
/// Ascending row counts, the last one covering all of `ends`.
fn stages(ends: &[usize]) -> Vec<usize> {
    let last = ends[ends.len() - 1];
    let mut out: Vec<usize> = Vec::new();
    for &end in ends {
        let target = out.last().map_or(COARSE_NODES, |&s| STAGE_GROWTH * s);
        if end >= target || end == last {
            out.push(end);
        }
    }
    out
}

/// Symmetric unit-weight graph of the first `n` rows.
///
/// ### Params
///
/// * `parent` - Row of each row's parent
/// * `n` - Number of rows to include
///
/// ### Returns
///
/// The graph in COO format, every edge in both directions.
fn tree_graph<T: ManifoldsFloat>(parent: &[u32], n: usize) -> CoordinateList<T> {
    let mut graph = CoordinateList {
        row_indices: Vec::with_capacity(2 * n),
        col_indices: Vec::with_capacity(2 * n),
        values: Vec::new(),
        n_samples: n,
    };
    for (i, &p) in parent[..n].iter().enumerate().filter(|e| *e.1 != NO_NODE) {
        graph.row_indices.extend([i, p as usize]);
        graph.col_indices.extend([p as usize, i]);
    }
    graph.values = vec![T::one(); graph.row_indices.len()];
    graph
}

/// Add rows up to `n`, each inside a small disc around its parent.
///
/// Siblings are spread on a sunflower spiral, so no two start at the same spot
/// and the placement needs no random numbers.
///
/// ### Params
///
/// * `pos` - Layout so far, `[2][rows]`; extended to `[2][n]`
/// * `parent` - Row of each row's parent
/// * `n` - Number of rows to reach
fn place_children<T: ManifoldsFloat>(pos: &mut [Vec<T>], parent: &[u32], n: usize) {
    let placed = pos[0].len();
    let (mut total, mut n_edges) = (0.0, 0usize);
    for (i, &p) in parent[..placed].iter().enumerate() {
        if p != NO_NODE {
            let d = |axis: &[T]| (axis[i] - axis[p as usize]).to_f64().unwrap_or(0.0);
            total += d(&pos[0]).hypot(d(&pos[1]));
            n_edges += 1;
        }
    }
    let radius = CHILD_DISC
        * if total > 0.0 {
            total / n_edges as f64
        } else {
            1.0
        };

    let mut n_siblings = vec![0u32; n];
    for &p in &parent[placed..n] {
        n_siblings[p as usize] += 1;
    }
    let mut rank = vec![0u32; n];
    let golden_angle = PI * (3.0 - 5f64.sqrt());
    for &p in &parent[placed..n] {
        let p = p as usize;
        let k = rank[p] as f64 + 0.5;
        rank[p] += 1;
        let r = radius * (k / n_siblings[p] as f64).sqrt();
        let (sin, cos) = (k * golden_angle).sin_cos();
        for (axis, offset) in pos.iter_mut().zip([r * cos, r * sin]) {
            let base = axis[p];
            axis.push(base + T::from_f64(offset).expect("f64 to float cannot fail"));
        }
    }
}

//////////
// Main //
//////////

/// Lay out a MILK tree in 2D, from the coarsest levels to the leaves.
///
/// Edges have unit length preference; radii and group sizes do not enter the
/// forces.
///
/// ### Params
///
/// * `tree` - MILK tree
/// * `params` - Optional layout parameters
/// * `verbosity` - `Normal` prints start and end, `Detailed` adds one line per stage
///
/// ### Returns
///
/// Coordinates and edges of the collapsed tree, or an error if `max_nodes` is
/// smaller than the number of roots or ForceAtlas2 rejects its parameters.
///
/// ### References
///
/// Jacomy et al., PLoS ONE, 2014 (ForceAtlas2); Hu, Mathematica Journal, 2005
/// (multilevel force-directed layout)
pub fn milk_layout<T: MilkFloat + ManifoldsFloat>(
    tree: &MilkTree<T>,
    params: Option<LayoutParams<T>>,
    verbosity: Verbosity,
) -> Result<MilkLayout<T>, MilkErrors> {
    let params = params.unwrap_or_default();
    let mut collapsed = collapse(tree);
    if collapsed.node.is_empty() {
        return Err(MilkErrors::EmptyInput);
    }
    let max_nodes = params.max_nodes.unwrap_or(usize::MAX);
    collapsed.ends.retain(|&end| end <= max_nodes);
    if collapsed.ends.is_empty() {
        return Err(MilkErrors::InvalidParam {
            param: "max_nodes",
            reason: format!("{max_nodes} is below the number of roots"),
        });
    }

    let begin = Instant::now();
    if verbosity.normal_verbosity() {
        let n = collapsed.ends[collapsed.ends.len() - 1];
        println!("Laying out MILK tree: {n} nodes ...");
    }

    let mut fa2 = params.fa2;
    let mut pos: Option<Vec<Vec<T>>> = None;
    for n in stages(&collapsed.ends) {
        let start = Instant::now();
        if let Some(pos) = pos.as_mut() {
            place_children(pos, &collapsed.parent, n);
            fa2.n_epochs = params.refine_epochs;
        }
        let graph = tree_graph(&collapsed.parent, n);
        pos = Some(forceatlas2_from_graph(
            &graph,
            pos,
            &fa2,
            "barnes_hut",
            params.seed as usize,
            0,
        )?);
        if verbosity.detailed_verbosity() {
            println!(
                "  stage: {n} nodes, {} epochs, {:.2?}",
                fa2.n_epochs,
                start.elapsed()
            );
        }
    }
    if verbosity.normal_verbosity() {
        println!("Laid out MILK tree in {:.2?}", begin.elapsed());
    }

    let pos = pos.expect("stages() returns at least one stage");
    let n = pos[0].len();
    collapsed.node.truncate(n);
    collapsed.parent.truncate(n);
    Ok(MilkLayout {
        node: collapsed.node,
        parent: collapsed.parent,
        coords: pos[0]
            .iter()
            .zip(&pos[1])
            .flat_map(|(&x, &y)| [x, y])
            .collect(),
    })
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::{MilkLevel, milk_tree};
    use crate::utils::metric::MilkDist;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn level(reps: &[u32], parent: &[u32]) -> MilkLevel<f32> {
        MilkLevel {
            threshold: 1.0,
            reps: reps.to_vec(),
            parent: parent.to_vec(),
        }
    }

    fn random_tree(n: usize, sample_size: usize) -> MilkTree<f32> {
        let mut rng = StdRng::seed_from_u64(7);
        let data: Vec<f32> = (0..n * 4).map(|_| rng.random()).collect();
        milk_tree(
            &data,
            n,
            4,
            MilkDist::Euclidean,
            1.0,
            sample_size,
            None,
            Verbosity::Quiet,
        )
        .unwrap()
    }

    /// Leaves 0..4; level one {0, 1} {2} {3} (nodes 4, 5, 6), level two
    /// {4} {5, 6} (7, 8), level three the root (9).
    #[test]
    fn test_collapse_drops_chains_and_orders_coarse_to_fine() {
        let tree = MilkTree {
            n_leaves: 4,
            levels: vec![
                level(&[0, 2, 3], &[0, 0, 1, 2]),
                level(&[0, 2], &[0, 1, 1]),
                level(&[0], &[0, 0]),
            ],
        };
        let c = collapse(&tree);
        // Leaves 2 and 3 split off at level two, before 0 and 1 do.
        assert_eq!(c.node, vec![9, 4, 8, 2, 3, 0, 1]);
        assert_eq!(c.parent, vec![NO_NODE, 0, 0, 2, 2, 1, 1]);
        assert_eq!(c.ends, vec![1, 3, 5, 7]);
    }

    #[test]
    fn test_collapse_random_tree_is_valid() {
        let tree = random_tree(2000, 1);
        let c = collapse(&tree);
        let mut n_children = vec![0; c.node.len()];
        for (i, &p) in c.parent.iter().enumerate().skip(1) {
            assert!((p as usize) < i);
            n_children[p as usize] += 1;
        }
        let leaves = c.node.iter().filter(|&&i| i < 2000).count();
        assert_eq!(leaves, 2000);
        for (&i, &k) in c.node.iter().zip(&n_children) {
            assert!(if i < 2000 { k == 0 } else { k >= 2 });
        }
    }

    #[test]
    fn test_stages_merge_small_levels_and_reach_the_end() {
        assert_eq!(stages(&[1, 5, 300, 400, 700, 900]), vec![300, 700, 900]);
        assert_eq!(stages(&[1, 5, 20]), vec![20]);
    }

    #[test]
    fn test_milk_layout_finite_distinct_and_reproducible() {
        let tree = random_tree(2000, 1);
        let a = milk_layout(&tree, None, Verbosity::Quiet).unwrap();
        let b = milk_layout(&tree, None, Verbosity::Quiet).unwrap();
        assert_eq!(a.coords, b.coords);
        assert_eq!(a.coords.len(), 2 * a.node.len());
        assert!(a.coords.iter().all(|x| x.is_finite()));
        let mut seen: Vec<(u32, u32)> = a
            .coords
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| (c[0].to_bits(), c[1].to_bits()))
            .collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), a.node.len());
    }

    #[test]
    fn test_milk_layout_max_nodes_cuts_whole_levels() {
        let tree = random_tree(2000, 1);
        let params = LayoutParams {
            max_nodes: Some(500),
            ..Default::default()
        };
        let cut = milk_layout(&tree, Some(params.clone()), Verbosity::Quiet).unwrap();
        assert!(cut.node.len() <= 500);
        assert!(collapse(&tree).ends.contains(&cut.node.len()));
        let none = LayoutParams {
            max_nodes: Some(0),
            ..params
        };
        assert!(matches!(
            milk_layout(&tree, Some(none), Verbosity::Quiet),
            Err(MilkErrors::InvalidParam { .. })
        ));
    }

    #[test]
    fn test_milk_layout_single_cell_and_forest() {
        let one = random_tree(1, 1);
        assert_eq!(
            milk_layout(&one, None, Verbosity::Quiet).unwrap().node,
            vec![0]
        );
        let forest = random_tree(1000, 20);
        let l = milk_layout(&forest, None, Verbosity::Quiet).unwrap();
        let roots = l.parent.iter().filter(|&&p| p == NO_NODE).count();
        assert!(roots > 1 && roots <= 20);
    }
}
