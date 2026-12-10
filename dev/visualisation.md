# Laying out MILK trees in 2D

Plan: ForceAtlas2 from manifolds-rs, driven coarse to fine by the MILK levels,
inside milk-rs behind a `layout` feature. Nothing here is measured yet; every
timing or quality claim is a hypothesis with the run that would settle it.

## What the paper does

All layouts in the paper are done outside MILK, on the finished tree:

- `sfdp_layout` from graph-tool (Hu's multilevel spring-electrical model,
  Barnes-Hut repulsion) for the organ trees, the mouse prenatal tree and the
  Geneformer Census tree (about 1M representative cells). Repulsion parameter
  `C = 100`, node size by clade size, colour by label. Methods 2.4, 3.x, 5.1.
- `dendrogram` layout from ggraph for the organ trees.
- Circular dendrogram (igraph + ggraph) on a collapsed tree, after clade
  pruning by label dominance. Methods 6.3.

The dendrogram views stay with the `bonsai_layout` route in bixverse-rs. This
plan covers the force-directed view only.

## Why not port sfdp

sfdp's quality comes from being multilevel: coarsen the graph, lay out the
coarsest level, prolong to the next finer level, refine, repeat. A MILK tree
already is that coarsening: level `l + 1` is a set of representatives, each
owning a group at level `l`, and the coarse nodes are real cells. So the
coarsening code, the bulk of sfdp, is not needed.

No Rust crate implements sfdp (the force-directed crates found are all single
level). graph-tool is LGPL-3 and Graphviz is EPL, so a port would have to be
written from Hu (2005) anyway.

## Algorithm

1. Collapse unary chains (a node with one child is merged into that child).
   The parent array returned by `parent_array()` stays uncollapsed; collapse
   happens inside the layout path only.
2. Lay out the coarsest levels, up to a few hundred nodes, with FA2 from a
   random init.
3. Going one level down, place each new node at its parent's position plus a
   jitter scaled to that level's threshold, mapped into layout units by the
   current mean edge length.
4. Refine the graph so far with a short FA2 run, `init` set to these
   positions.
5. Repeat to the leaves, or stop at `max_nodes` and return the layout of the
   tree cut there.

The graph at every stage is the tree restricted to the levels laid out so
far, one undirected edge per parent link, emitted in both directions because
`forceatlas2_from_graph` rejects asymmetric input.

## manifolds-rs surface used

Only what exists today:

- `forceatlas2_from_graph(graph: &CoordinateList<T>, init: Option<Vec<Vec<T>>>,
  optim_params: &Fa2OptimParams<T>, approx_type: &str, seed: usize,
  verbose: usize)`, init in `[2][n]` layout, Barnes-Hut repulsion
  (`"barnes_hut"`), rayon per epoch, generic over the float.
- `Fa2OptimParams` defaults: 500 epochs, `scaling_ratio` 2, `gravity` 1,
  `theta` 1.2, lin-log off.

## milk-rs changes

- `Cargo.toml`: `layout = ["dep:manifolds-rs"]`, `manifolds-rs` optional with
  default features (none). Accelerate stays on through feature unification;
  that is fine.
- New module `src/layout.rs`, compiled under `#[cfg(feature = "layout")]`:
  - `LayoutParams` (`Clone, Debug`, `new` + `Default`): epochs for the coarse
    start, epochs per refinement, jitter scale, `max_nodes: Option<usize>`,
    seed, and the `Fa2OptimParams` to pass through.
  - `milk_layout<T>(tree: &MilkTree<T>, params: Option<LayoutParams>,
    verbose: bool) -> Result<MilkLayout<T>, MilkErrors>`.
  - `MilkLayout<T>`: `coords` (`n_nodes x 2`, row-major), `node` (original
    node id of each row, after collapse and any `max_nodes` cut).
- `MilkErrors`: one variant wrapping `ManifoldsError`, feature gated.
- Bound: `T: MilkFloat + ManifoldsFloat`.
- Python: `layout(tree, ...)` in the wrapper, built with the feature on.

## Release order

ann-search-rs (single and batch-4 dot kernels made bit-identical), then
manifolds-rs, then milk-rs. milk-rs with `layout` follows manifolds-rs's
ann-search-rs and faer versions from now on.

## Measurements before calling it done

On the Parse 500k tree, and the 1M Gaussian mixture for scale:

1. Node and edge counts before and after unary chain collapse.
2. Random-init FA2 on the whole collapsed tree versus the coarse-to-fine
   driver, same total epochs: wall time, stress against tree distance on
   sampled node pairs, edge crossings on sampled edge pairs, and the plots.
3. graph-tool `sfdp_layout(C = 100)` on the same collapsed graph as the
   reference picture and time (graph-tool needs conda or pixi, in a scratch
   environment).

If the driver is close to sfdp on stress and crossings, done. If the paper's
look turns out to matter, add Hu's spring-electrical forces as a second
optimiser in manifolds-rs on its existing `BarnesHutTree`; that is the only
part of sfdp worth taking.

## Open points

1. Jitter scale and per-level epoch budget: start untuned, sweep after
   measurement 2.
2. Whether `max_nodes` cuts by level (whole levels only) or by clade size.
