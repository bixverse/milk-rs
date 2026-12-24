# milk-rs

MILK for Python. Cells x features in, one tree out, every resolution at once. The
[Rust crate](https://github.com/bixverse/milk-rs) does the work, this is a thin
layer over it.

## Install

```bash
uv add milk-rs
```

numpy and beartype are the only runtime dependencies.

## Thirty seconds

```python
import milk_rs

# pcs: (n_cells, n_dims) array, e.g. 50 PCs
tree = milk_rs.milk_tree(pcs)
# the tree in 2D
layout = milk_rs.milk_layout(tree)
```

Each level picks a small radius and covers its objects with representatives:
first the cells, then the representatives of the level below, until one is left.
There is no resolution parameter to sweep, and every representative is a real
cell, so it comes with its own metadata.

`MilkTree` is plain numpy arrays, one entry per node. The first `n_cells` nodes are
the cells, in input order, and every parent id is larger than its children's:

| array | what it holds |
| --- | --- |
| `parent` | parent node, `-1` for the root |
| `representative` | the cell the node stands for |
| `group_size` | cells below the node, 1 for a cell |
| `iteration` | level, 0 for the cells |
| `threshold` | radius of the level |

## Where to go next

- [Getting started](vignettes/getting_started.ipynb): a planted hierarchy, cut
  and drawn.
- [PBMCs, resting and stimulated](vignettes/pbmc.ipynb): 25k real cells, and
  labels from a few hundred of them.
- [Parameters and row order](vignettes/parameters.ipynb): what the knobs do, and
  why the order of your cells matters.
- [API reference](api.md).

## Citing

The algorithm is by Kiyota, Lee, Yao and Yachie, *Global tree encoding of
atlas-scale single-cell genomics*, bioRxiv 2026,
[doi 10.64898/2026.08.31.747971](https://doi.org/10.64898/2026.08.31.747971).
Cite the paper. This is an independent port.
