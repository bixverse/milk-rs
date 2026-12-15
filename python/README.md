[![PyPI](https://img.shields.io/pypi/v/milk-rs.svg)](https://pypi.org/project/milk-rs/)
[![Docs](https://img.shields.io/badge/docs-latest-blue.svg)](https://bixverse.github.io/milk-rs/)
[![CI](https://github.com/bixverse/milk-rs/actions/workflows/python-test.yml/badge.svg)](https://github.com/bixverse/milk-rs/actions/workflows/python-test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# milk-rs

MILK for Python: recursive greedy radius-cover clustering that turns a cell x
feature matrix into one tree, every resolution at once. The
[Rust crate](https://github.com/bixverse/milk-rs) does the work, this is a thin
layer over it.

```bash
uv add milk-rs
```

```python
import milk_rs

tree = milk_rs.milk_tree(pcs)  # (n_cells, n_dims) array, e.g. 50 PCs

tree.parent  # parent node of every node, -1 for the root
tree.representative  # the real cell each node stands for
tree.group_size  # cells below each node

layout = milk_rs.milk_layout(tree)
layout.coords  # x, y per row
layout.parent  # row of the parent, so these are the edges
```

Nodes `0..n_cells` are the cells, in input order. Every parent id is larger
than its children's. Input order matters: the sweep is greedy.

The algorithm is by Kiyota, Lee, Yao and Yachie, *Global tree encoding of
atlas-scale single-cell genomics*, bioRxiv 2026,
[doi 10.64898/2026.08.31.747971](https://doi.org/10.64898/2026.08.31.747971).
Cite the paper. This is an independent port.

MIT licensed.
