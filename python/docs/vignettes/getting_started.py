# %% [markdown]
# # Getting started
#
# [MILK](https://doi.org/10.64898/2026.08.31.747971) turns a matrix into a tree.
# Each level picks a radius, covers the points greedily with representatives,
# then does the same to the representatives until one is left. Here it runs on
# data with a planted hierarchy, so we know what the tree should find.

# %%
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import display
from matplotlib.collections import LineCollection
from sklearn.metrics import adjusted_rand_score

import milk_rs

# %% [markdown]
# ## Clusters within clusters
#
# 20,000 points in 50 dimensions. Four supergroups, five subclusters in each.

# %%
rng = np.random.default_rng(42)
n, dim, n_super, n_sub = 20_000, 50, 4, 5

super_centres = rng.normal(scale=6.0, size=(n_super, dim))
sub_centres = super_centres[:, None] + rng.normal(scale=2.0, size=(n_super, n_sub, dim))

supergroup = rng.integers(n_super, size=n)
subcluster = supergroup * n_sub + rng.integers(n_sub, size=n)
x = sub_centres.reshape(-1, dim)[subcluster] + rng.normal(size=(n, dim))
x = x.astype(np.float32)

# %% [markdown]
# ## The tree

# %%
tree = milk_rs.milk_tree(x, verbose=1)

# %% [markdown]
# That output goes to the process stdout, so some notebook front ends show it in
# the terminal instead.
#
# The tree is a set of numpy arrays with one entry per node. The first 20,000
# nodes are the points, in input order. Each level's groups follow.

# %%
nodes = pl.DataFrame(
    {
        "parent": tree.parent,
        "representative": tree.representative,
        "group_size": tree.group_size,
        "iteration": tree.iteration,
        "threshold": tree.threshold,
    }
).with_row_index("node")
nodes.tail(5)

# %%
levels = nodes.group_by("iteration", maintain_order=True).agg(
    groups=pl.len(),
    largest=pl.col("group_size").max(),
    radius=pl.col("threshold").first(),
)
with pl.Config(tbl_rows=40):
    display(levels)

# %% [markdown]
# ## Cutting it
#
# Every point has exactly one ancestor per level, so cutting the tree at a level
# is a flat clustering. `cut_tree` follows `parent` up that many times.

# %%
scores = pl.DataFrame(
    [
        {
            "level": level,
            "groups": len(np.unique(milk_rs.cut_tree(tree, level))),
            "ARI subclusters": adjusted_rand_score(
                subcluster, milk_rs.cut_tree(tree, level)
            ),
            "ARI supergroups": adjusted_rand_score(
                supergroup, milk_rs.cut_tree(tree, level)
            ),
        }
        for level in range(1, tree.iteration.max() + 1)
    ]
)

fig, ax = plt.subplots(figsize=(7, 4))
for column in ("ARI subclusters", "ARI supergroups"):
    ax.plot(scores["groups"], scores[column], marker="o", label=column)
ax.set_xscale("log")
ax.invert_xaxis()
ax.set_xlabel("groups at the level")
ax.set_ylabel("ARI")
ax.legend(frameon=False)
fig.tight_layout()

# %% [markdown]
# The tree finds both scales, at different heights. At 21 to 27 groups it matches
# the 20 planted subclusters nearly perfectly, at four groups it has the
# supergroups. Look at the radius in the table: it jumps from 14.5 to 20.2 once
# the subclusters are done and has to bridge the gaps between them. Jumps like
# that are a good hint for where to cut when you don't have labels.
#
# From about 18 groups up, each level merges only one or two groups. That long
# tail is normal: with a handful of objects left, the 1st percentile of their
# distances is little more than the closest pair. The second jump, 28.2 to 50.7
# at four groups, is the supergroups merging.
#
# ## Drawing it
#
# `milk_layout` places the tree in 2D with ForceAtlas2, the top of the tree
# first and the points last. Nodes with one child are collapsed, so a row of the
# layout is not a tree node: `layout.node` maps back. `layout.parent` holds rows,
# so it gives you the edges directly.

# %%
layout = milk_rs.milk_layout(tree)
layout.coords.shape, tree.parent.shape


# %%
def draw(
    ax: plt.Axes, layout: milk_rs.MilkLayout, colour: np.ndarray, title: str
) -> None:
    """Edges in grey, nodes coloured by the category of their representative."""
    child = np.flatnonzero(layout.parent >= 0)
    edges = layout.coords[np.stack([child, layout.parent[child]], axis=1)]
    ax.add_collection(LineCollection(edges, colors="0.8", linewidths=0.3, zorder=0))
    ax.scatter(*layout.coords.T, c=colour, cmap="tab20", s=1)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")


rep = tree.representative[layout.node]
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
draw(axes[0], layout, supergroup[rep], "supergroup")
draw(axes[1], layout, subcluster[rep], "subcluster")
fig.tight_layout()

# %% [markdown]
# Every supergroup sits on its own branches and so does every subcluster. Read
# the branches, not the distances: two clusters that end up close on the page
# aren't close in the data unless an edge path says so.
#
# Next up: [real cells](../pbmc/), or [what the parameters do](../parameters/).
