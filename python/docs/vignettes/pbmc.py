# %% [markdown]
# # PBMCs, resting and stimulated
#
# [Kang et al., 2018](https://doi.org/10.1038/nbt.4042): PBMCs from eight
# patients, one half left alone and the other stimulated with IFN-beta. The cells
# come annotated, so we can ask what the tree keeps together.

# %%
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import scanpy as sc
from IPython.display import display
from matplotlib.collections import LineCollection

import milk_rs

URL = "https://github.com/GregorLueg/bixverse-data/releases/download/v1.0.0/kang18_8vs8.h5ad.gz"

# %% [markdown]
# ## From counts to PCs
#
# The usual scanpy steps, after dropping the doublets and ambiguous droplets. No
# batch correction, on purpose.

# %%
with TemporaryDirectory() as tmp, urlopen(URL) as response:
    path = Path(tmp) / "kang.h5ad"
    path.write_bytes(gzip.decompress(response.read()))
    adata = ad.read_h5ad(path)

adata = adata[(adata.obs["multiplets"] == "singlet") & adata.obs["cell"].notna()].copy()
sc.pp.filter_genes(adata, min_cells=10)
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, n_comps=30)
adata

# %% [markdown]
# ## The tree
#
# `obsm["X_pca"]` goes in as it is.

# %%
tree = milk_rs.milk_tree(adata.obsm["X_pca"])
layout = milk_rs.milk_layout(tree)

cell_type = adata.obs["cell"].astype("category").cat
condition = adata.obs["stim"].astype("category").cat


# %%
def draw(ax: plt.Axes, codes: np.ndarray, names: list[str], cmap: str) -> None:
    """The tree, each node coloured by the cell representing it."""
    child = np.flatnonzero(layout.parent >= 0)
    edges = layout.coords[np.stack([child, layout.parent[child]], axis=1)]
    ax.add_collection(LineCollection(edges, colors="0.85", linewidths=0.3, zorder=0))
    node_codes = codes[tree.representative[layout.node]]
    for code, name in enumerate(names):
        ax.scatter(
            *layout.coords[node_codes == code].T,
            s=1,
            color=plt.get_cmap(cmap)(code),
            label=name,
        )
    ax.legend(markerscale=8, frameon=False, fontsize=8)
    ax.set_aspect("equal")
    ax.axis("off")


fig, axes = plt.subplots(1, 2, figsize=(14, 7))
draw(axes[0], cell_type.codes.to_numpy(), list(cell_type.categories), "tab10")
draw(axes[1], condition.codes.to_numpy(), list(condition.categories), "Set1")
fig.tight_layout()

# %% [markdown]
# Monocytes at the top, lymphocytes at the bottom. Within the monocytes the
# stimulated cells get their own branches: IFN-beta hits them hard. In the
# lymphocytes the conditions split lower down, inside the cell types.
#
# ## Label a few cells, get the rest for free
#
# The representatives are real cells. Annotate only those and hand each label
# down the tree: how many of the other cells end up with the right one?


# %%
def cut(tree: milk_rs.MilkTree, level: int) -> np.ndarray:
    """Node each cell belongs to at `level`."""
    node = np.arange(tree.n_leaves)
    for _ in range(level):
        node = tree.parent[node]
    return node


def transfer(codes: np.ndarray, level: int) -> np.ndarray:
    """Label of each cell's representative at `level`."""
    return codes[tree.representative[cut(tree, level)]]


types = cell_type.codes.to_numpy()
conditions = condition.codes.to_numpy()
result = pl.DataFrame(
    [
        {
            "level": level,
            "labelled cells": int((tree.iteration == level).sum()),
            "cell type": (transfer(types, level) == types).mean(),
            "condition": (transfer(conditions, level) == conditions).mean(),
        }
        for level in range(1, tree.iteration.max() + 1)
    ]
)
with pl.Config(tbl_rows=40, float_precision=3):
    display(result)

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for column in ("cell type", "condition"):
    ax.plot(result["labelled cells"], result[column], marker="o", label=column)
ax.set_xscale("log")
ax.invert_xaxis()
ax.set_xlabel("labelled cells")
ax.set_ylabel("cells with the right label")
ax.legend(frameon=False)
fig.tight_layout()

# %% [markdown]
# 212 labelled cells, under 1% of the data, get the cell type right for 88% of
# all cells and the condition for 93%. Below that it drops, and it isn't a smooth
# curve: every level moves the representatives, so one unlucky cell can take a
# large group with it. The plateau around 60% is just the T cells and monocytes.
#
# ## Which types go first
#
# The same thing per cell type. Small populations are the ones to watch.

# %%
per_type = pl.DataFrame({"cell type": cell_type.categories.to_list()}).with_columns(
    cells=pl.Series(np.bincount(types)),
    **{
        f"level {level}": pl.Series(
            [
                (transfer(types, level) == types)[types == t].mean()
                for t in np.unique(types)
            ]
        )
        for level in (1, 2, 3, 5, 8)
    },
)
with pl.Config(tbl_cols=10, float_precision=3):
    display(per_type.sort("cells", descending=True))

# %% [markdown]
# Two ways to fail. Megakaryocytes and dendritic cells are rare, so they get
# swallowed by bigger neighbours within a few levels. CD8 T cells aren't rare, but
# they sit next to the CD4s in PC space, and by level 8 they're gone. For rare or
# closely related types, cut low in the tree.
