# %% [markdown]
# # Parameters and row order
#
# There isn't much to tune: the radius (`percentile`), how it's estimated
# (`n_pairs`, `seed`), the `metric` and where to stop (`sample_size`). And one
# thing that isn't a parameter but acts like one: the order of your rows.

# %%
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import adjusted_rand_score

import milk_rs

# %% [markdown]
# The planted hierarchy from [Getting started](../getting_started/): 20,000
# points, four supergroups of five subclusters.

# %%
rng = np.random.default_rng(42)
n, dim, n_super, n_sub = 20_000, 50, 4, 5

super_centres = rng.normal(scale=6.0, size=(n_super, dim))
sub_centres = super_centres[:, None] + rng.normal(scale=2.0, size=(n_super, n_sub, dim))

supergroup = rng.integers(n_super, size=n)
subcluster = supergroup * n_sub + rng.integers(n_sub, size=n)
x = sub_centres.reshape(-1, dim)[subcluster] + rng.normal(size=(n, dim))
x = x.astype(np.float32)


def cut(tree: milk_rs.MilkTree, level: int) -> np.ndarray:
    """Node each point belongs to at `level`."""
    node = np.arange(tree.n_leaves)
    for _ in range(level):
        node = tree.parent[node]
    return node


def best_ari(tree: milk_rs.MilkTree, labels: np.ndarray) -> float:
    """ARI of the level that matches `labels` best."""
    levels = range(1, tree.iteration.max() + 1)
    return max(adjusted_rand_score(labels, cut(tree, level)) for level in levels)


def summary(tree: milk_rs.MilkTree) -> dict[str, float | int]:
    """Shape of a tree, and how well its best level finds the planted groups."""
    return {
        "levels": int(tree.iteration.max()),
        "groups at level 1": int((tree.iteration == 1).sum()),
        "radius at level 1": float(tree.threshold[tree.n_leaves]),
        "best ARI subclusters": best_ari(tree, subcluster),
        "best ARI supergroups": best_ari(tree, supergroup),
    }


# %% [markdown]
# ## percentile
#
# The radius of a level is this percentile of its pairwise distances, in percent.
# Small values give many small steps, large ones a few big jumps.

# %%
trees = {p: milk_rs.milk_tree(x, percentile=p) for p in (0.1, 0.5, 1, 2, 5, 10)}
pl.DataFrame([{"percentile": float(p), **summary(t)} for p, t in trees.items()])

# %% [markdown]
# The planted groups are in all of these trees. What changes is how many levels
# you get below them: at 0.1% there are 87 to choose from, at 10% the first level
# already is the 20 subclusters and nothing finer exists. Stay low unless you only
# care about the coarse end.

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for p, tree in trees.items():
    ax.plot(np.bincount(tree.iteration), label=f"{p}%")
ax.set_yscale("log")
ax.set_xlabel("level")
ax.set_ylabel("groups")
ax.legend(title="percentile", frameon=False)
fig.tight_layout()

# %% [markdown]
# ## n_pairs and seed
#
# The percentile comes from a million sampled pairs. `None` uses every pair, here
# 200 million of them.

# %%
pl.DataFrame(
    [
        {
            "n_pairs": "all" if pairs is None else f"{pairs:,}",
            "seed": seed,
            **summary(milk_rs.milk_tree(x, n_pairs=pairs, seed=seed)),
        }
        for pairs, seed in [
            (10_000, 1),
            (10_000, 2),
            (1_000_000, 1),
            (1_000_000, 2),
            (None, 1),
        ]
    ]
)

# %% [markdown]
# With a million pairs the radius is within 0.2% of the exact one. With 10,000 it
# is off by up to 1.5%, and that moves the first level by hundreds of groups. The
# default is fine.
#
# ## metric
#
# Euclidean, cosine and correlation. The last two ignore the length of a vector.
# To see it, scale every point by its own random factor:

# %%
scaled = x * rng.uniform(0.5, 2.0, size=(n, 1)).astype(np.float32)
pl.DataFrame(
    [
        {"data": name, "metric": metric, **summary(milk_rs.milk_tree(d, metric=metric))}
        for name, d in {"original": x, "scaled": scaled}.items()
        for metric in ("euclidean", "cosine", "correlation")
    ]
)

# %% [markdown]
# Scaling wrecks the Euclidean tree and leaves the other two alone. PCs are
# usually a job for Euclidean. Use cosine or correlation when the length is a
# nuisance, e.g. sequencing depth you haven't normalised away.
#
# ## Row order
#
# The sweep is greedy and runs in input order, so a shuffled matrix gives another
# tree. Five shuffles, scored against the original order on the level with the
# closest number of groups:


# %%
def level_near(tree: milk_rs.MilkTree, n_groups: int) -> int:
    """Level whose group count is closest to `n_groups`."""
    counts = np.bincount(tree.iteration)[1:]
    return int(np.abs(np.log(counts / n_groups)).argmin()) + 1


reference = milk_rs.milk_tree(x)
rows = []
for seed in range(5):
    order = np.random.default_rng(seed).permutation(n)
    shuffled = milk_rs.milk_tree(x[order])
    back = np.argsort(order)
    row = {"shuffle": seed, "groups at level 1": int((shuffled.iteration == 1).sum())}
    for k in (1000, 100, 20, 4):
        a = cut(reference, level_near(reference, k))
        b = cut(shuffled, level_near(shuffled, k))[back]
        row[f"ARI near {k} groups"] = adjusted_rand_score(a, b)
    rows.append(row)
pl.DataFrame(rows)

# %% [markdown]
# The coarse groups don't care, the fine ones do: near 1,000 groups two orders
# agree only to an ARI of about 0.3. Don't read much into a single fine group.
#
# Earlier rows also have a better chance of becoming representatives, because the
# first cell in an empty region opens the group. The paper suggests ordering cells
# by metadata for that reason. The effect is mild, since the representatives move
# to the centre of their group afterwards:

# %%
first = reference.iteration == 1
is_early = reference.representative[first] < n // 2
print(f"level 1 representatives from the first half: {is_early.mean():.1%}")

# %% [markdown]
# ## sample_size
#
# Stops once this many groups or fewer are left. You get several roots instead of
# one.

# %%
forest = milk_rs.milk_tree(x, sample_size=50)
int((forest.parent == -1).sum()), int(forest.iteration.max())
