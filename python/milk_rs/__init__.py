"""MILK in Rust: recursive greedy radius-cover clustering into a tree.

    >>> import milk_rs
    >>> tree = milk_rs.milk_tree(pcs)  # doctest: +SKIP
    >>> layout = milk_rs.milk_layout(tree)  # doctest: +SKIP

Algorithm by Kiyota, Lee, Yao and Yachie, bioRxiv 2026.
"""

from dataclasses import dataclass

import numpy as np
from beartype import beartype

from . import _milk
from ._milk import (
    MilkError,
    __core_version__,
    __version__,
    num_threads,
    set_num_threads,
)

__all__ = [
    "MilkError",
    "MilkLayout",
    "MilkLevel",
    "MilkTree",
    "__core_version__",
    "__version__",
    "cut_tree",
    "milk_layout",
    "milk_level",
    "milk_tree",
    "num_threads",
    "set_num_threads",
]

###########
# Results #
###########


@beartype
@dataclass(frozen=True, eq=False)
class MilkTree:
    """A MILK tree, one array entry per node.

    The first ``n_leaves`` nodes are the cells, in input order. Each level's
    groups follow in one block, finest first, so every parent id is larger than
    its children's. Nodes with a single child are kept.

    Attributes:
        n_leaves: Number of cells.
        parent: Parent node, ``-1`` for a root. int64.
        representative: Row of `x` the node stands for, itself for a leaf. int64.
        group_size: Number of cells below the node, 1 for a leaf. int64.
        iteration: Level of the node, 0 for leaves. int64.
        threshold: Radius of the node's level as a distance, 0 for leaves. Same
            dtype as the input.
    """

    n_leaves: int
    parent: np.ndarray
    representative: np.ndarray
    group_size: np.ndarray
    iteration: np.ndarray
    threshold: np.ndarray


@beartype
@dataclass(frozen=True, eq=False)
class MilkLevel:
    """One level of MILK.

    Attributes:
        threshold: Radius used, as a distance.
        reps: Row of `x` representing each group, ascending. int64.
        assignment: Group of each object, an index into `reps`. int64.
    """

    threshold: float
    reps: np.ndarray
    assignment: np.ndarray


@beartype
@dataclass(frozen=True, eq=False)
class MilkLayout:
    """2D layout of a tree, parents before their children.

    Nodes with a single child are collapsed, so there are fewer rows than tree
    nodes.

    Attributes:
        node: Tree node of each row. int64.
        parent: Row of each row's parent, ``-1`` for a root. int64.
        coords: x and y of each row, ``(rows, 2)``. Same dtype as the tree's
            `threshold`.
    """

    node: np.ndarray
    parent: np.ndarray
    coords: np.ndarray


#############
# Functions #
#############


@beartype
def _check_matrix(x: np.ndarray) -> np.ndarray:
    """Finite, C-contiguous and float32 or float64; other numbers go to float64."""
    if x.dtype.kind not in "fiub":
        raise TypeError(f"x must hold numbers, got dtype {x.dtype}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (cells x features), got {x.ndim}-D")
    dtype = np.float32 if x.dtype == np.float32 else np.float64
    x = np.ascontiguousarray(x, dtype=dtype)
    if not np.isfinite(x).all():
        raise ValueError("x contains NaN or infinite values")
    return x


@beartype
def _check_non_negative(**values: int | None) -> None:
    """Reject negative counts and seeds before pyo3 turns them into OverflowError."""
    for name, value in values.items():
        if value is not None and value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")


@beartype
def _check_verbose(verbose: int) -> int:
    """Reject a level the core would silently treat as quiet."""
    if verbose not in (0, 1, 2):
        raise ValueError(f"verbose must be 0, 1 or 2, got {verbose}")
    return verbose


@beartype
def milk_tree(
    x: np.ndarray,
    *,
    metric: str = "euclidean",
    percentile: float | int = 1.0,
    sample_size: int = 1,
    n_pairs: int | None = 1_000_000,
    seed: int = 42,
    verbose: int = 0,
) -> MilkTree:
    """Cluster cells into a tree.

    Each level covers its objects greedily with representatives, then recurses
    on those. The sweep runs in input order, so reordering the rows changes the
    tree.

    Args:
        x: Cells x features, e.g. 50 PCs. float32 and float64 are used as they
            are, anything else is converted to float64.
        metric: ``"euclidean"``, ``"cosine"`` or ``"correlation"``.
        percentile: Percentile of the pairwise distances to use as radius, in
            percent. Smaller gives finer levels and a deeper tree.
        sample_size: Stop once this many objects or fewer remain. 1 gives a
            single root.
        n_pairs: Pairs sampled to estimate the radius. ``None`` uses all of them.
        seed: Seed for the pair sampling.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the process
            stdout, not ``sys.stdout``.

    Returns:
        The tree.

    Raises:
        TypeError: If `x` does not hold numbers.
        ValueError: If `x` or a parameter is invalid.
        MilkError: If a level merges nothing, e.g. because the squared distances
            overflow the dtype of `x`.
    """
    x = _check_matrix(x)
    _check_non_negative(sample_size=sample_size, n_pairs=n_pairs, seed=seed)
    arrays = _milk.milk_tree(
        x,
        metric=metric,
        percentile=percentile,
        sample_size=sample_size,
        n_pairs=n_pairs,
        seed=seed,
        verbose=_check_verbose(verbose),
    )
    return MilkTree(x.shape[0], *arrays)


@beartype
def milk_level(
    x: np.ndarray,
    *,
    metric: str = "euclidean",
    percentile: float | int = 1.0,
    n_pairs: int | None = 1_000_000,
    seed: int = 42,
    verbose: int = 0,
) -> MilkLevel:
    """Run one level of MILK, a flat clustering at a single radius.

    Args:
        x: Cells x features, as in `milk_tree`.
        metric: ``"euclidean"``, ``"cosine"`` or ``"correlation"``.
        percentile: Percentile of the pairwise distances to use as radius, in
            percent.
        n_pairs: Pairs sampled to estimate the radius. ``None`` uses all of them.
        seed: Seed for the pair sampling.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the process
            stdout, not ``sys.stdout``.

    Returns:
        The radius, representatives and assignment.

    Raises:
        TypeError: If `x` does not hold numbers.
        ValueError: If `x` or a parameter is invalid.
    """
    _check_non_negative(n_pairs=n_pairs, seed=seed)
    return MilkLevel(
        *_milk.milk_level(
            _check_matrix(x),
            metric=metric,
            percentile=percentile,
            n_pairs=n_pairs,
            seed=seed,
            verbose=_check_verbose(verbose),
        )
    )


@beartype
def milk_layout(
    tree: MilkTree,
    *,
    n_epochs: int = 500,
    refine_epochs: int = 100,
    max_nodes: int | None = None,
    seed: int = 42,
    verbose: int = 0,
) -> MilkLayout:
    """Lay out a tree in 2D with ForceAtlas2, from the coarsest levels down.

    Args:
        tree: Tree from `milk_tree`.
        n_epochs: Epochs for the coarsest stage, which starts from random.
        refine_epochs: Epochs for every finer stage.
        max_nodes: Largest number of nodes to lay out. Drops whole levels from
            the bottom until the rest fits. ``None`` keeps everything.
        seed: Seed of the random start.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the process
            stdout, not ``sys.stdout``.

    Returns:
        Coordinates and edges of the collapsed tree.

    Raises:
        ValueError: If `max_nodes` is below the number of roots, or `tree` is
            not a valid tree.
        MilkError: If ForceAtlas2 fails.
    """
    _check_non_negative(
        n_epochs=n_epochs, refine_epochs=refine_epochs, max_nodes=max_nodes, seed=seed
    )
    return MilkLayout(
        *_milk.milk_layout(
            tree.n_leaves,
            tree.parent,
            tree.representative,
            tree.iteration,
            tree.threshold,
            n_epochs=n_epochs,
            refine_epochs=refine_epochs,
            max_nodes=max_nodes,
            seed=seed,
            verbose=_check_verbose(verbose),
        )
    )


@beartype
def cut_tree(tree: MilkTree, level: int) -> np.ndarray:
    """The node each cell belongs to at one level of the tree.

    Args:
        tree: Tree from `milk_tree`.
        level: Level to cut at, from 0 (every cell its own node) to
            ``tree.iteration.max()``.

    Returns:
        Node id per cell, int64. ``tree.representative`` of it gives the cell
        that stands for each cell's group.

    Raises:
        ValueError: If `level` is outside the tree.
    """
    top = int(tree.iteration.max())
    if not 0 <= level <= top:
        raise ValueError(f"level must be in [0, {top}], got {level}")
    node = np.arange(tree.n_leaves)
    for _ in range(level):
        node = tree.parent[node]
    return node
