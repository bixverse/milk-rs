"""The binding layer: shapes, dtypes, errors, and agreement with the Rust examples."""

import dataclasses
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import milk_rs

###########
# Globals #
###########

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def x() -> np.ndarray:
    """Four Gaussian clusters, 600 x 12, float32."""
    rng = np.random.default_rng(7)
    centres = rng.normal(scale=8.0, size=(4, 12))
    return (centres[np.arange(600) % 4] + rng.normal(size=(600, 12))).astype(np.float32)


@pytest.fixture(scope="session")
def tree(x: np.ndarray) -> milk_rs.MilkTree:
    """The tree of `x` at the defaults."""
    return milk_rs.milk_tree(x)


def run_example(name: str, x: np.ndarray, out: Path, *args: str) -> np.ndarray:
    """Run a Rust example on `x` and read back the CSV it writes."""
    if shutil.which("cargo") is None:
        pytest.skip("needs cargo")
    csv = out.with_suffix(".in.csv")
    # Nine significant digits round-trip every float32.
    ids = (f"c{i}," for i in range(len(x)))
    rows = (",".join(f"{v:.9g}" for v in row) for row in x)
    csv.write_text("\n".join(i + r for i, r in zip(ids, rows, strict=True)) + "\n")
    cargo = ["cargo", "run", "--release", "--features", "layout", "--example", name]
    subprocess.run(
        [*cargo, "--", str(csv), str(out), *args],
        cwd=ROOT,
        check=True,
    )
    return np.loadtxt(out, delimiter=",", skiprows=1)


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "correlation"])
def test_tree_matches_rust_example(x: np.ndarray, tmp_path: Path, metric: str) -> None:
    rust = run_example("tree", x, tmp_path / "tree.csv", metric)
    tree = milk_rs.milk_tree(x, metric=metric)
    np.testing.assert_array_equal(rust[:, 1], tree.parent)
    np.testing.assert_array_equal(rust[:, 2], tree.representative)
    np.testing.assert_array_equal(rust[:, 3], tree.group_size)
    np.testing.assert_array_equal(rust[:, 4], tree.iteration)
    np.testing.assert_array_equal(rust[:, 5].astype(np.float32), tree.threshold)


def test_layout_matches_rust_example(
    x: np.ndarray, tree: milk_rs.MilkTree, tmp_path: Path
) -> None:
    rust = run_example("layout", x, tmp_path / "layout.csv")
    layout = milk_rs.milk_layout(tree)
    np.testing.assert_array_equal(rust[:, 0], layout.node)
    np.testing.assert_array_equal(rust[:, 1], layout.parent)
    np.testing.assert_array_equal(rust[:, 2:].astype(np.float32), layout.coords)


def test_tree_structure(x: np.ndarray, tree: milk_rs.MilkTree) -> None:
    n_nodes = len(tree.parent)
    assert tree.n_leaves == len(x)
    assert (tree.parent == -1).sum() == 1
    assert tree.group_size[-1] == len(x)
    assert (tree.parent[:-1] > np.arange(n_nodes - 1)).all()
    np.testing.assert_array_equal(tree.representative[: len(x)], np.arange(len(x)))


def test_level_is_first_level_of_tree(x: np.ndarray, tree: milk_rs.MilkTree) -> None:
    level = milk_rs.milk_level(x)
    first = tree.iteration == 1
    np.testing.assert_array_equal(level.reps, tree.representative[first])
    np.testing.assert_array_equal(level.assignment + len(x), tree.parent[: len(x)])
    assert level.threshold == tree.threshold[first][0]


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [("float32", "float32"), ("float64", "float64"), ("int64", "float64")],
)
def test_dtypes(x: np.ndarray, dtype: str, expected: str) -> None:
    tree = milk_rs.milk_tree((x * 100).astype(dtype))
    assert tree.threshold.dtype == expected
    assert milk_rs.milk_layout(tree, n_epochs=5).coords.dtype == expected
    assert tree.parent.dtype == tree.representative.dtype == np.int64


def test_memory_order_does_not_matter(x: np.ndarray, tree: milk_rs.MilkTree) -> None:
    other = milk_rs.milk_tree(np.asfortranarray(x))
    np.testing.assert_array_equal(tree.parent, other.parent)


def test_sample_size_gives_forest(x: np.ndarray) -> None:
    forest = milk_rs.milk_tree(x, sample_size=50)
    n_roots = (forest.parent == -1).sum()
    assert 1 < n_roots <= 50
    assert (milk_rs.milk_layout(forest, n_epochs=5).parent == -1).sum() == n_roots


def test_layout_max_nodes(tree: milk_rs.MilkTree) -> None:
    full = milk_rs.milk_layout(tree, n_epochs=5)
    capped = milk_rs.milk_layout(tree, n_epochs=5, max_nodes=100)
    assert full.coords.shape == (len(full.node), 2)
    assert np.isfinite(full.coords).all()
    assert len(capped.node) <= 100 < len(full.node)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"metric": "manhattan"},
        {"percentile": 101},
        {"percentile": float("nan")},
        {"sample_size": 0},
        {"n_pairs": 0},
        {"verbose": 3},
    ],
)
def test_bad_parameters(x: np.ndarray, kwargs: dict[str, str | float | int]) -> None:
    with pytest.raises(ValueError):
        milk_rs.milk_tree(x, **kwargs)


def test_verbosity_levels(x: np.ndarray, capfd: pytest.CaptureFixture[str]) -> None:
    lines = []
    for verbose in (0, 1, 2):
        tree = milk_rs.milk_tree(x, verbose=verbose)
        milk_rs.milk_layout(tree, n_epochs=5, verbose=verbose)
        lines.append(len(capfd.readouterr().out.splitlines()))
    assert lines[0] == 0 < lines[1] < lines[2]


def test_thread_count_does_not_change_tree(
    x: np.ndarray, tree: milk_rs.MilkTree
) -> None:
    milk_rs.set_num_threads(1)
    try:
        assert milk_rs.num_threads() == 1
        single = milk_rs.milk_tree(x)
    finally:
        milk_rs.set_num_threads(0)
    np.testing.assert_array_equal(single.parent, tree.parent)


def test_bad_input(x: np.ndarray) -> None:
    for bad in (x[0], x[:0], x[:, :0], np.where(x > 5, np.nan, x)):
        with pytest.raises(ValueError):
            milk_rs.milk_tree(bad)
    with pytest.raises(TypeError):
        milk_rs.milk_tree(x.astype(str))


def test_overflowing_distances_raise_milk_error(x: np.ndarray) -> None:
    with pytest.raises(milk_rs.MilkError, match="merged none"):
        milk_rs.milk_tree(x * np.float32(1e30))


def test_layout_rejects_broken_trees(tree: milk_rs.MilkTree) -> None:
    parent = tree.parent.copy()
    parent[0] = len(parent) + 5
    broken = [
        {"parent": parent},
        {"parent": tree.parent[:-1]},
        {"iteration": tree.iteration[::-1].copy()},
        {"n_leaves": tree.n_leaves - 1},
        {"representative": tree.representative - 1},
    ]
    for change in broken:
        with pytest.raises(ValueError, match="not a valid MILK tree"):
            milk_rs.milk_layout(dataclasses.replace(tree, **change))
    with pytest.raises(ValueError, match="max_nodes"):
        milk_rs.milk_layout(tree, max_nodes=0)
