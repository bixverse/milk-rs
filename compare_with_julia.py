# /// script
# requires-python = ">=3.12"
# dependencies = ["beartype", "click", "numpy", "polars", "scikit-learn"]
# ///
"""Run milk-rs and the Julia reference on the same input and compare the trees.

Build first with `cargo build --release --example tree`, then

    uv run compare_with_julia.py --milk-dir <checkout of yachielab/milk>

Wall times cover the whole process, file IO and Julia start-up included.
"""

import os
import subprocess
import tempfile
import time
from pathlib import Path

import click
import numpy as np
import polars as pl
from beartype import beartype
from sklearn.metrics import adjusted_rand_score

TREE_BIN: Path = Path(__file__).parent / "target" / "release" / "examples" / "tree"


@beartype
def write_mixture(path: Path, n: int, *, dim: int = 50, k: int = 12) -> np.ndarray:
    """Write a Gaussian mixture as a MILK CSV and return the true labels."""
    rng = np.random.default_rng(42)
    centres = rng.normal(0, 4, (k, dim))
    labels = rng.integers(0, k, n)
    x = (centres[labels] + rng.normal(0, 1, (n, dim))).astype(np.float32)
    pl.DataFrame(x).insert_column(
        0, pl.Series("id", [f"c{i}" for i in range(n)])
    ).write_csv(path, include_header=False)
    return labels


@beartype
def run(cmd: list[str], *, env: dict[str, str] | None = None) -> float:
    """Run a command and return its wall time in seconds."""
    start = time.perf_counter()
    res = subprocess.run(
        cmd, capture_output=True, text=True, env=os.environ | (env or {}), check=False
    )
    if res.returncode != 0:
        raise click.ClickException(f"{cmd[0]} failed:\n{res.stderr}")
    return time.perf_counter() - start


@beartype
def read_rust(path: Path) -> pl.DataFrame:
    """Read the `tree` example output as `node, parent, iteration, threshold`."""
    return pl.read_csv(path, schema_overrides={"threshold": pl.Float64}).select(
        pl.col("node", "parent").cast(pl.String), "iteration", "threshold"
    )


@beartype
def read_julia(out_dir: Path) -> pl.DataFrame:
    """Read the reference output as `node, parent, iteration, threshold`."""
    edges = pl.read_csv(out_dir / "output" / "edges.csv.gz")
    return (
        pl.read_csv(
            out_dir / "output" / "vertices.csv.gz",
            schema_overrides={"threshold": pl.Float64},
        )
        .join(edges, left_on="node_id", right_on="target", how="left")
        .select(
            node="node_id",
            parent="source",
            iteration="iteration",
            threshold="threshold",
        )
    )


@beartype
def summarise(
    tree: pl.DataFrame, leaf_ids: pl.Series, labels: np.ndarray | None
) -> str:
    """Describe a tree: levels, first group counts, and recovery of the labels."""
    row = dict(zip(tree["node"], range(tree.height), strict=True))
    parent = np.array([row.get(p, -1) for p in tree["parent"]])
    iteration = tree["iteration"].to_numpy()
    current = np.array([row[i] for i in leaf_ids])
    groups: list[int] = []
    ari: list[float] = []
    for level in range(1, int(iteration.max()) + 1):
        # Trees may skip levels, so only step up to nodes that exist by now.
        up = parent[current]
        current = np.where((up >= 0) & (iteration[up] <= level), up, current)
        groups.append(len(np.unique(current)))
        if labels is not None:
            ari.append(float(adjusted_rand_score(labels, current)))
    tau = tree.filter(pl.col("iteration") == 1)["threshold"][0]
    text = f"{len(groups)} levels, radius {tau:.4f}, groups {groups[:5]}"
    if labels is not None:
        at = int(np.argmin(np.abs(np.array(groups) - len(np.unique(labels)))))
        text += f", ARI {ari[at]:.3f} at {groups[at]} groups"
    return text


@click.command()
@click.option(
    "--milk-dir",
    type=click.Path(path_type=Path, exists=True),
    required=True,
    help="Checkout of yachielab/milk.",
)
@click.option(
    "--csv",
    "csv_path",
    type=click.Path(path_type=Path, exists=True),
    help="MILK CSV (id column, no header). Default: a synthetic mixture.",
)
@click.option("--n", default=10_000, help="Cells in the synthetic mixture.")
@click.option(
    "--metric",
    type=click.Choice(["euclidean", "cosine", "correlation"]),
    default="euclidean",
)
@click.option("--percentile", default=1.0, help="Radius percentile.")
@click.option(
    "--linkage",
    type=click.Choice(["medoid", "ward", "ward_balanced"]),
    multiple=True,
    default=["medoid"],
    help="Reference linkages to run. milk-rs implements medoid only.",
)
@beartype
def main(
    milk_dir: Path,
    csv_path: Path | None,
    n: int,
    metric: str,
    percentile: float,
    linkage: tuple[str, ...],
) -> None:
    """Compare milk-rs with the Julia reference on one input."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        labels: np.ndarray | None = None
        if csv_path is None:
            csv_path = tmp / "mixture.csv"
            labels = write_mixture(csv_path, n)
        ids = pl.read_csv(csv_path, has_header=False, columns=[0]).to_series()
        ids = ids.cast(pl.String)
        rows = pl.Series(range(len(ids))).cast(pl.String)

        for threads in ("1", str(os.cpu_count())):
            out = tmp / "rust.csv"
            seconds = run(
                [str(TREE_BIN), str(csv_path), str(out), metric, str(percentile)],
                env={"RAYON_NUM_THREADS": threads},
            )
            click.echo(f"milk-rs, {threads} threads: {seconds:.2f} s")
        click.echo(f"  {summarise(read_rust(out), rows, labels)}")

        for link in linkage:
            out_dir = tmp / link
            cmd = ["julia", str(milk_dir / "milk"), "-i", str(csv_path.resolve())]
            cmd += ["-o", str(out_dir), "-m", metric, "-t", str(percentile)]
            cmd += ["-n", "1", "-T", "1", "--linkage", link]
            click.echo(f"Julia {link}, 1 thread: {run(cmd):.2f} s")
            click.echo(f"  {summarise(read_julia(out_dir), ids, labels)}")


if __name__ == "__main__":
    main()
