#!/usr/bin/env python3
"""
Comprehensive Julia-Rust MILK comparison across all metrics and fixtures.

Generates identical inputs, runs both implementations, and compares results.
Does not require Julia in CI - only produces the commands and reference outputs
when Julia is available.
"""
import csv
import gzip
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import click
import numpy as np
# Add milk-rs to path for running the example
MILK_RS_DIR = Path(__file__).parent
EXAMPLE_DIR = MILK_RS_DIR / "examples"
TARGET_DIR = MILK_RS_DIR / "target" / "release" / "examples"

# Julia reference location - configurable via environment variables
# Defaults use system PATH lookup (julia from PATH, milk-julia from /tmp)
import shutil
JULIA_PATH = os.environ.get("MILK_JULIA_PATH") or shutil.which("julia") or "/home/thom/.juliaup/bin/julia"
JULIA_MILK_DIR = Path(os.environ.get("MILK_JULIA_DIR", "/tmp/milk-julia"))
JULIA_MILK_SCRIPT = JULIA_MILK_DIR / "milk"


# Fixtures designed to test specific algorithmic behaviors
FIXTURES = [
    # Well-separated clusters - no ties expected
    ("separated_euclidean", 200, 10, 5, 42, "euclidean"),
    ("separated_cosine", 200, 10, 5, 42, "cosine"),
    ("separated_correlation", 200, 10, 5, 42, "correlation"),
    
    # Larger dataset
    ("separated_large_euclidean", 1000, 30, 8, 123, "euclidean"),
    ("separated_large_cosine", 1000, 30, 8, 123, "cosine"),
    ("separated_large_correlation", 1000, 30, 8, 123, "correlation"),
    
    # Edge case: many duplicate points (forces ties)
    ("duplicates_euclidean", 100, 5, 1, 999, "euclidean"),
    ("duplicates_cosine", 100, 5, 1, 999, "cosine"),
    ("duplicates_correlation", 100, 5, 1, 999, "correlation"),
    
    # Two-level hierarchy with deliberate boundary
    ("two_level_euclidean", 50, 2, 2, 777, "euclidean"),
    ("two_level_cosine", 50, 2, 2, 777, "cosine"),
    ("two_level_correlation", 50, 2, 2, 777, "correlation"),
]

FIXTURE_NAMES = [f[0] for f in FIXTURES]
METRIC_CHOICES = ["euclidean", "cosine", "correlation"]
LINKAGE_CHOICES = ["medoid", "ward", "ward_balanced"]


def generate_fixture(name: str, n: int, dim: int, n_clusters: int, seed: int,
                     metric: str) -> tuple[Path, dict]:
    """Generate a CSV fixture and return paths + metadata."""
    rng = np.random.default_rng(seed)
    
    # Create well-separated clusters
    centers = rng.normal(0, 8, size=(n_clusters, dim))
    labels = rng.integers(0, n_clusters, n)
    data = np.zeros((n, dim), dtype=np.float32)
    for i in range(n):
        c = labels[i]
        data[i] = centers[c] + rng.normal(0, 1, dim)
    
    # Write CSV
    csv_path = Path(tempfile.mkstemp(suffix=f"_{name}.csv")[1])
    with open(csv_path, 'w') as f:
        for i in range(n):
            row = f"cell_{i}" + "".join(f",{v:.6f}" for v in data[i])
            f.write(row + "\n")
    
    metadata = {
        "name": name,
        "n": n,
        "dim": dim,
        "n_clusters": n_clusters,
        "seed": seed,
        "metric": metric,
        "centers": centers.tolist(),
        "labels": labels.tolist(),
        "sha256": hashlib.sha256(data.tobytes()).hexdigest()
    }
    return csv_path, metadata


def run_rust(csv_path: Path, metric: str, percentile: float = 1.0,
             sample_size: int = 1) -> tuple[Path, dict]:
    """Run milk-rs tree example and return output path + parsed results."""
    out_path = Path(tempfile.mkstemp(suffix="_rust.csv")[1])
    cmd = [
        str(TARGET_DIR / "tree"),
        str(csv_path),
        str(out_path),
        metric,
        str(percentile),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Rust failed: {result.stderr}")
    
    # Parse output
    thresholds, group_sizes, depths = parse_tree_csv(out_path)
    n_nodes = len(thresholds)
    n_levels = len(set(depths))
    
    return out_path, {
        "n_nodes": n_nodes, 
        "n_levels": n_levels, 
        "depths": sorted(set(depths)),
        "thresholds": thresholds,
        "group_sizes": group_sizes,
        "depths_list": depths,
    }


def run_julia(csv_path: Path, metric: str, percentile: float = 1.0,
              sample_size: int = 1, linkage: str = "medoid") -> tuple[Path, dict]:
    """Run Julia MILK and return output dir + parsed results."""
    # Ensure Julia MILK is available
    if not JULIA_MILK_SCRIPT.exists():
        return None, {"skipped": True, "reason": f"Julia MILK not found at {JULIA_MILK_SCRIPT}"}
    
    out_dir = Path(tempfile.mkdtemp(prefix="julia_milk_"))
    cmd = [
        str(JULIA_MILK_SCRIPT),
        "-i", str(csv_path),
        "-o", str(out_dir),
        "-m", metric,
        "-t", str(percentile),
        "-n", str(sample_size),
        "--linkage", linkage,
        "--force-overwrite",
        "--threads", "1",
        "--seed", "42",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Julia failed: {result.stderr}")
    
    # Parse Julia output - vertices.csv.gz in output/ directory
    tree_file = out_dir / "output" / "vertices.csv.gz"
    if not tree_file.exists():
        raise RuntimeError(f"Julia did not produce {tree_file}")
    
    import gzip
    thresholds = []
    group_sizes = []
    depths = []
    with gzip.open(tree_file, 'rt') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Julia output: node_id,representative_id,direct_group_size,total_group_size,iteration,threshold,...
            thresholds.append(float(row["threshold"]))
            group_sizes.append(int(row["total_group_size"]))
            depths.append(int(row["iteration"]))
    
    n_nodes = len(thresholds)
    n_levels = len(set(depths))
    
    return out_dir, {
        "n_nodes": n_nodes, 
        "n_levels": n_levels, 
        "depths": sorted(set(depths)),
        "thresholds": thresholds,
        "group_sizes": group_sizes,
        "depths_list": depths,
    }


def parse_tree_csv(path: Path) -> tuple[list[float], list[int], list[int]]:
    """Parse tree CSV output into thresholds, group_sizes, depths per node."""
    thresholds = []
    group_sizes = []
    depths = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            thresholds.append(float(row["threshold"]))
            group_sizes.append(int(row["group_size"]))
            depths.append(int(row["iteration"]))
    return thresholds, group_sizes, depths


def compare_results(rust_results: dict, julia_results: dict,
                    tolerance: float = 0.05) -> dict:
    """Compare Rust and Julia results, accounting for arbitrary cluster IDs."""
    # Check for skipped Julia
    if julia_results.get("skipped"):
        return {
            "n_levels_match": None,
            "level_details": [],
            "rust_n_levels": rust_results.get("n_levels", 0),
            "julia_n_levels": 0,
            "rust_n_nodes": rust_results.get("n_nodes", 0),
            "julia_n_nodes": 0,
            "julia_skipped": True,
            "julia_skip_reason": julia_results.get("reason", "unknown"),
        }
    
    rust_depths = rust_results.get("depths_list", [])
    julia_depths = julia_results.get("depths_list", [])
    rust_thresholds = rust_results.get("thresholds", [])
    julia_thresholds = julia_results.get("thresholds", [])
    rust_group_sizes = rust_results.get("group_sizes", [])
    julia_group_sizes = julia_results.get("group_sizes", [])
    
    n_levels_match = set(rust_depths) == set(julia_depths)
    
    # Group size comparison at each level
    level_details = []
    all_levels = set(rust_depths) | set(julia_depths)
    
    for level in sorted(all_levels):
        level_report: dict = {"level": level}
        
        # Rust groups at this level
        rust_mask = [d == level for d in rust_depths]
        rust_ts = [t for t, m in zip(rust_thresholds, rust_mask) if m]
        rust_gs = [g for g, m in zip(rust_group_sizes, rust_mask) if m]
        
        # Julia groups at this level
        julia_mask = [d == level for d in julia_depths]
        julia_ts = [t for t, m in zip(julia_thresholds, julia_mask) if m]
        julia_gs = [g for g, m in zip(julia_group_sizes, julia_mask) if m]
        
        # Sort for comparison
        rust_ts_sorted = sorted(rust_ts)
        julia_ts_sorted = sorted(julia_ts)
        rust_gs_sorted = sorted(rust_gs)
        julia_gs_sorted = sorted(julia_gs)
        
        # Threshold match (within tolerance)
        threshold_match = False
        if len(rust_ts_sorted) == len(julia_ts_sorted) and len(rust_ts_sorted) > 0:
            threshold_match = all(
                abs(r - j) <= tolerance * max(abs(r), abs(j), 1.0)
                for r, j in zip(rust_ts_sorted, julia_ts_sorted)
            )
        
        # Group sizes match
        group_sizes_match = rust_gs_sorted == julia_gs_sorted
        
        level_report["rust_n_groups"] = len(rust_ts)
        level_report["julia_n_groups"] = len(julia_ts)
        level_report["threshold_match"] = threshold_match
        level_report["group_sizes_match"] = group_sizes_match
        level_report["rust_thresholds"] = rust_ts_sorted
        level_report["julia_thresholds"] = julia_ts_sorted
        level_report["rust_group_sizes"] = rust_gs_sorted
        level_report["julia_group_sizes"] = julia_gs_sorted
        
        level_details.append(level_report)
    
    report = {
        "n_levels_match": n_levels_match,
        "level_details": level_details,
        "rust_n_levels": rust_results.get("n_levels", 0),
        "julia_n_levels": julia_results.get("n_levels", 0),
        "rust_n_nodes": rust_results.get("n_nodes", 0),
        "julia_n_nodes": julia_results.get("n_nodes", 0),
    }
    
    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj
    
    return convert(report)


@click.command()
@click.option("--fixtures", "-f", multiple=True,
              type=click.Choice(FIXTURE_NAMES), default=FIXTURE_NAMES,
              help="Fixtures to run (repeatable, default: all)")
@click.option("--metrics", "-m", multiple=True,
              type=click.Choice(METRIC_CHOICES), default=METRIC_CHOICES,
              help="Metrics to test (repeatable, default: all)")
@click.option("--percentile", type=float, default=1.0, help="Radius percentile")
@click.option("--sample-size", type=int, default=1, help="Stop when this many objects remain")
@click.option("--linkage", type=click.Choice(LINKAGE_CHOICES), default="medoid", help="Julia linkage mode")
@click.option("--output", "-o", type=click.Path(path_type=Path), default=Path("comparison_results.json"))
@click.option("--list-only", is_flag=True, help="List fixtures and exit")
def main(fixtures: tuple[str, ...], metrics: tuple[str, ...], percentile: float,
         sample_size: int, linkage: str, output: Path, list_only: bool):
    """Compare milk-rs with Julia MILK."""
    if list_only:
        for name, n, dim, k, seed, metric in FIXTURES:
            click.echo(f"{name}: n={n}, dim={dim}, clusters={k}, seed={seed}, metric={metric}")
        return

    selected = [f for f in FIXTURES if f[0] in fixtures and f[5] in metrics]
    
    all_results = {}
    skipped_count = 0
    for name, n, dim, k, seed, metric in selected:
        click.echo(f"\n=== {name} (metric={metric}) ===")
        csv_path, metadata = generate_fixture(name, n, dim, k, seed, metric)
        
        try:
            rust_path, rust_results = run_rust(csv_path, metric, percentile, sample_size)
            click.echo(f"  Rust: {rust_results['n_levels']} levels, {rust_results['n_nodes']} nodes")
        except Exception as e:  # noqa: BLE001
            click.echo(f"  Rust ERROR: {e}", err=True)
            continue
        
        try:
            julia_dir, julia_results = run_julia(csv_path, metric, percentile, sample_size, linkage)
            if julia_results.get("skipped"):
                click.echo(f"  Julia SKIPPED: {julia_results['reason']}")
                skipped_count += 1
            else:
                click.echo(f"  Julia: {julia_results['n_levels']} levels, {julia_results['n_nodes']} nodes")
        except Exception as e:  # noqa: BLE001
            click.echo(f"  Julia ERROR: {e}", err=True)
            continue
        
        comparison = compare_results(rust_results, julia_results)
        comparison["fixture"] = metadata
        comparison["rust_output"] = str(rust_path)
        comparison["julia_output"] = str(julia_dir) if not julia_results.get("skipped") else "skipped"
        
        all_results[name] = comparison
        
        # Summary
        if comparison.get("julia_skipped"):
                click.echo(f"  Julia SKIPPED: {julia_results['reason']}")
        else:
            click.echo(f"  Levels match: {comparison['n_levels_match']}")
            for ld in comparison["level_details"]:
                click.echo(f"    Level {ld['level']}: groups R={ld['rust_n_groups']} J={ld['julia_n_groups']}, "
                          f"threshold_match={ld['threshold_match']}, sizes_match={ld['group_sizes_match']}")
    
    with open(output, 'w') as f:
        json.dump(all_results, f, indent=2)
    click.echo(f"\nResults written to {output}")
    
    # Overall summary
    comparable = [r for r in all_results.values() if not r.get("julia_skipped")]
    passed = sum(1 for r in comparable if r["n_levels_match"])
    total = len(comparable)
    if skipped_count:
        click.echo(f"\n=== SUMMARY: {passed}/{total} fixtures match; {skipped_count} skipped (Julia unavailable) ===")
    else:
        click.echo(f"\n=== SUMMARY: {passed}/{total} fixtures have matching hierarchy depth ===")


if __name__ == "__main__":
    main()