# Against the Julia reference

Same inputs to both, on one machine: ten-core M1 Max, 64 GB, Julia 1.12.7,
reference at `yachielab/milk` `19a5a8b` (v1.1.0), milk-rs 0.1.0, 2026-12-14.

milk-rs implements the linkage described in the paper, which the reference now
calls `medoid`. The reference has since gained Ward linkage and made it the
default; those rows are here for context, they are a different algorithm.

## Running it

```bash
git clone https://github.com/yachielab/milk
cargo build --release --example tree
uv run compare_with_julia.py --milk-dir milk --linkage medoid --linkage ward
uv run compare_with_julia.py --milk-dir milk --csv cells.csv
```

Without `--csv` the script makes a Gaussian mixture. Run it once on a small
`--n` first, so Julia's precompilation isn't in the timing.

## Synthetic data

10,000 x 50, twelve Gaussian clusters, Euclidean, 1st percentile. Times are for
the whole process, file IO and Julia start-up included.

| | wall time | levels | radius at level 1 | groups at the first levels | ARI at 12 groups |
|---|---|---|---|---|---|
| milk-rs, 1 thread | 0.10 s | 30 | 8.792 | 1,907, 602, 279 | 1.000 |
| milk-rs, 10 threads | 0.06 s | 30 | 8.792 | 1,907, 602, 279 | 1.000 |
| Julia medoid, 1 thread | 13.2 s | 30 | 8.797 | 1,917, 635, 311 | 1.000 |
| Julia Ward, 1 thread | 14.5 s | 32 | 8.797 | 4,671, 2,224, 1,140 | 1.000 |

All of them recover the planted clusters. Peak memory on one thread, the
maximum resident set size from `/usr/bin/time -l`, was 23 MB for milk-rs,
2.3 GB for Julia medoid and 3.0 GB for Julia Ward.

## Real data

50,000 cells x 32 PCs, sampled from a single-cell dataset. No labels, so this
only compares speed and shape.

| | wall time | levels | radius at level 1 | groups at the first levels |
|---|---|---|---|---|
| milk-rs, 1 thread | 0.22 s | 30 | 8.361 | 3,683, 726, 306 |
| milk-rs, 10 threads | 0.13 s | 30 | 8.361 | 3,683, 726, 306 |
| Julia medoid, 1 thread | 34.0 s | 29 | 8.276 | 3,114, 575, 235 |
| Julia Ward, 1 thread | 37.8 s | 34 | 8.276 | 14,719, 2,250, 897 |

Julia gets fewer groups here despite a smaller radius. That's its partitioning:
above `partition-size` (10,000 cells) it groups each partition separately and
then merges the representatives in a second pass. Take the first 20,000 of
these cells and switch the partitions off (`--partition-size 20000` on the
reference), and the two agree much better:

| 20,000 cells | radius at level 1 | groups at the first levels |
|---|---|---|
| milk-rs | 8.388 | 2,118, 480, 201 |
| Julia medoid, one partition | 8.414 | 2,039, 480, 221 |
| Julia medoid, default partitions | 8.408 | 1,567, 393, 188 |

## Why the trees are never identical

- **Sweep order.** The reference sweeps a `Dict` in hash order, so its result
  depends on the cell id strings. milk-rs sweeps in input order.
- **Radius.** The reference enumerates every pair within each of up to 50
  randomly drawn partitions and takes the minimum. milk-rs samples 1e6 pairs
  from all cells.
- **Partitions.** See above. milk-rs has none.

## Sampling the radius

Groups at level 1 in milk-rs, 1st percentile, with the radius from all pairs and
from the default 1e6 sampled ones. The `level` example prints both:

| data | metric | all pairs | sampled | change |
|---|---|---|---|---|
| synthetic, 10,000 cells | Euclidean | 1,903 | 1,907 | 0.2% |
| synthetic, 10,000 cells | cosine | 3,517 | 3,534 | 0.5% |
| synthetic, 10,000 cells | correlation | 3,503 | 3,536 | 0.9% |
| real, 20,000 cells | Euclidean | 2,077 | 2,118 | 2.0% |
| real, 20,000 cells | cosine | 3,613 | 3,713 | 2.8% |
| real, 20,000 cells | correlation | 3,573 | 3,650 | 2.2% |

## Layout

The reference draws its tree with graph-tool's `sfdp_layout`; milk-rs runs
ForceAtlas2 over the MILK levels instead (`layout` feature). Stress of the
layout distances against path lengths in the collapsed tree, from 100 random
source nodes, with the best scale fitted (lower is better):

| layout | mixture, 20,000 x 50 | PCA, 50,000 x 32 |
|---|---|---|
| `milk_layout` | 0.118 | 0.137 |
| ForceAtlas2 from a random start, 500 epochs | 0.226 | 0.300 |
| ForceAtlas2 from a random start, 2,000 epochs | 0.208 | 0.232 |
| sfdp, `C = 0.2` | 0.129 | 0.123 |
| sfdp, `C = 100` | 0.138 | 0.131 |

Coarse to fine is what does it: the same ForceAtlas2 from a random start folds
the tree over itself, even with four times the epochs.

## Where the time goes

Not because it's Julia. The reference materialises an `n x n` distance matrix
per partition, keeps every vector in a `Dict{String,Vector{Float32}}`, and
writes the representatives to disk at every level.

milk-rs keeps one flat matrix, never materialises pairwise distances, samples
the radius, and runs each sweep as a GEMM prefilter followed by an exact
rescoring. The result equals the plain greedy sweep at any block size and
thread count; the tests check that against a naive implementation.
