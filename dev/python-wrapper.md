# Python wrapper

Proposal, following the ann-search-rs layout, kept as small as possible.

## Layout

- `python/` as its own crate with an empty `[workspace]`, depending on the
  root crate by path. The root `pyproject.toml` stays the dev tooling for
  `compare_with_julia.py`.
- `python/Cargo.toml`: `crate-type = ["cdylib"]`, lib name `_milk`,
  `pyo3 = { version = "0.29", features = ["extension-module", "abi3-py310"] }`,
  `numpy = "0.29"`. Feature `accelerate` passed through, on by default.
- `python/pyproject.toml`: maturin backend, `module-name = "milk._milk"`,
  `python-source = "."`, runtime deps `numpy` and `beartype`.
- `python/.cargo/config.toml` with `-undefined dynamic_lookup` on macOS, as in
  ann-search-rs.

## Surface

Two functions, no classes on the Rust side, no estimator.

```python
milk_tree(
    x: np.ndarray,              # (n, dim), float32 or float64, C-contiguous
    *,
    metric: str = "euclidean",  # euclidean | cosine | correlation
    percentile: float = 1.0,
    sample_size: int = 1,
    n_pairs: int | None = 1_000_000,
    seed: int = 42,
    verbose: bool = False,
) -> MilkTree

milk_level(x, *, metric, percentile, n_pairs, seed) -> MilkLevel
```

`MilkTree` is a frozen dataclass of numpy arrays, one entry per node:
`parent` (int64, -1 for the root), `representative`, `group_size`,
`iteration`, `threshold`, plus `n_leaves`. That is `parent_array()` and
`vertices()` in one go, which is all a consumer needs to build a graph,
collapse chains or cut levels. `MilkLevel` holds `threshold`, `reps`,
`assignment`.

## Wiring

- dtype dispatch by `extract::<PyReadonlyArray2<f32>>()` then `f64`, else
  `TypeError`; slice via `as_slice()`, so a non-contiguous array raises.
- GIL released with `py.detach(|| ...)` around the call.
- Errors: one `MilkError(Exception)`. `InvalidParam`, `ShapeMismatch`,
  `EmptyInput` and `DistanceNotSupported` map to `ValueError`; `NoProgress`
  to `MilkError`.
- Python layer: `milk/__init__.py` with the two `@beartype` functions, which
  make the input C-contiguous and finite and build the dataclasses, plus
  `_milk.pyi` and `py.typed`.
- Tests: a handful of pytest cases (shape, dtypes, error mapping, one tree
  against the Rust example output). CI through the
  `bixverse/actions` `python-maturin-test.yml` workflow, as ann-search-rs does.

## Open points

1. Import and PyPI name: `milk` is generic and probably taken on PyPI;
   `milk_rs` / `milk-rs` matches the crate.
2. Whether `MilkTree` gets helpers (`edges()`, `to_igraph()`). Proposal: no,
   not until the layout route is settled.
