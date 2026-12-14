"""Shape of the compiled extension. Hand-written: maturin makes no stubs."""

import numpy as np

__version__: str
__core_version__: str

class MilkError(Exception): ...

def set_num_threads(n: int) -> None: ...
def num_threads() -> int: ...
def milk_tree(
    x: np.ndarray,
    *,
    metric: str,
    percentile: float,
    sample_size: int,
    n_pairs: int | None,
    seed: int,
    verbose: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...
def milk_level(
    x: np.ndarray,
    *,
    metric: str,
    percentile: float,
    n_pairs: int | None,
    seed: int,
    verbose: int,
) -> tuple[float, np.ndarray, np.ndarray]: ...
def milk_layout(
    n_leaves: int,
    parent: np.ndarray,
    representative: np.ndarray,
    iteration: np.ndarray,
    threshold: np.ndarray,
    *,
    n_epochs: int,
    refine_epochs: int,
    max_nodes: int | None,
    seed: int,
    verbose: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
