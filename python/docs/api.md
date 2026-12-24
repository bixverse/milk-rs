# API reference

## Functions

::: milk_rs.milk_tree

::: milk_rs.milk_level

::: milk_rs.milk_layout

::: milk_rs.cut_tree

## Results

::: milk_rs.MilkTree

::: milk_rs.MilkLevel

::: milk_rs.MilkLayout

## Errors

::: milk_rs.MilkError

## Threads

`set_num_threads(n)` sets the number of threads for every later call, and `0`
goes back to the default: `RAYON_NUM_THREADS`, or all cores. `num_threads()`
returns the current number. The tree doesn't depend on it.

Rayon's threads don't survive `fork`. With `multiprocessing` on Linux, use the
`spawn` start method.
