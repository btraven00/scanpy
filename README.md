# Scanpy

Scanpy-backed module for omnibenchmark scRNA pipelines. Entrypoints (see
`omnibenchmark.yaml`): `normalize`, `feat-select`, `pca`, `knn`, `cluster`. Only
`pca` is documented here so far.

## Setup

```sh
pixi install
pixi run check
```

`pixi run check` imports all runtime dependencies and prints `OK`. Run it after install to confirm the environment is healthy.

## Usage

### PCA

```sh
# one-shot solver, matrix in memory
pixi run python pca.py \
  --normalized_selected_h5 <FEAT output .h5> \
  --output embedding_tsv=<path> --output loadings_tsv=<path> \
  --n_components 50 --random_seed 0 --blas_threads 0 \
  --solver arpack --dense False --dtype input

# IncrementalPCA, matrix read from disk chunk by chunk
pixi run python pca.py \
  --normalized_selected_h5 <FEAT output .h5> \
  --output embedding_tsv=<path> --output loadings_tsv=<path> \
  --n_components 50 --random_seed 0 --blas_threads 0 \
  --chunked --chunk_size 5000
```

Always required:

| flag | value | meaning |
|---|---|---|
| `--normalized_selected_h5` | path | cells x genes matrix from the FEAT stage |
| `--output ID=PATH` | `embedding_tsv`, `loadings_tsv` | where to write each output |
| `--n_components` | int | number of PCs |
| `--random_seed` | int | passed to scanpy; no effect on `arpack`+sparse, `full`, or `--chunked` |
| `--blas_threads` | int | BLAS thread cap; `0` inherits the environment |

Mode flags. Each is either **required** or **refused** depending on the mode,
never silently ignored; a wrong combination exits with an error naming the flag.

| flag | value | one-shot (default) | `--chunked` (loader `disk`) | `--chunked --loader memory` |
|---|---|---|---|---|
| `--chunked` | bool, default off | – | on | on |
| `--loader` | `memory` \| `disk` | `memory` (`disk` refused) | `disk` (implied) | explicit |
| `--solver` | `arpack` \| `randomized` \| `full` | required | refused | refused |
| `--chunk_size` | int, >= `--n_components` | refused | required | required |
| `--dense` | bool | required | refused | required |
| `--dtype` | `input` \| `float32` \| `float64` | required | refused | required |

- **`--chunked`** runs scanpy's `IncrementalPCA` path over row chunks of
  `--chunk_size` cells. Booleans follow omnibenchmark's spelling: a bare
  `--chunked`, `--chunked true` and `--chunked True` are on; omitting the flag,
  `--chunked false` and `--chunked False` are off; anything else is an error.
  The result is an approximation: leading PCs match the exact solvers, trailing
  ones drift (on tenx-0005k with 10 PCs, PC1-8 agree with `arpack` at |r| >= 0.98,
  PC9-10 at about 0.6).
- **`--loader`** says where the matrix lives during PCA. `memory` reads it whole.
  `disk` gives scanpy a backed matrix (`readers.load_matrix_disk_backed`) so only one
  chunk is in memory at a time; peak memory then follows `--chunk_size`, not the
  number of cells. Omitted, it is `disk` with `--chunked` and `memory` without.
  `--chunked --loader memory` gives byte-identical output and exists to
  separate the cost of the algorithm from the cost of the I/O. Measured on
  hao2021 (156,656 x 2000, 10 PCs), peak RSS: `memory` 2.24 GB; `disk` 1.13 GB
  at `--chunk_size 5000` and 0.57 GB at `--chunk_size 1000`.
- **`--dense`** / **`--dtype`** materialise or cast the whole matrix, so they only
  exist for the `memory` loader. `--solver full` needs `--dense`.
- **`--solver randomized`** is coerced to `arpack` by scanpy on sparse input; pass
  `--dense` to get a real randomized solver (see the note at the top of `pca.py`).
- `--chunk_size` must be at least `--n_components` (sklearn needs that of the
  first chunk); a shorter last chunk is fine.

Outputs, both tab-separated with a header row: `embedding_tsv` (`cell_id`,
`PC1`..`PCn`, one row per cell) and `loadings_tsv` (`gene_id`, `PC1`..`PCn`, one
row per input gene). Genes are mean-centred before PCA, not scaled. Explained
variance is not written.

Output validators live with the plan, not here:
[`split-stages-plan/validators/PCA`](https://github.com/omni-scrna/split-stages-plan/tree/main/validators/PCA).

## Tests

```sh
pixi run -e test test
```

```sh
pixi run -e test plan-validators
```

runs `pca.py` on a tiny matrix (one-shot and chunked) and checks the outputs with
the plan's own validators, cloned from the benchmark named in
`omnibenchmark.yaml`. Pass a local plan checkout as an argument to skip the clone.

CI runs both on every pull request (`.github/workflows/test.yml`).

## Conda environment export

```sh
pixi run export-env
```

Exports the resolved environment to `envs/scanpy.yml`. The environment is named after the repo root folder.

## Citation

If you use this module in your research, please cite it using the information in `CITATION.cff`.
