# PCA outputs

`pca.py` writes two tab-separated files, at the paths omnibenchmark passes as
`--output embedding_tsv=PATH` and `--output loadings_tsv=PATH`. Plain TSV so R,
Julia and Python read them without an anndata dependency.

## `embedding_tsv`

One row per cell, in the order of the input matrix.

| column | type | description |
|---|---|---|
| `cell_id` | string | cell barcode |
| `PC1` .. `PCn` | float | PCA scores; `n` = `--n_components` |

```
cell_id	PC1	PC2	...
AAGACCTAGTGAAGTT-1	-7.08	1.07	...
```

## `loadings_tsv`

One row per gene of the input (the FEAT-selected genes), same `PC1`..`PCn` columns.

| column | type | description |
|---|---|---|
| `gene_id` | string | gene identifier |
| `PC1` .. `PCn` | float | gene loadings (rotation) |

Explained variance is not written.

## Preprocessing

Genes are mean-centred before PCA (`zero_center=True`) and **not** scaled to unit
variance, matching the scrapper and rapids-singlecell modules.

## Validation

```sh
pixi run validate <embedding.tsv> <loadings.tsv>
```

Checks the id column name, `PC1`..`PCn` headers, unique ids, finite numeric
values, and that both files have the same number of PCs.
Exit codes: `0` = valid, `1` = validation failure, `2` = usage / file not found.

## Reading

```r
emb <- read.delim("embedding.tsv", row.names = 1, check.names = FALSE)
```

```python
import polars as pl
emb = pl.read_csv("embedding.tsv", separator="\t")
```
