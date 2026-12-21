#!/usr/bin/env python3
"""
Validate the two PCA outputs (see docs/pca_output.md).

Usage
-----
    python validators/pca_output.py <embedding.tsv> <loadings.tsv>

Exit codes: 0 = valid, 1 = validation failure, 2 = usage / IO error.
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl


def _check_table(path, id_col) -> tuple[list[str], int]:
    """Errors for one TSV, and its number of PC columns."""
    try:
        df = pl.read_csv(path, separator="\t", schema_overrides={id_col: pl.String})
    except Exception as e:  # unreadable, ragged rows, id column missing
        return [f"{path}: cannot read as TSV with a {id_col!r} column: {e}"], 0

    errors = []
    pcs = df.columns[1:]
    if df.columns[0] != id_col:
        errors.append(f"{path}: first column is {df.columns[0]!r}, expected {id_col!r}")
    if not pcs or pcs != [f"PC{i + 1}" for i in range(len(pcs))]:
        errors.append(f"{path}: columns after {id_col} must be PC1..PCn, got {pcs[:3]}...")
    if df.height == 0:
        errors.append(f"{path}: no rows")
    if df[df.columns[0]].n_unique() != df.height:
        errors.append(f"{path}: duplicate {id_col} values")
    not_float = [c for c in pcs if not df[c].dtype.is_float()]
    if not_float:
        errors.append(f"{path}: non-numeric PC columns: {not_float[:3]}")
    elif pcs and not np.isfinite(df.select(pcs).to_numpy()).all():
        errors.append(f"{path}: PC columns contain NaN, inf or missing values")
    return errors, len(pcs)


def validate(embedding_tsv, loadings_tsv) -> list[str]:
    """Return a list of error strings; empty means both files are valid."""
    missing = [f"file not found: {p}" for p in (embedding_tsv, loadings_tsv)
               if not Path(p).exists()]
    if missing:
        return missing
    e_err, e_n = _check_table(embedding_tsv, "cell_id")
    l_err, l_n = _check_table(loadings_tsv, "gene_id")
    errors = e_err + l_err
    if not errors and e_n != l_n:
        errors.append(f"embedding has {e_n} PCs, loadings has {l_n}")
    return errors


def main():
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <embedding.tsv> <loadings.tsv>", file=sys.stderr)
        sys.exit(2)
    errors = validate(*sys.argv[1:])
    if errors:
        print("INVALID")
        for e in errors:
            print(f"  - {e}")
        sys.exit(2 if all(e.startswith("file not found") for e in errors) else 1)
    print(f"OK: {sys.argv[1]} {sys.argv[2]}")


if __name__ == "__main__":
    main()
