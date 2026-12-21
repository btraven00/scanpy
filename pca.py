#!/usr/bin/env python3
"""
PCA module (scanpy-backed) for omnibenchmark.

Output
------
embedding_tsv and loadings_tsv, at the paths ob passes as `--output <id>=PATH`
(api 0.8); command line parsed with obkit (`obkit.cli`).

embedding_tsv: tab-separated, with header row:
  cell_id  PC1  PC2  ...  PC{n_components}

One row per cell; values are float64 PCA scores.

Implementation notes
--------------------
- Genes are mean-centered (only) before PCA via sc.pp.pca(zero_center=True).
  No per-gene variance scaling — matches scrapper/rapids-singlecell. If
  alternative scaling is needed later, expose it as a new --pca_type variant
  rather than as an independent flag.

--solver randomized IS SILENTLY IGNORED (measured 2026-08-15)
------------------------------------------------------------
This module always feeds sc.pp.pca a SPARSE matrix (load_matrix returns CSR),
and sklearn's PCA accepts only {'arpack', 'covariance_eigh'} for sparse input.
scanpy therefore coerces svd_solver='randomized' to 'arpack' and warns:

    UserWarning: Ignoring svd_solver='randomized' and using arpack,
    sklearn.decomposition._pca.PCA (with sparse input) only supports
    dict_keys(['arpack', 'covariance_eigh'])

The warning goes to stderr and is invisible in benchmark results, so the
'randomized' arm has been producing byte-identical output to 'arpack' — a
duplicate job, not a second solver. `choices=["arpack", "randomized"]` in the
parser advertises a solver this module cannot deliver.

WHY sklearn refuses: PCA must mean-centre, and for sparse input the centring
has to stay implicit — arpack does it through a LinearOperator, covariance_eigh
through the Gram matrix. sklearn's randomized path calls randomized_svd on the
centred matrix, which would mean materialising X - mean, i.e. densifying. So
sklearn rejects it rather than silently blowing up memory.

This is an sklearn-PCA limitation, NOT a mathematical one. Implicit centring
composes fine with a randomised range finder — (X - 1 mu^T) O = X O - 1 (mu^T O),
all matvecs — which is how R's irlba does it via center=. Demonstrated by the
benchmark's own sibling modules, all on the same sparse CSR input and without
densifying: rapids-singlecell randomized-halko (seed-sensitive), scrapper
random (seed-sensitive), and sklearn's own TruncatedSVD with
algorithm="randomized" (which is allowed precisely because it does not centre).

Measured on be1 (1715 x 2000), n_comps=10, vs sparse arpack:
    dense full          1.0e-12   (a third exact solver; adds nothing)
    dense randomized    9.9e-4    (genuinely different)
    dense randomized, seed 42 vs 43   1.7e-3   (genuinely seed-sensitive)
Note the seed effect exceeds the approximation bias. Also covariance_eigh
agrees with arpack to 8e-13, so on sparse input the solver axis is degenerate.

FIX OPTIONS, in increasing order of work:
  1. Drop "randomized" from choices — stop advertising it. Honest, one line.
  2. Densify only when solver == randomized, documenting the memory cost
     (27MB for be1, ~2.5GB for pbmc at 157k x 2000). Buys a CPU approximate arm
     with a real seed axis -- but note the benchmark ALREADY has approximate,
     seed-sensitive arms from scrapper random (CPU) and rapids randomized-halko
     (GPU), so this is a second one, not the only one.
  2b. Better if the arm is wanted: implement implicit centring around a
     randomised range finder, as irlba does, and keep the input sparse. More
     work than densifying, but it is the thing sklearn is missing rather than a
     workaround for it.
  3. Expose covariance_eigh instead — but it is numerically the same as arpack
     here, so it adds a job, not information.
"""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
from threadpoolctl import threadpool_limits
from obkit import cli
from obkit.logger import init_logger, phase

sys.path.insert(0, str(Path(__file__).parent / "src"))  # module-local writers
from readers import open_backed_matrix  # noqa: E402
from writers import Embedding, Loadings, write_embeddings, write_loadings  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return (
        cli.schema("src/common/schema/PCA.json")
        .params(
            # Which of solver / dense / dtype / chunk_size must or must not be
            # given depends on --chunked and --loader; see validate_args.
            solver=cli.param(str, choices=["arpack", "randomized", "full"], default=None),
            # IncrementalPCA over row chunks (issue #22). obkit reads a bare
            # --chunked and --chunked true/True as on, --chunked false/False as
            # off; omitting the flag is off.
            chunked=cli.param(bool, default=False),
            chunk_size=cli.param(int, default=None),
            # memory: read the whole matrix (the only option for a one-shot solver).
            # disk: hand scanpy a backed matrix and read rows chunk by chunk, so
            # peak RSS is set by --chunk_size, not by the dataset. Omitted, it
            # follows --chunked: disk when chunked, memory otherwise. An explicit
            # --chunked --loader memory isolates the algorithm from the I/O.
            loader=cli.param(str, choices=["memory", "disk"], default=None),
            # Dense vs sparse is its own axis, not a side effect of the solver: the
            # paper contrasts the two, and only the dense path puts real work through
            # BLAS-3. Materialised in the loader so peak RSS reflects the format under
            # test instead of holding a sparse and a dense copy at once.
            dense=cli.param(bool, default=None),
            # Compute precision. The FEAT matrix arrives float64 (R numeric), so this
            # module computes in float64 today; scanpy's own dtype argument sets the
            # dtype of the *result*, not of the computation, so it cannot isolate this.
            # "input" leaves the matrix as read.
            dtype=cli.param(str, choices=["input", "float32", "float64"], default=None),
            # Snakemake exports OMP_NUM_THREADS = <rule threads> (default 1), pinning
            # the BLAS to one thread whichever implementation is linked. 0 = inherit.
            blas_threads=int,
            n_components=int,
            # TODO: --solver full is exact and uses no RNG; it should not need (or
            # accept) --random_seed. Make this optional and reject it when solver == "full".
            random_seed=int,
        )
        .outputs("embedding_tsv", "loadings_tsv")
        .parse(argv)
    )


def load_matrix(h5_path, dense=False):
    with h5py.File(h5_path, "r") as h5:
        g = h5["matrix"]
        data = g["data"][:]
        indices = g["indices"][:]
        indptr = g["indptr"][:]
        shape = tuple(g["shape"][:])
        gene_ids = g["genes"][:].astype(str)
        cell_ids = g["barcodes"][:].astype(str)

    X = sp.csc_matrix((data, indices, indptr), shape=shape).T.tocsr()  # cells x genes
    if dense:
        # Drop the sparse copy before AnnData is built, so peak reflects one
        # representation rather than both.
        X = X.toarray()
        print(f"  dense matrix: {X.nbytes / 1e6:.0f} MB")
    adata = ad.AnnData(X=X)
    adata.obs_names = cell_ids
    adata.var_names = gene_ids
    return adata


def run_pca(adata, args):
    # Chunked mode triggers IncrementalPCA. It is most effective with backed
    # AnnData; for in-memory data it provides no memory benefit and is slower.
    # Sparse inputs get densified per chunk during partial_fit.
    # With --loader disk, X is backed (readers.open_backed_matrix) and only
    # one chunk is in memory at a time.
    chunked = args.chunked

    limits = args.blas_threads if args.blas_threads > 0 else None
    if limits:
        print(f"  blas threads limited to {limits} "
              f"(OMP_NUM_THREADS was {os.environ.get('OMP_NUM_THREADS', 'unset')})")
    with threadpool_limits(limits=limits):
      sc.pp.pca(
        adata,
        n_comps=args.n_components,
        zero_center=True,
        svd_solver=args.solver if not chunked else None,
        random_state=args.random_seed,
        chunked=chunked,
        chunk_size=args.chunk_size if chunked else None,
      )

    embedding = np.asarray(adata.obsm["X_pca"], dtype=np.float64)
    loadings = np.asarray(adata.varm["PCs"], dtype=np.float64)
    variance = np.asarray(adata.uns["pca"]["variance"], dtype=np.float64)
    variance_ratio = np.asarray(adata.uns["pca"]["variance_ratio"], dtype=np.float64)
    return embedding, loadings, variance, variance_ratio


def validate_args(args):
    """Every flag is either required or refused, never silently ignored:

        solver       required unless --chunked      (IncrementalPCA has none)
        chunk_size   required iff --chunked
        loader       optional: disk with --chunked, memory without
        dense, dtype required iff loader is memory  (both materialise the matrix)
        --loader disk needs --chunked               (one-shot solvers need all of X)

    Resolves args.loader in place.
    """
    if args.loader is None:
        args.loader = "disk" if args.chunked else "memory"
    def need(name, wanted, why):
        if (getattr(args, name) is not None) != wanted:
            sys.exit(f"error: --{name} {'is required' if wanted else 'must not be set'} {why}")

    disk = args.loader == "disk"
    if disk and not args.chunked:
        sys.exit("error: --loader disk needs --chunked")
    need("solver", not args.chunked, "with --chunked" if args.chunked else "without --chunked")
    need("chunk_size", args.chunked, "with --chunked" if args.chunked else "without --chunked")
    for name in ("dense", "dtype"):
        need(name, not disk, f"with --loader {args.loader}")
    if args.chunked and args.chunk_size < args.n_components:
        sys.exit(f"error: --chunk_size ({args.chunk_size}) must be >= "
                 f"--n_components ({args.n_components})")


def main():
    args = parse_args()
    validate_args(args)
    print(f"Full command: {' '.join(sys.argv)}")
    for k, v in vars(args).items():
        if k not in ("outputs", "from_files"):
            print(f"  {k}: {v}")
    for oid, path in args.outputs.items():
        print(f"  output {oid}: {path}")

    embedding_out = args.outputs["embedding_tsv"]
    loadings_out = args.outputs["loadings_tsv"]
    init_logger(dir=str(embedding_out.parent))   # obkit-events.jsonl next to the outputs

    with phase("load") as attrs:
        if args.solver == "full" and not args.dense:
            raise SystemExit("--solver full is dense-only (sklearn refuses sparse "
                             "input); pass --dense rather than let scanpy "
                             "silently substitute another solver")
        if args.loader == "disk":
            X, cell_ids, gene_ids = open_backed_matrix(args.normalized_selected_h5)
            adata = ad.AnnData(X=X)
            adata.obs_names, adata.var_names = cell_ids, gene_ids
        else:
            adata = load_matrix(args.normalized_selected_h5, dense=args.dense)
            if args.dtype != "input":
                adata.X = adata.X.astype(args.dtype)
        print(f"  compute dtype: {adata.X.dtype}")
        attrs["n_cells"] = adata.n_obs
        attrs["n_genes"] = adata.n_vars
    gene_ids = np.array(adata.var_names)
    cell_ids = np.array(adata.obs_names)
    print(f"  matrix (cells x genes): {adata.shape}")

    with phase("pca") as attrs:
        embedding, loadings, variance, variance_ratio = run_pca(adata, args)
        attrs["solver"] = args.solver or "chunked"
        attrs["loader"] = args.loader
        attrs["n_components"] = args.n_components
    print(f"  embedding: {embedding.shape}, loadings: {loadings.shape}")

    with phase("write"):
        col_names = [f"PC{i + 1}" for i in range(embedding.shape[1])]
        write_embeddings(Embedding(embedding, list(cell_ids), col_names), embedding_out)
        write_loadings(Loadings(loadings, list(gene_ids), col_names), loadings_out)
    print(f"  wrote: {embedding_out}")
    print(f"  wrote: {loadings_out}")


if __name__ == "__main__":
    main()
