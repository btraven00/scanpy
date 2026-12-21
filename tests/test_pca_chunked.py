"""--chunked / --chunk_size argument contract (issue #22), and that chunked
mode really runs IncrementalPCA."""

import types

import h5py
import scipy.sparse as sp
import anndata as ad
import numpy as np
import pytest

import sys

import pca
from readers import load_matrix_disk_backed

BASE = ["--normalized_selected_h5", __file__,
        "--blas_threads", "0", "--n_components", "5", "--random_seed", "0"]
MEM = ["--dense", "False", "--dtype", "input"]
EXACT = ["--solver", "arpack", *MEM]
CHUNKED = ["--chunked", "--chunk_size", "50"]
DISK = [*CHUNKED, "--loader", "disk"]


def parse(*extra):
    args = pca.parse_args([*BASE, *extra])
    pca.validate_args(args)
    return args


@pytest.mark.parametrize("flag", [["--chunked"], ["--chunked", "true"], ["--chunked", "True"]])
def test_chunked_on(flag):
    args = parse(*flag, "--chunk_size", "50")
    assert args.chunked is True and args.chunk_size == 50 and args.solver is None
    assert args.loader == "disk"                  # implied by --chunked


@pytest.mark.parametrize("flag", [[], ["--chunked", "false"], ["--chunked", "False"]])
def test_chunked_off(flag):
    args = parse(*flag, *EXACT)
    assert args.chunked is False and args.loader == "memory"


def test_explicit_loader():
    assert parse(*DISK).loader == "disk"
    assert parse(*CHUNKED, "--loader", "memory", *MEM).loader == "memory"


@pytest.mark.parametrize("extra", [
    ["--chunked"],                                # no chunk_size
    [*CHUNKED, *EXACT],                           # solver with chunked
    [*CHUNKED, "--loader", "memory"],             # memory loader: dense/dtype missing
    [*CHUNKED, *MEM],                             # implied disk: no dense/dtype
    [*DISK, "--dense", "False"],                  # disk: no dense
    [*DISK, "--dtype", "input"],                  # disk: no cast
    [*EXACT, "--loader", "disk"],                 # disk needs chunked
    ["--chunked", "--chunk_size", "4"],           # < n_components
    [*EXACT, "--chunk_size", "50"],               # chunk_size unused
    ["--chunked", "False", "--chunk_size", "50", *EXACT],
    MEM,                                          # no solver
    EXACT[:2] + EXACT[4:],                        # no dense
    EXACT[:4],                                    # no dtype
    ["--chunked", "maybe", "--chunk_size", "50"],
    [*CHUNKED, "--loader", "tape"],
])
def test_rejected(extra):
    with pytest.raises(SystemExit):
        parse(*extra)


def test_chunked_matches_exact_pca():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 30)) + 0.01 * rng.normal(size=(200, 30))
    def run(**kw):
        args = types.SimpleNamespace(**{"blas_threads": 0, "n_components": 5, "random_seed": 0,
                                        "solver": None, "chunked": False, "chunk_size": None, **kw})
        return pca.run_pca(ad.AnnData(X.copy()), args)[0]
    exact, inc = run(solver="arpack"), run(chunked=True, chunk_size=50)
    # same subspace up to sign
    assert np.allclose(np.abs(np.corrcoef(exact.T, inc.T)[:5, 5:].diagonal()), 1, atol=1e-3)


def test_backed_matrix_is_lazy_and_equal(tmp_path):
    X = sp.random(40, 7, density=0.3, format="csr", random_state=0)  # cells x genes
    with h5py.File(tmp_path / "m.h5", "w") as f:
        g = f.create_group("matrix")
        g["data"], g["indices"], g["indptr"] = X.data, X.indices.astype("uint32"), X.indptr
        g["shape"] = np.array([7, 40], dtype="uint32")                # genes x cells
        g["genes"] = np.array([f"g{i}" for i in range(7)], dtype="S")
        g["barcodes"] = np.array([f"c{i}" for i in range(40)], dtype="S")
    adata = load_matrix_disk_backed(tmp_path / "m.h5")
    B = adata.X
    assert not sp.issparse(B) and B.shape == (40, 7)                  # nothing read yet
    assert list(adata.obs_names[:2]) == ["c0", "c1"] and list(adata.var_names[:2]) == ["g0", "g1"]
    np.testing.assert_array_equal(B[10:25].toarray(), X[10:25].toarray())


@pytest.mark.parametrize("mode", [EXACT, CHUNKED])
def test_end_to_end(tmp_path, monkeypatch, mode):
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.poisson(1.0, size=(120, 30)).astype(float))  # cells x genes
    with h5py.File(tmp_path / "m.h5", "w") as f:
        g = f.create_group("matrix")
        g["data"], g["indices"], g["indptr"] = X.data, X.indices.astype("uint32"), X.indptr
        g["shape"] = np.array([30, 120], dtype="uint32")
        g["genes"] = np.array([f"g{i}" for i in range(30)], dtype="S")
        g["barcodes"] = np.array([f"c{i}" for i in range(120)], dtype="S")
    e, l = tmp_path / "e.tsv", tmp_path / "l.tsv"
    monkeypatch.setattr(sys, "argv", [
        "pca.py", "--normalized_selected_h5", str(tmp_path / "m.h5"), *BASE[2:], *mode,
        "--output", f"embedding_tsv={e}", "--output", f"loadings_tsv={l}"])
    pca.main()
    pcs = [f"PC{i + 1}" for i in range(5)]
    for path, id_col, n in ((e, "cell_id", 120), (l, "gene_id", 30)):
        rows = [r.split("\t") for r in path.read_text().splitlines()]
        assert rows[0] == [id_col, *pcs] and len(rows) == n + 1
        assert np.isfinite(np.array([r[1:] for r in rows[1:]], dtype=float)).all()
