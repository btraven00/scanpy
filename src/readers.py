"""Readers for artifacts produced by this module, conforming to the omni-scrna spec."""

import tempfile
from pathlib import Path

import h5py
import scipy.sparse as sp
import anndata as ad
from anndata.io import sparse_dataset


def _read_csr(grp, shape):
    return sp.csr_matrix(
        (grp["data"][:], grp["indices"][:], grp["indptr"][:]), shape=shape
    )


def read_neighbors(path):
    """Load {name}_neighbors.h5 written by knn.py: the kNN distance graph (flat CSR
    at the file root) and the connectivities (nested /connectivities group).

    Returns (distances, connectivities, cell_ids): two square CSR matrices sharing
    the returned cell ids.
    """
    path = Path(path)
    with h5py.File(path, "r") as h5:
        cell_ids = [c.decode() if isinstance(c, bytes) else c for c in h5["cell_ids"][:]]
        n = len(cell_ids)
        distances = _read_csr(h5, (n, n))
        connectivities = _read_csr(h5["connectivities"], (n, n))
    return distances, connectivities, cell_ids


# TODO: move to boilerplate (common code); every Python module reads this file.
def load_matrix_disk_backed(path):
    """Open a {name}_normalized_selected.h5 (or any /matrix in the same layout)
    without reading it: returns a cells x genes AnnData, like pca.load_matrix_in_memory,
    whose X is an anndata CSRDataset; row slices are read from disk on demand.

    The file stores genes x cells compressed by cell (10x layout), which is
    cells x genes CSR as it stands. anndata only needs to be told so: a
    stub HDF5 file links to the three arrays and carries the attrs.
    """
    path = Path(path).resolve()
    with h5py.File(path, "r") as h5:
        m = h5["matrix"]
        n_genes, n_cells = (int(x) for x in m["shape"][:])
        cell_ids = m["barcodes"][:].astype(str)
        gene_ids = m["genes"][:].astype(str)
    # A real (few-KB) temp file, unlinked at once. NOT driver="core": an external
    # link opens its target with the parent's driver, and core reads the whole
    # target file into RAM (measured: +1.2 GB on a 1.16 GB matrix).
    with tempfile.NamedTemporaryFile(suffix=".h5") as tmp:
        wrap = h5py.File(tmp.name, "w")
    g = wrap.create_group("X")
    for k in ("data", "indices", "indptr"):
        g[k] = h5py.ExternalLink(str(path), f"/matrix/{k}")
    g.attrs["encoding-type"] = "csr_matrix"
    g.attrs["encoding-version"] = "0.1.0"
    g.attrs["shape"] = (n_cells, n_genes)
    adata = ad.AnnData(X=sparse_dataset(g))
    adata.obs_names, adata.var_names = cell_ids, gene_ids
    return adata
