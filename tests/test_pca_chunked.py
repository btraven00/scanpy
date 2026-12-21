"""--chunked / --chunk_size argument contract (issue #22), and that chunked
mode really runs IncrementalPCA."""

import types

import anndata as ad
import numpy as np
import pytest

import pca

BASE = ["--normalized_selected_h5", __file__, "--dense", "False", "--dtype", "input",
        "--blas_threads", "0", "--n_components", "5", "--random_seed", "0"]


def parse(*extra):
    args = pca.parse_args([*BASE, *extra])
    pca.validate_args(args)
    return args


@pytest.mark.parametrize("flag", [["--chunked"], ["--chunked", "true"], ["--chunked", "True"]])
def test_chunked_on(flag):
    args = parse(*flag, "--chunk_size", "50")
    assert args.chunked is True and args.chunk_size == 50 and args.solver is None


@pytest.mark.parametrize("flag", [[], ["--chunked", "false"], ["--chunked", "False"]])
def test_chunked_off(flag):
    assert parse(*flag, "--solver", "arpack").chunked is False


@pytest.mark.parametrize("extra", [
    ["--chunked"],                                             # no chunk_size
    ["--chunked", "--chunk_size", "50", "--solver", "arpack"],  # solver ignored
    ["--chunked", "--chunk_size", "4"],                        # < n_components
    ["--solver", "arpack", "--chunk_size", "50"],              # chunk_size unused
    ["--chunked", "False", "--chunk_size", "50", "--solver", "arpack"],
    [],                                                        # no solver
    ["--chunked", "maybe", "--chunk_size", "50"],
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
