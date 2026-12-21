#!/usr/bin/env python3
"""Run pca.py on a tiny matrix and check its outputs with the plan's own
validators: validators/PCA/<output_id>/* from the benchmark named in
omnibenchmark.yaml (benchmarks[0].repo at its ref), so the module is held to
whatever the plan currently demands.

    python ci/plan_validators.py [PLAN_CHECKOUT]

A local PLAN_CHECKOUT skips the clone (to try validators that are not merged).
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
import yaml

ROOT = Path(__file__).resolve().parent.parent
STAGE = "PCA"
RUNNERS = {".R": ["Rscript"], ".py": [sys.executable]}
MODES = {
    "one-shot": ["--solver", "arpack", "--dense", "False", "--dtype", "input"],
    "chunked": ["--chunked", "--chunk_size", "60"],
}


def main():
    tmp = Path(tempfile.mkdtemp())
    if len(sys.argv) > 1:
        plan = Path(sys.argv[1])
    else:
        bench = yaml.safe_load((ROOT / "omnibenchmark.yaml").read_text())["benchmarks"][0]
        plan = tmp / "plan"
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", bench["ref"],
                        bench["repo"], str(plan)], check=True)
        print(f"plan: {bench['repo']} @ {bench['ref']}")

    # FEAT-layout input: genes x cells, compressed by cell
    X = sp.csr_matrix(np.random.default_rng(0).poisson(1.0, size=(120, 40)).astype(float))
    with h5py.File(tmp / "m.h5", "w") as f:
        g = f.create_group("matrix")
        g["data"], g["indices"], g["indptr"] = X.data, X.indices.astype("uint32"), X.indptr
        g["shape"] = np.array([40, 120], dtype="uint32")
        g["genes"] = np.array([f"g{i}" for i in range(40)], dtype="S")
        g["barcodes"] = np.array([f"c{i}" for i in range(120)], dtype="S")

    ran, failed = 0, 0
    for mode, flags in MODES.items():
        out = tmp / mode
        out.mkdir()
        outputs = {"embedding_tsv": out / "e.tsv", "loadings_tsv": out / "l.tsv"}
        subprocess.run(
            [sys.executable, str(ROOT / "pca.py"), "--normalized_selected_h5", str(tmp / "m.h5"),
             "--n_components", "10", "--random_seed", "0", "--blas_threads", "0", *flags,
             *(a for oid, p in outputs.items() for a in ("--output", f"{oid}={p}"))],
            check=True, stdout=subprocess.DEVNULL)
        for oid, path in outputs.items():
            scripts = [s for s in sorted((plan / "validators" / STAGE / oid).glob("*"))
                       if s.suffix in RUNNERS]
            if not scripts:
                print(f"{mode}: no plan validator for {oid}")
            for s in scripts:
                rc = subprocess.run([*RUNNERS[s.suffix], str(s), str(path)]).returncode
                print(f"{mode}: {oid} {s.name} -> {'ok' if rc == 0 else f'FAILED ({rc})'}")
                ran += 1
                failed += rc != 0
    if ran == 0:
        sys.exit(f"no validators found under {plan}/validators/{STAGE}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
