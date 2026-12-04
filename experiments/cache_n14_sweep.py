"""Cache complete N=14 eigensystems in the sectors used by notebook 09.

Run with .venv/bin/python -u experiments/cache_n14_sweep.py.
Completed fields are reused on restart. Progress and validation are written to
results/n14_eigensystem_sweep; spectra use the project's existing E,V format.
To cache additional fields without replacing the original sweep's progress:
  .venv/bin/python -u experiments/cache_n14_sweep.py --fields 1.5 2 3 5 10 \
      --progress-file progress_high_fields.json
"""

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "2"

import fcntl
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from datetime import datetime, timezone

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import ising_hamiltonian
from notebook_helpers import symmetry_basis

FIELDS = [0., .001, .002, .003, .005, .01, .02, .03, .05, .1, .2, .3, .5, 1.]
N, J, G = 14, 1., 1.05
OUT = ROOT / "results/n14_eigensystem_sweep"
CACHE = ROOT / "results/spectra"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)


def atomic_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", nargs="+", type=float, default=FIELDS,
                        help="Longitudinal fields to cache (default: original 0-to-1 sweep)")
    parser.add_argument("--progress-file", default="progress.json",
                        help="Progress filename within results/n14_eigensystem_sweep")
    args = parser.parse_args()
    fields = list(dict.fromkeys(args.fields))
    if not np.all(np.isfinite(fields)):
        parser.error("fields must be finite")
    if Path(args.progress_file).name != args.progress_file:
        parser.error("progress-file must be a filename, not a path")
    lock = (OUT / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = dict(pid=os.getpid(), status="running", N=N, J=J, g=G,
                 fields=fields, sector="R=+1; also F=+1 at h=0",
                 eigenvectors="all levels, columns in full bitstring basis",
                 completed=[], current_h=None)

    def progress(stage, **updates):
        state.update(updates, stage=stage,
                     updated_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(OUT / args.progress_file, state)
        print(f"h={state['current_h']}: {stage}", flush=True)

    try:
        with threadpool_limits(limits=2):
            for h in fields:
                started = perf_counter()
                flip = 1 if h == 0 else None
                path = CACHE / f"v1_N{N}_J{J:g}_g{G:g}_h{h:g}_R1_F{flip}.npz"
                progress("loading" if path.exists() else "building Hamiltonian", current_h=h)
                H = ising_hamiltonian(N, J=J, g=G, h=h)
                cached = path.exists()
                if cached:
                    with np.load(path) as saved:
                        E, V = saved["E"], saved["V"]
                        diagonalization_seconds = float(saved["seconds"])
                else:
                    Q = symmetry_basis(N, reflection=1, flip=flip)
                    block = np.array((Q.T @ H @ Q).toarray(), order="F")
                    progress("diagonalizing", sector_dimension=Q.shape[1])
                    diagonalization_start = perf_counter()
                    E, U = eigh(block, driver="evd", overwrite_a=True, check_finite=False)
                    del block
                    V = Q @ U
                    del U, Q
                    diagonalization_seconds = perf_counter() - diagonalization_start

                progress("validating", diagonalization_seconds=diagonalization_seconds)
                old_path = ROOT / "results/notebooks/09_ising_spectral_statistics" / (
                    f"spacing_N{N}_J{J!r}_g{G!r}_h{h!r}.npz")
                # New fields need not have an earlier eigenvalue-only run.
                # The all-vector eigen-equation checks below still apply.
                energy_error = None
                if old_path.exists():
                    with np.load(old_path) as old:
                        energy_error = float(np.max(np.abs(E - old["E"])))
                    assert energy_error < 1e-9, energy_error
                assert np.all(np.isfinite(E)) and np.all(np.diff(E) >= 0)
                expected_levels = symmetry_basis(N, reflection=1, flip=flip).shape[1]
                assert len(E) == expected_levels
                assert V.shape == (2**N, len(E))
                # Check every column's norm and eigen-equation in small batches.
                norm_error = residual_error = 0.
                for first in range(0, len(E), 128):
                    last = min(first + 128, len(E))
                    vectors = V[:, first:last]
                    assert np.all(np.isfinite(vectors))
                    norm_error = max(norm_error, float(np.max(np.abs(
                        np.sum(vectors**2, axis=0) - 1))))
                    residual = H @ vectors - vectors * E[None, first:last]
                    residual_error = max(residual_error, float(np.max(
                        np.linalg.norm(residual, axis=0))))
                sample = np.unique(np.linspace(0, len(E)-1, 64).astype(int))
                selected = V[:, sample]
                orthogonality_error = float(np.max(np.abs(
                    selected.T @ selected - np.eye(len(sample)))))
                assert max(norm_error, residual_error, orthogonality_error) < 1e-9
                del selected, vectors, residual, H

                if not cached:
                    progress("saving complete eigensystem")
                    temporary = path.with_suffix(".npz.tmp")
                    with temporary.open("wb") as handle:
                        np.savez_compressed(handle, E=E, V=V, seconds=diagonalization_seconds,
                                            N=N, h=h, J=J, g=G)
                    temporary.replace(path)
                record = dict(h=h, N=N, J=J, g=G, reflection=1, flip=flip,
                              file=str(path.relative_to(ROOT)), levels=len(E),
                              shell_count=int(np.count_nonzero(np.abs(E) <= .5)),
                              reused=cached, diagonalization_seconds=diagonalization_seconds,
                              elapsed_seconds=perf_counter()-started,
                              bytes=path.stat().st_size, energy_error=energy_error,
                              energy_reference=(str(old_path.relative_to(ROOT))
                                                if old_path.exists() else None),
                              norm_error=norm_error, residual_error=residual_error,
                              sampled_orthogonality_error=orthogonality_error)
                atomic_json(OUT / f"h{h:g}.json", record)
                state["completed"].append(record)
                progress("field complete")
                del E, V
        progress("complete", status="complete", current_h=None)
    except BaseException as error:
        progress("failed", status="failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
