"""Shared linear algebra for the notebooks; experiment choices stay in cells.

Site 0 is the leftmost bit. Energies use J=1 unless explicitly changed.
The original four modules retain the already-checked elementary routines.
"""

from pathlib import Path
from time import perf_counter
import csv
import json
import platform
from datetime import datetime, timezone
from hashlib import sha256

import numpy as np
import scipy
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.sparse import coo_matrix

from models import ising_hamiltonian
from states import reduced_density_matrix as rho, haar_coefficients
from ensembles import energy_shell
from diagnostics import trace_norm_distance as distance, purity

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "results" / "spectra"
CACHE.mkdir(parents=True, exist_ok=True)


def center_sites(n, size=2):
    return list(range((n - size) // 2, (n - size) // 2 + size))


def z_values(n, site):
    """Diagonal entries of Z_site in the bitstring basis."""
    return 1 - 2 * ((np.arange(2**n) >> (n - 1 - site)) & 1)


def symmetry_basis(n, reflection=1, flip=None):
    """Columns span a reflection sector, optionally also a spin-flip sector.

    For each bitstring orbit, apply (I+r R), and also (I+f F) if requested,
    then normalize the nonzero result. R reverses bits; F complements bits.
    This produces an orthonormal basis with at most four entries per column.
    """
    visited = set()
    rows, columns, values = [], [], []
    column = 0
    for b in range(2**n):
        if b in visited:
            continue
        reverse = int(f"{b:0{n}b}"[::-1], 2)
        terms = [(b, 1), (reverse, reflection)]
        if flip is not None:
            mask = 2**n - 1
            terms += [(b ^ mask, flip), (reverse ^ mask, reflection * flip)]
        coefficients = {}
        for index, weight in terms:
            coefficients[index] = coefficients.get(index, 0) + weight
        visited.update(coefficients)
        norm = np.sqrt(sum(weight**2 for weight in coefficients.values()))
        if norm == 0:  # A symmetry can annihilate a self-symmetric bitstring.
            continue
        for index, weight in coefficients.items():
            if weight:
                rows.append(index)
                columns.append(column)
                values.append(weight / norm)
        column += 1
    return coo_matrix((values, (rows, columns)), shape=(2**n, column)).tocsr()


def spectrum(n, h, reflection=None, flip=None, J=1.0, g=1.05, refresh=False):
    """Return E,V with V in the full bitstring basis, caching expensive spectra.

    reflection=None includes both reflection sectors. At h=0, diagonalize
    the two spin-flip sectors separately unless one is requested. Eigenvectors
    then have definite symmetry labels; any remaining degeneracy still permits
    basis rotations within a sector. At nonzero h spin flip is not a
    symmetry. Use refresh=True after changing the Hamiltonian implementation.
    """
    name = f"v1_N{n}_J{J:g}_g{g:g}_h{h:g}_R{reflection}_F{flip}.npz"
    path = CACHE / name
    if path.exists() and not refresh:
        with np.load(path) as saved:
            return saved["E"], saved["V"]
    start = perf_counter()
    H = ising_hamiltonian(n, J=J, g=g, h=h)
    blocks_E, blocks_V = [], []
    reflections = [-1, 1] if reflection is None else [reflection]
    flips = ([-1, 1] if flip is None else [flip]) if h == 0 else [None]
    for r in reflections:
        for f in flips:
            Q = symmetry_basis(n, r, f)
            block = (Q.T @ H @ Q).toarray()
            energies, vectors = eigh(block, driver="evd")
            blocks_E.append(energies)
            blocks_V.append(Q @ vectors)
    E = np.concatenate(blocks_E)
    V = np.column_stack(blocks_V)
    order = np.argsort(E)
    E, V = E[order], V[:, order]
    np.savez_compressed(path, E=E, V=V, seconds=perf_counter() - start,
                        N=n, h=h, J=J, g=g)
    print(f"Computed N={n}, h={h:g}, R={reflection}, F={flip}: "
          f"{len(E)} states in {perf_counter()-start:.2f} s", flush=True)
    return E, V


def state_rhos(vectors, n, sites):
    """One small reduced matrix per column of vectors."""
    return np.array([rho(v, n, sites) for v in vectors.T])


def distances(rhos, reference):
    """Batched ||rho-reference||_1; reference may also be one per state.

    Uses the paper's unhalved trace norm, with range [0, 2] for states.
    """
    return np.abs(np.linalg.eigvalsh(rhos - reference)).sum(axis=-1)


def bath_state(vectors, n, sites):
    """Reduced uniform mixture on B; sum over S before making one bath matrix."""
    bath = [i for i in range(n) if i not in sites]
    k = vectors.shape[1]
    tensor = vectors.reshape((2,) * n + (k,))
    tensor = tensor.transpose(sites + bath + [n])
    A = tensor.reshape(2**len(sites), 2**len(bath), k)
    return sum(a @ a.conj().T for a in A) / k


def haar_sample(V_R, n, sites, count, rng):
    c = haar_coefficients(V_R.shape[1], count, rng)
    rhos = state_rhos(V_R @ c, n, sites)
    return c, rhos


def local_references(E, rhos, half_width=0.5):
    """Leave-one-out microcanonical references centered at each E_a.

    Prefix sums avoid repeatedly summing overlapping windows. A window
    with no other level gets NaN and is omitted from any reported average.
    """
    left = np.searchsorted(E, E - half_width, side="left")
    right = np.searchsorted(E, E + half_width, side="right")
    cumulative = np.concatenate([np.zeros_like(rhos[:1]), np.cumsum(rhos, axis=0)])
    counts = right - left - 1
    totals = cumulative[right] - cumulative[left] - rhos
    reference = np.full_like(rhos, np.nan)
    valid = counts > 0
    reference[valid] = totals[valid] / counts[valid, None, None]
    return reference, counts


def dephased_rho(E, V, c, n, sites, tolerance=1e-10):
    """Infinite-time reduced state, retaining coherences at degenerate energies.

    Each degenerate energy block contributes |v_block><v_block|, with the
    unnormalized v_block=sum_a c_a |E_a>. Distinct energies are dephased.
    """
    edges = np.r_[0, np.flatnonzero(np.diff(E) > tolerance) + 1, len(E)]
    result = np.zeros((2**len(sites),) * 2, dtype=complex)
    for left, right in zip(edges[:-1], edges[1:]):
        result += rho(V[:, left:right] @ c[left:right], n, sites)
    return result


def evolution(E, V, c, times, n, sites):
    """Evaluate exact spectral phases in small batches to limit working memory."""
    rhos = []
    norm_error = 0.0
    energy_error = 0.0
    initial_energy = np.dot(abs(c)**2, E)
    for start in range(0, len(times), 32):
        t = times[start:start + 32]
        coefficients = c[:, None] * np.exp(-1j * E[:, None] * t)
        # On macOS Accelerate, the full 4096-dimensional real-by-complex
        # multiplication can segfault inside libBLAS. Two real products avoid
        # that native path; the result is the same spectral evolution.
        if np.isrealobj(V):
            states = (V @ coefficients.real) + 1j * (V @ coefficients.imag)
        else:
            states = V @ coefficients
        rhos.extend(state_rhos(states, n, sites))
        norm_error = max(norm_error, np.max(abs(np.sum(abs(states)**2, axis=0) - 1)))
        energy_error = max(energy_error, np.max(abs(E @ abs(coefficients)**2 - initial_energy)))
    return np.array(rhos), float(norm_error), float(energy_error)


def canonical_weights(E, beta):
    exponent = -beta * E
    weights = np.exp(exponent - exponent.max())
    return weights / weights.sum()


def matching_beta(E, target_energy):
    return brentq(lambda beta: np.dot(canonical_weights(E, beta), E) - target_energy,
                  -50, 50)


def save_table(rows, path):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def record_run(directory, parameters):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {"parameters": parameters, "python": platform.python_version(),
                "numpy": np.__version__, "scipy": scipy.__version__,
                "recorded_utc": datetime.now(timezone.utc).isoformat(),
                "basis": "site 0 = leftmost bit; Z|0>=+|0>; Pauli operators",
                "distance_convention": "D(rho,sigma) = ||rho-sigma||_1; unhalved trace norm; range [0,2]"}
    files = ["notebook_helpers.py", "models.py", "states.py", "ensembles.py", "diagnostics.py"]
    metadata["source_sha256"] = {name: sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in files}
    notebook_path = ROOT / "notebooks" / f"{directory.name}.ipynb"
    if notebook_path.exists():
        notebook = json.loads(notebook_path.read_text())
        code = "\n\n".join("".join(cell["source"]) for cell in notebook["cells"]
                           if cell["cell_type"] == "code")
        metadata["notebook_code_sha256"] = sha256(code.encode()).hexdigest()
    (directory / "parameters.json").write_text(json.dumps(metadata, indent=2) + "\n")


def save_figure(fig, directory, name):
    """Used only in plotting cells; PNG preview and editable vector SVG."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(directory / f"{name}.svg", bbox_inches="tight")
