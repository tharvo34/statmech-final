"""Energy-shell projectors represented by their spanning eigenvectors."""

import numpy as np
from states import coefficient_matrix


def energy_shell(energies, center=0.0, half_width=0.5):
    """Indices in the inclusive interval [center-half_width, center+half_width].

    A 1e-12 relative-to-spectrum numerical allowance includes eigenvalues on
    an endpoint despite diagonalization roundoff. No fixed-count truncation.
    """
    energies = np.asarray(energies)
    if energies.ndim != 1 or energies.size == 0 or not np.all(np.isfinite(energies)):
        raise ValueError("energies must be a nonempty finite vector")
    if not np.isfinite(center) or not np.isfinite(half_width) or half_width < 0:
        raise ValueError("center must be finite and half_width finite and nonnegative")
    tol = 1e-12 * max(1.0, np.max(np.abs(energies)), abs(center), half_width)
    indices = np.flatnonzero(np.abs(energies - center) <= half_width + tol)
    if indices.size == 0:
        raise ValueError("Empty energy shell: choose a wider window or another center")
    return indices


def reduced_ensemble(vectors, n, sites, weights=None):
    """Reduce sum_a weights[a] |v_a><v_a| on both S and B.

    Columns must be normalized. Uniform weights and orthonormal columns give
    the reduced microcanonical states of their span. General weights allow
    other incoherent mixtures later; they do not describe a coherent state.
    We explicitly sum small pure-state partial traces, not 2**n density matrices.
    """
    vectors = np.asarray(vectors)
    if vectors.ndim != 2 or vectors.shape[0] != 2**n or vectors.shape[1] == 0:
        raise ValueError("vectors must have shape (2**n, positive column count)")
    count = vectors.shape[1]
    if weights is None:
        weights = np.full(count, 1.0 / count)
    weights = np.asarray(weights, dtype=float)
    if (weights.shape != (count,) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.isclose(weights.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError("weights must be nonnegative and sum to one")
    if not np.allclose(np.sum(np.abs(vectors)**2, axis=0), 1, atol=1e-11, rtol=0):
        raise ValueError("ensemble columns must be normalized")
    sites = tuple(sites)
    a0 = coefficient_matrix(vectors[:, 0], n, sites)
    ds, db = a0.shape
    if db > 2048:
        raise ValueError("Explicit bath matrix too large for this initial implementation")
    omega_s = np.zeros((ds, ds), dtype=complex)
    omega_b = np.zeros((db, db), dtype=complex)
    for v, weight in zip(vectors.T, weights):
        a = coefficient_matrix(v, n, sites)
        omega_s += weight * (a @ a.conj().T)
        # Physical bath matrix: A.T @ A.conj(), not A.conj().T @ A.
        omega_b += weight * (a.T @ a.conj())
    return omega_s, omega_b
