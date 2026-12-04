"""Diagnostics; every Haar expectation here is over complex pure states."""

import numpy as np


def trace_norm_distance(rho, sigma):
    """D = ||rho - sigma||_1, the paper's unhalved trace norm (range 0 to 2)."""
    rho, sigma = np.asarray(rho), np.asarray(sigma)
    if rho.ndim != 2 or rho.shape != sigma.shape or rho.shape[0] != rho.shape[1]:
        raise ValueError("rho and sigma must be square matrices of equal shape")
    delta = rho - sigma
    if not np.allclose(delta, delta.conj().T, atol=1e-11, rtol=0):
        raise ValueError("rho - sigma must be Hermitian")
    return float(np.sum(np.abs(np.linalg.eigvalsh(delta))))


def purity(rho):
    """Tr(rho**2) for a Hermitian density matrix."""
    return float(np.vdot(rho, rho).real)


def typicality_predictions(omega_s, omega_b, shell_dimension):
    """Exact Haar purity and upper bounds on the population MEAN of D.

    PSW: E[D] <= sqrt(d_S Tr(Omega_B**2)).
    Retaining the exact second moment gives the tighter bound
    E[D] <= sqrt[d_S (d_R p_B - p_S)/(d_R+1)].
    The bound is on the mean, not each draw. Raw bounds can exceed two.
    """
    if not isinstance(shell_dimension, (int, np.integer)) or shell_dimension < 1:
        raise ValueError("shell_dimension must be a positive integer")
    ds, dr = omega_s.shape[0], shell_dimension
    ps, pb = purity(omega_s), purity(omega_b)
    exact_purity = dr / (dr + 1) * (ps + pb)
    return {
        "omega_s_purity": ps,
        "omega_b_purity": pb,
        "effective_bath_dimension": 1 / pb,
        "haar_purity_exact": exact_purity,
        "haar_hs_squared_exact": max(0.0, (dr * pb - ps) / (dr + 1)),
        "psw_mean_distance_bound": np.sqrt(ds * pb),
        "second_moment_mean_distance_bound": np.sqrt(max(0.0, ds * (dr * pb - ps) / (dr + 1))),
    }


def density_matrix_checks(rho):
    """Return numerical errors without repairing or clipping the input matrix."""
    return {
        "trace_error": float(abs(np.trace(rho) - 1)),
        "hermiticity_error": float(np.max(np.abs(rho - rho.conj().T))),
        "min_eigenvalue": float(np.linalg.eigvalsh(rho).min()),
    }
