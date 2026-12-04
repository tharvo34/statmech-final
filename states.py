"""Pure-state sampling and partial traces without full density matrices."""

import numpy as np


def coefficient_matrix(psi, n, sites):
    """Return A[s,b] in the specified subsystem-site order.

    Bath sites follow in increasing order. Arbitrary and reversed site orders
    are supported. A normalized psi has rho_S = A @ A.conj().T.
    This function does not normalize psi or silently discard its norm.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    sites = tuple(sites)
    if (any(not isinstance(i, (int, np.integer)) for i in sites)
            or len(set(sites)) != len(sites)
            or any(i < 0 or i >= n for i in sites)):
        raise ValueError("sites must be distinct integer indices in [0, n)")
    psi = np.asarray(psi)
    if psi.shape != (2**n,) or not np.all(np.isfinite(psi)):
        raise ValueError("psi must be a finite vector of length 2**n")
    bath = tuple(i for i in range(n) if i not in sites)
    return psi.reshape((2,) * n).transpose(sites + bath).reshape(2**len(sites), -1)


def reduced_density_matrix(psi, n, sites):
    """Partial trace of |psi><psi|; trace equals ||psi||**2."""
    a = coefficient_matrix(psi, n, sites)
    return a @ a.conj().T


def haar_coefficients(dimension, samples, rng):
    """Independent complex Haar unit vectors as columns.

    Both real and imaginary parts are independent N(0,1). Their common
    variance cancels in normalization. Real-only samples would use the wrong
    measure even when the Hamiltonian's eigenvectors are real.
    """
    if (not isinstance(dimension, (int, np.integer)) or dimension < 1
            or not isinstance(samples, (int, np.integer)) or samples < 1):
        raise ValueError("dimension and samples must be positive integers")
    c = rng.normal(size=(dimension, samples)) + 1j * rng.normal(size=(dimension, samples))
    return c / np.linalg.norm(c, axis=0)
