"""Critical open Ising modes in the report's Pauli/Jordan-Wigner convention.

Run from the project root: .venv/bin/python experiments/plot_integrable_modes.py
Writes a publication figure as PNG and vector PDF. All energies use J=1.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import ising_hamiltonian


def critical_modes(n, J=1.0):
    """Return orthogonal U,V and singular values for g=J>0."""
    if J <= 0:
        raise ValueError("This analytic convention assumes J>0")
    sites = np.arange(1, n + 1)[:, None]
    k = (2 * np.arange(1, n + 1) - 1) * np.pi / (2 * n + 1)
    norm = 2 / np.sqrt(2 * n + 1)
    U = norm * np.cos((sites - 0.5) * k)
    V = norm * np.sin(sites * k)
    s = 2 * J * np.sin(k / 2)
    return U, s, V


def kron_all(factors):
    result = np.array([[1.0]])
    for factor in factors:
        result = np.kron(result, factor)
    return result


def verify():
    """Check analytic modes and an independent small spin-space calculation."""
    for n in (1, 2, 5, 12):
        U, s, V = critical_modes(n)
        M = np.eye(n) - np.eye(n, k=-1)
        np.testing.assert_allclose(U.T @ U, np.eye(n), atol=2e-14)
        np.testing.assert_allclose(V.T @ V, np.eye(n), atol=2e-14)
        np.testing.assert_allclose(U @ np.diag(s) @ V.T, M, atol=2e-14)

    n = 5
    U, s, V = critical_modes(n)
    I = np.eye(2)
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1, -1])
    c = np.array([kron_all([X] * j + [(Z - 1j * Y) / 2]
                          + [I] * (n - j - 1)) for j in range(n)])
    cd = c.conj().transpose(0, 2, 1)
    A, B = c + cd, 1j * (cd - c)
    At = np.einsum("ja,jkl->akl", U, A)
    Bt = np.einsum("ja,jkl->akl", V, B)
    eta = (At + 1j * Bt) / 2
    H = ising_hamiltonian(n, J=1, g=1, h=0).toarray()
    reconstructed = sum(1j * s[a] * At[a] @ Bt[a] for a in range(n))
    np.testing.assert_allclose(reconstructed, H, atol=2e-14)
    energies, states = np.linalg.eigh(H)
    signs = 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) - 1
    np.testing.assert_allclose(np.sort(signs @ s), energies, atol=3e-14)
    vacuum = states[:, 0]
    error = 0.0
    for a in range(n):
        np.testing.assert_allclose(eta[a] @ vacuum, 0, atol=1e-14)
        excited = eta[a].conj().T @ vacuum
        np.testing.assert_allclose(H @ excited, (energies[0] + 2*s[a])*excited,
                                   atol=3e-14)
        for j in range(n):
            Xj = kron_all([I]*j + [X] + [I]*(n-j-1))
            delta = np.vdot(excited, Xj @ excited) - np.vdot(vacuum, Xj @ vacuum)
            error = max(error, abs(delta + 2*U[j, a]*V[j, a]))
    assert error < 1e-13, error
    print(f"Verified orthogonality, M reconstruction, full N=5 spin spectrum, "
          f"quasiparticle states, and spin response (max error {error:.2e}).")


def make_figure():
    n = 12
    U, s, V = critical_modes(n)
    sites = np.arange(1, n + 1)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 8.1), sharex=True,
                             layout="constrained")
    fig.suptitle(r"Independent modes of the open Ising chain: $N=12$, $g=J$, $h=0$",
                 fontsize=15)
    for row, a in enumerate((0, 3, 9)):
        ax, response = axes[row]
        ax.axhline(0, color="0.75", lw=0.8)
        ax.plot(sites, U[:, a], "o-", color="#225ea8", lw=1.5, ms=4,
                label=r"$U_{j\alpha}$: coefficient of $A_j$")
        ax.plot(sites, V[:, a], "s--", color="#d95f02", lw=1.5, ms=4,
                label=r"$V_{j\alpha}$: coefficient of $B_j$")
        ax.set_title(fr"Mode $\alpha={a+1}$: $\epsilon_\alpha/J={2*s[a]:.3f}$",
                     loc="left", fontsize=12)
        ax.set_ylabel("Majorana coefficient")
        ax.set_ylim(-0.47, 0.62 if row == 0 else 0.47)
        if row == 0:
            ax.legend(fontsize=9, loc="upper right", frameon=False)
        response.axhline(0, color="0.65", lw=0.8)
        delta = -2 * U[:, a] * V[:, a]
        response.vlines(sites, 0, delta, color="#247a57", lw=1.6)
        response.plot(sites, delta, "o", color="#247a57", ms=4)
        response.set_ylabel(r"$\Delta_\alpha\langle X_j\rangle$")
        response.set_ylim(-0.34, 0.34)
        response.set_title("Spin response to occupying this mode", loc="left", fontsize=12)
        for axis in (ax, response):
            axis.set_xticks([1, 3, 6, 9, 12])
            axis.set_xlim(0.5, n+0.5)
            axis.grid(axis="y", color="0.92", lw=0.6)
    for ax in axes[-1]:
        ax.set_xlabel("Site $j$")
    out = ROOT / "figures" / "integrable_modes"
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        path = out / f"critical_modes.{suffix}"
        fig.savefig(path, dpi=200)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    verify()
    make_figure()
