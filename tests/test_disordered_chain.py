"""Independent physical checks for the fixed-magnetization XXZ model."""

import itertools
import unittest
import numpy as np
from numpy.testing import assert_allclose

from models import random_field_xxz_hamiltonian
from states import reduced_density_matrix


class DisorderedChain(unittest.TestCase):
    def test_projected_kronecker_hamiltonian(self):
        fields = np.array([0.23, -1.2, 0.71, 0.4])
        J, delta = 0.8, 0.63
        sx = np.array([[0, 1], [1, 0]]) / 2
        sy = np.array([[0, -1j], [1j, 0]]) / 2
        sz = np.diag([1., -1.]) / 2
        def op(mapping):
            out = np.array([[1.]])
            for i in range(4):
                out = np.kron(out, mapping.get(i, np.eye(2)))
            return out
        full = sum(fields[i] * op({i: sz}) for i in range(4)).astype(complex)
        for i in range(3):
            full += J * (op({i: sx, i + 1: sx}) + op({i: sy, i + 1: sy})
                         + delta * op({i: sz, i + 1: sz}))
        for count in range(5):
            H, basis = random_field_xxz_hamiltonian(fields, delta, J, count)
            assert_allclose(H.toarray(), full[np.ix_(basis, basis)], atol=1e-14)
            outside = np.setdiff1d(np.arange(16), basis)
            assert_allclose(full[np.ix_(outside, basis)], 0, atol=1e-14)

    def test_noninteracting_spectrum_matches_fermion_sums(self):
        fields = np.array([0.1, -0.8, 0.35, 0.7, -0.42, 0.9])
        J, count = 0.91, 3
        one_particle = np.diag(-fields) + np.diag(np.full(5, J / 2), 1)
        one_particle += np.diag(np.full(5, J / 2), -1)
        single = np.linalg.eigvalsh(one_particle)
        expected = sorted(sum(c) + fields.sum() / 2
                          for c in itertools.combinations(single, count))
        H, _ = random_field_xxz_hamiltonian(fields, delta=0, J=J, n_down=count)
        assert_allclose(np.linalg.eigvalsh(H.toarray()), expected, atol=1e-13)

    def test_exchange_pair_analytic_spectrum(self):
        h0, h1, J, delta = 0.8, -0.3, 0.7, 1.2
        H, _ = random_field_xxz_hamiltonian([h0, h1], delta, J, 1)
        splitting = np.hypot(h0 - h1, J) / 2
        assert_allclose(np.linalg.eigvalsh(H.toarray()),
                        -J * delta / 4 + np.array([-splitting, splitting]), atol=1e-14)

    def test_free_dynamics_against_one_particle_correlation_matrix(self):
        # Independent Slater-determinant evolution checks both local memory
        # and the many-body partial trace used for entanglement.
        fields = np.array([.4, -.71, 1.1, -.32, .9, -.6])
        n = len(fields)
        H, basis = random_field_xxz_hamiltonian(fields, delta=0)
        E, V = np.linalg.eigh(H.toarray())
        initial = int('01' * (n // 2), 2)
        c = V[np.searchsorted(basis, initial)]
        bits = (basis[:, None] >> np.arange(n - 1, -1, -1)) & 1
        one = np.diag(-fields) + np.diag(np.full(n - 1, .5), 1)
        one += np.diag(np.full(n - 1, .5), -1)
        e, u = np.linalg.eigh(one)
        for t in [.37, 3.1, 20.]:
            psi = V @ (c * np.exp(-1j * E * t))
            propagator = (u * np.exp(-1j * e * t)) @ u.T
            occupied = propagator[:, 1::2]
            correlation = occupied @ occupied.conj().T
            assert_allclose(abs(psi)**2 @ bits, np.diag(correlation).real, atol=1e-12)
            full = np.zeros(2**n, complex)
            full[basis] = psi
            rho = reduced_density_matrix(full, n, list(range(n // 2)))
            p = np.linalg.eigvalsh(rho)
            p = p[p > 1e-15]
            entropy = -np.sum(p * np.log(p))
            occupations = np.clip(np.linalg.eigvalsh(correlation[:n//2, :n//2]), 1e-15, 1-1e-15)
            free_entropy = -np.sum(occupations*np.log(occupations)
                                   +(1-occupations)*np.log(1-occupations))
            self.assertAlmostEqual(entropy, free_entropy, places=11)


if __name__ == "__main__":
    unittest.main()
