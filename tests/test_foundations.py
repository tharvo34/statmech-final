"""Independent small-system checks: run python -m unittest discover -s tests -v."""

import itertools
import unittest
import numpy as np
from numpy.testing import assert_allclose

from models import ising_hamiltonian, diagonalize
from states import coefficient_matrix, reduced_density_matrix, haar_coefficients
from ensembles import energy_shell, reduced_ensemble
from diagnostics import purity, trace_norm_distance, typicality_predictions


def explicit_partial_trace(rho, n, sites):
    """Slow basis-index sum, independent of reshape/transposition implementation."""
    bath = [i for i in range(n) if i not in sites]
    out = np.zeros((2**len(sites),) * 2, dtype=complex)
    bits = [tuple(map(int, f"{i:0{n}b}")) for i in range(2**n)]
    def pack(b, keep):
        return sum(b[site] << (len(keep) - 1 - j) for j, site in enumerate(keep))
    for i, bi in enumerate(bits):
        for j, bj in enumerate(bits):
            if all(bi[k] == bj[k] for k in bath):
                out[pack(bi, sites), pack(bj, sites)] += rho[i, j]
    return out


class Foundations(unittest.TestCase):
    def test_bitstring_hamiltonian_against_kronecker_construction(self):
        n, J, g, h = 4, 0.7, 1.03, -0.29
        x, z, ident = np.array([[0, 1], [1, 0]]), np.diag([1, -1]), np.eye(2)
        def operator(mapping):
            answer = np.array([[1.]])
            for i in range(n):
                answer = np.kron(answer, mapping.get(i, ident))
            return answer
        expected = sum(-J * operator({i: z, i + 1: z}) for i in range(n - 1))
        expected += sum(-g * operator({i: x}) - h * operator({i: z}) for i in range(n))
        assert_allclose(ising_hamiltonian(n, J, g, h).toarray(), expected, atol=1e-14)

    def test_independent_spin_spectrum(self):
        n, g, h = 4, 0.8, 0.3
        energies, _ = diagonalize(ising_hamiltonian(n, J=0, g=g, h=h))
        expected = sorted(sum(signs) * np.hypot(g, h)
                          for signs in itertools.product([-1, 1], repeat=n))
        assert_allclose(energies, expected, atol=1e-13)

    def test_single_spin(self):
        assert_allclose(ising_hamiltonian(1, g=2, h=3).toarray(), [[-3, -2], [-2, 3]])

    def test_eigensystem(self):
        h = ising_hamiltonian(6)
        e, v = diagonalize(h)
        assert_allclose(h @ v, v * e, atol=1e-12)
        assert_allclose(v.conj().T @ v, np.eye(64), atol=1e-12)
        self.assertTrue(np.all(np.diff(e) >= 0))

    def test_complex_partial_trace_all_site_orders(self):
        rng = np.random.default_rng(100)
        psi = haar_coefficients(8, 1, rng)[:, 0]
        full_rho = np.outer(psi, psi.conj())
        for size in range(4):
            for sites in itertools.permutations(range(3), size):
                assert_allclose(reduced_density_matrix(psi, 3, sites),
                                explicit_partial_trace(full_rho, 3, sites), atol=1e-14)

    def test_basis_site_order(self):
        psi = np.zeros(8)
        psi[4] = 1  # |100>: S=(2,0) must be |01>, not |10>.
        assert_allclose(reduced_density_matrix(psi, 3, [2, 0]), np.diag([0, 1, 0, 0]))

    def test_bell_and_product_states(self):
        bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
        assert_allclose(reduced_density_matrix(bell, 2, [0]), np.eye(2) / 2)
        plus_y = np.array([1, 1j]) / np.sqrt(2)
        product = np.kron([1, 0], plus_y)
        assert_allclose(reduced_density_matrix(product, 2, [1]), np.outer(plus_y, plus_y.conj()))

    def test_weighted_complex_ensemble(self):
        vectors = haar_coefficients(8, 3, np.random.default_rng(41))
        weights = np.array([0.2, 0.3, 0.5])
        full_rho = (vectors * weights) @ vectors.conj().T
        s, b = reduced_ensemble(vectors, 3, [2, 0], weights)
        assert_allclose(s, explicit_partial_trace(full_rho, 3, [2, 0]), atol=1e-14)
        assert_allclose(b, explicit_partial_trace(full_rho, 3, [1]), atol=1e-14)

    def test_microcanonical_basis_invariance(self):
        rng = np.random.default_rng(25)
        v, _ = np.linalg.qr(haar_coefficients(8, 3, rng))
        u, _ = np.linalg.qr(haar_coefficients(3, 3, rng))
        before = reduced_ensemble(v, 3, [1])
        after = reduced_ensemble(v @ u, 3, [1])
        for a, b in zip(before, after):
            assert_allclose(a, b, atol=1e-14)

    def test_full_space_reference_and_exact_purity(self):
        s, b = reduced_ensemble(np.eye(16), 4, [1, 2])
        assert_allclose(s, np.eye(4) / 4)
        assert_allclose(b, np.eye(4) / 4)
        self.assertAlmostEqual(typicality_predictions(s, b, 16)["haar_purity_exact"], 8 / 17)

    def test_rank_one_shell(self):
        v = haar_coefficients(8, 1, np.random.default_rng(30))
        s, b = reduced_ensemble(v, 3, [0])
        predictions = typicality_predictions(s, b, 1)
        self.assertAlmostEqual(predictions["haar_purity_exact"], purity(s))
        self.assertLess(predictions["second_moment_mean_distance_bound"], 1e-7)
        self.assertLess(trace_norm_distance(reduced_density_matrix(v[:, 0] * 1j, 3, [0]), s), 1e-14)

    def test_constrained_purity_via_exact_two_design(self):
        # Six eigenstates of Pauli X,Y,Z form an exact complex qubit 2-design.
        # This checks the Haar second moment without Monte Carlo uncertainty.
        v, _ = np.linalg.qr(haar_coefficients(8, 2, np.random.default_rng(61)))
        coefficients = [np.array([1, 0]), np.array([0, 1])]
        coefficients += [np.array([1, phase]) / np.sqrt(2) for phase in [1, -1, 1j, -1j]]
        s, b = reduced_ensemble(v, 3, [0, 2])
        purities = [purity(reduced_density_matrix(v @ c, 3, [0, 2])) for c in coefficients]
        self.assertAlmostEqual(np.mean(purities), typicality_predictions(s, b, 2)["haar_purity_exact"])

    def test_haar_normalization_complexity_and_reproducibility(self):
        a = haar_coefficients(7, 100, np.random.default_rng(44))
        b = haar_coefficients(7, 100, np.random.default_rng(44))
        assert_allclose(np.sum(abs(a)**2, axis=0), 1, atol=1e-14)
        assert_allclose(a, b)
        self.assertGreater(np.max(np.abs(a.imag)), 0.1)

    def test_shell_endpoints_degeneracies_and_empty(self):
        assert_allclose(energy_shell([-1, 0, 0, 1, 2], 0, 1), [0, 1, 2, 3])
        assert_allclose(energy_shell([-1, 0, 0, 1], 0, 0), [1, 2])
        with self.assertRaises(ValueError):
            energy_shell([1, 2], 0, 0.1)

    def test_trace_norm_distance_known_answers(self):
        zero, one = np.diag([1, 0]), np.diag([0, 1])
        self.assertAlmostEqual(trace_norm_distance(zero, one), 2)
        self.assertAlmostEqual(trace_norm_distance(zero, np.eye(2) / 2), 1)
        self.assertEqual(trace_norm_distance(zero, zero), 0)

        # Both notebook batching modes must use the same unhalved convention.
        from notebook_helpers import distances
        assert_allclose(distances(np.array([zero, one]), zero), [0, 2])
        assert_allclose(distances(np.array([zero, one]), np.array([one, zero])), [2, 2])

    def test_trace_norm_mean_bounds_full_space(self):
        # For d_S=2, d_E=8, the full-space Haar second moment is known exactly.
        predictions = typicality_predictions(np.eye(2) / 2, np.eye(8) / 8, 16)
        self.assertAlmostEqual(predictions["psw_mean_distance_bound"], 0.5)
        self.assertAlmostEqual(predictions["second_moment_mean_distance_bound"], np.sqrt(3 / 17))

    def test_batched_spectral_evolution_against_matrix_exponential(self):
        from scipy.linalg import expm
        from notebook_helpers import evolution
        h = ising_hamiltonian(4, g=1.05, h=0.5).toarray()
        energies, vectors = diagonalize(h)
        psi = haar_coefficients(16, 1, np.random.default_rng(904))[:, 0]
        times = np.linspace(0, 2, 67)  # Cross two 32-column batch boundaries.
        expected = []
        for time in times:
            state = expm(-1j * h * time) @ psi
            expected.append(explicit_partial_trace(np.outer(state, state.conj()), 4, [1, 2]))
        phases = np.exp(1j * np.linspace(0, 2, len(energies)))
        for basis in [vectors, vectors * phases]:
            result, norm_error, energy_error = evolution(
                energies, basis, basis.conj().T @ psi, times, 4, [1, 2])
            assert_allclose(result, expected, atol=1e-12)
            self.assertLess(norm_error, 1e-12)
            self.assertLess(energy_error, 1e-12)

    def test_invalid_inputs_are_rejected(self):
        for sites in [[0, 0], [2], [0.5]]:
            with self.assertRaises(ValueError):
                coefficient_matrix(np.ones(4) / 2, 2, sites)
        with self.assertRaises(ValueError):
            diagonalize(np.array([[0, 1], [0, 0]]))
        with self.assertRaises(ValueError):
            reduced_ensemble(np.eye(4), 2, [0], [0.5] * 4)
        with self.assertRaises(ValueError):
            reduced_ensemble(np.ones((4, 1)), 2, [0])


if __name__ == "__main__":
    unittest.main()
