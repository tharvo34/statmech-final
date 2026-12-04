"""Open Ising chain in |b_0 ... b_(N-1)>, site 0 = most significant bit.

X and Z are Pauli matrices, NOT spin operators sigma/2. All energies are
in the units specified by J, g and h; the initial experiment sets J=1.
"""

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, issparse


def ising_hamiltonian(n, J=1.0, g=1.05, h=0.5):
    """
    Build H = -J sum ZZ - g sum X - h sum Z for an open spin chain.
    We use the z up and z down basis at each site, for 2^n total basis states. 
    The Hamiltonian is returned as a sparse matrix in CSR format.
    """
    if not isinstance(n, (int, np.integer)) or not 1 <= n <= 20:
        raise ValueError("n must be an integer between 1 and 20")
    if not np.all(np.isfinite([J, g, h])):
        raise ValueError("Hamiltonian parameters must be finite")

    number_of_states = 2**n

    # Write each basis index in binary, padded with zeros to give n spins.
    # For n=4: index 0 -> "0000", index 5 -> "0101", index 13 -> "1101".
    basis_states = []
    for state_index in range(number_of_states):
        bits = format(state_index, f"0{n}b")
        basis_states.append(bits)

    # AP: eg for n=4, 
    # basis_states = ['0000', '0001', '0010', '0011', '0100', '0101', '0110', '0111',
    #                 '1000', '1001', '1010', '1011', '1100', '1101', '1110', '1111']


    # z[state_index, site] is the spin at site 'site' in basis state 'state_index'.
    z = np.zeros((number_of_states, n), dtype=int)
    for state_index, bits in enumerate(basis_states):
        for site in range(n):
            if bits[site] == "0":
                z[state_index, site] = +1
            else:
                z[state_index, site] = -1

    # AP: eg for n=4,
    # z = [[ 1,  1,  1,  1], [ 1,  1,  1, -1], [ 1,  1, -1,  1], ...
    #       [-1, -1, -1, -1]]



    # Record matrix entries as (row, column, value).
    rows = []
    columns = []
    values = []




    # AP: GPT decided to build the Hamiltonian using the coo_matrix() 
    # function, which takes an array of values, an array of row indices, and an array of column indices,
    # and places the value at the specified row and column. 
    # It builds the Hamiltonian by iterating over each basis state, 
    # calculates the diagonal energy contributions from the J ZZ and h Z terms, 
    # and then adding off-diagonal contributions from the X term that flips spins. The resulting sparse matrix is returned in CSR format for efficient storage and computation.

    for state_index, bits in enumerate(basis_states):
        # ZZ and Z leave the state unchanged, so they go on the diagonal.
        diagonal_energy = 0.0
        for site in range(n - 1):
            left_spin = z[state_index, site]
            right_spin = z[state_index, site + 1]
            diagonal_energy += -J * left_spin * right_spin

        for site in range(n):
            diagonal_energy += -h * z[state_index, site]

        rows.append(state_index)
        columns.append(state_index)
        values.append(diagonal_energy)

        # X flips one spin. Each resulting state has matrix element -g.
        for site in range(n):
            flipped_bits = list(bits)
            if bits[site] == "0":
                flipped_bits[site] = "1"
            else:
                flipped_bits[site] = "0"

            flipped_state = "".join(flipped_bits)
            flipped_index = int(flipped_state, 2)  # Binary string -> index.

            rows.append(flipped_index)
            columns.append(state_index)
            values.append(-g)

    # Assemble the entries into a sparse matrix, keeping the same basis order.
    return coo_matrix(
        (values, (rows, columns)),
        shape=(number_of_states, number_of_states),
    ).tocsr()


def diagonalize(hamiltonian, max_dimension=4096):
    """Full Hermitian diagonalization; eigenvectors are columns, energies sorted.

    The dimension guard prevents accidental large dense allocations. A real
    4096 x 4096 matrix alone uses 128 MiB; eigenvectors and LAPACK need more.
    """
    if len(hamiltonian.shape) != 2 or hamiltonian.shape[0] != hamiltonian.shape[1]:
        raise ValueError("Hamiltonian must be square")
    if hamiltonian.shape[0] > max_dimension:
        raise ValueError("Full diagonalization exceeds the configured dimension limit")
    H = hamiltonian.toarray() if issparse(hamiltonian) else np.asarray(hamiltonian)
    if not np.allclose(H, H.conj().T, rtol=0, atol=1e-12):
        raise ValueError("Hamiltonian must be Hermitian")
    return eigh(H, driver="evd")







def random_field_xxz_hamiltonian(fields, delta=1.0, J=1.0, n_down=None):
    """Open XXZ chain in a fixed total-Sz sector; return CSR H, bitstrings.

    H = J sum(Sx Sx + Sy Sy + delta Sz Sz) + sum_i fields[i] Sz_i.
    Here S = sigma/2, unlike ising_hamiltonian's Pauli convention.
    Site 0 is the leftmost bit; bit 1 is a down spin. Random fields generally
    break reflection and spin flip, so only total Sz is resolved. At zero
    disorder additional symmetries must be resolved before level statistics.
    """
    fields = np.asarray(fields, dtype=float)
    if fields.ndim != 1 or not 2 <= len(fields) <= 20:
        raise ValueError("fields must contain 2 to 20 site fields")
    if not np.all(np.isfinite(fields)) or not np.all(np.isfinite([delta, J])):
        raise ValueError("Hamiltonian parameters must be finite")
    n = len(fields)
    n_down = n // 2 if n_down is None else n_down
    if not isinstance(n_down, (int, np.integer)) or not 0 <= n_down <= n:
        raise ValueError("n_down must be an integer in [0, n]")
    basis = np.array([b for b in range(2**n) if b.bit_count() == n_down], dtype=np.int64)
    z = 1 - 2 * ((basis[:, None] >> np.arange(n - 1, -1, -1)) & 1)
    diagonal = J * delta / 4 * np.sum(z[:, :-1] * z[:, 1:], axis=1) + z @ fields / 2
    indices = np.arange(len(basis))
    rows, cols, values = [indices], [indices], [diagonal]
    for i in range(n - 1):
        active = indices[z[:, i] != z[:, i + 1]]
        flipped = basis[active] ^ (3 << (n - 2 - i))
        rows.append(np.searchsorted(basis, flipped))
        cols.append(active)
        values.append(np.full(len(active), J / 2))
    H = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                  shape=(len(basis), len(basis))).tocsr()
    return H, basis
