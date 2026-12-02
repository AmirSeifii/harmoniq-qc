"""Pauli state tomography: measurement circuits, expectation values and linear-inversion reconstruction."""
import itertools
import numpy as np

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
         "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}


def settings(n):
    """The 3^n measurement settings; setting[j] is the basis of qubit j."""
    return list(itertools.product("XYZ", repeat=n))


def pauli_matrix(label):
    """label[j] is the Pauli on qubit j; Qiskit puts qubit 0 rightmost in the Kronecker product."""
    M = np.array([[1]])
    for j in reversed(range(len(label))):
        M = np.kron(M, PAULI[label[j]])
    return M


def with_basis(qc, setting):
    """Copy of qc that rotates each qubit's measurement basis onto Z, then measures all."""
    m = qc.copy()
    for j, b in enumerate(setting):
        if b == "X":
            m.h(j)
        elif b == "Y":
            m.sdg(j)
            m.h(j)
    m.measure_all()
    return m


def expectation(counts, label):
    """<P> from counts of a setting that matches the label; sign = (-1)^(number of 1s on non-I qubits)."""
    total = 0
    for bits, c in counts.items():
        b = bits[::-1]                                  # Qiskit prints qubit 0 last
        ones = sum(int(b[j]) for j, l in enumerate(label) if l != "I")
        total += (-1) ** ones * c
    return total / sum(counts.values())


def reconstruct(counts, f=None, average=True):
    """rho = (1/2^n) sum_P <P> P from {setting: counts}.

    average: estimate each <P> from every setting that measures it (lower variance),
             otherwise from the one setting with I replaced by Z.
    f:       readout factors 1 - 2 e_j per qubit; each <P> is divided by their product over its support.
    """
    n = len(next(iter(counts)))
    d = 2**n
    all_settings = list(counts)
    rho = np.zeros((d, d), dtype=complex)
    for label in itertools.product("IXYZ", repeat=n):
        if average:
            compatible = [s for s in all_settings if all(l in ("I", s[j]) for j, l in enumerate(label))]
            e = np.mean([expectation(counts[s], label) for s in compatible])
        else:
            e = expectation(counts[tuple("Z" if l == "I" else l for l in label)], label)
        if f is not None:
            e /= np.prod([f[j] for j, l in enumerate(label) if l != "I"])
        rho += e * pauli_matrix(label)
    rho /= d
    return (rho + rho.conj().T) / 2


def readout_factors(cal_counts, n):
    """f_j = measured <Z_j> after preparing |0...0> (ideally 1)."""
    return [expectation(cal_counts, tuple("Z" if k == j else "I" for k in range(n))) for j in range(n)]
