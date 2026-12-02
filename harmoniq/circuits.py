"""Harmoniq with circuits: build W(x,z)|q> from the clock layer and the QFT, rebuild P(rho), then fold."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, StatePreparation
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez
from core import make_batch, density_matrix, W, window, augment, harmoniq_mse

n, K = 4, 3
d = 2**n


def clock(qc, z):
    """Z^z: one phase gate per qubit, angle 2 pi 2^j z / d."""
    for j in range(n):
        qc.p(2 * np.pi * (2**j) * z / d, j)


def shift_block(qc, x, z):
    """W(x,z) = X^x Z^z with X^x = QFT^dagger Z^x QFT."""
    clock(qc, z)
    qc.append(QFTGate(n), range(n))
    clock(qc, x)
    qc.append(QFTGate(n).inverse(), range(n))


def state_circuit(q, x, z):
    qc = QuantumCircuit(n)
    qc.append(StatePreparation(q), range(n))
    shift_block(qc, x, z)
    return qc


Q, Qn, p = make_batch(n, 4, 101)                       # batch m4_a
rho = density_matrix(Qn, p)
lam = window(1)

q = Qn[0]
for (x, z) in lam:
    sv = Statevector(state_circuit(q, x, z)).data
    print((x, z), "circuit == W(x,z)|q>:", np.allclose(sv, W(x, z, d) @ q))

# P(rho) = sum_i p_i sum_(x,z) lam(x,z) |psi_ixz><psi_ixz|
Prho = np.zeros((d, d), dtype=complex)
for i, qi in enumerate(Qn):
    for (x, z), w in lam.items():
        sv = Statevector(state_circuit(qi, x, z)).data
        Prho += p[i] * w * np.outer(sv, sv.conj())
print("P(rho) from circuits == numpy:", np.allclose(Prho, augment(rho, lam)))
print("Harmoniq MSE from circuits:", round(harmoniq_mse(Prho, Q, Qn, K), 4))

# For classical data W(x,z)|q> is known, so it can be loaded directly ("folding").
pm = generate_preset_pass_manager(optimization_level=3, backend=FakeFez(),
                                  initial_layout=[26, 24, 25, 37], seed_transpiler=11)
cz = lambda c: pm.run(c).count_ops().get("cz", 0)
for (x, z) in [(0, 0), (1, 0), (1, 1)]:
    folded = QuantumCircuit(n)
    folded.append(StatePreparation(W(x, z, d) @ q), range(n))
    print((x, z), "CZ with shift circuit:", cz(state_circuit(q, x, z)), " CZ folded:", cz(folded))
