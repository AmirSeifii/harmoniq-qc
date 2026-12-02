"""The frequency shift Z^z as one phase gate per qubit, built with P and with Rz."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

n = 3
d = 2**n
omega = np.exp(2j * np.pi / d)

def clock_matrix(z):
    M = np.zeros((d, d), dtype=complex)
    for i in range(d):
        M[i, i] = omega**(i * z)
    return M

def clock_circuit(z, gate="p"):
    qc = QuantumCircuit(n)
    for j in range(n):                        # one gate per qubit: j = 0, 1, ..., n-1
        theta = 2 * np.pi * (2**j) * z / d    # theta_j = 2π · 2^j · z / d
        if gate == "p":
            qc.p(theta, j)                    # P(theta) = diag(1, e^{i theta}) on qubit j
        else:
            qc.rz(theta, j)                   # Rz(theta) = e^{-i theta/2} · P(theta)
    return qc

for z in range(d):
    M = clock_matrix(z)
    for gate in ["p", "rz"]:
        U = Operator(clock_circuit(z, gate)).data
        exact =  np.allclose(U, M)
        up_to_phase = Operator(U).equiv(Operator(M))  # ignores global phase
        ratio = np.diag(U) / np.diag(M)  # all entries equal if it's a global phase
        print(z, gate, exact, up_to_phase, np.round(ratio[0], 4), np.allclose(ratio, ratio[0]))