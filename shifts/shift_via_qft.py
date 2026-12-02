"""The time shift X^x = QFT^dagger Z^x QFT, checked against the shift matrix."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator, Statevector

n = 3
d = 2**n
omega = np.exp(2j * np.pi / d)

# --- Part A: the matrices --------------------------------------------------
def shift_matrix(x):
    """X^x: |k> -> |k+x mod d>."""
    M = np.zeros((d, d))
    for k in range(d):
        M[(k + x) % d, k] = 1
    return M

def clock_matrix(z):
    return np.diag([omega**(k * z) for k in range(d)])

F = Operator(QFTGate(n)).data          # Qiskit's QFT as a matrix
F_def = np.array([[omega**(j * k) for k in range(d)] for j in range(d)]) / np.sqrt(d)
print("Qiskit QFT == (1/sqrt d) * omega^(jk):", np.allclose(F, F_def))

# --- Part B: the QFT diagonalises the shift --------------------------------
X1 = shift_matrix(1)
D = F @ X1 @ F.conj().T                # should be diagonal
print("F X F^dag is diagonal:", np.allclose(D, np.diag(np.diag(D))))
print("its diagonal:", np.round(np.diag(D), 4))
print("equals clock Z:", np.allclose(D, clock_matrix(1)))

# --- Part C: build X^x as a circuit: QFT -> clock layer -> QFT^dag ----------
def clock_layer(qc, z):
    for j in range(n):
        qc.p(2 * np.pi * (2**j) * z / d, j)

def shift_circuit(x):
    qc = QuantumCircuit(n)
    qc.append(QFTGate(n), range(n))            # first in time: F
    clock_layer(qc, x)                          # then Z^x
    qc.append(QFTGate(n).inverse(), range(n))   # then F^dag
    return qc

for x in range(d):
    U = Operator(shift_circuit(x)).data
    print(f"x={x}: circuit == X^x exactly: {np.allclose(U, shift_matrix(x))}")

# --- Part D: what it does to a state ---------------------------------------
f = np.array([1, 2, 3, 4, 0, 0, 0, 0], float); f /= np.linalg.norm(f)
qc = QuantumCircuit(n); qc.prepare_state(f, range(n)); qc.compose(shift_circuit(2), inplace=True)
print("input  :", np.round(f, 3))
print("shifted:", np.round(Statevector(qc).data.real, 3))