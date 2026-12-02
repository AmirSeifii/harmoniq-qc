"""The QFT built by hand from H and controlled phases, the swap-free version, and its CZ cost."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez

n = 3
d = 2**n

# --- Part A: the QFT by hand ------------------------------------------------
def my_qft(n, do_swaps=True):
    qc = QuantumCircuit(n)
    for j in reversed(range(n)):              # top qubit first
        qc.h(j)
        for k in reversed(range(j)):          # controlled phases from lower qubits
            qc.cp(np.pi / 2**(j - k), k, j)
    if do_swaps:                              # reverse the qubit order
        for q in range(n // 2):
            qc.swap(q, n - 1 - q)
    return qc

print(my_qft(n).draw())
print("my QFT == Qiskit QFT:", np.allclose(Operator(my_qft(n)).data, Operator(QFTGate(n)).data))

# --- Part B: without swaps the output is the QFT with qubits reversed -------
R = QuantumCircuit(n)
for q in range(n // 2):
    R.swap(q, n - 1 - q)
lhs = Operator(my_qft(n, do_swaps=False)).data
rhs = Operator(R).data @ Operator(QFTGate(n)).data     # reverse AFTER the real QFT
print("swap-free QFT == reversal * QFT:", np.allclose(lhs, rhs))

# --- Part C: the swap-free shift X^x ----------------------------------------
def shift_matrix(x):
    M = np.zeros((d, d))
    for k in range(d):
        M[(k + x) % d, k] = 1
    return M

def shift_with_swaps(x):
    qc = QuantumCircuit(n)
    qc.compose(my_qft(n), inplace=True)
    for j in range(n):
        qc.p(2 * np.pi * 2**j * x / d, j)
    qc.compose(my_qft(n).inverse(), inplace=True)
    return qc

def shift_swap_free(x):
    qc = QuantumCircuit(n)
    qc.compose(my_qft(n, do_swaps=False), inplace=True)
    for j in range(n):                                  # qubit j now holds bit n-1-j
        qc.p(2 * np.pi * 2**(n - 1 - j) * x / d, j)
    qc.compose(my_qft(n, do_swaps=False).inverse(), inplace=True)
    return qc

for x in range(d):
    ok1 = np.allclose(Operator(shift_with_swaps(x)).data, shift_matrix(x))
    ok2 = np.allclose(Operator(shift_swap_free(x)).data, shift_matrix(x))
    print(f"x={x}: with swaps {ok1}, swap-free {ok2}")

# --- Part D: what it costs on FakeFez ---------------------------------------
fez = FakeFez()
for lvl, n_ in [(l, m) for l in (1, 3) for m in (3, 4, 5)]:
    n, d = n_, 2**n_          # the functions above read these globals
    pm = generate_preset_pass_manager(optimization_level=lvl, backend=fez, seed_transpiler=1,
                                      initial_layout=[25, 37, 45, 44, 43][:n_])
    cz_a = pm.run(shift_with_swaps(1)).count_ops().get("cz", 0)
    cz_b = pm.run(shift_swap_free(1)).count_ops().get("cz", 0)
    print(f"level {lvl}, n={n_}: shift X^1 with swaps {cz_a} CZ, swap-free {cz_b} CZ")