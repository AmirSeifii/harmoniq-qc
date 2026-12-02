"""Amplitude encoding with prepare_state: 2^n numbers in n qubits, and its CZ cost on FakeFez."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeFez
from qiskit_ibm_runtime.executor_sampler import Sampler

# Part A: encode 4 numbers into 2 qubits
v = np.array([1.0, 2.0, 3.0, 4.0])
n = 2
psi = v / np.linalg.norm(v)
print("normalised amplitudes:", np.round(psi, 4))
print("predicted P(k):      ", np.round(psi**2, 4))

qc = QuantumCircuit(n)
qc.prepare_state(psi, range(n))
print(qc.draw())

sv = Statevector(qc)
print("statevector:", np.round(sv.data, 4))

qc_m = qc.copy()
qc_m.measure_all()
shots = 20_000
backend_ideal = AerSimulator()
pm = generate_preset_pass_manager(optimization_level=1, backend=backend_ideal)
res = Sampler(mode=backend_ideal).run([pm.run(qc_m)], shots=shots).result()
counts = res[0].data.meas.get_counts()
for k in range(2**n):
    b = format(k, f"0{n}b")
    print(f"  k={k} bits={b}  pred={psi[k]**2:.4f}  meas={counts.get(b,0)/shots:.4f}")

# Part B: signs are invisible to counts
v2 = np.array([1.0, -2.0, 3.0, 4.0])
psi2 = v2 / np.linalg.norm(v2)
qc2 = QuantumCircuit(n); qc2.prepare_state(psi2, range(n))
print("sign-flipped statevector:", np.round(Statevector(qc2).data, 4))
print("probabilities equal?", np.allclose(Statevector(qc2).probabilities(), sv.probabilities()))

# Part C: cost on FakeFez as n grows
fez = FakeFez()
pm_fez = generate_preset_pass_manager(optimization_level=1, backend=fez, seed_transpiler=1)
rng = np.random.default_rng(0)
for n in [1, 2, 3, 4, 5]:
    w = rng.normal(size=2**n)
    q = QuantumCircuit(n); q.prepare_state(w / np.linalg.norm(w), range(n)); q.measure_all()
    isa = pm_fez.run(q)
    ops = isa.count_ops()
    print(f"n={n}  numbers={2**n:3d}  cz={ops.get('cz',0):4d}  depth={isa.depth()}")