"""Reconstruct states from measured counts (ideal simulator): a Bell state, one Harmoniq state, then P(rho)."""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2
from core import make_batch, W, window, harmoniq_mse
from tomography import settings, with_basis, reconstruct

n, K = 4, 3
d = 2**n
sim = AerSimulator()
sampler = SamplerV2()


def tomography(qc, shots):
    S = settings(qc.num_qubits)
    res = sampler.run(transpile([with_basis(qc, s) for s in S], sim), shots=shots).result()
    return reconstruct({s: res[k].data.meas.get_counts() for k, s in enumerate(S)})


def load(q):
    qc = QuantumCircuit(n)
    qc.append(StatePreparation(q), range(n))
    return qc


bell = QuantumCircuit(2)
bell.h(0)
bell.cx(0, 1)
r = tomography(bell, 4000)
print(np.round(r.real, 3))
sv = Statevector(bell).data
print("Bell fidelity <psi|rho|psi> =", round(float(np.real(sv.conj() @ r @ sv)), 4))

Q, Qn, p = make_batch(n, 4, 101)
for shots in (100, 1000, 10000):
    r = tomography(load(Qn[0]), shots)
    F = float(np.real(Qn[0].conj() @ r @ Qn[0]))
    print(f"shots={shots:6d}  fidelity={F:.4f}  min eigenvalue={np.linalg.eigvalsh(r).min():.4f}")

lam = window(1)
for shots in (100, 1000):
    P = sum(p[i] * w * tomography(load(W(x, z, d) @ Qn[i]), shots)
            for i in range(len(Qn)) for (x, z), w in lam.items())
    print(f"shots={shots}: Harmoniq MSE from tomography = {harmoniq_mse(P, Q, Qn, K):.4f}  (exact 0.1903)")
