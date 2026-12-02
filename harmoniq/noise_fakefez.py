"""Harmoniq tomography with FakeFez noise: folded loading against shift circuits, raw against readout-mitigated."""
import time
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, StatePreparation
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeFez
from core import make_batch, density_matrix, W, window, augment, harmoniq_mse, angle_deg
from tomography import settings, with_basis, reconstruct, readout_factors

n, K = 4, 3
d = 2**n
fez = FakeFez()
layout = [26, 24, 25, 37]                                # the qubits of the hw1 run
sampler = SamplerV2.from_backend(AerSimulator.from_backend(fez))
pm = generate_preset_pass_manager(optimization_level=3, backend=fez, initial_layout=layout, seed_transpiler=11)
SETTINGS = settings(n)


def load(q):
    qc = QuantumCircuit(n)
    qc.append(StatePreparation(q), range(n))
    return qc


def shift_state(q, x, z):
    qc = load(q)
    for j in range(n):
        qc.p(2 * np.pi * 2**j * z / d, j)
    qc.append(QFTGate(n), range(n))
    for j in range(n):
        qc.p(2 * np.pi * 2**j * x / d, j)
    qc.append(QFTGate(n).inverse(), range(n))
    return qc


def run_counts(qc, shots):
    circs = pm.run([with_basis(qc, s) for s in SETTINGS])
    res = sampler.run(circs, shots=shots).result()
    return {s: res[k].data.meas.get_counts() for k, s in enumerate(SETTINGS)}, circs[0].count_ops().get("cz", 0)


cal = QuantumCircuit(n)
cal.measure_all()
f = readout_factors(sampler.run(pm.run([cal]), shots=20000).result()[0].data.meas.get_counts(), n)
print("readout factors f_j:", np.round(f, 4))
print("compare 1 - 2*error :", [round(1 - 2 * fez.target["measure"][(q,)].error, 4) for q in layout])

Q, Qn, p = make_batch(n, 4, 101)
lam = window(1)
Pex = augment(density_matrix(Qn, p), lam)
shots = 1000
for version in ("folded", "shift"):
    t = time.time()
    P_raw = np.zeros((d, d), dtype=complex)
    P_mit = np.zeros((d, d), dtype=complex)
    F_raw, F_mit, czs = [], [], []
    for i in range(len(Qn)):
        for (x, z), w in lam.items():
            psi = W(x, z, d) @ Qn[i]
            qc = load(psi) if version == "folded" else shift_state(Qn[i], x, z)
            counts, cz = run_counts(qc, shots)
            r, rm = reconstruct(counts), reconstruct(counts, f)
            P_raw += p[i] * w * r
            P_mit += p[i] * w * rm
            F_raw.append(np.real(psi.conj() @ r @ psi))
            F_mit.append(np.real(psi.conj() @ rm @ psi))
            czs.append(cz)
    for tag, P, F in (("raw", P_raw, F_raw), ("mitigated", P_mit, F_mit)):
        print(f"{version:6s} {tag:9s} CZ={np.mean(czs):.0f}  mean fidelity={np.mean(F):.3f}  "
              f"MSE={harmoniq_mse(P, Q, Qn, K):.4f}  angle={angle_deg(P, Pex, K):.1f} deg")
    print(f"  ({time.time() - t:.0f} s)")
print("reference: exact MSE 0.1903, plain PCA 0.2976")
