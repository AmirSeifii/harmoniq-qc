"""Choose the time shift per x (adder or QFT) and compare it with the QFT shift and with folding,
using exact noisy density matrices on FakeFez (no shot noise)."""
import time
import numpy as np
import networkx as nx
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, StatePreparation
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeFez
from core import make_batch, W, window, window_radius, harmoniq_mse, angle_deg

fez = FakeFez()
sim = AerSimulator.from_backend(fez, method="density_matrix")
GRAPH = nx.Graph(list(fez.coupling_map.get_edges()))


def line(n, start=25):
    """A path of n connected physical qubits starting at `start`."""
    def dfs(path):
        if len(path) == n:
            return path
        for q in sorted(GRAPH[path[-1]]):
            if q not in path:
                found = dfs(path + [q])
                if found:
                    return found
    return dfs([start])


def clock(qc, z, qubits):
    d = 2 ** len(qubits)
    for j, q in enumerate(qubits):
        qc.p(2 * np.pi * 2**j * z / d, q)


def qft_shift(qc, x, qubits):
    k = len(qubits)
    qc.append(QFTGate(k), qubits)
    clock(qc, x, qubits)
    qc.append(QFTGate(k).inverse(), qubits)


def adder(k, x):
    """Add x > 0 modulo 2^k with multi-controlled X gates (top bit flipped first)."""
    qc = QuantumCircuit(k)
    for m in range(k):
        if (x >> m) & 1:
            for t in reversed(range(m, k)):
                controls = list(range(m, t))
                qc.mcx(controls, t) if controls else qc.x(t)
    return qc


def shift(qc, n, x, method):
    d = 2**n
    x %= d
    if x == 0:
        return
    if method == "qft":
        qft_shift(qc, x, list(range(n)))
        return
    xs = x if x <= d // 2 else x - d                    # signed shift
    m = (abs(xs) & -abs(xs)).bit_length() - 1            # strip factors of 2: x = 2^m u
    u = xs // 2**m
    top = list(range(m, n))
    if len(top) <= 4:
        sub = adder(len(top), abs(u))
        qc.compose(sub if u > 0 else sub.inverse(), top, inplace=True)
    else:
        qft_shift(qc, u, top)


def run(n, m_batch, seed, layout, K=3):
    d = 2**n
    Q, Qn, p = make_batch(n, m_batch, seed)
    lam = window(window_radius(n))
    Pex = sum(p[i] * w * np.outer(W(x, z, d) @ Qn[i], (W(x, z, d) @ Qn[i]).conj())
              for i in range(m_batch) for (x, z), w in lam.items())
    pm = generate_preset_pass_manager(optimization_level=3, backend=fez, initial_layout=layout, seed_transpiler=11)
    print(f"n={n}, m={m_batch}, exact Harmoniq MSE {harmoniq_mse(Pex, Q, Qn, K):.4f}")
    for method in ("qft", "dynamic", "folded"):
        t0 = time.time()
        P = np.zeros((d, d), dtype=complex)
        F, cz, dur = [], [], []
        for i in range(m_batch):
            for (x, z), w in lam.items():
                psi = W(x, z, d) @ Qn[i]
                qc = QuantumCircuit(n)
                if method == "folded":
                    qc.append(StatePreparation(psi), range(n))
                else:
                    qc.append(StatePreparation(Qn[i]), range(n))
                    clock(qc, z, list(range(n)))
                    shift(qc, n, x, method)
                assert np.allclose(Statevector(qc).data, psi)
                t = pm.run(qc)
                if x != 0:
                    cz.append(t.count_ops().get("cz", 0))
                    dur.append(t.estimate_duration(fez.target, unit="s") * 1e6)
                t.save_density_matrix(qubits=t.layout.final_index_layout(), label="rho")
                rho = sim.run(t).result().data()["rho"].data
                P += p[i] * w * rho
                F.append(np.real(psi.conj() @ rho @ psi))
        print(f"  {method:8s} shift circuits: CZ={np.mean(cz):6.1f}  duration={np.mean(dur):5.2f} us | "
              f"fidelity={np.mean(F):.3f}  MSE={harmoniq_mse(P, Q, Qn, K):.4f}  "
              f"angle={angle_deg(P, Pex, K):.2f} deg  ({time.time() - t0:.0f} s)", flush=True)


run(4, 4, 101, [26, 24, 25, 37])
run(5, 4, 101, line(5))
