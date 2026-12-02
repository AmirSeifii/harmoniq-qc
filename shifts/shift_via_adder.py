"""The time shift X^x built directly as binary addition, and its CZ cost against the QFT version on FakeFez."""
import numpy as np
import networkx as nx
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez


def adder(n, x):
    """Add x > 0 modulo 2^n. Adding 2^m increments the top n-m bits; bit t flips if all lower bits are 1,
    so the top bit is flipped first."""
    qc = QuantumCircuit(n)
    for m in range(n):
        if (x >> m) & 1:
            for t in reversed(range(m, n)):
                controls = list(range(m, t))
                qc.mcx(controls, t) if controls else qc.x(t)
    return qc


def qft_shift(n, x):
    d = 2**n
    qc = QuantumCircuit(n)
    qc.append(QFTGate(n), range(n))
    for j in range(n):
        qc.p(2 * np.pi * 2**j * x / d, j)
    qc.append(QFTGate(n).inverse(), range(n))
    return qc


# Part A: the 4-qubit increment X
inc = adder(4, 1)
print(inc.draw())
print("increment == X:", np.allclose(Operator(inc).data, np.roll(np.eye(16), 1, axis=0)))
for k in (3, 7, 15):
    print(k, "->", int(np.argmax(abs(Statevector.from_int(k, 16).evolve(inc).data))))

# Part B: CZ count and circuit time, adder against QFT, on a line of connected qubits
fez = FakeFez()
graph = nx.Graph(list(fez.coupling_map.get_edges()))


def line(n, start=25):
    def dfs(path):
        if len(path) == n:
            return path
        for q in sorted(graph[path[-1]]):
            if q not in path:
                found = dfs(path + [q])
                if found:
                    return found
    return dfs([start])


for n in range(3, 8):
    pm = generate_preset_pass_manager(optimization_level=3, backend=fez, initial_layout=line(n), seed_transpiler=11)
    d = 2**n
    for x in (1, -1, 2, 3, 4, d // 2):
        A = adder(n, x) if x > 0 else adder(n, -x).inverse()
        B = qft_shift(n, x)
        if n <= 5:
            target = np.linalg.matrix_power(np.roll(np.eye(d), 1, axis=0), x % d)
            assert np.allclose(Operator(A).data, target) and np.allclose(Operator(B).data, target)
        ta, tb = pm.run(A), pm.run(B)
        ca, cb = ta.count_ops().get("cz", 0), tb.count_ops().get("cz", 0)
        us = lambda t: t.estimate_duration(fez.target, unit="s") * 1e6
        best = "adder" if ca < cb else "QFT" if cb < ca else "tie"
        print(f"n={n} x={x:3d}  adder CZ={ca:4d} ({us(ta):6.2f} us)   QFT CZ={cb:4d} ({us(tb):6.2f} us)   best={best}",
              flush=True)
