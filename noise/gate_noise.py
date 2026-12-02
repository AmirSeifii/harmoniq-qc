"""A Bell circuit with depolarizing CX noise: how gate errors change the counts."""
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_ibm_runtime.executor_sampler import Sampler

lam = 0.02
cx_error = depolarizing_error(lam, 2)
noise_model = NoiseModel()
noise_model.add_all_qubit_quantum_error(cx_error, ["cx"])
sim = AerSimulator(noise_model=noise_model)
sampler = Sampler(mode=sim)

shots = 20_000
for pairs in [0, 5, 10, 20]:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    for _ in range(pairs):
        qc.cx(0, 1)
        qc.cx(0, 1)
    qc.measure_all()

    m = 1 + 2 * pairs
    counts = sampler.run([qc], shots=shots).result()[0].data.meas.get_counts()
    p01 = counts.get("01", 0) / shots
    p10 = counts.get("10", 0) / shots
    p11 = counts.get("11", 0) / shots
    p00 = counts.get("00", 0) / shots
    print(f"CNOTs = {m:2d}   P(01) measured = {p01:.4f}")
    print(f"               P(10) measured = {p10:.4f}")
    print(f"               P(11) measured = {p11:.4f}")
    print(f"               P(00) measured = {p00:.4f}")
    