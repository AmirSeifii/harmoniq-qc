"""A Bell circuit with readout errors: how misread bits change the counts."""
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError
from qiskit_ibm_runtime.executor_sampler import Sampler

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()

p01 = 0.05   # probability of reading 1 when the qubit is 0
p10 = 0.5    # probability of reading 0 when the qubit is 1
readout = ReadoutError([[1 - p01, p01], [p10, 1 - p10]])   # row = true value, column = value read
noise_model = NoiseModel()
noise_model.add_all_qubit_readout_error(readout)

ideal_sim = AerSimulator()
noisy_sim = AerSimulator(noise_model=noise_model)

shots = 10000

ideal_result = ideal_sim.run(qc, shots=shots).result()
noisy_result = noisy_sim.run(qc, shots=shots).result()

print("Ideal result counts:", ideal_result.get_counts())
print("Noisy result counts:", noisy_result.get_counts())
