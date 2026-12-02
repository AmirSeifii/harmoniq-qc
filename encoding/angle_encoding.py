"""Angle encoding: one number per qubit as a rotation angle, run with a parameterised circuit."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeFez
from qiskit_ibm_runtime.executor_sampler import Sampler

# 1. One circuit with a placeholder angle
theta = Parameter("θ")
qc = QuantumCircuit(1)
qc.ry(theta, 0)
qc.measure_all()
print(qc.draw())

# 2. The data and its angles
data = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
thetas = np.pi * data
shots = 10_000

# 3. Run on an ideal simulator and on FakeFez
for name, backend in [("ideal", AerSimulator()), ("FakeFez", FakeFez())]:
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    isa = pm.run(qc)                          # transpile once, θ stays symbolic
    sampler = Sampler(mode=backend)
    pub = (isa, thetas.reshape(-1, 1))        # 5 rows = 5 runs
    result = sampler.run([pub], shots=shots).result()
    bits = result[0].data.meas                # shape (5,)

    print(name)
    for i, x in enumerate(data):
        p1 = bits[i].get_counts().get("1", 0) / shots
        pred = np.sin(thetas[i] / 2) ** 2
        x_back = (2 / np.pi) * np.arcsin(np.sqrt(p1))
        print(f"  x={x:.2f}  P1 pred={pred:.4f}  meas={p1:.4f}  decoded x={x_back:.3f}")