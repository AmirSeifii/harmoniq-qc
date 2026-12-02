"""Transpile a Bell circuit to ibm_fez's native gates (FakeFez) and read the calibration errors."""
from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez
from qiskit_ibm_runtime.executor_sampler import Sampler

backend = FakeFez()
print("backend:", backend.name, "| qubits:", backend.num_qubits)
print("native gates:", backend.operation_names)

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()
print(qc.draw())

pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
isa = pm.run(qc)
print(isa.draw(idle_wires=False))
print("gate counts:", dict(isa.count_ops()))

layout = isa.layout.final_index_layout()
print("virtual qubit -> physical qubit:", layout)

q0, q1 = layout
target = backend.target
print("readout error q0:", target["measure"][(q0,)].error)
print("readout error q1:", target["measure"][(q1,)].error)
pair = (q0, q1) if (q0, q1) in target["cz"] else (q1, q0)
print("cz error:", target["cz"][pair].error)

sampler = Sampler(mode=backend)
counts = sampler.run([isa], shots=20_000).result()[0].data.meas.get_counts()
print({k: counts.get(k, 0) / 20_000 for k in ["00", "01", "10", "11"]})