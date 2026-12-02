"""Run a Bell circuit on the real ibm_fez (uses QPU time from your account)."""
from pathlib import Path
from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.executor_sampler import Sampler
from ibm_connect import get_service

service = get_service()
backend = service.backend("ibm_fez")

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()

pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
isa = pm.run(qc)
print("gate counts:", dict(isa.count_ops()))

q0, q1 = isa.layout.final_index_layout()
target = backend.target
pair = (q0, q1) if (q0, q1) in target["cz"] else (q1, q0)
print("physical qubits:", q0, q1)
print("readout errors:", target["measure"][(q0,)].error, target["measure"][(q1,)].error)
print("cz error:", target["cz"][pair].error)

shots = 4000
sampler = Sampler(mode=backend)
job = sampler.run([isa], shots=shots)
print("job id:", job.job_id())
Path(__file__).with_name("last_job_id.txt").write_text(job.job_id())

result = job.result()
counts = result[0].data.meas.get_counts()
print({k: counts.get(k, 0) / shots for k in ["00", "01", "10", "11"]})