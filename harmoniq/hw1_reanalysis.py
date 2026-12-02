"""Re-analyse the real ibm_fez shots of the hw1 run (data/hw1). No IBM connection or quota needed.

The format of the saved data:
- Each "pub" in a job is one circuit (signal i, shift x, z, gate-twirl copy r) run at 81 settings (rows).
- Shots are stored bit-packed: one byte per shot, bit j = qubit j.
- Measurement twirling: each row had a random X-flip mask before measuring; XOR undoes it.
- mmap[j] is the physical qubit that bit j was read from (routing can permute it per circuit).
- Every job has a "cal" pub: |0000> measured with random flips, used for readout correction.
"""
import json
from pathlib import Path
import numpy as np
from core import make_batch, density_matrix, window, augment, harmoniq_mse, angle_deg
from tomography import settings, expectation, reconstruct

RUN = Path(__file__).resolve().parent.parent / "data" / "hw1"
n, K = 4, 3
d = 2**n
SETTINGS = settings(n)                                   # same order as the hw1 run
PUBS = {p["id"]: p for p in json.load(open(RUN / "pubs.json"))}
CAL_QUBITS = PUBS["cal"]["mmap"]


def counts_dict(c):
    """Counts per outcome -> Qiskit-style {'0101': count} (qubit 0 rightmost)."""
    return {format(o, f"0{n}b"): int(v) for o, v in enumerate(c) if v}


def load_job(raw):
    meta = json.load(open(RUN / "hw" / f"{raw}.json"))
    arr = np.load(RUN / "hw" / f"{raw}.npz")
    states, cal = {}, None
    for k, pm in enumerate(meta["pubs"]):
        p = PUBS[pm["pub"]]
        ints = (arr[f"pub{k}"][..., 0].astype(int) & (d - 1)).reshape(len(p["masks"]), -1)
        ints = ints ^ np.array(p["masks"])[:, None]      # undo the measurement twirl
        if p["kind"] == "cal":
            cal = counts_dict(np.bincount(ints.ravel(), minlength=d))
            continue
        if p["kind"] != "state":
            continue                                     # skip the QFT benchmark circuits
        key = (p["i"], p["x"], p["z"])                   # the gate-twirl copies are summed
        e = states.setdefault(key, {"mmap": p["mmap"], "counts": {s: np.zeros(d, int) for s in SETTINGS}})
        for row, sidx in enumerate(p["settings"]):
            e["counts"][SETTINGS[sidx]] += np.bincount(ints[row], minlength=d)
    for e in states.values():
        e["counts"] = {s: counts_dict(c) for s, c in e["counts"].items()}
    return states, cal


def load_batch(raws):
    """{(i,x,z): {"counts": {setting: counts}, "f": readout factor per bit}}"""
    out = {}
    for raw in raws:
        states, cal = load_job(raw)
        f_phys = {CAL_QUBITS[j]: expectation(cal, tuple("Z" if k == j else "I" for k in range(n)))
                  for j in range(n)}
        for key, e in states.items():
            out[key] = {"counts": e["counts"], "f": [f_phys[q] for q in e["mmap"]]}
    return out


JOBS = {"m4_a": (4, 101, ["raw_m4_a"]), "m4_b": (4, 102, ["raw_m4_b"]),
        "m8_a": (8, 201, ["raw_m8_a_part1", "raw_m8_a_part2"]),
        "m8_b": (8, 202, ["raw_m8_b_part1", "raw_m8_b_part2"])}
lam = window(1)

for name, (m, seed, raws) in JOBS.items():
    Q, Qn, p = make_batch(n, m, seed)
    Pex = augment(density_matrix(Qn, p), lam)
    data = load_batch(raws)
    for average in (False, True):
        for mit in (False, True):
            R = {key: reconstruct(e["counts"], e["f"] if mit else None, average) for key, e in data.items()}
            rho_hw = sum(p[i] * R[(i, 0, 0)] for i in range(m))                 # unshifted states
            P_hw = sum(p[i] * lam[(x, z)] * R[(i, x, z)] for (i, x, z) in R)   # shifts on the chip
            P_cls = augment(rho_hw, lam)                                        # shifts done classically
            print(f"{name} avg={average!s:5} mit={mit!s:5}  pca={harmoniq_mse(rho_hw, Q, Qn, K):.4f}  "
                  f"harmoniq_chip={harmoniq_mse(P_hw, Q, Qn, K):.4f}  "
                  f"harmoniq_classical={harmoniq_mse(P_cls, Q, Qn, K):.4f}  "
                  f"angle_chip={angle_deg(P_hw, Pex, K):.1f}  angle_classical={angle_deg(P_cls, Pex, K):.1f}")
