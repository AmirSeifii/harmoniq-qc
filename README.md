# Harmoniq on a quantum computer

Code for running Harmoniq, a data augmentation method for PCA, on IBM quantum hardware with Qiskit. Each signal is loaded as a quantum state, shifted slightly in time and frequency, and the shifted copies are mixed with a window λ. PCA is then done on the augmented density matrix

```
P_λ(ρ) = Σ λ(x,z) W(x,z) ρ W(x,z)†,     W(x,z) = X^x Z^z
```

The repository has two parts: the quantum computing concepts Harmoniq is built from, and Harmoniq itself.

## Structure

```
noise/          errors on real hardware
  readout_noise.py         misread bits in a Bell circuit
  gate_noise.py            depolarizing CX noise and how it compounds
  transpile_fake_fez.py    native gates (rz, sx, cz) of ibm_fez and calibration errors

hardware/       running on a real IBM machine
  ibm_connect.py           connects with the key from .env
  check_account.py         usage and queue of ibm_fez
  run_bell.py              a Bell circuit on the real ibm_fez (uses QPU time)

encoding/       loading classical data into qubits
  angle_encoding.py        one number per qubit as a rotation angle
  amplitude_encoding.py    2^n numbers as amplitudes, and its CZ cost

shifts/         the time-frequency shifts W(x,z) = X^x Z^z
  clock_gate.py            Z^z (frequency shift) as one phase gate per qubit
  shift_via_qft.py         X^x (time shift) = QFT† Z^x QFT
  qft_circuit.py           the QFT from H and controlled phases, swap-free version, cost
  shift_via_adder.py       X^x as binary addition, and when it beats the QFT

harmoniq/       Harmoniq itself
  core.py                  data, density matrix, channel, PCA denoising (shared)
  tomography.py            Pauli tomography and readout correction (shared)
  reference.py             Harmoniq in numpy: plain PCA against Harmoniq
  circuits.py              P_λ(ρ) built from circuits; "folding" for classical data
  tomography_ideal.py      reading the states out with tomography (ideal simulator)
  noise_fakefez.py         the same with ibm_fez noise, with and without readout correction
  dynamic_shift.py         choosing adder or QFT per shift, with exact noisy simulation
  hw1_reanalysis.py        re-analysis of a real ibm_fez run from data/hw1

data/hw1/       saved shots of a Harmoniq run on ibm_fez (n = 4, four batches)
```

Every script runs on its own from the repository root, for example `python harmoniq/reference.py`. Only the two scripts in `hardware/` that connect to IBM need an account; everything else runs on a laptop with Qiskit's simulators and the FakeFez noise model.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12, Qiskit 2.5.2, Qiskit Aer 0.17.2 and qiskit-ibm-runtime 0.51.0.

## The .env file (IBM API key)

The scripts in `hardware/` need an IBM Quantum API key. It is read from a file called `.env` in the repository root:

```bash
cp .env.example .env
```

Then open `.env` and replace the placeholder with your own key:

```
IBM_API_KEY=your-ibm-quantum-api-key
```

You can create a key on the IBM Quantum Platform (quantum.cloud.ibm.com) under your account settings. `hardware/ibm_connect.py` reads `IBM_API_KEY` from `.env`, or from an environment variable of the same name if it is set.

`.env` is listed in `.gitignore`, so git will not commit it. Never put the key in a script, a notebook or a commit; anyone with the key can run jobs on your account. Only `.env.example`, which contains a placeholder, belongs in the repository.

## Main results

On the paper's synthetic data (n = 4 qubits, 16-dimensional signals, σ = 0.1, K = 3, 3×3 window):

| batch | plain PCA (exact) | Harmoniq (exact) | Harmoniq on ibm_fez, shifts on the chip | Harmoniq on ibm_fez, shifts done classically |
|---|---|---|---|---|
| m4_a | 0.298 | 0.190 | 0.193 | 0.190 |
| m4_b | 0.446 | 0.339 | 0.346 | 0.342 |
| m8_a | 0.245 | 0.201 | 0.201 | 0.203 |
| m8_b | 0.289 | 0.232 | 0.243 | 0.241 |

Denoising MSE, lower is better (`harmoniq/reference.py`, `harmoniq/hw1_reanalysis.py`).

- Harmoniq beats plain PCA in all four batches on real hardware.
- Applying the shifts classically to the measured unshifted states is about as good as applying them on the chip, so with tomography as readout the shift circuits are not needed. For classical data the shifted state can also be loaded directly: 13 CZ instead of 47.
- The remaining error on hardware is consistent with shot noise from tomography. In simulation, ibm_fez-like noise barely moves the principal components at n = 4.
- Below 5 qubits a direct adder is a cheaper time shift than the QFT; from 5 qubits on the QFT is cheaper for odd shifts (`shifts/shift_via_adder.py`).
