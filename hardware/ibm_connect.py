"""Connect to IBM Quantum with the API key from the .env file in the repository root (or the environment)."""
import os
from pathlib import Path
from qiskit_ibm_runtime import QiskitRuntimeService

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def read_env(path):
    values = {}
    if not Path(path).exists():
        return values
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def get_service():
    token = os.environ.get("IBM_API_KEY") or read_env(ENV_FILE).get("IBM_API_KEY")
    if not token:
        raise RuntimeError("No IBM_API_KEY found. Copy .env.example to .env and add your key.")
    return QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
