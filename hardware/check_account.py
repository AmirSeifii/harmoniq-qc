"""Check the IBM Quantum account usage and the ibm_fez queue."""
from ibm_connect import get_service

service = get_service()
print("usage:", service.usage())

backend = service.backend("ibm_fez")
status = backend.status()
print(backend.name, "| operational:", status.operational,
      "| jobs in queue:", status.pending_jobs)