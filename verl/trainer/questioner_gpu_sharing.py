"""Phase handoff to single-GPU Solver HTTP services, without changing rewards."""
from concurrent.futures import ThreadPoolExecutor
import os

import requests


class SolverGPUSharing:
    def __init__(self, ports=None, host=None, run_id=None):
        self.ports = list(ports) if ports is not None else [
            int(port) for port in os.environ["SKILL_SP_VLLM_BORROWED_PORTS"].split()
        ]
        if not self.ports or len(set(self.ports)) != len(self.ports):
            raise ValueError("Borrowed Solver ports must be nonempty and unique")
        self.host = host or os.getenv("VLLM_SERVICE_HOST", "127.0.0.1")
        self.run_id = run_id if run_id is not None else os.environ["RUN_ID"]

    def transition(self, action):
        if action not in ("wake", "sleep"):
            raise ValueError(action)

        def call(port):
            response = requests.post(
                f"http://{self.host}:{port}/memory/{action}",
                json={"run_id": self.run_id}, timeout=300,
            )
            response.raise_for_status()
            result = response.json()
            if result["sleeping"] != (action == "sleep"):
                raise RuntimeError(f"Solver {port} did not finish {action}: {result}")
            return result

        # All services finish the transition before the next GPU owner starts.
        with ThreadPoolExecutor(max_workers=len(self.ports)) as executor:
            return list(executor.map(call, self.ports))
