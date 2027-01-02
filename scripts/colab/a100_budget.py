"""Drive-backed estimated CU leases for the two A100 gates."""

from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path

from manifest import load_json, write_json


class Budget:
    def __init__(self, path: Path, limits: dict, rate: float):
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("enter the A100 hourly rate shown by Colab")
        self.path, self.limits, self.rate = path, limits, rate
        self.rows = load_json(path)["leases"] if path.exists() else []

    def remaining_cu(self, gate: int) -> float:
        def charge(row: dict) -> float:
            # An unclosed lease may still be billing, so it reserves its maximum.
            return row.get("estimated_cu", row["reserved_cu"])

        used = sum(charge(row) for row in self.rows if row["gate"] == gate)
        total = sum(map(charge, self.rows))
        return max(0.0, min(self.limits.get(f"gate{gate}_cu", 0.0) - used,
                            self.limits["total_cu"] - self.limits["release_reserve_cu"] - total))

    def acquire(self, gate: int, started: float) -> dict:
        remaining = self.remaining_cu(gate)
        deadline = started + remaining * 3600 / self.rate
        if deadline <= time.time() + 25:
            raise TimeoutError(f"Gate {gate} has insufficient CU for work and cleanup")
        row = {"id": uuid.uuid4().hex, "gate": gate, "cu_per_hour": self.rate, "started_unix": started,
               "deadline_unix": deadline, "reserved_cu": remaining}
        self.rows.append(row)
        self.save()
        return row

    def close(self, row: dict, status: str) -> None:
        elapsed = max(0., time.time() - row["started_unix"])
        row.update(wall_s=round(elapsed, 3), estimated_cu=elapsed * self.rate / 3600, status=status)
        self.save()

    def save(self) -> None:
        write_json(self.path, {"schema_version": 1, "leases": self.rows,
                               "remaining_cu": {str(gate): self.remaining_cu(gate) for gate in (1, 2)}})

    @staticmethod
    def stage_command(row: dict) -> str:
        return json.dumps(row, separators=(",", ":"))


class StageClock:
    def __init__(self, lease: dict):
        self.lease = lease
        # Leave time for terminating the worker's children and copying final diagnostics.
        self.deadline = time.monotonic() + lease["deadline_unix"] - time.time() - 25

    def remaining_seconds(self) -> float:
        return self.deadline - time.monotonic()

    def report(self, status: str, **fields) -> dict:
        elapsed = max(0., time.time() - self.lease["started_unix"])
        return {
            "gate": self.lease["gate"], "status": status, "wall_s": round(elapsed, 2),
            "estimated_cu": round(elapsed * self.lease["cu_per_hour"] / 3600, 4),
            "remaining_work_s": round(max(0., self.remaining_seconds()), 2), **fields,
        }
