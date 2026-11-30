"""
backend/v2/audit.py — Bounded Ephemeral Session Inference Audit Buffer
======================================================================
Stores at most 250 prediction metadata events in process memory with strict
zero-PII guarantees (never persists raw features or caller IP addresses).
"""
from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel


class V2AuditRecord(BaseModel):
    prediction_id: str
    timestamp: str
    requested_mode: str
    executed_mode: Optional[str] = None
    model_version: str
    validation_status: str
    fraud_probability: Optional[float] = None
    risk_category: str
    data_status: str
    explanation_available: bool
    latency_ms: float


class WorkbenchAuditBuffer:
    def __init__(self, maxlen: int = 250) -> None:
        self._maxlen = max(1, int(maxlen))
        self._entries: deque[V2AuditRecord] = deque(maxlen=self._maxlen)
        self._lifetime_count = 0
        self._lock = threading.Lock()

    def record(
        self,
        *,
        requested_mode: str,
        executed_mode: Optional[str],
        model_version: str,
        validation_status: str,
        fraud_probability: Optional[float],
        risk_category: str,
        data_status: str,
        explanation_available: bool,
        latency_ms: float,
    ) -> str:
        pred_id = str(uuid4())
        entry = V2AuditRecord(
            prediction_id=pred_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            requested_mode=requested_mode,
            executed_mode=executed_mode,
            model_version=model_version,
            validation_status=validation_status,
            fraud_probability=round(float(fraud_probability), 6) if fraud_probability is not None else None,
            risk_category=risk_category,
            data_status=data_status,
            explanation_available=explanation_available,
            latency_ms=round(float(latency_ms), 3),
        )
        with self._lock:
            self._entries.appendleft(entry)
            self._lifetime_count += 1
        return pred_id

    def snapshot(self, *, limit: int = 50, offset: int = 0) -> tuple[int, list[V2AuditRecord]]:
        with self._lock:
            entries = list(self._entries)
            total = self._lifetime_count
        return total, entries[offset : offset + limit]

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()
            self._lifetime_count = 0
