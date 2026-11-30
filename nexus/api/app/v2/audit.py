"""
nexus/api/app/v2/audit.py — Bounded Ephemeral Inference Audit Ring Buffer
===========================================================================
Records up to 250 predictions in process memory with strict zero-PII guarantees
(never logs caller IP or raw transaction values) and discloses restart volatility.
"""
from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone
from uuid import uuid4

from .schemas import DataStatusLiteral, V2AuditPredictionRecord


class PredictionAuditBuffer:
    def __init__(self, maxlen: int = 250) -> None:
        self._maxlen = max(1, int(maxlen))
        self._entries: deque[V2AuditPredictionRecord] = deque(maxlen=self._maxlen)
        self._lifetime_count = 0
        self._lock = threading.Lock()

    def record(
        self,
        *,
        requested_mode: str,
        executed_mode: str | None,
        model_version: str,
        validation_status: str,
        fraud_probability: float | None,
        risk_category: str,
        data_status: DataStatusLiteral,
        explanation_available: bool,
        latency_ms: float,
    ) -> str:
        pred_id = str(uuid4())
        entry = V2AuditPredictionRecord(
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

    def snapshot(self, *, limit: int = 50, offset: int = 0) -> tuple[int, list[V2AuditPredictionRecord]]:
        with self._lock:
            items = list(self._entries)
            total = self._lifetime_count
        return total, items[offset : offset + limit]
