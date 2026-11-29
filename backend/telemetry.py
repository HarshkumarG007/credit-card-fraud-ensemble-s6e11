"""Thread-safe Prometheus text exposition telemetry collector for multi-worker FastAPI serving."""

from __future__ import annotations

from collections import defaultdict
import os
import threading
from typing import Dict, List, Tuple

LATENCY_BUCKETS: Tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


def _escape_label(val: str) -> str:
    return val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class NexusMetricsRegistry:
    """In-process thread-safe Prometheus 0.0.4 metrics registry avoiding high-cardinality labels."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_requests: Dict[Tuple[str, str, str], int] = defaultdict(int)
        self._hist_counts: Dict[Tuple[str, str], List[int]] = {}
        self._hist_sum: Dict[Tuple[str, str], float] = defaultdict(float)
        self._hist_total: Dict[Tuple[str, str], int] = defaultdict(int)
        self._rate_limit_decisions: Dict[Tuple[str, str], int] = defaultdict(int)
        self._auth_rejections: int = 0
        self._surrogate_scores: Dict[str, int] = defaultdict(int)
        self._surrogate_sweep_items: int = 0

    def reset(self) -> None:
        with self._lock:
            self._http_requests.clear()
            self._hist_counts.clear()
            self._hist_sum.clear()
            self._hist_total.clear()
            self._rate_limit_decisions.clear()
            self._auth_rejections = 0
            self._surrogate_scores.clear()
            self._surrogate_sweep_items = 0

    def observe_http(self, method: str, route: str, status_code: int, duration_sec: float) -> None:
        status = str(status_code)
        with self._lock:
            self._http_requests[(method, route, status)] += 1
            hkey = (method, route)
            if hkey not in self._hist_counts:
                self._hist_counts[hkey] = [0] * (len(LATENCY_BUCKETS) + 1)
            counts = self._hist_counts[hkey]
            placed = False
            for idx, upper in enumerate(LATENCY_BUCKETS):
                if duration_sec <= upper:
                    counts[idx] += 1
                    placed = True
                    break
            if not placed:
                counts[-1] += 1
            self._hist_sum[hkey] += max(0.0, float(duration_sec))
            self._hist_total[hkey] += 1

    def inc_rate_limit(self, backend: str, outcome: str) -> None:
        with self._lock:
            self._rate_limit_decisions[(backend, outcome)] += 1

    def inc_auth_rejection(self) -> None:
        with self._lock:
            self._auth_rejections += 1

    def inc_surrogate_score(self, kind: str, items: int = 1) -> None:
        with self._lock:
            self._surrogate_scores[kind] += 1
            if kind == "sweep":
                self._surrogate_sweep_items += items

    def render_prometheus(self, duckdb_ready: bool, active_buckets: int, limiter_scope: str) -> str:
        lines: List[str] = []
        with self._lock:
            lines.extend(
                [
                    "# HELP nexus_http_requests_total Total HTTP requests handled by NEXUS API.",
                    "# TYPE nexus_http_requests_total counter",
                ]
            )
            for (method, route, status), val in sorted(self._http_requests.items()):
                lines.append(
                    f'nexus_http_requests_total{{method="{_escape_label(method)}",route="{_escape_label(route)}",status="{_escape_label(status)}"}} {val}'
                )

            lines.extend(
                [
                    "# HELP nexus_http_request_duration_seconds Request latency histogram per route.",
                    "# TYPE nexus_http_request_duration_seconds histogram",
                ]
            )
            for (method, route), counts in sorted(self._hist_counts.items()):
                m_esc = _escape_label(method)
                r_esc = _escape_label(route)
                cum = 0
                for idx, upper in enumerate(LATENCY_BUCKETS):
                    cum += counts[idx]
                    lines.append(
                        f'nexus_http_request_duration_seconds_bucket{{method="{m_esc}",route="{r_esc}",le="{upper}"}} {cum}'
                    )
                cum += counts[-1]
                lines.append(
                    f'nexus_http_request_duration_seconds_bucket{{method="{m_esc}",route="{r_esc}",le="+Inf"}} {cum}'
                )
                lines.append(
                    f'nexus_http_request_duration_seconds_sum{{method="{m_esc}",route="{r_esc}"}} {self._hist_sum[(method, route)]:.6f}'
                )
                lines.append(
                    f'nexus_http_request_duration_seconds_count{{method="{m_esc}",route="{r_esc}"}} {self._hist_total[(method, route)]}'
                )

            lines.extend(
                [
                    "# HELP nexus_rate_limit_decisions_total Rate limiter allow/block decisions by backend.",
                    "# TYPE nexus_rate_limit_decisions_total counter",
                ]
            )
            for (backend, outcome), val in sorted(self._rate_limit_decisions.items()):
                lines.append(
                    f'nexus_rate_limit_decisions_total{{backend="{_escape_label(backend)}",outcome="{_escape_label(outcome)}"}} {val}'
                )

            lines.extend(
                [
                    "# HELP nexus_auth_rejections_total Unauthorized API requests rejected by X-NEXUS-API-Key gate.",
                    "# TYPE nexus_auth_rejections_total counter",
                    f"nexus_auth_rejections_total {self._auth_rejections}",
                    "# HELP nexus_surrogate_scores_total Surrogate scoring requests by inference endpoint.",
                    "# TYPE nexus_surrogate_scores_total counter",
                ]
            )
            for kind, val in sorted(self._surrogate_scores.items()):
                lines.append(f'nexus_surrogate_scores_total{{endpoint="{_escape_label(kind)}"}} {val}')

            lines.extend(
                [
                    "# HELP nexus_surrogate_sweep_items_total Total synthetic scenarios evaluated via batch sweep.",
                    "# TYPE nexus_surrogate_sweep_items_total counter",
                    f"nexus_surrogate_sweep_items_total {self._surrogate_sweep_items}",
                    "# HELP nexus_duckdb_ready DuckDB OLAP readiness state (1=ready, 0=missing).",
                    "# TYPE nexus_duckdb_ready gauge",
                    f"nexus_duckdb_ready {1 if duckdb_ready else 0}",
                    "# HELP nexus_rate_limiter_active_buckets Tracked in-memory client IP buckets in this worker.",
                    "# TYPE nexus_rate_limiter_active_buckets gauge",
                    f"nexus_rate_limiter_active_buckets {active_buckets}",
                    "# HELP nexus_worker_info Active worker PID and limiter backend.",
                    "# TYPE nexus_worker_info gauge",
                    f'nexus_worker_info{{pid="{os.getpid()}",rate_limiter_scope="{_escape_label(limiter_scope)}"}} 1',
                ]
            )
        return "\n".join(lines) + "\n"
