"""Thread-safe in-memory telemetry, latency percentiles, and prediction audit log."""

from collections import Counter, deque
from datetime import UTC, datetime
from threading import Lock
from typing import Any


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 3)
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = rank - lo
    val = sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])
    return round(val, 3)


class TelemetryStore:
    """Stores recent HTTP request telemetry and prediction audit entries."""

    def __init__(self, max_requests: int = 500, max_predictions: int = 120) -> None:
        self._lock = Lock()
        self._started_at = datetime.now(UTC)
        self._max_requests = max_requests
        self._max_predictions = max_predictions
        self._requests: deque[dict[str, Any]] = deque(maxlen=max_requests)
        self._predictions: deque[dict[str, Any]] = deque(maxlen=max_predictions)
        self._total_requests = 0
        self._error_requests = 0
        self._status_counts: Counter[str] = Counter()
        self._endpoint_counts: Counter[str] = Counter()
        self._label_counts: Counter[str] = Counter()

    @property
    def uptime_seconds(self) -> float:
        return round((datetime.now(UTC) - self._started_at).total_seconds(), 1)

    def record_request(
        self,
        method: str,
        path: str,
        status_code: int,
        latency_ms: float,
    ) -> None:
        """Record an HTTP request event."""
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "method": method,
            "path": path,
            "status_code": status_code,
            "latency_ms": round(latency_ms, 3),
        }
        with self._lock:
            self._total_requests += 1
            if status_code >= 400:
                self._error_requests += 1
            self._status_counts[str(status_code)] += 1
            self._endpoint_counts[f"{method} {path}"] += 1
            self._requests.appendleft(entry)

    def record_prediction(
        self,
        source: str,
        label: str,
        probability: float,
        latency_ms: float,
        row_count: int = 1,
    ) -> None:
        """Record a single or batch prediction audit event."""
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "source": source,
            "label": label,
            "probability": round(probability, 4),
            "latency_ms": round(latency_ms, 3),
            "row_count": row_count,
        }
        with self._lock:
            self._label_counts[label] += row_count
            self._predictions.appendleft(entry)

    def summary(self) -> dict[str, Any]:
        """Return aggregated latency percentiles, counts, and recent logs."""
        with self._lock:
            recent = list(self._requests)
            latencies = sorted(r["latency_ms"] for r in recent)
            total = self._total_requests
            errors = self._error_requests
            error_rate = round((errors / total) * 100.0, 2) if total else 0.0
            return {
                "uptime_seconds": self.uptime_seconds,
                "total_requests": total,
                "error_requests": errors,
                "error_rate_pct": error_rate,
                "latency_ms": {
                    "p50": _percentile(latencies, 50),
                    "p95": _percentile(latencies, 95),
                    "p99": _percentile(latencies, 99),
                    "max": round(latencies[-1], 3) if latencies else 0.0,
                },
                "status_counts": dict(self._status_counts),
                "endpoint_counts": dict(self._endpoint_counts.most_common(12)),
                "label_counts": dict(self._label_counts),
                "recent_requests": recent[:80],
            }

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return most recent prediction audit records."""
        with self._lock:
            return list(self._predictions)[:limit]

    def reset(self) -> None:
        """Clear collected request and prediction counters."""
        with self._lock:
            self._requests.clear()
            self._predictions.clear()
            self._total_requests = 0
            self._error_requests = 0
            self._status_counts.clear()
            self._endpoint_counts.clear()
            self._label_counts.clear()

    def prometheus_text(self, model_version: str, model_loaded: bool) -> str:
        """Format telemetry counters as Prometheus text exposition format."""
        snap = self.summary()
        lines = [
            "# HELP predictify_requests_total Total HTTP requests processed.",
            "# TYPE predictify_requests_total counter",
            f'predictify_requests_total{{model_version="{model_version}"}} {snap["total_requests"]}',
            "# HELP predictify_request_errors_total Total HTTP 4xx/5xx responses.",
            "# TYPE predictify_request_errors_total counter",
            f'predictify_request_errors_total{{model_version="{model_version}"}} {snap["error_requests"]}',
            "# HELP predictify_latency_p95_ms Observed p95 request latency in milliseconds.",
            "# TYPE predictify_latency_p95_ms gauge",
            f'predictify_latency_p95_ms{{model_version="{model_version}"}} {snap["latency_ms"]["p95"]}',
            "# HELP predictify_model_loaded Whether the ML model is loaded in memory (1=yes).",
            "# TYPE predictify_model_loaded gauge",
            f'predictify_model_loaded{{model_version="{model_version}"}} {1 if model_loaded else 0}',
        ]
        for code, count in sorted(snap["status_counts"].items()):
            lines.append(
                f'predictify_http_responses_total{{status="{code}"}} {count}'
            )
        return "\n".join(lines) + "\n"
