"""Small Prometheus exposition for the single inference process."""

from threading import Lock

BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5)
_lock = Lock()
_counts = {"success": 0, "error": 0, "invalid": 0, "unavailable": 0}
_duration_count = 0
_duration_sum = 0.0
_buckets = {boundary: 0 for boundary in BUCKETS}


def observe(result: str, duration: float | None = None) -> None:
    global _duration_count, _duration_sum
    with _lock:
        _counts[result] += 1
        if duration is not None:
            _duration_count += 1
            _duration_sum += duration
            for boundary in BUCKETS:
                if duration <= boundary:
                    _buckets[boundary] += 1


def render(model_ready: bool = False) -> str:
    with _lock:
        lines = ["# HELP inference_model_ready Whether the pinned model and store are ready.",
                 "# TYPE inference_model_ready gauge",
                 f"inference_model_ready {int(model_ready)}",
                 "# HELP inference_requests_total Inference requests by outcome.",
                 "# TYPE inference_requests_total counter"]
        lines.extend(f'inference_requests_total{{result="{name}"}} {count}'
                     for name, count in _counts.items())
        lines += ["# HELP inference_duration_seconds Inference execution duration.",
                  "# TYPE inference_duration_seconds histogram"]
        lines.extend(f'inference_duration_seconds_bucket{{le="{boundary}"}} {count}'
                     for boundary, count in _buckets.items())
        lines.extend([f'inference_duration_seconds_bucket{{le="+Inf"}} {_duration_count}',
                      f"inference_duration_seconds_sum {_duration_sum}",
                      f"inference_duration_seconds_count {_duration_count}"])
    return "\n".join(lines) + "\n"
