"""Model weight inspection and guidellm / lm-eval result parsers."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

WEIGHT_EXTENSIONS: tuple[str, ...] = (".safetensors", ".bin", ".pt")


def get_model_size(model_path: str | Path) -> float:
    """Return total size of model weight files inside ``model_path`` in GiB."""
    root = Path(model_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Model directory not found: {root}")
    total_bytes = sum(
        entry.stat().st_size
        for entry in root.iterdir()
        if entry.is_file() and entry.name.endswith(WEIGHT_EXTENSIONS)
    )
    return float(total_bytes / (1024**3))


def parse_guidellm(output_dir: str | Path) -> dict[str, float | int | None]:
    """Extract throughput, TTFT, ITL, and request totals from guidellm's ``benchmarks.json``."""
    json_path = Path(output_dir) / "benchmarks.json"
    if not json_path.exists():
        raise FileNotFoundError(f"guidellm report not found: {json_path}")

    report: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    benchmarks = report.get("benchmarks", [])
    if not benchmarks:
        logger.warning("No benchmarks found in %s", json_path)
        return {}

    metrics: dict[str, Any] = benchmarks[0].get("metrics", {})

    def _safe_get(key: str, stat: str = "mean") -> float | None:
        metric_entry = metrics.get(key)
        container = metric_entry.get("successful") if isinstance(metric_entry, dict) else None
        if not isinstance(container, dict):
            return None
        if stat == "mean":
            val = container.get("mean")
        else:
            pcts = container.get("percentiles")
            val = pcts.get(stat) if isinstance(pcts, dict) else None
        return float(val) if val is not None else None

    req_totals = metrics.get("request_totals", {})
    successful_reqs = req_totals.get("successful") if isinstance(req_totals, dict) else None

    return {
        "throughput_tok_s": _safe_get("output_tokens_per_second"),
        "requests_per_second": _safe_get("requests_per_second"),
        "ttft_mean_ms": _safe_get("time_to_first_token_ms"),
        "ttft_p95_ms": _safe_get("time_to_first_token_ms", "p95"),
        "ttft_p99_ms": _safe_get("time_to_first_token_ms", "p99"),
        "itl_mean_ms": _safe_get("inter_token_latency_ms"),
        "itl_p95_ms": _safe_get("inter_token_latency_ms", "p95"),
        "itl_p99_ms": _safe_get("inter_token_latency_ms", "p99"),
        "total_requests": int(successful_reqs) if successful_reqs is not None else None,
    }


def _first_not_none(mapping: dict[str, Any], *keys: str) -> float | None:
    """Return the first non-None numeric value across candidate keys (preserving 0.0)."""
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return float(mapping[key])
    return None


def parse_lm_eval(results: dict[str, Any], tasks: Sequence[str]) -> dict[str, float | None]:
    """Extract accuracy metrics from an ``lm_eval`` result dict without dropping 0.0 scores."""
    parsed: dict[str, float | None] = {}
    task_results: dict[str, Any] = results.get("results", {})
    for task in tasks:
        tr = task_results.get(task, {})
        if not isinstance(tr, dict):
            tr = {}
        parsed[f"{task}_acc"] = _first_not_none(tr, "acc,none", "acc")
        parsed[f"{task}_acc_norm"] = _first_not_none(tr, "acc_norm,none", "acc_norm")
        parsed[f"{task}_acc_stderr"] = _first_not_none(tr, "acc_stderr,none", "acc_stderr")
        parsed[f"{task}_acc_norm_stderr"] = _first_not_none(
            tr, "acc_norm_stderr,none", "acc_norm_stderr"
        )
    return parsed
