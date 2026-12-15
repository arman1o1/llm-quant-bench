"""Configuration loading and schema validation for llm-quant-bench."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

REQUIRED_TOP_KEYS = (
    "base_model",
    "output_dir",
    "models_dir",
    "benchmarks_dir",
    "evals_dir",
    "quantization",
    "serving",
    "benchmark",
    "perplexity",
)

SUPPORTED_MODIFIERS = frozenset({"GPTQModifier", "QuantizationModifier", "AWQModifier"})


def validate_config(cfg: Any) -> dict[str, Any]:
    """Validate configuration structure and key bounds, raising ValueError on issues."""
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a YAML mapping.")

    missing = [key for key in REQUIRED_TOP_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"Missing required configuration keys: {', '.join(missing)}")

    if not isinstance(cfg["base_model"], str) or not cfg["base_model"].strip():
        raise ValueError("'base_model' must be a non-empty string.")

    for dir_key in ("output_dir", "models_dir", "benchmarks_dir", "evals_dir"):
        if not isinstance(cfg[dir_key], str) or not cfg[dir_key].strip():
            raise ValueError(f"'{dir_key}' must be a non-empty string.")

    quant = cfg["quantization"]
    if (
        not isinstance(quant, dict)
        or not isinstance(quant.get("schemes"), list)
        or not quant["schemes"]
    ):
        raise ValueError("'quantization.schemes' must be a non-empty list.")
    for idx, scheme in enumerate(quant["schemes"]):
        if not isinstance(scheme, dict):
            raise ValueError(f"quantization.schemes[{idx}] must be a mapping.")
        for field in ("name", "modifier", "scheme"):
            if not isinstance(scheme.get(field), str) or not scheme[field].strip():
                raise ValueError(f"quantization.schemes[{idx}].{field} must be a non-empty string.")
        if scheme["modifier"] not in SUPPORTED_MODIFIERS:
            raise ValueError(
                f"Unsupported modifier '{scheme['modifier']}' in quantization.schemes[{idx}]. "
                f"Supported: {sorted(SUPPORTED_MODIFIERS)}"
            )

    serving = cfg["serving"]
    if not isinstance(serving, dict):
        raise ValueError("'serving' must be a mapping.")
    port = serving.get("port")
    if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
        raise ValueError("'serving.port' must be an integer between 1 and 65535.")
    timeout = serving.get("startup_timeout", 300)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("'serving.startup_timeout' must be a finite positive number.")

    bench = cfg["benchmark"]
    if not isinstance(bench, dict):
        raise ValueError("'benchmark' must be a mapping.")
    lm_eval_cfg = bench.get("lm_eval", {})
    tasks = lm_eval_cfg.get("tasks") if isinstance(lm_eval_cfg, dict) else None
    if (
        not isinstance(tasks, list)
        or not tasks
        or not all(isinstance(t, str) and t.strip() for t in tasks)
    ):
        raise ValueError("'benchmark.lm_eval.tasks' must be a non-empty list of non-empty strings.")

    ppl = cfg["perplexity"]
    if not isinstance(ppl, dict):
        raise ValueError("'perplexity' must be a mapping.")
    stride = ppl.get("stride")
    if not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0:
        raise ValueError("'perplexity.stride' must be a positive integer.")

    return cfg


def load_config(path: str | Path = "config.yaml", *, create_dirs: bool = True) -> dict[str, Any]:
    """Load, validate, and optionally initialize output directories for a YAML config."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = validate_config(raw)

    if create_dirs:
        for key in ("output_dir", "models_dir", "benchmarks_dir", "evals_dir"):
            Path(cfg[key]).mkdir(parents=True, exist_ok=True)

    return cfg
