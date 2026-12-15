"""Throughput, latency, and accuracy benchmark runner using guidellm and lm-eval."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from llm_quant_bench.config import load_config
from llm_quant_bench.parsers import parse_guidellm, parse_lm_eval
from llm_quant_bench.serve import serve_model

logger = logging.getLogger(__name__)


def run_guidellm(
    base_url: str,
    model_name: str,
    config: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, float | int | None]:
    """Run guidellm benchmark via subprocess and return parsed metrics."""
    gl_cfg = config["benchmark"]["guidellm"]
    base_model = str(config["base_model"])
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "guidellm",
        "benchmark",
        "--target",
        base_url,
        "--model",
        model_name,
        "--processor",
        base_model,
        "--profile",
        str(gl_cfg["profile"]),
        "--max-requests",
        str(gl_cfg["max_requests"]),
        "--data",
        str(gl_cfg["data"]),
        "--output-dir",
        str(out_path),
    ]

    logger.info("Running guidellm: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)

    if result.returncode != 0:
        logger.error("guidellm stderr:\n%s", result.stderr)
        raise RuntimeError(f"guidellm exited with code {result.returncode}")

    return parse_guidellm(out_path)


def run_lm_eval(
    base_url: str,
    model_name: str,
    config: dict[str, Any],
) -> dict[str, float | None]:
    """Run lm_eval via Python API and return parsed accuracy metrics."""
    try:
        import lm_eval
    except ImportError as exc:
        raise ImportError(
            'Accuracy benchmarking requires [bench] dependencies. Install with: pip install "llm-quant-bench[bench]"'
        ) from exc

    eval_cfg = config["benchmark"]["lm_eval"]
    base_model = str(config["base_model"])
    tasks: list[str] = list(eval_cfg["tasks"])

    completions_url = f"{base_url.rstrip('/')}/v1/completions"
    model_args = (
        f"model={model_name},"
        f"base_url={completions_url},"
        f"tokenized_requests=False,"
        f"num_concurrent={eval_cfg['num_concurrent']},"
        f"tokenizer={base_model}"
    )

    os.environ.setdefault("OPENAI_API_KEY", "unused")

    logger.info("Running lm_eval: tasks=%s, limit=%s", tasks, eval_cfg["limit"])
    results = lm_eval.simple_evaluate(
        model="local-completions",
        model_args=model_args,
        tasks=tasks,
        limit=eval_cfg["limit"],
        num_fewshot=int(eval_cfg.get("num_fewshot", 0)),
    )
    return parse_lm_eval(results, tasks)


def run_benchmarks(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Serve each quantized model, run guidellm + lm_eval, and write summary JSON."""
    cfg = load_config(config_path)
    output_dir = Path(cfg["output_dir"])
    manifest_path = output_dir / "quantization_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Quantization manifest not found: {manifest_path}")

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_url = str(cfg["benchmark"]["base_url"])
    model_name = str(cfg["benchmark"]["served_model_name"])
    benchmarks_dir = Path(cfg["benchmarks_dir"])
    evals_dir = Path(cfg["evals_dir"])

    all_results: list[dict[str, Any]] = []

    base_info = manifest.get("base", {})
    all_results.append(
        {
            "scheme": "base",
            "model_size_gb": base_info.get("model_size_gb"),
            "perplexity": base_info.get("perplexity"),
        }
    )

    for scheme, info in manifest.items():
        if scheme == "base":
            continue
        if info.get("error"):
            logger.warning("Skipping %s: quantization failed", scheme)
            continue

        logger.info("=== Benchmarking scheme: %s ===", scheme)
        scheme_result: dict[str, Any] = {
            "scheme": scheme,
            "model_size_gb": info.get("model_size_gb"),
            "perplexity": info.get("perplexity"),
        }

        model_path = str(info.get("path", ""))
        gl_output_dir = benchmarks_dir / scheme
        eval_output_dir = evals_dir / scheme

        try:
            with serve_model(model_path, cfg, scheme):
                try:
                    scheme_result.update(run_guidellm(base_url, model_name, cfg, gl_output_dir))
                except Exception:
                    logger.exception("guidellm failed for %s", scheme)

                try:
                    eval_metrics = run_lm_eval(base_url, model_name, cfg)
                    scheme_result.update(eval_metrics)
                    eval_output_dir.mkdir(parents=True, exist_ok=True)
                    (eval_output_dir / "lm_eval_results.json").write_text(
                        json.dumps(eval_metrics, indent=2), encoding="utf-8"
                    )
                except Exception:
                    logger.exception("lm_eval failed for %s", scheme)
        except Exception:
            logger.exception("Failed to serve/benchmark scheme %s", scheme)

        all_results.append(scheme_result)

    summary: dict[str, Any] = {"variants": all_results}
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Summary written to %s", summary_path)
    return summary
