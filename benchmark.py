"""
Benchmark runner for the Comparative Quantization Benchmark Suite.

For each quantized model in the manifest: boot vLLM → run guidellm → run
lm_eval → teardown → aggregate into results/summary.json.
"""

import argparse
import json
import logging
import os
import subprocess
import sys

import lm_eval

from serve import serve_model
from utils import load_config, parse_guidellm, parse_lm_eval

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# guidellm
# ---------------------------------------------------------------------------

def run_guidellm(base_url: str, model_name: str, config: dict, output_dir: str) -> dict:
    """Run guidellm benchmark via subprocess and return parsed metrics."""
    gl_cfg = config["benchmark"]["guidellm"]
    base_model = config["base_model"]
    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        sys.executable, "-m", "guidellm", "benchmark",
        "--target", base_url,
        "--model", model_name,
        "--processor", base_model,
        "--profile", gl_cfg["profile"],
        "--max-requests", str(gl_cfg["max_requests"]),
        "--data", gl_cfg["data"],
        "--output-dir", output_dir,
    ]

    logger.info("Running guidellm: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    if result.returncode != 0:
        logger.error("guidellm stderr:\n%s", result.stderr)
        raise RuntimeError(f"guidellm exited with code {result.returncode}")

    return parse_guidellm(output_dir)


# ---------------------------------------------------------------------------
# lm_eval
# ---------------------------------------------------------------------------

def run_lm_eval(base_url: str, model_name: str, config: dict) -> dict:
    """Run lm_eval via Python API and return parsed accuracy metrics."""
    eval_cfg = config["benchmark"]["lm_eval"]
    base_model = config["base_model"]
    tasks = eval_cfg["tasks"]

    completions_url = f"{base_url}/v1/completions"
    model_args = (
        f"model={model_name},"
        f"base_url={completions_url},"
        f"tokenized_requests=False,"
        f"num_concurrent={eval_cfg['num_concurrent']},"
        f"tokenizer={base_model}"
    )

    # lm_eval's local-completions backend needs this env var set
    os.environ["OPENAI_API_KEY"] = "unused"

    logger.info("Running lm_eval — tasks=%s, limit=%s", tasks, eval_cfg["limit"])
    results = lm_eval.simple_evaluate(
        model="local-completions",
        model_args=model_args,
        tasks=tasks,
        limit=eval_cfg["limit"],
        num_fewshot=eval_cfg.get("num_fewshot", 0),
    )

    return parse_lm_eval(results, tasks)


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def main(config_path: str = "config.yaml"):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(config_path)

    manifest_path = os.path.join(cfg["output_dir"], "quantization_manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)

    base_url = cfg["benchmark"]["base_url"]
    model_name = cfg["benchmark"]["served_model_name"]
    benchmarks_dir = cfg["benchmarks_dir"]
    evals_dir = cfg["evals_dir"]

    all_results = []

    # Base model entry (no serving benchmarks, only size & perplexity)
    base_info = manifest.get("base", {})
    all_results.append({
        "scheme": "base",
        "model_size_gb": base_info.get("model_size_gb"),
        "perplexity": base_info.get("perplexity"),
    })

    for scheme, info in manifest.items():
        if scheme == "base":
            continue
        if info.get("error"):
            logger.warning("Skipping %s — quantization failed", scheme)
            continue

        logger.info("=== Benchmarking scheme: %s ===", scheme)
        scheme_result = {
            "scheme": scheme,
            "model_size_gb": info.get("model_size_gb"),
            "perplexity": info.get("perplexity"),
        }

        model_path = info.get("path", "")
        gl_output_dir = os.path.join(benchmarks_dir, scheme)
        eval_output_dir = os.path.join(evals_dir, scheme)

        try:
            with serve_model(model_path, cfg, scheme):
                # guidellm
                try:
                    gl_metrics = run_guidellm(base_url, model_name, cfg, gl_output_dir)
                    scheme_result.update(gl_metrics)
                except Exception:
                    logger.exception("guidellm failed for %s", scheme)

                # lm_eval
                try:
                    eval_metrics = run_lm_eval(base_url, model_name, cfg)
                    scheme_result.update(eval_metrics)

                    # Persist per-scheme eval results
                    os.makedirs(eval_output_dir, exist_ok=True)
                    eval_file = os.path.join(eval_output_dir, "lm_eval_results.json")
                    with open(eval_file, "w") as f:
                        json.dump(eval_metrics, f, indent=2)
                except Exception:
                    logger.exception("lm_eval failed for %s", scheme)

        except Exception:
            logger.exception("Failed to serve/benchmark scheme %s", scheme)

        all_results.append(scheme_result)

    # --- Write summary ---
    summary = {"variants": all_results}
    summary_path = os.path.join(cfg["output_dir"], "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Summary written to %s", summary_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run benchmarks for all quantized models")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
