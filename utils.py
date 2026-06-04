"""
Shared utilities for the Comparative Quantization Benchmark Suite.

Functions:
    load_config         — Load and return the YAML configuration.
    get_model_size      — Calculate total size of model weight files.
    calculate_perplexity— Sliding-window perplexity on WikiText-2.
    wait_for_health     — Poll vLLM server until ready.
    parse_guidellm      — Extract key metrics from guidellm output.
    parse_lm_eval       — Extract accuracy metrics from lm_eval results.
"""

import json
import logging
import math
import os
import time
import requests
import torch
import yaml
from datasets import load_dataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> dict:
    """Load the YAML config file and return as a dict."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Ensure output directories exist
    for key in ("output_dir", "models_dir", "benchmarks_dir", "evals_dir"):
        os.makedirs(cfg[key], exist_ok=True)
    return cfg


# ---------------------------------------------------------------------------
# Model size
# ---------------------------------------------------------------------------

WEIGHT_EXTENSIONS = (".safetensors", ".bin", ".pt")


def get_model_size(model_path: str) -> float:
    """Total size of model weight files in GB."""
    total = 0
    for f in os.listdir(model_path):
        if f.endswith(WEIGHT_EXTENSIONS):
            total += os.path.getsize(os.path.join(model_path, f))
    return total / (1024 ** 3)


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------

def calculate_perplexity(
    model,
    tokenizer,
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
    max_tokens: int = 5000,
    stride: int = 512,
) -> float:
    """
    Compute sliding-window perplexity on a text dataset.

    Adapted from the L4 course notebook. Uses a sliding window with the given
    stride to compute negative log-likelihood, then returns exp(mean_nll).
    """
    ds = load_dataset(dataset_name, dataset_config, split=split)
    text = "\n\n".join(ds["text"])
    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens)
    input_ids = encodings.input_ids.to(model.device)

    nlls = []
    prev_end = 0
    for begin_loc in range(0, input_ids.size(1), stride):
        end_loc = min(begin_loc + stride, input_ids.size(1))
        trg_len = end_loc - prev_end
        input_slice = input_ids[:, begin_loc:end_loc]
        target_slice = input_slice.clone()
        target_slice[:, :-trg_len] = -100

        with torch.no_grad():
            loss = model(input_slice, labels=target_slice).loss
            nlls.append(loss * trg_len)
        prev_end = end_loc

        if end_loc >= input_ids.size(1):
            break

    ppl = math.exp(torch.stack(nlls).sum().item() / prev_end)
    return ppl


# ---------------------------------------------------------------------------
# Server health
# ---------------------------------------------------------------------------

def wait_for_health(base_url: str, timeout: int = 300, model_name: str | None = None):
    """
    Poll the vLLM server's /v1/models endpoint with exponential backoff
    until it responds 200 or the timeout is exceeded.

    Raises TimeoutError if the server doesn't become healthy in time.
    """
    deadline = time.time() + timeout
    wait = 2.0
    while time.time() < deadline:
        try:
            r = requests.get(f"{base_url}/v1/models", timeout=5)
            if r.status_code == 200:
                models = r.json().get("data", [])
                if models:
                    logger.info("Server healthy — serving: %s", [m["id"] for m in models])
                    return
        except (requests.ConnectionError, requests.Timeout, OSError):
            pass
        logger.debug("Server not ready, retrying in %.1fs...", wait)
        time.sleep(wait)
        wait = min(wait * 1.5, 30.0)

    raise TimeoutError(f"vLLM server at {base_url} did not become healthy within {timeout}s")


# ---------------------------------------------------------------------------
# Result parsers
# ---------------------------------------------------------------------------

def parse_guidellm(output_dir: str) -> dict:
    """
    Extract key serving metrics from guidellm's benchmarks.json.

    Returns a dict with throughput, TTFT, ITL, and request stats.
    """
    json_path = os.path.join(output_dir, "benchmarks.json")
    with open(json_path) as f:
        report = json.load(f)

    benchmarks = report.get("benchmarks", [])
    if not benchmarks:
        logger.warning("No benchmarks found in %s", json_path)
        return {}

    # Use the first (or only) benchmark entry for synchronous profile
    bench = benchmarks[0]
    metrics = bench.get("metrics", {})

    def _safe_get(key: str, stat: str = "mean"):
        """Safely navigate nested metric dicts."""
        container = metrics.get(key, {}).get("successful", {})
        if stat == "mean":
            return container.get("mean")
        percs = container.get("percentiles", {})
        return percs.get(stat)

    return {
        "throughput_tok_s": _safe_get("output_tokens_per_second"),
        "requests_per_second": _safe_get("requests_per_second"),
        "ttft_mean_ms": _safe_get("time_to_first_token_ms"),
        "ttft_p95_ms": _safe_get("time_to_first_token_ms", "p95"),
        "ttft_p99_ms": _safe_get("time_to_first_token_ms", "p99"),
        "itl_mean_ms": _safe_get("inter_token_latency_ms"),
        "itl_p95_ms": _safe_get("inter_token_latency_ms", "p95"),
        "itl_p99_ms": _safe_get("inter_token_latency_ms", "p99"),
        "total_requests": metrics.get("request_totals", {}).get("successful"),
    }


def parse_lm_eval(results: dict, tasks: list[str]) -> dict:
    """
    Extract accuracy metrics from an lm_eval result dict.

    Returns a flat dict like:
        {"hellaswag_acc": 0.35, "hellaswag_acc_norm": 0.41, ...}
    """
    parsed = {}
    task_results = results.get("results", {})
    for task in tasks:
        tr = task_results.get(task, {})
        parsed[f"{task}_acc"] = tr.get("acc,none") or tr.get("acc")
        parsed[f"{task}_acc_norm"] = tr.get("acc_norm,none") or tr.get("acc_norm")
        parsed[f"{task}_acc_stderr"] = tr.get("acc_stderr,none") or tr.get("acc_stderr")
        parsed[f"{task}_acc_norm_stderr"] = tr.get("acc_norm_stderr,none") or tr.get("acc_norm_stderr")
    return parsed
