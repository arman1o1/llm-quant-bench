"""
Quantization automator for the Comparative Quantization Benchmark Suite.

Iterates over config.quantization.schemes, quantizes the base model with
llmcompressor oneshot(), measures model size and perplexity, and writes
results/quantization_manifest.json.
"""

import argparse
import gc
import json
import logging
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
from llmcompressor.modifiers.awq import AWQModifier

from utils import load_config, get_model_size, calculate_perplexity

logger = logging.getLogger(__name__)

MODIFIER_MAP = {
    "GPTQModifier": GPTQModifier,
    "QuantizationModifier": QuantizationModifier,
    "AWQModifier": AWQModifier,
}


def _build_recipe(scheme_cfg: dict) -> list:
    """Build a oneshot recipe (list of modifiers) from a scheme config entry."""
    modifier_cls = MODIFIER_MAP[scheme_cfg["modifier"]]
    return [modifier_cls(targets="Linear", scheme=scheme_cfg["scheme"], ignore=["lm_head"])]


def _compute_perplexity(model_path: str, ppl_cfg: dict) -> float:
    """Load a model + tokenizer and compute perplexity."""
    logger.info("Computing perplexity for %s", model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype="auto", device_map="auto"
    )
    ppl = calculate_perplexity(
        model,
        tokenizer,
        dataset_name=ppl_cfg["dataset"],
        dataset_config=ppl_cfg["dataset_config"],
        split=ppl_cfg["split"],
        max_tokens=ppl_cfg["max_tokens"],
        stride=ppl_cfg["stride"],
    )
    # Free memory
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ppl


def main(config_path: str = "config.yaml"):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(config_path)

    base_model = cfg["base_model"]
    quant_cfg = cfg["quantization"]
    ppl_cfg = cfg["perplexity"]
    models_dir = cfg["models_dir"]
    output_dir = cfg["output_dir"]

    manifest = {}

    # --- Base model ---
    logger.info("Evaluating base model: %s", base_model)
    try:
        base_ppl = _compute_perplexity(base_model, ppl_cfg)
        # Base model size — download cache path not local, so use snapshot_download path
        # For HF model IDs we cannot easily get local size; try loading from cache
        from huggingface_hub import snapshot_download
        base_local = snapshot_download(base_model)
        base_size = get_model_size(base_local)
        manifest["base"] = {
            "model_size_gb": round(base_size, 4),
            "perplexity": round(base_ppl, 4),
        }
    except Exception:
        logger.exception("Failed to evaluate base model")
        manifest["base"] = {"model_size_gb": None, "perplexity": None}

    # --- Quantized schemes ---
    for scheme_cfg in quant_cfg["schemes"]:
        scheme_name = scheme_cfg["name"]
        scheme_output = os.path.join(models_dir, scheme_name)
        logger.info("=== Quantizing scheme: %s ===", scheme_name)

        try:
            recipe = _build_recipe(scheme_cfg)
            is_fp8_dynamic = scheme_cfg.get("scheme") == "FP8_DYNAMIC"

            oneshot(
                model=base_model,
                dataset=quant_cfg["calibration_dataset"],
                dataset_config_name=quant_cfg["calibration_dataset_config"],
                recipe=recipe,
                output_dir=scheme_output,
                max_seq_length=quant_cfg["max_seq_length"],
                num_calibration_samples=0 if is_fp8_dynamic else quant_cfg["num_calibration_samples"],
            )

            size_gb = get_model_size(scheme_output)
            ppl = _compute_perplexity(scheme_output, ppl_cfg)

            manifest[scheme_name] = {
                "model_size_gb": round(size_gb, 4),
                "perplexity": round(ppl, 4),
                "path": os.path.join("results", "models", scheme_name),
            }
            logger.info("Scheme %s done — size=%.2f GB, ppl=%.4f", scheme_name, size_gb, ppl)

        except Exception:
            logger.exception("Scheme %s failed", scheme_name)
            manifest[scheme_name] = {"error": True, "path": None}

        # Free memory between schemes
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Write manifest ---
    manifest_path = os.path.join(output_dir, "quantization_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Manifest written to %s", manifest_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize models for benchmarking")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
