"""Post-training quantization automator using llmcompressor."""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any

from llm_quant_bench.config import load_config
from llm_quant_bench.parsers import get_model_size
from llm_quant_bench.perplexity import calculate_perplexity

logger = logging.getLogger(__name__)


def _build_recipe(scheme_cfg: dict[str, Any]) -> list[Any]:
    """Build a oneshot quantization recipe from a scheme config entry."""
    try:
        from llmcompressor.modifiers.awq import AWQModifier
        from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
    except ImportError as exc:
        raise ImportError(
            'Quantization requires [quant] dependencies. Install with: pip install "llm-quant-bench[quant]"'
        ) from exc

    modifier_map: dict[str, Any] = {
        "GPTQModifier": GPTQModifier,
        "QuantizationModifier": QuantizationModifier,
        "AWQModifier": AWQModifier,
    }
    modifier_cls = modifier_map[scheme_cfg["modifier"]]
    return [modifier_cls(targets="Linear", scheme=scheme_cfg["scheme"], ignore=["lm_head"])]


def _compute_perplexity(model_path: str, ppl_cfg: dict[str, Any]) -> float:
    """Load model and tokenizer, compute perplexity, and release GPU memory."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("Computing perplexity for %s", model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto", device_map="auto")
    try:
        return calculate_perplexity(
            model,
            tokenizer,
            dataset_name=ppl_cfg["dataset"],
            dataset_config=ppl_cfg["dataset_config"],
            split=ppl_cfg["split"],
            max_tokens=int(ppl_cfg["max_tokens"]),
            stride=int(ppl_cfg["stride"]),
        )
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_quantization(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Quantize configured schemes, measure size/perplexity, and write manifest JSON."""
    try:
        import torch
        from huggingface_hub import snapshot_download
        from llmcompressor import oneshot
    except ImportError as exc:
        raise ImportError(
            'Quantization requires [quant] dependencies. Install with: pip install "llm-quant-bench[quant]"'
        ) from exc

    cfg = load_config(config_path)
    base_model = str(cfg["base_model"])
    quant_cfg = cfg["quantization"]
    ppl_cfg = cfg["perplexity"]
    models_dir = Path(cfg["models_dir"])
    output_dir = Path(cfg["output_dir"])

    manifest: dict[str, Any] = {}

    logger.info("Evaluating base model: %s", base_model)
    try:
        base_ppl = _compute_perplexity(base_model, ppl_cfg)
        base_local = base_model if Path(base_model).is_dir() else snapshot_download(base_model)
        base_size = get_model_size(base_local)
        manifest["base"] = {
            "model_size_gb": round(base_size, 4),
            "perplexity": round(base_ppl, 4),
        }
    except Exception:
        logger.exception("Failed to evaluate base model")
        manifest["base"] = {"model_size_gb": None, "perplexity": None}

    for scheme_cfg in quant_cfg["schemes"]:
        scheme_name = str(scheme_cfg["name"])
        scheme_output = models_dir / scheme_name
        logger.info("=== Quantizing scheme: %s ===", scheme_name)

        try:
            recipe = _build_recipe(scheme_cfg)
            is_fp8_dynamic = scheme_cfg.get("scheme") == "FP8_DYNAMIC"

            oneshot(
                model=base_model,
                dataset=quant_cfg["calibration_dataset"],
                dataset_config_name=quant_cfg["calibration_dataset_config"],
                recipe=recipe,
                output_dir=str(scheme_output),
                max_seq_length=int(quant_cfg["max_seq_length"]),
                num_calibration_samples=0
                if is_fp8_dynamic
                else int(quant_cfg["num_calibration_samples"]),
            )

            size_gb = get_model_size(scheme_output)
            ppl = _compute_perplexity(str(scheme_output), ppl_cfg)

            manifest[scheme_name] = {
                "model_size_gb": round(size_gb, 4),
                "perplexity": round(ppl, 4),
                "path": str(scheme_output),
            }
            logger.info("Scheme %s done: size=%.2f GB, ppl=%.4f", scheme_name, size_gb, ppl)
        except Exception:
            logger.exception("Scheme %s failed", scheme_name)
            manifest[scheme_name] = {"error": True, "path": None}

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest_path = output_dir / "quantization_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Manifest written to %s", manifest_path)
    return manifest
