"""Tests for YAML config validation and benchmark result parsers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_quant_bench import (
    get_model_size,
    load_config,
    parse_guidellm,
    parse_lm_eval,
    validate_config,
)


def test_load_default_config_validates_cleanly(tmp_path: Path) -> None:
    cfg = load_config("config.yaml", create_dirs=False)
    assert cfg["base_model"] == "Qwen/Qwen3-0.6B"
    assert len(cfg["quantization"]["schemes"]) == 4

    # Writing a custom config pointing to tmp_path creates its dirs cleanly
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["models_dir"] = str(tmp_path / "models")
    cfg["benchmarks_dir"] = str(tmp_path / "bench")
    cfg["evals_dir"] = str(tmp_path / "evals")
    custom_yaml = tmp_path / "custom.yaml"
    import yaml

    custom_yaml.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    loaded = load_config(custom_yaml, create_dirs=True)
    assert Path(loaded["output_dir"]).is_dir()
    assert Path(loaded["models_dir"]).is_dir()


def test_validate_config_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="mapping"):
        validate_config("not-a-dict")

    with pytest.raises(ValueError, match="Missing required"):
        validate_config({"base_model": "test"})

    cfg = load_config("config.yaml", create_dirs=False)
    cfg["serving"]["port"] = 70000
    with pytest.raises(ValueError, match=r"serving\.port"):
        validate_config(cfg)

    cfg = load_config("config.yaml", create_dirs=False)
    cfg["quantization"]["schemes"][0]["modifier"] = "UnknownModifier"
    with pytest.raises(ValueError, match="Unsupported modifier"):
        validate_config(cfg)

    cfg = load_config("config.yaml", create_dirs=False)
    cfg["output_dir"] = 123
    with pytest.raises(ValueError, match="output_dir"):
        validate_config(cfg)

    cfg = load_config("config.yaml", create_dirs=False)
    cfg["serving"]["startup_timeout"] = True
    with pytest.raises(ValueError, match="startup_timeout"):
        validate_config(cfg)

    cfg = load_config("config.yaml", create_dirs=False)
    cfg["serving"]["startup_timeout"] = float("nan")
    with pytest.raises(ValueError, match="startup_timeout"):
        validate_config(cfg)

    cfg = load_config("config.yaml", create_dirs=False)
    cfg["benchmark"]["lm_eval"]["tasks"] = "hellaswag"
    with pytest.raises(ValueError, match="tasks"):
        validate_config(cfg)


def test_get_model_size(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * (1024 * 1024))  # 1 MiB
    (tmp_path / "README.md").write_text("ignored", encoding="utf-8")
    size_gb = get_model_size(tmp_path)
    assert size_gb == pytest.approx(1.0 / 1024.0, rel=1e-4)


def test_parse_lm_eval_preserves_zero_accuracy() -> None:
    mock_results = {
        "results": {
            "hellaswag": {
                "acc,none": 0.0,
                "acc_norm,none": 0.41,
                "acc_stderr,none": 0.0,
                "acc_norm_stderr,none": 0.012,
            }
        }
    }
    parsed = parse_lm_eval(mock_results, ["hellaswag"])
    assert parsed["hellaswag_acc"] == 0.0
    assert parsed["hellaswag_acc_norm"] == 0.41
    assert parsed["hellaswag_acc_stderr"] == 0.0


def test_parse_guidellm(tmp_path: Path) -> None:
    mock_data = {
        "benchmarks": [
            {
                "metrics": {
                    "output_tokens_per_second": {"successful": {"mean": 15.2}},
                    "requests_per_second": {"successful": {"mean": 1.5}},
                    "time_to_first_token_ms": {
                        "successful": {"mean": 200.5, "percentiles": {"p95": 350.0, "p99": 500.0}}
                    },
                    "inter_token_latency_ms": {
                        "successful": {"mean": 18.3, "percentiles": {"p95": 25.0, "p99": 30.0}}
                    },
                    "request_totals": {"successful": 30},
                }
            }
        ]
    }
    (tmp_path / "benchmarks.json").write_text(json.dumps(mock_data), encoding="utf-8")
    parsed = parse_guidellm(tmp_path)
    assert parsed["throughput_tok_s"] == 15.2
    assert parsed["ttft_mean_ms"] == 200.5
    assert parsed["ttft_p99_ms"] == 500.0
    assert parsed["total_requests"] == 30


def test_parse_guidellm_handles_null_metrics(tmp_path: Path) -> None:
    mock_data = {
        "benchmarks": [
            {
                "metrics": {
                    "output_tokens_per_second": None,
                    "time_to_first_token_ms": {"successful": {"mean": 120.0, "percentiles": None}},
                    "inter_token_latency_ms": {"successful": None},
                    "request_totals": None,
                }
            }
        ]
    }
    (tmp_path / "benchmarks.json").write_text(json.dumps(mock_data), encoding="utf-8")
    parsed = parse_guidellm(tmp_path)
    assert parsed["throughput_tok_s"] is None
    assert parsed["ttft_mean_ms"] == 120.0
    assert parsed["ttft_p99_ms"] is None
    assert parsed["itl_mean_ms"] is None
    assert parsed["total_requests"] is None
