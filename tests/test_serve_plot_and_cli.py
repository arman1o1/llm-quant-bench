"""Tests for vLLM server manager, headless Pareto plotting, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml

from llm_quant_bench import (
    compute_pareto_front,
    load_config,
    plot_dashboard,
    plot_pareto,
    serve_model,
    wait_for_health,
    write_comparison_table,
)
from llm_quant_bench.cli import check_prerequisites
from llm_quant_bench.cli import main as cli_main
from llm_quant_bench.serve import _health_host, start_server


def test_wait_for_health_retries_and_checks_model_name() -> None:
    resp_wrong_model = MagicMock(status_code=200)
    resp_wrong_model.json.return_value = {"data": [{"id": "other-model"}]}

    resp_ready = MagicMock(status_code=200)
    resp_ready.json.return_value = {"data": [{"id": "benchmark-model"}]}

    with (
        patch(
            "llm_quant_bench.serve.requests.get", side_effect=[resp_wrong_model, resp_ready]
        ) as mock_get,
        patch("llm_quant_bench.serve.time.sleep"),
    ):
        wait_for_health(
            "http://127.0.0.1:8000", timeout=10.0, model_name="benchmark-model", initial_wait=0.01
        )
        assert mock_get.call_count == 2


def test_serve_model_uses_configured_model_name_loopback_and_closes_log(tmp_path: Path) -> None:
    cfg = load_config("config.yaml", create_dirs=False)
    cfg["benchmarks_dir"] = str(tmp_path / "bench")
    cfg["benchmark"]["served_model_name"] = "custom-served-name"
    cfg["serving"]["host"] = "0.0.0.0"

    fake_proc = MagicMock()
    fake_proc.poll.return_value = 0  # Simulate already-exited process to verify log still closes
    fake_proc.returncode = 0

    with (
        patch("llm_quant_bench.serve.subprocess.Popen", return_value=fake_proc) as mock_popen,
        patch("llm_quant_bench.serve.wait_for_health") as mock_health,
    ):
        with serve_model("/models/gptq", cfg, "GPTQ-W4A16") as proc:
            assert proc is fake_proc

        called_cmd = mock_popen.call_args.args[0]
        assert "--served-model-name" in called_cmd
        assert "custom-served-name" in called_cmd
        # 0.0.0.0 must translate to 127.0.0.1 for local health checks
        assert mock_health.call_args.args[0] == "http://127.0.0.1:8000"
        log_handle = mock_popen.call_args.kwargs["stdout"]
        assert log_handle.closed is True


def test_health_host_and_fail_fast_and_popen_error(tmp_path: Path) -> None:
    assert _health_host("0.0.0.0") == "127.0.0.1"
    assert _health_host("::") == "127.0.0.1"
    assert _health_host("::1") == "[::1]"
    assert _health_host("[::1]") == "[::1]"

    crashed_proc = MagicMock()
    crashed_proc.poll.return_value = 1
    crashed_proc.returncode = 1
    with (
        patch("llm_quant_bench.serve.requests.get") as mock_get,
        pytest.raises(RuntimeError, match="exited prematurely"),
    ):
        wait_for_health("http://127.0.0.1:8000", timeout=10.0, process=crashed_proc)
    mock_get.assert_not_called()

    cfg = load_config("config.yaml", create_dirs=False)
    cfg["benchmarks_dir"] = str(tmp_path / "bench")

    opened_handles: list[Any] = []
    orig_open = Path.open

    def _track_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        handle = orig_open(self, *args, **kwargs)
        opened_handles.append(handle)
        return handle

    with (
        patch.object(Path, "open", _track_open),
        patch("llm_quant_bench.serve.subprocess.Popen", side_effect=OSError("missing vllm")),
        pytest.raises(OSError, match="missing vllm"),
    ):
        start_server("/models/gptq", cfg, "GPTQ-W4A16")

    assert len(opened_handles) == 1
    assert opened_handles[0].closed is True


def test_pareto_front_and_none_safe_plotting(tmp_path: Path) -> None:
    # Dominated point at index 1 (slower and lower accuracy than index 0)
    front = compute_pareto_front([10.0, 8.0, 15.0], [0.80, 0.70, 0.75])
    assert front == [0, 2]

    cfg = load_config("config.yaml", create_dirs=False)
    summary: dict[str, Any] = {
        "variants": [
            {"scheme": "base", "model_size_gb": None, "perplexity": None},
            {
                "scheme": "GPTQ-W4A16",
                "model_size_gb": 0.48,
                "perplexity": 35.45,
                "throughput_tok_s": 12.3,
                "ttft_mean_ms": 245.0,
                "ttft_p99_ms": 512.0,
                "itl_mean_ms": 18.5,
                "hellaswag_acc": 0.35,
                "hellaswag_acc_norm": 0.41,
            },
            {
                "scheme": "AWQ-W4A16",
                "model_size_gb": 0.47,
                "perplexity": 35.90,
                "throughput_tok_s": 13.1,
                "ttft_mean_ms": 230.0,
                "ttft_p99_ms": 490.0,
                "itl_mean_ms": 17.2,
                "hellaswag_acc": 0.34,
                "hellaswag_acc_norm": 0.40,
            },
        ]
    }

    pareto_png = plot_pareto(summary, cfg, tmp_path / "pareto.png")
    dash_png = plot_dashboard(summary, cfg, tmp_path / "dashboard.png")
    comp_md = write_comparison_table(summary, cfg, tmp_path / "comparison.md")

    assert pareto_png is not None and pareto_png.stat().st_size > 1000
    assert dash_png.stat().st_size > 1000
    md_text = comp_md.read_text(encoding="utf-8")
    assert "GPTQ-W4A16" in md_text
    assert "AWQ-W4A16" in md_text


def test_cli_validate_prereqs_and_plot_with_custom_output_dir(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = load_config("config.yaml", create_dirs=False)
    out_dir = tmp_path / "custom_results"
    out_dir.mkdir()
    cfg["output_dir"] = str(out_dir)
    cfg["models_dir"] = str(out_dir / "models")
    cfg["benchmarks_dir"] = str(out_dir / "benchmarks")
    cfg["evals_dir"] = str(out_dir / "evals")
    cfg_path = tmp_path / "bench.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert cli_main(["validate", "--config", str(cfg_path)]) == 0
    assert "Config valid" in capsys.readouterr().out

    # Prereq check uses custom output_dir, so plot fails before summary.json exists
    ok, _ = check_prerequisites("plot", cfg)
    assert ok is False
    assert cli_main(["plot", "--config", str(cfg_path)]) == 1

    # Create summary.json in custom output_dir and run plot via CLI
    summary = {
        "variants": [
            {"scheme": "base", "model_size_gb": 1.41, "perplexity": 32.79},
            {
                "scheme": "GPTQ-W4A16",
                "model_size_gb": 0.48,
                "perplexity": 35.45,
                "throughput_tok_s": 12.3,
                "hellaswag_acc": 0.35,
                "hellaswag_acc_norm": 0.41,
            },
        ]
    }
    (out_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    assert cli_main(["plot", "--config", str(cfg_path)]) == 0
    assert (out_dir / "pareto.png").exists()
    assert (out_dir / "dashboard.png").exists()
    assert (out_dir / "comparison.md").exists()
