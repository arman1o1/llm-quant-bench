"""
Smoke test suite for the Comparative Quantization Benchmark Suite.

Tests elements that run locally without heavy GPU dependencies:
  1. utils.py — load_config, get_model_size, parse_guidellm, parse_lm_eval
  2. plot.py  — end-to-end visualization with mock summary data
  3. run_all.py — CLI parser and validation checks
  4. quantize.py / benchmark.py / serve.py — import structure checks
"""

import json
import os
import sys
import traceback

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR:
    os.chdir(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)

passed = 0
failed = 0

def test(name, fn):
    global passed, failed
    try:
        fn()
        print(f"  PASS: {name}")
        passed += 1
    except Exception as e:
        print(f"  FAIL: {name} — {e}")
        traceback.print_exc()
        failed += 1


# =========================================================================
# 1. utils.py
# =========================================================================
print("\n=== utils.py ===")

def test_load_config():
    from utils import load_config
    cfg = load_config("config.yaml")
    assert cfg["base_model"] == "Qwen/Qwen3-0.6B", f"Unexpected base_model: {cfg['base_model']}"
    assert "quantization" in cfg
    assert "serving" in cfg
    assert "benchmark" in cfg
    assert "perplexity" in cfg
    assert len(cfg["quantization"]["schemes"]) == 4
    # Check output dirs were created
    for d in ["output_dir", "models_dir", "benchmarks_dir", "evals_dir"]:
        assert os.path.isdir(cfg[d]), f"Directory {cfg[d]} not created"

test("load_config", test_load_config)

def test_get_model_size():
    from utils import get_model_size
    # Create a temp dir with a fake safetensors file
    test_dir = os.path.join("results", "_test_model")
    os.makedirs(test_dir, exist_ok=True)
    fake_file = os.path.join(test_dir, "model.safetensors")
    with open(fake_file, "wb") as f:
        f.write(b"\x00" * 1024 * 1024)  # 1 MB
    size = get_model_size(test_dir)
    assert abs(size - 1 / 1024) < 0.001, f"Expected ~0.000977 GB, got {size}"
    # Cleanup
    os.remove(fake_file)
    os.rmdir(test_dir)

test("get_model_size", test_get_model_size)

def test_parse_lm_eval():
    from utils import parse_lm_eval
    mock_results = {
        "results": {
            "hellaswag": {
                "acc,none": 0.35,
                "acc_norm,none": 0.41,
                "acc_stderr,none": 0.01,
                "acc_norm_stderr,none": 0.012,
            }
        }
    }
    parsed = parse_lm_eval(mock_results, ["hellaswag"])
    assert parsed["hellaswag_acc"] == 0.35
    assert parsed["hellaswag_acc_norm"] == 0.41

test("parse_lm_eval", test_parse_lm_eval)

def test_parse_guidellm():
    from utils import parse_guidellm
    # Create mock guidellm output
    mock_dir = os.path.join("results", "_test_guidellm")
    os.makedirs(mock_dir, exist_ok=True)
    mock_data = {
        "benchmarks": [{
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
        }]
    }
    with open(os.path.join(mock_dir, "benchmarks.json"), "w") as f:
        json.dump(mock_data, f)
    parsed = parse_guidellm(mock_dir)
    assert parsed["throughput_tok_s"] == 15.2
    assert parsed["ttft_mean_ms"] == 200.5
    assert parsed["itl_mean_ms"] == 18.3
    assert parsed["ttft_p99_ms"] == 500.0
    # Cleanup
    os.remove(os.path.join(mock_dir, "benchmarks.json"))
    os.rmdir(mock_dir)

test("parse_guidellm", test_parse_guidellm)


# =========================================================================
# 2. plot.py — full end-to-end with mock data
# =========================================================================
print("\n=== plot.py ===")

def test_plot_full():
    # Write mock summary.json
    mock_summary = {
        "variants": [
            {"scheme": "base", "model_size_gb": 1.41, "perplexity": 32.79},
            {"scheme": "GPTQ-W4A16", "model_size_gb": 0.48, "perplexity": 35.45,
             "throughput_tok_s": 12.3, "ttft_mean_ms": 245.0, "ttft_p99_ms": 512.0,
             "itl_mean_ms": 18.5, "hellaswag_acc": 0.35, "hellaswag_acc_norm": 0.41},
            {"scheme": "GPTQ-W8A16", "model_size_gb": 0.84, "perplexity": 33.12,
             "throughput_tok_s": 9.8, "ttft_mean_ms": 280.0, "ttft_p99_ms": 550.0,
             "itl_mean_ms": 22.1, "hellaswag_acc": 0.38, "hellaswag_acc_norm": 0.44},
            {"scheme": "AWQ-W4A16", "model_size_gb": 0.47, "perplexity": 35.90,
             "throughput_tok_s": 13.1, "ttft_mean_ms": 230.0, "ttft_p99_ms": 490.0,
             "itl_mean_ms": 17.2, "hellaswag_acc": 0.34, "hellaswag_acc_norm": 0.40},
        ]
    }
    summary_path = os.path.join("results", "summary.json")
    with open(summary_path, "w") as f:
        json.dump(mock_summary, f, indent=2)

    from plot import main as plot_main
    plot_main("config.yaml")

    # Verify outputs exist
    assert os.path.isfile(os.path.join("results", "pareto.png")), "pareto.png not created"
    assert os.path.isfile(os.path.join("results", "dashboard.png")), "dashboard.png not created"
    assert os.path.isfile(os.path.join("results", "comparison.md")), "comparison.md not created"

    # Check comparison.md has content
    with open(os.path.join("results", "comparison.md")) as f:
        md = f.read()
    assert "GPTQ-W4A16" in md, "comparison.md missing scheme names"
    assert "base" in md, "comparison.md missing base row"
    # Check delta percentages present
    assert "%" in md, "comparison.md missing delta percentages"

    print(f"    Generated: pareto.png ({os.path.getsize(os.path.join('results','pareto.png'))} bytes)")
    print(f"    Generated: dashboard.png ({os.path.getsize(os.path.join('results','dashboard.png'))} bytes)")
    print(f"    Generated: comparison.md ({os.path.getsize(os.path.join('results','comparison.md'))} bytes)")

test("plot full pipeline (pareto + dashboard + comparison)", test_plot_full)


# =========================================================================
# 3. run_all.py — CLI parsing
# =========================================================================
print("\n=== run_all.py ===")

def test_run_all_import():
    import run_all
    assert hasattr(run_all, "main")
    assert hasattr(run_all, "PIPELINE_ORDER")
    assert run_all.PIPELINE_ORDER == ["quantize", "benchmark", "plot"]

test("run_all import and structure", test_run_all_import)

def test_run_all_prereq_check():
    from run_all import _check_prereqs
    # plot step should pass since we created summary.json above
    assert _check_prereqs("plot") == True
    # quantize has no prereqs
    assert _check_prereqs("quantize") == True

test("run_all prerequisite validation", test_run_all_prereq_check)


# =========================================================================
# 4. Module-level import checks (structure only, skip heavy deps)
# =========================================================================
print("\n=== Module import structure ===")

def test_serve_structure():
    import ast
    with open("serve.py") as f:
        tree = ast.parse(f.read())
    # Check key functions exist
    func_names = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    assert "start_server" in func_names, "Missing start_server"
    assert "stop_server" in func_names, "Missing stop_server"
    assert "serve_model" in func_names, "Missing serve_model"

test("serve.py structure (functions)", test_serve_structure)

def test_quantize_structure():
    import ast
    with open("quantize.py") as f:
        tree = ast.parse(f.read())
    func_names = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    assert "main" in func_names
    assert "_build_recipe" in func_names
    assert "_compute_perplexity" in func_names

test("quantize.py structure (functions)", test_quantize_structure)

def test_benchmark_structure():
    import ast
    with open("benchmark.py") as f:
        tree = ast.parse(f.read())
    func_names = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    assert "run_guidellm" in func_names
    assert "run_lm_eval" in func_names
    assert "main" in func_names

test("benchmark.py structure (functions)", test_benchmark_structure)


# =========================================================================
# Summary
# =========================================================================
print(f"\n{'='*50}")
print(f"Results: {passed} passed, {failed} failed")
if failed == 0:
    print("All tests PASSED!")
else:
    print("Some tests FAILED!")
    sys.exit(1)
