# Comparative Quantization Benchmark Suite (`llm-quant-bench`)

A benchmarking framework for evaluating and comparing post-training quantization (PTQ) schemes on Large Language Models (GPTQ, AWQ, FP8). It automates quantization via `llmcompressor`, local OpenAI-compatible serving via `vLLM`, throughput/latency profiling via `guidellm`, downstream accuracy evaluation via `lm-eval`, and headless Pareto frontier and Markdown reporting.

## Architecture

```text
├── config.yaml                      # Default PTQ, vLLM serving, benchmark, and perplexity config
└── src/llm_quant_bench/
    ├── config.py                    # YAML loader and schema validator
    ├── parsers.py                   # Model size inspection, guidellm & lm-eval parsers
    ├── perplexity.py                # Lazy-loaded sliding-window perplexity evaluator
    ├── quantize.py                  # llmcompressor oneshot PTQ automator
    ├── serve.py                     # vLLM subprocess lifecycle manager & health polling
    ├── benchmark.py                 # guidellm + lm-eval orchestration
    ├── plot.py                      # Headless Pareto chart, 2x2 dashboard, Markdown comparison
    └── cli.py                       # Unified `llm-quant-bench` CLI (`validate`, `run`, `plot`)
```

## Installation

Requires Python 3.10+.

```bash
# Core config validation, parsers, serving manager, and plotting (lightweight)
pip install -e .

# With quantization dependencies (torch, transformers, llmcompressor, datasets)
pip install -e ".[quant]"

# With serving benchmark dependencies (guidellm, lm-eval, openai)
pip install -e ".[bench]"

# Full suite (quantization + benchmarking)
pip install -e ".[quant,bench]"

# Development & offline tests (pytest, ruff, mypy)
pip install -e ".[dev]"
```

Using `uv`:

```bash
uv venv
uv pip install -e ".[dev]"
```

## CLI Usage

```bash
# Validate config.yaml before burning GPU time
llm-quant-bench validate --config config.yaml

# Run the full pipeline (quantize -> benchmark -> plot)
llm-quant-bench run --config config.yaml

# Run individual steps
llm-quant-bench run --step quantize --config config.yaml
llm-quant-bench run --step benchmark --config config.yaml
llm-quant-bench plot --config config.yaml
```

You can also invoke the CLI via `python -m llm_quant_bench`.

## Development & Testing

```bash
ruff check src tests
ruff format --check src tests
mypy src
pytest
```

## License

MIT License – see [LICENSE](LICENSE).
