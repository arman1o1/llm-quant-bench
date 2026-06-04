# Comparative Quantization Benchmark Suite

A comprehensive benchmarking framework for evaluating and comparing post-training quantization (PTQ) techniques on Large Language Models (LLMs). The suite automates model quantization via llmcompressor, serving via vLLM, profiling via guidellm and lm-eval, and generates visualization dashboards and Pareto plots comparing model throughput, latency, accuracy, and size.

## Project Structure

- **config.yaml**: Main configuration file for quantization, serving, benchmarking, and perplexity evaluations.
- **run_all.py**: CLI orchestrator that executes the entire benchmarking pipeline or individual steps.
- **quantize.py**: Performs post-training quantization on base models using configured schemes (e.g., GPTQ, AWQ, FP8).
- **serve.py**: Programmatic server manager to start and stop local vLLM instances for serving quantized models.
- **benchmark.py**: Runs throughput/latency profiling using guidellm and evaluates downstream accuracy using lm_eval.
- **plot.py**: Generates Pareto frontier charts, performance dashboards, and Markdown comparison tables.
- **utils.py**: Utility functions for configuration loading, model size inspection, and benchmark log parsing.
- **test_suite.py**: Portable local test suite to verify the repository's modules and configurations without GPU dependencies.

## Setup and Installation

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

To run the entire end-to-end quantization and benchmarking pipeline:
```bash
python run_all.py
```

To run individual steps of the pipeline, use the `--step` parameter:
```bash
# Run quantization only
python run_all.py --step quantize

# Run benchmarking only (requires quantization to be run first)
python run_all.py --step benchmark

# Generate plots and reports only (requires benchmark outputs)
python run_all.py --step plot
```

A custom configuration file can be specified using `--config`:
```bash
python run_all.py --config my_config.yaml
```

## Testing

To run the offline test suite and verify the integrity of the configuration files, CLI parsers, plotting logic, and module structure:
```bash
python test_suite.py
```
