"""
CLI orchestrator for the Comparative Quantization Benchmark Suite.

Usage:
    python run_all.py                          # run full pipeline
    python run_all.py --step quantize          # quantize only
    python run_all.py --step benchmark         # benchmark only
    python run_all.py --step plot              # plot only
    python run_all.py --config my_config.yaml  # custom config
"""

import argparse
import logging
import os
import sys
import time

logger = logging.getLogger("run_all")

# ---------------------------------------------------------------------------
# Prerequisite checks
# ---------------------------------------------------------------------------

PREREQUISITES = {
    "benchmark": (
        os.path.join("results", "quantization_manifest.json"),
        "Run the 'quantize' step first to generate the quantization manifest.",
    ),
    "plot": (
        os.path.join("results", "summary.json"),
        "Run the 'benchmark' step first to generate the summary.",
    ),
}


def _check_prereqs(step: str) -> bool:
    """Return True if prerequisites for *step* are met, else log error."""
    if step not in PREREQUISITES:
        return True
    path, msg = PREREQUISITES[step]
    if not os.path.exists(path):
        logger.error("Missing prerequisite: %s — %s", path, msg)
        return False
    return True


# ---------------------------------------------------------------------------
# Step runners (lazy imports to avoid loading heavy deps unnecessarily)
# ---------------------------------------------------------------------------

def _run_quantize(config_path: str) -> None:
    from quantize import main as quantize_main
    quantize_main(config_path)


def _run_benchmark(config_path: str) -> None:
    from benchmark import main as benchmark_main
    benchmark_main(config_path)


def _run_plot(config_path: str) -> None:
    from plot import main as plot_main
    plot_main(config_path)


STEP_MAP = {
    "quantize": _run_quantize,
    "benchmark": _run_benchmark,
    "plot": _run_plot,
}

PIPELINE_ORDER = ["quantize", "benchmark", "plot"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Comparative Quantization Benchmark Suite — pipeline runner",
    )
    parser.add_argument(
        "--step",
        choices=["quantize", "benchmark", "plot", "all"],
        default="all",
        help="Pipeline step to run (default: all)",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    args = parser.parse_args()

    steps = PIPELINE_ORDER if args.step == "all" else [args.step]

    logger.info("Pipeline start — steps: %s, config: %s", steps, args.config)
    t0 = time.perf_counter()

    for step in steps:
        if not _check_prereqs(step):
            sys.exit(1)

        logger.info("=== Step: %s ===", step)
        step_t0 = time.perf_counter()
        STEP_MAP[step](args.config)
        elapsed = time.perf_counter() - step_t0
        logger.info("Step '%s' finished in %.1fs", step, elapsed)

    total = time.perf_counter() - t0
    logger.info("Pipeline complete — total duration: %.1fs", total)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
