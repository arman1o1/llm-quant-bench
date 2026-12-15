"""Unified command-line interface for llm-quant-bench."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from llm_quant_bench.config import load_config

logger = logging.getLogger("llm_quant_bench")

PIPELINE_ORDER: tuple[str, ...] = ("quantize", "benchmark", "plot")


def check_prerequisites(step: str, config: dict[str, Any]) -> tuple[bool, str]:
    """Verify prerequisite artifacts using the configured ``output_dir``."""
    output_dir = Path(config["output_dir"])
    if step == "benchmark":
        manifest = output_dir / "quantization_manifest.json"
        if not manifest.exists():
            return False, f"Missing prerequisite: {manifest} (run the 'quantize' step first)."
    elif step == "plot":
        summary = output_dir / "summary.json"
        if not summary.exists():
            return False, f"Missing prerequisite: {summary} (run the 'benchmark' step first)."
    return True, ""


def _run_step(step: str, config_path: str) -> None:
    if step == "quantize":
        from llm_quant_bench.quantize import run_quantization

        run_quantization(config_path)
    elif step == "benchmark":
        from llm_quant_bench.benchmark import run_benchmarks

        run_benchmarks(config_path)
    elif step == "plot":
        from llm_quant_bench.plot import generate_reports

        generate_reports(config_path)
    else:
        raise ValueError(f"Unknown pipeline step: {step}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-quant-bench",
        description="Comparative Post-Training Quantization (PTQ) Benchmark Suite.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # validate
    val_parser = subparsers.add_parser("validate", help="Validate a YAML benchmark configuration.")
    val_parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")

    # run
    run_parser = subparsers.add_parser("run", help="Run the full pipeline or a single step.")
    run_parser.add_argument(
        "--step",
        choices=["quantize", "benchmark", "plot", "all"],
        default="all",
        help="Pipeline step to run (default: all).",
    )
    run_parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")

    # plot shortcut
    plot_parser = subparsers.add_parser(
        "plot", help="Generate Pareto, dashboard, and Markdown table."
    )
    plot_parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``llm-quant-bench`` console script."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "validate":
        cfg = load_config(args.config, create_dirs=False)
        schemes = [s["name"] for s in cfg["quantization"]["schemes"]]
        print(f"Config valid: base_model={cfg['base_model']} | schemes={', '.join(schemes)}")
        return 0

    if args.command == "plot":
        cfg = load_config(args.config, create_dirs=False)
        ok, err = check_prerequisites("plot", cfg)
        if not ok:
            logger.error("%s", err)
            return 1
        _run_step("plot", args.config)
        return 0

    if args.command == "run":
        cfg = load_config(args.config, create_dirs=False)
        steps = list(PIPELINE_ORDER) if args.step == "all" else [args.step]
        t0 = time.perf_counter()
        for step in steps:
            ok, err = check_prerequisites(step, cfg)
            if not ok:
                logger.error("%s", err)
                return 1
            logger.info("=== Step: %s ===", step)
            step_t0 = time.perf_counter()
            _run_step(step, args.config)
            logger.info("Step '%s' finished in %.1fs", step, time.perf_counter() - step_t0)
        logger.info("Pipeline complete (total duration: %.1fs)", time.perf_counter() - t0)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
