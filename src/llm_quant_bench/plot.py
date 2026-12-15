"""Headless Pareto frontier, 2x2 dashboard, and Markdown comparison generator."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from llm_quant_bench.config import load_config

logger = logging.getLogger(__name__)

PALETTE: tuple[str, ...] = (
    "#00d4ff",
    "#ff6b6b",
    "#51cf66",
    "#ffd43b",
    "#cc5de8",
    "#ff922b",
    "#22b8cf",
    "#f06595",
)
BASE_COLOR = "#adb5bd"


def _scheme_colors(schemes: Sequence[str]) -> dict[str, str]:
    colors: dict[str, str] = {}
    palette_idx = 0
    for scheme in schemes:
        if scheme == "base":
            colors[scheme] = BASE_COLOR
        else:
            colors[scheme] = PALETTE[palette_idx % len(PALETTE)]
            palette_idx += 1
    return colors


def _primary_task_name(config: dict[str, Any]) -> str:
    tasks = config.get("benchmark", {}).get("lm_eval", {}).get("tasks", ["hellaswag"])
    return str(tasks[0]) if tasks else "hellaswag"


def _primary_accuracy_key(variants: Sequence[dict[str, Any]], task: str) -> str:
    """Resolve the primary accuracy metric key for the configured lm_eval task."""
    norm_key = f"{task}_acc_norm"
    raw_key = f"{task}_acc"
    if any(v.get(norm_key) is not None for v in variants):
        return norm_key
    return raw_key


def compute_pareto_front(xs: Sequence[float], ys: Sequence[float]) -> list[int]:
    """Return indices of Pareto-optimal points maximizing both ``x`` and ``y``."""
    points = sorted(zip(xs, ys, range(len(xs)), strict=True), key=lambda p: (-p[0], -p[1]))
    front: list[int] = []
    max_y = float("-inf")
    for _, y, idx in points:
        if y > max_y:
            front.append(idx)
            max_y = y
    front.sort(key=lambda i: xs[i])
    return front


def plot_pareto(
    summary: dict[str, Any],
    config: dict[str, Any],
    output_path: str | Path,
) -> Path | None:
    """Render scatter plot with Pareto frontier line: throughput vs accuracy."""
    variants: list[dict[str, Any]] = summary.get("variants", [])
    task = _primary_task_name(config)
    acc_key = _primary_accuracy_key(variants, task)

    pareto_variants = [
        v for v in variants if v.get("throughput_tok_s") is not None and v.get(acc_key) is not None
    ]
    if not pareto_variants:
        logger.warning("No variants with both throughput and %s; skipping pareto plot", acc_key)
        return None

    schemes = [str(v["scheme"]) for v in pareto_variants]
    colors = _scheme_colors(schemes)

    xs = [float(v["throughput_tok_s"]) for v in pareto_variants]
    ys = [float(v[acc_key]) for v in pareto_variants]
    sizes = [
        300.0 / max(float(v["model_size_gb"]), 0.01)
        if v.get("model_size_gb") is not None
        else 180.0
        for v in pareto_variants
    ]

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(10, 7))
        for i, v in enumerate(pareto_variants):
            scheme = str(v["scheme"])
            marker = "*" if scheme == "base" else "o"
            ms = sizes[i] * 1.5 if marker == "*" else sizes[i]
            ax.scatter(
                xs[i],
                ys[i],
                s=ms,
                c=colors[scheme],
                marker=marker,
                edgecolors="white",
                linewidths=0.5,
                zorder=5,
            )
            ax.annotate(
                scheme,
                (xs[i], ys[i]),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=9,
                color=colors[scheme],
                fontweight="bold",
            )

        front_idx = compute_pareto_front(xs, ys)
        if len(front_idx) >= 2:
            ax.plot(
                [xs[i] for i in front_idx],
                [ys[i] for i in front_idx],
                "--",
                color="#ffffff",
                alpha=0.45,
                linewidth=1.5,
                zorder=3,
            )

        ax.set_xlabel("Output Throughput (tokens/sec)", fontsize=12)
        ax.set_ylabel(f"{task} ({acc_key})", fontsize=12)
        ax.set_title("Quantization Pareto Frontier: Accuracy vs Throughput", fontsize=14, pad=16)
        ax.text(
            0.5,
            1.02,
            f"Base model: {config['base_model']}",
            transform=ax.transAxes,
            ha="center",
            fontsize=10,
            color="#adb5bd",
        )
        ax.grid(alpha=0.2)
        fig.savefig(out_file, dpi=150, bbox_inches="tight")
        plt.close(fig)

    logger.info("Saved Pareto chart -> %s", out_file)
    return out_file


def plot_dashboard(
    summary: dict[str, Any],
    config: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Render 2x2 dashboard: model size, perplexity, throughput, and mini Pareto."""
    variants: list[dict[str, Any]] = summary.get("variants", [])
    schemes = [str(v["scheme"]) for v in variants]
    colors = _scheme_colors(schemes)
    task = _primary_task_name(config)
    acc_key = _primary_accuracy_key(variants, task)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with plt.style.context("dark_background"):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Top-left: Model Size (GB) - skip None entries cleanly
        ax = axes[0, 0]
        valid_sizes = [
            (str(v["scheme"]), float(v["model_size_gb"]), colors[str(v["scheme"])])
            for v in variants
            if v.get("model_size_gb") is not None
        ]
        if valid_sizes:
            s_names, s_vals, s_colors = zip(*valid_sizes, strict=True)
            y_pos = np.arange(len(s_names))
            ax.barh(y_pos, s_vals, color=s_colors, edgecolor="white", linewidth=0.3)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(s_names, fontsize=9)
            ax.invert_yaxis()
            for i, val in enumerate(s_vals):
                ax.text(val + 0.01, i, f"{val:.2f}", va="center", fontsize=8, color="#e0e0e0")
        ax.set_xlabel("Model Size (GB)", fontsize=10)
        ax.set_title("Model Size", fontsize=12)

        # Top-right: Perplexity
        ax = axes[0, 1]
        valid_ppl = [
            (str(v["scheme"]), float(v["perplexity"]), colors[str(v["scheme"])])
            for v in variants
            if v.get("perplexity") is not None
        ]
        if valid_ppl:
            p_names, p_vals, p_colors = zip(*valid_ppl, strict=True)
            y_pos = np.arange(len(p_names))
            ax.barh(y_pos, p_vals, color=p_colors, edgecolor="white", linewidth=0.3)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(p_names, fontsize=9)
            ax.invert_yaxis()
            for i, val in enumerate(p_vals):
                ax.text(val + 0.1, i, f"{val:.2f}", va="center", fontsize=8, color="#e0e0e0")
        ax.set_xlabel("Perplexity", fontsize=10)
        ax.set_title("Perplexity", fontsize=12)

        # Bottom-left: Throughput
        ax = axes[1, 0]
        valid_tp = [
            (str(v["scheme"]), float(v["throughput_tok_s"]), colors[str(v["scheme"])])
            for v in variants
            if v.get("throughput_tok_s") is not None
        ]
        if valid_tp:
            t_names, t_vals, t_colors = zip(*valid_tp, strict=True)
            y_pos = np.arange(len(t_names))
            ax.barh(y_pos, t_vals, color=t_colors, edgecolor="white", linewidth=0.3)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(t_names, fontsize=9)
            ax.invert_yaxis()
            for i, val in enumerate(t_vals):
                ax.text(val + 0.1, i, f"{val:.1f}", va="center", fontsize=8, color="#e0e0e0")
        ax.set_xlabel("Throughput (tokens/sec)", fontsize=10)
        ax.set_title("Output Throughput", fontsize=12)

        # Bottom-right: Mini Pareto
        ax = axes[1, 1]
        pareto_v = [
            v
            for v in variants
            if v.get("throughput_tok_s") is not None and v.get(acc_key) is not None
        ]
        if pareto_v:
            pxs = [float(v["throughput_tok_s"]) for v in pareto_v]
            pys = [float(v[acc_key]) for v in pareto_v]
            p_sizes = [
                300.0 / max(float(v["model_size_gb"]), 0.01)
                if v.get("model_size_gb") is not None
                else 140.0
                for v in pareto_v
            ]
            for i, v in enumerate(pareto_v):
                scheme = str(v["scheme"])
                marker = "*" if scheme == "base" else "o"
                ax.scatter(
                    pxs[i],
                    pys[i],
                    s=p_sizes[i],
                    c=colors[scheme],
                    marker=marker,
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=5,
                )
                ax.annotate(
                    scheme,
                    (pxs[i], pys[i]),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=7,
                    color=colors[scheme],
                )
            front_idx = compute_pareto_front(pxs, pys)
            if len(front_idx) >= 2:
                ax.plot(
                    [pxs[i] for i in front_idx],
                    [pys[i] for i in front_idx],
                    "--",
                    color="#ffffff",
                    alpha=0.4,
                    linewidth=1.2,
                    zorder=3,
                )
        ax.set_xlabel("Throughput (tok/s)", fontsize=9)
        ax.set_ylabel(acc_key, fontsize=9)
        ax.set_title("Pareto Frontier", fontsize=12)
        ax.grid(alpha=0.2)

        fig.suptitle(
            f"Quantization Benchmark Dashboard: {config['base_model']}", fontsize=15, y=0.98
        )
        fig.savefig(out_file, dpi=150, bbox_inches="tight")
        plt.close(fig)

    logger.info("Saved dashboard -> %s", out_file)
    return out_file


def write_comparison_table(
    summary: dict[str, Any],
    config: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Write a Markdown table comparing all variants against the base model."""
    variants: list[dict[str, Any]] = summary.get("variants", [])
    base = next((v for v in variants if v.get("scheme") == "base"), None)
    task = _primary_task_name(config)
    raw_acc_key = f"{task}_acc"
    norm_acc_key = f"{task}_acc_norm"

    def _delta(val: Any, base_val: Any) -> str:
        if val is None or base_val is None or float(base_val) == 0.0:
            return "-"
        return f"{((float(val) - float(base_val)) / float(base_val)) * 100.0:+.2f}%"

    def _fmt(val: Any, decimals: int = 2) -> str:
        if val is None:
            return "-"
        return f"{float(val):.{decimals}f}"

    header = (
        f"| Scheme | Size (GB) | Size Δ% | Perplexity | PPL Δ% "
        f"| Throughput (tok/s) | TTFT mean (ms) | TTFT p99 (ms) "
        f"| ITL mean (ms) | {task} Acc | {task} Acc_norm |"
    )
    sep = "|" + "|".join(["---"] * 11) + "|"
    rows = [header, sep]

    base_size = base.get("model_size_gb") if base else None
    base_ppl = base.get("perplexity") if base else None

    for v in variants:
        rows.append(
            f"| {v['scheme']} "
            f"| {_fmt(v.get('model_size_gb'))} "
            f"| {_delta(v.get('model_size_gb'), base_size)} "
            f"| {_fmt(v.get('perplexity'))} "
            f"| {_delta(v.get('perplexity'), base_ppl)} "
            f"| {_fmt(v.get('throughput_tok_s'))} "
            f"| {_fmt(v.get('ttft_mean_ms'))} "
            f"| {_fmt(v.get('ttft_p99_ms'))} "
            f"| {_fmt(v.get('itl_mean_ms'))} "
            f"| {_fmt(v.get(raw_acc_key))} "
            f"| {_fmt(v.get(norm_acc_key))} |"
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    content = (
        f"<!-- Generated by llm-quant-bench on {timestamp} -->\n"
        f"# Quantization Comparison: {config['base_model']}\n\n" + "\n".join(rows) + "\n"
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(content, encoding="utf-8")
    logger.info("Saved comparison table -> %s", out_file)
    return out_file


def generate_reports(config_path: str | Path = "config.yaml") -> dict[str, Path | None]:
    """Load config and summary JSON, then render Pareto, dashboard, and Markdown table."""
    config = load_config(config_path)
    output_dir = Path(config["output_dir"])
    summary_path = output_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Summary file not found at {summary_path}. Run the benchmark step first."
        )
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))

    pareto_path = plot_pareto(summary, config, output_dir / "pareto.png")
    dashboard_path = plot_dashboard(summary, config, output_dir / "dashboard.png")
    comparison_path = write_comparison_table(summary, config, output_dir / "comparison.md")
    return {
        "pareto": pareto_path,
        "dashboard": dashboard_path,
        "comparison": comparison_path,
    }
