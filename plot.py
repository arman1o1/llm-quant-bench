"""
Visualization module for the Comparative Quantization Benchmark Suite.

Reads results/summary.json and produces:
    - results/pareto.png     — Pareto frontier: accuracy vs throughput
    - results/dashboard.png  — 2×2 subplot dashboard
    - results/comparison.md  — Markdown comparison table
"""

import argparse
import json
import logging
import os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np

from utils import load_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Color palette — one distinct color per scheme (up to 8)
# ---------------------------------------------------------------------------
PALETTE = [
    "#00d4ff",  # cyan
    "#ff6b6b",  # coral
    "#51cf66",  # green
    "#ffd43b",  # gold
    "#cc5de8",  # violet
    "#ff922b",  # orange
    "#22b8cf",  # teal
    "#f06595",  # pink
]
BASE_COLOR = "#adb5bd"  # gray for the base model


def _scheme_colors(schemes: list[str]) -> dict[str, str]:
    """Assign a color to each scheme name."""
    colors = {}
    palette_idx = 0
    for s in schemes:
        if s == "base":
            colors[s] = BASE_COLOR
        else:
            colors[s] = PALETTE[palette_idx % len(PALETTE)]
            palette_idx += 1
    return colors


def _load_summary(output_dir: str) -> dict:
    """Load results/summary.json."""
    path = os.path.join(output_dir, "summary.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Summary file not found at {path}. Run the benchmark step first."
        )
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Pareto frontier helpers
# ---------------------------------------------------------------------------

def _pareto_front(xs: list[float], ys: list[float]) -> list[int]:
    """
    Return indices of Pareto-optimal points (maximize both x and y).
    """
    points = list(zip(xs, ys, range(len(xs))))
    # Sort by x descending, then y descending
    points.sort(key=lambda p: (-p[0], -p[1]))
    front = []
    max_y = -float("inf")
    for x, y, idx in points:
        if y > max_y:
            front.append(idx)
            max_y = y
    # Sort front by x for drawing the line
    front.sort(key=lambda i: xs[i])
    return front


# ---------------------------------------------------------------------------
# Plot 1: Pareto Frontier
# ---------------------------------------------------------------------------

def plot_pareto(summary: dict, config: dict, output_path: str) -> None:
    """Scatter plot with Pareto frontier line: throughput vs accuracy."""
    plt.style.use("dark_background")
    variants = summary["variants"]

    # Filter to variants that have both throughput and hellaswag_acc_norm
    pareto_variants = [
        v for v in variants
        if v.get("throughput_tok_s") is not None
        and v.get("hellaswag_acc_norm") is not None
    ]
    if not pareto_variants:
        logger.warning("No variants with both throughput and accuracy — skipping pareto.png")
        return

    schemes = [v["scheme"] for v in pareto_variants]
    colors = _scheme_colors(schemes)

    xs = [v["throughput_tok_s"] for v in pareto_variants]
    ys = [v["hellaswag_acc_norm"] for v in pareto_variants]
    sizes = [300 / max(v["model_size_gb"], 0.01) for v in pareto_variants]

    fig, ax = plt.subplots(figsize=(10, 7))

    # Scatter points
    for i, v in enumerate(pareto_variants):
        marker = "*" if v["scheme"] == "base" else "o"
        ms = sizes[i] if marker == "o" else sizes[i] * 1.5
        ax.scatter(
            xs[i], ys[i],
            s=ms, c=colors[v["scheme"]], marker=marker,
            edgecolors="white", linewidths=0.5, zorder=5,
        )
        ax.annotate(
            v["scheme"],
            (xs[i], ys[i]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
            color=colors[v["scheme"]],
            fontweight="bold",
        )

    # Pareto frontier line
    front_idx = _pareto_front(xs, ys)
    if len(front_idx) >= 2:
        fx = [xs[i] for i in front_idx]
        fy = [ys[i] for i in front_idx]
        ax.plot(fx, fy, "--", color="#ffffff", alpha=0.45, linewidth=1.5, zorder=3)

    ax.set_xlabel("Output Throughput (tokens/sec)", fontsize=12)
    ax.set_ylabel("Hellaswag Accuracy (normalized)", fontsize=12)
    ax.set_title("Quantization Pareto Frontier: Accuracy vs Throughput", fontsize=14, pad=16)
    ax.text(
        0.5, 1.02,
        f"Base model: {config['base_model']}",
        transform=ax.transAxes,
        ha="center", fontsize=10, color="#adb5bd",
    )
    ax.grid(alpha=0.2)

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Pareto chart → %s", output_path)


# ---------------------------------------------------------------------------
# Plot 2: Dashboard
# ---------------------------------------------------------------------------

def plot_dashboard(summary: dict, config: dict, output_path: str) -> None:
    """2×2 dashboard: model size, perplexity, throughput, mini-Pareto."""
    plt.style.use("dark_background")
    variants = summary["variants"]
    schemes = [v["scheme"] for v in variants]
    colors = _scheme_colors(schemes)
    bar_colors = [colors[s] for s in schemes]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- Top-left: Model size (GB) ---
    ax = axes[0, 0]
    model_sizes = [v["model_size_gb"] for v in variants]
    y_pos = np.arange(len(schemes))
    ax.barh(y_pos, model_sizes, color=bar_colors, edgecolor="white", linewidth=0.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(schemes, fontsize=9)
    ax.set_xlabel("Model Size (GB)", fontsize=10)
    ax.set_title("Model Size", fontsize=12)
    ax.invert_yaxis()
    for i, v in enumerate(model_sizes):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8, color="#e0e0e0")

    # --- Top-right: Perplexity ---
    ax = axes[0, 1]
    ppls = [v.get("perplexity") for v in variants]
    valid_ppl = [(s, p, c) for s, p, c in zip(schemes, ppls, bar_colors) if p is not None]
    if valid_ppl:
        s_names, p_vals, p_colors = zip(*valid_ppl)
        y_pos = np.arange(len(s_names))
        ax.barh(y_pos, p_vals, color=p_colors, edgecolor="white", linewidth=0.3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(s_names, fontsize=9)
        ax.invert_yaxis()
        for i, v in enumerate(p_vals):
            ax.text(v + 0.1, i, f"{v:.2f}", va="center", fontsize=8, color="#e0e0e0")
    ax.set_xlabel("Perplexity", fontsize=10)
    ax.set_title("Perplexity", fontsize=12)

    # --- Bottom-left: Throughput ---
    ax = axes[1, 0]
    tp_data = [
        (v["scheme"], v["throughput_tok_s"], colors[v["scheme"]])
        for v in variants
        if v.get("throughput_tok_s") is not None
    ]
    if tp_data:
        t_names, t_vals, t_colors = zip(*tp_data)
        y_pos = np.arange(len(t_names))
        ax.barh(y_pos, t_vals, color=t_colors, edgecolor="white", linewidth=0.3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(t_names, fontsize=9)
        ax.invert_yaxis()
        for i, v in enumerate(t_vals):
            ax.text(v + 0.1, i, f"{v:.1f}", va="center", fontsize=8, color="#e0e0e0")
    ax.set_xlabel("Throughput (tokens/sec)", fontsize=10)
    ax.set_title("Output Throughput", fontsize=12)

    # --- Bottom-right: Mini Pareto scatter ---
    ax = axes[1, 1]
    pareto_v = [
        v for v in variants
        if v.get("throughput_tok_s") is not None
        and v.get("hellaswag_acc_norm") is not None
    ]
    if pareto_v:
        pxs = [v["throughput_tok_s"] for v in pareto_v]
        pys = [v["hellaswag_acc_norm"] for v in pareto_v]
        p_sizes = [300 / max(v["model_size_gb"], 0.01) for v in pareto_v]
        for i, v in enumerate(pareto_v):
            marker = "*" if v["scheme"] == "base" else "o"
            ax.scatter(
                pxs[i], pys[i],
                s=p_sizes[i], c=colors[v["scheme"]], marker=marker,
                edgecolors="white", linewidths=0.4, zorder=5,
            )
            ax.annotate(
                v["scheme"],
                (pxs[i], pys[i]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=7,
                color=colors[v["scheme"]],
            )
        front_idx = _pareto_front(pxs, pys)
        if len(front_idx) >= 2:
            fx = [pxs[i] for i in front_idx]
            fy = [pys[i] for i in front_idx]
            ax.plot(fx, fy, "--", color="#ffffff", alpha=0.4, linewidth=1.2, zorder=3)
    ax.set_xlabel("Throughput (tok/s)", fontsize=9)
    ax.set_ylabel("Hellaswag Acc (norm)", fontsize=9)
    ax.set_title("Pareto Frontier", fontsize=12)
    ax.grid(alpha=0.2)

    fig.suptitle("Quantization Benchmark Dashboard", fontsize=16, y=0.98)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved dashboard → %s", output_path)


# ---------------------------------------------------------------------------
# Output 3: Comparison Markdown table
# ---------------------------------------------------------------------------

def write_comparison_table(summary: dict, config: dict, output_path: str) -> None:
    """Write a Markdown table comparing all variants to the base model."""
    variants = summary["variants"]
    base = next((v for v in variants if v["scheme"] == "base"), None)

    def _delta(val, base_val):
        if val is None or base_val is None or base_val == 0:
            return "—"
        return f"{((val - base_val) / base_val) * 100:+.2f}%"

    def _fmt(val, decimals=2):
        if val is None:
            return "—"
        return f"{val:.{decimals}f}"

    header = (
        "| Scheme | Size (GB) | Size Δ% | Perplexity | PPL Δ% "
        "| Throughput (tok/s) | TTFT mean (ms) | TTFT p99 (ms) "
        "| ITL mean (ms) | Hellaswag Acc | Hellaswag Acc_norm |"
    )
    sep = "|" + "|".join(["---"] * 11) + "|"

    rows = [header, sep]
    base_size = base["model_size_gb"] if base else None
    base_ppl = base.get("perplexity") if base else None

    for v in variants:
        row = (
            f"| {v['scheme']} "
            f"| {_fmt(v.get('model_size_gb'))} "
            f"| {_delta(v.get('model_size_gb'), base_size)} "
            f"| {_fmt(v.get('perplexity'))} "
            f"| {_delta(v.get('perplexity'), base_ppl)} "
            f"| {_fmt(v.get('throughput_tok_s'))} "
            f"| {_fmt(v.get('ttft_mean_ms'))} "
            f"| {_fmt(v.get('ttft_p99_ms'))} "
            f"| {_fmt(v.get('itl_mean_ms'))} "
            f"| {_fmt(v.get('hellaswag_acc'))} "
            f"| {_fmt(v.get('hellaswag_acc_norm'))} |"
        )
        rows.append(row)

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    content = (
        f"<!-- Generated by plot.py on {timestamp} -->\n"
        f"# Quantization Comparison — {config['base_model']}\n\n"
        + "\n".join(rows)
        + "\n"
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info("Saved comparison table → %s", output_path)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main(config_path: str = "config.yaml") -> None:
    """Load config and summary, then generate all visualizations."""
    config = load_config(config_path)
    output_dir = config["output_dir"]
    summary = _load_summary(output_dir)

    plot_pareto(summary, config, os.path.join(output_dir, "pareto.png"))
    plot_dashboard(summary, config, os.path.join(output_dir, "dashboard.png"))
    write_comparison_table(summary, config, os.path.join(output_dir, "comparison.md"))
    logger.info("All visualizations complete.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Generate benchmark visualizations")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
