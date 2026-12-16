"""Generate publication-quality tradeoff charts from benchmark_results.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from llm_opt.benchmark.runner import results_to_dataframe

_PALETTE = {
    "hf": "#4C72B0",
    "vllm": "#55A868",
    "trtllm": "#C44E52",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 10


def _load_ok_results(results_path: Path) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    raw = json.loads(results_path.read_text(encoding="utf-8"))
    ok_raw = [r for r in raw if r.get("status") == "ok"]
    df = results_to_dataframe(ok_raw)
    return ok_raw, df


def _plot_latency(df: pd.DataFrame, out_dir: Path) -> Path | None:
    if df.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = [_PALETTE.get(e, "#8172B3") for e in df["engine"]]

    axes[0].barh(df["target_name"], df["ttft_p50_ms"], color=colors, alpha=0.9, label="P50")
    axes[0].scatter(df["ttft_p95_ms"], df["target_name"], color="#111111", zorder=5, label="P95")
    axes[0].set_title("Single-Stream TTFT (ms) — Lower is Better")
    axes[0].set_xlabel("Time to First Token (ms)")
    axes[0].invert_yaxis()
    axes[0].legend()

    axes[1].barh(df["target_name"], df["tpot_p50_ms"], color=colors, alpha=0.9, label="P50")
    axes[1].scatter(df["tpot_p95_ms"], df["target_name"], color="#111111", zorder=5, label="P95")
    axes[1].set_title("Single-Stream TPOT (ms/tok) — Lower is Better")
    axes[1].set_xlabel("Time per Output Token (ms/tok)")
    axes[1].invert_yaxis()
    axes[1].legend()

    fig.tight_layout()
    path = out_dir / "01_latency_ttft_tpot.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_throughput_concurrency(ok_raw: list[dict[str, Any]], out_dir: Path) -> Path | None:
    rows: list[dict[str, Any]] = []
    for r in ok_raw:
        for tp in r.get("throughput_sweep", []):
            rows.append(
                {
                    "target_name": r["target_name"],
                    "engine": r["engine"],
                    "concurrency": tp["concurrency"],
                    "output_tokens_per_sec": tp["output_tokens_per_sec"],
                    "requests_per_sec": tp["requests_per_sec"],
                }
            )
    if not rows:
        return None
    sweep_df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.lineplot(
        data=sweep_df,
        x="concurrency",
        y="output_tokens_per_sec",
        hue="target_name",
        marker="o",
        linewidth=2.2,
        ax=axes[0],
    )
    axes[0].set_title("Output Throughput vs Concurrency")
    axes[0].set_xlabel("Concurrent Requests")
    axes[0].set_ylabel("Output Throughput (tok/s)")

    sns.lineplot(
        data=sweep_df,
        x="concurrency",
        y="requests_per_sec",
        hue="target_name",
        marker="s",
        linewidth=2.2,
        ax=axes[1],
    )
    axes[1].set_title("Request Throughput vs Concurrency")
    axes[1].set_xlabel("Concurrent Requests")
    axes[1].set_ylabel("Requests / sec")

    fig.tight_layout()
    path = out_dir / "02_throughput_vs_concurrency.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_memory(df: pd.DataFrame, out_dir: Path) -> Path | None:
    if df.empty or df["peak_vram_mb"].isna().all():
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(df))
    width = 0.38
    ax.bar(
        [i - width / 2 for i in x],
        df["model_load_vram_mb"],
        width=width,
        label="Model Load VRAM (MiB)",
        color="#4C72B0",
    )
    ax.bar(
        [i + width / 2 for i in x],
        df["peak_vram_mb"],
        width=width,
        label="Peak Inference VRAM (MiB)",
        color="#DD8452",
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["target_name"], rotation=25, ha="right")
    ax.set_ylabel("VRAM (MiB)")
    ax.set_title("GPU Memory Footprint by Engine & Quantization")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "03_memory_footprint.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_pareto(df: pd.DataFrame, out_dir: Path) -> Path | None:
    has_ppl = not df["wikitext2_ppl"].isna().all()
    has_gsm = not df["gsm8k_acc_pct"].isna().all()
    if not has_ppl and not has_gsm:
        return None

    panels = int(has_ppl) + int(has_gsm)
    fig, axes = plt.subplots(1, panels, figsize=(6.5 * panels, 5))
    if panels == 1:
        axes = [axes]

    ax_idx = 0
    if has_ppl:
        sub = df.dropna(subset=["wikitext2_ppl", "peak_output_tok_s"])
        ax = axes[ax_idx]
        ax_idx += 1
        sns.scatterplot(
            data=sub,
            x="wikitext2_ppl",
            y="peak_output_tok_s",
            hue="engine",
            style="quantization",
            s=140,
            palette=_PALETTE,
            ax=ax,
        )
        for _, row in sub.iterrows():
            ax.annotate(
                row["target_name"],
                (row["wikitext2_ppl"], row["peak_output_tok_s"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8,
            )
        ax.set_title("Throughput vs Perplexity Tradeoff (Top-Left = Best)")
        ax.set_xlabel("WikiText-2 Perplexity (Lower = Better)")
        ax.set_ylabel("Peak Output Throughput (tok/s)")

    if has_gsm:
        sub = df.dropna(subset=["gsm8k_acc_pct", "peak_output_tok_s"])
        ax = axes[ax_idx]
        sns.scatterplot(
            data=sub,
            x="gsm8k_acc_pct",
            y="peak_output_tok_s",
            hue="engine",
            style="quantization",
            s=140,
            palette=_PALETTE,
            ax=ax,
        )
        for _, row in sub.iterrows():
            ax.annotate(
                row["target_name"],
                (row["gsm8k_acc_pct"], row["peak_output_tok_s"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8,
            )
        ax.set_title("Throughput vs GSM8K Accuracy (Top-Right = Best)")
        ax.set_xlabel("GSM8K Accuracy (%)")
        ax.set_ylabel("Peak Output Throughput (tok/s)")

    fig.tight_layout()
    path = out_dir / "04_accuracy_tradeoff_pareto.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_speedup(df: pd.DataFrame, out_dir: Path) -> Path | None:
    if df.empty:
        return None
    hf_fp16 = df[(df["engine"] == "hf") & (df["quantization"].str.lower() == "fp16")]
    baseline = hf_fp16.iloc[0] if not hf_fp16.empty else df.iloc[0]
    base_tp = float(baseline["peak_output_tok_s"] or 1.0)
    base_tpot = float(baseline["tpot_p50_ms"] or 1.0)

    plot_df = df.copy()
    plot_df["throughput_speedup_x"] = plot_df["peak_output_tok_s"] / base_tp
    plot_df["tpot_speedup_x"] = base_tpot / plot_df["tpot_p50_ms"].clip(lower=1e-3)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(plot_df))
    w = 0.38
    ax.bar(
        [i - w / 2 for i in x],
        plot_df["throughput_speedup_x"],
        width=w,
        label="Peak Throughput Speedup (x)",
        color="#55A868",
    )
    ax.bar(
        [i + w / 2 for i in x],
        plot_df["tpot_speedup_x"],
        width=w,
        label="Single-Stream TPOT Speedup (x)",
        color="#4C72B0",
    )
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.0, label="Baseline (1.0x)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(plot_df["target_name"], rotation=25, ha="right")
    ax.set_ylabel(f"Speedup vs {baseline['target_name']} (x)")
    ax.set_title("End-to-End Inference Speedup Relative to Baseline")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "05_speedup_over_baseline.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_all_charts(results_json: str | Path, charts_dir: str | Path) -> list[Path]:
    """Generate all benchmark tradeoff PNG charts and return their file paths."""
    _configure_style()
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ok_raw, df = _load_ok_results(Path(results_json))
    if df.empty:
        return []

    generated = [
        _plot_latency(df, out_dir),
        _plot_throughput_concurrency(ok_raw, out_dir),
        _plot_memory(df, out_dir),
        _plot_pareto(df, out_dir),
        _plot_speedup(df, out_dir),
    ]
    return [p for p in generated if p is not None]
