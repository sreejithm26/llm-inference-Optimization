"""Generate a structured Markdown report directly from measured benchmark JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_opt.benchmark.runner import results_to_dataframe


def generate_markdown_report(
    results_json: str | Path,
    report_path: str | Path,
    charts_dir: str | Path = "charts",
) -> Path:
    """Render results/REPORT.md from actual benchmark runs without fabricated entries."""
    raw: list[dict[str, Any]] = json.loads(Path(results_json).read_text(encoding="utf-8"))
    df = results_to_dataframe(raw)
    ok_df = df[df["status"] == "ok"].copy() if not df.empty else df
    non_ok = [r for r in raw if r.get("status") != "ok"]

    lines: list[str] = [
        "# LLM Inference Optimization & Quantization Benchmark Report",
        "",
    ]

    if not ok_df.empty:
        gpu_name = ok_df["gpu_name"].iloc[0]
        lines.extend(
            [
                f"**Measured Hardware:** `{gpu_name}`",
                "",
                "## 1. Summary Comparison Table",
                "",
                "| Target | Engine | Quant | TTFT P50 (ms) | TPOT P50 (ms) | Peak Out (tok/s) | Peak Concurrency | Model Load (MiB) | Peak VRAM (MiB) | WikiText-2 PPL | GSM8K (%) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )

        for _, row in ok_df.iterrows():
            ppl_s = f"{row['wikitext2_ppl']:.2f}" if pd_notnull(row.get("wikitext2_ppl")) else "N/A"
            gsm_s = f"{row['gsm8k_acc_pct']:.1f}%" if pd_notnull(row.get("gsm8k_acc_pct")) else "N/A"
            lines.append(
                f"| {row['target_name']} | {row['engine']} | {row['quantization']} | "
                f"{row['ttft_p50_ms']:.2f} | {row['tpot_p50_ms']:.2f} | "
                f"{row['peak_output_tok_s']:.2f} | {int(row['peak_concurrency'])} | "
                f"{row['model_load_vram_mb']:.1f} | {row['peak_vram_mb']:.1f} | "
                f"{ppl_s} | {gsm_s} |"
            )

        lines.append("")

    if non_ok:
        lines.extend(["## 2. Skipped / Unsupported Targets", ""])
        for item in non_ok:
            lines.append(
                f"- **{item['target_name']}** (`{item['engine']}` / `{item['quantization']}`): "
                f"`{item['status']}` — {item.get('error_message', 'N/A')}"
            )
        lines.append("")

    chart_files = sorted(Path(charts_dir).glob("*.png"))
    if chart_files:
        lines.extend(["## 3. Tradeoff Visualizations", ""])
        for c in chart_files:
            lines.append(f"### {c.stem.replace('_', ' ').title()}")
            lines.append(f"![{c.stem}](charts/{c.name})")
            lines.append("")

    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def pd_notnull(val: Any) -> bool:
    """Return True if value is neither None nor NaN."""
    if val is None:
        return False
    try:
        return val == val
    except Exception:
        return True
