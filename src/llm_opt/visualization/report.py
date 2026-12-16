"""Generate a structured Markdown report directly from measured benchmark JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_opt.benchmark.runner import results_to_dataframe


def _format_environment_lines(ok_raw: list[dict[str, Any]]) -> list[str]:
    """Build hardware/software environment metadata lines from measured records."""
    if not ok_raw:
        return []
    first = ok_raw[0]
    gpu_name = first.get("gpu_name", "Unknown GPU")
    cc = first.get("compute_capability", "unknown")
    total_vram = (first.get("memory") or {}).get("device_total_vram_mb")
    meta = first.get("metadata") or {}
    profile = meta.get("hardware_profile")
    env = meta.get("environment") or {}

    hw_parts = [f"`{gpu_name}` (`SM {cc}`"]
    if total_vram:
        hw_parts.append(f", `{total_vram:.1f} MiB` VRAM)")
    else:
        hw_parts.append(")")
    lines = [f"**Measured Hardware:** {''.join(hw_parts)}"]
    if profile:
        lines.append(f"**Hardware Profile:** `{profile}`")

    env_parts: list[str] = []
    if env.get("driver_version"):
        env_parts.append(f"Driver `{env['driver_version']}`")
    if env.get("cuda_version"):
        env_parts.append(f"CUDA `{env['cuda_version']}`")
    if env.get("python_version"):
        env_parts.append(f"Python `{env['python_version']}`")
    pkgs = env.get("packages") or {}
    if pkgs:
        pkg_str = ", ".join(f"`{k} {v}`" for k, v in pkgs.items())
        env_parts.append(pkg_str)
    if env_parts:
        lines.append(f"**Software Stack:** {' | '.join(env_parts)}")

    lines.append("")
    return lines


def _format_concurrency_section(ok_raw: list[dict[str, Any]]) -> list[str]:
    """Build per-concurrency throughput and latency table from benchmark records."""
    rows: list[str] = []
    for record in ok_raw:
        sweep = record.get("throughput_sweep") or []
        if not sweep:
            continue
        lat_by_c = {
            item["concurrency"]: item
            for item in (record.get("latency_by_concurrency") or [])
        }
        for tp in sweep:
            conc = tp["concurrency"]
            lat = lat_by_c.get(conc, {})
            ttft_s = f"{lat['ttft_p50_ms']:.2f}" if "ttft_p50_ms" in lat else "N/A"
            tpot_s = f"{lat['tpot_p50_ms']:.2f}" if "tpot_p50_ms" in lat else "N/A"
            e2e_s = f"{lat['e2e_p50_ms']:.2f}" if "e2e_p50_ms" in lat else "N/A"
            rows.append(
                f"| {record['target_name']} | {conc} | "
                f"{tp['output_tokens_per_sec']:.2f} | {tp['requests_per_sec']:.3f} | "
                f"{ttft_s} | {tpot_s} | {e2e_s} |"
            )

    if not rows:
        return []

    return [
        "## 2. Concurrency Scaling Breakdown",
        "",
        "| Target | Concurrency | Out (tok/s) | Req/s | TTFT P50 (ms) | TPOT P50 (ms) | E2E P50 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def generate_markdown_report(
    results_json: str | Path,
    report_path: str | Path,
    charts_dir: str | Path = "charts",
) -> Path:
    """Render results/REPORT.md from actual benchmark runs without fabricated entries."""
    raw: list[dict[str, Any]] = json.loads(Path(results_json).read_text(encoding="utf-8"))
    df = results_to_dataframe(raw)
    ok_raw = [r for r in raw if r.get("status") == "ok"]
    ok_df = df[df["status"] == "ok"].copy() if not df.empty else df
    non_ok = [r for r in raw if r.get("status") != "ok"]

    lines: list[str] = [
        "# LLM Inference Optimization & Quantization Benchmark Report",
        "",
    ]

    section_num = 1
    if not ok_df.empty:
        lines.extend(_format_environment_lines(ok_raw))
        lines.extend(
            [
                f"## {section_num}. Summary Comparison Table",
                "",
                "| Target | Engine | Quant | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms) | TPOT P95 (ms) | Peak Out (tok/s) | Peak Concurrency | Model Load (MiB) | Peak VRAM (MiB) | WikiText-2 PPL | GSM8K (%) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        section_num += 1

        for _, row in ok_df.iterrows():
            ppl_s = f"{row['wikitext2_ppl']:.2f}" if pd_notnull(row.get("wikitext2_ppl")) else "N/A"
            gsm_s = f"{row['gsm8k_acc_pct']:.1f}%" if pd_notnull(row.get("gsm8k_acc_pct")) else "N/A"
            lines.append(
                f"| {row['target_name']} | {row['engine']} | {row['quantization']} | "
                f"{row['ttft_p50_ms']:.2f} | {row['ttft_p95_ms']:.2f} | "
                f"{row['tpot_p50_ms']:.2f} | {row['tpot_p95_ms']:.2f} | "
                f"{row['peak_output_tok_s']:.2f} | {int(row['peak_concurrency'])} | "
                f"{row['model_load_vram_mb']:.1f} | {row['peak_vram_mb']:.1f} | "
                f"{ppl_s} | {gsm_s} |"
            )

        lines.append("")

        conc_lines = _format_concurrency_section(ok_raw)
        if conc_lines:
            conc_lines[0] = f"## {section_num}. Concurrency Scaling Breakdown"
            section_num += 1
            lines.extend(conc_lines)

    if non_ok:
        lines.extend([f"## {section_num}. Skipped / Unsupported Targets", ""])
        section_num += 1
        for item in non_ok:
            lines.append(
                f"- **{item['target_name']}** (`{item['engine']}` / `{item['quantization']}`): "
                f"`{item['status']}` — {item.get('error_message', 'N/A')}"
            )
        lines.append("")

    chart_files = sorted(Path(charts_dir).glob("*.png"))
    if chart_files:
        lines.extend([f"## {section_num}. Tradeoff Visualizations", ""])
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
