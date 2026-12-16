"""Command-line interface for running benchmarks, quantization, and chart generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console

from llm_opt.benchmark.runner import run_benchmark_suite, run_single_target
from llm_opt.config import load_suite_config
from llm_opt.visualization import generate_all_charts, generate_markdown_report

console = Console()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-opt-bench",
        description="LLM inference optimization & quantization benchmark pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a full benchmark suite YAML.")
    run_p.add_argument("--config", required=True, help="Path to suite YAML config.")
    run_p.add_argument(
        "--no-isolate",
        action="store_true",
        help="Run all targets in the current process instead of isolated subprocesses.",
    )

    single_p = sub.add_parser("run-single", help="Run the first target in a suite YAML.")
    single_p.add_argument("--config", required=True)
    single_p.add_argument("--out", required=True)

    plot_p = sub.add_parser("plot", help="Generate charts and REPORT.md from benchmark_results.json.")
    plot_p.add_argument("--results", default="results/benchmark_results.json")
    plot_p.add_argument("--charts-dir", default="results/charts")
    plot_p.add_argument("--report", default="results/REPORT.md")

    quant_p = sub.add_parser("quantize", help="Quantize a model with AWQ, GPTQ, FP8, or INT8-SQ.")
    quant_p.add_argument("--method", choices=["awq", "gptq", "fp8", "int8_sq"], required=True)
    quant_p.add_argument("--model", required=True)
    quant_p.add_argument("--output-dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        suite = load_suite_config(args.config)
        out_dir = run_benchmark_suite(suite, isolate_subprocesses=not args.no_isolate)
        results_json = out_dir / "benchmark_results.json"
        charts = generate_all_charts(results_json, out_dir / "charts")
        report = generate_markdown_report(results_json, out_dir / "REPORT.md", out_dir / "charts")
        console.print(f"[green]Suite complete.[/green] Results: {out_dir}")
        console.print(f"Generated {len(charts)} charts and report at {report}")
        return 0

    if args.command == "run-single":
        suite = load_suite_config(args.config)
        if not suite.targets:
            raise ValueError("No targets in config.")
        res = run_single_target(suite.targets[0], suite)
        Path(args.out).write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
        return 0

    if args.command == "plot":
        charts = generate_all_charts(args.results, args.charts_dir)
        report = generate_markdown_report(args.results, args.report, args.charts_dir)
        console.print(f"Generated {len(charts)} charts and {report}")
        return 0

    if args.command == "quantize":
        from llm_opt.quantization import (
            quantize_awq,
            quantize_fp8,
            quantize_gptq,
            quantize_int8_smoothquant,
        )

        if args.method == "awq":
            out = quantize_awq(args.model, args.output_dir)
        elif args.method == "gptq":
            out = quantize_gptq(args.model, args.output_dir)
        elif args.method == "fp8":
            out = quantize_fp8(args.model, args.output_dir)
        else:
            out = quantize_int8_smoothquant(args.model, args.output_dir)
        console.print(f"[green]Saved quantized checkpoint to {out}[/green]")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
