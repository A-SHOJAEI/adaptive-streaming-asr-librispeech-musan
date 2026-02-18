from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def _fmt(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def build_report(results_path: Path, report_path: Path) -> str:
    with results_path.open("r", encoding="utf-8") as handle:
        results = json.load(handle)

    experiments = results.get("experiments", {})
    comparisons = results.get("comparisons", {}).get("baseline_vs_proposed", {})

    lines: list[str] = []
    lines.append("# SNR-Adaptive Streaming Conformer ASR Report")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append("")

    lines.append("## Experiment Coverage")
    lines.append("")
    for name, payload in experiments.items():
        lines.append(f"- **{name}**: {payload.get('description', 'n/a')}")
    lines.append("")

    lines.append("## Clean Test WER")
    lines.append("")
    lines.append("| Experiment | test-clean WER | test-other WER | macro noisy WER |")
    lines.append("|---|---:|---:|---:|")
    for name, payload in experiments.items():
        splits = payload.get("splits", {})
        lines.append(
            "| {name} | {clean} | {other} | {macro_noisy} |".format(
                name=name,
                clean=_fmt(splits.get("test-clean", {}).get("wer")),
                other=_fmt(splits.get("test-other", {}).get("wer")),
                macro_noisy=_fmt(payload.get("macro_noisy_wer")),
            )
        )
    lines.append("")

    lines.append("## Systems Metrics")
    lines.append("")
    lines.append("| Experiment | split | latency p50 (ms) | latency p95 (ms) | mean RTF | peak GPU memory (MB) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for name, payload in experiments.items():
        for split, split_metrics in payload.get("splits", {}).items():
            lines.append(
                "| {name} | {split} | {p50} | {p95} | {rtf} | {mem} |".format(
                    name=name,
                    split=split,
                    p50=_fmt(split_metrics.get("latency_ms_p50")),
                    p95=_fmt(split_metrics.get("latency_ms_p95")),
                    rtf=_fmt(split_metrics.get("rtf_mean"), digits=4),
                    mem=_fmt(split_metrics.get("peak_gpu_memory_mb")),
                )
            )
    lines.append("")

    lines.append("## Paired Bootstrap WER Delta (proposed - baseline)")
    lines.append("")
    if comparisons:
        lines.append("| Split | Mean delta WER | 95% CI |")
        lines.append("|---|---:|---:|")
        for split, payload in comparisons.items():
            ci = payload.get("delta_wer_ci95", [None, None])
            lines.append(
                "| {split} | {delta} | [{low}, {high}] |".format(
                    split=split,
                    delta=_fmt(payload.get("delta_wer_mean")),
                    low=_fmt(ci[0]),
                    high=_fmt(ci[1]),
                )
            )
    else:
        lines.append("No baseline/proposed paired bootstrap comparison found in results.")
    lines.append("")

    lines.append("## TorchScript Export Smoke Test")
    lines.append("")
    lines.append("| Experiment | Success | Artifact | Error |")
    lines.append("|---|---|---|---|")
    for name, payload in experiments.items():
        export = payload.get("torchscript_export", {})
        lines.append(
            "| {name} | {success} | {path} | {error} |".format(
                name=name,
                success=str(export.get("success", False)),
                path=export.get("path", "n/a"),
                error=(export.get("error") or ""),
            )
        )
    lines.append("")

    text = "\n".join(lines)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    return text
