"""Assignment-only evaluation report for Track B quantitative results.

This file is intentionally separate from main.py so the competition submission
pipeline stays focused on prediction generation.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import time
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = Path("assignment_report")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate assignment-only quantitative evaluation tables, graphs, "
            "and performance metadata from a labeled CSV and a prediction CSV."
        )
    )
    parser.add_argument(
        "--truth-csv",
        type=Path,
        default=Path("open/train/train.csv"),
        help="CSV containing sample_id and ground-truth label columns.",
    )
    parser.add_argument(
        "--prediction-csv",
        type=Path,
        default=Path("train_prediction.csv"),
        help="CSV containing sample_id and predicted label columns.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for HTML, CSV, and JSON report files.",
    )
    parser.add_argument(
        "--title",
        default="Track B Quantitative Evaluation",
        help="Title shown in the HTML report.",
    )
    parser.add_argument(
        "--inference-seconds",
        type=float,
        default=None,
        help="Optional total model inference time to include in performance stats.",
    )
    parser.add_argument(
        "--agent-log",
        type=Path,
        default=None,
        help="Optional JSONL agent trace from main.py --backend agentic.",
    )
    return parser.parse_args()


def read_label_csv(path: Path, label_column: str) -> dict[str, int]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{path} is empty or missing a header")
        required = {"sample_id", label_column}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")

        labels: dict[str, int] = {}
        for line_number, row in enumerate(reader, start=2):
            sample_id = str(row["sample_id"]).strip()
            raw_label = str(row[label_column]).strip()
            if not sample_id:
                raise ValueError(f"{path}:{line_number} has an empty sample_id")
            if not raw_label:
                raise ValueError(f"{path}:{line_number} has an empty {label_column}")
            if sample_id in labels:
                raise ValueError(f"{path}:{line_number} duplicates sample_id {sample_id!r}")
            try:
                labels[sample_id] = int(raw_label)
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number} has a non-integer label {raw_label!r}"
                ) from exc
    return labels


def aligned_labels(
    truth: dict[str, int], predictions: dict[str, int]
) -> tuple[list[str], list[int], list[int]]:
    missing_predictions = sorted(set(truth) - set(predictions))
    extra_predictions = sorted(set(predictions) - set(truth))
    if missing_predictions:
        preview = ", ".join(missing_predictions[:5])
        raise ValueError(f"Missing predictions for {len(missing_predictions)} samples: {preview}")
    if extra_predictions:
        preview = ", ".join(extra_predictions[:5])
        raise ValueError(f"Prediction CSV has {len(extra_predictions)} extra samples: {preview}")

    sample_ids = list(truth)
    return sample_ids, [truth[sample_id] for sample_id in sample_ids], [
        predictions[sample_id] for sample_id in sample_ids
    ]


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def calculate_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    classes = sorted(set(y_true) | set(y_pred))
    confusion = {
        actual: {predicted: 0 for predicted in classes} for actual in classes
    }
    for actual, predicted in zip(y_true, y_pred):
        confusion[actual][predicted] += 1

    per_class: list[dict[str, Any]] = []
    correct = 0
    for klass in classes:
        tp = confusion[klass][klass]
        fp = sum(confusion[actual][klass] for actual in classes if actual != klass)
        fn = sum(confusion[klass][predicted] for predicted in classes if predicted != klass)
        support = sum(confusion[klass].values())
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        correct += tp
        per_class.append(
            {
                "class": klass,
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    sample_count = len(y_true)
    macro_f1 = safe_divide(sum(row["f1"] for row in per_class), len(per_class))
    weighted_f1 = safe_divide(
        sum(row["f1"] * row["support"] for row in per_class), sample_count
    )
    macro_precision = safe_divide(
        sum(row["precision"] for row in per_class), len(per_class)
    )
    macro_recall = safe_divide(sum(row["recall"] for row in per_class), len(per_class))

    return {
        "sample_count": sample_count,
        "classes": classes,
        "accuracy": safe_divide(correct, sample_count),
        "correct": correct,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion": confusion,
    }


def read_agent_timing(agent_log: Path | None) -> dict[str, Any]:
    if agent_log is None:
        return {}
    if not agent_log.is_file():
        raise FileNotFoundError(f"Agent log not found: {agent_log}")

    step_totals: dict[str, float] = {}
    sample_count = 0
    with agent_log.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            sample_count += 1
            record = json.loads(line)
            for key, value in record.items():
                if key.endswith("_seconds") and isinstance(value, (int, float)):
                    step_totals[key] = step_totals.get(key, 0.0) + float(value)

    total_seconds = sum(step_totals.values())
    return {
        "agent_log": str(agent_log),
        "agent_log_samples": sample_count,
        "agent_step_seconds": step_totals,
        "agent_step_seconds_sum": total_seconds,
        "agent_avg_step_seconds_per_sample": safe_divide(total_seconds, sample_count),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_number(value: float, digits: int = 4) -> str:
    if math.isnan(value) or math.isinf(value):
        return "0"
    return f"{value:.{digits}f}"


def metric_bar_svg(metrics: dict[str, Any]) -> str:
    bars = [
        ("Accuracy", metrics["accuracy"]),
        ("Macro F1", metrics["macro_f1"]),
        ("Weighted F1", metrics["weighted_f1"]),
        ("Macro Precision", metrics["macro_precision"]),
        ("Macro Recall", metrics["macro_recall"]),
    ]
    width = 760
    row_height = 42
    left = 150
    bar_width = 520
    height = 40 + row_height * len(bars)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Metric bar chart" xmlns="http://www.w3.org/2000/svg">'
    ]
    for index, (name, value) in enumerate(bars):
        y = 28 + index * row_height
        filled = max(0, min(1, value)) * bar_width
        parts.append(f'<text x="0" y="{y + 16}" font-size="14">{html.escape(name)}</text>')
        parts.append(
            f'<rect x="{left}" y="{y}" width="{bar_width}" height="24" '
            'fill="#e8edf5" rx="4"/>'
        )
        parts.append(
            f'<rect x="{left}" y="{y}" width="{filled:.2f}" height="24" '
            'fill="#2f6fed" rx="4"/>'
        )
        parts.append(
            f'<text x="{left + bar_width + 14}" y="{y + 16}" font-size="14">'
            f'{format_number(value)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def html_table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def render_html_report(
    title: str,
    metrics: dict[str, Any],
    performance: dict[str, Any],
    output_paths: dict[str, Path],
) -> str:
    summary_rows = [
        ["Samples", metrics["sample_count"]],
        ["Correct", f'{metrics["correct"]}/{metrics["sample_count"]}'],
        ["Accuracy", format_number(metrics["accuracy"])],
        ["Macro Precision", format_number(metrics["macro_precision"])],
        ["Macro Recall", format_number(metrics["macro_recall"])],
        ["Macro F1", format_number(metrics["macro_f1"])],
        ["Weighted F1", format_number(metrics["weighted_f1"])],
        ["IoU / mAP", "N/A for this multiple-choice classification task"],
    ]
    performance_rows = [
        ["Report generation seconds", format_number(performance["report_seconds"], 3)],
        ["Report rows per second", format_number(performance["report_rows_per_second"], 2)],
    ]
    if performance.get("inference_seconds") is not None:
        performance_rows.extend(
            [
                ["Inference seconds", format_number(performance["inference_seconds"], 3)],
                [
                    "Inference seconds per sample",
                    format_number(performance["inference_seconds_per_sample"], 3),
                ],
            ]
        )
    if performance.get("agent_step_seconds_sum") is not None:
        performance_rows.append(
            [
                "Agent logged step seconds",
                format_number(performance["agent_step_seconds_sum"], 3),
            ]
        )
        performance_rows.append(
            [
                "Agent avg step seconds per sample",
                format_number(performance["agent_avg_step_seconds_per_sample"], 3),
            ]
        )

    per_class_rows = [
        [
            row["class"],
            row["support"],
            row["tp"],
            row["fp"],
            row["fn"],
            format_number(row["precision"]),
            format_number(row["recall"]),
            format_number(row["f1"]),
        ]
        for row in metrics["per_class"]
    ]
    classes = metrics["classes"]
    confusion_rows = [
        [actual] + [metrics["confusion"][actual][predicted] for predicted in classes]
        for actual in classes
    ]
    artifact_rows = [[name, str(path)] for name, path in output_paths.items()]

    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; color: #1f2937; }}
    h1 {{ margin-bottom: 4px; }}
    h2 {{ margin-top: 32px; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
    th, td {{ border: 1px solid #d7dde8; padding: 8px 10px; text-align: left; }}
    th {{ background: #f5f7fb; }}
    .panel {{ border: 1px solid #d7dde8; border-radius: 8px; padding: 16px; margin-top: 16px; }}
    .note {{ color: #536173; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p class="note">Assignment-only report. Competition inference code remains in main.py.</p>

  <section class="panel">
    <h2>Metric Graph</h2>
    {metric_bar_svg(metrics)}
  </section>

  <section>
    <h2>Summary Metrics</h2>
    {html_table(["Metric", "Value"], summary_rows)}
  </section>

  <section>
    <h2>Performance</h2>
    {html_table(["Metric", "Value"], performance_rows)}
  </section>

  <section>
    <h2>Per-Class Metrics</h2>
    {html_table(["Class", "Support", "TP", "FP", "FN", "Precision", "Recall", "F1"], per_class_rows)}
  </section>

  <section>
    <h2>Confusion Matrix</h2>
    {html_table(["Actual \\ Predicted"] + classes, confusion_rows)}
  </section>

  <section>
    <h2>Generated Files</h2>
    {html_table(["Artifact", "Path"], artifact_rows)}
  </section>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    started = time.perf_counter()

    truth = read_label_csv(args.truth_csv, "label")
    predictions = read_label_csv(args.prediction_csv, "label")
    sample_ids, y_true, y_pred = aligned_labels(truth, predictions)
    metrics = calculate_metrics(y_true, y_pred)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_sample_rows = [
        {
            "sample_id": sample_id,
            "actual": actual,
            "predicted": predicted,
            "correct": int(actual == predicted),
        }
        for sample_id, actual, predicted in zip(sample_ids, y_true, y_pred)
    ]
    per_class_csv = args.output_dir / "per_class_metrics.csv"
    per_sample_csv = args.output_dir / "per_sample_results.csv"
    metrics_json = args.output_dir / "metrics.json"
    report_html = args.output_dir / "report.html"

    write_csv(
        per_class_csv,
        metrics["per_class"],
        ["class", "support", "tp", "fp", "fn", "precision", "recall", "f1"],
    )
    write_csv(per_sample_csv, per_sample_rows, ["sample_id", "actual", "predicted", "correct"])

    report_seconds = time.perf_counter() - started
    performance = {
        "report_seconds": report_seconds,
        "report_rows_per_second": safe_divide(len(sample_ids), report_seconds),
        "inference_seconds": args.inference_seconds,
        "inference_seconds_per_sample": (
            safe_divide(args.inference_seconds, len(sample_ids))
            if args.inference_seconds is not None
            else None
        ),
    }
    performance.update(read_agent_timing(args.agent_log))

    payload = {
        "truth_csv": str(args.truth_csv),
        "prediction_csv": str(args.prediction_csv),
        "metrics": metrics,
        "performance": performance,
    }
    metrics_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    output_paths = {
        "HTML report": report_html,
        "Metrics JSON": metrics_json,
        "Per-class CSV": per_class_csv,
        "Per-sample CSV": per_sample_csv,
    }
    report_html.write_text(
        render_html_report(args.title, metrics, performance, output_paths),
        encoding="utf-8",
    )

    print(f"Saved assignment report to {report_html}")
    print(
        "Accuracy "
        f"{metrics['accuracy']:.4f} | Macro F1 {metrics['macro_f1']:.4f} | "
        f"Weighted F1 {metrics['weighted_f1']:.4f}"
    )
    print(f"Performance: report {report_seconds:.3f}s for {len(sample_ids)} samples")


if __name__ == "__main__":
    main()
