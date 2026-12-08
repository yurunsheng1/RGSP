import argparse
import json
import math
import os
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple


DATASET = "zebra_logic"
RESULTS_FILENAME = "results_zebra_logic.json"
SUMMARY_FILENAME = "accuracy_zebra_logic.json"
PAPER_BUCKETS = ["Small", "Medium", "Large", "X-Large"]
TABLE2_REFERENCE_URL = "https://arxiv.org/pdf/2607.22529"
TABLE2_QWEN3_4B_REFERENCE = [
    {
        "model": "Qwen3-4B-Ins (paper Table 2)",
        "grid_accuracy": 72.1,
        "cell_accuracy": 70.3,
        "complexity_breakdown": {
            "Small": {"grid_accuracy": 97.2},
            "Medium": {"grid_accuracy": 88.6},
            "Large": {"grid_accuracy": 62.0},
            "X-Large": {"grid_accuracy": 18.7},
        },
    },
    {
        "model": "+ Skill-SP (paper Table 2)",
        "grid_accuracy": 73.5,
        "cell_accuracy": 74.2,
        "complexity_breakdown": {
            "Small": {"grid_accuracy": 97.3},
            "Medium": {"grid_accuracy": 89.7},
            "Large": {"grid_accuracy": 64.6},
            "X-Large": {"grid_accuracy": 21.9},
        },
    },
]


def sanitize_model_name(model_name: str) -> str:
    return model_name.replace("/", "_")


def get_eval_root() -> str:
    storage_path = os.getenv("STORAGE_PATH")
    if not storage_path:
        raise RuntimeError("STORAGE_PATH is not set.")
    return os.path.join(storage_path, "evaluation")


def get_eval_dir(model_name: str) -> str:
    return os.path.join(get_eval_root(), sanitize_model_name(model_name))


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_grid_size(size: object) -> Optional[Tuple[int, int]]:
    match = re.fullmatch(r"\s*(\d+)\s*[*xX]\s*(\d+)\s*", str(size or ""))
    if not match:
        return None
    houses = int(match.group(1))
    attributes = int(match.group(2))
    if houses <= 0 or attributes <= 0:
        return None
    return houses, attributes


def search_space_for_size(size: object) -> Optional[int]:
    parsed = parse_grid_size(size)
    if parsed is None:
        return None
    houses, attributes = parsed
    return math.factorial(houses) ** attributes


def complexity_bucket_for_size(size: object) -> str:
    search_space = search_space_for_size(size)
    if search_space is None:
        return "Unknown"
    if search_space < 10**3:
        return "Small"
    if search_space < 10**6:
        return "Medium"
    if search_space < 10**9:
        return "Large"
    return "X-Large"


def _format_percent(value: Optional[object]) -> str:
    if value is None:
        return "-"
    return f"{float(value):.2f}%"


def _as_float(value: object) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean(values: Iterable[float]) -> Optional[float]:
    items = list(values)
    return sum(items) / len(items) if items else None


def _cell_count(size: object) -> Optional[int]:
    parsed = parse_grid_size(size)
    if parsed is None:
        return None
    return parsed[0] * parsed[1]


def _parsed_rate(record: Dict[str, object]) -> Optional[float]:
    sample_scores = record.get("sample_scores")
    if isinstance(sample_scores, list):
        values = [
            _as_float(item.get("format"))
            for item in sample_scores
            if isinstance(item, dict) and item.get("format") is not None
        ]
        values = [value for value in values if value is not None]
        if values:
            return sum(values) / len(values)
    predictions = record.get("parsed_predictions")
    if isinstance(predictions, list) and predictions:
        return sum(1 for item in predictions if item is not None) / len(predictions)
    value = _as_float(record.get("parsed_rate"))
    if value is not None:
        return value / 100.0 if value > 1.0 else value
    return None


def _metric_fraction(record: Dict[str, object], *keys: str) -> Optional[float]:
    for key in keys:
        value = _as_float(record.get(key))
        if value is not None:
            return value / 100.0 if value > 1.0 else value
    return None


def _is_result_record(record: object) -> bool:
    return isinstance(record, dict) and parse_grid_size(record.get("size")) is not None


def _size_sort_key(size: str) -> Tuple[int, int, str]:
    parsed = parse_grid_size(size)
    if parsed is None:
        return (999, 999, size)
    return (parsed[0], parsed[1], size)


def _empty_accumulator() -> Dict[str, object]:
    return {
        "count": 0,
        "grid_values": [],
        "score_values": [],
        "cell_correct": 0.0,
        "cell_total": 0.0,
        "parsed_values": [],
    }


def _add_record(acc: Dict[str, object], record: Dict[str, object]) -> None:
    grid = _metric_fraction(record, "puzzle_accuracy", "full_puzzle_rate", "grid_accuracy")
    score = _metric_fraction(record, "score", "overall")
    cell = _metric_fraction(record, "cell_accuracy")
    cells = _cell_count(record.get("size"))
    parsed = _parsed_rate(record)
    acc["count"] = int(acc["count"]) + 1
    if grid is not None:
        acc["grid_values"].append(grid)  # type: ignore[index, union-attr]
    if score is not None:
        acc["score_values"].append(score)  # type: ignore[index, union-attr]
    if cell is not None and cells is not None:
        acc["cell_correct"] = float(acc["cell_correct"]) + cell * cells
        acc["cell_total"] = float(acc["cell_total"]) + cells
    if parsed is not None:
        acc["parsed_values"].append(parsed)  # type: ignore[index, union-attr]


def _finalize_accumulator(acc: Dict[str, object]) -> Dict[str, object]:
    grid_values = [float(value) for value in acc["grid_values"]]  # type: ignore[index]
    score_values = [float(value) for value in acc["score_values"]]  # type: ignore[index]
    parsed_values = [float(value) for value in acc["parsed_values"]]  # type: ignore[index]
    cell_total = float(acc["cell_total"])
    return {
        "count": int(acc["count"]),
        "score": round((_mean(score_values) or 0.0) * 100.0, 2),
        "grid_accuracy": round((_mean(grid_values) or 0.0) * 100.0, 2),
        "cell_accuracy": round((float(acc["cell_correct"]) / cell_total if cell_total else 0.0) * 100.0, 2),
        "parsed_rate": round((_mean(parsed_values) or 0.0) * 100.0, 2),
    }


def summarize_result_records(records: Iterable[Dict[str, object]]) -> Dict[str, object]:
    overall = _empty_accumulator()
    bucket_accs = defaultdict(_empty_accumulator)
    size_accs = defaultdict(_empty_accumulator)

    for record in records:
        size = str(record.get("size") or "")
        bucket = complexity_bucket_for_size(size)
        _add_record(overall, record)
        _add_record(bucket_accs[bucket], record)
        _add_record(size_accs[size], record)

    overall_summary = _finalize_accumulator(overall)
    return {
        **overall_summary,
        "complexity_breakdown": {
            bucket: _finalize_accumulator(bucket_accs[bucket])
            for bucket in PAPER_BUCKETS
            if int(bucket_accs[bucket]["count"]) > 0
        },
        "size_breakdown": {
            size: {
                **_finalize_accumulator(size_accs[size]),
                "complexity_bucket": complexity_bucket_for_size(size),
                "search_space": search_space_for_size(size),
            }
            for size in sorted(size_accs, key=_size_sort_key)
            if int(size_accs[size]["count"]) > 0
        },
    }


def _summary_from_results(eval_dir: str) -> Optional[Dict[str, object]]:
    path = os.path.join(eval_dir, RESULTS_FILENAME)
    if not os.path.exists(path):
        return None
    payload = _load_json(path)
    if not isinstance(payload, list):
        return None
    records = [record for record in payload if _is_result_record(record)]
    if not records:
        return None
    final_summary = payload[-1] if payload and isinstance(payload[-1], dict) else {}
    summary = summarize_result_records(records)
    summary.update(
        {
            "model": str(final_summary.get("model") or os.path.basename(eval_dir)),
            "dataset": DATASET,
            "metric": str(final_summary.get("metric") or ""),
            "num_puzzles": summary["count"],
            "source": "raw_zebra_logic",
        }
    )
    for key in (
        "split",
        "num_samples",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "max_tokens",
        "primary_metric",
        "protocol",
        "table2_protocol_aligned",
    ):
        if final_summary.get(key) is not None:
            summary[key] = final_summary[key]
    summary.setdefault("primary_metric", "grid_accuracy")
    return summary


def _summary_from_accuracy(eval_dir: str) -> Optional[Dict[str, object]]:
    path = os.path.join(eval_dir, SUMMARY_FILENAME)
    if not os.path.exists(path):
        return None
    payload = _load_json(path)
    if not isinstance(payload, dict) or payload.get("dataset") != DATASET:
        return None
    summary = dict(payload)
    if "grid_accuracy" not in summary and "puzzle_accuracy" in summary:
        summary["grid_accuracy"] = summary["puzzle_accuracy"]
    if "count" not in summary and "num_puzzles" in summary:
        summary["count"] = summary["num_puzzles"]
    return summary


def load_model_summary(model_name: str, eval_dir: Optional[str] = None) -> Optional[Dict[str, object]]:
    eval_dir = eval_dir or get_eval_dir(model_name)
    summary = _summary_from_results(eval_dir)
    if summary is not None:
        return summary
    summary = _summary_from_accuracy(eval_dir)
    if summary is None:
        return None
    summary.setdefault("model", model_name)
    return summary


def _display_model_name(eval_dir_name: str, summary: Dict[str, object]) -> str:
    return str(summary.get("model") or eval_dir_name)


def load_all_model_summaries() -> List[Dict[str, object]]:
    eval_root = get_eval_root()
    if not os.path.isdir(eval_root):
        return []

    summaries = []
    for eval_dir_name in sorted(os.listdir(eval_root)):
        eval_dir = os.path.join(eval_root, eval_dir_name)
        if not os.path.isdir(eval_dir):
            continue
        summary = load_model_summary(eval_dir_name, eval_dir=eval_dir)
        if summary is None:
            continue
        summary = dict(summary)
        summary["model"] = _display_model_name(eval_dir_name, summary)
        summaries.append(summary)
    return summaries


def _bucket_accuracy(summary: Dict[str, object], bucket: str) -> Optional[object]:
    breakdown = summary.get("complexity_breakdown")
    if isinstance(breakdown, dict):
        item = breakdown.get(bucket)
        if isinstance(item, dict):
            return item.get("grid_accuracy", item.get("puzzle_accuracy"))
    return None


def build_paper_markdown_table(
    summaries: Iterable[Dict[str, object]],
    *,
    title: str = "ZebraLogic Accuracy",
    model_name: Optional[str] = None,
) -> str:
    lines = [
        f"# {title}",
        "",
        "Primary metric: ZebraLogic held-out grid-level exact accuracy (avg@8).",
        "Reward-style `score` is auxiliary and is intentionally omitted from this Table 2 view.",
        "",
    ]
    if model_name is not None:
        lines.extend([f"Model: `{model_name}`", ""])
    lines.extend(
        [
            "| Method | Overall Grid-level acc. | Small | Medium | Large | X-Large | Cell-level Acc. |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    count = 0
    for summary in summaries:
        values = [_format_percent(_bucket_accuracy(summary, bucket)) for bucket in PAPER_BUCKETS]
        lines.append(
            f"| `{summary.get('model', '-')}` | "
            f"{_format_percent(summary.get('grid_accuracy', summary.get('puzzle_accuracy')))} | "
            + " | ".join(values)
            + f" | {_format_percent(summary.get('cell_accuracy'))} |"
        )
        count += 1
    if count == 0:
        lines.append("| No completed results found | - | - | - | - | - | - |")
    lines.append("")
    return "\n".join(lines)


def build_table2_comparison_markdown(summaries: Iterable[Dict[str, object]]) -> str:
    lines = [
        "# Skill-SP Table 2 Comparison",
        "",
        "Paper reference: Skill Self-Play, Table 2 (ZebraLogic avg@8).",
        f"Source: {TABLE2_REFERENCE_URL}",
        "",
        "The primary metric is full-grid exact accuracy. Cell accuracy is diagnostic; the RL reward-style score is not a Table 2 metric.",
        "",
    ]
    table = build_paper_markdown_table(
        [*TABLE2_QWEN3_4B_REFERENCE, *list(summaries)],
        title="Table 2-aligned results",
    )
    lines.extend(table.splitlines()[2:])
    return "\n".join(lines)


def build_detail_markdown_table(
    summaries: Iterable[Dict[str, object]],
    *,
    title: str = "ZebraLogic Accuracy Detail",
    model_name: Optional[str] = None,
) -> str:
    lines = [f"# {title}", ""]
    if model_name is not None:
        lines.extend([f"Model: `{model_name}`", ""])
    lines.extend(
        [
            "| Model | Size | Complexity | Search Space | #Puzzles | Grid Acc. | Cell Acc. | Parsed Rate |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    count = 0
    for summary in summaries:
        size_breakdown = summary.get("size_breakdown")
        if not isinstance(size_breakdown, dict):
            continue
        for size in sorted(size_breakdown, key=_size_sort_key):
            metrics = size_breakdown.get(size)
            if not isinstance(metrics, dict):
                continue
            search_space = metrics.get("search_space", search_space_for_size(size))
            search_space_text = f"{int(search_space):,}" if search_space is not None else "-"
            lines.append(
                f"| `{summary.get('model', '-')}` | {size} | "
                f"{metrics.get('complexity_bucket', complexity_bucket_for_size(size))} | "
                f"{search_space_text} | {int(metrics.get('count', 0) or 0)} | "
                f"{_format_percent(metrics.get('grid_accuracy', metrics.get('puzzle_accuracy')))} | "
                f"{_format_percent(metrics.get('cell_accuracy'))} | "
                f"{_format_percent(metrics.get('parsed_rate'))} |"
            )
            count += 1
    if count == 0:
        lines.append("| No completed results found | - | - | - | - | - | - | - |")
    lines.append("")
    return "\n".join(lines)


def write_markdown_table(model_name: str, output_path: Optional[str] = None, *, detail: bool = False) -> str:
    summary = load_model_summary(model_name)
    summaries = [summary] if summary is not None else []
    if output_path is None:
        filename = "zebra_accuracy_detail.md" if detail else "zebra_accuracy.md"
        output_path = os.path.join(get_eval_dir(model_name), filename)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        if detail:
            f.write(build_detail_markdown_table(summaries, model_name=model_name))
        else:
            f.write(build_paper_markdown_table(summaries, model_name=model_name))
    return output_path


def write_all_models_markdown_table(output_path: Optional[str] = None, *, detail: bool = False) -> str:
    if output_path is None:
        filename = "zebra_accuracy_detail_summary.md" if detail else "zebra_accuracy_summary.md"
        output_path = os.path.join(get_eval_root(), filename)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        if detail:
            f.write(build_detail_markdown_table(load_all_model_summaries(), title="ZebraLogic Accuracy Detail Summary"))
        else:
            f.write(build_paper_markdown_table(load_all_model_summaries(), title="ZebraLogic Accuracy Summary"))
    return output_path


def write_table2_comparison(output_path: Optional[str] = None) -> str:
    if output_path is None:
        output_path = os.path.join(get_eval_root(), "zebra_table2_comparison.md")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(build_table2_comparison_markdown(load_all_model_summaries()))
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--all_models", action="store_true")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--paper_table2", action="store_true")
    args = parser.parse_args()

    if args.paper_table2:
        if not args.all_models:
            raise RuntimeError("--paper_table2 requires --all_models.")
        output_path = write_table2_comparison(args.output_path)
    elif args.all_models:
        output_path = write_all_models_markdown_table(args.output_path, detail=args.detail)
    else:
        if not args.model_name:
            raise RuntimeError("--model_name is required unless --all_models is set.")
        output_path = write_markdown_table(args.model_name, args.output_path, detail=args.detail)
    print(f"ZebraLogic accuracy markdown table written to {output_path}")


if __name__ == "__main__":
    main()
