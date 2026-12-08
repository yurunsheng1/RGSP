import argparse
import json
import os
from typing import Dict, Iterable, List, Optional


API_BANK_DATASET = "api_bank"
API_BANK_LEVELS = ["Level1", "Level2", "Level3"]
BFCL_DATASETS = [
    "bfcl_simple_python",
    "bfcl_simple_java",
    "bfcl_simple_javascript",
    "bfcl_multiple",
    "bfcl_live_simple",
    "bfcl_live_multiple",
]
PREFERRED_DATASETS = [API_BANK_DATASET, *BFCL_DATASETS]


def _is_supported_summary(item: Dict[str, object]) -> bool:
    if str(item.get("dataset", "")) not in PREFERRED_DATASETS:
        return False
    source = item.get("source")
    return source in {"native", "raw", "api_bank", None}


def sanitize_model_name(model_name: str) -> str:
    return model_name.replace("/", "_")


def get_eval_dir(model_name: str) -> str:
    storage_path = os.getenv("STORAGE_PATH")
    if not storage_path:
        raise RuntimeError("STORAGE_PATH is not set.")
    return os.path.join(storage_path, "evaluation", sanitize_model_name(model_name))


def get_eval_root() -> str:
    storage_path = os.getenv("STORAGE_PATH")
    if not storage_path:
        raise RuntimeError("STORAGE_PATH is not set.")
    return os.path.join(storage_path, "evaluation")


def get_summary_path(model_name: str, dataset: str) -> str:
    return os.path.join(get_eval_dir(model_name), f"accuracy_{dataset}.json")


def write_accuracy_summary(
    model_name: str,
    dataset: str,
    accuracy: float,
    correct: Optional[int] = None,
    total: Optional[int] = None,
    source: Optional[str] = None,
) -> str:
    eval_dir = get_eval_dir(model_name)
    os.makedirs(eval_dir, exist_ok=True)
    payload = {
        "model": model_name,
        "dataset": dataset,
        "accuracy": round(float(accuracy), 2),
    }
    if correct is not None:
        payload["correct"] = int(correct)
    if total is not None:
        payload["total"] = int(total)
    if source:
        payload["source"] = source

    output_path = get_summary_path(model_name, dataset)
    tmp_path = f"{output_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, output_path)
    return output_path


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _raw_summary_from_result_file(path: str) -> Optional[Dict[str, object]]:
    if not os.path.exists(path):
        return None
    results = _load_json(path)
    if not isinstance(results, list) or len(results) <= 1:
        return None
    scored_items = [item for item in results[:-1] if isinstance(item, dict) and "score" in item]
    if not scored_items:
        return None

    final_summary = results[-1] if isinstance(results[-1], dict) else {}
    level_accuracy = final_summary.get("level_accuracy")
    if not isinstance(level_accuracy, dict):
        level_accuracy = {}
        levels = sorted({str(item.get("level") or "unknown") for item in scored_items})
        for level in levels:
            level_items = [item for item in scored_items if str(item.get("level") or "unknown") == level]
            if level_items:
                level_accuracy[level] = round(
                    sum(float(item["score"]) for item in level_items) / len(level_items) * 100,
                    2,
                )

    return {
        "accuracy": round(sum(float(item["score"]) for item in scored_items) / len(scored_items) * 100, 2),
        "level_accuracy": level_accuracy,
    }


def _sort_rows(rows: Iterable[Dict[str, object]]) -> List[Dict[str, object]]:
    def sort_key(item: Dict[str, object]):
        dataset = str(item["dataset"])
        if dataset in PREFERRED_DATASETS:
            return (PREFERRED_DATASETS.index(dataset), dataset)
        return (len(PREFERRED_DATASETS), dataset)

    return sorted(rows, key=sort_key)


def load_accuracy_summaries(model_name: str, eval_dir: Optional[str] = None) -> List[Dict[str, object]]:
    if eval_dir is None:
        eval_dir = get_eval_dir(model_name)
    rows: Dict[str, Dict[str, object]] = {}

    if os.path.isdir(eval_dir):
        for filename in os.listdir(eval_dir):
            if not filename.startswith("accuracy_") or not filename.endswith(".json"):
                continue
            item = _load_json(os.path.join(eval_dir, filename))
            if not _is_supported_summary(item):
                continue
            dataset = str(item["dataset"])
            rows[dataset] = item

    for dataset in PREFERRED_DATASETS:
        if dataset in rows:
            continue
        raw_summary = _raw_summary_from_result_file(os.path.join(eval_dir, f"results_{dataset}.json"))
        if raw_summary is not None:
            rows[dataset] = {
                "model": model_name,
                "dataset": dataset,
                **raw_summary,
                "source": "raw",
            }

    return _sort_rows(rows.values())


def load_raw_accuracy_summaries(model_name: str, eval_dir: Optional[str] = None) -> List[Dict[str, object]]:
    if eval_dir is None:
        eval_dir = get_eval_dir(model_name)
    rows: Dict[str, Dict[str, object]] = {}

    for dataset in PREFERRED_DATASETS:
        raw_summary = _raw_summary_from_result_file(os.path.join(eval_dir, f"results_{dataset}.json"))
        if raw_summary is not None:
            rows[dataset] = {
                "model": model_name,
                "dataset": dataset,
                **raw_summary,
                "source": "raw",
            }

    if os.path.isdir(eval_dir):
        for filename in os.listdir(eval_dir):
            if not filename.startswith("accuracy_") or not filename.endswith(".json"):
                continue
            item = _load_json(os.path.join(eval_dir, filename))
            if item.get("source") != "native" or not _is_supported_summary(item):
                continue
            dataset = str(item["dataset"])
            if dataset not in rows:
                rows[dataset] = item

    return _sort_rows(rows.values())


def _format_accuracy(value: object) -> str:
    return f"{float(value):.2f}%"


def _format_optional_accuracy(value: Optional[object]) -> str:
    if value is None:
        return "-"
    return _format_accuracy(value)


def _level_accuracy(row: Dict[str, object], level: str) -> Optional[object]:
    level_accuracy = row.get("level_accuracy")
    if isinstance(level_accuracy, dict) and level in level_accuracy:
        return level_accuracy[level]
    return None


def _rows_by_dataset(rows: Iterable[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    return {str(row["dataset"]): row for row in rows}


def _api_bank_level_values(rows: Iterable[Dict[str, object]]) -> List[float]:
    api_bank = _rows_by_dataset(rows).get(API_BANK_DATASET)
    if not api_bank:
        return []
    values = [_level_accuracy(api_bank, level) for level in API_BANK_LEVELS]
    return [float(value) for value in values if value is not None]


def _bfcl_values(rows: Iterable[Dict[str, object]]) -> List[float]:
    by_dataset = _rows_by_dataset(rows)
    values = []
    for dataset in BFCL_DATASETS:
        row = by_dataset.get(dataset)
        if row is not None and row.get("accuracy") is not None:
            values.append(float(row["accuracy"]))
    return values


def _mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _bfcl_average(rows: Iterable[Dict[str, object]]) -> Optional[float]:
    return _mean(_bfcl_values(rows))


def _all_subset_average(rows: Iterable[Dict[str, object]]) -> Optional[float]:
    row_list = list(rows)
    return _mean(_api_bank_level_values(row_list) + _bfcl_values(row_list))


def build_markdown_table(model_name: str, rows: Iterable[Dict[str, object]], title: str = "Evaluation Accuracy") -> str:
    row_list = list(rows)
    lines = [
        f"# {title}",
        "",
        f"Model: `{model_name}`",
        "",
        "| Dataset | Accuracy | " + " | ".join(API_BANK_LEVELS) + " |",
        "|---|---:|" + "|".join(["---:"] * len(API_BANK_LEVELS)) + "|",
    ]
    for row in row_list:
        level_values = [_format_optional_accuracy(_level_accuracy(row, level)) for level in API_BANK_LEVELS]
        lines.append(
            f"| {row['dataset']} | {_format_accuracy(row['accuracy'])} | "
            + " | ".join(level_values)
            + " |"
        )
    if row_list:
        lines.append(
            "| BFCL Average | "
            + _format_optional_accuracy(_bfcl_average(row_list))
            + " | "
            + " | ".join(["-"] * len(API_BANK_LEVELS))
            + " |"
        )
        lines.append(
            "| All Subsets Average | "
            + _format_optional_accuracy(_all_subset_average(row_list))
            + " | "
            + " | ".join(["-"] * len(API_BANK_LEVELS))
            + " |"
        )
    else:
        lines.append("| No completed results found | - | " + " | ".join(["-"] * len(API_BANK_LEVELS)) + " |")
    lines.append("")
    return "\n".join(lines)


def write_markdown_table(model_name: str, output_path: Optional[str] = None, raw: bool = False) -> str:
    rows = load_raw_accuracy_summaries(model_name) if raw else load_accuracy_summaries(model_name)
    if output_path is None:
        filename = "raw_accuracy.md" if raw else "accuracy.md"
        output_path = os.path.join(get_eval_dir(model_name), filename)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    title = "Raw Evaluation Accuracy" if raw else "Evaluation Accuracy"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(build_markdown_table(model_name, rows, title=title))
    return output_path


def _display_model_name(eval_dir_name: str, rows: List[Dict[str, object]]) -> str:
    for row in rows:
        model = row.get("model")
        if model:
            return str(model)
    return eval_dir_name


def load_all_model_summaries(raw: bool = False) -> List[Dict[str, object]]:
    eval_root = get_eval_root()
    if not os.path.isdir(eval_root):
        return []

    model_rows = []
    for eval_dir_name in sorted(os.listdir(eval_root)):
        eval_dir = os.path.join(eval_root, eval_dir_name)
        if not os.path.isdir(eval_dir):
            continue
        rows = (
            load_raw_accuracy_summaries(eval_dir_name, eval_dir=eval_dir)
            if raw
            else load_accuracy_summaries(eval_dir_name, eval_dir=eval_dir)
        )
        if not rows:
            continue
        scores = {str(row["dataset"]): row["accuracy"] for row in rows}
        level_scores = {}
        for row in rows:
            if row.get("dataset") != API_BANK_DATASET:
                continue
            level_accuracy = row.get("level_accuracy")
            if isinstance(level_accuracy, dict):
                level_scores.update(level_accuracy)
        model_rows.append(
            {
                "model": _display_model_name(eval_dir_name, rows),
                "scores": scores,
                "level_scores": level_scores,
                "bfcl_average": _bfcl_average(rows),
                "all_subset_average": _all_subset_average(rows),
            }
        )
    return model_rows


def build_all_models_markdown_table(
    model_rows: Iterable[Dict[str, object]], title: str = "Evaluation Accuracy Summary"
) -> str:
    lines = [
        f"# {title}",
        "",
        "| Model | All Subsets Average | BFCL Average | "
        + " | ".join(PREFERRED_DATASETS)
        + " | "
        + " | ".join(API_BANK_LEVELS)
        + " |",
        "|---|---:|---:|"
        + "|".join(["---:"] * len(PREFERRED_DATASETS))
        + "|"
        + "|".join(["---:"] * len(API_BANK_LEVELS))
        + "|",
    ]
    row_count = 0
    for row in model_rows:
        scores = row["scores"]
        values = []
        for dataset in PREFERRED_DATASETS:
            if dataset in scores:
                values.append(_format_accuracy(scores[dataset]))
            else:
                values.append("-")
        level_scores = row.get("level_scores", {})
        if not isinstance(level_scores, dict):
            level_scores = {}
        level_values = [_format_optional_accuracy(level_scores.get(level)) for level in API_BANK_LEVELS]
        lines.append(
            f"| `{row['model']}` | {_format_optional_accuracy(row.get('all_subset_average'))} | "
            f"{_format_optional_accuracy(row.get('bfcl_average'))} | "
            + " | ".join(values + level_values)
            + " |"
        )
        row_count += 1
    if row_count == 0:
        lines.append(
            "| No completed results found | - | - | "
            + " | ".join(["-"] * (len(PREFERRED_DATASETS) + len(API_BANK_LEVELS)))
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def write_all_models_markdown_table(output_path: Optional[str] = None, raw: bool = False) -> str:
    if output_path is None:
        filename = "raw_accuracy_summary.md" if raw else "accuracy_summary.md"
        output_path = os.path.join(get_eval_root(), filename)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    title = "Raw Evaluation Accuracy Summary" if raw else "Evaluation Accuracy Summary"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(build_all_models_markdown_table(load_all_model_summaries(raw=raw), title=title))
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--all_models", action="store_true")
    parser.add_argument("--raw", action="store_true", help="Build tables from raw results_*.json scores.")
    args = parser.parse_args()

    if args.all_models:
        output_path = write_all_models_markdown_table(args.output_path, raw=args.raw)
    else:
        if not args.model_name:
            raise RuntimeError("--model_name is required unless --all_models is set.")
        output_path = write_markdown_table(args.model_name, args.output_path, raw=args.raw)
    print(f"Accuracy markdown table written to {output_path}")


if __name__ == "__main__":
    main()
