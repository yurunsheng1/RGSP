"""Build a small capability-balanced replay set for Solver CAGrad."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple


Record = Dict[str, object]
DEFAULT_COLD_START_SIZE = 256


def _load_json_list(path: str) -> List[Record]:
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Retention replay pool must be a JSON list: {path}")
    return [dict(item) for item in payload if isinstance(item, Mapping)]


def _record_key(record: Mapping[str, object]) -> str:
    system = _normalize_prompt_text(record.get("system"))
    user = _normalize_prompt_text(record.get("user"))
    return f"{system}\n\n{user}".strip()


def _normalize_prompt_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()


def _user_key(record: Mapping[str, object]) -> str:
    return _normalize_prompt_text(record.get("user"))


def _normalized_answer(value: object) -> str:
    if isinstance(value, str):
        text = value.strip()
        try:
            value = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            return text
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _tool_name(answer: object) -> str:
    if isinstance(answer, str):
        try:
            answer = json.loads(answer)
        except (TypeError, json.JSONDecodeError):
            return "unknown"
    if isinstance(answer, list) and answer:
        answer = answer[0]
    if isinstance(answer, Mapping):
        return str(answer.get("name") or answer.get("tool") or "unknown")
    return "unknown"


def capability_group(record: Mapping[str, object]) -> str:
    """Prefer acquired skill identities, then base tool capabilities."""

    skill_id = str(record.get("skill_id") or record.get("selected_skill_id") or "").strip()
    if skill_id:
        return f"skill:{skill_id}"
    capability = str(record.get("capability") or record.get("capability_id") or "").strip()
    if capability:
        return f"capability:{capability}"
    level = str(record.get("level") or "base").strip().lower()
    return f"tool:{level}:{_tool_name(record.get('answer'))}"


def _prepare(records: Iterable[Mapping[str, object]], source: str) -> List[Record]:
    prepared: List[Record] = []
    seen = set()
    for record in records:
        key = _record_key(record)
        if not key or key in seen or "answer" not in record:
            continue
        seen.add(key)
        item = {
            "system": str(record.get("system") or ""),
            "user": str(record.get("user") or ""),
            "answer": _normalized_answer(record.get("answer")),
            "retention_response": str(record.get("retention_response") or ""),
            "retention_source": source,
            "retention_group": capability_group(record),
            "cagrad_objective": "stable",
        }
        for metadata_key in (
            "capability",
            "retention_response",
            "retention_response_token_length",
            "retention_bucket",
            "retention_prompt_style",
            "retention_anchor_index",
            "retention_grid_size",
            "retention_house_count",
            "retention_attribute_count",
        ):
            if record.get(metadata_key) not in (None, ""):
                item[metadata_key] = record[metadata_key]
        skill_id = str(record.get("skill_id") or record.get("selected_skill_id") or "").strip()
        if skill_id:
            item["skill_id"] = skill_id
        prepared.append(item)
    return prepared


def round_robin_capabilities(
    records: Sequence[Record],
    *,
    size: int,
    seed: int,
) -> List[Record]:
    if size <= 0:
        raise ValueError("Retention size must be positive")
    groups: Dict[str, List[Record]] = defaultdict(list)
    for record in records:
        groups[str(record["retention_group"])].append(dict(record))
    if not groups:
        raise RuntimeError("No valid capability records are available for retention")

    rng = random.Random(seed)
    for values in groups.values():
        rng.shuffle(values)
    group_ids = sorted(groups)
    rng.shuffle(group_ids)
    cursors = Counter()
    selected: List[Record] = []
    selected_keys = set()
    while len(selected) < min(size, len(records)):
        progressed = False
        for group_id in group_ids:
            values = groups[group_id]
            cursor = cursors[group_id]
            while cursor < len(values):
                item = values[cursor]
                cursor += 1
                key = _record_key(item)
                if key in selected_keys:
                    continue
                selected_keys.add(key)
                selected.append(item)
                progressed = True
                break
            cursors[group_id] = cursor
            if len(selected) >= size:
                break
        if not progressed:
            break
    return selected


def select_reserved_retention(
    cold_start_records: Sequence[Record],
    replay_records: Sequence[Record],
    train_records: Sequence[Record],
    *,
    size: int,
    seed: int,
) -> List[Record]:
    """Reserve every synthetic anchor before allocating replay capacity.

    The synthetic bank is a fixed capability contract, not a fallback pool.
    Historical replay and optional train records may only use capacity above
    that contract. Source priority for the residual capacity is replay, then
    train, with capability balancing inside the combined residual pool.
    """

    required = len(cold_start_records)
    if required <= 0:
        raise RuntimeError("The synthetic retention anchor bank is empty")
    if size < required:
        raise ValueError(
            f"Retention size {size} cannot preserve all {required} synthetic anchors"
        )

    reserved = round_robin_capabilities(cold_start_records, size=required, seed=seed)
    if len(reserved) != required:
        raise RuntimeError(
            f"Only {len(reserved)}/{required} unique synthetic anchors are available"
        )

    remaining_capacity = size - required
    if remaining_capacity <= 0:
        return reserved

    seen = {_record_key(record) for record in reserved}
    residual_candidates: List[Record] = []
    for record in list(replay_records) + list(train_records):
        key = _record_key(record)
        if not key or key in seen:
            continue
        seen.add(key)
        residual_candidates.append(dict(record))
    if not residual_candidates:
        return reserved
    residual = round_robin_capabilities(
        residual_candidates,
        size=remaining_capacity,
        seed=seed + 1,
    )
    return reserved + residual


def build_cold_start_records(size: int = DEFAULT_COLD_START_SIZE) -> List[Record]:
    """Create deterministic, benchmark-independent interface anchors."""

    if size <= 0:
        return []
    cities = ("Aster", "Briar", "Cobalt", "Dune", "Elm", "Fjord", "Grove", "Harbor")
    themes = ("amber", "blue", "coral", "dusk", "emerald", "frost", "gold", "haze")
    families = (
        "protocol_compliance",
        "reference_grounding",
        "representation_fidelity",
    )
    actions = ("archive", "attach", "index", "publish", "register", "route", "synchronize", "verify")
    entities = ("artifact", "bundle", "capsule", "document", "packet", "record", "signal", "ticket")

    def signature(tool_name: str, fields: Sequence[Tuple[str, str, bool]]) -> str:
        parameters = ", ".join(
            f"{name}{'' if required else '?'}: {value_type}"
            for name, value_type, required in fields
        )
        return f"{tool_name}({parameters})"

    def rendered(value: object) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    records: List[Record] = []
    for index in range(size):
        family = families[index % len(families)]
        variant = index // len(families)
        city = cities[index % len(cities)]
        theme = themes[(index * 3) % len(themes)]
        suffix = f"{variant:02d}_{index:03d}"
        rng = random.Random(104729 + index * 1009)
        action = rng.choice(actions)
        entity = rng.choice(entities)
        tool = f"retention_{action}_{entity}_{suffix}"
        distractor_action = rng.choice([candidate for candidate in actions if candidate != action])
        distractor = f"retention_{distractor_action}_{entity}_{suffix}"
        system_prefix = (
            "You are a tool-calling assistant. Make exactly one tool call. "
            "Follow the declared interface exactly, copy grounded values without invention, "
            "and preserve every declared representation.\n\nAvailable Tools:\n"
        )
        if family == "protocol_compliance":
            field_catalog = [
                ("record_id", "string", f"RID-{index:04d}"),
                ("region", "string", city),
                ("priority", "integer", 1 + index % 7),
                ("active", "boolean", index % 2 == 0),
                ("labels", "string[]", [f"{theme}-{index}", f"{city.lower()}-{index}"]),
                ("settings", "object", {"theme": theme, "limits": {"retries": 1 + index % 4}}),
            ]
            rng.shuffle(field_catalog)
            parameter_count = rng.randint(1, 5)
            chosen = field_catalog[:parameter_count]
            required_count = rng.randint(1, parameter_count)
            fields = [
                (name, value_type, position < required_count)
                for position, (name, value_type, _) in enumerate(chosen)
            ]
            parameters = {}
            omitted = []
            for position, (name, _, value) in enumerate(chosen):
                required = position < required_count
                if required or rng.choice((True, False)):
                    parameters[name] = value
                else:
                    omitted.append(name)
            supplied = ", ".join(f"{name}={rendered(value)}" for name, value in parameters.items())
            omission_note = (
                f" No value was supplied for optional fields {', '.join(omitted)}."
                if omitted
                else ""
            )
            schema_notes = [
                f"{name} must be a native {value_type}."
                for name, value_type, _ in fields
                if value_type in {"object", "string[]"}
            ]
            system = system_prefix + (
                f"1. {signature(tool, fields)} - {action.title()} one {entity}.\n"
                f"2. {distractor}(record_id: string) - {distractor_action.title()} one {entity}. "
                "Required fields must be present; optional fields must be omitted when unsupplied. "
                + " ".join(schema_notes)
            )
            user = (
                f"{action.title()} this {entity} exactly once using {supplied}."
                f"{omission_note} Do not use the {distractor_action} operation."
            )
            answer = {"name": tool, "parameters": parameters}
        elif family == "reference_grounding":
            parameter_names = [
                "asset_key",
                "channel_code",
                "owner_alias",
                "revision_tag",
                "session_token",
                "target_ref",
            ]
            rng.shuffle(parameter_names)
            chosen_names = parameter_names[: rng.randint(2, 4)]
            fields = [(name, "string", True) for name in chosen_names]
            parameters = {}
            evidence = ["**Dialogue Records History**"]
            sources = ("user", "observation", "variable")
            for position, name in enumerate(chosen_names):
                source = rng.choice(sources)
                distractor_value = f"OLD-{name.upper()}-{index:03d}-{position}"
                if source == "variable":
                    value = f"{name}Ref{index}_{position}"
                    evidence.append(
                        f"<user>Use variable identifier {value} for {name}; "
                        f"ignore backup identifier {distractor_value}.</user>"
                    )
                elif source == "observation":
                    value = f"OBS-{name.upper()}-{index:03d}-{position}"
                    evidence.append(f"<obs>{name}={value}; stale_{name}={distractor_value}</obs>")
                else:
                    value = f"USR-{name.upper()}-{index:03d}-{position}"
                    evidence.append(
                        f"<user>The current {name} is {value}, not {distractor_value}.</user>"
                    )
                parameters[name] = value
            evidence.append(
                f"<user>{action.title()} the {entity} exactly once using the current references.</user>"
            )
            system = system_prefix + (
                f"1. {signature(tool, fields)} - {action.title()} one {entity}.\n"
                f"2. {distractor}(target_ref: string) - {distractor_action.title()} one {entity}. "
                "Resolve each parameter from the latest named user value, observation, or variable "
                "identifier; never substitute a stale distractor."
            )
            user = "\n".join(evidence)
            answer = {"name": tool, "parameters": parameters}
        else:
            representations = (
                ("string", "string", f"{theme}-{index}"),
                ("integer", "integer", 1000 + index),
                ("number", "number", index + 0.375),
                ("boolean", "boolean", index % 2 == 0),
                ("array", "string[]", [f"{theme}-{index}", f"{city}-{index}"]),
                ("object", "object", {"theme": theme, "enabled": index % 2 == 0, "rank": 1 + index % 5}),
                ("serialized_string", "string", rendered({"theme": theme, "enabled": index % 2 == 0})),
            )
            primary = representations[variant % len(representations)]
            remaining = [item for item in representations if item[0] != primary[0]]
            rng.shuffle(remaining)
            chosen = [primary] + remaining[: rng.randint(0, 3)]
            rng.shuffle(chosen)
            fields = []
            parameters = {}
            supplied = []
            for position, (kind, value_type, value) in enumerate(chosen):
                name = f"{kind}_value_{position}"
                fields.append((name, value_type, True))
                parameters[name] = value
                supplied.append(f"{name} ({kind}) = {rendered(value)}")
            serialized_names = [name for name in parameters if name.startswith("serialized_string_")]
            representation_note = (
                f" {', '.join(serialized_names)} must remain a JSON string, not a native object."
                if serialized_names
                else ""
            )
            system = system_prefix + (
                f"1. {signature(tool, fields)} - Store one typed {entity}.\n"
                f"2. {distractor}(payload: string) - Store an untyped alternative. "
                "Preserve native JSON strings, integers, numbers, booleans, arrays, and objects exactly."
                f"{representation_note}"
            )
            user = (
                f"Store this typed {entity} with "
                + "; ".join(supplied)
                + ". Keep every value in its declared representation and call exactly one tool."
            )
            answer = {"name": tool, "parameters": parameters}
        records.append(
            {
                "system": system,
                "user": user,
                "answer": answer,
                "capability": family,
            }
        )
    return records


def benchmark_prompt_keys(
    *,
    api_bank_eval_data_dir: str,
    bfcl_repo_dir: str = "",
) -> Tuple[Set[str], Set[str], Dict[str, int]]:
    """Load held-out prompts that retention must never contain."""

    from tool_call.api_bank import load_api_bank_records
    from tool_call.bfcl import DEFAULT_BFCL_CATEGORIES, load_bfcl_records

    records: List[Record] = []
    counts: Dict[str, int] = {}
    if api_bank_eval_data_dir:
        api_records = load_api_bank_records(data_dir=api_bank_eval_data_dir)
        records.extend(api_records)
        counts["api_bank"] = len(api_records)
    for category in DEFAULT_BFCL_CATEGORIES:
        bfcl_records = load_bfcl_records(category, repo_dir=bfcl_repo_dir or None)
        records.extend(bfcl_records)
        counts[f"bfcl_{category}"] = len(bfcl_records)
    return (
        {_record_key(record) for record in records if _record_key(record)},
        {_user_key(record) for record in records if _user_key(record)},
        counts,
    )


def exclude_benchmark_overlaps(
    records: Sequence[Record],
    *,
    forbidden_prompt_keys: Set[str],
    forbidden_user_keys: Set[str],
) -> Tuple[List[Record], Dict[str, int]]:
    kept: List[Record] = []
    full_overlap = 0
    user_overlap = 0
    for record in records:
        if _record_key(record) in forbidden_prompt_keys:
            full_overlap += 1
            continue
        if _user_key(record) in forbidden_user_keys:
            user_overlap += 1
            continue
        kept.append(dict(record))
    return kept, {
        "full_prompt_overlap": full_overlap,
        "user_only_overlap": user_overlap,
        "total_excluded": full_overlap + user_overlap,
    }


def build_retention_set(
    *,
    api_bank_train_data_dir: str,
    api_bank_eval_data_dir: str,
    bfcl_repo_dir: str,
    replay_pool: str,
    output_path: str,
    report_path: str,
    size: int,
    seed: int,
) -> Dict[str, object]:
    from tool_call.api_bank import load_api_bank_records

    train_records: List[Record] = []
    if api_bank_train_data_dir:
        train_records = _prepare(
            load_api_bank_records(data_dir=api_bank_train_data_dir),
            "api_bank_train",
        )
    replay_records = _prepare(_load_json_list(replay_pool), "acquired_replay")
    cold_start_records = _prepare(
        build_cold_start_records(DEFAULT_COLD_START_SIZE),
        "synthetic_cold_start",
    )
    forbidden_prompts, forbidden_users, benchmark_counts = benchmark_prompt_keys(
        api_bank_eval_data_dir=api_bank_eval_data_dir,
        bfcl_repo_dir=bfcl_repo_dir,
    )
    # Evaluation records are never candidates, even if train and evaluation
    # paths are misconfigured. Synthetic anchors are filtered and validated
    # independently because their complete quota is mandatory; replay and
    # train records can only occupy capacity left above that quota.
    cold_candidates, cold_overlap_counts = exclude_benchmark_overlaps(
        cold_start_records,
        forbidden_prompt_keys=forbidden_prompts,
        forbidden_user_keys=forbidden_users,
    )
    residual_candidates, residual_overlap_counts = exclude_benchmark_overlaps(
        replay_records + train_records,
        forbidden_prompt_keys=forbidden_prompts,
        forbidden_user_keys=forbidden_users,
    )
    overlap_counts = {
        key: int(cold_overlap_counts[key]) + int(residual_overlap_counts[key])
        for key in cold_overlap_counts
    }
    if len(cold_candidates) != DEFAULT_COLD_START_SIZE:
        raise RuntimeError(
            "Synthetic retention anchors overlap held-out benchmarks or are incomplete: "
            f"{len(cold_candidates)}/{DEFAULT_COLD_START_SIZE} remain"
        )
    replay_candidate_keys = {_record_key(record) for record in replay_records}
    filtered_replay = [
        record for record in residual_candidates if _record_key(record) in replay_candidate_keys
    ]
    filtered_train = [
        record for record in residual_candidates if _record_key(record) not in replay_candidate_keys
    ]
    selected = select_reserved_retention(
        cold_candidates,
        filtered_replay,
        filtered_train,
        size=size,
        seed=seed,
    )
    selected_without_overlap, selected_overlap_counts = exclude_benchmark_overlaps(
        selected,
        forbidden_prompt_keys=forbidden_prompts,
        forbidden_user_keys=forbidden_users,
    )
    if len(selected_without_overlap) != len(selected) or selected_overlap_counts["total_excluded"]:
        raise RuntimeError("Retention leakage guard failed after selection")
    if len(selected) < size:
        raise RuntimeError(
            f"Only {len(selected)}/{size} benchmark-disjoint retention records are available"
        )

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    group_counts = Counter(str(item["retention_group"]) for item in selected)
    source_counts = Counter(str(item["retention_source"]) for item in selected)
    report = {
        "mode": "capability_retention",
        "size": len(selected),
        "requested_size": int(size),
        "seed": int(seed),
        "api_bank_train_candidates": len(train_records),
        "replay_candidates": len(replay_records),
        "cold_start_candidates": len(cold_start_records),
        "candidate_count": len(cold_candidates) + len(residual_candidates),
        "synthetic_required_count": DEFAULT_COLD_START_SIZE,
        "synthetic_reserved_count": source_counts.get("synthetic_cold_start", 0),
        "replay_capacity": max(0, int(size) - DEFAULT_COLD_START_SIZE),
        "benchmark_counts": benchmark_counts,
        "benchmark_prompt_count": len(forbidden_prompts),
        "benchmark_user_count": len(forbidden_users),
        "excluded_benchmark_overlap": overlap_counts,
        "selected_benchmark_overlap": 0,
        "capability_group_count": len(group_counts),
        "capability_counts": dict(sorted(group_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "output_path": str(output),
    }
    report_file = Path(report_path).expanduser().resolve()
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"RETENTION_SAMPLE_COUNT={len(selected)}")
    print(f"RETENTION_CAPABILITY_COUNT={len(group_counts)}")
    print(f"RETENTION_REPLAY_COUNT={source_counts.get('acquired_replay', 0)}")
    print(f"RETENTION_API_BANK_TRAIN_COUNT={source_counts.get('api_bank_train', 0)}")
    print(f"RETENTION_COLD_START_COUNT={source_counts.get('synthetic_cold_start', 0)}")
    print("RETENTION_BENCHMARK_OVERLAP=0")
    print(f"RETENTION_DATASET={output}")
    print(f"RETENTION_REPORT={report_file}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a capability-balanced Solver retention set.")
    parser.add_argument(
        "--api-bank-train-data-dir",
        default=os.getenv("API_BANK_TRAIN_DATA_DIR", ""),
        help="Optional API-Bank train split; held-out prompts are always excluded.",
    )
    parser.add_argument("--api-bank-eval-data-dir", required=True)
    parser.add_argument(
        "--bfcl-repo-dir",
        default=os.getenv("BFCL_REPO_DIR", ""),
    )
    parser.add_argument("--replay-pool", default="")
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_retention_set(
        api_bank_train_data_dir=args.api_bank_train_data_dir,
        api_bank_eval_data_dir=args.api_bank_eval_data_dir,
        bfcl_repo_dir=args.bfcl_repo_dir,
        replay_pool=args.replay_pool,
        output_path=args.output_path,
        report_path=args.report_path,
        size=args.size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
