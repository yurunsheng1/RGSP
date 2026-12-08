import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import requests

from tool_call.contracts import check_task_sample_contract
from tool_call.parsing import inspect_task_sample_format, parse_task_sample


STORAGE_PATH = os.getenv("STORAGE_PATH", "/tmp")
SERVICE_HOST = os.getenv("VLLM_SERVICE_HOST", "127.0.0.1")
SERVICE_PORT_BASE = int(os.getenv("VLLM_SERVICE_PORT_BASE", "6000"))
os.environ["NO_PROXY"] = "0.0.0.0,127.0.0.1"


def _jaccard_similarity(lhs: str, rhs: str) -> float:
    lhs_tokens = set(lhs.lower().split())
    rhs_tokens = set(rhs.lower().split())
    if not lhs_tokens and not rhs_tokens:
        return 1.0
    if not lhs_tokens or not rhs_tokens:
        return 0.0
    return len(lhs_tokens & rhs_tokens) / len(lhs_tokens | rhs_tokens)


def _cluster_labels(texts: List[str], threshold: float = 0.5) -> List[int]:
    labels: List[int] = []
    exemplars: List[str] = []
    for text in texts:
        assigned = None
        for label, exemplar in enumerate(exemplars):
            if _jaccard_similarity(text, exemplar) >= threshold:
                assigned = label
                break
        if assigned is None:
            assigned = len(exemplars)
            exemplars.append(text)
        labels.append(assigned)
    return labels


def _repetition_penalties(samples: List[Dict[str, object]]) -> List[float]:
    penalties = [0.0 for _ in samples]
    valid_indices = [i for i, item in enumerate(samples) if item.get("system") and item.get("user")]
    valid_texts = [
        f"{samples[i].get('system', '')}\n{samples[i].get('user', '')}"
        for i in valid_indices
    ]
    if not valid_texts:
        return penalties
    if len(valid_texts) == 1:
        penalties[valid_indices[0]] = 1.0 / max(1, len(samples))
        return penalties

    labels = _cluster_labels(valid_texts, threshold=0.5)
    cluster_size = Counter(labels)
    batch_size = max(1, len(samples))
    for index, label in zip(valid_indices, labels):
        penalties[index] = cluster_size[label] / batch_size
    return penalties


def _temp_filename(prefix: str = "tool_questioner", suffix: str = ".json") -> str:
    temp_dir = os.path.join(STORAGE_PATH, "temp_results")
    os.makedirs(temp_dir, exist_ok=True)
    return os.path.join(temp_dir, f"{prefix}_{int(time.time() * 1000)}_{random.randint(0, 99999)}{suffix}")


def _split_list(items: List[object], n: int = 4) -> List[List[object]]:
    k, m = divmod(len(items), n)
    return [items[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n)]


def _solver_ports() -> List[int]:
    explicit = os.getenv("SKILL_SP_VLLM_SERVICE_PORTS", "").strip()
    if explicit:
        ports = [int(port) for port in explicit.replace(",", " ").split()]
    else:
        count = int(os.getenv("SKILL_SP_VLLM_SERVICE_COUNT", "4"))
        ports = [SERVICE_PORT_BASE + index for index in range(count)]
    if not ports or len(set(ports)) != len(ports):
        raise ValueError("Solver service ports must be nonempty and unique")
    return ports


def _fetch(port: int, filename: str) -> bool:
    response = requests.get(f"http://{SERVICE_HOST}:{port}/hello?name={filename}")
    response.raise_for_status()
    return True


def _solver_evaluate(samples: List[Dict[str, object]]) -> List[Dict[str, object]]:
    if not samples:
        return []

    ports = _solver_ports()
    shards = _split_list(samples, len(ports))
    filenames = [_temp_filename(prefix=f"tool_questioner_{i}") for i in range(len(ports))]
    for filename, shard in zip(filenames, shards):
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(shard, f, indent=2, ensure_ascii=False)

    with ThreadPoolExecutor(max_workers=len(ports)) as executor:
        futures = [executor.submit(_fetch, port, filename) for port, filename in zip(ports, filenames)]
        for future in as_completed(futures):
            future.result()

    results = []
    for filename in filenames:
        result_path = filename.replace(".json", "_results.json")
        with open(result_path, "r", encoding="utf-8") as f:
            results.extend(json.load(f))
        os.remove(result_path)
    return results


def _empty_solver_result() -> Dict[str, object]:
    return {
        "majority_answer": "",
        "p_hat": 0.0,
        "consistency": False,
        "valid_answer_count": 0,
        "answer_counts": {},
        "total_samples": 0,
        "results": [],
        "parsed_predictions": [],
    }


def _parse_outputs(predicts: List[str]) -> List[Dict[str, object]]:
    samples = []
    for predict in predicts:
        sample = parse_task_sample(predict)
        if sample is None:
            samples.append({"system": "", "user": "", "answer": ""})
        else:
            samples.append(sample)
    return samples


def _dense_reward_enabled() -> bool:
    return os.getenv("SKILL_SP_QUESTIONER_DENSE_REWARD", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _paper_protocol_enabled() -> bool:
    return os.getenv("SKILL_SP_PAPER_PROTOCOL", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _frontier_reward(p_hat: float) -> float:
    uncertainty = min(p_hat, 1.0 - p_hat)
    if _paper_protocol_enabled():
        return 2.0 * uncertainty
    return uncertainty


def _format_metrics(raw_output: str) -> Dict[str, float]:
    return inspect_task_sample_format(raw_output)


def _invalid_score(penalty: float, format_metrics: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    format_metrics = format_metrics or _format_metrics("")
    overall = -1.0
    if _dense_reward_enabled():
        overall += 0.8 * float(format_metrics["format_progress"])
    return {
        "overall": overall,
        "format": 0.0,
        "accuracy": 0.0,
        "uncertainty": 0.0,
        "frontier_reward": 0.0,
        "repetition": penalty,
        "p_hat": 0.0,
        "tool_call_format": 0.0,
        "answer_tool_defined": 0.0,
        "answer_evidence": 0.0,
        "final_request": 0.0,
        "sample_contract": 0.0,
        "contract_valid": 0.0,
        "contract_pass": 0.0,
        "solver_evaluated": 0.0,
        **format_metrics,
    }


def _invalid_contract() -> Dict[str, object]:
    return {
        "format_valid": 0.0,
        "tool_call_format": 0.0,
        "answer_tool_defined": 0.0,
        "answer_evidence": 0.0,
        "final_request": 0.0,
        "sample_contract": 0.0,
        "contract_valid": 0.0,
        "contract_errors": ["invalid_sample_format"],
    }


def _contract_checks(samples: List[Dict[str, object]]) -> List[Dict[str, object]]:
    contracts = []
    for sample in samples:
        has_format = bool(sample.get("system") and sample.get("user") and sample.get("answer"))
        if not has_format:
            contracts.append(_invalid_contract())
            continue

        contract = check_task_sample_contract(sample)
        contract["format_valid"] = 1.0
        contracts.append(contract)
    return contracts


def _solver_evaluate_contract_valid_samples(
    samples: List[Dict[str, object]],
    contracts: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    solver_results = [_empty_solver_result() for _ in samples]
    valid_indices = [
        index
        for index, contract in enumerate(contracts)
        if float(contract.get("format_valid", 0.0)) >= 1.0
        and float(contract.get("contract_valid", 0.0)) >= 1.0
    ]
    valid_samples = [samples[index] for index in valid_indices]
    for index, result in zip(valid_indices, _solver_evaluate(valid_samples)):
        solver_results[index] = result
    return solver_results


def _diagnostics_enabled() -> bool:
    return os.getenv("SKILL_SP_QUESTIONER_DIAGNOSTICS", "0") == "1"


def _diagnostics_path() -> str:
    return os.getenv(
        "SKILL_SP_QUESTIONER_DIAGNOSTICS_PATH",
        os.path.join(STORAGE_PATH, "temp_results", "questioner_reward_diagnostics.jsonl"),
    )


def _include_raw_solver_outputs(result: Dict[str, object]) -> bool:
    mode = os.getenv("SKILL_SP_QUESTIONER_DIAGNOSTICS_RAW_SOLVER", "failures").strip().lower()
    if mode in {"0", "false", "no", "none", "off"}:
        return False
    if mode in {"1", "true", "yes", "all", "on"}:
        return True
    return (
        int(result.get("valid_answer_count", 0) or 0) == 0
        or float(result.get("p_hat", 0.0) or 0.0) == 0.0
        or not bool(result.get("consistency", False))
    )


def _maybe_write_diagnostics(
    samples: List[Dict[str, object]],
    solver_results: List[Dict[str, object]],
    contracts: List[Dict[str, object]],
    scores: List[Dict[str, float]],
    raw_outputs: Optional[List[str]] = None,
) -> None:
    if not _diagnostics_enabled():
        return

    path = _diagnostics_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for index, (sample, result, contract, score) in enumerate(zip(samples, solver_results, contracts, scores)):
            record = {
                "generated_sample_answer": sample.get("answer", ""),
                "solver_majority_answer": result.get("majority_answer", ""),
                "p_hat": result.get("p_hat", 0.0),
                "consistency": result.get("consistency", False),
                "valid_answer_count": result.get("valid_answer_count", 0),
                "answer_counts": result.get("answer_counts", {}),
                "contract_errors": contract.get("contract_errors", []),
                "solver_evaluated": score.get("solver_evaluated", 0.0),
                "score": score,
            }
            if raw_outputs is not None and index < len(raw_outputs):
                record["raw_questioner_output"] = raw_outputs[index]
            if _include_raw_solver_outputs(result):
                record["raw_solver_outputs"] = result.get("results", [])
                record["solver_parsed_predictions"] = result.get("parsed_predictions", [])
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")


def score_questioner_samples(
    samples: List[Dict[str, object]],
    solver_results: List[Dict[str, object]],
    penalties: List[float],
    *,
    contracts: Optional[List[Dict[str, object]]] = None,
    require_consistency_for_overall: bool = False,
    raw_outputs: Optional[List[str]] = None,
) -> List[Dict[str, float]]:
    scores = []
    contracts = contracts or _contract_checks(samples)
    raw_outputs = raw_outputs or ["" for _ in samples]
    for sample, result, penalty, contract, raw_output in zip(
        samples,
        solver_results,
        penalties,
        contracts,
        raw_outputs,
    ):
        format_metrics = _format_metrics(raw_output)
        has_format = float(contract.get("format_valid", 0.0)) >= 1.0
        if not has_format:
            scores.append(_invalid_score(penalty, format_metrics))
            continue

        p_hat = float(result.get("p_hat", 0.0))
        consistency = 1.0 if result.get("consistency", False) else 0.0
        uncertainty = min(p_hat, 1.0 - p_hat)
        frontier_reward = _frontier_reward(p_hat)
        contract_valid = float(contract["contract_valid"])
        solver_evaluated = 1.0 if contract_valid >= 1.0 else 0.0
        if contract_valid < 1.0:
            if _dense_reward_enabled():
                overall = max(0.0, 0.2 * float(contract["sample_contract"]) - 0.05 * penalty)
            else:
                overall = 0.0
        elif require_consistency_for_overall:
            overall = max(0.0, frontier_reward * consistency - penalty)
        else:
            overall = max(0.0, frontier_reward - penalty)
        if contract_valid >= 1.0 and _dense_reward_enabled():
            overall += 0.25
        scores.append(
            {
                "overall": overall,
                "format": 1.0,
                "accuracy": consistency,
                "uncertainty": uncertainty,
                "frontier_reward": frontier_reward,
                "repetition": penalty,
                "p_hat": p_hat,
                "tool_call_format": float(contract["tool_call_format"]),
                "answer_tool_defined": float(contract["answer_tool_defined"]),
                "answer_evidence": float(contract["answer_evidence"]),
                "final_request": float(contract["final_request"]),
                "sample_contract": float(contract["sample_contract"]),
                "contract_valid": contract_valid,
                "contract_pass": contract_valid,
                "solver_evaluated": solver_evaluated,
                **format_metrics,
            }
        )

    _maybe_write_diagnostics(samples, solver_results, contracts, scores, raw_outputs=raw_outputs)
    return scores


def compute_score(
    predicts: List[str],
    ground_truths: List[object],
    format_weight: float = 0.0,
    file_path: str = "",
) -> List[Dict[str, float]]:
    samples = _parse_outputs(predicts)
    contracts = _contract_checks(samples)
    solver_results = _solver_evaluate_contract_valid_samples(samples, contracts)
    penalties = _repetition_penalties(samples)
    return score_questioner_samples(samples, solver_results, penalties, contracts=contracts, raw_outputs=predicts)
