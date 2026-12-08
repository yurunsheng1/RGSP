import hashlib
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import requests

from logical_reasoning.compiler import compile_questioner_output
from logical_reasoning.contracts import check_questioner_sample_contract
from logical_reasoning.parsing import parse_zebra_sample


STORAGE_PATH = os.getenv("STORAGE_PATH", "/tmp")
SERVICE_HOST = os.getenv("VLLM_SERVICE_HOST", "127.0.0.1")
SERVICE_PORT_BASE = int(os.getenv("VLLM_SERVICE_PORT_BASE", "6000"))
os.environ["NO_PROXY"] = "0.0.0.0,127.0.0.1"


def _solver_ports() -> List[int]:
    explicit = os.getenv("SKILL_SP_VLLM_SERVICE_PORTS", "").strip()
    if explicit:
        return [int(port) for port in explicit.replace(",", " ").split()]
    count = max(1, int(os.getenv("SKILL_SP_VLLM_SERVICE_COUNT", "4")))
    return [SERVICE_PORT_BASE + index for index in range(count)]


def _split_list(items: List[object], count: int) -> List[List[object]]:
    count = max(1, count)
    quotient, remainder = divmod(len(items), count)
    return [
        items[index * quotient + min(index, remainder) : (index + 1) * quotient + min(index + 1, remainder)]
        for index in range(count)
    ]


def _temp_filename(index: int) -> str:
    directory = os.path.join(STORAGE_PATH, "temp_results")
    os.makedirs(directory, exist_ok=True)
    return os.path.join(
        directory,
        f"logical_questioner_{index}_{int(time.time() * 1000)}_{random.randint(0, 99999)}.json",
    )


def _fetch(port: int, filename: str) -> None:
    response = requests.get(f"http://{SERVICE_HOST}:{port}/hello?name={filename}")
    response.raise_for_status()


def _solver_evaluate(samples: List[Dict[str, object]]) -> List[Dict[str, object]]:
    if not samples:
        return []
    ports = _solver_ports()
    shards = _split_list(samples, len(ports))
    filenames = [_temp_filename(index) for index in range(len(ports))]
    for filename, shard in zip(filenames, shards):
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(shard, f, indent=2, ensure_ascii=False)

    with ThreadPoolExecutor(max_workers=len(ports)) as executor:
        futures = [
            executor.submit(_fetch, port, filename)
            for port, filename in zip(ports, filenames)
        ]
        for future in as_completed(futures):
            future.result()

    results = []
    for filename in filenames:
        result_path = filename.replace(".json", "_results.json")
        with open(result_path, "r", encoding="utf-8") as f:
            results.extend(json.load(f))
        os.remove(result_path)
    return results


def _compile_seed(predict: str, *, index: int, file_path: str = "") -> int:
    payload = f"{file_path}|{index}|{predict}"
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8], 16)


def _repetition_penalties(signatures: List[str]) -> List[float]:
    counts = Counter(signature for signature in signatures if signature)
    penalty_cap = max(0.0, float(os.getenv("LOGICAL_SKILL_SP_REPETITION_PENALTY_CAP", "0.2")))
    return [
        penalty_cap if signature and counts.get(signature, 0) > 1 else 0.0
        for signature in signatures
    ]


def _empty_solver_result() -> Dict[str, object]:
    return {
        "score_mean": 0.0,
        "score_std": 0.0,
        "cell_accuracy": 0.0,
        "full_puzzle_rate": 0.0,
        "parsed_rate": 0.0,
        "total_samples": 0,
    }


def compute_score(
    predicts: List[str],
    ground_truths: List[object],
    format_weight: float = 0.0,
    file_path: str = "",
) -> List[Dict[str, float]]:
    samples = []
    contracts = []
    generation_metadata = []
    skill_mode = os.getenv("LOGICAL_SKILL_SP_ENABLED", "0") == "1"
    library_path = os.getenv("LOGICAL_SKILL_SP_LIBRARY_PATH") or None
    package_root = os.getenv("LOGICAL_SKILL_SP_PACKAGE_LIBRARY_PATH") or None
    for index, predict in enumerate(predicts):
        if skill_mode:
            sample, metadata = compile_questioner_output(
                predict,
                library_path=library_path,
                package_root=package_root,
                seed=_compile_seed(predict, index=index, file_path=file_path),
            )
        else:
            sample = parse_zebra_sample(predict)
            contract = check_questioner_sample_contract(sample)
            valid = sample is not None and float(contract.get("contract_valid", 0.0) or 0.0) >= 1.0
            signature = (
                hashlib.sha256(str(sample.get("prompt") or "").encode("utf-8")).hexdigest()
                if sample is not None
                else ""
            )
            metadata = {
                "logical_generation_mode": "explore_sample" if sample is not None else "invalid",
                "logical_generation_reason": "" if valid else ",".join(contract.get("contract_errors", [])),
                "logical_blueprint_signature": signature,
            }
        if sample is None:
            sample = {"task_family": "zebra_grid", "prompt": "", "solution": {}, "size": ""}
        samples.append(sample)
        contracts.append(check_questioner_sample_contract(sample))
        generation_metadata.append(metadata)

    valid_indices = [
        index
        for index, contract in enumerate(contracts)
        if float(contract.get("contract_valid", 0.0) or 0.0) >= 1.0
    ]
    solver_results = [_empty_solver_result() for _ in samples]
    valid_results = _solver_evaluate([samples[index] for index in valid_indices])
    for index, result in zip(valid_indices, valid_results):
        solver_results[index] = result

    penalties = _repetition_penalties(
        [str(metadata.get("logical_blueprint_signature") or "") for metadata in generation_metadata]
    )
    reward_mode = os.getenv(
        "LOGICAL_SKILL_SP_QUESTIONER_REWARD_MODE",
        os.getenv("SKILL_SP_LOGICAL_QUESTIONER_REWARD_MODE", "boundary"),
    ).strip().lower()
    validity_bonus_weight = max(0.0, float(os.getenv("LOGICAL_SKILL_SP_VALIDITY_BONUS", "0.2")))
    difficulty_weight = max(0.0, float(os.getenv("LOGICAL_SKILL_SP_DIFFICULTY_WEIGHT", "0.8")))
    legacy_reward_scale = min(
        1.0,
        max(0.0, float(os.getenv("LOGICAL_SKILL_SP_LEGACY_OUTPUT_REWARD_SCALE", "0.1"))),
    )
    scores = []
    for contract, result, penalty, metadata in zip(
        contracts,
        solver_results,
        penalties,
        generation_metadata,
    ):
        generation_mode = str(metadata.get("logical_generation_mode") or "invalid")
        blueprint_valid = 1.0 if generation_mode == "blueprint" else 0.0
        legacy_compatible = 1.0 if generation_mode == "legacy_sample" else 0.0
        explore_valid = 1.0 if generation_mode == "explore_sample" else 0.0
        compile_valid = float(contract.get("contract_valid", 0.0) or 0.0)
        format_valid = 1.0 if blueprint_valid or explore_valid else 0.5 if legacy_compatible else 0.0
        contract_valid = float(contract.get("contract_valid", 0.0) or 0.0)
        score_mean = float(result.get("score_mean", 0.0) or 0.0)
        boundary_difficulty = 2.0 * min(score_mean, 1.0 - score_mean)
        inverse_difficulty = 1.0 - score_mean
        difficulty = inverse_difficulty if reward_mode == "inverse" else boundary_difficulty
        if generation_mode == "invalid":
            overall = -1.0
        elif contract_valid < 1.0:
            overall = 0.0
        else:
            overall = max(
                0.0,
                min(1.0, validity_bonus_weight + difficulty_weight * difficulty - penalty),
            )
            if legacy_compatible:
                overall *= legacy_reward_scale
        scores.append(
            {
                "overall": overall,
                "format": format_valid,
                "blueprint_valid": blueprint_valid,
                "legacy_compatible": legacy_compatible,
                "explore_valid": explore_valid,
                "compile_valid": compile_valid,
                "schema_valid": float(contract.get("schema_valid", 0.0) or 0.0),
                "uniqueness_valid": float(contract.get("uniqueness_valid", 0.0) or 0.0),
                "constraints_valid": float(contract.get("constraints_valid", 0.0) or 0.0),
                "puzzle_unique": float(contract.get("puzzle_unique", 0.0) or 0.0),
                "contract_valid": contract_valid,
                "solver_evaluated": 1.0 if int(result.get("total_samples", 0) or 0) > 0 else 0.0,
                "score_mean": score_mean,
                "score_std": float(result.get("score_std", 0.0) or 0.0),
                "cell_accuracy": float(result.get("cell_accuracy", 0.0) or 0.0),
                "full_puzzle_rate": float(result.get("full_puzzle_rate", 0.0) or 0.0),
                "parsed_rate": float(result.get("parsed_rate", 0.0) or 0.0),
                "difficulty": difficulty,
                "boundary_difficulty": boundary_difficulty,
                "inverse_difficulty": inverse_difficulty,
                "repetition": penalty,
                "validity_bonus": validity_bonus_weight if contract_valid >= 1.0 else 0.0,
            }
        )
    return scores
