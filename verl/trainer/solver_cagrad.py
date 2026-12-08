"""Driver-side batch construction for Solver plasticity--stability training."""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Sequence

import numpy as np
import torch

from ..protocol import DataProto
from ..utils.seqlen_balancing import get_seqlen_balanced_partitions


PLASTIC_OBJECTIVE = "plastic"
STABLE_OBJECTIVE = "stable"


def _parse_json_value(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        try:
            return json.loads(text)
        except (TypeError, json.JSONDecodeError):
            return text
    return value


def format_retention_target(value: Any, *, target_format: str = "tool_call") -> str:
    """Serialize a verified answer into the selected Solver response format."""

    value = _parse_json_value(value)
    if target_format == "logical":
        from logical_reasoning.parsing import normalize_zebra_sample

        sample = normalize_zebra_sample(value)
        if sample is None:
            raise ValueError("Logical retention target is not a valid ZebraLogic sample")
        return json.dumps(
            {"reasoning": "", "solution": sample["solution"]},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    if target_format != "tool_call":
        raise ValueError(f"Unsupported retention target format: {target_format!r}")

    if isinstance(value, str) and value.startswith("<tool_call>"):
        return value

    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)

    if isinstance(value, list):
        payload = "\n".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for item in value
        )
    elif isinstance(value, dict):
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    else:
        payload = str(value).strip()
    return f"<tool_call>{payload}</tool_call>"


def build_teacher_forced_retention_batch(
    tokenizer,
    batch_dict: Dict[str, Any],
    *,
    max_response_length: int,
    rollout_n: int,
    target_format: str = "tool_call",
) -> DataProto:
    """Turn retention prompts and gold calls into a rollout-compatible batch."""

    prompt_ids = batch_dict["input_ids"]
    prompt_attention_mask = batch_dict["attention_mask"]
    prompt_position_ids = batch_dict["position_ids"]
    ground_truths = batch_dict["ground_truth"]
    retention_responses = batch_dict.get("retention_response")
    batch_size = int(prompt_ids.shape[0])
    pad_token_id = int(tokenizer.pad_token_id)
    eos_token_id = tokenizer.eos_token_id

    responses = torch.full(
        (batch_size, max_response_length),
        pad_token_id,
        dtype=prompt_ids.dtype,
        device=prompt_ids.device,
    )
    response_mask = torch.zeros(
        (batch_size, max_response_length),
        dtype=prompt_attention_mask.dtype,
        device=prompt_attention_mask.device,
    )
    for index, ground_truth in enumerate(ground_truths):
        retention_response = (
            retention_responses[index]
            if retention_responses is not None
            else None
        )
        if retention_response not in (None, ""):
            target = str(retention_response).strip()
            if target_format == "logical":
                from logical_reasoning.grading import score_zebra_response

                score = score_zebra_response(target, ground_truth)
                if float(score.get("full_puzzle", 0.0)) < 1.0:
                    raise ValueError(
                        "Logical retention_response must be a verified exact trajectory"
                    )
        else:
            target = format_retention_target(ground_truth, target_format=target_format)
        target_ids = list(tokenizer.encode(target, add_special_tokens=False))
        if eos_token_id is not None and (not target_ids or target_ids[-1] != eos_token_id):
            target_ids.append(int(eos_token_id))
        if len(target_ids) > max_response_length:
            raise ValueError(
                "Retention target exceeds max_response_length: "
                f"tokens={len(target_ids)}, limit={max_response_length}."
            )
        length = len(target_ids)
        if length:
            responses[index, :length] = torch.tensor(
                target_ids, dtype=prompt_ids.dtype, device=prompt_ids.device
            )
            response_mask[index, :length] = 1

    input_ids = torch.cat((prompt_ids, responses), dim=-1)
    attention_mask = torch.cat((prompt_attention_mask, response_mask), dim=-1)
    delta = torch.arange(
        1,
        max_response_length + 1,
        dtype=prompt_position_ids.dtype,
        device=prompt_position_ids.device,
    ).view(1, -1)
    delta = delta.expand(batch_size, -1)
    if prompt_position_ids.dim() == 3:
        delta = delta.view(batch_size, 1, -1).expand(batch_size, 3, -1)
    response_position_ids = prompt_position_ids[..., -1:] + delta
    position_ids = torch.cat((prompt_position_ids, response_position_ids), dim=-1)

    batch = DataProto.from_dict(
        tensors={
            "prompts": prompt_ids,
            "responses": responses,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": position_ids,
            "token_level_scores": torch.zeros(
                (batch_size, max_response_length), dtype=torch.float32, device=prompt_ids.device
            ),
        },
        non_tensors={
            "uid": np.array([str(uuid.uuid4()) for _ in range(batch_size)], dtype=object),
            "cagrad_objective": np.full(batch_size, STABLE_OBJECTIVE, dtype=object),
        },
    )
    return batch.repeat(repeat_times=rollout_n, interleave=True)


def canonicalize_objective_batch(batch: DataProto, objective: str) -> DataProto:
    """Keep the common tensor schema and attach an explicit objective label."""

    required = (
        "prompts",
        "responses",
        "input_ids",
        "attention_mask",
        "response_mask",
        "position_ids",
        "token_level_scores",
    )
    missing = [key for key in required if key not in batch.batch]
    if missing:
        raise ValueError(f"CAGrad batch is missing tensor keys: {missing}")
    if "uid" not in batch.non_tensor_batch:
        raise ValueError("CAGrad batch is missing rollout uid values")
    batch.batch = batch.batch.select(*required)
    batch.non_tensor_batch = {
        "uid": np.asarray(batch.non_tensor_batch["uid"], dtype=object),
        "cagrad_objective": np.full(len(batch), objective, dtype=object),
    }
    batch.check_consistency()
    return batch


def cagrad_balanced_indices(
    sequence_lengths: Sequence[int],
    objectives: Sequence[object],
    *,
    world_size: int,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Give every actor rank equal plastic and stable trajectory counts."""

    labels = [str(value) for value in objectives]
    objective_indices = {
        PLASTIC_OBJECTIVE: [i for i, value in enumerate(labels) if value == PLASTIC_OBJECTIVE],
        STABLE_OBJECTIVE: [i for i, value in enumerate(labels) if value == STABLE_OBJECTIVE],
    }
    if any(not values for values in objective_indices.values()):
        raise ValueError("CAGrad requires both plastic and stable trajectories in every update")

    mapped_partitions: Dict[str, list[list[int]]] = {}
    for objective, indices in objective_indices.items():
        if len(indices) % world_size:
            raise ValueError(
                f"{objective} trajectory count {len(indices)} must be divisible by world size {world_size}"
            )
        local_lengths = [int(sequence_lengths[index]) for index in indices]
        partitions = get_seqlen_balanced_partitions(local_lengths, k_partitions=world_size, equal_size=True)
        mapped_partitions[objective] = [[indices[index] for index in part] for part in partitions]

    ordered = []
    for rank in range(world_size):
        ordered.extend(mapped_partitions[PLASTIC_OBJECTIVE][rank])
        ordered.extend(mapped_partitions[STABLE_OBJECTIVE][rank])

    total = len(labels)
    stable_count = len(objective_indices[STABLE_OBJECTIVE])
    return torch.tensor(ordered, dtype=torch.long), {
        "cagrad/plastic_trajectory_count": float(len(objective_indices[PLASTIC_OBJECTIVE])),
        "cagrad/stable_trajectory_count": float(stable_count),
        "cagrad/stable_trajectory_fraction": float(stable_count) / float(total),
    }
