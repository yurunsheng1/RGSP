from utils.vllm_utils import gemma4_vllm_compat_kwargs, solver_stop_token_ids
#!/usr/bin/env python
import argparse
import json
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import vllm
from transformers import AutoTokenizer

from utils.vllm_utils import llm_context_kwargs, trust_remote_code_enabled
from logical_reasoning.contracts import check_zebra_sample_contract
from logical_reasoning.grading import summarize_zebra_predictions
from logical_reasoning.parsing import normalize_zebra_sample
from logical_reasoning.prompts import default_solver_system_prompt, ensure_solver_prompt_schema


def _percentile(sorted_values, quantile: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return float(sorted_values[lower]) * (1.0 - fraction) + float(sorted_values[upper]) * fraction


def _length_summary(lengths):
    if not lengths:
        return {
            "count": 0,
            "mean": 0.0,
            "min": 0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0,
        }
    ordered = sorted(int(length) for length in lengths)
    return {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 3),
        "min": ordered[0],
        "p50": round(_percentile(ordered, 0.50), 3),
        "p90": round(_percentile(ordered, 0.90), 3),
        "p95": round(_percentile(ordered, 0.95), 3),
        "p99": round(_percentile(ordered, 0.99), 3),
        "max": ordered[-1],
    }


def _output_length_fields(lengths):
    return {
        f"output_token_length_{key}": value
        for key, value in _length_summary(lengths).items()
    }


def _completion_token_length(tokenizer, output) -> int:
    token_ids = getattr(output, "token_ids", None)
    if token_ids is not None:
        try:
            return len(token_ids)
        except TypeError:
            pass
    return len(tokenizer.encode(str(getattr(output, "text", "") or ""), add_special_tokens=False))


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate generated ZebraLogic samples using vLLM.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(os.getenv("LOGICAL_SKILL_SP_EVALUATE_MAX_TOKENS", os.getenv("SKILL_SP_EVALUATE_MAX_TOKENS", "8192"))),
    )
    parser.add_argument("--suffix", type=str, default="0")
    parser.add_argument("--save_name", type=str, required=True)
    return parser.parse_args()


def _empty_stats(total_samples: int = 0):
    return {
        "score": 0.0,
        "score_mean": 0.0,
        "score_std": 0.0,
        "cell_accuracy": 0.0,
        "full_puzzle_rate": 0.0,
        "parsed_rate": 0.0,
        "total_samples": total_samples,
        "sample_scores": [],
        "sample_cell_accuracies": [],
        "sample_full_puzzle_scores": [],
        "parsed_predictions": [],
        "majority_solution": "",
        "majority_count": 0,
        "majority_score": 0.0,
        "unique_majority": False,
        "consistency": False,
        "results": [],
        "output_token_lengths": [],
        **_output_length_fields([]),
    }


def main(args):
    storage_path = os.getenv("STORAGE_PATH", "/tmp")
    input_file = f"{storage_path}/generated_question/{args.save_name}_{args.suffix}.json"
    output_file = f"{storage_path}/generated_question/{args.save_name}_{args.suffix}_results.json"
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    candidates = []
    skipped = []
    for item in data:
        sample = normalize_zebra_sample(item)
        metadata = {
            key: value
            for key, value in item.items()
            if str(key).startswith("skill_")
            or str(key).startswith("source_skill_")
            or str(key).startswith("logical_repair_")
            or str(key).startswith("logical_generation_")
            or str(key) == "logical_blueprint_signature"
        }
        if sample is None or item.get("score") != 0:
            skipped.append(
                {
                    **item,
                    **_empty_stats(),
                    "format_valid": 0.0,
                    "schema_valid": 0.0,
                    "uniqueness_valid": 0.0,
                    "constraints_valid": 0.0,
                    "puzzle_unique": 0.0,
                    "contract_valid": 0.0,
                    "contract_errors": ["invalid_generated_sample"],
                    **metadata,
                }
            )
            continue
        contract = check_zebra_sample_contract(sample)
        if float(contract.get("contract_valid", 0.0) or 0.0) >= 1.0:
            candidates.append(({**sample, **metadata}, contract, metadata))
        else:
            skipped.append({**sample, **_empty_stats(), **contract, **metadata})

    if not candidates:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(skipped, f, indent=2, ensure_ascii=False)
        return

    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        gpu_memory_utilization=0.85,
        seed=int(args.suffix) if str(args.suffix).isdigit() else 0,
        trust_remote_code=trust_remote_code,
        **llm_context_kwargs(require_enable_env=True),
        **gemma4_vllm_compat_kwargs(args.model),
    )
    sampling_params = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=1.0,
        top_p=1.0,
        top_k=40,
        stop_token_ids=solver_stop_token_ids(tokenizer),
        n=args.num_samples,
    )
    chats = [
        [
            {"role": "system", "content": default_solver_system_prompt()},
            {"role": "user", "content": ensure_solver_prompt_schema(str(sample["prompt"]), sample["solution"])},
        ]
        for sample, _, _ in candidates
    ]
    if tokenizer.chat_template:
        prompts = [
            tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, add_special_tokens=True)
            for chat in chats
        ]
    else:
        prompts = ["\n".join(f"{message['role']}: {message['content']}" for message in chat) for chat in chats]
    responses = model.generate(prompts, sampling_params=sampling_params, use_tqdm=True)

    results = list(skipped)
    all_output_token_lengths = []
    for response, (sample, contract, metadata) in zip(responses, candidates):
        raw_outputs = [output.text for output in response.outputs]
        output_token_lengths = [
            _completion_token_length(tokenizer, output)
            for output in response.outputs
        ]
        all_output_token_lengths.extend(output_token_lengths)
        stats = summarize_zebra_predictions(raw_outputs, sample)
        results.append(
            {
                **sample,
                **vars(stats),
                "results": raw_outputs,
                "output_token_lengths": output_token_lengths,
                **_output_length_fields(output_token_lengths),
                **contract,
                **metadata,
            }
        )

    print(f"[{args.suffix}] Processed {len(results)} logical samples. Saving results to: {output_file}")
    print(
        "LOGICAL_OUTPUT_TOKEN_LENGTH_SUMMARY="
        + json.dumps(_length_summary(all_output_token_lengths), ensure_ascii=False, sort_keys=True)
    )
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    os.remove(input_file)


if __name__ == "__main__":
    main(parse_args())
