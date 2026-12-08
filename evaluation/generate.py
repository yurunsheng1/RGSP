import argparse
import os
import sys
from collections import defaultdict

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import vllm
from transformers import AutoTokenizer

import evaluation.datasets_loader as datasets_loader
from utils.vllm_utils import gemma4_vllm_compat_kwargs, llm_context_kwargs, shutdown_vllm_model, trust_remote_code_enabled, vllm_tensor_parallel_kwargs
from safe_json import write_json
from tool_call.grading import parse_tool_calls


STORAGE_PATH = os.getenv("STORAGE_PATH")


def _dataset_names(dataset_arg: str):
    return [item.strip() for item in dataset_arg.split(",") if item.strip()]


def _handler_num_samples(handler, requested_num_samples: int) -> int:
    if hasattr(handler, "generation_num_samples"):
        return int(handler.generation_num_samples(requested_num_samples))
    return requested_num_samples


def _handler_temperature(handler, requested_temperature: float) -> float:
    if hasattr(handler, "generation_temperature"):
        return float(handler.generation_temperature(requested_temperature))
    return requested_temperature


def _handler_parse_response(handler, response: str):
    if hasattr(handler, "parse_response"):
        return handler.parse_response(response)
    return parse_tool_calls(response)


def _run_dataset(args, tokenizer, model, dataset_name: str, handler, records):
    chats = handler.build_chats(records)
    num_samples = _handler_num_samples(handler, args.num_samples)
    temperature = _handler_temperature(handler, args.temperature)
    sample_params = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=temperature,
        top_p=1.0,
        top_k=40,
        stop_token_ids=[tokenizer.eos_token_id],
        n=num_samples,
    )

    if tokenizer.chat_template:
        prompts = [
            tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, add_special_tokens=True)
            for chat in chats
        ]
    else:
        prompts = ["\n".join(f"{message['role']}: {message['content']}" for message in chat) for chat in chats]

    responses = model.generate(prompts, sampling_params=sample_params, use_tqdm=True)
    results = []
    total_correct = 0
    total_samples = 0
    level_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    per_record_scores = []
    for record, response in zip(records, responses):
        response_texts = [output.text for output in response.outputs]
        sample_records = [record] * len(response_texts)
        sample_scores, sample_average = handler.get_score(response_texts, sample_records)
        total_correct += int(sum(sample_scores))
        total_samples += len(sample_scores)
        level = str(record.get("level") or "unknown")
        level_stats[level]["correct"] += int(sum(sample_scores))
        level_stats[level]["total"] += len(sample_scores)
        per_record_scores.append(sample_average)
        results.append(
            {
                "level": record.get("level"),
                "id": record.get("id"),
                "system": record["system"],
                "user": record["user"],
                "answer": record["answer"],
                "response": response_texts[0] if response_texts else "",
                "responses": response_texts,
                "tool_calls": [_handler_parse_response(handler, text) for text in response_texts],
                "sample_scores": sample_scores,
                "score": sample_average,
            }
        )

    average_score = sum(per_record_scores) / len(per_record_scores) if per_record_scores else 0.0
    level_accuracy = {
        level: round(stats["correct"] / stats["total"] * 100, 2) if stats["total"] else 0.0
        for level, stats in sorted(level_stats.items())
    }
    print(f"Average score: {average_score}")
    results.append(
        {
            "average_score": average_score,
            "metric": f"avg@{num_samples}",
            "level_accuracy": level_accuracy,
        }
    )
    eval_dir = f"{STORAGE_PATH}/evaluation/{args.model.replace('/', '_')}"
    os.makedirs(eval_dir, exist_ok=True)
    write_json(f"{eval_dir}/results_{dataset_name}.json", results, indent=2, ensure_ascii=False)
    write_json(
        f"{eval_dir}/accuracy_{dataset_name}.json",
        {
            "model": args.model,
            "dataset": dataset_name,
            "accuracy": round(average_score * 100, 2),
            "correct": total_correct,
            "total": total_samples,
            "metric": f"avg@{num_samples}",
            "num_samples": num_samples,
            "temperature": temperature,
            "level_accuracy": level_accuracy,
            "level_stats": dict(level_stats),
            "source": "native",
        },
        indent=2,
        ensure_ascii=False,
        trailing_newline=True,
    )


def main(args):
    if not STORAGE_PATH:
        raise RuntimeError("STORAGE_PATH must be set before running evaluation.")

    dataset_names = _dataset_names(args.dataset)
    if not dataset_names:
        raise RuntimeError("--dataset must include at least one dataset name.")

    print(args.model, ",".join(dataset_names))
    dataset_payloads = []
    for dataset_name in dataset_names:
        handler = datasets_loader.get_dataset_handler(dataset_name, args.name)
        records = handler.load_data()
        dataset_payloads.append((dataset_name, handler, records))
        print(f"Loaded evaluation dataset: {dataset_name} ({len(records)} records)")

    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        gpu_memory_utilization=float(os.getenv("SKILL_SP_VLLM_GPU_MEMORY_UTILIZATION", "0.85")),
        seed=args.seed,
        trust_remote_code=trust_remote_code,
        **vllm_tensor_parallel_kwargs(),
        **llm_context_kwargs(require_enable_env=True),
        **gemma4_vllm_compat_kwargs(args.model),
    )

    for dataset_name, handler, records in dataset_payloads:
        print(f"Running evaluation dataset: {dataset_name}")
        _run_dataset(args, tokenizer, model, dataset_name, handler, records)
    shutdown_vllm_model(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--dataset", type=str, default="api_bank")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(os.getenv("SKILL_SP_BENCHMARK_MAX_TOKENS", os.getenv("SKILL_SP_EVALUATE_MAX_TOKENS", "4096"))),
        help="Maximum generated tokens per evaluation sample.",
    )
    parser.add_argument("--num_samples", type=int, default=8, help="Number of sampled outputs per evaluation sample.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature for evaluation.")
    parser.add_argument("--seed", type=int, default=0, help="vLLM generation seed for sampled evaluation.")
    args = parser.parse_args()
    main(args)
