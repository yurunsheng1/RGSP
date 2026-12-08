from utils.vllm_utils import gemma4_vllm_compat_kwargs, solver_stop_token_ids
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import vllm
from transformers import AutoTokenizer

from utils.vllm_utils import llm_context_kwargs, trust_remote_code_enabled
from logical_reasoning.benchmark import load_zebra_samples
from logical_reasoning.grading import score_zebra_response
from logical_reasoning.parsing import parse_zebra_response
from logical_reasoning.prompts import default_solver_system_prompt, ensure_solver_prompt_schema
from evaluation.zebra_accuracy_table import summarize_result_records


STORAGE_PATH = os.getenv("STORAGE_PATH")


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def generate_with_journal(model, prompts, sampling_params, journal_path):
    """Observe completed requests without changing scheduling or sampling."""
    restored = {}
    resume_path = os.getenv("SKILL_SP_ZEBRA_RESUME_JOURNAL")
    if resume_path:
        with open(resume_path, encoding="utf-8") as previous:
            for line in previous:
                record = json.loads(line)
                index = int(record.get("sample_index", record["request_id"]))
                assert index not in restored and 0 <= index < len(prompts)
                assert record["prompt"] == prompts[index], "Journal prompt mismatch"
                outputs = sorted(record["outputs"], key=lambda x: x["index"])
                assert [x['index'] for x in outputs] == list(range(sampling_params.n))
                restored[index] = SimpleNamespace(outputs=[SimpleNamespace(**x) for x in outputs])
        print(f"JOURNAL_RECOVERY reused={len(restored)} pending={len(prompts)-len(restored)}", flush=True)
    pending = [i for i in range(len(prompts)) if i not in restored]
    original_step = model.llm_engine.step
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    with journal_path.open("x", encoding="utf-8") as journal:
        def step_and_preserve(*args, **kwargs):
            outputs = original_step(*args, **kwargs)
            for response in outputs:
                if response.finished:
                    record = {"request_id": response.request_id,
                              "sample_index": pending[int(response.request_id)],
                              "prompt": response.prompt,
                              "outputs": [{"index": x.index, "text": x.text,
                                           "finish_reason": x.finish_reason}
                                          for x in response.outputs]}
                    journal.write(json.dumps(record, ensure_ascii=False) + "\n")
                    journal.flush()
            return outputs

        model.llm_engine.step = step_and_preserve
        try:
            generated = model.generate([prompts[i] for i in pending], sampling_params=sampling_params, use_tqdm=True) if pending else []
            assert len(generated) == len(pending)
            restored.update(zip(pending, generated))
            return [restored[i] for i in range(len(prompts))]
        finally:
            model.llm_engine.step = original_step


def main(args):
    if not STORAGE_PATH:
        raise RuntimeError("STORAGE_PATH must be set before running ZebraLogic evaluation.")

    samples = load_zebra_samples(
        args.dataset_path,
        private_dataset_path=args.private_dataset_path,
        split=args.split,
        require_answers=True,
    )
    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        trust_remote_code=trust_remote_code,
        **llm_context_kwargs(require_enable_env=True),
        **gemma4_vllm_compat_kwargs(args.model),
    )
    sampling_params = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        stop_token_ids=solver_stop_token_ids(tokenizer),
        n=args.num_samples,
    )
    chats = [
        [
            {"role": "system", "content": default_solver_system_prompt()},
            {"role": "user", "content": ensure_solver_prompt_schema(str(sample["prompt"]), sample["solution"])},
        ]
        for sample in samples
    ]
    if tokenizer.chat_template:
        prompts = [
            tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, add_special_tokens=True)
            for chat in chats
        ]
    else:
        prompts = ["\n".join(f"{message['role']}: {message['content']}" for message in chat) for chat in chats]

    from pathlib import Path
    journal = Path(STORAGE_PATH) / "evaluation" / args.model.replace('/', '_') / f"generation_{time.time_ns()}.jsonl"
    responses = generate_with_journal(model, prompts, sampling_params, journal)
    result_records = []
    all_overall_scores = []
    all_parsed_scores = []

    for sample, response in zip(samples, responses):
        response_texts = [output.text for output in response.outputs]
        score_parts = [score_zebra_response(text, sample) for text in response_texts]
        parsed = [parse_zebra_response(text) for text in response_texts]
        cell_scores = [parts["cell"] for parts in score_parts]
        full_scores = [parts["full_puzzle"] for parts in score_parts]
        overall_scores = [parts["overall"] for parts in score_parts]
        parsed_scores = [parts["format"] for parts in score_parts]
        all_overall_scores.extend(overall_scores)
        all_parsed_scores.extend(parsed_scores)
        size = str(sample["size"])
        result_records.append(
            {
                "id": sample.get("puzzle_id"),
                "size": size,
                "puzzle": sample.get("puzzle"),
                "prompt": sample["prompt"],
                "responses": response_texts,
                "parsed_predictions": parsed,
                "sample_scores": score_parts,
                "cell_accuracy": _mean(cell_scores),
                "puzzle_accuracy": _mean(full_scores),
                "score": _mean(overall_scores),
            }
        )

    zebra_summary = summarize_result_records(result_records)
    size_breakdown = dict(zebra_summary["size_breakdown"])
    for metrics in size_breakdown.values():
        if isinstance(metrics, dict):
            metrics["cell"] = metrics.get("cell_accuracy")
            metrics["full_puzzle"] = metrics.get("grid_accuracy")
            metrics["overall"] = metrics.get("score")
    complexity_breakdown = dict(zebra_summary["complexity_breakdown"])
    for metrics in complexity_breakdown.values():
        if isinstance(metrics, dict):
            metrics["cell"] = metrics.get("cell_accuracy")
            metrics["full_puzzle"] = metrics.get("grid_accuracy")
            metrics["overall"] = metrics.get("score")
    summary = {
        "model": args.model,
        "dataset": "zebra_logic",
        "split": args.split,
        "primary_metric": "grid_accuracy",
        "protocol": "skill_sp_table2",
        "score": round(_mean(all_overall_scores) * 100, 2),
        "reward_score": round(_mean(all_overall_scores) * 100, 2),
        "grid_accuracy": zebra_summary["grid_accuracy"],
        "cell_accuracy": zebra_summary["cell_accuracy"],
        "puzzle_accuracy": zebra_summary["grid_accuracy"],
        "parsed_rate": zebra_summary["parsed_rate"],
        "metric": f"avg@{args.num_samples}",
        "num_puzzles": len(samples),
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "table2_protocol_aligned": bool(
            args.split == "test"
            and args.num_samples == 8
            and args.temperature == 1.0
            and args.top_p == 1.0
            and args.top_k == 40
        ),
        "complexity_breakdown": complexity_breakdown,
        "size_breakdown": size_breakdown,
        "source": "native_zebra_logic",
    }
    result_records.append(summary)

    eval_dir = f"{STORAGE_PATH}/evaluation/{args.model.replace('/', '_')}"
    os.makedirs(eval_dir, exist_ok=True)
    with open(f"{eval_dir}/results_zebra_logic.json", "w", encoding="utf-8") as f:
        json.dump(result_records, f, indent=2, ensure_ascii=False)
    with open(f"{eval_dir}/accuracy_zebra_logic.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--private_dataset_path", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(os.getenv("LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS", "8192")),
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=int(os.getenv("LOGICAL_SKILL_SP_BENCHMARK_NUM_SAMPLES", "8")),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.getenv("LOGICAL_SKILL_SP_BENCHMARK_TEMPERATURE", "1.0")),
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=float(os.getenv("LOGICAL_SKILL_SP_BENCHMARK_TOP_P", "1.0")),
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=int(os.getenv("LOGICAL_SKILL_SP_BENCHMARK_TOP_K", "40")),
    )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
