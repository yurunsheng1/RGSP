#!/usr/bin/env python
import argparse
import contextlib
import fcntl
import json
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import vllm
from transformers import AutoTokenizer

from utils.vllm_utils import gemma4_vllm_compat_kwargs, llm_context_kwargs, shutdown_vllm_model, trust_remote_code_enabled
from safe_json import write_json
from tool_call.grading import summarize_tool_call_predictions
from tool_call.prompts import build_skill_guided_solver_system, default_solver_system_prompt


def _write_json_atomic(path, value, **kwargs):
    temporary_path = f"{path}.tmp.{os.getpid()}"
    try:
        write_json(temporary_path, value, **kwargs)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate generated tool-call samples using vLLM.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base", help="Path to the model in Hugging Face format.")
    parser.add_argument("--num_samples", type=int, default=9, help="Number of candidate tool calls to generate per sample.")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(os.getenv("SKILL_SP_EVALUATE_MAX_TOKENS", "4096")),
        help="Maximum generated tokens per solver sample.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=int(os.getenv("SKILL_SP_EVALUATE_BATCH_SIZE", "128")),
        help="Number of source candidates submitted to vLLM per generate call.",
    )
    parser.add_argument(
        "--empty_retry_attempts",
        type=int,
        default=int(os.getenv("SKILL_SP_EVALUATE_EMPTY_RETRY_ATTEMPTS", "3")),
        help="Number of single-candidate retries when a batched request returns only empty samples.",
    )
    parser.add_argument(
        "--empty_retry_max_tokens",
        type=int,
        default=int(os.getenv("SKILL_SP_EVALUATE_EMPTY_RETRY_MAX_TOKENS", "2048")),
        help="Generation budget for a single-candidate empty-output retry.",
    )
    parser.add_argument("--suffix", type=str, default="0", help="A unique suffix for file naming, often the GPU index.")
    parser.add_argument("--save_name", type=str, required=True, help="A base name for input and output files.")
    parser.add_argument("--skill_mode", action="store_true", help="Append oracle solver-skill guidance to the solver system prompt.")
    parser.add_argument("--keep_input_file", action="store_true", help="Keep probe input for a later independent evaluation.")
    parser.add_argument(
        "--skill_library_path",
        type=str,
        default=os.getenv("SKILL_SP_LIBRARY_PATH"),
        help="Skill JSON library path used to locate the sibling package root for oracle solver skills.",
    )
    parser.add_argument("--package_library_path", type=str, default=None, help="Optional Agent-Skill-style package root.")
    return parser.parse_args()


@contextlib.contextmanager
def _vllm_engine_init_lock(storage_path: str):
    """Serialize vLLM engine-core startup within one run.

    vLLM chooses a TCPStore port during EngineCore initialization. Starting
    several evaluation shards at exactly the same time can race on that port
    and report a misleading ``Engine core initialization failed`` even though
    the model and GPUs are healthy. The lock covers only construction of the
    engine; generation remains parallel after each shard has initialized.
    """
    if os.getenv("SKILL_SP_VLLM_SERIALIZE_ENGINE_INIT", "1") == "0":
        yield
        return

    lock_path = os.getenv(
        "SKILL_SP_VLLM_ENGINE_INIT_LOCK_PATH",
        os.path.join(storage_path, "generated_question", ".vllm_engine_init.lock"),
    )
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    with open(lock_path, "a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _chat_from_item(
    item,
    skill_mode: bool,
    *,
    skill_library_path: str | None = None,
    package_library_path: str | None = None,
):
    system = str(item.get("system") or default_solver_system_prompt())
    if skill_mode:
        system = build_skill_guided_solver_system(
            system,
            item,
            package_root=package_library_path,
            library_path=skill_library_path,
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": str(item.get("user") or "")}]


def main(args):
    if args.batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got: {args.batch_size}")
    if args.num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got: {args.num_samples}")
    if args.empty_retry_attempts < 0:
        raise ValueError(f"empty_retry_attempts must be nonnegative, got: {args.empty_retry_attempts}")
    if args.empty_retry_max_tokens <= 0:
        raise ValueError(f"empty_retry_max_tokens must be positive, got: {args.empty_retry_max_tokens}")

    storage_path = os.getenv("STORAGE_PATH", "/tmp")
    input_file = f"{storage_path}/generated_question/{args.save_name}_{args.suffix}.json"
    output_file = f"{storage_path}/generated_question/{args.save_name}_{args.suffix}_results.json"
    partial_file = f"{output_file}.partial"

    print(f"[{args.suffix}] Loading data from: {input_file}")
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"[{args.suffix}] ERROR: Input file not found: {input_file}", file=sys.stderr)
        raise SystemExit(1)

    candidates = [item for item in data if item.get("score") == 0 and item.get("system") and item.get("user") and item.get("answer")]
    if not candidates:
        print(f"[{args.suffix}] No valid generated samples to evaluate. Exiting.")
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        write_json(output_file, [])
        return

    print(f"[{args.suffix}] Found {len(candidates)} generated tool-call samples.")
    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    with _vllm_engine_init_lock(storage_path):
        print(f"[{args.suffix}] Initializing vLLM engine (serialized per run).")
        model = vllm.LLM(
            model=args.model,
            tokenizer=args.model,
            gpu_memory_utilization=0.85,
            seed=int(args.suffix) if str(args.suffix).isdigit() else 0,
            trust_remote_code=trust_remote_code,
            **llm_context_kwargs(require_enable_env=True),
            **gemma4_vllm_compat_kwargs(args.model),
        )
    sample_params = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=1.0,
        top_p=1.0,
        top_k=40,
        stop_token_ids=[tokenizer.eos_token_id],
        n=args.num_samples,
    )
    empty_retry_params = vllm.SamplingParams(
        max_tokens=max(args.max_tokens, args.empty_retry_max_tokens),
        temperature=1.0,
        top_p=1.0,
        top_k=40,
        stop_token_ids=[tokenizer.eos_token_id],
        n=args.num_samples,
    )

    chats = [
        _chat_from_item(
            item,
            args.skill_mode,
            skill_library_path=args.skill_library_path,
            package_library_path=args.package_library_path,
        )
        for item in candidates
    ]
    if tokenizer.chat_template:
        prompts = [
            tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, add_special_tokens=True)
            for chat in chats
        ]
    else:
        prompts = ["\n".join(f"{message['role']}: {message['content']}" for message in chat) for chat in chats]

    results_all = []
    if os.path.exists(partial_file):
        with open(partial_file, "r", encoding="utf-8") as f:
            results_all = json.load(f)
        if not isinstance(results_all, list) or len(results_all) > len(candidates):
            raise RuntimeError(f"Invalid partial evaluation file: {partial_file}")
        for index, result in enumerate(results_all):
            source_item = candidates[index]
            if result.get("system") != source_item["system"] or result.get("user") != source_item["user"]:
                raise RuntimeError(
                    f"Partial evaluation input mismatch at candidate {index}; remove {partial_file} before retrying."
                )
        print(f"[{args.suffix}] Resuming from {len(results_all)}/{len(candidates)} completed candidates.")

    for batch_start in range(len(results_all), len(candidates), args.batch_size):
        batch_end = min(batch_start + args.batch_size, len(candidates))
        batch_prompts = prompts[batch_start:batch_end]
        batch_candidates = candidates[batch_start:batch_end]
        print(
            f"[{args.suffix}] Evaluating candidate batch "
            f"{batch_start}:{batch_end}/{len(candidates)}."
        )
        responses = model.generate(batch_prompts, sampling_params=sample_params, use_tqdm=True)
        if len(responses) != len(batch_candidates):
            raise RuntimeError(
                f"vLLM returned {len(responses)} responses for {len(batch_candidates)} candidates "
                f"in batch {batch_start}:{batch_end}."
            )

        batch_results = []
        for batch_offset, (response, source_item) in enumerate(zip(responses, batch_candidates)):
            candidate_index = batch_start + batch_offset
            raw_outputs = [output.text for output in response.outputs]
            if len(raw_outputs) != args.num_samples:
                raise RuntimeError(
                    f"Candidate {candidate_index} returned {len(raw_outputs)}/{args.num_samples} samples."
                )
            if not any(output.strip() for output in raw_outputs):
                finish_reason_history = [
                    [getattr(output, "finish_reason", None) for output in response.outputs]
                ]
                for empty_retry in range(1, args.empty_retry_attempts + 1):
                    print(
                        f"[{args.suffix}] WARNING: Candidate {candidate_index} returned only empty samples "
                        f"in its batch; retrying it alone ({empty_retry}/{args.empty_retry_attempts}) "
                        f"with max_tokens={empty_retry_params.max_tokens}."
                    )
                    retry_response = model.generate(
                        [prompts[candidate_index]],
                        sampling_params=empty_retry_params,
                        use_tqdm=False,
                    )[0]
                    raw_outputs = [output.text for output in retry_response.outputs]
                    if len(raw_outputs) != args.num_samples:
                        raise RuntimeError(
                            f"Candidate {candidate_index} single-candidate retry returned "
                            f"{len(raw_outputs)}/{args.num_samples} samples."
                        )
                    finish_reason_history.append(
                        [getattr(output, "finish_reason", None) for output in retry_response.outputs]
                    )
                    if any(output.strip() for output in raw_outputs):
                        print(
                            f"[{args.suffix}] Candidate {candidate_index} recovered on "
                            f"single-candidate retry {empty_retry}."
                        )
                        break

            if not any(output.strip() for output in raw_outputs):
                raise RuntimeError(
                    f"Candidate {candidate_index} returned {args.num_samples} empty samples; "
                    f"finish_reason_history={finish_reason_history}."
                )

            stats = summarize_tool_call_predictions(raw_outputs, source_item["answer"])
            metadata = {
                key: value
                for key, value in source_item.items()
                if key.startswith("skill_") or key.startswith("source_skill_")
            }
            batch_results.append(
                {
                    "system": source_item["system"],
                    "user": source_item["user"],
                    "answer": stats.majority_answer,
                    "score": stats.p_hat,
                    "reference_answer": source_item["answer"],
                    "majority_answer": stats.majority_answer,
                    "majority_count": stats.majority_count,
                    "majority_score": stats.majority_score,
                    "unique_majority": int(stats.unique_majority),
                    "p_hat": stats.p_hat,
                    "consistency": int(stats.consistency),
                    "valid_answer_count": stats.valid_answer_count,
                    "total_samples": stats.total_samples,
                    "answer_counts": stats.answer_counts,
                    "results": raw_outputs,
                    "parsed_predictions": stats.parsed_predictions,
                    **metadata,
                }
            )

        results_all.extend(batch_results)
        _write_json_atomic(partial_file, results_all, indent=2, ensure_ascii=False)
        print(f"[{args.suffix}] Checkpointed {len(results_all)}/{len(candidates)} candidates.")

    print(f"[{args.suffix}] Processed {len(results_all)} samples. Saving results to: {output_file}")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    _write_json_atomic(output_file, results_all, indent=2, ensure_ascii=False)
    if os.path.exists(partial_file):
        os.remove(partial_file)
    if not args.keep_input_file and os.getenv("SKILL_SP_KEEP_ACQUISITION_RESULTS", "0") != "1":
        os.remove(input_file)
    shutdown_vllm_model(model)


if __name__ == "__main__":
    main(parse_args())
