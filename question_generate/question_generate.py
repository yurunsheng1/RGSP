import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from typing import Dict, List, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import vllm
from transformers import AutoTokenizer
from vllm.outputs import RequestOutput

from utils.vllm_utils import (gemma4_vllm_compat_kwargs, is_gemma4_model, llm_context_kwargs, shutdown_vllm_model, trust_remote_code_enabled)
from skill_library.library import (
    default_skill_library_path,
    ensure_skill_library,
    sample_skill,
    skill_metadata,
)
from skill_library.disclosure import resolve_skill_disclosure_level, skill_disclosure_metadata
from skill_library.package_library import expand_skill_for_disclosure, load_generation_skill_library
from safe_json import write_json
from tool_call.contracts import check_task_sample_contract
from tool_call.parsing import parse_task_sample
from tool_call.prompts import build_questioner_messages
from tool_call.refinement_evidence import append_refinement_evidence, build_refinement_evidence_record


STORAGE_PATH = os.getenv("STORAGE_PATH")


def get_response_mask(response_ids, eos_token_id, dtype):
    batch_size, seq_len = response_ids.shape
    mask = torch.ones((batch_size, seq_len), dtype=dtype)
    for i in range(batch_size):
        for j in range(seq_len):
            if response_ids[i][j] == eos_token_id:
                mask[i][j:] = 0
                break
    return mask


def _skill_mode_enabled(args) -> bool:
    return bool(args.skill_library_path) or os.getenv("SKILL_SP_ENABLED", "0") == "1"


def _sanitize_generated_text(text: str) -> str:
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _generation_seed(args) -> int:
    """Return an explicit seed when supplied, otherwise preserve shard seeding."""
    if args.seed is not None:
        return int(args.seed)
    if str(args.suffix).isdigit():
        return int(args.suffix)
    return 1


def _load_skill_distribution(path: str, skills) -> List[float]:
    with open(path, "r", encoding="utf-8") as file:
        payload = json.load(file)
    if isinstance(payload, dict) and isinstance(payload.get("probabilities"), dict):
        payload = payload["probabilities"]
    if not isinstance(payload, dict):
        raise ValueError("Skill distribution must be a JSON object or contain probabilities")
    known = {str(skill["id"]) for skill in skills}
    unknown = {str(key) for key, value in payload.items() if float(value) > 0.0} - known
    if unknown:
        raise ValueError(f"Skill distribution contains unknown skills: {sorted(unknown)}")
    weights = [float(payload.get(str(skill["id"]), 0.0)) for skill in skills]
    if any(not math.isfinite(value) or value < 0.0 for value in weights):
        raise ValueError("Skill distribution weights must be finite and non-negative")
    if sum(weights) <= 0.0:
        raise ValueError("Skill distribution must assign positive mass")
    return weights


def _build_prompts(tokenizer, args) -> Tuple[List[str], List[Dict[str, object]]]:
    rng = random.Random(_generation_seed(args))
    skill_mode = _skill_mode_enabled(args)
    skills = None
    library_path = args.skill_library_path or default_skill_library_path()
    if skill_mode:
        ensure_skill_library(library_path)
        skills = load_generation_skill_library(
            library_path,
            package_root=args.package_library_path or None,
        )
    override_weights = (
        _load_skill_distribution(args.skill_distribution_path, skills)
        if skill_mode and args.skill_distribution_path
        else None
    )

    prompts = []
    metadata = []
    for _ in range(args.num_samples):
        if skill_mode:
            skill = (
                dict(rng.choices(list(skills), weights=override_weights, k=1)[0])
                if override_weights is not None
                else sample_skill(
                skills,
                current_iteration=args.iteration,
                tau=args.skill_tau,
                rng=rng,
                use_quality=not args.disable_skill_quality_sampling,
                use_exploration=not args.disable_skill_exploration_sampling,
                use_decay=args.use_decay_sampling,
                router_mode=os.getenv("SKILL_SP_ROUTER_MODE", "heuristic"),
                router_state_path=os.getenv("SKILL_SP_ROUTER_STATE_PATH") or None,
                library_path=library_path,
                )
            )
            disclosure_level = resolve_skill_disclosure_level(skill, requested_level=args.skill_disclosure_level)
            expanded_skill = expand_skill_for_disclosure(
                skill,
                disclosure_level,
                package_root=args.package_library_path or None,
                library_path=library_path,
            )
            chat = build_questioner_messages(expanded_skill, disclosure_level=disclosure_level)
            metadata.append({**skill_metadata(expanded_skill), **skill_disclosure_metadata(expanded_skill, args.skill_disclosure_level)})
        else:
            chat = build_questioner_messages()
            metadata.append({})

        if tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
                add_special_tokens=True,
            )
        else:
            prompt = "\n".join(f"{message['role']}: {message['content']}" for message in chat)
        prompts.append(prompt)

    return prompts, metadata


def main(args):
    if STORAGE_PATH is None:
        raise RuntimeError("STORAGE_PATH must be set before running question generation.")

    model_seed = _generation_seed(args)
    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        seed=model_seed,
        trust_remote_code=trust_remote_code,
        **llm_context_kwargs(require_enable_env=True),
        **gemma4_vllm_compat_kwargs(args.model),
    )

    prompts, prompt_metadata = _build_prompts(tokenizer, args)
    print(
        "Question generation sampling: "
        f"temperature={args.temperature}, top_p={args.top_p}, max_tokens={args.max_tokens}"
    )
    # Gemma 4 exposes <turn|> (token id 106) as an additional model-level
    # EOS token. For Gemma 4, tokenizer EOS (1) is emitted in the middle of
    # long synthetic records, so treating it as a hard stop truncates the JSON
    # before the answer field. Use the model's textual turn/sample boundaries
    # instead; the caller supplies a finite max_tokens safety cap.
    if os.getenv("SKILL_SP_GEMMA4_VLLM_COMPAT", "0") == "1" and is_gemma4_model(args.model):
        sampling_kwargs = {
            "ignore_eos": True,
            # Explicitly clear Gemma 4's multiple model EOS ids [1,106,50].
            "stop_token_ids": [],
            # Do not stop on <turn|>: Gemma can emit it inside the JSON
            # record before the answer field, truncating every sample.
            "stop": ["</sample>"],
            "include_stop_str_in_output": True,
        }
    else:
        sampling_kwargs = {"stop_token_ids": [tokenizer.eos_token_id]}
    sample_params = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        n=1,
        **sampling_kwargs,
    )

    # vLLM becomes unstable when thousands of long Gemma requests are submitted
    # in one call (responses stop after a few hundred characters). Generate in
    # bounded micro-batches and concatenate in prompt order.
    batch_size = max(1, int(os.getenv("SKILL_SP_GENERATION_BATCH_SIZE", "128")))
    completions: List[RequestOutput] = []
    for batch_start in range(0, len(prompts), batch_size):
        batch_end = min(len(prompts), batch_start + batch_size)
        print(f"Question generation batch {batch_start}:{batch_end}/{len(prompts)}")
        completions.extend(model.generate(prompts[batch_start:batch_end], sampling_params=sample_params))
    results = []
    refinement_evidence = []
    parsed_count = 0
    parse_failed_count = 0
    parse_exception_count = 0
    contract_valid_count = 0
    contract_error_counts = Counter()
    diagnostic_examples = []
    for sample_index, (completion, metadata) in enumerate(zip(completions, prompt_metadata)):
        output = completion.outputs[0]
        response = _sanitize_generated_text(output.text)
        if sample_index < 4:
            print(f"Question generation completion {sample_index}: finish_reason={getattr(output, 'finish_reason', None)!r} stop_reason={getattr(output, 'stop_reason', None)!r} token_count={len(getattr(output, 'token_ids', []) or [])} last_token_ids={(getattr(output, 'token_ids', []) or [])[-8:]}")
        try:
            sample = parse_task_sample(response)
            if sample is None:
                parse_failed_count += 1
                if len(diagnostic_examples) < args.diagnostics_examples:
                    diagnostic_examples.append(
                        {"index": sample_index, "parsed": False, "raw": response}
                    )
                failed = {"system": "", "user": response, "answer": "", "score": -1, **metadata}
                results.append(failed)
                refinement_evidence.append(
                    build_refinement_evidence_record(
                        failed,
                        stage="question_generate",
                        evidence_type="raw_negative",
                        filter_reason="questioner_parse_failed",
                        iteration=args.iteration,
                        extra_sample_fields={"raw_questioner_output": response},
                    )
                )
            else:
                parsed_count += 1
                if len(diagnostic_examples) < args.diagnostics_examples:
                    diagnostic_examples.append(
                        {"index": sample_index, "parsed": True, "raw": response}
                    )
                contract = check_task_sample_contract(sample)
                if float(contract.get("contract_valid", 0.0)) >= 1.0:
                    contract_valid_count += 1
                else:
                    contract_error_counts.update(contract.get("contract_errors", []))
                results.append({"score": 0, **sample, **metadata})
        except Exception as exc:
            parse_exception_count += 1
            failed = {"system": "", "user": response, "answer": "", "score": -1, **metadata}
            results.append(failed)
            refinement_evidence.append(
                build_refinement_evidence_record(
                    failed,
                    stage="question_generate",
                    evidence_type="raw_negative",
                    filter_reason="questioner_parse_exception",
                    iteration=args.iteration,
                    extra_sample_fields={"raw_questioner_output": response},
                    extra_signals={"parse_exception": str(exc)},
                )
            )

    print(
        "Question generation parse summary: "
        f"parsed={parsed_count}, parse_failed={parse_failed_count}, "
        f"parse_exceptions={parse_exception_count}, contract_valid={contract_valid_count}, "
        f"total={len(results)}"
    )
    if contract_error_counts:
        print(f"Question generation contract errors: {contract_error_counts.most_common(10)}")
    output_path = f"{STORAGE_PATH}/generated_question/{args.save_name}_{args.suffix}.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    write_json(output_path, results, indent=2, ensure_ascii=False)
    parse_rate = parsed_count / len(results) if results else 0.0
    if args.diagnostics_output:
        os.makedirs(os.path.dirname(args.diagnostics_output) or ".", exist_ok=True)
        write_json(
            args.diagnostics_output,
            {
                "model": args.model,
                "save_name": args.save_name,
                "suffix": args.suffix,
                "seed": model_seed,
                "num_samples": len(results),
                "parsed": parsed_count,
                "parse_failed": parse_failed_count,
                "parse_exceptions": parse_exception_count,
                "contract_valid": contract_valid_count,
                "parse_rate": parse_rate,
                "examples": diagnostic_examples,
            },
            indent=2,
            ensure_ascii=False,
        )
        print(f"Question generation diagnostics: {args.diagnostics_output}")
    if parse_rate < args.min_parse_rate:
        raise RuntimeError(
            "Question generation parse rate "
            f"{parse_rate:.4f} is below the configured minimum {args.min_parse_rate:.4f}."
        )
    if args.refinement_evidence_output:
        written = append_refinement_evidence(args.refinement_evidence_output, refinement_evidence)
        if written:
            print(f"Wrote {written} questioner refinement evidence records to {args.refinement_evidence_output}")
    shutdown_vllm_model(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--num_samples", type=int, default=1250, help="Number of samples to generate")
    parser.add_argument("--suffix", type=str, default="", help="Suffix to add to the output file")
    parser.add_argument("--save_name", type=str, default="", help="")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(os.getenv("SKILL_SP_GENERATE_MAX_TOKENS", "4096")),
        help="Maximum generated tokens per questioner sample.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.getenv("SKILL_SP_GENERATE_TEMPERATURE", "1.0")),
        help="Sampling temperature for question generation.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=float(os.getenv("SKILL_SP_GENERATE_TOP_P", "0.95")),
        help="Nucleus sampling probability for question generation.",
    )
    parser.add_argument(
        "--min_parse_rate",
        type=float,
        default=float(os.getenv("SKILL_SP_MIN_QUESTION_PARSE_RATE", "0")),
        help="Fail after writing output when the questioner parse rate is below this value.",
    )
    parser.add_argument(
        "--diagnostics_output",
        type=str,
        default=os.getenv("SKILL_SP_QUESTION_DIAGNOSTICS_OUTPUT", ""),
        help="Optional JSON path for parse metrics and a few raw completion examples.",
    )
    parser.add_argument(
        "--diagnostics_examples",
        type=int,
        default=int(os.getenv("SKILL_SP_QUESTION_DIAGNOSTICS_EXAMPLES", "4")),
        help="Number of raw completion examples to retain in diagnostics output.",
    )
    parser.add_argument("--skill_library_path", type=str, default=None, help="Enable skill-guided generation with this library.")
    parser.add_argument(
        "--skill_distribution_path",
        type=str,
        default="",
        help="Optional JSON distribution that directly controls support-supplement skill sampling.",
    )
    parser.add_argument("--package_library_path", type=str, default=None, help="Optional Agent-Skill-style package root.")
    parser.add_argument("--iteration", type=int, default=int(os.getenv("SKILL_SP_ITERATION", "0")))
    parser.add_argument("--skill_tau", type=float, default=1.0)
    parser.add_argument(
        "--skill_disclosure_level",
        type=str,
        default=None,
        choices=["name", "summary", "rules", "full", "progressive"],
        help="Override SKILL_SP_SKILL_DISCLOSURE_LEVEL for generated skill prompts.",
    )
    parser.add_argument("--disable_skill_quality_sampling", action="store_true")
    parser.add_argument("--disable_skill_exploration_sampling", action="store_true")
    parser.add_argument("--use_decay_sampling", action="store_true")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Explicit prompt/model seed. If omitted, numeric shard suffix remains the seed.",
    )
    parser.add_argument(
        "--refinement_evidence_output",
        type=str,
        default=os.getenv("SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT", ""),
        help="Optional JSONL path for per-skill refinement evidence.",
    )
    args = parser.parse_args()

    if not 0.0 <= args.min_parse_rate <= 1.0:
        parser.error("--min_parse_rate must be between 0 and 1")
    if args.diagnostics_examples < 0:
        parser.error("--diagnostics_examples must be non-negative")

    main(args)
