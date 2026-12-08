from utils.vllm_utils import solver_stop_token_ids, install_gemma4_triton_metadata_fix
#!/usr/bin/env python
import argparse
import json
import multiprocessing
import os
import sys
import threading
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.vllm_utils import ensure_deep_gemm_warmup_default, trust_remote_code_enabled

# This must run before importing vLLM because engine-core subprocesses inherit
# the warmup policy during initialization.
ensure_deep_gemm_warmup_default()
# Each reward service owns exactly one GPU.  vLLM 0.20's separate V1
# EngineCore process can wedge before model loading for Mistral3 in this
# topology, while the in-process V1 engine uses the same kernels and sampling
# path without the extra initialization boundary.
os.environ.setdefault(
    "VLLM_ENABLE_V1_MULTIPROCESSING",
    os.getenv("SKILL_SP_VLLM_SERVICE_ENABLE_V1_MULTIPROCESSING", "0"),
)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import torch
import vllm
from flask import Flask, jsonify, request
from transformers import AutoTokenizer

from safe_json import write_json
from tool_call.grading import summarize_tool_call_predictions
from tool_call.prompts import default_solver_system_prompt


def _positive_int_env(name: str) -> int:
    value = os.getenv(name)
    if not value:
        return 0
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got: {value}") from exc
    return parsed if parsed > 0 else 0


def llm_context_kwargs() -> dict:
    if os.getenv("SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT", "0") != "1":
        return {}
    kwargs = {}
    max_model_len = _positive_int_env("SKILL_SP_MAX_MODEL_LEN") or _positive_int_env("SKILL_SP_MAX_NUM_BATCHED_TOKENS")
    max_num_batched_tokens = _positive_int_env("SKILL_SP_MAX_NUM_BATCHED_TOKENS")
    if max_model_len:
        kwargs["max_model_len"] = max_model_len
    if max_num_batched_tokens:
        kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    return kwargs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=str, default="6000")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen3-4B-Base")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(os.getenv("SKILL_SP_REWARD_MAX_TOKENS", "4096")),
        help="Maximum generated tokens per reward-service solver sample.",
    )
    parser.add_argument("--gpu_mem_util", type=float, default=0.8)
    return parser.parse_args()


tokenizer = None
model = None
sample_params = None
idle_thread = None
runtime_lock = threading.Lock()

stop_event = threading.Event()
pause_event = threading.Event()


def gpu_idle_worker():
    if os.getenv("SKILL_SP_GPU_IDLE_WORKER", "0") != "1":
        print("[idle_worker] Disabled; no background GPU matrix multiplication.")
        return
    print("[idle_worker] GPU idle worker started.")
    running = True
    while not stop_event.is_set():
        if pause_event.is_set():
            if running:
                print("[idle_worker] Paused.")
                running = False
            time.sleep(0.1)
            continue
        if not running:
            print("[idle_worker] Resumed.")
            running = True
        try:
            a = torch.rand((2000, 2000), dtype=torch.float32, device="cuda")
            b = torch.rand((2000, 2000), dtype=torch.float32, device="cuda")
            torch.matmul(a, b)
            torch.cuda.synchronize()
        except RuntimeError as exc:
            print(f"[idle_worker] RuntimeError: {exc}. Sleeping for 1s.")
            time.sleep(1)
    print("[idle_worker] GPU idle worker stopped.")


def init_runtime(args):
    global tokenizer, model, sample_params, idle_thread

    with runtime_lock:
        if model is not None:
            return

        print("[init] Loading model...")
        trust_remote_code = trust_remote_code_enabled()
        local_tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=trust_remote_code)
        install_gemma4_triton_metadata_fix()
        local_model = vllm.LLM(
            model=args.model_path,
            tokenizer=args.model_path,
            gpu_memory_utilization=args.gpu_mem_util,
            trust_remote_code=trust_remote_code,
            async_scheduling=False,
            hf_overrides=(
                {"architectures": ["Gemma4ForConditionalGeneration"], "text_config": {"allow_global_per_layer_attribute_access": True}}
                if os.getenv("SKILL_SP_GEMMA4_VLLM_COMPAT", "0") == "1"
                else {}
            ),
            language_model_only=os.getenv("SKILL_SP_GEMMA4_VLLM_COMPAT", "0") == "1",
            attention_config=(
                {"backend": os.getenv("SKILL_SP_GEMMA4_ATTENTION_BACKEND", "FLEX_ATTENTION")} if os.getenv("SKILL_SP_GEMMA4_VLLM_COMPAT", "0") == "1" else None
            ),
            enforce_eager=os.getenv("SKILL_SP_GEMMA4_VLLM_COMPAT", "0") == "1",
            **llm_context_kwargs(),
        )
        # The complete reward model is resident on GPU; release clean source pages.
        from pathlib import Path
        for checkpoint_file in Path(args.model_path).glob("*.safetensors"):
            with checkpoint_file.open("rb") as checkpoint_stream:
                os.posix_fadvise(checkpoint_stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        local_sample_params = vllm.SamplingParams(
            max_tokens=args.max_tokens,
            temperature=1.0,
            top_p=1.0,
            top_k=40,
            stop_token_ids=solver_stop_token_ids(local_tokenizer),
            n=10,
        )
        stop_event.clear()
        pause_event.clear()
        local_idle_thread = threading.Thread(target=gpu_idle_worker, daemon=True)
        local_idle_thread.start()

        tokenizer = local_tokenizer
        model = local_model
        sample_params = local_sample_params
        idle_thread = local_idle_thread


def shutdown_runtime():
    global idle_thread
    stop_event.set()
    pause_event.clear()
    if idle_thread is not None and idle_thread.is_alive():
        idle_thread.join()
    idle_thread = None
    print("[main] Application shutdown complete.")


def ensure_runtime_initialized():
    if tokenizer is None or model is None or sample_params is None:
        raise RuntimeError("vLLM runtime is not initialized.")


app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    is_ready = (
        tokenizer is not None
        and model is not None
        and sample_params is not None
    )
    return (
        jsonify(
            {
                "status": "ok" if is_ready else "initializing",
                "run_id": os.getenv("RUN_ID", ""),
                "pid": os.getpid(),
            }
        ),
        200 if is_ready else 503,
    )


@app.route("/hello", methods=["GET"])
def hello():
    ensure_runtime_initialized()
    pause_event.set()
    torch.cuda.synchronize()
    try:
        filename = request.args.get("name", "None")
        print(f"[server] Received task file: {filename}")

        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)
        os.remove(filename)

        if any(isinstance(item, dict) and item.get("task_family") == "zebra_grid" for item in data):
            from logical_reasoning.grading import summarize_zebra_predictions
            from logical_reasoning.parsing import normalize_zebra_sample
            from logical_reasoning.prompts import (
                default_solver_system_prompt as default_logical_solver_system_prompt,
                ensure_solver_prompt_schema as ensure_logical_solver_prompt_schema,
            )

            valid_items = [item for item in data if normalize_zebra_sample(item) is not None]
            chats = [
                [
                    {"role": "system", "content": default_logical_solver_system_prompt()},
                    {"role": "user", "content": ensure_logical_solver_prompt_schema(str(item["prompt"]), item["solution"])},
                ]
                for item in valid_items
            ]

            if chats:
                if tokenizer.chat_template:
                    prompts = [
                        tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, add_special_tokens=True)
                        for chat in chats
                    ]
                else:
                    prompts = ["\n".join(f"{message['role']}: {message['content']}" for message in chat) for chat in chats]
                responses = model.generate(prompts, sampling_params=sample_params, use_tqdm=True)
            else:
                responses = []

            results_all = []
            response_idx = 0
            for item in data:
                sample = normalize_zebra_sample(item)
                if sample is None:
                    results_all.append(
                        {
                            "score_mean": 0.0,
                            "score_std": 0.0,
                            "cell_accuracy": 0.0,
                            "full_puzzle_rate": 0.0,
                            "parsed_rate": 0.0,
                            "total_samples": 0,
                            "results": [],
                        }
                    )
                    continue
                response = responses[response_idx]
                response_idx += 1
                raw_outputs = [output.text for output in response.outputs]
                stats = summarize_zebra_predictions(raw_outputs, sample)
                results_all.append({**sample, **vars(stats), "results": raw_outputs})

            out_path = filename.replace(".json", "_results.json")
            write_json(out_path, results_all, indent=2, ensure_ascii=False)

            return jsonify({"message": f"Processed {filename}, results saved to {out_path}."})

        valid_items = [
            item
            for item in data
            if item.get("system") and item.get("user") and item.get("answer")
        ]

        chats = [
            [
                {"role": "system", "content": str(item.get("system") or default_solver_system_prompt())},
                {"role": "user", "content": str(item["user"])},
            ]
            for item in valid_items
        ]

        if chats:
            if tokenizer.chat_template:
                prompts = [
                    tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, add_special_tokens=True)
                    for chat in chats
                ]
            else:
                prompts = ["\n".join(f"{message['role']}: {message['content']}" for message in chat) for chat in chats]
            responses = model.generate(prompts, sampling_params=sample_params, use_tqdm=True)
        else:
            responses = []

        results_all = []
        response_idx = 0
        for item in data:
            try:
                if item.get("system") and item.get("user") and item.get("answer"):
                    response = responses[response_idx]
                    response_idx += 1
                    raw_outputs = [out.text for out in response.outputs]
                    stats = summarize_tool_call_predictions(raw_outputs, item["answer"])
                    results_all.append(
                        {
                            "system": item["system"],
                            "user": item["user"],
                            "answer": stats.majority_answer,
                            "score": stats.majority_score,
                            "reference_answer": item["answer"],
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
                        }
                    )
                else:
                    results_all.append({"system": item.get("system", ""), "user": item.get("user", ""), "answer": "", "score": -1, "results": []})
            except Exception as exc:
                print(f"[server] Failed to process item: {exc}")
                results_all.append(
                    {
                        "system": item.get("system", ""),
                        "user": item.get("user", ""),
                        "answer": "",
                        "score": -1,
                        "results": [],
                        "error": str(exc),
                    }
                )

        out_path = filename.replace(".json", "_results.json")
        write_json(out_path, results_all, indent=2, ensure_ascii=False)

        return jsonify({"message": f"Processed {filename}, results saved to {out_path}."})
    finally:
        for temporary_name in ("data", "valid_items", "chats", "prompts", "responses", "results_all", "response", "item", "raw_outputs", "stats"):
            temporary = locals().get(temporary_name)
            if isinstance(temporary, list):
                temporary.clear()
        from verl.utils.cpu_memory import trim_cpu_heap
        trim_cpu_heap()
        pause_event.clear()


def main():
    multiprocessing.freeze_support()
    args = parse_args()
    init_runtime(args)
    try:
        app.run(host="127.0.0.1", port=int(args.port), threaded=True)
    finally:
        shutdown_runtime()


if __name__ == "__main__":
    main()
