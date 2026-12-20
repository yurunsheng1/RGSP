"""Run and monitor fresh self-play from Base through Q5/S5."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
R = Path(os.environ.get("SKILL_SP_OUTPUT_DIR", str(SRC / "outputs/qwen-qer-maintained"))).resolve()
PY = sys.executable
BASE = str(Path(os.environ["QWEN3_4B_MODEL_PATH"]).resolve())
os.environ.update(SKILL_SP_OUTPUT_DIR=str(R), STORAGE_PATH=str(R / "Skill-SP"), QWEN3_4B_MODEL_PATH=BASE)
os.environ["API_BANK_DATA_DIR"] = str(
    Path(os.environ.get("API_BANK_DATA_DIR") or SRC / "benchmarks/API-Bank").expanduser().resolve()
)
sys.path.insert(0, str(SRC))
import full_run_audit as a

E = {k: v for k, v in os.environ.items() if not k.startswith(("SKILL_SP_", "LOGICAL_", "VLLM_", "RAY_"))}
E.update(
    PATH=str(Path(PY).parent) + ":" + E.get("PATH", ""),
    PYTHONPATH=str(SRC),
    STORAGE_PATH=str(R / "Skill-SP"),
    SKILL_SP_OUTPUT_DIR=str(R),
    SKILL_SP_MODEL_ROOT=str(Path(BASE).parent),
    QWEN3_4B_MODEL_PATH=BASE,
    API_BANK_DATA_DIR=os.environ["API_BANK_DATA_DIR"],
    WANDB_MODE=os.getenv("WANDB_MODE", "offline"),
    CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
    TOKENIZERS_PARALLELISM="false",
    MALLOC_ARENA_MAX="1",
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    VLLM_DEEP_GEMM_WARMUP="skip",
    VLLM_ENABLE_V1_MULTIPROCESSING="0",
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
    SKILL_SP_MAX_MODEL_LEN="16384",
    SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT="1",
    SKILL_SP_MAX_NUM_BATCHED_TOKENS="16384",
    SKILL_SP_MAX_PROMPT_LENGTH="8192",
    SKILL_SP_MAX_RESPONSE_LENGTH="8192",
    SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH="8192",
    SKILL_SP_GENERATE_MAX_TOKENS="8192",
    SKILL_SP_EVALUATE_MAX_TOKENS="8192",
    SKILL_SP_REWARD_MAX_TOKENS="8192",
    SKILL_SP_BENCHMARK_MAX_TOKENS="8192",
    SKILL_SP_BENCHMARK_DATASETS="api_bank",
    # Base and round checks use greedy decoding. The comparison queue runs avg@8.
    SKILL_SP_BENCHMARK_NUM_SAMPLES="1",
    SKILL_SP_BENCHMARK_TEMPERATURE="0",
    SKILL_SP_BENCHMARK_SEED="0",
    SKILL_SP_LIBRARY_PATH=str(R / "Skill-SP/skill_library/skills.json"),
    SKILL_SP_SOLVER_DATASET_SIZE="8000",
    SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD="1000",
    SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD="1000",
    SKILL_SP_SOLVER_SKILL_DATA_RATIO=".5",
    SKILL_SP_SOLVER_EXPLORE_DATA_RATIO=".5",
    SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET="1",
    SKILL_SP_PAPER_RELAXED_BALANCED_POOL="1",
    SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS="10",
    SKILL_SP_EXPLORE_DATA_MAX_ATTEMPTS="10",
    SKILL_SP_DYNAMIC_TARGET_GROUPS="128",
    SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES="256",
    SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG="1",
    SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE="128",
    SKILL_SP_SOLVER_ROLLOUT_N="5",
    SKILL_SP_SOLVER_PROBE_SAMPLES="10",
    SKILL_SP_SOLVER_MAX_STEPS="15",
    SKILL_SP_SOLVER_VAL_BEFORE_TRAIN="false",
    SKILL_SP_SOLVER_VAL_FREQ="-1",
    SKILL_SP_QUESTIONER_MAX_STEPS="5",
    SKILL_SP_QUESTIONER_N_GPUS_PER_NODE="4",
    SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE="512",
    SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE="128",
    SKILL_SP_QUESTIONER_ROLLOUT_N="4",
    SKILL_SP_QUESTIONER_VAL_BEFORE_TRAIN="false",
    SKILL_SP_QUESTIONER_VAL_FREQ="-1",
    SKILL_SP_QUESTIONER_PROMPT_DATA=str(R / "questioner_prompt_rows"),
    SKILL_SP_PAPER_PROTOCOL="1",
    SKILL_SP_ROUTER_MODE="heuristic",
    SKILL_SP_ROUTER_HEURISTIC_MIX="0",
    SKILL_SP_ENABLE_QUESTIONER_LOOKAHEAD_WEIGHTING="false",
    SKILL_SP_LOOKAHEAD_HOLDOUT="0",
    SKILL_SP_VALIDATORS_ENABLED="1",
    SKILL_SP_MATERIALIZE_PACKAGES="1",
    SKILL_SP_REFINEMENT_ENABLED="1",
    SKILL_SP_REFINEMENT_APPLY="1",
    SKILL_SP_RUN_INDUCTION="1",
    SKILL_SP_SOLVER_CAGRAD_ENABLED="1",
    SKILL_SP_RETENTION_MODE="qer_maintained",
    SKILL_SP_QER_RETENTION_PROPOSALS="768",
    SKILL_SP_RETENTION_SIZE="256",
    SKILL_SP_RETENTION_BATCH_SIZE="16",
    SKILL_SP_CAGRAD_CONFLICT_AVERSION=".4",
    SKILL_SP_CAGRAD_STABLE_LOSS_COEF="1",
    SKILL_SP_CAGRAD_RESCALE="true",
    SKILL_SP_CAGRAD_NORMALIZE_GRADIENTS="false",
    SKILL_SP_CHECKPOINT_MODEL_ONLY="0",
    SKILL_SP_SOLVER_SAVE_FREQ="5",
    SKILL_SP_CHECKPOINT_RANKS_PER_BATCH="1",
    SKILL_SP_CHECKPOINT_DROP_FILE_CACHE="1",
    SKILL_SP_KEEP_ACQUISITION_RESULTS="1",
    SKILL_SP_GPU_IDLE_WORKER="0",
    SKILL_SP_TRUST_REMOTE_CODE="0",
    SKILL_SP_VLLM_SERVICE_PORTS="6200 6201 6202 6203",
    VLLM_SERVICE_PORT_BASE="6200",
    RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION=".03",
    SKILL_SP_RAY_SPILL_DIR=str(R / "ray_spill"),
    SKILL_SP_VLLM_SERVICE_GPUS="4 5 6 7",
    SKILL_SP_EXTERNAL_CHUNK_SIZE="256",
    SKILL_SP_MIN_QUESTION_PARSE_RATE=".25",
)
E["SKILL_SP_TRAINER_EXTRA_ARGS"] = (
    "worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true "
    "worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false "
    "worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false "
    "worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false "
    "worker.ref.fsdp.enable_cpu_offload=false trainer.logger=[console]"
)
E["SKILL_SP_FULL_RUN_AUDIT"] = "1"
E.update(
    SKILL_SP_SOLVER_GRADIENT_METHOD="retention_projection",
    SKILL_SP_SOLVER_REWARD_FUNCTION="./examples/reward_function/tool_call.py:compute_accuracy_score",
    SKILL_SP_SOLVER_DISABLE_KL="false",
)

E["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", E["CUDA_VISIBLE_DEVICES"])
for setting in ("SKILL_SP_VLLM_SERVICE_GPUS", "SKILL_SP_VLLM_SERVICE_PORTS", "VLLM_SERVICE_PORT_BASE"):
    if setting in os.environ:
        E[setting] = os.environ[setting]
STATE = {
    "phase": "initializing",
    "started_utc": a.now(),
    "target_round": 5,
    "current_round": 0,
    "completed": [],
    "scope": "full fresh Qwen Q1-Q5/S1-S5",
}


def write():
    a.write(R / "STATUS.json", STATE)


def execute(name, cmd, timeout=43200):
    STATE.update(phase=name, utc=a.now())
    a.phase(name)
    write()
    log = R / f"logs/{name}.log"
    start = time.monotonic()
    with log.open("a" if log.exists() else "w") as f:
        p = subprocess.Popen(cmd, cwd=SRC, env=E, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        STATE.update(pid=p.pid, log=str(log), command=cmd)
        write()
        while p.poll() is None:
            if time.monotonic() - start > timeout:
                os.killpg(p.pid, signal.SIGTERM)
                raise RuntimeError(f"{name} exceeded phase timeout")
            a.write(
                R / "COORDINATOR_HEARTBEAT.json",
                {
                    "phase": name,
                    "pid": p.pid,
                    "utc": a.now(),
                    "elapsed_seconds": round(time.monotonic() - start),
                    "alive": True,
                },
            )
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
    if p.returncode:
        raise RuntimeError(f"{name} exit={p.returncode}: {log}")
    STATE["completed"].append(name)
    write()
    costs = a.read(R / "COSTS.json") if (R / "COSTS.json").exists() else []
    costs.append({"phase": name, "seconds": round(time.monotonic() - start, 2), "utc": a.now()})
    a.write(R / "COSTS.json", costs)
    print("COMPLETE", name, flush=True)


def main():
    R.mkdir(parents=True, exist_ok=True)
    (R / "logs").mkdir(exist_ok=True)
    assert Path(BASE, "config.json").exists(), "QWEN3_4B_MODEL_PATH must be a local model directory"
    write()
    a.write(R / "PROCESS.json", {"pid": os.getpid(), "utc": a.now()})
    for key in list(os.environ):
        if key.startswith("SKILL_SP_") and key not in E:
            del os.environ[key]
    os.environ.update(E)
    from skill_library.retention import benchmark_prompt_keys
    from tool_call.validate_api_bank import validate_api_bank

    validate_api_bank(E["API_BANK_DATA_DIR"])
    # The retention filter excludes both API-Bank and BFCL prompts.
    benchmark_prompt_keys(api_bank_eval_data_dir=E["API_BANK_DATA_DIR"])
    assert not (R / "Skill-SP/models").exists(), "fresh full run must not reuse learned outputs"
    a.write(
        R / "RUN_ENV.json",
        {
            k: v
            for k, v in E.items()
            if k.startswith(("SKILL_SP_", "VLLM_", "API_BANK", "CUDA", "RAY", "STORAGE"))
        },
    )
    for x in ["evaluation", "models", "datasets", "generated_question", "temp_results", "skill_library"]:
        (R / "Skill-SP" / x).mkdir(parents=True, exist_ok=True)
    from experiment_orchestration.full.prepare_prompts import prepare_prompts

    prepare_prompts(E["SKILL_SP_QUESTIONER_PROMPT_DATA"])
    a.write(
        R / "PROTOCOL.json",
        {
            "method": "Qer-maintained retention",
            "rounds": 5,
            "questioner_steps": 5,
            "solver_steps": 15,
            "plastic_target_upper_bound": 8000,
            "plastic_source_ratio": "1:1",
            "retention_capacity": 256,
            "objectives": "Questioner GRPO, Solver accuracy GRPO with KL 0.01 and retention projection",
            "formal_eval": {"temperature": 0, "n": 1, "seed": 0, "max_tokens": 8192},
            "comparison": {"temperature": 1, "n": 8, "seed": 0, "max_tokens": 8192},
        },
    )
    a.write(
        R / "temperature1/REQUEST.json",
        {"enabled": True, "temperature": 1, "num_samples": 8, "seed": 0, "max_tokens": 8192},
    )
    from skill_library.library import ensure_skill_library

    ensure_skill_library(E["SKILL_SP_LIBRARY_PATH"])
    a.write(R / "audit/INITIAL_SKILLS.json", a.read(E["SKILL_SP_LIBRARY_PATH"]))
    execute("base_eval", ["bash", "evaluation/evaluate.bash", BASE, "8192"], timeout=1800)
    a.replay("Base", BASE)
    continue_training()


def continue_training(start_round=1, solver=None, qer=None):
    solver = solver or BASE
    qer = qer or BASE
    os.environ.update(E)
    for i in range(start_round, 6):
        STATE["current_round"] = i
        write()
        qname = f"qwen3-4b-ins_questioner_v{i}"
        sname = f"qwen3-4b-ins_solver_v{i}"
        qmodel = str(R / f"Skill-SP/models/{qname}/global_step_5/actor/huggingface")
        a.write(
            R / f"audit/q{i}_REQUEST.json",
            {
                "questioner_parent": qer,
                "solver_for_reward": solver,
                "expected_model": qmodel,
                "steps": 5,
                "fresh_training": True,
                "utc": a.now(),
            },
        )
        execute(
            f"q{i}",
            [
                "bash",
                "scripts/skill_questioner_train_penalty.sh",
                solver,
                qer,
                qname,
                str(i - 1),
                "8192",
                "8192",
                "8192",
                "16384",
            ],
        )
        qer = a.training(i, "q")
        execute(
            f"s{i}",
            [
                "bash",
                "scripts/skill_solver_train.sh",
                solver,
                qer,
                sname,
                str(i - 1),
                BASE,
                "8192",
                "8192",
                "8192",
                "8192",
                "16384",
            ],
        )
        solver = a.training(i, "s")
        a.replay(f"S{i}", solver)
        a.write(R / f"audit/round{i}/SKILLS_AFTER_ROUND.json", a.read(E["SKILL_SP_LIBRARY_PATH"]))
        a.write(
            R / f"audit/round{i}/ROUND_COMPLETE.json",
            {
                "round": i,
                "new_questioner": qer,
                "new_solver": solver,
                "utc": a.now(),
                "full_generation_training_evolution_complete": True,
            },
        )
    execute("final_temperature1", [PY, "-m", "evaluation.temperature1_queue"], timeout=2400)
    for name in ["Base"] + [f"S{i}" for i in range(1, 6)]:
        assert a.read(R / f"temperature1/{name}_ACCEPTANCE.json")["raw_scores_replayed"]
    execute("final_acceptance", [PY, "full_run_audit.py", "finalize"], timeout=900)
    gpu = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert not gpu.strip(), "GPU compute processes remain after V5"
    a.write(R / "FINALIZE_STATUS.json", {"returncode": 0, "full_new_lineage": True, "utc": a.now()})
    STATE.update(
        phase="finished", utc=a.now(), all_Q1_Q5_and_S1_S5_accepted=True, gpu_compute_processes_remaining=0
    )
    a.phase("finished")
    write()
    print("FULL_FRESH_V5_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    if parser.parse_args().dry_run:
        print(
            json.dumps(
                {
                    "source": str(SRC),
                    "output": str(R),
                    "base": BASE,
                    "comparison": {"temperature": 1, "n": 8, "seed": 0, "max_tokens": 8192},
                    "env": {
                        k: v
                        for k, v in E.items()
                        if k.startswith(("SKILL_SP_", "STORAGE", "API_BANK", "CUDA"))
                    },
                },
                indent=2,
            )
        )
        sys.exit(0)
    try:
        main()
    except BaseException as ex:
        STATE.update(phase="failed", error=str(ex), utc=a.now())
        write()
        raise
