"""Gemma 4 architecture compatibility; no changes to Qwen optimization."""
import json
from pathlib import Path


def is_gemma4_model(model):
    config = Path(str(model)) / 'config.json'
    if not config.is_file():
        return False
    return json.loads(config.read_text()).get('model_type') in ('gemma4', 'gemma4_unified')


def format_prompt_environment(model, solver_format='last_table'):
    """Select Gemma's answer profile by model config, not inherited flags.

    Explicit JSON remains available for legacy comparisons. Non-Gemma models
    always disable both Gemma flags, even when the calling shell is stale.
    """
    if not is_gemma4_model(model):
        return {'SKILL_SP_GEMMA4_NATIVE': '0', 'SKILL_SP_GEMMA4_SOLVER_FORMAT': 'json'}
    if solver_format not in ('json', 'last_table'):
        raise ValueError('Gemma Solver format must be json or last_table')
    return {'SKILL_SP_GEMMA4_NATIVE': '1', 'SKILL_SP_GEMMA4_SOLVER_FORMAT': solver_format}


def trainer_overrides():
    # Gemma E4B uses 256-d sliding heads and 512-d global heads. FA2 supports
    # the former, not the latter; preserve the native dense masks and use the
    # existing layer-aware adapter. Do not change the FP32 master or optimizer.
    return ('worker.actor.model.freeze_vision_tower=true '
            'worker.actor.model.attn_implementation=gemma4_mixed_fa2_sdpa '
            'worker.actor.padding_free=false worker.actor.ulysses_sequence_parallel_size=1 '
            'worker.actor.fsdp.torch_dtype=fp32 worker.rollout.dtype=bf16 '
            'worker.rollout.limit_images=0')


def cache_environment(run):
    """Keep all native compiler caches on the run's checkpoint filesystem.

    Triton does not consult XDG_CACHE_HOME, so setting that alone still writes
    kernels to ~/.triton and can exhaust the shared home quota.
    """
    cache = Path(run).resolve() / 'runtime_cache'
    return {
        'VLLM_CACHE_ROOT': str(cache / 'vllm'),
        'XDG_CACHE_HOME': str(cache),
        'FLASHINFER_WORKSPACE_BASE': str(cache / 'flashinfer'),
        'TRITON_CACHE_DIR': str(cache / 'triton'),
        'CUDA_CACHE_PATH': str(cache / 'cuda'),
        'TORCHINDUCTOR_CACHE_DIR': str(cache / 'torchinductor'),
        'PYTHONDONTWRITEBYTECODE': '1',
    }
