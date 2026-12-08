"""Project-local native Ministral settings; never alter the Qwen environment."""
import json
from pathlib import Path


def is_ministral3_model(model):
    path = Path(model) / 'config.json'
    if not path.is_file():
        return False
    config = json.loads(path.read_text())
    return ((config.get('text_config') or {}).get('model_type') == 'ministral3'
            or config.get('model_type') == 'ministral3')


def format_prompt_environment(model):
    """Derive isolation from model config, never a stale launcher/model label."""
    native = is_ministral3_model(model)
    return {'SKILL_SP_MINISTRAL_NATIVE': '1' if native else '0',
            'SKILL_SP_MINISTRAL_FORMAT_PROMPTS': '1' if native else '0',
            'SKILL_SP_MINISTRAL_SOLVER_FORMAT': 'last_table' if native else 'json'}


def trainer_overrides():
    # Same text policy and objectives; keep the unused vision tower frozen.
    return ('worker.actor.model.freeze_vision_tower=true '
            'worker.actor.model.attn_implementation=sdpa '
            'worker.actor.padding_free=false '
            'worker.actor.ulysses_sequence_parallel_size=1 '
            'worker.actor.fsdp.torch_dtype=bf16 worker.rollout.dtype=bf16 '
            'worker.rollout.limit_images=0')
