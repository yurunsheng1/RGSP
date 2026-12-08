import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


TRUE_VALUES = {"1", "true", "t", "yes", "y", "on"}
FALSE_VALUES = {"0", "false", "f", "no", "n", "off"}


def env_flag(name: str, *, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    normalized = value.strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean value, got: {value}")


def trust_remote_code_enabled() -> bool:
    return env_flag("SKILL_SP_TRUST_REMOTE_CODE", default=True)


def trust_remote_code_kwargs() -> Dict[str, bool]:
    return {"trust_remote_code": trust_remote_code_enabled()}


def ensure_deep_gemm_warmup_default() -> None:
    os.environ.setdefault("VLLM_DEEP_GEMM_WARMUP", "skip")


def _positive_int_env(name: str) -> int:
    value = os.getenv(name)
    if not value:
        return 0
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got: {value}") from exc
    return parsed if parsed > 0 else 0


def llm_context_kwargs(*, require_enable_env: bool = False) -> Dict[str, Any]:
    ensure_deep_gemm_warmup_default()
    if require_enable_env and os.getenv("SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT", "0") != "1":
        return {}
    kwargs: Dict[str, int] = {}
    max_model_len = _positive_int_env("SKILL_SP_MAX_MODEL_LEN") or _positive_int_env("SKILL_SP_MAX_NUM_BATCHED_TOKENS")
    max_num_batched_tokens = _positive_int_env("SKILL_SP_MAX_NUM_BATCHED_TOKENS")
    if max_model_len:
        kwargs["max_model_len"] = max_model_len
    if max_num_batched_tokens:
        kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    return kwargs


def is_gemma4_model(model_name: Optional[str]) -> bool:
    """Return whether the model itself is Gemma 4.

    A model can live under a Gemma-named experiment directory while actually
    being a Qwen questioner.  Inspect the model's own config first and only
    use the final identifier as a fallback for remote model names.
    """
    if not model_name:
        return False
    model_path = Path(str(model_name))
    config_path = model_path / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text())
        except (OSError, ValueError):
            config = {}
        fields = [config.get("model_type"), *(config.get("architectures") or [])]
        text_config = config.get("text_config") or {}
        fields.extend([text_config.get("model_type"), *(text_config.get("architectures") or [])])
        normalized_fields = " ".join(str(field).lower() for field in fields if field)
        return "gemma4" in normalized_fields or "gemma-4" in normalized_fields

    # For a remote identifier there is no local config to inspect.  Restrict
    # the fallback to the final path component so parent run names cannot
    # accidentally enable the bridge for another model.
    identifier = model_path.name.lower().replace("_", "-")
    return "gemma-4" in identifier or "gemma4" in identifier


def gemma4_vllm_compat_kwargs(model_name: Optional[str] = None) -> Dict[str, Any]:
    """Return the text-only vLLM bridge settings for Gemma 4 Unified.

    The native Gemma 4 path is enabled explicitly for the API-Bank runs.  The
    model is multimodal, but API-Bank only exercises its language path, so the
    compatibility bridge aliases the text architecture and disables MM towers.
    Other models receive no extra vLLM arguments.
    """
    if os.getenv("SKILL_SP_GEMMA4_VLLM_COMPAT", "0") != "1" or not is_gemma4_model(model_name):
        return {}
    install_gemma4_triton_metadata_fix()
    return {
        "hf_overrides": {
            "architectures": ["Gemma4ForConditionalGeneration"],
            "text_config": {
                "allow_global_per_layer_attribute_access": True,
                "eos_token_id": 1,
            },
        },
        "language_model_only": True,
        "attention_config": {"backend": os.getenv("SKILL_SP_GEMMA4_EVAL_ATTENTION_BACKEND", "FLEX_ATTENTION")},
        "enforce_eager": True,
        # E4B shared-KV Triton kernels require synchronous scheduling.
        "async_scheduling": False,
    }


def install_gemma4_triton_metadata_fix() -> None:
    """Size Triton's split-decode scratch buffer from the layer's KV spec.

    vLLM 0.20 reads the model-wide 256 head dim for E4B, including global
    layers with 512-dimensional heads. Small decode batches then overrun the
    split-softmax buffer. Keep the installed package untouched and correct
    the metadata builder only in explicitly enabled Gemma processes.
    """
    if os.getenv("SKILL_SP_GEMMA4_VLLM_COMPAT", "0") != "1":
        return
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadataBuilder
    cls = TritonAttentionMetadataBuilder
    if getattr(cls, "_skillsp_gemma4_headsize_fix", False):
        return
    original = cls.__init__

    def init(self, kv_cache_spec, layer_names, vllm_config, device):
        original(self, kv_cache_spec, layer_names, vllm_config, device)
        head_size = kv_cache_spec.head_size
        if self.headdim != head_size:
            import torch
            old = self.headdim
            self.headdim = head_size
            padded = 1 << (head_size - 1).bit_length()
            self.softmax_segm_output = torch.empty(
                (self.seq_threshold_3D, self.num_heads_q,
                 self.num_par_softmax_segments, padded),
                dtype=torch.float32, device=device)
            print(f"[Gemma4 Triton fix] split-decode buffer head dim {old} -> {head_size}", flush=True)

    cls.__init__ = init
    cls._skillsp_gemma4_headsize_fix = True


def shutdown_vllm_model(model: Any) -> None:
    """Release vLLM's engine-core workers after a short-lived batch job."""
    if model is None:
        return
    try:
        llm_engine = getattr(model, "llm_engine", None)
        engine_core = getattr(llm_engine, "engine_core", None)
        shutdown = getattr(engine_core, "shutdown", None)
        if callable(shutdown):
            shutdown()
    except Exception as exc:  # cleanup must not hide the actual evaluation result
        print(f"Warning: vLLM shutdown failed: {exc}")


def vllm_tensor_parallel_kwargs() -> Dict[str, Any]:
    """Optional tensor-parallel override for short-lived evaluators."""
    raw = os.getenv("SKILL_SP_VLLM_TENSOR_PARALLEL_SIZE", "").strip()
    if not raw:
        return {}
    size = int(raw)
    if size < 1:
        raise ValueError("SKILL_SP_VLLM_TENSOR_PARALLEL_SIZE must be positive")
    return {"tensor_parallel_size": size}


def solver_stop_token_ids(tokenizer: Any) -> list[int]:
    """Return valid assistant-turn terminators exposed by a tokenizer.

    Gemma 4 uses separate tokens for end-of-sequence, end-of-turn, and the
    tool-response handoff.  Exported checkpoints can narrow generation config
    to EOS only, so derive this inference-only stop set from the tokenizer.
    Unknown and padding ids are never accepted as generation terminators.
    """
    token_ids: list[int] = []
    rejected_ids = {
        getattr(tokenizer, "unk_token_id", None),
        getattr(tokenizer, "pad_token_id", None),
        None,
    }

    def add(token_id: Any) -> None:
        if isinstance(token_id, int) and token_id not in rejected_ids and token_id not in token_ids:
            token_ids.append(token_id)

    add(getattr(tokenizer, "eos_token_id", None))
    add(getattr(tokenizer, "eot_token_id", None))
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        for token in ("<turn|>", "<|tool_response>", "<eos>"):
            add(convert(token))
    if not token_ids:
        raise RuntimeError("Tokenizer does not expose a valid non-UNK, non-PAD stop token.")
    return token_ids
