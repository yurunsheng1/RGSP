"""Compatibility helpers for vLLM API and runtime differences."""

import inspect
import os


DEEP_GEMM_WARMUP_MODES = {"skip", "full", "relax"}


def configure_deep_gemm_warmup(mode):
    """Configure vLLM's DeepGEMM warmup before engine processes start."""
    if mode not in DEEP_GEMM_WARMUP_MODES:
        choices = ", ".join(sorted(DEEP_GEMM_WARMUP_MODES))
        raise ValueError(f"DeepGEMM warmup mode must be one of {choices}; got {mode!r}")
    os.environ["VLLM_DEEP_GEMM_WARMUP"] = mode


def is_writable_attribute(instance, name):
    """Return whether an existing attribute can be assigned safely."""
    descriptor = inspect.getattr_static(type(instance), name, None)
    return not isinstance(descriptor, property) or descriptor.fset is not None


def get_tensor_model_parallel_device_group(parallel_state):
    """Return the TP device process group across vLLM API versions."""
    if hasattr(parallel_state, "get_tp_group"):
        coordinator = parallel_state.get_tp_group()
    elif hasattr(parallel_state, "get_tensor_model_parallel_group"):
        coordinator = parallel_state.get_tensor_model_parallel_group()
    else:
        raise AttributeError(
            "vLLM parallel_state exposes neither get_tp_group nor "
            "get_tensor_model_parallel_group"
        )

    return coordinator.device_group


def apply_hf_to_vllm_mapper(model, weights):
    """Apply a vLLM model's Hugging Face weight-name mapping when present."""
    mapper = getattr(model, "hf_to_vllm_mapper", None)
    return mapper.apply(weights) if mapper is not None else weights
