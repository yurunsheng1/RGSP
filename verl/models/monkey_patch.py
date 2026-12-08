# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

from .transformers.gemma4_mixed_attention import (
    GEMMA4_LEGACY_MIXED_ATTENTION,
    GEMMA4_MIXED_ATTENTION,
    gemma4_mixed_attention_mask,
    gemma4_mixed_flash_attention_forward,
)
from .transformers.flash_attention_utils import flash_attention_forward
from .transformers.qwen2_vl import qwen2_vl_attn_forward


def normalize_gemma4_mixed_attention_name(attn_implementation: str) -> str:
    if attn_implementation == GEMMA4_LEGACY_MIXED_ATTENTION:
        return GEMMA4_MIXED_ATTENTION
    return attn_implementation


def register_gemma4_mixed_attention() -> None:
    ALL_ATTENTION_FUNCTIONS.register(GEMMA4_MIXED_ATTENTION, gemma4_mixed_flash_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(GEMMA4_MIXED_ATTENTION, gemma4_mixed_attention_mask)


def apply_ulysses_patch(model_type: str) -> None:
    if model_type in ("llama", "gemma", "gemma2", "gemma4_unified", "mistral", "qwen2", "qwen3", "qwen3_moe"):
        ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = flash_attention_forward
    elif model_type in ("qwen2_vl", "qwen2_5_vl"):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLFlashAttention2
        from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLFlashAttention2

        Qwen2VLFlashAttention2.forward = qwen2_vl_attn_forward
        Qwen2_5_VLFlashAttention2.forward = qwen2_vl_attn_forward
    else:
        raise NotImplementedError(f"Model architecture {model_type} is not supported yet.")
