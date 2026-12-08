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

from typing import Optional, Tuple

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import flash_attention_mask, sdpa_mask

from .flash_attention_utils import flash_attention_forward


GEMMA4_MIXED_ATTENTION = "gemma4_mixed_fa2_sdpa"
GEMMA4_LEGACY_MIXED_ATTENTION = "gemma4_mixed_flash_attention_2"


def gemma4_mixed_attention_mask(
    *args,
    local_size: Optional[int] = None,
    use_vmap: bool = False,
    **kwargs,
):
    """Use FA2-style masks for plain sliding-window layers and SDPA masks otherwise."""
    if local_size is not None and not use_vmap:
        return flash_attention_mask(*args, local_size=local_size, use_vmap=use_vmap, **kwargs)
    return sdpa_mask(*args, local_size=local_size, use_vmap=use_vmap, **kwargs)


def _can_use_flash_attention_2(
    module: torch.nn.Module,
    attention_mask: Optional[torch.Tensor],
) -> bool:
    head_dim = getattr(module, "head_dim", None)
    if not getattr(module, "is_causal", True):
        return False
    if not getattr(module, "is_sliding", False) or head_dim is None or head_dim > 256:
        return False
    return attention_mask is None or attention_mask.dim() == 2


def gemma4_mixed_flash_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    sliding_window: Optional[int] = None,
    softcap: Optional[float] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    if _can_use_flash_attention_2(module, attention_mask):
        return flash_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
            **kwargs,
        )

    if softcap is not None:
        raise ValueError("Gemma4 mixed FA2/SDPA cannot apply attention softcap on SDPA fallback layers.")

    kwargs.pop("sliding_window", None)
    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        **kwargs,
    )
