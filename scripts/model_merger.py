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

import argparse
import inspect
import json
import os
import re
import sys
from glob import glob
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.distributed._tensor import DTensor, Placement, Shard
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoModelForTokenClassification,
    PretrainedConfig,
    PreTrainedModel,
)

from verl.utils.transformers_compat import (
    copy_remote_code_files_from_config_json,
    ensure_remote_modeling_import_compat,
    trust_remote_code_enabled,
)


def load_checkpoint_shard(path: str):
    # These FSDP shards contain float32 weights. Mapping all shards while
    # casting retains both the complete file cache and bfloat16 copies.
    # Owned storage can be released per tensor, and each read's cache is
    # dropped before the next shard is read.
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=False)
    if hasattr(os, "posix_fadvise"):
        with open(path, "rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return state


def merge_by_placement(tensors: List[torch.Tensor], placement: Placement):
    if placement.is_replicate():
        return tensors[0]
    elif placement.is_partial():
        raise NotImplementedError("Partial placement is not supported yet")
    elif placement.is_shard():
        return torch.cat(tensors, dim=placement.dim).contiguous()
    else:
        raise ValueError(f"Unsupported placement: {placement}")


def merge_unplaced_tensors(
    key: str,
    tensors: List[torch.Tensor],
    expected_shape: Optional[torch.Size] = None,
) -> torch.Tensor:
    first = tensors[0]
    if expected_shape is not None and all(tensor.shape == expected_shape for tensor in tensors):
        for rank, tensor in enumerate(tensors[1:], start=1):
            if not torch.equal(first, tensor):
                raise RuntimeError(f"Replicated tensor {key} differs at rank {rank}.")
        return first

    # Preserve the legacy fallback for checkpoint-only keys that are not in the
    # Hugging Face model state dict. Scalars are replicated; other tensors are
    # assumed to be sharded along dim 0.
    if expected_shape is None:
        if first.dim() == 0:
            for rank, tensor in enumerate(tensors[1:], start=1):
                if tensor.dim() != 0 or not torch.equal(first, tensor):
                    raise RuntimeError(f"Replicated scalar tensor {key} differs at rank {rank}.")
            return first
        return torch.cat(tensors, dim=0)

    if first.dim() == 0:
        raise RuntimeError(f"Scalar tensor {key} does not match expected shape {expected_shape}.")

    merged = torch.cat(tensors, dim=0)
    if expected_shape is not None and merged.shape != expected_shape:
        raise RuntimeError(
            f"Merged tensor {key} has shape {tuple(merged.shape)}, expected {tuple(expected_shape)}."
        )
    return merged


def validate_merged_state_dict_shapes(
    state_dict: Dict[str, torch.Tensor],
    expected_shapes: Dict[str, torch.Size],
) -> None:
    mismatches = [
        (key, tuple(tensor.shape), tuple(expected_shapes[key]))
        for key, tensor in state_dict.items()
        if key in expected_shapes and tensor.shape != expected_shapes[key]
    ]
    if mismatches:
        details = ", ".join(
            f"{key}: merged={merged_shape}, expected={expected_shape}"
            for key, merged_shape, expected_shape in mismatches[:10]
        )
        raise RuntimeError(f"Merged checkpoint contains shape mismatches: {details}")


def upload_model_to_huggingface(local_path: str, remote_path: str):
    # Push to hugging face
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=remote_path, private=False, exist_ok=True)
    api.upload_folder(repo_id=remote_path, folder_path=local_path, repo_type="model")


def get_save_pretrained_kwargs(
    model: PreTrainedModel,
    config: PretrainedConfig,
    state_dict: Dict[str, torch.Tensor],
):
    kwargs = {"state_dict": state_dict}
    if getattr(config, "model_type", None) != "mistral3":
        return kwargs

    if "save_original_format" in inspect.signature(model.save_pretrained).parameters:
        # vLLM 0.20 maps the Transformers 5 Mistral3 runtime names
        # (`model.language_model.*`). The legacy/original format inserts an
        # extra `model` segment and fails to load after checkpoint merging.
        kwargs["save_original_format"] = False
    return kwargs


def get_from_config_kwargs(config: PretrainedConfig, *, trust_remote_code: bool):
    kwargs = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": trust_remote_code,
    }
    if getattr(config, "model_type", None) == "minicpm":
        kwargs["attn_implementation"] = "sdpa"
    return kwargs


def normalize_minicpm_tied_weight_keys_for_save(model: PreTrainedModel, config: PretrainedConfig) -> None:
    if getattr(config, "model_type", None) != "minicpm":
        return

    normalized = 0
    for module in model.modules():
        tied_weight_keys = getattr(module, "_tied_weights_keys", None)
        if not tied_weight_keys or hasattr(tied_weight_keys, "keys"):
            continue
        if isinstance(tied_weight_keys, str):
            tied_weight_keys = [tied_weight_keys]
        elif not isinstance(tied_weight_keys, (list, tuple, set)):
            raise TypeError(
                "MiniCPM _tied_weights_keys must be dict-like or a sequence of patterns, "
                f"got {type(tied_weight_keys).__name__}."
            )
        module._tied_weights_keys = dict.fromkeys(tied_weight_keys)
        normalized += 1

    if normalized:
        print(f"Normalized MiniCPM tied-weight metadata for Transformers save: {normalized} modules.")


def auto_model_supports_config(auto_class, config: PretrainedConfig) -> bool:
    model_mapping = getattr(auto_class, "_model_mapping", None)
    if model_mapping is None:
        return False
    return type(config) in model_mapping.keys()


def is_gemma4_config(config: PretrainedConfig) -> bool:
    return getattr(config, "model_type", None) in ("gemma4", "gemma4_unified")


def get_gemma4_shared_kv_layer_targets(config: PretrainedConfig) -> List[Tuple[int, int]]:
    if not is_gemma4_config(config):
        return []

    text_config = config.text_config
    num_hidden_layers = text_config.num_hidden_layers
    num_kv_shared_layers = text_config.num_kv_shared_layers
    if num_kv_shared_layers <= 0:
        return []

    first_shared_layer = num_hidden_layers - num_kv_shared_layers
    layer_types = text_config.layer_types
    if first_shared_layer <= 0 or len(layer_types) != num_hidden_layers:
        raise RuntimeError(
            "Invalid Gemma4 KV-sharing config: "
            f"num_hidden_layers={num_hidden_layers}, "
            f"num_kv_shared_layers={num_kv_shared_layers}, "
            f"layer_types={len(layer_types)}."
        )

    targets = []
    non_shared_layer_types = layer_types[:first_shared_layer]
    for layer_idx in range(first_shared_layer, num_hidden_layers):
        layer_type = layer_types[layer_idx]
        try:
            reverse_idx = non_shared_layer_types[::-1].index(layer_type)
        except ValueError as exc:
            raise RuntimeError(
                f"Gemma4 shared-KV layer {layer_idx} has no non-shared {layer_type!r} source layer."
            ) from exc
        target_idx = first_shared_layer - 1 - reverse_idx
        targets.append((layer_idx, target_idx))
    return targets


def get_gemma4_shared_kv_weight_names(config: PretrainedConfig, layer_idx: int) -> Tuple[str, ...]:
    text_config = config.text_config
    weight_names = ["k_proj.weight", "k_norm.weight"]
    uses_k_as_v = text_config.attention_k_eq_v and text_config.layer_types[layer_idx] != "sliding_attention"
    if not uses_k_as_v:
        weight_names.append("v_proj.weight")
    return tuple(weight_names)


def materialize_gemma4_shared_kv_weights(
    state_dict: Dict[str, torch.Tensor],
    config: PretrainedConfig,
) -> None:
    targets = get_gemma4_shared_kv_layer_targets(config)
    if not targets:
        return

    layers_prefix = "model.language_model.layers"
    copied_keys = []
    for layer_idx, target_idx in targets:
        for weight_name in get_gemma4_shared_kv_weight_names(config, layer_idx):
            source_key = f"{layers_prefix}.{target_idx}.self_attn.{weight_name}"
            destination_key = f"{layers_prefix}.{layer_idx}.self_attn.{weight_name}"
            if destination_key in state_dict:
                continue
            if source_key not in state_dict:
                raise RuntimeError(
                    f"Cannot materialize Gemma4 shared-KV weight {destination_key}: "
                    f"source {source_key} is missing."
                )
            state_dict[destination_key] = state_dict[source_key].clone()
            copied_keys.append(destination_key)

    print(f"Materialized {len(copied_keys)} Gemma4 shared-KV weights for vLLM.")


def get_saved_weight_keys(hf_path: str) -> List[str]:
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = os.path.join(hf_path, index_name)
        if os.path.exists(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)
            weight_map = index.get("weight_map", {})
            if not isinstance(weight_map, dict) or not weight_map:
                raise RuntimeError(f"Invalid checkpoint index: {index_path}")
            return sorted(weight_map)

    safetensor_paths = sorted(glob(os.path.join(hf_path, "*.safetensors")))
    if safetensor_paths:
        from safetensors import safe_open

        keys = []
        for safetensor_path in safetensor_paths:
            with safe_open(safetensor_path, framework="pt", device="cpu") as f:
                keys.extend(f.keys())
        return sorted(keys)

    raise RuntimeError(f"No safetensors checkpoint or checkpoint index found in {hf_path}.")


def validate_saved_checkpoint_for_vllm(hf_path: str, config: PretrainedConfig) -> None:
    model_type = getattr(config, "model_type", None)
    if model_type == "gemma4":
        keys = set(get_saved_weight_keys(hf_path))
        layers_prefix = "model.language_model.layers"
        required_keys = {
            f"{layers_prefix}.{layer_idx}.self_attn.{weight_name}"
            for layer_idx, _ in get_gemma4_shared_kv_layer_targets(config)
            for weight_name in get_gemma4_shared_kv_weight_names(config, layer_idx)
        }
        missing_keys = sorted(required_keys - keys)
        if missing_keys:
            examples = ", ".join(missing_keys[:3])
            raise RuntimeError(
                "Saved Gemma4 checkpoint is missing shared-KV weights required by vLLM 0.20. "
                f"Examples: {examples}"
            )
        print(f"Validated Gemma4 shared-KV checkpoint keys: {len(required_keys)} tensors.")
        return

    if model_type != "mistral3":
        return

    keys = get_saved_weight_keys(hf_path)
    bad_prefix = "model.language_model.model."
    bad_keys = [key for key in keys if key.startswith(bad_prefix)]
    if bad_keys:
        examples = ", ".join(bad_keys[:3])
        raise RuntimeError(
            "Saved Mistral3 checkpoint uses legacy language-model key format "
            f"({bad_prefix}*), which vLLM 0.20 cannot load. Example keys: {examples}"
        )

    required_key = "model.language_model.embed_tokens.weight"
    if required_key not in keys:
        examples = ", ".join(keys[:5])
        raise RuntimeError(
            f"Saved Mistral3 checkpoint is missing {required_key!r}; "
            f"first saved keys: {examples}"
        )

    print(f"Validated Mistral3 checkpoint keys for vLLM: {len(keys)} tensors.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", required=True, type=str, help="The path for your saved model")
    parser.add_argument("--hf_upload_path", default=False, type=str, help="The path of the huggingface repo to upload")
    args = parser.parse_args()
    local_dir: str = args.local_dir

    assert not local_dir.endswith("huggingface"), "The local_dir should not end with huggingface."

    # copy rank zero to find the shape of (dp, fsdp)
    rank = 0
    world_size = 0
    for filename in os.listdir(local_dir):
        match = re.match(r"model_world_size_(\d+)_rank_0\.pt", filename)
        if match:
            world_size = match.group(1)
            break

    assert world_size, "No model file with the proper format."

    rank0_weight_path = os.path.join(local_dir, f"model_world_size_{world_size}_rank_{rank}.pt")
    state_dict = load_checkpoint_shard(rank0_weight_path)
    pivot_key = sorted(state_dict.keys())[0]
    weight = state_dict[pivot_key]
    if isinstance(weight, DTensor):
        # get sharding info
        device_mesh = weight.device_mesh
        mesh = device_mesh.mesh
        mesh_dim_names = device_mesh.mesh_dim_names
    else:
        # for non-DTensor
        mesh = np.array([int(world_size)], dtype=np.int64)
        mesh_dim_names = ("fsdp",)

    print(f"Got device mesh {mesh}, mesh_dim_names {mesh_dim_names}")

    assert mesh_dim_names in (("fsdp",), ("ddp", "fsdp")), f"Unsupported mesh_dim_names {mesh_dim_names}."

    if "tp" in mesh_dim_names:
        # fsdp * tp
        total_shards = mesh.shape[-1] * mesh.shape[-2]
        mesh_shape = (mesh.shape[-2], mesh.shape[-1])
    else:
        # fsdp
        total_shards = mesh.shape[-1]
        mesh_shape = (mesh.shape[-1],)

    print(f"Processing {total_shards} model shards in total.")
    model_state_dict_lst = []
    model_state_dict_lst.append(state_dict)
    model_state_dict_lst.extend([""] * (total_shards - 1))

    def process_one_shard(rank, model_state_dict_lst):
        model_path = os.path.join(local_dir, f"model_world_size_{world_size}_rank_{rank}.pt")
        state_dict = load_checkpoint_shard(model_path)
        model_state_dict_lst[rank] = state_dict
        return state_dict

    with ThreadPoolExecutor(max_workers=1) as executor:
        for rank in range(1, total_shards):
            executor.submit(process_one_shard, rank, model_state_dict_lst)

    state_dict: Dict[str, List[torch.Tensor]] = {}
    param_placements: Dict[str, List[Placement]] = {}
    keys = set(model_state_dict_lst[0].keys())
    for key in keys:
        state_dict[key] = []
        for model_state_dict in model_state_dict_lst:
            try:
                tensor = model_state_dict.pop(key)
            except Exception:
                print(f"Cannot find key {key} in rank {rank}.")

            if isinstance(tensor, DTensor):
                state_dict[key].append(tensor._local_tensor.bfloat16())
                placements = tuple(tensor.placements)
                # replicated placement at ddp dimension can be discarded
                if mesh_dim_names[0] == "ddp":
                    placements = placements[1:]

                if key not in param_placements:
                    param_placements[key] = placements
                else:
                    assert param_placements[key] == placements
            else:
                state_dict[key].append(tensor.bfloat16())

    del model_state_dict_lst, model_state_dict, weight, tensor

    hf_path = os.path.join(local_dir, "huggingface")
    trust_remote_code = trust_remote_code_enabled()
    ensure_remote_modeling_import_compat()
    copied_remote_code = copy_remote_code_files_from_config_json(hf_path)
    if copied_remote_code:
        print(f"Copied remote-code files for checkpoint merge: {copied_remote_code}.")
    config: PretrainedConfig = AutoConfig.from_pretrained(hf_path, trust_remote_code=trust_remote_code)
    architectures: List[str] = getattr(config, "architectures", ["Unknown"])

    if "ForTokenClassification" in architectures[0]:
        AutoClass = AutoModelForTokenClassification
    elif is_gemma4_config(config) and auto_model_supports_config(AutoModelForMultimodalLM, config):
        AutoClass = AutoModelForMultimodalLM
    elif "ForCausalLM" in architectures[0]:
        AutoClass = AutoModelForCausalLM
    elif auto_model_supports_config(AutoModelForImageTextToText, config):
        AutoClass = AutoModelForImageTextToText
    else:
        raise NotImplementedError(f"Unknown architecture {architectures}.")

    with torch.device("meta"):
        model: PreTrainedModel = AutoClass.from_config(
            config,
            **get_from_config_kwargs(config, trust_remote_code=trust_remote_code),
        )

    assert isinstance(model, PreTrainedModel)
    expected_shapes = {key: tensor.shape for key, tensor in model.state_dict().items()}

    for key in sorted(state_dict):
        if not isinstance(state_dict[key], list):
            print(f"No need to merge key {key}")
            continue

        if key in param_placements:
            # merge shards
            placements: Tuple[Shard] = param_placements[key]
            if len(mesh_shape) == 1:
                # 1-D list, FSDP without TP
                assert len(placements) == 1
                shards = state_dict[key]
                state_dict[key] = merge_by_placement(shards, placements[0])
            else:
                # 2-D list, FSDP + TP
                raise NotImplementedError("FSDP + TP is not supported yet.")
        else:
            state_dict[key] = merge_unplaced_tensors(key, state_dict[key], expected_shapes.get(key))

    print("Merge completed.")
    validate_merged_state_dict_shapes(state_dict, expected_shapes)
    materialize_gemma4_shared_kv_weights(state_dict, config)
    model.to_empty(device="cpu")
    normalize_minicpm_tied_weight_keys_for_save(model, config)

    print(f"Saving model to {hf_path}...")
    model.save_pretrained(hf_path, **get_save_pretrained_kwargs(model, config, state_dict))
    validate_saved_checkpoint_for_vllm(hf_path, config)
    del state_dict, model

    if args.hf_upload_path:
        upload_model_to_huggingface(hf_path, args.hf_upload_path)
