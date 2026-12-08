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

import math
import os
from glob import glob
from collections import defaultdict
from io import BytesIO
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from datasets import Dataset as HFDataset
from datasets import DatasetDict, load_dataset, load_from_disk
from jinja2 import Template
from PIL import Image
from PIL.Image import Image as ImageObject
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

from ..models.transformers.qwen2_vl import get_rope_index
from . import torch_functional as VF

import json
import random

_HF_METADATA_JSON_FILES = {"dataset_info.json", "dataset_infos.json", "dataset_dict.json", "state.json"}


def collate_fn(features: List[Dict[str, Any]]) -> Dict[str, Any]:
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)
    for feature in features:
        for key, value in feature.items():
            if isinstance(value, torch.Tensor):
                tensors[key].append(value)
            else:
                non_tensors[key].append(value)

    for key, value in tensors.items():
        tensors[key] = torch.stack(value, dim=0)

    # All samples retain every valid token and its original position ID.
    # A compact copy prevents views from retaining the full padded storage.
    if (os.getenv("SKILL_SP_COMPACT_PROMPT_PADDING", "0") == "1"
        and os.getenv("SKILL_SP_DYNAMIC_SAMPLING", "0") != "1"
        and "attention_mask" in tensors):
        mask = tensors["attention_mask"]
        if mask.ndim == 2:
            used_columns = mask.bool().any(dim=0).nonzero(as_tuple=False)
            first = int(used_columns[0, 0]) if used_columns.numel() else max(0, mask.shape[-1] - 1)
            if first:
                for name in ("input_ids", "attention_mask", "position_ids"):
                    if name in tensors:
                        tensors[name] = tensors[name][..., first:].clone()

    for key, value in non_tensors.items():
        array = np.empty(len(value), dtype=object)
        array[:] = value
        non_tensors[key] = array

    return {**tensors, **non_tensors}



def process_image(image: Union[Dict[str, Any], ImageObject, str], min_pixels: int, max_pixels: int) -> ImageObject:
    if isinstance(image, str):
        image = Image.open(image)
    elif isinstance(image, dict):
        image = Image.open(BytesIO(image["bytes"]))
    elif isinstance(image, bytes):
        image = Image.open(BytesIO(image))

    if (image.width * image.height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if (image.width * image.height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if image.mode != "RGB":
        image = image.convert("RGB")

    return image


def _collect_files(data_path: str, data_split: str, extension: str) -> List[str]:
    split_patterns = [
        os.path.join(data_path, f"{data_split}-*.{extension}"),
        os.path.join(data_path, "**", f"{data_split}-*.{extension}"),
    ]
    matched_files = []
    for pattern in split_patterns:
        matched_files.extend(glob(pattern, recursive=True))

    if matched_files:
        return sorted(set(os.path.abspath(path) for path in matched_files))

    fallback_patterns = [
        os.path.join(data_path, f"*.{extension}"),
        os.path.join(data_path, "**", f"*.{extension}"),
    ]
    for pattern in fallback_patterns:
        matched_files.extend(glob(pattern, recursive=True))

    return sorted(set(os.path.abspath(path) for path in matched_files))


def _collect_parquet_files(data_path: str, data_split: str) -> List[str]:
    return _collect_files(data_path, data_split, "parquet")


def _collect_json_files(data_path: str, data_split: str) -> List[str]:
    files = _collect_files(data_path, data_split, "json") + _collect_files(data_path, data_split, "jsonl")
    return [path for path in files if os.path.basename(path) not in _HF_METADATA_JSON_FILES]


def _is_git_lfs_pointer(file_path: str) -> bool:
    try:
        with open(file_path, "rb") as f:
            header = f.read(128)
    except OSError:
        return False

    return header.startswith(b"version https://git-lfs.github.com/spec/v1")


def _is_saved_hf_dataset(data_path: str) -> bool:
    return (
        os.path.exists(os.path.join(data_path, "dataset_dict.json"))
        or os.path.exists(os.path.join(data_path, "state.json"))
    )


def _load_local_dataset(data_path: str, data_split: str):
    api_bank_marker = os.path.join(data_path, "level-1-api_processed.json")
    if os.path.exists(api_bank_marker):
        from tool_call.api_bank import load_api_bank_records

        records = load_api_bank_records(data_dir=data_path)
        for record in records:
            record["answer"] = json.dumps(record["answer"], ensure_ascii=False, sort_keys=True)
        print(f"Loading normalized API-Bank dataset from {data_path} (records={len(records)})")
        return HFDataset.from_list(records)

    parquet_files = _collect_parquet_files(data_path, data_split)
    if parquet_files:
        lfs_pointer_files = [path for path in parquet_files if _is_git_lfs_pointer(path)]
        if lfs_pointer_files:
            raise ValueError(
                "Detected Git LFS pointer files instead of real parquet shards under "
                f"{data_path}: {lfs_pointer_files}. Run `git lfs pull` or switch this "
                "dataset path to a remote HF dataset such as `hf://...`."
            )
        print(
            f"Loading local parquet dataset from {data_path} "
            f"(split={data_split}, files={len(parquet_files)})"
        )
        return load_dataset("parquet", data_files={data_split: parquet_files}, split=data_split)

    if _is_saved_hf_dataset(data_path):
        print(f"Loading local dataset from disk at {data_path} (split={data_split})")
        dataset = load_from_disk(data_path)
        if isinstance(dataset, DatasetDict):
            return dataset[data_split]
        return dataset

    json_files = _collect_json_files(data_path, data_split)
    if json_files:
        print(
            f"Loading local JSON dataset from {data_path} "
            f"(split={data_split}, files={len(json_files)})"
        )
        return load_dataset("json", data_files={data_split: json_files}, split=data_split)

    raise ValueError(
        f"No parquet, JSON, or saved Hugging Face dataset found under local dataset path: {data_path}. "
        "If this is a dataset repo checkout, make sure the split data files were downloaded."
    )


class RLHFDataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
        prompt_key: str = "prompt",
        system_key: str = "system",
        answer_key: str = "answer",
        image_key: str = "images",
        max_prompt_length: int = 16384,
        truncation: str = "error",
        format_prompt: Optional[str] = None,
        max_pixels: Optional[int] = None,
        min_pixels: Optional[int] = None,
        filter_overlong_prompts: bool = True,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.prompt_key = prompt_key
        self.system_key = system_key
        self.answer_key = answer_key
        self.image_key = image_key
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.filter_overlong_prompts = filter_overlong_prompts
        self._skill_library_path = None
        self._skill_library_cache = None

        if "@" in data_path:
            data_path, data_split = data_path.rsplit("@", 1)
        else:
            data_split = "train"

        if data_path.startswith("hf://"):
            remote_dataset = data_path[len("hf://") :]
            print(f"Force loading remote dataset {remote_dataset} (split={data_split})")
            self.dataset = load_dataset(remote_dataset, split=data_split)
        elif os.path.isdir(data_path):
            self.dataset = _load_local_dataset(data_path, data_split)
        elif os.path.isfile(data_path):
            extension = os.path.splitext(data_path)[1].lower()
            if extension in {".json", ".jsonl"} and os.path.basename(data_path).startswith("level-") and "api_processed" in os.path.basename(data_path):
                from tool_call.api_bank import load_api_bank_records

                level = os.path.basename(data_path).split("-")[1]
                records = load_api_bank_records(levels=(level,), data_dir=os.path.dirname(data_path))
                for record in records:
                    record["answer"] = json.dumps(record["answer"], ensure_ascii=False, sort_keys=True)
                print(f"Loading normalized API-Bank file {data_path} (records={len(records)})")
                self.dataset = HFDataset.from_list(records)
            elif extension in {".json", ".jsonl"}:
                print(f"Loading local JSON file {data_path} (split={data_split})")
                self.dataset = load_dataset("json", data_files={data_split: data_path}, split=data_split)
            else:
                print(f"Loading local parquet file {data_path} (split={data_split})")
                self.dataset = load_dataset("parquet", data_files={data_split: data_path}, split=data_split)
        else:
            # load remote dataset from huggingface hub
            print(f"Loading remote dataset {data_path} (split={data_split})")
            self.dataset = load_dataset(data_path, split=data_split)

        self.format_prompt = None
        if format_prompt:
            with open(format_prompt, encoding="utf-8") as f:
                self.format_prompt = f.read()

        if self.filter_overlong_prompts:
            # Avoid transient/corrupted Arrow cache files on shared storage by
            # keeping the filter result in memory instead of materializing an
            # intermediate cache shard on disk.
            self.dataset = self.dataset.filter(
                self._filter_overlong_prompts,
                desc="Filtering overlong prompts",
                keep_in_memory=True,
                load_from_cache_file=False,
            )

    def _sample_skill_for_prompt(self) -> Dict[str, Any]:
        from skill_library.library import default_skill_library_path, ensure_skill_library, load_skill_library, sample_skill
        from skill_library.package_library import load_generation_skill_library

        library_path = os.getenv("SKILL_SP_LIBRARY_PATH") or default_skill_library_path()
        current_iteration = int(os.getenv("SKILL_SP_ITERATION", "0"))
        tau = float(os.getenv("SKILL_SP_TAU", "1.0"))
        use_quality = os.getenv("SKILL_SP_USE_QUALITY", "1") != "0"
        use_exploration = os.getenv("SKILL_SP_USE_EXPLORATION", "1") != "0"
        use_decay = os.getenv("SKILL_SP_USE_DECAY", "0") == "1"

        if self._skill_library_cache is None or self._skill_library_path != library_path:
            ensure_skill_library(library_path)
            self._skill_library_cache = load_generation_skill_library(library_path)
            self._skill_library_path = library_path

        return sample_skill(
            self._skill_library_cache,
            current_iteration=current_iteration,
            tau=tau,
            use_quality=use_quality,
            use_exploration=use_exploration,
            use_decay=use_decay,
            router_mode=os.getenv("SKILL_SP_ROUTER_MODE", "heuristic"),
            router_state_path=os.getenv("SKILL_SP_ROUTER_STATE_PATH") or None,
            library_path=library_path,
        )

    @staticmethod
    def _clamp_probability(value: str, default: float) -> float:
        try:
            probability = float(value)
        except (TypeError, ValueError):
            probability = default
        if not math.isfinite(probability):
            probability = default
        return max(0.0, min(1.0, probability))

    @staticmethod
    def _parse_int(value: str, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _use_skill_questioner_prompt(
        self,
        index: Optional[int],
        ratio_env: str = "SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO",
        seed_env: str = "SKILL_SP_QUESTIONER_MIX_SEED",
    ) -> bool:
        ratio = self._clamp_probability(os.getenv(ratio_env, "0.5"), 0.5)
        if ratio <= 0:
            return False
        if ratio >= 1:
            return True
        seed = self._parse_int(os.getenv(seed_env, "1"), 1)
        if index is None:
            return random.random() < ratio
        return random.Random(seed + int(index)).random() < ratio

    def _sample_logical_skill_for_prompt(self) -> Dict[str, Any]:
        from logical_reasoning.curriculum import sample_logical_skill
        from logical_reasoning.skills import (
            ensure_logical_skill_library,
            load_logical_skill_library,
        )

        current_iteration = int(os.getenv("SKILL_SP_ITERATION", "0"))
        tau = float(os.getenv("SKILL_SP_TAU", "1.0"))
        if self._skill_library_cache is None:
            library_path = os.getenv("LOGICAL_SKILL_SP_LIBRARY_PATH")
            library_path = ensure_logical_skill_library(library_path)
            self._skill_library_cache = load_logical_skill_library(library_path, create=False)
            self._skill_library_path = library_path
        return sample_logical_skill(
            self._skill_library_cache,
            current_iteration=current_iteration,
            tau=tau,
            use_quality=os.getenv("SKILL_SP_USE_QUALITY", "1") != "0",
            use_exploration=os.getenv("SKILL_SP_USE_EXPLORATION", "1") != "0",
            use_decay=os.getenv("SKILL_SP_USE_DECAY", "0") == "1",
        )

    def _build_messages(
        self,
        example: Dict[str, Any],
        index: Optional[int] = None,
        prompt_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        prompt_str: str = str(example.get(self.prompt_key, ""))
        system_str: str = str(example.get(self.system_key, "")).strip()
        if self.format_prompt and "skill_questioner_format" in self.format_prompt:
            if self._use_skill_questioner_prompt(index):
                from tool_call.skill_prompts import build_questioner_messages
                from skill_library.disclosure import resolve_skill_disclosure_level
                from skill_library.package_library import expand_skill_for_disclosure

                sampled_skill = self._sample_skill_for_prompt()
                if prompt_metadata is not None:
                    prompt_metadata["questioner_skill_id"] = str(sampled_skill.get("id") or "")
                disclosure_level = resolve_skill_disclosure_level(sampled_skill)
                skill = expand_skill_for_disclosure(
                    sampled_skill, disclosure_level, library_path=self._skill_library_path
                )
                return build_questioner_messages(skill, disclosure_level=disclosure_level)

            from tool_call.prompts import build_questioner_messages

            return build_questioner_messages()

        if self.format_prompt and "skill_logical_questioner_format" in self.format_prompt:
            from logical_reasoning.prompts import build_questioner_messages

            if self._use_skill_questioner_prompt(
                index,
                ratio_env="LOGICAL_SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO",
                seed_env="LOGICAL_SKILL_SP_QUESTIONER_MIX_SEED",
            ):
                from skill_library.disclosure import resolve_skill_disclosure_level
                from skill_library.package_library import expand_skill_for_disclosure

                sampled_skill = self._sample_logical_skill_for_prompt()
                if prompt_metadata is not None:
                    prompt_metadata["questioner_skill_id"] = str(sampled_skill.get("id") or "")
                disclosure_level = resolve_skill_disclosure_level(
                    sampled_skill,
                    env_name="LOGICAL_SKILL_SP_SKILL_DISCLOSURE_LEVEL",
                )
                skill = expand_skill_for_disclosure(
                    sampled_skill,
                    disclosure_level,
                    library_path=self._skill_library_path,
                    package_root_env="LOGICAL_SKILL_SP_PACKAGE_LIBRARY_PATH",
                )
                if "curriculum_profile" in sampled_skill and "curriculum_profile" not in skill:
                    skill["curriculum_profile"] = sampled_skill["curriculum_profile"]
                return build_questioner_messages(skill, disclosure_level=disclosure_level)
            return build_questioner_messages()

        if self.format_prompt and "logical_questioner_format" in self.format_prompt:
            from logical_reasoning.prompts import build_questioner_messages

            return build_questioner_messages()

        if self.format_prompt and "questioner_format" in self.format_prompt:
            from tool_call.prompts import build_questioner_messages

            return build_questioner_messages()

        if self.format_prompt and "logical_solver_format" in self.format_prompt:
            from logical_reasoning.parsing import normalize_solution
            from logical_reasoning.prompts import default_solver_system_prompt, ensure_solver_prompt_schema

            # Arrow unions heterogeneous nested solution fields and adds null
            # houses/attributes. Fall back to the canonical serialized answer
            # when that union cannot be normalized; only the blank schema is
            # exposed to the Solver.
            solution = normalize_solution(example.get("solution")) or normalize_solution(example.get("answer"))
            if solution is not None:
                prompt_str = ensure_solver_prompt_schema(prompt_str, solution)

            return [
                {"role": "system", "content": system_str or default_solver_system_prompt()},
                {"role": "user", "content": prompt_str},
            ]

        if self.format_prompt and "tool_call_solver_format" in self.format_prompt:
            from tool_call.prompts import default_solver_system_prompt

            return [
                {"role": "system", "content": system_str or default_solver_system_prompt()},
                {"role": "user", "content": prompt_str},
            ]
        if self.format_prompt:
            format_prompt = Template(self.format_prompt.strip())
            prompt_str = format_prompt.render(content=prompt_str)
        
        if self.image_key in example:
            # https://huggingface.co/docs/transformers/en/tasks/image_text_to_text
            content_list = []
            for i, content in enumerate(prompt_str.split("<image>")):
                if i != 0:
                    content_list.append({"type": "image"})

                if content:
                    content_list.append({"type": "text", "text": content})

            return [{"role": "user", "content": content_list}]
        else:
            if system_str:
                return [{"role": "system", "content": system_str}, {"role": "user", "content": prompt_str}]
            return [{"role": "user", "content": prompt_str}]

    def _messages_within_limit(self, messages: List[Dict[str, Any]]) -> bool:
        processing_class = self.processor if self.processor is not None else self.tokenizer
        if self.tokenizer.chat_template:
            return (
                len(processing_class.apply_chat_template(messages, add_generation_prompt=True)) <= self.max_prompt_length
            )
        prompt = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
        return len(prompt) <= self.max_prompt_length

    def _filter_overlong_prompts(self, example: Dict[str, Any]) -> bool:
        if self.format_prompt and "skill_questioner_format" in self.format_prompt:
            from tool_call.skill_prompts import build_questioner_messages as build_skill_questioner_messages
            from tool_call.prompts import build_questioner_messages as build_plain_questioner_messages

            ratio = self._clamp_probability(os.getenv("SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO", "0.5"), 0.5)
            message_variants = []
            if ratio > 0:
                from skill_library.disclosure import resolve_skill_disclosure_level
                from skill_library.package_library import expand_skill_for_disclosure

                skill = self._sample_skill_for_prompt()
                disclosure_level = resolve_skill_disclosure_level(skill)
                skill = expand_skill_for_disclosure(skill, disclosure_level, library_path=self._skill_library_path)
                message_variants.append(build_skill_questioner_messages(skill, disclosure_level=disclosure_level))
            if ratio < 1:
                message_variants.append(build_plain_questioner_messages())
            return all(self._messages_within_limit(messages) for messages in message_variants)

        if self.format_prompt and "skill_logical_questioner_format" in self.format_prompt:
            from logical_reasoning.prompts import build_questioner_messages

            ratio = self._clamp_probability(os.getenv("LOGICAL_SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO", "0.5"), 0.5)
            message_variants = []
            if ratio > 0:
                from skill_library.disclosure import resolve_skill_disclosure_level
                from skill_library.package_library import expand_skill_for_disclosure

                sampled_skill = self._sample_logical_skill_for_prompt()
                disclosure_level = resolve_skill_disclosure_level(
                    sampled_skill,
                    env_name="LOGICAL_SKILL_SP_SKILL_DISCLOSURE_LEVEL",
                )
                skill = expand_skill_for_disclosure(
                    sampled_skill,
                    disclosure_level,
                    library_path=self._skill_library_path,
                    package_root_env="LOGICAL_SKILL_SP_PACKAGE_LIBRARY_PATH",
                )
                if "curriculum_profile" in sampled_skill and "curriculum_profile" not in skill:
                    skill["curriculum_profile"] = sampled_skill["curriculum_profile"]
                message_variants.append(build_questioner_messages(skill, disclosure_level=disclosure_level))
            if ratio < 1:
                message_variants.append(build_questioner_messages())
            return all(self._messages_within_limit(messages) for messages in message_variants)

        messages = self._build_messages(example)
        return self._messages_within_limit(messages)
        

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        example: dict = self.dataset[index]
        prompt_metadata = {"questioner_skill_id": ""}
        messages = self._build_messages(example, index=index, prompt_metadata=prompt_metadata)
        example.update(prompt_metadata)

        if self.image_key in example:
            prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            raw_image_data = example.pop(self.image_key)
            images = [
                process_image(image, min_pixels=self.min_pixels, max_pixels=self.max_pixels)
                for image in raw_image_data
            ]
            model_inputs = self.processor(images, [prompt], add_special_tokens=False, return_tensors="pt")
            input_ids = model_inputs.pop("input_ids")[0]
            attention_mask = model_inputs.pop("attention_mask")[0]
            example["multi_modal_data"] = {"image": raw_image_data}
        else:
            if self.tokenizer.chat_template:
                prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            else:
                prompt = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
            model_inputs = self.tokenizer([prompt], add_special_tokens=False, return_tensors="pt")
            input_ids = model_inputs.pop("input_ids")[0]
            attention_mask = model_inputs.pop("attention_mask")[0]

        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            # qwen2vl mrope
            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids,
                image_grid_thw=model_inputs.get("image_grid_thw"),
                attention_mask=attention_mask,
            )  # (3, seq_length)
        else:
            position_ids = torch.clip(attention_mask.cumsum(dim=0) - 1, min=0, max=None)  # (seq_length,)

        input_ids, attention_mask, position_ids = VF.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )
        raw_prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        example["input_ids"] = input_ids
        example["attention_mask"] = attention_mask
        example["position_ids"] = position_ids
        example["raw_prompt_ids"] = raw_prompt_ids
        example["ground_truth"] = example.pop(self.answer_key)
        return example
