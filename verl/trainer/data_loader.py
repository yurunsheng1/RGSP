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

import os
from typing import Optional

import torch
from torch.utils.data import RandomSampler, SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import PreTrainedTokenizer, ProcessorMixin

from ..utils.dataset import RLHFDataset, collate_fn
from .config import DataConfig


def create_dataloader(config: DataConfig, tokenizer: PreTrainedTokenizer, processor: Optional[ProcessorMixin]) -> None:
    skill_dynamic_sampling = os.getenv("SKILL_SP_DYNAMIC_SAMPLING", "0") == "1"
    train_dataset = RLHFDataset(
        data_path=config.train_files,
        tokenizer=tokenizer,
        processor=processor,
        prompt_key=config.prompt_key,
        system_key=config.system_key,
        answer_key=config.answer_key,
        image_key=config.image_key,
        max_prompt_length=config.max_prompt_length,
        truncation="right",
        format_prompt=config.format_prompt,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
        filter_overlong_prompts=config.filter_overlong_prompts,
    )
    # use sampler for better ckpt resume
    if config.shuffle:
        train_dataloader_generator = torch.Generator()
        train_dataloader_generator.manual_seed(config.seed)
        replacement = skill_dynamic_sampling and len(train_dataset) < config.rollout_batch_size
        num_samples = config.rollout_batch_size if replacement else None
        sampler = RandomSampler(
            data_source=train_dataset,
            replacement=replacement,
            num_samples=num_samples,
            generator=train_dataloader_generator,
        )
    else:
        sampler = SequentialSampler(data_source=train_dataset)

    train_dataloader = StatefulDataLoader(
        dataset=train_dataset,
        batch_size=config.rollout_batch_size,
        sampler=sampler,
        num_workers=int(os.getenv("SKILL_SP_DATALOADER_WORKERS", "8")),
        collate_fn=collate_fn,
        pin_memory=False,
        drop_last=not skill_dynamic_sampling,
    )

    val_dataset = RLHFDataset(
        data_path=config.val_files,
        tokenizer=tokenizer,
        processor=processor,
        prompt_key=config.prompt_key,
        system_key=config.system_key,
        answer_key=config.answer_key,
        image_key=config.image_key,
        max_prompt_length=config.max_prompt_length,
        truncation="right",
        format_prompt=config.format_prompt,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
        filter_overlong_prompts=config.filter_overlong_prompts,
    )
    val_dataloader = StatefulDataLoader(
        dataset=val_dataset,
        batch_size=len(val_dataset) if config.val_batch_size == -1 else config.val_batch_size,
        shuffle=False,
        num_workers=int(os.getenv("SKILL_SP_DATALOADER_WORKERS", "8")),
        collate_fn=collate_fn,
        pin_memory=False,
        drop_last=False,
    )

    if len(train_dataloader) < 1:
        raise ValueError(
            "Training dataloader is empty: "
            f"dataset_size={len(train_dataset)}, rollout_batch_size={config.rollout_batch_size}, "
            f"drop_last={not skill_dynamic_sampling}. "
            "Provide at least one complete rollout batch or enable the intended dynamic sampling mode."
        )
    if len(val_dataloader) < 1:
        raise ValueError(f"Validation dataloader is empty: dataset_size={len(val_dataset)}.")
    print(f"Size of train dataloader: {len(train_dataloader)}")
    print(f"Size of val dataloader: {len(val_dataloader)}")
    return train_dataloader, val_dataloader


def create_retention_dataloader(
    config: DataConfig,
    tokenizer: PreTrainedTokenizer,
    processor: Optional[ProcessorMixin],
) -> Optional[StatefulDataLoader]:
    """Create the independent, uniformly materialized capability replay loader."""

    if not config.retention_files:
        return None

    dataset = RLHFDataset(
        data_path=config.retention_files,
        tokenizer=tokenizer,
        processor=processor,
        prompt_key=config.prompt_key,
        system_key=config.system_key,
        answer_key=config.answer_key,
        image_key=config.image_key,
        max_prompt_length=config.max_prompt_length,
        truncation="right",
        format_prompt=config.format_prompt,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
        filter_overlong_prompts=config.filter_overlong_prompts,
    )
    generator = torch.Generator()
    generator.manual_seed(config.seed + 104729)
    sampler = RandomSampler(
        data_source=dataset,
        replacement=len(dataset) < config.retention_batch_size,
        num_samples=config.retention_batch_size if len(dataset) < config.retention_batch_size else None,
        generator=generator,
    )
    dataloader = StatefulDataLoader(
        dataset=dataset,
        batch_size=config.retention_batch_size,
        sampler=sampler,
        num_workers=int(os.getenv("SKILL_SP_RETENTION_DATALOADER_WORKERS", "2")),
        collate_fn=collate_fn,
        pin_memory=False,
        drop_last=True,
    )
    if len(dataloader) < 1:
        raise ValueError(
            "Retention dataloader is empty: "
            f"dataset_size={len(dataset)}, retention_batch_size={config.retention_batch_size}."
        )
    print(
        "Size of retention dataloader: "
        f"{len(dataloader)} (records={len(dataset)}, batch={config.retention_batch_size})"
    )
    return dataloader
