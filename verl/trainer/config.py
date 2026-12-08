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
"""
PPO config
"""

import math
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Optional, Tuple

from ..workers.config import WorkerConfig


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def recursive_post_init(dataclass_obj):
    if hasattr(dataclass_obj, "post_init"):
        dataclass_obj.post_init()

    for attr in fields(dataclass_obj):
        if is_dataclass(getattr(dataclass_obj, attr.name)):
            recursive_post_init(getattr(dataclass_obj, attr.name))


def resolve_existing_local_path(path: str) -> Optional[str]:
    if not path:
        return None

    if os.path.exists(path):
        return os.path.abspath(path)

    if not os.path.isabs(path):
        repo_path = os.path.join(REPO_ROOT, path)
        if os.path.exists(repo_path):
            return os.path.abspath(repo_path)

    return None


def normalize_dataset_path(path: str) -> str:
    if not path:
        return path

    if "@" in path:
        base_path, split = path.rsplit("@", 1)
    else:
        base_path, split = path, None

    resolved_base_path = resolve_existing_local_path(base_path)
    if resolved_base_path is None:
        return path

    return f"{resolved_base_path}@{split}" if split is not None else resolved_base_path


@dataclass
class DataConfig:
    train_files: str = ""
    val_files: str = ""
    retention_files: str = ""
    retention_batch_size: int = 16
    retention_target_format: str = "tool_call"
    prompt_key: str = "prompt"
    system_key: str = "system"
    answer_key: str = "answer"
    image_key: str = "images"
    max_prompt_length: int = 16384
    max_response_length: int = 16384
    rollout_batch_size: int = 512
    val_batch_size: int = -1
    format_prompt: Optional[str] = None
    override_chat_template: Optional[str] = None
    shuffle: bool = True
    seed: int = 1
    max_pixels: int = 4194304
    min_pixels: int = 262144
    filter_overlong_prompts: bool = True

    def post_init(self):
        self.train_files = normalize_dataset_path(self.train_files)
        self.val_files = normalize_dataset_path(self.val_files)
        self.retention_files = normalize_dataset_path(self.retention_files)
        if self.retention_batch_size <= 0:
            raise ValueError("retention_batch_size must be positive.")
        if self.retention_target_format not in {"tool_call", "logical"}:
            raise ValueError(
                "retention_target_format must be one of: tool_call, logical; "
                f"got {self.retention_target_format!r}."
            )
        if self.format_prompt is not None:
            resolved_format_prompt = resolve_existing_local_path(self.format_prompt)
            if resolved_format_prompt is not None:  # ray job uses absolute path
                self.format_prompt = resolved_format_prompt
            else:
                self.format_prompt = None


@dataclass
class AlgorithmConfig:
    gamma: float = 1.0
    lam: float = 1.0
    adv_estimator: str = "grpo"
    disable_kl: bool = False
    use_kl_loss: bool = False
    kl_penalty: str = "kl"
    kl_coef: float = 1e-3
    kl_type: str = "fixed"
    kl_horizon: float = 0.0
    kl_target: float = 0.0
    mock_data: str = ""

    enable_questioner_lookahead_weighting: bool = False
    questioner_lookahead_beta: float = 0.5
    questioner_lookahead_min_weight: float = 0.5
    questioner_lookahead_max_weight: float = 2.0
    questioner_lookahead_utility_path: Optional[str] = None

    enable_solver_cagrad: bool = False
    cagrad_conflict_aversion: float = 0.4
    cagrad_stable_loss_coef: float = 1.0
    cagrad_rescale: bool = True
    cagrad_normalize_gradients: bool = False
    solver_gradient_method: str = "cagrad"

    def post_init(self):
        if self.solver_gradient_method not in ("cagrad", "retention_projection", "retention_nll_add"):
            raise ValueError("solver_gradient_method must be cagrad, retention_projection or retention_nll_add")
        if (
            not math.isfinite(self.questioner_lookahead_beta)
            or self.questioner_lookahead_beta < 0.0
        ):
            raise ValueError("questioner_lookahead_beta must be finite and non-negative.")
        if (
            not math.isfinite(self.questioner_lookahead_min_weight)
            or self.questioner_lookahead_min_weight <= 0.0
        ):
            raise ValueError("questioner_lookahead_min_weight must be finite and positive.")
        if (
            not math.isfinite(self.questioner_lookahead_max_weight)
            or self.questioner_lookahead_max_weight < self.questioner_lookahead_min_weight
        ):
            raise ValueError(
                "questioner_lookahead_max_weight must be finite and at least questioner_lookahead_min_weight."
            )
        if self.questioner_lookahead_utility_path:
            self.questioner_lookahead_utility_path = os.path.abspath(
                os.path.expanduser(self.questioner_lookahead_utility_path)
            )
        if (
            not math.isfinite(self.cagrad_conflict_aversion)
            or not 0.0 <= self.cagrad_conflict_aversion < 1.0
        ):
            raise ValueError("cagrad_conflict_aversion must be finite and in [0, 1).")
        if (
            not math.isfinite(self.cagrad_stable_loss_coef)
            or self.cagrad_stable_loss_coef <= 0.0
        ):
            raise ValueError("cagrad_stable_loss_coef must be finite and positive.")


@dataclass
class TrainerConfig:
    total_epochs: int = 10
    max_steps: Optional[int] = None
    project_name: str = "Skill-SP"
    experiment_name: str = "demo"
    logger: Tuple[str] = ("console", "wandb")
    nnodes: int = 1
    n_gpus_per_node: int = 8
    critic_warmup: int = 0
    val_freq: int = -1
    val_before_train: bool = True
    val_only: bool = False
    val_generations_to_log: int = 0
    save_freq: int = -1
    save_final: bool = True
    save_limit: int = -1
    save_checkpoint_path: Optional[str] = None
    load_checkpoint_path: Optional[str] = None

    def post_init(self):
        if self.save_checkpoint_path is None:
            self.save_checkpoint_path = os.path.join("checkpoints", self.project_name, self.experiment_name)

        self.save_checkpoint_path = os.path.abspath(self.save_checkpoint_path)  # ray job uses absolute path
        if self.load_checkpoint_path is not None:
            self.load_checkpoint_path = os.path.abspath(self.load_checkpoint_path)


@dataclass
class PPOConfig:
    data: DataConfig = field(default_factory=DataConfig)
    worker: WorkerConfig = field(default_factory=WorkerConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)

    def post_init(self):
        if self.algorithm.enable_solver_cagrad and not self.data.retention_files:
            raise ValueError("Solver CAGrad requires data.retention_files.")
        self.worker.rollout.prompt_length = self.data.max_prompt_length
        self.worker.rollout.response_length = self.data.max_response_length
        self.worker.rollout.trust_remote_code = self.worker.actor.model.trust_remote_code
        self.worker.actor.disable_kl = self.algorithm.disable_kl
        self.worker.actor.use_kl_loss = self.algorithm.use_kl_loss
        self.worker.actor.kl_penalty = self.algorithm.kl_penalty
        self.worker.actor.kl_coef = self.algorithm.kl_coef
        self.worker.actor.enable_cagrad = self.algorithm.enable_solver_cagrad
        self.worker.actor.cagrad_conflict_aversion = self.algorithm.cagrad_conflict_aversion
        self.worker.actor.cagrad_stable_loss_coef = self.algorithm.cagrad_stable_loss_coef
        self.worker.actor.cagrad_rescale = self.algorithm.cagrad_rescale
        self.worker.actor.cagrad_normalize_gradients = self.algorithm.cagrad_normalize_gradients
        self.worker.actor.solver_gradient_method = self.algorithm.solver_gradient_method

    def deep_post_init(self):
        recursive_post_init(self)

    def to_dict(self):
        return asdict(self)
