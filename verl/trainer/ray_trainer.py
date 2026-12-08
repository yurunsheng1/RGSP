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
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import ctypes
import gc
import json
import os
import uuid
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum, IntEnum, auto
from typing import Any, Dict, Iterator, List, Optional, Type

import numpy as np
import ray
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import PreTrainedTokenizer, ProcessorMixin

from ..protocol import DataProto, pad_dataproto_to_divisor, unpad_dataproto
from ..single_controller.base import Worker
from ..single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from ..single_controller.ray.base import create_colocated_worker_cls
from ..utils import torch_functional as VF
from ..utils.checkpoint import CHECKPOINT_TRACKER, remove_obsolete_ckpt
from ..utils.logger import Tracker
from ..utils.progress import progress
from ..utils.py_functional import convert_dict_to_str, timer
from ..utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from ..workers.fsdp_workers import FSDPWorker
from ..workers.reward import FunctionRewardManager
from . import core_algos
from .config import PPOConfig
from .metrics import compute_data_metrics, compute_throughout_metrics, compute_timing_metrics, reduce_metrics
from .questioner_lookahead import QuestionerLookaheadWeighter
from .solver_cagrad import (
    PLASTIC_OBJECTIVE,
    build_teacher_forced_retention_batch,
    cagrad_balanced_indices,
    canonicalize_objective_batch,
)


class Role(IntEnum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = auto()
    Rollout = auto()
    ActorRollout = auto()
    Critic = auto()
    RefPolicy = auto()
    RewardModel = auto()
    ActorRolloutRef = auto()


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REMAX = "remax"
    RLOO = "rloo"


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1 that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker."""
        return self.resource_pool_dict[self.mapping[role]]

    def get_num_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        gpus_available = ray.available_resources().get("GPU", 0)
        gpus_required = self.get_num_gpus()
        if gpus_available < gpus_required:
            raise ValueError(f"Total available GPUs {gpus_available} is less than total desired GPUs {gpus_required}.")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.KLController, kl_penalty="kl"):
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]
    response_mask = data.batch["response_mask"]

    # compute kl between ref_policy and current policy
    kld = core_algos.compute_kl(data.batch["old_log_probs"], data.batch["ref_log_probs"], kl_penalty=kl_penalty)
    kld = kld * response_mask  # (batch_size, response_length)

    data.batch["token_level_rewards"] = token_level_scores - kl_ctrl.kl_coef * kld

    current_kl = VF.masked_mean(kld, mask=response_mask, dim=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()
    metrics = {"critic/kl": current_kl, "critic/kl_coef": kl_ctrl.kl_coef}

    # According to https://github.com/huggingface/trl/blob/v0.11.0/trl/trainer/ppo_trainer.py#L880
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    return data, metrics


def compute_advantage(data: DataProto, adv_estimator: AdvantageEstimator, gamma: float = 1.0, lam: float = 1.0):
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]
    index = data.non_tensor_batch["uid"]
    if adv_estimator == AdvantageEstimator.GAE:
        values = data.batch["values"]
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards, values, response_mask, gamma, lam
        )
    elif adv_estimator == AdvantageEstimator.GRPO:
        advantages, returns = core_algos.compute_grpo_outcome_advantage(token_level_rewards, response_mask, index)
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards, response_mask, gamma
        )
    elif adv_estimator == AdvantageEstimator.REMAX:
        reward_baselines = data.batch["reward_baselines"]
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards, reward_baselines, response_mask
        )
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(token_level_rewards, response_mask, index)
    else:
        raise NotImplementedError

    data.batch["advantages"] = advantages
    data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def __init__(
        self,
        config: PPOConfig,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
        train_dataloader: StatefulDataLoader,
        val_dataloader: StatefulDataLoader,
        role_worker_mapping: dict[Role, Type[Worker]],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: Type[RayWorkerGroup] = RayWorkerGroup,
        reward_fn: Optional[FunctionRewardManager] = None,
        val_reward_fn: Optional[FunctionRewardManager] = None,
        retention_dataloader: Optional[StatefulDataLoader] = None,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.retention_dataloader = retention_dataloader
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.worker.hybrid_engine
        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, (
                f"ActorRollout should be included in {role_worker_mapping.keys()}."
            )
        else:
            raise NotImplementedError

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reward_model = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls

        # define KL control
        if Role.RefPolicy in role_worker_mapping and not config.algorithm.disable_kl:
            self.use_reference_policy = True
            self.kl_ctrl = core_algos.get_kl_controller(config.algorithm)
        else:
            self.use_reference_policy = False
            self.kl_ctrl = core_algos.FixedKLController(init_kl_coef=0.0)
            print("KL is disabled, no KL metrics will be logged. Please set `kl_coef=0` to log KL metrics.")

        if config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        else:
            self.use_critic = False

        if config.algorithm.adv_estimator not in list(AdvantageEstimator):
            raise NotImplementedError(f"Unknown advantage estimator: {config.algorithm.adv_estimator}.")

        self.solver_cagrad_enabled = bool(config.algorithm.enable_solver_cagrad)
        self.questioner_lookahead_weighter: Optional[QuestionerLookaheadWeighter] = None
        if config.algorithm.enable_questioner_lookahead_weighting:
            if config.algorithm.adv_estimator != AdvantageEstimator.GRPO:
                raise ValueError("Questioner lookahead weighting is only defined for GRPO.")
            if not self._questioner_training_mode():
                raise ValueError(
                    "Questioner lookahead weighting can only be enabled for a skill Questioner prompt."
                )

            utility_path = config.algorithm.questioner_lookahead_utility_path
            weighter_kwargs = {
                "beta": config.algorithm.questioner_lookahead_beta,
                "min_weight": config.algorithm.questioner_lookahead_min_weight,
                "max_weight": config.algorithm.questioner_lookahead_max_weight,
            }
            if utility_path:
                self.questioner_lookahead_weighter = QuestionerLookaheadWeighter.from_json(
                    utility_path, **weighter_kwargs
                )
            else:
                # The first self-play round has no delayed solver signal yet.
                self.questioner_lookahead_weighter = QuestionerLookaheadWeighter({}, **weighter_kwargs)
            print(
                "Questioner lookahead advantage weighting enabled: "
                f"beta={self.questioner_lookahead_weighter.beta}, "
                f"skills={len(self.questioner_lookahead_weighter.weights)}, "
                f"source={utility_path or '<cold-start unity>'}"
            )

        if config.data.rollout_batch_size % config.worker.actor.global_batch_size != 0:
            raise ValueError("Rollout batch size must be divisible by actor global batch size.")

        if (
            config.data.rollout_batch_size * config.worker.rollout.n
        ) % config.worker.actor.micro_batch_size_per_device_for_experience != 0:
            raise ValueError(
                "Rollout batch size * rollout.n must be divisible by actor micro batch size for experience."
            )

        if self.use_critic:
            if config.data.rollout_batch_size % config.worker.critic.global_batch_size != 0:
                raise ValueError("Rollout batch size must be divisible by critic global batch size.")

            if (
                config.data.rollout_batch_size * config.worker.rollout.n
            ) % config.worker.critic.micro_batch_size_per_device_for_experience != 0:
                raise ValueError(
                    "Rollout batch size * rollout.n must be divisible by critic micro batch size for experience."
                )

        if (
            config.algorithm.adv_estimator in (AdvantageEstimator.GRPO, AdvantageEstimator.RLOO)
            and config.worker.rollout.n == 1
        ):
            raise ValueError("GRPO and RLOO algorithm need `config.worker.rollout.n > 1`.")

        if config.trainer.max_steps is not None:
            self.training_steps = config.trainer.max_steps
        else:
            self.training_steps = len(train_dataloader) * config.trainer.total_epochs

        config.worker.actor.optim.training_steps = self.training_steps
        config.worker.critic.optim.training_steps = self.training_steps
        print(f"Total training steps: {self.training_steps}")

        self.skill_dynamic_sampling = os.getenv("SKILL_SP_DYNAMIC_SAMPLING", "0") == "1"
        self.skill_dynamic_reward_threshold = float(os.getenv("SKILL_SP_DYNAMIC_REWARD_THRESHOLD", "0.5"))
        self.skill_dynamic_reward_range_epsilon = float(
            os.getenv("SKILL_SP_DYNAMIC_REWARD_RANGE_EPSILON", "1e-6")
        )
        self.skill_dynamic_target_groups = int(
            os.getenv("SKILL_SP_DYNAMIC_TARGET_GROUPS", str(config.worker.actor.global_batch_size))
        )
        self.skill_dynamic_max_refill_batches = int(
            os.getenv("SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES", "0")
        )
        self.skill_dynamic_remove_all_wrong = os.getenv(
            "SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG", "1"
        ).strip().lower() not in {"0", "false", "no", "off"}
        self.skill_solver_pool_path = os.getenv("SKILL_SP_SOLVER_POOL_PATH", "")
        self.skill_removed_problem_path = os.getenv("SKILL_SP_SOLVER_REMOVED_PATH", "")
        self.skill_removed_problem_keys = self._load_skill_removed_problem_keys()
        self.skill_solver_pool_problem_counts, self.skill_solver_pool_keyless_count = (
            self._load_skill_solver_pool_snapshot()
        )
        self.skill_solver_pool_raw_size = (
            sum(self.skill_solver_pool_problem_counts.values()) + self.skill_solver_pool_keyless_count
        )

        if self.solver_cagrad_enabled:
            if not self.skill_dynamic_sampling:
                raise ValueError("Solver CAGrad requires SKILL_SP_DYNAMIC_SAMPLING=1.")
            if self.retention_dataloader is None:
                raise ValueError("Solver CAGrad requires an independent retention dataloader.")
            if self._questioner_training_mode():
                raise ValueError("Solver CAGrad cannot be enabled for Questioner training.")
            if self.config.worker.actor.global_batch_size != self.skill_dynamic_target_groups:
                raise ValueError(
                    "Solver CAGrad currently requires worker.actor.global_batch_size to equal "
                    "SKILL_SP_DYNAMIC_TARGET_GROUPS so every actor mini-batch contains both "
                    "plastic and stable trajectories."
                )
            retention_groups = self.config.data.retention_batch_size
            plastic_groups = self.skill_dynamic_target_groups - retention_groups
            if plastic_groups <= 0:
                raise ValueError("retention_batch_size must be smaller than the dynamic target groups.")
            world_size = self.resource_pool_manager.get_num_gpus()
            rollout_n = self.config.worker.rollout.n
            if (retention_groups * rollout_n) % world_size != 0:
                raise ValueError("retention_batch_size * rollout.n must be divisible by the actor world size.")
            if (plastic_groups * rollout_n) % world_size != 0:
                raise ValueError("plastic groups * rollout.n must be divisible by the actor world size.")
            print(
                "Solver CAGrad enabled: "
                f"plastic_groups={plastic_groups}, retention_groups={retention_groups}, "
                f"conflict_aversion={self.config.algorithm.cagrad_conflict_aversion}, "
                f"stable_loss_coef={self.config.algorithm.cagrad_stable_loss_coef}"
            )

    @staticmethod
    def _problem_key(value: Any) -> str:
        return str(value or "").strip()

    @staticmethod
    def _tool_sample_key(item: Dict[str, Any]) -> str:
        problem_key = str(item.get("problem_key") or "").strip()
        if problem_key:
            return problem_key
        system = str(item.get("system") or "").strip()
        user = str(item.get("user") or item.get("problem") or item.get("question") or "").strip()
        return f"{system}\n\n{user}".strip()

    def _load_skill_removed_problem_keys(self) -> set[str]:
        if not self.skill_dynamic_sampling or not self.skill_removed_problem_path:
            return set()
        if not os.path.exists(self.skill_removed_problem_path):
            return set()

        removed = set()
        with open(self.skill_removed_problem_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = self._tool_sample_key(item)
                if key:
                    removed.add(key)
                raw_user = str(item.get("user") or item.get("problem") or item.get("question") or "").strip()
                if raw_user:
                    removed.add(raw_user)
        return removed

    def _load_skill_solver_pool_snapshot(self):
        if not self.skill_dynamic_sampling or not self.skill_solver_pool_path:
            return Counter(), 0
        if not os.path.exists(self.skill_solver_pool_path):
            return Counter(), 0

        try:
            with open(self.skill_solver_pool_path, "r", encoding="utf-8") as f:
                records = json.load(f)
        except (OSError, json.JSONDecodeError):
            return Counter(), 0

        if not isinstance(records, list):
            return Counter(), 0

        problem_counts = Counter()
        keyless_count = 0
        for record in records:
            if isinstance(record, dict):
                key = self._tool_sample_key(record)
            else:
                key = ""

            if key:
                problem_counts[key] += 1
            else:
                keyless_count += 1

        return problem_counts, keyless_count

    def _current_skill_solver_pool_size(self) -> int:
        if self.skill_solver_pool_raw_size <= 0:
            return 0

        removed_records = sum(
            count
            for key, count in self.skill_solver_pool_problem_counts.items()
            if key in self.skill_removed_problem_keys
        )
        return max(0, self.skill_solver_pool_raw_size - removed_records)

    def _persist_skill_removed_problem_keys(self, problem_reasons: Dict[str, str]) -> Dict[str, int]:
        if not problem_reasons:
            return {}

        new_problem_reasons = {}
        for key, reason in problem_reasons.items():
            key = self._problem_key(key)
            if not key or key in self.skill_removed_problem_keys:
                continue
            self.skill_removed_problem_keys.add(key)
            new_problem_reasons[key] = reason

        if not new_problem_reasons:
            return {}

        if self.skill_removed_problem_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.skill_removed_problem_path)), exist_ok=True)
            with open(self.skill_removed_problem_path, "a", encoding="utf-8") as f:
                for key, reason in new_problem_reasons.items():
                    json.dump(
                        {"problem_key": key, "removed_at_step": self.global_step, "reason": reason},
                        f,
                        ensure_ascii=False,
                    )
                    f.write("\n")

        # Do not rewrite the cumulative solver pool during training. Current
        # training uses the in-memory removed set; later data-prep filters the
        # pool from this append-only removed log.

        return dict(Counter(new_problem_reasons.values()))

    @staticmethod
    def _accumulate_timing(timing_raw: Dict[str, float], new_timing: Dict[str, float]) -> None:
        for key, value in new_timing.items():
            timing_raw[key] = timing_raw.get(key, 0.0) + value

    @staticmethod
    def _accumulate_metric(metrics: Dict[str, Any], key: str, value: float) -> None:
        metrics[key] = metrics.get(key, 0) + value

    @staticmethod
    def _safe_divide(numerator: float, denominator: float) -> float:
        return float(numerator) / float(denominator) if denominator else 0.0

    @staticmethod
    def _ensure_mutable_tensor_batch(batch: DataProto) -> DataProto:
        if batch.batch is not None and getattr(batch.batch, "is_locked", False):
            batch.batch = batch.batch.clone()
            if getattr(batch.batch, "is_locked", False):
                batch.batch.unlock_()
        return batch

    def _pop_generation_batch(self, batch: DataProto) -> DataProto:
        if "multi_modal_data" in batch.non_tensor_batch.keys():
            gen_batch = batch.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
            )
            gen_batch.meta_info.update({
                "min_pixels": self.config.data.min_pixels,
                "max_pixels": self.config.data.max_pixels,
            })
            return gen_batch

        return batch.pop(
            batch_keys=["input_ids", "attention_mask", "position_ids"],
            non_tensor_batch_keys=["raw_prompt_ids"],
        )

    def _apply_skill_dynamic_sampling(self, batch: DataProto, metrics: Dict[str, Any]) -> int:
        if not self.skill_dynamic_sampling:
            return len(batch)

        rollout_n = self.config.worker.rollout.n
        if rollout_n <= 1:
            return len(batch)

        if "uid" not in batch.non_tensor_batch or "token_level_scores" not in batch.batch:
            return len(batch) // rollout_n

        uid_to_indices: Dict[str, List[int]] = defaultdict(list)
        for index, uid in enumerate(batch.non_tensor_batch["uid"]):
            uid_to_indices[str(uid)].append(index)

        scores = batch.batch["token_level_scores"].sum(dim=-1).detach().cpu()
        users = batch.non_tensor_batch.get("user")
        systems = batch.non_tensor_batch.get("system")
        kept_groups = []
        all_correct_problem_keys: List[str] = []
        all_wrong_problem_keys: List[str] = []
        all_correct_groups = 0
        all_wrong_groups = 0
        low_reward_range_groups = 0
        removed_reseen_groups = 0
        malformed_groups = 0

        for indices in uid_to_indices.values():
            if len(indices) != rollout_n:
                malformed_groups += 1
                continue

            first_index = indices[0]
            if users is not None:
                system_value = systems[first_index] if systems is not None else ""
                problem_key = self._problem_key(f"{system_value}\n\n{users[first_index]}")
            else:
                problem_key = ""
            if problem_key and problem_key in self.skill_removed_problem_keys:
                removed_reseen_groups += 1
                continue

            group_scores = scores[indices]
            reward_range = float(torch.max(group_scores) - torch.min(group_scores))
            if reward_range < self.skill_dynamic_reward_range_epsilon:
                low_reward_range_groups += 1
                group_correct = group_scores > self.skill_dynamic_reward_threshold
                if bool(torch.all(group_correct)):
                    all_correct_groups += 1
                    if problem_key:
                        all_correct_problem_keys.append(problem_key)
                else:
                    all_wrong_groups += 1
                    if problem_key:
                        all_wrong_problem_keys.append(problem_key)
                continue

            kept_groups.append((problem_key, indices))

        removed_problem_reasons = {key: "all_correct" for key in all_correct_problem_keys}
        if self.skill_dynamic_remove_all_wrong:
            for key in all_wrong_problem_keys:
                removed_problem_reasons.setdefault(key, "all_wrong")
        new_removed_problem_counts = self._persist_skill_removed_problem_keys(removed_problem_reasons)

        removed_problem_key_set = set(removed_problem_reasons)
        kept_group_indices = [
            indices
            for problem_key, indices in kept_groups
            if not problem_key or problem_key not in removed_problem_key_set
        ]
        kept_group_count = len(kept_group_indices)

        self._accumulate_metric(metrics, "dynamic/total_groups", len(uid_to_indices))
        self._accumulate_metric(metrics, "dynamic/kept_groups", kept_group_count)
        self._accumulate_metric(metrics, "dynamic/all_correct_groups", all_correct_groups)
        self._accumulate_metric(metrics, "dynamic/all_wrong_groups", all_wrong_groups)
        self._accumulate_metric(metrics, "dynamic/low_reward_range_groups", low_reward_range_groups)
        self._accumulate_metric(metrics, "dynamic/removed_reseen_groups", removed_reseen_groups)
        self._accumulate_metric(metrics, "dynamic/malformed_groups", malformed_groups)
        self._accumulate_metric(metrics, "dynamic/all_correct_problem_count", len(set(all_correct_problem_keys)))
        self._accumulate_metric(metrics, "dynamic/all_wrong_problem_count", len(set(all_wrong_problem_keys)))
        self._accumulate_metric(
            metrics,
            "dynamic/removed_all_correct_problem_count",
            new_removed_problem_counts.get("all_correct", 0),
        )
        self._accumulate_metric(
            metrics,
            "dynamic/removed_all_wrong_problem_count",
            new_removed_problem_counts.get("all_wrong", 0),
        )
        self._accumulate_metric(metrics, "dynamic/removed_problem_count", sum(new_removed_problem_counts.values()))
        metrics["dynamic/remove_all_wrong_enabled"] = float(self.skill_dynamic_remove_all_wrong)

        if kept_group_count == 0:
            return 0

        keep_indices = torch.tensor(
            [index for group_indices in kept_group_indices for index in group_indices],
            dtype=torch.long,
        )
        batch.reorder(keep_indices)
        return kept_group_count

    def _build_skill_dynamic_candidate(
        self,
        batch_dict: Dict[str, Any],
        metrics: Dict[str, Any],
        timing_raw: Dict[str, float],
        reward_metric_values: Dict[str, List[float]],
    ) -> Optional[DataProto]:
        if self.config.algorithm.adv_estimator == "remax":
            raise NotImplementedError("Skill dynamic sampling refill does not support REMAX.")

        batch: DataProto = DataProto.from_single_dict(batch_dict)
        world_size = self.actor_rollout_wg.world_size
        aligned_batch_size = len(batch) - len(batch) % world_size
        if aligned_batch_size == 0:
            return None
        if aligned_batch_size < len(batch):
            batch = batch[:aligned_batch_size]
        gen_batch = self._pop_generation_batch(batch)

        gen_timing = {}
        with timer("gen", gen_timing):
            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
        self._accumulate_timing(timing_raw, gen_timing)

        batch.non_tensor_batch["uid"] = np.array(
            [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
        )
        batch = batch.repeat(repeat_times=self.config.worker.rollout.n, interleave=True)
        batch = batch.union(gen_batch_output)

        reward_timing = {}
        with timer("reward", reward_timing):
            reward_tensor, reward_metrics = ray.get(self.reward_fn.compute_reward.remote(batch.select(batch_keys=["responses", "response_mask"], non_tensor_batch_keys=["ground_truth"])))
        self._accumulate_timing(timing_raw, reward_timing)

        batch = self._ensure_mutable_tensor_batch(batch)
        batch.batch["token_level_scores"] = reward_tensor
        for key, value in reduce_metrics(reward_metrics).items():
            reward_metric_values[f"reward/{key}"].append(value)

        filter_timing = {}
        with timer("dynamic_filter", filter_timing):
            kept_group_count = self._apply_skill_dynamic_sampling(batch, metrics=metrics)
        self._accumulate_timing(timing_raw, filter_timing)
        if kept_group_count == 0:
            return None
        return batch

    def _iter_train_batches(self) -> Iterator[Dict[str, Any]]:
        while True:
            for batch_dict in progress(self.train_dataloader, desc="Running step", position=1):
                yield batch_dict

    def _iter_retention_batches(self) -> Iterator[Dict[str, Any]]:
        if self.retention_dataloader is None:
            raise RuntimeError("Retention dataloader is not configured.")
        while True:
            for batch_dict in self.retention_dataloader:
                yield batch_dict

    def _build_retention_batch(self, batch_dict: Dict[str, Any]) -> DataProto:
        batch = build_teacher_forced_retention_batch(
            self.tokenizer,
            batch_dict,
            max_response_length=self.config.data.max_response_length,
            rollout_n=self.config.worker.rollout.n,
            target_format=self.config.data.retention_target_format,
        )
        return canonicalize_objective_batch(batch, "stable")

    def _balance_solver_cagrad_batch(self, batch: DataProto, metrics: Dict[str, Any]) -> None:
        objectives = batch.non_tensor_batch.get("cagrad_objective")
        if objectives is None:
            raise ValueError("Solver CAGrad batch is missing cagrad_objective labels.")
        sequence_lengths = batch.batch["attention_mask"].view(len(batch), -1).sum(-1).tolist()
        indices, cagrad_metrics = cagrad_balanced_indices(
            sequence_lengths,
            objectives,
            world_size=self.actor_rollout_wg.world_size,
        )
        batch.reorder(indices)
        metrics.update(cagrad_metrics)

    def _collect_skill_dynamic_refill_batch(
        self,
        train_batches: Iterator[Dict[str, Any]],
        metrics: Dict[str, Any],
        timing_raw: Dict[str, float],
        target_groups: Optional[int] = None,
    ) -> DataProto:
        rollout_n = self.config.worker.rollout.n
        target_groups = self.skill_dynamic_target_groups if target_groups is None else int(target_groups)
        if target_groups <= 0:
            raise ValueError("SKILL_SP_DYNAMIC_TARGET_GROUPS must be positive.")
        current_pool_size = self._current_skill_solver_pool_size()
        if self.skill_solver_pool_raw_size > 0 and current_pool_size < target_groups:
            raise RuntimeError(
                "Skill dynamic sampling active solver pool is smaller than the refill target: "
                f"active_pool={current_pool_size}, raw_pool={self.skill_solver_pool_raw_size}, "
                f"target_groups={target_groups}. Refresh the solver data pool or lower "
                "SKILL_SP_DYNAMIC_TARGET_GROUPS."
            )

        collected_batches: List[DataProto] = []
        collected_groups = 0
        sampled_batches = 0
        discarded_extra_groups = 0
        reward_metric_values: Dict[str, List[float]] = defaultdict(list)

        while collected_groups < target_groups:
            if self.skill_dynamic_max_refill_batches > 0 and sampled_batches >= self.skill_dynamic_max_refill_batches:
                raise RuntimeError(
                    "Skill dynamic sampling could not collect enough mixed-reward groups: "
                    f"collected {collected_groups}/{target_groups} after {sampled_batches} refill batches. "
                    "Increase SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES or refresh the solver data pool."
                )
            batch_timing = {}
            with timer("next_train_batch", batch_timing):
                batch_dict = next(train_batches)
            self._accumulate_timing(timing_raw, batch_timing)
            sampled_batches += 1
            candidate = self._build_skill_dynamic_candidate(
                batch_dict=batch_dict,
                metrics=metrics,
                timing_raw=timing_raw,
                reward_metric_values=reward_metric_values,
            )
            if candidate is None:
                continue

            candidate_groups = len(candidate) // rollout_n
            remaining_groups = target_groups - collected_groups
            if candidate_groups > remaining_groups:
                discarded_extra_groups += candidate_groups - remaining_groups
                candidate = candidate[: remaining_groups * rollout_n]
                candidate_groups = remaining_groups

            collected_batches.append(candidate)
            collected_groups += candidate_groups

        for key, values in reward_metric_values.items():
            if values:
                metrics[key] = float(np.mean(values))

        metrics.update({
            "dynamic/refill_batches": sampled_batches,
            "dynamic/refill_target_groups": target_groups,
            "dynamic/refill_collected_groups": collected_groups,
            "dynamic/refill_discarded_extra_groups": discarded_extra_groups,
        })

        if len(collected_batches) == 1:
            return collected_batches[0]
        concat_timing = {}
        with timer("concat_refill", concat_timing):
            batch = DataProto.concat(collected_batches)
        self._accumulate_timing(timing_raw, concat_timing)
        return batch

    def _add_skill_dynamic_summary_metrics(self, batch: DataProto, metrics: Dict[str, Any]) -> None:
        total_groups = metrics.get("dynamic/total_groups", 0)
        kept_groups = metrics.get("dynamic/kept_groups", 0)
        all_correct_groups = metrics.get("dynamic/all_correct_groups", 0)
        all_wrong_groups = metrics.get("dynamic/all_wrong_groups", 0)
        low_reward_range_groups = metrics.get("dynamic/low_reward_range_groups", 0)
        removed_reseen_groups = metrics.get("dynamic/removed_reseen_groups", 0)
        malformed_groups = metrics.get("dynamic/malformed_groups", 0)
        refill_batches = metrics.get("dynamic/refill_batches", 0)
        collected_groups = metrics.get("dynamic/refill_collected_groups", 0)
        discarded_extra_groups = metrics.get("dynamic/refill_discarded_extra_groups", 0)
        pool_size = self._current_skill_solver_pool_size()

        metrics.update({
            "dynamic/keep_rate": self._safe_divide(kept_groups, total_groups),
            "dynamic/all_correct_rate": self._safe_divide(all_correct_groups, total_groups),
            "dynamic/all_wrong_rate": self._safe_divide(all_wrong_groups, total_groups),
            "dynamic/low_reward_range_rate": self._safe_divide(low_reward_range_groups, total_groups),
            "dynamic/reward_range_epsilon": self.skill_dynamic_reward_range_epsilon,
            "dynamic/removed_reseen_rate": self._safe_divide(removed_reseen_groups, total_groups),
            "dynamic/malformed_rate": self._safe_divide(malformed_groups, total_groups),
            "dynamic/refill_efficiency": self._safe_divide(collected_groups, total_groups),
            "dynamic/mixed_groups_per_refill_batch": self._safe_divide(kept_groups, refill_batches),
            "dynamic/refill_batches_per_update": refill_batches,
            "dynamic/refill_discarded_extra_rate": self._safe_divide(discarded_extra_groups, kept_groups),
            "dynamic/removed_problem_total": len(self.skill_removed_problem_keys),
            "dynamic/pool_size": pool_size,
            "dynamic/pool_size_raw": self.skill_solver_pool_raw_size,
            "dynamic/pool_removed_records": self.skill_solver_pool_raw_size - pool_size,
        })

        if "uid" not in batch.non_tensor_batch:
            return

        uid_to_problem: Dict[str, str] = {}
        users = batch.non_tensor_batch.get("user")
        systems = batch.non_tensor_batch.get("system")
        for index, uid in enumerate(batch.non_tensor_batch["uid"]):
            uid_key = str(uid)
            if uid_key in uid_to_problem:
                continue
            if users is not None:
                system_value = systems[index] if systems is not None else ""
                problem_key = self._problem_key(f"{system_value}\n\n{users[index]}")
            else:
                problem_key = ""
            uid_to_problem[uid_key] = problem_key

        problem_keys = [problem for problem in uid_to_problem.values() if problem]
        unique_problem_count = len(set(problem_keys))
        repeated_problem_count = max(0, len(problem_keys) - unique_problem_count)
        train_group_count = len(uid_to_problem)
        metrics.update({
            "dynamic/train_problem_groups": train_group_count,
            "dynamic/train_unique_problem_count": unique_problem_count,
            "dynamic/train_repeated_problem_count": repeated_problem_count,
            "dynamic/train_repeated_problem_rate": self._safe_divide(repeated_problem_count, train_group_count),
        })

    def _maybe_log_val_generations(
        self, inputs: List[str], outputs: List[str], labels: List[str], scores: List[float]
    ) -> None:
        """Log a table of validation samples"""
        if self.config.trainer.val_generations_to_log <= 0:
            return

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, labels, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        samples = samples[: self.config.trainer.val_generations_to_log]
        self.logger.log_generation(samples, self.global_step)

    def _questioner_training_mode(self) -> bool:
        format_prompt = str(self.config.data.format_prompt or "")
        basename = os.path.basename(format_prompt)
        return basename in {"skill_questioner.jinja", "skill_logical_questioner.jinja"}

    def _questioner_validation_mode(self) -> bool:
        format_prompt = str(self.config.data.format_prompt or "")
        basename = os.path.basename(format_prompt)
        return basename == "skill_questioner.jinja"

    def _apply_questioner_lookahead_weighting(
        self, batch: DataProto, metrics: Dict[str, float]
    ) -> DataProto:
        if self.questioner_lookahead_weighter is None:
            return batch

        skill_ids = batch.non_tensor_batch.get("questioner_skill_id")
        if skill_ids is None:
            skill_ids = [""] * batch.batch["advantages"].shape[0]
        elif hasattr(skill_ids, "tolist"):
            skill_ids = skill_ids.tolist()
        else:
            skill_ids = list(skill_ids)

        batch = self._ensure_mutable_tensor_batch(batch)
        weighted_advantages, weight_metrics = (
            self.questioner_lookahead_weighter.reweight_advantages(
                batch.batch["advantages"], skill_ids
            )
        )
        batch.batch["advantages"] = weighted_advantages
        metrics.update(weight_metrics)
        return batch

    def _build_validation_labels(self, output_texts: List[str], test_batch: DataProto) -> List[str]:
        if not self._questioner_validation_mode():
            return [str(label) for label in test_batch.non_tensor_batch["ground_truth"].tolist()]

        from tool_call.parsing import parse_task_sample
        from tool_call.contracts import check_task_sample_contract

        labels = []
        for output_text in output_texts:
            sample = parse_task_sample(output_text)
            if sample is None:
                labels.append("<invalid generated sample>")
                continue
            contract = check_task_sample_contract(sample)
            labels.append(
                json.dumps(
                    {
                        "answer": sample["answer"],
                        "contract_valid": contract.get("contract_valid", 0.0),
                        "contract_errors": contract.get("contract_errors", []),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        return labels

    def _validate(self) -> Dict[str, Any]:
        reward_tensor_lst = []
        # Lists to collect samples for the table
        sample_inputs, sample_outputs, sample_labels, sample_scores = [], [], [], []
        reward_metrics_lst = defaultdict(list)
        for batch_dict in self.val_dataloader:
            test_batch = DataProto.from_single_dict(batch_dict)
            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            if "multi_modal_data" in test_batch.non_tensor_batch.keys():
                test_gen_batch = test_batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
                )
            else:
                test_gen_batch = test_batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=["raw_prompt_ids"],
                )

            test_gen_batch.meta_info = self.config.worker.rollout.val_override_config
            test_gen_batch.meta_info.update({
                "min_pixels": self.config.data.min_pixels,
                "max_pixels": self.config.data.max_pixels,
            })
            test_gen_batch, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            test_output_gen_batch = self.actor_rollout_wg.generate_sequences(test_gen_batch)
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch, pad_size=pad_size)

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)
            sample_labels.extend(self._build_validation_labels(output_texts, test_batch))
            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            reward_tensor, reward_metrics = ray.get(self.val_reward_fn.compute_reward.remote(test_batch.select(batch_keys=["responses", "response_mask"], non_tensor_batch_keys=["ground_truth"])))

            # Store scores
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_tensor_lst.append(reward_tensor)
            for key, value in reward_metrics.items():
                reward_metrics_lst[key].extend(value)

        self._maybe_log_val_generations(sample_inputs, sample_outputs, sample_labels, sample_scores)
        reward_score = torch.cat(reward_tensor_lst, dim=0).sum(-1).mean().item()
        val_reward_metrics = {f"val/{key}_reward": value for key, value in reduce_metrics(reward_metrics_lst).items()}
        return {"val/reward_score": reward_score, **val_reward_metrics}

    def init_workers(self) -> None:
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout], config=self.config.worker, role="actor_rollout"
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.Critic], config=self.config.worker, role="critic"
            )
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy], config=self.config.worker, role="ref"
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_reward_model:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.RewardModel], config=self.config.worker, role="reward"
            )
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`. Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg: Dict[str, FSDPWorker] = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_reward_model:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

    def _save_checkpoint(self) -> None:
        # path: {save_checkpoint_path}/global_step_{global_step}/{actor,critic}
        folder_path = os.path.join(self.config.trainer.save_checkpoint_path, f"global_step_{self.global_step}")
        actor_path = os.path.join(folder_path, "actor")
        self.actor_rollout_wg.save_checkpoint(actor_path)

        if self.use_critic:
            critic_path = os.path.join(folder_path, "critic")
            self.critic_wg.save_checkpoint(critic_path)

        dataloader_path = os.path.join(folder_path, "dataloader.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_path)

        last_global_step_path = os.path.join(self.config.trainer.save_checkpoint_path, CHECKPOINT_TRACKER)
        with open(last_global_step_path, "w") as f:
            f.write(str(self.global_step))

        # Retain the previous valid checkpoint until every shard, the
        # dataloader state, and the tracker for the new checkpoint have been
        # written successfully. This makes save_limit=1 crash-safe.
        remove_obsolete_ckpt(
            self.config.trainer.save_checkpoint_path, self.global_step, self.config.trainer.save_limit
        )

    def _load_checkpoint(self) -> None:
        if self.config.trainer.load_checkpoint_path is None:
            return

        if "global_step_" not in self.config.trainer.load_checkpoint_path.strip(os.path.sep).split(os.path.sep)[-1]:
            raise ValueError("`load_checkpoint_path` should end with `global_step_*`.")

        print(f"Load from checkpoint: {self.config.trainer.load_checkpoint_path}.")
        self.global_step = int(self.config.trainer.load_checkpoint_path.strip(os.path.sep).split("global_step_")[-1])
        actor_path = os.path.join(self.config.trainer.load_checkpoint_path, "actor")
        self.actor_rollout_wg.load_checkpoint(actor_path)
        if self.use_critic:
            critic_path = os.path.join(self.config.trainer.load_checkpoint_path, "critic")
            self.critic_wg.load_checkpoint(critic_path)

        dataloader_path = os.path.join(self.config.trainer.load_checkpoint_path, "dataloader.pt")
        if os.path.exists(dataloader_path):
            dataloader_state_dict = torch.load(dataloader_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"No dataloader state found at {dataloader_path}, will start from scratch.")

    def _balance_batch(self, batch: DataProto, metrics: Dict[str, Any], logging_prefix: str = "global_seqlen") -> None:
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def _validate_after_training(self, val_metrics: Optional[Dict[str, Any]]) -> None:
        if self.val_reward_fn is None or self.config.trainer.val_freq <= 0:
            return

        if val_metrics is None or self.global_step % self.config.trainer.val_freq != 0:
            val_metrics = self._validate()
            self.logger.log(data=val_metrics, step=self.global_step)

        print(f"Final validation metrics: {convert_dict_to_str(val_metrics)}")

    def _fit_skill_dynamic_refill(self, val_metrics: Optional[Dict[str, Any]]) -> None:
        train_batches = self._iter_train_batches()
        retention_batches = self._iter_retention_batches() if self.solver_cagrad_enabled else None
        plastic_target_groups = self.skill_dynamic_target_groups
        if self.solver_cagrad_enabled:
            plastic_target_groups -= self.config.data.retention_batch_size

        while self.global_step < self.training_steps:
            self.global_step += 1

            metrics, timing_raw = {}, {}
            with timer("step", timing_raw):
                batch = self._collect_skill_dynamic_refill_batch(
                    train_batches=train_batches,
                    metrics=metrics,
                    timing_raw=timing_raw,
                    target_groups=plastic_target_groups,
                )
                self._add_skill_dynamic_summary_metrics(batch, metrics)

                if self.solver_cagrad_enabled:
                    if retention_batches is None:
                        raise RuntimeError("Retention iterator is unavailable for Solver CAGrad.")
                    with timer("retention_batch", timing_raw):
                        plastic_batch = canonicalize_objective_batch(batch, PLASTIC_OBJECTIVE)
                        stable_batch = self._build_retention_batch(next(retention_batches))
                        batch = DataProto.concat([plastic_batch, stable_batch])
                    with timer("balance_batch", timing_raw):
                        self._balance_solver_cagrad_batch(batch, metrics=metrics)
                else:
                    # Balance ordinary training batches without objective stratification.
                    with timer("balance_batch", timing_raw):
                        self._balance_batch(batch, metrics=metrics)

                # compute global_valid tokens
                batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                # recompute old_log_probs
                with timer("old", timing_raw):
                    old_log_probs = self.actor_rollout_wg.compute_log_probs(batch)
                    batch = batch.union(old_log_probs)

                # compute ref_log_probs
                if self.use_reference_policy:
                    with timer("ref", timing_raw):
                        ref_log_probs = self.ref_policy_wg.compute_ref_log_probs(batch)
                        batch = batch.union(ref_log_probs)

                # compute values
                if self.use_critic:
                    with timer("values", timing_raw):
                        values = self.critic_wg.compute_values(batch)
                        batch = batch.union(values)

                with timer("adv", timing_raw):
                    # apply kl penalty if available
                    if not self.config.algorithm.use_kl_loss and self.use_reference_policy:
                        batch, kl_metrics = apply_kl_penalty(batch, self.kl_ctrl, self.config.algorithm.kl_penalty)
                        metrics.update(kl_metrics)
                    else:
                        batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                    # compute advantages, executed on the driver process
                    batch = compute_advantage(
                        batch,
                        adv_estimator=self.config.algorithm.adv_estimator,
                        gamma=self.config.algorithm.gamma,
                        lam=self.config.algorithm.lam,
                    )
                    batch = self._apply_questioner_lookahead_weighting(batch, metrics)

                # update critic
                if self.use_critic:
                    with timer("update_critic", timing_raw):
                        critic_output = self.critic_wg.update_critic(batch)

                    critic_metrics = reduce_metrics(critic_output.non_tensor_batch)
                    metrics.update(critic_metrics)

                # update actor
                if self.config.trainer.critic_warmup <= self.global_step:
                    with timer("update_actor", timing_raw):
                        actor_output = self.actor_rollout_wg.update_actor(batch)

                    actor_metrics = reduce_metrics(actor_output.non_tensor_batch)
                    metrics.update(actor_metrics)

                # validate
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.val_freq > 0
                    and self.global_step % self.config.trainer.val_freq == 0
                ):
                    with timer("validation", timing_raw):
                        val_metrics = self._validate()

                    metrics.update(val_metrics)

                if self.config.trainer.save_freq > 0 and self.global_step % self.config.trainer.save_freq == 0:
                    with timer("save_checkpoint", timing_raw):
                        self._save_checkpoint()

            # collect metrics
            num_gpus = self.resource_pool_manager.get_num_gpus()
            metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
            metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
            metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, num_gpus=num_gpus))

            self.logger.log(data=metrics, step=self.global_step)

        self._validate_after_training(val_metrics)

        if self.config.trainer.save_final and (
            self.config.trainer.save_freq <= 0 or self.global_step % self.config.trainer.save_freq != 0
        ):
            self._save_checkpoint()

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        self.logger = Tracker(loggers=self.config.trainer.logger, config=self.config.to_dict())
        self.global_step = 0
        val_metrics: Optional[Dict[str, Any]] = None

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.val_before_train:
            val_metrics = self._validate()
            self.logger.log(data=val_metrics, step=self.global_step)
            if self.config.trainer.val_only:
                return

        if self.skill_dynamic_sampling:
            self._fit_skill_dynamic_refill(val_metrics)
            return

        for _ in progress(range(self.config.trainer.total_epochs), desc="Epoch", position=0):
            if self.global_step >= self.training_steps:
                break

            for batch_dict in progress(self.train_dataloader, desc="Running step", position=1):
                if self.global_step >= self.training_steps:
                    break

                self.global_step += 1

                metrics, timing_raw = {}, {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                if "multi_modal_data" in batch.non_tensor_batch.keys():
                    gen_batch = batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
                    )
                    gen_batch.meta_info.update({
                        "min_pixels": self.config.data.min_pixels,
                        "max_pixels": self.config.data.max_pixels,
                    })
                else:
                    gen_batch = batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids"],
                    )

                with timer("step", timing_raw):
                    # generate a batch
                    with timer("gen", timing_raw):  # wg: worker group
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)

                    if self.config.algorithm.adv_estimator == "remax":
                        with timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["temperature"] = 0
                            gen_baseline_batch.meta_info["n"] = 1
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor, _ = ray.get(self.reward_fn.compute_reward.remote(batch.select(batch_keys=["responses", "response_mask"], non_tensor_batch_keys=["ground_truth"])))
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))
                            batch.batch["reward_baselines"] = reward_baseline_tensor
                            del gen_baseline_batch, gen_baseline_output

                    batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                    )
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.worker.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)
                    del gen_batch_output

                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    with timer("balance_batch", timing_raw):
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    # compute reward
                    with timer("reward", timing_raw):
                        reward_ref = self.reward_fn.compute_reward.remote(batch.select(batch_keys=["responses", "response_mask"], non_tensor_batch_keys=["ground_truth"]))

                    # recompute old_log_probs
                    with timer("old", timing_raw):
                        old_log_probs = self.actor_rollout_wg.compute_log_probs(batch)
                        batch = batch.union(old_log_probs)
                        del old_log_probs

                    # compute ref_log_probs
                    if self.use_reference_policy:
                        with timer("ref", timing_raw):
                            ref_log_probs = self.ref_policy_wg.compute_ref_log_probs(batch)
                            batch = batch.union(ref_log_probs)
                            del ref_log_probs

                    # compute values
                    if self.use_critic:
                        with timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with timer("adv", timing_raw):
                        # get token level scores
                        reward_tensor, reward_metrics = ray.get(reward_ref)
                        del reward_ref
                        batch = self._ensure_mutable_tensor_batch(batch)
                        batch.batch["token_level_scores"] = reward_tensor
                        reward_metrics = {f"reward/{k}": v for k, v in reduce_metrics(reward_metrics).items()}
                        metrics.update(reward_metrics)

                        # apply kl penalty if available
                        if not self.config.algorithm.use_kl_loss and self.use_reference_policy:
                            # apply kl penalty to reward
                            batch, kl_metrics = apply_kl_penalty(batch, self.kl_ctrl, self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # compute advantages, executed on the driver process
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                        )
                        batch = self._apply_questioner_lookahead_weighting(batch, metrics)

                    # update critic
                    if self.use_critic:
                        with timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)

                        critic_metrics = reduce_metrics(critic_output.non_tensor_batch)
                        metrics.update(critic_metrics)

                    # update actor
                    if self.config.trainer.critic_warmup <= self.global_step:
                        with timer("update_actor", timing_raw):
                            actor_output = self.actor_rollout_wg.update_actor(batch)

                        actor_metrics = reduce_metrics(actor_output.non_tensor_batch)
                        metrics.update(actor_metrics)

                    # validate
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.val_freq > 0
                        and self.global_step % self.config.trainer.val_freq == 0
                    ):
                        with timer("validation", timing_raw):
                            val_metrics = self._validate()

                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and self.global_step % self.config.trainer.save_freq == 0:
                        with timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # collect metrics
                num_gpus = self.resource_pool_manager.get_num_gpus()
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, num_gpus=num_gpus))

                self.logger.log(data=metrics, step=self.global_step)
                del batch, gen_batch, batch_dict, reward_tensor
                gc.collect()
                if os.getenv("SKILL_SP_TRIM_CPU_HEAP", "0") == "1":
                    try:
                        ctypes.CDLL(None).malloc_trim(0)
                    except AttributeError:
                        pass

        self._validate_after_training(val_metrics)

        if self.config.trainer.save_final and (
            self.config.trainer.save_freq <= 0 or self.global_step % self.config.trainer.save_freq != 0
        ):
            self._save_checkpoint()
