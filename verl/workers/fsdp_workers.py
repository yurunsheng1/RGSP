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
The main entry point to run the PPO algorithm
"""

from pathlib import Path
import os
from typing import Literal, Optional, Union

import numpy as np
import psutil
import torch
import torch.distributed as dist
from copy import deepcopy
from accelerate import init_empty_weights
from codetiming import Timer
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffload, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoModelForTokenClassification,
    GenerationConfig,
    PreTrainedModel,
)

from ..models.monkey_patch import (
    GEMMA4_MIXED_ATTENTION,
    apply_ulysses_patch,
    normalize_gemma4_mixed_attention_name,
    register_gemma4_mixed_attention,
)
from ..protocol import DataProto
from ..utils.cpu_memory import run_in_rank_waves, trim_cpu_heap, load_with_reclaimed_mappings
from ..single_controller.base import Worker
from ..single_controller.base.decorator import Dispatch, register
from ..utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from ..utils.flops_counter import FlopsCounter
from ..utils.fsdp_utils import (
    get_fsdp_wrap_policy,
    get_init_fn,
    load_fsdp_model,
    load_fsdp_optimizer,
    offload_fsdp_model,
    offload_fsdp_optimizer,
)
from ..utils.model_freeze import freeze_multimodal_components
from ..utils.dataset import process_image
from ..utils.model_utils import print_gpu_memory_usage, print_model_size
from ..utils.tokenizer import get_processor, get_tokenizer
from ..utils.torch_dtypes import PrecisionType
from ..utils.torch_functional import AnyPrecisionAdamW, get_constant_schedule_with_warmup
from ..utils.transformers_compat import ensure_remote_modeling_import_compat, no_init_weights_context
from .config import ActorConfig, CriticConfig, FSDPConfig, ModelConfig, OptimConfig, RefConfig, WorkerConfig
from .rollout import vLLMRollout
from .sharding_manager import FSDPVLLMShardingManager
from .sharding_manager.fsdp_ulysses import FSDPUlyssesShardingManager


def _auto_model_supports_config(auto_class, config) -> bool:
    model_mapping = getattr(auto_class, "_model_mapping", None)
    if model_mapping is None:
        return False
    return type(config) in model_mapping.keys()


def _is_gemma4_config(config) -> bool:
    return getattr(config, "model_type", None) in ("gemma4", "gemma4_unified")


def _normalize_mistral3_tie_word_embeddings(config) -> None:
    text_config = getattr(config, "text_config", None)
    if getattr(config, "model_type", None) != "mistral3" or text_config is None:
        return

    if getattr(text_config, "tie_word_embeddings", None) is False:
        # Some Ministral3 checkpoints ship a stale top-level tie flag even
        # though the text model and checkpoint lm_head are untied. Leaving it
        # true makes model.tie_weights() overwrite lm_head with input embeddings.
        config.tie_word_embeddings = False


class FSDPWorker(Worker):
    def __init__(
        self,
        config: WorkerConfig,
        role: Literal["actor", "critic", "rollout", "ref", "actor_rollout", "actor_rollout_ref"],
    ):
        super().__init__()
        self.config = config
        self.role = role

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")

        # improve numerical stability
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        self._is_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
        self._is_critic = self.role == "critic"
        self._is_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref"]
        self._is_ref = self.role in ["ref", "actor_rollout_ref"]
        self._cache = {}

        self._use_param_offload = False
        self._use_optimizer_offload = False
        if self._is_actor:
            self._use_param_offload = self.config.actor.offload.offload_params
            self._use_optimizer_offload = self.config.actor.offload.offload_optimizer
            self._init_config(self.config.actor, "actor")
        elif self._is_critic:
            self._use_param_offload = self.config.critic.offload.offload_params
            self._use_optimizer_offload = self.config.critic.offload.offload_optimizer
            self._init_config(self.config.critic, "critic")
        elif self._is_ref:  # NOTE: it seems that manual offload is slower than FSDP offload
            self._use_param_offload = self.config.ref.offload.offload_params
            self._init_config(self.config.ref, "ref")

    def _init_config(
        self, config: Union[ActorConfig, CriticConfig, RefConfig], role: Literal["actor", "critic", "ref"]
    ):
        world_size = dist.get_world_size()
        fsdp_size = config.fsdp.fsdp_size
        if fsdp_size <= 0 or fsdp_size >= world_size:
            self.device_mesh = init_device_mesh("cuda", mesh_shape=(world_size,), mesh_dim_names=("fsdp",))
        else:  # hsdp
            self.device_mesh = init_device_mesh(
                "cuda", mesh_shape=(world_size // fsdp_size, fsdp_size), mesh_dim_names=("ddp", "fsdp")
            )

        if config.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(
                "cuda",
                mesh_shape=(
                    world_size // config.ulysses_sequence_parallel_size,
                    config.ulysses_sequence_parallel_size,
                ),
                mesh_dim_names=("dp", "sp"),
            )
        else:
            self.ulysses_device_mesh = None

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        if not hasattr(config, "global_batch_size"):  # ref model
            return

        if self.config.rollout.n > 1:
            config.global_batch_size *= self.config.rollout.n
            self.print_rank0(f"{role} will use global batch size {config.global_batch_size}.")

        config.global_batch_size_per_device = (
            config.global_batch_size // self.device_mesh.size() * config.ulysses_sequence_parallel_size
        )
        if config.global_batch_size_per_device == 0:
            raise ValueError(f"{role} global batch size * ulysses size must be larger than num gpus.")

        if config.global_batch_size_per_device % config.micro_batch_size_per_device_for_update != 0:
            raise ValueError(f"{role} global batch size per device must be divisible by the micro batch size.")

        if (
            config.fsdp.enable_cpu_offload
            and config.global_batch_size_per_device != config.micro_batch_size_per_device_for_update
        ):
            raise ValueError(f"{role} cannot use FSDP's CPU offload when gradient accumulation is enabled.")

    def _build_model_optimizer(
        self,
        model_config: ModelConfig,
        fsdp_config: FSDPConfig,
        optim_config: Optional[OptimConfig],
        padding_free: bool = False,
    ) -> None:
        ensure_remote_modeling_import_compat()
        if os.getenv("SKILL_SP_SHARE_TEXT_WORKER_TOKENIZER", "0") == "1":
            # Actor and reference are colocated objects in the same WorkerDict.
            # They use identical, immutable tokenizer settings in this text run.
            cache = getattr(FSDPWorker, "_text_tokenizer_cache", None)
            if cache is None:
                cache = FSDPWorker._text_tokenizer_cache = {}
            key = (model_config.tokenizer_path, model_config.trust_remote_code)
            if key not in cache:
                cache[key] = get_tokenizer(
                    model_config.tokenizer_path,
                    trust_remote_code=model_config.trust_remote_code, use_fast=True,
                )
            self.tokenizer = cache[key]
            self.processor = None
        else:
            self.tokenizer = get_tokenizer(
                model_config.tokenizer_path,
                trust_remote_code=model_config.trust_remote_code,
                use_fast=True,
            )
            self.processor = get_processor(
                model_config.tokenizer_path,
                trust_remote_code=model_config.trust_remote_code,
                use_fast=True,
            )
        self.model_config = AutoConfig.from_pretrained(
            model_config.model_path,
            trust_remote_code=model_config.trust_remote_code,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            **model_config.override_config,
        )
        _normalize_mistral3_tie_word_embeddings(self.model_config)

        try:
            self.generation_config = GenerationConfig.from_pretrained(model_config.model_path)
        except Exception:
            self.generation_config = GenerationConfig.from_model_config(self.model_config)

        self.print_rank0(f"Model config: {self.model_config}")

        normalized_attn_implementation = normalize_gemma4_mixed_attention_name(model_config.attn_implementation)
        if normalized_attn_implementation != model_config.attn_implementation:
            self.print_rank0(
                f"Normalizing legacy attention implementation {model_config.attn_implementation!r} "
                f"to {normalized_attn_implementation!r}."
            )
            model_config.attn_implementation = normalized_attn_implementation

        if model_config.attn_implementation == GEMMA4_MIXED_ATTENTION:
            if not _is_gemma4_config(self.model_config):
                raise ValueError(f"{GEMMA4_MIXED_ATTENTION} is only supported for Gemma4 models.")
            if padding_free:
                raise ValueError(f"{GEMMA4_MIXED_ATTENTION} requires padding_free=false.")
            register_gemma4_mixed_attention()
            self.print_rank0("Gemma4 mixed FA2/SDPA attention registered!")

        if padding_free:
            apply_ulysses_patch(self.model_config.model_type)
            self.print_rank0("Ulysses patch applied!")

        if fsdp_config.torch_dtype is None:
            torch_dtype = torch.float32 if self._is_actor or self._is_critic else torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(fsdp_config.torch_dtype)

        if self._is_critic:
            auto_class = AutoModelForTokenClassification
        elif _is_gemma4_config(self.model_config) and _auto_model_supports_config(
            AutoModelForMultimodalLM,
            self.model_config,
        ):
            auto_class = AutoModelForMultimodalLM
        elif type(self.model_config) in AutoModelForImageTextToText._model_mapping.keys():
            auto_class = AutoModelForImageTextToText
        else:
            auto_class = AutoModelForCausalLM

        load_ranks_per_batch = int(os.getenv("SKILL_SP_MODEL_LOAD_RANKS_PER_BATCH", "0"))

        def load_model():
            if (not fsdp_config.enable_rank0_init) or self.device_mesh.get_local_rank("fsdp") == 0:
                model = auto_class.from_pretrained(
                    model_config.model_path,
                    config=self.model_config,
                    torch_dtype='bfloat16',
                    attn_implementation=model_config.attn_implementation,
                    device_map="cpu" if fsdp_config.enable_rank0_init else "cuda",
                    low_cpu_mem_usage=True,
                    trust_remote_code=model_config.trust_remote_code,
                )
            else:
                with no_init_weights_context(), init_empty_weights():
                    model = auto_class.from_config(
                        self.model_config,
                        torch_dtype='bfloat16',
                        attn_implementation=model_config.attn_implementation,
                        trust_remote_code=model_config.trust_remote_code,
                    )

            assert isinstance(model, PreTrainedModel)  # lint
            model.tie_weights()  # avoid hanging
            model = model.to(torch_dtype)
            if load_ranks_per_batch:
                torch.cuda.synchronize()
                for checkpoint_file in Path(model_config.model_path).glob("*.safetensors"):
                    FSDPCheckpointManager._drop_checkpoint_file_cache(str(checkpoint_file))
                trim_cpu_heap()
            return model

        model = run_in_rank_waves(
            lambda: load_with_reclaimed_mappings(load_model, model_config.model_path),
            rank=dist.get_rank(), world_size=dist.get_world_size(),
            barrier=dist.barrier, ranks_per_batch=load_ranks_per_batch,
        )
        if model_config.enable_gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if not (self._is_actor or self._is_critic):
            model.requires_grad_(False)

        if model_config.freeze_vision_tower:
            frozen_components = freeze_multimodal_components(model)
            if frozen_components:
                fsdp_config.use_orig_params = True
                self.print_rank0(
                    f"Multimodal components are set to not trainable: {', '.join(frozen_components)}."
                )
            else:
                self.print_rank0("No multimodal components found to freeze.")

        dist.barrier()
        # All ranks finished loading; the model now lives on GPU. Release clean
        # checkpoint pages before rollout workers allocate their CPU memory.
        if self.device_mesh.get_local_rank("fsdp") == 0:
            for checkpoint_file in Path(model_config.model_path).glob("*.safetensors"):
                FSDPCheckpointManager._drop_checkpoint_file_cache(str(checkpoint_file))
        dist.barrier()
        print_model_size(model)
        print_gpu_memory_usage("After huggingface model init")
        mixed_precision = MixedPrecision(
            param_dtype=PrecisionType.to_dtype(fsdp_config.mp_param_dtype),
            reduce_dtype=PrecisionType.to_dtype(fsdp_config.mp_reduce_dtype),
            buffer_dtype=PrecisionType.to_dtype(fsdp_config.mp_buffer_dtype),
        )
        auto_wrap_policy = get_fsdp_wrap_policy(model)
        self.print_rank0(f"FSDP wrap policy: {auto_wrap_policy}.")

        if self.device_mesh.ndim == 2:
            if fsdp_config.enable_full_shard:
                sharding_strategy = ShardingStrategy.HYBRID_SHARD
            else:
                sharding_strategy = ShardingStrategy._HYBRID_SHARD_ZERO2
        else:
            if fsdp_config.enable_full_shard:
                sharding_strategy = ShardingStrategy.FULL_SHARD
            else:
                sharding_strategy = ShardingStrategy.SHARD_GRAD_OP

        if fsdp_config.enable_cpu_offload:
            cpu_offload = CPUOffload(offload_params=True)
        else:
            cpu_offload = None

        if fsdp_config.enable_rank0_init:
            sync_module_states = True
            param_init_fn = get_init_fn(model, device="cuda") if self.rank != 0 else None
        else:
            sync_module_states = False
            param_init_fn = None

        self.fsdp_module = FSDP(
            model,
            sharding_strategy=sharding_strategy,
            cpu_offload=cpu_offload,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mixed_precision,
            param_init_fn=param_init_fn,
            device_id=torch.cuda.current_device(),
            sync_module_states=sync_module_states,
            forward_prefetch=False,
            use_orig_params=fsdp_config.use_orig_params,
            device_mesh=self.device_mesh,
        )
        print_gpu_memory_usage("After FSDP module init")

        if self._is_actor or self._is_critic:
            if optim_config.strategy == "adamw":
                self.optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, self.fsdp_module.parameters()),
                    lr=optim_config.lr,
                    betas=optim_config.betas,
                    weight_decay=optim_config.weight_decay,
                    fused=True,
                )
            elif optim_config.strategy == "adamw_bf16":
                self.optimizer = AnyPrecisionAdamW(
                    filter(lambda p: p.requires_grad, self.fsdp_module.parameters()),
                    lr=optim_config.lr,
                    betas=optim_config.betas,
                    weight_decay=optim_config.weight_decay,
                )
            else:
                raise NotImplementedError(f"Optimizer {optim_config.strategy} not supported.")

            num_warmup_steps = int(optim_config.lr_warmup_ratio * optim_config.training_steps)
            self.lr_scheduler = get_constant_schedule_with_warmup(
                optimizer=self.optimizer, num_warmup_steps=num_warmup_steps
            )
            print_gpu_memory_usage("After optimizer init")
        else:
            self.optimizer, self.lr_scheduler = None, None

    def _build_rollout(self) -> None:
        tp_size = self.config.rollout.tensor_parallel_size
        dp_size = self.world_size // tp_size
        assert self.world_size % tp_size == 0, (
            f"rollout world size: {self.world_size} is not divisible by tp size: {tp_size}"
        )
        rollout_device_mesh = init_device_mesh("cuda", mesh_shape=(dp_size, tp_size), mesh_dim_names=("dp", "tp"))
        self.rollout = vLLMRollout(
            model_path=self.config.actor.model.model_path,
            config=self.config.rollout,
            tokenizer=self.tokenizer,
        )
        self.rollout_sharding_manager = FSDPVLLMShardingManager(
            module=self.fsdp_module,
            inference_engine=self.rollout.inference_engine,
            device_mesh=rollout_device_mesh,
        )
        print_gpu_memory_usage("After vllm init")

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        if self._is_critic:
            model_config = self.config.critic.model
            fsdp_config = self.config.critic.fsdp
            optim_config = self.config.critic.optim
            padding_free = self.config.critic.padding_free
            role = "critic"
        elif self._is_actor:
            model_config = self.config.actor.model
            fsdp_config = self.config.actor.fsdp
            optim_config = self.config.actor.optim
            padding_free = self.config.actor.padding_free
            role = "actor"
        elif self._is_ref:
            model_config = self.config.actor.model
            fsdp_config = self.config.ref.fsdp
            optim_config = None
            padding_free = self.config.ref.padding_free
            role = "ref"
        else:
            raise ValueError(f"Unknown role {role}.")

        if self._is_actor or self._is_critic or self._is_ref:
            self._build_model_optimizer(
                model_config=model_config,
                fsdp_config=fsdp_config,
                optim_config=optim_config,
                padding_free=padding_free,
            )
            if self._use_param_offload:
                offload_fsdp_model(self.fsdp_module)
                print_gpu_memory_usage(f"After offload {role} model during init")

            if self._use_optimizer_offload:
                offload_fsdp_optimizer(optimizer=self.optimizer)
                print_gpu_memory_usage(f"After offload {role} optimizer during init")

        if self._is_actor:
            from .actor.dp_actor import DataParallelPPOActor  # lazy import

            self.actor = DataParallelPPOActor(
                config=self.config.actor,
                actor_module=self.fsdp_module,
                actor_optimizer=self.optimizer,
            )

        if self._is_critic:
            from .critic.dp_critic import DataParallelPPOCritic  # lazy import

            self.critic = DataParallelPPOCritic(
                config=self.config,
                critic_module=self.fsdp_module,
                critic_optimizer=self.optimizer,
            )

        if self._is_rollout:
            self._build_rollout()

        if self._is_ref:
            from .actor.dp_actor import DataParallelPPOActor  # lazy import

            self.ref_policy = DataParallelPPOActor(
                config=self.config.ref,
                actor_module=self.fsdp_module,
            )

        if self._is_actor or self._is_critic:
            self.flops_counter = FlopsCounter(self.model_config)
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.fsdp_module,
                optimizer=self.optimizer,
                lr_scheduler=self.lr_scheduler,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
            )
        trim_cpu_heap()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, path: str):
        assert self._is_actor or self._is_critic
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        self.checkpoint_manager.save_checkpoint(path)
        dist.barrier()
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, path: str):
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        self.checkpoint_manager.load_checkpoint(path)
        dist.barrier()
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:  # avoid OOM in resuming
            offload_fsdp_optimizer(self.optimizer)

    def preprocess_multi_modal_data(self, data: DataProto):
        # inplace load & process image data
        min_pixels = data.meta_info["min_pixels"]
        max_pixels = data.meta_info["max_pixels"]
        multi_modal_data_copy = deepcopy(data.non_tensor_batch["multi_modal_data"])

        processed_images = []
        for multi_modal_data in multi_modal_data_copy:
            processed_per_query_images = []
            for image in multi_modal_data['image']:
                processed_per_query_images.append(
                    process_image(image, min_pixels=min_pixels, max_pixels=max_pixels)
                )
            processed_images.append(processed_per_query_images)

        # Note: Using the alternative (commented) code below to process images can lead to subtle resize issues:
        # For example: an image with size (656, 369) should be resized to (682, 383) with `min_pixels=512 ** 2`,
        # however, it will produce an image with size (683, 383) when using the following for loop.
        # (But it works normally when directly applying `process_image` to this image).
        # This behavior is unexpected and difficult to explain.
        # The code above works normally.

        # images = [multi_modal_data['image'] for multi_modal_data in multi_modal_data_copy]
        # for i, per_query_images in enumerate(images):
        #     for j, image in enumerate(per_query_images):
        #         images[i][j] = process_image(image, min_pixels=min_pixels, max_pixels=max_pixels)

        multi_modal_inputs = np.array([
            dict(self.processor.image_processor(images=per_query_images, videos=None))
            for per_query_images in processed_images
        ], dtype=object)
        data.non_tensor_batch["multi_modal_inputs"] = multi_modal_inputs

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data: DataProto):
        assert self._is_actor
        if "multi_modal_inputs" in self._cache:
            data.non_tensor_batch['multi_modal_inputs'] = deepcopy(self._cache['multi_modal_inputs'])
        elif "multi_modal_data" in data.non_tensor_batch:
            self.preprocess_multi_modal_data(data)

        data = data.to(torch.cuda.current_device())

        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            load_fsdp_optimizer(optimizer=self.optimizer)

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            with Timer(name="update_policy", logger=None) as timer:
                metrics = self.actor.update_policy(data=data)

            delta_time = timer.last
            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu_actor"] = (
                estimated_flops * self.config.actor.ppo_epochs / (promised_flops * self.world_size)
            )
            metrics["perf/max_memory_allocated_gb"] = (
                torch.cuda.max_memory_allocated() - self.rollout_sharding_manager.freed_bytes
            ) / (1024**3)
            metrics["perf/max_memory_reserved_gb"] = (
                torch.cuda.max_memory_reserved() - self.rollout_sharding_manager.freed_bytes
            ) / (1024**3)
            metrics["perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (1024**3)

            self.lr_scheduler.step()
            lr = self.lr_scheduler.get_last_lr()[0]
            metrics["actor/lr"] = lr

            # Metrics should be in non_tensor_batch instead of meta_info, as DataProto not concat meta_info.
            output = DataProto(
                non_tensor_batch={
                    key: np.array([value] if np.isscalar(value) else value) for key, value in metrics.items()
                }
            )

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            offload_fsdp_optimizer(optimizer=self.optimizer)

        output = output.to("cpu")
        trim_cpu_heap()
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        assert self._is_rollout

        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        meta_info = {
            "eos_token_id": self.generation_config.eos_token_id
            if self.generation_config is not None
            else self.tokenizer.eos_token_id,
            "pad_token_id": self.generation_config.pad_token_id
            if self.generation_config is not None
            else self.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)
        if os.getenv("SKILL_SP_GPU_ROLLOUT_TENSORS", "0") == "1":
            prompts = prompts.to(torch.cuda.current_device())
            trim_cpu_heap()
        with self.rollout_sharding_manager:
            # after parameters sync with rollout, offload actor model to CPU
            if self._use_param_offload:
                offload_fsdp_model(self.fsdp_module)

            if self._use_optimizer_offload:
                offload_fsdp_optimizer(optimizer=self.optimizer)

            prompts = self.rollout_sharding_manager.preprocess_data(prompts)

            # load image data
            cached_multi_modal_data = None
            if "multi_modal_data" in prompts.non_tensor_batch:
                cached_multi_modal_data = deepcopy(prompts.non_tensor_batch["multi_modal_data"])
                min_pixels = prompts.meta_info['min_pixels']
                max_pixels = prompts.meta_info['max_pixels']
                processed_images = []
                for i, multi_modal_data in enumerate(prompts.non_tensor_batch["multi_modal_data"]):
                    for j, image in enumerate(multi_modal_data["image"]):
                        multi_modal_data['image'][j] = process_image(image, min_pixels=min_pixels, max_pixels=max_pixels)
                    processed_images.append(multi_modal_data)
                prompts.non_tensor_batch["multi_modal_data"] = processed_images

            output = self.rollout.generate_sequences(prompts=prompts)

            if cached_multi_modal_data is not None:
                sampling_n = prompts.meta_info.get("n", self.config.rollout.n)
                # restore multi_modal_data
                output.non_tensor_batch["multi_modal_data"] = cached_multi_modal_data
                if sampling_n > 1:
                    output.non_tensor_batch["multi_modal_data"] = np.repeat(
                        output.non_tensor_batch["multi_modal_data"], repeats=sampling_n, axis=0,
                    )

            output = self.rollout_sharding_manager.postprocess_data(output)

        # Streaming RPC copies one tensor at a time to CPU during serialization.
        if os.getenv("SKILL_SP_GPU_ROLLOUT_TENSORS", "0") != "1" or os.getenv("SKILL_SP_STREAM_DATAPROTO", "0") != "1":
            output = output.to("cpu")
        trim_cpu_heap()
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_probs(self, data: DataProto):
        assert self._is_actor
        self._cache.clear()
        if "multi_modal_data" in data.non_tensor_batch:
            self.preprocess_multi_modal_data(data)
            # create cache for multi_modal_inputs
            self._cache['multi_modal_inputs'] = deepcopy(data.non_tensor_batch['multi_modal_inputs'])

        data = data.to(torch.cuda.current_device())
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        # we should always recompute old_log_probs when it is HybridEngine
        data.meta_info["temperature"] = self.config.rollout.temperature
        # perform recompute log_prob
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            output = self.actor.compute_log_prob(data=data)
            output = DataProto.from_dict(
                tensors={"old_log_probs": output}, meta_info={"temperature": self.config.rollout.temperature}
            )
            output = self.ulysses_sharding_manager.postprocess_data(output)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1:
            self.fsdp_module._handle.reshard(True)

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        output = output.to("cpu")
        trim_cpu_heap()
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_ref_log_probs(self, data: DataProto):
        # The `self._cache` is empty here since cached `multi_modal_inputs` is only saved in the actor's _cache,
        # not in the ref_policy's or critic's caches.
        assert self._is_ref
        if "multi_modal_inputs" in self._cache:
            data.non_tensor_batch['multi_modal_inputs'] = deepcopy(self._cache['multi_modal_inputs'])
        elif "multi_modal_data" in data.non_tensor_batch:
            self.preprocess_multi_modal_data(data)

        data = data.to(torch.cuda.current_device())
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        data.meta_info["temperature"] = self.config.rollout.temperature
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            output = self.ref_policy.compute_log_prob(data=data)
            output = DataProto.from_dict(tensors={"ref_log_probs": output})
            output = self.ulysses_sharding_manager.postprocess_data(output)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1:
            self.fsdp_module._handle.reshard(True)

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        output = output.to("cpu")
        trim_cpu_heap()
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_values(self, data: DataProto):
        assert self._is_critic
        # The `self._cache` is empty here since cached `multi_modal_inputs` is only saved in the actor's _cache,
        # not in the ref_policy's or critic's caches.
        if "multi_modal_inputs" in self._cache:
            data.non_tensor_batch['multi_modal_inputs'] = deepcopy(self._cache['multi_modal_inputs'])
        elif "multi_modal_data" in data.non_tensor_batch:
            self.preprocess_multi_modal_data(data)

        data = data.to(torch.cuda.current_device())
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            values = self.critic.compute_values(data=data)
            output = DataProto.from_dict(tensors={"values": values})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        output = output.to("cpu")
        trim_cpu_heap()
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_critic(self, data: DataProto):
        # The `self._cache` is empty here since cached `multi_modal_inputs` is only saved in the actor's _cache,
        # not in the ref_policy's or critic's caches.
        if "multi_modal_inputs" in self._cache:
            data.non_tensor_batch['multi_modal_inputs'] = deepcopy(self._cache['multi_modal_inputs'])
        elif "multi_modal_data" not in data.non_tensor_batch:
            self.preprocess_multi_modal_data(data)

        data = data.to(torch.cuda.current_device())
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            load_fsdp_optimizer(optimizer=self.optimizer)

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            with Timer(name="update_critic", logger=None) as timer:
                metrics = self.critic.update_critic(data=data)

            delta_time = timer.last
            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu_critic"] = (
                estimated_flops * self.config.actor.ppo_epochs / (promised_flops * self.world_size)
            )

            self.lr_scheduler.step()
            lr = self.lr_scheduler.get_last_lr()[0]
            metrics["critic/lr"] = lr

            # Metrics should be in non_tensor_batch instead of meta_info, as DataProto not concat meta_info.
            output = DataProto(
                non_tensor_batch={
                    metric: np.array([value] if np.isscalar(value) else value) for metric, value in metrics.items()
                }
            )

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            offload_fsdp_optimizer(optimizer=self.optimizer)

        output = output.to("cpu")
        trim_cpu_heap()
        return output
