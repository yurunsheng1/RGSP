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

import gc
import json
import os
from contextlib import contextmanager
from typing import Optional, Union

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import PreTrainedModel, PreTrainedTokenizer, ProcessorMixin

from ..transformers_compat import copy_remote_code_files_for_config
from .checkpoint_manager import BaseCheckpointManager
from .generation_config import save_generation_config_for_model


@contextmanager
def gpu_optimizer_resharding(device):
    """Release each CPU flat optimizer shard as soon as it is constructed.

    PyTorch's FSDP flattening copies all gathered moments to CPU. Keep the
    same layout, padding and sharding, but flatten on their CUDA device and
    move each completed shard to its final device immediately. This scope runs synchronously in an
    isolated training worker, before any training update.
    """
    from torch.distributed.fsdp import _optim_utils

    original = _optim_utils._flatten_optim_state
    original_tensor = _optim_utils._flatten_tensor_optim_state

    def flatten_to_device(*args, **kwargs):
        state = original(*args, **kwargs)
        return {name: value.to(device) if torch.is_tensor(value) else value
                for name, value in state.items()}

    def flatten_tensor_on_gpu(state_name, values, names, shapes, handle):
        # Match PyTorch's layout, alignment and zero-fill rules exactly, using
        # the CUDA tensors already produced by its collective gather.
        dtypes = {v.dtype for v in values if v is not None}
        if len(dtypes) != 1:
            raise ValueError(f'Inconsistent optimizer dtypes for {state_name}')
        dtype = next(iter(dtypes))
        tensors = []
        for value, shape in zip(values, shapes):
            if value is None:
                if len(shape) == 0:
                    raise ValueError('Cannot flatten missing scalar parameter')
                value = torch.zeros(shape, dtype=dtype, device=device)
            elif value.shape != shape:
                raise ValueError(f'Optimizer shape mismatch: {value.shape} != {shape}')
            tensors.append(value.to(device).flatten())
        flat = handle.flatten_tensors(tensors, handle._aligned_numel)
        if flat.shape != handle.flat_param._unpadded_unsharded_size:
            raise RuntimeError('Optimizer flat tensor shape mismatch')
        return flat

    _optim_utils._flatten_tensor_optim_state = flatten_tensor_on_gpu
    _optim_utils._flatten_optim_state = flatten_to_device
    try:
        yield
    finally:
        _optim_utils._flatten_optim_state = original
        _optim_utils._flatten_tensor_optim_state = original_tensor


def load_gpu_optimizer_state(model, optimizer, optim_state_dict):
    """Restore saved FSDP Adam state without a dummy initialization step."""
    from torch.distributed.fsdp import (
        StateDictType, ShardedStateDictConfig, ShardedOptimStateDictConfig,
    )

    device = torch.device('cuda', torch.cuda.current_device())
    with FSDP.state_dict_type(
        model, StateDictType.SHARDED_STATE_DICT,
        ShardedStateDictConfig(offload_to_cpu=False),
        ShardedOptimStateDictConfig(offload_to_cpu=False),
    ), gpu_optimizer_resharding(device):
        local_state = FSDP.optim_state_dict_to_load(model, optimizer, optim_state_dict)
        optimizer.load_state_dict(local_state)
    del local_state
    gc.collect()


def validate_gemma4_optimizer_state(optim_state_dict):
    """Require all saved text-parameter states; allow only idle MM towers."""
    states = optim_state_dict['state']
    names = {name for group in optim_state_dict['param_groups'] for name in group['params']}
    missing = names - set(states)
    allowed_prefixes = ('model.vision_tower.', 'model.audio_tower.')
    unexpected = sorted(name for name in missing if not isinstance(name, str) or not name.startswith(allowed_prefixes))
    if unexpected:
        raise RuntimeError(f'Missing trained optimizer states: {unexpected[:12]}')
    text_names = {name for name in names if isinstance(name, str) and name.startswith('model.language_model.')}
    if not text_names:
        raise RuntimeError('Gemma4 optimizer checkpoint has no text parameters')
    for name in text_names:
        if not {'step', 'exp_avg', 'exp_avg_sq'} <= set(states[name]):
            raise RuntimeError(f'Incomplete AdamW state for {name}')
    return {'saved_state_parameters': len(states), 'text_state_parameters': len(text_names),
            'missing_unused_tower_states': len(missing), 'text_states_complete': True}


class FSDPCheckpointManager(BaseCheckpointManager):
    """
    A checkpoint manager that saves and loads
    - model
    - optimizer
    - lr_scheduler
    - extra_states
    in a SPMD way.

    We save
    - sharded model states and optimizer states
    - full lr_scheduler states
    - huggingface tokenizer and config for ckpt merge
    """

    def __init__(
        self,
        model: FSDP,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
        processing_class: Union[PreTrainedTokenizer, ProcessorMixin],
    ):
        super().__init__(model, optimizer, lr_scheduler, processing_class)

    def _checkpoint_rank_batch_size(self) -> int:
        """Return how many ranks may serialize checkpoint shards at once."""

        raw_value = os.getenv("SKILL_SP_CHECKPOINT_RANKS_PER_BATCH", "1")
        try:
            batch_size = int(raw_value)
        except ValueError as exc:
            raise ValueError(
                "SKILL_SP_CHECKPOINT_RANKS_PER_BATCH must be a positive integer, "
                f"got: {raw_value!r}"
            ) from exc
        if batch_size <= 0:
            raise ValueError(
                "SKILL_SP_CHECKPOINT_RANKS_PER_BATCH must be a positive integer, "
                f"got: {raw_value!r}"
            )
        return min(batch_size, self.world_size)

    @staticmethod
    def _drop_checkpoint_file_cache(path: str) -> None:
        """Flush a completed shard and ask the kernel to release its page cache."""

        if os.getenv("SKILL_SP_CHECKPOINT_DROP_FILE_CACHE", "1") != "1":
            return
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
            return

        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as exc:
            # Cache eviction is a memory optimization, not a correctness requirement.
            print(f"Warning: could not drop checkpoint file cache for {path}: {exc}")
        finally:
            os.close(fd)

    def _save_state_dict_in_rank_batches(self, state_dict, path: str, label: str) -> None:
        """Serialize CPU-offloaded rank shards without concurrent save buffers."""

        ranks_per_batch = self._checkpoint_rank_batch_size()
        for first_rank in range(0, self.world_size, ranks_per_batch):
            last_rank = min(first_rank + ranks_per_batch, self.world_size)
            if first_rank <= self.rank < last_rank:
                print(f"[rank-{self.rank}]: Saving {label} to {os.path.abspath(path)}.")
                torch.save(state_dict, path)
                self._drop_checkpoint_file_cache(path)
                state_dict = None
                gc.collect()
            # Earlier writers release their shard before later writers start.
            dist.barrier()

    def load_checkpoint(self, path: Optional[str] = None):
        if path is None:
            return

        # every rank download its own checkpoint
        model_path = os.path.join(path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
        optim_path = os.path.join(path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
        extra_path = os.path.join(path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")
        print(f"[rank-{self.rank}]: Loading model from {os.path.abspath(model_path)}.")
        print(f"[rank-{self.rank}]: Loading extra_state from {os.path.abspath(extra_path)}.")
        extra_state_dict = torch.load(extra_path, weights_only=False)

        state_dict_options = StateDictOptions(cpu_offload=True)
        optimizer_cpu_offload = bool(extra_state_dict.get("optimizer_cpu_offload", True))
        optimizer_state_dict_options = StateDictOptions(cpu_offload=optimizer_cpu_offload)
        model_only = bool(extra_state_dict.get("model_only")) or not os.path.exists(optim_path)
        # Load model and optimizer sequentially. Keeping both multi-gigabyte
        # state dicts resident at once can exceed the container's CPU-memory
        # limit even though the checkpoint itself is sharded.
        from ..cpu_memory import load_checkpoint_to_cuda, trim_cpu_heap
        model_state_dict = load_checkpoint_to_cuda(model_path)
        set_model_state_dict(
            model=self.model,
            model_state_dict=model_state_dict,
            options=state_dict_options,
        )
        del model_state_dict
        gc.collect()
        self._drop_checkpoint_file_cache(model_path)
        dist.barrier()

        if model_only:
            print(f"[rank-{self.rank}]: Model-only checkpoint; resetting optimizer state.")
        else:
            print(f"[rank-{self.rank}]: Loading optimizer from {os.path.abspath(optim_path)}.")
            optimizer_map_location = (
                "cpu"
                if optimizer_cpu_offload
                else torch.device("cuda", torch.cuda.current_device())
            )
            optim_state_dict = (torch.load(optim_path, weights_only=False, map_location="cpu", mmap=True)
                                if optimizer_cpu_offload else load_checkpoint_to_cuda(optim_path))
            model_config = getattr(self.model._fsdp_wrapped_module, 'config', None)
            if getattr(model_config, 'model_type', None) == 'gemma4':
                sparse_audit = validate_gemma4_optimizer_state(optim_state_dict)
                # Adam initializes states lazily: unused vision/audio parameters
                # have no moments. All text states are checked above explicitly.
                optimizer_state_dict_options.strict = False
                print('OPTIMIZER_TEXT_STATE_ACCEPTED ' + json.dumps({'rank': self.rank, **sparse_audit}), flush=True)
            if not optimizer_cpu_offload:
                load_gpu_optimizer_state(self.model, self.optimizer, optim_state_dict)
                print('OPTIMIZER_GPU_RESHARD_ACCEPTED ' + json.dumps({'rank': self.rank}), flush=True)
            else:
                set_optimizer_state_dict(
                    model=self.model,
                    optimizers=self.optimizer,
                    optim_state_dict=optim_state_dict,
                    options=optimizer_state_dict_options,
                )
            if not model_only:
                expected_steps = {float(value['step'].item()) for value in optim_state_dict['state'].values()}
                restored_steps = {float(value['step'].item()) for value in self.optimizer.state.values() if value}
                if restored_steps != expected_steps:
                    raise RuntimeError(f'AdamW step restoration mismatch: {restored_steps} != {expected_steps}')
                print('OPTIMIZER_RESUME_ACCEPTED ' + json.dumps({'rank': self.rank, 'expected_steps': sorted(expected_steps), 'restored_steps': sorted(restored_steps), 'restored_parameter_states': len(self.optimizer.state)}), flush=True)
            del optim_state_dict
            gc.collect()
            self._drop_checkpoint_file_cache(optim_path)
            dist.barrier()
        self.lr_scheduler.load_state_dict(extra_state_dict["lr_scheduler"])

        # recover random state
        if "rng" in extra_state_dict:
            self.load_rng_state(extra_state_dict["rng"])

    def save_checkpoint(self, path: str):
        path = self.local_mkdir(path)
        dist.barrier()

        # Model-only checkpoints avoid materializing multi-gigabyte optimizer
        # shards on every rank. Skill-SP iterations merge the model to HF and
        # start the next round from that model, so optimizer resume state is
        # unnecessary in this mode.
        # Keep model shards on CUDA until their serialized turn when requested.
        # CPU offload may retain a full parameter backing storage on every
        # rank, exceeding small host-memory quotas before serialization begins.
        model_cpu_offload = os.getenv("SKILL_SP_CHECKPOINT_MODEL_CPU_OFFLOAD", "1") == "1"
        state_dict_options = StateDictOptions(cpu_offload=model_cpu_offload)
        optimizer_cpu_offload = os.getenv(
            "SKILL_SP_CHECKPOINT_OPTIMIZER_CPU_OFFLOAD", "0"
        ) == "1"
        optimizer_state_dict_options = StateDictOptions(cpu_offload=optimizer_cpu_offload)
        model_only = os.getenv("SKILL_SP_CHECKPOINT_MODEL_ONLY", "0") == "1"
        extra_state_dict = {
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "rng": self.get_rng_state(),
            "model_only": model_only,
            "optimizer_cpu_offload": optimizer_cpu_offload,
        }
        model_path = os.path.join(path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
        optim_path = os.path.join(path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
        extra_path = os.path.join(path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")

        # Materialize, write, and release one sharded state at a time. Calling
        # get_state_dict(model, optimizer) retains both CPU-offloaded states
        # simultaneously and caused the 128-GiB training container to OOM.
        if self.rank == 0:
            print(
                "Checkpoint rank serialization: "
                f"ranks_per_batch={self._checkpoint_rank_batch_size()} world_size={self.world_size} model_cpu_offload={model_cpu_offload}"
            )
        self._save_state_dict_in_rank_batches(
            get_model_state_dict(self.model, options=state_dict_options),
            model_path,
            "model",
        )
        gc.collect()
        dist.barrier()

        if not model_only:
            self._save_state_dict_in_rank_batches(
                get_optimizer_state_dict(
                    self.model, self.optimizer, options=optimizer_state_dict_options
                ),
                optim_path,
                "optimizer",
            )
            gc.collect()
        else:
            print(f"[rank-{self.rank}]: Skipping optimizer state (model-only checkpoint).")
        print(f"[rank-{self.rank}]: Saving extra_state to {os.path.abspath(extra_path)}.")
        torch.save(extra_state_dict, extra_path)

        # wait for everyone to dump to local
        dist.barrier()

        if self.rank == 0:
            hf_path = os.path.join(path, "huggingface")
            os.makedirs(hf_path, exist_ok=True)
            assert isinstance(self.model._fsdp_wrapped_module, PreTrainedModel)
            config = self.model._fsdp_wrapped_module.config
            source_path = getattr(config, "_name_or_path", None)
            config.save_pretrained(hf_path)
            save_generation_config_for_model(self.model._fsdp_wrapped_module, hf_path, rank=self.rank)
            self.processing_class.save_pretrained(hf_path)
            copied_remote_code = copy_remote_code_files_for_config(config, hf_path, source_path=source_path)
            if copied_remote_code:
                print(f"[rank-{self.rank}]: Copied remote-code files to checkpoint: {copied_remote_code}.")

        dist.barrier()
