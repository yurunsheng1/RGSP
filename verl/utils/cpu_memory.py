"""Limit host memory pressure when FSDP workers load model weights."""

import ctypes
import gc
import os
from pathlib import Path

_malloc_trim = getattr(ctypes.CDLL(None), "malloc_trim", None)


def trim_cpu_heap():
    """Return unused allocator pages on glibc systems."""
    if _malloc_trim is not None:
        _malloc_trim(0)


def run_in_rank_waves(load, *, rank, world_size, barrier, ranks_per_batch):
    """Keep all ranks in the same barrier order, including the last partial wave."""
    if not 0 <= rank < world_size or ranks_per_batch < 0:
        raise ValueError("Invalid rank, world size or load batch size")
    if ranks_per_batch == 0 or ranks_per_batch >= world_size:
        return load()
    for start in range(0, world_size, ranks_per_batch):
        if start <= rank < start + ranks_per_batch:
            result = load()
        barrier()
    return result


def load_with_reclaimed_mappings(load, model_path):
    """Collect transient loader objects and evict clean, unused file pages when supported."""
    model = load()
    gc.collect()
    trim_cpu_heap()
    if (
        os.getenv("SKILL_SP_CHECKPOINT_DROP_FILE_CACHE", "1") == "1"
        and hasattr(os, "posix_fadvise")
        and hasattr(os, "POSIX_FADV_DONTNEED")
    ):
        for shard in Path(model_path).glob("*.safetensors"):
            try:
                with shard.open("rb") as handle:
                    os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                # Some filesystems do not support advisory cache eviction.
                continue
    return model


def load_checkpoint_to_cuda(path):
    """Load a locally generated FSDP shard onto this worker's GPU via mapped storage."""
    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    return torch.load(path, map_location=device, mmap=True, weights_only=False)
