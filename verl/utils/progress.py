import os
from typing import Iterable, TypeVar


T = TypeVar("T")


def progress_bars_enabled() -> bool:
    value = os.getenv("SKILL_SP_PROGRESS_BARS", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def progress(iterable: Iterable[T], **kwargs) -> Iterable[T]:
    if not progress_bars_enabled():
        return iterable

    from ray.experimental.tqdm_ray import tqdm

    return tqdm(iterable, **kwargs)
