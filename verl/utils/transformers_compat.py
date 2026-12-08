"""Compatibility helpers for Transformers API moves."""

from importlib import import_module
import json
import os
from pathlib import Path
import shutil
from typing import Dict, Iterable, List, Optional, Set


def no_init_weights_context():
    """Return Transformers' no-init context across v4/v5 module layouts."""
    for module_name in (
        "transformers.initialization",
        "transformers.modeling_utils",
    ):
        try:
            no_init_weights = getattr(import_module(module_name), "no_init_weights")
        except (AttributeError, ImportError):
            continue
        return no_init_weights()

    raise ImportError("Cannot import no_init_weights from supported Transformers modules")


def _is_torch_fx_available() -> bool:
    try:
        import torch.fx  # noqa: F401
    except Exception:
        return False
    return True


def ensure_remote_modeling_import_compat() -> None:
    """Install shims for remote model files written against older Transformers APIs."""
    try:
        import_utils = import_module("transformers.utils.import_utils")
    except ImportError:
        return

    if not hasattr(import_utils, "is_torch_fx_available"):
        import_utils.is_torch_fx_available = _is_torch_fx_available


TRUE_VALUES = {"1", "true", "t", "yes", "y", "on"}
FALSE_VALUES = {"0", "false", "f", "no", "n", "off"}


def env_flag(name: str, *, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    normalized = value.strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean value, got: {value}")


def trust_remote_code_enabled() -> bool:
    return env_flag("SKILL_SP_TRUST_REMOTE_CODE", default=True)


def _iter_auto_map_values(value) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_auto_map_values(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_auto_map_values(item)


def _auto_map_module_files(auto_map: Dict[str, object]) -> Set[Path]:
    module_files: Set[Path] = set()
    for value in auto_map.values():
        for reference in _iter_auto_map_values(value):
            module_reference = reference.split("--", 1)[-1]
            module_name = module_reference.rsplit(".", 1)[0]
            if module_name:
                module_files.add(Path(*module_name.split(".")).with_suffix(".py"))
    return module_files


def copy_auto_map_remote_code_files(
    *,
    auto_map: Optional[Dict[str, object]],
    destination_dir: str,
    source_path: Optional[str],
) -> List[str]:
    if not auto_map or not source_path or not os.path.isdir(source_path):
        return []

    source_dir = Path(source_path)
    destination = Path(destination_dir)
    candidate_files = _auto_map_module_files(auto_map)
    candidate_files.update(path.relative_to(source_dir) for path in source_dir.glob("*.py"))

    copied: List[str] = []
    for relative_path in sorted(candidate_files):
        source_file = source_dir / relative_path
        if not source_file.is_file():
            continue
        destination_file = destination / relative_path
        destination_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, destination_file)
        copied.append(str(relative_path))

    return copied


def copy_remote_code_files_for_config(config, destination_dir: str, *, source_path: Optional[str] = None) -> List[str]:
    return copy_auto_map_remote_code_files(
        auto_map=getattr(config, "auto_map", None),
        destination_dir=destination_dir,
        source_path=source_path or getattr(config, "_name_or_path", None),
    )


def copy_remote_code_files_from_config_json(model_dir: str) -> List[str]:
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        return []
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = json.load(f)
    return copy_auto_map_remote_code_files(
        auto_map=raw_config.get("auto_map"),
        destination_dir=model_dir,
        source_path=raw_config.get("_name_or_path"),
    )
