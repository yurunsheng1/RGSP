import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


Skill = Dict[str, object]
DEFAULT_PRIOR_STRENGTH = 4.0
DEFAULT_MIN_QUALITY_MULTIPLIER = 0.25
DEFAULT_MAX_QUALITY_MULTIPLIER = 1.75
DEFAULT_EXPLORATION_BONUS = 1.0
DEFAULT_EXPLORATION_TARGET_ATTEMPTS = 8.0
BROAD_SKILL_NAMES = {
    "tool use",
    "tool call",
    "api",
    "search",
    "scheduling",
    "authentication",
    "recommendation",
    "calculation",
    "query",
    "update",
    "delete",
    "create",
}
FORBIDDEN_STORED_SKILL_TEXT = (
    "questioner",
    "api-bank",
    "benchmark",
    "training sample",
    "sample generation",
    "generate sample",
    "generate new sample",
    "generate new samples",
    "generated sample",
    "future sample",
    "generation contract",
    "surface checks",
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_INITIAL_TOOL_CALL_PACKAGES_PATH = _REPO_ROOT / "tool_call" / "packages"


def default_skill_library_path(storage_path: Optional[str] = None) -> str:
    env_path = os.getenv("SKILL_SP_LIBRARY_PATH")
    if env_path:
        return env_path

    base_path = storage_path or os.getenv("STORAGE_PATH")
    if base_path:
        return os.path.join(base_path, "skill_library", "skills.json")

    return str(Path(__file__).with_name("skills.json"))


def _path_is_inside(child: str, parent: str) -> bool:
    try:
        return os.path.commonpath([os.path.abspath(child), os.path.abspath(parent)]) == os.path.abspath(parent)
    except ValueError:
        return False


def materialize_skill_library_path(path: str, storage_path: Optional[str] = None) -> str:
    """Copy an external skill library into STORAGE_PATH before it is mutated."""
    if os.getenv("SKILL_SP_COPY_LIBRARY_TO_STORAGE", "1") == "0":
        return path

    base_path = storage_path or os.getenv("STORAGE_PATH")
    if not base_path:
        return path

    source_path = os.path.abspath(path)
    storage_root = os.path.abspath(base_path)
    if _path_is_inside(source_path, storage_root):
        return path
    if not os.path.isfile(source_path):
        return path

    target_dir = os.path.join(storage_root, "skill_library")
    target_path = os.path.join(target_dir, os.path.basename(source_path))
    target_path = os.path.abspath(target_path)
    if source_path == target_path:
        return path

    os.makedirs(target_dir, exist_ok=True)
    if not os.path.exists(target_path):
        tmp_path = os.path.join(target_dir, f".{os.path.basename(target_path)}.{os.getpid()}.tmp")
        try:
            shutil.copy2(source_path, tmp_path)
            os.replace(tmp_path, target_path)
        finally:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
    return target_path


@contextmanager
def _local_skill_library_lock(library_path: str, lock_root: str):
    os.makedirs(lock_root, exist_ok=True)
    normalized_path = os.path.abspath(library_path)
    digest = hashlib.sha256(normalized_path.encode("utf-8")).hexdigest()[:20]
    lock_path = os.path.join(lock_root, f"{os.path.basename(normalized_path)}.{digest}.lock")
    timeout_seconds = float(os.getenv("SKILL_SP_LOCK_TIMEOUT_SECONDS", "300"))
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    lock_file = open(lock_path, "a+", encoding="utf-8")

    try:
        while True:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for local skill library lock: {lock_path}")
                time.sleep(0.1)

        lock_file.seek(0)
        lock_file.truncate()
        lock_file.write(f"pid={os.getpid()}\n")
        lock_file.write(f"library_path={normalized_path}\n")
        lock_file.flush()
        yield
    finally:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            lock_file.close()


@contextmanager
def _locked_skill_library(library_path: str):
    local_lock_root = os.getenv("SKILL_SP_LOCAL_LOCK_DIR", "").strip()
    if local_lock_root:
        with _local_skill_library_lock(library_path, os.path.abspath(os.path.expanduser(local_lock_root))):
            yield
        return

    lock_dir = os.path.dirname(os.path.abspath(library_path))
    os.makedirs(lock_dir, exist_ok=True)
    lock_path = os.path.join(lock_dir, ".skill_library.lockdir")
    timeout_seconds = float(os.getenv("SKILL_SP_LOCK_TIMEOUT_SECONDS", "300"))
    stale_seconds = float(os.getenv("SKILL_SP_STALE_LOCK_SECONDS", "1800"))
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    owner_path = os.path.join(lock_path, "owner")

    while True:
        try:
            os.mkdir(lock_path)
            break
        except FileExistsError:
            if stale_seconds > 0:
                try:
                    lock_age = time.time() - os.stat(lock_path).st_mtime
                    if lock_age > stale_seconds:
                        try:
                            os.unlink(owner_path)
                        except OSError:
                            pass
                        try:
                            os.rmdir(lock_path)
                            continue
                        except OSError:
                            pass
                except OSError:
                    pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for skill library lock: {lock_path}")
            time.sleep(0.1)

    try:
        try:
            with open(owner_path, "w", encoding="utf-8") as f:
                f.write(f"pid={os.getpid()}\n")
                f.write(f"library_path={os.path.abspath(library_path)}\n")
        except OSError:
            pass
        yield
    finally:
        try:
            os.unlink(owner_path)
        except OSError:
            pass
        try:
            os.rmdir(lock_path)
        except OSError as exc:
            print(f"Warning: failed to remove skill library lock directory {lock_path}: {exc}")


def _write_json_atomic(path: str, payload: object) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    json.loads(text)
    write_mode = os.getenv("SKILL_SP_JSON_WRITE_MODE", "atomic").strip().lower()
    if write_mode not in {"atomic", "direct"}:
        raise ValueError(f"Unsupported SKILL_SP_JSON_WRITE_MODE: {write_mode}")

    if write_mode == "direct":
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        try:
            _load_json_with_retries(path)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Warning: skill library JSON readback failed after direct write for {path}: {exc}")
        return

    tmp_path = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, path)
        try:
            _load_json_with_retries(path)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Warning: skill library JSON readback failed after atomic write for {path}: {exc}")
    finally:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass


def _json_read_attempts() -> int:
    try:
        return max(1, int(os.getenv("SKILL_SP_LIBRARY_READ_ATTEMPTS", "5")))
    except ValueError:
        return 5


def _json_read_delay_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("SKILL_SP_LIBRARY_READ_RETRY_DELAY_SECONDS", "0.2")))
    except ValueError:
        return 0.2


def _load_json_with_retries(path: str) -> object:
    attempts = _json_read_attempts()
    delay_seconds = _json_read_delay_seconds()
    last_error: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt >= attempts:
                break
            if delay_seconds > 0:
                time.sleep(delay_seconds * attempt)
    assert last_error is not None
    raise last_error


def _recover_skill_library_from_packages(
    library_path: str,
    *,
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> Optional[List[Skill]]:
    try:
        from .package_library import (
            load_package_library,
            package_library_available,
            package_root_for_library,
            package_skill_record,
        )

        package_root = package_root_for_library(library_path, env_name=package_root_env)
        if not package_library_available(package_root):
            return None
        skills = [package_skill_record(skill) for skill in load_package_library(package_root, load_level="full")]
        if not skills:
            return None
        _write_json_atomic(library_path, skills)
        print(f"Recovered skill library JSON from package library: {library_path}")
        return skills
    except Exception as exc:
        print(f"Warning: failed to recover skill library JSON from packages for {library_path}: {exc}")
        return None


def _load_skill_library_records(
    library_path: str,
    *,
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
    recover_from_packages: bool = True,
) -> List[Skill]:
    try:
        skills = _load_json_with_retries(library_path)
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError):
        if not recover_from_packages:
            raise
        recovered = _recover_skill_library_from_packages(library_path, package_root_env=package_root_env)
        if recovered is None:
            raise
        skills = recovered

    if not isinstance(skills, list):
        raise ValueError(f"Skill library must be a JSON list: {library_path}")
    return [normalize_skill(skill) for skill in skills]


def load_initial_skills() -> List[Skill]:
    """Load the repository tool-call package library as initial skill records."""
    from .package_library import load_package_library, package_skill_record

    return [package_skill_record(skill) for skill in load_package_library(str(_INITIAL_TOOL_CALL_PACKAGES_PATH))]


def sync_initial_skill_packages(
    library_path: str,
    *,
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
    env_var: str = "SKILL_SP_SYNC_INITIAL_PACKAGES",
) -> List[str]:
    if os.getenv(env_var, "1") == "0":
        return []
    from .package_library import package_root_for_library, sync_package_library

    package_root = package_root_for_library(library_path, env_name=package_root_env)
    return sync_package_library(
        str(_INITIAL_TOOL_CALL_PACKAGES_PATH),
        package_root,
        preserve_stats=True,
    )


def _same_file_size(source: Path, target: Path) -> bool:
    try:
        return target.is_file() and source.stat().st_size == target.stat().st_size
    except OSError:
        return False


def _initial_tool_call_packages_complete(package_root: str) -> bool:
    source_root = _INITIAL_TOOL_CALL_PACKAGES_PATH
    target_root = Path(package_root).expanduser()
    if not source_root.exists() or not target_root.exists():
        return False

    try:
        source_dirs = [
            path
            for path in sorted(source_root.iterdir())
            if path.is_dir() and (path / "SKILL.md").is_file()
        ]
    except OSError:
        return False
    if not source_dirs:
        return False

    for source_dir in source_dirs:
        target_dir = target_root / source_dir.name
        if not target_dir.is_dir():
            return False
        try:
            source_files = [path for path in sorted(source_dir.iterdir()) if path.is_file()]
        except OSError:
            return False
        for source_file in source_files:
            target_file = target_dir / source_file.name
            if source_file.name == "stats.json" and target_file.exists():
                continue
            if not _same_file_size(source_file, target_file):
                return False
    return True


def _json_tool_call_packages_complete(library_path: str, package_root: str) -> bool:
    try:
        skills = _load_skill_library_records(library_path, recover_from_packages=True)
    except (OSError, json.JSONDecodeError, ValueError):
        return False

    from .package_library import (
        CHECKER_PY,
        EXAMPLES_JSONL,
        GENERATOR_HINTS_MD,
        RULES_MD,
        SAMPLE_SCHEMA_JSON,
        SKILL_MD,
        SOLVER_RULES_MD,
        TESTS_JSONL,
        VALIDATOR_SPEC_MD,
        package_dir_for_skill_id,
    )

    optional_text_files = (
        ("reference", RULES_MD),
        ("example", EXAMPLES_JSONL),
        ("example_notes", EXAMPLES_JSONL),
        ("generator_hints", GENERATOR_HINTS_MD),
        ("validator_spec", VALIDATOR_SPEC_MD),
        ("solver_rules", SOLVER_RULES_MD),
        ("checker_code", CHECKER_PY),
    )
    for skill in skills:
        skill_id = str(skill.get("id") or "").strip()
        if not skill_id:
            continue
        package_dir = package_dir_for_skill_id(skill_id, package_root)
        if not (package_dir / SKILL_MD).is_file():
            return False
        for field, filename in optional_text_files:
            if str(skill.get(field) or "").strip() and not (package_dir / filename).is_file():
                return False
        if isinstance(skill.get("sample_schema"), dict) and not (package_dir / SAMPLE_SCHEMA_JSON).is_file():
            return False
        tests = skill.get("tests")
        if isinstance(tests, list) and tests and not (package_dir / TESTS_JSONL).is_file():
            return False
    return True


def _materialize_tool_call_packages_if_needed(
    library_path: str,
    *,
    materialize_env: str = "SKILL_SP_MATERIALIZE_PACKAGES",
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> None:
    if os.getenv(materialize_env, "0") != "1":
        return

    from .package_library import maybe_materialize_from_env, package_root_for_library

    package_root = package_root_for_library(library_path, env_name=package_root_env)
    if _json_tool_call_packages_complete(library_path, package_root):
        return
    maybe_materialize_from_env(
        library_path,
        enabled_env=materialize_env,
        package_root_env=package_root_env,
    )


def _stored_skill_text_has_forbidden_process_language(skill: Dict[str, object]) -> bool:
    checked_keys = ("name", "description", "reference", "example", "example_notes")
    text = "\n".join(str(skill.get(key, "")) for key in checked_keys).lower()
    return any(fragment in text for fragment in FORBIDDEN_STORED_SKILL_TEXT)


def refresh_initial_skills(
    library_path: str,
    initial_skills: Sequence[Skill],
    *,
    env_var: str = "SKILL_SP_REFRESH_INITIAL_SKILLS",
) -> bool:
    """Refresh matching added_iteration=0 skills without touching induced skills or stats."""
    if os.getenv(env_var, os.getenv("SKILL_SP_REFRESH_INITIAL_SKILLS", "1")) == "0":
        return False

    try:
        skills = _load_skill_library_records(library_path, recover_from_packages=True)
    except FileNotFoundError:
        return False

    initial_by_id = {str(skill.get("id")): dict(skill) for skill in initial_skills if isinstance(skill, dict)}
    changed = False
    for index, skill in enumerate(skills):
        if not isinstance(skill, dict):
            continue
        skill_id = str(skill.get("id", ""))
        replacement = initial_by_id.get(skill_id)
        if replacement is None:
            continue
        try:
            added_iteration = int(skill.get("added_iteration", -1))
        except (TypeError, ValueError):
            continue
        if added_iteration != 0:
            continue

        refreshed = dict(replacement)
        if "stats" in skill:
            refreshed["stats"] = skill["stats"]
        if refreshed != skill:
            skills[index] = refreshed
            changed = True

    if changed:
        _write_json_atomic(library_path, skills)
    return changed


def ensure_skill_library(
    path: Optional[str] = None,
    *,
    materialize_env: str = "SKILL_SP_MATERIALIZE_PACKAGES",
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> str:
    library_path = materialize_skill_library_path(path or default_skill_library_path())
    with _locked_skill_library(library_path):
        initial_skills = load_initial_skills()
        try:
            from .package_library import package_root_for_library

            package_root = package_root_for_library(library_path, env_name=package_root_env)
            if not _initial_tool_call_packages_complete(package_root):
                sync_initial_skill_packages(library_path, package_root_env=package_root_env)
        except Exception as exc:
            print(f"Warning: failed to sync initial skill packages for {library_path}: {exc}")

        if os.path.exists(library_path):
            refresh_initial_skills(library_path, initial_skills)
            try:
                _materialize_tool_call_packages_if_needed(
                    library_path,
                    materialize_env=materialize_env,
                    package_root_env=package_root_env,
                )
            except Exception as exc:
                print(f"Warning: failed to materialize skill packages from {library_path}: {exc}")
            return library_path

        _save_skill_library_unlocked(
            initial_skills,
            library_path,
            materialize_env=materialize_env,
            package_root_env=package_root_env,
        )
        try:
            _materialize_tool_call_packages_if_needed(
                library_path,
                materialize_env=materialize_env,
                package_root_env=package_root_env,
            )
        except Exception as exc:
            print(f"Warning: failed to materialize skill packages from {library_path}: {exc}")
    return library_path


def load_skill_library(path: Optional[str] = None, create: bool = True) -> List[Skill]:
    library_path = materialize_skill_library_path(path or default_skill_library_path())
    if create:
        library_path = ensure_skill_library(library_path)

    return _load_skill_library_records(library_path)


def _save_skill_library_unlocked(
    skills: Sequence[Skill],
    path: Optional[str] = None,
    *,
    materialize_env: str = "SKILL_SP_MATERIALIZE_PACKAGES",
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> None:
    library_path = materialize_skill_library_path(path or default_skill_library_path())
    _write_json_atomic(library_path, list(skills))
    try:
        from .package_library import materialize_package_library, package_library_available, package_root_for_library

        package_root = package_root_for_library(library_path, env_name=package_root_env)
        if os.getenv(materialize_env, "0") == "1" or package_library_available(package_root):
            materialize_package_library(
                list(skills),
                package_root=package_root,
                overwrite=False,
            )
    except Exception as exc:
        print(f"Warning: failed to materialize saved skill packages from {library_path}: {exc}")


def save_skill_library(
    skills: Sequence[Skill],
    path: Optional[str] = None,
    *,
    materialize_env: str = "SKILL_SP_MATERIALIZE_PACKAGES",
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> None:
    library_path = materialize_skill_library_path(path or default_skill_library_path())
    with _locked_skill_library(library_path):
        _save_skill_library_unlocked(
            skills,
            library_path,
            materialize_env=materialize_env,
            package_root_env=package_root_env,
        )


def normalize_skill(skill: Skill) -> Skill:
    if not isinstance(skill, dict):
        raise ValueError(f"Skill record must be an object, got {type(skill)!r}")

    required = ("id", "name", "description", "example", "added_iteration")
    missing = [key for key in required if key not in skill]
    if missing:
        raise ValueError(f"Skill record is missing fields {missing}: {skill}")

    normalized = dict(skill)
    normalized["id"] = str(normalized["id"])
    normalized["name"] = str(normalized["name"]).strip()
    normalized["description"] = str(normalized["description"]).strip()
    normalized["example"] = str(normalized["example"]).strip()
    if "example_notes" in normalized:
        normalized["example_notes"] = str(normalized["example_notes"]).strip()
    normalized["added_iteration"] = int(normalized["added_iteration"])
    if "reference" in normalized:
        normalized["reference"] = str(normalized["reference"]).strip()
    if "solver_rules" in normalized:
        normalized["solver_rules"] = str(normalized["solver_rules"]).strip()
    if "source" in normalized:
        normalized["source"] = str(normalized["source"]).strip()
    if "stats" in normalized:
        normalized["stats"] = normalize_skill_stats(normalized["stats"])
    return normalized


def normalize_skill_stats(stats: object) -> Dict[str, object]:
    if not isinstance(stats, dict):
        stats = {}

    normalized = {
        "attempts": int(stats.get("attempts", 0)),
        "consistent": int(stats.get("consistent", 0)),
        "boundary": int(stats.get("boundary", 0)),
        "verified": int(stats.get("verified", 0)),
        "too_easy": int(stats.get("too_easy", 0)),
        "too_hard": int(stats.get("too_hard", 0)),
        "inconsistent": int(stats.get("inconsistent", 0)),
        "avg_p_hat": float(stats.get("avg_p_hat", 0.0)),
        "last_updated_iteration": int(stats.get("last_updated_iteration", -1)),
    }
    normalized["attempts"] = max(0, normalized["attempts"])
    for key in ("consistent", "boundary", "verified", "too_easy", "too_hard", "inconsistent"):
        normalized[key] = max(0, min(normalized[key], normalized["attempts"]))
    return normalized


def decay_weight(added_iteration: int, current_iteration: int, tau: float = 1.0) -> float:
    age = max(0, int(current_iteration) - int(added_iteration))
    return 1.0 + math.exp(-age / tau)


def skill_quality_score(skill: Skill, prior_strength: float = DEFAULT_PRIOR_STRENGTH) -> float:
    stats = normalize_skill_stats(skill.get("stats", {}))
    attempts = stats["attempts"]
    if attempts == 0:
        return 0.5

    denom = attempts + prior_strength
    consistent_rate = (stats["consistent"] + 0.5 * prior_strength) / denom
    boundary_rate = (stats["boundary"] + 0.5 * prior_strength) / denom
    verified_rate = (stats["verified"] + 0.5 * prior_strength) / denom
    return 0.5 * verified_rate + 0.25 * consistent_rate + 0.25 * boundary_rate


def quality_multiplier(
    skill: Skill,
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
    min_multiplier: float = DEFAULT_MIN_QUALITY_MULTIPLIER,
    max_multiplier: float = DEFAULT_MAX_QUALITY_MULTIPLIER,
) -> float:
    score = skill_quality_score(skill, prior_strength=prior_strength)
    return max(min_multiplier, min(max_multiplier, 2.0 * score))


def exploration_multiplier(
    skill: Skill,
    bonus: float = DEFAULT_EXPLORATION_BONUS,
    target_attempts: float = DEFAULT_EXPLORATION_TARGET_ATTEMPTS,
) -> float:
    if bonus <= 0:
        return 1.0
    if target_attempts <= 0:
        raise ValueError("target_attempts must be positive")

    stats = normalize_skill_stats(skill.get("stats", {}))
    return 1.0 + bonus * math.exp(-stats["attempts"] / target_attempts)


def sampling_weights(
    skills: Sequence[Skill],
    current_iteration: int,
    tau: float = 1.0,
    use_quality: bool = True,
    use_exploration: bool = True,
    use_decay: bool = False,
    router_mode: Optional[str] = None,
    router_state_path: Optional[str] = None,
    library_path: Optional[str] = None,
) -> List[float]:
    if tau <= 0:
        raise ValueError("tau must be positive")

    weights = []
    for skill in skills:
        weight = 1.0
        if use_decay:
            weight *= decay_weight(int(skill["added_iteration"]), current_iteration, tau=tau)
        if use_quality:
            weight *= quality_multiplier(skill)
        if use_exploration:
            weight *= exploration_multiplier(skill)
        weights.append(weight)
    from .router import resolve_router_mode, router_sampling_weights

    mode = resolve_router_mode(router_mode)
    if mode == "heuristic":
        return weights
    return router_sampling_weights(
        [str(skill["id"]) for skill in skills],
        weights,
        mode=mode,
        state_path=router_state_path,
        library_path=library_path,
    )


def sample_skill(
    skills: Sequence[Skill],
    current_iteration: int,
    tau: float = 1.0,
    rng: Optional[random.Random] = None,
    use_quality: bool = True,
    use_exploration: bool = True,
    use_decay: bool = False,
    router_mode: Optional[str] = None,
    router_state_path: Optional[str] = None,
    library_path: Optional[str] = None,
) -> Skill:
    if not skills:
        raise ValueError("Cannot sample from an empty skill library")

    generator = rng or random
    weights = sampling_weights(
        skills,
        current_iteration=current_iteration,
        tau=tau,
        use_quality=use_quality,
        use_exploration=use_exploration,
        use_decay=use_decay,
        router_mode=router_mode,
        router_state_path=router_state_path,
        library_path=library_path,
    )
    return dict(generator.choices(list(skills), weights=weights, k=1)[0])


def sample_skill_from_path(
    path: Optional[str] = None,
    current_iteration: Optional[int] = None,
    tau: float = 1.0,
    rng: Optional[random.Random] = None,
    use_quality: bool = True,
    use_exploration: bool = True,
    use_decay: bool = False,
    router_mode: Optional[str] = None,
    router_state_path: Optional[str] = None,
) -> Skill:
    iteration = current_iteration
    if iteration is None:
        iteration = int(os.getenv("SKILL_SP_ITERATION", "0"))
    skills = load_skill_library(path, create=True)
    return sample_skill(
        skills,
        current_iteration=iteration,
        tau=tau,
        rng=rng,
        use_quality=use_quality,
        use_exploration=use_exploration,
        use_decay=use_decay,
        router_mode=router_mode,
        router_state_path=router_state_path,
        library_path=path,
    )


def skill_metadata(skill: Skill) -> Dict[str, object]:
    metadata = {
        "skill_id": skill["id"],
        "skill_name": skill["name"],
        "skill_description": skill["description"],
        "skill_example": skill["example"],
        "skill_added_iteration": skill["added_iteration"],
    }
    if skill.get("reference"):
        metadata["skill_reference"] = skill["reference"]
    if skill.get("example_notes"):
        metadata["skill_example_notes"] = skill["example_notes"]
    if skill.get("source"):
        metadata["skill_source"] = skill["source"]
    for key in (
        "source_skill_id",
        "source_skill_name",
        "source_skill_description",
        "source_skill_added_iteration",
    ):
        if skill.get(key):
            metadata[key] = skill[key]
    return metadata


def update_skill_stats_from_records(
    records: Sequence[Dict[str, object]],
    path: Optional[str] = None,
    iteration: Optional[int] = None,
    min_score: float = 0.25,
    max_score: float = 0.75,
    materialize_env: str = "SKILL_SP_MATERIALIZE_PACKAGES",
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> Dict[str, Dict[str, int]]:
    library_path = ensure_skill_library(
        path,
        materialize_env=materialize_env,
        package_root_env=package_root_env,
    )
    skills = load_skill_library(library_path, create=False)
    skills_by_id = {str(skill["id"]): skill for skill in skills}
    summary: Dict[str, Dict[str, int]] = {}

    for record in records:
        skill_id = record.get("skill_id")
        if not skill_id or str(skill_id) not in skills_by_id:
            continue

        try:
            p_hat = float(record.get("p_hat", record.get("score")))
        except (TypeError, ValueError):
            continue

        consistency = bool(record.get("consistency", False))
        is_boundary = min_score <= p_hat <= max_score
        is_verified = consistency and is_boundary
        is_too_easy = p_hat > max_score
        is_too_hard = p_hat < min_score

        skill = skills_by_id[str(skill_id)]
        stats = normalize_skill_stats(skill.get("stats", {}))
        previous_attempts = stats["attempts"]
        new_attempts = previous_attempts + 1
        stats["avg_p_hat"] = ((stats["avg_p_hat"] * previous_attempts) + p_hat) / new_attempts
        stats["attempts"] = new_attempts
        stats["consistent"] += int(consistency)
        stats["boundary"] += int(is_boundary)
        stats["verified"] += int(is_verified)
        stats["too_easy"] += int(is_too_easy)
        stats["too_hard"] += int(is_too_hard)
        stats["inconsistent"] += int(not consistency)
        if iteration is not None:
            stats["last_updated_iteration"] = int(iteration)
        skill["stats"] = stats

        item = summary.setdefault(str(skill_id), {"attempts": 0, "verified": 0, "consistent": 0, "boundary": 0})
        item["attempts"] += 1
        item["verified"] += int(is_verified)
        item["consistent"] += int(consistency)
        item["boundary"] += int(is_boundary)

    save_skill_library(
        skills,
        library_path,
        materialize_env=materialize_env,
        package_root_env=package_root_env,
    )
    return summary


def _default_retired_skill_path(library_path: str) -> str:
    root, _ = os.path.splitext(library_path)
    return f"{root}_retired.jsonl"


def _retired_skill_archive_paths(library_path: str, archive_path: Optional[str] = None) -> List[str]:
    candidates = [
        archive_path,
        os.getenv("SKILL_SP_RETIRED_SKILL_PATH"),
        _default_retired_skill_path(library_path),
    ]
    library_dir = os.path.dirname(os.path.abspath(library_path))
    if os.path.isdir(library_dir):
        candidates.extend(str(path) for path in Path(library_dir).glob("*retired*.jsonl"))

    paths = []
    seen = set()
    for candidate in candidates:
        if not candidate:
            continue
        normalized = os.path.abspath(candidate)
        if normalized in seen:
            continue
        seen.add(normalized)
        paths.append(normalized)
    return paths


def prune_easy_skills(
    path: Optional[str] = None,
    min_attempts: int = 8,
    avg_p_hat_threshold: float = 0.75,
    too_easy_rate_threshold: float = 0.6,
    archive_path: Optional[str] = None,
    preserve_initial_skills: bool = True,
    materialize_env: str = "SKILL_SP_MATERIALIZE_PACKAGES",
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> List[Skill]:
    """Remove skills that have become too easy for the current solver."""
    library_path = ensure_skill_library(
        path,
        materialize_env=materialize_env,
        package_root_env=package_root_env,
    )
    skills = load_skill_library(library_path, create=False)
    kept_skills = []
    retired_skills = []
    retired_at = datetime.now(timezone.utc).isoformat()

    for skill in skills:
        stats = normalize_skill_stats(skill.get("stats", {}))
        attempts = stats["attempts"]
        too_easy_rate = stats["too_easy"] / attempts if attempts else 0.0
        is_initial_skill = int(skill.get("added_iteration", -1)) == 0
        if preserve_initial_skills and is_initial_skill:
            skill["stats"] = stats
            kept_skills.append(skill)
            continue

        reasons = []
        if attempts >= min_attempts and stats["avg_p_hat"] >= avg_p_hat_threshold:
            reasons.append(f"avg_p_hat={stats['avg_p_hat']:.4f}>={avg_p_hat_threshold:.4f}")
        if attempts >= min_attempts and too_easy_rate >= too_easy_rate_threshold:
            reasons.append(f"too_easy_rate={too_easy_rate:.4f}>={too_easy_rate_threshold:.4f}")

        if not reasons:
            kept_skills.append(skill)
            continue

        retired = dict(skill)
        retired["stats"] = stats
        retired["retired_at"] = retired_at
        retired["retired_reason"] = "; ".join(reasons)
        retired["retirement_thresholds"] = {
            "min_attempts": min_attempts,
            "avg_p_hat_threshold": avg_p_hat_threshold,
            "too_easy_rate_threshold": too_easy_rate_threshold,
        }
        retired_skills.append(retired)

    if retired_skills:
        save_skill_library(
            kept_skills,
            library_path,
            materialize_env=materialize_env,
            package_root_env=package_root_env,
        )
        archive = _retired_skill_archive_paths(library_path, archive_path)[0]
        os.makedirs(os.path.dirname(os.path.abspath(archive)), exist_ok=True)
        with open(archive, "a", encoding="utf-8") as f:
            for skill in retired_skills:
                json.dump(skill, f, ensure_ascii=False)
                f.write("\n")

    return retired_skills


def _retired_skill_indices(library_path: Optional[str]) -> Iterable[int]:
    if not library_path:
        return []

    indices = []
    for archive_path in _retired_skill_archive_paths(library_path):
        if not os.path.exists(archive_path):
            continue
        with open(archive_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    skill = json.loads(line)
                except json.JSONDecodeError:
                    continue
                match = re.fullmatch(r"skill_(\d+)", str(skill.get("id", "")))
                if match:
                    indices.append(int(match.group(1)))
    return indices


def _next_skill_id(skills: Sequence[Skill], library_path: Optional[str] = None) -> str:
    max_index = 0
    for skill in skills:
        match = re.fullmatch(r"skill_(\d+)", str(skill.get("id", "")))
        if match:
            max_index = max(max_index, int(match.group(1)))
    for index in _retired_skill_indices(library_path):
        max_index = max(max_index, index)
    return f"skill_{max_index + 1:03d}"


def _tokenize(text: str) -> set:
    return set(str(text).lower().split())


def jaccard_similarity(lhs: str, rhs: str) -> float:
    lhs_tokens = _tokenize(lhs)
    rhs_tokens = _tokenize(rhs)
    if not lhs_tokens and not rhs_tokens:
        return 1.0
    if not lhs_tokens or not rhs_tokens:
        return 0.0
    return len(lhs_tokens & rhs_tokens) / len(lhs_tokens | rhs_tokens)


def find_duplicate_skill(
    name: str,
    description: str,
    skills: Sequence[Skill],
    threshold: float = 0.33,
) -> Tuple[Optional[Skill], float]:
    candidate_text = f"{name} {description}"
    best_skill = None
    best_score = 0.0
    for skill in skills:
        existing_text = f"{skill.get('name', '')} {skill.get('description', '')}"
        score = jaccard_similarity(candidate_text, existing_text)
        if score > best_score:
            best_skill = skill
            best_score = score
    if best_score >= threshold:
        return best_skill, best_score
    return None, best_score


def is_granular_skill(name: str, description: str) -> bool:
    clean_name = " ".join(str(name).lower().split())
    clean_description = " ".join(str(description).lower().split())
    tokens = f"{clean_name} {clean_description}".split()
    if clean_name in BROAD_SKILL_NAMES:
        return False
    if len(tokens) < 6:
        return False
    if clean_description in BROAD_SKILL_NAMES:
        return False
    return True


def _strip_code_fence(text: str) -> str:
    stripped = str(text).strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def parse_induced_skill_payload(text: str) -> Optional[Dict[str, object]]:
    payload = _strip_code_fence(text)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    action = str(data.get("action", "induce")).strip().lower()
    if action in {"skip", "reject", "no_skill", "none"}:
        reason = str(data.get("reason", "")).strip()
        if not reason:
            return None
        return {"action": "skip", "reason": reason}

    if action != "induce":
        return None

    required = ("reason", "novelty", "name", "description", "reference")
    if any(key not in data or not str(data[key]).strip() for key in required):
        return None

    parsed = {"action": "induce"}
    for key in required:
        value = data[key]
        if key == "reference" and isinstance(value, dict):
            parsed[key] = value
        else:
            parsed[key] = str(value).strip()
    for optional_key in ("example", "example_notes", "generator_hints", "validator_spec", "solver_rules", "checker_code"):
        if optional_key in data and str(data[optional_key]).strip():
            value = data[optional_key]
            if optional_key == "solver_rules" and isinstance(value, dict):
                parsed[optional_key] = value
            else:
                parsed[optional_key] = str(value).strip()
    if isinstance(data.get("sample_schema"), dict):
        parsed["sample_schema"] = data["sample_schema"]
    if isinstance(data.get("tests"), list):
        parsed["tests"] = data["tests"]
    if _stored_skill_text_has_forbidden_process_language(parsed):
        return None
    return parsed


def append_skill_if_new(
    name: str,
    description: str,
    example: str,
    added_iteration: int,
    path: Optional[str] = None,
    threshold: float = 0.33,
    reference: str = "",
    extra_fields: Optional[Dict[str, object]] = None,
    materialize_env: str = "SKILL_SP_MATERIALIZE_PACKAGES",
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> Tuple[bool, Skill, float]:
    library_path = ensure_skill_library(
        path,
        materialize_env=materialize_env,
        package_root_env=package_root_env,
    )
    skills = load_skill_library(library_path, create=False)
    duplicate, score = find_duplicate_skill(name, description, skills, threshold=threshold)
    if duplicate is not None:
        return False, dict(duplicate), score

    new_skill = {
        "id": _next_skill_id(skills, library_path=library_path),
        "name": name.strip(),
        "description": description.strip(),
        "example": example.strip(),
        "added_iteration": int(added_iteration),
        "stats": normalize_skill_stats({}),
    }
    if reference.strip():
        new_skill["reference"] = reference.strip()
    if extra_fields:
        for key, value in extra_fields.items():
            if key not in new_skill and value not in ("", None):
                new_skill[key] = value
    skills.append(new_skill)
    save_skill_library(
        skills,
        library_path,
        materialize_env=materialize_env,
        package_root_env=package_root_env,
    )
    try:
        from .package_library import maybe_materialize_from_env

        maybe_materialize_from_env(
            library_path,
            enabled_env=materialize_env,
            package_root_env=package_root_env,
        )
    except Exception as exc:
        print(f"Warning: failed to materialize skill packages from {library_path}: {exc}")
    return True, new_skill, score


def parse_induced_skill_line(text: str) -> Optional[Tuple[str, str]]:
    line = str(text).strip().splitlines()[0].strip() if str(text).strip() else ""
    if not line or ":" not in line:
        return None

    name, description = line.split(":", 1)
    name = name.strip().strip("[]")
    description = description.strip().strip("[]")
    if not name or not description:
        return None
    return name, description


def iter_skill_summaries(skills: Iterable[Skill]) -> Iterable[str]:
    for skill in skills:
        stats = normalize_skill_stats(skill.get("stats", {}))
        quality = quality_multiplier(skill)
        exploration = exploration_multiplier(skill)
        yield (
            f"{skill['id']}: {skill['name']} "
            f"(added_iteration={skill['added_iteration']}, attempts={stats['attempts']}, "
            f"verified={stats['verified']}, quality_multiplier={quality:.2f}, "
            f"exploration_multiplier={exploration:.2f}) - "
            f"{skill['description']}"
        )


def _main() -> None:
    parser = argparse.ArgumentParser(description="Initialize or inspect a Skill-SP skill library.")
    parser.add_argument("--path", type=str, default=None)
    parser.add_argument("--list", action="store_true", help="Print skill summaries after initialization.")
    args = parser.parse_args()

    path = ensure_skill_library(args.path)
    skills = load_skill_library(path, create=False)
    print(f"Skill library ready: {path} ({len(skills)} skills)")
    if args.list:
        for summary in iter_skill_summaries(skills):
            print(summary)


if __name__ == "__main__":
    _main()
