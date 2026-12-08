import argparse
import importlib.util
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .library import Skill, load_skill_library, normalize_skill, normalize_skill_stats


PACKAGE_DIRNAME = "packages"
SKILL_MD = "SKILL.md"
RULES_MD = "rules.md"
SOLVER_RULES_MD = "solver_rules.md"
EXAMPLES_JSONL = "examples.jsonl"
VALIDATOR_PY = "validator.py"
CHECKER_PY = "checker.py"
VALIDATOR_SPEC_MD = "validator_spec.md"
GENERATOR_HINTS_MD = "generator_hints.md"
SAMPLE_SCHEMA_JSON = "sample_schema.json"
TESTS_JSONL = "tests.jsonl"
STATS_JSON = "stats.json"
PACKAGE_SKILL_RECORD_KEYS = (
    "id",
    "name",
    "description",
    "reference",
    "example",
    "example_notes",
    "generator_hints",
    "validator_spec",
    "solver_rules",
    "sample_schema",
    "checker_code",
    "tests",
    "added_iteration",
    "source",
    "source_skill_id",
    "source_skill_name",
    "source_skill_description",
    "source_skill_added_iteration",
    "induction_reason",
    "induction_novelty",
)


def _slug(value: object) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9._-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._-")
    return text or "skill"


def package_root_for_library(
    library_path: Optional[str] = None,
    *,
    env_name: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> str:
    env_path = os.getenv(env_name)
    if env_path:
        return str(Path(env_path).expanduser())
    if not library_path:
        storage_path = os.getenv("STORAGE_PATH")
        if storage_path:
            return str(Path(storage_path) / "skill_library" / PACKAGE_DIRNAME)
        return str(Path("skill_library") / PACKAGE_DIRNAME)
    path = Path(library_path).expanduser()
    if path.suffix:
        return str(path.parent / PACKAGE_DIRNAME)
    return str(path / PACKAGE_DIRNAME if path.name != PACKAGE_DIRNAME else path)


def package_dir_for_skill(skill: Dict[str, object], package_root: str) -> Path:
    skill_id = str(skill.get("id") or "").strip()
    return package_dir_for_skill_id(skill_id or skill.get("name"), package_root)


def package_dir_for_skill_id(skill_id: object, package_root: str) -> Path:
    return Path(package_root) / _slug(skill_id)


def package_skill_record(skill: Dict[str, object]) -> Skill:
    record = {
        key: skill[key]
        for key in PACKAGE_SKILL_RECORD_KEYS
        if key in skill and skill[key] not in ("", None)
    }
    record["stats"] = normalize_skill_stats(skill.get("stats", {}))
    return record


def _metadata_from_skill(skill: Dict[str, object]) -> Dict[str, object]:
    keys = [
        "id",
        "name",
        "description",
        "added_iteration",
        "source",
        "source_skill_id",
        "source_skill_name",
        "source_skill_description",
        "source_skill_added_iteration",
        "induction_reason",
        "induction_novelty",
    ]
    return {key: skill[key] for key in keys if key in skill and skill[key] not in ("", None)}


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _write_json_atomic(path: Path, payload: object) -> None:
    _write_text_atomic(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _write_jsonl_atomic(path: Path, records: Sequence[object]) -> None:
    lines = []
    for item in records:
        lines.append(json.dumps(item, ensure_ascii=False))
    _write_text_atomic(path, "\n".join(lines) + ("\n" if lines else ""))


def _write_text(path: Path, text: str, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    _write_text_atomic(path, text.rstrip() + "\n")


def _package_read_attempts() -> int:
    try:
        return max(1, int(os.getenv("SKILL_SP_PACKAGE_READ_ATTEMPTS", "5")))
    except ValueError:
        return 5


def _package_read_delay_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("SKILL_SP_PACKAGE_READ_RETRY_DELAY_SECONDS", "0.1")))
    except ValueError:
        return 0.1


def _with_package_read_retries(path: Path, read_fn):
    attempts = _package_read_attempts()
    delay_seconds = _package_read_delay_seconds()
    for attempt in range(1, attempts + 1):
        try:
            return read_fn()
        except OSError:
            if attempt >= attempts:
                raise
            if delay_seconds > 0:
                time.sleep(delay_seconds * attempt)
    return read_fn()


def write_skill_package(
    skill: Dict[str, object],
    package_root: str,
    *,
    overwrite: bool = False,
) -> str:
    normalized = normalize_skill(skill)
    package_dir = package_dir_for_skill(normalized, package_root)
    package_dir.mkdir(parents=True, exist_ok=True)

    metadata = _metadata_from_skill(normalized)
    name = metadata.get("name", normalized.get("name", "Skill"))
    description = metadata.get("description", normalized.get("description", "")).strip()
    skill_md = (
        "---\n"
        f"{json.dumps(metadata, ensure_ascii=False, indent=2)}\n"
        "---\n\n"
        f"# {name}\n\n"
        f"{description}\n\n"
        "## Routing\n\n"
        "Use this skill when the current self-play generation target matches the name and description above. "
        "Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or "
        "diagnostic expansion is needed.\n\n"
        "## Package Files\n\n"
        "- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.\n"
        "- `solver_rules.md`: optional solver-facing oracle rules for offline generated-sample filtering.\n"
        "- `examples.jsonl`: optional successful instantiations and notes.\n"
        "- `generator_hints.md`: compact questioner-facing generation advice.\n"
        "- `validator.py`: optional executable validator exposing `validate_sample(sample)`.\n"
        "- `checker.py`: optional executable checker exposing `validate_sample(sample)` and "
        "`check_response(sample, response)`.\n"
        "- `sample_schema.json`: optional skill-local sample schema for generation and validation.\n"
        "- `tests.jsonl`: optional checker promotion tests.\n"
        "- `stats.json`: sampling and curriculum statistics.\n"
    )
    _write_text(package_dir / SKILL_MD, skill_md, overwrite=overwrite)

    reference = str(normalized.get("reference", "")).strip()
    _write_text(package_dir / RULES_MD, reference, overwrite=overwrite)

    solver_rules = str(normalized.get("solver_rules", "")).strip()
    if solver_rules:
        _write_text(package_dir / SOLVER_RULES_MD, solver_rules, overwrite=overwrite)

    examples = []
    example = str(normalized.get("example", "")).strip()
    if example:
        examples.append(
            {
                "example": example,
                "example_notes": str(normalized.get("example_notes", "")).strip(),
            }
        )
    examples_path = package_dir / EXAMPLES_JSONL
    if overwrite or not examples_path.exists():
        _write_jsonl_atomic(examples_path, examples)

    hints = str(normalized.get("generator_hints") or normalized.get("example_notes") or "").strip()
    _write_text(package_dir / GENERATOR_HINTS_MD, hints, overwrite=overwrite)

    validator_spec = str(normalized.get("validator_spec", "")).strip()
    if validator_spec:
        _write_text(package_dir / VALIDATOR_SPEC_MD, validator_spec, overwrite=overwrite)

    sample_schema = normalized.get("sample_schema")
    if isinstance(sample_schema, dict) and (overwrite or not (package_dir / SAMPLE_SCHEMA_JSON).exists()):
        _write_json_atomic(package_dir / SAMPLE_SCHEMA_JSON, sample_schema)

    checker_code = str(normalized.get("checker_code", "")).strip()
    if checker_code:
        _write_text(package_dir / CHECKER_PY, checker_code, overwrite=overwrite)

    tests = normalized.get("tests")
    if isinstance(tests, list) and (overwrite or not (package_dir / TESTS_JSONL).exists()):
        _write_jsonl_atomic(package_dir / TESTS_JSONL, tests)

    stats = normalize_skill_stats(normalized.get("stats", {}))
    _write_json_atomic(package_dir / STATS_JSON, stats)

    return str(package_dir)


def materialize_package_library(
    skills_or_json_path: Sequence[Dict[str, object]] | str,
    package_root: Optional[str] = None,
    *,
    overwrite: bool = False,
) -> List[str]:
    if isinstance(skills_or_json_path, str):
        with open(skills_or_json_path, "r", encoding="utf-8") as f:
            skills = [normalize_skill(skill) for skill in json.load(f)]
        root = package_root or package_root_for_library(skills_or_json_path)
    else:
        skills = list(skills_or_json_path)
        root = package_root or package_root_for_library(None)
    Path(root).mkdir(parents=True, exist_ok=True)
    return [write_skill_package(skill, root, overwrite=overwrite) for skill in skills]


def sync_package_library(
    source_package_root: str,
    package_root: str,
    *,
    preserve_stats: bool = True,
) -> List[str]:
    source_root = Path(source_package_root).expanduser()
    target_root = Path(package_root).expanduser()
    if not source_root.exists() or not source_root.is_dir():
        return []
    try:
        if source_root.resolve() == target_root.resolve():
            return [str(path) for path in sorted(source_root.iterdir()) if path.is_dir() and (path / SKILL_MD).exists()]
    except OSError:
        pass

    target_root.mkdir(parents=True, exist_ok=True)
    synced = []
    for source_dir in sorted(source_root.iterdir()):
        if not source_dir.is_dir() or not (source_dir / SKILL_MD).exists():
            continue
        target_dir = target_root / source_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)
        for source_file in sorted(source_dir.iterdir()):
            if not source_file.is_file():
                continue
            target_file = target_dir / source_file.name
            if preserve_stats and source_file.name == STATS_JSON and target_file.exists():
                continue
            tmp_file = target_dir / f".{source_file.name}.{os.getpid()}.tmp"
            try:
                shutil.copy2(source_file, tmp_file)
                os.replace(tmp_file, target_file)
            finally:
                try:
                    if tmp_file.exists():
                        tmp_file.unlink()
                except OSError:
                    pass
        synced.append(str(target_dir))
    return synced


def _read_optional_text(package_dir: Path, filename: str) -> str:
    path = package_dir / filename
    if not path.exists():
        return ""
    try:
        return _with_package_read_retries(path, lambda: path.read_text(encoding="utf-8")).strip()
    except OSError:
        return ""


def _parse_skill_md(path: Path) -> Dict[str, object]:
    text = _with_package_read_retries(path, lambda: path.read_text(encoding="utf-8"))
    stripped = text.strip()
    if not stripped.startswith("---"):
        name = stripped.splitlines()[0].lstrip("#").strip() if stripped else path.parent.name
        return {"id": path.parent.name, "name": name, "description": ""}
    end = stripped.find("\n---", 3)
    if end == -1:
        return {"id": path.parent.name, "name": path.parent.name, "description": ""}
    payload = stripped[3:end].strip()
    try:
        metadata = json.loads(payload)
    except json.JSONDecodeError:
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    body = stripped[end + 4 :].strip()
    if not metadata.get("description") and body:
        lines = [line.strip() for line in body.splitlines() if line.strip() and not line.startswith("#")]
        if lines:
            metadata["description"] = lines[0]
    metadata.setdefault("id", path.parent.name)
    metadata.setdefault("name", path.parent.name)
    metadata.setdefault("description", "")
    metadata.setdefault("added_iteration", 0)
    return metadata


def _read_examples(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}

    def read_examples() -> Dict[str, str]:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    return {
                        "example": str(item.get("example", "")).strip(),
                        "example_notes": str(item.get("example_notes", "")).strip(),
                    }
        return {}

    try:
        return _with_package_read_retries(path, read_examples)
    except OSError:
        return {}


def _read_optional_json(path: Path):
    if not path.exists():
        return None
    try:
        return _with_package_read_retries(path, lambda: json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return None


def _read_optional_jsonl(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []

    def read_jsonl() -> List[Dict[str, object]]:
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    records.append(item)
        return records

    try:
        return _with_package_read_retries(path, read_jsonl)
    except OSError:
        return []


def _read_stats(package_dir: Path) -> Dict[str, object]:
    stats_path = package_dir / STATS_JSON
    if not stats_path.exists():
        return normalize_skill_stats({})
    try:
        with open(stats_path, "r", encoding="utf-8") as f:
            return normalize_skill_stats(json.load(f))
    except (OSError, json.JSONDecodeError):
        return normalize_skill_stats({})


def _normalize_load_level(load_level: str) -> str:
    level = str(load_level or "full").strip().lower()
    if level not in {"metadata", "summary", "rules", "full"}:
        return "full"
    return level


def load_skill_package(package_dir: str, *, load_level: str = "full") -> Skill:
    path = Path(package_dir)
    load_level = _normalize_load_level(load_level)
    metadata = _parse_skill_md(path / SKILL_MD)
    skill: Dict[str, object] = dict(metadata)
    skill["stats"] = _read_stats(path)
    skill["skill_backend"] = "package"
    skill["skill_package_path"] = str(path)
    sample_schema = _read_optional_json(path / SAMPLE_SCHEMA_JSON)
    if isinstance(sample_schema, dict):
        skill["sample_schema"] = sample_schema

    if load_level in {"rules", "full"}:
        rules = _read_optional_text(path, RULES_MD)
        if rules:
            skill["reference"] = rules

    if load_level == "full":
        examples = _read_examples(path / EXAMPLES_JSONL)
        skill.update({key: value for key, value in examples.items() if value})
        generator_hints = _read_optional_text(path, GENERATOR_HINTS_MD)
        if generator_hints:
            skill["generator_hints"] = generator_hints
        validator_spec = _read_optional_text(path, VALIDATOR_SPEC_MD)
        if validator_spec:
            skill["validator_spec"] = validator_spec
        solver_rules = _read_optional_text(path, SOLVER_RULES_MD)
        if solver_rules:
            skill["solver_rules"] = solver_rules
        checker_code = _read_optional_text(path, CHECKER_PY)
        if checker_code:
            skill["checker_code"] = checker_code
        tests = _read_optional_jsonl(path / TESTS_JSONL)
        if tests:
            skill["tests"] = tests

    skill.setdefault("example", "")
    return normalize_skill(skill)


def load_package_library(package_root: str, *, load_level: str = "full") -> List[Skill]:
    root = Path(package_root)
    if not root.exists():
        return []
    package_dirs = [path for path in sorted(root.iterdir()) if path.is_dir() and (path / SKILL_MD).exists()]
    return [load_skill_package(str(path), load_level=load_level) for path in package_dirs]


def package_library_available(package_root: str) -> bool:
    root = Path(package_root)
    if not root.exists() or not root.is_dir():
        return False
    return any(path.is_dir() and (path / SKILL_MD).exists() for path in root.iterdir())


def packages_enabled(
    library_path: Optional[str] = None,
    *,
    package_root: Optional[str] = None,
    use_packages_env: str = "SKILL_SP_USE_PACKAGES",
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> bool:
    env_value = os.getenv(use_packages_env)
    if env_value is None and use_packages_env != "SKILL_SP_USE_PACKAGES":
        env_value = os.getenv("SKILL_SP_USE_PACKAGES")
    if str(env_value or "1").strip().lower() in {"0", "false", "no", "off"}:
        return False
    root = package_root or package_root_for_library(library_path, env_name=package_root_env)
    return package_library_available(root)


def load_generation_skill_library(
    library_path: Optional[str] = None,
    *,
    package_root: Optional[str] = None,
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
    use_packages_env: str = "SKILL_SP_USE_PACKAGES",
) -> List[Skill]:
    if packages_enabled(
        library_path,
        package_root=package_root,
        use_packages_env=use_packages_env,
        package_root_env=package_root_env,
    ):
        root = package_root or package_root_for_library(library_path, env_name=package_root_env)
        return load_package_library(root, load_level="summary")
    return load_skill_library(library_path, create=True)


def _package_dir_from_skill(
    skill: Dict[str, object],
    *,
    package_root: Optional[str] = None,
    library_path: Optional[str] = None,
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> Path:
    package_path = str(skill.get("skill_package_path") or "").strip()
    if package_path:
        return Path(package_path)
    root = package_root or package_root_for_library(library_path, env_name=package_root_env)
    return package_dir_for_skill(skill, root)


def expand_skill_for_disclosure(
    skill: Dict[str, object],
    disclosure_level: str,
    *,
    package_root: Optional[str] = None,
    library_path: Optional[str] = None,
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> Skill:
    if str(skill.get("skill_backend") or "") != "package":
        return dict(skill)
    level = str(disclosure_level or "full").strip().lower()
    load_level = "full" if level == "full" else "rules" if level == "rules" else "summary"
    package_dir = _package_dir_from_skill(
        skill,
        package_root=package_root,
        library_path=library_path,
        package_root_env=package_root_env,
    )
    if not (package_dir / SKILL_MD).exists():
        return dict(skill)
    expanded = load_skill_package(str(package_dir), load_level=load_level)
    for key in ("skill_disclosure_policy", "skill_disclosure_level"):
        if key in skill:
            expanded[key] = skill[key]
    return expanded


def export_package_library(package_root: str, output_json_path: str) -> str:
    skills = [package_skill_record(skill) for skill in load_package_library(package_root)]
    os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(skills, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return output_json_path


def validator_path_for_skill(
    skill: Dict[str, object],
    *,
    package_root: Optional[str] = None,
    library_path: Optional[str] = None,
    env_name: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> Optional[Path]:
    package_dir = _package_dir_from_skill(
        skill,
        package_root=package_root,
        library_path=library_path,
        package_root_env=env_name,
    )
    path = package_dir / VALIDATOR_PY
    return path if path.exists() else None


def load_solver_rules_for_skill_id(
    skill_id: object,
    package_root: str,
) -> Dict[str, object]:
    package_dir = package_dir_for_skill_id(skill_id, package_root)
    solver_rules = _read_optional_text(package_dir, SOLVER_RULES_MD)
    if not solver_rules:
        return {}

    metadata: Dict[str, object]
    skill_md_path = package_dir / SKILL_MD
    if skill_md_path.exists():
        metadata = _parse_skill_md(skill_md_path)
    else:
        metadata = {"id": str(skill_id or package_dir.name), "name": package_dir.name, "description": ""}

    return {
        "skill_id": metadata.get("id", str(skill_id or package_dir.name)),
        "skill_name": metadata.get("name", package_dir.name),
        "skill_description": metadata.get("description", ""),
        "solver_rules": solver_rules,
        "skill_package_path": str(package_dir),
    }


def _load_validator(path: Path):
    module_name = f"skill_validator_{_slug(path.parent.name)}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load validator spec: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    validate = getattr(module, "validate_sample", None)
    if validate is None:
        raise AttributeError(f"{path} does not define validate_sample(sample)")
    return validate


def run_skill_validator(
    skill: Dict[str, object],
    sample: Dict[str, object],
    *,
    package_root: Optional[str] = None,
    library_path: Optional[str] = None,
    env_name: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> Dict[str, object]:
    path = validator_path_for_skill(
        skill,
        package_root=package_root,
        library_path=library_path,
        env_name=env_name,
    )
    if path is None:
        return {
            "validator_present": 0.0,
            "validator_valid": 1.0,
            "validator_errors": [],
            "validator_checks": {},
        }
    try:
        result = _load_validator(path)(sample)
    except Exception as exc:
        return {
            "validator_present": 1.0,
            "validator_valid": 0.0,
            "validator_errors": [str(exc)],
            "validator_checks": {},
            "validator_path": str(path),
        }
    if not isinstance(result, dict):
        result = {"valid": bool(result)}
    valid = bool(result.get("valid", False))
    errors = result.get("errors", [])
    if isinstance(errors, str):
        errors = [errors]
    return {
        "validator_present": 1.0,
        "validator_valid": 1.0 if valid else 0.0,
        "validator_errors": list(errors or []),
        "validator_checks": result.get("checks", {}),
        "validator_path": str(path),
    }


def run_validators_for_records(
    records: Iterable[Dict[str, object]],
    skills: Sequence[Dict[str, object]],
    *,
    library_path: Optional[str] = None,
    package_root: Optional[str] = None,
    env_name: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> List[Dict[str, object]]:
    skills_by_id = {str(skill.get("id")): skill for skill in skills}
    results = []
    for record in records:
        skill_id = str(record.get("skill_id") or "").strip()
        skill = skills_by_id.get(skill_id)
        if not skill:
            results.append(
                {
                    "validator_present": 0.0,
                    "validator_valid": 1.0,
                    "validator_errors": [],
                    "validator_checks": {},
                }
            )
            continue
        results.append(
            run_skill_validator(
                skill,
                record,
                package_root=package_root,
                library_path=library_path,
                env_name=env_name,
            )
        )
    return results


def maybe_materialize_from_env(
    library_path: str,
    *,
    overwrite: bool = False,
    enabled_env: str = "SKILL_SP_MATERIALIZE_PACKAGES",
    package_root_env: str = "SKILL_SP_PACKAGE_LIBRARY_PATH",
) -> None:
    if os.getenv(enabled_env, "0") != "1":
        return
    package_root = package_root_for_library(library_path, env_name=package_root_env)
    materialize_package_library(library_path, package_root=package_root, overwrite=overwrite)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Manage Agent-Skill-style package libraries.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    materialize = subparsers.add_parser("materialize", help="Export a JSON skill library to package folders.")
    materialize.add_argument("--library_path", required=True)
    materialize.add_argument("--package_root", default=None)
    materialize.add_argument("--overwrite", action="store_true")

    sync = subparsers.add_parser("sync-packages", help="Copy package folders into a runtime package root.")
    sync.add_argument("--source_package_root", required=True)
    sync.add_argument("--package_root", required=True)
    sync.add_argument("--overwrite_stats", action="store_true")

    export = subparsers.add_parser("export-json", help="Export package folders back to a JSON skill library.")
    export.add_argument("--package_root", required=True)
    export.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.command == "materialize":
        paths = materialize_package_library(args.library_path, args.package_root, overwrite=args.overwrite)
        print(f"Materialized {len(paths)} skill package(s).")
        for path in paths:
            print(path)
    elif args.command == "sync-packages":
        paths = sync_package_library(
            args.source_package_root,
            args.package_root,
            preserve_stats=not args.overwrite_stats,
        )
        print(f"Synced {len(paths)} skill package(s).")
        for path in paths:
            print(path)
    elif args.command == "export-json":
        output = export_package_library(args.package_root, args.output)
        print(f"Exported package library to {output}.")


if __name__ == "__main__":
    _main()
