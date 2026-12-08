import os
from typing import Dict, Optional

from .library import normalize_skill_stats


VALID_DISCLOSURE_LEVELS = {"name", "summary", "rules", "full", "progressive"}
DEFAULT_DISCLOSURE_LEVEL = "full"


def normalize_disclosure_level(value: object, default: str = DEFAULT_DISCLOSURE_LEVEL) -> str:
    level = str(value or "").strip().lower()
    if level not in VALID_DISCLOSURE_LEVELS:
        return default
    return level


def disclosure_level_from_env(
    *,
    env_name: str = "SKILL_SP_SKILL_DISCLOSURE_LEVEL",
    default: str = DEFAULT_DISCLOSURE_LEVEL,
) -> str:
    value = os.getenv(env_name)
    if value is None and env_name != "SKILL_SP_SKILL_DISCLOSURE_LEVEL":
        value = os.getenv("SKILL_SP_SKILL_DISCLOSURE_LEVEL")
    return normalize_disclosure_level(value, default=default)


def resolve_skill_disclosure_level(
    skill: Optional[Dict[str, object]],
    requested_level: Optional[str] = None,
    *,
    env_name: str = "SKILL_SP_SKILL_DISCLOSURE_LEVEL",
    default: str = DEFAULT_DISCLOSURE_LEVEL,
) -> str:
    if requested_level is None:
        requested_level = os.getenv(env_name)
        if requested_level is None and env_name != "SKILL_SP_SKILL_DISCLOSURE_LEVEL":
            requested_level = os.getenv("SKILL_SP_SKILL_DISCLOSURE_LEVEL")
    level = normalize_disclosure_level(requested_level, default=default)
    if level != "progressive" or not skill:
        return level

    stats = normalize_skill_stats(skill.get("stats", {}))
    attempts = int(stats.get("attempts", 0))
    if attempts < 4:
        return "full"

    consistent = int(stats.get("consistent", 0))
    verified = int(stats.get("verified", 0))
    too_easy = int(stats.get("too_easy", 0))
    inconsistent_rate = 1.0 - (consistent / attempts if attempts else 0.0)
    verified_rate = verified / attempts if attempts else 0.0
    too_easy_rate = too_easy / attempts if attempts else 0.0

    if inconsistent_rate > 0.4:
        return "full"
    if verified_rate > 0.5 and too_easy_rate > 0.5:
        return "summary"
    if verified_rate > 0.5:
        return "rules"
    return "full"


def skill_disclosure_metadata(
    skill: Optional[Dict[str, object]],
    requested_level: Optional[str] = None,
    *,
    env_name: str = "SKILL_SP_SKILL_DISCLOSURE_LEVEL",
) -> Dict[str, object]:
    if not skill:
        return {}
    if requested_level is None:
        requested_level = os.getenv(env_name)
        if requested_level is None and env_name != "SKILL_SP_SKILL_DISCLOSURE_LEVEL":
            requested_level = os.getenv("SKILL_SP_SKILL_DISCLOSURE_LEVEL")
    requested = normalize_disclosure_level(requested_level, default=DEFAULT_DISCLOSURE_LEVEL)
    actual = resolve_skill_disclosure_level(skill, requested_level=requested, env_name=env_name)
    return {
        "skill_disclosure_policy": requested,
        "skill_disclosure_level": actual,
    }


def format_skill_block(
    skill: Optional[Dict[str, object]],
    *,
    disclosure_level: Optional[str] = None,
    env_name: str = "SKILL_SP_SKILL_DISCLOSURE_LEVEL",
    heading: str = "Required skill card for this generated sample:",
    guidance_label: str = "Reference",
) -> str:
    if not skill:
        return ""

    actual_level = resolve_skill_disclosure_level(
        skill,
        requested_level=disclosure_level,
        env_name=env_name,
    )
    lines = [
        heading,
        f"Skill: {skill.get('name', '')}",
    ]
    if actual_level in {"summary", "rules", "full"}:
        lines.append(f"Description: {skill.get('description', '')}")

    reference = str(skill.get("reference", "")).strip()
    if actual_level in {"rules", "full"} and reference:
        lines.append(f"{guidance_label}:\n{reference}")

    if actual_level == "full":
        generator_hints = str(skill.get("generator_hints", "")).strip()
        if generator_hints:
            lines.append(f"Generator hints:\n{generator_hints}")
        example = str(skill.get("example", "")).strip()
        if example:
            lines.append(f"Example:\n{example}")
        example_notes = str(skill.get("example_notes", "")).strip()
        if example_notes:
            lines.append(f"Example answer or notes:\n{example_notes}")

    return "\n\n".join(lines) + "\n\n"
