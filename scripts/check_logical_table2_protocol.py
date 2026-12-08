#!/usr/bin/env python3
"""Fail fast unless a Logical run matches the paper protocol and intended treatment."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
from typing import Mapping


PAPER_URL = "https://arxiv.org/pdf/2607.22529"
OFFICIAL_COMMIT = "bb693c89fee66e1f824d6a777759a49b7a295a83"

# Appendix/released Qwen3-4B Logical pipeline. The entrypoint overrides the
# solver's inner fallback and makes 16 the effective refill value.
REQUIRED_ENV = {
    "LOGICAL_SKILL_SP_NUM_ITERATIONS": "5",
    "LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_N": "4",
    "LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS": "3",
    "LOGICAL_SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE": "32",
    "LOGICAL_QUESTIONER_SEED_MAX_RECORDS": "250",
    "LOGICAL_SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO": "1.0",
    "LOGICAL_SKILL_SP_SOLVER_ROLLOUT_N": "5",
    "LOGICAL_SKILL_SP_SOLVER_MAX_STEPS": "10",
    "LOGICAL_SKILL_SP_SOLVER_ROLLOUT_BATCH_SIZE": "128",
    "LOGICAL_SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE": "128",
    "LOGICAL_SKILL_SP_SOLVER_DATASET_SIZE": "1920",
    "LOGICAL_SKILL_SP_GENERATE_SAMPLES_PER_SHARD": "500",
    "LOGICAL_SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS": "10",
    "LOGICAL_SKILL_SP_DYNAMIC_SAMPLING": "1",
    "LOGICAL_SKILL_SP_DYNAMIC_TARGET_GROUPS": "128",
    "LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES": "16",
    "LOGICAL_SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG": "0",
    "LOGICAL_SKILL_SP_RUN_SOLVER_PREFILTER": "0",
    "LOGICAL_SKILL_SP_RUN_INDUCTION": "1",
    "LOGICAL_SKILL_SP_MIN_NEW_SKILLS": "10",
    "LOGICAL_SKILL_SP_CURRICULUM_STAGE": "full-mix",
    "SKILL_SP_MAX_PROMPT_LENGTH": "8192",
    "SKILL_SP_MAX_RESPONSE_LENGTH": "8192",
    "LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS": "8192",
    "LOGICAL_SKILL_SP_BENCHMARK_NUM_SAMPLES": "8",
    "LOGICAL_SKILL_SP_BENCHMARK_TEMPERATURE": "1.0",
    "LOGICAL_SKILL_SP_BENCHMARK_TOP_P": "1.0",
    "LOGICAL_SKILL_SP_BENCHMARK_TOP_K": "40",
    "LOGICAL_SKILL_SP_BENCHMARK_SEED": "0",
    "LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL": "0",
}

INTENDED_TREATMENT_ENV = {
    "LOGICAL_SKILL_SP_SOLVER_CAGRAD_ENABLED": "1",
    "LOGICAL_SKILL_SP_RETENTION_SIZE": "256",
    "LOGICAL_SKILL_SP_RETENTION_COLD_START_SIZE": "256",
    "LOGICAL_SKILL_SP_RETENTION_BATCH_SIZE": "16",
    "LOGICAL_SKILL_SP_RETENTION_NATURAL_PROMPT_RATIO": "0.5",
    "LOGICAL_SKILL_SP_CAGRAD_CONFLICT_AVERSION": "0.4",
    "LOGICAL_SKILL_SP_CAGRAD_STABLE_LOSS_COEF": "1.0",
    "LOGICAL_SKILL_SP_CAGRAD_RESCALE": "true",
    "LOGICAL_SKILL_SP_CAGRAD_NORMALIZE_GRADIENTS": "true",
    "LOGICAL_SKILL_SP_PAPER_TRAIN_VAL": "1",
    "LOGICAL_SKILL_SP_SOLVER_DEV_DATASET_SIZE": "0",
    "LOGICAL_SKILL_SP_ENABLE_EXPLORATION_REPAIR": "0",
    "LOGICAL_SKILL_SP_API_BANK_FILTER": "0",
    "LOGICAL_SKILL_SP_SIZE_FRONTIER_GATE": "0",
    "LOGICAL_SKILL_SP_SIZE_FRONTIER_FILTER": "0",
    "LOGICAL_SKILL_SP_RUN_REFINEMENT": "0",
}

FORBIDDEN_ENV = (
    "LOGICAL_SKILL_SP_EXPLORE_TARGET_SIZE",
    "LOGICAL_SKILL_SP_RETENTION_PER_SKILL_QUOTA",
    "LOGICAL_SKILL_SP_REQUIRED_GRID_SIZES",
    "SKILL_SP_ROUTER_MODE",
    "SKILL_SP_EXPLORATION_FALLBACK",
    "SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN",
    "SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT",
    "SKILL_SP_ENABLE_QUESTIONER_LOOKAHEAD_WEIGHTING",
    "SKILL_SP_ROLLBACK_ENABLED",
    "SKILL_SP_FRONTIER_GATE_ENABLED",
)


def check_protocol(env: Mapping[str, str]) -> dict[str, object]:
    expected_required = dict(REQUIRED_ENV)
    if env.get("LOGICAL_SKILL_SP_RESUME_FROM_Q1") == "1":
        expected_required["LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL"] = "1"
    expected = {**expected_required, **INTENDED_TREATMENT_ENV}
    actual = {key: env.get(key) for key in expected}
    mismatches = {
        key: {"expected": value, "actual": actual[key]}
        for key, value in expected.items()
        if actual[key] != value
    }
    forbidden_present = {
        key: env.get(key)
        for key in FORBIDDEN_ENV
        if env.get(key) not in (None, "")
    }
    for key, value in forbidden_present.items():
        mismatches[key] = {"expected": None, "actual": value}
    return {
        "protocol": "skill_sp_table2_qwen3_4b_logical_cagrad_3inv_dynamic_filter",
        "paper_url": PAPER_URL,
        "official_commit": OFFICIAL_COMMIT,
        "resume_from_q1": env.get("LOGICAL_SKILL_SP_RESUME_FROM_Q1") == "1",
        "status": "aligned" if not mismatches else "mismatch",
        "primary_metric": "held_out_grid_accuracy_avg_at_8",
        "required": {
            key: {"expected": value, "actual": actual[key]}
            for key, value in expected_required.items()
        },
        "treatment": {
            key: {"expected": value, "actual": actual[key]}
            for key, value in INTENDED_TREATMENT_ENV.items()
        },
        "forbidden_present": forbidden_present,
        "mismatches": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    report = check_protocol(os.environ)
    report["checked_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    if report["mismatches"]:
        for key, mismatch in report["mismatches"].items():
            print(
                f"Logical protocol mismatch: {key}="
                f"{mismatch['actual']!r}, expected {mismatch['expected']!r}",
                file=os.sys.stderr,
            )
        raise SystemExit(1)
    print("Skill-SP Logical paper+treatment protocol check: aligned")


if __name__ == "__main__":
    main()
