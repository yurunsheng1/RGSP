# Release preparation

Scope: Qwen3-4B-Instruct-2507 on API-Bank. Repository visibility must remain private until the owner chooses to publish.

Verified: 215 Python files parse; 123 shell scripts pass Bash syntax validation. The source was scanned for embedded token patterns before copying. No benchmark data, private experiment configuration snapshots or weights are included.

Before a reproducible public release:

- Consolidate and verify dynamic-projection, Skill Self-Play, fixed-bank and additive-NLL recipes against their experiment configurations.
- Audit imports and dependencies across the combined source snapshot, then validate installation in a clean CUDA environment.
- Replace remaining machine-specific activation paths and remove historical launch/recovery scripts from the public subset.
- Resolve launcher dependencies: `scripts/launch_qwen_api_bank_projection.sh` references `experiment_orchestration/full/`, which is not included in this snapshot; use the documented core entry points during preparation.
- Review experiment-specific `full_run_audit.py` assumptions before a clean end-to-end GPU smoke run.
- Document API-Bank acquisition/layout, exact software versions, reproducible evaluation commands and upstream revisions.

The paper manuscript and experimental result tables are not included. No new results are claimed by this packaging step.
