# Source provenance

This repository starts from the prepared Qwen API-Bank source snapshot previously reviewed at `yurunsheng1/skill_rsi`, branch `review/qwen-api-bank-20261129`, commit `8413ab5`.

The preparation combined the release worktree at commit `2086ec57eadbc4d61ab14f9896be8fd5945a02d5` with 42 updated files from the dynamic-bank NLL experiment snapshot. This repository has a new, standalone Git history; it does not copy the prior repository history, private experiment evidence, checkpoints or datasets.

Existing upstream license text and source copyright notices are preserved. The vendored verl and model-specific components retain their original headers. A complete upstream revision and attribution inventory remains part of release preparation.

The Qwen API-Bank launcher restores the coordinator, watcher, prompt markers and 15 skill examples from the `qwen-api-bank-qer-retention-projection` branch of `skill_rsi` at `6015320`. The memory helpers in `verl/utils/cpu_memory.py` were implemented against the worker interfaces in this repository.
