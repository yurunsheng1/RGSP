# Qwen API-Bank setup

Run from the repository root on Linux with Bash 4+, Python 3.11, and the CUDA packages in [requirements.txt](../requirements.txt). Activate the environment before launching so that both `python` and `python3` use it. Use a local Qwen3-4B-Instruct-2507 checkpoint and an empty or new output directory.

## Data

The model weights and benchmark data are external. The defaults are `benchmarks/API-Bank` and `benchmarks/BFCL`. To use other directories, set absolute paths.

```bash
export API_BANK_DATA_DIR=/path/to/API-Bank
export BFCL_REPO_DIR=/path/to/BFCL
python -m tool_call.validate_api_bank
```

- API-Bank requires `level-1-api_processed.json`, `level-2-api_processed.json` and `level-3-api_processed.json` with 399, 67 and 131 records respectively. Each record contains `system`, `user` and `answer`.
- The retention filter uses BFCL v4 to exclude overlapping prompts. Place the six [category files](../tool_call/bfcl.py) named `BFCL_v4_<category>.json` under `bfcl_eval/data/` and their matching answers under `bfcl_eval/data/possible_answer/`. The categories are `simple_python`, `simple_java`, `simple_javascript`, `multiple`, `live_simple` and `live_multiple`.

## Launch

```bash
bash scripts/launch_qwen_api_bank_projection.sh --dry-run /path/to/Qwen3-4B-Instruct-2507 /path/to/new-run
bash scripts/launch_qwen_api_bank_projection.sh /path/to/Qwen3-4B-Instruct-2507 /path/to/new-run
```

The dry run checks the source files, model configuration path and output directory, then prints the plan without allocating GPUs. Training validates the datasets before the first evaluation and requires eight idle GPUs. Follow `coordinator.log`, `STATUS.json` and `LIVE_MONITOR.json` in the output directory. The final report includes greedy and avg@8 results.

## Verification

Run `python -m unittest scripts.test_api_bank_launcher scripts.test_qer_retention` for CPU checks. End-to-end GPU training of this packaged version remains unverified.
