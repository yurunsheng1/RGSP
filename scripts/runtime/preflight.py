#!/usr/bin/env python3
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_CACHE = Path("/data/hf/hub/models--Qwen--Qwen3-8B")


def model_snapshot() -> Path:
    revision = (MODEL_CACHE / "refs/main").read_text().strip()
    snapshot = MODEL_CACHE / "snapshots" / revision
    required = [snapshot / "config.json", snapshot / "tokenizer.json", snapshot / "model.safetensors.index.json"]
    missing = [str(path) for path in required if not path.is_file()]
    shards = list(snapshot.glob("model-*-of-*.safetensors"))
    if missing or not shards:
        raise RuntimeError(f"Incomplete Qwen3-8B snapshot: missing={missing}, shards={len(shards)}")
    return snapshot


def main() -> None:
    versions = {}
    for name in ("torch", "transformers", "vllm", "ray", "datasets", "wandb"):
        module = importlib.import_module(name)
        versions[name] = getattr(module, "__version__", "unknown")
    api_bank = ROOT / "benchmarks/API-Bank"
    for level in range(1, 4):
        path = api_bank / f"level-{level}-api_processed.json"
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing API-Bank file: {path}")
    payload = {
        "root": str(ROOT),
        "python": os.sys.executable,
        "model": str(model_snapshot()),
        "api_bank": str(api_bank),
        "versions": versions,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
