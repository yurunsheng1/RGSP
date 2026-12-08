#!/usr/bin/env python3
"""Download the pinned official HF BF16 checkpoint and verify its shards."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[2]
REPO = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REVISION = "f6fae9795746f63c9be8344932f01275f3c63734"
CACHE = "/data/hf/hub"


def main():
    os.environ.pop("HF_HUB_OFFLINE", None)
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    for attempt in range(1, 6):
        try:
            snapshot = Path(snapshot_download(
                REPO, revision=REVISION, cache_dir=CACHE,
                ignore_patterns=["consolidated.safetensors"], max_workers=4,
            ))
            break
        except Exception as exc:
            print(f"Download attempt {attempt} failed: {type(exc).__name__}", flush=True)
            if attempt == 5:
                raise
            time.sleep(10)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shard_names = sorted(set(index["weight_map"].values()))
    required = {"config.json", "tokenizer.json", "tokenizer_config.json",
                "model.safetensors.index.json", "chat_template.jinja", *shard_names}
    sizes = {f.rfilename: f.size for f in info.siblings}
    for name in required:
        path = snapshot / name
        if not path.is_file() or path.stat().st_size != sizes[name]:
            raise RuntimeError(f"Incomplete download: {name}")
    from safetensors import safe_open
    for name in shard_names:
        with safe_open(snapshot / name, framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
            if not keys:
                raise RuntimeError(f"Empty shard: {name}")
            print(f"Verified {name}: {len(keys)} tensors", flush=True)
    state = ROOT / ".runtime"
    state.mkdir(exist_ok=True)
    manifest = {
        "repo": REPO, "revision": REVISION, "snapshot": str(snapshot),
        "verified": True, "shards": {n: sizes[n] for n in shard_names},
    }
    (state / "ministral_model.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
