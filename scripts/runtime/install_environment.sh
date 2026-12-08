#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

tmp_requirements="$(mktemp)"
trap 'rm -f "$tmp_requirements"' EXIT
grep -vE '^(torch|torchvision|torchaudio|flash-attn|vllm|transformers|tokenizers)==' requirements.txt > "$tmp_requirements"
python -m pip install -r "$tmp_requirements"
python -m pip install --no-deps -e .
