#!/usr/bin/env python3
"""Capture resolved launcher settings without copying credentials."""
import json
import os
from importlib.metadata import version
from pathlib import Path

run = Path(os.environ['SKILL_SP_OUTPUT_DIR'])
settings = {k: v for k, v in sorted(os.environ.items())
            if k.startswith(('SKILL_SP_', 'MINISTRAL3_'))
            or k in ('VLLM_ENABLE_V1_MULTIPROCESSING', 'VLLM_WORKER_MULTIPROC_METHOD')}
settings['runtime_versions'] = {name: version(name) for name in ('torch', 'vllm', 'transformers')}
tag = os.environ.get('SKILL_SP_RUNTIME_RESUME_TAG')
filename = f'resume_{tag}_resolved_config.json' if tag else 'resolved_config.json'
(run / filename).write_text(json.dumps(settings, indent=2) + '\n')
