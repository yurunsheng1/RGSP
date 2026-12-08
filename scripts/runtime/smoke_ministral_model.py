#!/usr/bin/env python3
"""One local optimizer step on real BF16 weights, without touching the cache."""
import json
from pathlib import Path
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

root = Path(__file__).resolve().parents[2]
snapshot = json.loads((root / '.runtime/ministral_model.json').read_text())['snapshot']
tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(
    snapshot, local_files_only=True, dtype=torch.bfloat16,
    attn_implementation='sdpa', device_map='cuda',
)
for name, parameter in model.named_parameters():
    if 'vision_tower' in name or 'multi_modal_projector' in name:
        parameter.requires_grad_(False)
model.train()
model.gradient_checkpointing_enable()
batch = tokenizer('The next API call is [GetUserToken(username="alice")].', return_tensors='pt').to('cuda')
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6)
loss = model(**batch, labels=batch['input_ids'], use_cache=False).loss
assert torch.isfinite(loss)
loss.backward()
norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
assert torch.isfinite(norm)
optimizer.step()
result = {'forward_backward_optimizer_step': True, 'loss': float(loss), 'grad_norm': float(norm),
          'model': snapshot, 'device': torch.cuda.get_device_name()}
(root / '.runtime/ministral_gpu_smoke.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
