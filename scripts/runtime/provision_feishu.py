#!/usr/bin/env python3
"""Copy only required Feishu settings into this project's private runtime."""
from pathlib import Path
from notify_feishu import env_file

root = Path(__file__).resolve().parents[2]
values = env_file(Path.home() / ".claude-to-im/config.env")
keys = ["CTI_FEISHU_APP_ID", "CTI_FEISHU_APP_SECRET", "CTI_FEISHU_DOMAIN"]
target = root / ".runtime/feishu.local.env"
target.write_text("\n".join(f"{k}={values[k]}" for k in keys if k in values) + "\n")
target.chmod(0o600)
print("Local Feishu credentials provisioned (values not displayed).")
