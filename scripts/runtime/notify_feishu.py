#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

def env_file(path: Path):
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip().strip("'\"")
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("message")
    local_channel = Path(__file__).resolve().parents[2] / ".runtime/feishu_channel.json"
    parser.add_argument("--channel-config", default=str(local_channel) if local_channel.is_file() else "/home/jovyan/workspace/runner_watch/config.json")
    args = parser.parse_args()
    local_credentials = Path(__file__).resolve().parents[2] / ".runtime/feishu.local.env"
    cti = env_file(local_credentials if local_credentials.is_file() else Path.home() / ".claude-to-im/config.env")
    chat_id = json.loads(Path(args.channel_config).read_text())["chat_id"]
    domain = cti.get("CTI_FEISHU_DOMAIN", "https://open.feishu.cn").rstrip("/")
    req = Request(f"{domain}/open-apis/auth/v3/tenant_access_token/internal", data=json.dumps({"app_id": cti["CTI_FEISHU_APP_ID"], "app_secret": cti["CTI_FEISHU_APP_SECRET"]}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=30) as response:
        token = json.loads(response.read())["tenant_access_token"]
    req = Request(f"{domain}/open-apis/im/v1/messages?{urlencode({'receive_id_type':'chat_id'})}", data=json.dumps({"receive_id": chat_id, "msg_type": "text", "content": json.dumps({"text": args.message}, ensure_ascii=False)}, ensure_ascii=False).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"}, method="POST")
    with urlopen(req, timeout=30) as response:
        result = json.loads(response.read())
    if result.get("code") != 0:
        raise RuntimeError(result.get("msg"))

if __name__ == "__main__": main()
