#!/usr/bin/env python3
from __future__ import annotations
import argparse, os, subprocess
from pathlib import Path
import yaml

TOKEN = "__KJOB_NAME__"

def replace(value, name):
    if isinstance(value, dict): return {k: replace(v, name) for k, v in value.items()}
    if isinstance(value, list): return [replace(v, name) for v in value]
    return value.replace(TOKEN, name) if isinstance(value, str) else value

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("script")
    parser.add_argument("--output", required=True)
    parser.add_argument("--error", required=True)
    args = parser.parse_args()
    cmd = ["kjobctl", "create", "slurm", "--profile", "slurm-profile", "--namespace", os.environ["KUBE_USER_NAMESPACE"], "--localqueue", os.environ["KUEUE_USER_QUEUE"], "--dry-run=client", "-o", "yaml", "--", "--output", args.output, "--error", args.error, args.script]
    rendered = subprocess.run(cmd, check=True, text=True, capture_output=True).stdout
    docs = list(yaml.safe_load_all(rendered))
    job = next(doc for doc in docs if doc and doc.get("kind") == "Job")
    name = job["metadata"]["name"]
    container = job["spec"]["template"]["spec"]["containers"][0]
    container.setdefault("env", []).append({"name": "NVIDIA_DRIVER_CAPABILITIES", "value": "compute,utility,graphics"})
    manifest = yaml.safe_dump_all([replace(doc, name) for doc in docs], sort_keys=False)
    subprocess.run(["kubectl", "apply", "-f", "-"], input=manifest, text=True, check=True)
    print(name)

if __name__ == "__main__": main()
