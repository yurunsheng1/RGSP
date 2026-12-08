#!/usr/bin/env python3
"""Freeze run-local sources so edits cannot mutate a live Bash input file."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def freeze(root: Path, destination: Path) -> None:
    root = root.resolve()
    destination = destination.absolute()
    excluded = {'.git', '.pixi', '.runtime', '.wandb.local.env', 'runs',
                'wandb', 'vendor', 'related_work', '__pycache__', '.pytest_cache'}
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    def ignore(directory, names):
        return [name for name in names if name in excluded or name.endswith('.egg-info')]

    shutil.copytree(root, destination, ignore=ignore, symlinks=True)
    runtime = destination / '.runtime'
    runtime.mkdir()
    # Link local settings; never copy credential values into the source archive.
    for name in ['ministral_model.json', 'ministral_active_run.json',
                 'feishu.local.env', 'feishu_channel.json']:
        source = root / '.runtime' / name
        if source.exists():
            (runtime / name).symlink_to(source)
    (destination / '.wandb.local.env').symlink_to(root / '.wandb.local.env')
    files = {}
    for path in sorted(destination.rglob('*')):
        if path.is_file() and not path.is_symlink():
            files[str(path.relative_to(destination))] = hashlib.sha256(path.read_bytes()).hexdigest()
            os.chmod(path, path.stat().st_mode & ~0o222)
    manifest = destination / 'source_manifest.json'
    manifest.write_text(json.dumps({'source_root': str(root), 'files': files}, indent=2) + '\n')
    os.chmod(manifest, 0o444)
    print(f'Frozen {len(files)} source/data files at {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    freeze(args.root, args.destination)
