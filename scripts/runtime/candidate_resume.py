#!/usr/bin/env python3
"""Explicit, checksum-validated reuse of one completed candidate batch."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_files(manifest, storage):
    for shard in range(8):
        path = Path(storage) / 'generated_question' / f"{manifest['save_name']}_{shard}.json"
        record = manifest['shards'][str(shard)]
        if digest(path) != record['sha256']:
            raise ValueError(f'Candidate checksum mismatch: {path}')
        data = json.loads(path.read_text())
        if not isinstance(data, list) or len(data) != manifest['num_samples']:
            raise ValueError(f'Incomplete candidate shard: {path}')


def check(manifest, *, model, num_samples, save_name, seed_base, extra_args, storage):
    if save_name != manifest['save_name']:
        return 3  # Unrelated batch: generate normally.
    expected = (manifest['model'], manifest['num_samples'], manifest['seed_base'], manifest['generation_args'])
    actual = (str(Path(model).resolve()), num_samples, seed_base, extra_args)
    if actual != expected:
        raise ValueError('Resume generation settings do not match the verified candidate batch')
    if digest(manifest['skill_library']) != manifest['skill_library_sha256']:
        raise ValueError('Skill library changed since candidate recovery validation')
    validate_files(manifest, storage)
    print(f"Verified 8 x {num_samples} existing candidates for {save_name}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['create', 'check'])
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--num-samples', type=int, required=True)
    parser.add_argument('--save-name', required=True)
    parser.add_argument('--seed-base', required=True)
    parser.add_argument('--skill-library', type=Path)
    args, extra = parser.parse_known_args()
    if extra[:1] == ['--']:
        extra = extra[1:]
    storage = Path(os.environ['STORAGE_PATH'])
    if args.mode == 'create':
        if args.manifest.exists():
            raise FileExistsError(args.manifest)
        if not args.skill_library:
            parser.error('--skill-library is required to create a manifest')
        run = storage.parent
        if (run / 'exit_code').read_text().strip() != '127':
            raise ValueError('Recovery manifest expects the confirmed shell-error exit 127')
        log = (run / 'train.log').read_text()
        last_launch = log.rsplit('=== Training launch ', 1)[-1]
        if 'Keep: command not found' not in last_launch:
            raise ValueError('Expected recovery error not present in latest launch')
        for shard in range(8):
            if f'Generation task {shard} finished on attempt 1/3.' not in last_launch:
                raise ValueError(f'No successful completion evidence for shard {shard}')
        model = Path(args.model).resolve()
        if not (model / 'model.safetensors').is_file() or not (model / 'config.json').is_file():
            raise ValueError('Missing completed Questioner checkpoint')
        manifest = {
            'save_name': args.save_name, 'model': str(model),
            'num_samples': args.num_samples, 'seed_base': args.seed_base,
            'generation_args': extra, 'skill_library': str(args.skill_library.resolve()),
            'skill_library_sha256': digest(args.skill_library),
            'provenance': 'Recovery-time validation of completed original-run artifacts; not generation-time metadata',
            'shards': {},
        }
        for shard in range(8):
            path = storage / 'generated_question' / f'{args.save_name}_{shard}.json'
            manifest['shards'][str(shard)] = {'path': str(path), 'sha256': digest(path)}
        validate_files(manifest, storage)
        args.manifest.write_text(json.dumps(manifest, indent=2) + '\n')
        print(f'Created recovery manifest: {args.manifest}')
    else:
        manifest = json.loads(args.manifest.read_text())
        return check(manifest, model=args.model, num_samples=args.num_samples,
                     save_name=args.save_name, seed_base=args.seed_base,
                     extra_args=extra, storage=storage)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
