"""CPU-only version/provenance check for the published, tested Gemma runtime."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'environments/gemma4-program-curriculum.json'


def check_environment(full=False):
    expected = json.loads(MANIFEST.read_text())
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError('The recorded Gemma wheels require Python 3.11')
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise RuntimeError('The recorded Gemma wheels require Linux x86_64')
    names = sorted(expected['packages']) if full else expected['critical_packages']
    actual, errors = {}, []
    for name in names:
        try:
            actual[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            errors.append(f'{name}: missing')
            continue
        if actual[name] != expected['packages'][name]:
            errors.append(f'{name}: {actual[name]} != {expected["packages"][name]}')
    try:
        direct = json.loads(metadata.distribution('transformers').read_text('direct_url.json') or '{}')
        commit = direct.get('vcs_info', {}).get('commit_id')
        if commit != expected['transformers_commit']:
            errors.append(f'Transformers source commit: {commit} != {expected["transformers_commit"]}')
    except metadata.PackageNotFoundError:
        pass
    if errors:
        raise RuntimeError('Gemma runtime mismatch:\n' + '\n'.join(errors))
    return actual


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Check all recorded packages, not just critical ones')
    args = parser.parse_args()
    print(json.dumps(check_environment(args.full), indent=2))
