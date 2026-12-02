"""Verify pinned clones and apply the small GeoFace integration patches."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def git(directory, *args, check=True):
    return subprocess.run(['git', '-C', str(directory), *args], check=check,
                          capture_output=True, text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check versions and patches without editing clones')
    args = parser.parse_args()
    lock = json.loads((ROOT/'external.lock.json').read_text())
    for name, item in lock.items():
        directory = ROOT/'external'/name
        if not (directory/'.git').exists():
            parser.error(f'Missing external/{name}; clone {item["url"]} as documented in README.md')
        if git(directory, 'rev-parse', 'HEAD').stdout.strip() != item['commit']:
            parser.error(f'{name}: expected commit {item["commit"]}; use git checkout in this clone')
    for name, item in lock.items():
        directory = ROOT/'external'/name
        def matching():
            return all((directory/p).is_file() and hashlib.sha256((directory/p).read_bytes()).hexdigest()==h
                       for p,h in item['patched_sha256'].items())
        if not matching():
            if args.check:
                parser.error(f'{name}: patches are missing or modified; run setup_external.py')
            patch = str(ROOT/item['patch'])
            result = git(directory, 'apply', '--check', patch, check=False)
            if result.returncode:
                parser.error(f'{name}: patch does not apply; preserve any local edits and inspect the clone.\n{result.stderr}')
            git(directory, 'apply', patch)
            if not matching():
                parser.error(f'{name}: patched files differ from the tested version')
        print(f'{name}: pinned revision and GeoFace patch verified')
    if not args.check:
        (ROOT/'external'/'.geoface-ready.json').write_text(json.dumps({n:i['commit'] for n,i in lock.items()},indent=2))


if __name__ == '__main__':
    main()
