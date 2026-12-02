"""Combine explicitly selected prepared samples; never guess train/val splits."""
import argparse, json
from pathlib import Path
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--samples', nargs='+', required=True)
p.add_argument('--output', required=True)
a = p.parse_args()
out = Path(a.output).resolve()
out.parent.mkdir(parents=True, exist_ok=True)
records = []
import os
for filename in a.samples:
    f = Path(filename).resolve()
    r = json.loads(f.read_text())
    root = (f.parent / r.get('root', '.')).resolve()
    r['root'] = os.path.relpath(root, out.parent)
    records.append(r)
if len({r['id'] for r in records}) != len(records):
    raise ValueError('Duplicate sample IDs')
out.write_text(''.join((json.dumps(r) + '\n' for r in records)))
print(out)
