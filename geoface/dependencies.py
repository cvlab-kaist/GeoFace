"""Resolve separately cloned dependencies without vendoring their source trees."""
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / 'external'


def _namespace(name, directory):
    if directory.is_dir() and name not in sys.modules:
        module = types.ModuleType(name)
        module.__path__ = [str(directory)]
        sys.modules[name] = module


def configure():
    for path in [EXTERNAL/'MVGenMaster', EXTERNAL/'VGGTFace'/'third_party']:
        if path.is_dir() and str(path) not in sys.path:
            sys.path.append(str(path))
    _namespace('geoface_cameo', EXTERNAL/'CAMEO'/'src')
    _namespace('geoface_vggtface', EXTERNAL/'VGGTFace')


def require_external(name):
    configure()
    if not (EXTERNAL/name).is_dir() or not (EXTERNAL/'.geoface-ready.json').is_file():
        raise RuntimeError('Clone the repositories listed in docs/dependencies.md, then run '
                           'python scripts/setup_external.py')
