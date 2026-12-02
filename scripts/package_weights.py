"""Build a local weight archive without datasets, optimizer states or FLAME assets."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unet', required=True)
    parser.add_argument('--geometry-vae', required=True)
    parser.add_argument('--output', required=True, help='New .tar archive')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    entries = [(Path(args.unet)/'unet.safetensors', 'geoface-checkpoint-50000/unet.safetensors'),
               (Path(args.unet)/'manifest.json', 'geoface-checkpoint-50000/manifest.json'),
               (Path(args.geometry_vae)/'config.json', 'geometry-vae/config.json'),
               (Path(args.geometry_vae)/'diffusion_pytorch_model.safetensors',
                'geometry-vae/diffusion_pytorch_model.safetensors')]
    for source, _ in entries:
        if not source.is_file():
            raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, 'w') as archive:
        for source, name in entries:
            archive.add(source, arcname=name, recursive=False)
    digest = hashlib.sha256()
    with output.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            digest.update(chunk)
    output.with_suffix(output.suffix+'.json').write_text(json.dumps({
        'archive': output.name, 'sha256': digest.hexdigest(), 'files': [n for _,n in entries],
        'scope': 'Diffusion and geometry VAE weights only; excludes base model, FLAME assets, data and optimizer states.'}, indent=2))
    print(output)


if __name__ == '__main__':
    main()
