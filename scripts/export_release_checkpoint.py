"""Export diffusion weights only; exclude optimizer states and trusted pickle files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True, help='Trusted research or release checkpoint directory')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    from geoface.model import load_config, make_unet
    from safetensors.torch import save_file
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Output must be empty')
    model = make_unet(load_config(args.config), args.checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    target = output/'unet.safetensors'
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(target))
    digest=hashlib.sha256()
    with target.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
    (output/'manifest.json').write_text(json.dumps({'format':'geoface-unet-v1',
        'weights':target.name,'sha256':digest.hexdigest(),'tensor_count':len(model.state_dict()),
        'image_size':512,'geometry':'delta_uv','uv_ray_token':True},indent=2))
    print(output)


if __name__ == '__main__':
    main()
