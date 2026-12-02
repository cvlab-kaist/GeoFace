"""Apply RVM portrait matting and save white-background RGBs and alpha masks."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def collect_images(source, recursive=False):
    source = Path(source).expanduser().resolve()
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
    if source.is_file():
        paths, base = [source], source.parent
    elif source.is_dir():
        paths = sorted(p for p in (source.rglob('*') if recursive else source.iterdir())
                       if p.is_file() and p.suffix.lower() in extensions)
        base = source
    else:
        raise FileNotFoundError(source)
    if not paths or any(p.suffix.lower() not in extensions for p in paths):
        raise ValueError('Input must contain supported image files')
    names = [p.relative_to(base).with_suffix('.png') for p in paths]
    if len(set(names)) != len(names):
        raise ValueError('Input filenames collide after conversion to PNG')
    return list(zip(paths, names))


def load_model(rvm_root, checkpoint, device):
    import torch
    model_file = Path(rvm_root).expanduser().resolve() / 'model' / 'model.py'
    if not model_file.is_file():
        raise FileNotFoundError(f'--rvm-root must contain model/model.py: {model_file}')
    # Isolate the external package name from other projects exposing a "model" module.
    name = '_geoface_rvm'
    spec = importlib.util.spec_from_file_location(
        name, model_file, submodule_search_locations=[str(model_file.parent)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    model = module.MattingNetwork(variant='mobilenetv3', pretrained_backbone=False)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    return model.eval().to(device)


def matte_rgb(model, rgb, device):
    import numpy as np
    import torch
    src = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1)[None].float().to(device) / 255
    ratio = min(512 / max(src.shape[-2:]), 1.0)
    # Views and portraits are independent; do not carry video states between files.
    with torch.inference_mode():
        foreground, alpha, *_ = model(src, None, None, None, None, ratio)
    if not torch.isfinite(foreground).all() or not torch.isfinite(alpha).all():
        raise FloatingPointError('RVM returned non-finite foreground or alpha')
    foreground = foreground[0].permute(1, 2, 0).cpu().numpy()
    alpha = alpha[0, 0].cpu().numpy().clip(0, 1)
    composite = foreground * alpha[..., None] + (1 - alpha[..., None])
    return ((composite * 255).clip(0, 255).astype(np.uint8),
            (alpha * 255).astype(np.uint8), ratio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='One image or a directory of images')
    parser.add_argument('--output-dir', required=True, help='New output directory; inputs are never overwritten')
    parser.add_argument('--rvm-root', required=True, help='External RVM source directory containing model/model.py')
    parser.add_argument('--checkpoint', required=True, help='RVM MobileNetV3 state_dict (.pth)')
    parser.add_argument('--device', default='cuda', help='cuda, cuda:0, or cpu')
    parser.add_argument('--recursive', action='store_true', help='Preserve subdirectories while processing all images')
    args = parser.parse_args()
    import numpy as np
    import torch
    from PIL import Image

    source = Path(args.input).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    items = collect_images(source, args.recursive)
    if output == source or output in source.parents or (source.is_dir() and source in output.parents):
        parser.error('Keep the output directory separate from the input tree')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error('--output-dir must be empty; choose a new directory for another run')
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu or a CUDA environment')
    model = load_model(args.rvm_root, checkpoint, device)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for path, name in items:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert('RGB'))
        composite, alpha, ratio = matte_rgb(model, rgb, device)
        image_path, mask_path = output / 'images' / name, output / 'alpha' / name
        image_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(composite).save(image_path)
        Image.fromarray(alpha).save(mask_path)
        records.append({'input': str(path), 'image': str(image_path.relative_to(output)),
                        'alpha': str(mask_path.relative_to(output)),
                        'image_size': [rgb.shape[1], rgb.shape[0]], 'downsample_ratio': ratio})
        print(image_path)
    report = {'model': 'RVM MobileNetV3', 'rvm_root': str(Path(args.rvm_root).expanduser().resolve()),
              'checkpoint': str(checkpoint), 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'background': 'white', 'recurrent_state': 'reset_per_image', 'samples': records}
    (output / 'matting.json').write_text(json.dumps(report, indent=2))
    print(f'Saved {len(records)} image(s) and alpha masks to {output}')


if __name__ == '__main__':
    main()
