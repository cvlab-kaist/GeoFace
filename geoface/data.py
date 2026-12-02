"""Sequence-level data contract shared by preprocessing, training and inference."""
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

def resolve_path(root, value):
    p = Path(value).expanduser()
    return p if p.is_absolute() else Path(root) / p

def load_records(path):
    path = Path(path).resolve()
    if path.suffix == '.jsonl':
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        obj = json.loads(path.read_text())
        records = obj if isinstance(obj, list) else [obj]
    if not records:
        raise ValueError('Empty dataset manifest')
    return (records, path.parent)

def load_cameras(path):
    obj = json.loads(Path(path).read_text())
    if obj.get('coordinate_system') != 'canonical_mesh' or obj.get('extrinsic_convention') != 'world_to_camera':
        raise ValueError('Camera JSON must declare canonical_mesh coordinates and world_to_camera extrinsics')
    cameras = obj['cameras']
    for name, cam in cameras.items():
        k, rt = (np.asarray(cam['K']), np.asarray(cam['RT']))
        if k.shape != (3, 3) or rt.shape != (4, 4) or (not np.isfinite(k).all()) or (not np.isfinite(rt).all()):
            raise ValueError(f'Invalid camera {name}')
        if not np.allclose(rt[3], [0, 0, 0, 1]) or np.linalg.det(rt[:3, :3]) <= 0:
            raise ValueError(f'Invalid camera transform {name}')
        if np.any(np.asarray(cam.get('D', [0] * 5)) != 0):
            raise ValueError('Undistort images/cameras before use; this pipeline expects pinhole cameras')
    return obj

class GeoFaceDataset(Dataset):
    """One item is one reference, targets, and one absolute/residual UV pair.

    Image resizing scales K; absolute w2c is never view-normalized for GT.
    Template subtraction has no clipping, scaling or background masking.
    """

    def __init__(self, manifest, template, num_targets=6, image_size=512, random_targets=True):
        self.records, self.root = load_records(manifest)
        self.num_targets = int(num_targets)
        self.image_size = int(image_size)
        self.random_targets = random_targets
        arr = np.load(template, allow_pickle=False)
        if arr.shape != (image_size, image_size, 3) or not np.isfinite(arr).all():
            raise ValueError('Template must be finite HWC XYZ at the configured image resolution')
        self.template = torch.from_numpy(arr.astype(np.float32)).permute(2, 0, 1).contiguous()
        self.samples = []
        for rec in self.records:
            root = resolve_path(self.root, rec.get('root', '.'))
            cameras = load_cameras(resolve_path(root, rec['cameras']))
            views = rec['views']
            names = [v['name'] for v in views]
            if len(set(names)) != len(names) or rec['reference'] not in names:
                raise ValueError(f"Invalid view/reference list: {rec.get('id')}")
            if len(views) < num_targets + 1:
                raise ValueError(f"Not enough distinct views: {rec.get('id')}")
            for view in views:
                if view['name'] not in cameras['cameras']:
                    raise ValueError(f"Missing camera {view['name']}")
                if not resolve_path(root, view['image']).is_file():
                    raise FileNotFoundError(resolve_path(root, view['image']))
            if not resolve_path(root, rec['uv_position_map']).is_file():
                raise FileNotFoundError(resolve_path(root, rec['uv_position_map']))
            self.samples.append((rec, root, cameras))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        rec, root, cal = self.samples[index]
        ref = next((v for v in rec['views'] if v['name'] == rec['reference']))
        candidates = [v for v in rec['views'] if v['name'] != rec['reference']]
        targets = random.sample(candidates, self.num_targets) if self.random_targets else candidates[:self.num_targets]
        views = [ref] + targets
        images, intrinsics, extrinsics = ([], [], [])
        for view in views:
            image = Image.open(resolve_path(root, view['image'])).convert('RGB')
            cam = cal['cameras'][view['name']]
            if list(image.size) != list(cam.get('image_size', cal.get('image_size', image.size))):
                raise ValueError('Image size does not match calibrated image_size; update K after crop/resize')
            k = np.array(cam['K'], dtype=np.float32)
            k[0] *= self.image_size / image.width
            k[1] *= self.image_size / image.height
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            images.append(torch.from_numpy(np.array(image).copy()).permute(2, 0, 1).float() / 127.5 - 1)
            intrinsics.append(torch.from_numpy(k))
            extrinsics.append(torch.tensor(cam['RT'], dtype=torch.float32))
        uv = np.load(resolve_path(root, rec['uv_position_map']), allow_pickle=False)
        if uv.shape != (self.image_size, self.image_size, 3) or not np.isfinite(uv).all():
            raise ValueError('UV map and template must have the same finite HWC XYZ shape')
        absolute = torch.from_numpy(uv.astype(np.float32)).permute(2, 0, 1).contiguous()
        w2c = torch.stack(extrinsics)
        return dict(image=torch.stack(images), intrinsic=torch.stack(intrinsics), abs_w2c=w2c, extrinsic=torch.linalg.inv(w2c), uv_position_map=absolute, delta_uv_position_map=absolute - self.template, sequence_name=rec['id'])
