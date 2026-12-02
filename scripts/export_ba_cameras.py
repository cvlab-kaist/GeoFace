"""Convert a legacy VGGTFace sample to the explicit canonical BA camera schema."""
import argparse, json
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--sample', required=True)
p.add_argument('--output', required=True)
a = p.parse_args()
root = Path(a.sample)
source = np.load(root / 'cameras.npz', allow_pickle=False)
if 'coordinate_system' in source and str(source['coordinate_system']) == 'canonical_mesh':
    ext = source['extrinsic']
    scale = 1.0
    rotation = np.eye(3)
    translation = np.zeros(3)
else:
    old = np.load(root / 'cameras_ba.npz')
    new = np.load(root / 'cameras_all.npz')
    assert np.array_equal(old['filenames'], new['filenames'])
    A, C = (old['extrinsic'], new['extrinsic'])
    rotation = C[0, :, :3].T @ A[0, :, :3]
    if not np.allclose(A[:, :, :3] @ rotation.T, C[:, :, :3], atol=1e-05):
        raise ValueError('No common rotation')
    mat = np.concatenate([A[:, :, 3:4], -C[:, :, :3]], 2).reshape(-1, 4)
    rhs = C[:, :, 3].reshape(-1)
    x = np.linalg.lstsq(mat, rhs, rcond=None)[0]
    scale = x[0]
    translation = x[1:]
    if scale <= 0 or np.max(np.abs(mat @ x - rhs)) > 1e-05:
        raise ValueError('Invalid BA-to-mesh similarity')
    ext = source['extrinsic'].copy()
    ext[:, :, :3] = source['extrinsic'][:, :, :3] @ rotation.T
    ext[:, :, 3] = scale * source['extrinsic'][:, :, 3] - ext[:, :, :3] @ translation
cameras = {}
for n, rt, k in zip(source['filenames'], ext, source['intrinsic']):
    m = np.eye(4)
    m[:3] = rt
    cameras[Path(str(n)).stem] = {'K': k.tolist(), 'RT': m.tolist(), 'D': [0] * 5}
out = Path(a.output)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({'coordinate_system': 'canonical_mesh', 'extrinsic_convention': 'world_to_camera', 'image_size': [512, 512], 'source': 'optimized_BA', 'cameras': cameras}, indent=2))
print(out)
