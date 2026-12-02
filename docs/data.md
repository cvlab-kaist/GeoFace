# Data contract

Each JSONL record describes one synchronized multiview sample:

```json
{"id":"sample001","root":"processed/sample001","reference":"C25_f010","cameras":"cameras.json","uv_position_map":"uv_position_map.npy","views":[{"name":"C25_f010","image":"images/C25_f010.png"},{"name":"C13_f010","image":"images/C13_f010.png"}]}
```

The two-view illustration requires `num_targets: 1`; the default requires at least seven distinct views. `root` is relative to the manifest, and paths within a record are relative to `root`. A single-record JSON file is also accepted. Build train/validation splits by subject before creating manifests; the manifest tool does not split data automatically.

Camera JSON declares `coordinate_system: canonical_mesh`, `extrinsic_convention: world_to_camera`, and `image_size: [width,height]`. Its `cameras` dictionary maps each view name to `K` (3×3), `RT` (4×4), and optionally `D` (zero distortion). Pixel projection is `p ~ K (R X + t)` for the canonical mesh point X. Images must already be undistorted. Per-camera `image_size` overrides the global value. Resize scales rows of K; crops must already have their principal-point correction included. The loader rejects an image/calibration size mismatch.

The absolute UV and template arrays are finite float32 H×W×3 `.npy` arrays storing canonical XYZ, not colors, at 512×512 by default. They must share UV layout, axis orientation, coordinate frame, and scale. Absolute maps use zero for background. The residual is the exact subtraction of the template everywhere, including background; it is not normalized to [-1,1]. Only RGB images are normalized to [-1,1].

The loader returns reference-first RGBs, selected targets, scaled intrinsics, absolute world-to-camera transforms for alignment, camera-to-world transforms for conditioning, and both absolute/residual UV arrays. Alignment targets use the absolute UV map; VAE encoding uses the residual.

For a global similarity `X' = s A X + b`, export camera parameters as `R' = R A^T`, `t' = s t - R' b`. This preserves pinhole projection after canonicalizing the mesh. Do not use cameras expressed in the untransformed reconstruction frame with canonical XYZ.

Legacy VGGTFace output can be converted using `scripts/export_ba_cameras.py --sample PATH --output PATH/cameras.json`. It uses optimized `cameras.npz` and recovers the global similarity from the paired `cameras_ba.npz`/`cameras_all.npz`. It rejects inconsistent transforms; filenames alone do not establish compatible coordinates.
