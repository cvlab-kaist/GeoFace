# In-the-wild single-image inference

GeoFace can condition generation on one real face photograph. No ground-truth UV map or target-view photographs are required at inference. The public entry point currently consumes a **prepared reference image and explicit reference/target cameras**. It does not detect faces, estimate pose, or calibrate a raw photograph automatically. Background removal is available as an explicit [RVM matting preprocessing step](matting.md).

## Prepare the input

Use `python -m preprocessing.matting` on the prepared crop to produce a white-background RGB image and alpha mask. Follow the [matting example](matting.md), then use its `images/reference.png` as the inference input.

Use a single face crop with framing and background treatment consistent with the checkpoint's training images. Keep the same expression throughout preprocessing. Save an RGB image, normally 512×512, and the corresponding camera JSON:

```text
 data/wild/person001/
 ├── reference.png
 └── cameras.json
```

The camera file follows [the shared data format](data.md): `coordinate_system` is `canonical_mesh`, `extrinsic_convention` is `world_to_camera`, and `image_size` describes the prepared image. Its `cameras` dictionary must contain `reference` and each requested target camera. Each entry supplies a 3×3 `K`, a 4×4 world-to-camera `RT`, and zero distortion. Choose target poses in the same canonical frame and scale as the reference and the checkpoint's geometry template.

The reference camera must describe the **cropped image**, not the original photograph. If a calibrated image is cropped to `[x0,y0,x1,y1]` and resized to width W and height H, update its intrinsics as:

```python
import numpy as np

sx, sy = W / (x1 - x0), H / (y1 - y0)
image_transform = np.array([[sx, 0, -sx*x0],
                            [0, sy, -sy*y0],
                            [0, 0, 1]])
K_prepared = image_transform @ K_original
```

This formula assumes an undistorted image and crop/resize only. It does not estimate an unknown camera. Camera estimation or a deliberately chosen camera prior is a separate preprocessing step. Arbitrary identity extrinsics or a calibration file from another person's crop do not establish alignment with the reference.

## Run the example

From the repository root, activate the diffusion environment and provide a GeoFace checkpoint. The following names illustrate a camera file containing one reference and six target views; replace them with keys that actually exist in your JSON. The example does not create these poses.

```bash
CUDA_VISIBLE_DEVICES=0 bash examples/inference_in_the_wild.sh \
  data/wild/person001/reference.png \
  data/wild/person001/cameras.json \
  weights/geoface-checkpoint-50000 \
  outputs/wild/person001 \
  yaw_m60 yaw_m40 yaw_m20 yaw_p20 yaw_p40 yaw_p60
```

This invokes `inference.py` with one reference, the specified targets, 50 denoising steps, guidance 2.0 and seed 123. The camera key defaults to `reference`. For another key, use `REFERENCE_VIEW=C01_f000`. `CONFIG`, `STEPS`, `GUIDANCE` and `SEED` can also be set through the environment. All caller-supplied relative paths are resolved from the directory where you run the example.

Without a geometry decoder, this command deliberately selects `--latents-only`. It saves a PNG for each requested RGB view, a reconstructed reference PNG, `geometry_latent.npy` and `generation.json`. The reference PNG is a VAE reconstruction, not a new target view. This mode does **not** produce a decoded UV position map.

To decode geometry as well:

```bash
CUDA_VISIBLE_DEVICES=0 \
GEOMETRY_VAE=weights/geometry-vae \
REFERENCE_VIEW=reference \
bash examples/inference_in_the_wild.sh \
  data/wild/person001/reference.png \
  data/wild/person001/cameras.json \
  weights/geoface-checkpoint-50000 \
  outputs/wild/person001_with_geometry \
  yaw_m60 yaw_m40 yaw_m20 yaw_p20 yaw_p40 yaw_p60
```

`GEOMETRY_VAE` must contain the exported, trained geometry `AutoencoderKL`; the config must point to its matching canonical XYZ template. Prepare the matching [mesh topology](mesh.md) and configure `mesh_topology_path` first. This additionally saves `delta_uv_position_map.npy`, `uv_position_map.npy` and `face.ply`, with absolute XYZ computed as `decoded_delta + template`. Do not replace the geometry decoder with the standard RGB decoder. Weights, sample portraits and licensed template assets are not bundled in this example.

## Relation to the research wild pipeline

The research `run_wild_reface.sh` runs `preprocess_wild.py`, `run_matting_wild.py`, `add_target_poses.py`, and then `inference_cat3d_batch_wild.py`. The inspected crop code uses FaceBoxesV2, a bbox scale of 1.42 and a 512×512 output. Its assumed intrinsics are fx=1195.5, fy=1188.2, cx=cy=256. Camera positions are assigned using a spherical prior; this route does **not** recover the true reference pose from the photograph. Target poses are then generated relative to the chosen camera arrangement.

A separate research `run_batch_single.py` path estimates VGGT geometry/cameras and transforms them into a FLAME canonical frame. These are different preparation routes. RVM matting has been ported into `preprocessing/matting.py`; the complete face-detection/crop and camera-estimation routes have not yet been ported into this release tree.

In particular, the old synthetic pose helper describes a camera z axis pointing outward, while the release geometry projection convention uses positive camera-space depth. Do not make a legacy file appear compatible simply by adding `coordinate_system: canonical_mesh`. Verify the coordinate conversion, crop calibration and reference projection before using those cameras in this entry point.

## Validation status

The example shell script was also run for 50 denoising steps on two prepared wild samples (Any3DAvatar `in4` and Reface `006`) using Ours 50K, guidance 2.0 and seed 123. Each input produced six 512×512 RGB target images and a finite 4×64×64 geometry latent. Reference cameras were checked against saved canonical cameras and mesh projections. The old outward-axis target cameras were replaced by rotations about the reference camera's vertical axis around the canonical origin, preserving the reference orientation convention; all mesh vertices had positive camera-space depth.

Visual inspection showed broadly retained facial appearance, hair and expression, with left/right view changes. The requested +40° and +60° views showed limited separation, so these tests do not establish exact pose control. The labels denote requested camera rotations, not measured output head poses. No quantitative identity/pose metric or large-scale wild benchmark was run. Full RGB/UV/mesh inference with an exported geometry VAE is now tested as described in [validation](validation.md); the automatic raw-photo crop/camera preparation chain is still not integrated. Test portraits/results are kept locally and are not bundled for redistribution. See [validation details](validation.md).
