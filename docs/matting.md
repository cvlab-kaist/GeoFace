# Portrait matting

`preprocessing/matting.py` adapts the RVM MobileNetV3 processing used by the research `run_matting_wild.py`. It predicts foreground RGB and soft alpha, then composites the foreground over white. Each image starts with empty recurrent state, so unrelated subjects and camera views do not share video history.

## Dependencies

Use the diffusion environment (`requirements.txt`: PyTorch, torchvision, NumPy and Pillow). Matting alone does not need Open3D, pycolmap, FLAME or the geometry decoder. Obtain the Robust Video Matting (RVM) source and its **MobileNetV3** checkpoint under their upstream terms. `--rvm-root` is the directory containing `model/model.py`; `--checkpoint` is the corresponding `rvm_mobilenetv3.pth` state dictionary. These external sources and weights are not bundled, and the command does not download them automatically.

Clone instructions and the recommended `external/RobustVideoMatting` directory are listed in [external dependencies](dependencies.md).

## One image or a folder

Run from the GeoFace repository root:

```bash
CUDA_VISIBLE_DEVICES=0 python -m preprocessing.matting \
  --input data/wild/cropped/reference.png \
  --output-dir data/wild/matted \
  --rvm-root external/RobustVideoMatting \
  --checkpoint weights/rvm/rvm_mobilenetv3.pth
```

`--input` also accepts a directory of images. Add `--recursive` to preserve its subdirectory structure. Use `--device cpu` for CPU execution. The output directory must be empty and separate from the input tree. Duplicate filenames that would map to the same PNG are rejected before inference.

```text
 data/wild/matted/
 ├── images/reference.png   # RGB foreground composited over white
 ├── alpha/reference.png    # 8-bit soft alpha: 0 background, 255 foreground
 └── matting.json           # source paths, image sizes, model and checkpoint hash
```

Images and masks retain the input dimensions. The internal downsampling ratio is `min(512 / max(height, width), 1)`, matching the research script. Output PNGs avoid JPEG recompression. Source images are never overwritten. A failed run can leave partial outputs; inspect its error and use a new output directory to retry.

## In-the-wild inference

Apply matting to the prepared face crop, then pass the composite to the inference example:

```bash
CUDA_VISIBLE_DEVICES=0 bash examples/inference_in_the_wild.sh \
  data/wild/matted/images/reference.png \
  data/wild/person001/cameras.json \
  weights/geoface/checkpoint-50000 \
  outputs/wild/person001 \
  yaw_m60 yaw_m40 yaw_m20 yaw_p20 yaw_p40 yaw_p60
```

Matting changes colors and opacity, not image coordinates. A camera calibrated for the input crop remains valid for the same-size composite. Face detection, cropping, EXIF orientation handling and camera estimation must be completed separately; this command does not do them. The alpha mask is a person/portrait foreground mask, not an inner-face correspondence mask. Inference reads the composite RGB and does not require the alpha file.

## Multiview preprocessing or training

To prepare a folder of multiview images, use that folder as `--input`. Pass the resulting `images/` directory to `preprocess.py --images-dir` when reconstruction should use the matted views. Alternatively, matte existing calibrated crops and point their training-manifest image paths to the new composites while retaining their cameras and UV map. Camera and manifest files are not copied or edited automatically; preserve the original view names (the image extension becomes `.png`). Matting is an explicit preprocessing step and is not silently run by `preprocess.py` or `inference.py`.
