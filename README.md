
<p align="center">
  <h1 align="center">GeoFace: Consistent Multi-View Face Generation with Geometry-Constrained Diffusion</h1>
  <p align="center">
    <a href="#">Yeji&nbsp;Choi<sup>1</sup></a> ·
    <a href="#">Jinhyeok&nbsp;Choi<sup>1</sup></a> ·
    <a href="#">Jaewon&nbsp;Min<sup>1</sup></a> ·
    <a href="#">Minkyung&nbsp;Kwon<sup>1</sup></a> ·
    <a href="#">Jin&nbsp;Hyeon&nbsp;Kim<sup>1</sup></a> ·
    <a href="https://cvlab.kaist.ac.kr/">Seungryong&nbsp;Kim<sup>1&dagger;</sup></a>
  </p>
  <p align="center">
    <sup>1</sup> KAIST&nbsp;AI
  </p>
  <p align="center" style="font-size: 0.9em; color: gray;">
    <sup>&dagger;</sup> Corresponding&nbsp;author.
  </p>
  <h3 align="center">
    <a href="#">Paper</a> |
    <a href="https://cvlab-kaist.github.io/GeoFace/">Project Page</a>
  </h3>
  <p align="center"><b>Research code and reproducible execution examples.</b></p>
</p>


# GeoFace

Official implementation of **GeoFace: Consistent Multi-View Face Generation with Geometry-Constrained Diffusion**.

The project website is maintained on the `gh_pages` branch. This branch contains the code for multiview reconstruction, delta UV data loading, training and inference. Model weights and FLAME assets are installed separately.

## Installation

Use Python 3.10 and a CUDA-compatible PyTorch installation. Clone the external projects into the following directories **from the GeoFace repository root**:

```bash
mkdir -p external
git clone https://github.com/ewrfcas/MVGenMaster.git external/MVGenMaster
git -C external/MVGenMaster checkout 23ea32ee161c13bed3bca5127de6f5cb001489f5
git clone https://github.com/cvlab-kaist/CAMEO.git external/CAMEO
git -C external/CAMEO checkout 2d12e22c6be1ec7b34a26625c7f2414a16fe7cfb
git clone https://github.com/grignarder/vggtface.git external/VGGTFace
git -C external/VGGTFace checkout 1faabe8c6f3681ba776c3db830e5a3710a990d42
python scripts/setup_external.py
pip install -r requirements.txt
python scripts/setup_external.py --check
python -m unittest discover -s tests -v
```

External source trees stay in the ignored `external/` directory and are not included in this repository. `setup_external.py` checks the pinned revisions and applies the GeoFace patches in `patches/`; it can be rerun safely on already-patched clones. The patches add attention caching, UV stream support and reconstruction compatibility. The `my_diffusers` package is loaded from the patched MVGenMaster clone, alongside the upstream `diffusers` installation.

Run commands from this repository root. See [external dependencies](docs/dependencies.md) for directory layout and optional preprocessing dependencies. Reconstruction can use a separate environment; see [preprocessing](docs/preprocessing.md).

## Assets and checkpoints

Obtain the Stable Diffusion 2.1 base model under its original terms and place its diffusers-format directory at `weights/stable-diffusion-2-1-base/`. Obtain the licensed FLAME-derived template assets separately. Place the matching, canonical, face-only float32 XYZ template at `assets/flame/flame_template_face_uv_position_map_512.npy`. Do not substitute a UV color visualization for this array.

The GeoFace diffusion weights and the separately trained geometry VAE are available from [cyjcyj91/GeoFace on Hugging Face](https://huggingface.co/cyjcyj91/GeoFace). Download them from this repository root:

```bash
hf download cyjcyj91/GeoFace --local-dir weights
```

This installs `weights/geoface-checkpoint-50000/` and `weights/geometry-vae/`. The Stable Diffusion base model and FLAME assets must still be obtained separately. A standard RGB VAE cannot replace the geometry decoder for producing XYZ values. See [model packaging and checkpoint export](docs/weights.md), and prepare the licensed [mesh topology](docs/mesh.md) before full geometry inference.

## 1. Multiview images → UV position maps

For background removal, use [`python -m preprocessing.matting`](docs/matting.md) first. It supports one image or a directory and writes white-background RGBs and alpha masks while preserving the originals.

Use synchronized views of the same subject and expression. The intended reconstruction inputs use all available views (27 for RenderMe and 16 for NeRSemble); training subsequently selects a reference and six targets.

```bash
python preprocess.py \
  --images-dir data/raw/sample001 \
  --output-dir data/processed/sample001 \
  --reference C25_f010 \
  --assets-dir assets/flame \
  --pixel3dmm-src external/pixel3dmm/src \
  --uv-checkpoint /path/to/pixel3dmm_uv.ckpt \
  --vggt-checkpoint /path/to/vggt_weights.pt

python scripts/build_manifest.py \
  --samples data/processed/sample001/sample.json \
  --output data/train.jsonl
```

`--reference` is the exact input image stem, without an extension. The output directory must be empty. Reconstruction writes cropped images, optimized cameras transformed into canonical mesh coordinates, the absolute UV position map, and a sample manifest. See [data format](docs/data.md) for the shared contract.

## 2. Data loading and training

Edit `configs/geoface.yaml`. Paths in that file are relative to the YAML file. The loader computes `delta_uv_position_map = absolute_uv_position_map - template` directly in floating-point XYZ coordinates, without RGB normalization, clipping, or masking the residual background.

```bash
python train.py --config configs/geoface.yaml --validate-data
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/geoface.yaml
# Multi-GPU training:
accelerate launch --num_processes 2 train.py --config configs/geoface.yaml
# Resume an optimizer/model checkpoint:
python train.py --config configs/geoface.yaml --resume outputs/geoface/checkpoint-2000
```

The default sample contains one reference RGB, six target RGBs and one geometry stream. RGB and geometry denoising losses are combined with bidirectional UV/RGB attention alignment at L10. Checkpoints contain `unet.pt`, `training_state/`, `config.yaml` and `state.json`. `--init-checkpoint` initializes only weights; `--resume` restores model, optimizer, scheduler and RNG state. Resume does not restore the exact minibatch position within an epoch.

## 3. Inference

Supply a reference image and desired reference/target cameras in the same canonical coordinate system as training:

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --config configs/geoface.yaml \
  --checkpoint weights/geoface-checkpoint-50000 \
  --reference-image data/processed/sample001/images/C25_f010.png \
  --reference-view C25_f010 \
  --cameras data/processed/sample001/cameras.json \
  --target-views C13_f010 C16_f010 C19_f010 C22_f010 C28_f010 C31_f010 \
  --geometry-vae weights/geometry-vae \
  --output outputs/example
```

The geometry VAE must be an exported diffusers `AutoencoderKL` containing the trained geometry decoder. Its raw decoded delta XYZ is added to the template. Output files include RGB PNGs, `geometry_latent.npy`, `delta_uv_position_map.npy`, `uv_position_map.npy`, `face.ply` and generation settings. Use `--latents-only` instead of `--geometry-vae` to generate RGBs and save the geometry latent without claiming a decoded UV map.

## In-the-wild inference

For a single real face photograph, see the [input preparation and inference example](docs/in_the_wild.md) and [`examples/inference_in_the_wild.sh`](examples/inference_in_the_wild.sh). The example accepts a prepared face image and explicit cameras; automatic raw-photo pose estimation is not included. No GT UV map is needed at inference.

## Implementation and release notes

- [UV-to-mesh export](docs/mesh.md)
- [Model weights and template assets](docs/weights.md)
- [Data and coordinate conventions](docs/data.md)
- [Reconstruction dependencies and pipeline](docs/preprocessing.md)
- [Validation and differences from research scripts](docs/validation.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

The website branch remains unchanged. Training data, checkpoints, FLAME assets and local outputs are excluded by `.gitignore`.
