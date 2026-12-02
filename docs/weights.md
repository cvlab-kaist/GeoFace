# Model and template assets

Source code and large weights are distributed separately. Install model files under `weights/` and user-obtained FLAME assets under `assets/flame/`; both are ignored by Git. The base model and all external assets retain their respective terms. Do not put training data, optimizer states or template files into the source release.

## Layout

```text
weights/
  stable-diffusion-2-1-base/   # original diffusers-format base model
  geoface-checkpoint-50000/
    unet.safetensors
    manifest.json
  geometry-vae/
    config.json
    diffusion_pytorch_model.safetensors
assets/flame/
  flame_template_face_uv_position_map_512.npy
  face_topology.npz
```

Diffusion weights include the trained UV ray token. `manifest.json` records their SHA-256 and format. Use this directory as `--checkpoint` and the full geometry VAE directory as `--geometry-vae`. Obtain the base model and licensed template from their original providers; the GeoFace weight package does not include either.

## Download pretrained weights

The pretrained Ours 50K diffusion model and geometry VAE are hosted at [cyjcyj91/GeoFace](https://huggingface.co/cyjcyj91/GeoFace). From the GeoFace repository root:

```bash
hf download cyjcyj91/GeoFace --local-dir weights
```

Use a recent Hugging Face CLI (`hf`). If the inference environment has an older `huggingface_hub` package, run the download in a separate CLI environment to preserve the pinned inference dependencies. The downloaded files can be used from any environment.

The repository includes `checksums.json` with SHA-256 hashes. This download provides the two GeoFace model directories shown above; it does not include the Stable Diffusion base model or FLAME assets. For custom training checkpoints, use the export commands below.

## Export existing research checkpoints

```bash
python scripts/export_release_checkpoint.py \
  --config configs/geoface.yaml \
  --checkpoint /path/to/trusted/research/checkpoint-50000 \
  --output weights/geoface-checkpoint-50000

python scripts/export_geometry_vae.py \
  --base-model weights/stable-diffusion-2-1-base \
  --state-dict /path/to/geometry-training/checkpoint-10000/model.safetensors \
  --output weights/geometry-vae
```

The diffusion export accepts trusted historical DeepSpeed checkpoints and emits only tensor weights. Historical pickle inputs must be trusted. The geometry export strictly loads the full VAE state from `model.safetensors`; `model_1.safetensors` in the inspected training run is the discriminator and must not be used. The geometry training freezes the encoder and trains the decoder and post-quantization convolution. The exported full VAE retains the original configuration and scaling factor.

The tested decoder is the 10K checkpoint from the delta-UV, 5,282-vertex, decoder-only training run. Its output is unnormalized delta XYZ. Add the matching template array without clipping to RGB range. This decoder compatibility was exercised on the Ours 50K diffusion model; compatibility with arbitrary other experiments is not implied.

## Build and install a local model package

```bash
python scripts/package_weights.py \
  --unet weights/geoface-checkpoint-50000 \
  --geometry-vae weights/geometry-vae \
  --output release_assets/geoface-ours50k-geometry10k.tar

# After receiving an authorized copy, extract into your weights directory:
mkdir -p weights
tar -xf geoface-ours50k-geometry10k.tar -C weights
```

A sidecar JSON records the archive SHA-256 and exact included files. The package contains diffusion and geometry VAE weights only; FLAME assets, training images and optimizer states are excluded. Model weights retain the terms of their underlying models; see [third-party notices](../THIRD_PARTY_NOTICES.md).
