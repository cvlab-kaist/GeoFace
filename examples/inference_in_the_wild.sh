#!/usr/bin/env bash
# Run from any directory. Inputs must follow docs/in_the_wild.md.
set -euo pipefail

if [[ $# -lt 5 ]]; then
  cat >&2 <<'USAGE'
Usage: bash examples/inference_in_the_wild.sh IMAGE CAMERAS_JSON CHECKPOINT OUTPUT TARGET_VIEW [TARGET_VIEW ...]
Environment:
  REFERENCE_VIEW  Reference camera key (default: reference)
  CONFIG         Config path (default: configs/geoface.yaml)
  GEOMETRY_VAE   Exported geometry AutoencoderKL directory (optional)
  STEPS          Denoising steps (default: 50)
  GUIDANCE       Guidance scale (default: 2.0)
  SEED           Random seed (default: 123)
Without GEOMETRY_VAE, saves RGB and geometry latent only, not decoded XYZ.
Paths supplied by the caller are resolved from the caller's working directory.
USAGE
  exit 2
fi

# Resolve caller-relative paths before changing to the repository root.
image=$(realpath -- "$1")
cameras=$(realpath -- "$2")
checkpoint=$(realpath -- "$3")
output=$(realpath -m -- "$4")
shift 4
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
config=${CONFIG:-"$repo_root/configs/geoface.yaml"}
config=$(realpath -- "$config")
geometry_args=(--latents-only)
if [[ -n ${GEOMETRY_VAE:-} ]]; then
  geometry_args=(--geometry-vae "$(realpath -- "$GEOMETRY_VAE")")
fi
cd -- "$repo_root"
python inference.py \
  --config "$config" \
  --checkpoint "$checkpoint" \
  --reference-image "$image" \
  --reference-view "${REFERENCE_VIEW:-reference}" \
  --cameras "$cameras" \
  --target-views "$@" \
  --steps "${STEPS:-50}" \
  --guidance "${GUIDANCE:-2.0}" \
  --seed "${SEED:-123}" \
  "${geometry_args[@]}" \
  --output "$output"
