"""Export a full VAE state_dict from an Accelerate training checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', required=True, help='Base diffusion model directory, containing vae/')
    parser.add_argument('--state-dict', required=True, help='VAE model.safetensors, not discriminator model_1.safetensors')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    from diffusers import AutoencoderKL
    from safetensors.torch import load_file
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Output must be empty')
    model = AutoencoderKL.from_pretrained(args.base_model, subfolder='vae')
    state = Path(args.state_dict).resolve()
    model.load_state_dict(load_file(str(state)), strict=True)
    model.save_pretrained(output, safe_serialization=True)
    (output/'export.json').write_text(json.dumps({
        'source': str(state), 'sha256': hashlib.sha256(state.read_bytes()).hexdigest(),
        'format': 'diffusers.AutoencoderKL', 'strict_load': True}, indent=2))
    print(output)


if __name__ == '__main__':
    main()
