"""Generate target RGB views and a UV position map from one reference image."""
import argparse

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/geoface.yaml')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--reference-image', required=True)
    p.add_argument('--reference-view', required=True)
    p.add_argument('--cameras', required=True, help='Canonical pinhole camera JSON, including reference and targets')
    p.add_argument('--target-views', nargs='+', required=True)
    p.add_argument('--geometry-vae', help='Exported diffusers AutoencoderKL with trained geometry decoder')
    p.add_argument('--latents-only', action='store_true', help='Skip geometry decoding if a geometry VAE is unavailable')
    p.add_argument('--mesh-topology', help='Matching face topology .npz (defaults to config)')
    p.add_argument('--skip-mesh', action='store_true', help='Decode UV only, without mesh export')
    p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--guidance', type=float, default=2.0)
    p.add_argument('--seed', type=int, default=123)
    args = p.parse_args()
    import json
    from pathlib import Path
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import AutoencoderKL
    from geoface.dependencies import require_external
    require_external("MVGenMaster")
    from geoface.data import load_cameras
    from geoface.model import load_config, make_unet
    from src.modules.schedulers import get_diffusion_scheduler
    from my_diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_multiview import StableDiffusionMultiViewPipeline
    if not args.geometry_vae and (not args.latents_only):
        p.error('--geometry-vae is required to decode XYZ; or use --latents-only')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    cfg = load_config(args.config)
    names = [args.reference_view] + args.target_views
    cfg.nframe = len(names)
    topology = args.mesh_topology or cfg.get('mesh_topology_path')
    if args.geometry_vae and not args.skip_mesh:
        if not topology or not Path(topology).is_file():
            p.error('Provide --mesh-topology or mesh_topology_path, or explicitly --skip-mesh')
        from geoface.mesh import load_topology
        load_topology(topology)
    mesh_info = None
    if len(set(names)) != len(names):
        raise ValueError('Reference and target view names must be distinct')
    cal = load_cameras(args.cameras)
    size = cfg.image_size
    ks = []
    rts = []
    for name in names:
        cam = cal['cameras'][name]
        cw, ch = cam.get('image_size', cal.get('image_size', [size, size]))
        k = np.array(cam['K'], np.float32)
        k[0] *= size / cw
        k[1] *= size / ch
        ks.append(k)
        rts.append(cam['RT'])
    ref = Image.open(args.reference_image).convert('RGB')
    expected = cal['cameras'][names[0]].get('image_size', cal.get('image_size'))
    if expected and list(ref.size) != expected:
        raise ValueError('Reference image does not match camera image_size')
    ref = np.array(ref.resize((size, size), Image.Resampling.BILINEAR))
    images = torch.zeros(len(names), 3, size, size, device='cuda')
    images[0] = torch.from_numpy(ref.copy()).permute(2, 0, 1).to('cuda') / 127.5 - 1
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    vae = AutoencoderKL.from_pretrained(cfg.pretrained_model_name_or_path, subfolder='vae').to('cuda', dtype=dtype).eval()
    unet = make_unet(cfg, args.checkpoint).to('cuda', dtype=dtype).eval()
    pipe = StableDiffusionMultiViewPipeline.from_pretrained(cfg.pretrained_model_name_or_path, vae=vae, unet=unet, scheduler=get_diffusion_scheduler(cfg, 'DDIM'), safety_checker=None, torch_dtype=dtype).to('cuda')
    gen = torch.Generator(device='cuda').manual_seed(args.seed)
    with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
        latents = pipe(images=images, nframe=len(names), cond_num=1, height=size, width=size, intrinsics=torch.tensor(np.array(ks), device='cuda'), extrinsics=torch.linalg.inv(torch.tensor(np.array(rts), device='cuda', dtype=torch.float32)), num_inference_steps=args.steps, guidance_scale=args.guidance, output_type='latent', config=cfg, tag=['renderme360'] * len(names), sequence_name=['inference'] * len(names), depth=None, vae=vae, generator=gen).images
        rgb = []
        for z in latents[:-1].split(4):
            rgb.append(vae.decode(z / vae.config.scaling_factor).sample.float())
        rgb = torch.cat(rgb).div(2).add(0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for name, image in zip(names, rgb):
        Image.fromarray(np.uint8(image * 255)).save(out / (name + '.png'))
    np.save(out / 'geometry_latent.npy', latents[-1].float().cpu().numpy())
    if args.geometry_vae:
        geometry_vae = AutoencoderKL.from_pretrained(args.geometry_vae).to('cuda', dtype=dtype).eval()
        with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
            delta = geometry_vae.decode(latents[-1:] / vae.config.scaling_factor).sample[0].float().cpu().permute(1, 2, 0).numpy()
        template = np.load(cfg.template_path, allow_pickle=False)
        if template.shape != delta.shape:
            raise ValueError('Geometry template shape mismatch')
        np.save(out / 'delta_uv_position_map.npy', delta)
        absolute = delta + template
        if not np.isfinite(absolute).all():
            raise FloatingPointError('Decoded geometry contains non-finite coordinates')
        np.save(out / 'uv_position_map.npy', absolute)
        if not args.skip_mesh:
            from geoface.mesh import export_mesh
            mesh_info = export_mesh(absolute, template, topology, out / 'face.ply')
    (out / 'generation.json').write_text(json.dumps(dict(seed=args.seed, steps=args.steps, guidance=args.guidance, views=names, checkpoint=str(Path(args.checkpoint).resolve()), geometry_decoded=bool(args.geometry_vae), geometry_vae=args.geometry_vae, mesh=mesh_info), indent=2))
    print(out.resolve())
if __name__ == '__main__':
    main()
