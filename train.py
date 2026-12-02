"""Train GeoFace with a frozen VAE encoder and bidirectional UV/RGB alignment."""
import argparse

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/geoface.yaml')
    p.add_argument('--init-checkpoint', help='Initialize weights from a trusted research or release checkpoint')
    p.add_argument('--resume', help='Resume optimizer/RNG state from a release checkpoint')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--validate-data', action='store_true', help='Check every manifest sample and residual, then exit')
    args = p.parse_args()
    import json, random
    from pathlib import Path
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import AutoencoderKL
    from diffusers.optimization import get_scheduler
    from omegaconf import OmegaConf
    from geoface.dependencies import require_external
    require_external("MVGenMaster")
    require_external("CAMEO")
    from geoface.data import GeoFaceDataset
    from geoface.model import load_config, make_unet
    from geoface.alignment import alignment_loss
    from src.modules.camera import get_camera_embedding
    from src.modules.schedulers import get_diffusion_scheduler
    from geoface_cameo.distill_utils.attn_processor_cache import set_attn_cache, clear_attn_cache, pop_cached_attn
    cfg = load_config(args.config)
    if args.max_steps:
        cfg.max_train_steps = args.max_steps
    set_seed(cfg.seed)
    ds = GeoFaceDataset(cfg.train_manifest, cfg.template_path, cfg.num_targets, cfg.image_size)
    if args.validate_data:
        for i in range(len(ds)):
            item = ds[i]
            assert torch.equal(item['delta_uv_position_map'], item['uv_position_map'] - ds.template)
        print(f'Validated {len(ds)} samples; exact absolute-template residuals')
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for diffusion training')
    acc = Accelerator(mixed_precision=cfg.mixed_precision, gradient_accumulation_steps=cfg.gradient_accumulation_steps)
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'no': torch.float32}[cfg.mixed_precision]
    vae = AutoencoderKL.from_pretrained(cfg.pretrained_model_name_or_path, subfolder='vae').requires_grad_(False).eval().to(acc.device, dtype=dtype)
    unet = make_unet(cfg, args.init_checkpoint)
    if cfg.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    set_attn_cache(unet, cfg.alignment_layers, cache_qk=True)
    opt = torch.optim.AdamW(unet.parameters(), lr=cfg.opt_cfg.learning_rate, betas=(cfg.opt_cfg.adam_beta1, cfg.opt_cfg.adam_beta2), weight_decay=cfg.opt_cfg.adam_weight_decay, eps=cfg.opt_cfg.adam_epsilon)
    lr = get_scheduler(cfg.opt_cfg.lr_scheduler, optimizer=opt, num_warmup_steps=cfg.opt_cfg.lr_warmup_steps, num_training_steps=cfg.max_train_steps)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.dataloader_num_workers, pin_memory=True)
    unet, opt, loader, lr = acc.prepare(unet, opt, loader, lr)
    noise_scheduler = get_diffusion_scheduler(cfg, 'DDPM')
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if acc.is_main_process:
        OmegaConf.save(OmegaConf.create(json.loads(json.dumps(cfg))), output / 'config.yaml')
    step = 0
    if args.resume:
        acc.load_state(str(Path(args.resume) / 'training_state'))
        step = json.loads((Path(args.resume) / 'state.json').read_text())['step']

    def save():
        dest = output / f'checkpoint-{step}'
        dest.mkdir(parents=True, exist_ok=True)
        acc.wait_for_everyone()
        acc.save_state(str(dest / 'training_state'))
        if acc.is_main_process:
            state = {k: v.detach().cpu() for k, v in acc.unwrap_model(unet).state_dict().items()}
            torch.save(state, dest / 'unet.pt')
            OmegaConf.save(OmegaConf.create(json.loads(json.dumps(cfg))), dest / 'config.yaml')
            (dest / 'state.json').write_text(json.dumps({'step': step, 'format': 'geoface-v1'}, indent=2))
        acc.wait_for_everyone()
    unet.train()
    opt.zero_grad()
    while step < cfg.max_train_steps:
        for batch in loader:
            with acc.accumulate(unet):
                images = batch['image']
                b, f, _, h, w = images.shape
                inputs = torch.cat([images, batch['delta_uv_position_map'][:, None]], 1)
                with torch.no_grad(), acc.autocast():
                    encoded = []
                    for chunk in inputs.flatten(0, 1).to(dtype).split(8):
                        encoded.append(vae.encode(chunk).latent_dist.sample())
                    z = torch.cat(encoded).reshape(b, f + 1, 4, h // 8, w // 8) * vae.config.scaling_factor
                indicator = torch.ones((b, f + 1, 1, h, w), device=acc.device, dtype=dtype)
                indicator[:, 0] = 0
                indicator[:, -1] = 0.5
                mask = torch.ones((b, f + 1, 1, h // 8, w // 8), device=acc.device, dtype=dtype)
                mask[:, 0] = 0
                if random.random() < cfg.model_cfg.cfg_training_rate:
                    cam = torch.zeros((b, f, 6, h, w), device=acc.device, dtype=dtype)
                else:
                    cam = get_camera_embedding(batch['intrinsic'].flatten(0, 1), batch['extrinsic'].flatten(0, 1), b, f, h, w, config=cfg).to(dtype)
                token = acc.unwrap_model(unet).uv_ray_token(b, h, w, dtype, acc.device)
                cond = torch.cat([indicator, torch.cat([cam, token], 1)], 2)
                noise = torch.randn_like(z)
                t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (b,), device=acc.device)
                noisy = noise_scheduler.add_noise(z, noise, t)
                noisy = z * (1 - mask) + noisy * mask
                target = noise_scheduler.get_velocity(z, noise, t) if noise_scheduler.config.prediction_type == 'v_prediction' else noise
                clear_attn_cache(acc.unwrap_model(unet))
                with acc.autocast():
                    pred = unet(noisy, t, None, add_inputs=cond, class_labels=torch.zeros(b, dtype=torch.long, device=acc.device), coords=None, return_dict=False)[0].reshape_as(z)
                    rgb_loss = F.mse_loss(pred[:, 1:f].float(), target[:, 1:f].float())
                    geo_loss = F.mse_loss(pred[:, f:].float(), target[:, f:].float())
                    cache = pop_cached_attn(acc.unwrap_model(unet))
                    pairs = []
                    for layer in cfg.alignment_layers:
                        if str(layer) not in cache:
                            raise RuntimeError(f'Missing alignment cache at layer {layer}')
                        pairs.append(alignment_loss(cache[str(layer)], batch['uv_position_map'], batch['intrinsic'], batch['abs_w2c'], h, cfg.alignment_threshold, cfg.alignment_temperature))
                    uv_loss = torch.stack([x[0] for x in pairs]).mean()
                    rev_loss = torch.stack([x[1] for x in pairs]).mean()
                    loss = rgb_loss + cfg.geometry_loss_weight * geo_loss + cfg.uv_to_rgb_weight * uv_loss + cfg.rgb_to_uv_weight * rev_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite training loss')
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(unet.parameters(), cfg.opt_cfg.max_grad_norm)
                opt.step()
                lr.step()
                opt.zero_grad()
            if acc.sync_gradients:
                step += 1
                acc.print(f'step={step} total={loss.item():.6f} rgb={rgb_loss.item():.6f} geo={geo_loss.item():.6f} uv_rgb={uv_loss.item():.6f} rgb_uv={rev_loss.item():.6f}', flush=True)
                if step % cfg.checkpointing_steps == 0:
                    save()
                if step >= cfg.max_train_steps:
                    break
    if step % cfg.checkpointing_steps:
        save()
    acc.end_training()
if __name__ == '__main__':
    main()
