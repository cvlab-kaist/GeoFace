"""GeoFace model/checkpoint utilities. Heavy imports are deferred for CLI help."""
from pathlib import Path
import torch
from torch import nn

class UVRayToken(nn.Module):

    def __init__(self, c_cam=6):
        super().__init__()
        self.token = nn.Parameter(torch.zeros(1, c_cam, 1, 1))
        nn.init.normal_(self.token, std=0.02)

    def forward(self, b, h, w, dtype, device):
        return self.token.to(device=device, dtype=dtype).expand(b, -1, h, w).unsqueeze(1)

def load_config(path):
    from omegaconf import OmegaConf
    from easydict import EasyDict
    path = Path(path).resolve()
    cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    for key in ['pretrained_model_name_or_path', 'template_path', 'mesh_topology_path', 'train_manifest', 'output_dir']:
        if cfg.get(key) and (not Path(cfg[key]).is_absolute()):
            cfg[key] = str((path.parent / cfg[key]).resolve())
    return EasyDict(cfg)

def make_unet(config, checkpoint=None):
    from my_diffusers.models import UNet2DConditionModel
    unet = UNet2DConditionModel.from_pretrained(config.pretrained_model_name_or_path, subfolder='unet', rank=0, model_cfg=config.model_cfg, low_cpu_mem_usage=False, ignore_mismatched_sizes=True)
    unet.uv_ray_token = UVRayToken(6)
    if checkpoint:
        checkpoint = Path(checkpoint)
        if (checkpoint / 'unet.safetensors').exists():
            from safetensors.torch import load_file
            weights = load_file(str(checkpoint / 'unet.safetensors'))
        elif (checkpoint / 'unet.pt').exists():
            weights = torch.load(checkpoint / 'unet.pt', map_location='cpu', weights_only=True)
        else:
            weights = torch.load(checkpoint / 'pytorch_model/mp_rank_00_model_states.pt', map_location='cpu', weights_only=False)
            weights = weights.get('module', weights)
        unet.load_state_dict(weights, strict=True)
        if (checkpoint / 'uv_ray_token.pt').exists():
            unet.uv_ray_token.load_state_dict(torch.load(checkpoint / 'uv_ray_token.pt', map_location='cpu', weights_only=True))
    return unet
