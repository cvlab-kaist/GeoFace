"""Training-only alignment: per-view softmax then head mean, valid-query CE."""
import math
import torch
from geoface.uv_correspondence import build_uv_face_gt_cost
from geoface_cameo.distill_utils.attn_logit_head import Softmax_HeadMean, ArgmaxOneHotPerView
from geoface_cameo.distill_utils.attn_distill_loss import cross_entropy

def alignment_loss(cache, absolute_uv, K, w2c, image_size=512, threshold=0.035, temperature=0.07):
    q, k = (cache['q'], cache['k'])
    if not q.requires_grad or not k.requires_grad:
        raise RuntimeError('Alignment Q/K must retain autograd')
    views = K.shape[1]
    hw = q.shape[2] // (views + 1)
    grid = math.isqrt(hw)
    if grid * grid != hw or q.shape[2] != (views + 1) * hw:
        raise ValueError('Unexpected attention stream layout')
    with torch.no_grad():
        cost, valid_uv = build_uv_face_gt_cost(absolute_uv, K, w2c, image_size, grid, grid, threshold)
        reverse = cost.transpose(-1, -2).contiguous()
        valid_rgb = torch.isfinite(reverse).any(-1)
        head = ArgmaxOneHotPerView()
        y_uv = head(cost, num_view=views).squeeze(1)
        y_rgb = head(reverse, num_view=1).squeeze(1)
    head = Softmax_HeadMean(per_view=True, softmax_temp=temperature)
    scale = 1 / math.sqrt(q.shape[-1])
    puv = head((q[:, :, views * hw:] @ k[:, :, :views * hw].transpose(-1, -2) * scale).float(), num_view=views).squeeze(1)
    prgb = head((q[:, :, :views * hw] @ k[:, :, views * hw:].transpose(-1, -2) * scale).float(), num_view=1).squeeze(1)
    vu, vr = (valid_uv.squeeze(1), valid_rgb.squeeze(1))
    zero = q.sum() * 0
    return (cross_entropy(puv[vu], y_uv[vu]) if vu.any() else zero, cross_entropy(prgb[vr], y_rgb[vr]) if vr.any() else zero)
