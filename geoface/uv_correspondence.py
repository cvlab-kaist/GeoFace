"""
UV Position Map → Cross-view Correspondence Cost Map

대체 전략: VGGT point cloud 대신 FLAME UV position map을 사용.

UV position map (H_uv, W_uv, 3):
  각 UV texel의 3D 위치 (canonical mesh coordinates)
  background = (0,0,0)

각 카메라의 w2c (canonical world-to-camera matrix)를 이용해
UV 3D points를 이미지 픽셀에 projection →
latent resolution의 per-view "3D position image" 생성 →
cross-view pairwise L2 cost map 계산.

Cost map shape: [B, 1, F*hw, F*hw]
  - same-view blocks: -inf (masked)
  - bg pixels: -inf (masked)
  - cross-view fg pairs: -||pos3D_i - pos3D_j||^2
"""

from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from typing import Tuple


def compute_uv_normals(uv_pos_3hw: torch.Tensor) -> torch.Tensor:
    """
    UV position map에서 surface normal을 finite difference로 계산.

    uv_pos_3hw : [3, H, W]  world-space 3D position (0=background)
    Returns    : [3, H, W]  unit outward normal (0 for background)
    """
    # partial derivatives via central difference (pad dim to keep original size)
    # dPdu: W direction  — pad=(left, right)
    dPdu_r = uv_pos_3hw[:, :, 1:]  - uv_pos_3hw[:, :, :-1]   # [3, H, W-1]
    dPdu   = (F.pad(dPdu_r, (0, 1)) + F.pad(dPdu_r, (1, 0))) / 2   # [3, H, W]

    # dPdv: H direction  — pad=(left=0,right=0, top, bottom) → F.pad pads last dim first
    dPdv_r = uv_pos_3hw[:, 1:, :]  - uv_pos_3hw[:, :-1, :]   # [3, H-1, W]
    dPdv   = (F.pad(dPdv_r, (0, 0, 0, 1)) + F.pad(dPdv_r, (0, 0, 1, 0))) / 2  # [3, H, W]

    # normal = dPdv × dPdu  (order gives outward-facing normal for FLAME UV parameterization)
    ux, uy, uz = dPdu[0], dPdu[1], dPdu[2]
    vx, vy, vz = dPdv[0], dPdv[1], dPdv[2]
    nx = vy * uz - vz * uy
    ny = vz * ux - vx * uz
    nz = vx * uy - vy * ux
    normals = torch.stack([nx, ny, nz], dim=0)   # [3, H, W]

    # normalize (zero for background)
    norm = normals.norm(dim=0, keepdim=True).clamp(min=1e-8)
    fg = (uv_pos_3hw.abs().sum(0) > 1e-5).unsqueeze(0)
    normals = (normals / norm) * fg

    return normals   # [3, H, W]


def project_uv_to_latent(
    uv_pos_3hw: torch.Tensor,    # [3, H_uv, W_uv]  3D world pos
    K: torch.Tensor,              # [3, 3]  intrinsic in image_size px
    w2c: torch.Tensor,            # [4, 4]  world-to-camera
    image_size: int,
    latent_h: int,
    latent_w: int,
    uv_normals: torch.Tensor | None = None,  # [3, H_uv, W_uv] precomputed normals
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    UV position map를 한 카메라의 latent 그리드에 projection.
    Surface normal back-face culling으로 카메라를 등진 포인트를 제외.

    Returns:
      pos_lat : [3, latent_h, latent_w]  visible points의 평균 3D position (0=background)
      fg_lat  : [latent_h, latent_w]     bool, 하나 이상의 visible UV point가 fall한 cell
    """
    device = uv_pos_3hw.device
    _, H_uv, W_uv = uv_pos_3hw.shape

    # surface normals
    if uv_normals is None:
        uv_normals = compute_uv_normals(uv_pos_3hw)

    # valid UV points
    pts_world  = uv_pos_3hw.reshape(3, -1).T.float()    # [N, 3]
    nrm_world  = uv_normals.reshape(3, -1).T.float()    # [N, 3]
    valid = pts_world.abs().sum(-1) > 1e-5               # [N] non-background
    pts = pts_world[valid]                               # [M, 3]
    nrm = nrm_world[valid]                               # [M, 3]

    if pts.shape[0] == 0:
        return (torch.zeros(3, latent_h, latent_w, device=device),
                torch.zeros(latent_h, latent_w, device=device, dtype=torch.bool))

    # camera position in world space
    R = w2c[:3, :3].float()
    t = w2c[:3,  3].float()
    cam_pos = -R.T @ t   # [3] world-space camera center

    # normal-based visibility (back-face culling)
    view_dir = cam_pos.unsqueeze(0) - pts                # [M, 3]  point → camera
    facing   = (nrm * view_dir).sum(-1) > 0              # [M]  normal faces camera

    pts = pts[facing]
    nrm = nrm[facing]

    if pts.shape[0] == 0:
        return (torch.zeros(3, latent_h, latent_w, device=device),
                torch.zeros(latent_h, latent_w, device=device, dtype=torch.bool))

    # project to camera
    pts_cam = (R @ pts.T + t[:, None]).T                 # [M, 3]
    in_front = pts_cam[:, 2] > 0
    pts_cam  = pts_cam[in_front]
    pts_w    = pts[in_front]

    if pts_cam.shape[0] == 0:
        return (torch.zeros(3, latent_h, latent_w, device=device),
                torch.zeros(latent_h, latent_w, device=device, dtype=torch.bool))

    # project to pixel
    proj = pts_cam / pts_cam[:, 2:3]
    px   = (K.float() @ proj.T).T
    px_x, px_y = px[:, 0], px[:, 1]

    # map to latent cell
    stride_x = image_size / latent_w
    stride_y = image_size / latent_h
    lat_x = (px_x / stride_x).long()
    lat_y = (px_y / stride_y).long()

    in_bounds = (px_x >= 0) & (px_y >= 0) & (px_x < image_size) & (px_y < image_size) & (lat_x >= 0) & (lat_x < latent_w) & (lat_y >= 0) & (lat_y < latent_h)
    lat_x = lat_x[in_bounds]
    lat_y = lat_y[in_bounds]
    pts_w = pts_w[in_bounds]

    if lat_x.shape[0] == 0:
        return (torch.zeros(3, latent_h, latent_w, device=device),
                torch.zeros(latent_h, latent_w, device=device, dtype=torch.bool))

    # scatter-average to latent grid
    flat_idx  = lat_y * latent_w + lat_x
    hw        = latent_h * latent_w
    pos_lat   = torch.zeros(3, hw, device=device)
    count_lat = torch.zeros(hw, device=device)

    for c in range(3):
        pos_lat[c].scatter_add_(0, flat_idx, pts_w[:, c])
    count_lat.scatter_add_(0, flat_idx, torch.ones(len(flat_idx), device=device))

    fg_lat  = count_lat > 0
    pos_lat = pos_lat / count_lat.clamp(min=1)
    pos_lat[:, ~fg_lat] = 0.0

    return pos_lat.reshape(3, latent_h, latent_w), fg_lat.reshape(latent_h, latent_w)


def get_uv_latent_pos(
    uv_pos_3hw: torch.Tensor,   # [3, H_uv, W_uv]
    latent_h: int,
    latent_w: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    UV position map를 latent 그리드로 pooling (카메라 projection 없음).
    각 latent cell에 속하는 fg UV texel들의 3D 좌표를 평균.

    Returns:
      pos_lat : [hw, 3]   latent cell당 평균 3D position
      fg_lat  : [hw]      bool
    """
    device = uv_pos_3hw.device
    _, H_uv, W_uv = uv_pos_3hw.shape
    hw = latent_h * latent_w

    pts_world = uv_pos_3hw.reshape(3, -1).T.float()          # [N, 3]
    valid = pts_world.abs().sum(-1) > 1e-5                    # [N]

    if valid.sum() == 0:
        return (torch.zeros(hw, 3, device=device),
                torch.zeros(hw, device=device, dtype=torch.bool))

    # pixel (row, col) → latent cell index
    rows = torch.arange(H_uv, device=device).float()
    cols = torch.arange(W_uv, device=device).float()
    grid_r, grid_c = torch.meshgrid(rows, cols, indexing='ij')   # [H_uv, W_uv]
    lat_y = (grid_r / (H_uv / latent_h)).long().clamp(0, latent_h - 1)
    lat_x = (grid_c / (W_uv / latent_w)).long().clamp(0, latent_w - 1)
    flat_idx = (lat_y * latent_w + lat_x).view(-1)              # [N]

    valid_idx = flat_idx[valid]
    valid_pts = pts_world[valid]                                  # [M, 3]

    pos_lat   = torch.zeros(3, hw, device=device)
    count_lat = torch.zeros(hw, device=device)
    for c in range(3):
        pos_lat[c].scatter_add_(0, valid_idx, valid_pts[:, c])
    count_lat.scatter_add_(0, valid_idx, torch.ones(len(valid_idx), device=device))

    fg_lat  = count_lat > 0
    pos_lat = pos_lat / count_lat.clamp(min=1).unsqueeze(0)
    pos_lat[:, ~fg_lat] = 0.0

    return pos_lat.T, fg_lat   # [hw, 3], [hw]


def build_uv_face_gt_cost(
    uv_pos_map: torch.Tensor,   # [B, 3, H_uv, W_uv]
    K_views:    torch.Tensor,   # [B, F, 3, 3]
    w2c_views:  torch.Tensor,   # [B, F, 4, 4]
    image_size: int,
    latent_h:   int,
    latent_w:   int,
    l2_thresh:  float = 0.05,   # 3D L2 distance threshold in stored coordinates; 초과 pair는 -inf
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build GT cost map: UV latent token (query) ↔ face-view latent token (key).

    face view token의 3D 위치는 UV map → camera projection으로,
    UV token의 3D 위치는 UV map → latent pooling으로 얻는다.

    Returns:
      gt_cost : [B, 1, hw_uv, F*hw_face]   neg-L2 in 3D
      valid_q : [B, 1, hw_uv]              UV token에 유효한 face token이 하나 이상 존재
    """
    B = uv_pos_map.shape[0]
    F = K_views.shape[1]
    hw = latent_h * latent_w

    # surface normals (per batch, computed once)
    uv_normals = [compute_uv_normals(uv_pos_map[bi]) for bi in range(B)]

    # UV latent 3D positions (no camera)
    pos_uv_list = []
    fg_uv_list  = []
    for bi in range(B):
        pos_uv, fg_uv = get_uv_latent_pos(uv_pos_map[bi], latent_h, latent_w)
        pos_uv_list.append(pos_uv)
        fg_uv_list.append(fg_uv)
    pos_uv = torch.stack(pos_uv_list)   # [B, hw, 3]
    fg_uv  = torch.stack(fg_uv_list)    # [B, hw]

    # Face-view latent 3D positions (camera projection + normal culling)
    pos_face_list = []
    fg_face_list  = []
    for vi in range(F):
        pos_v_list = []
        fg_v_list  = []
        for bi in range(B):
            pos_l, fg_l = project_uv_to_latent(
                uv_pos_map[bi], K_views[bi, vi], w2c_views[bi, vi],
                image_size, latent_h, latent_w,
                uv_normals=uv_normals[bi],
            )
            pos_v_list.append(pos_l)
            fg_v_list.append(fg_l)
        pos_face_list.append(torch.stack(pos_v_list))   # [B, 3, h, w]
        fg_face_list.append(torch.stack(fg_v_list))     # [B, h, w]

    pos_face = torch.stack(pos_face_list, dim=1)        # [B, F, 3, h, w]
    fg_face  = torch.stack(fg_face_list,  dim=1)        # [B, F, h, w]

    pos_face_flat = pos_face.reshape(B, F, 3, hw).permute(0, 1, 3, 2).reshape(B, F * hw, 3)
    fg_face_flat  = fg_face.reshape(B, F * hw)

    # pairwise neg-L2
    diff = pos_uv.unsqueeze(2) - pos_face_flat.unsqueeze(1)  # [B, hw, F*hw, 3]
    cost = -(diff ** 2).sum(-1)                               # [B, hw, F*hw]

    # ── mask: bg UV or bg face → -inf (no same-view masking; UV has no camera)
    fg_q = fg_uv.unsqueeze(2)         # [B, hw, 1]
    fg_k = fg_face_flat.unsqueeze(1)  # [B, 1, F*hw]
    cost = cost.masked_fill(~(fg_q & fg_k), float('-inf'))

    # mask: 3D L2 거리 초과 pair → -inf
    cost = cost.masked_fill(cost < -(l2_thresh ** 2), float('-inf'))

    gt_cost = cost.unsqueeze(1)                              # [B, 1, hw, F*hw]
    valid_q = torch.isfinite(gt_cost).any(dim=-1)           # [B, 1, hw]

    return gt_cost, valid_q


def build_face_uv_gt_cost(
    uv_pos_map: torch.Tensor,   # [B, 3, H_uv, W_uv]
    K_views:    torch.Tensor,   # [B, F, 3, 3]
    w2c_views:  torch.Tensor,   # [B, F, 4, 4]
    image_size: int,
    latent_h:   int,
    latent_w:   int,
    l2_thresh:  float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build GT cost map: face-view latent token (query) ↔ UV latent token (key).
    Bidirectional counterpart of build_uv_face_gt_cost — computed as its transpose.

    Returns:
      gt_cost : [B, 1, F*hw_face, hw_uv]
      valid_q : [B, 1, F*hw_face]   face token has at least one valid UV key
    """
    gt_cost_uv_face, _ = build_uv_face_gt_cost(
        uv_pos_map, K_views, w2c_views, image_size, latent_h, latent_w, l2_thresh
    )
    gt_cost = gt_cost_uv_face.transpose(-1, -2).contiguous()  # [B, 1, F*hw, hw_uv]
    valid_q = torch.isfinite(gt_cost).any(dim=-1)             # [B, 1, F*hw]
    return gt_cost, valid_q


def build_uv_gt_cost(
    uv_pos_map: torch.Tensor,   # [B, 3, H_uv, W_uv]  shared per sequence
    K_views:    torch.Tensor,   # [B, F, 3, 3]  camera intrinsics
    w2c_views:  torch.Tensor,   # [B, F, 4, 4]  absolute canonical w2c
    image_size: int,
    latent_h:   int,
    latent_w:   int,
    l2_thresh:  float = 0.05,   # 3D L2 distance threshold in stored coordinates; 초과 pair는 -inf
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build GT cross-view cost map from UV position map.

    Returns:
      gt_cost : [B, 1, F*hw, F*hw]  neg-L2 in 3D (cross-view only, fg only)
      valid_q : [B, 1, F*hw]        bool mask — query token has at least one valid key
    """
    B, _, H_uv, W_uv = uv_pos_map.shape
    F  = K_views.shape[1]
    hw = latent_h * latent_w

    # per-view 3D position at latent resolution
    pos_all = []   # list of [B, 3, h, w]
    fg_all  = []   # list of [B, h, w]

    # surface normals (per batch, computed once)
    uv_normals = [compute_uv_normals(uv_pos_map[bi]) for bi in range(B)]

    for vi in range(F):
        pos_v_list = []
        fg_v_list  = []
        for bi in range(B):
            pos_l, fg_l = project_uv_to_latent(
                uv_pos_map[bi],             # [3, H_uv, W_uv]
                K_views[bi, vi],            # [3, 3]
                w2c_views[bi, vi],          # [4, 4]
                image_size, latent_h, latent_w,
                uv_normals=uv_normals[bi],
            )
            pos_v_list.append(pos_l)
            fg_v_list.append(fg_l)
        pos_all.append(torch.stack(pos_v_list))   # [B, 3, h, w]
        fg_all.append(torch.stack(fg_v_list))     # [B, h, w]

    pos_all = torch.stack(pos_all, dim=1)    # [B, F, 3, h, w]
    fg_all  = torch.stack(fg_all,  dim=1)   # [B, F, h, w]

    # flatten to token sequence
    pos_flat = pos_all.reshape(B, F, 3, hw).permute(0, 1, 3, 2)  # [B, F, hw, 3]
    fg_flat  = fg_all.reshape(B, F, hw)                           # [B, F, hw]

    pos_seq  = pos_flat.reshape(B, F * hw, 3)   # [B, F*hw, 3]
    fg_seq   = fg_flat.reshape(B, F * hw)       # [B, F*hw]

    # pairwise negative-L2 cost
    # [B, F*hw, F*hw]
    diff = pos_seq.unsqueeze(2) - pos_seq.unsqueeze(1)
    cost = -(diff ** 2).sum(-1)

    # mask 1: background pixels → -inf
    fg_q = fg_seq.unsqueeze(2)   # [B, F*hw, 1]
    fg_k = fg_seq.unsqueeze(1)   # [B, 1, F*hw]
    cost = cost.masked_fill(~(fg_q & fg_k), float('-inf'))

    # mask 2: same-view self-attention → -inf
    view_idx = torch.arange(F, device=pos_seq.device).repeat_interleave(hw)  # [F*hw]
    same_view = (view_idx.unsqueeze(0) == view_idx.unsqueeze(1))             # [F*hw, F*hw]
    cost = cost.masked_fill(same_view.unsqueeze(0), float('-inf'))

    # mask 3: 3D L2 거리 초과 pair → -inf
    cost = cost.masked_fill(cost < -(l2_thresh ** 2), float('-inf'))

    gt_cost = cost.unsqueeze(1)   # [B, 1, F*hw, F*hw]

    # valid query mask
    valid_q = torch.isfinite(gt_cost).any(dim=-1)  # [B, 1, F*hw]

    return gt_cost, valid_q
