# Adapted from VGGTFace (MIT); see licenses/VGGTFace-MIT.txt.
import argparse, os, sys
from pathlib import Path
parser=argparse.ArgumentParser(description="Reconstruct one synchronized multi-view sample into canonical UV XYZ")
parser.add_argument('--images-dir',required=True)
parser.add_argument('--output-dir',required=True)
parser.add_argument('--assets-dir',required=True,help='Licensed FLAME template, UV and boundary assets')
parser.add_argument('--pixel3dmm-src',required=True,help='Pixel3DMM src directory')
parser.add_argument('--uv-checkpoint',required=True)
parser.add_argument('--vggt-checkpoint',required=True)
parser.add_argument('--reference',required=True,help='Image filename stem, e.g. C25_f010')
parser.add_argument('--max-reproj-error',type=float,default=8.)
parser.add_argument('--min-inlier-per-frame',type=int,default=256)
parser.add_argument('--seed',type=int,default=123)
args=parser.parse_args()
for key in ['images_dir','output_dir','assets_dir','pixel3dmm_src','uv_checkpoint','vggt_checkpoint']:
    setattr(args,key,str(Path(getattr(args,key)).expanduser().resolve()))
if Path(args.output_dir).exists() and any(Path(args.output_dir).iterdir()):
    parser.error('output-dir must be empty to avoid mixing reconstruction versions')
args.resolution=512
args.save_depth=False
args.save_mv=True
args.save_uv=False
args.save_mask=False
args.ref_center_view=True
# Pixel3DMM imports these paths even when only the UV predictor is used.
os.environ.setdefault('PIXEL3DMM_CODE_BASE', str(Path(args.pixel3dmm_src).parent))
os.environ.setdefault('PIXEL3DMM_PREPROCESSED_DATA', str(Path(args.output_dir) / '_pixel3dmm_data'))
os.environ.setdefault('PIXEL3DMM_TRACKING_OUTPUT', str(Path(args.output_dir) / '_pixel3dmm_tracking'))
sys.path.insert(0,args.pixel3dmm_src)
from geoface.dependencies import require_external
require_external("VGGTFace")
import os
import sys
import json
import argparse
import pickle
import types
from pathlib import Path

import numpy as np
import torch
import cv2
from tqdm import tqdm
import pycolmap

import facer
from pixel3dmm.lightning.p3dmm_system import system as p3dmm_system


from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap, project_3D_points_np

from geoface_vggtface.reconstruct_mesh_utils import NearestNeighbors, reconstruct_mesh_largesteps_certain_template
from geoface_vggtface.utils import mesh_refiner
from vggt.models.vggt import VGGT
def load_vggt_models():
    model=VGGT()
    model.load_state_dict(torch.load(args.vggt_checkpoint,map_location="cpu",weights_only=True))
    return model.cuda().eval()
import open3d as o3d

torch.manual_seed(args.seed)
np.random.seed(args.seed)

dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

# boundary indices
with open(os.path.join(args.assets_dir, 'boundary_indices.pkl'), 'rb') as f:
    indices_dict = pickle.load(f)
mouth_indices             = indices_dict['mouth_indices_refine']
mouth_inner_inner_indices = indices_dict['mouth_inner_inner_indices_refine']
mask_indices   = mouth_inner_inner_indices
remove_indices = mouth_indices


# helpers
def center_crop_square(img):
    h, w = img.shape[:2]
    if h > w:
        y0 = (h - w) // 2
        return img[y0:y0 + w]
    else:
        x0 = (w - h) // 2
        return img[:, x0:x0 + h]


def float01_to_u8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def make_uv_position_map(vertices, faces, uvs, resolution=256):
    H = W = resolution
    uv_map = np.zeros((H, W, 3), dtype=np.float32)
    uv_px = np.stack([uvs[:, 0] * W, (1.0 - uvs[:, 1]) * H], axis=1)

    for face in faces:
        i0, i1, i2 = face
        uv0, uv1, uv2 = uv_px[i0], uv_px[i1], uv_px[i2]
        p0,  p1,  p2  = vertices[i0], vertices[i1], vertices[i2]

        x_min = max(0,   int(np.floor(min(uv0[0], uv1[0], uv2[0]))))
        x_max = min(W-1, int(np.ceil (max(uv0[0], uv1[0], uv2[0]))))
        y_min = max(0,   int(np.floor(min(uv0[1], uv1[1], uv2[1]))))
        y_max = min(H-1, int(np.ceil (max(uv0[1], uv1[1], uv2[1]))))
        if x_min > x_max or y_min > y_max:
            continue

        xs = np.arange(x_min, x_max + 1, dtype=np.float32) + 0.5
        ys = np.arange(y_min, y_max + 1, dtype=np.float32) + 0.5
        xx, yy = np.meshgrid(xs, ys)

        denom = (uv1[1]-uv2[1])*(uv0[0]-uv2[0]) + (uv2[0]-uv1[0])*(uv0[1]-uv2[1])
        if abs(denom) < 1e-8:
            continue
        w0 = ((uv1[1]-uv2[1])*(xx-uv2[0]) + (uv2[0]-uv1[0])*(yy-uv2[1])) / denom
        w1 = ((uv2[1]-uv0[1])*(xx-uv2[0]) + (uv0[0]-uv2[0])*(yy-uv2[1])) / denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        pos = w0[..., None]*p0 + w1[..., None]*p1 + w2[..., None]*p2
        uv_map[y_min:y_max+1, x_min:x_max+1][inside] = pos[inside]

    return uv_map


def generate_pixel_coordinates(h, w):
    X, Y = np.meshgrid(np.linspace(0.5, w - 0.5, w),
                       np.linspace(0.5, h - 0.5, h))
    return np.stack([X, Y], axis=-1)


def extract_extri_intri(reconstruction):
    extri, intri = [], []
    for image_id in sorted(reconstruction.images):
        img = reconstruction.images[image_id]
        m34 = img.cam_from_world.matrix()
        m4  = np.eye(4, dtype=np.float64)
        m4[:3, :4] = m34
        extri.append(m4[:3, :4])
        intri.append(reconstruction.cameras[img.camera_id].calibration_matrix())
    return np.stack(extri), np.stack(intri)


# load models (once)
print("Loading Pixel3DMM ...")
p3dmm = p3dmm_system.load_from_checkpoint(
    args.uv_checkpoint, strict=False).cuda().eval()

print("Loading facer ...")
face_parser   = facer.face_parser('farl/celebm/448',        device='cuda')
bad_indices   = {0, 1, 3, 4, 5, 8, 9, 14, 16, 17, 18}
PARSER_SIZE   = 448

# monkey-patch: grid_sample output can be float with max slightly > 1.0
_orig_unify = face_parser.unify_image_dtype.__func__
def _patched_unify(self, images):
    if isinstance(images, torch.Tensor) and images.dtype in (torch.float32, torch.float16, torch.bfloat16):
        return images.float().clamp(0.0, 1.0).to(self.device)
    return _orig_unify(self, images)
face_parser.unify_image_dtype = types.MethodType(_patched_unify, face_parser)

print("Loading VGGT ...")
vggt_model = load_vggt_models()

print("Loading FLAME template ...")
_tmpl = o3d.io.read_triangle_mesh(os.path.join(args.assets_dir, 'flame_template.ply'))
_uvs  = np.load(os.path.join(args.assets_dir, 'flame_template_uvs.npy'))
_rv, _rf, _ruv = mesh_refiner(
    torch.from_numpy(np.asarray(_tmpl.vertices)).cuda(),
    torch.from_numpy(np.asarray(_tmpl.triangles)).cuda(),
    torch.from_numpy(_uvs).cuda(), iterations=1)
uvs_array         = _ruv.cpu().numpy()
template_faces    = _rf.cpu().numpy()
template_vertices = _rv.cpu().numpy()

print("All models loaded.\n")

FACE_MASK_THRE  = 0.5
MIN_VALID_PIXELS = 500
KNN = 5

pairs=[('sample','frame')]
for actor_id, expression in pairs:
    in_dir=args.images_dir
    out_dir=args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(os.path.join(out_dir, 'result.ply')):
        print(f"[skip] {actor_id}/{expression}: already done")
        continue

    mv_dir   = os.path.join(out_dir, 'images')
    uv_dir   = os.path.join(out_dir, 'uv')
    mask_dir = os.path.join(out_dir, 'mask')
    dirs_to_make = []
    if args.save_mv:   dirs_to_make.append(mv_dir)
    if args.save_uv:   dirs_to_make.append(uv_dir)
    if args.save_mask: dirs_to_make.append(mask_dir)
    for d in dirs_to_make:
        os.makedirs(d, exist_ok=True)

    try:
        # collect camera images
        cam_imgs = sorted([f for f in os.listdir(in_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))])
        if len({Path(f).stem for f in cam_imgs})!=len(cam_imgs):raise ValueError('Duplicate camera filename stems')
        if not cam_imgs:
            print(f"[skip] {actor_id}/{expression}: no camera images found")
            raise ValueError('No images found')

        # preprocess each camera
        candidates = []  # (mv518_rgb float[0,1], uv_np 518x518x2, mask 518x518, stem)

        for name in cam_imgs:
            stem    = os.path.splitext(name)[0]
            in_path = os.path.join(in_dir, name)

            bgr_u8  = cv2.imread(in_path, cv2.IMREAD_COLOR)
            if bgr_u8 is None:
                continue
            img_bgr = center_crop_square(bgr_u8.astype(np.float32) / 255.0)

            # Keep 518-pixel inputs until view selection fixes the camera order.
            mv518_bgr = cv2.resize(img_bgr, (518, 518), interpolation=cv2.INTER_LINEAR)

            # UV prediction (512x512 → save, then resize to 518x518 for inference)
            img512_rgb = cv2.resize(img_bgr, (512, 512))[:, :, ::-1].copy()
            tar   = torch.from_numpy(img512_rgb)[None, None].cuda()
            tar_m = torch.flip(tar, dims=[3])
            with torch.inference_mode():
                out,   _ = p3dmm.net({'tar_rgb': tar})
                out_m, _ = p3dmm.net({'tar_rgb': tar_m})
                flipped = torch.flip(out_m['uv_map'], dims=[4])
                flipped[:, :, 0] *= -1
                flipped[:, :, 0] += 2 * 0.0075
                out['uv_map'] = (out['uv_map'] + flipped) / 2
            uv_map = torch.clamp((out['uv_map'][0, 0] + 1) / 2, 0, 1)
            uv_np  = uv_map.permute(1, 2, 0).detach().cpu().numpy()  # (512,512,2)
            if args.save_uv:
                np.save(os.path.join(uv_dir, f'{stem}_uv.npy'), uv_np)
            uv_np = cv2.resize(uv_np, (518, 518), interpolation=cv2.INTER_LINEAR)

            # face mask — detection-free: forward_warped on full image
            mv518_rgb = mv518_bgr[:, :, ::-1]  # float [0,1], RGB
            img_448 = cv2.resize(mv518_rgb, (PARSER_SIZE, PARSER_SIZE),
                                 interpolation=cv2.INTER_LINEAR)
            img_t_448 = torch.from_numpy((img_448 * 255).astype(np.uint8)) \
                            .permute(2, 0, 1).unsqueeze(0).cuda()
            try:
                with torch.inference_mode():
                    seg_logits = face_parser.forward_warped(img_t_448, return_preds=False)
                    seg_logits_518 = torch.nn.functional.interpolate(
                        seg_logits, size=(518, 518), mode='bilinear', align_corners=False)
                seg_probs = seg_logits_518.softmax(dim=1)[0]  # (19, 518, 518)
                total = torch.zeros_like(seg_probs[0])
                for i in range(seg_probs.size(0)):
                    if i not in bad_indices:
                        total += seg_probs[i]
                mask = total.detach().cpu().numpy()
            except Exception as e:
                print(f"  [mask warn] {name}: {e}")
                mask = np.zeros((518, 518), dtype=np.float32)
            if args.save_mask:
                np.save(os.path.join(mask_dir, f'{stem}.npy'), mask)

            if (mask > FACE_MASK_THRE).sum() >= MIN_VALID_PIXELS:
                candidates.append((mv518_rgb, uv_np, mask, stem, name, float01_to_u8(mv518_bgr)))
            else:
                print(f"  [skip cam] {name}: insufficient face pixels")

        if not candidates:
            print(f"[skip] {actor_id}/{expression}: no valid cameras")
            raise ValueError('No valid cameras')

        # Use all views accepted by face parsing, sorted by filename stem.
        selected = sorted(candidates, key=lambda c: c[3])

        front=[c for c in selected if c[3]==args.reference]
        if not front:raise ValueError('Reference did not pass facial-support filtering')
        selected=front+[c for c in selected if c[3]!=args.reference]
        if len(selected)<2:raise ValueError('Need at least two valid reconstruction views')
        imgs_np  = np.stack([c[0] for c in selected])   # (N,518,518,3)
        uvs_np   = np.stack([c[1] for c in selected])   # (N,518,518,2)
        masks_np = np.stack([c[2] for c in selected])   # (N,518,518)

        # Predict initial cameras and geometry with VGGT.
        n_views, h, w, _ = imgs_np.shape
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=dtype):
                images_t = torch.from_numpy(imgs_np).cuda().permute(0, 3, 1, 2)[None].float()
                agg_tokens, ps_idx = vggt_model.aggregator(images_t)

            # predict cameras from camera_head
            pose_enc = vggt_model.camera_head(agg_tokens)[-1]
            extrinsic_t, intrinsic_t = pose_encoding_to_extri_intri(pose_enc, images_t.shape[-2:])

            depth_map, _ = vggt_model.depth_head(agg_tokens, images_t, ps_idx)
            point_maps = unproject_depth_map_to_point_map(
                depth_map.squeeze(0), extrinsic_t.squeeze(0), intrinsic_t.squeeze(0))

        extrinsic = extrinsic_t[0].cpu().numpy()   # (N,3,4)
        intrinsic = intrinsic_t[0].cpu().numpy()   # (N,3,3)  518 기준
        # Scale intrinsics from the 518-pixel VGGT grid to 512-pixel BA images.
        _s = 512.0 / 518.0
        intrinsic[:, 0, 0] *= _s   # fx
        intrinsic[:, 1, 1] *= _s   # fy
        intrinsic[:, 0, 2] *= _s   # cx
        intrinsic[:, 1, 2] *= _s   # cy

        # depth map 저장
        if args.save_depth:
            depth_np = depth_map[0].cpu().float().numpy()  # (N, H, W)
            depth_dir = os.path.join(out_dir, 'depth')
            os.makedirs(depth_dir, exist_ok=True)
            np.save(os.path.join(depth_dir, 'depth.npy'), depth_np)
            for i, c in enumerate(selected):
                stem = c[3]
                d = depth_np[i]                                  # (H, W)
                d_vis = (d - d.min()) / (d.max() - d.min() + 1e-8)
                d_u8  = (d_vis * 255).astype(np.uint8)
                d_color = cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO)
                cv2.imwrite(os.path.join(depth_dir, f'{stem}_depth.png'), d_color)

        # mv_image 저장 (pre-filter 전 전체 뷰, 512×512)
        if args.save_mv:
            os.makedirs(mv_dir, exist_ok=True)
            for c in selected:
                img512 = cv2.resize(c[5], (512, 512), interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(os.path.join(mv_dir, c[4]), img512)
        # pre-filter 전 VGGT 카메라 & 파일 목록 보존 (sim3 변환 후 cameras_all.npz 생성)
        extrinsic_all  = extrinsic.copy()   # (N,3,4)  VGGT world space
        intrinsic_all  = intrinsic.copy()   # (N,3,3)  512 기준 (이미 스케일됨)
        filenames_all  = [c[4] for c in selected]

        # VGGT raw pose 저장 (BA/sim3 변환 전, VGGT world space)
        np.savez(os.path.join(out_dir, 'cameras_vggt.npz'),
                 extrinsic=extrinsic_all.astype(np.float64),
                 intrinsic=intrinsic_all,
                 filenames=np.array(filenames_all))

        # build tracks & 3D points
        track_coord = generate_pixel_coordinates(h, w)[None]  # (1,h,w,2)

        pred_tracks, pred_vis_scores, points_3d = [], [], []
        for i in range(n_views):
            pm   = point_maps[i:i+1]
            mask = masks_np[i:i+1]
            uv   = uvs_np[i:i+1]

            valid_pts    = pm[mask > FACE_MASK_THRE]
            valid_uvs_v  = uv[mask > FACE_MASK_THRE]
            valid_tracks = track_coord[mask > FACE_MASK_THRE]

            nbrs = NearestNeighbors(n_neighbors=KNN, algorithm='auto').fit(valid_uvs_v)
            dists, idxs = nbrs.kneighbors(uvs_array)
            wts  = 1 / (dists + 1e-6)
            wts /= wts.sum(axis=1, keepdims=True)
            v_res  = (wts[..., None] * valid_pts[idxs]).sum(axis=1)
            t_res  = (wts[..., None] * valid_tracks[idxs]).sum(axis=1)
            d_max  = dists.max(axis=1)
            v_mask = d_max < np.percentile(d_max, 70)

            points_3d.append(v_res)
            pred_vis_scores.append(v_mask * 1.0)
            pred_tracks.append(t_res)

        points_3d       = np.stack(points_3d)        # (N,V,3)
        pred_vis_scores = np.stack(pred_vis_scores)  # (N,V)
        pred_tracks     = np.stack(pred_tracks) * (512.0 / 518.0)  # Match rescaled K and saved images

        # select best initial 3D points (minimal projection error)
        proj_errors = []
        for i in range(n_views):
            proj, _ = project_3D_points_np(points_3d[i], extrinsic, intrinsic)
            err = np.sum((proj - pred_tracks) ** 2, axis=-1) ** 0.5
            proj_errors.append((err * pred_vis_scores).sum(axis=0))
        proj_errors = np.stack(proj_errors)  # (N,V)
        sel_verts = np.stack([points_3d[np.argmin(proj_errors[:, i]), i]
                              for i in range(proj_errors.shape[1])])

        # bundle adjustment
        track_mask = pred_vis_scores > 0.5
        ba_options = pycolmap.BundleAdjustmentOptions()

        # Filter low-inlier views before BA to keep filenames aligned with cameras.
        MAX_REPROJ_ERROR   = args.max_reproj_error
        MIN_INLIER_PER_FRAME = args.min_inlier_per_frame
        proj_2d, proj_cam = project_3D_points_np(sel_verts, extrinsic, intrinsic)
        reproj_diff = np.linalg.norm(proj_2d - pred_tracks, axis=-1)
        reproj_diff[proj_cam[:, -1] <= 0] = 1e6   # proj_cam: (N, 3, V), [:, -1] = z-depths (N, V)
        reproj_ok = reproj_diff < MAX_REPROJ_ERROR
        combined  = np.logical_and(track_mask, reproj_ok)
        view_inlier_num = combined.sum(1)
        view_keep = view_inlier_num >= MIN_INLIER_PER_FRAME
        if not view_keep.all():
            print(f"  [pre-filter] dropping {(~view_keep).sum()} low-inlier views: "
                  f"{[selected[i][3] for i in np.where(~view_keep)[0]]}")
            selected     = [c for c, k in zip(selected, view_keep) if k]
            extrinsic    = extrinsic[view_keep]
            intrinsic    = intrinsic[view_keep]
            pred_tracks  = pred_tracks[view_keep]
            pred_vis_scores = pred_vis_scores[view_keep]
            track_mask   = track_mask[view_keep]

        reconstruction, valid_mask = batch_np_matrix_to_pycolmap(
            sel_verts, extrinsic, intrinsic, pred_tracks,
            np.array([512, 512]),
            masks=track_mask, max_reproj_error=MAX_REPROJ_ERROR, shared_camera=False,
            camera_type='SIMPLE_PINHOLE', min_inlier_per_frame=MIN_INLIER_PER_FRAME,
            points_rgb=None)
        pycolmap.bundle_adjustment(reconstruction, ba_options)

        pts_list  = [reconstruction.points3D[pid].xyz for pid in sorted(reconstruction.points3D)]
        pts_ba    = np.array(pts_list) if pts_list else np.zeros((0, 3), dtype=np.float64)
        pts_final = np.zeros_like(sel_verts)
        pts_final[valid_mask] = pts_ba

        # sim3: VGGT world → BA world
        # sel_verts[valid_mask]: VGGT world space
        # pts_ba               : BA world space (대응 관계)
        # Similarity: Y = s * R_a @ X + t_a.
        # Camera transform: R_eff = R_v @ R_a.T; t_eff = s*t_v - R_eff@t_a.
        # Homogeneous division cancels the scale and preserves projection.
        # defaults (overwritten inside the if block on success)
        pts_final_flame = pts_final.copy()
        ext_all_flame   = np.zeros((len(filenames_all), 3, 4))

        if valid_mask.sum() >= 4 and pts_ba.shape[0] > 0:
            # sim3 #1: VGGT world → BA world
            X   = sel_verts[valid_mask].astype(np.float64)
            Y   = pts_ba.astype(np.float64)
            mu_X, mu_Y = X.mean(0), Y.mean(0)
            Xc, Yc = X - mu_X, Y - mu_Y
            H = Xc.T @ Yc
            U, S, Vt = np.linalg.svd(H)
            R_a = Vt.T @ U.T
            if np.linalg.det(R_a) < 0:   # reflection 보정
                Vt[-1] *= -1
                R_a = Vt.T @ U.T
            sim3_s   = S.sum() / (Xc ** 2).sum()
            sim3_t   = mu_Y - sim3_s * R_a @ mu_X
            R_a_T    = R_a.T

            ext_all_ba = np.zeros_like(extrinsic_all)
            for i, ext_v in enumerate(extrinsic_all):
                R_v = ext_v[:, :3].astype(np.float64)
                t_v = ext_v[:, 3].astype(np.float64)
                R_eff = R_v @ R_a_T
                t_eff = sim3_s * t_v - R_eff @ sim3_t
                ext_all_ba[i, :, :3] = R_eff
                ext_all_ba[i, :, 3]  = t_eff

            # Preserve initial cameras transformed into the BA frame for diagnostics.
            np.savez(os.path.join(out_dir, 'cameras_ba.npz'),
                     extrinsic=ext_all_ba.astype(np.float64),
                     intrinsic=intrinsic_all,
                     filenames=np.array(filenames_all))

            # sim3 #2: BA world → FLAME canonical
            # pts_ba: BA world의 FLAME vertex 위치
            # template_vertices[valid_mask]: FLAME canonical 위치
            X2     = pts_ba.astype(np.float64)
            Y2     = template_vertices[valid_mask].astype(np.float64)
            mu_X2, mu_Y2 = X2.mean(0), Y2.mean(0)
            Xc2, Yc2 = X2 - mu_X2, Y2 - mu_Y2
            H2 = Xc2.T @ Yc2
            U2, S2, Vt2 = np.linalg.svd(H2)
            R2 = Vt2.T @ U2.T
            if np.linalg.det(R2) < 0:
                Vt2[-1] *= -1
                R2 = Vt2.T @ U2.T
            sim3_s2 = S2.sum() / (Xc2 ** 2).sum()
            sim3_t2 = mu_Y2 - sim3_s2 * R2 @ mu_X2
            R2_T    = R2.T

            # pts_final (BA world) → FLAME canonical
            pts_flame = (sim3_s2 * (R2 @ pts_final[valid_mask].T) + sim3_t2[:, None]).T
            pts_final_flame = np.zeros_like(pts_final)
            pts_final_flame[valid_mask] = pts_flame

            # cameras: BA world → FLAME canonical
            for i, ext_ba in enumerate(ext_all_ba):
                R_ba_i = ext_ba[:, :3].astype(np.float64)
                t_ba_i = ext_ba[:, 3].astype(np.float64)
                R_eff2 = R_ba_i @ R2_T
                t_eff2 = sim3_s2 * t_ba_i - R_eff2 @ sim3_t2
                ext_all_flame[i, :, :3] = R_eff2
                ext_all_flame[i, :, 3]  = t_eff2

            np.savez(os.path.join(out_dir, 'cameras_all.npz'),
                     extrinsic=ext_all_flame.astype(np.float64),
                     intrinsic=intrinsic_all,
                     filenames=np.array(filenames_all))

            # Camera rotations retained for reconstruction diagnostics.
            R_vggt = extrinsic_all[:, :, :3]  # VGGT 포즈
            R_ba   = ext_all_ba[:, :, :3]     # BA 후 포즈


        else:
            raise RuntimeError('Insufficient BA anchors for canonical alignment')

        valid_mask_mesh = valid_mask.copy()
        valid_mask_mesh[mask_indices] = 0

        # mesh reconstruction
        v_ls, _ = reconstruct_mesh_largesteps_certain_template(
            pts_final_flame, valid_mask_mesh.astype(bool),
            template_vertices, template_faces,
            weight_laplacian=1000, epochs=400, return_loss_record=True)

        # save mesh
        mesh_o3d = o3d.geometry.TriangleMesh()
        mesh_o3d.vertices  = o3d.utility.Vector3dVector(v_ls)
        mesh_o3d.triangles = o3d.utility.Vector3iVector(template_faces)
        mesh_o3d.remove_vertices_by_index(remove_indices)
        mesh_o3d.remove_degenerate_triangles()

        kept_mask = np.ones(len(uvs_array), dtype=bool)
        kept_mask[remove_indices] = False
        uvs_cur = uvs_array[kept_mask]

        result_path = os.path.join(out_dir, 'result.ply')
        o3d.io.write_triangle_mesh(result_path, mesh_o3d)

        ba_ext,ba_int=extract_extri_intri(reconstruction)
        fnames_ba=np.array([c[4] for c in selected])
        if len(ba_ext)!=len(fnames_ba):raise RuntimeError('BA camera/filename count mismatch')
        np.savez(os.path.join(out_dir,'cameras_ba_world.npz'),extrinsic=ba_ext,intrinsic=ba_int,filenames=fnames_ba)
        canonical=ba_ext.copy()
        canonical[:,:,:3]=ba_ext[:,:,:3]@R2.T
        canonical[:,:,3]=sim3_s2*ba_ext[:,:,3]-canonical[:,:,:3]@sim3_t2
        np.savez(os.path.join(out_dir,'cameras.npz'),extrinsic=canonical,intrinsic=ba_int,filenames=fnames_ba,coordinate_system='canonical_mesh')
        cameras={}
        for name,rt,k in zip(fnames_ba,canonical,ba_int):
            matrix=np.eye(4);matrix[:3]=rt
            cameras[Path(str(name)).stem]={'K':k.tolist(),'RT':matrix.tolist(),'D':[0]*5}
        if args.reference not in cameras:raise RuntimeError('Reference was rejected by BA; choose another reference')
        calibration={'coordinate_system':'canonical_mesh','extrinsic_convention':'world_to_camera','image_size':[512,512],'source':'optimized_BA','cameras':cameras}
        with open(os.path.join(out_dir,'cameras.json'),'w') as f:json.dump(calibration,f,indent=2)
        with open(os.path.join(out_dir,'canonical_transform.json'),'w') as f:json.dump({'scale':float(sim3_s2),'rotation':R2.tolist(),'translation':sim3_t2.tolist()},f,indent=2)
        # UV position map
        verts_f = np.asarray(mesh_o3d.vertices)
        faces_f = np.asarray(mesh_o3d.triangles)
        uv_pos  = make_uv_position_map(verts_f, faces_f, uvs_cur, resolution=args.resolution)
        uv_pos  = uv_pos[::-1].copy()   # UV space 상하 flip
        np.save(os.path.join(out_dir, 'uv_position_map.npy'), uv_pos)

        # uv_position_map PNG (시각화용, 유효 픽셀만 normalize)
        mask_uv = (uv_pos != 0).any(axis=-1)
        uv_vis  = np.zeros_like(uv_pos)
        if mask_uv.any():
            vmin = uv_pos[mask_uv].min(axis=0)
            vmax = uv_pos[mask_uv].max(axis=0)
            uv_vis[mask_uv] = (uv_pos[mask_uv] - vmin) / (vmax - vmin + 1e-8)
        cv2.imwrite(os.path.join(out_dir, 'uv_position_map.png'),
                    (uv_vis[..., ::-1] * 255).astype(np.uint8))

        record={'id':Path(out_dir).name,'root':'.','reference':args.reference,'cameras':'cameras.json','uv_position_map':'uv_position_map.npy','views':[{'name':Path(str(n)).stem,'image':'images/'+str(n)} for n in fnames_ba]}
        with open(os.path.join(out_dir,'sample.json'),'w') as f:json.dump(record,f,indent=2)
        import hashlib
        provenance={'settings':vars(args),'input_views':len(cam_imgs),'accepted_views':len(filenames_all),'ba_views':len(fnames_ba),'track_coordinates':'512; scaled by512/518 before BA','camera_output':'optimized BA cameras transformed to canonical mesh','template_hashes':{n:hashlib.sha256(Path(args.assets_dir,n).read_bytes()).hexdigest() for n in ['flame_template.ply','flame_template_uvs.npy','boundary_indices.pkl']}}
        with open(os.path.join(out_dir,'provenance.json'),'w') as f:json.dump(provenance,f,indent=2)
        print(f"  done: {actor_id}/{expression} -> {result_path}")

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise

print("All done.")
