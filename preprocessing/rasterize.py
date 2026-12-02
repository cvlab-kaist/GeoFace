"""VGGTFace barycentric rasterizer (MIT). Caller flips rows for saved convention."""
import numpy as np

def make_uv_position_map(vertices, faces, uvs, resolution=256):
    H = W = resolution
    uv_map = np.zeros((H, W, 3), dtype=np.float32)
    uv_px = np.stack([uvs[:, 0] * W, (1.0 - uvs[:, 1]) * H], axis=1)
    for face in faces:
        i0, i1, i2 = face
        uv0, uv1, uv2 = (uv_px[i0], uv_px[i1], uv_px[i2])
        p0, p1, p2 = (vertices[i0], vertices[i1], vertices[i2])
        x_min = max(0, int(np.floor(min(uv0[0], uv1[0], uv2[0]))))
        x_max = min(W - 1, int(np.ceil(max(uv0[0], uv1[0], uv2[0]))))
        y_min = max(0, int(np.floor(min(uv0[1], uv1[1], uv2[1]))))
        y_max = min(H - 1, int(np.ceil(max(uv0[1], uv1[1], uv2[1]))))
        if x_min > x_max or y_min > y_max:
            continue
        xs = np.arange(x_min, x_max + 1, dtype=np.float32) + 0.5
        ys = np.arange(y_min, y_max + 1, dtype=np.float32) + 0.5
        xx, yy = np.meshgrid(xs, ys)
        denom = (uv1[1] - uv2[1]) * (uv0[0] - uv2[0]) + (uv2[0] - uv1[0]) * (uv0[1] - uv2[1])
        if abs(denom) < 1e-08:
            continue
        w0 = ((uv1[1] - uv2[1]) * (xx - uv2[0]) + (uv2[0] - uv1[0]) * (yy - uv2[1])) / denom
        w1 = ((uv2[1] - uv0[1]) * (xx - uv2[0]) + (uv0[0] - uv2[0]) * (yy - uv2[1])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        pos = w0[..., None] * p0 + w1[..., None] * p1 + w2[..., None] * p2
        uv_map[y_min:y_max + 1, x_min:x_max + 1][inside] = pos[inside]
    return uv_map
