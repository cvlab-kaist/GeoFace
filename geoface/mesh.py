"""Reconstruct a canonical face mesh from a UV position map, without fitting."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def load_topology(path):
    with np.load(path, allow_pickle=False) as data:
        uv = np.asarray(data['uv'], dtype=np.float64)
        faces = np.asarray(data['faces'])
        if str(data['position_map_v_axis']) != 'down':
            raise ValueError('Expected UV v to increase along position-map rows')
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all() or np.any((uv < 0) | (uv > 1)):
        raise ValueError('UV coordinates must be finite N x 2 values in [0,1]')
    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError('Expected integer triangle indices')
    if faces.size == 0 or faces.min() < 0 or faces.max() >= len(uv):
        raise ValueError('Faces do not index this UV topology')
    return uv, faces.astype(np.int64)


def sample_vertices(position_map, uv, template, max_boundary_distance=4.):
    field = np.asarray(position_map, dtype=np.float64)
    template = np.asarray(template)
    if field.ndim != 3 or field.shape[-1] != 3 or field.shape != template.shape:
        raise ValueError('Position map and template must be matching H x W x 3 arrays')
    if not np.isfinite(field).all() or not np.isfinite(template).all():
        raise ValueError('Non-finite position map or template')
    height, width = field.shape[:2]
    valid = np.any(template != 0, axis=-1)
    if not valid.any():
        raise ValueError('Template has no foreground')
    # Rasterization uses texel centers; the saved atlas already includes its vertical flip.
    points = uv * [width, height] - .5
    base = np.floor(points).astype(int)
    fraction = points - base
    vertices = np.zeros((len(uv), 3), dtype=np.float64)
    total = np.zeros(len(uv), dtype=np.float64)
    for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        x, y = base[:, 0] + dx, base[:, 1] + dy
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        x, y = x.clip(0, width-1), y.clip(0, height-1)
        weight = ((fraction[:, 0] if dx else 1-fraction[:, 0]) *
                  (fraction[:, 1] if dy else 1-fraction[:, 1]))
        weight *= inside & valid[y, x]
        vertices += field[y, x] * weight[:, None]
        total += weight
    supported = total > 1e-12
    vertices[supported] /= total[supported, None]
    # Renormalize valid neighbors; snap unsupported boundary vertices only within four pixels.
    missing = ~supported
    if missing.any():
        ys, xs = np.nonzero(valid)
        distance, index = cKDTree(np.column_stack([xs, ys])).query(points[missing])
        if np.any(distance > max_boundary_distance):
            raise ValueError('UV topology is outside template support; check topology and atlas orientation')
        vertices[missing] = field[ys[index], xs[index]]
    return vertices, int(missing.sum())


def write_ply(path, vertices, faces):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write(f'element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n')
        f.write(f'element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        np.savetxt(f, vertices, fmt='%.9g')
        np.savetxt(f, np.column_stack([np.full(len(faces), 3), faces]), fmt='%d')


def export_mesh(position_map, template, topology, output):
    uv, faces = load_topology(topology)
    vertices, snapped = sample_vertices(position_map, uv, template)
    write_ply(output, vertices, faces)
    return {'vertices': len(vertices), 'triangles': len(faces), 'boundary_snapped_vertices': snapped,
            'coordinate_system': 'canonical_mesh', 'sampling': 'foreground-normalized bilinear',
            'output': str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uv-map', required=True)
    parser.add_argument('--template', required=True)
    parser.add_argument('--topology', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(export_mesh(np.load(args.uv_map, allow_pickle=False),
                      np.load(args.template, allow_pickle=False), args.topology, args.output))


if __name__ == '__main__':
    main()
