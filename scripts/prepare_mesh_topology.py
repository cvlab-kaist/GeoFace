"""Pack user-provided, matching FLAME mesh/UV assets; does not redistribute them."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh', required=True, help='Face-only subdivided canonical PLY')
    parser.add_argument('--uv', required=True, help='Per-vertex UV coordinates matching the PLY ordering')
    parser.add_argument('--output', required=True, help='Output .npz; keep licensed assets outside Git')
    args = parser.parse_args()
    import numpy as np
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(args.mesh)
    uv = np.load(args.uv, allow_pickle=False)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if not len(vertices) or uv.shape != (len(vertices), 2) or not len(faces):
        raise ValueError('Template mesh and per-vertex UV counts do not match')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if output.suffix != '.npz':
        parser.error('Output must have .npz extension')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, uv=uv, faces=faces.astype(np.int64), rest_vertices=vertices,
             position_map_v_axis='down')
    print(output)


if __name__ == '__main__':
    main()
