# UV position map to face mesh

Full inference with `--geometry-vae` now writes `face.ply` by default, in addition to RGBs and UV arrays. Provide a matching `mesh_topology_path` in the YAML or `--mesh-topology PATH`. To intentionally decode UV without a mesh, use `--skip-mesh`. RGB/latent-only inference still uses `--latents-only`.

## Prepare licensed topology locally

The tested template has 5,282 vertices and 10,275 triangular faces. The face-only subdivided PLY and per-vertex UV array must have exactly the same vertex ordering. The base 1,372-vertex template is not interchangeable with this topology.

```bash
python scripts/prepare_mesh_topology.py \
  --mesh assets/flame/flame_template_face.ply \
  --uv assets/flame/flame_result_uvs.npy \
  --output assets/flame/face_topology.npz
```

This preparation command needs Open3D; inference and mesh export require only NumPy/SciPy for mesh operations. The resulting bundle contains `uv`, `faces`, `rest_vertices` and `position_map_v_axis`. It remains a licensed template asset and is ignored by Git.

For an existing decoded map:

```bash
python -m geoface.mesh \
  --uv-map outputs/example/uv_position_map.npy \
  --template assets/flame/flame_template_face_uv_position_map_512.npy \
  --topology assets/flame/face_topology.npz \
  --output outputs/example/face.ply
```

## Coordinate and sampling convention

The saved position map already includes the reconstruction pipeline's vertical flip. For sampling, UV v increases down the array rows; there is no additional flip. UV coordinates map to pixel-center coordinates `(u*W - 0.5, v*H - 0.5)`. Bilinear weights are normalized over the template's valid foreground to prevent averaging boundary vertices with zero background. A vertex with no valid bilinear neighbors can use the nearest foreground texel within four pixels; more distant vertices raise an error indicating incompatible assets.

All template vertices and triangular connections are retained. `face.ply` stores canonical XYZ and no texture. It represents the face surface, not a closed full head: eye/mouth openings and the outer boundary belong to the template. No smoothing, hole filling, outlier removal, expression fitting or FLAME fitting is performed. Consequently decoded noise and collapsed triangles can remain; inspect the result before production meshing. `generation.json` records the topology size and any boundary fallback count.

A roundtrip using the template position map itself yielded mean vertex error 0.000193, 95th percentile 0.000636 and maximum 0.004438 in stored canonical units. These are not millimeter values and do not measure reconstruction accuracy on a subject.
