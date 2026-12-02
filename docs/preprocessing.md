# UV position map construction

For white-background image preparation, first run the optional [RVM matting step](matting.md). It saves composites and alpha masks without changing image coordinates. The face parsing below selects geometry correspondences and does not replace portrait matting.

Reconstruction requires a CUDA GPU and the upstream Pixel3DMM UV predictor, VGGTFace/VGGT weights, facer with its FaRL face parser, pycolmap and largesteps. Install `requirements-preprocess.txt` plus the dependencies required by the upstream Pixel3DMM project in a separate environment when necessary. The broad reconstruction dependency ranges are not a clean-environment lockfile. Clone the external sources and apply the GeoFace patches as described in [external dependencies](dependencies.md). VGGT is loaded from `external/VGGTFace/third_party/vggt`.

Provide these licensed template assets under `--assets-dir`:

- `flame_template.ply`: canonical template mesh.
- `flame_template_uvs.npy`: UV coordinates matching that template's vertex ordering.
- `boundary_indices.pkl`: compatible mouth/boundary indices used by the fitting pipeline.
- `flame_template_face_uv_position_map_512.npy`: matching face-only XYZ template used by the training loader (not needed by reconstruction itself).

These files are not redistributed here. Use the exact topology, UV layout and canonical scale associated with the checkpoint. A different FLAME template is not automatically interchangeable. Checkpoint and template pickle files must come from trusted sources.

## Steps

1. Read synchronized images, center-crop each view, predict Pixel3DMM UV coordinates using horizontal-flip ensembling, and obtain face parsing masks. Reject views without usable facial predictions; put the requested reference first.
2. Predict initial multiview geometry and cameras with VGGT. Export the cropped RGBs at 512×512. The UV predictions are on a 518×518 grid; convert their image tracks to 512×512 before combining them with the 512-pixel intrinsics.
3. Build per-view template correspondences using five nearest UV neighbors, inverse-distance weights and the per-view 70th-percentile neighbor-distance filter. Initialize 3D candidates using multiview reprojection error.
4. Run bundle adjustment, with default maximum reprojection error 8 pixels and at least 256 inliers per retained view. Require observations in multiple views and reject unusable reconstructions. The selected reference must remain in the BA reconstruction.
5. Align geometry to the canonical FLAME template and fit the subdivided template using the inherited vertex and Laplacian losses. Transform the **optimized BA cameras** using the same global similarity as the mesh.
6. Rasterize triangle-interpolated canonical XYZ into the UV atlas at texel centers. Preserve the inherited vertical orientation and final vertical flip. Background stays zero; the rasterizer does not fill holes. Store a float32 `.npy` map separately from its color visualization.

Outputs include `images/`, the fitted mesh, `uv_position_map.npy`, `cameras.npz`, `cameras.json`, `sample.json`, `canonical_transform.json` and `provenance.json`. `cameras.npz` and `cameras.json` contain optimized cameras in the canonical mesh frame; `cameras_ba_world.npz` retains the pre-canonical BA cameras. Provenance records arguments, view counts and template hashes.

Use all available synchronized views for reconstruction. The intended dataset settings are 27 views for RenderMe and 16 for NeRSemble; the accepted count can decrease after filtering. Six training target views are sampled from accepted calibrated views, not used as a restriction on reconstruction.
