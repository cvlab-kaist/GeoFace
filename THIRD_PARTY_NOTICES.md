# Third-party components

GeoFace builds on the following projects. External libraries are cloned separately into `external/`; see [installation](docs/dependencies.md). Attribution and license texts for adapted code and integration patches are retained.

| Component | Usage | Source / license notice |
| --- | --- | --- |
| MVGenMaster and Hugging Face diffusers | Diffusion models, camera conditioning and pipelines | `licenses/MVGenMaster-Apache-2.0.txt` and source headers |
| CAMEO | Attention alignment utilities | https://github.com/cvlab-kaist/CAMEO |
| VGGTFace | Multiview reconstruction and UV rasterization | `licenses/VGGTFace-MIT.txt` |
| VGGT | Geometry and camera prediction | `external/VGGTFace/third_party/vggt/LICENSE.txt` |
| Robust Video Matting | External portrait matting model | User-provided RVM source and weights |

Pixel3DMM, facer/FaRL, largesteps, FLAME assets, base model weights and datasets are external dependencies and retain their respective terms. They are obtained separately. Stable Diffusion 2.1 model weights use CreativeML Open RAIL++-M terms, separately from the source-code licenses.

## References

- MVGenMaster: https://github.com/ewrfcas/MVGenMaster
- CAMEO: https://github.com/cvlab-kaist/CAMEO
- VGGT: https://github.com/facebookresearch/vggt
