# Validation and scope

The release preparation was tested locally with Python 3.10, PyTorch 2.5.1, diffusers 0.29.2, transformers 4.30.2 and accelerate 0.30.1 on CUDA GPUs. Tests use local upstream weights and licensed assets; neither is included in Git.

## Completed checks

- Four synthetic unit tests: exact delta subtraction including background, image-resize intrinsics and camera schema rejection, bidirectional alignment backpropagation to both Q and K, negative image coordinate exclusion, and projection-preserving conversion of optimized BA cameras. Some tests check more than one property.
- Compilation and CLI help for the preprocessing, training and inference entry points.
- Synthetic 512-pixel training with one reference, one target and one geometry stream: one optimizer step with gradient checkpointing and both alignment losses, checkpoint save, reload, and two-step RGB/geometry-latent inference.
- The original Ours 50K research checkpoint loaded strictly in the new entry point and completed two-step inference. This is a checkpoint compatibility check, not a quality evaluation.
- A real RenderMe sample with 27 synchronized input views completed reconstruction, canonical BA camera export, mesh fitting and UV rasterization. All 27 views were retained for that sample.
- The resulting sample passed the shared data loader's validation and completed one optimizer step with the default six target RGB views and one geometry stream. Losses were finite: RGB 0.572962, geometry 0.177772, UV→RGB 74.707375, RGB→UV 13.384967; weighted total 2.512580. These initialization smoke-test losses do not establish model quality.
- The in-the-wild shell example completed 50-step inference on two prepared samples (Any3DAvatar `in4`, Reface `006`) with the original Ours 50K checkpoint, six target cameras, guidance 2.0 and seed 123. Face appearance and left/right view changes were visually inspected; +40°/+60° separation was limited. These are qualitative checks, not measured pose accuracy. Camera preparation and scope are described in [the wild example](in_the_wild.md).
- Original research files matched their recorded hashes; the website files matched the backup, except for the intentionally expanded README.

## Matting validation

The RVM adapter was run on one 2048×2048 Any3DAvatar image and a two-image Reface folder on CUDA. It saved same-size RGB composites and 8-bit alpha masks; original image preservation was checked by SHA-256 for the single-image run. Original/alpha/composite panels were visually inspected. Small synthetic checks covered PNG-name collisions, recursive path mapping, independent recurrent states and white-background compositing. These checks do not establish segmentation quality across a dataset; the source and weights remain external dependencies.

## Differences from historical scripts

This is a reorganized implementation with an explicit shared dataset schema. It is not a claim of a bitwise reproduction of historical training runs.

- Reconstruction rescales UV tracks from 518 to 512 pixels before BA, matching the exported intrinsics. It exports the optimized `cameras.npz` cameras after the mesh's canonical similarity, instead of using the unoptimized camera export as training calibration.
- Projection checks reject negative floating-point pixel coordinates before token indexing. Integer truncation previously could place a slightly negative projection inside the first token cell.
- The release loader uses an explicit manifest, declared camera conventions and crop-calibrated images. Default `batch_size: 1` is per process; set batch size and gradient accumulation for the intended training schedule.
- A separately trained geometry decoder is explicitly required to turn the geometry latent into XYZ. The standard RGB decoder is not used as a fallback.

## Not yet established

Full training convergence, paper-metric reproduction, multi-process training and a clean-machine dependency installation have not been tested in this release tree. Reconstruction was tested in the existing research environment, which already contains Pixel3DMM and its dependencies. Its requirements file is not a complete environment lockfile. The recovered geometry VAE and UV-to-mesh export have now been tested locally; this does not establish quantitative scan accuracy.

## Full geometry release integration

Recovered the full VAE state from the decoder-only 10K training checkpoint and exported it as a standard diffusers AutoencoderKL with strict state-dict loading. A full 50-step Ours 50K wild inference produced six target RGBs, residual/absolute UV maps, and a face PLY with 5,282 vertices and 10,275 triangles. All decoded coordinates were finite; absolute UV equaled delta plus template exactly. The mesh was visually inspected from front and side views. It retains the face-only template topology without smoothing; four near-zero-area triangles occurred in the inspected sample, so it is not claimed to be production-ready or watertight. Two additional synthetic tests check UV pixel-center sampling, foreground-boundary normalization, topology export and rejection of non-finite maps.

A second 50-step wild inference also completed using the exported `unet.safetensors` checkpoint plus the exported geometry VAE. It wrote RGBs, both UV arrays and the 5,282-vertex face mesh, exercising the release model format rather than the historical pickle format.

## External dependency integration

The external-clone layout was checked with the revisions in `external.lock.json`. All six contract tests passed, and a real RenderMe sample completed one optimizer step with six target views, gradient checkpointing and both alignment losses. Its losses matched the earlier local-source run. A 50-step Ours 50K inference using the exported diffusion and geometry weights produced exactly the same RGB pixels, geometry latent, delta UV and absolute UV arrays as the earlier local-source run with the same inputs and seed. Imports were checked to resolve to `external/MVGenMaster` and `external/CAMEO`. Setup and verification can be repeated without applying patches twice. These checks used existing Python environments, not a clean-machine installation.

The external VGGTFace/VGGT integration also completed reconstruction of the 27-view RenderMe sample, including mesh fitting, finite UV position-map output and canonical camera/manifest export.
