# External source installation

Follow the pinned clone and setup commands in the [README](../README.md) before running training, inference or reconstruction. `external.lock.json` records the tested upstream commits and hashes of patched files. `external/` is ignored by Git; only GeoFace integration patches are tracked.

```text
GeoFace/
├── external/
│   ├── MVGenMaster/       # my_diffusers and src.modules
│   ├── CAMEO/             # attention alignment heads, losses and cache utilities
│   ├── VGGTFace/          # reconstruction helpers; includes third_party/vggt
│   ├── pixel3dmm/         # optional: UV prediction for reconstruction
│   └── RobustVideoMatting/ # optional: foreground matting
├── patches/
├── external.lock.json
└── scripts/setup_external.py
```

The first three clones are checked by `setup_external.py`. Do not substitute newer upstream revisions without revalidating the patches and pipeline. The setup script checks all clone revisions before applying patches, and rejects conflicting modifications instead of overwriting them. Use `python scripts/setup_external.py --check` to verify the pinned revisions and patched-file hashes without editing them. GeoFace imports these libraries directly from their clone directories; copying their source into GeoFace is unnecessary.

## Optional preprocessing sources

For multiview UV reconstruction:

```bash
git clone https://github.com/SimonGiebenhain/pixel3dmm.git external/pixel3dmm
```

Follow Pixel3DMM's installation and model-download instructions and install `requirements-preprocess.txt` in the reconstruction environment. Pass `--pixel3dmm-src external/pixel3dmm/src` to `preprocess.py`. The reconstruction environment also needs facer/FaRL and largesteps as described by VGGTFace. These optional dependencies are not version-pinned by `external.lock.json`; use a compatible upstream environment. VGGTFace's nested VGGT source is used directly, so a separate VGGT clone is unnecessary. Obtain model checkpoints and matching FLAME assets separately; source cloning does not install weights.

For portrait matting:

```bash
git clone https://github.com/PeterL1n/RobustVideoMatting.git external/RobustVideoMatting
```

Obtain the MobileNetV3 checkpoint from that project, then pass `--rvm-root external/RobustVideoMatting` and `--checkpoint weights/rvm/rvm_mobilenetv3.pth` to the [matting command](matting.md). Optional source locations can also be supplied as absolute paths to existing installations.

## GeoFace patches

- `MVGenMaster.patch`: differentiable Q/K caching and joint RGB/geometry inference, including the learned UV ray token.
- `CAMEO.patch`: the per-view one-hot target head used by GeoFace's alignment loss.
- `VGGTFace.patch`: reconstruction helper import paths and pycolmap compatibility.

Original libraries and their license files remain inside their clones. Attribution for adapted GeoFace code and patches is listed in [third-party notices](../THIRD_PARTY_NOTICES.md).
