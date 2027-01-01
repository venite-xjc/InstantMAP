# Third-party notices

InstantMAP's original code is available under the [Apache License 2.0](LICENSE).
The notices below cover the full project. The standalone SfM and ZipDepth
archives contain only their respective components. Third-party code, model
weights and datasets retain their own terms.

## Source included in the distribution

**[CudaSift](https://github.com/Celebrandil/CudaSift/tree/ed5ef54c67354959e3d5fa829d30de5b278b4d62)**
is copyright © 2017 Mårten Björkman, distributed under the
[MIT License](https://github.com/Celebrandil/CudaSift/blob/ed5ef54c67354959e3d5fa829d30de5b278b4d62/LICENSE).
The full and SfM archives include the source and complete license in
`runtime/fast/gpu/vendor/`, plus the modified HIP source copy and complete
license in `runtime/fast/hip/gpu/vendor/`. The local copy omits per-image timing prints.
`runtime/fast/gpu/selected.cuh` adapts the descriptor kernel for selected
features and includes the MIT notice. `runtime/fast/gpu/graph.cu` integrates
the detector into the batched feature pipeline.

**[InstantGS](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2)**
is distributed under [Apache-2.0](https://github.com/jonggul2/InstantGS/blob/e2a14b9df502f1dc5222d28f2b1e26707de389a2/LICENSE).
The license text is reproduced in the root `LICENSE`. InstantMAP's integration
uses the InstantGS training interfaces in `runtime/stream/refresh/scratch.cpp`
and `runtime/stream/onlinegs/refresh.cpp` and the COLMAP point layout in
`runtime/fast/export_model.py`. The InstantPGSR build scripts contain source
fragments used to match and extend the pinned version's rasterizer and trainer.

## Components obtained during setup

- The full installer fetches the pinned InstantGS source separately and builds
  its headless extensions. InstantPGSR applies its plane and depth changes to
  a local build copy. The release archives exclude upstream checkouts, those
  generated sources and compiled extensions.
- The optional depth installer fetches
  [ZipDepth](https://github.com/fabiotosi92/ZipDepth/tree/91f3fd21e131641f51e8d35736d1958350180e3a)
  and verifies `zipdepth_base.pth`. The repository contains an
  [MIT license](third_party/licenses/ZipDepth.txt), copyright © 2026 Fabio Tosi.
  The source archives contain the InstantMAP adapter and setup tools. Obtain
  the model from its publisher and check the terms for your intended use.
- Python packages, including [PyCOLMAP](https://github.com/colmap/colmap),
  OpenCV and PyTorch, are installed separately. See the installation instructions
  for the selected build. The NVIDIA [CUDA Toolkit](https://docs.nvidia.com/cuda/eula/index.html)
  and optional [TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/sla/)
  have separate license agreements. Check dependency notices before
  redistributing a binary build or environment.

## Research references and benchmarks

The [InstantSfM](https://github.com/cre185/InstantSfM) comparison and the
[PGSR](https://github.com/zju3dv/PGSR) plane formulation refer to external
research. InstantMAP ships its own SfM solver and implements the geometry
channels on top of InstantGS. The installer does not fetch either reference
implementation. The original [InstantSfM license](https://github.com/cre185/InstantSfM/blob/d3e599e1a42b4c5a806a84d9f383e1005d25f61b/LICENSE)
is CC BY-NC 4.0. The [PGSR license](https://github.com/zju3dv/PGSR/blob/de24f1a38b350387e8d8fe381b2cd70c1ae946e7/LICENSE.md)
restricts use of that implementation to educational, research and non-profit
purposes. Reproducing the learned camera baselines requires separately obtained
[VGGT-μ](https://github.com/davnords/vggt-mu) or
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega) software and weights.

The Garden workbench examples and the Garden, Bonsai and Kitchen point-cloud
gallery show reconstructions from **[Mip-NeRF 360](https://jonbarron.info/mipnerf360/)**,
by Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan and
Peter Hedman (CVPR 2022). The 15-scene 3DGS gallery
also includes reconstructions from [DTU](https://roboimagedata.compute.dtu.dk/)
and the Building and Rubble scenes from [Mega-NeRF’s Mill 19 dataset](https://meganerf.cmusatyalab.org/).
The benchmark tables also report results on [ETH3D](https://www.eth3d.net/datasets),
[KITTI](https://www.cvlibs.net/datasets/kitti/) and
[7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/).
The home screen uses `frontend/garden.bin`, a downsampled and quantized
visualization of the Garden sparse reconstruction from
[Mip-NeRF 360](https://jonbarron.info/mipnerf360/) by Barron et al.
The release contains measurements and visualizations. Obtain input datasets
from their respective providers. The code license grants no rights to the
underlying datasets or third-party imagery.
