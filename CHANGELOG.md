# Isaac for Healthcare - Sensor Simulation - Changelog

## Unreleased

- Added scatter, persistence and sharpening to the X-ray simulator's realism settings
  (`post_processing.realism.scatter_fraction`, `scatter_sigma_mm`, `persistence`,
  `sharpen_amount`, `sharpen_sigma_px`). All are off by default, which leaves images
  unchanged, and are saved in a preset only when set. Persistence applies to
  `render_cine()` and `stream()`; each call starts clean
- Added X-ray tube settings to the X-ray simulator: `beam.kvp`, `beam.mas` and
  `beam.filtration_mm_al`. With realism enabled they set the quantum noise from the photons
  that reach each detector pixel, in place of `poisson_photons`. Not set by default, which
  leaves images unchanged
- Added energy-dependent attenuation to the X-ray simulator: with `beam.energy_dependent`, soft
  tissue, bone, iodine and catheter follow the tube spectrum, so contrast falls as `beam.kvp`
  rises. Needs a volume preprocessed with the `physical` HU-to-μ preset. Off by default
- Added automatic exposure control, `beam.aec_target_photons` with `beam.aec_max_mas`, in place of
  a fixed `beam.mas`; `Frame.mas` holds the exposure of each frame
- `render_frame()`, `render_cine()` and `stream()` take `absorbers`, such as a catheter or a
  contrast-filled vessel, and attenuate the beam before scatter, noise and exposure control

- `CatheterAttenuation.line_integral_batch` integrates many catheters, each along its own projection, in one kernel launch and one upload, for a simulator rendering one frame per environment.

- Fixed `CatheterAttenuation` and `VesselAttenuation` for a detector ray lying in the plane where
  two segments meet: it was counted in both, or through rounding in neither, which drew a line
  twice as dark or missing across a catheter or vessel. It is now split between the two. A ray
  lying in the plane of a free end sees half the thickness, or less where the end segment is
  shorter than 0.02 mm. Only rays passing a node within 0.01 mm of its plane change. Where a catheter bends, the narrow wedge its flat-ended spans leave remains

- The ultrasound web example `examples/server.py` now reads its phantom and probes from JSON
  files: `--phantom` (objects as OBJ meshes or boxes, built-in materials, initial pose) and
  `--probes` default to `examples/configs/phantoms/abdomen.json` and
  `examples/configs/probes.json`, which serve the same abdomen scene as before; `--host` and
  `--port` set the address. `examples/configs/phantoms/multi_cube.json` is a liver cube holding
  water, fat, muscle and bone cubes that needs no mesh download, and `build_and_run.sh` passes
  arguments after the port to the example, e.g.
  `./build_and_run.sh examples/server.py 8000 --phantom examples/configs/phantoms/multi_cube.json`.
  See "Use your own phantom" in the ultrasound README
- Added `SlangDiffDRRRenderer.render_batch`, which renders one DRR per pose in a single
  dispatch. `as_torch=True` on the CUDA device returns a `torch.Tensor` read on the GPU,
  with no host copy. Added `SlangDiffDRRConfig.hardware_sampling` (off by default) for
  forward renders. It samples the volume once per ray step through the texture unit, in place
  of eight point fetches. Gradients still use the software path.
  `examples/benchmark_render.py` times both changes
- Removed the `i4h` CLI wrapper. Run the X-ray simulator through its Python examples,
  the `xray-simulator` config-file launcher or its Dockerfile, and the ultrasound
  simulator through `build_and_run.sh`
- Fixed X-ray DICOM loading applying RescaleSlope and RescaleIntercept twice, which
  left series with a nonzero intercept offset in HU (1024 HU low for the common
  -1024 intercept). Delete preprocessed caches (`mu_volume.npy` and `metadata.json`)
  built from DICOM before this fix and preprocess again: `PreprocessedVolume.load` and
  the demo reuse an existing cache without re-reading the source. NIfTI and synthetic
  caches are not affected
- Fixed the X-ray simulator example docs and Dockerfile header: the folder is
  `xray-simulator`, the example scripts cache to `xray-simulator/output/cache` (not
  `/tmp/fluoro_cache`), and the Docker demo command now runs the demo into the mount
- The ultrasound Docker guide's "Download mesh data" step now gives the command: it copies
  the meshes the image already contains into the mounted checkout, so `examples/server.py`
  finds `mesh/Tumor1.obj`
- Fixed X-ray `stream()` with `output.save_to_disk` writing every frame to
  `frame_0000.<format>`, which kept only the last frame. It now writes one
  `frame_NNNN.<format>` file per yielded frame, as `render_cine()` does
- Fixed X-ray `stream()` realism reusing the same noise field on every frame with a fixed
  seed. It now advances the seed per frame like `render_cine()`, changing noisy stream
  output after frame zero while keeping repeated streams reproducible. The output docs
  also explain stale files, single-frame overwrites and unbounded stream disk usage
- The ultrasound Docker guide now builds in `.venv-docker/` and `build-docker/`, so the host
  build in the same tree (`.venv/`, `build-release/`) works before or after it, and
  `docker build` no longer copies either build into the image. The ultrasound guides say
  how to clean a tree built by an earlier version of the Docker guide
- Ultrasound native extensions are now installed into each Python environment instead of
  the shared source tree, so host and container builds also stay separate with the same
  Python ABI. Remove legacy `ultrasound_simulator/ray_sim_python*.so` files and reinstall
  in both environments. The Docker image defaults subsequent installs to `build-docker/`
- The ultrasound bare-metal guide now builds the C++ example in `build-cpp/`. It used
  `build-release/`, which `pip install -e` also builds in, so the C++ configure could fail
  after `pip install -e` and `pip install -e` failed after the C++ build. In a tree built
  by the earlier guide, run `rm -rf build-release` before reinstalling

## Version 0.6.0

- `i4h` CLI minor update to pin CLI to a specific commit for reproducibility

## Version 0.5.0

- Fluoro simulator API and rendering pipeline
- `i4h` CLI with support for fluoro simulator and ultrasound raytracing
- UX improvements

## Version 0.4.0

- Contact awareness for ultrasound probe
- `pip install` support for building the raytracing simulator
- GitHub workflow for building the ultrasound raytracing simulator

## Version 0.3.0

- Getting started tutorial
- Technical description of the ultrasound simulator
- Docker build instructions

## Version 0.2.0

- Phased array and linear probe geometries
- CUDA-based speckle noise filter
- Frequency-dependent attenuation

## Version 0.1.0

- Initial ultrasound raytracing simulator
- Probe configuration with setters and pose definition
- Example applications and server example
