# Isaac for Healthcare - Sensor Simulation - Changelog

## Unreleased

- `CatheterAttenuation.line_integral_batch` integrates many catheters, each along its own projection, in one kernel launch and one upload, for a simulator rendering one frame per environment.

- The ultrasound web example `examples/server.py` now reads its phantom and probes from JSON
  files: `--phantom` (objects as OBJ meshes or boxes, built-in materials, initial pose) and
  `--probes` default to `examples/configs/phantoms/abdomen.json` and
  `examples/configs/probes.json`, which serve the same abdomen scene as before; `--host` and
  `--port` set the address. `examples/configs/phantoms/multi_cube.json` is a liver cube holding
  water, fat, muscle and bone cubes that needs no mesh download, and `build_and_run.sh` passes
  arguments after the port to the example, e.g.
  `./build_and_run.sh examples/server.py 8000 --phantom examples/configs/phantoms/multi_cube.json`.
  See "Use your own phantom" in the ultrasound README
- Fixed the ultrasound simulator blurring a frame with a filter built for the previous probe.
  Switching between the shipped linear and phased probes, or changing the F-number or speed of
  sound, now gives the same image as a new simulator
- Fixed the ultrasound elevational blur using a distance between the planes that came from the
  probe frequency. It now uses the real one, `elevational_height / num_el_samples`, with the same
  2 mm blur width. Images of probes with more than one elevational sample change, for the shipped
  probes hardly visibly, also without a probe switch. Probes with one elevational sample are not
  affected
- Fixed the ultrasound lateral blur being 0.65 times as wide, at the probe face, as the lateral
  resolution of the probe (wavelength x F-number). Images of the linear, curvilinear and phased probes change
  visibly; regenerate stored reference images. Radial probes have no lateral blur and do not change
- Fixed the length of the ultrasound pulse depending on the scan depth: the axial blur assumed a
  sample every 0.0385 mm, not every `t_far / (buffer_size - 1)` mm, so at the default 180 mm the
  pulse was 1.14 times too long. Its wavelength now also follows the speed of sound of the probe.
  Images of every probe change visibly when the blur is on; regenerate stored reference images
- Fixed the ultrasound depth gain reaching only 0.44 of its value at the default scan depth. It is
  now 0.7 dB per cm up to 28 dB at 40 cm at every scan depth and constant beyond. Images of every
  probe, radial included and with the blur off, get brighter with depth (up to 7 dB at 180 mm), or
  darker for scan depths below 79 mm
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
