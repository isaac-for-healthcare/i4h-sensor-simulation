# X-ray Preset Schema & API

Presets are versioned JSON or YAML documents describing an X-ray/fluoroscopy simulator
configuration. They cover modality, beam, geometry, detector, and post-processing,
and can also store HU preprocessing, output, and metrics settings. The
[v1 JSON Schema](../xray_simulator/schemas/preset-v1.schema.json) is bundled with the
Python package and uses JSON Schema Draft 2020-12.

## Load, edit, save, and render

Install the base package with `pip install -e ./xray-simulator` from the repository
root. Reading, validating, and saving presets does not import a GPU backend.
Rendering still requires the usual [Slang installation](../README.md#installation).

Run the following from `xray-simulator/`:

```python
from xray_simulator import SimulatorConfig

config = SimulatorConfig.from_preset("examples/presets/fluoroscopy.yaml")
config = config.with_geometry(detector_width_px=256, detector_height_px=256)
saved_path = config.save_preset("custom-preset.json")
assert SimulatorConfig.from_preset(saved_path) == config
```

Pass the result directly to the rendering API with a preprocessed volume:

```python
from xray_simulator import Pose, PreprocessedVolume, SimulatorConfig, xray_simulator

volume = PreprocessedVolume.load("/path/to/preprocessed/cache")
config = SimulatorConfig.from_preset("custom-preset.json")
simulator = xray_simulator(volume, config=config)
frame = simulator.render_frame(pose=Pose.ap())
```

The [fluoroscopy example](../examples/presets/fluoroscopy.json) enables noise and blur
with dark dense structures. The [radiograph example](../examples/presets/radiograph.json)
disables realism and displays dense structures brightly. Both use `modality: "xray"`.
Equivalent YAML files are provided for
[fluoroscopy](../examples/presets/fluoroscopy.yaml) and
[radiography](../examples/presets/radiograph.yaml). These are illustrative simulation
settings, not calibrated scanner protocols. The optional [launcher](cli.md) accepts
any of these files through `--config`.

## API contract

| API | Result and behavior |
| --- | --- |
| `SimulatorConfig.from_preset(path)` | Read a UTF-8 `.json`, `.yaml`, or `.yml` file, validate it, fill v1 defaults, and return a `SimulatorConfig`. |
| `config.save_preset(path)` | Validate the configuration, write all settings including defaults (the optional detector, tube, exposure control, scatter, persistence and sharpening fields only when set), and return an absolute `Path`. |
| `SimulatorConfig.from_dict(data)` | Validate a JSON-compatible dictionary and fill defaults without modifying the input. |
| `config.to_dict()` | Return a fresh JSON-compatible dictionary with all fields explicit, except `detector.pixel_spacing_y_mm`, `detector.principal_point_px` and the tube, exposure control, scatter, persistence and sharpening fields, which appear only when set; display windows are arrays. |
| `xray_simulator.get_preset_schema()` | Return a fresh dictionary containing the bundled v1 schema, also available in installed wheels. |

Paths accept `str` or `pathlib.Path`. File APIs select JSON or YAML from the
`.json`, `.yaml`, or `.yml` extension (case-insensitive). Both formats use the same
schema, defaults, and semantic validation. YAML uses a safe data-only loader and
rejects duplicate/non-string keys, custom object tags, merge keys, multiple
documents, and values that cannot be represented in JSON. Saving validates before writing, then
atomically replaces the destination, preserving an existing file's permission bits.
New files use owner-only permissions. If copying the permissions fails, saving
raises the file-system error and leaves the original file intact.
Saving through a symbolic link follows the link (including relative links and
link chains) and atomically replaces its target, keeping the links intact.
Other symbolic links to the same target therefore see the updated preset. Hard links
are not preserved: the replacement is a new file, so other hard links to the old file
keep the previous content. A link to a
missing file creates that target; the target's parent directory must already
exist. The temporary file is created beside the resolved target so replacement
stays on the same filesystem. The supplied path's extension selects the format,
and its absolute path is returned without resolving the links.
Malformed documents, duplicate keys, unsupported versions, and invalid values raise
`ValueError`; validation messages identify the relevant field or section. File
loading also includes the preset path in validation errors. File-system failures
such as a missing file or unwritable directory retain their usual `OSError` types.

For dictionary-based applications:

```python
from xray_simulator import SimulatorConfig, get_preset_schema

document = SimulatorConfig().to_dict()
document["detector"]["width_px"] = 1024
config = SimulatorConfig.from_dict(document)
schema = get_preset_schema()
```

## Structure and defaults

The six required top-level fields are `schema_version`, `modality`, `beam`,
`geometry`, `detector`, and `post_processing`. Nested fields may be omitted; the
API fills their defaults from the versioned schema. This is a complete minimal preset:

```json
{
  "schema_version": 1,
  "modality": "xray",
  "beam": {},
  "geometry": {},
  "detector": {},
  "post_processing": {}
}
```

Its configuration matches `SimulatorConfig()` today. The schema stores the v1
defaults explicitly so loading v1 documents does not depend on future dataclass
defaults. Saving expands defaults, except for the newer fields listed under
[Detector](#detector), which are saved only when set. Unknown keys are rejected at every
level, including keys for settings the current renderer does not implement.

All numbers must be finite. Booleans do not count as numbers or integers, and
numeric strings are not coerced. Following JSON Schema semantics, numbers with no
fractional part (for example `512.0`) are accepted for integer fields and converted
to Python integers when constructing detector dimensions or the random seed.

### Modality and version

| Field | Type / allowed value | Required |
| --- | --- | --- |
| `schema_version` | Integer `1` | Yes |
| `modality` | String `"xray"`, covering fluoroscopy and radiography | Yes |

The API rejects unsupported versions and modalities. Fluoroscopy versus radiograph
appearance is selected by `post_processing.display.polarity`. Ultrasound is outside
this schema. Future incompatible formats must use a new schema version.

### Beam

`beam` maps to `XrayPhysics` and the renderer's Beer-Lambert intensity model,
`I = i0 * exp(-integral(mu ds))`.

| Field | Type / constraint | Default | Meaning |
| --- | --- | --- | --- |
| `i0` | Number > 0 | `1.0` | Unattenuated intensity, in arbitrary intensity units. |
| `step_mm` | Number > 0 | `0.5` | Ray-marching integration step in millimeters. Smaller steps increase sampling work. |
| `kvp` | 40 ≤ number ≤ 150, or `null` | `null` | Tube voltage in kV. Set together with `mas` or `aec_target_photons`; with `energy_dependent` it may stand alone. |
| `mas` | Number > 0, or `null` | `null` | Tube current-time product of one frame, in mAs. Needs `kvp`. |
| `filtration_mm_al` | 0.5 ≤ number ≤ 50 | `2.5` | Total tube filtration, in mm of aluminum. A value other than the default needs `kvp`. |
| `energy_dependent` | Boolean | `false` | Attenuate each material along the tube spectrum, so contrast depends on `kvp`. Needs `kvp` and the `physical` HU-to-μ preset. |
| `aec_target_photons` | Number > 0, or `null` | `null` | Automatic exposure control in place of `mas`: mean photons per pixel behind the tissue in the image center. Set together with `aec_max_mas`. |
| `aec_max_mas` | Number > 0, or `null` | `null` | Highest mAs per frame the exposure control may use. |

`kvp`, `mas` and `filtration_mm_al` describe the X-ray tube. With realism enabled, they set
the quantum noise: the tube spectrum gives the photons that reach each detector pixel with
nothing in the beam, in proportion to `mas` and to the pixel area, and falling with the
square of the source-to-detector distance. The volume attenuates that count, and each pixel
draws from a Poisson distribution. The relative noise therefore follows `1 / sqrt(mas)`.
Realism that is not enabled skips this noise, and the simulator warns about it, as it does for
the scatter, persistence and sharpening settings. The
settings replace `poisson_photons`; setting both is an error.

- Without `energy_dependent` the mean intensity does not change: it stays with `i0`, which is not
  a dose or tube-voltage setting. At very low counts the display range can clip the noise, which shifts the displayed mean.
- Without `energy_dependent`, `kvp` and `filtration_mm_al` change the photon count and the beam
  quality, not the contrast of tissue, bone or iodine: the attenuation comes from the HU-to-μ
  mapping alone.
- The tube has a tungsten anode with a 12° angle and constant potential. The central-ray value
  is used for the whole detector, without heel effect. The detector is ideal: it counts every
  photon, so real noise is higher at the same `mas`.

`xray_simulator.beam` returns the values behind this: `photons_per_pixel()`,
`tube_spectrum()` and `half_value_layer_mm_al()`. The half-value layers agree within 5% with
the ones NIST measured for its M40 to M120 beams (procedure RPD-P-03, version 4.70). The
absolute photon count comes from the SpekPy model and was not compared with a measurement.

#### Energy-dependent attenuation

With `energy_dependent`, each frame sums over the tube spectrum, and every material follows its
own NIST mass attenuation curve. Contrast then falls as `kvp` rises, bone hardens the beam, and
iodine is most visible when the spectrum lies just above its K-edge at 33.2 keV. 10 mm of
cortical bone in 200 mm of water has this contrast behind 2.5 mm of aluminum:

| | 60 kV | 80 kV | 100 kV | 120 kV |
| --- | ---: | ---: | ---: | ---: |
| `energy_dependent: true` | 53.5% | 41.2% | 34.7% | 30.9% |
| `energy_dependent: false`, `physical` | 32.9% | 32.9% | 32.9% | 32.9% |

- The volume is split into soft tissue and bone along the `physical` curve: soft tissue up to
  0 HU, a mixture up to 1500 HU, bone above. Soft tissue attenuates like water of the same
  density. Iodine or metal inside the scan cannot be told apart from bone and counts as bone; add
  them as [absorbers](../README.md#extra-absorbers-and-vessel-contrast) instead, which name their
  material. A catheter is nitinol with a tungsten marker.
- Every material keeps its attenuation at 60 keV, the energy of the `physical` curve, except
  injected iodine, see below. The spectrum is reduced to a few energies, which reproduced its
  transmission within 0.5% on 20,000 random mixed paths at each of 91 tube settings. Paths longer
  than about 68 cm of soft tissue use the full spectrum.
- The iodine of a `VesselContrast` follows from its concentration in mg/mL. Without
  `energy_dependent` it comes from the HU-to-μ curve, which at 60 mg/mL gives about 12% less
  attenuation at 60 keV.
- Open beam stays at `i0`: `kvp` and `mas` change contrast and noise, not the brightness of air.
- A frame renders the volume twice, once per tissue, and sums the spectrum on the CPU, so it
  takes longer. `render_batch`, tensors and gradients are not supported; `simulator.renderer`
  raises an error.
- `mas` may stay `null`, which leaves out the noise of the tube settings.

#### Automatic exposure control

`aec_target_photons` and `aec_max_mas` replace a fixed `mas`. Each frame gets the mAs at which
that many photons per pixel, on average, pass the tissue in the central fifth of the detector's
width and height. Pixels that transmit 99% or more are open beam and do not count;
contrast and devices count as tissue. If the center
holds no tissue, all tissue in the frame counts. The exposure stops at `aec_max_mas`, where a
thick patient gets a noisier image. `Frame.mas` holds the exposure used. It is chosen for each
frame alone, from the primary signal before scatter, and does not change `kvp`. It works with and
without `energy_dependent`.

Volume paths, patient orientation, acquisition poses, and cine timing are supplied
through their existing APIs separately from a configuration preset. HU-to-μ mapping
is configured by the optional `preprocessing` section.

### Geometry

`geometry` maps to the distance fields of `CarmGeometry`.

| Field | Type / constraint | Default | Unit |
| --- | --- | --- | --- |
| `source_to_detector_mm` | Number > 0 | `1020.0` | mm, source-to-detector distance (SDD) |
| `source_to_isocenter_mm` | Number > 0 and < SDD | `510.0` | mm, source-to-isocenter distance (SID) |

The API checks `SID < SDD` after filling defaults. Magnification at the isocenter
is `SDD / SID`; view orientation and translation are supplied as a `Pose` at render time.

### Detector

| Field | Type / constraint | Default | Meaning |
| --- | --- | --- | --- |
| `width_px` | Integer ≥ 1 | `512` | Columns; maps to `CarmGeometry.detector_width_px`. |
| `height_px` | Integer ≥ 1 | `512` | Rows; maps to `CarmGeometry.detector_height_px`. |
| `pixel_spacing_mm` | Number > 0 | `0.5` | Horizontal pixel pitch in mm, also vertical unless `pixel_spacing_y_mm` is set; maps to `CarmGeometry.pixel_spacing_mm`. |
| `pixel_spacing_y_mm` | Number > 0 or `null` | `null` | Vertical pixel pitch in mm; `null` uses `pixel_spacing_mm`. Maps to `CarmGeometry.pixel_spacing_y_mm`. |
| `principal_point_px` | `[column, row]` numbers or `null` | `null` | Where the ray perpendicular to the detector lands; `null` is the detector center. Maps to `CarmGeometry.principal_point_px`. |

Physical detector width and height are pixel count multiplied by pixel spacing.
Rendered arrays have shape `(height_px, width_px)`.
Saved presets include `pixel_spacing_y_mm` and `principal_point_px` only when they are set,
so a preset that uses neither still loads on earlier releases; one that sets either needs
this release or newer. The scatter, persistence and sharpening fields of
`post_processing.realism`, and the tube fields of `beam`, follow the same rule: each is saved only when it differs from its default.

### Post-processing: realism

`post_processing.realism` maps to `RealismSettings`. When enabled, the existing
pipeline adds scatter, draws the photon noise of the `beam` tube settings, applies gain and bias, clips negative intensity, adds Poisson
noise, adds Gaussian noise with nonnegative clipping, applies Gaussian blur, adds the
persistence of earlier frames, then sharpens. Display
mapping follows realism. When disabled, all realism operations are skipped.

| Field | Type / constraint | Default | Meaning |
| --- | --- | --- | --- |
| `enabled` | Boolean | `false` | Enable this stage. |
| `gain` | Number ≥ 0 | `1.0` | Intensity multiplier. |
| `bias` | Number | `0.0` | Offset in intensity units. |
| `poisson_photons` | Number ≥ 0 | `0.0` | Expected photon count at intensity **1**, not at `i0`; zero disables Poisson noise. Not combinable with `beam.mas` or `beam.aec_target_photons`. |
| `gaussian_sigma` | Number ≥ 0 | `0.0` | Additive noise standard deviation in intensity units; zero disables it. |
| `blur_sigma_px` | Number ≥ 0 | `0.0` | Gaussian blur standard deviation in pixels; zero disables it. |
| `seed` | Integer ≥ 0 or `null` | `0` | Random seed, or fresh randomness when null. |
| `scatter_fraction` | 0 ≤ number < 1 | `0.0` | Scatter share `S / (P + S)` of the signal of the whole frame; zero disables scatter. |
| `scatter_sigma_mm` | Number > 0 | `30.0` | Gaussian standard deviation of the scatter haze, in mm at the detector. |
| `persistence` | 0 ≤ number < 1 | `0.0` | Share of the previous frame, before sharpening, kept in each cine or stream frame; zero disables it. |
| `sharpen_amount` | Number ≥ 0 | `0.0` | Unsharp-mask strength; zero disables sharpening. |
| `sharpen_sigma_px` | Number > 0 | `1.0` | Gaussian standard deviation of the unsharp mask, in pixels. |

Scatter mixes the primary image `P` with a broad blur of itself,
`(1 - scatter_fraction) * P + scatter_fraction * blur(P)`. A detail much smaller than
`scatter_sigma_mm` keeps `1 - scatter_fraction` of its contrast, and shadows of dense
structures fill in. The fraction holds for the whole frame; in a shadow, where little of
the primary beam is left, the scatter share is higher. The total signal is held constant (within 0.2%),
as exposure control does, so a flat field and the display range do not move. With the tube
settings, the exposure therefore stands for the exposure of primary and scatter together: raising
`scatter_fraction` trades primary photons for scattered ones and adds none. The frame is
mirrored at the detector border. This is an approximation: the haze does
not depend on patient thickness, beam energy or an antiscatter grid, and the default
width is illustrative.

Persistence is a recursive temporal filter,
`out[n] = (1 - persistence) * in[n] + persistence * out[n-1]`, on the detector signal before sharpening, so an object that moved
away leaves `persistence ** k` of its contrast after `k` frames. It covers both detector
lag and the temporal noise filter of a fluoroscopy system. The value applies per frame,
not per second: choose it for the frame rate you simulate. Each `render_cine()` or
`stream()` call starts clean, and `render_frame()` is a single exposure, so persistence
does not affect it.

Sharpening adds `sharpen_amount` times the difference between the frame and its blurred
copy, then clips at zero. It steepens edges, with overshoot beside them, raises noise and
leaves flat areas unchanged.

Scatter and sharpening need `scipy`, an install requirement of the package; if it cannot
be imported they raise `ImportError`.

The realism implementation creates a random generator for each frame. Each
`render_frame()` call uses `seed` itself, so repeated calls with the same seed
repeat the noise realization. `render_cine()`, `stream()` and the launcher draw
frame `i` of a sequence with `seed + i`, starting again at frame 0 on each call,
so a fixed seed reproduces the complete sequence while giving its frames
independent draws. With `persistence` set, the frames themselves are correlated.

Because frame `i` uses `seed + i`, runs whose seeds differ by less than their
frame count share noise draws at an offset: frame 1 with seed 10 matches frame 0
with seed 11 at the same pose. Space the seeds of runs meant to be independent at
least one sequence length apart.

### Post-processing: display

`post_processing.display` maps to `DisplaySettings`.

| Field | Type / constraint | Default | Meaning |
| --- | --- | --- | --- |
| `polarity` | `"fluoro"` or `"diagnostic"` | `"fluoro"` | Dense structures dark or bright, respectively. |
| `scaling` | `"log"`, `"transmission"`, `"window"`, or `"per_frame"` | `"log"` | Intensity-to-display mapping. |
| `log_window` | Two numbers `[low, high]`, 0 ≤ low < high | `[0.0, 6.0]` | Dimensionless optical-depth interval for log scaling. |
| `window` | Two numbers `[low, high]`, 0 ≤ low < high ≤ 1 | `[0.0, 1.0]` | Transmission interval for window scaling. |
| `gamma` | Number > 0 | `1.0` | Display gamma; values above one brighten midtones. |

Log scaling uses `-ln(I / i0)`. Transmission scaling uses `I / i0`; window scaling
stretches the chosen transmission interval. Per-frame scaling uses each frame's
minimum and maximum, so it can change brightness across a cine sequence. Both
window pairs are validated even when their scaling mode is inactive. See
[Image Appearance](architecture-and-api.md#image-appearance) for the display model.

The appearance alias `"xray"` from `SimulatorConfig.for_appearance()` is serialized
as the canonical polarity `"diagnostic"`. The preset format accepts only canonical
polarities. Deprecated `physics.normalize` and `physics.invert` are not preset
fields; saving a legacy configuration resolves them into effective display settings
and emits the existing deprecation warning. Loading sets the legacy flags to `None`.

### HU preprocessing

`preprocessing` maps to `config.preprocessing`, a `PreprocessingSettings` instance.
Pass it to `VolumePreprocessor` when preparing raw CT data:

```python
from xray_simulator import SimulatorConfig, VolumePreprocessor, xray_simulator

config = SimulatorConfig.from_preset("examples/presets/fluoroscopy.yaml")
volume = VolumePreprocessor.from_nifti(
    "ct.nii.gz", settings=config.preprocessing
).preprocess()
simulator = xray_simulator(volume, config=config)
```

`xray_simulator` receives an attenuation volume and does not reapply preprocessing.
The config-file launcher passes these settings automatically for raw input and
rejects nondefault preprocessing settings with a cached attenuation volume.

| Field | Type / constraint | Default | Meaning |
| --- | --- | --- | --- |
| `preprocessing.clip_hu` | Boolean | `true` | Clip HU before mapping to attenuation. |
| `preprocessing.hu_clip_min` | Number < upper bound | `-1024` | Lower clipping bound in HU. |
| `preprocessing.hu_clip_max` | Number > lower bound | `3071` | Upper clipping bound in HU. |
| `preprocessing.hu_to_mu.hu_min` | Number < `hu_max` | `-1000` | Lower HU endpoint of a linear ramp. |
| `preprocessing.hu_to_mu.hu_max` | Number > `hu_min` | `3000` | Upper HU endpoint. |
| `preprocessing.hu_to_mu.mu_min` | Number ≥ 0 | `0.0` | Attenuation at/below the lower endpoint, in mm⁻¹. |
| `preprocessing.hu_to_mu.mu_max` | Number ≥ 0 | `0.02` | Attenuation at/above the upper endpoint, in mm⁻¹. |
| `preprocessing.hu_to_mu.window_center` | Number; requires `window_width` | — | Alternative ramp center in HU. |
| `preprocessing.hu_to_mu.window_width` | Number > 0; requires `window_center` | — | Alternative ramp width in HU. |
| `preprocessing.hu_to_mu.control_points` | At least two `[HU, mu]` pairs | — | Piecewise-linear curve with strictly increasing HU and nonnegative attenuation. |

Choose ramp endpoints, window/level (optionally with `mu_min`/`mu_max`), or control
points. Conflicting definitions are rejected. Saving a window/level definition
normalizes it to ramp endpoints; control-point definitions retain their knots.
Clipping bounds must be ordered even when clipping is disabled.

For example, this optional section changes soft-tissue contrast:

```yaml
preprocessing:
  clip_hu: true
  hu_to_mu:
    window_center: 100
    window_width: 800
    mu_min: 0
    mu_max: 0.02
```

The Python equivalent is
`config.with_preprocessing(hu_to_mu=HuToMuMapping.from_window_level(100, 800))`.
Import `HuToMuMapping` from `xray_simulator`.

### Optional runtime settings

These top-level fields can be omitted entirely. They allow a preset to preserve
all supported `SimulatorConfig` settings.

| Field | Type / constraint | Default | Meaning |
| --- | --- | --- | --- |
| `backend` | `"slang"` | `"slang"` | Rendering backend; not initialized by preset loading. |
| `output.save_to_disk` | Boolean | `false` | Save rendered frames automatically: `render_cine()` and `stream()` write `frame_NNNN.<format>` per frame, numbered from `0000` on each call; each `render_frame()` call writes `frame_0000.<format>`, replacing the previous one, including a sequence's first file. Older higher-numbered files are not removed; use a new `output_dir` for each call. Unbounded streams write files for as long as they run. |
| `output.output_dir` | Nonempty string or `null` | `null` | Destination directory; a string is required when `save_to_disk` is true. |
| `output.format` | `"png"`, `"npy"`, or `"npz"` | `"png"` | Frame file format. |
| `output.keep_in_gpu` | Boolean | `false` | Existing `OutputSettings` flag; actual residency follows renderer capabilities. |
| `output.keep_intensity` | Boolean | `false` | Retain intensity before display mapping for later remapping. |
| `metrics.enabled` | Boolean | `false` | Enable metrics collection. |
| `metrics.track_fps` | Boolean | `true` | Track frame rate when metrics are enabled. |
| `metrics.track_gpu_usage` | Boolean | `true` | Track GPU usage when metrics are enabled. |
| `metrics.track_jitter` | Boolean | `true` | Track frame-time jitter when metrics are enabled. |

`output` maps to `OutputSettings`; `metrics` maps to `MetricsSettings`. Relative
output directories are interpreted against the process working directory, just as
with a manually constructed config, rather than the preset's directory. A Python
`Path` output directory is saved as a JSON string and loaded as a string. Loading a
preset creates no output directories and writes no frames.

## Validation outside Python

Use the bundled schema with a Draft 2020-12 validator for field types, allowed keys,
ranges, and required sections. For example:

```python
import json
from jsonschema import Draft202012Validator
from xray_simulator import SimulatorConfig, get_preset_schema

with open("custom-preset.json", encoding="utf-8") as stream:
    document = json.load(stream)
Draft202012Validator(get_preset_schema()).validate(document)
config = SimulatorConfig.from_dict(document)  # Fill defaults and check field relationships.
```

Standard schema validators do not insert defaults. Portable JSON Schema also does
not express `SID < SDD` or compare the two window entries; these checks run in the
Python API together with HU clipping and transfer-function ordering checks. The API additionally rejects non-finite values, and the file loader
rejects duplicate keys that a typical JSON parser would silently overwrite. Use
`SimulatorConfig.from_preset()` for complete file validation before rendering.
