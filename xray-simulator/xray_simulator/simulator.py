# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Main Xray Simulator class.

This module provides the xray_simulator class - the primary interface for
generating simulated fluoroscopy (X-ray) images from preprocessed CT volumes.
"""

from __future__ import annotations

import time
import warnings
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Sequence

import numpy as np

from .absorbers import Absorber, DetectorRays, SpectralAbsorber
from .beam import automatic_exposure_mas, photons_per_pixel, photons_per_pixel_per_mas
from .config import DisplaySettings, SimulatorConfig, resolve_display_settings
from .display import apply_display, calibrate_display
from .geometry import (
    clinical_angles_to_rotation,
    rotation_to_clinical_angles,
    view_frame_warning,
    view_rotation,
    volume_center_xyz_mm,
)
from .spectral import spectral_transmission, split_soft_tissue_and_bone
from .volume import PreprocessedVolume

if TYPE_CHECKING:
    from .rendering.realism import PersistenceState


def _as_display_settings(appearance: str | DisplaySettings) -> DisplaySettings:
    """Accept either a preset name or explicit settings."""
    if isinstance(appearance, DisplaySettings):
        return appearance
    return DisplaySettings.preset(appearance)


@dataclass
class Pose:
    """6-DOF pose for C-arm positioning.

    Rotations follow the ZXY Euler convention of the renderer, in which the beam travels
    along the C-arm's local +Z axis. See :mod:`xray_simulator.geometry` for how the world
    axes relate to patient anatomy; the classmethods here are the recommended way to reach
    a radiographic view, since the identity pose is an axial projection rather than a
    clinical one.

    Attributes:
        rotation: Euler angles (rx, ry, rz) in radians.
        translation: Translation (tx, ty, tz) in mm, displacing the isocenter from the
            center of the volume.
        view: Optional label describing an anatomically meaningful view, e.g. "AP" or
            "LAO 30 / CRAN 20". Set by the presets below and carried through to rendered
            frames. It does not affect geometry, but its presence tells the simulator the
            pose is only meaningful for a volume in the canonical patient frame.
    """

    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    view: str | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "Pose":
        """Create from dictionary."""
        return cls(
            rotation=tuple(d.get("rotation", (0.0, 0.0, 0.0))),
            translation=tuple(d.get("translation", (0.0, 0.0, 0.0))),
            view=d.get("view"),
        )

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "rotation": list(self.rotation),
            "translation": list(self.translation),
            "view": self.view,
        }

    @classmethod
    def ap(cls, translation: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> "Pose":
        """Anteroposterior view: beam enters the front, patient left on the viewer's right."""
        return cls(rotation=view_rotation("ap"), translation=translation, view="AP")

    @classmethod
    def pa(cls, translation: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> "Pose":
        """Posteroanterior view: beam enters the back, as with a tube under the table."""
        return cls(rotation=view_rotation("pa"), translation=translation, view="PA")

    @classmethod
    def lateral(
        cls,
        side: str = "left",
        translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> "Pose":
        """Lateral view, named by the side the detector is on.

        Args:
            side: "left" or "right".
            translation: Isocenter offset in mm.

        Returns:
            Pose for the requested lateral view.

        Raises:
            ValueError: If side is neither "left" nor "right".
        """
        key = side.strip().lower()
        if key not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right'; got {side!r}")
        return cls(
            rotation=view_rotation(f"lateral_{key}"),
            translation=translation,
            view=f"{key.capitalize()} lateral",
        )

    @classmethod
    def from_clinical_angles(
        cls,
        primary_deg: float = 0.0,
        secondary_deg: float = 0.0,
        translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> "Pose":
        """Build a pose from cath-lab C-arm angles, relative to the PA view.

        Args:
            primary_deg: LAO/RAO angle in degrees, positive toward LAO.
            secondary_deg: CRAN/CAUD angle in degrees, positive toward cranial.
            translation: Isocenter offset in mm.

        Returns:
            Pose for the requested angulation.
        """
        primary_label = "LAO" if primary_deg >= 0 else "RAO"
        secondary_label = "CRAN" if secondary_deg >= 0 else "CAUD"
        return cls(
            rotation=clinical_angles_to_rotation(primary_deg, secondary_deg),
            translation=translation,
            view=(
                f"{primary_label} {abs(primary_deg):g} / "
                f"{secondary_label} {abs(secondary_deg):g}"
            ),
        )

    def clinical_angles(self) -> tuple[float, float]:
        """Report this pose as (LAO/RAO, CRAN/CAUD) degrees relative to the PA view."""
        return rotation_to_clinical_angles(self.rotation)


@dataclass
class Frame:
    """A rendered fluoroscopy frame.

    Attributes:
        image: 2D numpy array of pixel values (H, W), float32 in [0, 1].
        pose: The pose at which this frame was rendered.
        frame_idx: Frame index in a sequence (0 for single frames).
        timestamp_ms: Render timestamp in milliseconds.
        intensity: Pre-display intensity, kept when ``OutputSettings.keep_intensity`` is set,
            which is what allows :meth:`with_appearance` to switch modes after rendering.
        i0: Incident beam intensity the render used, needed to interpret ``intensity``.
        mas: Exposure of the frame in mAs, None without tube settings. The automatic exposure
            control was at its limit when this equals ``XrayPhysics.aec_max_mas``.
    """

    image: np.ndarray
    pose: Pose
    frame_idx: int = 0
    timestamp_ms: float = 0.0
    intensity: np.ndarray | None = None
    i0: float = 1.0
    mas: float | None = None

    def with_appearance(self, appearance: str | DisplaySettings) -> "Frame":
        """Return the same render shown in another mode, e.g. fluoroscopy as an X-ray.

        Args:
            appearance: Preset name (``"fluoro"``, ``"xray"``, ...) or explicit settings.

        Returns:
            A new Frame with the remapped image; the original is unchanged.

        Raises:
            ValueError: If the intensity was not kept, or the preset name is unknown.
        """
        if self.intensity is None:
            raise ValueError(
                "this frame did not keep its intensity, so it cannot be remapped; render "
                "with SimulatorConfig.with_output(keep_intensity=True), or switch modes "
                "before rendering with simulator.set_appearance(...)"
            )

        settings = _as_display_settings(appearance)
        return replace(self, image=apply_display(self.intensity, settings, i0=self.i0))

    def save(self, path: str | Path) -> None:
        """Save the frame as an 8-bit grayscale PNG, an NPY array, or a compressed NPZ.

        The format follows the suffix: ``.png``, ``.npy``, or ``.npz`` (array key ``image``).

        Raises:
            ValueError: If the suffix is not one of the supported formats.
            ImportError: If a PNG is requested and Pillow is not installed.
        """
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix not in (".png", ".npy", ".npz"):
            raise ValueError(f"unsupported frame format {path.suffix!r}; use .png, .npy, or .npz")
        path.parent.mkdir(parents=True, exist_ok=True)

        if suffix == ".npy":
            np.save(path, self.image)
        elif suffix == ".npz":
            with path.open("wb") as file:
                np.savez_compressed(file, image=self.image)
        else:
            self._save_png(path)

    def _save_png(self, path: Path) -> None:
        """Save as 8-bit grayscale PNG."""
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "PNG output requires Pillow; install the cli extra "
                "(pip install -e './xray-simulator[cli]') or save as .npy/.npz"
            ) from exc
        img = np.clip(self.image, 0.0, 1.0)
        u8 = (img * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(u8).save(path)


@dataclass
class CineSequence:
    """A sequence of rendered fluoroscopy frames.

    Attributes:
        frames: List of Frame objects.
        fps: Frames per second.
    """

    frames: list[Frame]
    fps: float = 30.0

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> Frame:
        return self.frames[idx]

    def __iter__(self) -> Iterator[Frame]:
        return iter(self.frames)

    def save_all(self, output_dir: str | Path, format: str = "png") -> list[Path]:
        """Save all frames to disk.

        Args:
            output_dir: Directory to save frames.
            format: Output format ("png", "npy", or "npz").

        Returns:
            List of saved file paths.
        """
        if format.lower() not in ("png", "npy", "npz"):
            raise ValueError(f"unsupported frame format {format!r}; use png, npy, or npz")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths = []
        for frame in self.frames:
            path = output_dir / f"frame_{frame.frame_idx:04d}.{format}"
            frame.save(path)
            paths.append(path)

        return paths

    def to_numpy(self) -> np.ndarray:
        """Return all frames as a numpy array (N, H, W)."""
        return np.stack([f.image for f in self.frames], axis=0)


@dataclass
class SimulatorMetrics:
    """Performance metrics from the simulator.

    Attributes:
        fps: Average frames per second.
        frame_times_ms: List of individual frame render times.
        gpu_memory_mb: GPU memory usage in MB (if available).
        gpu_utilization: GPU utilization percentage (if available).
        jitter_ms: Frame timing jitter (std dev of frame times).
    """

    fps: float = 0.0
    frame_times_ms: list[float] = None
    gpu_memory_mb: float | None = None
    gpu_utilization: float | None = None
    jitter_ms: float = 0.0

    def __post_init__(self):
        if self.frame_times_ms is None:
            self.frame_times_ms = []

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "fps": self.fps,
            "avg_frame_time_ms": np.mean(self.frame_times_ms) if self.frame_times_ms else 0.0,
            "jitter_ms": self.jitter_ms,
            "gpu_memory_mb": self.gpu_memory_mb,
            "gpu_utilization": self.gpu_utilization,
        }


class xray_simulator:
    """Main fluoroscopy simulator class.

    This class provides the primary interface for generating simulated X-ray
    images from preprocessed CT volumes using GPU-accelerated Slang DiffDRR rendering.

    Features:
    - Single frame rendering
    - Cine sequence generation
    - Real-time streaming
    - Performance metrics collection
    - Realism post-processing (noise, blur)
    - Differentiable rendering (gradients via Slang autodiff)

    Example:
        >>> from xray_simulator import xray_simulator, SimulatorConfig, PreprocessedVolume
        >>>
        >>> # Load preprocessed volume
        >>> volume = PreprocessedVolume.load("/tmp/fluoro_cache")
        >>>
        >>> # Create simulator
        >>> config = SimulatorConfig()
        >>> simulator = xray_simulator(volume, config)
        >>>
        >>> # Render single frame
        >>> frame = simulator.render_frame(rotation=(0, 0, 0), translation=(0, 0, 0))
        >>>
        >>> # Render cine sequence
        >>> poses = [Pose(rotation=(i * 0.01, 0, 0)) for i in range(100)]
        >>> cine = simulator.render_cine(poses, fps=30)
    """

    def __init__(
        self,
        volume: PreprocessedVolume,
        config: SimulatorConfig | None = None,
    ):
        """Initialize the fluoroscopy simulator.

        Args:
            volume: Preprocessed CT volume (μ values).
            config: Simulator configuration. Uses defaults if not provided.
        """
        self._volume = volume
        self._config = config or SimulatorConfig()
        self._display = resolve_display_settings(self._config.physics, self._config.display)
        self._renderer = None
        self._metrics = SimulatorMetrics()
        self._frame_times = deque(maxlen=100)  # Rolling window for FPS
        self._frame_warning_issued = False
        # Renderers of the soft tissue and of the bone, in place of _renderer
        self._material_renderers: dict[str, Any] = {}
        physics = self._config.physics
        self._photons_per_mas = 0.0
        if physics.counts_photons:
            self._photons_per_mas = photons_per_pixel_per_mas(physics, self._config.geometry)
            # Reject an exposure that cannot be counted now, not at the first frame.
            highest = physics.mas if physics.mas is not None else physics.aec_max_mas
            photons_per_pixel(replace(physics, mas=highest, aec_target_photons=None, aec_max_mas=None), self._config.geometry)
            if not self._config.realism.enabled:
                warnings.warn(
                    "the exposure (mas or aec_target_photons) only sets the image noise, which needs "
                    "realism.enabled=True",
                    UserWarning,
                    stacklevel=2,
                )

        realism = self._config.realism
        if not realism.enabled:
            unused = [name for name in ("scatter_fraction", "persistence", "sharpen_amount") if getattr(realism, name) > 0]
            if unused:
                warnings.warn(f"{', '.join(unused)}: no effect without realism.enabled=True", UserWarning, stacklevel=2)

        # Initialize the renderer
        self._init_renderer()

    def _init_renderer(self) -> None:
        """Initialize the Slang DiffDRR rendering backend."""
        if self._config.physics.energy_dependent:
            soft_tissue, bone = split_soft_tissue_and_bone(self._volume)
            # Unit intensity, so that the line integral is the logarithm of what comes back.
            self._material_renderers = {
                "soft_tissue": self._create_renderer(soft_tissue, i0=1.0),
                "bone": self._create_renderer(bone, i0=1.0),
            }
        else:
            self._renderer = self._create_renderer(self._volume.mu_volume, i0=self._config.physics.i0)

    def _create_renderer(self, mu_volume: np.ndarray, i0: float) -> Any:
        """Create a renderer for one volume with the configured C-arm."""
        cfg = self._config

        try:
            from xray_simulator.rendering.diffdrr_slang_renderer import SlangDiffDRRConfig, SlangDiffDRRRenderer

            # The renderer hands back raw intensity; polarity and scaling are applied by
            # the display stage so that realism sees physical values.
            slang_cfg = SlangDiffDRRConfig(
                det_height_px=cfg.geometry.detector_height_px,
                det_width_px=cfg.geometry.detector_width_px,
                pixel_spacing_mm=cfg.geometry.pixel_spacing_mm,
                pixel_spacing_y_mm=cfg.geometry.pixel_spacing_y_mm,
                detector_offset_xy_mm=cfg.geometry.detector_offset_xy_mm,
                source_to_detector_mm=cfg.geometry.source_to_detector_mm,
                source_to_isocenter_mm=cfg.geometry.source_to_isocenter_mm,
                step_mm=cfg.physics.step_mm,
                i0=i0,
                normalize=False,
                invert=False,
            )

            return SlangDiffDRRRenderer(
                mu_volume=mu_volume,
                spacing_zyx_mm=self._volume.spacing_zyx_mm,
                origin_xyz_mm=self._volume.metadata.origin_xyz_mm or (0.0, 0.0, 0.0),
                cfg=slang_cfg,
                voxel_to_world_mm=self._volume.metadata.voxel_to_lps_mm,
            )

        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize Slang DiffDRR renderer: {e}\n"
                "Make sure slangpy is installed: pip install slangpy"
            ) from e

    def render_frame(
        self,
        rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        pose: Pose | None = None,
        absorbers: Iterable[Absorber] = (),
    ) -> Frame:
        """Render a single fluoroscopy frame.

        With ``output.save_to_disk`` on, the frame is also written to
        ``<output_dir>/frame_0000.<format>``, so each call replaces the file the previous
        call wrote. :meth:`render_cine` and :meth:`stream` write one file per frame.

        Realism noise is drawn with ``realism.seed`` itself, so under a fixed seed every call
        repeats the same noise realization. Use :meth:`stream` or :meth:`render_cine` for a
        sequence whose frames get their own noise, or a ``None`` seed for fresh noise on
        every call.

        Each call is an exposure of its own, so ``realism.persistence`` has no effect here:
        there is no previous frame. :meth:`render_cine` and :meth:`stream` apply it.

        Args:
            rotation: Euler angles (rx, ry, rz) in radians.
            translation: Translation (tx, ty, tz) in mm.
            pose: Alternative to rotation/translation. If provided, overrides them.
            absorbers: Objects outside the volume, such as a catheter or a contrast-filled
                vessel, see :mod:`xray_simulator.absorbers`. They attenuate the beam before
                exposure control, scatter and noise. Their positions are in the world frame of the volume.

        Returns:
            Rendered Frame object.
        """
        if pose is None:
            pose = Pose(rotation=rotation, translation=translation)

        self._check_view_frame(pose)
        frame = self._render_pose(pose, absorbers=absorbers)
        self._autosave(frame)
        return frame

    def _render_intensity(self, pose: Pose, absorbers: Iterable[Absorber] = ()) -> np.ndarray:
        """Render the intensity that reaches the detector, before exposure, realism and display."""
        absorbers = tuple(absorbers)
        geometry = self._config.geometry
        rays = None
        if absorbers:
            rays = DetectorRays.for_pose(
                pose.rotation,
                pose.translation,
                self.volume_center_xyz_mm,
                source_to_detector_mm=geometry.source_to_detector_mm,
                source_to_isocenter_mm=geometry.source_to_isocenter_mm,
                width=geometry.detector_width_px,
                height=geometry.detector_height_px,
                pixel_spacing_mm=geometry.pixel_spacing_mm,
                pixel_spacing_y_mm=geometry.pixel_spacing_y_mm,
                detector_offset_xy_mm=geometry.detector_offset_xy_mm,
            )

        physics = self._config.physics
        if not physics.energy_dependent:
            image = self._renderer.render(pose.rotation, pose.translation)
            if rays is None:
                return image
            total = sum(self._detector_image(absorber.line_integral(rays)) for absorber in absorbers)
            return (image * np.exp(-total)).astype(np.float32)

        paths = {}
        for name, renderer in self._material_renderers.items():
            transmission = renderer.render(pose.rotation, pose.translation)
            paths[name] = -np.log(np.maximum(transmission, np.finfo(np.float32).tiny))
        for absorber in absorbers:
            if not isinstance(absorber, SpectralAbsorber):
                raise TypeError(
                    f"energy_dependent needs to know the materials of {type(absorber).__name__}; "
                    "give it an attenuation_by_material(rays) method"
                )
            for name, path in absorber.attenuation_by_material(rays).items():
                paths[name] = paths.get(name, 0.0) + self._detector_image(path)
        return physics.i0 * spectral_transmission(paths, physics.kvp, physics.filtration_mm_al)

    def _detector_image(self, image: np.ndarray) -> np.ndarray:
        """Check what absorbers returned and drop the environment axis of a vessel."""
        geometry = self._config.geometry
        shape = (geometry.detector_height_px, geometry.detector_width_px)
        if image.ndim == 3:
            if image.shape[0] != 1:
                raise ValueError(f"an absorber of a frame must hold one environment, got {image.shape[0]}")
            image = image[0]
        if image.shape != shape:
            raise ValueError(f"an absorber must return one value per pixel, {shape}, got {image.shape}")
        if not np.isfinite(image).all():
            raise ValueError("an absorber returned a value that is not finite")
        return image

    def _exposure_mas(self, intensity: np.ndarray) -> float | None:
        """Return the mAs of a frame: the fixed value, or what the exposure control picks."""
        physics = self._config.physics
        if physics.aec_target_photons is None:
            return physics.mas
        return automatic_exposure_mas(intensity / physics.i0, physics, self._config.geometry)

    def _render_pose(
        self,
        pose: Pose,
        frame_idx: int = 0,
        state: PersistenceState | None = None,
        absorbers: Iterable[Absorber] = (),
    ) -> Frame:
        """Render one frame at a pose, without the view check or the automatic save."""
        start_time = time.perf_counter()

        image = self._render_intensity(pose, absorbers)
        mas = self._exposure_mas(image)

        # Apply realism if enabled
        if self._config.realism.enabled:
            image = self._apply_realism(image, seed_offset=frame_idx, state=state, mas=mas)

        intensity = image if self._config.output.keep_intensity else None
        image = self._to_display(image)

        # Record timing
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self._frame_times.append(elapsed_ms)

        return Frame(
            image=image,
            pose=replace(pose),
            frame_idx=frame_idx,
            timestamp_ms=elapsed_ms,
            intensity=intensity,
            i0=self._config.physics.i0,
            mas=mas,
        )

    def _autosave(self, frame: Frame) -> None:
        """Write a frame as ``frame_<frame_idx:04d>.<format>`` if ``output.save_to_disk`` is on."""
        output = self._config.output
        if output.save_to_disk and output.output_dir:
            frame.save(Path(output.output_dir) / f"frame_{frame.frame_idx:04d}.{output.format}")

    def render_cine(
        self,
        poses: Sequence[Pose] | Sequence[dict],
        fps: float = 30.0,
        progress: bool = True,
        absorbers: Sequence[Iterable[Absorber]] | None = None,
    ) -> CineSequence:
        """Render a cine (movie) sequence of fluoroscopy frames.

        With ``realism.persistence`` set, each frame keeps part of the one before it. The
        first frame of every call starts clean.

        Args:
            poses: Sequence of Pose objects or dicts with rotation/translation.
            fps: Target frames per second (for metadata).
            progress: If True, print progress.
            absorbers: For each pose the absorbers of that frame, as in :meth:`render_frame`.

        Returns:
            CineSequence containing all rendered frames.

        Raises:
            ValueError: If ``absorbers`` does not have one entry per pose.
        """
        if absorbers is not None and len(absorbers) != len(poses):
            raise ValueError(f"absorbers needs one entry per pose, got {len(absorbers)} for {len(poses)} poses")
        # Imported here: the rendering package loads the GPU modules.
        from .rendering.realism import PersistenceState

        frames = []
        n_frames = len(poses)
        state = PersistenceState()

        for i, pose_data in enumerate(poses):
            if isinstance(pose_data, Pose):
                pose = pose_data
            else:
                pose = Pose.from_dict(pose_data)

            self._check_view_frame(pose)

            extra = () if absorbers is None else absorbers[i]
            frames.append(self._render_pose(pose, frame_idx=i, state=state, absorbers=extra))

            if progress and (i + 1) % 10 == 0:
                current_fps = 1000.0 / np.mean(list(self._frame_times)[-10:])
                print(f"[xray_simulator] Frame {i + 1}/{n_frames} ({current_fps:.1f} FPS)")

        cine = CineSequence(frames=frames, fps=fps)

        # Save if configured
        if self._config.output.save_to_disk and self._config.output.output_dir:
            cine.save_all(self._config.output.output_dir, self._config.output.format)

        return cine

    def stream(
        self,
        pose_generator: Iterator[Pose | dict],
        max_frames: int | None = None,
        absorbers: Iterable[Iterable[Absorber]] | None = None,
    ) -> Iterator[Frame]:
        """Stream frames in real-time from a pose generator.

        This is useful for interactive applications or RL environments.

        Each call numbers its frames from 0 (``Frame.frame_idx``). With
        ``output.save_to_disk`` on, each frame is written to
        ``<output_dir>/frame_<frame_idx:04d>.<format>`` before it is yielded, as
        :meth:`render_cine` names its files, so a stream that ends early (``max_frames``,
        ``break``) still has a file for every frame it yielded. A later call into the same
        ``output_dir`` starts again at ``frame_0000`` and replaces files with the same names;
        call :meth:`Frame.save` on each frame to keep several streams.
        Files from an earlier, longer call are not removed, and a later
        :meth:`render_frame` call replaces the sequence's ``frame_0000``. Use a new
        ``output_dir`` for each call to keep sequences separate. An unbounded stream
        writes one file per frame for as long as it runs when autosave is enabled.

        With realism enabled, frame ``i`` draws its noise with seed ``realism.seed + i``, as
        :meth:`render_cine` does. Under a fixed seed, consecutive frames therefore get
        independent noise, and the same poses give the same frames on every call, matching
        :meth:`render_cine`; repeated streams over the same poses also repeat their noise. A
        ``None`` seed draws fresh noise for every frame, at the cost of reproducibility.

        ``realism.persistence`` carries over between the frames of one call only, as in
        :meth:`render_cine`: each stream starts clean, and streams that run side by side do
        not mix.

        Args:
            pose_generator: Iterator yielding Pose objects or dicts.
            max_frames: Maximum number of frames to generate (None = unlimited).
            absorbers: Yields the absorbers of each frame, as in :meth:`render_frame`.

        Yields:
            Frame objects as they are rendered.

        Raises:
            ValueError: If ``absorbers`` ends before the poses do.

        Example:
            >>> def pose_gen():
            ...     angle = 0.0
            ...     while True:
            ...         yield Pose(rotation=(angle, 0, 0))
            ...         angle += 0.01
            >>>
            >>> for frame in simulator.stream(pose_gen(), max_frames=100):
            ...     process_frame(frame)
        """
        # Imported here: the rendering package loads the GPU modules.
        from .rendering.realism import PersistenceState

        frame_idx = 0
        state = PersistenceState()
        per_frame = None if absorbers is None else iter(absorbers)

        for pose_data in pose_generator:
            if max_frames is not None and frame_idx >= max_frames:
                break

            if isinstance(pose_data, Pose):
                pose = pose_data
            else:
                pose = Pose.from_dict(pose_data)

            self._check_view_frame(pose)
            extra: Iterable[Absorber] | None = () if per_frame is None else next(per_frame, None)
            if extra is None:
                raise ValueError(f"absorbers ended at frame {frame_idx}, before the poses")
            frame = self._render_pose(pose, frame_idx=frame_idx, state=state, absorbers=extra)
            self._autosave(frame)

            yield frame
            frame_idx += 1

    def get_metrics(self) -> SimulatorMetrics:
        """Get current performance metrics.

        Returns:
            SimulatorMetrics with FPS, frame times, GPU info.
        """
        frame_times = list(self._frame_times)

        if frame_times:
            avg_time = np.mean(frame_times)
            fps = 1000.0 / avg_time if avg_time > 0 else 0.0
            jitter = np.std(frame_times)
        else:
            fps = 0.0
            jitter = 0.0

        # Try to get GPU metrics
        gpu_memory = None
        gpu_util = None
        try:
            import torch

            if torch.cuda.is_available():
                gpu_memory = torch.cuda.max_memory_allocated() / (1024 * 1024)
        except ImportError:
            pass

        return SimulatorMetrics(
            fps=fps,
            frame_times_ms=frame_times,
            gpu_memory_mb=gpu_memory,
            gpu_utilization=gpu_util,
            jitter_ms=jitter,
        )

    def _check_view_frame(self, pose: Pose) -> None:
        """Warn at most once if an anatomically labeled pose meets an unlabeled volume."""
        if self._frame_warning_issued:
            return

        message = view_frame_warning(pose.view, self._volume.metadata.anatomical_frame)
        if message is None:
            return

        self._frame_warning_issued = True
        warnings.warn(message, UserWarning, stacklevel=3)

    def isocenter_translation(
        self,
        patient_point_xyz_mm: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        """Return the pose translation that aims the isocenter at a patient-space point.

        Args:
            patient_point_xyz_mm: Target position in world mm, in the same frame as the
                volume origin (e.g. a centerline point from preprocessing).

        Returns:
            Translation to pass to a Pose, in mm.
        """
        offset = np.asarray(patient_point_xyz_mm, dtype=np.float64) - self.volume_center_xyz_mm
        return tuple(float(v) for v in offset)

    @property
    def volume_center_xyz_mm(self) -> np.ndarray:
        """Return the world position the C-arm rotates about at zero translation."""
        return volume_center_xyz_mm(
            self._volume.shape,
            self._volume.spacing_zyx_mm,
            self._volume.metadata.origin_xyz_mm or (0.0, 0.0, 0.0),
            self._volume.metadata.voxel_to_lps_mm,
        )

    def _apply_realism(
        self,
        image: np.ndarray,
        seed_offset: int = 0,
        state: PersistenceState | None = None,
        mas: float | None = None,
    ) -> np.ndarray:
        """Apply realism post-processing to a frame, in intensity units."""
        from xray_simulator.rendering.realism import RealismConfig, apply_realism

        cfg = self._config.realism
        base_seed = cfg.seed
        scatter = {}
        if cfg.scatter_fraction > 0.0:
            spacing_x, spacing_y = self._config.geometry.pixel_spacing_xy_mm
            width = (cfg.scatter_sigma_mm / spacing_y, cfg.scatter_sigma_mm / spacing_x)
            scatter = {"scatter_fraction": cfg.scatter_fraction, "scatter_sigma_px": width}

        realism_cfg = RealismConfig(
            gain=cfg.gain,
            bias=cfg.bias,
            poisson_photons=cfg.poisson_photons,
            gaussian_sigma=cfg.gaussian_sigma,
            blur_sigma_px=cfg.blur_sigma_px,
            normalize_output=False,
            seed=None if base_seed is None else base_seed + seed_offset,
            persistence=cfg.persistence,
            sharpen_amount=cfg.sharpen_amount,
            sharpen_sigma_px=cfg.sharpen_sigma_px,
            tube_photons=0.0 if mas is None else self._photons_per_mas * mas / self._config.physics.i0,
            **scatter,
        )

        return apply_realism(image, realism_cfg, state)

    def _to_display(self, intensity: np.ndarray) -> np.ndarray:
        """Map rendered intensity to display values using the resolved settings."""
        return apply_display(intensity, self._display, i0=self._config.physics.i0)

    def set_appearance(self, appearance: str | DisplaySettings) -> DisplaySettings:
        """Replace the display settings at runtime, e.g. to switch preset.

        Both modes are the same render mapped differently, so this costs nothing and does not
        touch the GPU. Note that a preset brings its own scaling and window, discarding a
        window fitted by :meth:`calibrate_display`; use :meth:`set_polarity` to flip between
        fluoroscopy and X-ray while keeping calibration.

        Args:
            appearance: Preset name (``"fluoro"``, ``"xray"``, ``"fluoro_contrast"``,
                ``"transmission"``, ``"legacy"``) or explicit settings.

        Returns:
            The display settings now in effect.

        Raises:
            ValueError: If the preset name is unknown.
        """
        self._display = _as_display_settings(appearance)
        return self._display

    def set_polarity(self, polarity: str) -> DisplaySettings:
        """Flip between fluoroscopy and X-ray while keeping scaling and calibration.

        Fluoroscopy and X-ray differ only in polarity, so this is the cheap way to move
        between the two modes: everything else about the mapping, including a window fitted
        by :meth:`calibrate_display`, is preserved.

        Args:
            polarity: ``"fluoro"`` for dense-dark, ``"diagnostic"`` for dense-bright X-ray
                appearance. ``"xray"`` is accepted as a synonym for the latter.

        Returns:
            The display settings now in effect.

        Raises:
            ValueError: If the polarity is not recognised.
        """
        resolved = "diagnostic" if polarity == "xray" else polarity
        self._display = replace(self._display, polarity=resolved)
        return self._display

    def calibrate_display(
        self,
        pose: Pose | None = None,
        percentiles: tuple[float, float] = (1.0, 99.0),
    ) -> DisplaySettings:
        """Fit the log display window to this volume, then keep it fixed for later frames.

        The useful attenuation range depends on patient size and μ scaling, so a fixed
        default window is either flat or clipped for any given study. This renders one frame,
        measures the range, and stores the result, which every subsequent frame then reuses —
        stable brightness without per-frame normalization. Absorbers are not part of that frame;
        leave room for them with ``percentiles`` or set the window yourself.

        Args:
            pose: Pose to measure from. Defaults to an AP view, which sees the most tissue.
            percentiles: Line-integral percentiles mapped to the bright and dark ends.

        Returns:
            The display settings now in effect.

        Raises:
            ValueError: If the measured frame has no attenuation range to fit.
        """
        pose = pose or Pose.ap()
        intensity = self._render_intensity(pose)
        self._display = calibrate_display(
            intensity,
            self._display,
            i0=self._config.physics.i0,
            percentiles=percentiles,
        )
        return self._display

    @property
    def config(self) -> SimulatorConfig:
        """Return current configuration."""
        return self._config

    @property
    def display(self) -> DisplaySettings:
        """Return the display settings in effect, after deprecated flags are folded in."""
        return self._display

    @property
    def volume(self) -> PreprocessedVolume:
        """Return the preprocessed volume."""
        return self._volume

    @property
    def renderer(self):
        """Return the underlying SlangDiffDRRRenderer, for batches, tensors and gradients.

        Raises:
            RuntimeError: With ``energy_dependent``, which these do not support: a frame then
                combines one render per material.
        """
        if self._config.physics.energy_dependent:
            raise RuntimeError(
                "energy_dependent frames combine one render per material, so there is no single renderer "
                "for batches, tensors or gradients; use render_frame, render_cine or stream"
            )
        return self._renderer

    def __repr__(self) -> str:
        return (
            f"xray_simulator(\n"
            f"  volume_shape={self._volume.shape},\n"
            f"  detector=({self._config.geometry.detector_height_px}×"
            f"{self._config.geometry.detector_width_px})\n"
            f")"
        )
