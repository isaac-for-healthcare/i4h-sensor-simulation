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

"""Differentiable DRR Renderer using Slang Automatic Differentiation.

This module implements a truly differentiable Digitally Reconstructed Radiograph
(DRR) renderer using Slang's compiler-level automatic differentiation. Unlike
finite-difference approaches, this provides:

1. **Exact Gradients**: Slang's autodiff computes analytical derivatives
2. **GPU Acceleration**: All computation runs on CUDA
3. **PyTorch Integration**: Seamless `torch.autograd.Function` wrapper
4. **Memory Efficient**: No need to store intermediate buffers for finite differences

Architecture:
```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      DiffDRR with Slang Autodiff                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐     ┌───────────────────────────────────────────────┐    │
│  │ PyTorch      │     │               Slang Shader                    │    │
│  │ Autograd     │◄────┤  [Differentiable] computePixelIntensity()     │    │
│  │              │     │                                               │    │
│  │ rotation ────┼────►│  ┌─────────────┐   ┌──────────────────────┐  │    │
│  │ translation ─┼────►│  │ Euler→R     │──►│ Ray Generation       │  │    │
│  │              │     │  └─────────────┘   └──────────────────────┘  │    │
│  │              │     │                            │                  │    │
│  │              │     │                            ▼                  │    │
│  │              │     │  ┌──────────────────────────────────────────┐│    │
│  │              │     │  │ Fixed-Step Ray-March + Trilinear Sample ││    │
│  │              │     │  │    ∫ μ(s) ds = Σ μᵢ · Δs                 ││    │
│  │              │     │  └──────────────────────────────────────────┘│    │
│  │              │     │                            │                  │    │
│  │              │     │                            ▼                  │    │
│  │   ∂L/∂θ  ◄───┼─────┤  ┌──────────────────────────────────────────┐│    │
│  │   ∂L/∂t  ◄───┼─────┤  │ Beer-Lambert: I = I₀·exp(-∫μds)         ││    │
│  │              │     │  │                                          ││    │
│  │   Image  ◄───┼─────┤  │ bwd_diff() → ∂I/∂θ, ∂I/∂t               ││    │
│  └──────────────┘     │  └──────────────────────────────────────────┘│    │
│                       └───────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
```

Usage:
    >>> from diffdrr_slang_renderer import SlangDiffDRRRenderer, SlangDiffDRRConfig
    >>>
    >>> # Initialize renderer
    >>> renderer = SlangDiffDRRRenderer(mu_volume, spacing_zyx_mm)
    >>>
    >>> # Forward pass only
    >>> image = renderer.render(rotation=[0, 0, 0], translation=[0, 0, 0])
    >>>
    >>> # With gradients (PyTorch integration)
    >>> torch_renderer = TorchSlangDiffDRR(mu_volume, spacing_zyx_mm)
    >>> rot = torch.tensor([0.0, 0.0, 0.0], requires_grad=True)
    >>> trans = torch.tensor([0.0, 0.0, 0.0], requires_grad=True)
    >>> image = torch_renderer(rot, trans)
    >>> loss = (image - target).pow(2).mean()
    >>> loss.backward()  # Gradients computed via Slang autodiff!
    >>> print(rot.grad, trans.grad)

Requirements:
    - slangpy >= 0.40
    - CUDA-capable GPU
    - PyTorch (optional, for autograd integration)
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from ..geometry import axis_aligned_voxel_to_world_mm, volume_center_xyz_mm

# Optional dependencies
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore
    TORCH_AVAILABLE = False

try:
    import slangpy
    SLANG_AVAILABLE = True
except ImportError:
    slangpy = None  # type: ignore
    SLANG_AVAILABLE = False


# Path to the Slang shader file
_SLANG_SHADER_PATH = Path(__file__).parent / "diffdrr_slang.slang"


@dataclass(frozen=True)
class SlangDiffDRRConfig:
    """Configuration for Slang-based differentiable DRR renderer.

    Attributes:
        det_height_px: Detector height in pixels.
        det_width_px: Detector width in pixels.
        pixel_spacing_mm: Pixel pitch on detector (mm).
        pixel_spacing_y_mm: Vertical pitch; None uses pixel_spacing_mm.
        detector_offset_xy_mm: Detector center displacement in local X/Y (mm); set from
            ``CarmGeometry.detector_offset_xy_mm``, which derives it from the principal point.
        source_to_detector_mm: Source-to-detector distance (mm).
        source_to_isocenter_mm: Source-to-isocenter distance (mm).
        step_mm: Ray-marching step size (mm). Smaller = more accurate but slower.
        i0: Unattenuated X-ray intensity.
        normalize: If True, normalize output to [0, 1].
        invert: If True, invert so bone=white, air=black (clinical X-ray convention).
        eps: Numerical stability constant.
        hardware_sampling: If True, ``render`` and ``render_batch`` take one hardware-filtered
            texture sample per ray-march step instead of eight point samples blended in
            software. The result differs only by the texture unit's fixed-point filter
            weights. ``render_with_gradients`` always uses the software path, so its image
            and gradients describe the same function.
    """

    det_height_px: int = 512
    det_width_px: int = 512
    pixel_spacing_mm: float = 0.5
    source_to_detector_mm: float = 1020.0
    source_to_isocenter_mm: float = 510.0
    step_mm: float = 0.5
    i0: float = 1.0
    normalize: bool = True
    invert: bool = True  # Clinical convention: bone=white, air=black
    eps: float = 1e-8
    device_type: str = "cuda"
    pixel_spacing_y_mm: float | None = None
    detector_offset_xy_mm: tuple[float, float] = (0.0, 0.0)
    hardware_sampling: bool = False


def _postprocess_image(image: np.ndarray, cfg: SlangDiffDRRConfig) -> np.ndarray:
    """Apply configured display processing to a raw DRR image."""
    if cfg.normalize:
        vmin = float(np.min(image))
        vmax = float(np.max(image))
        image = (image - vmin) / (vmax - vmin + cfg.eps)

    if cfg.invert:
        image = 1.0 - image

    return image


def _postprocess_vjp(
    image: np.ndarray,
    grad_output: np.ndarray,
    cfg: SlangDiffDRRConfig,
) -> np.ndarray:
    """Map a processed-image gradient back to the raw DRR image."""
    grad_input = np.asarray(grad_output, dtype=np.float32)

    if cfg.invert:
        grad_input = -grad_input

    if not cfg.normalize:
        return np.ascontiguousarray(grad_input)

    vmin = np.min(image)
    vmax = np.max(image)
    denominator = np.float32(vmax - vmin + cfg.eps)
    centred = image - vmin
    grad_sum = np.sum(grad_input)
    weighted_sum = np.sum(grad_input * centred)
    denominator_squared = denominator * denominator

    min_mask = image == vmin
    max_mask = image == vmax
    # Match torch.amin and torch.amax by sharing gradients across tied extrema.
    min_gradient = min_mask.astype(np.float32) / np.count_nonzero(min_mask)
    max_gradient = max_mask.astype(np.float32) / np.count_nonzero(max_mask)

    grad_input = grad_input / denominator
    grad_input += min_gradient * (
        -grad_sum / denominator + weighted_sum / denominator_squared
    )
    grad_input -= max_gradient * weighted_sum / denominator_squared
    return np.ascontiguousarray(grad_input, dtype=np.float32)


class SlangDiffDRRRenderer:
    """Differentiable DRR Renderer using Slang's Automatic Differentiation.

    This renderer uses Slang's compiler-level autodiff to compute exact gradients
    of the rendered image with respect to pose parameters (rotation and translation).

    Key Features:
    - True autodiff (not finite differences)
    - GPU-accelerated via CUDA
    - Fixed-step ray marching with trilinear interpolation
    - Compatible with PyTorch's autograd system

    Example:
        >>> renderer = SlangDiffDRRRenderer(mu_volume, spacing_zyx_mm)
        >>>
        >>> # Forward only
        >>> image = renderer.render(rotation=[0, 0, 0], translation=[0, 0, 0])
        >>>
        >>> # Forward + backward
        >>> image, grads = renderer.render_with_gradients(
        ...     rotation=[5, 0, 0],
        ...     translation=[0, 0, 0],
        ...     grad_output=upstream_gradient,
        ... )
        >>> print(f"∂L/∂rotation: {grads['rotation']}")
        >>> print(f"∂L/∂translation: {grads['translation']}")
    """

    def __init__(
        self,
        mu_volume: np.ndarray,
        spacing_zyx_mm: tuple[float, float, float],
        origin_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
        cfg: SlangDiffDRRConfig = SlangDiffDRRConfig(),
        voxel_to_world_mm: np.ndarray | None = None,
    ):
        """Initialize the Slang differentiable DRR renderer.

        Args:
            mu_volume: 3D numpy array (Z, Y, X) of linear attenuation coefficients (mm^-1).
            spacing_zyx_mm: Voxel spacing in (Z, Y, X) order, in mm.
            origin_xyz_mm: Volume box corner in mm, (X, Y, Z) order, half a voxel before
                the first sample center. The
                source, detector and volume all shift with the origin, so this does not
                change the rendered image; it makes the render happen in the patient's
                coordinate frame so that poses and translations can be expressed there.
            cfg: Renderer configuration.
            voxel_to_world_mm: 4x4 affine from voxel-centre (x, y, z) indices to world mm.
                Defaults to the axis-aligned grid given by spacing and origin; pass it for
                oblique or flipped scans.

        Raises:
            RuntimeError: If Slang/slangpy is not available.
            ValueError: If mu_volume is not 3D.
        """
        if not SLANG_AVAILABLE:
            raise RuntimeError(
                "Slang is not available. Install with: pip install slangpy\n"
                "Requires slangpy >= 0.40"
            )

        if mu_volume.ndim != 3:
            raise ValueError(f"Expected mu_volume to be 3D; got shape={mu_volume.shape}")

        self._cfg = cfg
        self._spacing_zyx = spacing_zyx_mm
        self._vol_shape_zyx = mu_volume.shape
        self._origin_xyz = tuple(float(v) for v in origin_xyz_mm)

        # Convert spacing from ZYX to XYZ
        sz, sy, sx = spacing_zyx_mm
        self._spacing_xyz = (sx, sy, sz)

        if voxel_to_world_mm is None:
            voxel_to_world_mm = axis_aligned_voxel_to_world_mm(spacing_zyx_mm, origin_xyz_mm)
        self._world_to_voxel = np.linalg.inv(np.asarray(voxel_to_world_mm, dtype=np.float64))
        self._center_xyz = volume_center_xyz_mm(mu_volume.shape, spacing_zyx_mm, voxel_to_world_mm=voxel_to_world_mm)

        # Store volume as contiguous float32
        self._mu_volume = np.ascontiguousarray(mu_volume.astype(np.float32))

        # Initialize Slang
        self._init_slang()

    def _init_slang(self):
        """Initialize Slang device and load the differentiable shader."""
        print("[SlangDiffDRR] Initializing...")

        # CUDA remains the upstream default. Vulkan uses the same Slang shader
        # and is useful when the installed CUDA toolkit emits PTX newer than
        # the host driver accepts.
        try:
            device_type = {
                "cuda": slangpy.DeviceType.cuda,
                "vulkan": slangpy.DeviceType.vulkan,
            }[self._cfg.device_type]
        except KeyError as exc:
            raise ValueError("device_type must be 'cuda' or 'vulkan'") from exc
        self._device = slangpy.create_device(device_type)
        # API changed: adapter_info.name -> info.adapter_name in slangpy 0.40+
        device_name = getattr(self._device.info, 'adapter_name', 'Unknown GPU')
        print(f"  Device: {device_name}")

        # Check shader exists
        if not _SLANG_SHADER_PATH.exists():
            raise FileNotFoundError(f"Slang shader not found: {_SLANG_SHADER_PATH}")

        # Load the Slang module with autodiff enabled
        self._module = slangpy.Module.load_from_file(
            self._device,
            str(_SLANG_SHADER_PATH),
            options={"defines": {"ENABLE_AUTODIFF": "1"}},
        )
        print(f"  Module: {_SLANG_SHADER_PATH.name}")

        # Get entry points for differentiable rendering
        self._forward_fn = self._module.find_function("renderDRR_forward")
        self._forward_batch_fn = self._module.find_function("renderDRR_forward_batch")
        self._batch_cache = None
        self._stream_batch_done = None
        self._backward_fn = self._module.find_function("renderDRR_backward")
        self._normalize_fn = self._module.find_function("normalizeImage")
        print("  Functions loaded: forward, backward, normalize")

        # Create GPU resources
        self._create_resources()
        print("[SlangDiffDRR] Ready (Differentiable mode enabled)")

    def _create_resources(self):
        """Create GPU textures and buffers."""
        z, y, x = self._vol_shape_zyx
        cfg = self._cfg
        self._num_voxels = x * y * z

        # Volume texture (3D)
        self._mu_texture = self._device.create_texture(
            type=slangpy.TextureType.texture_3d,
            format=slangpy.Format.r32_float,
            width=x,
            height=y,
            depth=z,
            usage=slangpy.TextureUsage.shader_resource,
            data=self._mu_volume,
        )
        print(f"  Volume texture: {x}x{y}x{z}")

        # Sampler with trilinear interpolation
        sampler_desc = slangpy.SamplerDesc({
            "min_filter": slangpy.TextureFilteringMode.linear,
            "mag_filter": slangpy.TextureFilteringMode.linear,
            "mip_filter": slangpy.TextureFilteringMode.linear,
            "address_u": slangpy.TextureAddressingMode.clamp_to_edge,
            "address_v": slangpy.TextureAddressingMode.clamp_to_edge,
            "address_w": slangpy.TextureAddressingMode.clamp_to_edge,
        })
        self._sampler = self._device.create_sampler(sampler_desc)

        # Output image texture (2D)
        self._output_texture = self._device.create_texture(
            type=slangpy.TextureType.texture_2d,
            format=slangpy.Format.r32_float,
            width=cfg.det_width_px,
            height=cfg.det_height_px,
            usage=slangpy.TextureUsage.shader_resource | slangpy.TextureUsage.unordered_access,
        )

        # Gradient output texture (for upstream gradient ∂L/∂I)
        self._grad_output_texture = self._device.create_texture(
            type=slangpy.TextureType.texture_2d,
            format=slangpy.Format.r32_float,
            width=cfg.det_width_px,
            height=cfg.det_height_px,
            usage=slangpy.TextureUsage.shader_resource | slangpy.TextureUsage.unordered_access,
        )

        print(f"  Output: {cfg.det_width_px}x{cfg.det_height_px}")

        # Per-pixel gradient textures (kept for compatibility)
        self._grad_rotation_texture = self._device.create_texture(
            type=slangpy.TextureType.texture_2d,
            format=slangpy.Format.rgba32_float,
            width=cfg.det_width_px,
            height=cfg.det_height_px,
            usage=slangpy.TextureUsage.shader_resource | slangpy.TextureUsage.unordered_access,
        )

        self._grad_translation_texture = self._device.create_texture(
            type=slangpy.TextureType.texture_2d,
            format=slangpy.Format.rgba32_float,
            width=cfg.det_width_px,
            height=cfg.det_height_px,
            usage=slangpy.TextureUsage.shader_resource | slangpy.TextureUsage.unordered_access,
        )
        print(f"  Gradient textures: {cfg.det_width_px}x{cfg.det_height_px}")

    def _build_params(
        self,
        rotation: tuple[float, float, float],
        translation: tuple[float, float, float],
    ) -> tuple[dict, dict, dict]:
        """Build parameter dictionaries for shader dispatch."""
        z, y, x = self._vol_shape_zyx
        cfg = self._cfg
        dy = cfg.pixel_spacing_mm if cfg.pixel_spacing_y_mm is None else cfg.pixel_spacing_y_mm
        w2v = self._world_to_voxel

        vol_info = {
            "dimensions": slangpy.int3(x, y, z),
            "center": slangpy.float3(*self._center_xyz),
            "worldToIndexRow0": slangpy.float3(*w2v[0, :3]),
            "worldToIndexRow1": slangpy.float3(*w2v[1, :3]),
            "worldToIndexRow2": slangpy.float3(*w2v[2, :3]),
            "worldToIndexOffset": slangpy.float3(*w2v[:3, 3]),
        }

        carm = {
            "sdd": float(cfg.source_to_detector_mm),
            "sid": float(cfg.source_to_isocenter_mm),
            "detectorSize": slangpy.float2(
                cfg.det_width_px * cfg.pixel_spacing_mm,
                cfg.det_height_px * dy,
            ),
            "detectorPixels": slangpy.int2(cfg.det_width_px, cfg.det_height_px),
            "pixelSpacing": slangpy.float2(cfg.pixel_spacing_mm, dy),
            "detectorOffset": slangpy.float2(*cfg.detector_offset_xy_mm),
        }

        pose = {
            "rotation": slangpy.float3(*rotation),
            "translation": slangpy.float3(*translation),
        }

        return vol_info, carm, pose

    def render(
        self,
        rotation: Union[tuple[float, float, float], np.ndarray] = (0.0, 0.0, 0.0),
        translation: Union[tuple[float, float, float], np.ndarray] = (0.0, 0.0, 0.0),
        *,
        raw: bool = False,
    ) -> np.ndarray:
        """Render a DRR image at the specified pose (forward pass only).

        Args:
            rotation: Euler angles (rx, ry, rz) in radians.
            translation: Translation (tx, ty, tz) in mm.
            raw: Return raw Beer-Lambert intensity without display processing.

        Returns:
            2D float32 numpy array of shape (H, W).
        """
        # Convert to tuples
        if isinstance(rotation, np.ndarray):
            rotation = tuple(rotation.flatten()[:3].tolist())
        if isinstance(translation, np.ndarray):
            translation = tuple(translation.flatten()[:3].tolist())

        vol_info, carm, pose = self._build_params(rotation, translation)
        cfg = self._cfg

        # Dispatch forward kernel
        thread_count = slangpy.uint3(cfg.det_width_px, cfg.det_height_px, 1)

        self._forward_fn.dispatch(
            thread_count=thread_count,
            muVolume=self._mu_texture,
            volumeSampler=self._sampler,
            outputImage=self._output_texture,
            volInfo=vol_info,
            carm=carm,
            pose=pose,
            stepMM=float(cfg.step_mm),
            i0=float(cfg.i0),
            hardwareSampling=int(cfg.hardware_sampling),
        )

        # Read back result
        image = self._output_texture.to_numpy()
        image = image.reshape(cfg.det_height_px, cfg.det_width_px)

        if not raw:
            image = _postprocess_image(image, cfg)

        return image.astype(np.float32)

    def render_batch(
        self,
        rotations: np.ndarray,
        translations: np.ndarray,
        *,
        as_torch: bool = False,
        cuda_stream=None,
    ):
        """Render one DRR per pose in a single dispatch (forward pass only).

        Each image is the one ``render`` returns for the same pose, including
        per-image normalization when ``cfg.normalize`` is set.

        Args:
            rotations: Euler angles in radians, shape (N, 3).
            translations: Translations in mm, shape (N, 3).
            as_torch: Return a ``torch.Tensor``. On the CUDA device it is read
                from the output buffer on the GPU without a host copy; on Vulkan
                it is built from the host readback.
            cuda_stream: A ``torch.cuda.Stream`` or raw ``CUstream`` handle to run the pose
                upload, the march and the readback on, so the march neither waits for nor
                blocks work queued on other streams. Needs the CUDA device and
                ``as_torch=True``. The images are produced on that stream: a caller reading
                them on another stream waits for it (``wait_stream``) and calls
                ``record_stream`` on the tensor.

        Returns:
            float32 images of shape (N, H, W), as numpy or torch.
        """
        rotations = np.asarray(rotations, dtype=np.float32)
        translations = np.asarray(translations, dtype=np.float32)
        if rotations.ndim != 2 or rotations.shape[1] != 3 or translations.shape != rotations.shape:
            raise ValueError(
                f"rotations and translations must both be (N, 3); got {rotations.shape} and {translations.shape}"
            )
        num_poses = rotations.shape[0]
        if num_poses == 0:
            raise ValueError("render_batch needs at least one pose")
        if as_torch and not TORCH_AVAILABLE:
            raise RuntimeError("as_torch=True requires PyTorch")
        stream = self._torch_stream(cuda_stream, as_torch)

        cfg = self._cfg
        height, width = cfg.det_height_px, cfg.det_width_px
        vol_info, carm, _ = self._build_params((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        poses_buffer, images_buffer = self._batch_buffers(num_poses)
        poses = np.ascontiguousarray(np.concatenate((rotations, translations), axis=1))
        dispatch_args = dict(
            thread_count=slangpy.uint3(width, height, num_poses),
            muVolume=self._mu_texture,
            volumeSampler=self._sampler,
            outputImages=images_buffer,
            poses=poses_buffer,
            numPoses=num_poses,
            volInfo=vol_info,
            carm=carm,
            stepMM=float(cfg.step_mm),
            i0=float(cfg.i0),
            hardwareSampling=int(cfg.hardware_sampling),
        )

        if stream is None:
            # Slang submits on the legacy default stream, which does not order itself after a
            # non-blocking stream that may still be reading these buffers.
            if self._stream_batch_done is not None:
                torch.cuda.default_stream(self._stream_batch_done.device).wait_event(self._stream_batch_done)
                self._stream_batch_done = None
            poses_buffer.copy_from_numpy(poses)
            self._forward_batch_fn.dispatch(**dispatch_args)
        else:
            with torch.cuda.stream(stream):
                poses_buffer.to_torch(type=slangpy.DataType.float32, shape=(num_poses, 6)).copy_(
                    torch.from_numpy(poses).pin_memory(), non_blocking=True
                )
            # A raw dispatch submits on the default stream whatever stream its options name,
            # so record it into an encoder and submit that on the requested stream.
            encoder = self._device.create_command_encoder()
            self._forward_batch_fn.dispatch(command_encoder=encoder, **dispatch_args)
            self._device.submit_command_buffers(
                [encoder.finish()], cuda_stream=slangpy.NativeHandle.from_cuda_stream(stream.cuda_stream)
            )

        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            images = self._batch_images(images_buffer, num_poses, as_torch)
        if stream is not None:
            self._stream_batch_done = torch.cuda.Event()
            self._stream_batch_done.record(stream)
        return images

    def _torch_stream(self, cuda_stream, as_torch: bool):
        """The torch stream for ``render_batch``'s ``cuda_stream``, or None for the default stream."""
        if cuda_stream is None:
            return None
        if self._cfg.device_type != "cuda" or not as_torch:
            raise ValueError("cuda_stream needs the CUDA device and as_torch=True")
        if isinstance(cuda_stream, torch.cuda.Stream):
            return cuda_stream
        return torch.cuda.ExternalStream(int(cuda_stream))

    def _batch_images(self, images_buffer, num_poses: int, as_torch: bool):
        """Copy the batch out of ``images_buffer`` and apply the display processing."""
        cfg = self._cfg
        height, width = cfg.det_height_px, cfg.det_width_px
        if as_torch:
            if self._cfg.device_type == "cuda":
                # The buffer is reused by the next call, so hand out a copy.
                images = images_buffer.to_torch(type=slangpy.DataType.float32, shape=(num_poses, height, width)).clone()
            else:
                images = torch.from_numpy(self._host_images(images_buffer, num_poses))
            lib = torch
        else:
            images = self._host_images(images_buffer, num_poses).copy()
            lib = np

        if cfg.normalize:
            flat = images.reshape(num_poses, -1)
            vmin = flat.min(1)[0] if lib is torch else flat.min(axis=1)
            vmax = flat.max(1)[0] if lib is torch else flat.max(axis=1)
            images = (images - vmin[:, None, None]) / (vmax - vmin + cfg.eps)[:, None, None]
        if cfg.invert:
            images = 1.0 - images
        return images

    def _host_images(self, images_buffer, num_poses: int) -> np.ndarray:
        height, width = self._cfg.det_height_px, self._cfg.det_width_px
        return images_buffer.to_numpy().view(np.float32)[: num_poses * height * width].reshape(num_poses, height, width)

    def _batch_buffers(self, num_poses: int):
        """Pose and image buffers holding at least ``num_poses``; a smaller batch uses their prefix.

        Only a larger batch replaces them, after any side-stream batch still reading them is done.
        """
        cached = self._batch_cache
        if cached is not None and cached[0] >= num_poses:
            return cached[1], cached[2]
        if self._stream_batch_done is not None:
            self._stream_batch_done.synchronize()
            self._stream_batch_done = None
        usage = slangpy.BufferUsage.shader_resource | slangpy.BufferUsage.unordered_access
        poses_buffer = self._device.create_buffer(element_count=6 * num_poses, struct_size=4, usage=usage)
        images_buffer = self._device.create_buffer(
            element_count=num_poses * self._cfg.det_height_px * self._cfg.det_width_px,
            struct_size=4,
            usage=usage,
        )
        self._batch_cache = (num_poses, poses_buffer, images_buffer)
        return poses_buffer, images_buffer

    def render_with_gradients(
        self,
        rotation: Union[tuple[float, float, float], np.ndarray],
        translation: Union[tuple[float, float, float], np.ndarray],
        grad_output: Optional[np.ndarray] = None,
        max_steps: int = 2048,
        *,
        raw: bool = False,
    ) -> tuple[np.ndarray, dict]:
        """Render DRR and compute gradients via Slang autodiff.

        This uses Slang's automatic differentiation with custom backward derivatives
        for texture sampling to compute exact gradients of the rendered image
        with respect to pose parameters.

        The implementation follows Slang's autodiff-texture example pattern:
        - Hardware texture sampling for fast forward pass
        - Software trilinear interpolation for backward pass (gradient flow)
        - Atomic fixed-point accumulation for thread-safe gradient updates

        Args:
            rotation: Euler angles (rx, ry, rz) in radians.
            translation: Translation (tx, ty, tz) in mm.
            grad_output: Upstream gradient with respect to the returned image.
                Must have shape (det_height_px, det_width_px). If None, uses
                ones (gradient of sum).
            max_steps: Maximum ray-march steps (for differentiable path).
            raw: Return raw Beer-Lambert intensity and treat ``grad_output`` as
                its upstream gradient. The default returns the configured display
                image and includes the display-processing Jacobian.

        Returns:
            Tuple of (image, gradients_dict) where:
            - image: Rendered DRR as numpy array (H, W)
            - gradients_dict: {
                'rotation': np.ndarray of shape (3,),
                'translation': np.ndarray of shape (3,)
              }

        Example:
            >>> # Compute gradients for 2D/3D registration
            >>> img, grads = renderer.render_with_gradients(
            ...     rotation=[5, 0, 0],
            ...     translation=[10, 0, 0],
            ...     grad_output=2 * (synthetic - target),  # MSE gradient
            ... )
            >>> # Update pose
            >>> rotation -= lr * grads['rotation']
            >>> translation -= lr * grads['translation']
        """
        # Convert to tuples
        if isinstance(rotation, np.ndarray):
            rotation = tuple(rotation.flatten()[:3].tolist())
        if isinstance(translation, np.ndarray):
            translation = tuple(translation.flatten()[:3].tolist())

        cfg = self._cfg
        vol_info, carm, pose = self._build_params(rotation, translation)

        # Prepare upstream gradient
        if grad_output is None:
            grad_output = np.ones((cfg.det_height_px, cfg.det_width_px), dtype=np.float32)
        else:
            grad_output = np.ascontiguousarray(grad_output.astype(np.float32))
            expected_shape = (cfg.det_height_px, cfg.det_width_px)
            if grad_output.shape != expected_shape:
                raise ValueError(
                    f"grad_output must have shape {expected_shape}, "
                    f"got {grad_output.shape}"
                )

        thread_count = slangpy.uint3(cfg.det_width_px, cfg.det_height_px, 1)

        # Step 1: Forward pass
        self._forward_fn.dispatch(
            thread_count=thread_count,
            muVolume=self._mu_texture,
            volumeSampler=self._sampler,
            outputImage=self._output_texture,
            volInfo=vol_info,
            carm=carm,
            pose=pose,
            stepMM=float(cfg.step_mm),
            i0=float(cfg.i0),
            hardwareSampling=0,
        )

        raw_image = self._output_texture.to_numpy().reshape(
            cfg.det_height_px, cfg.det_width_px
        )
        if raw:
            image = raw_image
        else:
            grad_output = _postprocess_vjp(raw_image, grad_output, cfg)
            image = _postprocess_image(raw_image, cfg)

        # Upload the gradient of the raw Beer-Lambert intensity.
        grad_output_texture = self._device.create_texture(
            type=slangpy.TextureType.texture_2d,
            format=slangpy.Format.r32_float,
            width=cfg.det_width_px,
            height=cfg.det_height_px,
            usage=slangpy.TextureUsage.shader_resource,
            data=grad_output,
        )

        # Step 2: Backward pass - compute per-pixel gradients
        self._backward_fn.dispatch(
            thread_count=thread_count,
            muVolume=self._mu_texture,
            volumeSampler=self._sampler,
            gradOutput=grad_output_texture,
            gradRotation=self._grad_rotation_texture,
            gradTranslation=self._grad_translation_texture,
            volInfo=vol_info,
            carm=carm,
            pose=pose,
            stepMM=float(cfg.step_mm),
            i0=float(cfg.i0),
        )

        # Read per-pixel gradients and reduce to total gradients
        grad_rot_pixels = self._grad_rotation_texture.to_numpy()
        grad_rot_pixels = grad_rot_pixels.reshape(cfg.det_height_px, cfg.det_width_px, 4)
        grad_rotation = grad_rot_pixels[:, :, :3].sum(axis=(0, 1))  # Sum over all pixels

        grad_trans_pixels = self._grad_translation_texture.to_numpy()
        grad_trans_pixels = grad_trans_pixels.reshape(cfg.det_height_px, cfg.det_width_px, 4)
        grad_translation = grad_trans_pixels[:, :, :3].sum(axis=(0, 1))  # Sum over all pixels

        return image.astype(np.float32), {
            'rotation': grad_rotation.astype(np.float32),
            'translation': grad_translation.astype(np.float32),
        }

    @property
    def config(self) -> SlangDiffDRRConfig:
        """Return renderer configuration."""
        return self._cfg

    @property
    def volume_shape_zyx(self) -> tuple[int, int, int]:
        """Return volume shape in ZYX order."""
        return self._vol_shape_zyx

    @property
    def spacing_xyz(self) -> tuple[float, float, float]:
        """Return voxel spacing in XYZ order."""
        return self._spacing_xyz

    @property
    def origin_xyz(self) -> tuple[float, float, float]:
        """Return the world position of voxel [0, 0, 0] in XYZ order."""
        return self._origin_xyz

    def __repr__(self) -> str:
        return (
            f"SlangDiffDRRRenderer(\n"
            f"  volume_shape={self._vol_shape_zyx},\n"
            f"  detector=({self._cfg.det_height_px}×{self._cfg.det_width_px}),\n"
            f"  step_mm={self._cfg.step_mm},\n"
            f"  sdd={self._cfg.source_to_detector_mm}mm\n"
            f")"
        )


# =============================================================================
# PyTorch Integration
# =============================================================================

if TORCH_AVAILABLE:

    class SlangDiffDRRFunction(torch.autograd.Function):
        """PyTorch autograd Function for Slang DiffDRR.

        This integrates Slang's automatic differentiation with PyTorch's autograd
        system, enabling end-to-end gradient flow through the DRR renderer.

        Usage:
            >>> renderer = SlangDiffDRRRenderer(volume, spacing)
            >>> rot = torch.tensor([0., 0., 0.], requires_grad=True)
            >>> trans = torch.tensor([0., 0., 0.], requires_grad=True)
            >>>
            >>> image = SlangDiffDRRFunction.apply(renderer, rot, trans)
            >>> loss = (image - target).pow(2).mean()
            >>> loss.backward()  # Gradients computed via Slang autodiff!
            >>>
            >>> print(rot.grad)    # ∂L/∂rotation
            >>> print(trans.grad)  # ∂L/∂translation
        """

        @staticmethod
        def forward(
            ctx,
            renderer: SlangDiffDRRRenderer,
            rotation: torch.Tensor,
            translation: torch.Tensor,
        ) -> torch.Tensor:
            """Forward pass: render DRR image.

            Args:
                ctx: Autograd context.
                renderer: SlangDiffDRRRenderer instance.
                rotation: Tensor of shape (3,) with Euler angles in radians.
                translation: Tensor of shape (3,) with translation in mm.

            Returns:
                Rendered image as tensor of shape (H, W).
            """
            ctx.renderer = renderer
            ctx.save_for_backward(rotation, translation)

            # Convert to numpy and render
            rot_np = rotation.detach().cpu().numpy()
            trans_np = translation.detach().cpu().numpy()

            image_np = renderer.render(rot_np, trans_np)

            device = rotation.device
            return torch.from_numpy(image_np).to(device)

        @staticmethod
        def backward(
            ctx,
            grad_output: torch.Tensor,
        ) -> tuple[None, torch.Tensor, torch.Tensor]:
            """Backward pass: compute gradients via Slang autodiff.

            Args:
                ctx: Autograd context with saved tensors.
                grad_output: Gradient of loss w.r.t. output image, shape (H, W).

            Returns:
                Tuple of (None, grad_rotation, grad_translation).
                First None is for the renderer argument.
            """
            rotation, translation = ctx.saved_tensors
            renderer = ctx.renderer

            rot_np = rotation.detach().cpu().numpy()
            trans_np = translation.detach().cpu().numpy()
            grad_out_np = grad_output.detach().cpu().numpy()

            # Use Slang's autodiff for gradient computation
            _, grads = renderer.render_with_gradients(
                rot_np, trans_np, grad_output=grad_out_np
            )

            grad_rotation = torch.from_numpy(grads['rotation']).to(rotation.device)
            grad_translation = torch.from_numpy(grads['translation']).to(translation.device)

            return None, grad_rotation, grad_translation


    class TorchSlangDiffDRR(torch.nn.Module):
        """PyTorch Module for Slang-based differentiable DRR.

        This wraps SlangDiffDRRRenderer as a torch.nn.Module, enabling:
        - Integration with PyTorch neural network pipelines
        - Compatibility with torch.compile()
        - Easy parameter management

        Example:
            >>> # As part of a registration network
            >>> class RegistrationNet(torch.nn.Module):
            ...     def __init__(self, volume, spacing):
            ...         super().__init__()
            ...         self.drr = TorchSlangDiffDRR(volume, spacing)
            ...         self.pose_net = PoseEstimator()
            ...
            ...     def forward(self, x):
            ...         pose = self.pose_net(x)
            ...         rotation, translation = pose[:, :3], pose[:, 3:]
            ...         return self.drr(rotation[0], translation[0])

            >>> # For direct pose optimization
            >>> drr = TorchSlangDiffDRR(volume, spacing)
            >>> rot = torch.tensor([0., 0., 0.], requires_grad=True)
            >>> trans = torch.tensor([0., 850., 0.], requires_grad=True)
            >>> optimizer = torch.optim.Adam([rot, trans], lr=0.01)
            >>>
            >>> for step in range(100):
            ...     optimizer.zero_grad()
            ...     synthetic = drr(rot, trans)
            ...     loss = -ncc(synthetic, target)  # Negative NCC
            ...     loss.backward()
            ...     optimizer.step()
        """

        def __init__(
            self,
            mu_volume: np.ndarray,
            spacing_zyx_mm: tuple[float, float, float],
            cfg: SlangDiffDRRConfig = SlangDiffDRRConfig(),
        ):
            """Initialize the PyTorch Slang DRR module.

            Args:
                mu_volume: 3D attenuation volume (Z, Y, X).
                spacing_zyx_mm: Voxel spacing in mm.
                cfg: Renderer configuration.
            """
            super().__init__()
            self._renderer = SlangDiffDRRRenderer(mu_volume, spacing_zyx_mm, cfg=cfg)
            self._cfg = cfg

        def forward(
            self,
            rotation: torch.Tensor,
            translation: torch.Tensor,
        ) -> torch.Tensor:
            """Forward pass through the differentiable renderer.

            Args:
                rotation: Tensor of shape (3,) or (N, 3) with Euler angles in radians.
                translation: Tensor of shape (3,) or (N, 3) with translation in mm.

            Returns:
                Rendered image(s) as tensor of shape (H, W) or (N, H, W).
            """
            if rotation.dim() == 1:
                return SlangDiffDRRFunction.apply(self._renderer, rotation, translation)
            else:
                # Batch rendering
                batch_size = rotation.shape[0]
                results = []
                for i in range(batch_size):
                    img = SlangDiffDRRFunction.apply(
                        self._renderer,
                        rotation[i],
                        translation[i],
                    )
                    results.append(img)
                return torch.stack(results)

        def render_numpy(
            self,
            rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
            translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ) -> np.ndarray:
            """Render directly to numpy (no gradients).

            Args:
                rotation: Euler angles in radians.
                translation: Translation in mm.

            Returns:
                Rendered image as numpy array.
            """
            return self._renderer.render(rotation, translation)

        @property
        def config(self) -> SlangDiffDRRConfig:
            """Return renderer configuration."""
            return self._cfg

        @property
        def renderer(self) -> SlangDiffDRRRenderer:
            """Access the underlying SlangDiffDRRRenderer."""
            return self._renderer

        def __repr__(self) -> str:
            return f"TorchSlangDiffDRR({self._renderer})"


# =============================================================================
# Convenience Functions
# =============================================================================

def render_diffdrr_slang(
    mu_volume: np.ndarray,
    spacing_zyx_mm: tuple[float, float, float],
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    cfg: SlangDiffDRRConfig = SlangDiffDRRConfig(),
) -> np.ndarray:
    """One-shot differentiable DRR rendering using Slang.

    This is a convenience function for quick rendering without explicitly
    creating a renderer instance.

    Args:
        mu_volume: 3D attenuation volume (Z, Y, X) in mm^-1.
        spacing_zyx_mm: Voxel spacing in mm.
        rotation: Euler angles in radians.
        translation: Translation in mm.
        cfg: Renderer configuration.

    Returns:
        Rendered DRR image as numpy array of shape (H, W).
    """
    renderer = SlangDiffDRRRenderer(mu_volume, spacing_zyx_mm, cfg=cfg)
    return renderer.render(rotation, translation)


def create_slang_diffdrr_optimizer(
    mu_volume: np.ndarray,
    spacing_zyx_mm: tuple[float, float, float],
    initial_rotation: np.ndarray,
    initial_translation: np.ndarray,
    cfg: SlangDiffDRRConfig = SlangDiffDRRConfig(),
    lr: float = 1e-2,
) -> tuple["TorchSlangDiffDRR", torch.Tensor, torch.Tensor, torch.optim.Optimizer]:
    """Create a Slang DiffDRR setup for gradient-based pose optimization.

    This helper function sets up everything needed for 2D/3D registration:
    - Slang DiffDRR module
    - Learnable rotation and translation parameters
    - Adam optimizer

    Args:
        mu_volume: 3D attenuation volume (Z, Y, X).
        spacing_zyx_mm: Voxel spacing in mm.
        initial_rotation: Initial rotation in radians, shape (3,).
        initial_translation: Initial translation in mm, shape (3,).
        cfg: Renderer configuration.
        lr: Learning rate for Adam optimizer.

    Returns:
        Tuple of (drr_module, rotation, translation, optimizer)

    Example:
        >>> drr, rot, trans, opt = create_slang_diffdrr_optimizer(
        ...     volume, spacing,
        ...     initial_rotation=[0, 0, 0],
        ...     initial_translation=[0, 850, 0],
        ...     lr=0.01,
        ... )
        >>>
        >>> for step in range(100):
        ...     opt.zero_grad()
        ...     synthetic = drr(rot, trans)
        ...     loss = mse_loss(synthetic, target)
        ...     loss.backward()
        ...     opt.step()
        ...     print(f"Step {step}: loss={loss.item():.4f}")
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for optimizer creation")

    drr = TorchSlangDiffDRR(mu_volume, spacing_zyx_mm, cfg)

    rotation = torch.tensor(
        np.asarray(initial_rotation, dtype=np.float32),
        requires_grad=True,
    )
    translation = torch.tensor(
        np.asarray(initial_translation, dtype=np.float32),
        requires_grad=True,
    )

    optimizer = torch.optim.Adam([rotation, translation], lr=lr)

    return drr, rotation, translation, optimizer
