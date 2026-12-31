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

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RealismConfig:
    """Phase-1 realism knobs for fluoroscopy intensity images.

    This is deliberately minimal and CPU-side (NumPy) so it can be applied to frames after rendering,
    regardless of whether rendering ran on CPU or GPU.

    Conventions:
    - Input is expected to be a non-negative float image (intensity-like), typically I = I0 * exp(-∫μ ds).
    - Output is float32 and stays in intensity units, so photon statistics apply to physical
      values and consecutive frames remain comparable. Mapping intensity to a display range
      belongs to :mod:`xray_simulator.display`; set normalize_output=True only for a one-off
      still, since a per-frame rescale makes a cine sequence flicker.
    """

    # Linear intensity scaling (applied before noise)
    gain: float = 1.0
    bias: float = 0.0

    # Noise models (applied in this order)
    poisson_photons: float = 0.0  # if >0, apply Poisson noise assuming this many photons at intensity=1
    gaussian_sigma: float = 0.0  # additive Gaussian noise sigma (in intensity units)

    # Optional blur (requires scipy). sigma in pixels.
    blur_sigma_px: float = 0.0

    # Output normalization (per-frame min/max; off by default, see class docstring)
    normalize_output: bool = False
    eps: float = 1e-8

    # Randomness
    seed: int | None = 0

    # Scatter, applied before gain: its share S / (P + S) of the signal of the whole frame, and
    # its (row, column) width
    scatter_fraction: float = 0.0
    scatter_sigma_px: tuple[float, float] = (60.0, 60.0)

    # Photons at intensity=1 from the tube settings, applied after scatter and before gain: the
    # detector counts photons before it amplifies, so gain leaves the relative noise alone and
    # bias the absolute one. Cannot be combined with poisson_photons, which would count twice
    tube_photons: float = 0.0

    # Share of the previous output kept in each frame of a sequence, applied after blur
    persistence: float = 0.0

    # Unsharp mask, applied last
    sharpen_amount: float = 0.0
    sharpen_sigma_px: float = 1.0

    def __post_init__(self) -> None:
        if self.tube_photons > 0.0 and self.poisson_photons > 0.0:
            raise ValueError("tube_photons and poisson_photons both add the photon noise; set only one of them")


class PersistenceState:
    """Detector signal carried from one frame of a sequence to the next.

    Use a new instance for every sequence, so that each one starts without a trail.
    """

    def __init__(self) -> None:
        self.previous: np.ndarray | None = None


def _smooth(img: np.ndarray, sigma: float | tuple[float, float], effect: str, mode: str = "nearest") -> np.ndarray:
    """Gaussian-smooth a frame. ``mode`` is the scipy name for what lies beyond the detector."""
    try:
        import scipy.ndimage
    except ImportError as exc:
        raise ImportError(f"realism effect {effect!r} requires scipy; install it with: pip install scipy") from exc
    return np.asarray(scipy.ndimage.gaussian_filter(img, sigma=sigma, mode=mode), dtype=np.float32)


# Coarse pixels per sigma when a haze is computed on a reduced grid. A sharp edge stays within
# about 0.3% of the full-resolution Gaussian.
_HAZE_SAMPLES_PER_SIGMA = 8


def _block_means(img: np.ndarray, count: int) -> np.ndarray:
    """Average the rows of a frame over ``count`` equal blocks, splitting rows on a block border."""
    size = img.shape[0]
    if count == size:
        return img
    width = size / count
    start = np.arange(count)[:, None] * width
    row = np.arange(size)
    overlap = np.clip(np.minimum(start + width, row + 1) - np.maximum(start, row), 0.0, None)
    return (overlap / width).astype(np.float32) @ img


def _haze(img: np.ndarray, sigma_px: tuple[float, float]) -> np.ndarray:
    """Gaussian-smooth a frame with a broad kernel, on a coarser grid where that loses nothing.

    The full-resolution filter costs time in proportion to sigma, hundreds of milliseconds
    for a 1024 x 1024 detector. The frame is mirrored at the detector border, so the haze
    holds as much signal as the frame it came from.
    """
    counts = [
        min(size, max(1, math.ceil(size * _HAZE_SAMPLES_PER_SIGMA / sigma))) for size, sigma in zip(img.shape, sigma_px)
    ]
    coarse = _block_means(_block_means(img, counts[0]).T, counts[1]).T
    # Two detector lengths already level a mirrored frame out completely; the limit keeps the
    # cost of an extreme width bounded.
    widths = [min(sigma * count / size, 2.0 * count) for sigma, count, size in zip(sigma_px, counts, img.shape)]
    coarse = _smooth(coarse, (widths[0], widths[1]), "scatter", mode="reflect")
    for axis, (size, count) in enumerate(zip(img.shape, counts)):
        if count == size:
            continue
        # Linear interpolation between block centers, along one axis at a time. A mirrored
        # frame is level at the border, so the outermost half block holds its value.
        position = np.clip((np.arange(size) + 0.5) * (count / size) - 0.5, 0.0, count - 1.0)
        low = np.floor(position).astype(np.intp)
        high = np.minimum(low + 1, count - 1)
        weight = (position - low).astype(np.float32).reshape((-1, 1) if axis == 0 else (1, -1))
        coarse = np.take(coarse, low, axis=axis) * (1.0 - weight) + np.take(coarse, high, axis=axis) * weight
    return coarse


def _add_scatter(img: np.ndarray, cfg: RealismConfig) -> np.ndarray:
    """Replace part of the primary signal by a smooth haze, keeping the total signal level.

    Scatter is modeled as the primary image convolved with a broad kernel. The total is held
    constant, as exposure control does, so a flat field and the display range stay put while a
    detail much smaller than the kernel keeps ``1 - scatter_fraction`` of its contrast. The
    fraction holds for the whole frame: in a shadow the scatter share is higher.
    """
    fraction = float(cfg.scatter_fraction)
    return (1.0 - fraction) * img + fraction * _haze(img, cfg.scatter_sigma_px)


def apply_realism(
    img: np.ndarray,
    cfg: RealismConfig = RealismConfig(),
    state: PersistenceState | None = None,
) -> np.ndarray:
    """Apply realism effects to a 2D frame.

    The order is scatter, tube photon noise, gain/bias, Poisson noise, Gaussian noise, blur, persistence, sharpening.

    Args:
        img: Non-negative intensity image.
        cfg: Effects to apply.
        state: Carries the detector signal between the frames of one sequence and is updated
            in place. Without it the frame stands alone and ``cfg.persistence`` has no effect.

    Returns:
        Processed float32 image, in intensity units unless ``cfg.normalize_output`` is set.
    """
    if img.ndim != 2:
        raise ValueError(f"Expected 2D image; got shape={img.shape}")

    out = img.astype(np.float32, copy=True)
    if float(cfg.scatter_fraction) > 0.0:
        out = _add_scatter(out, cfg)

    rng = np.random.default_rng(cfg.seed) if cfg.seed is not None else np.random.default_rng()

    if float(cfg.tube_photons) > 0.0:
        lam = np.clip(out, 0.0, None) * float(cfg.tube_photons)
        out = rng.poisson(lam=lam).astype(np.float32) / float(cfg.tube_photons)

    out = out * float(cfg.gain) + float(cfg.bias)
    out = np.clip(out, 0.0, None)

    if float(cfg.poisson_photons) > 0.0:
        lam = np.clip(out, 0.0, None) * float(cfg.poisson_photons)
        # Poisson on photon counts, then convert back to intensity units
        out = rng.poisson(lam=lam).astype(np.float32) / float(cfg.poisson_photons)

    if float(cfg.gaussian_sigma) > 0.0:
        out = out + rng.normal(loc=0.0, scale=float(cfg.gaussian_sigma), size=out.shape).astype(np.float32)
        out = np.clip(out, 0.0, None)

    if float(cfg.blur_sigma_px) > 0.0:
        try:
            import scipy.ndimage  # type: ignore

            out = scipy.ndimage.gaussian_filter(out, sigma=float(cfg.blur_sigma_px)).astype(np.float32, copy=False)
        except Exception:
            # Keep it as a soft dependency; blur is optional in Phase-1.
            pass

    if float(cfg.persistence) > 0.0 and state is not None:
        if state.previous is not None:
            if state.previous.shape != out.shape:
                raise ValueError(
                    f"persistence state holds a {state.previous.shape} frame, got {out.shape}; "
                    "use a new PersistenceState for every sequence"
                )
            kept = float(cfg.persistence)
            out = (1.0 - kept) * out + kept * state.previous
    # The persistence state stays unsharpened, so overshoot does not build up over frames.
    detected = out

    if float(cfg.sharpen_amount) > 0.0:
        detail = out - _smooth(out, float(cfg.sharpen_sigma_px), "sharpening")
        out = np.clip(out + float(cfg.sharpen_amount) * detail, 0.0, None)

    if cfg.normalize_output:
        vmin = float(np.min(out))
        vmax = float(np.max(out))
        out = (out - vmin) / (vmax - vmin + float(cfg.eps))

    if float(cfg.persistence) > 0.0 and state is not None:
        # Stored once the frame is complete, so a failed call leaves no trace. A copy: the
        # caller owns the returned frame and may modify it.
        state.previous = detected.copy()

    return out.astype(np.float32, copy=False)
