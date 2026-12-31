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

"""A catheter composited into the beam as attenuating geometry.

Each span between two nodes is a cylinder carrying its own linear attenuation coefficient, and
its contribution ``sum(mu_i * chord_i)`` is added to the line integral the volume produced.
Occlusion by dense anatomy, cone-beam magnification and detector blur then follow from the
geometry rather than being painted onto the finished image.

Chords are solved analytically rather than sampled, because a half-millimetre shaft is thinner
than a sensible march step and sampling aliases it in and out of view along its length. Spans
end flat rather than rounded, so consecutive spans meet at a shared plane instead of overlapping:
solvers place nodes a fraction of a millimetre apart, and rounded ends would have several spans
claiming the same material. A ray lying in a shared plane is split between the two
spans. What flat ends leave unmodelled is a wedge on the outside of each bend, roughly the radius
times the half-angle, well under a pixel for a catheter.

Requires ``warp-lang`` (the ``warp`` extra).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import warp as wp

from ._warp import joint_cut, read_out, soften_joint, torch_stream, warp_rays
from .rays import DetectorRays

# Below this a span carries no geometry: its endpoints coincide and its axis is undefined.
_MIN_SEGMENT_MM = 1.0e-6


@dataclass(frozen=True, slots=True)
class CatheterMaterial:
    """Attenuation of the catheter shaft and of the radiopaque band at its tip.

    The defaults describe a braided nitinol shaft ending in a tungsten-loaded marker band:
    nitinol around 0.8, tungsten around 3.0 and platinum around 5.0 per millimetre. A marker is
    what makes the tip readable on a live image, so it is worth carrying separately -- a uniform
    shaft gives an operator no cue for where the tip actually is.
    """

    shaft_mu_per_mm: float = 0.8
    tip_mu_per_mm: float = 3.0
    tip_length_mm: float = 2.0

    def __post_init__(self) -> None:
        for name in ("shaft_mu_per_mm", "tip_mu_per_mm", "tip_length_mm"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")

    def segment_mu_per_mm(self, segment_lengths_mm: np.ndarray) -> np.ndarray:
        """Assign a coefficient to every span, marking the distal end radiopaque.

        Node order runs from the base to the tip, so the marker occupies the final
        ``tip_length_mm`` of the polyline rather than a fixed number of spans, whose length
        depends on the solver.
        """
        lengths = np.asarray(segment_lengths_mm, dtype=np.float64)
        distance_to_tip_mm = np.cumsum(lengths[::-1])[::-1] - 0.5 * lengths
        return np.where(
            distance_to_tip_mm <= self.tip_length_mm,
            self.tip_mu_per_mm,
            self.shaft_mu_per_mm,
        ).astype(np.float32)


@wp.func
def _clipped_chord(
    radial: wp.vec2, beam: wp.vec2, axial_offset: float, axial_direction: float, low: float, high: float
) -> float:
    """Length of the ray within the radius, on the beam, and between two planes across the axis."""
    entry = radial[0]
    exit_ = radial[1]
    if exit_ > entry:
        if wp.abs(axial_direction) > 1.0e-12:
            first = (low - axial_offset) / axial_direction
            second = (high - axial_offset) / axial_direction
            entry = wp.max(entry, wp.min(first, second))
            exit_ = wp.min(exit_, wp.max(first, second))
        elif axial_offset < low or axial_offset > high:
            exit_ = entry - 1.0
    # A cylinder is convex, so this is one contiguous interval; keep the part of it that lies
    # on the beam between the source and the detector.
    entry = wp.max(entry, beam[0])
    exit_ = wp.min(exit_, beam[1])
    if exit_ > entry:
        return exit_ - entry
    return 0.0


@wp.func
def _cylinder_chord(
    origin: wp.vec3,
    direction: wp.vec3,
    start: wp.vec3,
    end: wp.vec3,
    radius: float,
    span: float,
) -> float:
    """Length of the ray lying inside one span, in the units of the endpoints.

    A ray lying in an end plane is shared with the neighbouring span; see :func:`soften_joint`.
    """
    axis = end - start
    length = wp.length(axis)
    if length <= _MIN_SEGMENT_MM:
        return 0.0
    axis = axis / length
    # Re-origin at the ray's closest approach to the span: from the source, hundreds of
    # millimetres out, float32 loses a sub-millimetre radius in the squared offset. Chords
    # are differences of the ray parameter, so only the beam limits need shifting back.
    shift = wp.dot(0.5 * (start + end) - origin, direction)
    local_origin = origin + direction * shift
    offset = local_origin - start
    axial_direction = wp.dot(direction, axis)
    axial_offset = wp.dot(offset, axis)
    radial_direction = direction - axis * axial_direction
    radial_offset = offset - axis * axial_offset

    # Within `radius` of the axis, from the quadratic in the plane normal to it.
    quadratic = wp.dot(radial_direction, radial_direction)
    radial = wp.dot(radial_offset, radial_offset) - radius * radius
    entry = float(0.0)
    exit_ = float(-1.0)
    if quadratic > 1.0e-12:
        linear = 2.0 * wp.dot(radial_direction, radial_offset)
        discriminant = linear * linear - 4.0 * quadratic * radial
        if discriminant > 0.0:
            root = wp.sqrt(discriminant)
            entry = (-linear - root) / (2.0 * quadratic)
            exit_ = (-linear + root) / (2.0 * quadratic)
    elif radial < 0.0:
        # The ray runs along the axis inside the shaft, so only the end planes bound it.
        entry = -1.0e30
        exit_ = 1.0e30
    if exit_ <= entry:
        return 0.0

    # Between the two end planes, which is what keeps neighbouring spans from overlapping.
    interval = wp.vec2(entry, exit_)
    beam = wp.vec2(-shift, span - shift)
    start_joint = soften_joint(origin, direction, start, axis, radius)
    end_joint = soften_joint(origin, direction, end, -axis, radius)
    chord = float(0.0)
    for index in range(3):
        cut = joint_cut(index, start_joint, end_joint)
        if cut[0] > 0.0:
            chord += cut[0] * _clipped_chord(interval, beam, axial_offset, axial_direction, cut[1], length + cut[2])
    return chord


@wp.kernel
def _accumulate_catheter_line_integral(
    source: wp.vec3,
    first_pixel: wp.vec3,
    column_step: wp.vec3,
    row_step: wp.vec3,
    starts: wp.array(dtype=wp.vec3),
    ends: wp.array(dtype=wp.vec3),
    mu_per_mm: wp.array(dtype=float),
    radius_mm: float,
    line_integral: wp.array2d(dtype=float),
) -> None:
    row, column = wp.tid()
    beam = first_pixel + column_step * float(column) + row_step * float(row) - source
    span = wp.length(beam)
    total = float(0.0)
    if span > 1.0e-6:
        direction = beam / span
        for index in range(starts.shape[0]):
            total += mu_per_mm[index] * _cylinder_chord(source, direction, starts[index], ends[index], radius_mm, span)
    line_integral[row, column] = total


@wp.kernel
def _accumulate_catheter_line_integral_batch(
    sources: wp.array(dtype=wp.vec3),
    first_pixels: wp.array(dtype=wp.vec3),
    column_steps: wp.array(dtype=wp.vec3),
    row_steps: wp.array(dtype=wp.vec3),
    starts: wp.array2d(dtype=wp.vec3),
    ends: wp.array2d(dtype=wp.vec3),
    mu_per_mm: wp.array2d(dtype=float),
    segment_counts: wp.array(dtype=int),
    radius_mm: float,
    line_integral: wp.array3d(dtype=float),
) -> None:
    projection, row, column = wp.tid()
    source = sources[projection]
    beam = first_pixels[projection] + column_steps[projection] * float(column) + row_steps[projection] * float(row)
    beam = beam - source
    span = wp.length(beam)
    total = float(0.0)
    if span > 1.0e-6:
        direction = beam / span
        for index in range(segment_counts[projection]):
            total += mu_per_mm[projection, index] * _cylinder_chord(
                source, direction, starts[projection, index], ends[projection, index], radius_mm, span
            )
    line_integral[projection, row, column] = total


class CatheterAttenuation:
    """The catheter's own contribution to a projection's line integral."""

    def __init__(self, material: CatheterMaterial | None = None, *, device: str | None = None) -> None:
        self._material = material if material is not None else CatheterMaterial()
        self._device = wp.get_device(device)
        self._line_integral: wp.array | None = None
        self._batch_line_integral: wp.array | None = None
        self._parts: dict[str, CatheterAttenuation] | None = None

    @property
    def material(self) -> CatheterMaterial:
        return self._material

    def line_integral(
        self,
        points_mm: np.ndarray,
        radius_mm: float,
        rays: DetectorRays,
        *,
        as_torch: bool = False,
    ) -> Any:
        """Return ``sum(mu_i * chord_i)`` per pixel, ``(height, width)``.

        Args:
            points_mm: Active nodes, ``(nodes, 3)``, ordered base to tip, in the frame ``rays``
                is expressed in.
            radius_mm: Shaft radius.
            rays: The projection to integrate along.
            as_torch: Keep the result on this instance's device as a torch tensor.
        """
        points = np.asarray(points_mm, dtype=np.float32)
        if points.ndim != 2 or points.shape[-1] != 3:
            raise ValueError("points_mm must have shape (num_nodes, 3)")
        if not np.isfinite(points).all():
            raise ValueError("points_mm must contain only finite values")
        radius = float(radius_mm)
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError(f"radius_mm must be positive and finite, got {radius_mm}")

        buffer = self._buffer(height=rays.height, width=rays.width)
        starts = points[:-1]
        ends = points[1:]
        lengths_mm = np.linalg.norm(ends - starts, axis=-1)
        carries_geometry = lengths_mm > _MIN_SEGMENT_MM
        if not carries_geometry.any():
            buffer.zero_()
            return read_out(buffer, as_torch=as_torch)
        mu_per_mm = self._material.segment_mu_per_mm(lengths_mm)[carries_geometry]

        with wp.ScopedStream(torch_stream(self._device, as_torch)):
            wp.launch(
                _accumulate_catheter_line_integral,
                dim=(rays.height, rays.width),
                inputs=[
                    *warp_rays(rays),
                    wp.array(starts[carries_geometry], dtype=wp.vec3, device=self._device),
                    wp.array(ends[carries_geometry], dtype=wp.vec3, device=self._device),
                    wp.array(mu_per_mm, dtype=float, device=self._device),
                    radius,
                    buffer,
                ],
                device=self._device,
            )
        return read_out(buffer, as_torch=as_torch)

    def line_integral_batch(
        self,
        points_mm: np.ndarray,
        valid_nodes: Sequence[int],
        radius_mm: float,
        rays: Sequence[DetectorRays],
        *,
        as_torch: bool = False,
    ) -> Any:
        """Return :meth:`line_integral` for many catheters and projections in one launch.

        Each catheter is integrated along its own projection, so a batch of environments costs one
        kernel launch and one upload instead of one of each per environment.

        Args:
            points_mm: Nodes of every catheter, ``(batch, max_nodes, 3)``, each ordered base to tip.
                Rows past a catheter's ``valid_nodes`` are ignored.
            valid_nodes: Active node count per catheter, ``(batch,)``. Fewer than two transmit fully.
            radius_mm: Shaft radius, shared by the batch.
            rays: One projection per catheter, all of one detector size.
            as_torch: Keep the result on this instance's device as a torch tensor.

        Returns:
            ``sum(mu_i * chord_i)`` per pixel, ``(batch, height, width)``.
        """
        points = np.asarray(points_mm, dtype=np.float32)
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("points_mm must have shape (batch, max_nodes, 3)")
        counts = np.asarray(valid_nodes, dtype=np.int64)
        batch = points.shape[0]
        if counts.shape != (batch,):
            raise ValueError(f"valid_nodes must give one count per catheter, got shape {counts.shape} for {batch}")
        if ((counts < 0) | (counts > points.shape[1])).any():
            raise ValueError(f"valid_nodes must lie in [0, {points.shape[1]}], got {counts.tolist()}")
        rays = list(rays)
        if len(rays) != batch:
            raise ValueError(f"rays must give one projection per catheter, got {len(rays)} for {batch}")
        if batch == 0:
            raise ValueError("a batch needs at least one catheter")
        height, width = rays[0].height, rays[0].width
        if any((ray.height, ray.width) != (height, width) for ray in rays):
            raise ValueError("every projection in a batch must have the same detector size")
        radius = float(radius_mm)
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError(f"radius_mm must be positive and finite, got {radius_mm}")

        spans = max(points.shape[1] - 1, 1)
        starts = np.zeros((batch, spans, 3), dtype=np.float32)
        ends = np.zeros_like(starts)
        mu_per_mm = np.zeros((batch, spans), dtype=np.float32)
        segment_counts = np.zeros(batch, dtype=np.int32)
        for index, count in enumerate(counts):
            active = points[index, :count]
            if not np.isfinite(active).all():
                raise ValueError(f"points_mm of catheter {index} must contain only finite values")
            if count < 2:
                continue
            lengths_mm = np.linalg.norm(active[1:] - active[:-1], axis=-1)
            carries_geometry = lengths_mm > _MIN_SEGMENT_MM
            kept = int(carries_geometry.sum())
            starts[index, :kept] = active[:-1][carries_geometry]
            ends[index, :kept] = active[1:][carries_geometry]
            mu_per_mm[index, :kept] = self._material.segment_mu_per_mm(lengths_mm)[carries_geometry]
            segment_counts[index] = kept

        vectors = np.asarray(
            [[ray.source_mm, ray.first_pixel_mm, ray.column_step_mm, ray.row_step_mm] for ray in rays],
            dtype=np.float32,
        )
        buffer = self._batch_buffer(batch=batch, height=height, width=width)
        with wp.ScopedStream(torch_stream(self._device, as_torch)):
            wp.launch(
                _accumulate_catheter_line_integral_batch,
                dim=(batch, height, width),
                inputs=[
                    *(wp.array(vectors[:, slot], dtype=wp.vec3, device=self._device) for slot in range(4)),
                    wp.array(starts, dtype=wp.vec3, device=self._device),
                    wp.array(ends, dtype=wp.vec3, device=self._device),
                    wp.array(mu_per_mm, dtype=float, device=self._device),
                    wp.array(segment_counts, dtype=int, device=self._device),
                    radius,
                    buffer,
                ],
                device=self._device,
            )
        return read_out(buffer, as_torch=as_torch)

    def attenuation_by_material(
        self, points_mm: np.ndarray, radius_mm: float, rays: DetectorRays
    ) -> dict[str, np.ndarray]:
        """Return the line integral of the nitinol shaft and of the tungsten marker apart.

        The coefficients of :class:`CatheterMaterial` are taken as the values at 60 keV, and the
        marker follows the curve of tungsten, whatever metal its coefficient stands for. The
        two parts add up to :meth:`line_integral`.
        """
        if self._parts is None:
            device = str(self._device)
            self._parts = {
                "nitinol": CatheterAttenuation(replace(self._material, tip_mu_per_mm=0.0), device=device),
                "tungsten": CatheterAttenuation(replace(self._material, shaft_mu_per_mm=0.0), device=device),
            }
        return {name: part.line_integral(points_mm, radius_mm, rays) for name, part in self._parts.items()}

    def posed(self, points_mm: np.ndarray, radius_mm: float) -> PosedCatheter:
        """This frame's catheter as an :class:`~xray_simulator.absorbers.Absorber`."""
        return PosedCatheter(self, np.asarray(points_mm, dtype=np.float32), float(radius_mm))

    def _buffer(self, *, height: int, width: int) -> wp.array:
        """One detector-sized buffer, reused so a cine run does not churn allocations."""
        if self._line_integral is None or self._line_integral.shape != (height, width):
            self._line_integral = wp.zeros((height, width), dtype=float, device=self._device)
        return self._line_integral

    def _batch_buffer(self, *, batch: int, height: int, width: int) -> wp.array:
        """The batched counterpart of :meth:`_buffer`."""
        if self._batch_line_integral is None or self._batch_line_integral.shape != (batch, height, width):
            self._batch_line_integral = wp.zeros((batch, height, width), dtype=float, device=self._device)
        return self._batch_line_integral


@dataclass(frozen=True, slots=True)
class PosedCatheter:
    """A catheter at one frame's node positions, ready to composite."""

    attenuation: CatheterAttenuation
    points_mm: np.ndarray
    radius_mm: float

    def line_integral(self, rays: DetectorRays, *, as_torch: bool = False) -> Any:
        return self.attenuation.line_integral(self.points_mm, self.radius_mm, rays, as_torch=as_torch)

    def attenuation_by_material(self, rays: DetectorRays) -> dict[str, np.ndarray]:
        return self.attenuation.attenuation_by_material(self.points_mm, self.radius_mm, rays)


__all__ = ["CatheterAttenuation", "CatheterMaterial", "PosedCatheter"]
