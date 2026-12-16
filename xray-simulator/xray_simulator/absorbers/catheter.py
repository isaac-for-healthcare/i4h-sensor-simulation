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
claiming the same material. What that leaves unmodelled is a wedge on the outside of each bend,
roughly the radius times the half-angle, well under a pixel for a catheter.

Requires ``warp-lang`` (the ``warp`` extra).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from ._warp import read_out, torch_stream, warp_rays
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
def _cylinder_chord(
    origin: wp.vec3,
    direction: wp.vec3,
    start: wp.vec3,
    end: wp.vec3,
    radius: float,
    span: float,
) -> float:
    """Length of the ray lying inside one span, in the units of the endpoints."""
    axis = end - start
    length = wp.length(axis)
    chord = float(0.0)
    if length > _MIN_SEGMENT_MM:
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

        # Between the two end planes, which is what keeps neighbouring spans from overlapping.
        if exit_ > entry:
            if wp.abs(axial_direction) > 1.0e-12:
                first = -axial_offset / axial_direction
                second = (length - axial_offset) / axial_direction
                entry = wp.max(entry, wp.min(first, second))
                exit_ = wp.min(exit_, wp.max(first, second))
            elif axial_offset < 0.0 or axial_offset > length:
                exit_ = entry - 1.0

        # A cylinder is convex, so this is one contiguous interval; keep the part of it that lies
        # on the beam between the source and the detector.
        entry = wp.max(entry, -shift)
        exit_ = wp.min(exit_, span - shift)
        if exit_ > entry:
            chord = exit_ - entry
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
def _segment_pixel_bounds(
    sources: wp.array(dtype=wp.vec3),
    first_pixels: wp.array(dtype=wp.vec3),
    column_steps: wp.array(dtype=wp.vec3),
    row_steps: wp.array(dtype=wp.vec3),
    starts: wp.array2d(dtype=wp.vec3),
    ends: wp.array2d(dtype=wp.vec3),
    segment_counts: wp.array(dtype=int),
    radius_mm: float,
    bounds: wp.array2d(dtype=wp.vec4),
) -> None:
    """A pixel box ``(column min, column max, row min, row max)`` holding every ray that can cross a span.

    Both ends are projected onto the detector and padded by twice the shaft's projected radius plus two
    pixels; the projected span lies between its ends, so a ray outside the box misses the span entirely.
    Degenerate geometry gets an unbounded box.
    """
    projection, index = wp.tid()
    unbounded = wp.vec4(-1.0e30, 1.0e30, -1.0e30, 1.0e30)
    if index >= segment_counts[projection]:
        bounds[projection, index] = unbounded
        return
    source = sources[projection]
    first = first_pixels[projection]
    column_step = column_steps[projection]
    row_step = row_steps[projection]
    normal = wp.cross(column_step, row_step)
    column_sq = wp.dot(column_step, column_step)
    row_sq = wp.dot(row_step, row_step)
    lo_u = float(1.0e30)
    hi_u = float(-1.0e30)
    lo_v = float(1.0e30)
    hi_v = float(-1.0e30)
    ok = int(1)
    for end in range(2):
        point = starts[projection, index]
        if end == 1:
            point = ends[projection, index]
        toward = point - source
        facing = wp.dot(toward, normal)
        if wp.abs(facing) < 1.0e-12:
            ok = 0
        else:
            scale = wp.dot(first - source, normal) / facing  # detector distance over point distance, along the ray
            if scale <= 0.0:
                ok = 0
            else:
                on_detector = source + toward * scale - first
                u = wp.dot(on_detector, column_step) / column_sq
                v = wp.dot(on_detector, row_step) / row_sq
                pad = 2.0 * radius_mm * scale / wp.sqrt(wp.min(column_sq, row_sq)) + 2.0
                lo_u = wp.min(lo_u, u - pad)
                hi_u = wp.max(hi_u, u + pad)
                lo_v = wp.min(lo_v, v - pad)
                hi_v = wp.max(hi_v, v + pad)
    if ok == 0:
        bounds[projection, index] = unbounded
    else:
        bounds[projection, index] = wp.vec4(lo_u, hi_u, lo_v, hi_v)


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
    bounds: wp.array2d(dtype=wp.vec4),
    radius_mm: float,
    line_integral: wp.array3d(dtype=float),
) -> None:
    projection, row, column = wp.tid()
    u = float(column)
    v = float(row)
    source = sources[projection]
    beam = first_pixels[projection] + column_steps[projection] * float(column) + row_steps[projection] * float(row)
    beam = beam - source
    span = wp.length(beam)
    total = float(0.0)
    if span > 1.0e-6:
        direction = beam / span
        for index in range(segment_counts[projection]):
            # A span whose pixel box misses this pixel has a zero chord here, and adding zero changes nothing.
            box = bounds[projection, index]
            if u >= box[0] and u <= box[1] and v >= box[2] and v <= box[3]:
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
        self._bounds: wp.array | None = None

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

        starts, ends, mu_per_mm, segment_counts = self._batch_segments(points, counts)

        vectors = np.asarray(
            [[ray.source_mm, ray.first_pixel_mm, ray.column_step_mm, ray.row_step_mm] for ray in rays],
            dtype=np.float32,
        )
        buffer = self._batch_buffer(batch=batch, height=height, width=width)
        with wp.ScopedStream(torch_stream(self._device, as_torch)):
            rays = [wp.array(vectors[:, slot], dtype=wp.vec3, device=self._device) for slot in range(4)]
            starts_device = wp.array(starts, dtype=wp.vec3, device=self._device)
            ends_device = wp.array(ends, dtype=wp.vec3, device=self._device)
            counts_device = wp.array(segment_counts, dtype=int, device=self._device)
            bounds = self._bounds_buffer(batch=batch, spans=starts.shape[1])
            wp.launch(
                _segment_pixel_bounds,
                dim=(batch, starts.shape[1]),
                inputs=[*rays, starts_device, ends_device, counts_device, radius, bounds],
                device=self._device,
            )
            wp.launch(
                _accumulate_catheter_line_integral_batch,
                dim=(batch, height, width),
                inputs=[
                    *rays,
                    starts_device,
                    ends_device,
                    wp.array(mu_per_mm, dtype=float, device=self._device),
                    counts_device,
                    bounds,
                    radius,
                    buffer,
                ],
                device=self._device,
            )
        return read_out(buffer, as_torch=as_torch)

    def _batch_segments(
        self, points: np.ndarray, counts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Each catheter's spans longer than ``_MIN_SEGMENT_MM``, packed from slot 0, with their coefficients.

        The whole batch at once: the same per-span length, threshold and
        :meth:`CatheterMaterial.segment_mu_per_mm` arithmetic as one catheter at a time, so the
        arrays are identical to a per-catheter loop.
        """
        batch, nodes = points.shape[:2]
        spans = max(nodes - 1, 1)
        starts = np.zeros((batch, spans, 3), dtype=np.float32)
        ends = np.zeros_like(starts)
        mu_per_mm = np.zeros((batch, spans), dtype=np.float32)
        segment_counts = np.zeros(batch, dtype=np.int32)
        active_node = np.arange(nodes)[None, :] < counts[:, None]
        finite = np.isfinite(points).all(axis=-1) | ~active_node
        bad = np.flatnonzero(~finite.all(axis=1))
        if bad.size:
            raise ValueError(f"points_mm of catheter {int(bad[0])} must contain only finite values")
        if nodes < 2:
            return starts, ends, mu_per_mm, segment_counts
        with np.errstate(invalid="ignore", over="ignore"):  # inactive padding may hold inf or nan
            lengths_mm = np.linalg.norm(points[:, 1:] - points[:, :-1], axis=-1)
        active_span = np.arange(nodes - 1)[None, :] < (counts - 1)[:, None]
        carries_geometry = active_span & (lengths_mm > _MIN_SEGMENT_MM)
        # segment_mu_per_mm per catheter: the distance to the tip is a reversed running sum of that
        # catheter's active spans. Inactive spans are zero, so prepending them to the reversed sum adds
        # 0.0 and leaves every partial sum unchanged.
        material = self._material
        lengths64 = np.where(active_span, lengths_mm, 0.0).astype(np.float64)
        distance_to_tip_mm = np.cumsum(lengths64[:, ::-1], axis=1)[:, ::-1] - 0.5 * lengths64
        mu = np.where(distance_to_tip_mm <= material.tip_length_mm, material.tip_mu_per_mm, material.shaft_mu_per_mm)
        mu = mu.astype(np.float32)
        segment_counts[:] = carries_geometry.sum(axis=1)
        if np.array_equal(carries_geometry, active_span):
            # No span is dropped, so every kept span stays in its own slot.
            keep = carries_geometry[..., None]
            starts[:, : nodes - 1] = np.where(keep, points[:, :-1], 0)
            ends[:, : nodes - 1] = np.where(keep, points[:, 1:], 0)
            mu_per_mm[:, : nodes - 1] = np.where(carries_geometry, mu, 0)
            return starts, ends, mu_per_mm, segment_counts
        rows, cols = np.nonzero(carries_geometry)
        slots = (np.cumsum(carries_geometry, axis=1) - 1)[rows, cols]
        starts[rows, slots] = points[rows, cols]
        ends[rows, slots] = points[rows, cols + 1]
        mu_per_mm[rows, slots] = mu[rows, cols]
        return starts, ends, mu_per_mm, segment_counts

    def posed(self, points_mm: np.ndarray, radius_mm: float) -> PosedCatheter:
        """This frame's catheter as an :class:`~xray_simulator.absorbers.Absorber`."""
        return PosedCatheter(self, np.asarray(points_mm, dtype=np.float32), float(radius_mm))

    def _buffer(self, *, height: int, width: int) -> wp.array:
        """One detector-sized buffer, reused so a cine run does not churn allocations."""
        if self._line_integral is None or self._line_integral.shape != (height, width):
            self._line_integral = wp.zeros((height, width), dtype=float, device=self._device)
        return self._line_integral

    def _bounds_buffer(self, *, batch: int, spans: int) -> wp.array:
        """Per-span pixel boxes of a batch, reused while the batch keeps its shape."""
        if self._bounds is None or self._bounds.shape != (batch, spans):
            self._bounds = wp.zeros((batch, spans), dtype=wp.vec4, device=self._device)
        return self._bounds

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


__all__ = ["CatheterAttenuation", "CatheterMaterial", "PosedCatheter"]
