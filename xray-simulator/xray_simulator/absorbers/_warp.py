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

"""Launch plumbing shared by the Warp chord integrators."""

from __future__ import annotations

from typing import Any

import warp as wp

from .rays import DetectorRays

# A ray that passes a node this close to the joint plane is split between the two segments, for a
# radius of a millimetre and up; a thinner tube gets the same hundredth of its radius. Far below a
# detector pixel, and far above what float32 rounds a coordinate a few hundred millimetres from
# the origin.
JOINT_BLEND_MM = 1.0e-2


@wp.func
def soften_joint(source: wp.vec3, direction: wp.vec3, node: wp.vec3, normal: wp.vec3, radius: float) -> wp.vec3:
    """How a ray sees the plane between two segments: ``(share, behind, ahead)``.

    A ray lying in the plane is on neither side of it, so clipping cannot give the ray to one of
    the segments: both would count it, or through rounding neither. The plane is therefore put
    ``behind`` the node for a ``share`` of the ray and ``ahead`` of it for the rest, ahead being
    where ``normal`` points, each a full blend clear of where the ray passes the node. In the plane
    that gives each side half, and a rounding error moves the split a little rather than all of the
    chord. The mean of the two positions is the plane itself, so a ray crossing it at an angle keeps
    its chord on either side. The two segments make the same cuts, so together they hold exactly
    the whole chord, at any angle and taper.

    ``(1, 0, 0)`` is the plane itself, for every ray that passes the node further from it than the
    blend, and for a zero normal, which is no plane. The split reaches it continuously.
    """
    nearest = source - node
    nearest = nearest - direction * wp.dot(nearest, direction)
    distance = wp.dot(nearest, normal)
    blend = JOINT_BLEND_MM * wp.min(radius, 1.0)
    if wp.abs(distance) >= blend or wp.dot(normal, normal) < 0.5:
        return wp.vec3(1.0, 0.0, 0.0)
    return wp.vec3(0.5 + 0.5 * distance / blend, blend - distance, blend + distance)


@wp.func
def joint_cut(index: int, start: wp.vec3, end: wp.vec3) -> wp.vec3:
    """One of the three cuts a segment's two softened planes make: ``(weight, start shift, end shift)``.

    ``start`` and ``end`` are :func:`soften_joint` at either end, each with its normal pointing into
    the segment; the shifts are along the axis. The weights add up to one, and for a ray clear of
    both planes the middle cut has all of it and no shift. The ends share one split, a ray being
    past a later plane only as far as it is past the earlier one, so a chain of segments shorter
    than the blend still adds up.
    """
    past_start = start[0]
    past_end = 1.0 - end[0]
    if index == 0:
        return wp.vec3(wp.min(past_start, past_end), -start[1], -end[2])
    if index == 2:
        return wp.vec3(1.0 - wp.max(past_start, past_end), start[2], end[1])
    if past_start >= past_end:
        return wp.vec3(past_start - past_end, -start[1], end[1])
    return wp.vec3(past_end - past_start, start[2], -end[2])


def warp_rays(rays: DetectorRays) -> tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]:
    """Source, first pixel and pixel steps as kernel arguments."""
    return tuple(
        wp.vec3(*(float(value) for value in vector))
        for vector in (rays.source_mm, rays.first_pixel_mm, rays.column_step_mm, rays.row_step_mm)
    )


def torch_stream(device: Any, as_torch: bool) -> Any:
    """Torch's current stream on ``device``, so a copy handed to torch cannot overtake the kernel."""
    if not (as_torch and device.is_cuda):
        return None
    return wp.stream_from_torch(wp.device_to_torch(device))


def read_out(buffer: wp.array, *, as_torch: bool) -> Any:
    """Snapshot a reused output buffer.

    Copied because the buffer is overwritten next frame, and on a CPU device ``numpy()`` is a view
    onto it rather than a snapshot.
    """
    if as_torch:
        return wp.to_torch(buffer).clone()
    return buffer.numpy().copy()
