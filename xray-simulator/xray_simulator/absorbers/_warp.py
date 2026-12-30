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

# Half the width over which a ray in the plane of a joint passes from one segment to the other, for
# a radius of a millimetre and up; a thinner tube gets the same hundredth of its radius. Far below
# a detector pixel, and far above what float32 rounds a coordinate a few hundred millimetres from
# the origin.
_JOINT_BLEND_MM = 1.0e-2


@wp.func
def joint_share(
    source: wp.vec3, direction: wp.vec3, node: wp.vec3, normal: wp.vec3, axis: wp.vec3, radius: float
) -> float:
    """Part of a ray's chord on the ``normal`` side of a joint it runs along, or -1 if it does not.

    A ray lying in the plane between two segments crosses to neither side of it, so clipping
    cannot give the ray to one of them: both would count it, or through rounding neither. Its
    chord is split instead, in halves on the plane and changing over linearly within the blend, so
    a rounding error moves the split a little rather than all of the chord. The two sides add up to
    one, whichever way a segment is stored. The plane of a free end works the same way.

    At -1 the ray crosses the plane at an angle, or misses it, and clipping is exact. The split
    meets the clipped chord where one takes over from the other.

    Everything is measured from the node, which both segments share, so they agree.

    Args:
        source: Origin of the ray.
        direction: Unit direction of the ray.
        node: The point the plane passes through.
        normal: Unit normal of the plane. A zero normal is no plane.
        axis: Unit axis of the segment. In a turn the plane leans towards it and cuts a longer
            section, alike for both segments. Past a 120 degree turn it no longer separates them
            the way a joint does, and the ray is clipped.
        radius: Radius at the node.
    """
    upright = wp.abs(wp.dot(normal, axis))
    if upright < 0.5:
        return -1.0
    nearest = source - node
    nearest = nearest - direction * wp.dot(nearest, direction)
    distance = wp.dot(nearest, normal)
    blend = _JOINT_BLEND_MM * wp.min(radius, 1.0)
    if wp.abs(distance) >= blend:
        return -1.0
    # Half the chord at the node, floored so that a ray missing the tube still has to be close to
    # parallel to the plane.
    half_sq = radius * radius - wp.dot(nearest, nearest) + distance * distance
    half = wp.sqrt(wp.max(half_sq, 0.01 * radius * radius))
    if wp.abs(wp.dot(direction, normal)) * half >= blend * upright:
        return -1.0
    return 0.5 + 0.5 * distance / blend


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
