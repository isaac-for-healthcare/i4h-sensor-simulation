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

"""A vessel state held on the device renders the same image without a host round trip.

A deformation solver keeps the moved wall on the GPU. Handing it to the renderer as numpy meant a
device-to-host read and an upload back every frame (NVBug 7187506), which the per-frame vessel
path cannot afford at several environments. These check that a torch state renders exactly what
the numpy state does, and that nothing on its way reads device memory back to the host.
"""

from __future__ import annotations

import contextlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")

from xray_simulator.vessel import VesselAttenuation, VesselContrast, VesselState  # noqa: E402

from .test_vessel_contrast import _curve, _rays, _tube  # noqa: E402


def _devices():
    params = [pytest.param("cpu", id="cpu")]
    if torch.cuda.is_available() and wp.get_cuda_device_count() > 0:
        params.append(pytest.param("cuda:0", id="cuda", marks=pytest.mark.gpu))
    return params


DEVICES = _devices()


def _compositor(device: str) -> VesselContrast:
    mu, affine, tree, mask = _tube()
    return VesselContrast(mu, affine, tree, _curve(), vessel_mask_kji=mask, device=device)

# A bent, branching chain with one edge collapsed in the first environment only: the host path
# keeps that segment (open in the second environment) and the device path keeps every segment,
# so both the joint normals and the degenerate-segment handling are exercised.
_POINTS = np.array(
    [
        [[-10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [8.0, 6.0, 0.0], [6.0, -7.0, 1.0]],
        [[-10.0, 1.0, 0.0], [0.0, 1.5, 0.0], [2.0, 1.0, 0.5], [9.0, 6.0, 0.0], [5.0, -6.0, 1.0]],
    ],
    dtype=np.float32,
)
_EDGES = np.array([[0, 1], [1, 2], [2, 3], [2, 4]])
_RADII = np.array([[4.0, 3.5, 3.5, 3.0, 2.5], [4.0, 3.5, 3.0, 3.0, 2.0]], dtype=np.float32)
_MU = np.array([[1.0, 0.8, 0.6, 0.4, 0.2], [0.5, 0.5, 0.5, 0.5, 0.5]], dtype=np.float32)


@contextlib.contextmanager
def _no_host_reads(device: str):
    """Fail on any device-to-host read: warp's ``numpy()``, torch's, and on CUDA any synchronizing copy."""

    def refuse(*args, **kwargs):
        raise AssertionError("the device path read the vessel state through host memory")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(wp.array, "numpy", refuse)
        patch.setattr(torch.Tensor, "numpy", refuse)
        if device.startswith("cuda"):
            torch.cuda.set_sync_debug_mode("error")
        try:
            yield
        finally:
            if device.startswith("cuda"):
                torch.cuda.set_sync_debug_mode("default")


@pytest.mark.parametrize("device", DEVICES)
def test_a_device_state_renders_the_same_image_as_the_host_state(device) -> None:
    attenuation = VesselAttenuation(device=device)
    on_host = attenuation.line_integral(VesselState(_POINTS, _EDGES, _RADII, _MU), _rays())
    state = VesselState(torch.as_tensor(_POINTS, device=device), _EDGES, _RADII, _MU)

    assert state.on_device
    with _no_host_reads(device):
        on_device = attenuation.line_integral(state, _rays(), as_torch=True)

    assert on_device.device == torch.device(device)
    assert on_host.max() > 1.0  # the vessel is in view, so the comparison is not of two blanks
    np.testing.assert_allclose(on_device.cpu().numpy(), on_host, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_a_device_displacement_composes_and_renders_like_a_host_one(device) -> None:
    vessel = _compositor(device)
    nodes = vessel.rest_state.points_mm.shape[1]
    shift = np.zeros((2, nodes, 3), dtype=np.float32)
    shift[1, :, 1] = 1.5
    shift[0, nodes // 2 :, 2] = -0.75
    concentration = np.full(nodes, 30.0)

    on_host = vessel.state(shift, concentration)
    displacement = torch.as_tensor(shift, device=device)
    # The first device frame copies the rest state to the device once; every frame after it is
    # the per-frame path that must not touch the host.
    vessel.state(displacement, concentration)
    with _no_host_reads(device):
        state = vessel.state(displacement, concentration)
        image = vessel.absorber(state).line_integral(_rays(), as_torch=True)

    assert state.on_device and state.points_mm.device == torch.device(device)
    np.testing.assert_allclose(state.points_mm.cpu().numpy(), on_host.points_mm, rtol=0, atol=1e-6)
    np.testing.assert_allclose(state.mu_per_mm.cpu().numpy(), on_host.mu_per_mm, rtol=1e-6)
    np.testing.assert_array_equal(state.radii_mm.cpu().numpy(), on_host.radii_mm)
    expected = vessel.absorber(on_host).line_integral(_rays())
    np.testing.assert_allclose(image.cpu().numpy(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("as_torch", [False, True])
@pytest.mark.parametrize("empty_edges", [False, True])
def test_readback_waits_for_a_non_default_torch_stream(as_torch, empty_edges) -> None:
    attenuation = VesselAttenuation(device="cuda:0")
    state = VesselState(torch.as_tensor(_POINTS, device="cuda:0"), _EDGES, _RADII, _MU)
    baseline = attenuation.line_integral(state, _rays())
    assert baseline.max() > 1.0
    updated = VesselState(
        state.points_mm,
        np.empty((0, 2), dtype=np.int32) if empty_edges else _EDGES,
        state.radii_mm,
        state.mu_per_mm * 3.0,
    )
    expected = np.zeros_like(baseline) if empty_edges else baseline * 3.0
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            # Keep the new frame pending long enough to expose a read of the reused buffer
            # on another stream. The buffer still holds the previous non-empty frame.
            torch.cuda._sleep(300_000_000)
            guard = _no_host_reads("cuda:0") if as_torch else contextlib.nullcontext()
            with guard:
                image = attenuation.line_integral(updated, _rays(), as_torch=as_torch)
            if as_torch:
                image = image.cpu().numpy()
    finally:
        stream.synchronize()

    np.testing.assert_allclose(image, expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_zero_device_displacement_renders_the_rest_state(device) -> None:
    vessel = _compositor(device)
    rest = vessel.rest_state
    zero = torch.zeros(rest.points_mm.shape, device=device)

    image = vessel.absorber(vessel.state(zero)).line_integral(_rays(), as_torch=True)

    np.testing.assert_allclose(image.cpu().numpy(), vessel.absorber().line_integral(_rays()), rtol=1e-5, atol=1e-6)


def test_a_device_state_keeps_its_shape_checks() -> None:
    points = torch.zeros((1, 4, 3))
    with pytest.raises(ValueError, match="radii_mm"):
        VesselState(points, [[0, 1]], np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="edges index outside"):
        VesselState(points, [[0, 9]], np.ones(4), np.ones(4))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_state_on_another_device_is_refused() -> None:
    attenuation = VesselAttenuation(device="cuda:0")
    state = VesselState(torch.as_tensor(_POINTS), _EDGES, _RADII, _MU)
    with pytest.raises(ValueError, match="integrator runs on"):
        attenuation.line_integral(state, _rays(), as_torch=True)
