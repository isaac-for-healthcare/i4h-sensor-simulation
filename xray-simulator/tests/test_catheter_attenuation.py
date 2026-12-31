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

"""Analytic catheter chords against a sampled ray march, and the material model."""

import numpy as np
import pytest

pytest.importorskip("warp")

from xray_simulator.absorbers import CatheterAttenuation, CatheterMaterial, DetectorRays  # noqa: E402

DETECTOR_PX = 128
PIXEL_MM = 1.0
SID_MM = 500.0
SDD_MM = 1000.0
MAGNIFICATION = SDD_MM / SID_MM

# The capsule axis sits at the isocenter, so a point at world x lands on this column.
CENTER_COLUMN = 0.5 * DETECTOR_PX - 0.5
CENTER_ROW = int(0.5 * DETECTOR_PX)


def _rays() -> DetectorRays:
    """A beam down +z with the isocenter at the origin, so pixels map to world mm by hand."""
    return DetectorRays.from_axes(
        np.eye(3),
        np.zeros(3),
        source_to_detector_mm=SDD_MM,
        source_to_isocenter_mm=SID_MM,
        width=DETECTOR_PX,
        height=DETECTOR_PX,
        pixel_spacing_mm=PIXEL_MM,
    )


def _column_of(world_x_mm: float) -> int:
    return int(round(MAGNIFICATION * world_x_mm + CENTER_COLUMN))


def _shaft(mu_per_mm: float = 1.0) -> CatheterAttenuation:
    """A catheter of one uniform material, so chords can be read straight off the image."""
    material = CatheterMaterial(shaft_mu_per_mm=mu_per_mm, tip_mu_per_mm=mu_per_mm, tip_length_mm=0.0)
    return CatheterAttenuation(material, device="cpu")


def _straight_catheter(x_from: float = -20.0, x_to: float = 20.0, nodes: int = 41) -> np.ndarray:
    points = np.zeros((nodes, 3), dtype=np.float32)
    points[:, 0] = np.linspace(x_from, x_to, nodes)
    return points


def _line_integral(
    compositor: CatheterAttenuation,
    points: np.ndarray,
    radius_mm: float = 2.0,
) -> np.ndarray:
    return compositor.line_integral(points, radius_mm, _rays())


def _sampled_chord(points: np.ndarray, radius_mm: float, column: int, row: int, samples: int = 200_000) -> float:
    """Chord through the polyline for one pixel's ray, by dense sampling.

    Deliberately independent of the kernel: the analytic solve is the thing under test, and a
    sampled reference is how the fused shader accumulates the same quantity. Spans are flat-ended
    here too, matching the solid the module models.
    """
    source = np.array([0.0, 0.0, -SID_MM])
    target = np.array(
        [
            (column + 0.5 - 0.5 * DETECTOR_PX) * PIXEL_MM,
            (row + 0.5 - 0.5 * DETECTOR_PX) * PIXEL_MM,
            SDD_MM - SID_MM,
        ]
    )
    beam = target - source
    span = float(np.linalg.norm(beam))
    positions = source + np.linspace(0.0, span, samples)[:, None] * (beam / span)
    inside = np.zeros(samples, dtype=bool)
    for start, end in zip(points[:-1], points[1:], strict=True):
        axis = np.asarray(end - start, dtype=np.float64)
        along = ((positions - start) @ axis) / (axis @ axis)
        radial = np.linalg.norm(positions - (start + along[:, None] * axis), axis=1)
        inside |= (radial <= radius_mm) & (along >= 0.0) & (along <= 1.0)
    return float(np.count_nonzero(inside) * span / samples)


@pytest.mark.parametrize("column_offset", [0, 1, -3, 20])
def test_analytic_chords_match_a_sampled_ray_march(column_offset: int) -> None:
    points = _straight_catheter()
    radius_mm = 2.0

    line_integral = _line_integral(_shaft(), points, radius_mm)

    column = _column_of(0.0) + column_offset
    assert line_integral[CENTER_ROW, column] == pytest.approx(
        _sampled_chord(points, radius_mm, column, CENTER_ROW), abs=0.02
    )


def test_a_bent_catheter_matches_a_sampled_ray_march() -> None:
    """Exact along each span, and off at a joint by no more than the wedge flat ends leave.

    Flat-ended spans meet at planes perpendicular to their own axes, so a bend leaves a wedge
    uncovered on its outside and overlaps on its inside, up to ``r * tan(turn / 2)`` either way.
    Rays that pass a joint are held to that bound and every other ray to the solve's precision.
    """
    points = np.array([[-20.0, 0.0, 0.0], [0.0, 6.0, 4.0], [15.0, -3.0, -6.0], [22.0, 5.0, 0.0]], dtype=np.float32)
    radius_mm = 2.5

    line_integral = _line_integral(_shaft(), points, radius_mm)

    spans = np.diff(points.astype(np.float64), axis=0)
    spans /= np.linalg.norm(spans, axis=1, keepdims=True)
    turns = np.arccos(np.clip(np.sum(spans[:-1] * spans[1:], axis=1), -1.0, 1.0))
    wedge_mm = float(np.max(radius_mm * np.tan(0.5 * turns)))
    source = _rays().source_mm
    centers = _rays().pixel_centers_mm()

    hits = [(row, column) for row, column in zip(*np.nonzero(line_integral), strict=True)][::37]
    assert len(hits) > 3
    away_from_joints = 0
    for row, column in hits:
        direction = centers[row, column] - source
        direction /= np.linalg.norm(direction)
        offsets = points[1:-1] - source
        miss_mm = np.linalg.norm(offsets - (offsets @ direction)[:, None] * direction, axis=1)
        passes_joint = bool(np.any(miss_mm <= 2.0 * radius_mm))
        away_from_joints += not passes_joint
        expected = _sampled_chord(points, radius_mm, column, row)
        assert line_integral[row, column] == pytest.approx(expected, abs=wedge_mm if passes_joint else 0.06)
    assert away_from_joints > 3


def test_a_catheter_crossing_the_beam_darkens_a_band_two_pixels_wide() -> None:
    """A 1 mm shaft at the isocenter covers its own diameter times the magnification."""
    line_integral = _line_integral(_shaft(), _straight_catheter(), radius_mm=0.5)

    rows = np.flatnonzero(line_integral.any(axis=1))
    assert len(rows) == pytest.approx(2.0 * 0.5 * MAGNIFICATION, abs=1)


def test_geometry_closer_to_the_source_projects_wider() -> None:
    """Magnification comes out of the projection, which a drawn overlay cannot reproduce."""
    at_isocenter = _straight_catheter()
    toward_source = at_isocenter.copy()
    toward_source[:, 2] = -0.5 * SID_MM

    isocenter_rows = np.flatnonzero(_line_integral(_shaft(), at_isocenter).any(axis=1))
    source_rows = np.flatnonzero(_line_integral(_shaft(), toward_source).any(axis=1))

    assert len(source_rows) > 1.5 * len(isocenter_rows)


def test_the_catheter_lands_where_the_projection_puts_it() -> None:
    """The kernel and the renderer must agree on the detector grid, half-pixel offset included.

    The offset is a quarter millimetre off a round number so the shaft projects onto the centre of
    one column rather than straddling two, which would make the expected answer a coin flip.
    """
    offset_mm = 12.25
    points = _straight_catheter()
    points[:, 0] = offset_mm
    points[:, 1] = np.linspace(-15.0, 15.0, points.shape[0])

    line_integral = _line_integral(_shaft(), points)

    assert int(np.argmax(line_integral.sum(axis=0))) == _column_of(offset_mm)


def test_the_tip_marker_attenuates_more_than_the_shaft() -> None:
    material = CatheterMaterial(shaft_mu_per_mm=0.8, tip_mu_per_mm=3.0, tip_length_mm=2.0)

    line_integral = _line_integral(CatheterAttenuation(material, device="cpu"), _straight_catheter())

    shaft = line_integral[CENTER_ROW, _column_of(0.0)]
    marker = line_integral[CENTER_ROW, _column_of(19.0)]
    assert marker > 3.0 * shaft


def test_the_marker_covers_the_requested_length_of_the_distal_end() -> None:
    lengths_mm = np.full(20, 1.0)

    mu_per_mm = CatheterMaterial(shaft_mu_per_mm=0.8, tip_mu_per_mm=3.0, tip_length_mm=3.0).segment_mu_per_mm(
        lengths_mm
    )

    assert np.count_nonzero(mu_per_mm == 3.0) == 3
    np.testing.assert_allclose(mu_per_mm[:-3], 0.8)


def test_a_shaft_without_a_marker_is_uniform() -> None:
    points = _straight_catheter()

    line_integral = _line_integral(_shaft(), points)

    assert line_integral[CENTER_ROW, _column_of(19.0)] == pytest.approx(
        line_integral[CENTER_ROW, _column_of(0.0)], rel=0.05
    )


def test_attenuation_scales_with_the_coefficient() -> None:
    points = _straight_catheter()

    weak = _line_integral(_shaft(0.4), points)
    strong = _line_integral(_shaft(0.8), points)

    np.testing.assert_allclose(strong, 2.0 * weak, atol=1e-5)


def test_a_thicker_catheter_blocks_more_of_the_beam() -> None:
    """Total attenuation follows the volume of material in the beam, so it goes as the radius squared."""
    points = _straight_catheter()

    thin = _line_integral(_shaft(), points, radius_mm=0.5)
    thick = _line_integral(_shaft(), points, radius_mm=1.0)

    assert thick.sum() == pytest.approx(4.0 * thin.sum(), rel=0.1)
    assert thick[CENTER_ROW, _column_of(0.0)] > thin[CENTER_ROW, _column_of(0.0)]


def test_geometry_behind_the_source_does_not_attenuate() -> None:
    points = _straight_catheter()
    points[:, 2] = -2.0 * SID_MM

    assert not _line_integral(_shaft(), points).any()


def test_a_catheter_outside_the_beam_does_not_attenuate() -> None:
    points = _straight_catheter()
    points[:, 1] = 400.0

    assert not _line_integral(_shaft(), points).any()


def test_coincident_nodes_are_ignored_rather_than_dividing_by_a_zero_axis() -> None:
    points = np.zeros((4, 3), dtype=np.float32)

    line_integral = _line_integral(_shaft(), points)

    assert line_integral.shape == (DETECTOR_PX, DETECTOR_PX)
    assert not line_integral.any()


def test_a_single_node_carries_no_geometry() -> None:
    assert not _line_integral(_shaft(), np.zeros((1, 3), dtype=np.float32)).any()


def test_the_buffer_is_reused_without_leaking_the_previous_frame() -> None:
    compositor = _shaft()
    moving = _straight_catheter()

    first = _line_integral(compositor, moving).copy()
    moving[:, 1] += 10.0
    second = _line_integral(compositor, moving)

    assert first.any() and second.any()
    assert not np.array_equal(first, second)
    assert np.count_nonzero(first) == pytest.approx(np.count_nonzero(second), rel=0.2)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_a_torch_result_stays_on_the_device_and_matches_the_numpy_one(device: str) -> None:
    torch = pytest.importorskip("torch")
    import warp as wp

    if device.startswith("cuda") and not (wp.is_cuda_available() and torch.cuda.is_available()):
        pytest.skip("no CUDA device for both Warp and torch")
    compositor = CatheterAttenuation(_shaft().material, device=device)
    moving = _straight_catheter()

    first = compositor.line_integral(moving, 2.0, _rays(), as_torch=True)
    moving[:, 1] += 10.0
    second = compositor.line_integral(moving, 2.0, _rays(), as_torch=True)
    expected = compositor.line_integral(moving, 2.0, _rays())

    assert isinstance(second, torch.Tensor) and second.device == torch.device(device)
    np.testing.assert_array_equal(second.cpu().numpy(), expected)
    # Each call hands out its own tensor rather than a view onto the reused buffer.
    assert not torch.equal(first, second)
    empty = compositor.line_integral(np.zeros((2, 3), dtype=np.float32), 2.0, _rays(), as_torch=True)
    assert empty.device == torch.device(device) and not empty.any()


def _tilted_rays(angle_rad: float) -> DetectorRays:
    cosine, sine = np.cos(angle_rad), np.sin(angle_rad)
    axes = np.array([[cosine, 0.0, -sine], [0.0, 1.0, 0.0], [sine, 0.0, cosine]])
    return DetectorRays.from_axes(
        axes,
        np.zeros(3),
        source_to_detector_mm=SDD_MM,
        source_to_isocenter_mm=SID_MM,
        width=DETECTOR_PX,
        height=DETECTOR_PX,
        pixel_spacing_mm=PIXEL_MM,
    )


def _batch_of_catheters() -> tuple[np.ndarray, list[int], list[DetectorRays]]:
    """Four catheters of different lengths, one with coincident nodes, each on its own projection."""
    longest = 41
    points = np.zeros((4, longest, 3), dtype=np.float32)
    points[0] = _straight_catheter()
    points[1, :21] = _straight_catheter(-5.0, 15.0, 21)
    points[1, :21, 1] = np.linspace(-8.0, 8.0, 21)
    points[2, :2] = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    points[3, :31] = _straight_catheter(-10.0, 20.0, 31)
    points[3, 10:12] = points[3, 10]
    # Padding past the valid nodes must not be read, so make it loud.
    points[1, 21:] = 1.0e4
    rays = [_tilted_rays(angle) for angle in (0.0, 0.3, -0.2, 0.6)]
    return points, [41, 21, 2, 31], rays


def _device(name: str) -> str:
    import warp as wp

    if name == "cuda" and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    return name


def _catheter_across_the_center_column(
    seed: int, pitch_mm: float, spans: int = 24
) -> tuple[np.ndarray, DetectorRays, np.ndarray]:
    """A straight catheter in an arbitrary view, with a joint plane holding the whole center column.

    Returns the nodes, the projection and how far each ray of that column passes from the axis.
    """
    rng = np.random.default_rng(seed)
    axes, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(axes) < 0.0:
        axes[:, 0] *= -1.0
    rays = DetectorRays.from_axes(
        axes,
        rng.uniform(-200.0, 200.0, 3),
        source_to_detector_mm=SDD_MM,
        source_to_isocenter_mm=SID_MM,
        width=9,
        height=9,
        pixel_spacing_mm=0.2,
    )
    source = np.asarray(rays.source_mm, dtype=np.float64)
    column = rays.pixel_centers_mm()[:, 4] - source
    column /= np.linalg.norm(column, axis=1, keepdims=True)
    axis = np.cross(column[0], column[-1])
    axis /= np.linalg.norm(axis)
    middle = source + SID_MM * column[4]
    points = middle + (np.arange(spans + 1) - spans // 2)[:, None] * pitch_mm * axis
    to_middle = middle - source
    miss_mm = np.linalg.norm(to_middle - (column @ to_middle)[:, None] * column, axis=1)
    return points.astype(np.float32), rays, miss_mm


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("pitch_mm", [0.05, 0.4, 2.0])
def test_a_ray_lying_in_a_joint_is_counted_once(pitch_mm: float, device: str) -> None:
    """Both spans hold such a ray, and rounding decided whether it counted twice, once or not at all."""
    material = CatheterMaterial(shaft_mu_per_mm=1.0, tip_mu_per_mm=1.0, tip_length_mm=0.0)
    compositor = CatheterAttenuation(material, device=_device(device))
    for seed in range(12):
        points, rays, miss_mm = _catheter_across_the_center_column(seed, pitch_mm)
        chord = 2.0 * np.sqrt(1.0 - miss_mm**2)
        np.testing.assert_allclose(compositor.line_integral(points, 1.0, rays)[:, 4], chord, rtol=0.03)
        batch = compositor.line_integral_batch(points[None], [len(points)], 1.0, [rays])
        np.testing.assert_allclose(batch[0, :, 4], chord, rtol=0.03)


def test_a_ray_in_the_joint_of_shaft_and_marker_sees_half_of_each() -> None:
    points, rays, miss_mm = _catheter_across_the_center_column(3, 0.5)
    compositor = CatheterAttenuation(CatheterMaterial(0.8, 3.0, tip_length_mm=6.0), device="cpu")
    chord = 2.0 * np.sqrt(1.0 - miss_mm**2)

    np.testing.assert_allclose(compositor.line_integral(points, 1.0, rays)[:, 4], 1.9 * chord, rtol=0.03)
    parts = compositor.attenuation_by_material(points, 1.0, rays)
    np.testing.assert_allclose(parts["nitinol"][:, 4], 0.4 * chord, rtol=0.03)
    np.testing.assert_allclose(parts["tungsten"][:, 4], 1.5 * chord, rtol=0.03)


@pytest.mark.parametrize("tilt", [0.0, 0.004, 0.01, 0.05, -0.3])
def test_the_shaft_hands_over_to_the_marker_gradually(tilt: float) -> None:
    """The marker starts at x = 0 and the ray runs along x = offset + tilt * z."""
    points = _straight_catheter(-20.0, 20.0, 41)
    compositor = CatheterAttenuation(CatheterMaterial(0.8, 3.0, tip_length_mm=20.0), device="cpu")
    direction = np.array([tilt, 0.0, 1.0]) / np.hypot(tilt, 1.0)
    depth = np.linspace(-1.0, 1.0, 20001)
    chord = 2.0 * np.hypot(tilt, 1.0)
    for offset_mm in (-0.02, -0.005, 0.0, 0.0025, 0.005, 0.02):
        passing = np.array([offset_mm, 0.0, 0.0])
        rays = DetectorRays(
            source_mm=passing - SID_MM * direction,
            first_pixel_mm=passing + SID_MM * direction,
            column_step_mm=np.array([0.0, 1.0, 0.0]),
            row_step_mm=np.array([0.0, 1.0, 0.0]),
            width=1,
            height=1,
        )
        parts = compositor.attenuation_by_material(points, 1.0, rays)
        marker = parts["tungsten"][0, 0] / (3.0 * chord)
        assert parts["nitinol"][0, 0] / (0.8 * chord) == pytest.approx(1.0 - marker, abs=5e-3)
        # Never further off than the joint moved by the blend, and exact once the ray crosses it
        # clearly. In the plane itself there is no exact share, and the hand-over is linear.
        lowest, exact, highest = (np.mean(offset_mm + shift + tilt * depth > 0.0) for shift in (-0.01, 0.0, 0.01))
        assert lowest - 5e-3 <= marker <= highest + 5e-3
        if abs(tilt) >= 0.05 or (tilt == 0.01 and abs(offset_mm) == 0.005):
            assert marker == pytest.approx(exact, abs=5e-3)
        elif tilt == 0.0:
            assert marker == pytest.approx(np.clip(0.5 + 50.0 * offset_mm, 0.0, 1.0), abs=5e-3)


def test_a_ray_in_the_plane_of_a_free_end_sees_half_the_shaft() -> None:
    points, rays, miss_mm = _catheter_across_the_center_column(5, 0.5)
    chord = 2.0 * np.sqrt(1.0 - miss_mm**2)
    middle = len(points) // 2
    for part in (points[: middle + 1], points[middle:]):
        np.testing.assert_allclose(_shaft().line_integral(part, 1.0, rays)[:, 4], 0.5 * chord, rtol=0.03)


@pytest.mark.parametrize("pitch_mm", [0.002, 0.3])
def test_a_catheter_sliding_past_a_ray_never_blinks(pitch_mm: float) -> None:
    """Across the width of a joint, and with spans so short that a ray lies in several at once.

    Kept at the origin and square to the beam, where float32 still resolves a two micron span.
    """
    points = np.zeros((41, 3), dtype=np.float32)
    rays = DetectorRays.from_axes(
        np.eye(3),
        np.zeros(3),
        source_to_detector_mm=SDD_MM,
        source_to_isocenter_mm=SID_MM,
        width=1,
        height=1,
        pixel_spacing_mm=PIXEL_MM,
    )
    for shift_mm in np.linspace(-0.015, 0.015, 31):
        points[:, 0] = (np.arange(41) - 20) * pitch_mm + shift_mm
        assert _shaft().line_integral(points, 1.0, rays)[0, 0] == pytest.approx(2.0, rel=5e-3)


def test_a_batch_matches_one_call_per_catheter() -> None:
    material = CatheterMaterial(shaft_mu_per_mm=0.8, tip_mu_per_mm=3.0, tip_length_mm=4.0)
    compositor = CatheterAttenuation(material, device="cpu")
    points, valid, rays = _batch_of_catheters()

    batch = compositor.line_integral_batch(points, valid, 0.7, rays)

    assert batch.shape == (4, DETECTOR_PX, DETECTOR_PX)
    for index, (count, ray) in enumerate(zip(valid, rays, strict=True)):
        expected = compositor.line_integral(points[index, :count], 0.7, ray)
        np.testing.assert_allclose(batch[index], expected, rtol=1e-6, atol=1e-6)
    assert batch[0].any() and batch[1].any() and not batch[2].any()


def test_a_catheter_with_too_few_nodes_transmits_fully_in_a_batch() -> None:
    points, _, rays = _batch_of_catheters()
    batch = _shaft().line_integral_batch(points, [0, 1, 41, 0], 2.0, rays)
    assert not batch[0].any() and not batch[1].any() and not batch[3].any()
    assert batch[2].any()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_a_batched_torch_result_stays_on_the_device(device: str) -> None:
    torch = pytest.importorskip("torch")
    import warp as wp

    if device.startswith("cuda") and not (wp.is_cuda_available() and torch.cuda.is_available()):
        pytest.skip("no CUDA device for both Warp and torch")
    compositor = CatheterAttenuation(_shaft().material, device=device)
    points, valid, rays = _batch_of_catheters()

    first = compositor.line_integral_batch(points, valid, 2.0, rays, as_torch=True)
    points[0, :, 1] += 10.0
    second = compositor.line_integral_batch(points, valid, 2.0, rays, as_torch=True)
    expected = compositor.line_integral_batch(points, valid, 2.0, rays)

    assert isinstance(second, torch.Tensor) and second.device == torch.device(device)
    np.testing.assert_array_equal(second.cpu().numpy(), expected)
    assert not torch.equal(first, second)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda points, valid, rays: (points[..., :2], valid, rays), "points_mm must have shape"),
        (lambda points, valid, rays: (points, valid[:3], rays), "one count per catheter"),
        (lambda points, valid, rays: (points, [42, 0, 0, 0], rays), "valid_nodes must lie in"),
        (lambda points, valid, rays: (points, valid, rays[:3]), "one projection per catheter"),
        (
            lambda points, valid, rays: (
                points,
                valid,
                [
                    *rays[:3],
                    DetectorRays(
                        rays[3].source_mm,
                        rays[3].first_pixel_mm,
                        rays[3].column_step_mm,
                        rays[3].row_step_mm,
                        DETECTOR_PX // 2,
                        DETECTOR_PX,
                    ),
                ],
            ),
            "same detector size",
        ),
    ],
)
def test_a_malformed_batch_is_rejected(change, message: str) -> None:
    points, valid, rays = change(*_batch_of_catheters())
    with pytest.raises(ValueError, match=message):
        _shaft().line_integral_batch(points, valid, 2.0, rays)


def test_a_batch_rejects_non_finite_active_nodes() -> None:
    points, valid, rays = _batch_of_catheters()
    points[3, 5, 0] = np.nan
    with pytest.raises(ValueError, match="catheter 3"):
        _shaft().line_integral_batch(points, valid, 2.0, rays)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shaft_mu_per_mm": -0.1},
        {"tip_mu_per_mm": float("nan")},
        {"tip_length_mm": -1.0},
    ],
)
def test_invalid_materials_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        CatheterMaterial(**kwargs)


@pytest.mark.parametrize("radius_mm", [0.0, -1.0, float("inf")])
def test_a_catheter_must_have_a_positive_radius(radius_mm: float) -> None:
    with pytest.raises(ValueError, match="radius_mm"):
        _line_integral(_shaft(), _straight_catheter(), radius_mm)


@pytest.mark.parametrize(
    "points",
    [
        np.zeros((3, 2), dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        np.full((3, 3), np.nan, dtype=np.float32),
    ],
)
def test_malformed_node_arrays_are_rejected(points: np.ndarray) -> None:
    with pytest.raises(ValueError):
        _line_integral(_shaft(), points)
