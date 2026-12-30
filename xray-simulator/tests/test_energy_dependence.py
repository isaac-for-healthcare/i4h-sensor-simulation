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

"""Energy-dependent attenuation, absorbers in a frame, and automatic exposure control."""

import sys
from dataclasses import replace

import numpy as np
import pytest
from xray_simulator import CarmGeometry, Pose, SimulatorConfig, VolumePreprocessor, XrayPhysics
from xray_simulator import simulator as simulator_module
from xray_simulator import xray_simulator
from xray_simulator.absorbers import DetectorRays
from xray_simulator.beam import automatic_exposure_mas, photons_per_pixel_per_mas, tube_spectrum
from xray_simulator.config import HU_TO_MU_PRESETS, PHYSICAL, PreprocessingSettings
from xray_simulator.rendering.realism import RealismConfig
from xray_simulator.spectral import (
    MATERIALS,
    mass_attenuation_cm2_per_g,
    reduced_spectrum,
    spectral_transmission,
    split_soft_tissue_and_bone,
)

SPACING_MM = 2.0
SHAPE = (20, 20)
MU_WATER, MU_BONE = (mu for _, mu in PHYSICAL.points[1:3])
HU_BONE = PHYSICAL.points[2][0]
ENERGY = {"kvp": 80.0, "energy_dependent": True}


class Slab:
    """An absorber of even thickness, with or without a known material."""

    def __init__(self, material, line_integral, spectral=True):
        self.material, self.value = material, line_integral
        if spectral:
            self.attenuation_by_material = lambda rays: {self.material: self.line_integral(rays)}

    def line_integral(self, rays, *, as_torch=False):
        return np.full((rays.height, rays.width), self.value, np.float32)


def phantom_hu():
    """200 mm of water; in the right half 10 mm of it is cortical bone."""
    hu = np.zeros((*SHAPE, 100), np.float32)
    hu[:, 10:, 40:45] = HU_BONE
    return hu


def preprocess(hu, mapping="physical"):
    settings = PreprocessingSettings(clip_hu=False, hu_to_mu=HU_TO_MU_PRESETS[mapping])
    return VolumePreprocessor.from_numpy(hu, spacing_zyx_mm=(SPACING_MM,) * 3, settings=settings).preprocess()


@pytest.fixture
def make_simulator(monkeypatch):
    """Build a simulator that adds up the volume along its last axis, so no GPU is needed."""

    class ParallelRenderer:
        def __init__(self, *, mu_volume, cfg, **_):
            self.image = cfg.i0 * np.exp(-mu_volume.sum(axis=2, dtype=np.float64) * SPACING_MM)

        def render(self, rotation, translation):
            return self.image.astype(np.float32)

    monkeypatch.setattr("xray_simulator.rendering.diffdrr_slang_renderer.SlangDiffDRRRenderer", ParallelRenderer)

    def make(volume=None, realism=None, **beam):
        config = SimulatorConfig(physics=XrayPhysics(**beam)).with_output(keep_intensity=True)
        config = config.with_geometry(detector_height_px=SHAPE[0], detector_width_px=SHAPE[1], pixel_spacing_mm=1.0)
        if realism is not None:
            config = config.with_realism(**{"enabled": True, **realism})
        return xray_simulator(volume or preprocess(phantom_hu()), config)

    return make


def full_spectrum_transmission(paths, kvp, filtration=2.5):
    """The same sum over every 1 keV bin, without the reduced spectrum."""
    energies, photons = tube_spectrum(kvp, filtration)
    at_60 = {name: mass_attenuation_cm2_per_g(name, 60.0) for name in paths}
    exponent = sum(path * mass_attenuation_cm2_per_g(name, energies) / at_60[name] for name, path in paths.items())
    return float((photons * np.exp(-exponent)).sum() / photons.sum())


def halves(image):
    return float(image[:, :10].mean()), float(image[:, 10:].mean())


# --- material data ----------------------------------------------------------------------------


# NIST Standard Reference Database 126, cm^2/g, at tabulated energies.
@pytest.mark.parametrize(
    "material, energy_kev, expected",
    [
        ("soft_tissue", 30, 0.3756),
        ("soft_tissue", 60, 0.2059),
        ("soft_tissue", 100, 0.1707),
        ("bone", 30, 1.331),
        ("bone", 60, 0.3148),
        ("bone", 100, 0.1855),
        ("iodine", 60, 7.579),
        ("tungsten", 60, 3.713),
    ],
)
def test_mass_attenuation_is_the_nist_value(material, energy_kev, expected):
    assert mass_attenuation_cm2_per_g(material, energy_kev) == pytest.approx(expected, rel=1e-3)


def test_iodine_jumps_at_its_k_edge():
    below, above = mass_attenuation_cm2_per_g("iodine", np.array([33.1, 33.2]))

    assert above / below > 5


def test_mass_attenuation_rejects_what_the_tables_do_not_hold():
    with pytest.raises(ValueError, match="unknown material 'gold'"):
        mass_attenuation_cm2_per_g("gold", 60.0)
    for energy in (0.5, 201.0, np.nan):
        with pytest.raises(ValueError, match="from 1 to 200"):
            mass_attenuation_cm2_per_g("bone", energy)


# --- reduced spectrum -------------------------------------------------------------------------


@pytest.mark.parametrize("filtration", [0.5, 2.5, 10.0, 50.0])
@pytest.mark.parametrize("kvp", [40.0, 72.5, 100.0, 150.0])
def test_reduced_spectrum_agrees_with_the_full_spectrum(kvp, filtration):
    energies, weights = reduced_spectrum(kvp, filtration)
    assert weights.sum() == pytest.approx(1.0) and (weights > 0).all() and len(energies) <= 25

    rng = np.random.default_rng(5)  # not the paths it was fitted to
    for longest in ([4.0, 3.0, 2.0, 1.5, 2.0], [16.0, 9.0, 13.0, 4.0, 9.0]):  # the second goes beyond the fit
        for _ in range(40):
            paths = dict(zip(MATERIALS, rng.random(5) * longest))
            got = float(spectral_transmission({name: np.array([v]) for name, v in paths.items()}, kvp, filtration)[0])
            assert got == pytest.approx(full_spectrum_transmission(paths, kvp, filtration), rel=0.005)


def no_solution(system, target):
    raise RuntimeError("Maximum number of iterations reached.")


def no_weights(system, target):
    return np.zeros(system.shape[1]), 0.0


def never_better(system, target):
    return np.eye(system.shape[1])[0], 0.0


@pytest.mark.parametrize("solver", [no_solution, no_weights, never_better])
def test_reduced_spectrum_falls_back_to_the_full_one(monkeypatch, solver):
    monkeypatch.setattr("scipy.optimize.nnls", solver)
    energies, weights = reduced_spectrum.__wrapped__(80.0, 2.5)
    full, photons = tube_spectrum(80.0, 2.5)

    np.testing.assert_array_equal(energies, full[photons > 0])
    np.testing.assert_allclose(weights, photons[photons > 0] / photons.sum())


def test_reduced_spectrum_names_the_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    with pytest.raises(ImportError, match="energy_dependent requires scipy"):
        reduced_spectrum.__wrapped__(80.0, 2.5)


def test_the_cached_spectrum_cannot_be_changed():
    with pytest.raises(ValueError, match="read-only"):
        reduced_spectrum(80.0, 2.5)[1][:] = 0.0


# --- volume split -----------------------------------------------------------------------------


def test_split_adds_up_to_the_volume_and_follows_the_anchors():
    hu = np.array([-1000.0, -500.0, 0.0, HU_BONE / 2, HU_BONE, 3000.0], np.float32).reshape(1, 1, 6)
    volume = preprocess(np.broadcast_to(hu, (4, 4, 6)).copy())
    soft_tissue, bone = split_soft_tissue_and_bone(volume)

    np.testing.assert_allclose(soft_tissue + bone, volume.mu_volume, rtol=1e-6, atol=1e-9)
    assert (soft_tissue >= 0).all() and (bone >= 0).all()
    np.testing.assert_allclose(bone[0, 0, :3], 0.0, atol=1e-8)
    # Half way between the anchors: half of each.
    assert (soft_tissue[0, 0, 3], bone[0, 0, 3]) == pytest.approx((MU_WATER / 2, MU_BONE / 2), rel=1e-5)
    np.testing.assert_allclose(soft_tissue[0, 0, 4:], 0.0, atol=1e-6)


@pytest.mark.parametrize("mapping", ["linear", "interventional"])
def test_other_hu_curves_are_rejected(make_simulator, mapping):
    with pytest.raises(ValueError, match="'physical' HU-to-mu preset"):
        make_simulator(preprocess(phantom_hu(), mapping), **ENERGY)


# --- frames -----------------------------------------------------------------------------------


# Contrast of 10 mm of cortical bone within 200 mm of water behind 2.5 mm Al, summed over the
# 1 keV spectrum with densities and coefficients from NIST, without this package's reduction.
@pytest.mark.parametrize("kvp, contrast", [(60, 0.535), (80, 0.412), (100, 0.347), (120, 0.309)])
def test_bone_contrast_falls_as_the_voltage_rises(make_simulator, kvp, contrast):
    water, bone = halves(make_simulator(kvp=float(kvp), energy_dependent=True).render_frame().intensity)

    assert 1 - bone / water == pytest.approx(contrast, abs=0.005)


def test_without_energy_dependence_the_voltage_does_not_change_the_contrast(make_simulator):
    images = [make_simulator(realism={}, kvp=kvp, mas=1e6).render_frame().intensity for kvp in (60.0, 120.0)]
    contrasts = [1 - np.divide(*reversed(halves(image))) for image in images]

    assert contrasts == pytest.approx([0.329, 0.329], abs=0.002)


def test_a_beam_of_60_kev_photons_gives_the_ordinary_image(make_simulator, monkeypatch):
    slabs = [Slab("iodine", 0.3), Slab("nitinol", 0.2), Slab("tungsten", 0.1)]
    ordinary = make_simulator().render_frame(absorbers=slabs)
    monkeypatch.setattr("xray_simulator.spectral.reduced_spectrum", lambda *_: (np.array([60.0]), np.array([1.0])))
    spectral = make_simulator(**ENERGY).render_frame(absorbers=slabs)

    np.testing.assert_allclose(spectral.intensity, ordinary.intensity, rtol=1e-5)


@pytest.mark.parametrize("filtration, contrast", [(0.5, 0.4235), (50.0, 0.3108)])
def test_filtration_hardens_the_beam_in_a_frame(make_simulator, filtration, contrast):
    water, bone = halves(make_simulator(filtration_mm_al=filtration, **ENERGY).render_frame().intensity)

    assert 1 - bone / water == pytest.approx(contrast, abs=0.005)


def test_contrast_leaves_the_pixels_it_does_not_cover_alone(make_simulator):
    class Half(Slab):
        def line_integral(self, rays, *, as_torch=False):
            return super().line_integral(rays) * (np.arange(rays.width) < 5)

    simulator = make_simulator(**ENERGY)
    without = simulator.render_frame().intensity
    with_iodine = simulator.render_frame(absorbers=[Half("iodine", 0.5)]).intensity

    np.testing.assert_array_equal(with_iodine[:, 5:], without[:, 5:])
    assert (with_iodine[:, :5] < 0.9 * without[:, :5]).all()


def test_open_beam_stays_at_i0_and_mas_does_not_change_the_brightness(make_simulator):
    air = preprocess(np.full((*SHAPE, 100), -1000.0, np.float32))
    np.testing.assert_allclose(make_simulator(air, i0=7.0, **ENERGY).render_frame().intensity, 7.0, rtol=1e-5)

    levels = [
        make_simulator(realism={}, mas=mas, i0=7.0, **ENERGY).render_frame().intensity.mean() for mas in (1e3, 1e6)
    ]
    assert levels[0] == pytest.approx(levels[1], rel=1e-3)


def test_display_calibration_measures_the_energy_dependent_image(make_simulator):
    windows = [make_simulator(kvp=kvp, energy_dependent=True).calibrate_display().log_window for kvp in (60.0, 120.0)]

    assert windows[0][1] > windows[1][1] * 1.1


def test_batches_and_gradients_are_refused(make_simulator):
    with pytest.raises(RuntimeError, match="use render_frame, render_cine or stream"):
        make_simulator(**ENERGY).renderer
    assert make_simulator().renderer is not None


# --- absorbers --------------------------------------------------------------------------------


def test_iodine_is_most_visible_near_its_k_edge(make_simulator):
    # 10 mm of blood at 60 mg I/mL: 0.06 g/cm^2.
    slab = Slab("iodine", 0.06 * 7.579)
    left = {}
    for kvp in (60.0, 80.0, 120.0):
        simulator = make_simulator(kvp=kvp, energy_dependent=True)
        with_iodine, without = (simulator.render_frame(absorbers=extra).intensity for extra in ([slab], []))
        left[kvp] = float(with_iodine[0, 0] / without[0, 0])
        paths = {"soft_tissue": 200 * MU_WATER}
        expected = full_spectrum_transmission({**paths, "iodine": slab.value}, kvp) / full_spectrum_transmission(paths, kvp)
        assert left[kvp] == pytest.approx(expected, rel=0.01)
    assert left[60.0] < left[80.0] < left[120.0]


def test_absorbers_use_the_projection_of_the_frame(make_simulator):
    seen = []

    class Probe(Slab):
        def line_integral(self, rays, *, as_torch=False):
            seen.append(rays)
            return super().line_integral(rays)

    pose = Pose(rotation=(0.1, 0.2, 0.3), translation=(4.0, 5.0, 6.0))
    simulator = make_simulator()
    simulator.render_frame(pose=pose, absorbers=[Probe("iodine", 0.1)])
    geometry = simulator.config.geometry
    expected = DetectorRays.for_pose(
        pose.rotation,
        pose.translation,
        simulator.volume_center_xyz_mm,
        source_to_detector_mm=geometry.source_to_detector_mm,
        source_to_isocenter_mm=geometry.source_to_isocenter_mm,
        width=SHAPE[1],
        height=SHAPE[0],
        pixel_spacing_mm=1.0,
    )

    for name in expected.__dataclass_fields__:
        np.testing.assert_allclose(getattr(seen[0], name), getattr(expected, name))


def test_absorbers_attenuate_before_the_noise(make_simulator):
    simulator = make_simulator(realism={"seed": 1}, kvp=80.0, mas=0.1)
    clear, dark = (simulator.render_frame(absorbers=extra).intensity[:, :10] for extra in ([], [Slab("x", 3.0)]))

    assert dark.std() / dark.mean() > 3 * clear.std() / clear.mean()


def test_each_frame_of_a_sequence_gets_its_own_absorbers(make_simulator):
    simulator = make_simulator()
    per_frame = [[], [Slab("iodine", 1.0)], [Slab("iodine", 1.0), Slab("iodine", 0.5)]]
    cine = [frame.intensity for frame in simulator.render_cine([Pose()] * 3, progress=False, absorbers=per_frame)]
    stream = [f.intensity for f in simulator.stream(iter([Pose()] * 3), absorbers=(extra for extra in per_frame))]

    for images in (cine, stream):
        np.testing.assert_allclose([image[0, 0] / images[0][0, 0] for image in images], np.exp([0, -1, -1.5]), rtol=1e-5)


def test_sequences_and_single_frames_agree_with_energy_dependence(make_simulator):
    simulator = make_simulator(realism={"persistence": 0.5}, **ENERGY)
    per_frame = [[], [Slab("iodine", 1.0)], []]
    single = [make_simulator(**ENERGY).render_frame(absorbers=extra).intensity for extra in per_frame]
    expected = [single[0]]
    for image in single[1:]:
        expected.append(0.5 * image + 0.5 * expected[-1])

    for _ in range(2):  # the second sequence starts clean
        cine = simulator.render_cine([Pose()] * 3, progress=False, absorbers=per_frame)
        stream = simulator.stream(iter([Pose()] * 3), absorbers=per_frame)
        for frames in (cine, stream):
            np.testing.assert_allclose([frame.intensity for frame in frames], expected, rtol=1e-5)


def test_a_sequence_needs_absorbers_for_every_pose(make_simulator):
    simulator = make_simulator()
    with pytest.raises(ValueError, match="one entry per pose, got 1 for 2 poses"):
        simulator.render_cine([Pose()] * 2, progress=False, absorbers=[[]])
    with pytest.raises(ValueError, match="ended at frame 1"):
        list(simulator.stream(iter([Pose()] * 2), absorbers=[[]]))


def test_an_absorber_without_materials_is_refused_only_with_energy_dependence(make_simulator):
    plain = Slab("iodine", 1.0, spectral=False)
    make_simulator().render_frame(absorbers=[plain])
    with pytest.raises(TypeError, match="attenuation_by_material"):
        make_simulator(**ENERGY).render_frame(absorbers=[plain])


@pytest.mark.parametrize("beam", [{}, ENERGY])
@pytest.mark.parametrize(
    "result, match", [(np.zeros((1, SHAPE[1])), "one value per pixel"), (np.full(SHAPE, np.nan), "not finite")]
)
def test_a_malformed_absorber_is_refused(make_simulator, beam, result, match):
    absorber = Slab("iodine", 1.0)
    absorber.line_integral = lambda rays, as_torch=False: result.astype(np.float32)
    with pytest.raises(ValueError, match=match):
        make_simulator(**beam).render_frame(absorbers=[absorber])


@pytest.mark.parametrize("beam", [{}, ENERGY])
def test_a_vessel_axis_of_one_environment_is_dropped(make_simulator, beam):
    class Vessel(Slab):
        environments = 1

        def line_integral(self, rays, *, as_torch=False):
            return np.full((self.environments, rays.height, rays.width), self.value, np.float32)

    vessel = Vessel("iodine", 0.5)
    assert make_simulator(**beam).render_frame(absorbers=[vessel]).image.shape == SHAPE
    vessel.environments = 2
    with pytest.raises(ValueError, match="one environment, got 2"):
        make_simulator(**beam).render_frame(absorbers=[vessel])


def test_catheter_and_vessel_name_their_materials():
    pytest.importorskip("warp")
    from xray_simulator.absorbers import CatheterAttenuation, CatheterMaterial, PosedCatheter
    from xray_simulator.vessel import HuToMu, VesselContrast, VesselTree

    rays = DetectorRays.for_pose(
        (0, 0, 0), (0, 0, 0), (0, 0, 0), source_to_detector_mm=1000, source_to_isocenter_mm=500, width=41, height=41,
        pixel_spacing_mm=2.0,
    )  # fmt: skip
    # Off the pixel grid, so that no ray lies in the plane where two segments meet.
    points = np.stack([np.linspace(-29.7, 30.3, 61), np.zeros(61), np.zeros(61)], axis=1).astype(np.float32)
    catheter = PosedCatheter(CatheterAttenuation(CatheterMaterial(), device="cpu"), points / 2, 2.0)
    parts = catheter.attenuation_by_material(rays)
    assert set(parts) == {"nitinol", "tungsten"}
    assert all(part.max() > 0 for part in parts.values())
    np.testing.assert_allclose(sum(parts.values()), catheter.line_integral(rays), atol=1e-4)
    # 3 per mm in the marker and 0.8 per mm in the shaft, over a diameter of 4 mm.
    assert (parts["tungsten"].max(), parts["nitinol"].max()) == pytest.approx((12.0, 3.2), rel=0.01)

    # 60 mg I/mL is 0.06 g/cm^3 times 7.579 cm^2/g, beyond the end of the HU curve or not.
    mu = np.full((40, 40, 40), MU_WATER, np.float32)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = -39.0
    tree = VesselTree(points[10:50], np.stack([np.arange(39), np.arange(1, 40)], axis=1), np.full(40, 5.0, np.float32))
    vessel = VesselContrast(mu, affine, tree, HuToMu.from_mapping(PHYSICAL), device="cpu")
    for concentration in (60.0, 300.0):
        state = vessel.state(concentration_mg_per_ml=np.full(40, concentration))
        path = vessel.absorber(state).attenuation_by_material(rays)["iodine"]
        assert path[0, 20, 20] == pytest.approx(concentration * 1e-4 * 7.579 * 10.0, rel=0.01)
        if concentration == 60.0:  # the HU curve gives a little less, as the documentation says
            assert vessel.line_integral(state, rays)[0, 20, 20] / path[0, 20, 20] == pytest.approx(0.88, abs=0.01)

    # The state keeps its own copy, as the transport model reuses its array.
    moving = np.full(40, 60.0)
    state = vessel.state(concentration_mg_per_ml=moving)
    moving[:] = 0.0
    assert vessel.absorber(state).attenuation_by_material(rays)["iodine"].max() > 0.4
    with pytest.raises(ValueError, match="concentration_mg_per_ml must be"):
        replace(state, concentration_mg_per_ml=np.ones(39))
    # At rest only the attenuation of the scan is known, and it counts as iodine.
    rest = vessel.absorber()
    np.testing.assert_array_equal(rest.attenuation_by_material(rays)["iodine"], rest.line_integral(rays))


# --- automatic exposure control ---------------------------------------------------------------


def aec(target, limit=1e6, **extra):
    return {"kvp": 80.0, "aec_target_photons": target, "aec_max_mas": limit, **extra}


@pytest.mark.parametrize("energy_dependent", [False, True])
def test_exposure_control_meets_its_target_behind_thick_and_thin_tissue(make_simulator, energy_dependent):
    exposures = []
    for depth in (30, 100):
        volume = preprocess(np.zeros((*SHAPE, depth), np.float32))
        simulator = make_simulator(volume, realism={"seed": 3}, i0=5.0, **aec(400.0, energy_dependent=energy_dependent))
        frame = simulator.render_frame()
        exposures.append(frame.mas)
        assert frame.intensity.std() / frame.intensity.mean() == pytest.approx(1 / np.sqrt(400.0), rel=0.12)
    assert exposures[1] > 5 * exposures[0]


def test_exposure_control_stops_at_the_maximum(make_simulator):
    frame = make_simulator(realism={}, **aec(1e6, limit=0.02)).render_frame()

    assert frame.mas == 0.02


def test_exposure_control_measures_the_tissue_in_the_center(make_simulator):
    per_mas = None
    hu = np.full((*SHAPE, 100), -1000.0, np.float32)
    hu[:, :10] = 0.0  # half of the center is open beam and must not count
    for volume, level in (
        (preprocess(hu), np.exp(-200 * MU_WATER)),
        (preprocess(np.where(np.arange(20)[None, :, None] < 4, 0.0, -1000.0) * np.ones((20, 1, 100), np.float32)),
         np.exp(-200 * MU_WATER)),  # nothing in the center: the tissue elsewhere counts
        (preprocess(np.full_like(hu, -1000.0)), 1.0),  # nothing at all: the open beam counts
    ):  # fmt: skip
        simulator = make_simulator(volume, realism={}, **aec(100.0))
        per_mas = per_mas or photons_per_pixel_per_mas(simulator.config.physics, simulator.config.geometry)
        assert simulator.render_frame().mas == pytest.approx(100.0 / (per_mas * level), rel=1e-3)


def test_exposure_control_averages_the_central_fifth_only():
    config = XrayPhysics(**aec(100.0))
    for size in (20, 21, 23):
        geometry = CarmGeometry(detector_height_px=size, detector_width_px=size)
        margin = 2 * size // 5
        image = np.full((size, size), 0.5)
        image[margin : size - margin, margin : size - margin] = 0.1
        image[size // 2, size // 2] = 0.995  # open beam
        expected = 100.0 / (photons_per_pixel_per_mas(config, geometry) * 0.1)
        assert automatic_exposure_mas(image, config, geometry) == pytest.approx(expected)
        image[margin, margin] = 0.985  # just enough in the beam to count
        exposure = automatic_exposure_mas(image, config, geometry)
        assert exposure < 0.99 * expected
        assert exposure == pytest.approx(automatic_exposure_mas(image[::-1, ::-1], config, geometry))


def test_exposure_control_ignores_the_scatter(make_simulator):
    plain, scattered = (
        make_simulator(realism=realism, **aec(1e6)).render_frame() for realism in ({}, {"scatter_fraction": 0.5})
    )
    assert plain.mas == scattered.mas
    assert np.subtract(*halves(plain.intensity)) > 1.5 * np.subtract(*halves(scattered.intensity))


def test_each_frame_of_a_sequence_has_its_own_exposure(make_simulator):
    simulator = make_simulator(realism={}, **aec(100.0))
    frames = simulator.render_cine([Pose()] * 2, progress=False, absorbers=[[], [Slab("iodine", 2.0)]])

    assert frames[1].mas == pytest.approx(np.exp(2.0) * frames[0].mas, rel=1e-3)


def test_the_frame_reports_the_fixed_exposure(make_simulator):
    assert make_simulator().render_frame().mas is None
    assert make_simulator(**ENERGY).render_frame().mas is None
    assert make_simulator(realism={}, kvp=80.0, mas=0.5).render_frame().mas == 0.5


# --- settings ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "beam, match",
    [
        ({"energy_dependent": True}, "energy_dependent needs kvp"),
        ({"kvp": 80.0}, "kvp must be set together with mas or aec_target_photons"),
        ({"kvp": 80.0, "aec_target_photons": 10.0}, "aec_target_photons and aec_max_mas"),
        ({"kvp": 80.0, "mas": 1.0, "aec_max_mas": 1.0}, "aec_target_photons and aec_max_mas"),
        ({"kvp": 80.0, "mas": 1.0, "aec_target_photons": 10.0, "aec_max_mas": 1.0}, "replaces mas"),
        ({"aec_target_photons": 10.0, "aec_max_mas": 1.0}, "needs kvp"),
        ({"kvp": 80.0, "aec_target_photons": 0.0, "aec_max_mas": 1.0}, "finite and positive"),
        ({"kvp": 80.0, "aec_target_photons": 10.0, "aec_max_mas": np.inf}, "finite and positive"),
    ],
)
def test_invalid_combinations_are_rejected(beam, match):
    with pytest.raises(ValueError, match=match):
        XrayPhysics(**beam)


def test_exposure_control_and_fixed_photon_count_are_exclusive():
    with pytest.raises(ValueError, match="poisson_photons cannot be combined"):
        SimulatorConfig(physics=XrayPhysics(**aec(10.0)), realism=RealismConfig(poisson_photons=5.0))


def test_an_uncountable_maximum_exposure_is_rejected_at_once(make_simulator):
    with pytest.raises(ValueError, match="too many to simulate"):
        make_simulator(realism={}, **aec(10.0, limit=1e30))


@pytest.mark.parametrize("extension", ["json", "yaml"])
@pytest.mark.parametrize("beam", [ENERGY, {**ENERGY, "mas": 0.5}, aec(50.0, limit=2.0), aec(50.0, limit=2.0, energy_dependent=True)])
def test_presets_keep_the_new_settings(tmp_path, beam, extension):
    config = SimulatorConfig(physics=XrayPhysics(**beam))
    saved = config.save_preset(tmp_path / f"preset.{extension}")

    assert SimulatorConfig.from_preset(saved) == config
    assert {name for name in config.to_dict()["beam"] if name.startswith(("aec", "energy"))} == set(beam) - {"kvp", "mas"}


def test_settings_left_off_change_nothing(make_simulator, monkeypatch):
    config = SimulatorConfig()
    assert not {"energy_dependent", "aec_target_photons", "aec_max_mas"} & set(config.to_dict()["beam"])
    monkeypatch.setattr(simulator_module, "spectral_transmission", None)  # not even called
    simulator = make_simulator()
    frame = simulator.render_frame()

    np.testing.assert_array_equal(frame.intensity, simulator.renderer.render((0, 0, 0), (0, 0, 0)))


# --- real renderer ----------------------------------------------------------------------------


def test_gpu_split_render_matches_the_ordinary_one(monkeypatch):
    volume = preprocess(phantom_hu())
    geometry = CarmGeometry(detector_height_px=64, detector_width_px=64, pixel_spacing_mm=2.0)
    ordinary = SimulatorConfig(geometry=geometry).with_output(keep_intensity=True)
    try:
        expected = xray_simulator(volume, ordinary).render_frame(pose=Pose.ap()).intensity
    except RuntimeError as error:
        if "Failed to create device" not in str(error):
            raise
        pytest.skip("no GPU")
    monkeypatch.setattr("xray_simulator.spectral.reduced_spectrum", lambda *_: (np.array([60.0]), np.array([1.0])))
    spectral = replace(ordinary, physics=replace(ordinary.physics, **ENERGY))
    intensity = xray_simulator(volume, spectral).render_frame(pose=Pose.ap()).intensity

    np.testing.assert_allclose(intensity, expected, rtol=1e-4)
