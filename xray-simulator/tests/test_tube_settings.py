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

"""Tube settings: beam quality, photon count and the quantum noise they produce."""

from dataclasses import replace

import numpy as np
import pytest
from jsonschema import Draft202012Validator
from xray_simulator import (
    CarmGeometry,
    Pose,
    SimulatorConfig,
    VolumePreprocessor,
    XrayPhysics,
    get_preset_schema,
    xray_simulator,
)
from xray_simulator.beam import _table, half_value_layer_mm_al, photons_per_pixel, tube_spectrum
from xray_simulator.rendering.realism import RealismConfig, apply_realism

TUBE = {"kvp": 80.0, "mas": 0.01}
TUBE_FIELDS = {**TUBE, "filtration_mm_al": 4.0}


def flat_noise(photons, level=1.0, **settings):
    """Relative noise of a flat field at a given intensity."""
    out = apply_realism(np.full((400, 400), level, np.float32), RealismConfig(tube_photons=photons, **settings))
    return float(out.std() / out.mean())


@pytest.fixture
def make_simulator(monkeypatch, sample_hu_volume, sample_spacing):
    """Build a simulator whose renderer returns a flat field at i0, so no GPU is needed."""

    class FlatRenderer:
        def __init__(self, *, cfg, **_):
            self.cfg = cfg

        def render(self, rotation, translation):
            return np.full((self.cfg.det_height_px, self.cfg.det_width_px), self.cfg.i0, np.float32)

    monkeypatch.setattr("xray_simulator.rendering.diffdrr_slang_renderer.SlangDiffDRRRenderer", FlatRenderer)
    volume = VolumePreprocessor.from_numpy(sample_hu_volume, spacing_zyx_mm=sample_spacing).preprocess()

    def make(realism=None, geometry=None, **beam):
        config = SimulatorConfig(physics=XrayPhysics(**beam)).with_output(keep_intensity=True)
        return xray_simulator(
            volume, config.with_realism(**{"enabled": True, **(realism or {})}).with_geometry(**(geometry or {}))
        )

    return make


# --- beam quality -----------------------------------------------------------------------------


# Measured first half-value layers of the NIST tungsten beams that are filtered with aluminum
# only: added filter and HVL in mm Al. NIST RPD-P-03, "Calibration of X-Ray Radiation
# Detectors", version 4.70, 2023-04-05. Those tubes also have a thin beryllium window.
@pytest.mark.parametrize(
    "kvp, filter_mm, measured_hvl_mm",
    [(40, 0.89, 0.74), (50, 1.07, 1.04), (60, 1.81, 1.68), (80, 2.86, 3.08), (100, 5.25, 5.10), (120, 7.12, 6.77)],
)
def test_half_value_layer_agrees_with_nist_measurements(kvp, filter_mm, measured_hvl_mm):
    assert half_value_layer_mm_al(kvp, filter_mm) == pytest.approx(measured_hvl_mm, rel=0.05)


def test_one_half_value_layer_of_aluminum_halves_the_kerma_and_hardens_the_beam():
    first = half_value_layer_mm_al(80, 2.5)

    # Kerma from its definition, energy fluence times the energy absorption of air.
    absorption = _table()["muen_over_rho_air_cm2_per_g"]
    before, behind = [
        (np.prod([*tube_spectrum(80, mm)], axis=0) * absorption).sum() for mm in (2.5, 2.5 + first)
    ]
    assert behind / before == pytest.approx(0.5, rel=1e-6)
    assert half_value_layer_mm_al(80, 2.5 + first) > first
    assert half_value_layer_mm_al(100, 2.5) > first


@pytest.mark.parametrize("kvp", [40, 62.5, 81, 150])
def test_spectrum_ends_at_the_tube_voltage(kvp):
    energies, photons = tube_spectrum(kvp, 2.5)

    assert photons[energies >= kvp].sum() == 0
    assert np.all(photons >= 0)
    assert photons[(energies > 20) & (energies < kvp)].min() > 0


# Computed with SpekPy itself at voltages between the tabulated ones: photons per cm^2 per mAs
# at 100 cm, and half-value layer in mm Al, behind 2.5 mm Al.
@pytest.mark.parametrize(
    "kvp, photons, hvl_mm", [(43, 2.621e+07, 1.499), (62, 8.111e+07, 2.146), (82, 1.618e+08, 2.807), (113, 3.228e+08, 3.957), (148, 5.239e+08, 5.297)]
)
def test_interpolated_voltages_agree_with_the_original_model(kvp, photons, hvl_mm):
    assert tube_spectrum(kvp, 2.5)[1].sum() == pytest.approx(photons, rel=0.006)
    assert half_value_layer_mm_al(kvp, 2.5) == pytest.approx(hvl_mm, rel=0.006)


def test_the_cached_table_cannot_be_changed_through_a_returned_spectrum():
    energies, photons = tube_spectrum(80, 2.5)
    energies[:] = 0
    photons[:] = 0

    assert tube_spectrum(80, 2.5)[0].min() > 0
    assert tube_spectrum(80, 2.5)[1].sum() > 0


# --- photon count and noise -------------------------------------------------------------------


def test_photons_scale_with_exposure_distance_and_pixel_area():
    physics, geometry = XrayPhysics(**TUBE), CarmGeometry(source_to_detector_mm=1000.0, pixel_spacing_mm=0.5)
    base = photons_per_pixel(physics, geometry)

    # At 100 cm the count is the tabulated output times the mAs and the 0.0025 cm^2 of the pixel.
    assert base == pytest.approx(tube_spectrum(80, 2.5)[1].sum() * 0.01 * 0.0025)
    assert photons_per_pixel(replace(physics, mas=0.03), geometry) == pytest.approx(3 * base)
    assert photons_per_pixel(physics, replace(geometry, source_to_detector_mm=2000.0)) == pytest.approx(base / 4)
    assert photons_per_pixel(physics, replace(geometry, pixel_spacing_y_mm=1.0)) == pytest.approx(2 * base)
    assert photons_per_pixel(replace(physics, filtration_mm_al=5.0), geometry) < base


def test_photon_count_needs_the_tube_settings():
    with pytest.raises(ValueError, match="kvp and mas"):
        photons_per_pixel(XrayPhysics(), CarmGeometry())


def test_rendered_noise_is_that_of_the_photon_count_and_follows_one_over_sqrt_mas(make_simulator):
    noise = []
    for mas in (0.0025, 0.01, 0.04):
        simulator = make_simulator(kvp=80.0, mas=mas)
        image = simulator.render_frame().intensity
        photons = photons_per_pixel(XrayPhysics(kvp=80.0, mas=mas), CarmGeometry())
        assert image.mean() == pytest.approx(1.0, abs=0.002)
        noise.append(float(image.std() / image.mean()))
        assert noise[-1] == pytest.approx(photons**-0.5, rel=0.02)

    assert noise[0] / noise[1] == pytest.approx(2.0, rel=0.03)
    assert noise[1] / noise[2] == pytest.approx(2.0, rel=0.03)


def test_noise_does_not_depend_on_the_intensity_unit(make_simulator):
    unit = make_simulator(**TUBE).render_frame().intensity
    scaled = make_simulator(i0=1000.0, **TUBE).render_frame().intensity

    np.testing.assert_allclose(scaled / 1000.0, unit, rtol=1e-6)


def test_noise_rises_behind_absorbing_material():
    # A quarter of the photons: twice the relative noise.
    assert flat_noise(10_000, level=0.25) / flat_noise(10_000) == pytest.approx(2.0, rel=0.03)


def test_gain_and_bias_do_not_add_photons():
    assert flat_noise(10_000, gain=4.0) == pytest.approx(flat_noise(10_000), rel=1e-5)
    shifted = apply_realism(np.ones((400, 400), np.float32), RealismConfig(tube_photons=10_000, bias=1.0))
    assert shifted.std() == pytest.approx(0.01, rel=0.03)


def test_scattered_photons_are_counted_too():
    out = apply_realism(np.ones((400, 400), np.float32), RealismConfig(tube_photons=10_000, scatter_fraction=0.5))

    assert out.std() == pytest.approx(0.01, rel=0.03)

    # A shadow that lets nothing through is filled by half of the mean signal around it: each
    # pixel there counts the scattered photons, with their Poisson noise.
    img = np.ones((400, 400), np.float32)
    img[:, 180:220] = 0.0
    cfg = RealismConfig(scatter_fraction=0.5, scatter_sigma_px=(1e6, 1e6))
    shadow = apply_realism(img, replace(cfg, tube_photons=10_000))[:, 180:220]
    level = 0.5 * img.mean()
    assert shadow.mean() == pytest.approx(level, rel=0.005)
    assert shadow.std() == pytest.approx(np.sqrt(level / 10_000), rel=0.03)


def test_few_photons_are_counted_one_by_one():
    out = apply_realism(np.ones((400, 400), np.float32), RealismConfig(tube_photons=2.0))

    np.testing.assert_array_equal(out * 2.0, np.round(out * 2.0))
    assert (out == 0.0).mean() == pytest.approx(np.exp(-2.0), rel=0.03)


def test_two_photon_counts_are_rejected_in_the_realism_config_too():
    with pytest.raises(ValueError, match="only one"):
        RealismConfig(tube_photons=1000.0, poisson_photons=1000.0)


@pytest.mark.parametrize("mas", [1e12, 1e308])
def test_an_exposure_beyond_the_noise_generator_is_rejected(mas):
    with pytest.raises(ValueError, match="too many to simulate"):
        photons_per_pixel(XrayPhysics(kvp=80.0, mas=mas), CarmGeometry())


def test_every_frame_of_a_sequence_draws_its_own_noise_and_repeats_under_a_seed(make_simulator):
    simulator = make_simulator(**TUBE)
    first = [frame.intensity for frame in simulator.render_cine([Pose()] * 2, progress=False)]
    second = [frame.intensity for frame in simulator.render_cine([Pose()] * 2, progress=False)]

    assert not np.array_equal(first[0], first[1])
    np.testing.assert_array_equal(first, second)


# --- off by default ---------------------------------------------------------------------------


def test_without_tube_settings_the_image_is_unchanged_bit_for_bit(make_simulator):
    realism = {"poisson_photons": 5000.0, "gaussian_sigma": 0.01, "seed": 3}
    image = make_simulator(realism=realism).render_frame().intensity
    expected = apply_realism(
        np.ones(image.shape, np.float32), RealismConfig(poisson_photons=5000.0, gaussian_sigma=0.01, seed=3)
    )

    np.testing.assert_array_equal(image, expected)


def test_tube_settings_without_realism_warn_and_change_nothing(make_simulator):
    with pytest.warns(UserWarning, match="realism.enabled"):
        simulator = make_simulator(realism={"enabled": False}, **TUBE)

    np.testing.assert_array_equal(simulator.render_frame().intensity, 1.0)


# --- validation and presets -------------------------------------------------------------------

INVALID = [
    ({"kvp": 80.0}, "mas"),
    ({"mas": 1.0}, "kvp"),
    ({"filtration_mm_al": 4.0}, "filtration_mm_al"),
    ({"kvp": 39.0, "mas": 1.0}, "kvp"),
    ({"kvp": 151.0, "mas": 1.0}, "kvp"),
    ({"kvp": 80.0, "mas": 0.0}, "mas"),
    ({"kvp": 80.0, "mas": -1.0}, "mas"),
    ({"kvp": 80.0, "mas": 1.0, "filtration_mm_al": 0.4}, "filtration_mm_al"),
    ({"kvp": 80.0, "mas": 1.0, "filtration_mm_al": 51.0}, "filtration_mm_al"),
]
NAN = float("nan")


@pytest.mark.parametrize(
    "beam, match",
    INVALID
    + [
        ({"kvp": NAN, "mas": 1.0}, "kvp"),
        ({"kvp": 80.0, "mas": 1.0, "i0": 0.0}, "i0"),
        ({"kvp": 80.0, "mas": NAN}, "mas"),
        ({"kvp": 80.0, "mas": float("inf")}, "mas"),
        ({"kvp": 80.0, "mas": 1.0, "filtration_mm_al": NAN}, "filtration_mm_al"),
    ],
)
def test_invalid_tube_settings_are_rejected(beam, match):
    with pytest.raises(ValueError, match=match):
        XrayPhysics(**beam)


@pytest.mark.parametrize("beam, match", INVALID)
def test_invalid_tube_settings_in_a_preset_are_rejected(beam, match):
    document = SimulatorConfig().to_dict()
    document["beam"].update(beam)

    with pytest.raises(ValueError, match=f"beam.*{match}"):
        SimulatorConfig.from_dict(document)


def test_two_photon_counts_are_rejected():
    config = SimulatorConfig(physics=XrayPhysics(**TUBE))

    with pytest.raises(ValueError, match="poisson_photons"):
        config.with_realism(poisson_photons=1000.0)
    document = config.to_dict()
    document["post_processing"]["realism"]["poisson_photons"] = 1000.0
    with pytest.raises(ValueError, match="poisson_photons"):
        SimulatorConfig.from_dict(document)


@pytest.mark.parametrize("extension", [".json", ".yaml"])
@pytest.mark.parametrize("beam", [TUBE, TUBE_FIELDS])
def test_a_saved_preset_holds_the_tube_settings_in_use(tmp_path, extension, beam):
    config = SimulatorConfig(physics=XrayPhysics(**beam))

    restored = SimulatorConfig.from_preset(config.save_preset(tmp_path / ("tube" + extension)))

    assert restored == config
    assert set(config.to_dict()["beam"]) == {"i0", "step_mm", *beam}


def test_presets_without_tube_settings_still_load_on_older_releases():
    older = get_preset_schema()
    for name in TUBE_FIELDS:
        del older["properties"]["beam"]["properties"][name]

    Draft202012Validator(older).validate(SimulatorConfig().to_dict())


def test_schema_defaults_match_the_api_defaults():
    properties = get_preset_schema()["properties"]["beam"]["properties"]

    assert {name: properties[name]["default"] for name in TUBE_FIELDS} == {
        name: getattr(XrayPhysics(), name) for name in TUBE_FIELDS
    }
