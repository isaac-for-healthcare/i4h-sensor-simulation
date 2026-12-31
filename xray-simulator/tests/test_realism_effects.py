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

"""Scatter, persistence and sharpening: size and direction of each effect, CPU only."""

import sys

import numpy as np
import pytest
from jsonschema import Draft202012Validator
from scipy.ndimage import gaussian_filter
from xray_simulator import Pose, RealismSettings, SimulatorConfig, VolumePreprocessor, get_preset_schema
from xray_simulator.rendering.realism import PersistenceState, RealismConfig, _haze, apply_realism
from xray_simulator.simulator import xray_simulator

NEW_FIELDS = {
    "scatter_fraction": 0.3,
    "scatter_sigma_mm": 20.0,
    "persistence": 0.4,
    "sharpen_amount": 0.5,
    "sharpen_sigma_px": 2.0,
}
SHAPE = (24, 32)


def edge(low=0.2, high=0.8, size=64):
    img = np.full((size, size), low, dtype=np.float32)
    img[:, size // 2 :] = high
    return img


@pytest.fixture
def make_simulator(monkeypatch, sample_hu_volume, sample_spacing):
    """Build simulators whose rendered frame is a dark bar at the column given by the pose."""

    class Renderer:
        def render(self, rotation, translation):
            image = np.full(SHAPE, 0.8, dtype=np.float32)
            image[:, int(translation[0])] = 0.2
            return image

    monkeypatch.setattr(xray_simulator, "_init_renderer", lambda self: setattr(self, "_renderer", Renderer()))
    volume = VolumePreprocessor.from_numpy(sample_hu_volume, spacing_zyx_mm=sample_spacing).preprocess()

    def make(geometry=None, **realism):
        config = SimulatorConfig().with_realism(**{"enabled": True, **realism}).with_output(keep_intensity=True)
        return xray_simulator(volume, config.with_geometry(**(geometry or {})))

    return make


def bar_at(*columns):
    return [Pose(translation=(float(c), 0.0, 0.0)) for c in columns]


# --- off by default ---------------------------------------------------------------------------


def realism_before_the_new_effects(img, cfg):
    """The v0.10.0 pipeline (25ed548), kept as the reference for unchanged output."""
    rng = np.random.default_rng(cfg.seed)
    out = np.clip(img.astype(np.float32) * cfg.gain + cfg.bias, 0.0, None)
    if cfg.poisson_photons:
        out = rng.poisson(lam=out * cfg.poisson_photons).astype(np.float32) / cfg.poisson_photons
    if cfg.gaussian_sigma:
        out = out + rng.normal(loc=0.0, scale=cfg.gaussian_sigma, size=out.shape).astype(np.float32)
        out = np.clip(out, 0.0, None)
    if cfg.blur_sigma_px:
        out = gaussian_filter(out, sigma=cfg.blur_sigma_px)
    return out


@pytest.mark.parametrize(
    "settings",
    [
        {},
        dict(gain=1.1, bias=-0.1),
        dict(poisson_photons=5000.0),
        dict(blur_sigma_px=0.7),
        dict(gain=1.1, bias=0.01, poisson_photons=5000.0, gaussian_sigma=0.01, blur_sigma_px=0.7),
    ],
)
def test_output_with_the_new_effects_off_is_unchanged_bit_for_bit(settings):
    img = np.linspace(0.05, 1.0, 48 * 64, dtype=np.float32).reshape(48, 64)
    cfg = RealismConfig(seed=42, **settings)

    out = apply_realism(img, cfg, PersistenceState())

    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, realism_before_the_new_effects(img, cfg))


# --- scatter ----------------------------------------------------------------------------------


@pytest.mark.parametrize("fraction", [0.2, 0.5, 0.8])
def test_scatter_lowers_small_detail_contrast_by_the_scatter_fraction(fraction):
    img = np.full((201, 201), 0.5, dtype=np.float32)
    img[100, 100] = 0.4

    out = apply_realism(img, RealismConfig(scatter_fraction=fraction, scatter_sigma_px=(30.0, 30.0)))

    before = img[100, 0] - img[100, 100]
    after = out[100, 0] - out[100, 100]
    assert after / before == pytest.approx(1.0 - fraction, abs=1e-3)


@pytest.mark.parametrize("shape", [(250, 311), (256, 256), (97, 503)])
@pytest.mark.parametrize("sigma", [(60.0, 60.0), (20.0, 75.0), (17.0, 5.0), (300.0, 40.0)])
def test_the_fast_scatter_haze_matches_a_full_resolution_gaussian(shape, sigma):
    img = np.full(shape, 0.9, dtype=np.float32)
    img[:, 140:] = 0.1
    img[60:90, 20:50] = 0.0
    # Structure at the border, where a partly filled block would show.
    img[-3:] = 1.0
    img[:, :2] = 0.0

    haze = _haze(img, sigma)

    assert haze.shape == img.shape and haze.dtype == np.float32
    np.testing.assert_allclose(haze, gaussian_filter(img, sigma, mode="reflect"), atol=5e-3)


@pytest.mark.parametrize("sigma", [(60.0, 60.0), (20.0, 75.0), (300.0, 40.0)])
def test_scatter_treats_all_borders_alike_and_keeps_the_total_signal(sigma):
    img = np.random.default_rng(0).random((250, 311), dtype=np.float32)
    img[-3:] = 3.0
    cfg = RealismConfig(scatter_fraction=0.5, scatter_sigma_px=sigma)

    out = apply_realism(img, cfg)

    np.testing.assert_allclose(apply_realism(img[::-1, ::-1], cfg)[::-1, ::-1], out, atol=1e-5)
    assert out.mean() == pytest.approx(img.mean(), rel=2e-3)


def test_a_haze_far_wider_than_the_detector_is_flat_and_cheap():
    img = edge()

    np.testing.assert_allclose(_haze(img, (2e6, 2e6)), img.mean(), atol=1e-5)


def test_scatter_brightens_the_shadow_and_keeps_a_flat_field():
    cfg = RealismConfig(scatter_fraction=0.4, scatter_sigma_px=(8.0, 8.0))
    flat = np.full((64, 64), 0.7, dtype=np.float32)

    np.testing.assert_allclose(apply_realism(flat, cfg), flat, atol=1e-6)
    assert apply_realism(edge(), cfg)[:, 31].mean() > 0.2 + 0.1


def test_scatter_is_part_of_the_signal_that_gain_and_noise_act_on():
    img = edge()
    scatter = dict(scatter_fraction=0.4, scatter_sigma_px=(8.0, 8.0))
    noise = dict(gain=1.5, bias=0.05, poisson_photons=2000.0, seed=3)

    combined = apply_realism(img, RealismConfig(**scatter, **noise))
    staged = apply_realism(apply_realism(img, RealismConfig(**scatter)), RealismConfig(**noise))

    np.testing.assert_array_equal(combined, staged)


def test_scatter_comes_before_the_clipping_of_gain_and_bias():
    img = edge(low=0.1, high=0.9)
    scatter = dict(scatter_fraction=0.4, scatter_sigma_px=(8.0, 8.0))

    out = apply_realism(img, RealismConfig(bias=-0.3, **scatter))

    np.testing.assert_allclose(out, np.clip(0.6 * img + 0.4 * _haze(img, (8.0, 8.0)) - 0.3, 0.0, None), atol=1e-6)


def test_scatter_width_is_set_in_millimeters_per_detector_axis(make_simulator, monkeypatch):
    # Structure along both axes, so that a wrong width on either one shows.
    image = np.linspace(0.2, 1.0, SHAPE[0] * SHAPE[1], dtype=np.float32).reshape(SHAPE) ** 2
    image[10, 16] = 0.0
    pitch = dict(pixel_spacing_mm=0.5, pixel_spacing_y_mm=1.5)
    simulator = make_simulator(pitch, scatter_fraction=0.5, scatter_sigma_mm=3.0)
    monkeypatch.setattr(simulator._renderer, "render", lambda rotation, translation: image, raising=False)

    expected = apply_realism(image, RealismConfig(scatter_fraction=0.5, scatter_sigma_px=(2.0, 6.0)))

    np.testing.assert_array_equal(simulator.render_frame().intensity, expected)


# --- persistence ------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["render_cine", "stream"])
def test_a_moving_object_leaves_a_trail_that_decays_by_the_persistence(make_simulator, mode):
    simulator = make_simulator(persistence=0.5)
    path = bar_at(4, 20, 20, 20)

    frames = simulator.render_cine(path, progress=False) if mode == "render_cine" else simulator.stream(iter(path))

    trail = [0.8 - frame.intensity[0, 4] for frame in frames]
    np.testing.assert_allclose(trail, [0.6, 0.3, 0.15, 0.075], atol=1e-6)


def test_every_sequence_starts_clean_and_interleaved_streams_do_not_mix(make_simulator):
    simulator = make_simulator(persistence=0.5)
    path = bar_at(4, 20, 8)
    first = simulator.render_cine(path, progress=False).to_numpy()

    reverse = simulator.render_cine(path[::-1], progress=False).to_numpy()
    pairs = list(zip(simulator.stream(iter(path)), simulator.stream(iter(path[::-1]))))

    np.testing.assert_array_equal(simulator.render_cine(path, progress=False).to_numpy(), first)
    np.testing.assert_array_equal([a.image for a, _ in pairs], first)
    np.testing.assert_array_equal([b.image for _, b in pairs], reverse)


def test_a_failed_frame_or_another_detector_size_does_not_change_the_trail(monkeypatch):
    state = PersistenceState()
    apply_realism(edge(), RealismConfig(persistence=0.5), state)
    before = state.previous.copy()

    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "scipy", None)
        patch.setitem(sys.modules, "scipy.ndimage", None)
        with pytest.raises(ImportError):
            apply_realism(edge() * 0.5, RealismConfig(persistence=0.5, sharpen_amount=1.0), state)
    with pytest.raises(ValueError, match="persistence state"):
        apply_realism(np.ones((1, 64), np.float32), RealismConfig(persistence=0.5), state)

    np.testing.assert_array_equal(state.previous, before)


def test_persistence_does_not_touch_single_frames_or_frame_zero(make_simulator):
    plain, lagging = make_simulator(), make_simulator(persistence=0.9)
    lagging.render_cine(bar_at(4, 20), progress=False)

    expected = plain.render_frame(pose=bar_at(8)[0]).image

    np.testing.assert_array_equal(lagging.render_frame(pose=bar_at(8)[0]).image, expected)
    np.testing.assert_array_equal(lagging.render_cine(bar_at(8), progress=False)[0].image, expected)


def test_editing_a_returned_frame_does_not_change_the_trail(make_simulator):
    simulator = make_simulator(persistence=0.5)
    expected = simulator.render_cine(bar_at(4, 20), progress=False)[1].intensity

    stream = simulator.stream(iter(bar_at(4, 20)))
    next(stream).intensity[:] = 0.0

    np.testing.assert_array_equal(next(stream).intensity, expected)


def test_persistence_averages_noise_between_frames(make_simulator):
    kept = 0.6
    poses = bar_at(4) * 40

    def noise(**settings):
        cine = make_simulator(gaussian_sigma=0.02, seed=1, **settings).render_cine(poses, progress=False)
        return np.std(np.stack([frame.intensity[:, 6:] for frame in cine])[15:] - 0.8)

    # Variance of a first-order recursive average of independent frames.
    assert noise(persistence=kept) / noise() == pytest.approx(np.sqrt((1 - kept) / (1 + kept)), rel=0.05)


# --- sharpening -------------------------------------------------------------------------------


def test_sharpening_steepens_edges_and_leaves_flat_areas_alone():
    img = apply_realism(edge(), RealismConfig(blur_sigma_px=1.5))
    out = apply_realism(img, RealismConfig(sharpen_amount=1.0, sharpen_sigma_px=1.5))

    # An edge blurred by sigma and sharpened with the same sigma: slope x (1 + amount * (1 - 1/sqrt(2))).
    assert np.diff(out[0]).max() / np.diff(img[0]).max() == pytest.approx(1.0 + (1.0 - 1.0 / np.sqrt(2.0)), rel=0.01)
    np.testing.assert_allclose(out[:, :16], img[:, :16], atol=1e-6)
    np.testing.assert_allclose(out[:, 48:], img[:, 48:], atol=1e-6)


def test_sharpening_never_returns_negative_intensity():
    img = edge(low=0.05, high=1.0)
    unclipped = img + 5.0 * (img - gaussian_filter(img, 1.0, mode="nearest"))
    assert unclipped.min() < 0.0

    out = apply_realism(img, RealismConfig(sharpen_amount=5.0))

    np.testing.assert_allclose(out, np.clip(unclipped, 0.0, None), atol=1e-5)


def test_the_trail_is_not_sharpened_twice(make_simulator):
    path = bar_at(4, 20, 8)
    lagging = make_simulator(persistence=0.5).render_cine(path, progress=False)
    both = make_simulator(persistence=0.5, sharpen_amount=0.8).render_cine(path, progress=False)

    for plain, sharpened in zip(lagging, both):
        expected = apply_realism(plain.intensity, RealismConfig(sharpen_amount=0.8))
        np.testing.assert_array_equal(sharpened.intensity, expected)


# --- failures and presets ---------------------------------------------------------------------


@pytest.mark.parametrize("effect", ["scatter_fraction", "persistence", "sharpen_amount"])
def test_an_effect_without_realism_warns(make_simulator, effect):
    with pytest.warns(UserWarning, match=f"{effect}.*realism.enabled"):
        make_simulator(enabled=False, **{effect: 0.5})


@pytest.mark.parametrize("effect", ["scatter_fraction", "sharpen_amount"])
def test_a_missing_scipy_is_an_error_not_a_skipped_effect(monkeypatch, effect):
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.ndimage", None)

    with pytest.raises(ImportError, match="requires scipy"):
        apply_realism(edge(), RealismConfig(**{effect: 0.5}))


INVALID = [
    ("scatter_fraction", -0.1),
    ("scatter_fraction", 1.0),
    ("scatter_sigma_mm", 0.0),
    ("persistence", -0.1),
    ("persistence", 1.0),
    ("sharpen_amount", -1.0),
    ("sharpen_sigma_px", 0.0),
]


@pytest.mark.parametrize("field, value", INVALID + [(name, float("nan")) for name in NEW_FIELDS])
def test_out_of_range_settings_are_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        RealismSettings(**{field: value})


@pytest.mark.parametrize("field, value", INVALID)
def test_out_of_range_preset_values_are_rejected(field, value):
    document = SimulatorConfig().to_dict()
    document["post_processing"]["realism"][field] = value

    with pytest.raises(ValueError, match=field):
        SimulatorConfig.from_dict(document)


@pytest.mark.parametrize("extension", [".json", ".yaml"])
@pytest.mark.parametrize("field, value", NEW_FIELDS.items())
def test_a_saved_preset_holds_only_the_effects_in_use(tmp_path, extension, field, value):
    config = SimulatorConfig().with_realism(**{field: value})

    restored = SimulatorConfig.from_preset(config.save_preset(tmp_path / ("effects" + extension)))

    assert restored == config
    assert set(config.to_dict()["post_processing"]["realism"]) & set(NEW_FIELDS) == {field}


def test_presets_without_the_new_effects_still_load_on_older_releases():
    older = get_preset_schema()
    properties = older["properties"]["post_processing"]["properties"]["realism"]["properties"]
    for name in NEW_FIELDS:
        del properties[name]

    Draft202012Validator(older).validate(SimulatorConfig().to_dict())


def test_schema_defaults_match_the_api_defaults():
    properties = get_preset_schema()["properties"]["post_processing"]["properties"]["realism"]["properties"]

    assert {name: properties[name]["default"] for name in NEW_FIELDS} == {
        name: getattr(RealismSettings(), name) for name in NEW_FIELDS
    }
