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

"""X-ray tube model: from kVp, mAs and filtration to photons and beam quality.

The spectra are a table for a tungsten anode at constant potential, see
``data/tungsten_spectra.csv`` for its origin. The filter is applied here, so any aluminum
thickness can be used.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from .config import CarmGeometry, XrayPhysics

# Far above any exposure, and safely inside the 64-bit counts of the Poisson generator.
_MAX_PHOTONS = 1e15

# Above this transmission a pixel has nothing worth exposing for in its beam.
_OPEN_BEAM = 0.99


@lru_cache(maxsize=1)
def _table() -> dict[str, np.ndarray]:
    text = files("xray_simulator").joinpath("data/tungsten_spectra.csv").read_text(encoding="utf-8")
    header, *rows = [line for line in text.splitlines() if not line.startswith("#")]
    columns = np.array([row.split(",") for row in rows], dtype=np.float64).T
    return dict(zip(header.split(","), columns))


def tube_spectrum(kvp: float, filtration_mm_al: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the filtered spectrum of a tungsten tube on the central ray.

    Args:
        kvp: Tube voltage in kV, from 40 to 150. Between the tabulated voltages, 5 kV apart,
            the spectrum is interpolated linearly.
        filtration_mm_al: Total filtration in millimeters of aluminum.

    Returns:
        Photon energies in keV (centers of 1 keV bins) and the photons per bin, per cm² at
        100 cm from the source, per mAs.
    """
    # Range checks live in one place, with the settings.
    XrayPhysics(kvp=kvp, mas=1.0, filtration_mm_al=filtration_mm_al)
    table = _table()
    energies = table["energy_kev"]
    voltages = sorted(int(name[len("kvp_") :]) for name in table if name.startswith("kvp_"))
    above = min(int(np.searchsorted(voltages, kvp)), len(voltages) - 1)
    low, high = voltages[max(above - 1, 0)], voltages[above]
    weight = (kvp - low) / (high - low) if high > low else 0.0
    photons = (1.0 - weight) * table[f"kvp_{low}"] + weight * table[f"kvp_{high}"]
    # No photon can carry more energy than the electrons that made it.
    photons = np.where(energies < kvp, photons, 0.0)
    return energies.copy(), photons * np.exp(-table["mu_al_per_mm"] * filtration_mm_al)


def photons_per_pixel_per_mas(physics: XrayPhysics, geometry: CarmGeometry) -> float:
    """Return the photons that reach one detector pixel per mAs, with nothing in the beam.

    The central-ray value, used for the whole detector: like the renderer's uniform ``i0``, it
    leaves out the heel effect and the longer path to the detector corners.

    Raises:
        ValueError: If ``physics`` has no ``kvp``.
    """
    if physics.kvp is None:
        raise ValueError("the photon count needs the tube setting kvp")
    _, photons = tube_spectrum(physics.kvp, physics.filtration_mm_al)
    spacing_x, spacing_y = geometry.pixel_spacing_xy_mm
    pixel_cm2 = spacing_x * spacing_y / 100.0
    return float(photons.sum() * (1000.0 / geometry.source_to_detector_mm) ** 2 * pixel_cm2)


def photons_per_pixel(physics: XrayPhysics, geometry: CarmGeometry) -> float:
    """Return the photons that reach one detector pixel in one frame, with nothing in the beam.

    See :func:`photons_per_pixel_per_mas` for what the value leaves out.

    Raises:
        ValueError: If ``physics`` has no tube settings, or ``mas`` gives more photons than the
            noise generator can count.
    """
    if physics.kvp is None or physics.mas is None:
        raise ValueError("photons_per_pixel needs the tube settings kvp and mas")
    per_mas = photons_per_pixel_per_mas(physics, geometry)
    if not physics.mas * per_mas <= _MAX_PHOTONS:
        raise ValueError(f"an exposure of {physics.mas:g} mAs gives more than {_MAX_PHOTONS:g} photons per pixel, too many to simulate")
    return physics.mas * per_mas


def half_value_layer_mm_al(kvp: float, filtration_mm_al: float) -> float:
    """Return the first half-value layer: the aluminum, in mm, that halves the air kerma."""
    energies, photons = tube_spectrum(kvp, filtration_mm_al)
    table = _table()
    kerma = photons * energies * table["muen_over_rho_air_cm2_per_g"]
    low, high = 0.0, 100.0
    for _ in range(50):
        middle = (low + high) / 2.0
        if (kerma * np.exp(-table["mu_al_per_mm"] * middle)).sum() > kerma.sum() / 2.0:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def automatic_exposure_mas(transmission: np.ndarray, physics: XrayPhysics, geometry: CarmGeometry) -> float:
    """Return the mAs the exposure control picks for a frame.

    It aims at ``aec_target_photons`` per pixel, on average over the tissue in the central
    fifth of the detector's width and height. Contrast and devices there count as tissue; pixels
    with nothing in the beam do not. If
    the center holds no tissue, all tissue in the frame counts, and without any tissue the open
    beam does. The result never exceeds ``aec_max_mas``.

    Args:
        transmission: Share of the photons that reaches each pixel, before scatter and noise.
        physics: Tube settings with ``aec_target_photons`` and ``aec_max_mas``.
        geometry: Detector and distances.
    """
    if physics.aec_target_photons is None or physics.aec_max_mas is None:
        raise ValueError("automatic_exposure_mas needs aec_target_photons and aec_max_mas")
    rows, cols = transmission.shape
    # The same margin on both sides, so that a mirrored frame gets the same exposure.
    top, left = 2 * rows // 5, 2 * cols // 5
    center = transmission[top : rows - top, left : cols - left]
    level = 1.0
    for area in (center, transmission):
        tissue = area[area < _OPEN_BEAM]
        if tissue.size:
            level = float(tissue.mean(dtype=np.float64))
            break
    wanted = physics.aec_target_photons
    per_mas = photons_per_pixel_per_mas(physics, geometry) * level
    return physics.aec_max_mas if per_mas * physics.aec_max_mas <= wanted else wanted / per_mas
