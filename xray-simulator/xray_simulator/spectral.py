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

"""Energy-dependent attenuation: one frame from a whole tube spectrum.

The attenuation of a material changes with the photon energy, each material in its own way.
Every material is described here by its line integral at 60 keV, the energy of the
``physical`` HU-to-μ curve, and by the ratio of its NIST mass attenuation coefficient at other
energies to the one at 60 keV. At 60 keV the result is therefore the image the simulator
renders without this module, except for injected iodine, which follows from its concentration.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from importlib.resources import files
from typing import Any

import numpy as np

from .beam import tube_spectrum
from .config import PHYSICAL
from .volume import PreprocessedVolume

REFERENCE_ENERGY_KEV = 60.0

# Weight shares of the elements or compounds of the tables in each material. Soft tissue
# attenuates like water of the same density, nitinol is about 55% nickel by weight.
_COMPOSITION = {
    "soft_tissue": {"water": 1.0},
    "bone": {"cortical_bone": 1.0},
    "iodine": {"iodine": 1.0},
    "nitinol": {"nickel": 0.55, "titanium": 0.45},
    "tungsten": {"tungsten": 1.0},
}
MATERIALS = tuple(_COMPOSITION)

# Longest path of each material that the reduced spectrum is fitted for, and of all together, as
# line integrals at 60 keV. 14 is about 68 cm of soft tissue. Longer paths use every energy.
_FIT_RANGE = {"soft_tissue": 14.0, "bone": 8.0, "iodine": 12.0, "nitinol": 3.0, "tungsten": 8.0}
_FIT_TOTAL = 14.0
_FIT_TOLERANCE = 2e-3


@lru_cache(maxsize=1)
def _tables() -> dict[str, np.ndarray]:
    text = files("xray_simulator").joinpath("data/mass_attenuation.csv").read_text(encoding="utf-8")
    rows: dict[str, list[tuple[float, float]]] = {}
    for line in [line for line in text.splitlines() if not line.startswith("#")][1:]:
        name, energy, value = line.split(",")
        rows.setdefault(name, []).append((float(energy), float(value)))
    return {name: np.log(np.array(table)) for name, table in rows.items()}


def mass_attenuation_cm2_per_g(material: str, energy_kev: Any) -> np.ndarray:
    """Return the NIST mass attenuation coefficient of a material, interpolated log-log.

    Args:
        material: One of :data:`MATERIALS`.
        energy_kev: Photon energies in keV, from 1 to 200.

    Raises:
        ValueError: If the material is unknown or an energy is outside the tables.
    """
    if material not in _COMPOSITION:
        raise ValueError(f"unknown material {material!r}; choose from {', '.join(MATERIALS)}")
    energy = np.asarray(energy_kev, dtype=np.float64)
    if not np.all((energy >= 1.0) & (energy <= 200.0)):
        raise ValueError("energy_kev must be from 1 to 200")
    total = np.zeros(energy.shape)
    for name, share in _COMPOSITION[material].items():
        table = _tables()[name]
        total += share * np.exp(np.interp(np.log(energy), table[:, 0], table[:, 1]))
    return total


def _relative_attenuation(material: str, energy_kev: np.ndarray) -> np.ndarray:
    return mass_attenuation_cm2_per_g(material, energy_kev) / mass_attenuation_cm2_per_g(material, REFERENCE_ENERGY_KEV)


def split_soft_tissue_and_bone(volume: PreprocessedVolume) -> tuple[np.ndarray, np.ndarray]:
    """Split a volume into its soft tissue and bone attenuation at 60 keV, which add up to it.

    Below the water point of the ``physical`` curve a voxel is soft tissue of lower density,
    between water and cortical bone it is a mixture, and above it is denser bone. Iodine or
    metal that is part of the scan cannot be told apart from bone and counts as bone.

    Raises:
        ValueError: If the volume was not preprocessed with the ``physical`` curve.
    """
    mapping = volume.metadata.hu_to_mu or {}
    points = np.asarray(mapping.get("control_points") or np.empty((0, 2)), dtype=np.float64)
    physical = np.asarray(PHYSICAL.points)
    if points.shape != physical.shape or not np.allclose(points, physical, rtol=1e-6, atol=0.0):
        raise ValueError(
            "energy_dependent needs a volume preprocessed with the 'physical' HU-to-mu preset, "
            "the only curve with known materials at a known energy"
        )
    water, bone = (np.float32(mu) for _, mu in PHYSICAL.points[1:3])
    mu = volume.mu_volume
    share = np.clip((mu - water) / (bone - water), 0.0, 1.0)
    soft_tissue = np.where(mu <= water, mu, (1.0 - share) * water).astype(np.float32)
    return soft_tissue, (mu - soft_tissue).astype(np.float32)


def _full_spectrum(kvp: float, filtration_mm_al: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the energies of the tube spectrum and their share of the photons."""
    energies, photons = tube_spectrum(kvp, filtration_mm_al)
    energies, photons = energies[photons > 0], photons[photons > 0]
    return energies, photons / photons.sum()


@lru_cache(maxsize=32)
def reduced_spectrum(kvp: float, filtration_mm_al: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a few energies that stand for the whole spectrum behind any of the materials.

    Summing over every 1 keV bin costs too much per frame. This picks bins one by one, each
    time the one that explains most of what is still missing, and fits positive weights until
    the transmission of the full spectrum is met within 0.2% on a set of sample paths. The
    choice does not depend on what is in the frame, so contrast that enters the beam leaves
    the pixels it does not cover unchanged.

    Returns:
        Energies in keV and their weights, which sum to 1. Read-only.

    Raises:
        ImportError: If scipy is missing.
    """
    try:
        from scipy.optimize import nnls
    except ImportError as exc:
        raise ImportError("energy_dependent requires scipy; install it with: pip install scipy") from exc

    energies, photons = _full_spectrum(kvp, filtration_mm_al)
    ratios = np.array([_relative_attenuation(name, energies) for name in MATERIALS])
    limits = np.array([_FIT_RANGE[name] for name in MATERIALS])

    rng = np.random.default_rng(0)
    # Thin paths matter most; a path may also miss a material.
    shape = (2000, len(MATERIALS))
    paths = rng.random(shape) ** 2 * limits * (rng.random(shape) < 0.7)
    paths = paths[paths.sum(axis=1) <= _FIT_TOTAL]
    transmission = np.exp(-paths @ ratios)
    # Relative to the full spectrum, with one strong row for the weights to sum to 1.
    system = np.vstack([transmission / (transmission @ photons)[:, None], np.full(energies.size, 30.0)])
    target = np.append(np.ones(len(paths)), 30.0)
    size = np.linalg.norm(system, axis=0)
    result = energies, photons  # unless fewer will do
    chosen: list[int] = []
    missing = target
    # A bin that gets no weight stays a candidate, or it would be picked again and again.
    for _ in range(energies.size):
        gain = system.T @ missing / size
        gain[chosen] = -np.inf
        chosen.append(int(gain.argmax()))
        try:
            weights, _ = nnls(system[:, chosen], target)
        except RuntimeError:  # no solution within its iteration limit
            break
        if not 0.0 < weights.sum() < np.inf:
            break
        weights = weights / weights.sum()
        missing = target - system[:, chosen] @ weights
        if np.abs(missing).max() <= _FIT_TOLERANCE:
            result = energies[chosen][weights > 0.0], weights[weights > 0.0]
            break
    for array in result:
        array.flags.writeable = False
    return result


def _sum_over_energies(
    names: tuple[str, ...], paths: list[np.ndarray], energies: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    ratios = np.array([_relative_attenuation(name, energies) for name in names], dtype=np.float32)
    total = np.zeros(paths[0].shape, dtype=np.float32)
    for index, weight in enumerate(weights.astype(np.float32)):
        exponent = np.zeros_like(total)
        for path, ratio in zip(paths, ratios[:, index]):
            exponent -= ratio * path
        total += weight * np.exp(exponent, out=exponent)
    return total


def spectral_transmission(
    line_integrals: Mapping[str, np.ndarray], kvp: float, filtration_mm_al: float
) -> np.ndarray:
    """Return the share of the tube's photons that pass the materials, per pixel.

    Args:
        line_integrals: For each material its line integral at 60 keV, all of one shape.
        kvp: Tube voltage in kV.
        filtration_mm_al: Total filtration in mm of aluminum.
    """
    names = tuple(line_integrals)
    paths = [np.asarray(path, dtype=np.float32) for path in line_integrals.values()]
    kvp, filtration_mm_al = float(kvp), float(filtration_mm_al)
    transmission = _sum_over_energies(names, paths, *reduced_spectrum(kvp, filtration_mm_al))
    beyond = sum(paths) > _FIT_TOTAL
    for name, path in zip(names, paths):
        beyond |= path > _FIT_RANGE[name]
    if beyond.any():
        rest = [path[beyond] for path in paths]
        transmission[beyond] = _sum_over_energies(names, rest, *_full_spectrum(kvp, filtration_mm_al))
    return transmission
