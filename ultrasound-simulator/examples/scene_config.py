# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Phantom and probe configs for ``examples/server.py``.

A phantom JSON lists the objects of a scene (OBJ meshes or in-memory boxes), their
built-in materials and the initial probe pose. A probe JSON lists the probe classes and
their keyword arguments. The format belongs to this example and may change; see
``examples/configs/`` and the README section "Use your own phantom".

This module needs only numpy. Functions that create simulator objects take the
``ultrasound_simulator.cuda`` module as their ``rs`` argument, so the config checks run
without the CUDA extension.
"""

import json
import math
import os

import numpy as np

BUILTIN_MATERIALS = ("water", "blood", "fat", "liver", "muscle", "bone")
PROBE_CLASSES = ("CurvilinearProbe", "LinearArrayProbe", "PhasedArrayProbe")
# The native probe constructors store these keyword arguments unchecked; a frequency of 0,
# for example, divides by zero in get_wave_length() and reaches create_gaussian_psf as a
# filter size. Counts must be positive integers, every other value a finite number > 0.
PROBE_COUNT_KWARGS = ("num_elements_x", "num_el_samples")
PROBE_POSITIVE_KWARGS = (
    "sector_angle",
    "radius",
    "width",
    "frequency",
    "elevational_height",
    "f_num",
    "speed_of_sound",
    "pulse_duration",
)
OBJECT_TYPES = ("mesh", "box")
REQUIRED_OBJECT_KEYS = {"mesh": ("file", "material"), "box": ("center", "size", "material")}
DEFAULT_SIM_PARAMS = dict(
    conv_psf=True,
    buffer_size=4096,
    t_far=180.0,
    enable_cuda_timing=True,
    median_clip_filter=False,
)

# load_json records the directory of the file here, so relative paths in the config
# resolve against the config file rather than the current directory.
CONFIG_DIR_KEY = "_config_dir"


def load_json(path):
    """Load a phantom or probe JSON file and record its directory under ``_config_dir``."""
    path = os.fspath(path)
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a JSON object at the top level")
    cfg[CONFIG_DIR_KEY] = os.path.dirname(os.path.abspath(path))
    return cfg


def probe_items(probe_cfg):
    """Return the ``(name, entry)`` pairs of a probe config in file order."""
    return [(key, entry) for key, entry in probe_cfg.items() if key != CONFIG_DIR_KEY]


def box_geometry(center, size):
    """Return the vertices, triangle indices and normals of an axis-aligned box.

    Each face has its own four vertices, so every vertex normal is the face's flat,
    outward, axis-aligned normal. Triangles wind counter-clockwise seen from outside.

    Returns:
        (vertices float32 (24, 3), indices uint32 (12, 3), normals float32 (24, 3))
    """
    center = np.asarray(center, dtype=np.float64).reshape(3)
    half = np.asarray(size, dtype=np.float64).reshape(3) / 2.0
    if not np.all(half > 0):
        raise ValueError(f"box size must be > 0 in every axis, got {list(np.asarray(size))}")

    axes = np.eye(3)
    # (normal axis, sign, u axis, v axis) with u x v equal to the outward normal.
    faces = (
        (0, 1, 1, 2),
        (0, -1, 2, 1),
        (1, 1, 2, 0),
        (1, -1, 0, 2),
        (2, 1, 0, 1),
        (2, -1, 1, 0),
    )
    vertices, normals, indices = [], [], []
    for a, sign, u, v in faces:
        normal = sign * axes[a]
        face_center = center + sign * half[a] * axes[a]
        base = len(vertices)
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            vertices.append(face_center + su * half[u] * axes[u] + sv * half[v] * axes[v])
            normals.append(normal)
        indices.append((base, base + 1, base + 2))
        indices.append((base, base + 2, base + 3))
    return (
        np.asarray(vertices, dtype=np.float32),
        np.asarray(indices, dtype=np.uint32),
        np.asarray(normals, dtype=np.float32),
    )


def resolve_material(materials, name, where):
    """Return the index of a built-in material, or raise ValueError naming ``where``."""
    try:
        return materials.get_index(name)
    except RuntimeError:
        raise ValueError(
            f"{where}: unknown material {name!r}; "
            "built-in materials are water, blood, fat, liver, muscle, bone"
        ) from None


def _check_material(name, where):
    if name not in BUILTIN_MATERIALS:
        raise ValueError(
            f"{where}: unknown material {name!r}; "
            "built-in materials are water, blood, fat, liver, muscle, bone"
        )


def _check_vec3(value, where, key):
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value
        )
    ):
        raise ValueError(f"{where}: {key!r} must be a list of 3 finite numbers, got {value!r}")


def validate_phantom(cfg):
    """Check a phantom config on the CPU, before anything touches the GPU.

    Raises:
        ValueError: naming the object index and key of the first problem found.
    """
    _check_material(cfg.get("background_material", "water"), "background_material")
    if "mesh_dir" in cfg and not isinstance(cfg["mesh_dir"], str):
        raise ValueError(f"'mesh_dir' must be a string path, got {cfg['mesh_dir']!r}")

    objects = cfg.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError(
            "'objects' must be a non-empty list; the simulator needs at least one object"
        )
    for i, obj in enumerate(objects):
        where = f"objects[{i}]"
        if not isinstance(obj, dict):
            raise ValueError(f"{where}: expected a JSON object, got {obj!r}")
        if "type" not in obj:
            raise ValueError(f"{where}: missing key 'type'")
        obj_type = obj["type"]
        if obj_type not in OBJECT_TYPES:
            raise ValueError(
                f"{where}: unknown type {obj_type!r}; supported types are 'mesh' and 'box'"
            )
        for key in REQUIRED_OBJECT_KEYS[obj_type]:
            if key not in obj:
                raise ValueError(f"{where}: missing key {key!r}")
        _check_material(obj["material"], where)
        if obj_type == "mesh":
            if not isinstance(obj["file"], str) or not obj["file"]:
                raise ValueError(f"{where}: 'file' must be a non-empty string")
        else:
            _check_vec3(obj["center"], where, "center")
            _check_vec3(obj["size"], where, "size")
            if not all(x > 0 for x in obj["size"]):
                raise ValueError(f"{where}: 'size' must be > 0 in every axis, got {obj['size']}")

    pose = cfg.get("initial_pose")
    if not isinstance(pose, dict):
        raise ValueError("'initial_pose' must be an object with 'position' and 'rotation_deg'")
    for key in ("position", "rotation_deg"):
        if key not in pose:
            raise ValueError(f"initial_pose: missing key {key!r}")
        _check_vec3(pose[key], "initial_pose", key)


def resolve_mesh_dir(cfg, default_mesh_dir):
    """Return the directory that relative mesh ``file`` entries are joined to.

    A top-level ``mesh_dir`` resolves against the phantom JSON's directory; without one,
    ``default_mesh_dir`` (the server passes ``$ULTRASOUND_MESH_DIR`` or ``mesh``) is used.
    """
    if "mesh_dir" in cfg:
        return os.path.join(cfg.get(CONFIG_DIR_KEY, "."), cfg["mesh_dir"])
    return default_mesh_dir


def mesh_file_path(obj, mesh_dir):
    """Return the path of a mesh object's file: absolute as is, relative under mesh_dir."""
    return os.path.join(mesh_dir, obj["file"])


def build_world(cfg, materials, rs, default_mesh_dir):
    """Validate a phantom config and return an ``rs.World`` with its objects added."""
    validate_phantom(cfg)
    mesh_dir = resolve_mesh_dir(cfg, default_mesh_dir)
    world = rs.World(cfg.get("background_material", "water"))
    for i, obj in enumerate(cfg["objects"]):
        idx = resolve_material(materials, obj["material"], f"objects[{i}]")
        if obj["type"] == "mesh":
            world.add(rs.Mesh(mesh_file_path(obj, mesh_dir), idx))
        else:
            vertices, indices, normals = box_geometry(obj["center"], obj["size"])
            world.add(rs.Mesh(vertices, indices, normals, idx))
    return world


def initial_pose(cfg, rs):
    """Return a new ``rs.Pose`` for the phantom's ``initial_pose``.

    Each angle is converted in float64 and cast to float32 once, as the server did with
    literal angles, so the pose is bitwise the same.
    """
    pose = cfg["initial_pose"]
    return rs.Pose(
        np.array(pose["position"], dtype=np.float32),
        np.array([np.deg2rad(r) for r in pose["rotation_deg"]], dtype=np.float32),
    )


def validate_probes(probe_cfg):
    """Check a probe config on the CPU, before any probe is constructed.

    Keyword arguments outside ``PROBE_COUNT_KWARGS`` and ``PROBE_POSITIVE_KWARGS`` are left
    to the constructor, which rejects names it does not take.

    Raises:
        ValueError: naming the probe and key of the first problem found.
    """
    items = probe_items(probe_cfg)
    if not items:
        raise ValueError("probe config defines no probes")
    for key, entry in items:
        if not isinstance(entry, dict) or "class" not in entry:
            raise ValueError(f"probe {key!r}: missing key 'class'")
        cls = entry["class"]
        if cls not in PROBE_CLASSES:
            raise ValueError(
                f"probe {key!r}: unknown class {cls!r}; supported classes are "
                + ", ".join(PROBE_CLASSES)
            )
        kwargs = entry.get("kwargs", {})
        if not isinstance(kwargs, dict):
            raise ValueError(f"probe {key!r}: 'kwargs' must be an object")
        for name, value in kwargs.items():
            is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if name in PROBE_COUNT_KWARGS:
                if not (is_number and isinstance(value, int) and value > 0):
                    raise ValueError(
                        f"probe {key!r}: {name!r} must be a positive integer, got {value!r}"
                    )
            elif name in PROBE_POSITIVE_KWARGS:
                if not (is_number and math.isfinite(value) and value > 0):
                    raise ValueError(
                        f"probe {key!r}: {name!r} must be a finite number > 0, got {value!r}"
                    )


def build_probes(probe_cfg, phantom_cfg, rs):
    """Validate a probe config and return ``{name: probe}`` in file order.

    Each probe sits at its own copy of the phantom's initial pose.
    """
    validate_probes(probe_cfg)
    probes = {}
    for key, entry in probe_items(probe_cfg):
        cls = entry["class"]
        kwargs = entry.get("kwargs", {})
        try:
            probes[key] = getattr(rs, cls)(initial_pose(phantom_cfg, rs), **kwargs)
        except TypeError as err:
            raise ValueError(f"probe {key!r}: {err}") from None
    return probes


def build_sim_params(rs):
    """Return ``rs.SimParams()`` with the server's defaults applied."""
    sim_params = rs.SimParams()
    for name, value in DEFAULT_SIM_PARAMS.items():
        setattr(sim_params, name, value)
    return sim_params


def lateral_half_fov(probe_entry, depth):
    """Return the half-width of a probe's image at ``depth`` mm below its face.

    Linear arrays image their own width. Phased arrays fan out from the face centre.
    Curvilinear rays leave the face along radii of a circle whose centre lies ``radius``
    behind the face (``generate_curvilinear_probe_ray_local`` in ``optix_trace.cu``).
    """
    cls = probe_entry["class"]
    kwargs = probe_entry.get("kwargs", {})
    if cls == "LinearArrayProbe":
        return kwargs["width"] / 2.0
    half_sector = math.radians(kwargs["sector_angle"] / 2.0)
    if cls == "PhasedArrayProbe":
        return depth * math.tan(half_sector)
    if cls == "CurvilinearProbe":
        return (kwargs["radius"] + depth) * math.tan(half_sector)
    raise ValueError(f"unknown probe class {cls!r}")


def max_ray_reach(probe_cfg, t_far):
    """Return a bound on how far from the probe position any ray point can be.

    A ray starts at most ``radius`` (curvilinear) or ``width / 2`` (linear, phased)
    laterally and ``elevational_height / 2`` in elevation from the probe position, and
    travels at most ``t_far``.
    """
    offsets = []
    for _, entry in probe_items(probe_cfg):
        kwargs = entry.get("kwargs", {})
        if entry["class"] == "CurvilinearProbe":
            lateral = kwargs["radius"]
        else:
            lateral = kwargs["width"] / 2.0
        offsets.append(math.hypot(lateral, kwargs.get("elevational_height", 0.0) / 2.0))
    return t_far + max(offsets)
