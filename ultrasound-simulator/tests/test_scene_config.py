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

"""Tests for the phantom and probe configs of ``examples/server.py``.

The CPU tests need only numpy. The GPU tests build the scenes with the CUDA extension and
drive the Flask app through its test client.
"""

import copy
import gc
import io
import itertools
import json
import os
import re
import runpy
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
CONFIG_DIR = EXAMPLES_DIR / "configs"
ABDOMEN_JSON = CONFIG_DIR / "phantoms" / "abdomen.json"
MULTI_CUBE_JSON = CONFIG_DIR / "phantoms" / "multi_cube.json"
PROBES_JSON = CONFIG_DIR / "probes.json"

sys.path.insert(0, str(EXAMPLES_DIR))
import scene_config  # noqa: E402

# The abdomen scene examples/server.py built before its phantom moved to JSON, in order.
GOLDEN_ABDOMEN_OBJECTS = [
    ("Tumor1.obj", "fat"),
    ("Tumor2.obj", "water"),
    ("Liver.obj", "liver"),
    ("Skin.obj", "fat"),
    ("Bone.obj", "bone"),
    ("Vessels.obj", "water"),
    ("Gallbladder.obj", "water"),
    ("Spleen.obj", "liver"),
    ("Heart.obj", "liver"),
    ("Stomach.obj", "water"),
    ("Pancreas.obj", "liver"),
    ("Small_bowel.obj", "water"),
    ("Colon.obj", "water"),
]

# The probe keyword arguments examples/server.py used before they moved to JSON.
GOLDEN_PROBES = {
    "curvilinear": (
        "CurvilinearProbe",
        dict(
            num_elements_x=256,
            sector_angle=73.0,
            radius=45.0,
            frequency=5.0,
            elevational_height=7.0,
            num_el_samples=10,
        ),
    ),
    "linear": (
        "LinearArrayProbe",
        dict(num_elements_x=256, width=50.0, frequency=7.5, elevational_height=5.0, num_el_samples=10),
    ),
    "phased": (
        "PhasedArrayProbe",
        dict(
            num_elements_x=128,
            width=20.0,
            sector_angle=90.0,
            frequency=3.5,
            elevational_height=5.0,
            num_el_samples=10,
        ),
    ),
}

T_FAR = scene_config.DEFAULT_SIM_PARAMS["t_far"]


class FakePose:
    def __init__(self, position, rotation):
        self.position = position
        self.rotation = rotation


class FakeMaterials:
    def get_index(self, name):
        if name not in scene_config.BUILTIN_MATERIALS:
            raise RuntimeError("Material not found")
        return scene_config.BUILTIN_MATERIALS.index(name)


class FakeRs:
    """Stands in for ultrasound_simulator.cuda and records what the config builds."""

    Pose = FakePose

    def __init__(self):
        self.meshes = []
        self.worlds = []
        self.probes = []
        rs = self

        class World:
            def __init__(self, background_material):
                self.background_material = background_material
                self.objects = []
                rs.worlds.append(self)

            def add(self, obj):
                self.objects.append(obj)

        def mesh(*args):
            rs.meshes.append(args)
            return args

        allowed_kwargs = {cls: set(kwargs) for cls, kwargs in GOLDEN_PROBES.values()}

        def probe_class(name):
            def make(pose, **kwargs):
                unknown = set(kwargs) - allowed_kwargs[name]
                if unknown:
                    raise TypeError(f"__init__(): incompatible constructor arguments: {sorted(unknown)}")
                rs.probes.append(name)
                return (name, pose, kwargs)

            return make

        self.World = World
        self.Mesh = mesh
        for cls in scene_config.PROBE_CLASSES:
            setattr(self, cls, probe_class(cls))


def load(path):
    return scene_config.load_json(path)


def boxes(cfg):
    """Return (center, size) float arrays of the box objects in a phantom config."""
    return [
        (np.asarray(obj["center"], dtype=float), np.asarray(obj["size"], dtype=float), obj["material"])
        for obj in cfg["objects"]
        if obj["type"] == "box"
    ]


# --------------------------------------------------------------------------------------
# box_geometry
# --------------------------------------------------------------------------------------


def test_box_geometry_has_flat_outward_faces_wound_counter_clockwise():
    center = np.array([3.0, -2.0, -40.0])
    size = np.array([10.0, 6.0, 8.0])
    vertices, indices, normals = scene_config.box_geometry(center, size)

    assert vertices.shape == (24, 3) and vertices.dtype == np.float32
    assert indices.shape == (12, 3) and indices.dtype == np.uint32
    assert normals.shape == (24, 3) and normals.dtype == np.float32
    np.testing.assert_array_equal(vertices.min(axis=0), center - size / 2)
    np.testing.assert_array_equal(vertices.max(axis=0), center + size / 2)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
    assert np.all(np.count_nonzero(normals, axis=1) == 1), "normals must be axis-aligned"
    assert sorted(set(indices.ravel().tolist())) == list(range(24))

    for tri in indices:
        a, b, c = vertices[tri].astype(np.float64)
        winding = np.cross(b - a, c - a)
        for n in normals[tri]:
            assert np.dot(winding, n) > 0, "triangle must wind counter-clockwise seen from outside"
        np.testing.assert_array_equal(normals[tri[0]], normals[tri[1]])
        np.testing.assert_array_equal(normals[tri[0]], normals[tri[2]])
        assert np.dot((a + b + c) / 3 - center, normals[tri[0]]) > 0, "normal must point outward"


@pytest.mark.parametrize("size", [[0, 1, 1], [1, -1, 1], [1, 1, 0.0]])
def test_box_geometry_rejects_non_positive_sizes(size):
    with pytest.raises(ValueError, match="size must be > 0"):
        scene_config.box_geometry([0, 0, 0], size)


# --------------------------------------------------------------------------------------
# Shipped configs
# --------------------------------------------------------------------------------------


def test_abdomen_config_is_the_scene_server_py_built_before():
    cfg = load(ABDOMEN_JSON)
    scene_config.validate_phantom(cfg)

    assert cfg.get("background_material", "water") == "water"
    assert "mesh_dir" not in cfg
    assert [(obj["type"], obj["file"], obj["material"]) for obj in cfg["objects"]] == [
        ("mesh", file, material) for file, material in GOLDEN_ABDOMEN_OBJECTS
    ]
    assert cfg["initial_pose"] == {"position": [-14, -122, 72], "rotation_deg": [-90, 180, 0]}


def test_abdomen_world_adds_the_meshes_in_order_with_their_material_indices(monkeypatch):
    monkeypatch.delenv("ULTRASOUND_MESH_DIR", raising=False)
    rs = FakeRs()
    world = scene_config.build_world(load(ABDOMEN_JSON), FakeMaterials(), rs, "mesh")

    assert world.background_material == "water"
    assert world.objects == [
        (os.path.join("mesh", file), scene_config.BUILTIN_MATERIALS.index(material))
        for file, material in GOLDEN_ABDOMEN_OBJECTS
    ]


def test_probe_config_is_the_probes_server_py_built_before():
    with open(PROBES_JSON, encoding="utf-8") as f:
        raw = json.load(f)
    assert list(raw) == ["curvilinear", "linear", "phased"]
    for key, (cls, kwargs) in GOLDEN_PROBES.items():
        assert raw[key]["class"] == cls
        assert raw[key]["kwargs"] == kwargs
        assert [type(v) for v in raw[key]["kwargs"].values()] == [type(v) for v in kwargs.values()]

    cfg = load(PROBES_JSON)
    assert [key for key, _ in scene_config.probe_items(cfg)] == ["curvilinear", "linear", "phased"]


def test_probe_items_keeps_probes_whose_names_start_with_an_underscore():
    cfg = {"_test": {"class": "CurvilinearProbe"}, scene_config.CONFIG_DIR_KEY: "/x"}
    assert [key for key, _ in scene_config.probe_items(cfg)] == ["_test"]


def test_build_probes_keeps_file_order_and_gives_each_probe_its_own_pose():
    rs = FakeRs()
    probes = scene_config.build_probes(load(PROBES_JSON), load(ABDOMEN_JSON), rs)

    assert list(probes) == ["curvilinear", "linear", "phased"]
    for key, (cls, kwargs) in GOLDEN_PROBES.items():
        assert probes[key][0] == cls
        assert probes[key][2] == kwargs
    poses = [probe[1] for probe in probes.values()]
    assert len({id(pose) for pose in poses}) == 3


def test_initial_pose_matches_the_literal_pose_bit_for_bit():
    pose = scene_config.initial_pose(load(ABDOMEN_JSON), FakeRs())

    expected_position = np.array([-14, -122, 72], dtype=np.float32)
    expected_rotation = np.array([np.deg2rad(-90), np.deg2rad(180), np.deg2rad(0)], dtype=np.float32)
    assert pose.position.dtype == np.float32 and pose.rotation.dtype == np.float32
    assert pose.position.tobytes() == expected_position.tobytes()
    assert pose.rotation.tobytes() == expected_rotation.tobytes()


def test_sim_params_defaults_are_the_server_defaults():
    class Params:
        pass

    class Rs:
        SimParams = Params

    params = scene_config.build_sim_params(Rs)
    assert vars(params) == dict(
        conv_psf=True, buffer_size=4096, t_far=180.0, enable_cuda_timing=True, median_clip_filter=False
    )


# --------------------------------------------------------------------------------------
# multi_cube.json layout
# --------------------------------------------------------------------------------------


def test_multi_cube_is_one_liver_cube_holding_four_tissue_cubes():
    cfg = load(MULTI_CUBE_JSON)
    scene_config.validate_phantom(cfg)
    assert cfg["background_material"] == "water"
    assert all(obj["type"] == "box" for obj in cfg["objects"])
    (outer_center, outer_size, outer_material), *inner = boxes(cfg)

    assert outer_material == "liver"
    assert np.all(outer_size == outer_size[0]), "the outer box must be a cube"
    assert sorted(material for _, _, material in inner) == ["bone", "fat", "muscle", "water"]
    assert cfg["initial_pose"] == {"position": [0, 0, 0], "rotation_deg": [0, 180, 0]}


def test_multi_cube_inner_cubes_sit_inside_the_outer_cube_with_a_margin():
    (outer_center, outer_size, _), *inner = boxes(load(MULTI_CUBE_JSON))
    outer_lo, outer_hi = outer_center - outer_size / 2, outer_center + outer_size / 2
    for center, size, material in inner:
        lo, hi = center - size / 2, center + size / 2
        assert np.all(lo - outer_lo >= 1.0), material
        assert np.all(outer_hi - hi >= 1.0), material


def test_multi_cube_inner_cubes_are_disjoint_with_a_gap():
    _, *inner = boxes(load(MULTI_CUBE_JSON))
    for (c1, s1, m1), (c2, s2, m2) in itertools.combinations(inner, 2):
        # Separated by at least 1 mm along at least one axis.
        gap = np.abs(c1 - c2) - (s1 + s2) / 2
        assert gap.max() >= 1.0, f"{m1} and {m2} overlap or touch"


def test_multi_cube_inner_cubes_lie_in_every_probe_field_of_view():
    cfg = load(MULTI_CUBE_JSON)
    probe_position = np.asarray(cfg["initial_pose"]["position"], dtype=float)
    _, *inner = boxes(cfg)
    for center, size, material in inner:
        top_depth = probe_position[2] - (center[2] + size[2] / 2)
        assert top_depth > 0, material
        x_extent = abs(center[0] - probe_position[0]) + size[0] / 2
        for key, entry in scene_config.probe_items(load(PROBES_JSON)):
            assert x_extent <= scene_config.lateral_half_fov(entry, top_depth), (material, key)


def test_multi_cube_outer_cube_holds_every_ray_below_its_top_face():
    """Rays must not leave the outer cube through a side or the bottom within t_far.

    A ray that crossed an inner cube and then left the outer cube would continue in the
    inner cube's material, because the simulator tracks one level of nesting.
    """
    cfg = load(MULTI_CUBE_JSON)
    probe_position = np.asarray(cfg["initial_pose"]["position"], dtype=float)
    (outer_center, outer_size, _), *_ = boxes(cfg)
    reach = scene_config.max_ray_reach(load(PROBES_JSON), T_FAR)
    assert reach >= T_FAR + 45.0

    outer_lo, outer_hi = outer_center - outer_size / 2, outer_center + outer_size / 2
    assert outer_hi[2] < probe_position[2], "the probe must sit above the outer cube"
    for axis in (0, 1):
        assert probe_position[axis] - outer_lo[axis] > reach
        assert outer_hi[axis] - probe_position[axis] > reach
    assert probe_position[2] - outer_lo[2] > reach


def test_lateral_half_fov_follows_each_probe_geometry():
    probes = dict(scene_config.probe_items(load(PROBES_JSON)))
    assert scene_config.lateral_half_fov(probes["linear"], 30.0) == pytest.approx(25.0)
    assert scene_config.lateral_half_fov(probes["phased"], 30.0) == pytest.approx(30.0)
    assert scene_config.lateral_half_fov(probes["curvilinear"], 30.0) == pytest.approx(
        75.0 * np.tan(np.deg2rad(36.5))
    )


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


def multi_cube():
    return copy.deepcopy(load(MULTI_CUBE_JSON))


def with_change(change):
    cfg = multi_cube()
    change(cfg)
    return cfg


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c["objects"][2].update(material="kidney"), r"objects\[2\]: unknown material 'kidney'"),
        (lambda c: c.update(background_material="air"), r"background_material: unknown material 'air'"),
        (lambda c: c["objects"][1].update(type="sphere"), r"objects\[1\]: unknown type 'sphere'"),
        (lambda c: c["objects"][1].update(type="cylinder"), r"objects\[1\]: unknown type 'cylinder'"),
        (lambda c: c["objects"][2].pop("size"), r"objects\[2\]: missing key 'size'"),
        (lambda c: c["objects"][0].pop("material"), r"objects\[0\]: missing key 'material'"),
        (lambda c: c["objects"][3].pop("type"), r"objects\[3\]: missing key 'type'"),
        (lambda c: c["objects"][0].update(type="mesh"), r"objects\[0\]: missing key 'file'"),
        (lambda c: c["objects"][1].update(size=[10, 0, 10]), r"objects\[1\]: 'size' must be > 0"),
        (lambda c: c["objects"][1].update(center=[1, 2]), r"objects\[1\]: 'center' must be a list of 3"),
        (lambda c: c.update(objects=[]), "'objects' must be a non-empty list"),
        (lambda c: c.pop("objects"), "'objects' must be a non-empty list"),
        (lambda c: c["initial_pose"].pop("rotation_deg"), "initial_pose: missing key 'rotation_deg'"),
        (lambda c: c["initial_pose"].update(position=[0, 0]), "initial_pose: 'position' must be a list of 3"),
        (lambda c: c["objects"][1].update(size=[float("inf"), 1, 1]), r"objects\[1\]: 'size' must be a list of 3 finite"),
        (lambda c: c["objects"][1].update(center=[float("nan"), 0, 0]), r"objects\[1\]: 'center' must be a list of 3 finite"),
        (lambda c: c.update(mesh_dir=5), "'mesh_dir' must be a string path"),
    ],
)
def test_validate_phantom_names_the_object_and_key(change, message):
    with pytest.raises(ValueError, match=message):
        scene_config.validate_phantom(with_change(change))


def test_build_world_validates_before_creating_anything():
    rs = FakeRs()
    cfg = with_change(lambda c: c["objects"][4].update(material="titanium"))
    with pytest.raises(ValueError, match=r"objects\[4\]: unknown material 'titanium'"):
        scene_config.build_world(cfg, FakeMaterials(), rs, "mesh")
    assert rs.worlds == [] and rs.meshes == []


def test_resolve_material_turns_the_native_lookup_error_into_a_value_error():
    with pytest.raises(ValueError, match=r"objects\[7\]: unknown material 'kidney'; built-in materials are"):
        scene_config.resolve_material(FakeMaterials(), "kidney", "objects[7]")


def test_build_probes_rejects_classes_outside_the_allow_list():
    probe_cfg = load(PROBES_JSON)
    probe_cfg["linear"]["class"] = "RaytracingUltrasoundSimulator"
    with pytest.raises(ValueError, match="probe 'linear': unknown class 'RaytracingUltrasoundSimulator'"):
        scene_config.build_probes(probe_cfg, multi_cube(), FakeRs())


def test_build_probes_reports_a_bad_keyword_as_a_value_error():
    probe_cfg = load(PROBES_JSON)
    probe_cfg["phased"]["kwargs"]["focal_depth"] = 40.0
    with pytest.raises(ValueError, match="probe 'phased': .*incompatible constructor arguments"):
        scene_config.build_probes(probe_cfg, multi_cube(), FakeRs())


def test_build_probes_rejects_an_empty_probe_config(tmp_path):
    path = tmp_path / "probes.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="defines no probes"):
        scene_config.build_probes(load(path), multi_cube(), FakeRs())


def test_validate_probes_accepts_the_shipped_probes():
    scene_config.validate_probes(load(PROBES_JSON))


@pytest.mark.parametrize(
    ("probe", "key", "value"),
    [
        ("curvilinear", "frequency", 0),
        ("linear", "frequency", -7.5),
        ("phased", "frequency", float("nan")),
        ("curvilinear", "radius", float("inf")),
        ("curvilinear", "sector_angle", 0.0),
        ("phased", "sector_angle", -90.0),
        ("linear", "width", 0.0),
        ("phased", "width", float("-inf")),
        ("curvilinear", "elevational_height", 0),
        ("linear", "f_num", 0.0),
        ("phased", "speed_of_sound", 0),
        ("curvilinear", "pulse_duration", -2.0),
        ("linear", "frequency", "7.5"),
        ("phased", "frequency", None),
        ("curvilinear", "frequency", True),
    ],
)
def test_validate_probes_rejects_acoustic_values_that_are_not_finite_and_positive(probe, key, value):
    probe_cfg = load(PROBES_JSON)
    probe_cfg[probe]["kwargs"][key] = value
    with pytest.raises(ValueError, match=rf"probe '{probe}': '{key}' must be a finite number > 0, got "):
        scene_config.validate_probes(probe_cfg)


@pytest.mark.parametrize("value", [0, -1, 2.0, 256.5, True, "256", None])
@pytest.mark.parametrize("key", ["num_elements_x", "num_el_samples"])
def test_validate_probes_rejects_counts_that_are_not_positive_integers(key, value):
    probe_cfg = load(PROBES_JSON)
    probe_cfg["linear"]["kwargs"][key] = value
    with pytest.raises(ValueError, match=rf"probe 'linear': '{key}' must be a positive integer, got "):
        scene_config.validate_probes(probe_cfg)


def test_validate_probes_rejects_non_finite_json_literals(tmp_path):
    # json.load accepts NaN and Infinity, which are not standard JSON.
    path = tmp_path / "probes.json"
    path.write_text('{"wide": {"class": "LinearArrayProbe", "kwargs": {"width": Infinity}}}')
    with pytest.raises(ValueError, match="probe 'wide': 'width' must be a finite number > 0, got inf"):
        scene_config.validate_probes(load(path))


def test_build_probes_validates_every_probe_before_constructing_any():
    rs = FakeRs()
    probe_cfg = load(PROBES_JSON)
    probe_cfg["phased"]["kwargs"]["frequency"] = 0
    with pytest.raises(ValueError, match="probe 'phased': 'frequency' must be a finite number > 0"):
        scene_config.build_probes(probe_cfg, multi_cube(), rs)
    assert rs.probes == []


# --------------------------------------------------------------------------------------
# Mesh paths
# --------------------------------------------------------------------------------------


def write_phantom(path, **top_level):
    cfg = {
        "objects": [{"type": "mesh", "file": "Organ.obj", "material": "liver"}],
        "initial_pose": {"position": [0, 0, 0], "rotation_deg": [0, 180, 0]},
        **top_level,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg))
    return path


def test_mesh_dir_in_the_phantom_resolves_against_the_json_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ULTRASOUND_MESH_DIR", "/elsewhere")
    cfg = load(write_phantom(tmp_path / "phantoms" / "p.json", mesh_dir="../meshes"))

    mesh_dir = scene_config.resolve_mesh_dir(cfg, os.environ["ULTRASOUND_MESH_DIR"])
    assert os.path.normpath(mesh_dir) == str(tmp_path / "meshes")

    rs = FakeRs()
    scene_config.build_world(cfg, FakeMaterials(), rs, "/elsewhere")
    assert os.path.normpath(rs.meshes[0][0]) == str(tmp_path / "meshes" / "Organ.obj")


def test_without_mesh_dir_the_default_mesh_dir_is_used(tmp_path, monkeypatch):
    cfg = load(write_phantom(tmp_path / "p.json"))
    monkeypatch.setenv("ULTRASOUND_MESH_DIR", "/data/organs")
    assert scene_config.resolve_mesh_dir(cfg, os.environ.get("ULTRASOUND_MESH_DIR", "mesh")) == "/data/organs"
    monkeypatch.delenv("ULTRASOUND_MESH_DIR")
    assert scene_config.resolve_mesh_dir(cfg, os.environ.get("ULTRASOUND_MESH_DIR", "mesh")) == "mesh"


def test_an_absolute_mesh_file_is_used_unchanged(tmp_path):
    cfg = load(write_phantom(tmp_path / "p.json", mesh_dir="meshes"))
    cfg["objects"][0]["file"] = "/abs/Organ.obj"
    rs = FakeRs()
    scene_config.build_world(cfg, FakeMaterials(), rs, "mesh")
    assert rs.meshes[0][0] == "/abs/Organ.obj"


# --------------------------------------------------------------------------------------
# Server routes and page, on the CPU
# --------------------------------------------------------------------------------------


class FakeProbe:
    def __init__(self, pose, **kwargs):
        self.pose = pose
        self.kwargs = kwargs

    def get_pose(self):
        return self.pose

    def set_pose(self, pose):
        self.pose = pose


@pytest.fixture
def cpu_create_app(monkeypatch):
    """Return examples/server.py's create_app, run against a stand-in CUDA module."""
    pytest.importorskip("flask")
    pytest.importorskip("flask_cors")
    pytest.importorskip("PIL")
    cuda = ModuleType("ultrasound_simulator.cuda")
    fake = FakeRs()
    cuda.Pose, cuda.World, cuda.Mesh = fake.Pose, fake.World, fake.Mesh
    cuda.Materials = FakeMaterials
    cuda.RaytracingUltrasoundSimulator = lambda world, materials: object()
    cuda.SimParams = type("SimParams", (), {})
    for cls in scene_config.PROBE_CLASSES:
        setattr(cuda, cls, type(cls, (FakeProbe,), {}))
    package = ModuleType("ultrasound_simulator")
    package.__path__ = []
    package.cuda = cuda
    monkeypatch.setitem(sys.modules, "ultrasound_simulator", package)
    monkeypatch.setitem(sys.modules, "ultrasound_simulator.cuda", cuda)
    return runpy.run_path(str(EXAMPLES_DIR / "server.py"), run_name="server_on_cpu")["create_app"]


def test_server_sends_each_probe_class_with_its_name(cpu_create_app):
    probe_cfg = {
        "abdominal": {"class": "CurvilinearProbe", "kwargs": {"frequency": 3.5}},
        "linear": {"class": "PhasedArrayProbe"},
    }
    client = cpu_create_app(load(MULTI_CUBE_JSON), probe_cfg).test_client()

    assert client.get("/get_probe_types").get_json() == ["abdominal", "linear"]
    pose = client.get("/get_initial_pose").get_json()
    assert (pose["probe_type"], pose["probe_class"]) == ("abdominal", "CurvilinearProbe")

    response = client.post("/set_probe_type", json={"probe_type": "linear"})
    assert response.get_json() == {"status": "success", "probe_type": "linear", "probe_class": "PhasedArrayProbe"}
    pose = client.get("/get_initial_pose").get_json()
    assert (pose["probe_type"], pose["probe_class"]) == ("linear", "PhasedArrayProbe")


def test_server_rejects_a_bad_probe_value_before_building_the_scene(cpu_create_app, monkeypatch):
    built = []
    monkeypatch.setattr(scene_config, "build_world", lambda *args: built.append(args))
    probe_cfg = load(PROBES_JSON)
    probe_cfg["curvilinear"]["kwargs"]["num_el_samples"] = 0
    with pytest.raises(ValueError, match="probe 'curvilinear': 'num_el_samples' must be a positive integer"):
        cpu_create_app(load(MULTI_CUBE_JSON), probe_cfg)
    assert built == []


def test_page_describes_every_probe_class_and_picks_the_description_by_class():
    page = (EXAMPLES_DIR / "templates" / "index.html").read_text(encoding="utf-8")
    descriptions = re.search(r"const probeInfo = \{(.*?)\};", page, re.S).group(1)
    assert re.findall(r'"(\w+)":', descriptions) == list(scene_config.PROBE_CLASSES)
    assert "probeInfo[currentProbeClass]" in page
    assert "probeInfo[currentProbeType]" not in page


# --------------------------------------------------------------------------------------
# GPU: scenes, server and lifetime
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rs():
    return pytest.importorskip("ultrasound_simulator.cuda")


@pytest.fixture(scope="module")
def server(rs):
    pytest.importorskip("flask")
    pytest.importorskip("flask_cors")
    pytest.importorskip("PIL")
    import server as server_module

    return server_module


def db_change_fractions(image, baseline, threshold_db=10.0):
    """Return the fractions of pixels at least threshold_db brighter and darker than baseline.

    Both images are clipped to the displayed -60..0 dB range first.
    """
    change = np.clip(image, -60.0, 0.0) - np.clip(baseline, -60.0, 0.0)
    return float(np.mean(change >= threshold_db)), float(np.mean(change <= -threshold_db))


@pytest.mark.gpu
def test_multi_cube_images_show_the_inner_cubes_for_every_probe(rs):
    """The inner cubes add bright boundaries and dark (anechoic or shadowed) regions.

    The baseline holds only the outer liver cube: a world needs at least one object. The
    simulation is deterministic, so every difference comes from the inner cubes.
    """
    probe_cfg = load(PROBES_JSON)
    cfg = load(MULTI_CUBE_JSON)
    baseline_cfg = copy.deepcopy(cfg)
    baseline_cfg["objects"] = baseline_cfg["objects"][:1]

    images = {}
    for name, phantom in (("multi_cube", cfg), ("outer_only", baseline_cfg)):
        materials = rs.Materials()
        world = scene_config.build_world(phantom, materials, rs, "mesh")
        simulator = rs.RaytracingUltrasoundSimulator(world, materials)
        sim_params = scene_config.build_sim_params(rs)
        for key, probe in scene_config.build_probes(probe_cfg, phantom, rs).items():
            image = simulator.simulate(probe, sim_params).copy()
            width, height = sim_params.b_mode_size
            assert image.shape == (height, width)
            assert np.all(np.isfinite(image))
            images[name, key] = image
        del simulator, world, materials

    for key in ("curvilinear", "linear", "phased"):
        brighter, darker = db_change_fractions(images["multi_cube", key], images["outer_only", key])
        print(f"{key}: {brighter:.4f} of pixels >= 10 dB brighter, {darker:.4f} >= 10 dB darker")
        assert brighter >= 0.001, (key, brighter)
        assert darker >= 0.001, (key, darker)


def render_multi_cube(rs, probes):
    """Render the probes in order on one new simulator and return every image.

    ``probes`` may be a generator that changes a probe between two frames.
    """
    materials = rs.Materials()
    world = scene_config.build_world(load(MULTI_CUBE_JSON), materials, rs, "mesh")
    simulator = rs.RaytracingUltrasoundSimulator(world, materials)
    sim_params = scene_config.build_sim_params(rs)
    sim_params.enable_cuda_timing = False
    # The filters under test are the PSFs, so the convolution must run.
    assert sim_params.conv_psf
    images = [simulator.simulate(probe, sim_params).copy() for probe in probes]
    del simulator, world, materials
    assert all(np.all(np.isfinite(image)) for image in images)
    return images


def shipped_probe(rs, name):
    return scene_config.build_probes(load(PROBES_JSON), load(MULTI_CUBE_JSON), rs)[name]


def linear_probe(rs, **overrides):
    """Return the shipped linear probe with some keyword arguments replaced."""
    probe_cfg = {"linear": copy.deepcopy(load(PROBES_JSON)["linear"])}
    probe_cfg["linear"]["kwargs"].update(overrides)
    return scene_config.build_probes(probe_cfg, load(MULTI_CUBE_JSON), rs)["linear"]


def assert_last_image_matches_a_new_simulator(rs, probes, expected_probe):
    """The last of ``probes`` must render as ``expected_probe`` does on its own simulator."""
    switched = render_multi_cube(rs, probes)[-1]
    fresh = render_multi_cube(rs, [expected_probe])[0]
    print(f"{100 * np.mean(switched != fresh):.3f} % of pixels differ from a new simulator")
    np.testing.assert_array_equal(switched, fresh)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("before", "after"), list(itertools.permutations(("curvilinear", "linear", "phased"), 2))
)
def test_switching_between_shipped_probes_matches_a_new_simulator(rs, before, after):
    probes = [shipped_probe(rs, before), shipped_probe(rs, after)]
    assert_last_image_matches_a_new_simulator(rs, probes, shipped_probe(rs, after))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([{}, {}], id="unchanged"),
        pytest.param([{"f_num": 0.5}, {"f_num": 4.0}], id="f_num"),
        pytest.param([{}, {"speed_of_sound": 1.40}], id="speed_of_sound"),
        pytest.param([{}, {"frequency": 3.5}], id="frequency"),
        pytest.param([{}, {"elevational_height": 7.0}], id="elevational_height"),
        pytest.param([{}, {"num_el_samples": 5}], id="num_el_samples"),
        # Of the filter inputs, only the element spacing changes.
        pytest.param([{}, {"width": 25.0}], id="width"),
        # Same wavelength, so no filter changes, but the attenuation does.
        pytest.param(
            [
                {"frequency": 7.5, "speed_of_sound": 1.5},
                {"frequency": 7.0, "speed_of_sound": 1.4},
            ],
            id="frequency_at_the_same_wavelength",
        ),
        # The frequency changes while the elevational filter is not in use.
        pytest.param(
            [{}, {"num_el_samples": 1, "frequency": 3.5}, {"frequency": 3.5}],
            id="frequency_while_one_elevational_sample",
        ),
        pytest.param(
            [
                {},
                {"num_el_samples": 1, "elevational_height": 7.0},
                {"elevational_height": 7.0},
            ],
            id="elevational_height_while_one_elevational_sample",
        ),
    ],
)
def test_changing_a_probe_parameter_matches_a_new_simulator(rs, steps):
    probes = [linear_probe(rs, **overrides) for overrides in steps]
    assert_last_image_matches_a_new_simulator(rs, probes, linear_probe(rs, **steps[-1]))


@pytest.mark.gpu
@pytest.mark.parametrize(("parameter", "value"), [("speed_of_sound", 1.40), ("frequency", 3.5)])
def test_probe_setter_between_frames_matches_a_new_simulator(rs, parameter, value):
    def one_probe_changed_between_frames():
        probe = linear_probe(rs)
        yield probe
        getattr(probe, f"set_{parameter}")(value)
        yield probe

    assert_last_image_matches_a_new_simulator(
        rs, one_probe_changed_between_frames(), linear_probe(rs, **{parameter: value})
    )


@pytest.mark.gpu
def test_switching_to_a_radial_probe_and_back_matches_new_simulators(rs):
    """A radial probe has no element spacing, so its lateral filter is a one-tap impulse."""
    linear = linear_probe(rs)
    radial = rs.RadialProbe(linear.get_pose(), frequency=7.5)
    assert_last_image_matches_a_new_simulator(rs, [linear, radial], radial)
    assert_last_image_matches_a_new_simulator(rs, [linear, radial, linear], linear)


def elevational_plane_weights(height, num_planes, sigma=2.0):
    """Return the weight of each plane in the image, from the geometry alone.

    The planes are ``height / num_planes`` mm apart. They are blurred with a normalized Gaussian
    (``sigma`` in mm, cut at 5 sigma or a little more) and then averaged.
    """
    spacing = height / num_planes
    radius = 5 * int(np.ceil(sigma / spacing))
    gaussian = np.exp(-0.5 * (np.arange(-radius, radius + 1) * spacing / sigma) ** 2)
    gaussian /= gaussian.sum()
    offsets = np.subtract.outer(np.arange(num_planes), np.arange(num_planes))
    inside = np.abs(offsets) <= radius
    blur = np.where(inside, gaussian[np.clip(offsets, -radius, radius) + radius], 0.0)
    return blur.mean(axis=0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="shipped"),
        pytest.param({"elevational_height": 10.0}, id="height"),
        pytest.param({"num_el_samples": 20}, id="num_el_samples"),
        # The planes stay where they are, so their weights must not change.
        pytest.param({"frequency": 3.5}, id="frequency"),
        pytest.param({"speed_of_sound": 1.40}, id="speed_of_sound"),
    ],
)
def test_elevational_blur_uses_the_distance_between_the_planes(rs, overrides):
    """Two equal plates, one seen only by a centre plane and one only by the outermost plane."""
    kwargs = {**load(PROBES_JSON)["linear"]["kwargs"], **overrides}
    height, num_planes = kwargs["elevational_height"], kwargs["num_el_samples"]
    lines, width = kwargs["num_elements_x"], kwargs["width"]
    planes = (num_planes // 2, num_planes - 1)
    plate_lines = (lines // 2 - 50, lines // 2 + 50)

    materials = rs.Materials()
    world = rs.World("water")
    for line, plane in zip(plate_lines, planes):
        x = (line / lines - 0.5) * width
        y = ((plane + 0.5) / num_planes - 0.5) * height
        size = [0.05, 0.4 * height / num_planes, 1.0]
        box = scene_config.box_geometry([x, y, 50.0], size)
        world.add(rs.Mesh(*box, materials.get_index("bone")))
    simulator = rs.RaytracingUltrasoundSimulator(world, materials)
    sim_params = scene_config.build_sim_params(rs)
    sim_params.enable_cuda_timing = False
    sim_params.use_scattering = False
    pose = rs.Pose(np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32))
    result = simulator.simulate_with_metadata(rs.LinearArrayProbe(pose, **kwargs), sim_params)

    raw = np.abs(result["rf_data"])
    np.testing.assert_array_equal(np.flatnonzero(raw.max(axis=1)), plate_lines)
    np.testing.assert_array_equal(raw[plate_lines[0]], raw[plate_lines[1]])

    # The scanlines are in dB, and both plates are at the same depth.
    centre, edge = (result["scanlines"][line].max() for line in plate_lines)
    weights = elevational_plane_weights(height, num_planes)
    expected = 20.0 * np.log10(weights[planes[0]] / weights[planes[1]])
    print(f"centre plane against outermost plane: {centre - edge:.3f} dB, expected {expected:.3f} dB")
    assert centre - edge == pytest.approx(expected, abs=0.02)


@pytest.mark.gpu
def test_planes_without_elevational_height_give_the_single_plane_image(rs):
    """With a height of 0 every plane is the same, so the image is the one of a single plane."""
    pose = shipped_probe(rs, "linear").get_pose()
    kwargs = {**load(PROBES_JSON)["linear"]["kwargs"], "elevational_height": 0.0}
    single = rs.LinearArrayProbe(pose, **{**kwargs, "num_el_samples": 1})
    images = render_multi_cube(rs, [rs.LinearArrayProbe(pose, **kwargs), single])
    # Compare the displayed range: below it, black pixels hold only rounding noise.
    planes, one = (np.clip(image, -60.0, 0.0) for image in images)
    np.testing.assert_allclose(planes, one, atol=0.01)


def simulate_thin_plate(rs, probe_class, t_far=180.0, **kwargs):
    """Return the raw and the processed scanlines (dB) of a thin plate hit only by the centre line."""
    materials = rs.Materials()
    world = rs.World("water")
    box = scene_config.box_geometry([0.0, 0.0, 50.0], [0.05, 10.0, 10.0])
    world.add(rs.Mesh(*box, materials.get_index("bone")))
    simulator = rs.RaytracingUltrasoundSimulator(world, materials)
    sim_params = scene_config.build_sim_params(rs)
    sim_params.enable_cuda_timing = False
    sim_params.use_scattering = False
    sim_params.t_far = t_far
    pose = rs.Pose(np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32))
    probe = getattr(rs, probe_class)(pose, **{**kwargs, "num_el_samples": 1})
    result = simulator.simulate_with_metadata(probe, sim_params)
    raw = np.abs(result["rf_data"])
    np.testing.assert_array_equal(np.flatnonzero(raw.max(axis=1)), [kwargs["num_elements_x"] // 2])
    return raw, result["scanlines"]


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("name", "f_num", "overrides"),
    [
        pytest.param("curvilinear", 0.7, {}, id="curvilinear"),
        pytest.param("linear", 1.0, {}, id="linear"),
        pytest.param("phased", 1.0, {}, id="phased"),
        pytest.param("linear", 4.0, {}, id="f_num"),
        pytest.param("linear", 1.0, {"width": 25.0}, id="width"),
        pytest.param("linear", 1.0, {"speed_of_sound": 1.40}, id="speed_of_sound"),
    ],
)
def test_lateral_blur_has_the_width_of_the_lateral_resolution(rs, name, f_num, overrides):
    """One line hits the plate; its neighbours show the blur, in steps of the element spacing."""
    entry = load(PROBES_JSON)[name]
    kwargs = {**entry["kwargs"], "f_num": f_num, **overrides}
    lines = kwargs["num_elements_x"]
    face = kwargs.get("width") or kwargs["radius"] * np.deg2rad(kwargs["sector_angle"])
    resolution = kwargs.get("speed_of_sound", 1.54) / kwargs["frequency"] * f_num

    raw, scanlines = simulate_thin_plate(rs, entry["class"], **kwargs)
    centre = lines // 2
    profile = scanlines[:, raw[centre].argmax()]
    # Gaussian: ln(peak / value) = distance^2 / (2 sigma^2), here one line to each side.
    drop = np.log(10.0) / 20.0 * (profile[centre] - profile[[centre - 1, centre + 1]])
    sigma = face / (lines - 1) / np.sqrt(2.0 * drop)
    print(f"lateral blur {sigma} mm, lateral resolution {resolution:.4f} mm")
    np.testing.assert_allclose(sigma, resolution, rtol=0.01)


def pulse_envelope_db(wave_length, spacing, half_length):
    """Return the envelope of the pulse around its peak, in dB.

    The pulse is a cosine with the wavelength of the probe under a Gaussian with a standard
    deviation of half a wavelength.
    """
    x = np.arange(-2048, 2048) * spacing
    pulse = np.exp(-0.5 * (2.0 * x / wave_length) ** 2) * np.cos(2.0 * np.pi * x / wave_length)
    spectrum = np.fft.fft(pulse)
    spectrum[1:2048] *= 2.0
    spectrum[2049:] = 0.0
    envelope = np.abs(np.fft.ifft(spectrum))[2048 - half_length : 2048 + half_length + 1]
    return 20.0 * np.log10(envelope / envelope[half_length])


@pytest.mark.gpu
@pytest.mark.parametrize("t_far", [90.0, 180.0, 270.0])
@pytest.mark.parametrize(
    ("name", "speed_of_sound"),
    [("curvilinear", 1.54), ("linear", 1.54), ("phased", 1.54), ("phased", 1.20)],
)
def test_axial_pulse_has_the_same_length_at_every_scan_depth(rs, name, speed_of_sound, t_far):
    entry = load(PROBES_JSON)[name]
    kwargs = {**entry["kwargs"], "speed_of_sound": speed_of_sound}
    wave_length = speed_of_sound / kwargs["frequency"]
    spacing = t_far / (4096 - 1)

    raw, scanlines = simulate_thin_plate(rs, entry["class"], t_far=t_far, **kwargs)
    centre = kwargs["num_elements_x"] // 2
    hit = np.flatnonzero(raw[centre])[0]
    half = int(wave_length / spacing)
    measured = scanlines[centre, hit - half : hit + half + 1] - scanlines[centre, hit]
    expected = pulse_envelope_db(wave_length, spacing, half)
    print(f"{measured[0]:.2f} dB at {half * spacing:.3f} mm, expected {expected[0]:.2f} dB")
    np.testing.assert_allclose(measured, expected, atol=0.2)


@pytest.mark.gpu
def test_changing_the_scan_depth_matches_a_new_simulator(rs):
    """The distance between the samples of a scanline changes with ``t_far``."""

    def last_image(depths):
        materials = rs.Materials()
        world = scene_config.build_world(load(MULTI_CUBE_JSON), materials, rs, "mesh")
        simulator = rs.RaytracingUltrasoundSimulator(world, materials)
        sim_params = scene_config.build_sim_params(rs)
        sim_params.enable_cuda_timing = False
        for t_far in depths:
            sim_params.t_far = t_far
            image = simulator.simulate(linear_probe(rs), sim_params).copy()
        return image

    np.testing.assert_array_equal(last_image([180.0, 90.0]), last_image([90.0]))


@pytest.mark.gpu
@pytest.mark.parametrize("t_far", [90.0, 180.0, 500.0])
def test_depth_gain_follows_the_depth(rs, t_far):
    """The gain is 0 dB at the probe, 28 dB at 400 mm, linear in between and constant beyond.

    Without blur and scattering, the peak of an isolated echo differs from its raw value only by
    the gain and the scale of the frame, so gains are compared with each other. One simulator
    renders two scan depths, so a gain curve kept from the first one fails too.
    """
    depths = np.array([0.2, 0.5, 0.78, 0.9]) * t_far
    lines = [48, 96, 160, 208]
    materials = rs.Materials()
    world = rs.World("water")
    for line, depth in zip(lines, depths):
        x = (line / 256 - 0.5) * 50.0
        # The front face is at the depth, and the back face is beyond the scan depth.
        box = scene_config.box_geometry([x, 0.0, depth + t_far / 2.0], [0.05, 10.0, t_far])
        world.add(rs.Mesh(*box, materials.get_index("bone")))
    simulator = rs.RaytracingUltrasoundSimulator(world, materials)
    sim_params = scene_config.build_sim_params(rs)
    sim_params.enable_cuda_timing = False
    sim_params.use_scattering = False
    sim_params.conv_psf = False
    pose = rs.Pose(np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32))
    probe = rs.LinearArrayProbe(pose, num_elements_x=256, width=50.0, frequency=7.5)
    sim_params.t_far = 0.7 * t_far
    simulator.simulate(probe, sim_params)
    sim_params.t_far = t_far
    result = simulator.simulate_with_metadata(probe, sim_params)

    raw = np.abs(result["rf_data"][lines])
    np.testing.assert_array_equal(np.count_nonzero(raw, axis=1), 1)
    hits = raw.argmax(axis=1)
    np.testing.assert_allclose(hits * t_far / (4096 - 1), depths, atol=t_far / 4096)
    gain = result["scanlines"][lines, hits] - 20.0 * np.log10(raw.max(axis=1))
    expected = np.minimum(depths, 400.0) * 28.0 / 400.0
    print(f"gain {gain - gain[0]} dB, expected {expected - expected[0]} dB")
    np.testing.assert_allclose(gain - gain[0], expected - expected[0], atol=0.05)


def png_pixels(response):
    from PIL import Image

    assert response.status_code == 200
    assert response.mimetype == "image/png"
    return np.asarray(Image.open(io.BytesIO(response.data)))


@pytest.mark.gpu
def test_server_app_keeps_its_scene_alive_and_serves_the_multi_cube(server):
    app = server.create_app(load(MULTI_CUBE_JSON), load(PROBES_JSON))
    gc.collect()
    client = app.test_client()

    for _ in range(2):
        pixels = png_pixels(client.post("/simulate", json={"pose_delta": [0, 0, 0, 0, 0, 0]}))
        assert pixels.ndim == 2 and pixels.size > 0
        assert np.count_nonzero(pixels) > 0.01 * pixels.size
        assert pixels.std() > 1.0


@pytest.mark.gpu
def test_server_routes_answer_as_before(server):
    app = server.create_app(load(MULTI_CUBE_JSON), load(PROBES_JSON))
    client = app.test_client()

    assert client.get("/get_probe_types").get_json() == ["curvilinear", "linear", "phased"]
    pose = client.get("/get_initial_pose").get_json()
    assert pose["probe_type"] == "curvilinear"
    assert pose["probe_class"] == "CurvilinearProbe"
    assert pose["pose"][:3] == [0.0, 0.0, 0.0]

    response = client.post("/set_probe_type", json={"probe_type": "linear"})
    assert response.status_code == 200
    assert response.get_json() == {"status": "success", "probe_type": "linear", "probe_class": "LinearArrayProbe"}
    assert client.get("/get_initial_pose").get_json()["probe_type"] == "linear"
    response = client.post("/set_probe_type", json={"probe_type": "bogus"})
    assert response.status_code == 400
    assert response.get_json()["message"] == "Unknown probe type: bogus"

    params = client.get("/get_sim_params").get_json()
    changed = dict(params, median_clip_filter=not params["median_clip_filter"])
    response = client.post("/set_sim_params", json=changed)
    assert response.get_json() == {"status": "success", "params": changed}
    assert client.get("/get_sim_params").get_json() == changed


@pytest.mark.gpu
def test_server_main_defaults_resolve_against_the_examples_dir(server, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = {}

    class FakeApp:
        def run(self, **kwargs):
            calls["run"] = kwargs

    def fake_create_app(phantom_cfg, probe_cfg):
        calls["configs"] = (phantom_cfg, probe_cfg)
        return FakeApp()

    monkeypatch.setattr(server, "create_app", fake_create_app)
    server.main([])

    phantom_cfg, probe_cfg = calls["configs"]
    assert phantom_cfg[scene_config.CONFIG_DIR_KEY] == str(CONFIG_DIR / "phantoms")
    assert probe_cfg[scene_config.CONFIG_DIR_KEY] == str(CONFIG_DIR)
    assert [obj["file"] for obj in phantom_cfg["objects"]] == [f for f, _ in GOLDEN_ABDOMEN_OBJECTS]
    assert calls["run"] == {"host": "0.0.0.0", "port": 8000, "debug": False}

    server.main(["--phantom", str(MULTI_CUBE_JSON), "--host", "127.0.0.1", "--port", "8123"])
    assert calls["configs"][0]["objects"][0]["material"] == "liver"
    assert calls["run"] == {"host": "127.0.0.1", "port": 8123, "debug": False}
