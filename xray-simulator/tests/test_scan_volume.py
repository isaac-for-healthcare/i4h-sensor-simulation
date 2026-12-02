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

"""Native grids, reproducible artifacts, and DICOM geometry validation."""

import itertools

import numpy as np
import pytest
import yaml
from xray_simulator import scan_volume as scan


def test_array_axes_and_affine_roundtrip(tmp_path):
    values = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    a = np.array([[0.0, -2.0, 0.0, 20.0], [1.0, 0.0, 0.0, -10.0], [0.0, 0.0, 3.0, 40.0], [0.0, 0.0, 0.0, 1.0]])
    for axes in map("".join, itertools.permutations("ijk")):
        perm = ["ijk".index(c) for c in axes]
        p = np.eye(4)
        p[:3, :3] = np.eye(3)[:, perm]
        volume = scan.from_array(values.transpose(perm), a @ p, array_axes=axes)
        np.testing.assert_array_equal(volume.values_kji, values.transpose(2, 1, 0))
        np.testing.assert_allclose(volume.ijk_to_world, a)
        artifact = volume.save(tmp_path / axes)
        loaded = scan.load_artifact(artifact)
        np.testing.assert_array_equal(loaded.values, volume.values)
        np.testing.assert_allclose(loaded.ijk_to_world, a)
    path = tmp_path / "ijk" / "volume.npy"
    changed = np.load(path)
    changed.flat[0] += 1
    np.save(path, changed)
    with pytest.raises(ValueError, match="hash"):
        scan.load_artifact(path.with_suffix(".yaml"))


def test_nifti_preserves_oblique_affine_and_native_values(tmp_path):
    nib = pytest.importorskip("nibabel")
    values = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    a = np.array([[0.8, -0.6, 0.0, 15.0], [0.6, 0.8, 0.0, -20.0], [0.0, 0.0, 2.0, 30.0], [0.0, 0.0, 0.0, 1.0]])
    path = tmp_path / "scan.nii.gz"
    image = nib.Nifti1Image(values, a)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)
    volume = scan.from_nifti(path)
    np.testing.assert_array_equal(volume.values, values)
    np.testing.assert_allclose(volume.ijk_to_world, nib.load(path).affine)
    assert volume.array_axes == "ijk"
    artifact = volume.save(tmp_path / "saved")
    replayed = scan.replay(artifact, path, tmp_path / "replayed")
    assert yaml.safe_load(artifact.read_text()) == yaml.safe_load(replayed.read_text())


def write_dicom(directory, *, angle=0.0, irregular=False):
    sitk = pytest.importorskip("SimpleITK")
    directory.mkdir()
    z, y, x = np.indices((7, 8, 9))
    values = np.where((x - 4) ** 2 + (y - 3) ** 2 + (z - 3) ** 2 < 8, 700, -1000).astype(np.int16)
    image = sitk.GetImageFromArray(values)
    image.SetSpacing((0.7, 1.1, 2.0))
    image.SetOrigin((23.0, -19.0, 41.0))
    d = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]])
    image.SetDirection(tuple(d.ravel()))
    series = "2.25.315758790148123413413412341"
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for k in range(values.shape[0]):
        plane = image[:, :, k]
        position = np.array(image.TransformIndexToPhysicalPoint((0, 0, k)))
        if irregular and k == 3:
            position += d[:, 2] * 0.2
        tags = {
            "0008|0060": "CT",
            "0020|000e": series,
            "0020|000d": "2.25.315758790148123413413412342",
            "0020|0013": str(k + 1),
            "0020|0032": "\\".join(map(str, position)),
            "0020|0037": "\\".join(map(str, np.r_[d[:, 0], d[:, 1]])),
            "0028|1052": "-1024",
            "0028|1053": "1",
        }
        for key, value in tags.items():
            plane.SetMetaData(key, value)
        writer.SetFileName(str(directory / f"{k:03}.dcm"))
        writer.Execute(plane)
    return values, image


@pytest.mark.parametrize("angle", [0.0, 0.4])
def test_dicom_recipe_replays_and_preserves_obliquity(tmp_path, angle):
    values, image = write_dicom(tmp_path / "dicom", angle=angle)
    volume = scan.from_dicom(tmp_path / "dicom")
    np.testing.assert_array_equal(volume.values_kji, values)
    expected = np.diag([-0.001, -0.001, 0.001, 1.0]) @ scan.affine(image)
    np.testing.assert_allclose(volume.ijk_to_world, expected, atol=1e-8)
    for settings in [
        scan.Conversion(),
        scan.Conversion(origin="source_center", array_axes="ijk", spacing_ijk_mm=(1.0, 1.0, 1.0)),
    ]:
        suffix = "resampled" if settings.spacing_ijk_mm else "native"
        artifact = scan.export_ct(tmp_path / "dicom", tmp_path / suffix, options=settings)
        replayed = scan.replay(artifact, tmp_path / "dicom", tmp_path / (suffix + "-replay"))
        assert yaml.safe_load(artifact.read_text()) == yaml.safe_load(replayed.read_text())


def test_irregular_dicom_rejected(tmp_path):
    write_dicom(tmp_path / "dicom", irregular=True)
    with pytest.raises(ValueError, match="Irregular"):
        scan.from_dicom(tmp_path / "dicom")


def test_multiple_series_requires_selection(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    write_dicom(tmp_path / "dicom")
    p = tmp_path / "dicom" / "000.dcm"
    image = sitk.ReadImage(str(p))
    image.SetMetaData("0020|000e", "2.25.999888777")
    w = sitk.ImageFileWriter()
    w.KeepOriginalImageUIDOn()
    w.SetFileName(str(tmp_path / "dicom" / "other.dcm"))
    w.Execute(image)
    with pytest.raises(ValueError, match="Select one series"):
        scan.from_dicom(tmp_path / "dicom")


def test_missing_dicom_directory_is_not_found(tmp_path):
    pytest.importorskip("SimpleITK")
    from xray_simulator import VolumePreprocessor

    missing = tmp_path / "no_such_dicom_dir"
    with pytest.raises(FileNotFoundError, match="DICOM directory not found: .*no_such_dicom_dir"):
        scan.from_dicom(missing)
    with pytest.raises(FileNotFoundError, match="DICOM directory not found"):
        VolumePreprocessor.from_dicom(missing)
    (tmp_path / "file.dcm").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="DICOM directory not found"):
        scan.from_dicom(tmp_path / "file.dcm")


def test_directory_without_dicom_series_names_the_directory(tmp_path):
    pytest.importorskip("SimpleITK")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No DICOM series found under: .*empty"):
        scan.from_dicom(tmp_path / "empty")
    with pytest.raises(ValueError, match="No DICOM series found"):
        scan.from_dicom(tmp_path / "empty", series_uid="2.25.1")


def test_series_uid_as_str_subclass_exports_plain_str(tmp_path):
    # pydicom reads SeriesInstanceUID as pydicom.uid.UID, a str subclass that yaml.safe_dump cannot represent.
    class UID(str):
        pass

    write_dicom(tmp_path / "dicom")
    series = "2.25.315758790148123413413412341"
    artifact = scan.export_ct(tmp_path / "dicom", tmp_path / "uid", series_uid=UID(series))
    assert sorted(p.name for p in artifact.parent.iterdir()) == ["volume.npy", "volume.yaml"]
    plain = scan.export_ct(tmp_path / "dicom", tmp_path / "str", series_uid=series)
    assert artifact.read_text() == plain.read_text()


def test_failed_save_removes_the_folder_so_a_retry_works(tmp_path):
    class Unrepresentable(str):
        pass

    values = np.zeros((2, 3, 4), np.float32)
    bad = scan.from_array(values, np.eye(4), source={"kind": "numpy", "note": Unrepresentable("x")})
    with pytest.raises(yaml.representer.RepresenterError):
        bad.save(tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert scan.from_array(values, np.eye(4)).save(tmp_path / "out").is_file()
    with pytest.raises(FileExistsError):  # an existing folder is still refused and left as it was
        bad.save(tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["volume.npy", "volume.yaml"]


@pytest.mark.parametrize("spacing_ijk_mm", [(0.8, 0.8, 5.0), (0.8, 0.8, 20.0)])
def test_resampling_covers_source_without_air_edges(spacing_ijk_mm):
    sitk = pytest.importorskip("SimpleITK")
    image = sitk.GetImageFromArray(np.full((7, 8, 9), 40.0, np.float32))
    image.SetSpacing((0.7, 1.1, 2.0))
    values, metadata = scan.convert(image, scan.Conversion(array_axes="ijk", spacing_ijk_mm=spacing_ijk_mm))
    np.testing.assert_array_equal(values, 40.0)
    last_center_ijk = (np.array(values.shape) - 1) * spacing_ijk_mm
    assert np.all(last_center_ijk >= (np.array(image.GetSize()) - 1) * image.GetSpacing())


def test_replay_warns_but_passes_when_only_library_versions_differ(tmp_path):
    write_dicom(tmp_path / "dicom", angle=0.4)
    artifact = scan.export_ct(tmp_path / "dicom", tmp_path / "artifact")
    recipe = yaml.safe_load(artifact.read_text())
    recipe["implementation"].update(numpy="0.0.0", helper_sha256="stale")
    artifact.write_text(yaml.safe_dump(recipe, sort_keys=False))
    with pytest.warns(UserWarning, match="different implementation"):
        replayed = scan.replay(artifact, tmp_path / "dicom", tmp_path / "replay")
    assert yaml.safe_load(replayed.read_text())["output"] == recipe["output"]


def test_replay_fails_on_output_difference_and_names_implementation_change(tmp_path):
    write_dicom(tmp_path / "dicom", angle=0.4)
    artifact = scan.export_ct(tmp_path / "dicom", tmp_path / "artifact")
    recipe = yaml.safe_load(artifact.read_text())
    recipe["implementation"]["numpy"] = "0.0.0"
    recipe["output"]["sha256"] = "0" * 64
    artifact.write_text(yaml.safe_dump(recipe, sort_keys=False))
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="implementation changed"):
        scan.replay(artifact, tmp_path / "dicom", tmp_path / "replay")


def test_scan_origin_is_outer_corner_for_axis_aligned_and_absent_for_oblique():
    from xray_simulator import VolumePreprocessor

    values = np.zeros((3, 4, 5), np.float32)
    aligned = np.diag([2.0, 3.0, 4.0, 1.0])
    aligned[:3, 3] = [10.0, 20.0, 30.0]
    pre = VolumePreprocessor.from_scan(scan.from_array(values, aligned, world_frame="LPS"), source="x").preprocess()
    np.testing.assert_allclose(pre.metadata.origin_xyz_mm, [9.0, 18.5, 28.0])  # centre of voxel 0 - half a voxel
    assert pre.metadata.schema_version == 2
    oblique = np.eye(4)
    oblique[:3, :3] = [[0.0, -2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 3.0]]
    assert VolumePreprocessor.from_scan(scan.from_array(values, oblique)).preprocess().metadata.origin_xyz_mm is None
