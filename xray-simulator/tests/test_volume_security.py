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

"""Verify that cached volumes cannot deserialize Python objects."""

from pathlib import Path

import numpy as np
import pytest
from xray_simulator import PreprocessedVolume, VolumeMetadata


def test_numeric_volume_round_trip(tmp_path):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    metadata = VolumeMetadata(shape_zyx=data.shape, spacing_zyx_mm=(1.0, 2.0, 3.0))
    PreprocessedVolume(data, metadata).save(tmp_path)
    loaded = PreprocessedVolume.load(tmp_path)
    np.testing.assert_array_equal(loaded.mu_volume, data)
    assert loaded.metadata.to_dict() == metadata.to_dict()


def test_object_volume_is_rejected_without_deserializing(tmp_path):
    marker = tmp_path / "deserialized"

    class Payload:
        def __reduce__(self):
            return Path.touch, (marker,)

    data = np.zeros((1, 1, 1), dtype=np.float32)
    metadata = VolumeMetadata(shape_zyx=data.shape, spacing_zyx_mm=(1.0, 1.0, 1.0))
    PreprocessedVolume(data, metadata).save(tmp_path)
    np.save(tmp_path / "mu_volume.npy", np.array([[[Payload()]]], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="allow_pickle=False"):
        PreprocessedVolume.load(tmp_path)
    assert not marker.exists()
