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

"""CPU-only regression tests for the example launch entry points."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def docker_environment(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "docker.jsonl"
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/usr/bin/python3\nimport json, os, sys\n"
        "with open(os.environ['DOCKER_LOG'], 'a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    docker.chmod(0o755)
    nvidia_smi = bin_dir / "nvidia-smi"
    nvidia_smi.write_text("#!/bin/sh\nexit 1\n")
    nvidia_smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("DOCKER_LOG", str(log))
    return log


@pytest.mark.parametrize("port", ["0", "65536", "-1", "8000 extra", "8080:90", "1e3", "9999999999999999999"])
def test_invalid_port_does_not_invoke_docker(docker_environment, port):
    result = subprocess.run(["bash", str(ROOT / "build_and_run.sh"), "examples/server.py", port], capture_output=True)
    assert result.returncode == 2
    assert b"Port must be an integer" in result.stderr
    assert not docker_environment.exists()


@pytest.mark.parametrize("example", ["examples/a b.py", "examples/*.py", "--help"])
def test_example_remains_a_single_python_filename(docker_environment, example):
    subprocess.run(["bash", str(ROOT / "build_and_run.sh"), example, "08080"], check=True, capture_output=True)
    calls = [json.loads(line) for line in docker_environment.read_text().splitlines()]
    assert len(calls) == 2
    assert calls[0][0] == "build"
    assert calls[1][0] == "run"
    assert calls[1][calls[1].index("-p") + 1] == "8080:8000"
    assert calls[1][-3:] == ["python", "--", example]


def test_server_disables_debugger_even_with_flask_debug_environment(monkeypatch):
    cuda = MagicMock()
    package = ModuleType("ultrasound_simulator")
    package.__path__ = []
    package.cuda = cuda
    monkeypatch.setitem(sys.modules, "ultrasound_simulator", package)
    monkeypatch.setitem(sys.modules, "ultrasound_simulator.cuda", cuda)
    monkeypatch.setenv("FLASK_DEBUG", "1")
    # server.py parses its own flags; run it with none instead of pytest's arguments.
    monkeypatch.setattr(sys, "argv", [str(ROOT / "examples/server.py")])
    serve = MagicMock()
    monkeypatch.setattr("werkzeug.serving.run_simple", serve)
    runpy.run_path(str(ROOT / "examples/server.py"), run_name="__main__")
    serve.assert_called_once()
    assert serve.call_args.kwargs["use_debugger"] is False
    assert serve.call_args.kwargs["use_reloader"] is False
