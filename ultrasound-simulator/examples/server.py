# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Interactive ultrasound web simulator.

The phantom (objects, materials, initial probe pose) and the probes come from JSON
configs; the defaults in ``examples/configs/`` serve the abdomen phantom. See the README
section "Use your own phantom".
"""

import argparse
import io
import os
import sys
from pathlib import Path

# Add the root directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# scene_config sits next to this file; runpy and other launchers do not add this directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import scene_config
import ultrasound_simulator.cuda as rs
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from PIL import Image

EXAMPLES_DIR = Path(__file__).resolve().parent
DEFAULT_PHANTOM = EXAMPLES_DIR / "configs" / "phantoms" / "abdomen.json"
DEFAULT_PROBES = EXAMPLES_DIR / "configs" / "probes.json"


def create_app(phantom_cfg, probe_cfg, mesh_dir=None):
    """Build the scene, probes and simulator from configs and return the Flask app.

    Args:
        phantom_cfg (dict): Phantom config, as returned by ``scene_config.load_json``.
        probe_cfg (dict): Probe config, as returned by ``scene_config.load_json``.
        mesh_dir (str, optional): Directory for relative mesh files when the phantom has
            no ``mesh_dir``. Defaults to ``$ULTRASOUND_MESH_DIR`` or ``mesh``.
    """
    if mesh_dir is None:
        mesh_dir = os.environ.get("ULTRASOUND_MESH_DIR", "mesh")

    # Check both configs before loading any mesh, so a probe typo fails at once
    scene_config.validate_phantom(phantom_cfg)
    scene_config.validate_probes(probe_cfg)
    # The page picks each probe's description by class; names are free-form
    probe_classes = {key: entry["class"] for key, entry in scene_config.probe_items(probe_cfg)}

    # Create materials and world
    materials = rs.Materials()
    world = scene_config.build_world(phantom_cfg, materials, rs, mesh_dir)

    # Create probes, each at the phantom's initial pose
    probes = scene_config.build_probes(probe_cfg, phantom_cfg, rs)

    # Create simulator
    simulator = rs.RaytracingUltrasoundSimulator(world, materials)

    # Configure simulation parameters
    sim_params = scene_config.build_sim_params(rs)

    # Current active probe: the first one in the probe config
    state = {"active_probe": next(iter(probes))}

    app = Flask(__name__)
    CORS(app)

    # RaytracingUltrasoundSimulator holds raw World*/Materials* pointers (no py::keep_alive);
    # keep them referenced for the app's lifetime.
    app.extensions["ultrasound_scene"] = {
        "world": world,
        "materials": materials,
        "simulator": simulator,
        "probes": probes,
        "sim_params": sim_params,
        "state": state,
    }

    @app.route("/")
    def home():
        return send_file("templates/index.html")

    @app.route("/get_probe_types", methods=["GET"])
    def get_probe_types():
        # Return list of available probe types
        return jsonify(list(probes.keys()))

    @app.route("/set_probe_type", methods=["POST"])
    def set_probe_type():
        probe_type = request.json["probe_type"]
        if probe_type in probes:
            state["active_probe"] = probe_type
            return {
                "status": "success",
                "probe_type": state["active_probe"],
                "probe_class": probe_classes[state["active_probe"]],
            }
        else:
            return {"status": "error", "message": f"Unknown probe type: {probe_type}"}, 400

    @app.route("/get_initial_pose", methods=["GET"])
    def get_initial_pose():
        current_pose = probes[state["active_probe"]].get_pose()
        # Convert the pose to a list for JSON serialization
        pose_list = current_pose.position.tolist() + current_pose.rotation.tolist()
        return {
            "pose": pose_list,
            "probe_type": state["active_probe"],
            "probe_class": probe_classes[state["active_probe"]],
        }

    @app.route("/get_sim_params", methods=["GET"])
    def get_sim_params():
        """Get current simulation parameters"""
        return {
            "median_clip_filter": sim_params.median_clip_filter,
            "enable_cuda_timing": sim_params.enable_cuda_timing,
            "write_debug_images": sim_params.write_debug_images,
            "contact_epsilon": sim_params.contact_epsilon
        }

    @app.route("/set_sim_params", methods=["POST"])
    def set_sim_params():
        """Update simulation parameters"""
        try:
            params = request.json

            if "median_clip_filter" in params:
                sim_params.median_clip_filter = bool(params["median_clip_filter"])

            if "enable_cuda_timing" in params:
                sim_params.enable_cuda_timing = bool(params["enable_cuda_timing"])

            if "write_debug_images" in params:
                sim_params.write_debug_images = bool(params["write_debug_images"])

            if "contact_epsilon" in params:
                sim_params.contact_epsilon = float(params["contact_epsilon"])

            return {
                "status": "success",
                "params": {
                    "median_clip_filter": sim_params.median_clip_filter,
                    "enable_cuda_timing": sim_params.enable_cuda_timing,
                    "write_debug_images": sim_params.write_debug_images,
                    "contact_epsilon": sim_params.contact_epsilon
                }
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}, 400

    @app.route("/simulate", methods=["POST"])
    def simulate():
        pose_delta = request.json["pose_delta"]
        print(f"Applying delta: {pose_delta}")

        probe = probes[state["active_probe"]]

        # Get current pose
        current_pose = probe.get_pose()

        # Apply deltas to current pose
        position_delta = np.array(pose_delta[0:3], dtype=np.float32)
        rotation_delta = np.array(pose_delta[3:6], dtype=np.float32)

        # Calculate new pose by adding deltas
        new_position = current_pose.position + position_delta
        new_rotation = current_pose.rotation + rotation_delta

        # Set new pose
        new_pose = rs.Pose(new_position, new_rotation)
        probe.set_pose(new_pose)

        b_mode_image = simulator.simulate(probe, sim_params)

        # Apply normalization as in C++ code
        min_val = -60.0  # Matching C++ min_max.x
        max_val = 0.0  # Matching C++ min_max.y
        normalized_image = np.clip((b_mode_image - min_val) / (max_val - min_val), 0, 1)

        # Convert to 8-bit image for display
        img_uint8 = (normalized_image * 255).astype(np.uint8)

        # Convert to PIL Image
        pil_img = Image.fromarray(img_uint8)

        img_io = io.BytesIO()
        pil_img.save(img_io, "PNG")
        img_io.seek(0)

        # Return the image and the current probe type
        return send_file(img_io, mimetype="image/png")

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=(
            "Interactive ultrasound web simulator. Phantom and probe configs are JSON; "
            "see examples/configs/ and the README section 'Use your own phantom'."
        )
    )
    parser.add_argument(
        "--phantom",
        default=str(DEFAULT_PHANTOM),
        help="Phantom JSON: objects, built-in materials and initial probe pose "
        "(default: examples/configs/phantoms/abdomen.json; "
        "examples/configs/phantoms/multi_cube.json needs no mesh download)",
    )
    parser.add_argument(
        "--probes",
        default=str(DEFAULT_PROBES),
        help="Probe JSON: probe classes and keyword arguments (default: examples/configs/probes.json)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Address to listen on (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    args = parser.parse_args(argv)

    app = create_app(scene_config.load_json(args.phantom), scene_config.load_json(args.probes))
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
