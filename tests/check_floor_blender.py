"""Blender regression check: floor must touch a normalized mesh's actual bottom."""

import copy
import json
import sys
import tempfile
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from generate import setup_scene


def main():
    config = json.loads((ROOT / "scene_config.json").read_text(encoding="utf-8"))
    config = copy.deepcopy(config)
    config["asset"]["mesh_rotation_degrees_xyz"] = [0.0, 0.0, 0.0]
    # Source geometry is much smaller than the normalized scene, like the dragon PLY.
    vertices = [
        (-0.08, 0.02, -0.03), (0.08, 0.02, -0.03),
        (0.08, 0.14, -0.03), (-0.08, 0.14, -0.03),
        (-0.08, 0.02, 0.03), (0.08, 0.02, 0.03),
        (0.08, 0.14, 0.03), (-0.08, 0.14, 0.03),
    ]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    header = "ply\nformat ascii 1.0\nelement vertex 8\nproperty float x\nproperty float y\nproperty float z\nelement face 6\nproperty list uchar int vertex_indices\nend_header\n"
    body = "\n".join(" ".join(map(str, v)) for v in vertices)
    body += "\n" + "\n".join("4 " + " ".join(map(str, f)) for f in faces) + "\n"
    with tempfile.TemporaryDirectory(prefix="as3_floor_check_") as scratch:
        mesh_path = Path(scratch) / "small_box.ply"
        mesh_path.write_text(header + body, encoding="ascii")
        scene, dragon, camera, material = setup_scene(config, mesh_path)
        bpy.context.view_layer.update()
        mesh_bottom = min((dragon.matrix_world @ v.co).z for v in dragon.data.vertices)
        floor_z = bpy.data.objects["Floor"].location.z
        print(f"FLOOR CHECK: actual mesh bottom={mesh_bottom:.8f}; floor z={floor_z:.8f}; gap={floor_z - mesh_bottom:.8f}")
        assert abs(floor_z - mesh_bottom) < 1e-6, "Floor does not touch the normalized mesh bottom"
        print("FLOOR CHECK PASSED")


if __name__ == "__main__":
    main()
