"""Dataset locations.

Place the `box` dataset (images + ground-truth) under `data/box/`, or point the
BOX_DATA environment variable at it:

    box/
      images/                     51 JPEGs
      gt_camera_parameters.json   intrinsics + ground-truth extrinsics
      gt_points.ply               ground-truth surface point cloud

    export BOX_DATA=/path/to/box
"""
import json
import os

import numpy as np

_REPO = os.path.dirname(os.path.abspath(__file__))

DATA_DIR   = os.environ.get("BOX_DATA", os.path.join(_REPO, "data", "box"))
IMAGE_DIR  = os.path.join(DATA_DIR, "images")
INTRINSICS = os.path.join(DATA_DIR, "camera_parameters.json")   # K only
GT_PARAMS  = os.path.join(DATA_DIR, "gt_camera_parameters.json")  # K + GT poses
GT_PLY     = os.path.join(DATA_DIR, "gt_points.ply")             # GT surface cloud


def load_K(path=None):
    """Read the 3x3 camera matrix. Accepts a raw matrix or an {"intrinsics": ...}."""
    path = path or INTRINSICS
    data = json.load(open(path))
    K = data["intrinsics"] if isinstance(data, dict) and "intrinsics" in data else data
    return np.array(K, dtype=np.float64)
