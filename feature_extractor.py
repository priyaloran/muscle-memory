"""
Step 4: Build a compact feature vector describing the movement pattern of a block.
This is what the classifier compares against your labeled reference library.
"""
import numpy as np

FEATURE_NAMES = [
    "knee_range", "elbow_range", "hip_range", "hip_height_range",
    "knee_mean", "elbow_mean", "hip_mean",
    "dominant_joint_knee", "dominant_joint_elbow", "dominant_joint_hip", "dominant_joint_hip_height",
    "tempo_sec", "knee_asymmetry_mean",
]


def _range(series):
    series = series[~np.isnan(series)]
    return float(np.max(series) - np.min(series)) if len(series) else 0.0


def _mean(series):
    series = series[~np.isnan(series)]
    return float(np.mean(series)) if len(series) else 0.0


def extract_block_features(pose_data, block, rep_info):
    s, e = block["start_idx"], block["end_idx"]
    a = pose_data["angles"]

    knee_range = _range(a["knee_angle"][s:e + 1])
    elbow_range = _range(a["elbow_angle"][s:e + 1])
    hip_range = _range(a["hip_angle"][s:e + 1])
    hip_h_range = _range(a["hip_height"][s:e + 1])

    dom = rep_info.get("dominant_joint")
    one_hot = {
        "dominant_joint_knee": 1.0 if dom == "knee_angle" else 0.0,
        "dominant_joint_elbow": 1.0 if dom == "elbow_angle" else 0.0,
        "dominant_joint_hip": 1.0 if dom == "hip_angle" else 0.0,
        "dominant_joint_hip_height": 1.0 if dom == "hip_height" else 0.0,
    }

    tempo = rep_info.get("tempo_sec") or 0.0

    vec = {
        "knee_range": knee_range,
        "elbow_range": elbow_range,
        "hip_range": hip_range,
        "hip_height_range": hip_h_range,
        "knee_mean": _mean(a["knee_angle"][s:e + 1]),
        "elbow_mean": _mean(a["elbow_angle"][s:e + 1]),
        "hip_mean": _mean(a["hip_angle"][s:e + 1]),
        "tempo_sec": tempo,
        "knee_asymmetry_mean": _mean(a["knee_asymmetry"][s:e + 1]),
        **one_hot,
    }
    return [vec[name] for name in FEATURE_NAMES]


def normalize_features(vec, scale=None):
    """Simple fixed-scale normalization so no single feature (e.g. angle range in degrees
    vs a 0/1 flag) dominates the distance calculation. scale can be tuned as you collect data."""
    default_scale = {
        "knee_range": 90.0, "elbow_range": 90.0, "hip_range": 60.0, "hip_height_range": 0.3,
        "knee_mean": 180.0, "elbow_mean": 180.0, "hip_mean": 180.0,
        "dominant_joint_knee": 1.0, "dominant_joint_elbow": 1.0,
        "dominant_joint_hip": 1.0, "dominant_joint_hip_height": 1.0,
        "tempo_sec": 3.0, "knee_asymmetry_mean": 30.0,
    }
    scale = scale or default_scale
    scales = np.array([scale[name] for name in FEATURE_NAMES])
    return np.array(vec) / scales
