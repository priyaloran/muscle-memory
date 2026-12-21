"""
Small geometry helpers for turning 3D pose landmarks into joint angles.
"""
import numpy as np

# MediaPipe Pose landmark indices we care about
LM = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}


def angle_3pt(a, b, c):
    """Angle at point b, formed by points a-b-c, in degrees. a/b/c are (x,y) or (x,y,z)."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-8:
        return np.nan
    cosine = np.dot(ba, bc) / denom
    cosine = np.clip(cosine, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def joint_angles_for_frame(landmarks_xy):
    """
    landmarks_xy: array shape (33, 2) or (33, 3) of x,y[,z] per landmark for one frame.
    Returns a dict of named joint angles for that frame (averaged left/right where relevant).
    """
    def pt(name):
        return landmarks_xy[LM[name]]

    def safe_angle(a, b, c):
        try:
            return angle_3pt(pt(a), pt(b), pt(c))
        except Exception:
            return np.nan

    l_knee = safe_angle("left_hip", "left_knee", "left_ankle")
    r_knee = safe_angle("right_hip", "right_knee", "right_ankle")
    l_elbow = safe_angle("left_shoulder", "left_elbow", "left_wrist")
    r_elbow = safe_angle("right_shoulder", "right_elbow", "right_wrist")
    l_hip = safe_angle("left_shoulder", "left_hip", "left_knee")
    r_hip = safe_angle("right_shoulder", "right_hip", "right_knee")

    hip_y = np.nanmean([pt("left_hip")[1], pt("right_hip")[1]])

    return {
        "knee_angle": np.nanmean([l_knee, r_knee]),
        "elbow_angle": np.nanmean([l_elbow, r_elbow]),
        "hip_angle": np.nanmean([l_hip, r_hip]),
        "hip_height": -hip_y,  # image y grows downward; flip so "higher" = larger value
        "knee_asymmetry": np.nan if np.isnan(l_knee) or np.isnan(r_knee) else abs(l_knee - r_knee),
    }
