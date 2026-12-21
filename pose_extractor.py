"""
Step 1: Extract pose landmarks from a video at a reduced frame rate,
and derive joint-angle time series for downstream segmentation / rep counting.

Usage:
    python3 pose_extractor.py input.mp4 output_pose.npz --sample-fps 6
"""
import argparse
import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python import BaseOptions
from angle_utils import joint_angles_for_frame

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "pose_landmarker_lite.task")


def _build_landmarker(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Pose model not found at {model_path}.\n"
            f"Run ./download_model.sh once to fetch it (see README for the manual "
            f"download link if the script's URL ever changes)."
        )
    options = mp_vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.PoseLandmarker.create_from_options(options)


def extract_pose(video_path, sample_fps=6, model_path=DEFAULT_MODEL_PATH):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = max(1, round(native_fps / sample_fps))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    landmarks_all = []      # (num_sampled_frames, 33, 3)
    timestamps = []         # seconds
    angle_series = {k: [] for k in
                     ["knee_angle", "elbow_angle", "hip_angle", "hip_height", "knee_asymmetry"]}

    landmarker = _build_landmarker(model_path)
    try:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_interval == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                t = frame_idx / native_fps
                timestamp_ms = int(t * 1000)

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                if result.pose_landmarks:
                    pts = result.pose_landmarks[0]  # first detected person
                    lm = np.array([[p.x, p.y, p.z] for p in pts])
                else:
                    lm = np.full((33, 3), np.nan)

                landmarks_all.append(lm)
                timestamps.append(t)

                angles = joint_angles_for_frame(lm[:, :2])
                for k in angle_series:
                    angle_series[k].append(angles[k])

            frame_idx += 1
            if frame_idx % (frame_interval * 200) == 0:
                pct = 100 * frame_idx / max(total_frames, 1)
                print(f"  ...{pct:.0f}% processed")
    finally:
        landmarker.close()

    cap.release()

    return {
        "landmarks": np.array(landmarks_all),       # (N, 33, 3)
        "timestamps": np.array(timestamps),          # (N,)
        "angles": {k: np.array(v) for k, v in angle_series.items()},
        "native_fps": native_fps,
        "sample_fps": sample_fps,
    }


def save_pose_data(data, out_path):
    np.savez_compressed(
        out_path,
        landmarks=data["landmarks"],
        timestamps=data["timestamps"],
        native_fps=data["native_fps"],
        sample_fps=data["sample_fps"],
        **{f"angle_{k}": v for k, v in data["angles"].items()},
    )


def load_pose_data(path):
    npz = np.load(path)
    angle_keys = [k[len("angle_"):] for k in npz.files if k.startswith("angle_")]
    return {
        "landmarks": npz["landmarks"],
        "timestamps": npz["timestamps"],
        "native_fps": float(npz["native_fps"]),
        "sample_fps": float(npz["sample_fps"]),
        "angles": {k: npz[f"angle_{k}"] for k in angle_keys},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video_path")
    ap.add_argument("out_path")
    ap.add_argument("--sample-fps", type=float, default=6)
    args = ap.parse_args()

    print(f"Extracting pose from {args.video_path} at {args.sample_fps} fps...")
    data = extract_pose(args.video_path, sample_fps=args.sample_fps)
    save_pose_data(data, args.out_path)
    print(f"Saved {len(data['timestamps'])} sampled frames to {args.out_path}")
