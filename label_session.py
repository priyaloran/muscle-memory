"""
Bootstrap / correct the closed-vocabulary reference library.

Run this against your first session (or any session with "unknown" blocks) to
manually confirm/assign exercise names. This is how the classifier gets smarter
over time — every labeled block becomes a new reference example.

Usage:
    python3 label_session.py sessions/_pose_cache/my_session_pose.npz path/to/session.mp4
"""
import argparse
import cv2
import os

from pose_extractor import load_pose_data
from segmenter import segment_active_rest
from rep_counter import count_reps_for_block
from feature_extractor import extract_block_features
from classifier import classify_block, add_reference_example


def preview_block(video_path, block, out_path="/tmp/block_preview.jpg"):
    cap = cv2.VideoCapture(video_path)
    mid_time = (block["start_time"] + block["end_time"]) / 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(mid_time * fps))
    ret, frame = cap.read()
    cap.release()
    if ret:
        cv2.imwrite(out_path, frame)
        return out_path
    return None


def main(pose_path, video_path):
    pose_data = load_pose_data(pose_path)
    blocks = segment_active_rest(pose_data)
    active_blocks = [b for b in blocks if b["type"] == "active"]

    print(f"Found {len(active_blocks)} active blocks. Labeling each one.\n"
          f"A preview frame will be saved to /tmp/block_preview.jpg for each block — "
          f"open it to see what's happening.\n")

    for i, block in enumerate(active_blocks):
        rep_info = count_reps_for_block(pose_data, block)
        raw_features = extract_block_features(pose_data, block, rep_info)
        current_guess, confidence, distance = classify_block(raw_features)

        preview = preview_block(video_path, block)
        duration = round(block["end_time"] - block["start_time"], 1)

        print(f"--- Block {i+1}/{len(active_blocks)} "
              f"({block['start_time']:.0f}s - {block['end_time']:.0f}s, {duration}s, "
              f"~{rep_info['reps']} reps detected) ---")
        if preview:
            print(f"  preview frame: {preview}")
        if current_guess:
            print(f"  current best guess: {current_guess} (confidence {confidence})")

        name = input("  Exercise name (blank to skip, 'q' to quit): ").strip().lower()
        if name == "q":
            break
        if name:
            add_reference_example(name, raw_features, source="manual")
            print(f"  -> added '{name}' to reference library.\n")
        else:
            print("  skipped.\n")

    print("Done. Re-run build_session.py to reclassify with the updated library.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pose_npz_path")
    ap.add_argument("video_path")
    args = ap.parse_args()
    main(args.pose_npz_path, args.video_path)
