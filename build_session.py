"""
Main pipeline: video -> pose extraction -> segmentation -> rep counting ->
classification (closed vocab, LLM fallback for unknowns) -> session JSON.

Usage:
    python3 build_session.py path/to/session.mp4
    python3 build_session.py path/to/session.mp4 --no-llm   # skip LLM fallback, just mark "unknown"
"""
import argparse
import json
import os
from datetime import datetime

from pose_extractor import extract_pose, save_pose_data
from segmenter import segment_active_rest
from rep_counter import count_reps_for_block
from feature_extractor import extract_block_features
from classifier import classify_block, add_reference_example
from llm_fallback import label_block_with_llm

SESSIONS_DIR = os.path.join(os.path.dirname(__file__), "sessions")
POSE_CACHE_DIR = os.path.join(os.path.dirname(__file__), "sessions", "_pose_cache")


def build_session(video_path, sample_fps=6, use_llm=True, auto_add_llm_labels=True, model_path=None):
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    os.makedirs(POSE_CACHE_DIR, exist_ok=True)

    print(f"[1/4] Extracting pose landmarks from {video_path} ...")
    kwargs = {"sample_fps": sample_fps}
    if model_path:
        kwargs["model_path"] = model_path
    pose_data = extract_pose(video_path, **kwargs)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    cache_path = os.path.join(POSE_CACHE_DIR, f"{base_name}_pose.npz")
    save_pose_data(pose_data, cache_path)
    print(f"      cached pose data -> {cache_path}")

    print("[2/4] Segmenting into active/rest blocks ...")
    blocks = segment_active_rest(pose_data)
    active_blocks = [b for b in blocks if b["type"] == "active"]
    print(f"      found {len(active_blocks)} active blocks, "
          f"{len(blocks) - len(active_blocks)} rest blocks")

    print("[3/4] Counting reps and classifying each active block ...")
    exercises = []
    cycle_counter = {}  # name -> how many times seen, for "cycle" numbering

    for i, block in enumerate(blocks):
        if block["type"] == "rest":
            exercises.append({
                "type": "rest",
                "start_time": round(block["start_time"], 1),
                "end_time": round(block["end_time"], 1),
                "duration_sec": round(block["end_time"] - block["start_time"], 1),
            })
            continue

        rep_info = count_reps_for_block(pose_data, block)
        raw_features = extract_block_features(pose_data, block, rep_info)

        label, confidence, distance = classify_block(raw_features)

        if label is None and use_llm:
            print(f"      block {i} ({rep_info['duration_sec']}s) not in vocab, asking LLM ...")
            llm_label = label_block_with_llm(video_path, block)
            if llm_label and llm_label != "unclear":
                label = llm_label
                confidence = None  # LLM call, not a distance-based score
                if auto_add_llm_labels:
                    add_reference_example(label, raw_features, source="llm")
            else:
                label = "unknown"

        if label is None:
            label = "unknown"

        cycle_counter[label] = cycle_counter.get(label, 0) + 1

        exercises.append({
            "type": "active",
            "exercise": label,
            "cycle": cycle_counter[label],
            "start_time": round(block["start_time"], 1),
            "end_time": round(block["end_time"], 1),
            "duration_sec": rep_info["duration_sec"],
            "reps": rep_info["reps"],
            "tempo_sec_per_rep": rep_info["tempo_sec"],
            "dominant_joint": rep_info["dominant_joint"],
            "classification_confidence": confidence,
        })

    print("[4/4] Assembling session record ...")
    session = {
        "session_id": base_name,
        "video_path": os.path.abspath(video_path),
        "recorded_at": datetime.now().isoformat(timespec="minutes"),
        "sample_fps": sample_fps,
        "total_duration_sec": round(pose_data["timestamps"][-1], 1) if len(pose_data["timestamps"]) else 0,
        "blocks": exercises,
        "summary": summarize(exercises),
    }

    out_path = os.path.join(SESSIONS_DIR, f"{base_name}.json")
    with open(out_path, "w") as f:
        json.dump(session, f, indent=2)

    print(f"\nSession saved -> {out_path}")
    return session


def summarize(exercises):
    active = [e for e in exercises if e["type"] == "active"]
    names = {}
    for e in active:
        names.setdefault(e["exercise"], {"total_sets": 0, "total_reps": 0, "total_sec": 0.0})
        names[e["exercise"]]["total_sets"] += 1
        names[e["exercise"]]["total_reps"] += e["reps"] or 0
        names[e["exercise"]]["total_sec"] += e["duration_sec"]
    for v in names.values():
        v["total_sec"] = round(v["total_sec"], 1)
    return {
        "unique_exercises": len(names),
        "total_active_blocks": len(active),
        "exercise_breakdown": names,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video_path")
    ap.add_argument("--sample-fps", type=float, default=6)
    ap.add_argument("--no-llm", action="store_true", help="skip LLM fallback for unknown blocks")
    ap.add_argument("--model-path", type=str, default=None,
                     help="path to a MediaPipe pose_landmarker .task file (default: models/pose_landmarker_lite.task)")
    args = ap.parse_args()

    build_session(args.video_path, sample_fps=args.sample_fps, use_llm=not args.no_llm,
                   model_path=args.model_path)
