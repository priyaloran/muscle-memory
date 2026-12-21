"""
Step 5a: Closed-vocabulary classification via nearest-neighbor against a
reference library you build up over time (vocab_library/reference.json).

Each entry: {"name": "burpee", "features": [...], "source": "manual"|"llm"}

If the nearest match is farther than UNKNOWN_DISTANCE_THRESHOLD away,
the block is classified as "unknown" and should be handed to the LLM fallback.
"""
import json
import os
import numpy as np
from feature_extractor import normalize_features, FEATURE_NAMES

REFERENCE_PATH = os.path.join(os.path.dirname(__file__), "vocab_library", "reference.json")
UNKNOWN_DISTANCE_THRESHOLD = 0.9  # tune as you collect more labeled examples


def load_reference_library():
    if not os.path.exists(REFERENCE_PATH):
        return []
    with open(REFERENCE_PATH) as f:
        return json.load(f)


def save_reference_library(entries):
    os.makedirs(os.path.dirname(REFERENCE_PATH), exist_ok=True)
    with open(REFERENCE_PATH, "w") as f:
        json.dump(entries, f, indent=2)


def add_reference_example(name, raw_feature_vec, source="manual"):
    entries = load_reference_library()
    entries.append({"name": name, "features": raw_feature_vec, "source": source})
    save_reference_library(entries)


def classify_block(raw_feature_vec):
    """
    Returns (label, confidence, distance). label is None if below confidence
    threshold -> caller should route to LLM fallback.
    """
    entries = load_reference_library()
    if not entries:
        return None, 0.0, None

    query = normalize_features(raw_feature_vec)
    best_name, best_dist = None, float("inf")
    for entry in entries:
        ref = normalize_features(entry["features"])
        dist = np.linalg.norm(query - ref)
        if dist < best_dist:
            best_dist = dist
            best_name = entry["name"]

    if best_dist > UNKNOWN_DISTANCE_THRESHOLD:
        return None, 0.0, best_dist

    confidence = max(0.0, 1.0 - best_dist / UNKNOWN_DISTANCE_THRESHOLD)
    return best_name, round(confidence, 2), round(best_dist, 3)
