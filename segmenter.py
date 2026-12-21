"""
Step 2: Turn the continuous pose time series into discrete blocks:
active (doing an exercise) vs rest, using overall body movement magnitude.
"""
import numpy as np


def movement_magnitude(landmarks):
    """
    landmarks: (N, 33, 3)
    Returns per-frame magnitude of movement (frame-to-frame displacement,
    averaged across visible landmarks). Length N (first frame = 0).
    """
    diffs = np.diff(landmarks[:, :, :2], axis=0)  # (N-1, 33, 2)
    per_frame = np.nanmean(np.linalg.norm(diffs, axis=2), axis=1)  # (N-1,)
    return np.concatenate([[0.0], per_frame])


def winsorize(signal, cap_pct=90):
    """
    Cap extreme spikes (e.g. camera being picked up/set down) at a percentile
    ceiling so a couple of huge frames don't dominate the active/rest threshold.
    Real exercise motion is far more sustained than a 1-2 frame camera jolt.
    """
    if len(signal) == 0:
        return signal
    cap = np.nanpercentile(signal, cap_pct)
    return np.clip(signal, None, cap)


def smooth(signal, window=5):
    if len(signal) < window:
        return signal
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(signal, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[:len(signal)]


def segment_active_rest(pose_data, rest_threshold_pct=25, min_block_seconds=10, min_rest_seconds=6,
                         spike_cap_pct=90):
    """
    Returns a list of blocks: [{"type": "active"|"rest", "start_time":..., "end_time":...,
                                 "start_idx":..., "end_idx":...}]

    min_block_seconds/min_rest_seconds default to 10s/6s rather than something tighter
    because individual reps within one continuous exercise still cause the raw movement
    signal to oscillate — without a reasonably long minimum, that oscillation gets
    mis-segmented as alternating active/rest blocks instead of one exercise block.
    """
    landmarks = pose_data["landmarks"]
    timestamps = pose_data["timestamps"]
    sample_fps = pose_data["sample_fps"]

    mag = movement_magnitude(landmarks)
    mag = winsorize(mag, cap_pct=spike_cap_pct)
    # Heavier smoothing window (~1.5s) than a single rep cycle, so per-rep
    # oscillation gets averaged out and only true activity/rest transitions remain.
    mag_smooth = smooth(mag, window=max(3, int(sample_fps * 1.5)))

    valid = mag_smooth[~np.isnan(mag_smooth)]
    threshold = np.percentile(valid, rest_threshold_pct) if len(valid) else 0

    is_active = mag_smooth > threshold

    # Merge into contiguous blocks
    blocks = []
    start_idx = 0
    current = is_active[0]
    for i in range(1, len(is_active)):
        if is_active[i] != current:
            blocks.append((start_idx, i - 1, current))
            start_idx = i
            current = is_active[i]
    blocks.append((start_idx, len(is_active) - 1, current))

    # Drop tiny blocks by merging into neighbors, then filter by min duration
    result = []
    for start_idx, end_idx, active in blocks:
        start_t = timestamps[start_idx]
        end_t = timestamps[end_idx]
        duration = end_t - start_t
        min_dur = min_block_seconds if active else min_rest_seconds
        if duration < min_dur and result:
            # merge into previous block (extend it), keep previous block's type
            prev = result[-1]
            prev["end_idx"] = end_idx
            prev["end_time"] = end_t
        else:
            result.append({
                "type": "active" if active else "rest",
                "start_idx": start_idx,
                "end_idx": end_idx,
                "start_time": start_t,
                "end_time": end_t,
            })

    # Second pass: merge consecutive blocks of the same type (can happen after merging tiny ones)
    merged = []
    for b in result:
        if merged and merged[-1]["type"] == b["type"]:
            merged[-1]["end_idx"] = b["end_idx"]
            merged[-1]["end_time"] = b["end_time"]
        else:
            merged.append(b)

    return merged
