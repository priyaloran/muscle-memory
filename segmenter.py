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
    # frames where pose detection failed are NaN; fill them from their
    # neighbours so they don't read as "rest" (NaN > threshold is False)
    nan = np.isnan(mag)
    if nan.any() and (~nan).any():
        mag[nan] = np.interp(np.flatnonzero(nan), np.flatnonzero(~nan), mag[~nan])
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
    carry = None  # (start_idx, start_t) of too-short blocks at the very start
    for start_idx, end_idx, active in blocks:
        if carry is not None and not result:
            start_idx = carry[0]
        start_t = timestamps[start_idx]
        end_t = timestamps[end_idx]
        duration = end_t - start_t
        min_dur = min_block_seconds if active else min_rest_seconds
        if duration < min_dur and not result:
            # a too-short FIRST block has nothing before it to merge into, so
            # carry it forward into the next block instead of letting it become
            # the anchor that swallows everything after it
            carry = (start_idx, start_t)
            continue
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
    if not result and blocks:
        # every block was short (e.g. a very short clip): return one block
        # labelled by whichever state covers more of the clip
        n_active = sum(e - s + 1 for s, e, a in blocks if a)
        n_total = sum(e - s + 1 for s, e, a in blocks)
        result.append({
            "type": "active" if n_active * 2 >= n_total else "rest",
            "start_idx": blocks[0][0], "end_idx": blocks[-1][1],
            "start_time": timestamps[blocks[0][0]], "end_time": timestamps[blocks[-1][1]],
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
