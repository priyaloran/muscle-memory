"""
Step 3: Within an "active" block, find the joint angle that oscillates the most
(that's almost certainly the exercise's primary movement) and count reps via
peak detection. Also estimate tempo (seconds/rep).
"""
import numpy as np
from scipy.signal import find_peaks


CANDIDATE_JOINTS = ["knee_angle", "elbow_angle", "hip_angle", "hip_height"]


def _smooth(series, window=3):
    if len(series) < window:
        return series
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(series, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[:len(series)]


def count_reps_for_block(pose_data, block, min_prominence_frac=0.15):
    """
    Returns dict: {"reps": int, "dominant_joint": str, "tempo_sec": float or None,
                    "duration_sec": float, "confidence": float}
    confidence is a rough 0-1 score based on how clean the periodicity is.
    """
    s, e = block["start_idx"], block["end_idx"]
    duration = block["end_time"] - block["start_time"]

    best = {"reps": 0, "dominant_joint": None, "tempo_sec": None,
            "duration_sec": duration, "confidence": 0.0}

    if e - s < 3 or duration <= 0:
        return best

    sample_fps = pose_data.get("sample_fps", 6)
    # No realistic HIIT movement exceeds ~4 reps/sec; enforce a minimum spacing
    # between detected peaks so pose-jitter noise can't masquerade as reps.
    min_distance = max(1, int(sample_fps / 4))

    best_score = -1
    for joint in CANDIDATE_JOINTS:
        raw_series = pose_data["angles"][joint][s:e + 1]
        raw_series = raw_series[~np.isnan(raw_series)]
        if len(raw_series) < 5:
            continue
        series = _smooth(raw_series, window=max(3, int(sample_fps / 2)))
        rng = np.nanmax(series) - np.nanmin(series)
        if rng < 1e-6:
            continue

        prominence = rng * min_prominence_frac
        peaks, props = find_peaks(series, prominence=prominence, distance=min_distance)
        troughs, _ = find_peaks(-series, prominence=prominence, distance=min_distance)
        # A "rep" is roughly one peak-trough cycle; use the larger of peak/trough counts
        rep_count = max(len(peaks), len(troughs))

        # score: prefer joints with clear, evenly spaced cycles (low variance in gaps)
        if rep_count >= 2:
            all_events = np.sort(np.concatenate([peaks, troughs])) if len(troughs) else peaks
            gaps = np.diff(all_events)
            regularity = 1.0 / (1.0 + np.std(gaps) / (np.mean(gaps) + 1e-6)) if len(gaps) else 0
        else:
            regularity = 0.2 if rep_count == 1 else 0.0

        # periodicity: height of the first autocorrelation peak. a joint that is
        # really driving the exercise repeats its shape every rep; one that is
        # just jittering (e.g. an elbow while you hold a dumbbell) does not.
        # rep count and raw range are NOT rewarded: noisy joints produce more
        # "peaks" and bigger swings, which used to make them win.
        centered = series - np.mean(series)
        ac = np.correlate(centered, centered, mode="full")[len(centered) - 1:]
        ac = ac / (ac[0] + 1e-9)
        ac_peaks, _ = find_peaks(ac)
        periodicity = float(ac[ac_peaks[0]]) if len(ac_peaks) else 0.0

        score = regularity * 2.0 + max(periodicity, 0.0) * 2.0 if rep_count >= 2 else regularity
        if score > best_score:
            best_score = score
            tempo = duration / rep_count if rep_count > 0 else None
            best = {
                "reps": int(rep_count),
                "dominant_joint": joint,
                "tempo_sec": round(tempo, 2) if tempo else None,
                "duration_sec": round(duration, 1),
                "confidence": round(min(regularity, 1.0), 2),
            }

    return best
