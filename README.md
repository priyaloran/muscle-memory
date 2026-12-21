# Nike Workout Tracker

Turns a 45–60 min HIIT/bootcamp video into a structured, searchable session record:
which exercises you did, how long each lasted, rep counts, tempo, and cycle number —
without ever needing the routine to be published anywhere.

## How it works

```
video.mp4
   │
   ▼
[1] pose_extractor.py   → per-frame body joint positions (MediaPipe)
   │
   ▼
[2] segmenter.py        → splits the session into "active" vs "rest" blocks
   │                       based on overall body movement
   ▼
[3] rep_counter.py      → for each active block, finds the joint that's
   │                       oscillating (knee/elbow/hip/hip-height) and
   │                       counts reps via peak detection
   ▼
[4] classifier.py       → matches the block's movement pattern against your
   │                       personal reference library (closed vocabulary)
   │
   ├─ known exercise ──────────────► labeled directly
   │
   └─ no confident match ──► llm_fallback.py → asks Claude to name it from
                              a few frames, and (optionally) adds it to your
                              reference library for next time
   │
   ▼
sessions/<name>.json    → full structured session record
```

## One-time setup

```bash
pip install -r requirements.txt
./download_model.sh        # fetches the MediaPipe pose model (~30MB)
export ANTHROPIC_API_KEY=sk-...   # only needed if you want the LLM fallback
```

## Bootstrapping your exercise vocabulary

The closed-vocabulary classifier starts out empty, so the first session (or two)
will come back mostly "unknown" / LLM-labeled. Use `label_session.py` to review
and confirm labels — every confirmed label becomes a reference example, so
accuracy improves each time you use it:

```bash
python3 build_session.py my_session.mp4          # first pass, mostly unknowns
python3 label_session.py sessions/_pose_cache/my_session_pose.npz my_session.mp4
python3 build_session.py my_session.mp4           # re-run, now classifies correctly
```

After 3–5 labeled sessions covering your usual Nike-class moves (burpees, mountain
climbers, squat jumps, high knees, plank variations, etc.), most future sessions
should classify automatically with no LLM calls needed.

## Day-to-day usage

```bash
python3 build_session.py path/to/session.mp4
```

This writes `sessions/<session_name>.json`, e.g.:

```json
{
  "session_id": "2026_08_02_class",
  "total_duration_sec": 2731.4,
  "blocks": [
    {"type": "active", "exercise": "burpee", "cycle": 1,
     "start_time": 42.0, "end_time": 82.5, "duration_sec": 40.5,
     "reps": 18, "tempo_sec_per_rep": 2.25, "classification_confidence": 0.87},
    {"type": "rest", "start_time": 82.5, "end_time": 97.0, "duration_sec": 14.5},
    ...
  ],
  "summary": {
    "unique_exercises": 9,
    "exercise_breakdown": {
      "burpee": {"total_sets": 3, "total_reps": 51, "total_sec": 118.0}
    }
  }
}
```

Query your history:

```bash
python3 query_sessions.py --list
python3 query_sessions.py --exercise burpee
python3 query_sessions.py --trend burpee
```

## Tuning notes (expect to adjust these against real footage)

- **`segmenter.py` → `rest_threshold_pct`**: how much overall body movement counts
  as "active." If rest periods are getting flagged as active (or vice versa), adjust
  this or `min_block_seconds`.
- **`rep_counter.py` → `min_prominence_frac`**: how big a joint-angle swing counts
  as one rep cycle. Lower it if reps are being missed, raise it if noise is being
  counted as reps.
- **`classifier.py` → `UNKNOWN_DISTANCE_THRESHOLD`**: how strict the closed-vocab
  match needs to be before falling back to the LLM. Lower = more LLM calls but fewer
  misclassifications; higher = the reverse.
- **Camera angle matters.** A side-on, full-body, fixed shot gives MediaPipe the
  cleanest signal. Try to keep your whole body in frame for the whole session.

## Extending it

- `feature_extractor.py` is where you'd add more descriptive features (e.g. arm
  symmetry, jump height, plank stillness duration) if you want finer-grained
  classification between similar-looking moves.
- `models/` can hold the `lite`/`full`/`heavy` MediaPipe variants — heavier models
  are slower but track joints more reliably, worth it if lite is misfiring often.
- Session storage is just flat JSON files for now; if your library grows large,
  swap `query_sessions.py` for a small SQLite-backed version without changing
  the JSON schema.

## Notes on this prototype

This was built and logic-tested (segmentation, rep counting, classification) using
synthetic pose data, since no real workout footage was available during development.
The pipeline runs end-to-end without errors, but the tunable thresholds above will
almost certainly need adjustment once you run it against your actual Nike class
recordings — treat the first couple of sessions as calibration, not final data.
