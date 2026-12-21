#!/bin/bash
# One-time download of the MediaPipe Pose Landmarker model.
# "lite" is fastest/least accurate, "full" is a good middle ground, "heavy" is most accurate/slowest.
# Swap the URL below if you want a different variant.
set -e
mkdir -p models
URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
OUT="models/pose_landmarker_lite.task"

echo "Downloading pose landmarker model to $OUT ..."
curl -L -o "$OUT" "$URL"
echo "Done. ($(du -h "$OUT" | cut -f1))"
echo ""
echo "For higher accuracy (slower), you can instead grab the 'full' or 'heavy' variant:"
echo "  full:  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
echo "  heavy: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
echo "Save whichever you pick as models/pose_landmarker_lite.task, or pass --model-path to build_session.py"
