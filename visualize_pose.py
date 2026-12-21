"""
Visual sanity-check: run MediaPipe pose detection on a video and show/save
the skeleton overlay, so you can see how well it's tracking before trusting
the numbers that pose_extractor.py produces.

Usage:
    python3 visualize_pose.py input.mp4                     # live preview window, press q to quit
    python3 visualize_pose.py input.mp4 --output out.mp4     # also save annotated video
    python3 visualize_pose.py input.mp4 --output out.mp4 --no-display   # save only, no window
"""
import argparse
import cv2
import mediapipe as mp

from pose_extractor import _build_landmarker, DEFAULT_MODEL_PATH

# Standard 33-landmark BlazePose skeleton connections (mp.solutions isn't
# available in this mediapipe build, which only ships the Tasks API).
POSE_CONNECTIONS = frozenset([
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
])


def draw_landmarks(frame, landmarks_norm):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks_norm]
    for a, b in POSE_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


def visualize(video_path, output_path=None, display=True, model_path=DEFAULT_MODEL_PATH):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, native_fps, (width, height))

    landmarker = _build_landmarker(model_path)
    try:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((frame_idx / native_fps) * 1000)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            if result.pose_landmarks:
                draw_landmarks(frame, result.pose_landmarks[0])

            if writer:
                writer.write(frame)

            if display:
                cv2.imshow("MediaPipe Pose", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
    finally:
        landmarker.close()
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video_path")
    ap.add_argument("--output", default=None, help="Save annotated video to this path")
    ap.add_argument("--no-display", action="store_true", help="Don't open a live preview window")
    ap.add_argument("--model", default=DEFAULT_MODEL_PATH)
    args = ap.parse_args()

    visualize(
        args.video_path,
        output_path=args.output,
        display=not args.no_display,
        model_path=args.model,
    )
