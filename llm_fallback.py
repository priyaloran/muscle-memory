"""
Step 5b: For blocks the closed-vocabulary classifier flags as "unknown",
pull a few representative frames and ask Claude to name the movement.

Requires: pip install anthropic, and an ANTHROPIC_API_KEY environment variable.
"""
import os
import base64
import cv2

try:
    import anthropic
except ImportError:
    anthropic = None

PROMPT = (
    "This image is one frame from a fitness class video (HIIT / bootcamp-style class). "
    "Identify the exercise being performed using a short, standard exercise name "
    "(e.g. 'burpee', 'mountain climbers', 'squat jump', 'high knees', 'plank shoulder taps'). "
    "Respond with ONLY the exercise name, lowercase, nothing else. "
    "If you genuinely cannot tell, respond with 'unclear'."
)


def grab_representative_frames(video_path, block, n_frames=3):
    """Pull n_frames evenly spaced frames from the block's time range, return as JPEG bytes list."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    start_frame = int(block["start_time"] * fps)
    end_frame = int(block["end_time"] * fps)

    frames = []
    positions = [start_frame + i * (end_frame - start_frame) // (n_frames + 1)
                 for i in range(1, n_frames + 1)]
    for pos in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, pos))
        ret, frame = cap.read()
        if ret:
            ok, buf = cv2.imencode(".jpg", frame)
            if ok:
                frames.append(buf.tobytes())
    cap.release()
    return frames


def label_block_with_llm(video_path, block, model="claude-sonnet-4-6"):
    """
    Returns a lowercase exercise name string, or 'unclear' if the model can't tell,
    or None if the API isn't configured / call failed.
    """
    if anthropic is None:
        print("  [llm_fallback] `anthropic` package not installed — skipping. "
              "pip install anthropic")
        return None
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("  [llm_fallback] ANTHROPIC_API_KEY not set — skipping.")
        return None

    frames = grab_representative_frames(video_path, block)
    if not frames:
        return None

    client = anthropic.Anthropic(api_key=api_key)
    content = [{"type": "text", "text": PROMPT}]
    for jpg_bytes in frames:
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.b64encode(jpg_bytes).decode(),
            },
        })

    try:
        resp = client.messages.create(
            model=model,
            max_tokens=20,
            messages=[{"role": "user", "content": content}],
        )
        text = "".join(b.text for b in resp.content if b.type == "text").strip().lower()
        return text
    except Exception as e:
        print(f"  [llm_fallback] API call failed: {e}")
        return None
