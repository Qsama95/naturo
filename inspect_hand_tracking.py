"""Preview the experimental hand crop without loading a gesture classifier."""

from pathlib import Path
from time import monotonic_ns

import cv2
import mediapipe as mp

PROJECT_ROOT = Path(__file__).resolve().parent
TRACKER_MODEL = PROJECT_ROOT / "models" / "hand-tracking-eval" / "hand_landmarker.task"
CAMERA = 0
# Set to Path(r"C:\path\to\photo.jpg") to inspect a saved image.
IMAGE = None


def crop_bounds(hands, width, height):
    if not hands:
        return None
    points = [point for hand in hands for point in hand]
    left, right = min(p.x for p in points) * width, max(p.x for p in points) * width
    top, bottom = min(p.y for p in points) * height, max(p.y for p in points) * height
    # A single detected hand can anchor the crop when the other is occluded.
    half = max(right - left, bottom - top)
    x, y = (left + right) / 2, (top + bottom) / 2
    return (max(0, round(x - half)), max(0, round(y - half)),
            min(width, round(x + half)), min(height, round(y + half)))


def draw_preview(frame, hands):
    height, width = frame.shape[:2]
    bounds = crop_bounds(hands, width, height)
    if bounds is not None:
        x1, y1, x2, y2 = bounds
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 230, 60), 2)
        for hand in hands:
            for point in hand:
                cv2.circle(frame, (round(point.x * width), round(point.y * height)),
                           2, (40, 180, 255), -1)
    caption = f"Detected hands: {len(hands)} | Q or Esc to exit"
    cv2.putText(frame, caption, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 230, 60), 2)
    return frame


def tracker_options(mode):
    if not TRACKER_MODEL.is_file():
        raise FileNotFoundError(f"MediaPipe model missing: {TRACKER_MODEL}")
    return mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(TRACKER_MODEL)),
        running_mode=mode,
        num_hands=2,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25,
    )


def tracker_image(frame):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def main():
    modes = mp.tasks.vision.RunningMode
    options = tracker_options(modes.IMAGE if IMAGE is not None else modes.VIDEO)
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as tracker:
        if IMAGE is not None:
            frame = cv2.imread(str(IMAGE))
            if frame is None:
                raise ValueError(f"Could not read image: {IMAGE}")
            hands = tracker.detect(tracker_image(frame)).hand_landmarks
            cv2.imshow("Hand crop preview", draw_preview(frame, hands))
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            return

        camera = cv2.VideoCapture(CAMERA)
        try:
            if not camera.isOpened():
                raise ValueError(f"Could not open camera {CAMERA}")
            timestamp = -1
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise ValueError("Could not read a camera frame")
                timestamp = max(timestamp + 1, monotonic_ns() // 1_000_000)
                hands = tracker.detect_for_video(tracker_image(frame), timestamp).hand_landmarks
                cv2.imshow("Hand crop preview", draw_preview(frame, hands))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty("Hand crop preview", cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
