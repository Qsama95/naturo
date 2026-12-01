"""Preview the fine-tuned YOLOX-Nano checkpoint on a webcam or a photo."""

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

from naruto_gestures.background_music import background_music
from naruto_gestures.seal_overlay import SEAL_LABELS, draw_seal_rings

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL = PROJECT_ROOT / "models" / "yolox-seals-webcam-v2" / "seals.onnx"
MUSIC = PROJECT_ROOT / "assets" / "musics"
REFERENCE_ROOT = PROJECT_ROOT.parent / "naruto-coding"
FONT = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
WINDOW = "Naruto YOLOX | Q or Esc to close"


def decode_detections(predictions, scale, frame_shape, threshold):
    class_scores = predictions[:, 5:]
    classes = class_scores.argmax(axis=1)
    scores = predictions[:, 4] * class_scores.max(axis=1)
    selected = scores >= threshold
    classes, scores = classes[selected], scores[selected]
    cx, cy, width, height = (predictions[selected, :4] / scale).T
    frame_height, frame_width = frame_shape[:2]
    boxes = np.column_stack((cx - width / 2, cy - height / 2,
                             cx + width / 2, cy + height / 2))
    boxes = np.clip(boxes, 0, [frame_width - 1, frame_height - 1] * 2)
    xywh = np.column_stack((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]))
    valid = np.flatnonzero((xywh[:, 2:] > 0).all(axis=1))
    if not valid.size:
        return []
    keep = cv2.dnn.NMSBoxes(xywh[valid].tolist(), scores[valid].tolist(), 0.0, 0.45)
    return [(boxes[i].round().astype(int).tolist(), int(classes[i]), float(scores[i]))
            for i in valid[np.asarray(keep, dtype=int).reshape(-1)]]


class SealPreview:
    def __init__(self, path, font_path):
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.labels = metadata["labels"]
        self.characters = metadata["characters"]
        self.height, self.width = metadata["input_shape"][-2:]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.font = ImageFont.truetype(str(font_path), 24)
        self.score_font = self.font.font_variant(size=14)

    def predict(self, frame, threshold):
        height, width = frame.shape[:2]
        scale = min(self.width / width, self.height / height)
        resized = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
        padded = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        (output,) = self.session.run(None, {self.input_name: tensor})
        return decode_detections(output[0], scale, frame.shape, threshold)

    def annotate(self, frame, threshold):
        return self.draw(frame, self.predict(frame, threshold))

    def draw(self, frame, detections):
        if SEAL_LABELS.issuperset(self.labels):
            return draw_seal_rings(frame, detections, self.labels, self.score_font)
        return draw_detections(frame, detections, self.characters, self.font)


class ReferencePreview:
    def __init__(self, root, font):
        wrapper = root / "model" / "yolox" / "yolox_onnx.py"
        weights = wrapper.with_name("yolox_nano.onnx")
        if not weights.is_file():
            raise FileNotFoundError(weights)
        spec = importlib.util.spec_from_file_location("naruto_coding_yolox", wrapper)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.detector = module.YoloxONNX(
            model_path=str(weights),
            providers=["CPUExecutionProvider"],
        )
        with (root / "setting" / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
            self.characters = [row[1] for row in csv.reader(stream)][1:]
        self.font = font

    def annotate(self, frame, threshold):
        boxes, scores, classes = self.detector.inference(frame)
        detections = [(np.rint(box).astype(int).tolist(), int(category), float(score))
                      for box, score, category in zip(boxes, scores, classes, strict=True)
                      if score >= threshold]
        return draw_detections(frame, detections, self.characters, self.font)


def draw_detections(frame, detections, characters, font):
    if not detections:
        return frame
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    green = (45, 205, 105)
    for (left, top, right, bottom), class_id, score in detections:
        title = f"{characters[class_id]}  {score:.0%}"
        draw.rectangle((left, top, right, bottom), outline=green, width=3)
        _, _, text_width, text_height = draw.textbbox((0, 0), title, font=font, anchor="lt")
        text_left = max(0, min(left, image.width - text_width - 12))
        label_top = max(0, top - text_height - 10)
        draw.rectangle((text_left, label_top, text_left + text_width + 12,
                        label_top + text_height + 10), fill=green)
        draw.text((text_left + 6, label_top + 5), title, font=font, fill=(0, 0, 0), anchor="lt")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def render_preview(frame, threshold, preview, reference=None):
    current = preview.annotate(frame, threshold)
    if reference is None:
        return current
    panels = [current, reference.annotate(frame, threshold)]
    for index, title in enumerate(("Selected model", "naruto-coding")):
        panels[index] = cv2.copyMakeBorder(panels[index], 32, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(panels[index], title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .65,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack(panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--font", type=Path, default=FONT)
    parser.add_argument("--compare-reference", action="store_true")
    parser.add_argument("--mute", action="store_true", help="disable background music for the live preview")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")
    for path in (args.model, args.model.with_suffix(".json"), args.font):
        if not path.is_file():
            parser.error(f"Required file not found: {path}")
    preview = SealPreview(args.model, args.font)
    print(f"Model: {args.model.resolve()} | threshold: {args.threshold:.2f}", flush=True)
    reference = None
    if args.compare_reference:
        try:
            reference = ReferencePreview(REFERENCE_ROOT, preview.font)
        except OSError as error:
            parser.exit(1, f"Could not load naruto-coding from {REFERENCE_ROOT}: {error}\n")
    camera = None
    try:
        if args.image:
            with Image.open(args.image) as image:
                frame = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
            cv2.imshow(WINDOW, render_preview(frame, args.threshold, preview, reference))
            cv2.waitKey(0)
            return
        camera = cv2.VideoCapture(args.camera)
        if not camera.isOpened():
            parser.exit(1, f"Could not open camera {args.camera}. Try --camera 1.\n")
        with background_music(MUSIC, enabled=not args.mute):
            while True:
                ok, frame = camera.read()
                if not ok:
                    parser.exit(1, f"Could not read a frame from camera {args.camera}.\n")
                cv2.imshow(WINDOW, render_preview(frame, args.threshold, preview, reference))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
