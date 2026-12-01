"""Collect clean webcam photos across the twelve zodiac hand signs."""

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageDraw

from test_yolox_model import FONT, MODEL, PROJECT_ROOT, SealPreview

CAPTURE_MODEL = MODEL
CAPTURE_ROOT = PROJECT_ROOT / "data" / "sources" / "webcam-low-score"
WINDOW = "Ninpo Dojo | Guided sample collection"
PILOT_SAMPLES = 12
ADAPTIVE_BUDGETS = ((0.85, 16), (0.75, 30), (0.65, 55), (0.0, 90))
PRIORITY_MINIMUMS = {"rat": 75}
ANGLES = ("稍微向左转", "回到正面", "稍微向右转", "双手稍微抬高", "双手稍微放低",
          "双手稍微靠近镜头", "双手稍微远离镜头")


def view_difference(first, second):
    return float(np.mean(cv2.absdiff(first, second) > 16))


def pilot_score(expected_score, threshold):
    return expected_score if expected_score is not None and expected_score >= threshold else 0.0


def adaptive_budget(mean_score, label):
    count = next(count for minimum, count in ADAPTIVE_BUDGETS if mean_score >= minimum)
    return max(count, PRIORITY_MINIMUMS.get(label, 0))


class CaptureGate:
    """Wait for a confirmed first pose, then take one photo per stable view."""

    def __init__(self, interval):
        self.interval = interval
        self.previous = None
        self.steady_since = None
        self.matching_since = None
        self.saved_view = None
        self.saved_at = None

    def update(self, view, now, matched, expected_score, manual=False):
        if self.previous is None or view_difference(self.previous, view) > 0.025:
            self.steady_since = now
        self.previous = view
        steady = now - self.steady_since >= self.interval
        if self.saved_at is None:
            if not matched:
                self.matching_since = None
                if not manual:
                    return "waiting"
            elif self.matching_since is None:
                self.matching_since = now
            held_match = matched and now - self.matching_since >= self.interval
            return "capture" if steady and (manual or held_match) else "hold"

        if now - self.saved_at < self.interval or view_difference(self.saved_view, view) < 0.035:
            return "change"
        if not steady:
            return "hold"
        if (expected_score is None or expected_score < 0.25) and not manual:
            return "confirm"
        return "capture"

    def saved(self, now):
        self.saved_view = self.previous.copy()
        self.saved_at = now


class SessionWriter:
    def __init__(self, root, labels, threshold):
        self.root = root
        self.labels = labels
        self.threshold = threshold

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for label in self.labels:
            (self.root / label).mkdir()
        fields = ("image", "session", "captured_at", "target_label", "predicted_label",
                  "confidence", "model_result", "candidate_box_xyxy", "width", "height",
                  "manual_confirmation", "status")
        self.stream = (self.root / "manifest.csv").open("x", encoding="utf-8-sig", newline="")
        self.writer = csv.DictWriter(self.stream, fieldnames=fields)
        self.writer.writeheader()
        self.stream.flush()
        return self

    def __exit__(self, *_):
        self.stream.close()

    def write_summary(self, summaries):
        temporary = self.root / "summary.tmp"
        temporary.write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        temporary.replace(self.root / "summary.json")

    def save(self, frame, target, number, predicted, confidence, box, manual):
        path = Path(target) / f"{number:04d}.jpg"
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 96])
        if not ok:
            raise OSError("Could not encode the captured photo.")
        with (self.root / path).open("xb") as file:
            file.write(data.tobytes())
        if confidence is None or confidence < self.threshold:
            result = "miss"
        else:
            result = "match" if predicted == target else "wrong"
        height, width = frame.shape[:2]
        self.writer.writerow(dict(
            image=path.as_posix(), session=self.root.name,
            captured_at=datetime.now().astimezone().isoformat(timespec="milliseconds"),
            target_label=target, predicted_label=predicted or "",
            confidence=f"{confidence:.6f}" if confidence is not None else "",
            model_result=result, candidate_box_xyxy=" ".join(map(str, box)) if box else "",
            width=width, height=height, manual_confirmation=int(manual), status="pending_review",
        ))
        self.stream.flush()


def frame_view(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (80, 60), interpolation=cv2.INTER_AREA)


def reference_thumbnail(label):
    path = PROJECT_ROOT / "data" / "sources" / "reference" / f"{label}.jpg"
    if not path.is_file():
        return None
    with Image.open(path) as image:
        guide = image.convert("RGB")
    guide.thumbnail((144, 90))
    return guide


def show_preview(frame, detections, preview, threshold, messages, guide):
    annotated = preview.draw(frame, [row for row in detections[:1] if row[2] >= threshold])
    image = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    if image.width < 640:
        image = image.resize((640, round(image.height * 640 / image.width)))
    canvas = Image.new("RGB", (image.width, image.height + 136), "#181f2a")
    canvas.paste(image, (0, 136))
    draw = ImageDraw.Draw(canvas)
    for i, message in enumerate(messages):
        draw.text((10, 5 + i * 31), message, font=preview.font, fill="white")
    if guide is not None:
        canvas.paste(guide, (canvas.width - guide.width - 10, 10))
    cv2.imshow(WINDOW, cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
    key = cv2.waitKey(1) & 0xFF
    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        return 27
    return key


def collect(args, preview, model_labels):
    assigned = dict(zip(model_labels, preview.characters, strict=True))
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise OSError(f"Could not open camera {args.camera}. Try --camera 1.")
    session_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
    root = args.output / session_id
    try:
        with SessionWriter(root, args.labels, args.threshold) as session:
            summaries = {}
            (root / "session.json").write_text(json.dumps({
                "model": CAPTURE_MODEL.name,
                "model_version": CAPTURE_MODEL.parent.name,
                "camera": args.camera,
                "labels": args.labels,
                "fixed_samples_per_label": args.samples,
                "pilot_samples": PILOT_SAMPLES,
                "adaptive_budgets": ADAPTIVE_BUDGETS,
                "adaptive_priority_minimums": PRIORITY_MINIMUMS,
                "threshold": args.threshold,
                "minimum_interval_seconds": args.interval,
            }, indent=2) + "\n", encoding="utf-8")
            for step, target in enumerate(args.labels, 1):
                guide = reference_thumbnail(target)
                gate = CaptureGate(args.interval)
                print(f"[{step}/{len(args.labels)}] 请做 {assigned[target]} ({target})", flush=True)
                number = 0
                key = 0
                scores = []
                quota = args.samples or PILOT_SAMPLES
                summary = summaries[target] = {"character": assigned[target], "captured": 0,
                                               "pilot_mean": None, "target_count": args.samples}
                while number < quota:
                    ok, frame = camera.read()
                    if not ok:
                        raise OSError(f"Could not read from camera {args.camera}.")
                    predictions = preview.predict(frame, 0.05)
                    box, predicted, confidence = None, None, None
                    if predictions:
                        box, class_id, confidence = predictions[0]
                        predicted = model_labels[class_id]
                    expected_score = confidence if predicted == target else None
                    now = monotonic()
                    manual = key == ord(" ")
                    status = gate.update(frame_view(frame), now,
                                         expected_score is not None and expected_score >= args.threshold,
                                         expected_score, manual)
                    if status == "capture":
                        session.save(frame, target, number + 1, predicted, confidence, box, manual)
                        number += 1
                        summary["captured"] = number
                        if number <= PILOT_SAMPLES:
                            scores.append(pilot_score(expected_score, args.threshold))
                        if number == PILOT_SAMPLES:
                            mean_score = math.fsum(scores) / len(scores)
                            summary["pilot_mean"] = mean_score
                            quota = args.samples or adaptive_budget(mean_score, target)
                            summary["target_count"] = quota
                            print(f"{assigned[target]} · 试拍均分 {mean_score:.1%}"
                                  f" · 共拍 {quota} 张", flush=True)
                        session.write_summary(summaries)
                        gate.saved(monotonic())
                        status = "change"
                    prompt = {
                        "waiting": "请摆出目标手印，保持片刻",
                        "hold": "保持手印，让动作稳下来",
                        "change": f"已保存 · {ANGLES[(number - 1) % len(ANGLES)]}",
                        "confirm": "未确认 · 姿势正确时请按空格",
                    }[status]
                    if number == quota:
                        prompt = "本组完成 · 接下来请换手印" if step < len(args.labels) else "全部采集完成"
                    prediction = "未检测到" if predicted is None else f"{assigned[predicted]} {confidence:.0%}"
                    progress = f"{number}/{quota} 张"
                    if summary["target_count"] is None:
                        progress = f"试拍 {progress}"
                    elif summary["pilot_mean"] is not None:
                        progress += f" · 试拍均分 {summary['pilot_mean']:.1%}"
                    key = show_preview(frame, predictions, preview, args.threshold, (
                        f"第 {step}/{len(args.labels)} 组 · {assigned[target]}    {progress}",
                        prompt,
                        f"模型预测 · {prediction}",
                        "空格手动确认 · Q 或 Esc 保存并退出",
                    ), guide)
                    if key in (ord("q"), ord("Q"), 27):
                        return
                print(f"{assigned[target]} ({target}) · {number} 张", flush=True)
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print(f"采集目录 {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--labels", nargs="+", help="default: all signs in zodiac order")
    parser.add_argument("--samples", type=int, help="use a fixed count of at least 50 per sign")
    parser.add_argument("--interval", type=float, default=0.1, help="minimum seconds between photos")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--output", type=Path, default=CAPTURE_ROOT)
    parser.add_argument("--font", type=Path, default=FONT)
    args = parser.parse_args()
    if args.samples is not None and args.samples < 50:
        parser.error("--samples must be at least 50.")
    if not math.isfinite(args.interval) or args.interval < 0.1 or not 0.25 <= args.threshold <= 1:
        parser.error("--interval must be at least 0.1 and --threshold must be between 0.25 and 1.")
    try:
        metadata = json.loads(CAPTURE_MODEL.with_suffix(".json").read_text(encoding="utf-8"))
        model_labels = metadata["labels"]
        aliases = dict(zip(metadata["characters"], model_labels, strict=True))
        args.labels = [aliases.get(label, label) for label in args.labels or model_labels]
        if any(label not in model_labels for label in args.labels) or len(set(args.labels)) != len(args.labels):
            parser.error("Choose distinct labels from " + ", ".join(model_labels))
        preview = SealPreview(CAPTURE_MODEL, args.font)
        print(f"模型 {CAPTURE_MODEL}", flush=True)
        collect(args, preview, model_labels)
    except OSError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
