from time import monotonic
from uuid import uuid4

def run_camera(args, *, cropper=None):
    import cv2

    collecting = args.command == "collect"
    recorded = 0
    recording = False
    next_capture = 0.0
    if collecting:
        folder = args.data / args.label / uuid4().hex[:12]
    else:
        import torch
        from PIL import Image

        from .model import classify, image_transform, load_model

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        model = load_model(args.checkpoint)
        transform = image_transform()

    camera = cv2.VideoCapture(args.camera)
    window = "Ninpo Dojo | Space: record/pause | Q: exit"
    try:
        if not camera.isOpened():
            raise ValueError(f"Could not open camera {args.camera}.")
        while True:
            ok, frame = camera.read()
            if not ok:
                raise ValueError("Could not read a camera frame.")
            if collecting:
                now = monotonic()
                if recording and now >= next_capture:
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / f"{recorded + 1:04d}.jpg"
                    ok, buffer = cv2.imencode(".jpg", frame)
                    if not ok:
                        raise ValueError("Could not encode the camera frame.")
                    path.write_bytes(buffer.tobytes())
                    recorded += 1
                    next_capture = now + args.interval
                    if recorded >= args.samples:
                        break
                status = "Recording" if recording else "Paused"
                caption = f"{args.label}: {recorded}/{args.samples} | {status}"
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                if cropper is not None:
                    image = cropper(image)
                tensor = transform(image)
                label, score, _ = classify(model, tensor, args.threshold)
                caption = f"{label} ({score:.0%})"
            cv2.putText(frame, caption, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (40, 240, 40), 2)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xff
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if collecting and key == ord(" "):
                recording = not recording
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if collecting and recorded:
            print(f"Saved {recorded} images to {folder}")
