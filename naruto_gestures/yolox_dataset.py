"""Convert whole-seal box annotations to the COCO layout YOLOX expects."""

import csv
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .labels import LABELS

SPLITS = {"train": "train2017", "val": "val2017", "test": "test2017"}
CATEGORIES = [
    {"id": index + 1, "name": label, "character": character}
    for index, (label, character) in enumerate(zip(LABELS[:-1], "子丑寅卯辰巳午未申酉戌亥", strict=True))
]
CATEGORY_IDS = {category["name"]: category["id"] for category in CATEGORIES}


def _read_manifest(path, *, lucas):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = ({"relative_path", "upstream_split", "label", "upstream_annotation"} if lucas
                    else {"image", "split", "participant", "label", "box"})
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected columns {', '.join(sorted(required))}")
        for line, row in enumerate(reader, 2):
            if any(row[key] is None for key in required):
                raise ValueError(f"{path}:{line}: incomplete row")
            if lucas:
                # The upstream detector uses a different category order.
                coordinates = row["upstream_annotation"].strip().split(maxsplit=1)
                if len(coordinates) != 2:
                    raise ValueError(f"{path}:{line}: expected one upstream YOLO box")
                yield row["relative_path"], row["upstream_split"], "", row["label"], coordinates[1]
            else:
                participant = row["participant"].strip()
                if not participant:
                    raise ValueError(f"{path}:{line}: participant is required")
                yield row["image"], row["split"], participant, row["label"], row["box"]


def _pixel_box(coordinates, width, height):
    x, y, w, h = map(float, coordinates.split())
    if not all(math.isfinite(value) for value in (x, y, w, h)) or not (
        0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
    ):
        raise ValueError("expected normalized center x, center y, width and height")
    left, top = max(0, x - w / 2), max(0, y - h / 2)
    right, bottom = min(1, x + w / 2), min(1, y + h / 2)
    return [left * width, top * height, (right - left) * width, (bottom - top) * height]


def prepare_dataset(output, *, lucas_manifest=None, manifest=None):
    """Write all three splits, publishing only a complete dataset."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Dataset already exists: {output}")
    sources = [(Path(path).resolve(), lucas) for path, lucas in (
        (lucas_manifest, True), (manifest, False)
    ) if path is not None]
    data = {split: {"info": {}, "images": [], "annotations": [], "categories": CATEGORIES}
            for split in SPLITS}
    participant_splits = {}
    seen = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / "dataset"
        (staging / "annotations").mkdir(parents=True)
        for folder in SPLITS.values():
            (staging / folder).mkdir()
        for source, lucas in sources:
            for relative, split, participant, label, coords in _read_manifest(source, lucas=lucas):
                if split not in SPLITS or label not in LABELS:
                    raise ValueError(f"{source}: unknown split or label for {relative}: {split}, {label}")
                if participant and participant_splits.setdefault(participant, split) != split:
                    raise ValueError(f"{source}: participant {participant} appears in multiple splits")
                image_path = (source.parent / relative).resolve()
                if not image_path.is_relative_to(source.parent) or image_path in seen:
                    raise ValueError(f"{source}: invalid or duplicate image path: {relative}")
                seen.add(image_path)
                with Image.open(image_path) as image:
                    width, height = image.size
                    if image.getexif().get(274, 1) != 1:
                        raise ValueError(f"{image_path}: materialize EXIF orientation before labeling")
                part = data[split]
                image_id = len(part["images"]) + 1
                filename = f"{image_id:06d}{image_path.suffix.lower()}"
                part["images"].append({"id": image_id, "file_name": filename,
                                       "width": width, "height": height})
                if label == "none":
                    if coords.strip():
                        raise ValueError(f"{image_path}: background rows must have an empty box")
                else:
                    try:
                        box = _pixel_box(coords, width, height)
                    except ValueError as error:
                        raise ValueError(f"{image_path}: invalid box: {coords!r}") from error
                    part["annotations"].append({
                        "id": len(part["annotations"]) + 1, "image_id": image_id,
                        "category_id": CATEGORY_IDS[label], "bbox": box,
                        "area": box[2] * box[3], "iscrowd": 0,
                    })
                shutil.copyfile(image_path, staging / SPLITS[split] / filename)
        for split, folder in SPLITS.items():
            if not data[split]["annotations"]:
                raise ValueError(f"Split {split} needs labeled hand-seal images")
            (staging / "annotations" / f"instances_{folder}.json").write_text(
                json.dumps(data[split]) + "\n", encoding="utf-8"
            )
        staging.rename(output)
    return {split: (len(part["images"]), len(part["images"]) - len(part["annotations"]))
            for split, part in data.items()}
