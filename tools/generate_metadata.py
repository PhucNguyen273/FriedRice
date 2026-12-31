#!/usr/bin/env python3
"""Generate data/metadata.csv for Castle5000 using YOLOv8 object detection."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images-dir", default=Path("data/images"), type=Path)
    p.add_argument("--out-csv", default=Path("data/metadata.csv"), type=Path)
    p.add_argument("--model", default="yolov8s.pt", help="YOLO weights (e.g. yolov8s.pt)")
    p.add_argument("--imgsz", default=960, type=int, help="Inference size (960 catches small phones/cups)")
    p.add_argument("--conf", default=0.25, type=float, help="Confidence threshold")
    p.add_argument("--batch-size", default=16, type=int)
    return p.parse_args()


def parse_filename(stem: str) -> tuple[str, str]:
    """Parse '08_1002' -> ('08', '1002')."""
    if "_" in stem:
        hour_part, frame_part = stem.split("_", 1)
        return hour_part, frame_part
    return "0", stem


def build_description(counts: Counter[str]) -> str:
    if not counts:
        return "Indoor room view with no detected foreground objects."
    parts = [f"{cnt} {name}" if cnt == 1 else f"{cnt} {name}s" for name, cnt in counts.most_common()]
    return "Indoor scene containing " + ", ".join(parts) + "."


def main() -> int:
    args = parse_args()
    images_dir: Path = args.images_dir
    if not images_dir.is_dir():
        print(f"ERROR: images dir not found: {images_dir}", file=sys.stderr)
        return 1

    files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        print(f"ERROR: no images found in {images_dir}", file=sys.stderr)
        return 1

    print(f"Loading YOLO model {args.model} (imgsz={args.imgsz}, conf={args.conf}) ...")
    model = YOLO(args.model)
    names_map: dict[int, str] = model.names

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["imageID", "owner", "day", "hour", "frame", "class", "class_count", "description"]

    t0 = time.time()
    written = 0

    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for start in range(0, len(files), args.batch_size):
            batch_paths = files[start : start + args.batch_size]
            results = model.predict(
                source=[str(p) for p in batch_paths],
                imgsz=args.imgsz,
                conf=args.conf,
                verbose=False,
            )

            for path, res in zip(batch_paths, results):
                hour_str, frame_str = parse_filename(path.stem)
                counts: Counter[str] = Counter()
                if res.boxes is not None and res.boxes.cls is not None:
                    for cls_id in res.boxes.cls.tolist():
                        label = names_map.get(int(cls_id), str(int(cls_id)))
                        counts[label] += 1

                classes_sorted = [name for name, _ in counts.most_common()]
                writer.writerow(
                    {
                        "imageID": f"day1_Kitchen_{int(hour_str):02d}_{frame_str}",
                        "owner": "Kitchen",
                        "day": "1",
                        "hour": str(int(hour_str)),
                        "frame": frame_str,
                        "class": json.dumps(classes_sorted, ensure_ascii=False),
                        "class_count": json.dumps(dict(counts), ensure_ascii=False),
                        "description": build_description(counts),
                    }
                )
                written += 1

            if written % 500 == 0 or written == len(files):
                elapsed = round(time.time() - t0, 1)
                print(f"  [YOLO] {written}/{len(files)} images processed ({elapsed}s)")

    print(f"Done! Saved {written} rows to {args.out_csv} in {round(time.time() - t0, 1)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())