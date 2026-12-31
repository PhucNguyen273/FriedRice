#!/usr/bin/env python3
"""Enrich data/metadata.csv with natural-language VLM scene captions (BLIP)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

CSV_PATH = Path("data/metadata.csv")
IMAGES_DIR = Path("data/images")
MODEL_ID = "Salesforce/blip-image-captioning-base"
BATCH_SIZE = 16


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {CSV_PATH}; run generate_metadata.py first.")

    rows = list(csv.DictReader(CSV_PATH.open("r", encoding="utf-8")))
    fieldnames = ["imageID", "owner", "day", "hour", "frame", "class", "class_count", "description"]

    print(f"Loading VLM captioner {MODEL_ID} on CPU...")
    processor = BlipProcessor.from_pretrained(MODEL_ID)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_ID)
    model.eval()

    t0 = time.time()
    total = len(rows)

    for start in range(0, total, BATCH_SIZE):
        batch_rows = rows[start : start + BATCH_SIZE]
        pil_images: list[Image.Image] = []
        valid_positions: list[int] = []

        for idx_in_batch, row in enumerate(batch_rows):
            filename = f"{int(row['hour']):02d}_{row['frame']}.jpg"
            img_path = IMAGES_DIR / filename
            if img_path.exists():
                pil_images.append(Image.open(img_path).convert("RGB"))
                valid_positions.append(idx_in_batch)

        if not pil_images:
            continue

        inputs = processor(images=pil_images, return_tensors="pt")
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=36, num_beams=2)
        captions = processor.batch_decode(out_ids, skip_special_tokens=True)

        for pos, caption in zip(valid_positions, captions):
            row = batch_rows[pos]
            clean_cap = caption.strip().capitalize()
            if clean_cap and not clean_cap.endswith("."):
                clean_cap += "."
            counts = json.loads(row["class_count"])
            obj_summary = ", ".join(f"{v} {k}" for k, v in counts.items())
            row["description"] = f"{clean_cap} [Objects: {obj_summary}]" if obj_summary else clean_cap

        done = min(start + BATCH_SIZE, total)
        if done % 320 == 0 or done == total:
            print(f"  [BLIP] {done}/{total} captioned ({round(time.time() - t0, 1)}s)")

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done! Updated descriptions for {total} images in {round(time.time() - t0, 1)}s")


if __name__ == "__main__":
    main()