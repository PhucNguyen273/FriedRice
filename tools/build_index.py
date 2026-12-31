#!/usr/bin/env python3
"""Offline pipeline: images -> CLIP embeddings -> FAISS index + ids.json + thumbnails.

Usage:
    # Full build (base index + thumbnails):
    python tools/build_index.py --images-dir /path/to/Castle_5000 --out-dir data

    # Build 2nd-stage rerank embeddings only (keeps existing index.faiss & thumbs/):
    python tools/build_index.py --images-dir /path/to/Castle_5000 --out-dir data --rerank-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import faiss
import numpy as np
import open_clip
import torch
from PIL import Image

faiss.omp_set_num_threads(1)
torch.set_num_threads(1)

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--out-dir", default=Path("data"), type=Path)
    p.add_argument("--model", default="ViT-B-32")
    p.add_argument("--pretrained", default="laion2b_s34b_b79k")
    p.add_argument("--rerank-only", action="store_true", help="Only build data/embeddings_rerank.npy")
    p.add_argument("--rerank-model", default="ViT-L-14")
    p.add_argument("--rerank-pretrained", default="laion2b_s32b_b82k")
    p.add_argument("--batch-size", default=64, type=int)
    p.add_argument("--thumb-size", default=320, type=int, help="long edge, px")
    p.add_argument("--device", default=None, help="cpu | mps | cuda (default: auto)")
    p.add_argument(
        "--expected-count",
        default=5000,
        type=int,
        help="warn (not fail) if the number of images differs",
    )
    return p.parse_args()


def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def make_thumbnail(src_path: Path, dst_path: Path, long_edge: int) -> None:
    with Image.open(src_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = long_edge / max(w, h)
        if scale < 1:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst_path, format="JPEG", quality=85, optimize=True)


def build_rerank_embeddings(args: argparse.Namespace, device: str) -> int:
    out_dir: Path = args.out_dir
    ids_path = out_dir / "ids.json"
    if not ids_path.exists():
        print(f"ERROR: {ids_path} not found. Run full build first.", file=sys.stderr)
        return 1

    ids: list[str] = json.loads(ids_path.read_text(encoding="utf-8"))
    print(f"Loading rerank model {args.rerank_model} ({args.rerank_pretrained}) on {device} ...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.rerank_model, pretrained=args.rerank_pretrained, device=device
    )
    model.eval()

    embeddings: list[np.ndarray] = []
    batch_imgs: list[torch.Tensor] = []
    t0 = time.time()

    def flush_batch() -> None:
        if not batch_imgs:
            return
        batch = torch.stack(batch_imgs).to(device)
        with torch.no_grad():
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        embeddings.append(feats.cpu().numpy().astype("float32"))
        batch_imgs.clear()

    for i, img_name in enumerate(ids, 1):
        img_path = args.images_dir / img_name
        with Image.open(img_path) as im:
            tensor = preprocess(im.convert("RGB"))
        batch_imgs.append(tensor)
        if len(batch_imgs) >= args.batch_size:
            flush_batch()
        if i % 500 == 0 or i == len(ids):
            print(f"  [rerank] {i}/{len(ids)} encoded")

    flush_batch()
    matrix = np.concatenate(embeddings, axis=0)
    out_file = out_dir / "embeddings_rerank.npy"
    np.save(out_file, matrix)
    print(f"Saved {out_file} shape={matrix.shape} in {round(time.time() - t0, 1)}s")
    return 0


def main() -> int:
    args = parse_args()

    images_dir: Path = args.images_dir
    if not images_dir.is_dir():
        print(f"ERROR: images dir not found: {images_dir}", file=sys.stderr)
        return 1

    device = pick_device(args.device)

    if args.rerank_only:
        return build_rerank_embeddings(args, device)

    files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        print(f"ERROR: no images found under {images_dir}", file=sys.stderr)
        return 1

    if len(files) != args.expected_count:
        print(
            f"WARNING: found {len(files)} images, expected {args.expected_count}. Continuing.",
            file=sys.stderr,
        )

    print(f"Loading {args.model} ({args.pretrained}) on {device} ...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device
    )
    model.eval()

    out_dir: Path = args.out_dir
    thumbs_dir = out_dir / "thumbs"
    out_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    ids: list[str] = []
    embeddings: list[np.ndarray] = []
    errors: list[tuple[str, str]] = []

    t0 = time.time()
    batch_imgs: list[torch.Tensor] = []
    batch_ids: list[str] = []

    def flush_batch() -> None:
        if not batch_imgs:
            return
        batch = torch.stack(batch_imgs).to(device)
        with torch.no_grad():
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        embeddings.append(feats.cpu().numpy().astype("float32"))
        ids.extend(batch_ids)
        batch_imgs.clear()
        batch_ids.clear()

    for i, path in enumerate(files, 1):
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                tensor = preprocess(im)
            make_thumbnail(path, thumbs_dir / path.name, args.thumb_size)
        except Exception as exc:  # noqa: BLE001
            errors.append((path.name, str(exc)))
            continue

        batch_imgs.append(tensor)
        batch_ids.append(path.name)
        if len(batch_imgs) >= args.batch_size:
            flush_batch()

        if i % 500 == 0 or i == len(files):
            print(f"  {i}/{len(files)} processed ({len(errors)} errors)")

    flush_batch()

    if not embeddings:
        print("ERROR: no embeddings produced", file=sys.stderr)
        return 1

    matrix = np.concatenate(embeddings, axis=0)
    dim = matrix.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(matrix)

    np.save(out_dir / "embeddings.npy", matrix)
    (out_dir / "ids.json").write_text(json.dumps(ids, ensure_ascii=False, indent=0), encoding="utf-8")
    faiss.write_index(index, str(out_dir / "index.faiss"))

    stats = {
        "num_scanned": len(files),
        "num_indexed": len(ids),
        "num_errors": len(errors),
        "errors": errors[:50],
        "dim": dim,
        "model": args.model,
        "pretrained": args.pretrained,
        "device": device,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "build_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("---")
    print(f"Scanned: {stats['num_scanned']}  Indexed: {stats['num_indexed']}  Errors: {stats['num_errors']}")
    print(f"Index dim: {dim}  Elapsed: {stats['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())