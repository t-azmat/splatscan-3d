"""Automatic center-prompted SAM 2 masks on registered, undistorted photos."""
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .io import save_json, scene_hash


def select_mask(masks, scores):
    """Choose a connected subject near the center, penalizing frame-wide background."""
    h, w = masks.shape[1:]
    best, result = -np.inf, None
    for candidate, confidence in zip(masks, scores):
        count, labels, stats, centers = cv2.connectedComponentsWithStats(candidate.astype(np.uint8))
        if count <= 1:
            continue
        component = 1 + np.argmax(stats[1:, -1])
        x, y, width, height, area = stats[component]
        fraction = area / (w * h)
        if not .012 <= fraction <= .9:
            continue
        center = centers[component] / [w, h]
        edge = sum([x == 0, y == 0, x+width == w, y+height == h])
        size_penalty = max(0., .30 - max(width/w, height/h))
        value = confidence - .12 * edge - .55 * np.linalg.norm(center-.5) - size_penalty
        if value > best:
            best = float(value)
            result = (labels == component).astype(np.uint8)
    return result, best


def segment(root, limit=32, device="cpu"):
    from .io import load_json

    root = Path(root)
    scene_dir = root / "scene"
    scene = load_json(scene_dir / "scene.json")
    directory = root / "masks"
    directory.mkdir(exist_ok=True)
    fingerprint = scene_hash(scene_dir)
    records = []
    for split in ("train", "test"):
        candidates = [f for f in scene["frames"] if f["view"] and f["split"] == split]
        n = min(limit, len(candidates)) if split == "train" else len(candidates)
        records.extend(candidates[i] for i in np.linspace(0, len(candidates)-1, n, dtype=int))
    cache = directory / "index.json"
    index = load_json(cache) if cache.exists() else {}
    if index.get("scene_hash") == fingerprint and index.get("limit") == limit and all(
            (directory / name).exists() for name in index["masks"]):
        return index
    import torch
    os.environ.setdefault("USE_TF", "0")
    from transformers import Sam2Model, Sam2Processor
    path = Path(__file__).resolve().parent.parent / ".cache/sam2-tiny"
    if not (path / "model.safetensors").exists():
        from huggingface_hub import snapshot_download
        snapshot_download("facebook/sam2.1-hiera-tiny", revision="de431c4043854a71d8101e17995dfe596bf101a5",
                          allow_patterns=["*.json", "*.safetensors"], local_dir=path)
    model = Sam2Model.from_pretrained(path, local_files_only=True).eval().to(device)
    processor = Sam2Processor.from_pretrained(path, local_files_only=True)
    w, h = scene["width"], scene["height"]
    points = [[[w*x, h*y]] for x, y in ((.5,.5),(.42,.5),(.58,.5),(.5,.4),(.5,.6))]
    selected = {}
    with torch.inference_mode():
        for i, frame in enumerate(records):
            name = frame["name"]
            with Image.open(scene_dir / "images" / name) as image:
                batch = processor(images=image.convert("RGB"), input_points=[points],
                                  input_labels=[[[1]] * len(points)], return_tensors="pt")
            pred = model(**batch.to(device))
            masks = processor.post_process_masks(pred.pred_masks.cpu(), batch["original_sizes"].cpu())[0]
            mask, score = select_mask(masks.numpy().reshape(-1, h, w), pred.iou_scores.cpu().numpy().ravel())
            if mask is not None:
                (directory / name).write_bytes(cv2.imencode(".png", mask * 255)[1].tobytes())
                selected[name] = dict(split=frame["split"], score=score, fraction=float(mask.mean()))
            if i % 4 == 0 or i+1 == len(records):
                print(f"SAM 2 masks {i+1}/{len(records)}", flush=True)
    index = dict(scene_hash=fingerprint, limit=limit, masks=selected)
    save_json(cache, index)
    return index
