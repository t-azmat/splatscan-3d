"""Package the automatic foreground, textured mesh and object-only metrics."""
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .crop import export_object
from .io import load_json, save_json, scene_hash
from .segment import segment
from .surface import carve, load_views, observed_points
from .texture import bake, export_mesh, render


def psnr(first, second, mask):
    mse = np.mean(((first[mask].astype(float) - second[mask]) / 255)**2)
    return float(-10 * np.log10(max(mse, 1e-12)))


def assess(root, mesh, tests, report):
    rows = []
    views = {Path(row["render"]).name.split("-")[0]: row for row in report["views"]}
    for view in tests:
        rgb, present = render(view, mesh)
        mask = view.mask > 0
        photo = view.photo
        union = mask | present
        silhouette_iou = float((mask & present).sum() / union.sum())
        # Missing foreground pixels count as black, avoiding a bias toward small meshes.
        row = dict(frame=view.name, silhouette_iou=silhouette_iou, mesh_psnr=psnr(rgb, photo, mask))
        reference = views[Path(view.name).stem]
        with Image.open(root / "evaluation" / reference["render"]) as im:
            splat = np.array(im)
        with Image.open(root / "evaluation" / reference["reference"]) as im:
            original = np.array(im)
        small = cv2.resize(view.mask, (report["width"], report["height"]), interpolation=cv2.INTER_NEAREST)
        if small.any():
            row["splat_object_psnr"] = psnr(splat, original, small > 0)
        rows.append(row)
        x,y,w,h = cv2.boundingRect(union.astype(np.uint8))
        crop = np.s_[max(0,y-8):y+h+8, max(0,x-8):x+w+8]
        pair = np.hstack([np.where(mask[:,:,None], photo, 0)[crop], rgb[crop]])
        Image.fromarray(pair).save(root / "mesh" / view.name)
    return rows


def build_mesh(root, shape="general", mask_views=24, device="auto", resolution=128, texture_size=1024,
               manual_crop=False):
    import torch

    started = time.perf_counter()
    root = Path(root)
    bundle = root / "bundle"
    report = load_json(bundle / "report.json")
    if report["scene_hash"] != scene_hash(root / "scene"):
        raise ValueError("The bundle and scene do not match.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        index = segment(root, mask_views, device)
    except (RuntimeError, AssertionError) as error:
        if device != "cuda":
            raise
        print(f"CUDA segmentation unavailable ({error}). Retrying on CPU.")
        index = segment(root, mask_views, "cpu")
    train, test = load_views(root, index)
    if not manual_crop:
        export_object(root, views=train)
    print(f"Building {shape} mesh from {len(train)} training silhouettes", flush=True)
    observations = observed_points(root, train) if shape == "general" else None
    with np.load(root / "scene/points.npz") as cloud:
        geometry, metrics = carve(train, cloud["xyz"], resolution, shape, observations)
    print("Baking texture from visible training views", flush=True)
    textured, coverage = bake(geometry, train, texture_size)
    directory = root / "mesh"
    scale = report.get("measurements")
    meters_per_unit = scale["millimeters_per_unit"]/1000 if scale else None
    export_mesh(textured, directory, train[len(train)//2], meters_per_unit)
    metrics["units"] = "meters" if scale else "normalized, longest axis 1"
    rows = assess(root, textured, test, report)
    metrics.update(shape=shape, mask_views=len(train), texture_coverage_pct=coverage, views=rows,
                   surface_seconds=round(time.perf_counter()-started, 2), training_seconds=report["training_seconds"])
    metrics["unscored_masks"] = sorted({Path(v["render"]).name.split("-")[0] + ".png"
                                         for v in report["views"]} - {v.name for v in test})
    for key in ("silhouette_iou", "mesh_psnr", "splat_object_psnr"):
        values = [row[key] for row in rows if key in row]
        metrics[key] = float(np.mean(values)) if values else None
    save_json(directory / "metrics.json", metrics)
    lines = ["# Object evaluation", "",
             f"Used {len(train)} training masks and scored {len(rows)} of {report['test_images']} localized test frames.",
             "Frames without a consistent object mask were excluded from the object metrics.",
             f"Camera separation reached {metrics['camera_span_deg']} degrees. "
             f"Source views covered {coverage}% of occupied texture pixels. "
             "Unobserved areas use the median foreground color. Hidden geometry is inferred.",
             f"The {shape} mesh has {metrics['triangles']} triangles. "
             f"The surface before UV unwrapping is {'closed' if metrics['watertight'] else 'open'}.",
             f"Gaussian training took {report['training_seconds']} s. This mesh pass took {metrics['surface_seconds']} s.",
             "", "SAM 2 masks are estimates. IoU measures projected silhouette agreement. "
             "Object PSNR uses the reference foreground only. Mesh renders use the mapping resolution "
             f"and splat renders use {report['width']} × {report['height']}. These scores do not measure physical dimensions.",
             "", "| Frame | Silhouette IoU | Mesh PSNR (dB) | Splat foreground PSNR (dB) |",
             "| --- | ---: | ---: | ---: |"]
    for row in rows + ([dict(metrics, frame="Mean")] if rows else []):
        lines.append(f"| {row['frame']} | {row['silhouette_iou']:.3f} | {row['mesh_psnr']:.2f} | "
                     f"{row.get('splat_object_psnr') or float('nan'):.2f} |")
    (directory / "metrics.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    for file in ["surface.bin", "texture.png", "object.glb", "object-obj.zip", "metrics.md", "metrics.json"]:
        shutil.copyfile(directory / file, bundle / file)
    report = load_json(bundle / "report.json")
    report["mesh"] = metrics
    save_json(bundle / "report.json", report)
    print(f"Textured GLB and OBJ saved in {directory}")
    return metrics
