"""Build or verify the labeled phone capture collection in examples/video-labels.csv."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from splatscan.crop import crop_views, export_object
from splatscan.io import load_json, scene_hash
from splatscan.video import fit_video, map_video, sample


def build(root, rows):
    polygons = load_json("examples/video-regions.json")
    for row in rows:
        key = row["category"] + "/" + row["capture"]
        out = root / key
        if (out / "model/object.ply").exists():
            continue
        data = sample(row["video"], out, key.replace("/", " / "), int(row["frames"]))
        scene = map_video(out, data, focal_px=707)
        background = [.72, .63, .51] if key in ("book/front-2", "book/upright") else None
        fit_video(out, background=background)
        regions = {frame["name"]: (np.array(poly).reshape(-1, 2) / [116, 208]).tolist()
                   for frame, poly in zip(crop_views(scene), polygons[key], strict=True)}
        export_object(out, regions)


def check_model(out, report):
    training = load_json(out / "model/training.json")
    if not report["scene_hash"] == training["scene_hash"] == scene_hash(out / "scene"):
        raise ValueError(f"Scene mismatch in {out}")
    for name, ply, count in (("gaussians", "model", report["splats"]), ("object", "object", report["object_splats"])):
        with np.load(out / f"model/{name}.npz") as archive:
            for k in ("means", "scales", "quats", "opacities", "colors"):
                if len(archive[k]) != count or not np.isfinite(archive[k]).all():
                    raise ValueError(f"Invalid {name} weights in {out}")
        data = (out / f"bundle/{ply}.ply").read_bytes()
        header, vertices = data.split(b"end_header\n", 1)
        if f"element vertex {count}\n".encode() not in header or len(vertices) != count*17*4:
            raise ValueError(f"Invalid {ply} export in {out}")
    return set(training["train"])


def summary(root, rows):
    records, scores, seen = [], [], set()
    sheet = Image.new("RGB", (3*350, 260*((len(rows)+2)//3)), "#f4f3ee")
    draw = ImageDraw.Draw(sheet)
    lines = ["# Video reconstruction results", "",
             "| Capture | Aligned | Trained | Scored | PSNR (dB) | SSIM | LPIPS | Object splats |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i, row in enumerate(rows):
        key = row["category"] + "/" + row["capture"]
        out = root / key
        report = load_json(out / "bundle/report.json")
        training = check_model(out, report)
        dataset = load_json(out / "dataset.json")
        expected = {f["name"] for f in dataset["frames"] if f["registered"] and f["split"] == "train"}
        test = {f["source"] for f in dataset["frames"] if f["registered"] and f["split"] == "test"}
        if training != expected or test != {v["image"] for v in report["views"]} or dataset["video"] != row["video"]:
            raise ValueError(f"Split or source mismatch in {out}")
        for frame in dataset["frames"]:
            file = out / "frames" / frame["source"]
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if digest in seen or digest != frame["sha256"]:
                raise ValueError(f"Duplicate or changed image at {file}")
            seen.add(digest)
            records.append(dict(category=row["category"], capture=row["capture"], video=row["video"],
                                path=file.relative_to(root).as_posix(), **frame))
        scores.extend([[v[k] for k in ("psnr", "ssim", "lpips")] for v in report["views"]])
        m, s = report["means"], report["sfm"]
        lines.append(f"| [{key}]({key}/evaluation/report.md) | {s['registered']}/{s['images']} | "
                     f"{len(training)} | {len(test)}/{s['heldout_total']} | {m['psnr']:.2f} | "
                     f"{m['ssim']:.3f} | {m['lpips']:.3f} | [{report['object_splats']}]({key}/model/object.ply) |")
        x, y = i % 3 * 350 + 9, i // 3 * 260
        view = report["views"][len(test)//2]
        draw.text((x,y+7), f"{key}    {view['image']}", fill="#16241a")
        for j, field in enumerate(("reference", "render", "error")):
            with Image.open(out / "evaluation" / view[field]) as img:
                sheet.paste(img, (x+110*j,y+28))
            draw.text((x+110*j,y+225), field.title(), fill="#39483e")
    sheet.save(root / "comparisons.png")
    with (root / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    metrics = np.mean(scores, axis=0)
    totals = (f"{len(records)} unique labeled frames, {sum(r['registered'] for r in records)} aligned, "
              f"{len(scores)} held-out views scored. Mean PSNR {metrics[0]:.2f} dB, "
              f"SSIM {metrics[1]:.3f}, SqueezeNet LPIPS {metrics[2]:.3f}.")
    print(totals)
    lines[2:2] = [totals, "", "Each clip has its own 450-step Gaussian fit. Scores average individual held-out "
                  "views at 107 × 192 pixels before cropping. Neighboring frames can be similar. The scores "
                  "describe interpolation within each clip. Geometry and unseen-object accuracy were not measured.",
                  "", "[Frame index](frames.csv) · [Example comparisons](comparisons.png)", ""]
    lines.extend(["", "The upright book scan covers only part of its sweep. Other clips also show limited angles. "
                  "Crops intersect hand-drawn regions from three training views and may retain background. "
                  "The scans have no calibrated physical scale.", "",
                  "Open a bundle from the project folder with `python -m splatscan serve runs/videos/book/front-2/bundle --open`."])
    (root / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with open("examples/video-labels.csv", encoding="utf-8-sig") as source:
        labels = list(csv.DictReader(source))
    if not args.verify_only:
        build(args.output, labels)
    summary(args.output, labels)
