import csv
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .gaussian import Dataset, KEYS, Rasterizer, resolve_device, ssim
from .io import load_json, make_directory, save_json, scene_hash
from .measure import measure


def perceptual_model(net, device):
    if net == "off":
        return None
    import lpips

    try:
        return lpips.LPIPS(net=net, verbose=False).to(device).eval()
    except (OSError, RuntimeError) as error:
        raise RuntimeError("LPIPS could not load its pretrained weights. Check the download or use --lpips off.") from error


def format_score(value, suffix="", digits=2):
    return "Unavailable" if value is None else f"{value:.{digits}f}{suffix}"


def evaluate(scene_path, model_path, output, scale=None, backend=None, device="auto",
             lpips_net="squeeze", failure_notes=None):
    output = make_directory(output)
    model_path = Path(model_path)
    metadata = load_json(model_path / "training.json")
    backend = backend or metadata["backend"]
    device = resolve_device(device, backend)
    data = Dataset(scene_path, metadata["max_side"])
    if not data.names("test"):
        raise ValueError("This scene has no localized test views.")
    fingerprint = scene_hash(scene_path)
    if (metadata.get("scene_hash", fingerprint) != fingerprint or
            set(metadata["train"]) - set(data.names("train"))):
        raise ValueError("The trained model does not match this scene's training split.")
    measurements = measure(data.scene, scale) if scale else None
    annotations = load_json(failure_notes) if failure_notes else {}
    if not isinstance(annotations, dict) or any(not isinstance(note, str) for note in annotations.values()):
        raise ValueError("Failure notes should map original filenames to text notes.")
    perceptual = perceptual_model(lpips_net, device)
    rasterizer = Rasterizer(backend, data, device, metadata["background"])
    with np.load(model_path / "gaussians.npz") as archive:
        parameters = {key: torch.from_numpy(archive[key]).to(device) for key in KEYS}
    if backend == "torch" and (max(data.width, data.height) > 384 or len(parameters["means"]) > 6000):
        raise ValueError("This Gaussian model exceeds the Torch renderer limits. Use gsplat for evaluation.")
    gallery = output / "views"
    gallery.mkdir()
    rows = []
    with torch.no_grad():
        for name in data.names("test"):
            photo = data.image(name).to(device)
            prediction, _ = rasterizer(parameters, data.views[name].to(device))
            prediction = prediction.clamp(0, 1)
            mse = float((prediction - photo).square().mean())
            lpips_value = None
            if perceptual:
                first, second = (image.permute(2, 0, 1)[None] for image in (prediction, photo))
                if min(data.width, data.height) < 64:
                    size = (max(64, data.height), max(64, data.width))
                    first, second = [torch.nn.functional.interpolate(image, size=size, mode="bilinear",
                                                                      align_corners=False)
                                     for image in (first, second)]
                lpips_value = float(perceptual(first, second, normalize=True).item())
            stem = Path(name).stem
            paths = {kind: f"views/{stem}-{kind}.png" for kind in ("reference", "render", "error")}
            error = (prediction - photo).abs().mean(-1)
            heatmap = torch.stack(((3 * error).clamp(0, 1), error, error * .15), dim=-1)
            for kind, image in zip(paths, (photo, prediction, heatmap)):
                rgb = image.mul(255).round().to(torch.uint8).cpu().numpy()
                Image.fromarray(rgb).save(output / paths[kind])
            original = data.frames[name]["source"]
            rows.append({"image": original, "psnr": -10 * math.log10(max(mse, 1e-12)),
                         "ssim": float(ssim(prediction, photo)), "lpips": lpips_value,
                         "note": annotations.get(original, ""), **paths})
    means = {key: float(np.mean([row[key] for row in rows])) if rows[0][key] is not None else None
             for key in ("psnr", "ssim", "lpips")}
    sfm = dict(data.scene["sfm"])
    sfm["registered_pct"] = 100 * sfm["registered"] / sfm["images"]
    failures = sorted(rows, key=lambda row: row["psnr"])[:min(3, len(rows))]
    for row in rows:
        if row["note"] and row not in failures:
            failures.append(row)
    result = {
        "label": data.scene["label"], "sfm": sfm, "training_images": len(metadata["train"]),
        "test_images": len(rows), "splats": metadata["splats"], "iterations": metadata["iterations"],
        "training_seconds": metadata["seconds"], "training_backend": metadata["backend"],
        "width": data.width, "height": data.height, "lpips_net": lpips_net, "scene_hash": fingerprint,
        "means": means, "views": rows, "failures": [row["image"] for row in failures],
        "measurements": measurements,
        "unlocalized": [f["source"] for f in data.scene["frames"] if f["split"] == "test" and f["view"] is None],
    }
    save_json(output / "report.json", result)
    with (output / "views.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_report(output / "report.md", result)
    return result


def markdown_text(value):
    return str(value).replace("\n", " ").replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def write_report(path, result):
    sfm, mean = result["sfm"], result["means"]
    def row(label, score, target, passed, suffix="", digits=2):
        status = "Pending" if score is None else ("Met" if passed else "Missed")
        return f"| {label} | {format_score(score, suffix, digits)} | {target} | {status} |"

    m = result["measurements"]
    lines = [
        f"# SplatScan evaluation — {markdown_text(result['label'])}", "",
        f"Trained {result['splats']:,} Gaussians on {result['training_images']} images "
        f"for {result['iterations']:,} iterations with {result['training_backend']}.",
        f"Scored {result['test_images']} of {sfm['heldout_total']} reserved views at "
        f"{result['width']} × {result['height']} on the complete undistorted RGB frame.",
        f"COLMAP triangulated {sfm['points']:,} points and registered {sfm['training_registered']} training views. "
        "Held-out cameras were localized by robust pose estimation against fixed training landmarks.", "",
        "| Metric | Result | Proposal target | Status |", "| --- | ---: | ---: | --- |",
        row("Mean training reprojection error", sfm["mean_reprojection_px"], "< 1.5 px",
            sfm["mean_reprojection_px"] < 1.5, " px"),
        row("Capture registration", sfm["registered_pct"], "≥ 90%", sfm["registered_pct"] >= 90, "%"),
        row("PSNR", mean["psnr"], "≥ 22 dB", mean["psnr"] >= 22, " dB"),
        row("SSIM", mean["ssim"], "≥ 0.75", mean["ssim"] >= .75, digits=3),
        row(f"LPIPS ({result['lpips_net']})" if mean["lpips"] is not None else "LPIPS",
            mean["lpips"], "≤ 0.30", mean["lpips"] is not None and mean["lpips"] <= .30, digits=3),
        row("Mean relative size error", m["mean_relative_error_pct"] if m else None, "< 5%",
            m and m["mean_relative_error_pct"] < 5, "%"),
    ]
    if result["unlocalized"]:
        lines.extend(("", "Held-out views without a pose are absent from the averages: " +
                      ", ".join(map(markdown_text, result["unlocalized"])) + "."))
    if m:
        lines.extend(("", "## Scale and dimensions", "",
                      f"Reference scale is {m['millimeters_per_unit']:.4f} mm per reconstruction unit. "
                      f"The mean absolute error is {m['mean_absolute_error_mm']:.2f} mm.", "",
                      "| Dimension | Estimate (mm) | Ground truth (mm) | Absolute error (mm) | Relative error |",
                      "| --- | ---: | ---: | ---: | ---: |"))
        for axis, d in m["dimensions"].items():
            lines.append(f"| {axis.title()} | {d['estimated_mm']:.2f} | {d['ground_truth_mm']:.2f} | "
                         f"{d['absolute_error_mm']:.2f} | {d['relative_error_pct']:.2f}% |")
    lines.extend(("", "## Held-out views", "",
                  "| Image | PSNR (dB) | SSIM | LPIPS | Reference | Render | Error |",
                  "| --- | ---: | ---: | ---: | --- | --- | --- |"))
    for view in result["views"]:
        lines.append(f"| {markdown_text(view['image'])} | {view['psnr']:.2f} | {view['ssim']:.3f} | "
                     f"{format_score(view['lpips'], digits=3)} | [Photo]({view['reference']}) | "
                     f"[Render]({view['render']}) | [Error]({view['error']}) |")
    lines.extend(("", "## Failure review", "",
                  "The viewer lists the lowest-PSNR views alongside any manually annotated cases.", ""))
    by_name = {view["image"]: view for view in result["views"]}
    for name in result["failures"]:
        view = by_name[name]
        note = f" — {markdown_text(view['note'])}" if view["note"] else ""
        lines.append(f"- [{markdown_text(name)}]({view['error']}), {view['psnr']:.2f} dB{note}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def package(scene, model, evaluation, output):
    expected = scene_hash(scene)
    if any(load_json(Path(directory) / filename).get("scene_hash", expected) != expected
           for directory, filename in ((model, "training.json"), (evaluation, "report.json"))):
        raise ValueError("The model and report must come from the same reconstructed scene.")
    output = make_directory(output)
    for source, names in ((Path(scene), ("scene.json", "sparse.ply")),
                          (Path(model), ("model.ply", "training.json")),
                          (Path(evaluation), ("report.json", "report.md", "views.csv"))):
        for name in names:
            shutil.copyfile(source / name, output / name)
    shutil.copytree(Path(evaluation) / "views", output / "views", dirs_exist_ok=True)
