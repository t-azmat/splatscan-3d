"""Run a pretrained multi-view model and export a SplatScan viewer bundle."""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .io import XYZ, make_directory, save_json, source_frames, write_ply


ANYSPLAT_REPO = "https://github.com/Sage-PhysicalAI/AnySplat.git"
ANYSPLAT_COMMIT = "5f5e208a7dd57d52e43ea0d553a95eab526e8775"
MODEL_REPO = "lhjiang/anysplat"
MODEL_REVISION = "d2e8c343672646041ad4ea518184968f94362f01"
INPUT_SIZE = 448
MAX_SPLATS = 180_000


def capture_inputs(images, order, masks):
    paths = source_frames(images, order)
    if len(paths) not in (4, 5):
        raise ValueError(f"Few-view reconstruction expects 4 or 5 photos. Found {len(paths)}.")
    if masks is not None and not masks.is_dir():
        raise ValueError(f"Mask folder does not exist: {masks}")
    if masks is not None and len({path.stem.casefold() for path in paths}) != len(paths):
        raise ValueError("Use distinct photo basenames when supplying PNG masks.")
    rgb, silhouettes = [], []
    for path in paths:
        with Image.open(path) as file:
            photo = ImageOps.exif_transpose(file).convert("RGB")
        width, height = photo.size
        # Match the square center crop used by AnySplat's official inference demo.
        factor = INPUT_SIZE / min(width, height)
        resized = max(INPUT_SIZE, int(width * factor)), max(INPUT_SIZE, int(height * factor))
        left, top = ((dimension - INPUT_SIZE) // 2 for dimension in resized)
        box = (left, top, left + INPUT_SIZE, top + INPUT_SIZE)
        rgb.append(np.asarray(photo.resize(resized, Image.Resampling.BICUBIC).crop(box)))
        if masks is not None:
            mask_path = masks / (path.stem + ".png")
            with Image.open(mask_path) as file:
                mask = ImageOps.exif_transpose(file).convert("L")
            if mask.size != photo.size:
                raise ValueError(f"{mask_path.name} must match the EXIF-oriented photo size.")
            mask = mask.resize(resized, Image.Resampling.NEAREST).crop(box)
            foreground = np.asarray(mask) >= 128
            if not foreground.any() or foreground.all():
                raise ValueError(f"{mask_path.name} must include object and background in the center crop.")
            silhouettes.append(np.asarray(mask.filter(ImageFilter.MaxFilter(9))) >= 128)
    if any(np.array_equal(image, other) for i, image in enumerate(rgb) for other in rgb[:i]):
        raise ValueError("Use four or five distinct camera views. Two or more photos are identical.")
    return paths, np.stack(rgb), silhouettes


def predict(rgb, upstream, weights):
    """Use AnySplat's published model interface without importing its training runner."""
    if not (upstream / "src/model/model/anysplat.py").is_file():
        raise ValueError(f"AnySplat source was not found at {upstream}. See README.txt for setup.")
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise ValueError("AnySplat requires a CUDA GPU with native bfloat16 support, such as an L4 or A100.")
    sys.path.insert(0, str(upstream.resolve()))
    try:
        from huggingface_hub import snapshot_download
        from src.model.model.anysplat import AnySplat
    except ImportError as error:
        raise ImportError(f"AnySplat dependencies are unavailable. Use the few-view setup. {error}") from error
    finally:
        sys.path.pop(0)

    print(f"Loading AnySplat weights from {weights}", flush=True)
    checkpoint = Path(weights).expanduser()
    if not checkpoint.is_dir():
        checkpoint = Path(snapshot_download(
            weights, revision=MODEL_REVISION if weights == MODEL_REPO else None,
            allow_patterns=["config.json", "model.safetensors"],
        ))
    if any(not (checkpoint / filename).is_file() for filename in ("config.json", "model.safetensors")):
        raise ValueError("The AnySplat checkpoint needs config.json and model.safetensors.")
    model = AnySplat.from_pretrained(str(checkpoint.resolve())).eval().to("cuda")
    images = torch.from_numpy(rgb).permute(0, 3, 1, 2)[None].float().to("cuda").div_(255)
    print(f"Reconstructing from {len(rgb)} photos", flush=True)
    with torch.inference_mode():
        result, poses = model.inference(images)

    def array(tensor):
        return tensor[0].detach().float().cpu().numpy()

    return (
        {
            "means": array(result.means), "scales": array(result.scales),
            "rotations": array(result.rotations), "opacity": array(result.opacities),
            "sh_dc": array(result.harmonics[..., 0]),
        },
        array(poses["extrinsic"]), array(poses["intrinsic"]),
    )


def camera_views(poses, intrinsics, count, size):
    poses = np.asarray(poses, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if poses.shape != (count, 4, 4) or intrinsics.shape != (count, 3, 3):
        raise ValueError("AnySplat returned unexpected camera tensor shapes.")
    if (not np.isfinite(poses).all() or not np.isfinite(intrinsics).all() or
            (np.diagonal(intrinsics, axis1=1, axis2=2)[:, :2] <= 0).any() or
            not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-4) or
            not np.allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-2)):
        raise ValueError("AnySplat returned invalid camera poses or intrinsics.")
    # AnySplat emits camera-to-world transforms and normalized intrinsics.
    pixel_intrinsics = intrinsics.copy()
    pixel_intrinsics[:, :2] *= size
    return np.linalg.inv(poses)[:, :3], pixel_intrinsics


def in_silhouettes(points, views, intrinsics, masks):
    seen = np.zeros(len(points), dtype=np.uint8)
    supported = np.zeros_like(seen)
    for view, matrix, mask in zip(views, intrinsics, masks):
        camera = points @ view[:, :3].T + view[:, 3]
        projected = camera @ matrix.T
        xy = projected[:, :2] / np.maximum(camera[:, 2:3], 1e-8)
        height, width = mask.shape
        in_frame = ((camera[:, 2] > 1e-8) & (xy >= 0).all(axis=1) &
                    (xy < [width, height]).all(axis=1))
        indices = np.flatnonzero(in_frame)
        x, y = xy[indices].astype(np.intp).T
        seen[indices] += 1
        supported[indices] += mask[y, x]
    # Require two supporting silhouettes and allow one disagreement for pose noise.
    return (supported >= 2) & (seen - supported <= 1)


def select_splats(prediction, views, intrinsics, masks, limit):
    means = np.asarray(prediction["means"], dtype=np.float32)
    count = len(means)
    shapes = {"means": (count, 3), "scales": (count, 3), "rotations": (count, 4),
              "opacity": (count,), "sh_dc": (count, 3)}
    params = {key: np.asarray(prediction[key], dtype=np.float32) for key in shapes}
    if any(params[key].shape != shape for key, shape in shapes.items()):
        raise ValueError("AnySplat returned unexpected Gaussian tensor shapes.")
    finite = np.isfinite(params["opacity"])
    for name in ("means", "scales", "rotations", "sh_dc"):
        finite &= np.isfinite(params[name]).all(axis=1)
    valid = finite & (params["scales"] > 0).all(axis=1)
    valid &= (params["opacity"] >= .005) & (params["opacity"] <= 1)
    valid &= np.linalg.norm(params["rotations"], axis=1) > 1e-7
    selected = np.flatnonzero(valid)
    if masks and len(selected):
        selected = selected[in_silhouettes(means[selected], views, intrinsics, masks)]
    if len(selected) < 4:
        raise ValueError("Too few usable Gaussians. Check that the photos overlap and the masks outline the object.")
    if limit and len(selected) > limit:
        opacity = params["opacity"][selected]
        selected = np.sort(selected[np.argpartition(opacity, -limit)[-limit:]])
    return {key: values[selected] for key, values in params.items()}, count


def viewer_focus(points, views, masks):
    center = np.median(points, axis=0)
    if not masks:
        # Intersect the forward camera rays to center an object framed in all photos.
        axes = views[:, 2, :3]
        origins = -np.einsum("nki,nk->ni", views[:, :, :3], views[:, :, 3])
        projections = np.eye(3) - axes[:, :, None] * axes[:, None, :]
        matrix = projections.sum(axis=0)
        if np.linalg.cond(matrix) < 20:
            candidate = np.linalg.solve(matrix, np.einsum("nij,nj->i", projections, origins))
            if np.count_nonzero(np.einsum("ni,ni->n", candidate - origins, axes) > 0) >= len(views) - 1:
                center = candidate
    distances = np.linalg.norm(points - center, axis=1)
    radius = max(float(np.quantile(distances, .90 if masks else .50)), .001)
    return {"center": center.tolist(), "radius": radius}


def export(scan_path, photos, prediction, camera_to_world, normalized_intrinsics, masks, label,
           weights, limit, seconds):
    views, intrinsics = camera_views(camera_to_world, normalized_intrinsics, len(photos), INPUT_SIZE)
    splats, predicted_count = select_splats(prediction, views, intrinsics, masks, limit)
    output = make_directory(scan_path)
    means, scales, rotations = (splats[name] for name in ("means", "scales", "rotations"))
    # AnySplat emits xyzw quaternions, linear scale, and opacity probabilities.
    # The standard 3DGS PLY convention uses wxyz, log scales, and opacity logits.
    quats = rotations[:, [3, 0, 1, 2]] / np.linalg.norm(rotations, axis=1, keepdims=True)
    opacity = np.clip(splats["opacity"], 1e-6, 1 - 1e-6)
    logits = np.log(opacity) - np.log1p(-opacity)
    log_scales = np.log(scales)
    fields = ["nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    ply = np.column_stack((means, np.zeros_like(means), splats["sh_dc"], logits, log_scales, quats))
    scene = {
        "method": "anysplat", "label": label, "weights": weights, "source": ANYSPLAT_REPO,
        "source_commit": ANYSPLAT_COMMIT,
        "weights_revision": MODEL_REVISION if weights == MODEL_REPO else None,
        "width": INPUT_SIZE, "height": INPUT_SIZE, "masked": bool(masks),
        "splats": len(means), "predicted_splats": predicted_count, "seconds": round(seconds, 2),
        "focus": viewer_focus(means, views, masks),
        "frames": [
            {"source": path.name, "view": view.tolist(), "intrinsics": matrix.tolist()}
            for path, view, matrix in zip(photos, views, intrinsics)
        ],
    }
    with tempfile.TemporaryDirectory(dir=output) as staging:
        directory = Path(staging)
        write_ply(directory / "model.ply", ply, XYZ + [(field, "<f4") for field in fields])
        np.savez_compressed(directory / "gaussians.npz", means=means, scales=log_scales, quats=quats,
                            opacities=logits, sh_dc=splats["sh_dc"])
        save_json(directory / "scene.json", scene)
        for filename in ("model.ply", "gaussians.npz", "scene.json"):
            (directory / filename).replace(output / filename)
    return scene


def reconstruct_few(images, output, upstream, weights, order=None, masks=None, label=None,
                    max_splats=MAX_SPLATS):
    photos, rgb, silhouettes = capture_inputs(images, order, masks)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"{output} already contains files. Choose a fresh output directory.")
    start = time.perf_counter()
    predictions, poses, intrinsics = predict(rgb, upstream, weights)
    return export(output, photos, predictions, poses, intrinsics, silhouettes,
                  label or images.resolve().name, weights, max_splats, time.perf_counter() - start)
