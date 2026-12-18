"""Video keyframes and per-capture reconstruction."""
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

from .io import make_directory, save_json


def sample(video, output, label, frames=40, holdout=6):
    """Choose a sharp, distinct frame per time window. Keep original resolution."""
    video = Path(video)
    if not video.is_file():
        raise ValueError(f"Missing video: {video}")
    if frames < max(8, holdout) or holdout < 2:
        raise ValueError("Need at least eight frames and a valid holdout interval.")
    capture = cv2.VideoCapture(str(video))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or count <= 0 or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video length or frame rate: {video}")
        output = make_directory(output)
        photos = output / "frames"
        photos.mkdir()
        records, thumbs, fingerprints = [], [], set()
        size = None
        decoded = 0
        for window, end in enumerate(np.linspace(0, count, min(count, frames) + 1, dtype=int)[1:]):
            best = None
            # Bound the number of expensive decodes on long videos.
            start = decoded
            candidates = set(np.linspace(start, end - 1, min(12, end - start), dtype=int))
            for index in range(start, end):
                if not capture.grab():
                    break
                decoded += 1
                if index not in candidates:
                    continue
                ok, image = capture.retrieve()
                if not ok:
                    continue
                h, w = image.shape[:2]
                if size and size != [w, h]:
                    raise ValueError("Video resolution changes. Use a single uninterrupted clip.")
                size = [w, h]
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                thumb = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
                brightness = float(thumb.mean())
                if not 8 < brightness < 247 or thumb.std() < 4:
                    continue
                if any(cv2.norm(prev, thumb, cv2.NORM_L1) / thumb.size < 1.5 for prev in thumbs):
                    continue
                crop = gray[h // 6:h - h // 6, w // 6:w - w // 6]
                sharpness = float(cv2.Laplacian(crop, cv2.CV_32F).var())
                if sharpness < 3 or (best and sharpness <= best[0]):
                    continue
                best = sharpness, index, image, thumb, brightness
            if best is None:
                continue
            sharpness, index, image, thumb, brightness = best
            encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])[1].tobytes()
            fingerprint = hashlib.sha256(encoded).hexdigest()
            if fingerprint in fingerprints:
                continue
            fingerprints.add(fingerprint)
            thumbs.append(thumb)
            name = f"frame_{index:08d}.png"
            (photos / name).write_bytes(encoded)
            records.append(dict(source=name, index=index, seconds=round(index / fps, 5),
                                window=window, sharpness=round(sharpness, 3),
                                brightness=round(brightness, 2), sha256=fingerprint,
                                split="test" if len(records) % holdout == holdout - 1 else "train"))
    finally:
        capture.release()
    manifest = dict(video=video.name, label=label, size=size, fps=fps, decoded=decoded,
                    windows=min(count, frames), holdout_every=holdout, frames=records)
    save_json(output / "dataset.json", manifest)
    if len(records) < max(8, holdout):
        raise ValueError(f"Only {len(records)} usable distinct frames. Move around a stationary, well-lit object.")
    return manifest


def map_video(output, dataset, focal_px=None, threads=4):
    from .sfm import reconstruct

    output = Path(output)
    scene = reconstruct(output / "frames", output / "scene", holdout_every=dataset["holdout_every"],
                        max_side=960, max_features=2400, label=dataset["label"], threads=threads,
                        focal_px=focal_px, video=True)
    for record, frame in zip(dataset["frames"], scene["frames"], strict=True):
        if record["source"] != frame["source"] or record["split"] != frame["split"]:
            raise ValueError("Dataset order or split changed before mapping.")
        record.update(registered=frame["view"] is not None, name=frame["name"])
    save_json(output / "dataset.json", dataset)
    return scene


def fill_gaps(scene_path, scene, target=4000):
    """Seed low-texture regions with interpolated inverse depths from training tracks."""
    import pycolmap
    from scipy.spatial import Delaunay, QhullError, cKDTree

    from .sfm import read_photo

    if scene["sfm"]["points"] >= target or (scene_path / "seeds.npz").exists():
        return
    model = pycolmap.Reconstruction(scene_path / "sparse")
    with np.load(scene_path / "points.npz") as data:
        xyz, rgb = data["xyz"], data["rgb"]
    frames = [f for f in scene["frames"] if f["view"] and f["split"] == "train"]
    K = np.array(scene["intrinsics"])
    rng = np.random.default_rng(42)
    candidates, colors = [], []
    for i, frame in enumerate(frames):
        image = model.find_image_with_name(frame["name"])
        points = [model.points3D[p.point3D_id].xyz for p in image.points2D if p.has_point3D()]
        if len(points) < 8:
            continue
        pose = np.array(frame["view"])
        projected = (points @ pose[:, :3].T + pose[:, 3]) @ K.T
        depths = projected[:, 2]
        try:
            mesh = Delaunay(projected[:, :2] / depths[:, None])
        except QhullError:
            continue
        photo = read_photo(scene_path / "images" / frame["name"])
        h, w = photo.shape[:2]
        pixels = rng.integers([0, 0], [w, h], (max(500, 10 * target // len(frames)), 2))
        face = mesh.find_simplex(pixels + .5)
        z = depths[mesh.simplices[face]]
        # Avoid bridging foreground/background discontinuities.
        valid = (face >= 0) & (z.max(1) < 1.18 * z.min(1))
        transform = mesh.transform[face[valid]]
        pixels = pixels[valid]
        weights = np.einsum("nij,nj->ni", transform[:, :2], pixels + .5 - transform[:, 2])
        bary = np.column_stack([weights, 1 - weights.sum(1)])
        depth = 1 / (bary / z[valid]).sum(1)
        rays = np.column_stack([pixels + .5, np.ones(len(pixels))]) @ np.linalg.inv(K).T
        world = (rays * depth[:, None] - pose[:, 3]) @ pose[:, :3]
        color = photo[pixels[:, 1], pixels[:, 0]]
        # Retain seeds whose projected color agrees in a second training frame.
        other = frames[i + 2 if i + 2 < len(frames) else i - 1]
        second = read_photo(scene_path / "images" / other["name"])
        view = np.array(other["view"])
        q = (world @ view[:, :3].T + view[:, 3]) @ K.T
        uv = np.floor(q[:, :2] / q[:, 2:]).astype(int)
        inside = (q[:, 2] > 0) & (uv >= 0).all(1) & (uv < [w, h]).all(1)
        u, v = uv[inside].T
        good = np.abs(second[v, u].astype(float) - color[inside]).mean(1) < 20
        candidates.append(world[inside][good])
        colors.append(color[inside][good])
    if candidates:
        points, values = np.vstack(candidates), np.vstack(colors)
        distance = cKDTree(xyz).query(points)[0]
        # Prefer gaps in the measured point cloud.
        keep = np.argsort(distance * rng.random(len(distance)))[-(target - len(xyz)):]
        np.savez_compressed(scene_path / "seeds.npz", xyz=np.vstack([xyz, points[keep]]),
                            rgb=np.vstack([rgb, values[keep]]))


def fit_video(output, iterations=450, max_side=192, backend="sparse", device="auto",
              cap=7000, lpips="squeeze", background=None, seed=42, densify_to=None, scale=None):
    from .evaluate import evaluate, package
    from .gaussian import train
    from .io import load_json
    from .sfm import read_photo

    scene_path, model, evaluation, bundle = [Path(output) / d for d in ("scene", "model", "evaluation", "bundle")]
    scene = load_json(scene_path / "scene.json")
    if not scene["sfm"]["heldout_localized"]:
        raise ValueError("No reserved frame could be localized. Try slower motion and more texture.")
    if background is None:
        images = [f["name"] for f in scene["frames"] if f["split"] == "train" and f["view"]]
        borders = []
        for name in images[::max(1, len(images) // 8)]:
            image = read_photo(scene_path / "images" / name)
            borders.extend([image[0], image[-1], image[:, 0], image[:, -1]])
        background = (np.median(np.vstack(borders), axis=0) / 255).tolist()
    fill_gaps(scene_path, scene, min(cap, 4000))
    train(scene_path, model, iterations, max_side, backend, device, cap, seed=seed, background=background,
          interpolate=(scene_path / "seeds.npz").is_file(), densify_to=densify_to)
    result = evaluate(scene_path, model, evaluation, scale=scale, device=device, lpips_net=lpips)
    package(scene_path, model, evaluation, bundle)
    return result
