"""Fit Gaussians from fresh geometry using every photo in a small capture."""

import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_erosion

from .calibration import MARKER_MM, calibrate_board
from .io import RGB, XYZ, make_directory, save_json, source_frames, write_ply
from .sfm import read_photo, reconstruct, rectification_maps


def read_masks(scene, masks):
    if not masks.is_dir():
        raise ValueError(f"Mask folder does not exist: {masks}")
    size = scene["width"], scene["height"]
    maps = rectification_maps(*size, scene["intrinsics"], scene["radial"])
    names = [Path(frame["source"]).stem + ".png" for frame in scene["frames"]]
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Use distinct photo basenames when supplying masks.")
    processed = []
    for frame, name in zip(scene["frames"], names):
        with Image.open(masks / name) as file:
            image = ImageOps.exif_transpose(file).convert("L")
            if image.size != tuple(frame["original_size"]):
                raise ValueError(f"{name} must match the EXIF-oriented photo size.")
            image = image.resize(size, Image.Resampling.NEAREST)
        mask = cv2.remap(np.asarray(image), *maps, cv2.INTER_NEAREST) >= 128
        if not mask.any() or mask.all():
            raise ValueError(f"{name} must have a white object and black background.")
        processed.append(mask)
    return processed


def project(points, view, matrix, mask):
    camera = points @ view[:, :3].T + view[:, 3]
    depths = camera[:, 2]
    projected = camera @ matrix.T
    xy = projected[:, :2] / np.maximum(depths[:, None], 1e-8)
    height, width = mask.shape
    valid = (depths > 1e-8) & (xy >= 0).all(axis=1) & (xy < [width, height]).all(axis=1)
    indices = np.flatnonzero(valid)
    x, y = xy[indices].astype(np.intp).T
    return indices, x, y, depths[indices]


def mask_points(points, views, matrix, masks):
    keep = np.ones(len(points), dtype=bool)
    for view, mask in zip(views, masks):
        # Slightly dilate masks to allow for subpixel camera and silhouette errors.
        relaxed = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8))
        indices, x, y, _ = project(points, view, matrix, mask)
        supported = np.zeros_like(keep)
        supported[indices] = relaxed[y, x].astype(bool)
        keep &= supported
    return keep


def hull_points(marker_mm, views, matrix, masks, images):
    marker = marker_mm / 1000
    edge = 4 * marker
    grid_size = 48
    pitch = edge / grid_size
    steps = (np.arange(grid_size, dtype=np.float32) + .5) * pitch
    # The object sits above the board (negative Z) inside the opening between markers.
    coordinates = np.stack(np.meshgrid(marker + steps, marker + steps, -steps, indexing="ij"), axis=-1)
    filled = mask_points(coordinates.reshape(-1, 3), views, matrix, masks).reshape(coordinates.shape[:3])
    hull = filled & ~binary_erosion(filled)
    xyz = coordinates[hull]
    if len(xyz) < 16:
        raise ValueError("The mask silhouettes have no usable volume. Check board poses and mask alignment.")

    color_sum = np.zeros_like(xyz)
    weight = np.zeros(len(xyz), dtype=np.float32)
    for view, mask, rgb in zip(views, masks, images):
        indices, x, y, depths = project(xyz, view, matrix, mask)
        good = mask[y, x]
        indices, x, y, depths = (values[good] for values in (indices, x, y, depths))
        width = mask.shape[1]
        flat = y * width + x
        nearest = np.full(mask.size, np.inf, dtype=np.float32)
        np.minimum.at(nearest, flat, depths)
        visible = depths <= nearest[flat] + pitch * 1.5
        color_sum[indices[visible]] += rgb[y[visible], x[visible]]
        weight[indices[visible]] += 1
    visible = weight > 0
    if visible.sum() < 16:
        raise ValueError("The calibrated photos do not show enough of the object hull.")
    return xyz[visible], np.rint(color_sum[visible] / weight[visible, None]).astype(np.uint8)


def prepare_scene(images, output, order=None, masks=None, board=False, max_side=1600,
                  marker_mm=MARKER_MM, focal_px=None, label=None, background=(0, 0, 0)):
    sources = source_frames(images, order)
    if len(sources) not in (4, 5):
        raise ValueError(f"Few-view reconstruction needs 4 or 5 photos. Found {len(sources)}.")
    if board and masks is None:
        raise ValueError("Board reconstruction needs --masks to build a 3D visual hull.")
    label = label or Path(images).resolve().name
    if board:
        scene = calibrate_board(make_directory(output), sources, max_side, marker_mm, focal_px, label)
    else:
        scene = reconstruct(images, output, order, holdout_every=None, max_side=max_side,
                            label=label, focal_px=focal_px)

    output = Path(output)
    if masks is not None:
        silhouettes = read_masks(scene, Path(masks))
        views = np.asarray([frame["view"] for frame in scene["frames"]])
        intrinsics = np.asarray(scene["intrinsics"])
        photo_paths = [output / "images" / frame["name"] for frame in scene["frames"]]
        photos = [read_photo(path) for path in photo_paths]
        if board:
            xyz, rgb = hull_points(marker_mm, views, intrinsics, silhouettes, photos)
        else:
            with np.load(output / "points.npz") as cloud:
                keep = mask_points(cloud["xyz"], views, intrinsics, silhouettes)
                xyz, rgb = cloud["xyz"][keep], cloud["rgb"][keep]
            if len(xyz) < 4:
                raise ValueError("Too few COLMAP landmarks are inside the object masks. Use the board workflow.")
        write_ply(output / "sparse.ply", np.column_stack((xyz, rgb)), XYZ + RGB)
        np.savez_compressed(output / "points.npz", xyz=xyz, rgb=rgb)
        fill = np.asarray(background, dtype=np.uint8)
        for path, photo, mask in zip(photo_paths, photos, silhouettes):
            Image.fromarray(np.where(mask[..., None], photo, fill)).save(path)
        scene["masked"] = True
        scene["initial_points"] = len(xyz)
    else:
        scene["initial_points"] = scene["sfm"]["points"]
    save_json(output / "scene.json", scene)
    return scene


def package_few_view(scene_path, model_path, bundle_path, scene, training):
    output = make_directory(bundle_path)
    shutil.copyfile(Path(scene_path) / "sparse.ply", output / "sparse.ply")
    shutil.copyfile(Path(model_path) / "model.ply", output / "model.ply")
    summary = {key: training[key] for key in ("iterations", "max_side", "backend", "splats", "seconds")}
    save_json(output / "scene.json", dict(scene, training=summary))
