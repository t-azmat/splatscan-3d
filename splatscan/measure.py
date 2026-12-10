from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares

from .io import load_json


def triangulate(observations, frames, intrinsics, radial):
    poses, pixels = [], []
    for name, xy in observations.items():
        if name not in frames:
            raise ValueError(f"Unknown calibration photo {name}. Use the original image filename.")
        frame = frames[name]
        if frame["view"] is None or frame["split"] != "train":
            continue
        xy = np.asarray(xy, dtype=np.float64)
        if xy.shape != (2,) or not np.isfinite(xy).all() or (xy < 0).any() or (xy > frame["original_size"]).any():
            raise ValueError(f"Invalid pixel annotation for {name}.")
        pixels.append(xy * frame["annotation_scale"])
        poses.append(frame["view"])
    if len(poses) < 2:
        raise ValueError("Each landmark needs at least two registered training photos.")
    poses = np.asarray(poses)
    distortion = np.array([radial, 0, 0, 0])
    xy = cv2.undistortPoints(np.asarray(pixels).reshape(-1, 1, 2), intrinsics, distortion).reshape(-1, 2)
    focal = intrinsics.diagonal()[:2]

    def residual(point):
        projected = poses[:, :, :3] @ point + poses[:, :, 3]
        depth = projected[:, 2]
        safe_depth = np.where(abs(depth) < 1e-8, 1e-8, depth)
        return (projected[:, :2] / safe_depth[:, None] - xy) * focal, depth

    rays = np.einsum("nki,nk->ni", poses[:, :, :3], np.column_stack((xy, np.ones(len(xy)))))
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    pairs = sorted(combinations(range(len(poses)), 2), key=lambda p: np.dot(rays[p[0]], rays[p[1]]))
    candidate = None
    for i, j in pairs[:250]:
        if abs(np.dot(rays[i], rays[j])) > np.cos(np.deg2rad(1)):
            continue
        point4 = cv2.triangulatePoints(poses[i], poses[j], xy[i], xy[j]).ravel()
        if abs(point4[3]) < 1e-10:
            continue
        point = point4[:3] / point4[3]
        delta, depth = residual(point)
        errors = np.linalg.norm(delta, axis=1)
        good = (errors <= 4) & (depth > 0)
        if good.sum() < 2:
            continue
        score = (good.sum(), -errors[good].mean())
        if candidate is None or score > candidate[0]:
            candidate = (score, point, good)
    if candidate is None:
        raise ValueError("Landmark triangulation failed. Check the clicks and choose views with parallax.")
    _, point, good = candidate
    result = least_squares(lambda xyz: residual(xyz)[0][good].ravel(), point, loss="soft_l1")
    errors, _ = residual(result.x)
    return result.x, {"views_used": int(good.sum()), "views_available": len(poses),
                      "mean_reprojection_px": float(np.linalg.norm(errors[good], axis=1).mean())}


def measure(scene, annotations):
    config = load_json(annotations)
    frames = {}
    for frame in scene["frames"]:
        scale = np.array([scene["width"], scene["height"]]) / frame["original_size"]
        frames[frame["source"]] = dict(frame, annotation_scale=scale)
    intrinsics = np.asarray(scene["intrinsics"])
    points, quality = {}, {}
    for key, observations in config["observations"].items():
        try:
            points[key], quality[key] = triangulate(observations, frames, intrinsics, scene["radial"])
        except ValueError as error:
            raise ValueError(f"Landmark {key}: {error}") from error

    def distance(spec):
        a, b = spec["points"]
        return float(np.linalg.norm(points[a] - points[b]))

    reference = config["reference"]
    span = distance(reference)
    reference_mm = float(reference["distance_mm"])
    if not np.isfinite(reference_mm) or reference_mm <= 0 or span < 1e-9:
        raise ValueError("The scale reference needs a positive length and two distinct landmarks.")
    scale = reference_mm / span
    dimensions = {}
    for axis in ("length", "width", "height"):
        spec = config["dimensions"][axis]
        estimate, actual = distance(spec) * scale, float(spec["caliper_mm"])
        if not np.isfinite(actual) or actual <= 0:
            raise ValueError(f"A positive caliper reading is required for {axis}.")
        error = abs(estimate - actual)
        dimensions[axis] = {
            "estimated_mm": estimate, "ground_truth_mm": actual,
            "absolute_error_mm": error, "relative_error_pct": 100 * error / actual,
            "endpoints": [points[key].tolist() for key in spec["points"]],
        }
    return {
        "millimeters_per_unit": scale, "dimensions": dimensions, "landmark_quality": quality,
        "mean_absolute_error_mm": float(np.mean([d["absolute_error_mm"] for d in dimensions.values()])),
        "mean_relative_error_pct": float(np.mean([d["relative_error_pct"] for d in dimensions.values()])),
    }
