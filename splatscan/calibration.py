"""Printable ArUco frame and camera calibration for a stationary object."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .io import stage_frames
from .sfm import read_photo, rectification_maps


MARKER_MM = 30.0
GRID_SIZE = 5


def marker_layout(marker_width):
    step = 1.25 * marker_width
    for row in range(GRID_SIZE):
        for column in range(GRID_SIZE):
            if row in (0, GRID_SIZE - 1) or column in (0, GRID_SIZE - 1):
                yield row * GRID_SIZE + column, column * step, row * step


def dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)


def save_board(path):
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError("Use a .png filename for the printable board.")
    if path.exists():
        raise ValueError(f"{path} already exists.")
    pixels_per_mm = 10
    marker_pixels = int(MARKER_MM * pixels_per_mm)
    span = int(6 * marker_pixels)
    margin = 8 * pixels_per_mm
    board = np.full((span + 2 * margin, span + 2 * margin), 255, dtype=np.uint8)
    codes = dictionary()
    for marker_id, x, y in marker_layout(marker_pixels):
        left, top = margin + int(x), margin + int(y)
        board[top:top + marker_pixels, left:left + marker_pixels] = cv2.aruco.generateImageMarker(
            codes, marker_id, marker_pixels,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(board).save(path, dpi=(254, 254))


def board_observations(photos, frames, marker_width):
    options = cv2.aruco.DetectorParameters()
    options.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary(), options)
    offsets = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    marker_corners = {marker_id: offsets * marker_width + np.asarray([x, y, 0], dtype=np.float32)
                      for marker_id, x, y in marker_layout(marker_width)}
    world, pixels = [], []
    for photo, frame in zip(photos, frames):
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY))
        matches = {int(marker_id): corner.reshape(4, 2) for marker_id, corner in
                   zip(ids.ravel() if ids is not None else [], corners) if int(marker_id) in marker_corners}
        if len(matches) < 4:
            raise ValueError(f"{frame['source']} shows only {len(matches)} board markers. Keep at least four visible.")
        world.append(np.concatenate([marker_corners[marker_id] for marker_id in matches]))
        pixels.append(np.concatenate(list(matches.values())))
        if np.linalg.svd(world[-1][:, :2] - world[-1][:, :2].mean(axis=0), compute_uv=False)[1] < marker_width:
            raise ValueError(f"{frame['source']} needs visible markers spread across the board.")
    return world, pixels


def calibrate_board(output, sources, max_side, marker_mm, focal_px, label):
    staged = output / "staged"
    frames = stage_frames(sources, staged, None, max_side)
    photos = [read_photo(staged / frame["name"]) for frame in frames]
    height, width = photos[0].shape[:2]
    world, pixels = board_observations(photos, frames, marker_mm / 1000)
    focal = focal_px * width / frames[0]["original_size"][0] if focal_px else 1.2 * max(width, height)
    intrinsics = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.]])
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_PRINCIPAL_POINT |
             cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    rms, intrinsics, distortion, rotations, translations, _, _, errors = cv2.calibrateCameraExtended(
        world, pixels, (width, height), intrinsics, None, flags=flags,
    )
    focal = intrinsics[0, 0]
    if (not np.isfinite(rms) or not np.isfinite(distortion).all() or abs(distortion.ravel()[0]) > .5 or
            not .35 * max(width, height) < focal < 4 * max(width, height)):
        raise ValueError("Board calibration was unstable. Keep the board flat and use one lens at several angles.")
    intrinsics[:2, 2] += .5
    radial = float(distortion.ravel()[0])
    maps = rectification_maps(width, height, intrinsics, radial)
    images = output / "images"
    images.mkdir()
    for frame, photo, angle, shift, error in zip(frames, photos, rotations, translations, errors.ravel()):
        rotation = cv2.Rodrigues(angle)[0]
        center = -rotation.T @ shift
        if center[2, 0] >= 0 or not np.isfinite(error) or error > 4:
            raise ValueError(f"Board pose failed for {frame['source']} (reprojection RMS {error:.2f} px).")
        frame["view"] = np.column_stack((rotation, shift)).tolist()
        frame["board_reprojection_px"] = float(error)
        rgb = cv2.remap(photo, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Image.fromarray(rgb).save(images / frame["name"])

    return {
        "mode": "few-view", "pose_method": "aruco-board", "label": label,
        "width": width, "height": height, "intrinsics": intrinsics.tolist(), "radial": radial,
        "frames": frames, "marker_mm": marker_mm, "millimeters_per_unit": 1000,
        "calibration": {"rms_px": float(rms)},
    }
