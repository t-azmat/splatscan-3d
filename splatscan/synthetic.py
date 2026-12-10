"""Generate a reproducible textured calibration object and independent annotations."""

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .io import make_directory, save_json


BACKGROUND = (9, 13, 19)
HALF = np.array([0.68, 0.43, 0.50])


def texture(face, rng):
    size = 640
    palettes = [(210, 92, 53), (189, 67, 46), (216, 128, 73),
                (159, 65, 52), (217, 103, 59), (179, 82, 58)]
    base = np.full((size, size, 3), palettes[face], dtype=np.float32)
    for grid, intensity in ((13, 25), (38, 15), (115, 9), (640, 5)):
        grain = rng.normal(0, intensity, (grid, grid)).astype(np.float32)
        base += cv2.resize(grain, (size, size), interpolation=cv2.INTER_CUBIC)[..., None]
    canvas = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    for _ in range(510):
        x, y = rng.integers(14, size - 14, size=2)
        radius = int(rng.integers(1, 6))
        color = tuple(int(c) for c in (rng.integers(115, 252), rng.integers(46, 153), rng.integers(30, 104)))
        draw.ellipse((x, y, x + radius, y + radius), fill=color)
    ink = "#412925"
    cream = "#ffe3a6"
    draw.rounded_rectangle((26, 26, 614, 614), 26, outline=ink, width=8)
    for x, y in ((52, 52), (572, 51), (55, 566), (568, 571)):
        draw.ellipse((x, y, x + 20, y + 20), fill=ink, outline=cream, width=2)
        draw.line((x + 4, y + 15, x + 16, y + 5), fill=cream, width=2)
    if face in (0, 4):
        draw.rounded_rectangle((98, 162, 542, 479), 19, fill="#eac775", outline=ink, width=6)
        draw.rectangle((112, 178, 528, 258), fill=ink)
        draw.text((127, 191), "FIELD LAB", font=ImageFont.load_default(size=47), fill=cream)
        draw.text((130, 274), "CALIBRATION / 01", font=ImageFont.load_default(size=35), fill=ink)
        for x in range(145, 506, 9):
            draw.line((x, 370, x, 430 if x % 5 == 0 else 409), fill=ink, width=int(rng.integers(1, 5)))
    else:
        draw.arc((120, 118, 515, 510), 10, 342, fill=cream, width=13)
        for j in range(18):
            x, y = rng.integers(130, 490, size=2)
            draw.rectangle((x, y, x + 18, y + 9), fill=ink)
        draw.text((255, 265), f"0{face + 1}", font=ImageFont.load_default(size=78), fill=cream,
                  stroke_width=2, stroke_fill=ink)
    return np.asarray(canvas)


def camera_at(angle, elevation):
    center = 3.15 * np.array([math.cos(elevation) * math.sin(angle), math.sin(elevation),
                               math.cos(elevation) * math.cos(angle)])
    forward = -center / np.linalg.norm(center)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    return center, rotation


def render(center, rotation, size, focal, textures):
    u, v = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    rays = np.stack(((u - size / 2) / focal, (v - size / 2) / focal, np.ones_like(u)), axis=-1)
    rays = rays @ rotation
    reciprocal = np.divide(1, rays, out=np.full_like(rays, 1e10), where=np.abs(rays) > 1e-10)
    side_a, side_b = (-HALF - center) * reciprocal, (HALF - center) * reciprocal
    near = np.minimum(side_a, side_b)
    t = near.max(axis=-1)
    hit = (t > 0) & (t <= np.minimum.reduce(np.maximum(side_a, side_b), axis=-1))
    axis = near.argmax(axis=-1)
    points = center + rays * t[..., None]
    image = np.broadcast_to(np.array(BACKGROUND, dtype="uint8"), (size, size, 3)).copy()
    for dim in range(3):
        axes = [j for j in range(3) if j != dim]
        for side in (0, 1):
            mask = hit & (axis == dim) & ((points[..., dim] < 0) == bool(side))
            coords = points[mask][:, axes] / (2 * HALF[axes]) + .5
            if dim != 1:
                coords = coords[:, ::-1] if dim == 0 else coords
                coords[:, 1] = 1 - coords[:, 1]
            if side ^ (dim == 0):
                coords[:, 0] = 1 - coords[:, 0]
            tex = textures[2 * dim + side]
            x, y = (coords * (len(tex) - 1)).astype(int).clip(0, len(tex) - 1).T
            lighting = ((.94, .75), (1.0, .66), (1.0, .80))[dim][side]
            image[mask] = np.rint(tex[y, x] * lighting).clip(0, 255).astype("uint8")
    return image


def generate(output, count=40, size=512):
    if count < 16 or size < 192:
        raise ValueError("The synthetic scene needs at least 16 views and 192 px images.")
    output = make_directory(output)
    photos = output / "photos"
    photos.mkdir()
    rng = np.random.default_rng(582741)
    textures = [texture(i, rng) for i in range(6)]
    focal = size * 1.23
    landmarks = {
        "ref_a": ([0.18, 0.13, HALF[2]], 2), "ref_b": ([0.53, 0.13, HALF[2]], 2),
        "length_a": ([-HALF[0], 0.20, HALF[2]], 2), "length_b": ([HALF[0], 0.20, HALF[2]], 2),
        "width_a": ([HALF[0], 0.20, -HALF[2]], 0), "width_b": ([HALF[0], 0.20, HALF[2]], 0),
        "height_a": ([0.35, -HALF[1], HALF[2]], 2), "height_b": ([0.35, HALF[1], HALF[2]], 2),
    }
    observations = {key: {} for key in landmarks}
    for index in range(count):
        ring = int(index >= count // 2)
        frames = count // 2 if ring == 0 else count - count // 2
        angle = 2 * math.pi * ((index - (count // 2 if ring else 0)) / frames) + .12 + .14 * ring
        center, rotation = camera_at(angle, (.13, .55)[ring])
        name = f"orbit_{index + 1:03d}.png"
        image = render(center, rotation, size, focal, textures)
        Image.fromarray(image).save(photos / name)
        for key, (point, axis) in landmarks.items():
            if center[axis] <= HALF[axis] + .38:
                continue
            xyz = rotation @ (point - center)
            xy = focal * xyz[:2] / xyz[2] + size / 2
            observations[key][name] = np.round(xy, 4).tolist()
    calibration = {
        "reference": {"points": ["ref_a", "ref_b"], "distance_mm": 35},
        "dimensions": {
            "length": {"points": ["length_a", "length_b"], "caliper_mm": 136},
            "width": {"points": ["width_a", "width_b"], "caliper_mm": 100},
            "height": {"points": ["height_a", "height_b"], "caliper_mm": 86},
        },
        "observations": observations,
    }
    save_json(output / "scale.json", calibration)
    save_json(output / "capture.json", {"label": "Synthetic calibration box", "focal_px": focal,
                                        "images": count, "background": list(BACKGROUND)})
