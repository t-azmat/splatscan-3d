import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def scene_hash(directory):
    return hashlib.sha256((Path(directory) / "scene.json").read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def make_directory(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"{path} already contains files. Choose a fresh output directory.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def source_frames(folder, order):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Image folder does not exist: {folder}")
    files = {p.name: p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    if order:
        names = [line.strip() for line in Path(order).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if len(names) != len(files) or set(names) != set(files):
            raise ValueError("The order file must list every input image exactly once.")
    else:
        names = sorted(files, key=lambda name: [int(x) if x.isdigit() else x.casefold()
                                                for x in re.split(r"(\d+)", name)])
    return [files[name] for name in names]


def stage_frames(sources, directory, holdout_every, max_side):
    directory.mkdir()
    frames = []
    expected_size = None
    seen = set()
    for index, path in enumerate(sources, 1):
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            original_size = image.size
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        if expected_size is None:
            expected_size = image.size
        if image.size != expected_size:
            raise ValueError("Use one phone lens and a consistent capture orientation and resolution.")
        if holdout_every is None:
            fingerprint = hashlib.sha256(image.tobytes()).digest()
            if fingerprint in seen:
                raise ValueError(f"{path.name} repeats an earlier photo. Use distinct camera views.")
            seen.add(fingerprint)
        name = f"{index:05d}.png"
        image.save(directory / name)
        frames.append({
            "name": name,
            "source": path.name,
            "original_size": list(original_size),
            "split": "test" if holdout_every and index % holdout_every == 0 else "train",
        })
    return frames


def write_ply(path, data, fields):
    """Write a binary little-endian vertex-only PLY."""
    vertices = np.empty(len(data), dtype=fields)
    for index, (name, _) in enumerate(fields):
        vertices[name] = data[:, index]
    types = {"<f4": "float", "u1": "uchar"}
    properties = "\n".join(f"property {types[dtype]} {name}" for name, dtype in fields)
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n{properties}\nend_header\n"
    with Path(path).open("wb") as file:
        file.write(header.encode("ascii"))
        vertices.tofile(file)


XYZ = [(name, "<f4") for name in ("x", "y", "z")]
RGB = [(name, "u1") for name in ("red", "green", "blue")]
