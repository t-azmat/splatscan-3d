"""Optional object export by intersecting user selections in registered views."""
from pathlib import Path
import shutil

import cv2
import numpy as np

from .io import load_json, save_json


def crop_views(scene):
    train = [f for f in scene["frames"] if f["split"] == "train" and f["view"]]
    return [train[round((len(train)-1) * q)] for q in (.12, .5, .88)]


def pick_regions(scene_path, scene):
    import tkinter as tk
    from PIL import Image, ImageTk

    regions = {}
    for frame in crop_views(scene):
        window = tk.Tk()
        window.title(f"Select object in view {len(regions)+1} of 3")
        tk.Label(window, text="Drag a rectangle around the object, then press Enter. Close to skip cropping.",
                 padx=12, pady=10).pack()
        with Image.open(scene_path / "images" / frame["name"]) as image:
            image.thumbnail((920, min(720, window.winfo_screenheight()-180)))
            w, h = image.size
            photo = ImageTk.PhotoImage(image)
        canvas = tk.Canvas(window, width=w, height=h, highlightthickness=0)
        canvas.pack()
        canvas.create_image(0, 0, anchor="nw", image=photo)
        box = canvas.create_rectangle(0, 0, 0, 0, outline="#22ff77", width=2)
        start = []

        def press(event):
            start[:] = [event.x, event.y]
            canvas.coords(box, *start, *start)

        def drag(event):
            if start:
                canvas.coords(box, *start, min(max(event.x, 0), w), min(max(event.y, 0), h))

        def confirm(event):
            x, y, right, bottom = canvas.coords(box)
            x, right = sorted((x, right))
            y, bottom = sorted((y, bottom))
            if right - x > 5 and bottom - y > 5:
                regions[frame["name"]] = [[x/w, y/h], [right/w, y/h], [right/w, bottom/h], [x/w, bottom/h]]
                window.destroy()

        canvas.bind("<Button-1>", press)
        canvas.bind("<B1-Motion>", drag)
        window.bind("<Return>", confirm)
        window.mainloop()
        if frame["name"] not in regions:
            return None
    return regions


def crop_mask(points, scene, regions):
    width, height = scene["width"], scene["height"]
    views = {f["name"]: np.array(f["view"]) for f in scene["frames"] if f["view"] and f["split"] == "train"}
    keep = np.ones(len(points), dtype=bool)
    if len(regions) < 2 or not regions.keys() <= views.keys():
        raise ValueError("Specify regions for at least two registered training frames.")
    for name, polygon in regions.items():
        view = views[name]
        xy = (points @ view[:, :3].T + view[:, 3]) @ np.array(scene["intrinsics"]).T
        uv = np.floor(xy[:, :2] / xy[:, 2:].clip(1e-6)).astype(np.int64)
        mask = np.zeros((height, width), np.uint8)
        vertices = np.rint(np.array(polygon) * [width, height]).astype(np.int32)
        cv2.fillPoly(mask, [vertices], 1)
        u, v = uv.T
        # A selection touching the boundary can indicate a partially visible
        # object. Let the other views constrain that side of the selection.
        keep &= xy[:, 2] > 0
        keep &= mask[v.clip(0, height-1), u.clip(0, width-1)].astype(bool)
    return keep


def export_object(output, regions=None, views=None):
    output = Path(output)
    model, bundle = output / "model", output / "bundle"
    scene = load_json(output / "scene" / "scene.json")
    if views is None and regions is None:
        regions = pick_regions(output / "scene", scene)
    if not regions and not views:
        return
    with np.load(model / "gaussians.npz") as archive:
        if views:
            keep = np.mean([v.inside(archive["means"]) for v in views], axis=0) >= .8
            regions = {"method": "sam2", "views": [v.name for v in views]}
        else:
            keep = crop_mask(archive["means"], scene, regions)
        if keep.sum() < 4:
            raise ValueError("Too few Gaussians inside the selections. The full scan is still available.")
        # Broad background splats can have their centers inside a silhouette.
        extent = np.ptp(np.percentile(archive["means"][keep], [5, 95], axis=0), axis=0)
        small = np.exp(archive["scales"]).max(axis=1) <= .09 * np.linalg.norm(extent)
        if (keep & small).sum() >= 4:
            keep &= small
        np.savez_compressed(model / "object.npz", **{key: archive[key][keep] for key in archive.files})
    # The project's binary PLY has one fixed-size record per Gaussian in NPZ order.
    header, payload = (model / "model.ply").read_bytes().split(b"end_header\n", 1)
    header = header.replace(f"element vertex {len(keep)}\n".encode(), f"element vertex {keep.sum()}\n".encode())
    rows = np.frombuffer(payload, dtype=np.uint8).reshape(len(keep), -1)
    (model / "object.ply").write_bytes(header + b"end_header\n" + rows[keep].tobytes())
    save_json(model / "regions.json", regions)
    shutil.copyfile(model / "object.ply", bundle / "object.ply")
    report = load_json(bundle / "report.json")
    report["object_splats"] = int(keep.sum())
    save_json(bundle / "report.json", report)
    print(f"Exported {keep.sum()} object splats to {model / 'object.ply'}")
