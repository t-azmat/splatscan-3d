"""Reconstruct a closed, scale-free surface from silhouettes and SfM depths."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import Delaunay, QhullError
from skimage.measure import marching_cubes
import trimesh

from .io import load_json


@dataclass
class View:
    name: str
    camera: np.ndarray
    mask: np.ndarray
    photo: np.ndarray
    eye: np.ndarray

    def project(self, xyz):
        q = xyz @ self.camera[:, :3].T + self.camera[:, 3]
        q[:, :2] /= np.maximum(q[:, 2:], 1e-7)
        return q

    def inside(self, xyz):
        q = self.project(xyz)
        h, w = self.mask.shape
        x, y = np.floor(q[:, :2]).astype(np.int64).T
        return ((q[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h) &
                self.mask[y.clip(0, h-1), x.clip(0, w-1)].astype(bool))


def load_views(root, index):
    scene = load_json(root / "scene/scene.json")
    train, test = [], []
    for frame in scene["frames"]:
        name = frame["name"]
        if name not in index["masks"] or not frame["view"]:
            continue
        with Image.open(root / "masks" / name) as image:
            mask = np.asarray(image.convert("L")) > 127
        with Image.open(root / "scene/images" / name) as image:
            rgb = np.asarray(image.convert("RGB"))
        if not mask.any() or mask.shape != rgb.shape[:2]:
            raise ValueError(f"Empty or wrong-sized mask for {name}")
        pose = np.array(frame["view"])
        view = View(name, np.array(scene["intrinsics"]) @ pose, mask.astype(np.uint8), rgb,
                    -pose[:, :3].T @ pose[:, 3])
        (train if frame["split"] == "train" else test).append(view)
    if len(train) < 4:
        raise ValueError("Need four usable object masks. Keep the entire subject centered.")
    # Suppress sudden changes of target, e.g. a whole wall replacing a small object.
    areas = np.array([v.mask.mean() for v in train])
    good = (areas > np.median(areas)*.25) & (areas < np.median(areas)*3)
    if good.sum() >= 4:
        train = [v for v, ok in zip(train, good) if ok]
    # A centered prompt may switch to the background if the subject leaves
    # the middle of the frame. Establish consensus from training data only.
    with np.load(root / "scene/points.npz") as cloud:
        xyz = cloud["xyz"]
    votes = np.mean([v.inside(xyz) for v in train], axis=0)
    anchors = xyz[votes > .5]
    if len(anchors) >= 20:
        consistent = [v for v in train if v.inside(anchors).mean() >= .3]
        if len(consistent) >= 4:
            train = consistent
            test = [v for v in test if v.inside(anchors).mean() >= .3]
    return train, test


def locate(views, landmarks):
    rays, eyes, lengths = [], [], []
    for v in views:
        x, y, w, h = cv2.boundingRect(v.mask)
        inverse = np.linalg.inv(v.camera[:, :3])
        ray = inverse @ [x+w/2, y+h/2, 1]
        rays.append(ray / np.linalg.norm(ray))
        eyes.append(v.eye)
        lengths.append(np.linalg.norm(inverse @ ([w, 0, 0] if w > h else [0, h, 0])))
    eyes = np.array(eyes)
    rays = np.array(rays)
    planes = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    weight = np.ones(len(views))
    for _ in range(5):
        A = planes * weight[:, None, None]
        center = np.linalg.lstsq(A.sum(0), np.einsum("nij,nj->i", A, eyes), rcond=None)[0]
        error = np.linalg.norm(np.einsum("nij,nj->ni", planes, center-eyes), axis=1)
        weight = 1 / np.maximum(error, max(1e-5, np.median(error)))
    distance = np.einsum("ij,ij->i", center-eyes, rays)
    if np.median(distance) <= 0:
        raise ValueError("Object rays do not intersect in front of the camera. Check masks and poses.")
    length = np.median(distance * lengths)
    support = np.mean([v.inside(landmarks) for v in views], axis=0)
    points = landmarks[support >= .8]
    if len(points) >= 12:
        # A plane of landmarks is useful for depth, but may cover just a logo.
        depth_shift = (np.median(points, axis=0) - center) @ rays.mean(0)
        if abs(depth_shift) > length*.35:
            center += rays.mean(0) * depth_shift
    directions = eyes - center
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    span = np.degrees(np.arccos(np.clip((directions @ directions.T).min(), -1, 1)))
    if span < 3 or length < 1e-6:
        raise ValueError("Insufficient parallax. Move the phone around the stationary object.")
    return center, length, points, float(span)


def depth_map(view, points, length):
    """Interpolate supported inverse depths within short triangles only."""
    depth = np.zeros_like(view.mask, dtype=np.float32)
    if len(points) < 6:
        return depth
    q = view.project(points[view.inside(points)])
    if len(q) < 6:
        return depth
    try:
        tri = Delaunay(q[:, :2])
    except QhullError:
        return depth
    # At occlusions use the near side only when there is local support.
    xy = np.column_stack(np.nonzero(view.mask)[::-1])
    face = tri.find_simplex(xy+.5)
    indices = tri.simplices[face]
    xyz = q[indices]
    limit = .22 * max(cv2.boundingRect(view.mask)[2:])
    valid = ((face >= 0) & (np.ptp(xyz[:, :, 2], axis=1) < length*.12) &
             (np.ptp(xyz[:, :, :2], axis=1).max(1) < limit))
    transform = tri.transform[face[valid]]
    x, y = xy[valid].T
    weights = np.einsum("nij,nj->ni", transform[:, :2], xy[valid]+.5-transform[:, 2])
    weights = np.c_[weights, 1-weights.sum(1)]
    depth[y, x] = 1 / (weights / xyz[valid, :, 2]).sum(1)
    return depth


def fit_box(views, points, center, length):
    """Optional rectangular prior for packaging with an unobserved back."""
    from itertools import product
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    corners = np.array(list(product([-1, 1], repeat=3)))
    angles = np.arange(48) * np.pi/24
    directions = np.array([np.cos(angles), np.sin(angles)])
    targets = []
    for v in views:
        # Erode thin accessories by taking a robust silhouette support.
        xy = np.column_stack(np.nonzero(v.mask)[::-1]) + .5
        targets.append(np.percentile(xy[::4] @ directions, 99.93, axis=0))
    cameras = np.stack([v.camera for v in views])
    reference = views[len(views)//2]
    inverse = np.linalg.inv(reference.camera[:, :3])
    R, _ = np.linalg.qr(inverse)
    if np.linalg.det(R) < 0:
        R[:, -1] *= -1

    def unpack(x):
        return center + x[:3]*length, R @ Rotation.from_rotvec(x[3:6]).as_matrix(), length*np.exp(x[6:])

    def objective(x):
        c, axes, extent = unpack(x)
        xyz = (corners * extent) @ axes.T + c
        q = xyz @ cameras[:, :, :3].transpose(0, 2, 1) + cameras[:, None, :, 3]
        uv = q[:, :, :2] / np.maximum(q[:, :, 2:], .001)
        error = (((uv @ directions).max(1) - targets) * (1 + 4*np.cos(2*angles)**16)).ravel()
        if len(points):
            offset = np.abs((points-c) @ axes) - extent
            sdf = np.linalg.norm(np.maximum(offset, 0), axis=1) + np.minimum(0, offset.max(1))
            error = np.r_[error, sdf/length * 80]
        return error

    _, _, w, h = cv2.boundingRect(reference.mask)
    start = np.log(np.array([w, h, min(w, h)*.65]) / (2*max(w,h)))
    options = [least_squares(objective, np.r_[np.zeros(3), 0, angle, 0, start],
                             loss="soft_l1", f_scale=2, max_nfev=120) for angle in (-.5, 0, .5)]
    c, axes, extent = unpack(min(options, key=lambda result: result.cost).x)
    if np.any(extent < length*.005) or np.any(extent > length):
        raise ValueError("A box could not be fitted. Use the general shape setting.")
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = axes, c
    return trimesh.creation.box(extents=2*extent, transform=transform)


def observed_points(root, views):
    """Visibility comes from COLMAP tracks, not projection through the object."""
    import pycolmap
    model = pycolmap.Reconstruction(root / "scene/sparse")
    observations = {}
    for v in views:
        image = model.find_image_with_name(v.name)
        xyz = np.array([model.points3D[p.point3D_id].xyz for p in image.points2D if p.has_point3D()])
        observations[v.name] = xyz.reshape(-1,3)
    return observations


def vertical_support(views, points, span, delta):
    """Limit unseen top/bottom cones only for well-tracked, level orbits."""
    if span < 110 or len(points) < 150:
        return None
    ys = []
    for v in views:
        down = np.linalg.solve(v.camera[:, :3], [0., 1., 0.])
        ys.append(down / np.linalg.norm(down))
    axis = np.mean(ys, axis=0)
    if np.linalg.norm(axis) < .8:
        return None
    axis /= np.linalg.norm(axis)
    coverage = []
    for v in views:
        _, top, _, height = cv2.boundingRect(v.mask)
        lower, upper = np.percentile(v.project(points)[:, 1], [.5, 99.5])
        coverage.append((min(top+height, upper) - max(top, lower)) / height)
    if np.median(coverage) < .83:
        return None
    lo, hi = np.percentile(points @ axis, [.5, 99.5])
    return axis, lo-delta, hi+delta


def carve(views, landmarks, resolution=128, shape="general", observations=None):
    center, length, points, span = locate(views, landmarks)
    if shape == "box":
        mesh = fit_box(views, points, center, length)
        return mesh, dict(camera_span_deg=round(span, 2), depth_landmarks=len(points),
                          clipped=False, watertight=True, vertices=8, triangles=12)
    # Evaluate in slabs to bound peak memory.
    n = resolution
    delta = length * 1.55 / n
    low = center - n * delta / 2
    depth = [depth_map(v, observations[v.name], length) if observations else
             np.zeros(v.mask.shape, np.float32) for v in views]
    direction = center - np.mean([v.eye for v in views], axis=0)
    direction /= max(np.linalg.norm(direction), 1e-8)
    limited = span < 65 and len(points) >= 16
    if limited:
        near, far = np.percentile(points @ direction, [2, 98])
    upright = vertical_support(views, points, span, delta)
    field = np.zeros((n, n, n), np.float32)
    for start in range(0, n, 6):
        stop = min(start+6, n)
        coords = np.mgrid[start:stop, :n, :n].reshape(3, -1).T
        xyz = low + coords * delta
        hits = np.zeros(len(coords), np.int32)
        free = np.zeros_like(hits)
        for v, d in zip(views, depth):
            q = v.project(xyz)
            h, w = d.shape
            x, y = np.floor(q[:, :2]).astype(np.int64).T
            idx = np.flatnonzero((q[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
            hits[idx] += v.mask[y[idx], x[idx]]
            free[idx] += d[y[idx], x[idx]] > q[idx, 2] + 1.5*delta
        required = len(views) - (max(1, len(views)//16) if len(views) > 6 else 0)
        inside = (hits >= required) & (free < max(2, len(views)*.18))
        if limited:
            z = xyz @ direction
            inside &= (z >= near-.05*length) & (z <= far+.05*length)
        if upright is not None:
            axis, lo, hi = upright
            height = xyz @ axis
            inside &= (height >= lo) & (height <= hi)
        field[start:stop] = inside.reshape(stop-start, n, n)
    labels, count = ndimage.label(field)
    if not count:
        raise ValueError("No common volume in the masks. Check the subject and camera poses.")
    largest = np.argmax(np.bincount(labels.ravel())[1:])+1
    solid = ndimage.binary_fill_holes(labels == largest)
    if solid.sum() < 100:
        raise ValueError("Too little common volume. Try a slower orbit with the object centered.")
    clipped = any(np.take(solid, [0, n-1], axis=i).any() for i in range(3))
    smooth = ndimage.gaussian_filter(np.pad(solid.astype('f'), 2), .85)
    verts, faces, _, _ = marching_cubes(smooth, level=.5, allow_degenerate=False)
    mesh = trimesh.Trimesh(vertices=low+(verts-2)*delta, faces=faces, process=True)
    if mesh.body_count > 1:
        mesh = max(mesh.split(only_watertight=False), key=lambda part: part.area)
    mesh.fix_normals()
    if len(mesh.faces) > 9000:
        simplified = mesh.simplify_quadric_decimation(face_count=9000)
        if simplified.is_watertight:
            mesh = simplified
    trimesh.smoothing.filter_taubin(mesh, iterations=6)
    mesh.fix_normals()
    return mesh, dict(camera_span_deg=round(span, 2), depth_landmarks=len(points),
                      depth_pixels=sum(int(np.count_nonzero(d)) for d in depth),
                      depth_bounded=bool(limited), height_bounded=upright is not None,
                      clipped=bool(clipped), watertight=bool(mesh.is_watertight),
                      vertices=len(mesh.vertices), triangles=len(mesh.faces), voxel_size=float(delta))
