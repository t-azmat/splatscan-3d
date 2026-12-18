import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pycolmap as colmap

from .io import RGB, XYZ, make_directory, save_json, source_frames, stage_frames, write_ply


COLMAP_PAIR_BASE = 2_147_483_647


def rectification_maps(width, height, intrinsics, radial):
    matrix = np.asarray(intrinsics, dtype=np.float64).copy()
    # COLMAP locates pixel centers at half-integers. OpenCV uses integers.
    matrix[:2, 2] -= .5
    return cv2.initUndistortRectifyMap(matrix, np.array([radial, 0, 0, 0]),
                                       None, matrix, (width, height), cv2.CV_32FC1)


def read_photo(path):
    # Decode through bytes to support Unicode workspace paths on Windows.
    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode photo {path}.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def localize_test_views(database_path, reconstruction, frames, camera):
    """Estimate test poses using verified matches to fixed training landmarks."""
    tests = {frame["name"] for frame in frames if frame["split"] == "test"}
    train_images = {image.image_id: image for image in reconstruction.images.values()}
    with sqlite3.connect(database_path) as database:
        images = database.execute("SELECT image_id, name FROM images").fetchall()
        test_ids = {image_id: name for image_id, name in images if name in tests}
        votes = defaultdict(Counter)
        for pair_id, rows, blob in database.execute(
            "SELECT pair_id, rows, data FROM two_view_geometries WHERE rows >= 15"
        ):
            first, second = divmod(pair_id, COLMAP_PAIR_BASE)
            reverse = second in test_ids and first in train_images
            if reverse:
                first, second = second, first
            if first not in test_ids or second not in train_images:
                continue
            matches = np.frombuffer(blob, dtype="<u4").reshape(rows, 2)
            train_points = train_images[second].points2D
            for test_index, train_index in (matches[:, ::-1] if reverse else matches):
                point = train_points[int(train_index)]
                if point.has_point3D():
                    votes[first][int(test_index), point.point3D_id] += 1

        results = {}
        for test_id, name in test_ids.items():
            keypoints = database.execute(
                "SELECT rows, cols, data FROM keypoints WHERE image_id = ?", (test_id,)
            ).fetchone()
            if not keypoints or not keypoints[0]:
                continue
            rows, cols, blob = keypoints
            coordinates = np.frombuffer(blob, dtype="<f4").reshape(rows, cols)
            used_2d, used_3d, xy, xyz = set(), set(), [], []
            for (index, point_id), _ in votes[test_id].most_common():
                if index in used_2d or point_id in used_3d:
                    continue
                used_2d.add(index)
                used_3d.add(point_id)
                xy.append(coordinates[index, :2])
                xyz.append(reconstruction.points3D[point_id].xyz)
            if len(xy) < 12:
                continue
            estimation = colmap.AbsolutePoseEstimationOptions()
            estimation.ransac.max_error = 4.0
            pose = colmap.estimate_and_refine_absolute_pose(xy, xyz, camera, estimation)
            if pose and pose["num_inliers"] >= 12:
                results[name] = (pose["cam_from_world"].matrix(), int(pose["num_inliers"]))
    return results


def reconstruct(images, output, order=None, holdout_every=8, max_side=1600,
                max_features=8192, threads=4, label="Phone capture", focal_px=None, video=False):
    sources = source_frames(images, order)
    few_view = holdout_every is None
    if few_view and len(sources) not in (4, 5):
        raise ValueError(f"Few-view reconstruction needs 4 or 5 photos. Found {len(sources)}.")
    if not few_view and len(sources) < max(8, holdout_every):
        raise ValueError(f"Capture at least {max(8, holdout_every)} views for this split.")
    output = make_directory(output)
    staged = output / "staged"
    frames = stage_frames(sources, staged, holdout_every, max_side)
    mapping_dir = output / "mapping"
    mapping_dir.mkdir()
    database = output / "colmap.db"

    reader = colmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL")
    extraction = colmap.FeatureExtractionOptions(num_threads=threads)
    extraction.sift.max_num_features = max_features
    colmap.extract_features(database, staged, camera_mode=colmap.CameraMode.SINGLE,
                            reader_options=reader, extraction_options=extraction, device=colmap.Device.cpu)
    matching = colmap.FeatureMatchingOptions(num_threads=threads)
    if video:
        pairs = colmap.SequentialPairingOptions(overlap=7, quadratic_overlap=True)
        colmap.match_sequential(database, matching_options=matching, pairing_options=pairs,
                                device=colmap.Device.cpu)
    else:
        colmap.match_exhaustive(database, matching_options=matching, device=colmap.Device.cpu)

    if focal_px:
        with sqlite3.connect(database) as connection:
            for camera_id, width, blob in connection.execute("SELECT camera_id, width, params FROM cameras").fetchall():
                intrinsics = np.frombuffer(blob, dtype="<f8").copy()
                intrinsics[0] = focal_px * width / frames[0]["original_size"][0]
                connection.execute("UPDATE cameras SET params=?, prior_focal_length=1 WHERE camera_id=?",
                                   (intrinsics.tobytes(), camera_id))
    mapping = colmap.IncrementalPipelineOptions(num_threads=threads, random_seed=42)
    train_names = {frame["name"] for frame in frames if frame["split"] == "train"}
    mapping.image_names = sorted(train_names)
    mapping.min_model_size = 3
    if video:
        # Short phone sweeps often have small baselines and near-planar faces.
        mapping.mapper.init_min_num_inliers = 35
        mapping.mapper.init_min_tri_angle = 5
        mapping.mapper.abs_pose_min_num_inliers = 18
        mapping.ba_refine_extra_params = False
        mapping.ba_refine_focal_length = focal_px is None
        mapping.mapper.abs_pose_refine_extra_params = False
        mapping.mapper.abs_pose_refine_focal_length = focal_px is None
        mapping.ba_global_function_tolerance = 1e-5
        mapping.ba_local_function_tolerance = 1e-5
        mapping.max_num_models = 4
    if few_view:
        mapping.mapper.init_min_num_inliers = 30
        mapping.mapper.init_min_tri_angle = 8
        mapping.mapper.abs_pose_min_num_inliers = 20
    reconstructions = colmap.incremental_mapping(database, staged, mapping_dir, options=mapping)
    if not reconstructions:
        fallback = " The ArUco board and masks can handle wider angles." if few_view else ""
        raise ValueError("COLMAP found no reconstruction. Check focus, overlap, and visible texture." + fallback)
    model = max(reconstructions.values(), key=lambda r: (r.num_reg_images(), r.num_points3D()))
    if few_view and model.num_reg_images() != len(sources):
        raise ValueError(f"COLMAP registered {model.num_reg_images()}/{len(sources)} photos. "
                         "Increase their overlap or use the ArUco board and masks for wide baselines.")
    if model.num_points3D() < 4:
        raise ValueError("The largest COLMAP component has too few triangulated points.")
    model.update_point_3d_errors()
    sparse = output / "sparse"
    sparse.mkdir()
    model.write_text(sparse)
    train = {image.name: image.cam_from_world().matrix() for image in model.images.values()}
    if not train.keys() <= train_names:
        raise RuntimeError("COLMAP included an evaluation view in the training reconstruction.")
    camera = next(iter(model.cameras.values()))
    heldout = {} if few_view else localize_test_views(database, model, frames, camera)
    fx, cx, cy, radial = camera.params
    matrix = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]])
    maps = rectification_maps(camera.width, camera.height, matrix, radial)
    rectified = output / "images"
    rectified.mkdir()
    for frame in frames:
        name = frame["name"]
        pose = train.get(name)
        if name in heldout:
            pose, frame["pose_inliers"] = heldout[name]
        frame["view"] = pose.tolist() if pose is not None else None
        if pose is not None:
            result = cv2.remap(read_photo(staged / name), *maps, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            (rectified / name).write_bytes(cv2.imencode(".png", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))[1].tobytes())

    cloud = np.asarray([[*point.xyz, *point.color] for point in model.points3D.values()])
    write_ply(output / "sparse.ply", cloud, XYZ + RGB)
    np.savez_compressed(output / "points.npz", xyz=cloud[:, :3], rgb=cloud[:, 3:].astype("uint8"))
    manifest = {
        "label": label, "width": camera.width, "height": camera.height,
        "intrinsics": matrix.tolist(), "radial": float(radial), "frames": frames,
        "sfm": {
            "images": len(frames), "registered": len(train) + len(heldout),
            "training_registered": len(train), "heldout_localized": len(heldout),
            "heldout_total": sum(frame["split"] == "test" for frame in frames),
            "points": len(cloud), "mean_reprojection_px": model.compute_mean_reprojection_error(),
        },
    }
    if few_view:
        manifest["mode"] = "few-view"
        manifest["pose_method"] = "colmap"
    save_json(output / "scene.json", manifest)
    return manifest
