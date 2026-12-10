import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from splatscan.calibration import save_board
from splatscan.few_view import package_few_view, prepare_scene
from splatscan.gaussian import train


def capture_board(root, count):
    """Render a stationary box onto a printed board from widely spaced cameras."""
    board_path = root / "board.png"
    save_board(board_path)
    board = np.asarray(Image.open(board_path).convert("RGB"))
    height, width = board.shape[:2]
    source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    corners = np.array([[-.008, -.008, 0], [.188, -.008, 0], [.188, .188, 0], [-.008, .188, 0]])
    size, focal = 512, 720
    principal = (size - 1) / 2
    matrix = np.array([[focal, 0, principal], [0, focal, principal], [0, 0, 1.]])
    center, half = np.array([.09, .09, -.027]), np.array([.035, .025, .027])
    x, y = np.meshgrid(np.arange(size), np.arange(size))
    rays = np.stack(((x - principal) / focal, (y - principal) / focal, np.ones_like(x)), axis=-1)
    photos, masks = root / "photos", root / "masks"
    photos.mkdir()
    masks.mkdir()
    for index in range(count):
        angle = index * 2 * np.pi / count + .24
        eye = center + [.29 * np.cos(angle), .29 * np.sin(angle), -.25 - .04 * (index % 2)]
        forward = (center - eye) / np.linalg.norm(center - eye)
        right = np.cross(forward, [0, 0, -1])
        right /= np.linalg.norm(right)
        rotation = np.stack((right, np.cross(forward, right), forward))
        image = (corners - eye) @ rotation.T @ matrix.T
        pixel_corners = (image[:, :2] / image[:, 2, None]).astype("float32")
        transform = cv2.getPerspectiveTransform(source, pixel_corners)
        photo = cv2.warpPerspective(board, transform, (size, size), borderValue=(48, 55, 66))

        world_rays = rays @ rotation
        safe = np.where(np.abs(world_rays) < 1e-9, 1e-9, world_rays)
        first, second = (center - half - eye) / safe, (center + half - eye) / safe
        entry, exit = np.minimum(first, second), np.maximum(first, second)
        distance = entry.max(axis=-1)
        hit = (distance > 0) & (distance <= exit.min(axis=-1))
        xyz = eye + world_rays[hit] * distance[hit, None]
        face = entry.argmax(axis=-1)[hit]
        palette = np.array([[217, 77, 52], [203, 139, 68], [66, 137, 151]])
        pattern = 35 * np.sin(xyz * 710).mean(axis=1)
        photo[hit] = np.clip(palette[face] + pattern[:, None], 0, 255).astype(np.uint8)
        Image.fromarray(photo).save(photos / f"{index}.png")
        Image.fromarray(hit.astype(np.uint8) * 255).save(masks / f"{index}.png")
    return photos, masks


class FewViewTests(unittest.TestCase):
    def test_four_photos_calibrate_and_train_from_fresh_geometry(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            photos, masks = capture_board(root, 4)
            scene_path = root / "scene"
            scene = prepare_scene(photos, scene_path, masks=masks, board=True)
            self.assertEqual(scene["pose_method"], "aruco-board")
            self.assertLess(scene["calibration"]["rms_px"], 1)
            self.assertGreater(scene["initial_points"], 100)
            self.assertTrue(all(frame["split"] == "train" for frame in scene["frames"]))

            model = root / "model"
            metadata = train(scene_path, model, iterations=4, max_side=64, backend="torch", device="cpu", cap=120)
            self.assertEqual(metadata["initialization"], "capture_geometry")
            self.assertEqual(len(metadata["train"]), 4)
            self.assertTrue(np.isfinite(metadata["history"][-1]["loss"]))
            with np.load(model / "gaussians.npz") as parameters:
                self.assertFalse(np.allclose(parameters["opacities"], -.4))
            bundle = root / "bundle"
            package_few_view(scene_path, model, bundle, scene, metadata)
            manifest = json.loads((bundle / "scene.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["training"]["iterations"], 4)
            self.assertTrue((bundle / "model.ply").is_file())
            self.assertTrue((bundle / "sparse.ply").is_file())

    def test_five_photos_produce_scaled_initial_points(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            photos, masks = capture_board(root, 5)
            scene = prepare_scene(photos, root / "scene", masks=masks, board=True)
            self.assertEqual(len(scene["frames"]), 5)
            self.assertEqual(scene["millimeters_per_unit"], 1000)
            views = np.asarray([frame["view"] for frame in scene["frames"]])
            centers = -np.einsum("nki,nk->ni", views[:, :, :3], views[:, :, 3])
            np.testing.assert_allclose(np.linalg.norm(centers[:, :2] - .09, axis=1), .29, atol=.008)
            with np.load(root / "scene" / "points.npz") as cloud:
                span = np.ptp(cloud["xyz"], axis=0)
                # A silhouette hull can extend beyond the real object along unseen edges.
                self.assertTrue(np.all(span >= [.065, .045, .049]))
                self.assertTrue(np.all(span <= [.100, .080, .084]))

    def test_board_requires_masks_and_four_or_five_photos(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            photos, _ = capture_board(root, 4)
            with self.assertRaisesRegex(ValueError, "needs --masks"):
                prepare_scene(photos, root / "scene", board=True)
            (photos / "3.png").write_bytes((photos / "2.png").read_bytes())
            with self.assertRaisesRegex(ValueError, "repeats an earlier photo"):
                prepare_scene(photos, root / "duplicate", board=True, masks=root / "masks")
            (photos / "3.png").unlink()
            with self.assertRaisesRegex(ValueError, "needs 4 or 5"):
                prepare_scene(photos, root / "scene")


if __name__ == "__main__":
    unittest.main()
