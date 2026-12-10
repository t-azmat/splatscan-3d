import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from splatscan.few_view import INPUT_SIZE, capture_inputs, reconstruct_few


class FewViewTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.photos = self.root / "photos"
        self.photos.mkdir()
        for index in range(4):
            Image.new("RGB", (640, 480), (120, index * 60, 40)).save(self.photos / f"{index}.png")

    def prediction(self, views):
        xyz = np.array([[0, 0, 2], [.06, 0, 2], [0, .06, 2], [.1, .1, 2], [.9, 0, 2], [0, 0, -1]])
        poses = np.repeat(np.eye(4)[None], views, axis=0)
        poses[:, 0, 3] = np.linspace(-.06, .06, views)
        intrinsics = np.repeat(np.array([[1., 0, .5], [0, 1., .5], [0, 0, 1.]])[None], views, axis=0)
        params = {
            "means": xyz, "scales": np.full(xyz.shape, .02),
            "rotations": np.tile([0, 0, 0, 1], (len(xyz), 1)),
            "opacity": np.linspace(.2, .7, len(xyz)), "sh_dc": np.zeros_like(xyz),
        }
        return params, poses, intrinsics

    def run_reconstruction(self, masks=None, cap=0):
        output = self.root / "result"
        with patch("splatscan.few_view.predict", side_effect=lambda images, *_: self.prediction(len(images))) as model:
            reconstruct_few(self.photos, output, self.root / "backend", "test-only", masks=masks, max_splats=cap)
        return output, model.call_args.args[0]

    def test_four_photo_bundle_uses_standard_gaussian_ply(self):
        output, inputs = self.run_reconstruction(cap=4)
        self.assertEqual(inputs.shape, (4, INPUT_SIZE, INPUT_SIZE, 3))
        scene = json.loads((output / "scene.json").read_text(encoding="utf-8"))
        self.assertEqual(scene["method"], "anysplat")
        self.assertEqual(len(scene["frames"]), 4)
        self.assertEqual(scene["splats"], 4)
        self.assertAlmostEqual(scene["frames"][0]["view"][0][3], .06)
        self.assertEqual(scene["frames"][0]["intrinsics"][0][0], INPUT_SIZE)
        ply = (output / "model.ply").read_bytes()
        header, binary = ply.split(b"end_header\n", 1)
        self.assertIn(b"element vertex 4\n", header)
        self.assertEqual(len(binary), 4 * 17 * 4)
        with np.load(output / "gaussians.npz") as splats:
            np.testing.assert_allclose(np.exp(splats["scales"]), .02)
            np.testing.assert_array_equal(splats["quats"][0], [1, 0, 0, 0])
            np.testing.assert_allclose(1 / (1 + np.exp(-splats["opacities"])), [.4, .5, .6, .7])

    def test_five_photos_and_masks_filter_background_and_negative_depth(self):
        Image.new("RGB", (640, 480), (120, 245, 40)).save(self.photos / "4.png")
        masks = self.root / "masks"
        masks.mkdir()
        for photo in self.photos.iterdir():
            silhouette = Image.new("L", (640, 480))
            silhouette.paste(255, (230, 150, 410, 330))
            silhouette.save(masks / photo.name)
        output, inputs = self.run_reconstruction(masks)
        self.assertEqual(inputs.shape[0], 5)
        scene = json.loads((output / "scene.json").read_text(encoding="utf-8"))
        self.assertTrue(scene["masked"])
        self.assertEqual(scene["splats"], 4)
        with np.load(output / "gaussians.npz") as splats:
            self.assertTrue((splats["means"][:, 0] <= .10001).all())
            self.assertTrue((splats["means"][:, 2] > 0).all())

    def test_rejects_invalid_photo_count_and_duplicate_views(self):
        (self.photos / "3.png").unlink()
        with self.assertRaisesRegex(ValueError, "expects 4 or 5"):
            capture_inputs(self.photos, None, None)
        (self.photos / "3.png").write_bytes((self.photos / "2.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "identical"):
            capture_inputs(self.photos, None, None)


if __name__ == "__main__":
    unittest.main()
