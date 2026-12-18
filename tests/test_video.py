import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from splatscan.crop import crop_mask
from splatscan.gaussian import Rasterizer, ssim
from splatscan.sparse_cpu import ReferenceSSIM
from splatscan.video import sample


class VideoTests(unittest.TestCase):
    def test_sampling_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "sample.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 80))
            self.assertTrue(writer.isOpened())
            rng = np.random.default_rng(1)
            for _ in range(12):
                frame = rng.integers(0, 256, (80, 96, 3), dtype=np.uint8)
                for _ in range(3):
                    writer.write(frame)
            writer.release()
            data = sample(video, root / "output", "test", 36, 4)
            frames = data["frames"]
            self.assertEqual(len(frames), 12)
            self.assertEqual(len(set(f["sha256"] for f in frames)), 12)
            self.assertEqual([i for i, f in enumerate(frames, 1) if f["split"] == "test"], [4, 8, 12])
            with self.assertRaisesRegex(ValueError, "fresh output"):
                sample(video, root / "output", "test", 12, 4)

    def test_static_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "static.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 80))
            self.assertTrue(writer.isOpened())
            for _ in range(16):
                writer.write(np.zeros((80, 96, 3), np.uint8))
            writer.release()
            with self.assertRaisesRegex(ValueError, "distinct frames"):
                sample(path, Path(tmp) / "output", "test")

    def test_crop_excludes_background_and_forbids_test_views(self):
        pose = np.eye(3, 4).tolist()
        scene = dict(width=100, height=100, intrinsics=[[100,0,50],[0,100,50],[0,0,1]],
                     frames=[dict(name=i, split="test" if i == 3 else "train", view=pose) for i in (1,2,3)])
        poly = [[.25, .25], [.75, .25], [.75, .75], [.25, .75]]
        points = np.array([[0,0,1], [1,0,1], [0,0,-1]])
        self.assertEqual(crop_mask(points, scene, {1:poly, 2:poly}).tolist(), [True, False, False])
        with self.assertRaises(ValueError):
            crop_mask(points, scene, {1:poly, 3:poly})

    def test_compositing_and_loss_gradients(self):
        torch.manual_seed(3)
        data = SimpleNamespace(width=23, height=33, intrinsics=torch.tensor([[28.,0,11],[0,28,16],[0,0,1]]))
        means = torch.randn(30, 3) * .4
        means[:, 2] += 2
        means[0, 2] = -1
        params = dict(means=means, quats=torch.randn(30, 4), scales=torch.randn(30, 3)*.4-2,
                      opacities=torch.randn(30), colors=torch.randn(30, 3))
        for tensor in params.values():
            tensor.requires_grad_()
        target = torch.rand(33, 23, 3)
        results = []
        for backend, similarity in (("torch", ssim), ("sparse", ReferenceSSIM.apply)):
            render = Rasterizer(backend, data, "cpu", [.3,.4,.5])
            image, _ = render(params, torch.eye(4))
            loss = similarity(image, target)
            grads = torch.autograd.grad(loss, list(params.values()))
            results.append([image, loss, *grads])
        for first, second in zip(*results):
            torch.testing.assert_close(first, second, atol=2e-6, rtol=2e-4)
