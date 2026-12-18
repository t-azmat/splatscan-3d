import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import trimesh

from splatscan.gaussian import split_splats
from splatscan.segment import select_mask
from splatscan.surface import View, carve
from splatscan.texture import bake, export_mesh, raster, render


class SurfaceTests(unittest.TestCase):
    def test_sam_candidate_selection(self):
        masks = np.zeros((3, 120, 160), bool)
        masks[0] = True
        masks[1, 15:90, 60:100] = True
        masks[2, 50:58, 74:82] = True
        selected, _ = select_mask(masks, [.99, .95, .99])
        np.testing.assert_array_equal(selected, masks[1])

    def test_zbuffer_prefers_front(self):
        xyz = np.array([[1.,1,1],[8,1,1],[1,8,1],[1,1,3],[8,1,3],[1,8,3]])
        depth, face, weights = raster(xyz, np.array([[0,1,2],[3,4,5]]), 10, 10)
        self.assertEqual(face[2,2], 0)
        self.assertAlmostEqual(depth[2,2], 1.)
        self.assertAlmostEqual(weights[2,2].sum(), 1.)
        self.assertEqual(face[9,9], -1)

    def test_closed_mesh_and_portable_texture(self):
        views = []
        yy, xx = np.mgrid[:96,:96]
        mask = (((yy-48)**2+(xx-48)**2)<25**2).astype("uint8")
        for angle in np.arange(8)*np.pi/4:
            eye = 3*np.array([np.sin(angle),0,np.cos(angle)])
            forward = -eye/3
            right = np.cross(forward,[0,1,0])
            r = np.array([right,[0,-1,0],forward])
            camera = np.array([[90.,0,48],[0,90,48],[0,0,1]]) @ np.c_[r,-r@eye]
            views.append(View(str(angle), camera, mask, np.full((96,96,3), 165, np.uint8), eye))
        mesh, info = carve(views, np.empty((0,3)), resolution=40)
        self.assertTrue(info["watertight"])
        textured, coverage = bake(mesh, views, size=256)
        self.assertGreater(coverage, 40)
        rgb, valid = render(views[0], textured)
        self.assertGreater(np.sum(valid & (mask>0))/np.sum(valid | (mask>0)), .85)
        self.assertAlmostEqual(rgb[48,48,0], 165, delta=2)
        with tempfile.TemporaryDirectory() as tmp:
            export_mesh(textured, tmp, views[0])
            for ext in ("glb","obj"):
                loaded = trimesh.load(Path(tmp) / f"object.{ext}", force="mesh", process=False)
                self.assertEqual(loaded.visual.kind, "texture")
                self.assertEqual(len(loaded.faces), len(mesh.faces))
                self.assertAlmostEqual(max(loaded.extents), 1., places=4)
                self.assertTrue(np.isfinite(loaded.visual.uv).all())

    def test_adaptive_split_preserves_optimizer(self):
        params = torch.nn.ParameterDict({k: torch.ones(size) for k, size in
                                         [("means",(10,3)),("scales",(10,3)),("colors",(10,3)),
                                          ("quats",(10,4)),("opacities",(10,))]})
        optim = {k: torch.optim.Adam([p]) for k,p in params.items()}
        for j in range(2):
            sum(x.square().sum() for x in params.values()).backward()
            for op in optim.values():
                op.step()
                op.zero_grad()
            if j == 0:
                split_splats(params, optim, torch.arange(10), 11)
        for key, param in params.items():
            self.assertEqual(len(param), 11)
            self.assertIs(optim[key].param_groups[0]["params"][0], param)
            self.assertEqual(optim[key].state[param]["exp_avg"].shape, param.shape)
            self.assertTrue(torch.isfinite(param).all())
