import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree

from .io import XYZ, load_json, make_directory, save_json, scene_hash, write_ply


SH_DC = 0.28209479177387814
KEYS = ("means", "scales", "quats", "opacities", "colors")


class Dataset:
    def __init__(self, path, max_side):
        self.path = Path(path)
        self.scene = load_json(self.path / "scene.json")
        self.frames = {f["name"]: f for f in self.scene["frames"] if f["view"] is not None}
        width, height = (self.scene[k] for k in ("width", "height"))
        ratio = min(1, max_side / max(width, height))
        # SSIM uses an 11 px window.
        self.width, self.height = max(11, round(width * ratio)), max(11, round(height * ratio))
        self.intrinsics = torch.tensor(self.scene["intrinsics"], dtype=torch.float32)
        self.intrinsics[0] *= self.width / width
        self.intrinsics[1] *= self.height / height
        self.views = {}
        for name, frame in self.frames.items():
            pose = torch.eye(4)
            pose[:3, :] = torch.tensor(frame["view"])
            self.views[name] = pose

    def names(self, split):
        return [name for name, frame in self.frames.items() if frame["split"] == split]

    @lru_cache(maxsize=64)
    def image(self, name):
        with Image.open(self.path / "images" / name) as file:
            image = file.convert("RGB").resize((self.width, self.height), Image.Resampling.LANCZOS)
            return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255)


def training_subset(names, count):
    if count is None or count == len(names):
        return names
    if not 2 <= count < len(names):
        raise ValueError(f"Requested {count} training images but only {len(names)} are registered.")
    # Furthest-in-order insertion keeps the 30/60/100 samples nested.
    order = [0, len(names) - 1]
    distances = np.minimum(np.arange(len(names)), np.arange(len(names))[::-1])
    for _ in range(2, count):
        index = int(distances.argmax())
        order.append(index)
        distances = np.minimum(distances, np.abs(np.arange(len(names)) - index))
    return [names[i] for i in sorted(order)]


def quaternion_matrix(quaternions):
    w, x, y, z = F.normalize(quaternions, dim=-1).unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
        2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
        2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y),
    ), dim=-1).reshape(-1, 3, 3)


class Rasterizer:
    def __init__(self, backend, dataset, device, background):
        self.backend = backend
        self.width, self.height = dataset.width, dataset.height
        self.background = torch.as_tensor(background, dtype=torch.float32, device=device)
        self.intrinsics = dataset.intrinsics.to(device)
        self.device = device
        if backend == "gsplat":
            from gsplat import rasterization
            self.rasterize = rasterization
        else:
            side = self.tile = 12
            self.tile_x, self.tile_y = math.ceil(self.width / side), math.ceil(self.height / side)
            t_y, t_x = torch.meshgrid(torch.arange(self.tile_y, device=device),
                                     torch.arange(self.tile_x, device=device), indexing="ij")
            p_y, p_x = torch.meshgrid(torch.arange(side, device=device),
                                     torch.arange(side, device=device), indexing="ij")
            self.origins = torch.stack((t_x.flatten(), t_y.flatten()), -1) * side
            offsets = torch.stack((p_x.flatten(), p_y.flatten()), -1) + .5
            self.pixels = self.origins[:, None, :] + offsets

    def __call__(self, params, view):
        scales = params["scales"].exp()
        opacities = params["opacities"].sigmoid()
        colors = params["colors"].sigmoid()
        if self.backend == "gsplat":
            image, _, info = self.rasterize(
                params["means"], params["quats"], scales, opacities, colors,
                view[None], self.intrinsics[None], self.width, self.height,
                packed=False, backgrounds=self.background[None], near_plane=.001,
            )
            return image[0], info
        return self.render_torch(params["means"], params["quats"], scales, opacities, colors, view), {}

    def render_torch(self, means, quats, scales, opacities, colors, view):
        """Project anisotropic covariance and composite front to back in image tiles."""
        rotation = view[:3, :3]
        camera_points = means @ rotation.T + view[:3, 3]
        order = camera_points[:, 2].detach().argsort()
        x, y, depth = camera_points[order].unbind(-1)
        # Avoid ill-conditioned screen covariances for points behind the camera.
        z = torch.where(depth > .001, depth, torch.ones_like(depth))
        fx, fy = self.intrinsics[0, 0], self.intrinsics[1, 1]
        mean = torch.stack((fx * x / z + self.intrinsics[0, 2],
                            fy * y / z + self.intrinsics[1, 2]), dim=-1)
        zero = torch.zeros_like(z)
        jacobian = torch.stack((fx / z, zero, -fx * x / z.square(),
                                zero, fy / z, -fy * y / z.square()), -1).reshape(-1, 2, 3)
        basis = (rotation @ quaternion_matrix(quats[order])) * scales[order, None, :]
        transformed = jacobian @ basis
        covariance = transformed @ transformed.transpose(-1, -2)
        a, b, c = covariance[:, 0, 0] + .3, covariance[:, 0, 1], covariance[:, 1, 1] + .3
        determinant = (a * c - b * b).clamp_min(1e-8)
        if self.backend == "sparse":
            from .sparse_cpu import Composite
            conic = torch.stack((c / determinant, -b / determinant, a / determinant), dim=-1)
            splats = torch.cat((mean, conic, opacities[order, None], colors[order]), dim=-1)
            with torch.no_grad():
                radius = 3 * torch.stack((a, c), dim=-1).sqrt()
                radius[depth <= .001] = 0
            return Composite.apply(splats, radius, self.background, self.height, self.width)
        with torch.no_grad():
            radius = 3 * torch.stack((a, c), dim=-1).sqrt()
            eligible = ((mean + radius)[None] >= self.origins[:, None]).all(-1)
            eligible &= ((mean - radius)[None] <= self.origins[:, None] + self.tile).all(-1)
            eligible &= depth[None] > .001
            counts = eligible.sum(dim=1)
            max_count = max(1, int(counts.max().item()))
            visible = torch.nonzero(eligible)
            slots = torch.arange(len(visible), device=self.device) - (counts.cumsum(0) - counts)[visible[:, 0]]
            indices = torch.zeros((len(counts), max_count), device=self.device, dtype=torch.long)
            indices[visible[:, 0], slots] = visible[:, 1]
            valid = torch.arange(max_count, device=self.device)[None] < counts[:, None]

        difference = self.pixels[:, None] - mean[indices][:, :, None]
        dx, dy = difference.unbind(-1)
        exponent = (c[indices, None] * dx.square() - 2 * b[indices, None] * dx * dy +
                    a[indices, None] * dy.square()) / determinant[indices, None]
        alpha = (opacities[order][indices, None] * (-.5 * exponent.clamp_min(0)).exp()).clamp_max(.99)
        alpha = alpha * (exponent <= 9) * valid[:, :, None]
        transmission = (1 - alpha).cumprod(dim=1)
        weight = alpha * torch.cat((torch.ones_like(transmission[:, :1]), transmission[:, :-1]), dim=1)
        rgb = torch.einsum("tnp,tnc->tpc", weight, colors[order][indices])
        rgb = rgb + transmission[:, -1, :, None] * self.background
        image = rgb.reshape(self.tile_y, self.tile_x, self.tile, self.tile, 3).transpose(1, 2)
        return image.reshape(self.tile_y*self.tile, self.tile_x*self.tile, 3)[:self.height, :self.width]


def ssim(first, second):
    pair = torch.stack((first, second, first.square(), second.square(), first * second))
    pair = pair.permute(0, 3, 1, 2).reshape(15, 1, first.shape[0], first.shape[1])
    axis = torch.arange(-5, 6, dtype=pair.dtype, device=pair.device)
    weights = (-axis.square() / (2 * 1.5**2)).softmax(0)
    smoothed = F.conv2d(F.conv2d(pair, weights.view(1, 1, 1, -1)), weights.view(1, 1, -1, 1))
    a, b, aa, bb, ab = smoothed.reshape(5, 3, first.shape[0] - 10, first.shape[1] - 10).unbind()
    return (((2*a*b + .01**2) * (2*(ab-a*b) + .03**2)) /
            ((a*a+b*b + .01**2) * ((aa-a*a) + (bb-b*b) + .03**2))).mean()


def initialize(path, cap, seed, device, seeds="points.npz", filter_outliers=False):
    with np.load(Path(path) / seeds) as cloud:
        xyz, rgb = cloud["xyz"], cloud["rgb"]
    if filter_outliers and len(xyz) >= 32:
        # Isolated SfM mismatches can acquire enormous scales and cover a whole orbit.
        spacing = cKDTree(xyz).query(xyz, k=4)[0][:, -1]
        valid = spacing <= max(1e-5, 6 * np.percentile(spacing, 90))
        xyz, rgb = xyz[valid], rgb[valid]
    if cap and len(xyz) > cap:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(xyz), size=cap, replace=False)
        xyz, rgb = xyz[indices], rgb[indices]
    distances, _ = cKDTree(xyz).query(xyz, k=4)
    scale = np.maximum(np.sqrt(np.mean(distances[:, 1:]**2, axis=1)) * .65, 1e-5)
    values = {
        "means": xyz, "scales": np.log(scale[:, None] * np.array([[.9, 1.0, 1.1]])),
        "quats": np.tile([1, 0, 0, 0], (len(xyz), 1)), "opacities": np.full(len(xyz), -.4),
        "colors": np.log(np.clip(rgb/255, .002, .998) / (1-np.clip(rgb/255, .002, .998))),
    }
    return torch.nn.ParameterDict({
        key: torch.nn.Parameter(torch.as_tensor(value, dtype=torch.float32, device=device))
        for key, value in values.items()
    })


def resolve_device(device, backend):
    if backend == "sparse":
        if device == "cuda":
            raise ValueError("The sparse renderer runs on CPU. Select torch or gsplat for CUDA.")
        device = "cpu"
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch has no CUDA device. Use --device cpu for a small Torch run.")
    if backend == "gsplat" and device != "cuda":
        raise ValueError("gsplat training requires a supported CUDA device. See the Colab notebook.")
    if device == "cpu":
        torch.set_num_threads(min(2 if backend == "sparse" else 4, torch.get_num_threads()))
    return torch.device(device)


@torch.no_grad()
def split_splats(params, optimizers, score, limit):
    """Split high-gradient Gaussians along their major axes, keeping Adam state."""
    n = len(score)
    k = min(n // 5, limit - n, int((score > 0).sum()))
    if k <= 0:
        return
    ids = score.topk(k).indices
    scales = params["scales"][ids]
    major = scales.argmax(1)
    axis = F.one_hot(major, 3).to(scales.dtype)
    basis = quaternion_matrix(params["quats"][ids])
    offset = (basis @ (axis * scales.exp()).unsqueeze(2)).squeeze(2) * .45
    for key in KEYS:
        old = params[key]
        value = torch.cat((old, old[ids]))
        if key == "means":
            value[ids] -= offset
            value[n:] += offset
        elif key == "scales":
            value[ids] -= axis * math.log(1.55)
            value[n:] = value[ids]
        elif key == "opacities":
            value[ids] = torch.logit(.70 * old[ids].sigmoid(), eps=1e-5)
            value[n:] = value[ids]
        optimizer = optimizers[key]
        state = optimizer.state.pop(old, {})
        for name, tensor in state.items():
            if torch.is_tensor(tensor) and tensor.shape == old.shape:
                state[name] = torch.cat((tensor, torch.zeros_like(tensor[ids])))
                state[name][ids] = 0
        params[key] = torch.nn.Parameter(value)
        optimizer.param_groups[0]["params"][0] = params[key]
        optimizer.state[params[key]] = state


def train(scene_path, output, iterations=7000, max_side=800, backend="gsplat", device="auto",
          cap=None, count=None, seed=42, background=(0, 0, 0), interpolate=False, densify_to=None):
    start = time.perf_counter()
    device = resolve_device(device, backend)
    data = Dataset(scene_path, max_side)
    names = training_subset(data.names("train"), count)
    if len(names) < 2:
        raise ValueError("At least two registered training views are required.")
    if data.scene.get("mode") != "few-view" and not data.names("test"):
        raise ValueError("No held-out cameras localized. Check the capture or inspect the COLMAP output.")
    if backend == "torch" and (max_side > 384 or (cap is not None and cap > 6000)):
        raise ValueError("Use --max-side 384 or smaller and at most 6000 points with the Torch renderer.")
    output = make_directory(output)
    rng = np.random.default_rng(seed)
    seeds = "seeds.npz" if interpolate else "points.npz"
    params = initialize(scene_path, cap or (1800 if backend == "torch" else None), seed, device, seeds,
                        filter_outliers=backend == "sparse")
    rasterizer = Rasterizer(backend, data, device, background)
    centers = np.stack([-data.views[n][:3, :3].T @ data.views[n][:3, 3] for n in names])
    scene_scale = max(float(np.linalg.norm(centers - centers.mean(axis=0), axis=1).max()), 1e-4)
    rates = {"means": .00016 * scene_scale, "scales": .005, "quats": .001,
             "opacities": .05, "colors": .025}
    optimizers = {key: torch.optim.Adam([params[key]], lr=rate, eps=1e-8)
                  for key, rate in rates.items()}
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=.1**(1/iterations))
    strategy = None
    if backend == "gsplat":
        from gsplat import DefaultStrategy
        strategy = DefaultStrategy(refine_stop_iter=min(15_000, int(iterations * .75)))
        strategy.check_sanity(params, optimizers)
        state = strategy.initialize_state(scene_scale=scene_scale)

    history, roll = [], []
    similarity = ssim
    if backend == "sparse":
        from .sparse_cpu import ReferenceSSIM
        similarity = ReferenceSSIM.apply
    torch.manual_seed(seed)
    name_order = []
    refine = backend == "sparse" and densify_to and iterations >= 100
    if refine:
        score = torch.zeros(len(params["means"]), device=device)
        splits = {round(iterations * fraction) for fraction in (.20, .32, .44, .56, .68)}
    for step in range(iterations):
        if not name_order:
            name_order = rng.permutation(names).tolist()
        name = name_order.pop()
        reference = data.image(name).to(device)
        prediction, info = rasterizer(params, data.views[name].to(device))
        if strategy:
            strategy.step_pre_backward(params, optimizers, state, step, info)
        loss = .8 * (prediction - reference).abs().mean() + .2 * (1 - similarity(prediction, reference))
        loss.backward()
        if refine:
            score += params["means"].grad.norm(dim=1)
        if strategy:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        schedule.step()
        if refine and step + 1 in splits:
            split_splats(params, optimizers, score, densify_to)
            score = torch.zeros(len(params["means"]), device=device)
        roll.append(loss.detach())
        if step == 0 or (step + 1) % max(1, min(250, iterations // 8)) == 0 or step + 1 == iterations:
            mean_loss = float(torch.stack(roll).mean())
            if not math.isfinite(mean_loss):
                raise RuntimeError("Training diverged. Check scene scale and camera registration.")
            history.append({"iteration": step + 1, "loss": mean_loss, "splats": len(params["means"])})
            print(f"{step+1:>6}/{iterations}  loss {mean_loss:.5f}  {len(params['means']):,} splats", flush=True)
            roll.clear()

    arrays = {key: params[key].detach().cpu().numpy() for key in KEYS}
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise RuntimeError("The learned model contains non-finite parameters.")
    np.savez_compressed(output / "gaussians.npz", **arrays)
    with torch.no_grad():
        ply = torch.cat((params["means"], torch.zeros_like(params["means"]),
                         (params["colors"].sigmoid() - .5) / SH_DC, params["opacities"][:, None],
                         params["scales"], F.normalize(params["quats"], dim=-1)), dim=1)
    extra = ["nx", "ny", "nz", *(f"f_dc_{i}" for i in range(3)), "opacity",
             *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4))]
    write_ply(output / "model.ply", ply.cpu().numpy(), XYZ + [(name, "<f4") for name in extra])
    metadata = {"iterations": iterations, "max_side": max_side, "backend": backend, "seed": seed,
                "background": list(background), "train": names, "splats": len(arrays["means"]),
                "history": history, "seconds": round(time.perf_counter() - start, 2),
                "scene_hash": scene_hash(scene_path), "initialization": "capture_geometry"}
    if interpolate:
        metadata["initialization"] = "capture_geometry_with_interpolated_depth"
    save_json(output / "training.json", metadata)
    return metadata
