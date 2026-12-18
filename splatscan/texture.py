"""Software z-buffer, visibility-aware texture baking, and textured exports."""
import math
from pathlib import Path
import zipfile

from numba import njit
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import trimesh
import xatlas


@njit(cache=True)
def raster(vertices, triangles, h, w):
    """Depth, triangle index and perspective-correct barycentrics at pixel centers."""
    depth = np.full((h, w), np.inf, np.float32)
    owner = np.full((h, w), -1, np.int32)
    weights = np.zeros((h, w, 3), np.float32)
    for i in range(len(triangles)):
        a, b, c = triangles[i]
        x0, y0, z0 = vertices[a]
        x1, y1, z1 = vertices[b]
        x2, y2, z2 = vertices[c]
        det = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if min(z0,z1,z2) <= 0 or abs(det) < 1e-10:
            continue
        left, right = max(0, math.floor(min(x0,x1,x2))), min(w, math.ceil(max(x0,x1,x2)))
        for y in range(max(0, math.floor(min(y0,y1,y2))), min(h, math.ceil(max(y0,y1,y2)))):
            for x in range(left, right):
                s = ((y1-y2)*(x+.5-x2)+(x2-x1)*(y+.5-y2))/det
                t = ((y2-y0)*(x+.5-x2)+(x0-x2)*(y+.5-y2))/det
                u = 1-s-t
                if min(s,t,u) < -1e-7:
                    continue
                z = 1/(s/z0+t/z1+u/z2)
                if z < depth[y,x]:
                    depth[y,x] = z
                    owner[y,x] = i
                    weights[y,x,0] = s*z/z0
                    weights[y,x,1] = t*z/z1
                    weights[y,x,2] = u*z/z2
    return depth, owner, weights


def render(view, mesh, size=None):
    projection = view.project(np.asarray(mesh.vertices))
    h, w = view.mask.shape
    if size:
        projection[:, :2] *= [size[0]/w, size[1]/h]
        w, h = size
    _, owner, weights = raster(projection, np.asarray(mesh.faces), h, w)
    valid = owner >= 0
    uv = np.einsum("ij,ijk->ik", weights[valid], mesh.visual.uv[mesh.faces[owner[valid]]])
    photo = np.asarray(mesh.visual.material.image)
    sh, sw = photo.shape[:2]
    x, y = np.floor(uv * [sw, sh]).astype(int).T
    result = np.zeros((h,w,3), np.uint8)
    result[valid] = photo[(sh-1-y).clip(0,sh-1), x.clip(0,sw-1), :3]
    return result, valid


def unwrap(mesh, size):
    if len(mesh.faces) == 12:
        mesh = mesh.copy()
        mesh.unmerge_vertices()
        mesh.vertex_normals = np.repeat(mesh.face_normals, 3, axis=0)
    atlas = xatlas.Atlas()
    atlas.add_mesh(np.asarray(mesh.vertices, 'f'), np.asarray(mesh.faces, np.uint32))
    pack = xatlas.PackOptions()
    pack.resolution = size
    pack.padding = 5
    atlas.generate(pack_options=pack)
    remap, faces, uv = atlas[0]
    return np.array(mesh.vertices[remap]), faces.astype(np.int64), uv, np.array(mesh.vertex_normals[remap])


def bake(mesh, views, size=1024):
    vertices, faces, uv, normals = unwrap(mesh, size)
    screen = np.c_[uv[:, 0]*size, (1-uv[:, 1])*size, np.ones(len(uv))]
    _, owner, weights = raster(screen, faces, size, size)
    valid = owner >= 0
    ids = faces[owner[valid]]
    xyz = np.einsum("ij,ijk->ik", weights[valid], vertices[ids])
    normal = np.einsum("ij,ijk->ik", weights[valid], normals[ids])
    # Use the most front-facing visible source to avoid blurring small print.
    quality = np.zeros(len(ids))
    color = np.zeros((len(ids), 3), np.uint8)
    tolerance = np.linalg.norm(mesh.extents)*.008
    samples = []
    for view in views:
        h, w = view.mask.shape
        depth, _, _ = raster(view.project(vertices), faces, h, w)
        samples.append(view.photo[view.mask > 0][::20])
        for first in range(0, len(ids), 65536):
            sl = slice(first, first+65536)
            q = view.project(xyz[sl])
            x, y = np.floor(q[:, :2]).astype(np.int64).T
            dx = view.eye - xyz[sl]
            score = np.einsum("ij,ij->i", dx, normal[sl]) / np.maximum(1e-8, np.linalg.norm(dx, axis=1))
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (q[:, 2] > 0)
            x, y = x.clip(0, w-1), y.clip(0, h-1)
            good = (inside & (view.mask[y, x] > 0) & (np.abs(q[:, 2] - depth[y, x]) < tolerance) &
                    (score > .12) & (score > quality[sl]))
            quality[sl][good] = score[good]
            color[sl][good] = view.photo[y[good], x[good]]
    if not (quality > 0).any():
        raise ValueError("No texture projections passed the visibility check.")
    # Missing surfaces receive a neutral sample from the subject, never mirrored text.
    color[quality == 0] = np.median(np.vstack(samples), axis=0)
    texture = np.zeros((size,size,3), np.uint8)
    texture[valid] = color
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    texture = texture[tuple(nearest)]
    visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(texture))
    textured = trimesh.Trimesh(vertices, faces, vertex_normals=normals, visual=visual, process=False)
    return textured, round(100 * np.mean(quality > 0), 2)


def export_mesh(mesh, directory, view=None, meters_per_unit=None):
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    # Keep viewer vertices in the same coordinate system as camera poses.
    uv = mesh.visual.uv.copy()
    uv[:, 1] = 1 - uv[:, 1]
    vertices = np.column_stack((mesh.vertices, mesh.vertex_normals, uv))
    vertices[mesh.faces].astype("<f4").tofile(directory / "surface.bin")
    mesh = mesh.copy()
    if view is not None:
        forward = view.camera[2, :3]
        right = np.cross(view.camera[1, :3], forward)
        right /= np.linalg.norm(right)
        axes = np.array([right, np.cross(right, forward), -forward])
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        matrix = np.eye(4)
        matrix[:3, :3] = axes
        mesh.apply_transform(matrix)
        mesh.apply_scale(meters_per_unit or (1.0 / max(mesh.extents)))
    image = mesh.visual.material.image
    image.save(directory / "texture.png")
    mesh.visual.material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image, baseColorFactor=[255,255,255,255], metallicFactor=0., roughnessFactor=.85)
    (directory / "object.glb").write_bytes(mesh.export(file_type="glb"))
    (directory / "object.mtl").write_text("newmtl surface\nKd 1 1 1\nmap_Kd texture.png\n", encoding="ascii")
    with (directory / "object.obj").open("w", encoding="ascii") as obj:
        obj.write("mtllib object.mtl\n")
        np.savetxt(obj, mesh.vertices, fmt="v %.9g %.9g %.9g")
        np.savetxt(obj, mesh.visual.uv, fmt="vt %.9g %.9g")
        np.savetxt(obj, mesh.vertex_normals, fmt="vn %.9g %.9g %.9g")
        obj.write("usemtl surface\n")
        for face in mesh.faces + 1:
            obj.write("f " + " ".join(f"{i}/{i}/{i}" for i in face) + "\n")
    with zipfile.ZipFile(directory / "object-obj.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for filename in ("object.obj", "object.mtl", "texture.png"):
            archive.write(directory / filename, filename)
