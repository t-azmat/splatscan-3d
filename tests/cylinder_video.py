"""Generate a deterministic, textured cylinder orbit for a new-object smoke test."""
from pathlib import Path
import sys

import cv2
import numpy as np


def cylinder_video(path, count=90, side=352):
    rng = np.random.default_rng(143)
    pattern = cv2.resize(rng.integers(0, 256, (58, 175, 3), np.uint8),
                         (1400, 464), interpolation=cv2.INTER_CUBIC)
    for j in range(5):
        cv2.putText(pattern, f"SCAN {j}", (15+280*j, 240), 0, 1.9, (255,255,255), 6)
    image = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (side,side))
    if not image.isOpened():
        raise ValueError("MJPG encoder unavailable")
    v, u = np.mgrid[:side,:side]
    focal = side*1.25
    for theta in np.linspace(0, 2*np.pi, count, endpoint=False):
        eye = np.array([3*np.sin(theta), .76+.25*np.sin(2*theta), 3*np.cos(theta)])
        forward = -eye / np.linalg.norm(eye)
        right = np.cross(forward, [0,1,0])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rays = forward + (u[:,:,None]+.5-side/2)/focal*right + (v[:,:,None]+.5-side/2)/focal*down
        a = rays[:,:,0]**2 + rays[:,:,2]**2
        b = eye[0]*rays[:,:,0] + eye[2]*rays[:,:,2]
        disc = b*b - a*(9-.62**2)
        t = (-b-np.sqrt(disc.clip(0)))/a
        xyz = eye + t[:,:,None]*rays
        side_hit = (disc > 0) & (np.abs(xyz[:,:,1]) <= .81)
        color = np.full((side,side,3), 36, np.uint8)
        x = np.floor((np.arctan2(xyz[:,:,0],xyz[:,:,2])/(2*np.pi)+.5)*1400).astype(int)%1400
        y = ((.81-xyz[:,:,1])/1.62*464).astype(int).clip(0,463)
        color[side_hit] = pattern[y[side_hit],x[side_hit]]
        if eye[1] > .81:
            cap = eye + (.81-eye[1])/np.minimum(rays[:,:,1:2], -1e-8)*rays
            color[cap[:,:,0]**2+cap[:,:,2]**2 < .62**2] = (70,158,221)
        image.write(color)
    image.release()


if __name__ == "__main__":
    cylinder_video(Path(sys.argv[1]))
