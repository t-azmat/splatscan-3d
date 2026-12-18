"""Memory-bounded CPU implementation of the Torch renderer's alpha compositing."""
import math

import cv2
import numpy as np
import torch
from numba import njit


@njit(cache=True)
def composite(splats, radii, background, image, upstream, backward):
    h, w, _ = image.shape
    trans = np.ones((h, w), np.float32)
    grad = np.zeros_like(splats)
    # Replay the front-to-back pass during backward. Subtract each contribution
    # from the final image to obtain the remaining (premultiplied) suffix.
    for i in range(len(splats)):
        x, y, a, b, c, opacity, r, g, blue = splats[i]
        rx, ry = radii[i]
        if rx <= 0 or ry <= 0:
            continue
        left = max(0, math.ceil(x - rx - .5))
        right = min(w, math.floor(x + rx - .5) + 1)
        for v in range(max(0, math.ceil(y - ry - .5)), min(h, math.floor(y + ry - .5) + 1)):
            dy = np.float32(v + .5) - y
            for u in range(left, right):
                dx = np.float32(u + .5) - x
                d2 = a*dx*dx + 2*b*dx*dy + c*dy*dy
                if d2 > 9:
                    continue
                kernel = math.exp(-.5 * max(0., d2))
                alpha = min(.99, opacity * kernel)
                t = trans[v, u]
                weight = t * alpha
                trans[v, u] = t * (1 - alpha)
                if backward:
                    image[v, u, 0] -= weight * r
                    image[v, u, 1] -= weight * g
                    image[v, u, 2] -= weight * blue
                    dr, dg, db = upstream[v, u]
                    grad[i, 6] += weight * dr
                    grad[i, 7] += weight * dg
                    grad[i, 8] += weight * db
                    if alpha >= .99:
                        continue
                    tail = (dr*image[v, u, 0] + dg*image[v, u, 1] + db*image[v, u, 2])
                    da = t * (dr*r + dg*g + db*blue) - tail / (1 - alpha)
                    grad[i, 5] += da * kernel
                    if d2 >= 0:
                        factor = da * alpha
                        grad[i, 0] += factor * (a*dx + b*dy)
                        grad[i, 1] += factor * (b*dx + c*dy)
                        grad[i, 2] -= .5 * factor * dx*dx
                        grad[i, 3] -= factor * dx*dy
                        grad[i, 4] -= .5 * factor * dy*dy
                else:
                    image[v, u, 0] += weight * r
                    image[v, u, 1] += weight * g
                    image[v, u, 2] += weight * blue
    if not backward:
        for v in range(h):
            for u in range(w):
                for channel in range(3):
                    image[v, u, channel] += trans[v, u] * background[channel]
    return grad


class Composite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, splats, radii, background, height, width):
        image = torch.zeros((height, width, 3), dtype=torch.float32)
        composite(splats.detach().numpy(), radii.numpy(), background.numpy(), image.numpy(), image.numpy(), False)
        ctx.save_for_backward(splats, radii, background, image)
        return image

    @staticmethod
    def backward(ctx, upstream):
        splats, radii, background, image = ctx.saved_tensors
        grad = composite(splats.detach().numpy(), radii.numpy(), background.numpy(), image.numpy().copy(),
                         upstream.contiguous().numpy(), True)
        return torch.from_numpy(grad), None, None, None, None


def smooth(array):
    return cv2.GaussianBlur(array, (11, 11), 1.5, borderType=cv2.BORDER_CONSTANT)


class ReferenceSSIM(torch.autograd.Function):
    """Same valid-window SSIM as gaussian.ssim, with a fixed target on CPU."""
    @staticmethod
    def forward(ctx, prediction, reference):
        x, y = prediction.detach().numpy(), reference.numpy()
        u, v, xx, yy, xy = (smooth(a)[5:-5, 5:-5] for a in (x, y, x*x, y*y, x*y))
        a, b = 2*u*v + .01**2, 2*(xy-u*v) + .03**2
        c, d = u*u + v*v + .01**2, xx-u*u + yy-v*v + .03**2
        score = (a*b) / (c*d)
        # Partial derivatives with respect to the filtered x, x*x and x*y.
        du = 2*v*(b-a)/(c*d) + 2*u*score*(1/d-1/c)
        dxx, dxy = -score/d, 2*a/(c*d)

        def transpose(delta):
            return smooth(np.pad(delta, ((5, 5), (5, 5), (0, 0))))

        grad = transpose(du) + 2*x*transpose(dxx) + y*transpose(dxy)
        ctx.save_for_backward(torch.from_numpy(grad / score.size))
        return torch.tensor(score.mean())

    @staticmethod
    def backward(ctx, upstream):
        return ctx.saved_tensors[0] * upstream, None
