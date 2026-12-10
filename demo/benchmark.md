# Training-photo benchmark — Synthetic calibration box

All 120 generated views registered. The COLMAP map used 105 views and triangulated 5,431 points with 0.52 px mean reprojection error. Each run used a nested subset of the 105 views for Gaussian optimization. The initial geometry, held-out poses, random seed, 550 training iterations, and 168 × 168 evaluation resolution were fixed.

| Training photos | Held-out views | PSNR (dB) | SSIM | LPIPS (SqueezeNet) | Gaussians | Training time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 15 | 28.13 | 0.919 | 0.073 | 1,600 | 92.5 |
| 60 | 15 | 28.07 | 0.916 | 0.075 | 1,600 | 93.9 |
| 100 | 15 | 28.10 | 0.918 | 0.074 | 1,600 | 90.0 |

PSNR varied by 0.06 dB across the three runs. The simple synthetic object and shared COLMAP initialization limit what this experiment can say about the benefit of more phone photos on physical objects.
