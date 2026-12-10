# SplatScan evaluation — Synthetic calibration box

Trained 1,600 Gaussians on 35 images for 550 iterations with torch.
Scored 5 of 5 reserved views at 168 × 168 on the complete undistorted RGB frame.
COLMAP triangulated 2,947 points and registered 35 training views. Held-out cameras were localized by robust pose estimation against fixed training landmarks.

| Metric | Result | Proposal target | Status |
| --- | ---: | ---: | --- |
| Mean training reprojection error | 0.43 px | < 1.5 px | Met |
| Capture registration | 100.00% | ≥ 90% | Met |
| PSNR | 27.09 dB | ≥ 22 dB | Met |
| SSIM | 0.904 | ≥ 0.75 | Met |
| LPIPS (squeeze) | 0.085 | ≤ 0.30 | Met |
| Mean relative size error | 0.12% | < 5% | Met |

## Scale and dimensions

Reference scale is 76.9589 mm per reconstruction unit. The mean absolute error is 0.12 mm.

| Dimension | Estimate (mm) | Ground truth (mm) | Absolute error (mm) | Relative error |
| --- | ---: | ---: | ---: | ---: |
| Length | 136.05 | 136.00 | 0.05 | 0.04% |
| Width | 99.83 | 100.00 | 0.17 | 0.17% |
| Height | 85.87 | 86.00 | 0.13 | 0.15% |

## Held-out views

| Image | PSNR (dB) | SSIM | LPIPS | Reference | Render | Error |
| --- | ---: | ---: | ---: | --- | --- | --- |
| orbit_008.png | 28.35 | 0.920 | 0.074 | [Photo](views/00008-reference.png) | [Render](views/00008-render.png) | [Error](views/00008-error.png) |
| orbit_016.png | 27.83 | 0.913 | 0.075 | [Photo](views/00016-reference.png) | [Render](views/00016-render.png) | [Error](views/00016-error.png) |
| orbit_024.png | 25.38 | 0.887 | 0.103 | [Photo](views/00024-reference.png) | [Render](views/00024-render.png) | [Error](views/00024-error.png) |
| orbit_032.png | 28.15 | 0.912 | 0.082 | [Photo](views/00032-reference.png) | [Render](views/00032-render.png) | [Error](views/00032-error.png) |
| orbit_040.png | 25.76 | 0.890 | 0.092 | [Photo](views/00040-reference.png) | [Render](views/00040-render.png) | [Error](views/00040-error.png) |

## Failure review

The viewer lists the lowest-PSNR views alongside any manually annotated cases.

- [orbit_024.png](views/00024-error.png), 25.38 dB — The printed front label loses fine lettering. Errors concentrate on the label and the top-to-side edges.
- [orbit_040.png](views/00040-error.png), 25.76 dB — The calibration label and fine surface grain blur together. The outline remains visible, with residuals along the top rim.
- [orbit_016.png](views/00016-error.png), 27.83 dB — The render softens the circle and face markings. The error map also shows a bright trace along the right edge.
