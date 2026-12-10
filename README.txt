SPLATSCAN 3D
=============

SplatScan reconstructs small objects from overlapping phone photos. COLMAP
estimates camera poses and a sparse point cloud. A differentiable renderer
fits 3D Gaussians to the training photos. The browser viewer displays the
model, sparse points, camera poses, held-out renders, and scaled dimensions.

For a quick scan from four or five photos, use the pretrained AnySplat
workflow below. The COLMAP training workflow follows later in this file.

OPEN THE INCLUDED DEMO
----------------------

Open PowerShell in this folder and run the viewer command.

    python -m splatscan serve --open

If the browser does not open automatically, visit http://127.0.0.1:8765/.
The local server needs Python only. The viewer needs a WebGL 2 browser. Drag
to orbit and scroll or pinch to zoom. Use the tabs for render comparisons and
measurements. Stop the server with Ctrl+C.

The included demo comes from 40 synthetic images. 35 were used for training
and five were scored. The run registered all 40 views and produced 2,947
sparse points. See demo/report.md for the measured results and demo/views/
for the reference images, renders, and error maps. The dimension reference
and ground truth were defined by the synthetic scene. The 30/60/100-photo
comparison on a separate synthetic capture is in demo/benchmark.md.
The phone experiment requires your own captures and caliper readings.

RECONSTRUCT FROM FOUR OR FIVE PHOTOS
------------------------------------

1. Keep the object still and photograph it from four different angles
   around it. Aim to see neighboring faces in adjacent photos. An optional
   fifth photo from higher up helps cover the top. Keep the whole object
   near the center because the model uses a square crop. Use one lens and
   even lighting. Save the JPG or PNG files in captures/object-a/.
2. Copy this project and those photos to Google Drive under MyDrive/SplatScan.
   Open splatscan_few_view_colab.ipynb and select an L4, A100, or another
   CUDA GPU with native bfloat16 support. Run the cells in order. The first
   run downloads the pretrained checkpoint.
3. Download gpu-results/object-a-few-view.zip from Drive and extract it.
   From your local project folder, open the result with the viewer command.

    python -m splatscan serve path/to/extracted-folder --open

AnySplat predicts camera poses and anisotropic 3D Gaussians directly from the
four or five photos. There is no per-object optimization step in this mode.
The output contains model.ply for the viewer, gaussians.npz with the
exported Gaussian parameters, and scene.json with the estimated camera
poses. Color uses the predicted DC band, which the SplatScan viewer supports.
The viewer shows the input camera overlay and allows free orbit. Geometry
outside the photographed views can be incomplete. Calibration and
held-out metrics are available in the COLMAP workflow below.

On a compatible Linux GPU machine, use a Python 3.10 virtual environment
for the pinned AnySplat CUDA 12.1 dependencies.

    python3.10 -m venv .venv-few-view
    .venv-few-view/bin/python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
    .venv-few-view/bin/python -m pip install -r requirements-few-view.txt
    git clone https://github.com/Sage-PhysicalAI/AnySplat.git .cache/anysplat
    git -C .cache/anysplat checkout --detach 5f5e208a7dd57d52e43ea0d553a95eab526e8775
    .venv-few-view/bin/python -m splatscan few-view captures/object-a runs/object-a/few-view --label "Object A"
    python -m splatscan serve runs/object-a/few-view --open

If the scene includes unwanted background, pass --masks path/to/masks
(or set MASKS in the notebook). Supply a PNG mask with the same base name
as each photo, sized to its EXIF-oriented dimensions with white for the
object and black for everything else. The model sees the full photos for
pose estimation. The masks filter the exported splats by projecting their
centers back onto the input views. Use --max-splats 0 to keep all usable
splats or a lower cap for more responsive viewing.

SET UP THE PIPELINE
------------------

Python 3.11 or 3.12 is recommended. Set up the environment in PowerShell.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m splatscan --help

The following commands use "python" for brevity. Use the virtual environment
interpreter shown above or activate the environment first. CPU PyCOLMAP is
included in the requirements and does not require a separate COLMAP install.
The gsplat training backend needs a supported NVIDIA GPU and CUDA tooling.
Use splatscan_colab.ipynb for the GPU workflow.

CAPTURE AND RECONSTRUCT
-----------------------

1. Put one small object on a textured surface and keep it still. Lock the
   phone's lens, focus, and exposure. Use diffuse lighting. Keep the ruler
   or ArUco marker fixed relative to the object.
2. Capture 60-100 overlapping photos per object in two or three full orbits
   at different heights. Keep 70-80% overlap. Preserve capture order and use
   one orientation and resolution. Export JPEG or PNG if the phone saves HEIC.
3. Place each object's photos in its own folder. Measure its length, width,
   and height with a caliper and record the values in millimeters.
4. Reconstruct each object into a fresh output directory.

    python -m splatscan reconstruct captures/object-a runs/object-a/scene --label "Object A"

Photos are naturally sorted by filename. Use --order order.txt to specify a
different order, with one original filename per line. Every eighth photo
goes into the held-out split. COLMAP runs SIFT, ratio-test feature matching,
geometric verification, incremental SfM, and bundle adjustment. It builds
the map from training views. Held-out poses are estimated with verified
matches to existing 3D landmarks and do not update the map or initialize
Gaussians. The pipeline assumes one shared SIMPLE_RADIAL camera. An optional
--focal-px sets a focal length prior at the original image width.

scene/sparse/ contains the COLMAP text model. scene/scene.json records both
training and held-out world-to-camera poses. scene/sparse.ply is the colored
point cloud. scene/images/ contains undistorted images used for training and
evaluation. A photo without a valid pose is counted in the registration
denominator and listed separately if reserved for evaluation.

TRAIN, EVALUATE, AND VIEW
------------------------

For full training, use the Colab notebook or run the training command on
a CUDA system with requirements-colab.txt installed.

    python -m splatscan train runs/object-a/scene runs/object-a/model --iterations 7000 --max-side 800

The CUDA backend optimizes position, anisotropic scale, rotation, opacity,
and RGB with 0.8 L1 + 0.2 D-SSIM, plus densification and pruning. Increase
--iterations up to 30000 as needed. The project also has a small-run Torch
backend. It fits the same Gaussian parameters with a fixed number of splats
and can run on CPU or a PyTorch-compatible CUDA GPU.

    python -m splatscan train runs/object-a/scene runs/object-a/model-quick --backend torch --device cpu --max-side 144 --iterations 250 --max-points 1000

Evaluate the full model, then export its viewer bundle.

    python -m splatscan evaluate runs/object-a/scene runs/object-a/model runs/object-a/evaluation --scale captures/object-a-scale.json
    python -m splatscan bundle runs/object-a/scene runs/object-a/model runs/object-a/evaluation runs/object-a/bundle
    python -m splatscan serve runs/object-a/bundle --open

Swap in model-quick for the small run. Drop --scale if you have no ruler
annotations yet. The first LPIPS run downloads pretrained SqueezeNet weights.
Use --lpips alex for the AlexNet variant or --lpips off to skip LPIPS offline.
Use the same LPIPS network and image resolution when comparing scans. The
report averages PSNR, SSIM, and LPIPS over the successfully localized
held-out views and lists the number of views scored. It records the lowest
PSNR views for review. Add notes with --failure-notes, passing a JSON object
that maps an original filename to an observation such as "floating splats
at the rim" or "specular reflection changed between camera positions."

The model directory contains model.ply (Gaussian parameters in standard 3DGS
PLY fields), gaussians.npz (parameters for evaluation), and training.json.
The evaluation directory contains report.md, report.json, views.csv, and
reference/render/error image triplets.

SCALE AND MEASUREMENTS
----------------------

Copy examples/scale.json and replace the filenames, landmark coordinates,
known reference distance, and caliper values. Pick the same physical landmark
in two or more registered training photos. Three or more views with different
angles help. Use the original image after applying EXIF orientation. The
coordinate origin is the upper-left image edge and the center of the first
pixel is (0.5, 0.5). Use the original pixel resolution.

The reference pair can be the endpoints of a known ruler segment or adjacent
corners on a printed ArUco marker with a known side length. The dimension
pairs should be the endpoints of the actual lengths measured with the
caliper. The reference and object must be rigidly fixed during capture. The
code triangulates each landmark, rejects inconsistent observations, and
converts the estimated 3D distances from model units to millimeters. It
reports absolute and relative error for each dimension and their means.

TRAINING-COUNT BENCHMARK
-----------------------

    python -m splatscan benchmark runs/object-a/scene runs/object-a/benchmark --counts 30 60 100 --iterations 7000 --scale captures/object-a-scale.json

The benchmark keeps the training-only COLMAP map and test views fixed and
changes the number of photos used for Gaussian optimization. Each smaller
subset is included in the larger subset. The default comparison needs at
least 100 registered training views after the holdout, so capture at least
114 photos and allow extra views for registration failures. With 100 total
photos and full registration, use 30 60 88 instead. Each run gets its own
model and report. benchmark.md and benchmark.json summarize the comparison.

REPRODUCE THE SYNTHETIC RUN
---------------------------

    python -m splatscan demo runs/demo-reproduction
    python -m splatscan serve runs/demo-reproduction/bundle --open

The demo command generates the photos and landmarks, then runs real COLMAP
reconstruction, Torch Gaussian training, scoring, measurement, and bundling.
Use --device cpu to run without CUDA or --lpips off if working offline.
Runtime depends on your hardware. Use a fresh output folder for a retry.

REFERENCE DOCUMENTATION
-----------------------

PyCOLMAP       https://colmap.github.io/pycolmap/pycolmap.html
COLMAP format  https://colmap.github.io/format.html
gsplat         https://docs.gsplat.studio/main/
AnySplat       https://github.com/Sage-PhysicalAI/AnySplat
