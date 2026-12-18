SPLATSCAN 3D
=============

SCAN A VIDEO
------------

On this PC double-click "Scan a video.cmd" and choose a local video.
The launcher trains and evaluates a new 3D Gaussian model, segments
the centered object using SAM 2.1 Tiny, and creates a textured mesh.
The WebGL viewer opens when processing finishes. Leave the console
open while viewing. Ctrl+C stops it.

To inspect the improved example, double-click "View standing box.cmd".
Switch between Mesh, Object (foreground splats), Scene and Points.
GLB stores geometry and texture in one file. Extract the entire OBJ
zip before importing object.obj so the material and PNG stay with it.

    python scan_video.py "C:\Videos\my object.mp4"
    python scan_video.py "C:\Videos\packaging.mp4" --shape box
    python scan_video.py "C:\Videos\my object.mp4" --no-open --lpips off

General mode combines silhouettes and local depth triangles from
tracked training landmarks. It closes gaps and can smooth away narrow
features or concavities. Box mode fits a rectangular solid from the same
evidence. Use it only for rigid rectangular objects. The hanging tab on
the standing package is omitted. The camera saw just a 42-degree arc.
The unseen back and sides are estimates, filled with a representative
foreground color. Texture coverage counts occupied UV pixels, so it is
not an estimate of geometric accuracy.

Keep a single subject near the middle of the video. Review the files in
masks/ if an export looks wrong. The first run on another computer needs
Internet access for facebook/sam2.1-hiera-tiny and LPIPS. On this machine
the weights are cached. The pipeline processes the video locally.
Use --no-mesh to skip SAM and meshing, or --crop to select three manual
rectangles for the Gaussian subset. Manual rectangles do not affect the
mesh. Run the mesh command below to rebuild an evaluated scan. This
replaces the object subset, mesh and viewer exports in that run.

    python -m splatscan mesh runs/my-scan --mask-views 32 --resolution 160 --open

After installing requirements-colab.txt on a compatible CUDA system,
use this command for a longer GPU run with gsplat refinement.

    python -m splatscan video clip.mp4 runs/gpu-scan --backend gsplat --frames 120 --iterations 7000 --max-side 800 --mask-views 40

The --no-open example runs without any UI or LPIPS downloads. Each run
writes to a fresh timestamped directory under runs/new. The launcher
also checks the workspace's .runtime and .cache/torch directories.
After installing requirements.txt in a fresh environment, you can also
use a specific output path from the command line.

    python -m splatscan video clip.mp4 runs/my-scan --frames 48 --iterations 450 --open

Film a stationary, textured object in indirect light. Move the phone
slowly around it, keep the whole object visible, and use one lens with
no cuts or zooms. For a full orbit try 60 to 90 frames. Reflections,
featureless objects, fast motion, or rotating the object against a
fixed background can break camera tracking. Use the original phone file.
GLB and OBJ use normalized units with a longest bounding-box edge of one.
Pass --scale with reference and caliper annotations for meter-scaled
exports and dimension errors. Gaussian PLY files remain in scene units.

The sampler chooses sharp, distinct images from time windows. Timestamp
estimates use the decoded frame index and average FPS. Every sixth
selected frame is reserved for evaluation by default. PyCOLMAP matches
nearby frames and fits poses using only training views. For sparse
captures, training-view inverse depths seed extra Gaussians after a
second-view color check. The sparse CPU backend uses Torch optimization
and a Numba compositor. The initial run may pause for compilation.
Defaults are 80 sampling windows, 1,500 steps, 320 pixels on the long
edge and a budget of 10,000 splats for adaptive CPU splitting. Select
--iterations 450 --max-side 192 for a quick run. --focal-px fixes a known focal length
in original pixels. Otherwise the video pipeline estimates it.

SAVED VIDEO SCANS
-----------------

    python -m splatscan serve runs/standing-hq/bundle --port 0 --open
    python -m splatscan serve runs/videos/book/front-2/bundle --open
    python -m splatscan serve runs/videos/box/upright-1/bundle --open

Find the 12 phone runs under runs/videos. The frame labels in
examples/video-labels.csv were assigned by visual inspection. They group
clips by object and pose. Each clip gets independent scene weights.
To rebuild the collection use the original filenames, requirements.txt
and a fresh directory. The batch uses a fixed approximate 707 px focal
length for these 464 x 832 clips, 450 training steps, and manually
marked regions in examples/video-regions.json on 116 x 208 previews.
Check region alignment if the set of registered views changes.

    python video_dataset.py runs/rebuilt
    python video_dataset.py runs/videos --verify-only
    python -m unittest discover -s tests

results.md lists scores, frames.csv indexes the dataset and comparisons.png
shows held-out references, renders and errors. Each run includes

    frames/ and dataset.json       sampled PNGs, labels, timestamps and split
    scene/                         training geometry, images and test poses
    model/gaussians.npz            learned parameters for the full scan
    model/model.ply                portable full-scene Gaussian splats
    model/object.npz, object.ply   optional subset inside selected regions
    evaluation/                    held-out full-scene metrics and images
    bundle/                        local viewer files including object if cropped
    masks/                         SAM 2 masks in new video runs
    mesh/                          GLB, OBJ, texture, object metrics and comparisons

Metrics reflect interpolation within the same video. They cannot assess
novel objects, unseen sides, crop quality or metric dimensions. The
object crop can retain background or clip edges. Reopen the full scan
using the Scene button. Runs and private video data stay local.

SplatScan reconstructs small objects from overlapping phone photos. COLMAP
estimates camera poses and a sparse point cloud. A differentiable renderer
fits 3D Gaussians to the training photos. The browser viewer displays the
model, sparse points, camera poses, held-out renders, and scaled dimensions.

The four- and five-photo workflow below also trains a fresh Gaussian model
for each object. The full capture and evaluation workflow follows later.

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

With four or five closely overlapping, textured photos, COLMAP can
triangulate the initial 3D points. For widely spaced photos around the
whole object, use the printable ArUco board and one object mask per photo.
Board markers provide camera poses, and intersecting the silhouettes
provides the initial 3D points. Both routes optimize fresh Gaussian
parameters with the same L1 plus D-SSIM training loop.

1. Install the pipeline dependencies as described below. For a wide orbit,
   print examples/aruco-board.png at actual size or generate another copy.
   Measure one black marker square and pass --marker-mm if its width differs
   from 30 mm.

    python -m splatscan board board.png

2. Keep a small object stationary in the 12 cm opening of the flat board. Take
   four or five photos around it at slightly different heights. Keep at
   least four well-spread markers visible in each photo, use one lens,
   and keep the whole object in frame. Put the photos in captures/object-a/.
   Make a PNG mask for each photo with the object in white and everything
   else in black. Match the photo's filename stem and EXIF-oriented image
   size, and save the masks in captures/object-a-masks/.
3. Train from scratch locally. The board is recognized from the photos.

    python -m splatscan few-view captures/object-a runs/object-a/few-view --board --masks captures/object-a-masks --device cpu
    python -m splatscan serve runs/object-a/few-view/bundle --open

For a closely overlapping capture, omit --board and optionally supply
--masks to keep only the object. The input images all contribute to
training. Surfaces missing from the photos may be incomplete.

For GPU training, copy the project, photos, and masks to Google Drive under
MyDrive/SplatScan. Open splatscan_few_view_colab.ipynb and select a CUDA GPU
runtime. The notebook trains for 7,000 iterations by default and writes
gpu-results/object-a-few-view.zip. Extract it and point the viewer at its
bundle directory. The model directory in either run contains the learned
gaussians.npz parameters and model.ply. The full capture workflow below
generates held-out image metrics and the caliper comparison.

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
ArUco boards   https://docs.opencv.org/4.x/db/da9/tutorial_aruco_board_detection.html
