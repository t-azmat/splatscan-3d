import argparse
import json
import sys
from pathlib import Path


def minimum(limit):
    def parse(value):
        number = int(value)
        if number < limit:
            raise argparse.ArgumentTypeError(f"must be at least {limit}")
        return number
    return parse


def training_options(parser):
    parser.add_argument("--iterations", type=minimum(1), default=7000)
    parser.add_argument("--max-side", type=minimum(32), help="Maximum image edge (gsplat: 800 px, Torch: 168 px)")
    parser.add_argument("--backend", choices=["gsplat", "torch", "sparse"], default="gsplat")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-points", type=minimum(4), help="Cap the number of initial SfM points")
    parser.add_argument("--seed", type=minimum(0), default=42)
    parser.add_argument("--background", metavar=("R", "G", "B"), nargs=3, type=int, default=[0, 0, 0],
                        help="Background RGB from 0 to 255")


def evaluation_options(parser):
    parser.add_argument("--scale", type=Path, help="Landmark and caliper annotations JSON")
    parser.add_argument("--lpips", choices=["squeeze", "alex", "vgg", "off"], default="squeeze")
    parser.add_argument("--failure-notes", type=Path, help="JSON mapping original filenames to review notes")


def parse_args():
    parser = argparse.ArgumentParser(prog="python -m splatscan", description="Phone-photo 3D reconstruction")
    commands = parser.add_subparsers(dest="command", required=True)

    sfm = commands.add_parser("reconstruct", help="Build a training-only COLMAP map and localize held-out poses")
    sfm.add_argument("images", type=Path)
    sfm.add_argument("output", type=Path)
    sfm.add_argument("--order", type=Path, help="Original filenames in capture order, one per line")
    sfm.add_argument("--holdout-every", type=minimum(2), default=8)
    sfm.add_argument("--max-side", type=minimum(128), default=1600)
    sfm.add_argument("--max-features", type=minimum(64), default=8192)
    sfm.add_argument("--threads", type=minimum(1), default=4)
    sfm.add_argument("--label", default="Phone capture")
    sfm.add_argument("--focal-px", type=float, help="Optional focal estimate at original image width")

    video = commands.add_parser("video", help="Sample, reconstruct, train and evaluate a single object video")
    video.add_argument("input", type=Path)
    video.add_argument("output", type=Path)
    video.add_argument("--label", help="Object or capture name")
    video.add_argument("--frames", type=minimum(8), default=80, help="Maximum distinct frames to keep")
    video.add_argument("--holdout-every", type=minimum(2), default=6)
    video.add_argument("--focal-px", type=float, help="Fix focal length in original pixels if known")
    video.add_argument("--threads", type=minimum(1), default=4)
    video.add_argument("--lpips", choices=["squeeze", "alex", "vgg", "off"], default="squeeze")
    video.add_argument("--open", action="store_true", help="Open the local viewer when finished")
    video.add_argument("--crop", action="store_true", help="Select the object in three views for a separate PLY")
    video.add_argument("--no-mesh", action="store_true", help="Skip automatic masking and meshing")
    video.add_argument("--scale", type=Path, help="Reference and caliper annotations for dimensions")
    video.add_argument("--densify-to", type=minimum(4), default=10000, help="Sparse CPU refinement budget")
    surface = commands.add_parser("mesh", help="Mesh an existing evaluated video scan")
    surface.add_argument("output", type=Path, help="Scan directory containing scene, model and bundle")
    surface.add_argument("--open", action="store_true")
    for cmd in (video, surface):
        cmd.add_argument("--shape", choices=["general","box"], default="general")
        cmd.add_argument("--mask-views", type=minimum(4), default=24)
        cmd.add_argument("--mask-device", choices=["auto","cpu","cuda"], default="auto")
        cmd.add_argument("--resolution", type=int, choices=[80, 96, 128, 160, 192], default=128)
        cmd.add_argument("--texture-size", type=int, choices=[512, 1024, 2048], default=1024)
    training_options(video)
    video.set_defaults(backend="sparse", iterations=1500, background=None)

    few = commands.add_parser("few-view", help="Train 3D Gaussians from scratch on 4 or 5 photos")
    few.add_argument("images", type=Path)
    few.add_argument("output", type=Path)
    few.add_argument("--order", type=Path, help="Original filenames in capture order, one per line")
    few.add_argument("--masks", type=Path, help="Optional folder of white-on-black object masks")
    few.add_argument("--board", action="store_true", help="Use the printable ArUco board to estimate poses")
    few.add_argument("--marker-mm", type=float, default=30.0, help="Measured black marker width in mm")
    few.add_argument("--sfm-max-side", type=minimum(128), default=1600, help="Maximum image edge for camera estimation")
    few.add_argument("--focal-px", type=float, help="Optional focal estimate at original image width")
    few.add_argument("--label", help="Viewer title (defaults to the image-folder name)")
    training_options(few)
    few.set_defaults(backend="torch", iterations=550)

    board = commands.add_parser("board", help="Create the printable ArUco board for sparse captures")
    board.add_argument("output", type=Path)

    train = commands.add_parser("train", help="Fit a Gaussian splat model")
    train.add_argument("scene", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--count", type=minimum(2), help="Use a nested, evenly distributed training subset")
    training_options(train)

    evaluate = commands.add_parser("evaluate", help="Score the held-out renders and measure real-world scale")
    evaluate.add_argument("scene", type=Path)
    evaluate.add_argument("model", type=Path)
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--backend", choices=["gsplat", "torch", "sparse"])
    evaluate.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    evaluation_options(evaluate)

    benchmark = commands.add_parser("benchmark", help="Compare training counts with a fixed map and test split")
    benchmark.add_argument("scene", type=Path)
    benchmark.add_argument("output", type=Path)
    benchmark.add_argument("--counts", nargs="+", type=minimum(2), default=[30, 60, 100])
    training_options(benchmark)
    evaluation_options(benchmark)

    bundle = commands.add_parser("bundle", help="Export a portable viewer bundle")
    for name in ("scene", "model", "evaluation", "output"):
        bundle.add_argument(name, type=Path)

    view = commands.add_parser("serve", help="Serve one viewer bundle on localhost")
    view.add_argument("bundle", type=Path, nargs="?", default=Path("demo"))
    view.add_argument("--port", type=minimum(0), default=8765)
    view.add_argument("--open", action="store_true", help="Open the viewer in your default browser")

    synth = commands.add_parser("synthetic", help="Generate a labeled synthetic photo set with known dimensions")
    synth.add_argument("output", type=Path)
    synth.add_argument("--count", type=minimum(16), default=40)
    synth.add_argument("--size", type=minimum(192), default=512)

    demo = commands.add_parser("demo", help="Run the entire synthetic smoke test locally")
    demo.add_argument("output", type=Path)
    demo.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    demo.add_argument("--iterations", type=minimum(1), default=550)
    demo.add_argument("--lpips", choices=["squeeze", "alex", "vgg", "off"], default="squeeze")
    return parser.parse_args()


def render_size(args):
    if args.command == "video" and args.backend == "sparse":
        return args.max_side or 320
    return args.max_side or {"gsplat": 800, "torch": 168, "sparse": 192}[args.backend]


def video_scan(args):
    from .gaussian import resolve_device
    from .video import fit_video, map_video, sample

    if args.focal_px is not None and not 0 < args.focal_px < float("inf"):
        raise ValueError("--focal-px needs a positive finite value.")
    resolve_device(args.device, args.backend)
    background = training_background(args) if args.background is not None else None
    cap = args.max_points or (1800 if args.backend == "torch" else 7000)
    print(f"Selecting keyframes from {args.input.name}", flush=True)
    dataset = sample(args.input, args.output, args.label or args.input.stem, args.frames, args.holdout_every)
    print(f"Mapping {len(dataset['frames'])} frames", flush=True)
    scene = map_video(args.output, dataset, args.focal_px, args.threads)
    print(json.dumps(scene["sfm"], indent=2))
    result = fit_video(args.output, args.iterations, render_size(args), args.backend, args.device,
                       cap, args.lpips, background, args.seed, args.densify_to, args.scale)
    print(json.dumps(result["means"], indent=2))
    if args.crop:
        from .crop import export_object
        export_object(args.output)
    if not args.no_mesh:
        surface_scan(args)
    if result["sfm"]["registered_pct"] < 90:
        print("Partial scan. Check the missing views and consider a slower orbit with more overlap.")
    print(f"Weights saved to {args.output / 'model' / 'gaussians.npz'}")
    print(f'View with python -m splatscan serve "{args.output / "bundle"}" --open')
    if args.open:
        from .server import serve
        serve(args.output / "bundle", 0, True)


def surface_scan(args):
    from .mesh import build_mesh
    metrics = build_mesh(args.output, args.shape, args.mask_views, args.mask_device,
                         args.resolution, args.texture_size, getattr(args, "crop", False))
    print(json.dumps({k: v for k, v in metrics.items() if k != "views"}, indent=2))
    if args.command == "mesh" and args.open:
        from .server import serve
        serve(args.output / "bundle", 0, True)


def training_background(args):
    if any(not 0 <= value <= 255 for value in args.background):
        raise ValueError("--background channels must be between 0 and 255.")
    return [value / 255 for value in args.background]


def fit(args, output, count, scene=None):
    from .gaussian import train

    return train(scene or args.scene, output, args.iterations, render_size(args), args.backend,
                 args.device, args.max_points, count, args.seed, training_background(args))


def few_view(args):
    from .few_view import package_few_view, prepare_scene
    from .gaussian import resolve_device
    from .io import make_directory

    training_background(args)
    resolve_device(args.device, args.backend)
    if args.focal_px is not None and not 0 < args.focal_px < float("inf"):
        raise ValueError("--focal-px needs a positive finite value.")
    if not 0 < args.marker_mm < float("inf"):
        raise ValueError("--marker-mm needs a positive finite value.")
    output = make_directory(args.output)
    directory = output / "scene"
    scene = prepare_scene(args.images, directory, args.order, args.masks, args.board, args.sfm_max_side,
                          args.marker_mm, args.focal_px, args.label, args.background)
    model = output / "model"
    training = fit(args, model, None, directory)
    package_few_view(directory, model, output / "bundle", scene, training)
    print(f"Trained {training['splats']:,} Gaussians and saved {model / 'model.ply'}")
    print(f'Open the result with python -m splatscan serve "{output / "bundle"}" --open')


def score(args, model, output):
    from .evaluate import evaluate

    result = evaluate(args.scene, model, output, args.scale, args.backend, args.device,
                      args.lpips, args.failure_notes)
    print(json.dumps(result["means"], indent=2))
    return result


def benchmark(args):
    from .evaluate import format_score, markdown_text, package
    from .gaussian import Dataset, training_subset
    from .io import make_directory, save_json

    if len(set(args.counts)) != len(args.counts):
        raise ValueError("Benchmark training counts must be distinct.")
    scenes = Dataset(args.scene, render_size(args))
    for count in args.counts:
        training_subset(scenes.names("train"), count)
    output = make_directory(args.output)
    rows = []
    for count in args.counts:
        directory = output / str(count)
        fit(args, directory / "model", count)
        result = score(args, directory / "model", directory / "evaluation")
        package(args.scene, directory / "model", directory / "evaluation", directory / "bundle")
        rows.append({key: result[key] for key in ("training_images", "test_images", "splats", "training_seconds")}
                    | result["means"])
        save_json(output / "benchmark.json", rows)
    lines = [
        f"# Training-photo benchmark — {markdown_text(scenes.scene['label'])}", "",
        "All runs use the same training-only COLMAP map, initialization seed, and held-out camera poses. "
        "The image-count setting changes the photos used for Gaussian optimization.", "",
        f"Each model trained for {args.iterations:,} iterations with {args.backend} at "
        f"{scenes.width} × {scenes.height} pixels.", "",
        f"| Training photos | Held-out views | PSNR (dB) | SSIM | LPIPS ({args.lpips}) | Gaussians | Time (s) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(f"| {row['training_images']} | {row['test_images']} | {row['psnr']:.2f} | "
                     f"{row['ssim']:.3f} | {format_score(row['lpips'], digits=3)} | "
                     f"{row['splats']:,} | {row['training_seconds']:.1f} |")
    (output / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def demo(args):
    from .evaluate import evaluate, package
    from .gaussian import train
    from .io import load_json, make_directory
    from .sfm import reconstruct
    from .synthetic import BACKGROUND, generate

    output = make_directory(args.output)
    capture, scene, model, report = [output / name for name in ("capture", "scene", "model", "evaluation")]
    generate(capture)
    settings = load_json(capture / "capture.json")
    reconstruct(capture / "photos", scene, label=settings["label"], focal_px=settings["focal_px"])
    train(scene, model, iterations=args.iterations, max_side=168, backend="torch",
          device=args.device, cap=1600, background=tuple(value / 255 for value in BACKGROUND))
    result = evaluate(scene, model, report, capture / "scale.json", device=args.device, lpips_net=args.lpips)
    package(scene, model, report, output / "bundle")
    print(json.dumps(result["means"], indent=2))
    print(f"Viewer bundle written to {output / 'bundle'}")


def main():
    args = parse_args()
    try:
        if args.command == "reconstruct":
            from .sfm import reconstruct
            if args.focal_px is not None and (not 0 < args.focal_px < float("inf")):
                raise ValueError("--focal-px needs a positive finite value.")
            result = reconstruct(args.images, args.output, args.order, args.holdout_every, args.max_side,
                                 args.max_features, args.threads, args.label, args.focal_px)
            print(json.dumps(result["sfm"], indent=2))
        elif args.command == "video":
            video_scan(args)
        elif args.command == "mesh":
            surface_scan(args)
        elif args.command == "few-view":
            few_view(args)
        elif args.command == "board":
            from .calibration import save_board
            save_board(args.output)
            print(f"Printable ArUco board saved to {args.output}")
        elif args.command == "train":
            fit(args, args.output, args.count)
        elif args.command == "evaluate":
            score(args, args.model, args.output)
        elif args.command == "benchmark":
            benchmark(args)
        elif args.command == "bundle":
            from .evaluate import package
            package(args.scene, args.model, args.evaluation, args.output)
        elif args.command == "serve":
            from .server import serve
            serve(args.bundle, args.port, args.open)
        elif args.command == "synthetic":
            from .synthetic import generate
            generate(args.output, args.count, args.size)
        else:
            demo(args)
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        print(f"SplatScan: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
