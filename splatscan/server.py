import json
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


def serve(bundle, port, open_browser=False):
    bundle = bundle.resolve()
    if not (bundle / "scene.json").is_file():
        raise ValueError(f"Viewer bundle is missing scene.json: {bundle}")
    scene = json.loads((bundle / "scene.json").read_text(encoding="utf-8-sig"))
    filenames = ["model.ply"]
    if scene.get("method") != "anysplat":
        filenames.append("sparse.ply")
        if scene.get("mode") != "few-view":
            filenames.append("report.json")
    for filename in filenames:
        if not (bundle / filename).is_file():
            raise ValueError(f"Viewer bundle is missing {filename}: {bundle}")
    viewer = Path(__file__).resolve().parent.parent / "viewer"

    class Handler(SimpleHTTPRequestHandler):
        def translate_path(self, request):
            request = unquote(urlsplit(request).path)
            if request.startswith("/scan/"):
                root, name = bundle, request[len("/scan/"):]
            else:
                root, name = viewer, request.lstrip("/") or "index.html"
            target = (root / name).resolve()
            if not target.is_relative_to(root) or not target.is_file():
                return str(viewer / ".not-found")
            return str(target)

        def end_headers(self):
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"SplatScan viewer ready at {url}  (Ctrl+C to stop)", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
