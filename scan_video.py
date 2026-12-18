"""Run from PowerShell or double-click to choose a local video for SplatScan."""
import os
from datetime import datetime
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


def main():
    if len(sys.argv) > 1:
        video = sys.argv[1]
    else:
        from tkinter import Tk, filedialog
        window = Tk()
        window.withdraw()
        video = filedialog.askopenfilename(title="Select a stationary object video",
                                          filetypes=[("Videos", "*.mp4 *.mov *.avi *.mkv *.m4v"), ("All files", "*")])
        window.destroy()
        if not video:
            return 0

    # Also support the unpacked dependencies in this Windows workspace.
    for folder in (ROOT / ".runtime" / "packages", ROOT / ".runtime"):
        if folder.is_dir():
            sys.path.append(str(folder))
    if (ROOT / ".cache" / "torch").is_dir():
        os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
    from splatscan.__main__ import main as scan
    output = ROOT / "runs" / "new" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    flags = sys.argv[2:] if len(sys.argv) > 1 else []
    if "--no-open" in flags:
        flags.remove("--no-open")
    else:
        flags.append("--open")
    sys.argv[1:] = ["video", video, str(output), *flags]
    print(f"Saving scan in {output}", flush=True)
    return scan()


if __name__ == "__main__":
    raise SystemExit(main())
