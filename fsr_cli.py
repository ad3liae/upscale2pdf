"""Upscale with AMD's FidelityFX CLI (FidelityFX_CLI.exe, Windows only).

FidelityFX CLI runs the official FSR 1 shaders (EASU upscaling, then RCAS sharpening) on the GPU
through Direct3D 11. https://github.com/GPUOpen-Effects/FidelityFX-CLI (MIT)

    FidelityFX_CLI.exe -Mode EASU -Scale <W> <H> in.png up.png
    FidelityFX_CLI.exe -Mode RCAS -Sharpness <stops> up.png out.png

This module only wraps the executable with subprocess; it does not ship it.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

EXE_NAMES = ("FidelityFX_CLI.exe", "FidelityFX_CLI")


def find_cli(given=None, script_dir=None):
    """Return the path of FidelityFX_CLI, or None.

    Order: --fsr-cli, PATH, then next to the script (./ and ./tools/).
    """
    if given:
        p = Path(given).expanduser()
        return p.resolve() if p.is_file() else None
    for name in EXE_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    if script_dir:
        for d in (script_dir, script_dir / "tools"):
            for name in EXE_NAMES:
                p = d / name
                if p.is_file():
                    return p.resolve()
    return None


def _run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip()[-400:]
        raise RuntimeError(f"FidelityFX_CLI failed ({r.returncode}): {msg}")


def fsr_upscale(im: Image.Image, size, cli: Path, sharpness=0.2) -> Image.Image:
    """Upscale a PIL image to size=(w, h) with EASU, then RCAS (skipped if sharpness < 0).

    RCAS sharpness is in stops: 0.0 = sharpest, each +1.0 halves the sharpening.
    The alpha channel (if any) is upscaled with Lanczos and put back.
    """
    alpha = im.getchannel("A") if im.mode in ("RGBA", "LA") else None
    rgb = im.convert("RGB")
    with tempfile.TemporaryDirectory() as d:
        src, up, out = Path(d, "in.png"), Path(d, "up.png"), Path(d, "out.png")
        rgb.save(src)
        _run([cli, "-Mode", "EASU", "-Scale", size[0], size[1], src, up])
        if sharpness is not None and sharpness >= 0:
            _run([cli, "-Mode", "RCAS", "-Sharpness", sharpness, up, out])
        else:
            out = up
        res = Image.open(out)
        res.load()
    res = res.convert("RGB")
    if res.size != tuple(size):  # should not happen, but keep the page math exact
        res = res.resize(size, Image.LANCZOS)
    if im.mode in ("L", "LA"):
        res = res.convert("L")
    if alpha is not None:
        res.putalpha(alpha.resize(res.size, Image.LANCZOS))
    return res


def is_windows():
    return sys.platform == "win32"
