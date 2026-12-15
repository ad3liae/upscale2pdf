#!/usr/bin/env python3
"""upscale2pdf: combine images into a borderless, one-image-per-page PDF.
Small images can be upscaled so they stay crisp on high-res screens and projectors.

- No margins. Each page has the same aspect ratio and size as its image.
- By default JPEGs are embedded as-is and PNGs are lossless.
- --image-format png losslessly encodes final images, including decoded JPEG inputs.
- --image-format jpeg re-encodes final images with --jpeg-quality (default 85).
- By default 1 pixel = 1 pt (72 dpi). Change with --dpi.
- By default the PDF asks the viewer to open with the whole page fitted (--no-fit to disable).
- Transparent images are flattened onto white only if img2pdf cannot embed them directly.

Usage:
  python3 upscale2pdf.py -o out.pdf a.png b.jpg c.png
  python3 upscale2pdf.py -o out.pdf ./imgs/                      # images in a folder, natural name order
  python3 upscale2pdf.py -o out.pdf ./imgs/ --sort mtime
  python3 upscale2pdf.py -o out.pdf ./imgs/ --width 1000         # same page width for every page
  python3 upscale2pdf.py book.pdf -o rebuilt.pdf --width 1920   # use embedded image proportions
  python3 upscale2pdf.py -o out.pdf ./imgs/ --mode screenshot    # upscale small images to >= 1920px
  python3 upscale2pdf.py -o out.pdf ./imgs/ --mode photo --scale 2  # upscale every image x2
  python3 upscale2pdf.py ./imgs/ --output-dir ./upscaled/ --mode photo --upscale-to 1920

Upscale modes (--mode): by default only images narrower than --upscale-to (default 1920px) are
upscaled. With --scale N every image is upscaled by N instead (e.g. --scale 2).
  screenshot  Nearest-neighbor, integer factor. Pixels are only duplicated. For screenshots.
  text        Lanczos + mild sharpening. For scanned or photographed documents, tables, charts.
  edge        Edge-adaptive interpolation (FSR1-like EASU + RCAS, no AI, numpy). Smooth, sharp
              edges for illustrations, line art, diagrams. Nothing is invented.
  fsr         The official AMD FSR 1 (EASU + RCAS) through FidelityFX_CLI.exe (Windows, GPU via
              Direct3D 11). Falls back to edge when the exe is not available.
  illust      AI super-resolution (Real-CUGAN, or Real-ESRGAN anime model). For illustrations.
  photo       AI super-resolution (general model). For photos.
  comic       Auto-select MangaJaNai for monochrome pages, IllustrationJaNai for color pages.
  * illust/photo/comic let the AI invent detail. Do not use them where the exact content matters.
  * AI modes need spandrel (+PyTorch) and model files. See README for setup.
      pip install spandrel        (uses the GPU via MPS on Apple Silicon, CUDA on NVIDIA)
    Default models in models/ (the first one found is used):
      illust: up2x-latest-conservative.pth   (Real-CUGAN, https://github.com/bilibili/ailab)
              RealESRGAN_x4plus_anime_6B.pth (Real-ESRGAN, https://github.com/xinntao/Real-ESRGAN/releases)
      photo:  RealESRGAN_x4plus.pth          (Real-ESRGAN)
    Several models can live in models/. Pick one with --model (path, file name, or part of the name,
    e.g. --model up4x), list them with --list-models, and set per-mode defaults in models/defaults.json:
      {"illust": "up4x-latest-conservative", "photo": "4x-UltraSharp"}
    Only use models from trusted sources (.pth files can execute code when loaded).

Requires: pip install -r requirements.txt
"""
import argparse
import io
import json
import logging
import math
import re
import sys
from contextlib import ExitStack
from pathlib import Path

try:
    import img2pdf
    from PIL import Image, ImageFilter, ImageOps
except ImportError:
    sys.exit("img2pdf is required:  pip install img2pdf")

logging.getLogger("img2pdf").setLevel(logging.ERROR)  # silence the alpha-channel info messages

EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}

MODES = {
    "screenshot": "nearest-neighbor, integer factor; pixels only duplicated, content unchanged",
    "text": "Lanczos + mild sharpening; for scanned/photographed documents, tables, charts",
    "edge": "edge-adaptive interpolation (FSR1-like, no AI); smooth lines, nothing invented",
    "fsr": "official AMD FSR 1 (EASU + RCAS) via FidelityFX_CLI.exe; Windows only, falls back to edge",
    "illust": "AI super-resolution (Real-CUGAN or Real-ESRGAN anime model); invents detail",
    "photo": "AI super-resolution (general model); invents detail",
    "comic": "AI super-resolution; auto-select MangaJaNai for monochrome, IllustrationJaNai for color",
}
# Default models per mode, in order of preference; the first one found in --model-dir is used.
AI_MODELS = {
    "illust": ["up2x-latest-conservative.pth", "RealESRGAN_x4plus_anime_6B.pth"],
    "photo": ["RealESRGAN_x4plus.pth"],
}
AI_MODES = set(AI_MODELS) | {"comic"}
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_EXTS = (".pth", ".safetensors")
DEFAULTS_FILE = "defaults.json"  # optional, in --model-dir: {"illust": "<model>", "photo": "<model>"}


def list_model_files(model_dir: Path):
    if not model_dir.is_dir():
        return []
    return sorted((f for f in model_dir.iterdir()
                   if f.is_file() and f.suffix.lower() in MODEL_EXTS), key=natural_key)


def resolve_model(name: str, model_dir: Path) -> Path:
    """Find a model by path, file name, or (part of) its name inside model_dir."""
    p = Path(name).expanduser()
    if p.is_file():
        return p
    files = list_model_files(model_dir)
    key = name.lower()
    for match in (
        [f for f in files if f.name.lower() == key],
        [f for f in files if f.stem.lower() == key],
        [f for f in files if key in f.name.lower()],
    ):
        if len(match) == 1:
            return match[0]
        if len(match) > 1:
            sys.exit(f"--model {name!r} matches several models: " + ", ".join(f.name for f in match))
    names = ", ".join(f.name for f in files) or "(none)"
    sys.exit(f"--model {name!r} not found. Models in {model_dir}: {names}")


def default_model(mode: str, model_dir: Path) -> Path:
    """defaults.json in model_dir wins; otherwise the first built-in default that exists."""
    cfg = model_dir / DEFAULTS_FILE
    if cfg.is_file():
        try:
            name = json.loads(cfg.read_text(encoding="utf-8")).get(mode)
        except (ValueError, AttributeError) as e:
            sys.exit(f"cannot read {cfg}: {e}")
        if name:
            return resolve_model(name, model_dir)
    cands = [model_dir / n for n in AI_MODELS[mode]]
    return next((c for c in cands if c.is_file()), cands[0])


def list_models(model_dir: Path):
    """Print the models in model_dir with their architecture and scale."""
    files = list_model_files(model_dir)
    if not files:
        print(f"No models in {model_dir}")
        return
    defaults = {m: default_model(m, model_dir) for m in AI_MODELS}
    try:
        from spandrel import ModelLoader
    except ImportError:
        ModelLoader = None
    print(f"Models in {model_dir}:")
    for f in files:
        info = ""
        if ModelLoader is not None:
            try:
                d = ModelLoader().load_from_file(str(f))
                info = f"{d.architecture.name}, x{d.scale}"
            except Exception as e:  # noqa: BLE001 - show and keep listing
                info = f"cannot load: {type(e).__name__}"
        tags = [m for m, path in defaults.items() if path == f]
        tag = f"  [default: {', '.join(tags)}]" if tags else ""
        print(f"  {f.name:40s} {info}{tag}")


def natural_key(p: Path):
    # Compare digit runs as numbers so that "img2.png" < "img10.png"
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def collect(inputs, sort):
    files = []
    for s in inputs:
        p = Path(s).expanduser()
        if p.is_dir():
            found = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in EXTS
                     and not f.name.startswith(".")]
            if sort == "mtime":
                found.sort(key=lambda f: f.stat().st_mtime)
            else:
                found.sort(key=natural_key)
            files.extend(found)
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"Not found: {s}")
    return files


def flatten(data: bytes) -> bytes:
    """Convert an image img2pdf cannot embed directly into an RGB PNG on a white background."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    elif im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def encode_png(data: bytes) -> bytes:
    """Encode final pixels without quantization, preserving alpha and supported bit depths."""
    with Image.open(io.BytesIO(data)) as source:
        orientation = source.getexif().get(274, 1)
        if source.format == "PNG" and orientation == 1:
            # Keep original PNG data, including 16-bit RGB that Pillow decodes to 8-bit.
            return data
        if source.format == "PNG" and data[24] == 16 and source.mode in ("RGB", "RGBA"):
            raise ValueError("Cannot rotate 16-bit color PNG losslessly; use --image-format auto")
        if source.format == "TIFF":
            bits = source.tag_v2.get(258, (1,))
            if isinstance(bits, int):
                bits = (bits,)
            if max(bits) > 8 and source.mode not in ("I;16", "I;16L", "I;16B"):
                raise ValueError("Cannot encode this high-bit-depth TIFF losslessly as PNG; "
                                 "use --image-format auto")
        im = ImageOps.exif_transpose(source)
        if im.mode in ("I;16L", "I;16B"):
            im = im.convert("I;16")
        if im.mode not in ("1", "L", "LA", "P", "RGB", "RGBA", "I;16"):
            raise ValueError(f"Cannot encode {im.mode} pixels losslessly as PNG; "
                             "use --image-format auto")
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


def encode_jpeg(data: bytes, quality: int) -> bytes:
    """Compress the final pixels; preserve orientation and flatten alpha on white."""
    with Image.open(io.BytesIO(data)) as source:
        im = ImageOps.exif_transpose(source)
        if im.mode in ("RGBA", "LA") or "transparency" in im.info:
            grayscale = im.mode == "LA"
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, "white")
            im.paste(rgba, mask=rgba.getchannel("A"))
            if grayscale:
                im = im.convert("L")
        elif im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        buf = io.BytesIO()
        # Full chroma resolution helps preserve colored lines and small text.
        im.save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
        return buf.getvalue()


def image_output_paths(files, output_dir: Path, image_format: str):
    """Plan image filenames and reject collisions before starting GPU work."""
    suffix = ".jpg" if image_format == "jpeg" else ".png"
    targets = [output_dir / (source.stem + suffix) for source in files]
    names = [target.name.casefold() for target in targets]
    if len(names) != len(set(names)):
        raise ValueError("Input filenames produce duplicate output names; use separate output folders")
    for target in targets:
        if target.exists():
            raise ValueError(f"Refusing to overwrite an existing file: {target}")
    return targets


class SR:
    """Super-resolution model loaded with spandrel, lazily on first use."""

    def __init__(self, model_path: Path, tile: int):
        self.model_path, self.tile = model_path, tile
        self.model = None  # None = not loaded yet / False = unavailable

    def _load(self):
        if self.model is not None:
            return self.model
        self.model = False
        try:
            import numpy  # noqa: F401
            import torch
            from spandrel import ModelLoader
        except ImportError:
            print("  ! spandrel not installed, falling back to Lanczos (pip install spandrel)",
                  file=sys.stderr)
            return False
        if not self.model_path.is_file():
            print(f"  ! model not found, falling back to Lanczos: {self.model_path}", file=sys.stderr)
            return False
        if torch.backends.mps.is_available():
            dev = torch.device("mps")
        elif torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")
        m = ModelLoader(device=dev).load_from_file(str(self.model_path))
        m.eval()
        self.torch, self.dev, self.model = torch, dev, m
        print(f"model: {self.model_path.name} (x{m.scale}, {dev.type})")
        return m

    def run(self, im):
        """Upscale a PIL image by the model's scale. Returns None if unavailable."""
        m = self._load()
        if not m:
            return None
        import numpy as np
        torch = self.torch
        alpha = im.getchannel("A") if im.mode in ("RGBA", "LA") else None
        x = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1)
        x = x.float().div(255).unsqueeze(0).to(self.dev)
        with torch.inference_mode():
            y = self._tiled(m, x)
        arr = (y[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        out = Image.fromarray(arr)
        if alpha is not None:  # upscale the alpha channel with Lanczos and put it back
            out.putalpha(alpha.resize(out.size, Image.LANCZOS))
        return out

    def _tiled(self, m, x, pad=16):
        """Process in overlapping tiles to limit memory use, then stitch."""
        _, c, h, w = x.shape
        sc, t = m.scale, self.tile
        if t <= 0 or (h <= t and w <= t):
            return m(x)
        out = x.new_zeros((1, c, h * sc, w * sc))
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                py0, px0 = max(y0 - pad, 0), max(x0 - pad, 0)
                py1, px1 = min(y1 + pad, h), min(x1 + pad, w)
                r = m(x[:, :, py0:py1, px0:px1])
                oy, ox = (y0 - py0) * sc, (x0 - px0) * sc
                out[:, :, y0 * sc:y1 * sc, x0 * sc:x1 * sc] = \
                    r[:, :, oy:oy + (y1 - y0) * sc, ox:ox + (x1 - x0) * sc]
        return out


class ComicSR:
    """Choose a model for each page, retaining only the most recently used model."""

    def __init__(self, model_dir: Path, tile: int, target=None, scale=None):
        self.model_dir, self.tile = model_dir, tile
        self.target, self.scale = target, scale
        self.sr = None

    def run(self, im):
        from manga_models import is_color_image, select_model

        color = is_color_image(im)
        scale = self.scale if self.scale is not None else self.target / im.width
        try:
            path = select_model(self.model_dir, color=color, height=im.height, scale=scale)
        except FileNotFoundError as e:
            sys.exit(str(e))
        print(f"  comic: {'color' if color else 'monochrome'}, {im.height}px high -> {path.name}")
        if self.sr is None or self.sr.model_path != path:
            self.sr = SR(path, self.tile)
        return self.sr.run(im)


def sharpen(im, percent):
    f = ImageFilter.UnsharpMask(radius=1.2, percent=percent, threshold=2)
    if im.mode in ("RGBA", "LA"):
        a = im.getchannel("A")
        im = im.convert("RGB" if im.mode == "RGBA" else "L").filter(f)
        im.putalpha(a)
        return im
    return im.filter(f)


def sharpen_final(data: bytes, percent: int) -> bytes:
    """Apply optional unsharp masking to final 8-bit pixels, before output encoding."""
    if percent == 0:
        return data
    with Image.open(io.BytesIO(data)) as source:
        bits = source.tag_v2.get(258, (8,)) if source.format == "TIFF" else (8,)
        if isinstance(bits, int):
            bits = (bits,)
        if max(bits) > 8 or (source.format == "PNG" and data[24] > 8):
            raise ValueError("--sharpness supports only 8-bit images; use 0 to preserve higher bit depths")
        im = ImageOps.exif_transpose(source)
        if im.mode in ("P", "1") or "transparency" in im.info:
            im = im.convert("RGBA" if "transparency" in im.info else ("L" if im.mode == "1" else "RGB"))
        if im.mode not in ("RGB", "RGBA", "L", "LA"):
            raise ValueError(f"--sharpness does not support {im.mode} pixels")
        out = sharpen(im, percent)
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()


def upscale(source, mode: str, sr, target=None, scale=None, fsr=None):
    """Upscale by a fixed factor (scale) or up to a width (target).

    Returns (PNG bytes, factor), or None when nothing needs to be done.
    """
    im = ImageOps.exif_transpose(Image.open(source))
    if scale is None and im.width >= target:
        return None
    if im.mode not in ("RGB", "RGBA", "L", "LA"):
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")

    if mode == "screenshot":
        # integer factor only, rounded up
        k = math.ceil(scale) if scale is not None else -(-target // im.width)
        out = im.resize((im.width * k, im.height * k), Image.NEAREST)
    else:
        k = scale if scale is not None else target / im.width
        size = (round(im.width * k), round(im.height * k))
        big = sr.run(im) if (mode in AI_MODES and sr is not None) else None
        out = None
        if mode == "fsr" and fsr is not None:
            from fsr_cli import fsr_upscale
            try:
                out = fsr_upscale(im, size, *fsr)
            except (RuntimeError, OSError) as e:
                print(f"  ! {e}; using edge instead", file=sys.stderr)
        if out is None:
            if mode in ("edge", "fsr"):
                from edge_upscale import edge_upscale  # needs numpy
                out = edge_upscale(im, size)
            elif big is not None:
                out = big.resize(size, Image.LANCZOS)  # match the requested size from the model's fixed scale
            else:  # text mode, or AI unavailable
                out = sharpen(im.resize(size, Image.LANCZOS), 120 if mode == "text" else 60)
        k = out.width / im.width
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue(), k


def main():
    ap = argparse.ArgumentParser(description="Upscale images and save a borderless PDF or individual images")
    ap.add_argument("inputs", nargs="*", help="image files, image folders, or PDF files in page order")
    ap.add_argument("--pdf-input", choices=["auto", "extract", "render"], default="auto",
                    help="PDF pages: auto extracts single images at their original proportions and "
                         "renders composite pages; extract takes only the largest placed image; "
                         "render keeps the displayed layout. Output is image-only.")
    output_group = ap.add_mutually_exclusive_group()
    output_group.add_argument("-o", "--output", help="output PDF")
    output_group.add_argument("--output-dir", metavar="DIR", help="save individual images in this folder instead of a PDF; "
                             "keeps source stems, refuses to overwrite existing files")
    ap.add_argument("--image-format", choices=["auto", "png", "jpeg"], default="auto",
                    help="Image encoding: auto preserves existing PDF behavior (PNG for --output-dir); png losslessly "
                         "encodes final pixels; jpeg re-compresses every final image after "
                         "upscaling (default: auto)")
    ap.add_argument("--jpeg-quality", type=int, metavar="N",
                    help="JPEG quality 1-100 for --image-format jpeg (default: 85); "
                         "lower values reduce size and quality")
    ap.add_argument("--sharpness", type=int, default=0, metavar="N",
                    help="extra final sharpening amount 0-500 percent, after resizing and before "
                         "encoding; 0 disables it (default: 0)")
    ap.add_argument("--dpi", type=float, default=72.0,
                    help="DPI used to size pages (default 72 = 1px -> 1pt). 144 gives real size for Retina screenshots")
    ap.add_argument("--width", type=float,
                    help="make every page this wide (pt), height follows the image's aspect ratio. Overrides --dpi")
    ap.add_argument("--mode", choices=list(MODES),
                    help="how to upscale small images: " +
                         " / ".join(f"{k} = {v}" for k, v in MODES.items()))
    ap.add_argument("--upscale-to", type=int, metavar="PX",
                    help="upscale only images narrower than PX (default 1920 with --mode; "
                         "without --mode implies screenshot)")
    ap.add_argument("--scale", type=float, metavar="N",
                    help="upscale every image by N (e.g. 2). Overrides --upscale-to. "
                         "screenshot mode rounds N up to an integer. Without --mode implies screenshot")
    ap.add_argument("--model", help="super-resolution model for illust/photo/comic: a path, or a file name or "
                                    "part of one inside --model-dir (e.g. up4x, UltraSharp). "
                                    "Overrides comic auto-selection; illust/photo use models/defaults.json, "
                                    "then the built-in default for the mode")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR),
                    help="folder holding the models (default: models/ next to this script)")
    ap.add_argument("--list-models", action="store_true",
                    help="list the models in --model-dir with architecture, scale and defaults, then exit")
    ap.add_argument("--fsr-cli", metavar="PATH",
                    help="path to FidelityFX_CLI.exe for --mode fsr (default: PATH, then next to this script)")
    ap.add_argument("--fsr-sharpness", type=float, default=0.2, metavar="STOPS",
                    help="RCAS sharpness for --mode fsr in stops: 0 = sharpest, +1 halves it "
                         "(default 0.2). Negative skips RCAS")
    ap.add_argument("--tile", type=int, default=256,
                    help="tile size (px) for super-resolution. Lower it if out of memory, 0 disables tiling")
    ap.add_argument("--sort", choices=["name", "mtime"], default="name",
                    help="order of images inside a folder (default: natural name order)")
    ap.add_argument("--no-fit", action="store_true",
                    help="do not ask the viewer to open the PDF fitted to the window")
    args = ap.parse_args()
    model_dir = Path(args.model_dir).expanduser()

    if not 0 <= args.sharpness <= 500:
        ap.error("--sharpness must be between 0 and 500")
    if args.jpeg_quality is not None:
        if not 1 <= args.jpeg_quality <= 100:
            ap.error("--jpeg-quality must be between 1 and 100")
        if args.image_format != "jpeg":
            ap.error("--jpeg-quality requires --image-format jpeg")
    else:
        args.jpeg_quality = 85

    if args.list_models:
        list_models(model_dir)
        return
    if not args.inputs or not (args.output or args.output_dir):
        ap.error("inputs and either -o/--output or --output-dir are required")
    if args.output_dir and (args.width is not None or args.dpi != 72.0 or args.no_fit):
        ap.error("--width, --dpi and --no-fit are PDF options; use --upscale-to for image pixel width")
    if args.model and args.mode not in AI_MODES:
        ap.error("--model needs --mode illust, --mode photo or --mode comic")

    files = collect(args.inputs, args.sort)
    if not files:
        sys.exit("No images found")
    if args.output:
        output = Path(args.output).expanduser()
        if output.exists() and any(output.samefile(f) for f in files):
            ap.error("Refusing to overwrite an input file; choose another output path")
    with ExitStack() as stack:
        if any(f.suffix.lower() == ".pdf" for f in files):
            try:
                from pdf_input import expand_inputs
            except ImportError as e:
                ap.error(f"PDF input requires pip install -r requirements.txt ({e})")
            try:
                files = expand_inputs(files, args.pdf_input, stack)
            except ValueError as e:
                ap.error(str(e))
        process_files(args, files, model_dir, ap)


def process_files(args, files, model_dir, ap):
    targets = None
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser()
        try:
            targets = image_output_paths(files, output_dir, args.image_format)
        except ValueError as e:
            ap.error(str(e))

    if args.scale is not None:
        if args.scale <= 1:
            sys.exit("--scale must be greater than 1")
        if args.upscale_to:
            print("note: --scale is set, ignoring --upscale-to", file=sys.stderr)
        args.upscale_to = None
        if args.mode == "screenshot" and args.scale != int(args.scale):
            print(f"note: screenshot mode uses integer factors, using x{math.ceil(args.scale)}",
                  file=sys.stderr)
    if (args.upscale_to or args.scale) and not args.mode:
        args.mode = "screenshot"
    if args.mode and not args.upscale_to and args.scale is None:
        args.upscale_to = 1920
    sr = None
    fsr = None
    if args.mode == "fsr":
        from fsr_cli import find_cli, is_windows
        cli = find_cli(args.fsr_cli, Path(__file__).resolve().parent)
        if cli is None:
            print("note: FidelityFX_CLI.exe not found (see --fsr-cli), using --mode edge instead",
                  file=sys.stderr)
        elif not is_windows() and not args.fsr_cli:
            print("note: --mode fsr needs Windows, using --mode edge instead", file=sys.stderr)
        else:
            fsr = (cli, args.fsr_sharpness)
            print(f"FidelityFX CLI: {cli}")
    if args.mode in AI_MODES:
        if args.mode == "comic" and not args.model:
            sr = ComicSR(model_dir, args.tile, target=args.upscale_to, scale=args.scale)
        else:
            model = (resolve_model(args.model, model_dir) if args.model
                     else default_model(args.mode, model_dir))
            sr = SR(model, args.tile)
        print(f"note: {args.mode} mode lets the AI invent detail. "
              "Do not use it where the exact content matters.")

    if targets is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    elif args.width:
        layout = img2pdf.get_layout_fun(pagesize=(args.width, None))
    else:
        layout = img2pdf.get_fixed_dpi_layout_fun((args.dpi, args.dpi))
    pages = []
    factors = []  # upscale factor per page (page size is based on the original pixel size)
    for index, f in enumerate(files):
        try:
            data = f.read_bytes()
        except (OSError, ValueError) as e:
            ap.error(str(e))
        factor = 1
        if args.mode:
            r = upscale(io.BytesIO(data), args.mode, sr, target=args.upscale_to, scale=args.scale, fsr=fsr)
            if r:
                data, factor = r
                print(f"  x{factor:.2f} ({args.mode}): {f.name}")
        if args.sharpness:
            data = sharpen_final(data, args.sharpness)
        if args.image_format == "png" or (targets is not None and args.image_format == "auto"):
            data = encode_png(data)
        elif args.image_format == "jpeg":
            data = encode_jpeg(data, args.jpeg_quality)
        if targets is not None:
            with targets[index].open("xb") as output:
                output.write(data)
            print(f"  -> {targets[index]}")
            continue
        try:
            # Try each image on its own and convert only the ones img2pdf rejects
            img2pdf.convert(data, layout_fun=layout, rotation=img2pdf.Rotation.ifvalid)
            pages.append(data)
        except Exception:
            if args.image_format != "auto":
                raise  # Do not silently change explicit encoding or discard PNG transparency.
            pages.append(flatten(data))
        factors.append(factor)

    if targets is not None:
        print(f"{len(targets)} images -> {output_dir}")
        return

    if not args.width and any(x > 1 for x in factors):
        # img2pdf calls layout_fun once per image, in order, so undo each page's factor in that order
        it = iter(factors)
        base = layout

        def layout(w, h, ndpi):
            k = next(it)
            return base(w / k, h / k, ndpi)

    viewer = {} if args.no_fit else {"viewer_magnification": img2pdf.Magnification.fit}
    pdf = img2pdf.convert(pages, layout_fun=layout, rotation=img2pdf.Rotation.ifvalid, **viewer)
    Path(args.output).expanduser().write_bytes(pdf)
    print(f"{len(pages)} pages -> {args.output}")
    for f in files:
        print(f"  {f}")


if __name__ == "__main__":
    main()
