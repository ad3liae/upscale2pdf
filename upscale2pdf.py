#!/usr/bin/env python3
"""upscale2pdf: combine images into a borderless, one-image-per-page PDF.
Small images can be upscaled so they stay crisp on high-res screens and projectors.

- No margins. Each page has the same aspect ratio and size as its image.
- JPEGs are embedded as-is (no re-encoding, no quality loss). PNGs are lossless.
- By default 1 pixel = 1 pt (72 dpi). Change with --dpi.
- By default the PDF asks the viewer to open with the whole page fitted (--no-fit to disable).
- Transparent images are flattened onto white only if img2pdf cannot embed them directly.

Usage:
  python3 upscale2pdf.py -o out.pdf a.png b.jpg c.png
  python3 upscale2pdf.py -o out.pdf ./imgs/                      # images in a folder, natural name order
  python3 upscale2pdf.py -o out.pdf ./imgs/ --sort mtime
  python3 upscale2pdf.py -o out.pdf ./imgs/ --width 1000         # same page width for every page
  python3 upscale2pdf.py -o out.pdf ./imgs/ --mode screenshot    # upscale small images to >= 1920px

Upscale modes (--mode): only images narrower than --upscale-to (default 1920px) are upscaled.
  screenshot  Nearest-neighbor, integer factor. Pixels are only duplicated. For screenshots.
  text        Lanczos + mild sharpening. For scanned or photographed documents, tables, charts.
  illust      AI super-resolution (anime/illustration model). For illustrations.
  photo       AI super-resolution (general model). For photos.
  * illust/photo let the AI invent detail. Do not use them where the exact content matters.
  * illust/photo need spandrel (+PyTorch) and a model file; otherwise Lanczos is used instead.
      pip install spandrel        (uses the GPU via MPS on Apple Silicon, CUDA on NVIDIA)
    Default models in models/ (from https://github.com/xinntao/Real-ESRGAN/releases):
      RealESRGAN_x4plus_anime_6B.pth  (illust)
      RealESRGAN_x4plus.pth           (photo)
    Use --model for another model (.pth / .safetensors). Only use models from trusted sources.

Requires: pip install img2pdf   (installs Pillow too)
"""
import argparse
import io
import logging
import re
import sys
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
    "illust": "AI super-resolution (anime/illustration model); invents detail",
    "photo": "AI super-resolution (general model); invents detail",
}
AI_MODELS = {"illust": "RealESRGAN_x4plus_anime_6B.pth", "photo": "RealESRGAN_x4plus.pth"}
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models"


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


def sharpen(im, percent):
    f = ImageFilter.UnsharpMask(radius=1.2, percent=percent, threshold=2)
    if im.mode in ("RGBA", "LA"):
        a = im.getchannel("A")
        im = im.convert("RGB" if im.mode == "RGBA" else "L").filter(f)
        im.putalpha(a)
        return im
    return im.filter(f)


def upscale(path: Path, target: int, mode: str, sr):
    """If narrower than target, return (PNG bytes upscaled with mode, factor). Otherwise None."""
    im = ImageOps.exif_transpose(Image.open(path))
    if im.width >= target:
        return None
    if im.mode not in ("RGB", "RGBA", "L", "LA"):
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")

    if mode == "screenshot":
        k = -(-target // im.width)  # integer factor, rounded up
        out = im.resize((im.width * k, im.height * k), Image.NEAREST)
    else:
        k = target / im.width
        size = (target, round(im.height * k))
        big = sr.run(im) if (mode in AI_MODELS and sr is not None) else None
        if big is not None:
            out = big.resize(size, Image.LANCZOS)  # match the target from the model's fixed scale
        else:  # text mode, or AI unavailable
            out = sharpen(im.resize(size, Image.LANCZOS), 120 if mode == "text" else 60)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue(), k


def main():
    ap = argparse.ArgumentParser(description="Combine images into a borderless, one-image-per-page PDF")
    ap.add_argument("inputs", nargs="+", help="image files or folders")
    ap.add_argument("-o", "--output", required=True, help="output PDF")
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
    ap.add_argument("--model", help="super-resolution model for illust/photo (.pth/.safetensors). "
                                    "Defaults to the model for the mode")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR),
                    help="folder holding the default models (default: models/ next to this script)")
    ap.add_argument("--tile", type=int, default=256,
                    help="tile size (px) for super-resolution. Lower it if out of memory, 0 disables tiling")
    ap.add_argument("--sort", choices=["name", "mtime"], default="name",
                    help="order of images inside a folder (default: natural name order)")
    ap.add_argument("--no-fit", action="store_true",
                    help="do not ask the viewer to open the PDF fitted to the window")
    args = ap.parse_args()

    files = collect(args.inputs, args.sort)
    if not files:
        sys.exit("No images found")

    if args.upscale_to and not args.mode:
        args.mode = "screenshot"
    if args.mode and not args.upscale_to:
        args.upscale_to = 1920
    sr = None
    if args.mode in AI_MODELS:
        model = (Path(args.model).expanduser() if args.model
                 else Path(args.model_dir).expanduser() / AI_MODELS[args.mode])
        sr = SR(model, args.tile)
        print(f"note: {args.mode} mode lets the AI invent detail. "
              "Do not use it where the exact content matters.")

    if args.width:
        layout = img2pdf.get_layout_fun(pagesize=(args.width, None))
    else:
        layout = img2pdf.get_fixed_dpi_layout_fun((args.dpi, args.dpi))
    pages = []
    factors = []  # upscale factor per page (page size is based on the original pixel size)
    for f in files:
        data = f.read_bytes()
        factor = 1
        if args.upscale_to:
            r = upscale(f, args.upscale_to, args.mode, sr)
            if r:
                data, factor = r
                print(f"  x{factor:.2f} ({args.mode}): {f.name}")
        try:
            # Try each image on its own and convert only the ones img2pdf rejects
            img2pdf.convert(data, layout_fun=layout, rotation=img2pdf.Rotation.ifvalid)
            pages.append(data)
        except Exception:
            pages.append(flatten(data))
        factors.append(factor)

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
