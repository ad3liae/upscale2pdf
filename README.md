# upscale2pdf

Combine images (PNG/JPEG/GIF/BMP/TIFF/WebP) into a borderless, one-image-per-page PDF. Small images can be upscaled so they stay crisp on high-res screens and projectors. Built on [img2pdf](https://gitlab.mister-muffin.de/josch/img2pdf).

```
python3 upscale2pdf.py -o out.pdf [inputs...] [options]
```

## Install

```
pip install -r requirements.txt
```

## Basics

| Option | Default | Description |
|---|---|---|
| inputs (positional) | required | Image files or folders. Several can be given; they appear in the order given. Images inside a folder follow `--sort`. Hidden files are skipped |
| `-o`, `--output` | required | Output PDF path |
| `--sort name\|mtime` | `name` | Order inside a folder. `name` is natural order (img2 < img10), `mtime` is modification time (capture order) |
| `--no-fit` | off | Do not ask the viewer to open the PDF fitted to the window. By default the request is added (Acrobat honors it; macOS Preview may ignore it) |

## Page size

These only decide the page size. The pixels of the embedded image do not change.

| Option | Default | Description |
|---|---|---|
| `--dpi N` | `72` | Pixels per inch used to size pages. 72 means 1px = 1pt. A higher value makes pages smaller (smaller at 100% zoom) |
| `--width N` | off | Make every page N pt wide; height follows the image's aspect ratio. Overrides `--dpi`. Large and small images then show at the same width when scrolling |

## Upscaling

Only images narrower than `--upscale-to` are upscaled. Source files are never modified. Page size is still based on the original pixel size (works together with `--width`).

| Option | Default | Description |
|---|---|---|
| `--mode M` | off (no upscaling) | Upscaling method, see below |
| `--upscale-to PX` | `1920` with `--mode` | Upscale images narrower than PX to PX wide. Without `--mode` it implies `screenshot`. 1920 for a 1080p projector, 3840 for 4K |

| `--mode` | Good for | Method | Content |
|---|---|---|---|
| `screenshot` | Screenshots, tables/charts exported from software | Nearest-neighbor, integer factor (pixels duplicated) | Unchanged |
| `text` | Scanned or photographed documents, tables, charts | Lanczos + mild sharpening | Practically unchanged |
| `illust` | Illustrations, clip art | AI super-resolution (Real-ESRGAN anime/illustration model) | AI invents detail |
| `photo` | Photos | AI super-resolution (Real-ESRGAN general model) | AI invents detail |

Do not use `illust` / `photo` where the exact content matters (e.g. evidence screenshots): the model can reshape small text and lines.

## AI super-resolution (`illust` / `photo`)

Runs on [spandrel](https://github.com/chaiNNer-org/spandrel) (PyTorch). Uses the GPU via MPS on Apple Silicon or CUDA on NVIDIA, otherwise the CPU (slow). If spandrel or the model is missing, it warns and falls back to Lanczos + sharpening.

| Option | Default | Description |
|---|---|---|
| `--model PATH` | default model for the mode | Model file (`.pth` / `.safetensors`). Only use models from trusted sources: loading a `.pth` can execute code |
| `--model-dir DIR` | `models/` next to the script | Where the default models are looked up. illust: `RealESRGAN_x4plus_anime_6B.pth`, photo: `RealESRGAN_x4plus.pth` |
| `--tile N` | `256` | Process the image in NxN px tiles. Lower it (e.g. 128) if out of memory, 0 disables tiling |

Setup:

```
pip install spandrel
mkdir -p models && cd models
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
```

## Examples

```
# Folder in capture order, borderless
python3 upscale2pdf.py -o out.pdf ./imgs/ --sort mtime

# For projection: crisp small screenshots, same width on every page
python3 upscale2pdf.py -o slides.pdf ./imgs/ --mode screenshot --width 1000

# Upscale illustrations with AI
python3 upscale2pdf.py -o illust.pdf ./imgs/ --mode illust
```

## License

MIT ([LICENSE](LICENSE)). The Real-ESRGAN models are not included and are covered by their own licenses.
