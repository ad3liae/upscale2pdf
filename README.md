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

## Smaller PDFs with JPEG compression

Upscaling increases pixel count (2x in width/height means 4x as many pixels; 4x means 16x).
By default, upscaled images are stored losslessly, so the PDF can be much larger than the original
JPEG files. Use `--image-format jpeg` to re-compress each final image after all upscaling and resizing.

| Option | Default | Description |
|---|---|---|
| `--image-format auto\|jpeg` | `auto` | `auto` keeps the existing output behavior: untouched JPEG inputs are embedded as-is and upscaled images use lossless PNG. `jpeg` re-encodes every page image, including images that did not need upscaling |
| `--jpeg-quality N` | `85` in JPEG mode | JPEG quality from 1 to 100. Requires `--image-format jpeg`. Lower values reduce quality and usually reduce file size; 100 is still lossy |

```powershell
# Hybrid comic upscaling, then JPEG compression of the final images
.\.venv\Scripts\python.exe upscale2pdf.py -o comic-small.pdf .\imgs --mode comic --scale 2 --image-format jpeg --jpeg-quality 85

# Re-compress source images into a PDF without upscaling
.\.venv\Scripts\python.exe upscale2pdf.py -o compact.pdf .\imgs --image-format jpeg --jpeg-quality 80
```

This works with every upscaling mode. Image dimensions, PDF page size and order are preserved;
source files are never overwritten. Transparent pixels are composited on white because JPEG does
not support alpha. Grayscale images stay grayscale; RGB images use full chroma resolution (4:4:4)
to reduce color bleeding around lines and text. JPEG can introduce artifacts around text and
halftones, and actual size savings depend on the images. Omitting `--image-format jpeg` retains
the previous output behavior. Input is still image files/folders, not an existing PDF.

## Page size

These only decide the page size. The pixels of the embedded image do not change.

| Option | Default | Description |
|---|---|---|
| `--dpi N` | `72` | Pixels per inch used to size pages. 72 means 1px = 1pt. A higher value makes pages smaller (smaller at 100% zoom) |
| `--width N` | off | Make every page N pt wide; height follows the image's aspect ratio. Overrides `--dpi`. Large and small images then show at the same width when scrolling |

## Upscaling

By default only images narrower than `--upscale-to` are upscaled; with `--scale N` every image is upscaled by N. Source files are never modified. Page size is still based on the original pixel size (works together with `--width`).

| Option | Default | Description |
|---|---|---|
| `--mode M` | off (no upscaling) | Upscaling method, see below |
| `--upscale-to PX` | `1920` with `--mode` | Upscale images narrower than PX to PX wide. Without `--mode` it implies `screenshot`. 1920 for a 1080p projector, 3840 for 4K |
| `--scale N` | off | Upscale every image by N (e.g. `2`), regardless of its width. Overrides `--upscale-to`. `screenshot` rounds N up to an integer. Without `--mode` it implies `screenshot` |

| `--mode` | Good for | Method | Content |
|---|---|---|---|
| `screenshot` | Screenshots, tables/charts exported from software | Nearest-neighbor, integer factor (pixels duplicated) | Unchanged |
| `text` | Scanned or photographed documents, tables, charts | Lanczos + mild sharpening | Practically unchanged |
| `edge` | Illustrations, line art, diagrams, logos | Edge-adaptive interpolation (FSR1-like EASU + RCAS), no AI | Only interpolated, nothing invented |
| `fsr` | Same as `edge`, Windows only | The official AMD FSR 1 (EASU + RCAS) via `FidelityFX_CLI.exe` on the GPU | Only interpolated, nothing invented |
| `illust` | Illustrations, clip art | AI super-resolution (Real-CUGAN; falls back to the Real-ESRGAN anime model) | AI invents detail |
| `photo` | Photos | AI super-resolution (Real-ESRGAN general model) | AI invents detail |
| `comic` | Manga folders with monochrome and color pages | Automatically selects MangaJaNai or IllustrationJaNai per page | AI invents detail |
| `textai` | Screenshots, UI, small text (smooth jaggies, crisp glyphs) | AI super-resolution, a small 2x model you train yourself (see below) | AI invents detail |

Do not use `illust` / `photo` / `comic` / `textai` where the exact content matters (e.g. evidence screenshots): the model can reshape small text and lines.

## Edge-adaptive upscaling (`edge`)

A non-AI alternative to `illust`. It follows the idea of AMD FidelityFX Super Resolution 1.0
(EASU + RCAS), re-implemented in numpy (`edge_upscale.py`):

- For each output pixel it estimates the local edge direction from the neighbouring pixels and
  interpolates with a kernel stretched along the edge and squeezed across it. Diagonal lines and
  curves come out smooth instead of stair-stepped, and stay sharp.
- Results are clamped to the range of the nearest source pixels, then sharpened without halos.
- Large factors are done in 2x steps.

It only interpolates existing pixels, so nothing is invented, and the result is deterministic.
It works best on illustrations, line art, diagrams and logos. For small text in screenshots,
`screenshot` usually reads better: `edge` can slightly distort tiny glyphs.

Setup: only numpy (in `requirements.txt`), no GPU or model files.

```
pip install -r requirements.txt
python3 upscale2pdf.py -o out.pdf ./imgs/ --mode edge              # small images up to 1920px wide
python3 upscale2pdf.py -o out.pdf ./imgs/ --mode edge --scale 2    # every image x2
```

Speed: roughly 4 seconds for a 360x200 image to 1920px on a laptop CPU.

## Official AMD FSR 1 on Windows (`fsr`)

`--mode fsr` runs AMD's own command-line tool,
[FidelityFX CLI](https://github.com/GPUOpen-Effects/FidelityFX-CLI) (MIT), with `subprocess`. It applies
the official FSR 1 shaders on the GPU through Direct3D 11, so it is the reference version of what
`edge` approximates in numpy. For each image that needs upscaling it runs:

```
FidelityFX_CLI.exe -Mode EASU -Scale <W> <H> in.png up.png
FidelityFX_CLI.exe -Mode RCAS -Sharpness <stops> up.png out.png
```

Setup (Windows only):

1. Download the latest release (v1.0.3 at the time of writing) from
   https://github.com/GPUOpen-Effects/FidelityFX-CLI/releases and unzip it.
2. Put `FidelityFX_CLI.exe` next to `upscale2pdf.py` (or in `tools/` next to it, or anywhere on `PATH`),
   or pass its location with `--fsr-cli`.

```
python upscale2pdf.py -o out.pdf .\imgs\ --mode fsr
python upscale2pdf.py -o out.pdf .\imgs\ --mode fsr --scale 2 --fsr-sharpness 0.5
python upscale2pdf.py -o out.pdf .\imgs\ --mode fsr --fsr-cli C:\tools\FidelityFX_CLI.exe
```

| Option | Default | Description |
|---|---|---|
| `--fsr-cli PATH` | `PATH`, then next to the script | Location of `FidelityFX_CLI.exe` |
| `--fsr-sharpness STOPS` | `0.2` | RCAS sharpness in stops: `0` is the sharpest, each `+1` halves the sharpening. Negative skips RCAS |

- Alpha channels are upscaled separately with Lanczos (the CLI gets RGB only).
- If the exe is not found, the OS is not Windows, or a run fails (e.g. no Direct3D 11 device),
  it prints a note and uses `edge` instead, so the PDF is still produced.

## AI super-resolution (`illust` / `photo` / `comic` / `textai`)

Runs on [spandrel](https://github.com/chaiNNer-org/spandrel) (PyTorch). A 2x model is run again on its own output (up to 3 passes, not in `comic`) while the image is still narrower than the target. Uses the GPU via MPS on Apple Silicon or CUDA on NVIDIA, otherwise the CPU (slow). If spandrel or an explicitly selected/default model is missing, it warns and falls back to Lanczos + sharpening. Automatic `comic` selection requires the appropriate model family to be installed, as described below.

| Option | Default | Description |
|---|---|---|
| `--model NAME` | Automatic per-page selection for `comic`; `defaults.json`, then the built-in default for `illust`/`photo` | Model to use: a path, or a file name or part of one inside `--model-dir` (e.g. `up4x`, `UltraSharp`). Overrides automatic selection. `.pth` / `.safetensors`. Only use models from trusted sources: loading a `.pth` can execute code |
| `--model-dir DIR` | `models/` next to the script | Where the default models are looked up; the first file found is used. illust: `up2x-latest-conservative.pth`, then `RealESRGAN_x4plus_anime_6B.pth`. photo: `RealESRGAN_x4plus.pth` |
| `--list-models` | | List the models in `--model-dir` with architecture, scale and which mode uses each by default, then exit |
| `--tile N` | `256` | Process the image in NxN px tiles. Lower it (e.g. 128) if out of memory, 0 disables tiling |

### Using several models

Put as many models as you like into `models/` and pick one per run:

```
python3 upscale2pdf.py --list-models
python3 upscale2pdf.py -o out.pdf ./imgs/ --mode illust --model up4x
python3 upscale2pdf.py -o out.pdf ./imgs/ --mode photo --model UltraSharp
```

```
Models in models:
  4x-UltraSharp.pth                        ESRGAN, x4
  RealESRGAN_x4plus.pth                    ESRGAN, x4  [default: photo]
  up2x-latest-conservative.pth             RealCUGAN, x2  [default: illust]
  up4x-latest-conservative.pth             RealCUGAN, x4
```

To change the default model for `illust` or `photo`, create `models/defaults.json` (names are matched like `--model`):

```
{"illust": "up4x-latest-conservative", "photo": "4x-UltraSharp"}
```

### Hybrid comic mode

`--mode comic` selects a model for each page using the official
[MangaJaNai and IllustrationJaNai V1 models](https://github.com/the-database/MangaJaNai/releases/tag/1.0.0):

- Monochrome pages use MangaJaNai, choosing the installed variant closest to the original image
  height (1200, 1300, 1400, 1500, 1600, 1920 or 2048px).
- Color pages use IllustrationJaNai ESRGAN. A page is classified as color when at least 0.1% of a
  thumbnail's pixels have an RGB channel difference greater than 12/255. Transparent areas are
  composited on white for detection. This tolerates small compression artifacts; very faint or tiny
  colored areas may be classified as monochrome.
- Requested factors up to 2x use a native 2x model; larger factors use a native 4x model. Lanczos
  then matches the requested size. Only one model is retained at a time to limit GPU memory use.
- `--model` overrides automatic selection for the whole run. `models/defaults.json` applies only
  to `illust` and `photo`. Missing models for an automatic selection stop with a setup message.

Setup: install the AI dependencies above, then download `MangaJaNai_V1_ModelsOnly.zip` and
`IllustrationJaNai_V1_ModelsOnly.zip` from the author's release linked above. Extract their `.pth`
files directly into `models/`. For automatic selection, install all 14 MangaJaNai ESRGAN models
and the 2x/4x IllustrationJaNai ESRGAN models. The IllustrationJaNai DAT2 model is optional and
is not selected automatically.

```powershell
# Mixed monochrome/color folder, every page x2 (PowerShell, project virtual environment)
.\.venv\Scripts\python.exe upscale2pdf.py -o comic.pdf .\imgs --mode comic --scale 2

# Use native 4x models, selected separately for each page
.\.venv\Scripts\python.exe upscale2pdf.py -o comic4x.pdf .\imgs --mode comic --scale 4

# Explicitly select a model instead of automatic color/height detection
.\.venv\Scripts\python.exe upscale2pdf.py -o out.pdf .\imgs --mode comic --scale 2 --model 2x_MangaJaNai_1200p
```

Without `--scale`, the usual `--upscale-to` behavior applies (default width: 1920px); pages already
at least that wide are left as-is. Selection uses the source height after EXIF orientation, not the
requested output height. MangaJaNai is intended for monochrome digital manga; color covers and
pages should use IllustrationJaNai. See the [author's README](https://github.com/the-database/MangaJaNai)
for model guidance and the model distribution's own terms.

### Setup by platform

Install PyTorch for your platform first, then spandrel, then download the models into `models/`.
After setup, the first AI run prints the device in use, e.g. `model: RealESRGAN_x4plus.pth (x4, cuda)`.
If it says `cpu` on a machine with a GPU, the CPU-only PyTorch was installed.

#### macOS (Apple Silicon)

The default PyTorch build supports the GPU through MPS.

```
pip install spandrel
mkdir -p models && cd models
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
```

Intel Macs run on the CPU.

#### Windows (PowerShell, NVIDIA GPU)

On Windows, `pip install torch` installs a CPU-only build. Install the CUDA build first.
Pick the CUDA version for your driver with the selector at https://pytorch.org/get-started/locally/
(`cu128` below is an example).

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install spandrel
mkdir models; cd models
curl.exe -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
curl.exe -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
```

Use `curl.exe`, not `curl` (an alias for `Invoke-WebRequest` in Windows PowerShell).
If `pip install -r requirements.txt` fails with a `cp932` (or other locale) decode error on a non-ASCII file,
run `setx PYTHONUTF8 1` once and open a new terminal.

#### Windows without an NVIDIA GPU

`pip install spandrel` and run on the CPU (tens of seconds to minutes per image). AMD/Intel GPUs
(DirectML) are not supported yet.

#### Linux / WSL2 (NVIDIA GPU)

On Linux the default PyTorch wheel already includes CUDA. On WSL2, install only the NVIDIA driver on
the Windows side; do not install a Linux NVIDIA driver inside WSL. Check with `nvidia-smi` in WSL.

```
pip install spandrel
mkdir -p models && cd models
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
```

#### Real-CUGAN for `illust` (all platforms)

`illust` prefers [Real-CUGAN](https://github.com/bilibili/ailab/tree/main/Real-CUGAN) (sharper line art, native 2x model).
Its weights are not on GitHub releases: download them from the links in the official README and put
`up2x-latest-conservative.pth` into `models/`. Use the official links only (a `.pth` can execute code
when loaded). If the file is missing, `illust` uses `RealESRGAN_x4plus_anime_6B.pth` instead.
Other Real-CUGAN weights (e.g. `up4x-latest-conservative.pth`, `up2x-latest-no-denoise.pth`) work with `--model`.

## Train a 2x text model (`textai`)

Public models are trained on photos, anime or scanned books, so none really targets screenshots and UI.
`training/` builds one: a small 2x network (Real-ESRGAN "Compact", about 0.26M parameters) trained on
synthetic screenshots, so it learns to smooth jaggies and keep glyphs crisp at 2x.

1. Generate pairs. Text in many fonts and sizes (HTTP, code, prose, random strings, optional Japanese),
   UI boxes, grids, diagonal lines and circles, on light/dark/colored themes. The low-res input is made
   antialiased, aliased (jaggies) or slightly blurred, sometimes JPEG-compressed. Fonts come from the OS
   font folders (or `--fonts DIR`); more fonts give a more general model.

   ```
   cd training
   python gen_data.py --out data --count 4000 --jp
   ```

2. Train. Uses CUDA, then Apple MPS, then the CPU. Install PyTorch and spandrel as in
   [Setup by platform](#setup-by-platform) first.

   ```
   python train.py --data data --out runs/text2x
   ```

   It prints validation PSNR against bicubic and nearest-neighbor every 2000 steps and saves the best
   model to `runs/text2x/2x-text-compact.safetensors`. Interrupt it at any time; running the same command
   again resumes from `runs/text2x/last.pt`. The first 30% of steps use an MSE loss (L1 alone tends to
   stall at nearest-neighbor), the rest L1 plus an edge loss for crisp strokes.

3. Use it. Copy the file into `models/`:

   ```
   cp runs/text2x/2x-text-compact.safetensors ../models/
   cd ..
   python3 upscale2pdf.py -o out.pdf ./imgs/ --mode textai --scale 2
   ```

| Option (`train.py`) | Default | Description |
|---|---|---|
| `--steps N` | `60000` | Training steps. Roughly minutes on an NVIDIA GPU, hours on a CPU |
| `--batch N` / `--patch PX` | `16` / `64` | Batch size and low-res crop size. Lower them if out of memory |
| `--feat N` / `--conv N` | `48` / `12` | Network width and depth. Bigger is slower but can be sharper |
| `--name NAME` | `2x-text-compact` | File name of the exported model |
| `--device` | `auto` | `cuda`, `mps` or `cpu` |

Like the other AI modes, `textai` can reshape tiny glyphs. Keep `screenshot` for evidence.

## Examples

```
# Folder in capture order, borderless
python3 upscale2pdf.py -o out.pdf ./imgs/ --sort mtime

# For projection: crisp small screenshots, same width on every page
python3 upscale2pdf.py -o slides.pdf ./imgs/ --mode screenshot --width 1000

# Upscale illustrations without AI (smooth edges, nothing invented)
python3 upscale2pdf.py -o illust.pdf ./imgs/ --mode edge

# Upscale illustrations with AI
python3 upscale2pdf.py -o illust.pdf ./imgs/ --mode illust

# Small screenshots x2 with your own text model
python3 upscale2pdf.py -o shots.pdf ./imgs/ --mode textai --scale 2

# Upscale every photo x2 with AI
python3 upscale2pdf.py -o photos.pdf ./imgs/ --mode photo --scale 2
```

## License

MIT ([LICENSE](LICENSE)). The Real-ESRGAN, Real-CUGAN, MangaJaNai and IllustrationJaNai models are not included in the repository and are covered by their own licenses.
