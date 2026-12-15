# upscale2pdf

Combine images (PNG/JPEG/GIF/BMP/TIFF/WebP) or rebuild image-based PDFs into a borderless, one-image-per-page PDF. Small images can be upscaled so they stay crisp on high-res screens and projectors. Built on [img2pdf](https://gitlab.mister-muffin.de/josch/img2pdf).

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
| inputs (positional) | required | Images, folders of images, or explicit PDF files. Inputs appear in the order given. Images inside a folder follow `--sort`. Hidden files and PDFs in folders are skipped |
| `-o`, `--output` | one output option required | Output PDF path; mutually exclusive with `--output-dir` |
| `--output-dir DIR` | off | Save individual images instead of a PDF. Keep input filename stems; PNG by default, or JPEG with `--image-format jpeg`. Existing files and duplicate output names are rejected |
| `--sort name\|mtime` | `name` | Order inside a folder. `name` is natural order (img2 < img10), `mtime` is modification time (capture order) |
| `--no-fit` | off | Do not ask the viewer to open the PDF fitted to the window. By default the request is added (Acrobat honors it; macOS Preview may ignore it) |

## Rebuild an image-based PDF

Pass a PDF directly to recover the proportions of its embedded images. For example, a
1650×1903 cover stretched to fill a 612×792 pt page becomes 612×705.84 pt with the first command.
The second command exports the pages as numbered PNG files.

```powershell
.\.venv\Scripts\python.exe upscale2pdf.py book.pdf -o rebuilt.pdf --width 612
.\.venv\Scripts\python.exe upscale2pdf.py book.pdf --output-dir .\pages
```

Each PDF page produces one output page or file (`book-0001.png`, `book-0002.png`, …).
The PDF page order is preserved, including repeated pages. Use `--width` to give all pages
the same display width without resampling the images. Without it, page size follows the
recovered pixels and `--dpi`. Upscaling, sharpening and encoding options work as for images.

| `--pdf-input` | Behavior |
|---|---|
| `auto` (default) | Extract the image on single-image pages, honoring rotation and flips. Render pages with multiple images, visible text or other artwork, blank pages, or unsupported images, and report each fallback. |
| `extract` | Use only the image drawn over the largest area on each page. Discard other artwork and text. Stop with the page number if an image cannot be extracted. |
| `render` | Rasterize every page as displayed, retaining margins and any stretching. |

Extraction uses the full stored image, ignoring PDF margins and clipping. It cannot correct
distortion already present in the pixels. Ordinary unmodified JPEGs are copied without
recompression to PDF output in the default encoding. Rendering uses 144 dpi, capped at
4096 px on the long side. The result is image-only: bookmarks, interactive links, searchable
text and other PDF features are not transferred. Use a different path for the output.

## Output individual images

Use `--output-dir` instead of `-o` to save the upscaled images themselves. For photos smaller than
1920px wide, this makes every output exactly 1920px wide while preserving its aspect ratio:

```powershell
.\.venv\Scripts\python.exe upscale2pdf.py .\imgs --output-dir .\upscaled --mode photo --upscale-to 1920 --image-format jpeg --jpeg-quality 90
```

`--image-format png` saves lossless PNGs; `auto` also uses PNG in image-folder mode. JPEG output
uses `.jpg` regardless of the input extension. Files are written one at a time without creating
a PDF. Source files are never overwritten. Choose a new output directory for another run.

`--upscale-to` only enlarges smaller images: images already at least that wide are not resized.
`--scale` multiplies each image's own dimensions, so it does not equalize widths of different-sized
inputs. `--width` sets the PDF page width in points and is not an image resizing option; it is
rejected with `--output-dir`, along with non-default `--dpi` and `--no-fit`.

## Final sharpening

`--sharpness N` adds sharpening after super-resolution and resizing, before PNG/JPEG encoding.
It works with image-folder and PDF output, including images that did not need upscaling.
The range is 0-500 percent: `0` (default) adds nothing, `50` is a light starting point, and larger
values strengthen edge contrast. The filter is unsharp masking with radius 1.2px and threshold 2.
Image dimensions and alpha are preserved; this finishing filter supports 8-bit images.

```powershell
.\.venv\Scripts\python.exe upscale2pdf.py .\imgs --output-dir .\upscaled-sharp --mode photo --upscale-to 1920 --sharpness 50 --image-format png
```

This is additional sharpening on top of the chosen mode/model's result. It can emphasize noise
and halos at high settings; `0` preserves the previous behavior, including each mode's built-in
sharpening. PNG saves the sharpened pixels losslessly, but sharpening itself changes the pixels.

## Image encoding (auto, PNG or JPEG)

Upscaling increases pixel count (2x in width/height means 4x as many pixels; 4x means 16x).
By default, upscaled images are stored losslessly, so the PDF can be much larger than the original
JPEG files. Use `--image-format jpeg` to re-compress each final image after all upscaling and resizing.

| Option | Default | Description |
|---|---|---|
| `--image-format auto\|png\|jpeg` | `auto` | For PDF output, `auto` embeds untouched JPEG inputs as-is and uses lossless PNG for upscaled images. With `--output-dir`, `auto` saves PNGs. `png` losslessly encodes every final image, including decoded JPEG inputs. `jpeg` re-compresses every final image with quality loss |
| `--jpeg-quality N` | `85` in JPEG mode | JPEG quality from 1 to 100. Requires `--image-format jpeg`. Lower values reduce quality and usually reduce file size; 100 is still lossy |

```powershell
# Hybrid comic upscaling, with lossless final image encoding
.\.venv\Scripts\python.exe upscale2pdf.py -o comic-lossless.pdf .\imgs --mode comic --scale 2 --image-format png

# Hybrid comic upscaling, then JPEG compression of the final images
.\.venv\Scripts\python.exe upscale2pdf.py -o comic-small.pdf .\imgs --mode comic --scale 2 --image-format jpeg --jpeg-quality 85

# Re-compress source images into a PDF without upscaling
.\.venv\Scripts\python.exe upscale2pdf.py -o compact.pdf .\imgs --image-format jpeg --jpeg-quality 80
```

These options work with every upscaling mode. Image dimensions, PDF page size and order are preserved;
source files are never overwritten. In JPEG mode, transparent pixels are composited on white because JPEG does
not support alpha. Grayscale images stay grayscale; RGB images use full chroma resolution (4:4:4)
to reduce color bleeding around lines and text. JPEG can introduce artifacts around text and
halftones, and actual size savings depend on the images. The default `auto` retains the previous
output behavior.

PNG mode adds no lossy compression to the final pixels and preserves transparency where supported
by the PDF encoder. "Lossless" refers to final pixel encoding, not to AI upscaling or resizing, which
change the image. Converting a JPEG to PNG does not restore detail already lost in the JPEG and
usually increases size. Upscaled images already use PNG in `auto`, so explicit `png` does not make
those PDFs smaller. The PDF contains losslessly compressed image streams, not attached `.png` files.

PNG mode preserves RGB, grayscale, palette and alpha images, and 16-bit grayscale inputs. Existing
PNG data is reused when no orientation change is needed, preserving its bit depth. Pixel formats
that cannot be converted losslessly through this encoder (such as CMYK or high-bit-depth color TIFF)
are rejected rather than silently reduced; use `auto` for those inputs. This is not an archival
round-trip of all source metadata or all source formats. `--jpeg-quality` is only valid in JPEG mode.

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

`--mode fsr` (AMD FidelityFX CLI on Windows) was removed. It is still accepted and runs as `edge`
with a note; `--fsr-cli` and `--fsr-sharpness` are ignored.

## AI super-resolution (`illust` / `photo` / `comic` / `textai`)

Runs on [spandrel](https://github.com/chaiNNer-org/spandrel) (PyTorch). A 2x model is run again on its own output (up to 3 passes, not in `comic`) while the image is still narrower than the target. Uses the GPU via MPS on Apple Silicon or CUDA on NVIDIA, otherwise the CPU (slow). If spandrel or an explicitly selected/default model is missing, it warns and falls back to Lanczos + sharpening. Automatic `comic` selection requires the appropriate model family to be installed, as described below.

| Option | Default | Description |
|---|---|---|
| `--model NAME` | Automatic per-page selection for `comic`; `defaults.json`, then the built-in default for `illust`/`photo` | Model to use: a path, or a file name or part of one inside `--model-dir` (e.g. `up4x`, `UltraSharp`). Overrides automatic selection. `.pth` / `.safetensors`. Only use models from trusted sources: loading a `.pth` can execute code |
| `--model-dir DIR` | `models/` next to the script | Where the default models are looked up; the first file found is used. illust: `up2x-latest-conservative.pth`, then `RealESRGAN_x4plus_anime_6B.pth`. photo: `RealESRGAN_x4plus.pth` |
| `--list-models` | | List the models in `--model-dir` with architecture, scale and which mode uses each by default, then exit |
| `--tile N` | `256` | Process the image in NxN px tiles. Lower it (e.g. 128) if out of memory, 0 disables tiling. On Apple Silicon (MPS) larger tiles or 0 were several times slower in testing; keep 256 |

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

Setup: install the AI dependencies above, then run `python3 fetch_models.py comic` (see
[Download models](#download-models)). It downloads `MangaJaNai_V1_ModelsOnly.zip` and
`IllustrationJaNai_V1_ModelsOnly.zip` from the author's release linked above and extracts their `.pth`
files directly into `models/`. To do it by hand, extract the `.pth` files from both ZIPs into `models/`. For automatic selection, install all 14 MangaJaNai ESRGAN models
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

### Download models

`fetch_models.py` downloads model weights from their authors' official releases into `models/`.
Each download is checked against a pinned SHA-256 before it is saved, and files already in
`models/` are kept. It uses only the Python standard library.

```
python3 fetch_models.py                # list groups and what is installed
python3 fetch_models.py comic          # MangaJaNai + IllustrationJaNai (about 540 MB)
python3 fetch_models.py illust photo   # Real-ESRGAN anime_6B + x4plus (about 85 MB)
python3 fetch_models.py all
```

| Group | Files | License |
|---|---|---|
| `illust` | `RealESRGAN_x4plus_anime_6B.pth` | BSD-3-Clause (Real-ESRGAN) |
| `photo` | `RealESRGAN_x4plus.pth` | BSD-3-Clause (Real-ESRGAN) |
| `comic` | 14 MangaJaNai + 3 IllustrationJaNai `.pth` files | CC BY-NC 4.0 (non-commercial use only) |

The weights are not part of this repository and keep their own licenses. Real-CUGAN, which
`illust` prefers, has no direct download link and must be downloaded by hand (see below).
`--model-dir DIR` selects another destination.

### Setup by platform

Install PyTorch for your platform first, then spandrel, then download the models into `models/`
with `fetch_models.py` (or with the `curl` commands below).
After setup, the first AI run prints the device in use, e.g. `model: RealESRGAN_x4plus.pth (x4, cuda)`.
If it says `cpu` on a machine with a GPU, the CPU-only PyTorch was installed.

#### macOS (Apple Silicon)

The default PyTorch build supports the GPU through MPS.

```
pip install spandrel
python3 fetch_models.py illust photo
```

Intel Macs run on the CPU.

#### Windows (PowerShell, NVIDIA GPU)

On Windows, `pip install torch` installs a CPU-only build. Install the CUDA build first.
Pick the CUDA version for your driver with the selector at https://pytorch.org/get-started/locally/
(`cu128` below is an example).

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install spandrel
python fetch_models.py illust photo
```

To download by hand instead, use `curl.exe`, not `curl` (an alias for `Invoke-WebRequest` in
Windows PowerShell), with the URLs listed in `fetch_models.py`.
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
python3 fetch_models.py illust photo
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
