#!/usr/bin/env python3
"""Download the AI super-resolution models used by upscale2pdf into models/.

Every file comes from its author's official release and is checked against a pinned SHA-256
before it is saved. Model weights are not part of this repository; each keeps its own license.

Usage:
  python3 fetch_models.py               # list the groups and what is installed
  python3 fetch_models.py comic         # MangaJaNai + IllustrationJaNai (--mode comic)
  python3 fetch_models.py illust photo  # several groups at once
  python3 fetch_models.py all
  python3 fetch_models.py comic --model-dir D:\\models

Existing files are kept, so running it again only fetches what is missing.
Real-CUGAN (the preferred illust model) has no direct download link; see README.
"""
import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models"
CHUNK = 1 << 20

# kind "file": the download is the model itself.
# kind "zip": extract every member whose base name ends in .pth, flat into the model dir.
SOURCES = {
    "RealESRGAN_x4plus_anime_6B.pth": {
        "kind": "file",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/"
               "RealESRGAN_x4plus_anime_6B.pth",
        "sha256": "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
        "size": 17938799,
        "license": "BSD-3-Clause (Real-ESRGAN)",
    },
    "RealESRGAN_x4plus.pth": {
        "kind": "file",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        "size": 67040989,
        "license": "BSD-3-Clause (Real-ESRGAN)",
    },
    "MangaJaNai_V1_ModelsOnly.zip": {
        "kind": "zip",
        "url": "https://github.com/the-database/MangaJaNai/releases/download/1.0.0/"
               "MangaJaNai_V1_ModelsOnly.zip",
        "sha256": "5156f4167875bba51a8ed52bd1c794b0d7277f7103f99b397518066e4dda7e55",
        "size": 433383160,
        "license": "CC BY-NC 4.0 (MangaJaNai, non-commercial)",
    },
    "IllustrationJaNai_V1_ModelsOnly.zip": {
        "kind": "zip",
        "url": "https://github.com/the-database/MangaJaNai/releases/download/1.0.0/"
               "IllustrationJaNai_V1_ModelsOnly.zip",
        "sha256": "6f5496f5ded597474290403de73d7a46c3f8ed328261db2e6ff830a415a6f60b",
        "size": 104634657,
        "license": "CC BY-NC 4.0 (MangaJaNai, non-commercial)",
    },
}

GROUPS = {
    "illust": ["RealESRGAN_x4plus_anime_6B.pth"],
    "photo": ["RealESRGAN_x4plus.pth"],
    "comic": ["MangaJaNai_V1_ModelsOnly.zip", "IllustrationJaNai_V1_ModelsOnly.zip"],
}
# Files a zip is expected to provide, to tell whether it is already installed.
ZIP_MARKERS = {
    "MangaJaNai_V1_ModelsOnly.zip": "_MangaJaNai_",
    "IllustrationJaNai_V1_ModelsOnly.zip": "_IllustrationJaNai_",
}


def installed(name: str, model_dir: Path) -> bool:
    src = SOURCES[name]
    if src["kind"] == "file":
        return (model_dir / name).is_file()
    marker = ZIP_MARKERS[name]
    return model_dir.is_dir() and any(
        p.suffix.lower() == ".pth" and marker in p.name for p in model_dir.iterdir())


def download(url: str, dest: Path, expected_sha256: str, expected_size: int = 0) -> None:
    """Download url to dest, verifying the SHA-256. dest is only created when the hash matches."""
    if not expected_sha256:
        raise ValueError(f"no pinned SHA-256 for {url}; refusing to download")
    h = hashlib.sha256()
    done = 0
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "upscale2pdf-fetch-models"})
    try:
        with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or expected_size or 0)
            while True:
                chunk = r.read(CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if total and sys.stderr.isatty():
                    print(f"\r  {done * 100 // total:3d}% of {total / 1e6:.0f} MB",
                          end="", file=sys.stderr, flush=True)
        if sys.stderr.isatty():
            print(file=sys.stderr)
        if h.hexdigest() != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch for {url}: got {h.hexdigest()}, "
                             f"expected {expected_sha256}")
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def extract_pth(zip_path: Path, model_dir: Path) -> list:
    """Extract .pth members flat into model_dir. Existing files are kept. Returns new names."""
    added = []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = PurePosixPath(info.filename.replace("\\", "/")).name  # no paths from the zip
            if not name.lower().endswith(".pth") or name.startswith("."):
                continue
            target = model_dir / name
            if target.exists():
                continue
            part = target.with_name(name + ".part")
            with z.open(info) as src, open(part, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
            part.replace(target)
            added.append(name)
    return added


def fetch(name: str, model_dir: Path) -> list:
    src = SOURCES[name]
    model_dir.mkdir(parents=True, exist_ok=True)
    if src["kind"] == "file":
        download(src["url"], model_dir / name, src["sha256"], src["size"])
        return [name]
    with tempfile.TemporaryDirectory(dir=model_dir) as tmp:
        zpath = Path(tmp) / name
        download(src["url"], zpath, src["sha256"], src["size"])
        return extract_pth(zpath, model_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Download upscale2pdf AI models from their official releases into models/.")
    ap.add_argument("groups", nargs="*", choices=[*GROUPS, "all"], metavar="GROUP",
                    help=f"what to download: {', '.join(GROUPS)} or all")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR,
                    help="destination (default: models/ next to this script)")
    args = ap.parse_args(argv)

    if not args.groups:
        for group, names in GROUPS.items():
            for name in names:
                mark = "installed" if installed(name, args.model_dir) else "missing"
                print(f"{group:7s} {name:40s} {mark:9s} {SOURCES[name]['license']}")
        print("\nDownload with: python3 fetch_models.py GROUP [GROUP ...] (or all)")
        return 0

    groups = list(GROUPS) if "all" in args.groups else args.groups
    names = list(dict.fromkeys(n for g in groups for n in GROUPS[g]))
    failed = 0
    for name in names:
        if installed(name, args.model_dir):
            print(f"{name}: already installed")
            continue
        print(f"{name}: downloading {SOURCES[name]['url']}")
        try:
            added = fetch(name, args.model_dir)
        except (OSError, ValueError, zipfile.BadZipFile) as e:
            print(f"  ! {e}", file=sys.stderr)
            failed += 1
            continue
        print(f"  saved {len(added)} file(s) to {args.model_dir}")
    if "illust" in groups:
        print("Note: Real-CUGAN (up2x-latest-conservative.pth, preferred by illust) must be "
              "downloaded by hand; see README.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
