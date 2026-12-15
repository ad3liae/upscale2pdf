"""Per-page selection of the official MangaJaNai / IllustrationJaNai V1 models."""
from pathlib import Path
import re

import numpy as np
from PIL import Image


def is_color_image(image: Image.Image) -> bool:
    """Ignore small chroma differences from compression and invisible RGB pixels."""
    if image.mode in ("1", "L", "LA", "I", "F"):
        return False
    rgba = image.convert("RGBA")
    visible = Image.new("RGBA", rgba.size, "white")
    visible.alpha_composite(rgba)
    sample = visible.convert("RGB")
    sample.thumbnail((256, 256), Image.Resampling.LANCZOS)
    rgb = np.asarray(sample).astype(np.int16)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    return bool(np.mean(chroma > 12) >= 0.001)


def select_model(model_dir: Path, *, color: bool, height: int, scale: float) -> Path:
    """Select a native 2x/4x ESRGAN model and the nearest input-height variant."""
    native_scale = 2 if scale <= 2 else 4
    if color:
        pattern = re.compile(rf"{native_scale}x_IllustrationJaNai_V1_ESRGAN_\d+k\.pth")
    else:
        pattern = re.compile(rf"{native_scale}x_MangaJaNai_(\d+)p_V1_ESRGAN_\d+k\.pth")
    candidates = []
    if model_dir.is_dir():
        for path in model_dir.iterdir():
            match = pattern.fullmatch(path.name)
            if path.is_file() and match:
                model_height = height if color else int(match.group(1))
                candidates.append((abs(model_height - height), model_height, path.name, path))
    if not candidates:
        family = "IllustrationJaNai" if color else "MangaJaNai"
        raise FileNotFoundError(
            f"No {native_scale}x {family} V1 ESRGAN model in {model_dir}. "
            "Run: python3 fetch_models.py comic  (or see README: Hybrid comic mode), "
            "or select an installed model explicitly with --model."
        )
    return min(candidates)[-1]
