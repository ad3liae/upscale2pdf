"""Edge-adaptive upscaling without machine learning (numpy only).

The idea follows AMD FidelityScaler 1.0 (EASU + RCAS), re-implemented here in numpy:

1. EASU-like interpolation
   For every output pixel, look at the 4x4 nearest source pixels. Estimate the local edge
   direction and its strength from the luma structure tensor, then weight the 16 taps with a
   Lanczos-2 kernel that is stretched along the edge and squeezed across it. Edges become
   smooth lines instead of stair steps, and stay sharp across. The result is clamped to the
   min/max of the 2x2 nearest source pixels, so no ringing and no new colors outside the
   local range.

2. RCAS-like sharpening
   Sharpen each pixel against its 4 neighbours, but never beyond their local min/max, so edges
   get crisper without halos.

Only values that are already there are interpolated: no detail is invented.
Large factors are done in 2x steps, then resized to the exact size with Lanczos.
"""
import numpy as np
from PIL import Image

_CHUNK = 96  # output rows per chunk, bounds memory use


def _box3(a):
    p = np.pad(a, 1, mode="edge")
    return sum(p[dy:dy + a.shape[0], dx:dx + a.shape[1]] for dy in range(3) for dx in range(3)) / 9.0


def _structure(luma):
    """Per source pixel: unit gradient direction (c, s) and anisotropy in [0, 1]."""
    p = np.pad(luma, 1, mode="edge")
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) * 0.5
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 0.5
    jxx, jyy, jxy = _box3(gx * gx), _box3(gy * gy), _box3(gx * gy)
    # eigen decomposition of the 2x2 structure tensor
    tr = jxx + jyy
    diff = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
    l1, l2 = (tr + diff) * 0.5, (tr - diff) * 0.5
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)  # dominant gradient direction
    aniso = np.where(tr > 1e-8, (l1 - l2) / (l1 + l2 + 1e-8), 0.0)
    # weak gradients (flat areas, noise) get no stretching
    strength = np.clip(np.sqrt(np.maximum(l1, 0)) * 20.0, 0, 1)
    return np.cos(theta), np.sin(theta), aniso * strength


def _lanczos2(r):
    r = np.minimum(r, 2.0)
    out = np.sinc(r) * np.sinc(r / 2)
    return np.where(r < 2.0, out, 0.0)


def _easu(src, out_w, out_h):
    """src: float32 (H, W, C) in [0, 1]. Returns (out_h, out_w, C)."""
    h, w, c = src.shape
    luma = src[..., :3].mean(axis=2) if c >= 3 else src[..., 0]
    gc, gs, an = _structure(luma)
    sx_scale, sy_scale = w / out_w, h / out_h
    out = np.empty((out_h, out_w, c), np.float32)
    xs = (np.arange(out_w) + 0.5) * sx_scale - 0.5
    ix0 = np.floor(xs).astype(np.int64)
    fx = (xs - ix0).astype(np.float32)
    offs = np.arange(-1, 3)
    for y0 in range(0, out_h, _CHUNK):
        y1 = min(y0 + _CHUNK, out_h)
        ys = (np.arange(y0, y1) + 0.5) * sy_scale - 0.5
        iy0 = np.floor(ys).astype(np.int64)
        fy = (ys - iy0).astype(np.float32)
        # nearest source pixel decides the edge direction
        ny = np.clip(np.rint(ys).astype(np.int64), 0, h - 1)[:, None]
        nx = np.clip(np.rint(xs).astype(np.int64), 0, w - 1)[None, :]
        cc, ss, aa = gc[ny, nx], gs[ny, nx], an[ny, nx]
        across = 1.0 + 0.5 * aa         # squeeze across the edge -> sharper edge
        along = 1.0 / (1.0 + 1.5 * aa)  # stretch along the edge -> smooth line
        acc = np.zeros((y1 - y0, out_w, c), np.float32)
        wsum = np.zeros((y1 - y0, out_w), np.float32)
        lo = np.full((y1 - y0, out_w, c), np.inf, np.float32)
        hi = np.full((y1 - y0, out_w, c), -np.inf, np.float32)
        for j in offs:
            ty = np.clip(iy0 + j, 0, h - 1)[:, None]
            dy = (j - fy)[:, None]
            for i in offs:
                tx = np.clip(ix0 + i, 0, w - 1)[None, :]
                dx = (i - fx)[None, :]
                dg = dx * cc + dy * ss          # distance across the edge
                de = -dx * ss + dy * cc         # distance along the edge
                r = np.sqrt((dg * across) ** 2 + (de * along) ** 2)
                wt = _lanczos2(r).astype(np.float32)
                px = src[ty, tx]
                acc += wt[..., None] * px
                wsum += wt
                if i in (0, 1) and j in (0, 1):  # 2x2 nearest: clamp range
                    lo = np.minimum(lo, px)
                    hi = np.maximum(hi, px)
        res = acc / np.where(np.abs(wsum) < 1e-6, 1.0, wsum)[..., None]
        out[y0:y1] = np.clip(res, lo, hi)
    return out


def _rcas(img, amount):
    """Sharpen against the 4 neighbours without going past their min/max (no halos)."""
    p = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    n, s_, w_, e = p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
    lo = np.minimum(np.minimum(np.minimum(n, s_), np.minimum(w_, e)), img)
    hi = np.maximum(np.maximum(np.maximum(n, s_), np.maximum(w_, e)), img)
    mean4 = (n + s_ + w_ + e) * 0.25
    return np.clip(img + amount * (img - mean4), lo, hi)


def edge_upscale(im: Image.Image, size, sharpen=0.4) -> Image.Image:
    """Upscale a PIL image to size=(w, h) with edge-adaptive interpolation."""
    alpha = im.getchannel("A") if im.mode in ("RGBA", "LA") else None
    gray = im.mode in ("L", "LA")
    base = im.convert("L" if gray else "RGB")
    a = np.asarray(base, np.float32) / 255.0
    if a.ndim == 2:
        a = a[..., None]
    tw, th = size
    # 2x steps keep each pass in the range EASU handles well
    while a.shape[1] * 2 <= tw and a.shape[0] * 2 <= th:
        a = _easu(a, a.shape[1] * 2, a.shape[0] * 2)
    if (a.shape[1], a.shape[0]) != (tw, th):
        if a.shape[1] < tw:
            a = _easu(a, tw, th)
        else:  # slightly too large after the 2x steps: exact size with Lanczos
            tmp = Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8).squeeze())
            a = np.asarray(tmp.resize((tw, th), Image.LANCZOS), np.float32) / 255.0
            if a.ndim == 2:
                a = a[..., None]
    if sharpen > 0:  # sharpen once, at the final size
        a = _rcas(a, sharpen)
    out = Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8).squeeze(),
                          "L" if gray else "RGB")
    if alpha is not None:
        out.putalpha(alpha.resize(out.size, Image.LANCZOS))
    return out
