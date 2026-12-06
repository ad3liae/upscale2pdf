#!/usr/bin/env python3
"""Generate training pairs for a 2x text/screenshot upscaling model.

Each sample is an HR image (the target) and an LR image at half the size (the input).
Content is drawn synthetically: lines of text in many fonts and sizes (code, HTTP, prose,
numbers, optional Japanese), UI boxes, table grids, and diagonal lines / circles for jaggies,
on light, dark and colored themes.

The whole canvas is first drawn at 2x the HR size (supersampling), then:
  HR = supersampled canvas, box-downscaled by 2        (clean, antialiased)
  LR = one of
       - box-downscaled by 4                           (antialiased screenshot-like)
       - point-sampled by 4                            (aliased: jaggies, hard pixel text)
       - box-downscaled + slight blur
     optionally followed by JPEG compression.

Usage:
  python gen_data.py --out data --count 4000
  python gen_data.py --out data --count 4000 --fonts C:\\Windows\\Fonts --jp

Output: data/hr/000000.png, data/lr/000000.png, ...
"""
import argparse
import io
import os
import random
import string
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_EXTS = {".ttf", ".otf", ".ttc"}
DEFAULT_FONT_DIRS = {
    "win32": [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
              Path.home() / "AppData/Local/Microsoft/Windows/Fonts"],
    "darwin": [Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library/Fonts"],
    "linux": [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".fonts",
              Path.home() / ".local/share/fonts"],
}

WORDS = ["request", "response", "header", "cookie", "session", "token", "user", "admin", "login", "password", "value", "status", "error", "warning", "content", "type", "length", "server", "proxy", "repeater", "intruder", "scanner", "target", "scope", "issue", "payload", "parameter", "query", "string", "encode", "decode", "hash", "cache", "the", "of", "and", "to", "in", "is", "for", "on", "with", "as", "by", "at", "from", "this", "that", "be", "are", "was", "not", "or"]
HTTP_LINES = [
    "GET /api/v{n}/users?id={n} HTTP/1.1", "POST /login HTTP/2", "Host: example.test",
    "Cookie: session={hex}; theme=dark", "Content-Type: application/json; charset=utf-8",
    "Authorization: Bearer {b64}", "HTTP/1.1 {code} OK", "X-Request-Id: {hex}",
    "Content-Length: {n}", "Set-Cookie: sid={hex}; HttpOnly; Secure; SameSite=Lax",
    "User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept: */*",
]
CODE_LINES = [
    'if (user.id == {n}) {{ return "{w}"; }}', "for i in range({n}):", "  {w}_{w} = {n} * 0x{hex}",
    '{{"{w}": "{w}", "id": {n}, "ok": true}}', "<div class=\"{w}\">{w}</div>",
    "SELECT * FROM {w} WHERE id = {n};", "<script>alert({n})</script>", "def {w}({w}, {w}=None):",
    "[{n}] {w}.{w}({w}) -> {n}ms", "0x{hex}  {hex}  {hex}  {hex}",
]
# Japanese sample text (kana, kanji, UI words), written as escapes to keep the file ASCII
JP_TEXT = ("\u30ea\u30af\u30a8\u30b9\u30c8\u3068\u30ec\u30b9\u30dd\u30f3\u30b9\u3092\u78ba\u8a8d\u3057\u307e\u3057\u305f\u3002\u8106\u5f31\u6027\u306e\u8a3a\u65ad\u7d50\u679c\u3092\u5831\u544a\u3057\u307e\u3059\u3002"
           "\u30e6\u30fc\u30b6\u30fc\u540d\u3001\u30d1\u30b9\u30ef\u30fc\u30c9\u3001\u8a2d\u5b9a\u3001\u753b\u9762\u3001\u9001\u4fe1\u3001\u691c\u7d22\u3001\u4e00\u89a7\u3001\u8a73\u7d30\u3001\u767b\u9332\u3001\u524a\u9664\u3001"
           "\u3042\u3044\u3046\u3048\u304a\u304b\u304d\u304f\u3051\u3053\u3055\u3057\u3059\u305b\u305d\u305f\u3061\u3064\u3066\u3068\u306a\u306b\u306c\u306d\u306e\u306f\u3072\u3075\u3078\u307b\u307e\u307f\u3080\u3081\u3082\u3084\u3086\u3088\u3089\u308a\u308b\u308c\u308d\u308f\u3092\u3093"
           "\u30a2\u30a4\u30a6\u30a8\u30aa\u30ab\u30ad\u30af\u30b1\u30b3\u30b5\u30b7\u30b9\u30bb\u30bd\u6f22\u5b57\u8868\u793a\u78ba\u8a8d\u65e5\u672c\u8a9e\u6587\u5b57\u5217\u6771\u4eac\u5927\u962a\u5e74\u6708\u65e5\u6642\u5206\u79d2")


def find_fonts(dirs):
    fonts = []
    for d in dirs:
        d = Path(d).expanduser()
        if d.is_file() and d.suffix.lower() in FONT_EXTS:
            fonts.append(d)
        elif d.is_dir():
            fonts += [p for p in d.rglob("*") if p.suffix.lower() in FONT_EXTS]
    # keep fonts that really draw ASCII (symbol fonts draw missing-glyph boxes instead)
    return [f for f in sorted(set(fonts)) if has_glyphs(f, "AgQ1x<")]


def has_glyphs(font_path, text):
    """True if the font draws text differently from its missing-glyph box."""
    try:
        f = ImageFont.truetype(str(font_path), 24)

        def bitmap(ch):
            im = Image.new("L", (48, 48))
            ImageDraw.Draw(im).text((4, 4), ch, font=f, fill=255)
            return im.tobytes()

        missing = bitmap("\uffff")
        seen = set()
        for ch in text:
            b = bitmap(ch)
            if b == missing or not any(b) or b in seen:
                return False
            seen.add(b)
        return True
    except Exception:  # noqa: BLE001
        return False


def rand_line(rng, jp):
    hexs = "".join(rng.choice("0123456789abcdef") for _ in range(rng.randint(4, 16)))
    b64 = "".join(rng.choice(string.ascii_letters + string.digits + "+/") for _ in range(rng.randint(12, 32)))
    fill = dict(n=rng.randint(0, 99999), hex=hexs, b64=b64, code=rng.choice([200, 302, 403, 404, 500]),
                w=rng.choice(WORDS))
    kind = rng.random()
    if jp and kind < 0.2:
        start = rng.randrange(len(JP_TEXT) - 20)
        return JP_TEXT[start:start + rng.randint(6, 20)]
    if kind < 0.4:
        return rng.choice(HTTP_LINES).format(**fill)
    if kind < 0.65:
        return rng.choice(CODE_LINES).format(**{**fill, "w": rng.choice(WORDS)})
    if kind < 0.85:
        words = [rng.choice(WORDS) for _ in range(rng.randint(3, 10))]
        if rng.random() < 0.5:
            words[0] = words[0].capitalize()
        return " ".join(words) + rng.choice(["", ".", ",", ":", "?"])
    return "".join(rng.choice(string.printable[:94]) for _ in range(rng.randint(8, 40)))


def rand_theme(rng):
    t = rng.random()
    if t < 0.45:   # light
        bg = tuple(rng.randint(225, 255) for _ in range(3))
        fg = [tuple(rng.randint(0, 80) for _ in range(3))]
    elif t < 0.8:  # dark
        bg = tuple(rng.randint(15, 50) for _ in range(3))
        fg = [tuple(rng.randint(180, 255) for _ in range(3))]
    else:          # colored / low contrast
        bg = tuple(rng.randint(60, 230) for _ in range(3))
        fg = [tuple(min(255, max(0, c + rng.choice([-1, 1]) * rng.randint(70, 150))) for c in bg)]
    # syntax-highlight-like accent colors
    fg += [tuple(rng.randint(0, 255) for _ in range(3)) for _ in range(3)]
    return bg, fg


def draw_sample(rng, size, fonts, jp_fonts, jp):
    """Draw one supersampled canvas of (2*size, 2*size). Units are LR pixels * 4."""
    S = size * 2  # supersampled canvas; HR = S/2, LR = S/4
    bg, fgs = rand_theme(rng)
    im = Image.new("RGB", (S, S), bg)
    d = ImageDraw.Draw(im)
    u = 4  # supersampled pixels per LR pixel

    # UI boxes and table grids
    for _ in range(rng.randint(0, 3)):
        x0, y0 = rng.randrange(0, S // u) * u, rng.randrange(0, S // u) * u
        x1, y1 = x0 + rng.randint(10, 80) * u, y0 + rng.randint(6, 40) * u
        color = rng.choice(fgs)
        if rng.random() < 0.5:
            fill = tuple(min(255, max(0, c + rng.randint(-25, 25))) for c in bg)
            d.rectangle((x0, y0, x1, y1), fill=fill)
        d.rectangle((x0, y0, x1, y1), outline=color, width=u * rng.choice([1, 1, 2]))
    if rng.random() < 0.3:
        step = rng.randint(12, 24) * u
        color = rng.choice(fgs)
        for y in range(0, S, step):
            d.line((0, y, S, y), fill=color, width=u)
        for x in range(0, S, step * rng.randint(2, 5)):
            d.line((x, 0, x, S), fill=color, width=u)

    # text lines (LR font size 8..22 px)
    y = rng.randint(0, 6) * u
    while y < S:
        lr_size = rng.choice([8, 9, 10, 11, 12, 12, 13, 13, 14, 15, 16, 18, 20, 22])
        use_jp = jp and jp_fonts and rng.random() < 0.25
        font_path = rng.choice(jp_fonts if use_jp else fonts)
        try:
            font = ImageFont.truetype(str(font_path), lr_size * u)
        except Exception:  # noqa: BLE001
            y += lr_size * u
            continue
        text = rand_line(rng, use_jp)
        x = rng.randint(0, 20) * u
        d.text((x, y), text, font=font, fill=rng.choice(fgs))
        y += int(lr_size * u * rng.uniform(1.2, 1.8))

    # diagonal lines, circles, polygons (jaggies)
    for _ in range(rng.randint(1, 5)):
        color = rng.choice(fgs)
        pts = [(rng.randrange(S), rng.randrange(S)) for _ in range(2)]
        w = u * rng.choice([1, 1, 2, 3])
        r = rng.random()
        if r < 0.5:
            d.line(pts[0] + pts[1], fill=color, width=w)
        elif r < 0.8:
            cx, cy, rad = pts[0][0], pts[0][1], rng.randint(4, 60) * u
            d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=color, width=w)
        else:
            poly = [(rng.randrange(S), rng.randrange(S)) for _ in range(3)]
            d.polygon(poly, fill=color)
    return im


def degrade(rng, canvas, size):
    """Return (HR, LR) from the supersampled canvas."""
    hr = canvas.resize((size, size), Image.BOX)
    lr_size = size // 2
    r = rng.random()
    if r < 0.6:
        lr = canvas.resize((lr_size, lr_size), Image.BOX)
    elif r < 0.85:
        # point sampling at pixel centers: aliased edges and hard pixel text
        lr = canvas.resize((lr_size, lr_size), Image.NEAREST)
    else:
        lr = canvas.resize((lr_size, lr_size), Image.BOX).filter(
            ImageFilter.GaussianBlur(rng.uniform(0.3, 0.7)))
    if rng.random() < 0.3:
        buf = io.BytesIO()
        lr.save(buf, "JPEG", quality=rng.randint(55, 95))
        lr = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return hr, lr


def main():
    ap = argparse.ArgumentParser(description="Generate HR/LR pairs for a 2x text upscaler")
    ap.add_argument("--out", required=True, help="output folder (hr/ and lr/ are created)")
    ap.add_argument("--count", type=int, default=4000, help="number of pairs (default 4000)")
    ap.add_argument("--size", type=int, default=256, help="HR size in px, multiple of 4 (default 256)")
    ap.add_argument("--fonts", nargs="*", help="font files or folders (default: the OS font folders)")
    ap.add_argument("--jp", action="store_true", help="also draw Japanese text with fonts that have it")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.size % 4:
        sys.exit("--size must be a multiple of 4")

    dirs = args.fonts or DEFAULT_FONT_DIRS.get(sys.platform, DEFAULT_FONT_DIRS["linux"])
    fonts = find_fonts(dirs)
    if not fonts:
        sys.exit(f"no usable fonts found in: {', '.join(map(str, dirs))}")
    jp_fonts = [f for f in fonts if has_glyphs(f, "\u3042\u6f22")] if args.jp else []
    print(f"fonts: {len(fonts)}" + (f" (Japanese: {len(jp_fonts)})" if args.jp else ""))
    if args.jp and not jp_fonts:
        print("note: no font with Japanese glyphs found, drawing Latin text only")

    out = Path(args.out)
    (out / "hr").mkdir(parents=True, exist_ok=True)
    (out / "lr").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for i in range(args.count):
        canvas = draw_sample(rng, args.size, fonts, jp_fonts, args.jp)
        hr, lr = degrade(rng, canvas, args.size)
        name = f"{i:06d}.png"
        hr.save(out / "hr" / name)
        lr.save(out / "lr" / name)
        if (i + 1) % 200 == 0 or i + 1 == args.count:
            print(f"  {i + 1}/{args.count}")


if __name__ == "__main__":
    main()
