#!/usr/bin/env python3
"""upscale2pdf: 画像を1枚1ページ・余白なしのPDFにまとめる。小さい画像は拡大して、高解像度の画面や投影でもくっきり見せる。

- 余白なし。各ページは画像と同じ縦横比・同じ大きさ。
- JPEGは再圧縮せずそのまま埋め込む(画質劣化なし)。PNGも可逆。
- 既定では 1ピクセル = 1pt (72dpi) でページを作る。--dpi で変更可。
- 既定でPDFに「ページ全体をウィンドウに合わせて開く」指定を入れる (--no-fit で無効)。
- 透過PNGは img2pdf が扱えない場合のみ、白背景で合成してから埋め込む。

使い方:
  python3 upscale2pdf.py -o out.pdf a.png b.jpg c.png
  python3 upscale2pdf.py -o out.pdf ./imgs/          # フォルダ内の画像を名前順
  python3 upscale2pdf.py -o out.pdf ./imgs/ --sort mtime
  python3 upscale2pdf.py -o out.pdf ./imgs/ --width 1000   # 横幅をそろえる
  python3 upscale2pdf.py -o out.pdf ./imgs/ --mode screenshot  # 小さい画像を1920px以上に拡大

拡大モード (--mode):  幅が --upscale-to (既定1920px) 未満の画像だけ拡大する。
  screenshot  ニアレストネイバー整数倍。中身不変。Burpなどのスクショ
  text        Lanczos＋シャープ。スキャンや撮影した文書・表・グラフ
  illust      AI超解像 (アニメ/イラスト用)。いらすとやなど
  photo       AI超解像 (汎用)。写真
  ※ illust/photo は細部をAIが描き足すので、証跡の原本には使わない。
  ※ illust/photo は spandrel(+PyTorch) とモデルファイルが必要。無ければ Lanczos で代用。
       pip install spandrel        (M1/M2 は GPU(MPS) で動く)
     models/ に置く既定モデル (Real-ESRGAN 公式リリース https://github.com/xinntao/Real-ESRGAN/releases):
       RealESRGAN_x4plus_anime_6B.pth  (illust)
       RealESRGAN_x4plus.pth           (photo)
     別のモデルは --model で指定 (.pth / .safetensors。配布元が確かなものだけを使うこと)

依存: pip install img2pdf   (Pillow も一緒に入る)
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
    sys.exit("img2pdf が必要です:  pip3 install img2pdf")

logging.getLogger("img2pdf").setLevel(logging.ERROR)  # 透過PNGの情報メッセージを抑制

EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}

MODES = {
    "screenshot": "ニアレストネイバーで整数倍。画素を複製するだけで中身は不変 (証跡向け)",
    "text": "Lanczos補間＋軽いシャープ。スキャン/撮影した文書・表・グラフ向け",
    "illust": "AI超解像 (アニメ/イラスト用モデル)。細部は描き足される",
    "photo": "AI超解像 (汎用モデル)。細部は描き足される",
}
AI_MODELS = {"illust": "RealESRGAN_x4plus_anime_6B.pth", "photo": "RealESRGAN_x4plus.pth"}
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models"


def natural_key(p: Path):
    # "img2.png" < "img10.png" になるように数字を数値として比較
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
            sys.exit(f"見つかりません: {s}")
    return files


def flatten(data: bytes) -> bytes:
    """img2pdf がそのまま扱えない画像を、白背景のRGB PNGに変換する。"""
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
    """spandrel で読み込む超解像モデル。最初に使うときに一度だけ読み込む。"""

    def __init__(self, model_path: Path, tile: int):
        self.model_path, self.tile = model_path, tile
        self.model = None  # None=未読み込み / False=使えない

    def _load(self):
        if self.model is not None:
            return self.model
        self.model = False
        try:
            import numpy  # noqa: F401
            import torch
            from spandrel import ModelLoader
        except ImportError:
            print("  ! spandrel が無いので Lanczos で代用します (pip install spandrel)", file=sys.stderr)
            return False
        if not self.model_path.is_file():
            print(f"  ! モデルが無いので Lanczos で代用します: {self.model_path}", file=sys.stderr)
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
        print(f"モデル: {self.model_path.name} (x{m.scale}, {dev.type})")
        return m

    def run(self, im):
        """PIL画像をモデルの倍率で拡大して返す。使えなければ None。"""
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
        if alpha is not None:  # 透過チャンネルは Lanczos で拡大して戻す
            out.putalpha(alpha.resize(out.size, Image.LANCZOS))
        return out

    def _tiled(self, m, x, pad=16):
        """メモリ節約のため、のりしろ付きのタイルに分けて処理してつなぐ。"""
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
    """幅がtarget未満なら、modeの方法で拡大したPNGと倍率を返す。不要ならNone。"""
    im = ImageOps.exif_transpose(Image.open(path))
    if im.width >= target:
        return None
    if im.mode not in ("RGB", "RGBA", "L", "LA"):
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")

    if mode == "screenshot":
        k = -(-target // im.width)  # 整数倍 (切り上げ)
        out = im.resize((im.width * k, im.height * k), Image.NEAREST)
    else:
        k = target / im.width
        size = (target, round(im.height * k))
        big = sr.run(im) if (mode in AI_MODELS and sr is not None) else None
        if big is not None:
            out = big.resize(size, Image.LANCZOS)  # モデル倍率との差は Lanczos で合わせる
        else:  # text、またはAIが使えないとき
            out = sharpen(im.resize(size, Image.LANCZOS), 120 if mode == "text" else 60)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue(), k


def main():
    ap = argparse.ArgumentParser(description="画像を1枚1ページ・余白なしでPDF化")
    ap.add_argument("inputs", nargs="+", help="画像ファイルまたはフォルダ")
    ap.add_argument("-o", "--output", required=True, help="出力PDF")
    ap.add_argument("--dpi", type=float, default=72.0,
                    help="ページサイズ換算のDPI (既定72 = 1px→1pt)。Retinaのスクショなら144で実寸相当")
    ap.add_argument("--width", type=float,
                    help="全ページの横幅をこの値(pt)にそろえる。縦は画像の比率どおり。指定時は --dpi を無視")
    ap.add_argument("--mode", choices=list(MODES),
                    help="小さい画像を拡大して埋め込む方法: " +
                         " / ".join(f"{k}={v}" for k, v in MODES.items()))
    ap.add_argument("--upscale-to", type=int, metavar="PX",
                    help="幅がPX未満の画像だけ拡大する (--mode 指定時の既定1920。"
                         "--mode なしで指定すると screenshot 扱い)")
    ap.add_argument("--model", help="illust/photo で使う超解像モデル (.pth/.safetensors)。既定は mode ごとのモデル")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR),
                    help="既定モデルを置くフォルダ (既定: スクリプトと同じ場所の models/)")
    ap.add_argument("--tile", type=int, default=256,
                    help="超解像のタイルサイズ(px)。メモリ不足なら小さく、0で分割なし")
    ap.add_argument("--sort", choices=["name", "mtime"], default="name",
                    help="フォルダ指定時の並び順 (既定: 名前の自然順)")
    ap.add_argument("--no-fit", action="store_true",
                    help="「ウィンドウに合わせて開く」指定をPDFに入れない")
    args = ap.parse_args()

    files = collect(args.inputs, args.sort)
    if not files:
        sys.exit("画像がありません")

    if args.upscale_to and not args.mode:
        args.mode = "screenshot"
    if args.mode and not args.upscale_to:
        args.upscale_to = 1920
    sr = None
    if args.mode in AI_MODELS:
        model = (Path(args.model).expanduser() if args.model
                 else Path(args.model_dir).expanduser() / AI_MODELS[args.mode])
        sr = SR(model, args.tile)
        print(f"注意: {args.mode} モードはAIで細部を描き足します。証跡の原本には使わないでください。")

    if args.width:
        layout = img2pdf.get_layout_fun(pagesize=(args.width, None))
    else:
        layout = img2pdf.get_fixed_dpi_layout_fun((args.dpi, args.dpi))
    pages = []
    factors = []  # 各ページの拡大倍率 (ページの大きさは拡大前の画素数で決める)
    for f in files:
        data = f.read_bytes()
        factor = 1
        if args.upscale_to:
            r = upscale(f, args.upscale_to, args.mode, sr)
            if r:
                data, factor = r
                print(f"  x{factor:.2f} ({args.mode}): {f.name}")
        try:
            # 1枚ずつ試して、無理なものだけ変換する
            img2pdf.convert(data, layout_fun=layout, rotation=img2pdf.Rotation.ifvalid)
            pages.append(data)
        except Exception:
            pages.append(flatten(data))
        factors.append(factor)

    if not args.width and any(x > 1 for x in factors):
        # img2pdf は layout_fun を画像の順に1回ずつ呼ぶので、その順で倍率を割り戻す
        it = iter(factors)
        base = layout

        def layout(w, h, ndpi):
            k = next(it)
            return base(w / k, h / k, ndpi)

    viewer = {} if args.no_fit else {"viewer_magnification": img2pdf.Magnification.fit}
    pdf = img2pdf.convert(pages, layout_fun=layout, rotation=img2pdf.Rotation.ifvalid, **viewer)
    Path(args.output).expanduser().write_bytes(pdf)
    print(f"{len(pages)} ページ -> {args.output}")
    for f in files:
        print(f"  {f}")


if __name__ == "__main__":
    main()
