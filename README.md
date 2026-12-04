# upscale2pdf

画像（PNG/JPEG/GIF/BMP/TIFF/WebP）を1枚1ページ・余白なしのPDFにまとめるツール。小さい画像は拡大して、高解像度の画面や投影でもくっきり見せられる（img2pdf ベース）。

```
python3 upscale2pdf.py -o out.pdf [入力...] [オプション]
```

## 基本

| オプション | 既定 | 説明 |
|---|---|---|
| 入力（位置引数） | 必須 | 画像ファイルかフォルダ。複数指定でき、指定した順に並ぶ。フォルダの中は下の `--sort` の順。隠しファイルは除外 |
| `-o`, `--output` | 必須 | 出力するPDFのパス |
| `--sort name\|mtime` | `name` | フォルダ内の並び順。`name` は自然順（img2 < img10）、`mtime` は更新日時順（撮った順） |
| `--no-fit` | なし | PDFに「ウィンドウに合わせて開く」指定を入れない。既定では入れる（Acrobatは従う。Macのプレビューは無視することがある） |

## ページの大きさ

ページの大きさを決めるだけで、埋め込む画像の画素数は変わらない。

| オプション | 既定 | 説明 |
|---|---|---|
| `--dpi N` | `72` | 1インチあたりの画素数でページの大きさを換算する。72なら1px＝1pt。値を大きくするとページが小さくなる（100%表示で小さく見える） |
| `--width N` | なし | 全ページの横幅をN（pt）にそろえる。縦は画像の比率どおり。指定すると `--dpi` は無視される。大きい画像と小さい画像を混ぜても、縦スクロールで同じ幅に見える |

## 拡大（小さい画像をくっきり見せる）

幅が `--upscale-to` 未満の画像だけ拡大して埋め込む。元のファイルは変えない。ページの大きさは拡大前の画素数で決まる（`--width` との併用可）。

| オプション | 既定 | 説明 |
|---|---|---|
| `--mode M` | なし（拡大しない） | 拡大の方法。下の表を参照 |
| `--upscale-to PX` | `--mode` 指定時は `1920` | この幅（px）未満の画像を、この幅まで拡大する。`--mode` なしで指定すると `screenshot` になる。プロジェクター（1920×1080）なら1920、4Kなら3840 |

| `--mode` | 向いているもの | 方法 | 画像の中身 |
|---|---|---|---|
| `screenshot` | Burpなどのスクショ、Excel等から作った表・グラフ | ニアレストネイバーで整数倍（画素を複製） | 変わらない。証跡に使える |
| `text` | スキャン・撮影した文書、表、グラフ | Lanczos補間＋軽いシャープ | ほぼ変わらない |
| `illust` | いらすとや等のイラスト | AI超解像（Real-ESRGAN アニメ/イラスト用） | 細部が描き足される。証跡には使わない |
| `photo` | 写真 | AI超解像（Real-ESRGAN 汎用） | 細部が描き足される。証跡には使わない |

## AI超解像（`illust` / `photo`）

spandrel（PyTorch）で動く。M1/M2ではGPU（MPS）を使う。spandrelかモデルが無いときは、警告を出してLanczos＋シャープで代用する。

| オプション | 既定 | 説明 |
|---|---|---|
| `--model PATH` | modeごとの既定モデル | 使うモデルファイル（`.pth` / `.safetensors`）。配布元が確かなものだけを使う（`.pth` は読み込み時にコードが実行されうる形式） |
| `--model-dir DIR` | スクリプトと同じ場所の `models/` | 既定モデルを探すフォルダ。illust は `RealESRGAN_x4plus_anime_6B.pth`、photo は `RealESRGAN_x4plus.pth` |
| `--tile N` | `256` | 画像をN px四方に分けて処理する。メモリ不足なら128などに小さく、0で分割しない |

準備:

```
pip install spandrel
mkdir -p models && cd models
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
```

## 例

```
# フォルダを撮った順に、余白なしでPDF化
python3 upscale2pdf.py -o out.pdf ./imgs/ --sort mtime

# 投影用: 小さいスクショをくっきり、全ページ同じ幅
python3 upscale2pdf.py -o slides.pdf ./imgs/ --mode screenshot --width 1000

# イラスト素材をAIで拡大
python3 upscale2pdf.py -o illust.pdf ./imgs/ --mode illust
```

## ライセンス

MIT（[LICENSE](LICENSE)）。AI超解像のモデル（Real-ESRGAN）は同梱しておらず、それぞれの配布元のライセンスに従う。
