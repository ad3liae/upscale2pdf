"""Check final PDF encoding, geometry and source preservation without GPU models."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pikepdf
from PIL import Image

from upscale2pdf import encode_jpeg, main


class JpegOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_cli(self, source, *args):
        output = self.root / 'result.pdf'
        argv = ['upscale2pdf.py', str(source), '-o', str(output), *args]
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
            main()
        return output

    def image_info(self, output):
        with pikepdf.Pdf.open(output) as pdf:
            page = pdf.pages[0]
            images = list(page.Resources.XObject.values())
            self.assertEqual(len(images), 1)
            image = images[0]
            return (str(image.Filter), (int(image.Width), int(image.Height)),
                    list(page.MediaBox), image.read_raw_bytes())

    def test_default_preserves_original_jpeg_bytes(self):
        source = self.root / 'source.jpg'
        Image.new('RGB', (40, 30), 'red').save(source, quality=90)
        original = source.read_bytes()
        info = self.image_info(self.run_cli(source))
        self.assertEqual(info[0], '/DCTDecode')
        self.assertEqual(info[3], original)
        self.assertEqual(source.read_bytes(), original)

    def test_png_is_jpeg_encoded_without_upscaling(self):
        source = self.root / 'source.png'
        Image.new('RGB', (40, 30), 'blue').save(source)
        original = source.read_bytes()
        info = self.image_info(self.run_cli(source, '--image-format', 'jpeg'))
        self.assertEqual(info[:3], ('/DCTDecode', (40, 30), [0, 0, 40, 30]))
        self.assertEqual(source.read_bytes(), original)

    def test_jpeg_happens_after_upscale_and_keeps_page_size(self):
        source = self.root / 'source.png'
        Image.new('L', (40, 30), 100).save(source)
        args = ('--mode', 'screenshot', '--scale', '2')
        base = self.image_info(self.run_cli(source, *args))
        jpeg = self.image_info(self.run_cli(source, *args, '--image-format', 'jpeg'))
        self.assertEqual(base[0], '/FlateDecode')
        self.assertEqual(jpeg[0], '/DCTDecode')
        self.assertEqual(jpeg[1:3], base[1:3])
        self.assertEqual(jpeg[1:3], ((80, 60), [0, 0, 40, 30]))
        self.assertEqual(Image.open(io.BytesIO(jpeg[3])).mode, 'L')

    def test_skipped_upscale_still_recompresses_and_width_is_preserved(self):
        source = self.root / 'source.png'
        Image.new('RGB', (40, 30), 'green').save(source)
        info = self.image_info(self.run_cli(source, '--mode', 'text', '--upscale-to', '20',
                                          '--width', '400', '--image-format', 'jpeg'))
        self.assertEqual(info[:3], ('/DCTDecode', (40, 30), [0, 0, 400, 300]))

    def test_transparency_flattens_to_white(self):
        for mode, value in [('RGBA', (255, 0, 0, 0)), ('LA', (0, 0))]:
            with self.subTest(mode=mode):
                buf = io.BytesIO()
                Image.new(mode, (32, 32), value).save(buf, format='PNG')
                jpeg = Image.open(io.BytesIO(encode_jpeg(buf.getvalue(), 85)))
                self.assertEqual(jpeg.convert('RGB').getpixel((16, 16)), (255, 255, 255))
                self.assertEqual(jpeg.mode, 'L' if mode == 'LA' else 'RGB')

    def test_palette_transparency_flattens_to_white(self):
        im = Image.new('P', (32, 32))
        im.putpalette([255, 0, 0] + [0] * 765)
        buf = io.BytesIO()
        im.save(buf, format='PNG', transparency=0)
        jpeg = Image.open(io.BytesIO(encode_jpeg(buf.getvalue(), 85)))
        self.assertEqual(jpeg.getpixel((16, 16)), (255, 255, 255))

    def test_exif_orientation_is_applied_once(self):
        source = self.root / 'rotated.jpg'
        im = Image.new('RGB', (40, 30), 'red')
        exif = Image.Exif()
        exif[274] = 6
        im.save(source, exif=exif)
        info = self.image_info(self.run_cli(source, '--image-format', 'jpeg'))
        self.assertEqual(info[1:3], ((30, 40), [0, 0, 30, 40]))
        self.assertNotIn(274, Image.open(io.BytesIO(info[3])).getexif())

    def test_quality_controls_compression(self):
        data = np.random.default_rng(7).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(data).save(buf, format='PNG')
        low = encode_jpeg(buf.getvalue(), 40)
        high = encode_jpeg(buf.getvalue(), 95)
        self.assertLess(len(low), len(high))
        self.assertEqual(Image.open(io.BytesIO(low)).size, (128, 128))

    def test_invalid_quality_is_rejected_before_output(self):
        for args in [('--image-format', 'jpeg', '--jpeg-quality', '0'),
                     ('--image-format', 'jpeg', '--jpeg-quality', '101'),
                     ('--jpeg-quality', '85')]:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.run_cli(self.root / 'missing.png', *args)
                self.assertEqual(error.exception.code, 2)
                self.assertFalse((self.root / 'result.pdf').exists())


if __name__ == '__main__':
    unittest.main()
