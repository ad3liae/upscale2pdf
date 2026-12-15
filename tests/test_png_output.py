"""Verify lossless final pixel encoding, including transparency and bit depth."""
import contextlib
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
import pikepdf
from PIL import Image, ImageOps

from upscale2pdf import encode_png, main


class PngOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_cli(self, source, *extra):
        output = self.root / 'result.pdf'
        args = ['upscale2pdf.py', str(source), '-o', str(output), '--image-format', 'png', *extra]
        with patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()):
            main()
        return output

    def test_decoded_jpeg_pixels_preserved_even_when_upscale_skipped(self):
        source = self.root / 'input.jpg'
        pixels = np.random.default_rng(4).integers(0, 256, (30, 40, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(source, quality=75)
        original = source.read_bytes()
        with Image.open(source) as im:
            expected = im.convert('RGB').tobytes()
        out = self.run_cli(source, '--mode', 'comic', '--upscale-to', '20')
        with pikepdf.Pdf.open(out) as pdf:
            page = pdf.pages[0]
            image = next(iter(page.Resources.XObject.values()))
            self.assertEqual(str(image.Filter), '/FlateDecode')
            self.assertEqual(pikepdf.PdfImage(image).as_pil_image().convert('RGB').tobytes(), expected)
            self.assertEqual(list(page.MediaBox), [0, 0, 40, 30])
        self.assertEqual(source.read_bytes(), original)

    def test_upscaled_pixels_and_original_page_geometry(self):
        source = self.root / 'input.png'
        pixels = np.random.default_rng(5).integers(0, 256, (30, 40), dtype=np.uint8)
        im = Image.fromarray(pixels)
        im.save(source)
        expected = im.resize((80, 60), Image.Resampling.NEAREST)
        out = self.run_cli(source, '--mode', 'screenshot', '--scale', '2')
        with pikepdf.Pdf.open(out) as pdf:
            page = pdf.pages[0]
            image = next(iter(page.Resources.XObject.values()))
            self.assertEqual(pikepdf.PdfImage(image).as_pil_image().tobytes(), expected.tobytes())
            self.assertEqual((int(image.Width), int(image.Height)), (80, 60))
            self.assertEqual(list(page.MediaBox), [0, 0, 40, 30])

    def test_alpha_is_preserved_as_pdf_soft_mask(self):
        source = self.root / 'transparent.png'
        pixels = np.random.default_rng(6).integers(0, 256, (32, 32, 4), dtype=np.uint8)
        im = Image.fromarray(pixels)
        im.save(source)
        with pikepdf.Pdf.open(self.run_cli(source)) as pdf:
            image = next(iter(pdf.pages[0].Resources.XObject.values()))
            self.assertEqual(pikepdf.PdfImage(image).as_pil_image().convert('RGB').tobytes(),
                             im.convert('RGB').tobytes())
            self.assertEqual(pikepdf.PdfImage(image.SMask).as_pil_image().tobytes(),
                             im.getchannel('A').tobytes())

    def test_palette_transparency_is_retained(self):
        im = Image.new('P', (16, 16))
        im.putpalette([255, 0, 0] + [0] * 765)
        buf = io.BytesIO()
        im.save(buf, format='PNG', transparency=0)
        result = Image.open(io.BytesIO(encode_png(buf.getvalue()))).convert('RGBA')
        self.assertEqual(result.getpixel((0, 0)), (255, 0, 0, 0))

    def test_jpeg_orientation_is_applied_once(self):
        source = self.root / 'rotated.jpg'
        im = Image.new('RGB', (40, 30), 'red')
        exif = Image.Exif()
        exif[274] = 6
        im.save(source, exif=exif)
        with Image.open(source) as loaded:
            expected = ImageOps.exif_transpose(loaded).tobytes()
        with pikepdf.Pdf.open(self.run_cli(source)) as pdf:
            page = pdf.pages[0]
            image = next(iter(page.Resources.XObject.values()))
            self.assertEqual(list(page.MediaBox), [0, 0, 30, 40])
            self.assertEqual(pikepdf.PdfImage(image).as_pil_image().tobytes(), expected)

    def test_sixteen_bit_grayscale_tiff_is_not_reduced(self):
        pixels = np.array([[0, 257, 32768, 65535], [1, 256, 12345, 54321]], dtype=np.uint16)
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format='TIFF')
        result = Image.open(io.BytesIO(encode_png(buf.getvalue())))
        np.testing.assert_array_equal(np.asarray(result), pixels)

    def test_existing_sixteen_bit_rgb_png_is_not_reduced(self):
        def chunk(kind, data):
            return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
        data = (b'\x89PNG\r\n\x1a\n'
                + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 16, 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(b'\x00' + struct.pack('>HHH', 12345, 45678, 65535)))
                + chunk(b'IEND', b''))
        self.assertEqual(encode_png(data), data)
        source = self.root / 'rgb16.png'
        source.write_bytes(data)
        with pikepdf.Pdf.open(self.run_cli(source, '--width', '30')) as pdf:
            image = next(iter(pdf.pages[0].Resources.XObject.values()))
            self.assertEqual(int(image.BitsPerComponent), 16)

    def test_unsupported_modes_fail_instead_of_losing_data(self):
        for mode, value in [('CMYK', (0, 10, 20, 30)), ('F', 0.123456), ('I', 100000)]:
            with self.subTest(mode=mode):
                buf = io.BytesIO()
                Image.new(mode, (4, 4), value).save(buf, format='TIFF')
                with self.assertRaisesRegex(ValueError, 'losslessly'):
                    encode_png(buf.getvalue())

    def test_jpeg_quality_rejected_in_png_mode(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.run_cli(self.root / 'missing.png', '--jpeg-quality', '85')
        self.assertEqual(error.exception.code, 2)
        self.assertFalse((self.root / 'result.pdf').exists())


if __name__ == '__main__':
    unittest.main()
