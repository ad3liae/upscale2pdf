import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageFilter

from upscale2pdf import main, sharpen_final


class SharpnessTests(unittest.TestCase):
    def source(self, mode='RGB'):
        im = Image.new('L', (64, 48), 80)
        im.paste(160, (32, 0, 64, 48))
        im = im.filter(ImageFilter.GaussianBlur(1.5)).convert(mode)
        if mode in ('RGBA', 'LA'):
            im.putalpha(Image.linear_gradient('L').resize(im.size))
        return im

    def encoded(self, im, fmt='PNG'):
        buf = io.BytesIO()
        im.save(buf, format=fmt)
        return buf.getvalue()

    def test_zero_preserves_original_jpeg_bytes(self):
        data = self.encoded(self.source(), 'JPEG')
        self.assertEqual(sharpen_final(data, 0), data)

    def test_increases_edge_contrast_preserving_dimensions(self):
        im = self.source('L')
        out = Image.open(io.BytesIO(sharpen_final(self.encoded(im), 100)))
        a, b = np.asarray(im).astype(int), np.asarray(out).astype(int)
        self.assertEqual(out.size, im.size)
        self.assertGreater(b[24, 34]-b[24, 29], a[24, 34]-a[24, 29])

    def test_alpha_is_unchanged(self):
        for mode in ('RGBA', 'LA'):
            with self.subTest(mode=mode):
                im = self.source(mode)
                out = Image.open(io.BytesIO(sharpen_final(self.encoded(im), 100)))
                self.assertEqual(out.mode, mode)
                self.assertEqual(out.getchannel('A').tobytes(), im.getchannel('A').tobytes())

    def test_high_bit_depth_is_not_silently_reduced(self):
        im = Image.fromarray(np.array([[0, 32768, 65535]], dtype=np.uint16))
        with self.assertRaisesRegex(ValueError, '8-bit'):
            sharpen_final(self.encoded(im), 50)

    def test_cli_sharpens_after_resizing_and_before_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'input.png'
            im = self.source()
            im.save(source)
            outdir = root/'output'
            args = ['upscale2pdf.py', str(source), '--output-dir', str(outdir), '--mode',
                    'screenshot', '--scale', '2', '--sharpness', '75', '--image-format', 'png']
            with patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()):
                main()
            expected = im.resize((128, 96), Image.Resampling.NEAREST).filter(
                ImageFilter.UnsharpMask(radius=1.2, percent=75, threshold=2))
            with Image.open(outdir/'input.png') as actual:
                self.assertEqual(actual.tobytes(), expected.tobytes())
            self.assertEqual(Image.open(source).tobytes(), im.tobytes())

    def test_invalid_amount_rejected(self):
        for value in ('-1', '501', 'nan', '0.5'):
            with self.subTest(value=value), patch.object(sys, 'argv', ['upscale2pdf.py', '--sharpness', value]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
