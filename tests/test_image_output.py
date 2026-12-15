"""Image folder output must not create PDFs or overwrite inputs/results."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from upscale2pdf import main


class ImageOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = self.root / 'inputs'
        self.inputs.mkdir()
        self.output = self.root / 'output'
        self.first = self.inputs / 'first.JPG'
        self.second = self.inputs / 'second.png'
        Image.new('RGB', (40, 30), 'red').save(self.first)
        Image.new('RGB', (80, 40), 'blue').save(self.second)

    def run_cli(self, *extra, output=None):
        argv = ['upscale2pdf.py', str(self.inputs), '--output-dir', str(output or self.output), *extra]
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
            main()

    def test_jpeg_output_equalizes_widths_without_pdf_and_preserves_sources(self):
        originals = {p: p.read_bytes() for p in self.inputs.iterdir()}
        with patch('upscale2pdf.img2pdf.convert', side_effect=AssertionError('PDF conversion called')):
            self.run_cli('--mode', 'text', '--upscale-to', '160', '--image-format', 'jpeg', '--jpeg-quality', '90')
        for name, size in [('first.jpg', (160, 120)), ('second.jpg', (160, 80))]:
            with Image.open(self.output / name) as im:
                self.assertEqual(im.format, 'JPEG')
                self.assertEqual(im.size, size)
        self.assertEqual(sorted(p.suffix for p in self.output.iterdir()), ['.jpg', '.jpg'])
        for p, original in originals.items():
            self.assertEqual(p.read_bytes(), original)

    def test_auto_saves_png_even_without_upscaling(self):
        self.run_cli()
        with Image.open(self.first) as source, Image.open(self.output / 'first.png') as result:
            self.assertEqual(result.format, 'PNG')
            self.assertEqual(result.tobytes(), source.tobytes())

    def test_larger_images_are_not_downscaled(self):
        self.run_cli('--mode', 'text', '--upscale-to', '60')
        with Image.open(self.output / 'first.png') as im:
            self.assertEqual(im.size, (60, 45))
        with Image.open(self.output / 'second.png') as im:
            self.assertEqual(im.size, (80, 40))

    def test_existing_output_rejected_before_any_new_files(self):
        self.output.mkdir()
        target = self.output / 'second.png'
        target.write_bytes(b'existing result')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli()
        self.assertEqual(target.read_bytes(), b'existing result')
        self.assertFalse((self.output / 'first.png').exists())

    def test_duplicate_stems_rejected_before_creation(self):
        Image.new('L', (20, 20)).save(self.inputs / 'FIRST.png')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli('--image-format', 'jpeg')
        self.assertFalse(self.output.exists())

    def test_input_folder_cannot_overwrite_existing_source(self):
        original = self.second.read_bytes()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli(output=self.inputs)
        self.assertEqual(self.second.read_bytes(), original)

    def test_pdf_output_flags_rejected(self):
        for args in [('-o', str(self.root / 'bad.pdf')), ('--width', '1000'), ('--dpi', '144'), ('--no-fit',)]:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.run_cli(*args)
                self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
