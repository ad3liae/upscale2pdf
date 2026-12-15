"""Rebuild from stored images, not the distorted dimensions of the PDF page."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import img2pdf
import pikepdf
from PIL import Image

from upscale2pdf import main


def encoded(size, color, fmt="JPEG"):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, fmt)
    return buf.getvalue()


class PdfInputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "Book.PDF"
        self.output = self.root / "result.pdf"
        self.folder = self.root / "pages"
        self.red = encoded((80, 40), "red")
        self.blue = encoded((40, 60), "blue")
        self.source.write_bytes(img2pdf.convert(self.red, self.blue))

    def cli(self, *args):
        argv = ["upscale2pdf.py", str(self.source), *map(str, args)]
        self.errors = io.StringIO()
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(self.errors):
            main()

    def edit(self):
        return pikepdf.open(self.source, allow_overwriting_input=True)

    def test_stretched_pages_use_native_ratio_and_keep_jpegs_in_order(self):
        with self.edit() as pdf:
            for pg in pdf.pages:
                pg.MediaBox = [0, 0, 150, 300]
                pg.Contents = pdf.make_stream(b"q 150 0 0 300 0 0 cm /Im0 Do Q")
            # Unused resources must not count as pages or confuse image selection.
            pdf.pages[1].Resources.XObject.Unused = pdf.pages[0].Resources.XObject.Im0
            pdf.pages.append(pdf.pages[0])
            pdf.save(self.source)
        original = self.source.read_bytes()
        self.cli("-o", self.output, "--width", "240")
        self.assertEqual(original, self.source.read_bytes())
        with pikepdf.open(self.output) as pdf:
            self.assertEqual([list(p.mediabox) for p in pdf.pages],
                             [[0, 0, 240, 120], [0, 0, 240, 360], [0, 0, 240, 120]])
            self.assertEqual([p.Resources.XObject.Im0.read_raw_bytes() for p in pdf.pages],
                             [self.red, self.blue, self.red])

    def test_rotation_and_flipped_placement_with_png_output(self):
        image = Image.new("RGB", (60, 30), "red")
        image.paste("blue", (0, 0, 30, 30))
        buf = io.BytesIO()
        image.save(buf, "PNG")
        with pikepdf.open(io.BytesIO(img2pdf.convert(buf.getvalue(), buf.getvalue()))) as pdf:
            pdf.pages[0].Rotate = 90
            pdf.pages[1].Contents = pdf.make_stream(b"q -90 0 0 90 90 0 cm /Im0 Do Q")
            pdf.save(self.source)
        self.cli("--output-dir", self.folder)
        for i, op in enumerate([Image.Transpose.ROTATE_270, Image.Transpose.FLIP_LEFT_RIGHT], 1):
            with Image.open(self.folder / f"Book-{i:04d}.png") as out:
                self.assertEqual(out.size, image.transpose(op).size)
                self.assertEqual(out.tobytes(), image.transpose(op).tobytes())

    def test_printed_scan_ignores_white_paper_and_double_flip_but_render_keeps_layout(self):
        with self.edit() as pdf:
            pg = pdf.pages[0]
            pg.MediaBox = [0, 0, 100, 140]
            pg.Contents = pdf.make_stream(
                b"1 0 0 -1 0 140 cm q 1 1 1 rg 0 0 100 140 re f Q "
                b"q 15 20 70 100 re W n 70 0 0 -100 15 120 cm /Im0 Do Q")
            pdf.save(self.source)
        self.cli("-o", self.output)
        with pikepdf.open(self.output) as pdf:
            self.assertEqual(pdf.pages[0].Resources.XObject.Im0.read_raw_bytes(), self.red)
            self.assertEqual(list(pdf.pages[0].mediabox), [0, 0, 80, 40])
        self.cli("--output-dir", self.folder, "--pdf-input", "render")
        with Image.open(self.folder / "Book-0001.png") as im:
            self.assertEqual(im.size, (200, 280))
            self.assertEqual(im.getpixel((0, 0)), (255, 255, 255))
            self.assertLess(im.getpixel((100, 140))[1], 15)

    def test_composite_and_blank_pages_remain_in_place(self):
        with self.edit() as pdf:
            pg = pdf.pages[0]
            pg.MediaBox = [0, 0, 80, 40]
            pg.Resources.XObject.Other = pdf.pages[1].Resources.XObject.Im0
            pg.Contents = pdf.make_stream(b"q 40 0 0 40 0 0 cm /Im0 Do Q "
                                          b"q 40 0 0 40 40 0 cm /Other Do Q")
            pdf.add_blank_page(page_size=(60, 90))
            pdf.save(self.source)
        self.cli("--output-dir", self.folder)
        self.assertIn("rendering full page", self.errors.getvalue())
        with Image.open(self.folder / "Book-0001.png") as out:
            self.assertEqual(out.size, (160, 80))
            self.assertGreater(out.getpixel((40, 40))[0], 240)
            self.assertGreater(out.getpixel((120, 40))[2], 240)
        with Image.open(self.folder / "Book-0003.png") as out:
            self.assertEqual(out.size, (120, 180))
            self.assertEqual(out.getpixel((5, 5)), (255, 255, 255))
        with self.assertRaises(SystemExit):
            self.cli("--pdf-input", "extract", "-o", self.output)
        self.assertIn("page 3", self.errors.getvalue())
        self.assertFalse(self.output.exists())

    def test_extract_uses_display_area_and_form_transform(self):
        with self.edit() as pdf:
            pg = pdf.pages[0]
            form = pdf.make_stream(b"q 0 100 -80 0 80 0 cm /Main Do Q")
            form.Subtype = pikepdf.Name.Form
            form.BBox = [0, 0, 80, 100]
            form.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(
                Main=pdf.pages[1].Resources.XObject.Im0))
            pg.Resources.XObject.Fm = form
            pg.Contents = pdf.make_stream(b"q 5 0 0 5 0 0 cm /Im0 Do Q /Fm Do")
            pdf.save(self.source)
        self.cli("--pdf-input", "extract", "--output-dir", self.folder)
        with Image.open(self.folder / "Book-0001.png") as out:
            self.assertEqual(out.size, (60, 40))
            self.assertGreater(out.getpixel((0, 0))[2], 240)

    def test_mixed_inputs_follow_existing_upscale_and_jpeg_options(self):
        extra = self.root / "extra.png"
        extra.write_bytes(encoded((110, 50), "green", "PNG"))
        self.cli(extra, "--mode", "text", "--upscale-to", "100", "--image-format", "jpeg",
                 "--output-dir", self.folder)
        for name, size in [("Book-0001", (100, 50)), ("Book-0002", (100, 150)), ("extra", (110, 50))]:
            with Image.open(self.folder / (name + ".jpg")) as im:
                self.assertEqual(im.size, size)

    def test_reject_overwriting_input_and_existing_image(self):
        original = self.source.read_bytes()
        with self.assertRaises(SystemExit):
            self.cli("-o", self.source)
        self.assertEqual(self.source.read_bytes(), original)
        self.folder.mkdir()
        (self.folder / "Book-0002.png").write_bytes(b"existing")
        with self.assertRaises(SystemExit):
            self.cli("--output-dir", self.folder)
        self.assertFalse((self.folder / "Book-0001.png").exists())

    def test_invalid_pdf_has_useful_error(self):
        self.source.write_bytes(b"not a pdf")
        with self.assertRaises(SystemExit):
            self.cli("-o", self.output)
        self.assertIn("Cannot open PDF", self.errors.getvalue())
        self.assertFalse(self.output.exists())
