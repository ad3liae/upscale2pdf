"""Selection tests need no model downloads or GPU: python -m unittest discover -s tests."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from manga_models import is_color_image, select_model
from upscale2pdf import ComicSR, upscale


class ColorDetectionTests(unittest.TestCase):
    def test_grayscale_and_rgb_grayscale(self):
        for mode, value in (("L", 100), ("LA", (100, 128)), ("RGB", (100, 100, 100))):
            with self.subTest(mode=mode):
                self.assertFalse(is_color_image(Image.new(mode, (100, 100), value)))

    def test_small_chroma_noise_is_monochrome(self):
        self.assertFalse(is_color_image(Image.new("RGB", (100, 100), (100, 105, 110))))

    def test_color_patch_on_otherwise_grayscale_page(self):
        im = Image.new("RGB", (100, 100), "white")
        im.paste((255, 0, 0), (10, 10, 20, 20))
        self.assertTrue(is_color_image(im))

    def test_invisible_color_does_not_count(self):
        im = Image.new("RGBA", (100, 100), (255, 0, 0, 0))
        im.paste((50, 50, 50, 255), (20, 20, 80, 80))
        self.assertFalse(is_color_image(im))
        im.putpixel((40, 40), (255, 0, 0, 255))
        self.assertFalse(is_color_image(im))  # below the minimum colored area

    def test_palette_color_is_detected(self):
        im = Image.new("P", (100, 100))
        im.putpalette([255, 0, 0] + [0] * 765)
        self.assertTrue(is_color_image(im))


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for scale in (2, 4):
            for height in (1200, 1300, 1600, 2048):
                (self.root / f'{scale}x_MangaJaNai_{height}p_V1_ESRGAN_70k.pth').touch()
            (self.root / f'{scale}x_IllustrationJaNai_V1_ESRGAN_120k.pth').touch()

    def select(self, color=False, height=1200, scale=2):
        return select_model(self.root, color=color, height=height, scale=scale)

    def test_height_uses_nearest_installed_variant_with_stable_tie(self):
        for source, expected in ((1199, 1200), (1250, 1200), (1270, 1300), (1700, 1600), (3000, 2048)):
            self.assertIn(f'_{expected}p_', self.select(height=source).name)

    def test_scale_selects_native_two_or_four(self):
        for factor, native in ((1.5, 2), (2, 2), (2.01, 4), (4, 4), (5, 4)):
            for color in (False, True):
                self.assertTrue(self.select(color=color, scale=factor).name.startswith(f'{native}x_'))

    def test_color_ignores_height_and_dat2(self):
        (self.root / '4x_IllustrationJaNai_V1_DAT2_190k.pth').touch()
        self.assertEqual(self.select(color=True, height=600, scale=4),
                         self.select(color=True, height=2400, scale=4))
        self.assertIn('IllustrationJaNai_V1_ESRGAN', self.select(color=True, scale=4).name)

    def test_missing_family_does_not_silently_choose_wrong_model(self):
        (self.root / '2x_IllustrationJaNai_V1_ESRGAN_120k.pth').unlink()
        with self.assertRaisesRegex(FileNotFoundError, '2x IllustrationJaNai'):
            self.select(color=True)

    def test_page_switches_models_and_reuses_consecutive_model(self):
        with patch('upscale2pdf.SR') as loader:
            loader.side_effect = lambda path, tile: FakeSR(path)
            runner = ComicSR(self.root, 256, scale=2)
            gray = Image.new('L', (80, 1200), 100)
            color = Image.new('RGB', gray.size, 'red')
            runner.run(gray)
            first = runner.sr
            runner.run(gray)
            self.assertIs(runner.sr, first)
            runner.run(color)
            self.assertIn('IllustrationJaNai', runner.sr.model_path.name)
            runner.run(gray)
            self.assertIn('MangaJaNai_1200p', runner.sr.model_path.name)
            self.assertEqual(loader.call_count, 3)

    def test_target_width_drives_model_scale(self):
        with patch('upscale2pdf.SR', side_effect=lambda path, tile: FakeSR(path)):
            runner = ComicSR(self.root, 256, target=1920)
            runner.run(Image.new('L', (800, 1200)))
            self.assertTrue(runner.sr.model_path.name.startswith('4x_'))

    def test_upscale_skips_pages_already_wide_enough(self):
        source = self.root / 'wide.png'
        Image.new('RGB', (2000, 10), 'red').save(source)
        runner = ComicSR(self.root, 256, target=1920)
        self.assertIsNone(upscale(source, 'comic', runner, target=1920))
        self.assertIsNone(runner.sr)


class FakeSR:
    def __init__(self, path):
        self.model_path = path

    def run(self, im):
        return im


if __name__ == '__main__':
    unittest.main()
