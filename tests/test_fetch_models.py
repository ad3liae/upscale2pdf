"""fetch_models tests run offline with file:// URLs: python -m unittest discover -s tests."""
import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import fetch_models


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.models = self.root / "models"

    def tearDown(self):
        self.tmp.cleanup()

    def serve(self, name: str, data: bytes) -> str:
        p = self.root / name
        p.write_bytes(data)
        return p.as_uri()

    def test_file_download_verified(self):
        data = b"weights"
        url = self.serve("w.pth", data)
        dest = self.root / "out.pth"
        fetch_models.download(url, dest, sha(data))
        self.assertEqual(dest.read_bytes(), data)

    def test_hash_mismatch_leaves_nothing(self):
        url = self.serve("w.pth", b"tampered")
        dest = self.root / "out.pth"
        with self.assertRaises(ValueError):
            fetch_models.download(url, dest, sha(b"weights"))
        self.assertFalse(dest.exists())
        self.assertFalse(dest.with_name("out.pth.part").exists())

    def test_missing_hash_is_refused(self):
        with self.assertRaises(ValueError):
            fetch_models.download(self.serve("w.pth", b"x"), self.root / "o", "")

    def test_zip_extracts_pth_flat_and_safely(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("Models/2x_MangaJaNai_1200p_V1_ESRGAN_70k.pth", b"a")
            z.writestr("../evil.pth", b"b")
            z.writestr("Models/readme.txt", b"c")
            z.writestr("Models/sub/", b"")
        zp = self.root / "m.zip"
        zp.write_bytes(buf.getvalue())
        self.models.mkdir()
        added = fetch_models.extract_pth(zp, self.models)
        self.assertEqual(sorted(added), ["2x_MangaJaNai_1200p_V1_ESRGAN_70k.pth", "evil.pth"])
        self.assertEqual(sorted(p.name for p in self.models.iterdir()), sorted(added))
        self.assertFalse((self.root / "evil.pth").exists())
        # second run keeps existing files
        self.assertEqual(fetch_models.extract_pth(zp, self.models), [])

    def test_main_fetches_group_once(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("2x_IllustrationJaNai_V1_ESRGAN_120k.pth", b"i")
        data = buf.getvalue()
        sources = {
            "IllustrationJaNai_V1_ModelsOnly.zip": dict(
                kind="zip", url=self.serve("i.zip", data), sha256=sha(data), size=0, license="x"),
            "RealESRGAN_x4plus.pth": dict(
                kind="file", url=self.serve("p.pth", b"p"), sha256=sha(b"p"), size=0, license="x"),
        }
        groups = {"comic": ["IllustrationJaNai_V1_ModelsOnly.zip"], "photo": ["RealESRGAN_x4plus.pth"]}
        with patch.dict(fetch_models.SOURCES, sources, clear=True), \
                patch.dict(fetch_models.GROUPS, groups, clear=True), \
                patch("sys.stdout", io.StringIO()):
            self.assertEqual(fetch_models.main(["all", "--model-dir", str(self.models)]), 0)
            self.assertTrue(fetch_models.installed("IllustrationJaNai_V1_ModelsOnly.zip", self.models))
            self.assertTrue(fetch_models.installed("RealESRGAN_x4plus.pth", self.models))
            out = io.StringIO()
            with patch("sys.stdout", out):
                fetch_models.main(["all", "--model-dir", str(self.models)])
            self.assertIn("already installed", out.getvalue())
        self.assertEqual(sorted(p.name for p in self.models.iterdir()),
                         ["2x_IllustrationJaNai_V1_ESRGAN_120k.pth", "RealESRGAN_x4plus.pth"])

    def test_every_source_is_https_and_grouped(self):
        grouped = {n for names in fetch_models.GROUPS.values() for n in names}
        self.assertEqual(grouped, set(fetch_models.SOURCES))
        for src in fetch_models.SOURCES.values():
            self.assertTrue(src["url"].startswith("https://"))


if __name__ == "__main__":
    unittest.main()
