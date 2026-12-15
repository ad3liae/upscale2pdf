"""Removed modes keep old command lines working: --mode fsr runs as edge with a note."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import upscale2pdf


class RemovedFsrModeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        Image.new('RGB', (40, 30), 'red').save(self.root / 'a.png')

    def test_fsr_runs_as_edge_and_ignores_old_options(self):
        argv = ['upscale2pdf.py', str(self.root / 'a.png'), '--output-dir', str(self.root / 'out'),
                '--mode', 'fsr', '--scale', '2', '--fsr-cli', 'x.exe', '--fsr-sharpness', '0.5']
        err = io.StringIO()
        with patch.object(sys, 'argv', argv), patch('upscale2pdf.upscale', wraps=upscale2pdf.upscale) as up, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            upscale2pdf.main()
        self.assertEqual(up.call_args.args[1], 'edge')
        self.assertIn('--mode fsr was removed', err.getvalue())
        self.assertIn('ignored', err.getvalue())
        with Image.open(self.root / 'out' / 'a.png') as im:
            self.assertEqual(im.size, (80, 60))

    def test_fsr_is_not_advertised(self):
        self.assertNotIn('fsr', upscale2pdf.MODES)
        out = io.StringIO()
        with patch.object(sys, 'argv', ['upscale2pdf.py', '-h']), contextlib.redirect_stdout(out), \
                self.assertRaises(SystemExit):
            upscale2pdf.main()
        self.assertNotIn('fsr', out.getvalue())


if __name__ == '__main__':
    unittest.main()
