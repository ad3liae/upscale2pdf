"""Read PDF pages in display order, recovering the original image proportions."""
import io
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pikepdf
import pypdfium2 as pdfium
from PIL import Image


def _placements(page):
    """Follow actual drawing commands, including reused resources and nested forms."""
    images = []
    composite = False

    def walk(stream, resources, matrix, depth=0):
        nonlocal composite
        if depth > 16:
            raise ValueError("too many nested forms")
        states = []
        text_mode = 0
        white_fill = False
        previous = None
        for args, operator in pikepdf.parse_content_stream(stream):
            op = str(operator)
            if op == "q":
                states.append((matrix, text_mode, white_fill))
            elif op == "Q":
                matrix, text_mode, white_fill = states.pop()
            elif op == "cm":
                matrix = pikepdf.Matrix(*args) @ matrix
            elif op == "Do":
                obj = resources.XObject[args[0]]
                if obj.Subtype == "/Form":
                    local = pikepdf.Matrix(*obj.get("/Matrix", [1, 0, 0, 1, 0, 0]))
                    walk(obj, obj.get("/Resources", resources), local @ matrix, depth + 1)
                elif obj.Subtype == "/Image" and not obj.get("/ImageMask", False):
                    images.append((obj, matrix))
                else:
                    composite = True
            elif op == "Tr":
                text_mode = int(args[0])
            elif op in ("rg", "g", "k", "sc", "scn", "cs"):
                white_fill = (op in ("rg", "g") and all(v == 1 for v in args)) or (
                    op == "k" and all(v == 0 for v in args))
            elif op in ("Tj", "TJ", "'", '"') and text_mode != 3:
                composite = True
            elif op in ("f", "F", "f*") and not images and white_fill and previous == "re":
                # Print-to-PDF often paints a white paper rectangle under each scan.
                pass
            elif op in ("S", "s", "f", "F", "f*", "B", "B*", "b", "b*", "sh", "INLINE IMAGE"):
                composite = True
            previous = op

    walk(page, page.resources, pikepdf.Matrix().rotated(-page.rotation))
    return images, composite


def _orientation(matrix):
    """Discard placement scale/translation but honor quarter turns and reflections."""
    a, b, c, d, _, _ = matrix.shorthand
    t = Image.Transpose
    if abs(b) <= abs(a) * 1e-6 and abs(c) <= abs(d) * 1e-6 and a and d:
        if a > 0:
            return None if d > 0 else t.FLIP_TOP_BOTTOM
        return t.FLIP_LEFT_RIGHT if d > 0 else t.ROTATE_180
    if abs(a) <= abs(b) * 1e-6 and abs(d) <= abs(c) * 1e-6 and b and c:
        if b > 0:
            return t.ROTATE_90 if c < 0 else t.TRANSVERSE
        return t.ROTATE_270 if c > 0 else t.TRANSPOSE
    raise ValueError("skewed or non-right-angle image placement")


def _extract(obj, matrix):
    operation = _orientation(matrix)
    buf = io.BytesIO()
    pikepdf.PdfImage(obj).extract_to(stream=buf)
    buf.seek(0)
    with Image.open(buf) as im:
        # PDF orientation comes from the placement, not the JPEG's EXIF tag.
        if operation is None and im.getexif().get(274, 1) == 1:
            return buf.getvalue()
        result = im.transpose(operation) if operation is not None else im.copy()
        if result.mode in ("CMYK", "LAB"):
            result = result.convert("RGB")
        result.info.pop("exif", None)
        png = io.BytesIO()
        result.save(png, format="PNG")
        return png.getvalue()


def _area(placement):
    _, matrix = placement
    return abs(matrix.a * matrix.d - matrix.b * matrix.c)


class PdfInput:
    def __init__(self, path, mode, stack):
        self.path = path
        self.mode = mode
        self.stack = stack
        self.renderer = None
        try:
            self.pdf = stack.enter_context(pikepdf.open(path))
        except pikepdf.PasswordError as e:
            raise ValueError(f"{path}: password-protected PDF") from e
        except (pikepdf.PdfError, OSError) as e:
            raise ValueError(f"Cannot open PDF {path}: {e}") from e
        if not self.pdf.pages:
            raise ValueError(f"{path}: empty PDF")

    def render(self, index):
        if self.renderer is None:
            self.renderer = self.stack.enter_context(pdfium.PdfDocument(self.path))
        with closing(self.renderer[index]) as page:
            # Limit memory for large scans whose page dimensions are already in pixels.
            scale = min(2, 4096 / max(page.get_size()))
            with closing(page.render(scale=scale, draw_annots=True)) as bitmap:
                buf = io.BytesIO()
                bitmap.to_pil().save(buf, format="PNG")
                return buf.getvalue()

    def read(self, index):
        if self.mode == "render":
            return self.render(index)
        try:
            images, composite = _placements(self.pdf.pages[index])
            if not images:
                raise ValueError("no drawable image XObject")
            if self.mode == "auto" and (len(images) != 1 or composite):
                raise ValueError("multiple images, visible text or graphics")
            return _extract(*max(images, key=_area))
        except (pikepdf.PikepdfError, OSError, ValueError, NotImplementedError,
                KeyError, IndexError, TypeError, AttributeError) as e:
            if self.mode == "extract":
                raise
            print(f"  {self.path.name} page {index + 1}: rendering full page ({e})", file=sys.stderr)
            return self.render(index)


@dataclass
class PdfPage:
    """A lazy input with the same naming and reading interface as an image path."""
    document: PdfInput
    index: int

    @property
    def stem(self):
        return f"{self.document.path.stem}-{self.index + 1:04d}"

    @property
    def name(self):
        return f"{self.document.path.name} page {self.index + 1}"

    def __str__(self):
        return self.name

    def read_bytes(self):
        try:
            return self.document.read(self.index)
        except Exception as e:
            raise ValueError(f"{self.name}: {e}") from e


def expand_inputs(files: list[Path], mode, stack):
    """Expand explicit PDFs in place. Folder discovery remains images-only."""
    pages = []
    for path in files:
        if path.suffix.lower() != ".pdf":
            pages.append(path)
            continue
        document = PdfInput(path, mode, stack)
        pages.extend(PdfPage(document, i) for i in range(len(document.pdf.pages)))
    return pages
