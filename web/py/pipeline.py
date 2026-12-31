"""The Trumpet Tutor pipeline, run in the browser by py-worker.js.

Same steps as app/server.py: homr reads the notes, the page is split into
pieces, then fingerings, beams and accidentals are added. Drawing the score
with Verovio happens in the page (app.js).
"""

import io
import sys
import types
import xml.etree.ElementTree as ET
from concurrent.futures import Future
from pathlib import Path

from PIL import Image, ImageOps

# homr reads titles with rapidocr in a background thread; neither is available
# in the browser, so pieces get numbered titles instead.
_titles = types.ModuleType("homr.title_detection")


def _detect_title(debug, top_staff) -> Future:
    done: Future = Future()
    done.set_result("")
    return done


_titles.detect_title = _detect_title
_titles.download_ocr_weights = lambda: None
sys.modules["homr.title_detection"] = _titles

import homr.segmentation.inference_segnet as segnet  # noqa: E402
from homr.main import ProcessingConfig, process_image  # noqa: E402

# homr runs 8 image tiles through its first network at once, which only pays
# off on a GPU. One at a time keeps the phone's memory use far lower.
_segnet_inference = segnet.inference


def _one_tile_at_a_time(*args, **kwargs):
    kwargs["batch_size"] = 1
    return _segnet_inference(*args, **kwargs)


segnet.inference = _one_tile_at_a_time
from homr.music_xml_generator import XmlGeneratorArguments  # noqa: E402

from accidentals import add_accidentals  # noqa: E402
from beaming import add_beams  # noqa: E402
from fingering import FINGERINGS, annotate_musicxml  # noqa: E402
import pieces  # noqa: E402
from rhythm import fix_stray_dots  # noqa: E402

pieces.read_title = lambda page, top, bottom: None

WORK = Path("/tmp/work")


class NoMusicFound(Exception):
    pass


def tidy(xml_text: str) -> str:
    """Fix stray dots, beam the short notes, mark accidentals, name the part."""
    root = ET.fromstring(xml_text)
    fix_stray_dots(root)
    add_beams(root)
    add_accidentals(root)
    for name in root.iter("part-name"):
        name.text = ""
    for name in root.iter("instrument-name"):
        name.text = "Trumpet in Bb"
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def recognize(image: Path) -> list[str]:
    for old in image.parent.glob(image.stem + ".*"):
        if old != image:
            old.unlink()
    config = ProcessingConfig(False, False, True, False, -1, False, False, False)
    try:
        process_image(str(image), config, XmlGeneratorArguments(False, None, None))
    except Exception as e:
        raise NoMusicFound(str(e)) from e
    xml_path = image.with_suffix(".musicxml")
    if not xml_path.exists():
        raise NoMusicFound("no MusicXML written")
    return pieces.split_pieces(xml_path.read_text(), image, image.with_suffix(".txt"))


def read_page(data, page: int, mode: str, first_number: int) -> list[dict]:
    """One page image (any format PIL reads) -> the pieces on it, fingered."""
    if hasattr(data, "to_bytes"):  # a JavaScript Uint8Array
        data = data.to_bytes()
    WORK.mkdir(parents=True, exist_ok=True)
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    path = WORK / f"page-{page}.png"
    img.save(path)
    found = []
    for piece in recognize(path):
        xml, notes = annotate_musicxml(tidy(piece), mode)
        title = ET.fromstring(xml).findtext("work/work-title") or f"Piece {first_number + len(found)}"
        found.append({"title": title, "page": page, "musicxml": xml, "notes": notes})
    return found


def fingerings() -> dict[int, str]:
    return dict(FINGERINGS)
