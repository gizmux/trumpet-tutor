"""Assemble the offline web app into web/dist.

    python web/build.py --pyodide DIR --node-modules DIR

--pyodide       an unpacked Pyodide release (the folder holding pyodide.js)
--node-modules  node_modules with onnxruntime-web, verovio and pdfjs-dist
                (`npm ci` in web/)

homr (with its downloaded models, `homr --init`), musicxml, verovio and onnx
must be installed in the Python that runs this script. See .github/workflows/pages.yml.
"""

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

WEB = Path(__file__).resolve().parent
REPO = WEB.parent
APP = REPO / "app"

PY_PACKAGES = ["numpy", "opencv-python", "pillow", "typing-extensions"]
APP_MODULES = ["accidentals.py", "beaming.py", "fingering.py", "pieces.py", "rhythm.py"]
PYODIDE_CORE = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def pyodide_files(pyodide: Path, out: Path) -> None:
    lock = json.loads((pyodide / "pyodide-lock.json").read_text())["packages"]
    needed, todo = set(), list(PY_PACKAGES)
    while todo:
        name = todo.pop()
        if name not in needed:
            needed.add(name)
            todo.extend(lock[name]["depends"])
    for name in PYODIDE_CORE:
        copy(pyodide / name, out / "vendor/pyodide" / name)
    for name in sorted(needed):
        copy(pyodide / lock[name]["file_name"], out / "vendor/pyodide" / lock[name]["file_name"])


def python_bundle(out: Path) -> list[Path]:
    """Zip homr's code (not its models), musicxml and our modules."""
    import homr
    import musicxml

    homr_dir = Path(homr.__file__).parent
    models = sorted(homr_dir.rglob("*.onnx"))
    models = [m for m in models if "_fp16" not in m.name]
    if len(models) != 3:
        sys.exit(f"Expected homr's 3 fp32 models (run `homr --init`), found {[m.name for m in models]}")
    with zipfile.ZipFile(out / "py.zip", "w", zipfile.ZIP_DEFLATED) as z:
        musicxml_dir = Path(musicxml.__file__).parent
        for pkg in (homr_dir, musicxml_dir, musicxml_dir.parent / "tree"):
            for f in sorted(pkg.rglob("*")):
                if f.is_file() and f.suffix not in (".onnx", ".pyc", ".zip") and "__pycache__" not in f.parts:
                    z.write(f, f.relative_to(pkg.parent))
        for f in sorted((WEB / "py").rglob("*.py")):
            z.write(f, f.relative_to(WEB / "py"))
        for name in APP_MODULES:
            z.write(APP / name, name)
    return models


def shrink_model(src: Path, dst: Path) -> None:
    """Store the encoder's weights as 8-bit numbers (a quarter of the size).
    homr's decoder already ships that way. With it, the sample page and photo
    read exactly the same notes, rhythms included. Segnet stays full size:
    8-bit segnet lost a note on the sample photo in the browser."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.name.startswith("encoder"):
        quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
    else:
        copy(src, dst)
    print(f"{src.name}: {src.stat().st_size / 1e6:.0f} MB -> {dst.stat().st_size / 1e6:.0f} MB")


def fingering_chart(out: Path) -> None:
    """The fingering chart is the same for everyone, so draw it once here."""
    sys.path.insert(0, str(APP))
    from server import FINGERINGS, notes_svg, spellings  # noqa: E402

    chart = [{"names": spellings(m), "fingering": f, "svg": notes_svg(spellings(m))}
             for m, f in sorted(FINGERINGS.items())]
    (out / "chart.json").write_text(json.dumps(chart))


def icons(out: Path) -> None:
    from PIL import Image, ImageDraw

    for size, name in [(180, "apple-touch-icon.png"), (192, "icon-192.png"), (512, "icon-512.png")]:
        s = size / 512
        img = Image.new("RGB", (size, size), "#b8860b")
        d = ImageDraw.Draw(img)
        # Three valve buttons above a trumpet's lead pipe and bell.
        for i, x in enumerate((176, 256, 336)):
            d.rounded_rectangle([(x - 26) * s, 150 * s, (x + 26) * s, 300 * s], 16 * s, fill="#faf7f2")
            d.ellipse([(x - 38) * s, 112 * s, (x + 38) * s, 168 * s], fill="#faf7f2")
        d.rounded_rectangle([70 * s, 300 * s, 380 * s, 340 * s], 18 * s, fill="#faf7f2")
        d.polygon([(370 * s, 320 * s), (450 * s, 250 * s), (450 * s, 390 * s)], fill="#faf7f2")
        img.save(out / "icons" / name)


def manifest(out: Path, models: list[Path]) -> None:
    files = []
    for f in sorted(p for p in out.rglob("*") if p.is_file()):
        rel = f.relative_to(out).as_posix()
        if rel in ("sw.js", "assets.json", ".nojekyll") or rel.endswith(".map"):
            continue
        digest = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
        files.append({"path": rel, "size": f.stat().st_size, "hash": digest})
    version = hashlib.sha256("".join(f["hash"] for f in files).encode()).hexdigest()[:12]
    (out / "assets.json").write_text(json.dumps(
        {"version": version, "models": [m.name for m in models], "files": files}, indent=0))
    total = sum(f["size"] for f in files)
    print(f"{len(files)} files, {total / 1e6:.0f} MB, version {version}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pyodide", type=Path, required=True)
    ap.add_argument("--node-modules", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=WEB / "dist")
    args = ap.parse_args()
    out: Path = args.out
    shutil.rmtree(out, ignore_errors=True)
    (out / "icons").mkdir(parents=True)

    for name in ["index.html", "app.js", "py-worker.js", "ort-worker.js", "sw.js", "manifest.webmanifest"]:
        copy(WEB / name, out / name)
    nm = args.node_modules
    ort_dist = nm / "onnxruntime-web/dist"
    for name in ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]:
        copy(ort_dist / name, out / "vendor/ort" / name)
    copy(nm / "verovio/dist/verovio-toolkit-wasm.js", out / "vendor/verovio/verovio-toolkit-wasm.js")
    copy(nm / "jspdf/dist/jspdf.umd.min.js", out / "vendor/jspdf/jspdf.umd.min.js")
    for name in ["pdf.min.mjs", "pdf.worker.min.mjs"]:
        src = nm / "pdfjs-dist/legacy/build" / name
        copy(src if src.exists() else nm / "pdfjs-dist/build" / name, out / "vendor/pdfjs" / name)
    pyodide_files(args.pyodide, out)
    models = python_bundle(out)
    for m in models:
        shrink_model(m, out / "models" / m.name)
    fingering_chart(out)
    icons(out)
    (out / ".nojekyll").write_text("")
    manifest(out, models)


if __name__ == "__main__":
    main()
