"""
OCR a scanned traditional-Mongolian book (PDF or page images) end to end:

  1. take the page images (embedded scans of a PDF, or PNG/JPG files)
  2. cut the vertical columns and rotate them into lines   (cut_columns.py)
  3. recognise every line with the trained model           (ONNX engine, or kraken CLI for .safetensors)
  4. fix look-alike spellings (o/u, t/d, a/e ...)          (correct_text.py)
  5. write  <name>.txt  (plain text, one column per line, blank line between pages)
     and    <name>_rebuilt.pdf  (original layout, real text, chosen font)

Usage (inside WSL, kraken-env active):
  python ocr_book.py mongol_4pages.pdf --model mongol_0.mlmodel --font monbaiti.ttf \
         --lexicon lexicon.json --out test_out
"""
import argparse, json, subprocess, sys
from pathlib import Path

import cv2

from cut_columns import ink_mask, find_columns, imread_u, imwrite_u
from brackets import fix_brackets


def page_images(src, workdir):
    src = Path(src)
    if src.suffix.lower() != ".pdf":
        return [src]
    import fitz  # pymupdf
    out = []
    doc = fitz.open(src)
    for i, page in enumerate(doc):
        imgs = page.get_images(full=True)
        if len(imgs) == 1:   # plain scan: take the embedded image at full resolution
            pix = fitz.Pixmap(doc, imgs[0][0])
            if pix.alpha:
                pix = fitz.Pixmap(pix, 0)              # drop alpha
            if pix.n >= 4:
                pix = fitz.Pixmap(fitz.csRGB, pix)     # CMYK -> RGB
        else:
            # several layers (compressed scans keep text and background apart)
            # or no image: render the page as the reader sees it
            pix = page.get_pixmap(dpi=300)
        p = workdir / f"page_{i + 1:04d}.png"
        pix.save(p)
        out.append(p)
    return out


def cut_page(img_path, workdir):
    bgr = imread_u(img_path)
    boxes = find_columns(ink_mask(bgr))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    layout = {"image": str(Path(img_path).resolve()), "width": bgr.shape[1],
              "height": bgr.shape[0], "columns": []}
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        m = 8
        crop = gray[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
        line = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        name = f"{Path(img_path).stem}_l{k + 1:03d}.png"
        imwrite_u(workdir / name, line)
        layout["columns"].append({"file": name, "box": [int(x0), int(y0), int(x1), int(y1)], "text": ""})
    return layout


_ENGINE = {}


class Standard:
    """Spelling list (status=apply) + unicode_rules + vowel-harmony suffixes."""
    def __init__(self, csv_path):
        from apply_spelling import Speller
        from suffix_rules import fix_suffixes
        self.sp, self.fs = Speller(str(csv_path)), fix_suffixes
        self.changed = self.total = self.unknown = 0

    def fix(self, line):
        self.total += len(line.split())
        before = self.sp.changed
        out, k = self.fs(self.sp.fix(line))
        self.changed += self.sp.changed - before + k
        return out


def writes_nnbsp(model):
    """True if the model can output the suffix space itself (v4b and later): then the
    spellchecker must not turn normal spaces into NNBSP."""
    codec = Path(str(model)).with_suffix(".codec.json")
    try:
        return any(s == "\u202f" for _, s in json.loads(codec.read_text(encoding="utf-8"))["l2c"])
    except Exception:
        return False


def recognise(layout, workdir, model, device):
    if not layout["columns"]:
        return
    if str(model).lower().endswith(".onnx"):        # Windows / no-Kraken path
        from PIL import Image
        from ocr_engine import Recognizer
        rec = _ENGINE.get(model) or _ENGINE.setdefault(model, Recognizer(model))
        for c in layout["columns"]:
            with Image.open(workdir / c["file"]) as im:
                c["text"] = rec.recognize(im)
        return
    args = ["kraken", "-d", device]
    for c in layout["columns"]:
        img = workdir / c["file"]
        args += ["-i", str(img), str(img.with_suffix(".txt"))]
    args += ["ocr", "-m", str(model), "--no-segmentation", "--no-reorder"]   # reordering drops the MVS
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("kraken failed:\n" + r.stdout[-2000:] + r.stderr[-3000:])
    for c in layout["columns"]:
        t = (workdir / c["file"]).with_suffix(".txt")
        c["text"] = t.read_text(encoding="utf-8").strip() if t.exists() else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="PDF or page image")
    ap.add_argument("--model", required=True)
    ap.add_argument("--font", required=True, help="Mongolian Baiti: used by the spellchecker's shape keys")
    ap.add_argument("--pdf-font", default=None, help="font for the rebuilt PDF (default: --font)")
    ap.add_argument("--lexicon", default=None, help="lexicon.json for spelling correction (optional)")
    ap.add_argument("--out", default="ocr_out")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-pdf", action="store_true", help="only write the .txt")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    work = out / "work"; work.mkdir(exist_ok=True)
    corr = None
    if a.lexicon:
        spelling = Path(__file__).resolve().parent.parent / "data" / "mongol_spelling_changes.csv"
        if writes_nnbsp(a.model) and spelling.exists():
            # v4b and later: one standard spelling per word (spelling list + look-alike rules),
            # then case suffixes by vowel harmony. Measured best for these models.
            corr = Standard(spelling)
        else:
            from correct_text import Corrector
            corr = Corrector(a.lexicon, a.font, join=False if writes_nnbsp(a.model) else None)

    stem = Path(a.source).stem
    layouts, pages_txt = [], []
    for i, img in enumerate(page_images(a.source, work)):
        lay = cut_page(img, work)
        recognise(lay, work, a.model, a.device)
        for c in lay["columns"]:
            c["raw"] = c["text"]
            if corr:
                c["text"] = corr.fix(c["text"])
            c["text"] = fix_brackets(c["text"])        # 《 60 ) -> ( 60 )
        lp = work / f"{Path(img).stem}_layout.json"
        lp.write_text(json.dumps(lay, ensure_ascii=False, indent=1), encoding="utf-8")
        layouts.append(lp)
        pages_txt.append("\n".join(c["text"] for c in lay["columns"]))
        print(f"page {i + 1}: {len(lay['columns'])} columns")

    (out / f"{stem}.txt").write_text("\n\n".join(pages_txt) + "\n", encoding="utf-8")
    if corr:
        print(f"spelling: {corr.changed} of {corr.total} words corrected, {corr.unknown} not in lexicon")
    if not a.no_pdf:
        r = subprocess.run([sys.executable, str(Path(__file__).with_name("rebuild_pdf.py")),
                            *map(str, layouts), "--font", a.pdf_font or a.font,
                            "--out", str(out / f"{stem}_rebuilt.pdf")])
        if r.returncode != 0:      # keep the recognised text even if the PDF step fails
            print("rebuilt PDF failed (see the message above); the text file is fine")
    print("done:", out)


if __name__ == "__main__":
    main()
