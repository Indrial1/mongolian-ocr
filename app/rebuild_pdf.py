"""
Rebuild scanned Mongolian pages as a PDF with real (selectable) vertical text.

For every page:
  1. the printed text is erased from the scan (inpainting) -> background keeps
     paper colour, pictures and decorations;
  2. the OCR text of each column is placed at the column's original position,
     vertical, columns left -> right, in the chosen font (shrunk to fit if needed);
  3. Chrome prints everything to one PDF.

Input: the *_layout.json files written by cut_columns.py, with "text" filled in
for each column (by the OCR step). With --placeholder, columns are filled with
sentences from a text file instead (to test the layout before OCR exists).

Usage:
  python rebuild_pdf.py cut/*_layout.json --font monbaiti.ttf --out book.pdf
  python rebuild_pdf.py cut/*_layout.json --font monbaiti.ttf --out demo.pdf --placeholder Mongolian_SentenceDatabase.txt
"""
import argparse, base64, html, json, random, sys
from pathlib import Path

import cv2
import numpy as np

from cut_columns import ink_mask, imread_u


def erase_text(bgr, boxes):
    ink = ink_mask(bgr)
    mask = np.zeros(ink.shape, np.uint8)
    for x0, y0, x1, y1 in boxes:
        m = 6
        mask[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m] = ink[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    out = bgr.copy()
    for x0, y0, x1, y1 in boxes:          # inpaint box by box (fast, local)
        m = 20
        ys, xs = slice(max(0, y0 - m), y1 + m), slice(max(0, x0 - m), x1 + m)
        out[ys, xs] = cv2.inpaint(bgr[ys, xs], mask[ys, xs], 5, cv2.INPAINT_TELEA)
    return out


def page_html(layout, bg_jpg, placeholder_words, rng):
    W, H = layout["width"], layout["height"]
    cols = []
    for c in layout["columns"]:
        x0, y0, x1, y1 = c["box"]
        text = c.get("text", "")
        fill = ""
        if placeholder_words:
            i = rng.randrange(len(placeholder_words) - 60)
            fill = " ".join(placeholder_words[i:i + 60])
        cols.append(
            f'<div class="col" data-fill="{int(bool(placeholder_words))}" '
            f'style="left:{x0 / W * 100:.3f}%;top:{y0 / H * 100:.3f}%;'
            f'width:{(x1 - x0) / W * 100:.3f}%;height:{(y1 - y0) / H * 100:.3f}%">'
            f'{html.escape(fill or text)}</div>')
    b64 = base64.b64encode(bg_jpg).decode()
    return (f'<section class="page" style="background-image:url(data:image/jpeg;base64,{b64})">'
            + "".join(cols) + "</section>")


FIT_JS = """
() => {
  for (const el of document.querySelectorAll('.col')) {
    const w = el.clientWidth, h = el.clientHeight;
    let fs = w * 0.72;
    el.style.fontSize = fs + 'px';
    if (el.dataset.fill === '1') {               // placeholder: drop words until it fits
      let words = el.textContent.split(' ');
      while (words.length > 1 && el.scrollHeight > h + 1) { words.pop(); el.textContent = words.join(' '); }
    } else {                                     // real text: shrink the font until it fits
      while (fs > 4 && el.scrollHeight > h + 1) { fs *= 0.96; el.style.fontSize = fs + 'px'; }
    }
  }
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layouts", nargs="+")
    ap.add_argument("--font", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--placeholder", default=None, help="text file for dummy text (layout test)")
    ap.add_argument("--chrome", default=None)
    a = ap.parse_args()

    rng = random.Random(0)
    words = []
    if a.placeholder:
        for line in open(a.placeholder, encoding="utf-8"):
            words += line.split()

    pages = []
    for lp in sorted(a.layouts):
        layout = json.loads(Path(lp).read_text(encoding="utf-8"))
        bgr = imread_u(layout["image"])
        clean = erase_text(bgr, [c["box"] for c in layout["columns"]])
        ok, jpg = cv2.imencode(".jpg", clean, [cv2.IMWRITE_JPEG_QUALITY, 88])
        pages.append(page_html(layout, jpg.tobytes(), words, rng))
        print("page", lp)

    font_url = Path(a.font).resolve().as_uri()
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@font-face {{ font-family: mb; src: url("{font_url}"); }}
@page {{ size: A4; margin: 0; }}
html, body {{ margin: 0; }}
.page {{ position: relative; width: 210mm; height: 297mm; background-size: 100% 100%;
        page-break-after: always; overflow: hidden; }}
.col {{ position: absolute; writing-mode: vertical-lr; font-family: mb, "Times New Roman", serif;
       white-space: nowrap; line-height: 1.15; color: #111; overflow: visible; }}
</style></head><body>{''.join(pages)}</body></html>"""
    tmp = Path(a.out).with_suffix(".html")
    tmp.write_text(doc, encoding="utf-8")

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sys.exit("rebuilt PDF needs the playwright package: run Setup.bat again "
                 "(or .venv\\Scripts\\python -m pip install playwright)")
    with sync_playwright() as p:
        b, errors = None, []
        # Microsoft Edge comes with Windows, Chrome is often there too: no browser download needed.
        tries = [{"executable_path": a.chrome}] if a.chrome else []
        tries += [{"channel": "msedge"}, {"channel": "chrome"}, {}]
        for kw in tries:
            try:
                b = p.chromium.launch(**kw)
                break
            except Exception as e:
                errors.append(f"{kw or 'bundled chromium'}: {str(e).splitlines()[0]}")
        if b is None:
            sys.exit("no browser found for the rebuilt PDF (needs Microsoft Edge or Chrome):\n  "
                     + "\n  ".join(errors))
        pg = b.new_page()
        pg.goto(tmp.resolve().as_uri())
        pg.evaluate("document.fonts.ready")
        pg.evaluate(FIT_JS)
        pg.pdf(path=a.out, prefer_css_page_size=True, print_background=True)
        b.close()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
