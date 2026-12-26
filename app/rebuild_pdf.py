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
    """Remove the printed text inside the column boxes and fill the holes with the
    paper behind it: smooth colour (pixel by pixel, keeps gradients) plus paper grain.

    Text pixels = everything clearly darker than the local paper, so punctuation
    dots and the grey anti-aliased edges of letters go too (not only big letters)."""
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    region = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in boxes:
        m = 10
        region[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m] = 255
    if not region.any():
        return bgr.copy()
    # local paper brightness: max filter removes dark strokes, blur smooths it
    k = max(9, int(np.median([b[2] - b[0] for b in boxes]) * 0.6)) | 1
    paper = cv2.GaussianBlur(cv2.dilate(gray, np.ones((k, k), np.uint8)), (0, 0), k / 2)
    dark = (gray.astype(np.int16) < paper.astype(np.int16) - 18).astype(np.uint8) * 255
    mask = cv2.bitwise_and(cv2.dilate(dark, np.ones((5, 5), np.uint8)), region)

    # paper colour: inpaint a 1/4-size copy (fast, smooth), scale back up
    f = 4
    small = cv2.resize(bgr, (W // f, H // f), interpolation=cv2.INTER_AREA)
    msmall = cv2.dilate(cv2.resize(mask, (W // f, H // f), interpolation=cv2.INTER_AREA), np.ones((3, 3), np.uint8))
    msmall = (msmall > 0).astype(np.uint8) * 255
    fill = cv2.inpaint(small, msmall, 3, cv2.INPAINT_TELEA)
    fill = cv2.GaussianBlur(cv2.resize(fill, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), 2)

    # paper grain: same noise level as the clean paper around the columns
    near = cv2.bitwise_and(cv2.dilate(region, np.ones((41, 41), np.uint8)), cv2.bitwise_not(cv2.dilate(dark, np.ones((9, 9), np.uint8))))
    diff = bgr.astype(np.float32) - fill.astype(np.float32)
    sel = near > 0
    sd = diff[sel].std(axis=0) if sel.sum() > 500 else np.array([3.0, 3.0, 3.0])
    sd = np.clip(sd, 0, 12)
    noise = np.random.default_rng(0).normal(0, 1, bgr.shape).astype(np.float32) * sd
    noise = cv2.GaussianBlur(noise, (0, 0), 0.7)
    filled = np.clip(fill.astype(np.float32) + noise, 0, 255)

    # soft edge so no outline shows where the text was
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1.5)[..., None]
    alpha = np.clip(alpha * 1.6, 0, 1)
    return (bgr.astype(np.float32) * (1 - alpha) + filled * alpha).astype(np.uint8)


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
    pw, ph = page_mm(W, H)
    name = f"p{page_html.n}"; page_html.n += 1
    rule = f"@page {name} {{ size: {pw:.1f}mm {ph:.1f}mm; margin: 0; }}"
    return rule, (f'<section class="page" style="page:{name};width:{pw:.1f}mm;height:{ph:.1f}mm;'
                  f'background-image:url(data:image/jpeg;base64,{b64})">' + "".join(cols) + "</section>")


page_html.n = 0


def page_mm(W, H):
    """Page size with the scan's own proportions (A4 width for portrait pages,
    A4 height-width for landscape ones), so nothing is stretched."""
    if W <= H:
        return 210.0, 210.0 * H / W
    return 297.0, 297.0 * H / W


FIT_JS = """
() => {
  // 1) largest font size at which each column's text fits its box
  const cols = [...document.querySelectorAll('.col')];
  const fit = new Map();
  for (const el of cols) {
    const w = el.clientWidth, h = el.clientHeight;
    let fs = w * 0.72;
    el.style.fontSize = fs + 'px';
    if (el.dataset.fill === '1') {               // placeholder: drop words until it fits
      let words = el.textContent.split(' ');
      while (words.length > 1 && el.scrollHeight > h + 1) { words.pop(); el.textContent = words.join(' '); }
    } else {
      while (fs > 4 && el.scrollHeight > h + 1) { fs *= 0.97; el.style.fontSize = fs + 'px'; }
    }
    fit.set(el, {fs, start: w * 0.72, w, page: el.parentElement});
  }
  // 2) columns of one text block share one size: neighbours on the same page with a
  //    similar width get the median size of the full columns (short last lines of a
  //    paragraph no longer come out bigger). Never larger than a column's own fit.
  const groups = [];
  for (const el of cols) {
    const f = fit.get(el);
    let g = groups.find(g => g.page === f.page && Math.abs(g.w - f.w) < 0.25 * g.w);
    if (!g) { g = {page: f.page, w: f.w, els: []}; groups.push(g); }
    g.els.push(el);
  }
  for (const g of groups) {
    const full = g.els.map(e => fit.get(e)).filter(f => f.fs < f.start * 0.995).map(f => f.fs).sort((a, b) => a - b);
    const all = g.els.map(e => fit.get(e).fs).sort((a, b) => a - b);
    const pick = full.length ? full : all;
    const target = pick[Math.floor(pick.length / 2)];
    for (const el of g.els) {
      // same size as the neighbours; a column with more text is squeezed lengthwise
      // (up to 30 %) instead of getting a smaller font, which shows much less
      el.style.fontSize = target + 'px';
      const h = el.clientHeight, need = el.scrollHeight;
      if (need > h + 1) {
        let r = h / need;
        if (r < 0.7) { el.style.fontSize = (target * r / 0.7) + 'px'; r = 0.7; }
        el.style.transformOrigin = 'top left';
        el.style.transform = 'scaleY(' + r.toFixed(3) + ')';
        el.style.height = (h / r) + 'px';
      }
      el.dataset.fs = el.style.fontSize; el.dataset.sq = el.style.transform || '';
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
@page {{ margin: 0; }}
{chr(10).join(r for r, _ in pages)}
html, body {{ margin: 0; }}
.page {{ position: relative; background-size: 100% 100%;
        page-break-after: always; overflow: hidden; }}
.col {{ position: absolute; writing-mode: vertical-lr; font-family: mb, "Times New Roman", serif;
       white-space: nowrap; line-height: 1.15; color: #111; overflow: visible; }}
</style></head><body>{''.join(h for _, h in pages)}</body></html>"""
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
