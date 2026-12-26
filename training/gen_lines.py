"""
Generate synthetic training lines for traditional-Mongolian OCR.

Each line is rendered horizontally in Mongolian Baiti (the same as a vertical
column rotated 90 deg counter-clockwise), made to look like a scan, and saved
as  line_000001.png  +  line_000001.gt.txt  (Kraken / ketos format).

Rendering is done with headless Chromium (Playwright), so Mongolian shaping
(initial/medial/final forms, FVS, NNBSP suffixes) is done by HarfBuzz exactly
as in a browser.

Usage:
  pip install playwright pillow numpy
  playwright install chromium
  python gen_lines.py --text Mongolian_SentenceDatabase.txt --font monbaiti.ttf --out lines --n 1000
"""
import argparse, html, io, random, re, unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

MONG = re.compile(r"[᠀-᢯]")
PUA = re.compile(r"[-]")


def load_words(path):
    words = []
    for line in open(path, encoding="utf-8"):
        line = PUA.sub("", line).strip()
        if not MONG.search(line):
            continue
        words.extend(line.split(" "))
    return [w for w in words if w]


def make_chunks(words, n, rng, min_w=2, max_w=14):
    """Cut the running text into column-like pieces (lines may start/end mid-sentence)."""
    chunks, i = [], rng.randrange(len(words))
    while len(chunks) < n:
        k = rng.randint(min_w, max_w)
        if i + k >= len(words):
            i = 0
        ws = words[i:i + k]
        if len(ws) >= 3 and rng.random() < 0.12:          # ( ... ) inside the text, like in the books
            a = rng.randrange(len(ws) - 1); b = rng.randint(a + 1, min(len(ws), a + 4))
            ws = ws[:a] + ["("] + ws[a:b] + [")"] + ws[b:]
        chunks.append(" ".join(ws))
        i += k + rng.randint(0, 3)
    return chunks


MONG_DIGITS = str.maketrans("0123456789", "".join(chr(0x1810 + i) for i in range(10)))
NNB = "\u202f"
MONTH = "ᠰᠠᠷ\u180eᠠ"


def num(rng):
    r = rng.random()
    if r < 0.35:
        return str(rng.randint(1, 20))
    if r < 0.6:
        return str(rng.randint(1900, 2030))
    if r < 0.8:
        return str(rng.randint(1, 999))
    if r < 0.85:
        return f"{rng.randint(1, 99)}%"
    return "".join(chr(0x1810 + int(d)) for d in str(rng.choice(
        [rng.randint(1, 30), rng.randint(1, 999), rng.randint(1900, 2030)])))   # Mongolian digits ᠐-᠙



LATIN_NAMES = """Canis lupus|Canis aureus|Canis familiaris|Vulpes vulpes|Vulpes corsac|Felis catus|Felis manul|Panthera uncia|Panthera tigris|Panthera leo|Lynx lynx|Ursus arctos|Ursus thibetanus|Equus ferus|Equus przewalskii|Equus hemionus|Camelus bactrianus|Bos taurus|Bos grunniens|Ovis aries|Ovis ammon|Capra hircus|Capra sibirica|Saiga tatarica|Procapra gutturosa|Gazella subgutturosa|Cervus elaphus|Capreolus pygargus|Alces alces|Rangifer tarandus|Sus scrofa|Marmota sibirica|Marmota bobak|Lepus tolai|Ochotona dauurica|Meriones unguiculatus|Mustela nivalis|Mustela sibirica|Martes zibellina|Meles leucurus|Gulo gulo|Lutra lutra|Erinaceus amurensis|Aquila chrysaetos|Aquila nipalensis|Haliaeetus albicilla|Falco cherrug|Falco peregrinus|Gyps himalayensis|Aegypius monachus|Bubo bubo|Grus japonensis|Grus virgo|Anser cygnoides|Cygnus cygnus|Tadorna ferruginea|Corvus corax|Corvus corone|Pica pica|Passer domesticus|Hirundo rustica|Columba livia|Otis tarda|Lagopus lagopus|Phasianus colchicus|Cyprinus carpio|Carassius auratus|Hucho taimen|Thymallus arcticus|Esox lucius|Salmo trutta|Apis mellifera|Bombyx mori|Artemisia frigida|Artemisia annua|Stipa grandis|Stipa krylovii|Leymus chinensis|Caragana microphylla|Populus tremula|Populus euphratica|Betula platyphylla|Larix sibirica|Pinus sylvestris|Picea obovata|Ulmus pumila|Salix babylonica|Ephedra sinica|Glycyrrhiza uralensis|Astragalus membranaceus|Rheum palmatum|Allium mongolicum|Allium cepa|Hippophae rhamnoides|Saxaul haloxylon|Haloxylon ammodendron|Achnatherum splendens|Triticum aestivum|Hordeum vulgare|Avena sativa|Panicum miliaceum|Solanum tuberosum|Zea mays|Oryza sativa|Brassica rapa|Daucus carota|Malus domestica|Prunus armeniaca|Ribes nigrum|Rosa acicularis|Lilium pumilum|Iris lactea|Pulsatilla turczaninovii|Gentiana macrophylla|Paeonia lactiflora|Thymus serpyllum|Mentha arvensis|Taraxacum officinale|Plantago major|Urtica dioica|Cannabis sativa|Homo sapiens|Escherichia coli|Bacillus anthracis|Yersinia pestis|Mycobacterium tuberculosis""".split("|")
LATIN_WORDS = """the of and to in is for on with as by at from this that be are was it an or not but have has which one all their more can will about other also new into time year people world first after most two way many state such water life part school system program number country group work day health family government example research history language culture music animal plant city market information service development education science law power report problem result level area order history nature book page chapter table figure note index source data model method process study theory value energy food land river mountain grass horse sheep camel cattle goat wolf fox bird fish tree flower winter summer spring autumn north south east west steppe desert forest lake village herder nomad milk meat wool leather felt yurt ger song poem story dance festival temple monastery script letter word sentence name author editor press publishing university institute academy museum library journal volume edition section appendix figure map photo color red blue green white black yellow small large old young high low long short good great best main total average maximum minimum percent Mongolia Mongolian China Chinese Inner Outer Hohhot Ulaanbaatar Beijing Russia Russian Japan Japanese English German Tibet Tibetan Altai Gobi Khangai Khentii Selenge Orkhon Tuul Kherlen Chinggis Khan Kublai Ogedei Yuan Qing Manchu Buryat Oirat Kalmyk Khalkha Chahar Ordos Khorchin Bargu Dariganga Uyghur Kazakh Tuva Siberia Asia Europe UNESCO WHO GDP DNA RNA PDF USB GPS ISBN CD DVD TV PC AI km kg cm mm mg ml Hz kW""".split()


ITAL_ON, ITAL_OFF = "\x01", "\x02"   # markers for italic text (removed from the ground truth)
ACCENTED = "éèêëáàâäãåíìîïóòôöõøúùûüçñýÿßæœÉÈÁÀÖÜÄÇÑØ"
VOWELS, CONS = "aeiouy", "bcdfghjklmnpqrstvwxz"


def pseudo_word(rng):
    """Random pronounceable-ish or fully random word so every letter/combination appears."""
    if rng.random() < 0.3:
        return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 10)))
    w = "".join(rng.choice(CONS) + rng.choice(VOWELS) + (rng.choice(CONS) if rng.random() < 0.4 else "")
                for _ in range(rng.randint(1, 4)))
    return w


def latin_word(rng):
    r0 = rng.random()
    w = pseudo_word(rng) if r0 < 0.35 else rng.choice(LATIN_WORDS)
    if rng.random() < 0.12:                      # accented letters
        i = rng.randrange(len(w))
        w = w[:i] + rng.choice(ACCENTED) + w[i + 1:]
    r = rng.random()
    if r < 0.15:
        w = w.capitalize()
    elif r < 0.2:
        w = w.upper()
    return w


def make_latin_chunks(words, n, rng):
    """Mongolian text with Latin names/words (scientific names, English glosses, abbreviations)."""
    def ws(a, b):
        i = rng.randrange(len(words) - 20)
        return " ".join(words[i:i + rng.randint(a, b)])
    out = []
    while len(out) < n:
        t = rng.random()
        name = rng.choice(LATIN_NAMES)
        if rng.random() < 0.5:                   # scientific names are often italic
            name = ITAL_ON + name + ITAL_OFF
        eng = " ".join(latin_word(rng) for _ in range(rng.randint(1, 3)))
        if t < 0.3:
            out.append(rng.choice([f"{ws(1, 5)} ( {name} )", f"{ws(1, 4)} ({name}) {ws(1, 4)}",
                                   f"( {name} ) {ws(1, 6)}", f"{name} {ws(1, 6)}"]))
        elif t < 0.55:
            out.append(rng.choice([f"{ws(1, 6)} {eng} {ws(1, 5)}", f"{eng} : {ws(2, 7)}",
                                   f"{ws(1, 5)} ( {eng} )", f"{ws(2, 6)} 《 {eng} 》"]))
        elif t < 0.75:
            out.append(f"{ws(1, 4)} {latin_word(rng)} {rng.randint(1, 2030)} {latin_word(rng)} {ws(1, 4)}")
        elif t < 0.9:
            out.append(" ".join(latin_word(rng) for _ in range(rng.randint(2, 8))))
        else:
            out.append(f"{ws(1, 3)} {name} , {rng.choice(LATIN_NAMES)} {ws(1, 3)}")
        if rng.random() < 0.1:                   # whole line italic
            out[-1] = ITAL_ON + out[-1].replace(ITAL_ON, "").replace(ITAL_OFF, "") + ITAL_OFF
    return out


def make_number_chunks(words, n, rng):
    """Lines with numbers, dates, list numbering and table-of-contents leaders."""
    def ws(a, b):
        i = rng.randrange(len(words) - 20)
        return " ".join(words[i:i + rng.randint(a, b)])
    out = []
    while len(out) < n:
        t = rng.random()
        y, m, d = rng.randint(1950, 2030), rng.randint(1, 12), rng.randint(1, 31)
        if t < 0.2:                                   # list numbering
            out.append(f"{rng.randint(1, 30)} {ws(2, 10)}")
        elif t < 0.4:                                 # dates
            out.append(rng.choice([
                f"{y} ᠣᠨ ᠤ᠋ {m} {MONTH} ᠶ᠋ᠢᠨ {d} ᠤ᠋ ᠡᠳᠦᠷ",
                f"{ws(1, 5)} {y} ᠣᠨ ᠤ᠋ {m} {MONTH} ᠳ᠋ᠤ᠌ {ws(1, 5)}",
                f"( {y} ᠣᠨ ᠤ᠋ {m} {MONTH} )",
                f"{ws(1, 6)} 〔 {y} 〕",
                f"{y} ᠣᠨ {ws(1, 8)}"]))
        elif t < 0.6:                                 # table of contents
            lead = rng.choice(["……" * rng.randint(2, 8), "." * rng.randint(6, 30), "…" * rng.randint(3, 15)])
            p = rng.randint(1, 400)
            out.append(rng.choice([f"{ws(1, 6)} {lead} ( {p} )", f"{ws(1, 6)} {lead} {p}",
                                   f"{rng.randint(1, 30)} {ws(1, 5)} {lead} ( {p} )"]))
        else:                                         # numbers inside running text
            out.append(f"{ws(1, 6)} {num(rng)} {ws(1, 6)}")
        if rng.random() < 0.3:                        # books that use Mongolian digits ᠐-᠙ throughout
            out[-1] = out[-1].translate(MONG_DIGITS)
    return out


def wrap_upright(text, rng=None):
    """How numbers/Latin sit in a printed vertical column. Books differ, so all three styles:
      - sideways with the Mongolian text (reads normally after the column is rotated)
      - upright block across the column (tate-chu-yoko)
      - stacked upright, one character under the other
    Digits: 50% sideways, 25% block, 25% stacked. Latin: mostly sideways; short ones sometimes block."""
    import re as _re, random as _random
    rng = rng or _random
    parts = _re.split(r"([0-9A-Za-z%\u1810-\u1819]+)", text)
    out = []
    for k, part in enumerate(parts):
        if k % 2 == 1 and not _re.match(r"[\u1810-\u1819]", part):
            r = rng.random()
            if part.isdigit() or part.endswith("%"):
                style = "side" if r < 0.5 else ("block" if r < 0.75 or len(part) > 4 else "stack")
            else:
                style = "block" if (len(part) <= 3 and r < 0.15) else "side"
            if style == "block":
                out.append(f'<span class="u">{html.escape(part)}</span>')
                continue
            if style == "stack":
                out.append(f'<span class="s">{html.escape(part)}</span>')
                continue
        out.append(html.escape(part))
    return "".join(out).replace("\x01", "<i>").replace("\x02", "</i>")


LEADER = re.compile(r"(?:[.\u2026\u00b7\u2025]\s?){3,}")


def gt_text(text):
    """What the model has to output. A dot leader's length is layout, not content:
    every run of dots/ellipses becomes the same token '……' (no counting of dots)."""
    text = text.replace("\x01", "").replace("\x02", "")
    text = text.replace("\uff08", "(").replace("\uff09", ")")
    text = LEADER.sub(" …… ", text)
    text = re.sub(r" +", " ", text).strip()
    return unicodedata.normalize("NFC", text)


def visual_variant(text, rng):
    """How the same text may look in print: ASCII or full-width brackets."""
    if rng.random() < 0.35:
        text = text.replace("(", "\uff08").replace(")", "\uff09")
    return text


def html_page(chunks, sizes, font_url, vertical=False, rng=None):
    if vertical:
        divs = "\n".join(f'<div class="l v" style="font-size:{s}px">{wrap_upright(c, rng)}</div>'
                          for c, s in zip(chunks, sizes))
        return f"""<!doctype html><html><head><meta charset="utf-8"><style>
@font-face {{ font-family: mb; src: url("{font_url}");
  unicode-range: U+1800-18AF, U+202F, U+200C-200D, U+11660-1167F; }}
body {{ margin: 20px; background: #fff; display: flex; flex-wrap: wrap; align-items: flex-start; }}
.l {{ font-family: mb, "Times New Roman", "SimSun", "Liberation Serif", "DejaVu Serif", serif;
     white-space: nowrap; writing-mode: vertical-lr; height: max-content;
     padding: 10px 6px; margin: 0 18px 18px 0; color: #000; line-height: 1.6; }}
.u {{ display: inline-block; writing-mode: horizontal-tb; font-size: 0.8em; }}
.s {{ text-orientation: upright; }}
</style></head><body>{divs}</body></html>"""
    divs = "\n".join(
        f'<div class="l" style="font-size:{s}px">{html.escape(c).replace(chr(1), "<i>").replace(chr(2), "</i>")}</div>'
        for c, s in zip(chunks, sizes))
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
@font-face {{ font-family: mb; src: url("{font_url}");
  unicode-range: U+1800-18AF, U+202F, U+200C-200D, U+11660-1167F; }}
body {{ margin: 20px; background: #fff; }}
.l {{ font-family: mb, "Times New Roman", "SimSun", "Liberation Serif", "DejaVu Serif", serif;
     white-space: nowrap; display: block; width: max-content;
     padding: 6px 10px; margin-bottom: 18px; color: #000; line-height: 1.6; }}
</style></head><body>{divs}</body></html>"""


BG = []   # text-free page textures (faded pictures, coloured paper, drawings), see --bg


def bg_patch(w, h, rng):
    src = BG[rng.randrange(len(BG))]
    if src.width < w or src.height < h:
        s = max(w / src.width, h / src.height) * 1.05
        src = src.resize((int(src.width * s) + 1, int(src.height * s) + 1))
    x, y = rng.randint(0, src.width - w), rng.randint(0, src.height - h)
    p = np.asarray(src.crop((x, y, x + w, y + h))).astype(np.float32) / 255.0
    p = 1.0 - (1.0 - p) * rng.uniform(0.25, 0.75)      # faded: the print must stay darker
    return np.clip(p, 0.5, 1.0)


def degrade(img, rng):
    """Make a clean rendering look like a scanned book column."""
    g = img.convert("L")
    # random scale (different dpi / font size in print)
    s = rng.uniform(0.7, 1.3)
    g = g.resize((max(1, int(g.width * s)), max(1, int(g.height * s))), Image.LANCZOS)
    # slight rotation (column not perfectly straight)
    if rng.random() < 0.6:
        g = g.rotate(rng.uniform(-0.8, 0.8), resample=Image.BICUBIC, expand=True, fillcolor=255)
    a = np.asarray(g).astype(np.float32) / 255.0
    ink = 1.0 - a
    # ink strength / thickness
    r = rng.random()
    if r < 0.15 or (r < 0.25 and s > 1.1):  # bolder ink, or thinner ink (only on larger text)
        pil = Image.fromarray((255 * (1 - ink)).astype(np.uint8))
        pil = pil.filter(ImageFilter.MinFilter(3) if r < 0.15 else ImageFilter.MaxFilter(3))
        ink = 1.0 - np.asarray(pil).astype(np.float32) / 255.0
    ink *= rng.uniform(0.75, 1.0)
    # paper: light tint + gradient (the books have coloured pages)
    h, w = a.shape
    base = rng.uniform(0.78, 1.0)
    grad = np.linspace(0, rng.uniform(-0.08, 0.08), w)[None, :]
    paper = np.clip(base + grad + np.random.default_rng(rng.randrange(1<<30)).normal(0, rng.uniform(0.0, 0.04), (h, w)), 0, 1)
    if BG and rng.random() < 0.4:                       # picture / coloured page behind the text
        paper = paper * bg_patch(w, h, rng)
    out = paper * (1 - ink) + rng.uniform(0.0, 0.25) * ink
    img = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
    if rng.random() < 0.7:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.1)))
    if rng.random() < 0.5:  # jpeg artefacts
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=rng.randint(30, 85)); img = Image.open(buf).convert("L")
    if rng.random() < 0.25:  # some pipelines binarise
        lo, hi = img.getextrema()
        thr = int(lo + (hi - lo) * rng.uniform(0.35, 0.65))   # always between ink and paper
        img = img.point(lambda p: 255 if p > thr else 0)
    return img


def has_ink(img, min_contrast=60, min_frac=0.003):
    """Reject (near) blank images: a blank image with text breaks CTC training (nan)."""
    lo, hi = img.getextrema()
    if hi - lo < min_contrast:
        return False
    a = np.asarray(img)
    return (a < lo + (hi - lo) * 0.5).mean() >= min_frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--font", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--start", type=int, default=1, help="first file number")
    ap.add_argument("--mode", choices=["text", "numbers", "latin"], default="text",
                    help="text: sentences; numbers: dates, list numbers, table-of-contents lines")
    ap.add_argument("--vertical", action="store_true",
                    help="render as vertical columns like the books (digits upright) and rotate, like real scans")
    ap.add_argument("--bg", default=None, help="folder with text-free background textures (*.jpg/*.png)")
    ap.add_argument("--chrome", default=None, help="path to a Chrome/Chromium binary (optional)")
    ap.add_argument("--engine", choices=["auto", "chrome", "hb"], default="auto",
                    help="auto: HarfBuzz for AAT-only fonts (Mongolfont), Chrome otherwise")
    ap.add_argument("--fallback", default=None, help="font for characters the main font lacks (hb engine); "
                    "default: monbaiti.ttf next to / above the font")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    if a.bg:
        BG.extend(Image.open(f).convert("L") for f in sorted(Path(a.bg).glob("*.*"))
                  if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        print(len(BG), "background textures")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    words = load_words(a.text)
    chunks = {"numbers": make_number_chunks, "latin": make_latin_chunks}.get(a.mode, make_chunks)(words, a.n, rng)
    engine = a.engine
    if engine == "auto":
        from hb_render import needs_hb
        engine = "hb" if needs_hb(a.font) else "chrome"
    if engine == "hb":
        return main_hb(a, chunks, out, rng)
    font_url = Path(a.font).resolve().as_uri()
    tmp = out / "_page.html"

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(**({"executable_path": a.chrome} if a.chrome else {}))
        page = b.new_page(viewport={"width": 1200, "height": 800})
        idx = a.start
        for s in range(0, len(chunks), a.batch):
            part = chunks[s:s + a.batch]
            sizes = [rng.randint(32, 48) for _ in part]
            vis = [visual_variant(c, rng) for c in part]
            tmp.write_text(html_page(vis, sizes, font_url, a.vertical, rng), encoding="utf-8")
            page.goto(tmp.resolve().as_uri())
            page.evaluate("document.fonts.ready")
            boxes = page.eval_on_selector_all(
                ".l", "els => els.map(e => {const r=e.getBoundingClientRect(); return [r.x,r.y,r.width,r.height]})")
            shot = Image.open(io.BytesIO(page.screenshot(full_page=True))).convert("RGB")
            for text, (x, y, w, h) in zip(part, boxes):
                crop = shot.crop((int(x), int(y), int(x + w), int(y + h)))
                # trim to the ink, keep a small random margin
                g = ImageOps.invert(crop.convert("L"))
                bb = g.point(lambda v: 255 if v > 40 else 0).getbbox()
                if not bb:
                    continue
                m = rng.randint(4, 14)
                crop = crop.crop((max(0, bb[0] - m), max(0, bb[1] - m),
                                  min(crop.width, bb[2] + m), min(crop.height, bb[3] + m)))
                if a.vertical:   # column -> line, exactly like cut_columns.py does with scans
                    crop = crop.rotate(90, expand=True, fillcolor="white")
                img = degrade(crop, rng)
                if not has_ink(img):
                    img = degrade(crop, rng)          # one retry with new random settings
                    if not has_ink(img):
                        continue
                name = f"line_{idx:06d}"
                img.save(out / f"{name}.png")
                (out / f"{name}.gt.txt").write_text(gt_text(text), encoding="utf-8")
                idx += 1
            print(f"{idx - a.start} / {len(chunks)} lines")
        b.close()
    tmp.unlink(missing_ok=True)


def main_hb(a, chunks, out, rng):
    """Same output as the Chrome path, rendered with HarfBuzz (lines come out horizontal,
    i.e. like a column already rotated; digits/Latin stay sideways)."""
    from hb_render import render_line
    fb = a.fallback
    if not fb:
        for c in (Path(a.font).parent / "monbaiti.ttf", Path(a.font).parent.parent / "monbaiti.ttf"):
            if c.exists():
                fb = str(c); break
    if not fb:
        raise SystemExit("hb engine: give --fallback monbaiti.ttf")
    idx = a.start
    for k, text in enumerate(chunks):
        vis = visual_variant(text, rng).replace(ITAL_ON, "").replace(ITAL_OFF, "")
        clean = render_line(vis, rng.randint(32, 48), a.font, fb)
        g = ImageOps.invert(clean)
        bb = g.point(lambda v: 255 if v > 40 else 0).getbbox()
        if not bb:
            continue
        m = rng.randint(4, 14)
        crop = clean.crop((max(0, bb[0] - m), max(0, bb[1] - m),
                           min(clean.width, bb[2] + m), min(clean.height, bb[3] + m)))
        img = degrade(crop, rng)
        if not has_ink(img):
            img = degrade(crop, rng)
            if not has_ink(img):
                continue
        name = f"line_{idx:06d}"
        img.save(out / f"{name}.png")
        (out / f"{name}.gt.txt").write_text(gt_text(text), encoding="utf-8")
        idx += 1
        if (k + 1) % a.batch == 0:
            print(f"{idx - a.start} / {len(chunks)} lines")
    print(f"{idx - a.start} / {len(chunks)} lines")


if __name__ == "__main__":
    main()
