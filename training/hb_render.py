"""Render a text line with HarfBuzz (uharfbuzz) instead of Chrome.

Needed for fonts that only have Apple (AAT/morx) shaping tables, e.g. Mongolfont's
Mongolian White/Title/Art/Writing: Chrome draws those as unjoined letters on Linux,
HarfBuzz itself shapes them correctly. Characters the font lacks (brackets, ……, CJK
punctuation) are drawn with a fallback font (Mongolian Baiti).

render_line(text, size_px, font_path, fallback_path) -> PIL 'L' image, black text on white,
horizontal = a vertical book column already rotated into a line.
"""
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw
import uharfbuzz as hb
from fontTools.ttLib import TTFont

SS = 2   # supersampling for anti-aliasing


class _Font:
    def __init__(self, path):
        data = open(path, 'rb').read()
        self.face = hb.Face(hb.Blob(data))
        self.font = hb.Font(self.face)
        self.upem = self.face.upem
        self.cmap = set(TTFont(path, lazy=True).getBestCmap() or {})
        ext = self.font.get_font_extents('ltr')
        self.asc, self.desc = ext.ascender, ext.descender   # desc negative


@lru_cache(maxsize=None)
def _load(path):
    return _Font(path)


class _Pen:
    def __init__(self):
        self.contours, self.cur = [], []
    def moveTo(self, p): self.cur = [p]
    def lineTo(self, p): self.cur.append(p)
    def qCurveTo(self, *pts):
        p0 = self.cur[-1]
        # a TrueType qCurve may hold several off-curve points: split with implied on-curve points
        offs, end = list(pts[:-1]), pts[-1]
        segs = []
        for i, c in enumerate(offs):
            nxt = end if i == len(offs) - 1 else ((c[0] + offs[i + 1][0]) / 2, (c[1] + offs[i + 1][1]) / 2)
            segs.append((c, nxt))
        for c, e in segs:
            for t in np.linspace(0.2, 1, 5):
                self.cur.append(((1-t)**2*p0[0] + 2*(1-t)*t*c[0] + t*t*e[0],
                                 (1-t)**2*p0[1] + 2*(1-t)*t*c[1] + t*t*e[1]))
            p0 = e
    def curveTo(self, a, b, e):
        p0 = self.cur[-1]
        for t in np.linspace(0.15, 1, 7):
            u = 1 - t
            self.cur.append((u**3*p0[0] + 3*u*u*t*a[0] + 3*u*t*t*b[0] + t**3*e[0],
                             u**3*p0[1] + 3*u*u*t*a[1] + 3*u*t*t*b[1] + t**3*e[1]))
    def closePath(self):
        if len(self.cur) > 2: self.contours.append(self.cur)
        self.cur = []
    endPath = closePath


@lru_cache(maxsize=20000)
def _glyph_mask(path, gid, scale):
    """Even-odd filled mask of one glyph (per glyph, so overlaps between glyphs stay ink)."""
    f = _load(path)
    pen = _Pen(); f.font.draw_glyph_with_pen(gid, pen)
    if not pen.contours:
        return None
    pts = np.concatenate([np.array(c) for c in pen.contours]) * scale
    x0, y0 = np.floor(pts.min(0)).astype(int) - 1
    x1, y1 = np.ceil(pts.max(0)).astype(int) + 1
    acc = np.zeros((y1 - y0, x1 - x0), bool)
    for c in pen.contours:
        im = Image.new('1', (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(im).polygon([(x * scale - x0, y1 - y * scale) for x, y in c], fill=1)
        acc ^= np.asarray(im)
    return x0, y1, acc            # left, top (font units y up -> image y down)


def _is_mong(ch):
    return '\u1800' <= ch <= '\u18af' or ch in ' \u202f'


INVISIBLE = [0x20, 0x202F, 0x180B, 0x180C, 0x180D, 0x180E, 0x180F, 0x200C, 0x200D]


@lru_cache(maxsize=None)
def _invisible(path):
    """Glyph ids of characters that must never show ink (some fonts draw a box with 'NNBSP' in it)."""
    f = _load(path)
    out = set()
    for c in INVISIBLE:
        g = f.font.get_nominal_glyph(c)
        if g: out.add(g)
    return frozenset(out)


def _has_ink(path, gid):
    pen = _Pen(); _load(path).font.draw_glyph_with_pen(gid, pen)
    return bool(pen.contours)


def _runs(text, main, fb):
    """Split text into runs: Mongolian in the main font, everything else (Latin, digits,
    brackets) in the fallback font - like the Chrome path, where the font's unicode-range
    is limited to Mongolian."""
    out = []
    for ch in text:
        use = main if (_is_mong(ch) and (ord(ch) in main.cmap or not '\u1820' <= ch <= '\u18af')) else fb
        mo = _is_mong(ch) and ch != ' '
        if out and out[-1][0] is use and (out[-1][2] == mo or ch == ' '):
            out[-1][1] += ch
        else:
            out.append([use, ch, mo])
    return [(f, t) for f, t, _ in out]   # separate runs per script, so HarfBuzz shapes Mongolian as Mongolian


@lru_cache(maxsize=None)
def mong_scale(font_path, ref_path):
    """Size factor so the font's Mongolian letters are as tall as in the reference font
    (Mongolfont fonts draw Mongolian much smaller per em than Mongolian Baiti)."""
    def ink_h(p):
        a = np.asarray(_render_simple('ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ ᠬᠦᠮᠦᠨ', 100, p)) < 128
        rows = np.where(a.any(1))[0]
        return rows[-1] - rows[0] + 1 if len(rows) else 1
    return ink_h(ref_path) / ink_h(font_path)


def _render_simple(text, size, path):
    return render_line(text, size, path, path, _scale_main=1.0)


def render_line(text, size, font_path, fallback_path, pad=12, _scale_main=None):
    main, fb = _load(font_path), _load(fallback_path)
    if _scale_main is None:
        _scale_main = mong_scale(font_path, fallback_path) if font_path != fallback_path else 1.0
    paths = {id(main): font_path, id(fb): fallback_path}
    glyphs, x = [], 0.0
    for f, run in _runs(text, main, fb):
        scale = size * SS / f.upem * (_scale_main if f is main else 1.0)
        buf = hb.Buffer(); buf.add_codepoints([ord(c) for c in run]); buf.guess_segment_properties()
        hb.shape(f.font, buf, {})
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            skip = run[info.cluster] == '\u202f' if info.cluster < len(run) else False
            glyphs.append((paths[id(f)], info.codepoint, round(scale, 6),
                           x + pos.x_offset * scale, pos.y_offset * scale, skip))
            x += (0.2 * size * SS) if skip else pos.x_advance * scale   # narrow gap, not the box width
    asc = max(main.asc * size * SS / main.upem * _scale_main, fb.asc * size * SS / fb.upem)
    desc = min(main.desc * size * SS / main.upem * _scale_main, fb.desc * size * SS / fb.upem)
    P = pad * SS
    W, H = int(x) + 2 * P + 4, int(asc - desc) + 2 * P
    canvas = np.zeros((H, W), bool)
    base = P + asc
    for path, gid, scale, gx, gy, skip in glyphs:
        if gid == 0 or skip:   # .notdef, or a visible "NNBSP" placeholder box some fonts draw
            continue
        m = _glyph_mask(path, gid, scale)
        if m is None: continue
        left, top, mask = m
        X, Y = int(round(P + gx + left)), int(round(base - gy - top))
        h, w = mask.shape
        ys, xs = max(0, Y), max(0, X)
        ye, xe = min(H, Y + h), min(W, X + w)
        if ye > ys and xe > xs:
            canvas[ys:ye, xs:xe] |= mask[ys - Y:ye - Y, xs - X:xe - X]
    img = Image.fromarray(((~canvas) * 255).astype(np.uint8))
    return img.resize((max(1, W // SS), max(1, H // SS)), Image.LANCZOS)


def is_aat_only(font_path):
    t = TTFont(font_path, lazy=True)
    return 'GSUB' not in t and ('morx' in t or 'mort' in t)


def needs_hb(font_path):
    """Fonts Chrome cannot render correctly: AAT-only shaping, or no NNBSP glyph
    (Chrome would take NNBSP from another font and break the suffix shapes)."""
    t = TTFont(font_path, lazy=True)
    cmap = t.getBestCmap() or {}
    if is_aat_only(font_path) or 0x202F not in cmap:
        return True
    # some fonts draw NNBSP as a visible box: shape "a NNBSP u" and look for ink at the NNBSP
    f = _load(font_path)
    buf = hb.Buffer(); buf.add_codepoints([0x1820, 0x202F, 0x1824]); buf.guess_segment_properties()
    hb.shape(f.font, buf, {})
    return any(i.cluster == 1 and _has_ink(font_path, i.codepoint) for i in buf.glyph_infos)
