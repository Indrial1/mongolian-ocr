"""
Shape Mongolian text with HarfBuzz and return the glyph sequence, i.e. what a
word *looks like* in a given font. Two spellings that produce the same glyph
sequence are visually identical in print (e.g. o/u, t/d, a/e in many positions).

Uses the uharfbuzz package if installed (pip install uharfbuzz), otherwise the
system libharfbuzz via ctypes (Ubuntu: sudo apt install libharfbuzz0b).
"""
import ctypes, ctypes.util


class Shaper:
    def __init__(self, font_path):
        try:
            import uharfbuzz as hb
            data = open(font_path, "rb").read()
            self._hb = hb
            self._font = hb.Font(hb.Face(hb.Blob(data)))
            self.shape = self._shape_uhb
        except ImportError:
            self._init_ctypes(font_path)
            self.shape = self._shape_ctypes

    # --- uharfbuzz -------------------------------------------------------
    def _shape_uhb(self, text):
        hb = self._hb
        buf = hb.Buffer()
        buf.add_str(text)
        buf.direction = "ltr"
        buf.script = "Mong"
        buf.language = "mn"
        hb.shape(self._font, buf, {})
        return tuple(i.codepoint for i in buf.glyph_infos)

    # --- ctypes fallback -------------------------------------------------
    def _init_ctypes(self, font_path):
        lib = ctypes.CDLL(ctypes.util.find_library("harfbuzz") or "libharfbuzz.so.0")
        vp, u32 = ctypes.c_void_p, ctypes.c_uint32
        lib.hb_blob_create_from_file.restype = vp
        lib.hb_blob_create_from_file.argtypes = [ctypes.c_char_p]
        lib.hb_face_create.restype = vp
        lib.hb_face_create.argtypes = [vp, ctypes.c_uint]
        lib.hb_font_create.restype = vp
        lib.hb_font_create.argtypes = [vp]
        lib.hb_buffer_create.restype = vp
        lib.hb_buffer_reset.argtypes = [vp]
        lib.hb_buffer_add_utf8.argtypes = [vp, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_int]
        lib.hb_buffer_set_direction.argtypes = [vp, ctypes.c_int]
        lib.hb_buffer_set_script.argtypes = [vp, u32]
        lib.hb_language_from_string.restype = vp
        lib.hb_language_from_string.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.hb_buffer_set_language.argtypes = [vp, vp]
        lib.hb_shape.argtypes = [vp, vp, vp, ctypes.c_uint]
        lib.hb_buffer_get_glyph_infos.restype = ctypes.POINTER(u32)
        lib.hb_buffer_get_glyph_infos.argtypes = [vp, ctypes.POINTER(ctypes.c_uint)]
        self._lib = lib
        blob = lib.hb_blob_create_from_file(font_path.encode())
        self._cfont = lib.hb_font_create(lib.hb_face_create(blob, 0))
        self._buf = lib.hb_buffer_create()
        self._lang = lib.hb_language_from_string(b"mn", -1)
        self._script = int.from_bytes(b"Mong", "big")

    def _shape_ctypes(self, text):
        lib, buf = self._lib, self._buf
        lib.hb_buffer_reset(buf)
        b = text.encode("utf-8")
        lib.hb_buffer_add_utf8(buf, b, len(b), 0, len(b))
        lib.hb_buffer_set_direction(buf, 4)          # HB_DIRECTION_LTR
        lib.hb_buffer_set_script(buf, self._script)
        lib.hb_buffer_set_language(buf, self._lang)
        lib.hb_shape(self._cfont, buf, None, 0)
        n = ctypes.c_uint()
        infos = lib.hb_buffer_get_glyph_infos(buf, ctypes.byref(n))
        # hb_glyph_info_t = 5 x uint32; glyph id is the first field
        return tuple(infos[i * 5] for i in range(n.value))


def glyph_canon(font_path, q=10):
    """Glyphs that are drawn the same get one id: some fonts (Mongolian Baiti) keep separate,
    but identical, glyphs for look-alike letters (initial ᠣ/ᠤ, ᠵ / ᠶ with FVS1 ...), so a glyph
    sequence alone would call them different. Outlines are compared shifted to x=0 and rounded
    to q font units. Empty glyphs (zero-width marks of FVS etc.) map to None: dropped."""
    from fontTools.ttLib import TTFont
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    font = TTFont(font_path)
    gs, order = font.getGlyphSet(), font.getGlyphOrder()
    first, canon = {}, {}
    for i, name in enumerate(order):
        pen = DecomposingRecordingPen(gs)
        try:
            gs[name].draw(pen)
        except Exception:
            canon[i] = i
            continue
        pts = [p for _, args in pen.value for p in args]
        if not pts:
            canon[i] = None
            continue
        mx = min(x for x, _ in pts)
        sig = tuple((op, tuple((round((x - mx) / q), round(y / q)) for x, y in args)) for op, args in pen.value)
        canon[i] = first.setdefault(sig, i)
    return canon
