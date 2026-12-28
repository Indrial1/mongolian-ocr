"""
Fix look-alike spelling errors in OCR output (o/u, ö/ü, t/d, a/e, q/γ ...).

For every word the OCR produced, all spellings that look *exactly* the same in
the font are looked up in the lexicon (built by build_lexicon.py); the most
frequent one is chosen. When several of those spellings are real words
(e.g. bolon "and" / bulun "roller"), the neighbouring words decide, using
word-pair counts from the corpus (lexicon_context.json). Words whose shape is not in the lexicon are left as
they are. The visible result never changes, only the underlying Unicode.

Usage:
  python correct_text.py --lexicon lexicon.json --font monbaiti.ttf  in.txt > out.txt
  (or import and call Corrector(...).fix(line))
"""
import argparse, json, math, os, re, sys, unicodedata

from mn_shape import Shaper, glyph_canon
from unicode_rules import standardize

PURE = re.compile("^[\u1800-\u18AF\u202F\u200C\u200D]*[\u1800-\u18AF][\u1800-\u18AF\u202F\u200C\u200D]*$")
EDGE = re.compile(r"^([^᠀-᢯ ]*)(.*?)([^᠀-᢯ ]*)$", re.S)


BACK, FRONT = set("\u1820\u1823\u1824"), set("\u1821\u1825\u1826")   # a o u  /  e ö ü
FVS = re.compile("[\u180b\u180c\u180d\u180f]")
MVS, NNBSP = "\u180e", "\u202f"
VOWELS = set("\u1820\u1821\u1822\u1823\u1824\u1825\u1826\u1827\u180b\u180c\u180d\u180f")
# letters that look the same in a suffix after the narrow space: u/ü, o/ö, a/e, t/d, q/γ
FOLD = str.maketrans("\u1826\u1825\u1821\u1833\u182c", "\u1824\u1823\u1820\u1832\u182d")


def plain(w):
    return FVS.sub("", w)


def harmonic(word):
    """False if a native word mixes back (a o u) and front (e ö ü) vowels. i is neutral."""
    stem = word.split("\u202f")[0]
    ch = set(stem)
    return not (ch & BACK and ch & FRONT)


class Corrector:
    def __init__(self, lexicon_path, font_path, join=None, canon=False):
        # join: turn "word suffix" into "word<NNBSP>suffix". None = only on lines without any
        # NNBSP (older models); False for models that write the suffix space themselves (v4b+)
        self.join = join
        self.lex = json.load(open(lexicon_path, encoding="utf-8"))
        cp = lexicon_path.replace(".json", "_context.json")
        self.ctx = json.load(open(cp, encoding="utf-8")) if os.path.exists(cp) else {}
        self.shaper = Shaper(font_path)
        # merge shape keys of glyphs that look identical (see mn_shape.glyph_canon)
        self.canon = glyph_canon(font_path) if canon else None
        if self.canon:
            merged = {}
            for k, v in self.lex.items():
                d = merged.setdefault(self.key_of(int(x) for x in k.split(".") if x), {})
                for w, n in v.items():
                    d[w] = d.get(w, 0) + n
            self.lex = merged
        self.changed = self.unknown = self.total = 0
        # suffixes that are written after a narrow space (NNBSP), e.g. ᠤ᠋ᠨ ᠶ᠋ᠢ ᠳ᠋ᠤ᠌
        self.suffixes = set()
        for v in self.lex.values():
            for w in v:
                for part in w.split("\u202f")[1:]:
                    if part:
                        self.suffixes.add(part)
        self.joined = 0
        # stem -> folded suffix -> {suffix spelling: count}, to pick e.g. ᠵᠢᠯ ᠦᠨ over ᠵᠢᠯ ᠤᠨ
        self.sufidx = {}
        for v in self.lex.values():
            for w, n in v.items():
                stem, sep, suf = w.partition(NNBSP)
                if sep and stem and suf:
                    d = self.sufidx.setdefault(plain(stem), {}).setdefault(plain(suf).translate(FOLD), {})
                    d[suf] = d.get(suf, 0) + n
        self.mvs = self.suffix_fixed = self.rules = 0

    def core(self, tok):
        return EDGE.match(tok).group(2) if tok else tok

    def choose(self, cands, prev, nxt):
        if len(cands) == 1 or not self.ctx:
            return next(iter(cands))
        tot = sum(cands.values())
        def score(w):
            # P(w | prev, next) ~ P(w|prev) * P(w|next) / P(w), counts smoothed towards frequency
            c = self.ctx.get(w, {"L": {}, "R": {}})
            pw = cands[w] / tot
            b = 1.0
            return (math.log(c["L"].get(prev, 0) + b * pw) + math.log(c["R"].get(nxt, 0) + b * pw)
                    - math.log(pw))
        return max(cands, key=score)

    def key_of(self, glyphs):
        if self.canon:
            glyphs = (self.canon.get(g, g) for g in glyphs)
            glyphs = [g for g in glyphs if g is not None]
        return ".".join(map(str, glyphs))

    def cands(self, core):
        return self.lex.get(self.key_of(self.shaper.shape(core))) or {}

    @staticmethod
    def with_mvs(core):
        """ᠣᠢᠷᠠ -> ᠣᠢᠷ᠎ᠠ: the detached final a/e that OCR tends to write without the MVS."""
        stem, sep, rest = core.partition(NNBSP)
        if MVS in stem or len(stem) < 3 or stem[-1] not in "\u1820\u1821" or stem[-2] in VOWELS:
            return None
        return stem[:-1] + MVS + stem[-1] + sep + rest

    def fix_suffix(self, word):
        """Choose the suffix spelling the corpus uses after this stem (u/ü, a/e ... look alike)."""
        stem, sep, suf = word.partition(NNBSP)
        if not sep or not suf:
            return word
        d = self.sufidx.get(plain(stem), {}).get(plain(suf).translate(FOLD))
        if not d:
            return word
        cur = sum(n for x, n in d.items() if plain(x) == plain(suf))
        st = set(plain(stem))
        if not (st & (BACK | FRONT | {"\u1827"})) and not (st & {"\u182d", "\u182c"}):
            # stem with only i and no g/q (ᠵᠢᠯ, ᠰᠢᠨ): front suffix (ᠦᠨ, ᠳᠦ, ᠡᠴᠡ). The corpus is split here.
            front = {x: n for x, n in d.items() if not (set(x) & BACK)}
            if front:
                best = max(front, key=front.get)
                if plain(best) != plain(suf):
                    self.suffix_fixed += 1
                    return stem + sep + best
                return word
        best = max(d, key=d.get)
        if plain(best) != plain(suf) and d[best] >= 2 * cur + 2:
            self.suffix_fixed += 1
            return stem + sep + best
        return word

    def fix_word(self, tok, prev="<s>", nxt="</s>"):
        pre, core, post = EDGE.match(tok).groups()
        if not PURE.match(core):
            return tok          # leave words with digits/Latin/CJK attached untouched
        self.total += 1
        core = unicodedata.normalize("NFC", core)
        cands = self.cands(core)
        alt = self.with_mvs(core)
        if alt:
            c2 = self.cands(alt)
            if c2 and sum(c2.values()) > 2 * sum(cands.values()):
                cands = c2
                self.mvs += 1
        if not cands:
            self.unknown += 1
            return pre + self.fix_suffix(core) + post
        ok = {w: n for w, n in cands.items() if harmonic(w)}
        if not ok:                         # no spelling obeys vowel harmony (loanword?) -> keep OCR text
            return tok
        best = self.fix_suffix(self.choose(ok, prev, nxt))
        if best != core:
            self.changed += 1
        return pre + best + post

    def join_suffixes(self, line):
        """OCR often outputs a normal space before a case suffix; the correct spelling uses NNBSP."""
        toks = [t for t in line.split(" ") if t != ""]
        out = []
        for t in toks:
            core = EDGE.match(t).group(2)
            if out and core in self.suffixes and core == t and re.search(r"[\u1800-\u18AF]$", out[-1]):
                out[-1] = out[-1] + "\u202f" + t
                self.joined += 1
            else:
                out.append(t)
        return " ".join(out)

    def fix(self, line):
        # older models never write the suffix space, so a normal space before a suffix is
        # turned into NNBSP; a model that writes NNBSP itself (v4+) is trusted as it is
        if self.join or (self.join is None and NNBSP not in line):
            line = self.join_suffixes(line)
        toks = line.split(" ")
        out = []
        for i, t in enumerate(toks):
            prev = self.core(out[-1]) if out else "<s>"
            nxt = self.core(toks[i + 1]) if i + 1 < len(toks) else "</s>"
            out.append(self.fix_word(t, prev or "<s>", nxt or "</s>"))
        # fixed rules for look-alikes (ᠵᠢ -> ᠶ᠋ᠢ, ᠹᠸᠩ -> ᠹᠧᠩ ...), see unicode_rules.py
        line, k = standardize(" ".join(out))
        self.rules += k
        return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--font", required=True)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    c = Corrector(a.lexicon, a.font)
    src = [open(f, encoding="utf-8") for f in a.files] or [sys.stdin]
    for fh in src:
        for line in fh:
            print(c.fix(line.rstrip("\n")))
    print(f"words: {c.total}, corrected: {c.changed}, not in lexicon: {c.unknown}", file=sys.stderr)


if __name__ == "__main__":
    main()
