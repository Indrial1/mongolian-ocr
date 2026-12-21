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

from mn_shape import Shaper

PURE = re.compile("^[\u1800-\u18AF\u202F\u200C\u200D]*[\u1800-\u18AF][\u1800-\u18AF\u202F\u200C\u200D]*$")
EDGE = re.compile(r"^([^᠀-᢯ ]*)(.*?)([^᠀-᢯ ]*)$", re.S)


BACK, FRONT = set("\u1820\u1823\u1824"), set("\u1821\u1825\u1826")   # a o u  /  e ö ü


def harmonic(word):
    """False if a native word mixes back (a o u) and front (e ö ü) vowels. i is neutral."""
    stem = word.split("\u202f")[0]
    ch = set(stem)
    return not (ch & BACK and ch & FRONT)


class Corrector:
    def __init__(self, lexicon_path, font_path):
        self.lex = json.load(open(lexicon_path, encoding="utf-8"))
        cp = lexicon_path.replace(".json", "_context.json")
        self.ctx = json.load(open(cp, encoding="utf-8")) if os.path.exists(cp) else {}
        self.shaper = Shaper(font_path)
        self.changed = self.unknown = self.total = 0
        # suffixes that are written after a narrow space (NNBSP), e.g. ᠤ᠋ᠨ ᠶ᠋ᠢ ᠳ᠋ᠤ᠌
        self.suffixes = set()
        for v in self.lex.values():
            for w in v:
                for part in w.split("\u202f")[1:]:
                    if part:
                        self.suffixes.add(part)
        self.joined = 0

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

    def fix_word(self, tok, prev="<s>", nxt="</s>"):
        pre, core, post = EDGE.match(tok).groups()
        if not PURE.match(core):
            return tok          # leave words with digits/Latin/CJK attached untouched
        self.total += 1
        core = unicodedata.normalize("NFC", core)
        cands = self.lex.get(".".join(map(str, self.shaper.shape(core))))
        if not cands:
            self.unknown += 1
            return tok
        ok = {w: n for w, n in cands.items() if harmonic(w)}
        if not ok:                         # no spelling obeys vowel harmony (loanword?) -> keep OCR text
            return tok
        best = self.choose(ok, prev, nxt)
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
        line = self.join_suffixes(line)
        toks = line.split(" ")
        out = []
        for i, t in enumerate(toks):
            prev = self.core(out[-1]) if out else "<s>"
            nxt = self.core(toks[i + 1]) if i + 1 < len(toks) else "</s>"
            out.append(self.fix_word(t, prev or "<s>", nxt or "</s>"))
        return " ".join(out)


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
