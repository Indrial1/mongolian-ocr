"""Merge the sentence database with crawled text into one clean training corpus.

  python build_corpus.py --out corpus_all.txt  DB.txt  crawled1.txt crawled2.txt ...

- crawled files are normalised like normalize_crawled.py (MVS / NNBSP)
- invalid variation-selector sequences are repaired (doubled FVS, FVS after a
  non-letter): Chrome draws those as a visible box, which would teach the model nonsense
- only lines that are mostly Mongolian are kept; exact duplicates removed; shuffled
"""
import argparse, random, re, unicodedata
from normalize_crawled import norm as fix_spaces

FVS = "᠋᠌᠍᠏"
MONG_LETTER = re.compile(r"[ᠠ-ᢪ]")
LETTERS = re.compile(r"[^\W\d_]")


def clean(line, crawled):
    line = unicodedata.normalize("NFC", line.strip())
    line = re.sub(r"[-]", "", line)                 # Menksoft private-use leftovers
    line = re.sub(r"\s+", lambda m: " " if m.group() == " " else " ", line)
    if crawled:
        line = fix_spaces(line)
    line = re.sub(f"([{FVS}])[{FVS}]+", r"\1", line)             # doubled FVS -> one
    line = re.sub(f"(?<![ᠠ-ᢪ᠎])[{FVS}]", "", line)  # FVS without a letter before it
    return line.strip()


ap = argparse.ArgumentParser()
ap.add_argument("db")
ap.add_argument("crawled", nargs="*")
ap.add_argument("--out", default="corpus_all.txt")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--font", default=None,
                help="Mongolian Baiti: also remove variation selectors the font cannot use "
                     "(they would be drawn as a visible box in the training images)")
a = ap.parse_args()

fix_token = lambda tok: tok
if a.font:
    from mn_shape import Shaper
    shaper = Shaper(a.font)
    VISIBLE = {shaper.shape(c)[0] for c in FVS}
    cache = {}

    def fix_token(tok):
        if not any(c in FVS for c in tok):
            return tok
        if tok in cache:
            return cache[tok]
        best = tok
        if VISIBLE & set(shaper.shape(tok)):
            best = "".join(c for c in tok if c not in FVS)       # fallback: drop all
            pos = [i for i, c in enumerate(tok) if c in FVS]
            for i in pos:                                          # drop one at a time
                cand = tok[:i] + tok[i + 1:]
                if not VISIBLE & set(shaper.shape(cand)):
                    best = cand
                    break
        cache[tok] = best
        return best

seen, out = set(), []
for k, path in enumerate([a.db] + a.crawled):
    n_in = n_keep = 0
    for line in open(path, encoding="utf-8", errors="replace"):
        n_in += 1
        line = clean(line, crawled=k > 0)
        line = " ".join(fix_token(w) for w in line.split(" "))
        letters = LETTERS.findall(line)
        mong = MONG_LETTER.findall(line)
        if len(mong) < 10 or len(mong) < 0.6 * len(letters):
            continue
        if line in seen:
            continue
        seen.add(line); out.append(line); n_keep += 1
    print(f"{path}: {n_in} lines read, {n_keep} kept")
random.Random(a.seed).shuffle(out)
open(a.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
words = sum(len(l.split()) for l in out)
if a.font:
    print(f"{sum(1 for k, v in cache.items() if k != v)} word forms with an unusable variation selector repaired")
print(f"-> {a.out}: {len(out)} lines, ~{words} words, {sum(map(len, out))} characters")
