"""
Build a "looks-the-same" lexicon from a Mongolian text corpus.

Every word (space-separated token, suffixes after NNBSP included) is shaped in
the given font; words are grouped by glyph sequence. Each group lists the
spellings that look identical in print, with their corpus frequency.

Usage:
  python build_lexicon.py --text Mongolian_SentenceDatabase.txt --font monbaiti.ttf --out lexicon.json
"""
import argparse, collections, json, re, unicodedata

from mn_shape import Shaper

MONG = re.compile(r"[᠀-᢯]")
PURE = re.compile("^[\u1800-\u18AF\u202F\u200C\u200D]+$")   # Mongolian letters/controls only
EDGE = re.compile(r"^[^᠀-᢯ ]+|[^᠀-᢯ ]+$")   # strip punctuation around words


def tokens(line):
    for t in line.replace("\t", " ").split(" "):
        t = EDGE.sub("", unicodedata.normalize("NFC", t))
        if MONG.search(t) and PURE.match(t):
            yield t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--font", required=True)
    ap.add_argument("--out", default="lexicon.json")
    a = ap.parse_args()

    freq = collections.Counter()
    sents = []
    for line in open(a.text, encoding="utf-8"):
        t = list(tokens(line))
        freq.update(t)
        sents.append(t)

    sh = Shaper(a.font)
    groups = collections.defaultdict(dict)
    for w, n in freq.items():
        key = ".".join(map(str, sh.shape(w)))
        groups[key][w] = n

    lex = {k: dict(sorted(v.items(), key=lambda kv: -kv[1])) for k, v in groups.items()}
    json.dump(lex, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)

    amb = {k: v for k, v in lex.items() if len(v) > 1}

    # context: neighbouring words of every spelling that has a look-alike
    amb_words = {w for v in amb.values() for w in v}
    ctx = {w: {"L": collections.Counter(), "R": collections.Counter()} for w in amb_words}
    for t in sents:
        for i, w in enumerate(t):
            if w in ctx:
                ctx[w]["L"][t[i - 1] if i else "<s>"] += 1
                ctx[w]["R"][t[i + 1] if i + 1 < len(t) else "</s>"] += 1
    ctx_out = a.out.replace(".json", "_context.json")
    json.dump({w: {"L": dict(c["L"]), "R": dict(c["R"])} for w, c in ctx.items()},
              open(ctx_out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(freq)} different words, {len(lex)} different shapes, "
          f"{len(amb)} shapes with more than one spelling")
    for k, v in sorted(amb.items(), key=lambda kv: -sum(kv[1].values()))[:15]:
        print("  ", " | ".join(f"{w} ({n})" for w, n in list(v.items())[:4]))


if __name__ == "__main__":
    main()
