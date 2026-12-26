"""Normalize crawled Mongolian text to the conventions of the sentence database.

Many websites type a plain space where Mongolian needs
  - MVS (U+180E) before a detached final a/e  ("ᠨᠡᠷ ᠠ" -> "ᠨᠡᠷ᠎ᠠ")
  - NNBSP (U+202F) before case suffixes      ("ᠮᠣᠩᠭᠤᠯ ᠤᠨ" -> "ᠮᠣᠩᠭᠤᠯ ᠤᠨ")
With a plain space the renderer draws different glyph forms than the printed
book, so training images would not match the books.

usage: python normalize_crawled.py in.txt out.txt
"""
import re, sys, unicodedata

SUF = set("ᠤᠨ ᠦᠨ ᠤ ᠦ ᠶᠢᠨ ᠢᠨ ᠢ ᠵᠢ ᠶᠢ ᠳᠤ ᠲᠤ ᠳᠦ ᠲᠦ ᠳ᠋ᠤ ᠳ᠋ᠦ ᠡᠴᠡ ᠠᠴᠠ ᠪᠠᠷ ᠪᠡᠷ ᠢᠶᠠᠷ ᠢᠶᠡᠷ "
          "ᠲᠠᠢ ᠲᠡᠢ ᠳᠠᠭᠠᠨ ᠳᠡᠭᠡᠨ ᠤᠳ ᠦᠳ ᠨᠤᠭᠤᠳ ᠨᠦᠭᠦᠳ ᠲᠠᠬᠢ ᠲᠡᠬᠢ ᠳᠠᠬᠢ ᠳᠡᠬᠢ ᠳ᠋ᠡᠬᠢ ᠳ᠋ᠠᠬᠢ "
          "ᠢᠶᠡᠨ ᠢᠶᠠᠨ ᠪᠡᠨ ᠪᠠᠨ ᠳᠠᠭᠠᠨ ᠴᠠ ᠴᠡ".split())
LETTER_END = re.compile("[ᠠ-ᡸ᠋-᠍]$")

def norm(line):
    out = []
    for w in line.split(" "):
        if out and w in ("ᠠ", "ᠡ") and LETTER_END.search(out[-1]):
            out[-1] += "᠎" + w          # detached final vowel
        elif out and w in SUF and LETTER_END.search(out[-1]):
            out[-1] += " " + w          # case suffix
        elif w:
            out.append(w)
    return " ".join(out)

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    n = mvs = nnb = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            line = unicodedata.normalize("NFC", line.strip())
            new = norm(line)
            mvs += new.count("᠎") - line.count("᠎")
            nnb += new.count(" ") - line.count(" ")
            g.write(new + "\n"); n += 1
    print(f"{n} lines, {mvs} MVS and {nnb} suffix joins inserted -> {dst}")
