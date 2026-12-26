"""
Remove training lines that make CTC training produce nan.

CTC needs at least one output frame per character (two for a repeated
character, e.g. '..'). Kraken scales every line to 120 px height and the
network reduces the width by 8, so a line has about  width*120/height/8  frames.
Lines whose text is too long for their width (tiny dots like '.........',
very small text) give an infinite loss -> nan -> the whole model breaks.

Also removes lines that are too wide (memory) and lines with empty text.

Usage:
  python filter_lines.py train_all.txt val_all.txt
  -> train_all_safe.txt, val_all_safe.txt
"""
import sys
from pathlib import Path

from PIL import Image

MAX_W = 3000      # px after scaling to 120 px height
MARGIN = 1.5      # frames needed per required frame


def required_frames(text):
    n = len(text)
    n += sum(1 for a, b in zip(text, text[1:]) if a == b)   # repeats need a blank in between
    return n


for name in sys.argv[1:]:
    keep, dropped = [], {"too long for width": 0, "too wide": 0, "empty": 0, "unreadable": 0}
    for line in open(name, encoding="utf-8"):
        p = line.strip()
        if not p:
            continue
        gt = Path(p).with_suffix("").with_suffix(".gt.txt")
        try:
            text = gt.read_text(encoding="utf-8").strip()
            w, h = Image.open(p).size
        except Exception:
            dropped["unreadable"] += 1
            continue
        if not text:
            dropped["empty"] += 1
            continue
        sw = w * 120 / h
        if sw > MAX_W:
            dropped["too wide"] += 1
            continue
        if sw / 8 < MARGIN * required_frames(text):
            dropped["too long for width"] += 1
            continue
        keep.append(p)
    out = name.replace(".txt", "_safe.txt")
    open(out, "w", encoding="utf-8").write("\n".join(keep) + "\n")
    print(f"{name}: kept {len(keep)}, dropped {dropped} -> {out}")
