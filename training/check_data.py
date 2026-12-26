"""
Find suspicious training lines: image width per character far off the median
(a sign that image and text don't belong together, or the crop is broken).

Usage:  python check_data.py train_mix_safe.txt val_mix_safe.txt
Writes <list>_suspicious.txt and <list>_clean.txt next to each list.
"""
import statistics, sys
from pathlib import Path

from PIL import Image

for name in sys.argv[1:]:
    rows = []
    for l in open(name, encoding="utf-8"):
        p = l.strip()
        if not p:
            continue
        t = Path(p).with_suffix("").with_suffix(".gt.txt").read_text(encoding="utf-8").strip()
        w, h = Image.open(p).size
        rows.append((w * 60 / h / max(1, len(t)), len(t), p))
    med = statistics.median(r for r, n, p in rows if n >= 15)
    bad = [x for x in rows if x[1] >= 15 and (x[0] < med * 0.45 or x[0] > med * 2.2)]
    badset = {p for _, _, p in bad}
    Path(name.replace(".txt", "_suspicious.txt")).write_text("\n".join(f"{r:.1f}\t{n}\t{p}" for r, n, p in sorted(bad)) + "\n")
    Path(name.replace(".txt", "_clean.txt")).write_text("\n".join(p for _, _, p in rows if p not in badset) + "\n")
    by_dir = {}
    for _, _, p in bad:
        d = p.split("/")[0]
        by_dir[d] = by_dir.get(d, 0) + 1
    print(f"{name}: {len(rows)} lines, median {med:.1f} px/char, suspicious {len(bad)} ({100 * len(bad) / len(rows):.2f}%) by folder {by_dir}")
