"""
Measure character/word error rate of a model on the test lines, before and after
the spelling correction (correct_text.py).

Usage (WSL, kraken-env active, in ~/mongol/test):
  python eval_corrected.py --model mongol_3.safetensors --list ~/mongol/val_mix_safe.txt \
         --lexicon lexicon.json --font monbaiti.ttf --base ~/mongol
"""
import argparse, collections, re, subprocess, sys, tempfile, unicodedata
from pathlib import Path

from correct_text import Corrector

DOTS = re.compile(r"[.…]{2,}|…")


def lev(a, b):
    """Levenshtein distance + counts of (ins, del, sub)."""
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[m]


def norm(s, dots):
    s = unicodedata.normalize("NFC", s.strip())
    s = re.sub(r"\s+", " ", s)
    if dots:
        s = DOTS.sub("…", s)
    return s


def recognise(paths, model, device, batch=400):
    out = {}
    tmp = Path(tempfile.mkdtemp())
    for s in range(0, len(paths), batch):
        part = paths[s:s + batch]
        args = ["kraken", "-d", device]
        for k, p in enumerate(part):
            args += ["-i", str(p), str(tmp / f"{s + k}.txt")]
        args += ["ocr", "-m", str(model), "--no-segmentation", "--no-reorder"]
        r = subprocess.run(args, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit("kraken failed:\n" + r.stderr[-3000:])
        for k, p in enumerate(part):
            f = tmp / f"{s + k}.txt"
            out[p] = f.read_text(encoding="utf-8").strip() if f.exists() else ""
        print(f"  recognised {min(s + batch, len(paths))}/{len(paths)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--list", required=True, help="file with one image path per line")
    ap.add_argument("--base", default=".", help="folder the paths in --list are relative to")
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--font", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="only the first N lines (quick test)")
    a = ap.parse_args()

    base = Path(a.base).expanduser()
    paths = [base / l.strip() for l in open(a.list, encoding="utf-8") if l.strip()]
    if a.limit:
        paths = paths[:a.limit]
    print(f"{len(paths)} lines")
    pred = recognise(paths, a.model, a.device)
    corr = Corrector(a.lexicon, a.font)

    stats = collections.Counter()
    examples = []
    for p in paths:
        gt = (p.with_suffix("").with_suffix(".gt.txt")).read_text(encoding="utf-8")
        raw = pred[p]
        fixed = corr.fix(raw)
        for tag, dots in (("", False), ("_dots", True)):
            g = norm(gt, dots)
            for name, hyp in (("raw", raw), ("corr", fixed)):
                h = norm(hyp, dots)
                stats[f"chars{tag}"] += len(g) if name == "raw" else 0
                stats[f"err_{name}{tag}"] += lev(g, h)
                gw, hw = g.split(" "), h.split(" ")
                if name == "raw":
                    stats[f"words{tag}"] += len(gw)
                stats[f"werr_{name}{tag}"] += lev(gw, hw)
        if norm(raw, True) != norm(fixed, True) and len(examples) < 15:
            examples.append((norm(gt, True), norm(raw, True), norm(fixed, True)))

    def pct(e, n):
        return 100 * (1 - e / n)

    print("\n=== results ===")
    for tag, label in (("", "exact"), ("_dots", "dot runs normalised")):
        n, w = stats[f"chars{tag}"], stats[f"words{tag}"]
        print(f"\n[{label}]")
        print(f"  characters  raw: {pct(stats[f'err_raw{tag}'], n):6.2f}%   after correction: {pct(stats[f'err_corr{tag}'], n):6.2f}%")
        print(f"  words       raw: {pct(stats[f'werr_raw{tag}'], w):6.2f}%   after correction: {pct(stats[f'werr_corr{tag}'], w):6.2f}%")
    print(f"\nspelling: {corr.changed} words changed, {corr.joined} suffixes joined, {corr.unknown} not in lexicon (of {corr.total})")
    print("\nexamples (truth / raw / corrected):")
    for g, r, f in examples:
        print(f"  T: {g}\n  R: {r}\n  C: {f}\n")


if __name__ == "__main__":
    main()
