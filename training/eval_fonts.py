"""
Accuracy per font on the v4 validation lines (3,599 lines, 26 fonts + old v3 lines).
Scores after standardising truth and output with the spelling list (look-alikes don't count).

  python eval_fonts.py --list ~/mongol/v4/val_v4_clean.txt --model v4b_best.safetensors --spelling spelling.csv
"""
import argparse, collections, re
from pathlib import Path

from eval_corrected import recognise, lev
from eval_spell import norm
from apply_spelling import Speller


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--spelling', required=True)
    a = ap.parse_args()
    paths = [Path(p) for p in open(a.list).read().split()]
    gt = {p: Path(str(p)[:-4] + '.gt.txt').read_text(encoding='utf-8').strip() for p in paths}
    out = recognise(paths, a.model, 'cpu')
    sp = Speller(a.spelling)
    S = lambda t: norm(sp.fix(norm(t)))
    tot = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0])      # chars, char err, words, word err, lines, exact
    for p in paths:
        job = p.parent.name
        font = re.sub(r'^\d\d', '', re.sub(r'_[tnl]$', '', job)) if re.match(r'^\d\d', job) else 'v3 lines (' + job.split('_')[0] + ')'
        kind = {'t': 'text', 'n': 'numbers', 'l': 'latin'}.get(job[-1], 'text') if re.match(r'^\d\d', job) else 'text'
        g, o = S(gt[p]), S(out[p])
        for key in (font, 'ALL', 'kind: ' + kind):
            s = tot[key]
            s[0] += len(g); s[1] += lev(g, o); s[2] += len(g.split()); s[3] += lev(g.split(), o.split())
            s[4] += 1; s[5] += g == o
    pct = lambda e, n: 100 * (1 - e / max(1, n))
    rows = sorted((k for k in tot if k != 'ALL' and not k.startswith('kind')), key=lambda k: pct(tot[k][1], tot[k][0]))
    print(f"{'font':34}{'lines':>6}{'chars':>9}{'words':>9}{'lines 100%':>12}")
    for k in rows + ['kind: text', 'kind: numbers', 'kind: latin', 'ALL']:
        if k not in tot: continue
        s = tot[k]
        print(f"{k:34}{s[4]:6d}{pct(s[1], s[0]):8.2f}%{pct(s[3], s[2]):8.2f}%{100 * s[5] / s[4]:11.1f}%")
    print('\n(sorted weakest first; truth and output both standardised with the spelling list + look-alike rules)')


if __name__ == '__main__':
    main()
