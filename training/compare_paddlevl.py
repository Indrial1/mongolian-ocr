"""Score PaddleOCR-VL-1.8 output (paddlevl_out.json) and our model on the same lines.
  python compare_paddlevl.py --json paddlevl_out.json --model v3_best.safetensors --lexicon lexicon.json --font monbaiti.ttf"""
import argparse, json
from pathlib import Path

from eval_corrected import recognise
from correct_text import Corrector
from suffix_rules import fix_suffixes
from eval_spell import norm, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--lexicon', required=True)
    ap.add_argument('--font', required=True)
    a = ap.parse_args()
    d = json.load(open(a.json, encoding='utf-8'))
    paths = [Path(p) for p in d['out']]
    gt = {p: Path(str(p)[:-4] + '.gt.txt').read_text(encoding='utf-8').strip() for p in paths}
    ours = recognise(paths, a.model, 'cpu')
    cor = Corrector(a.lexicon, a.font)
    pv = [(gt[p], d['out'][str(p)]) for p in paths]
    raw = [(gt[p], ours[p]) for p in paths]
    spell = [(gt[p], fix_suffixes(cor.fix(norm(ours[p])))[0]) for p in paths]
    print(f'{len(paths)} test lines (PaddleOCR-VL read them {d["orientation"]})\n')
    print(f"{'':34}{'characters':>12}{'words':>10}")
    for name, pairs in [('PaddleOCR-VL-1.8', pv), ('ours, raw', raw), ('ours, after spellcheck', spell)]:
        for lbl, kw in (('', {}), (', loose', {'loose': True})):
            ch, wd = score(pairs, **kw)
            print(f'{name + lbl:34}{ch:11.2f}%{wd:9.2f}%')
    print('\n(loose = suffix space vs normal space and MVS ignored)\n\nexamples (truth / PaddleOCR-VL / ours after spellcheck):')
    for (g, v), (_, s) in list(zip(pv, spell))[:6]:
        print(' ', norm(g)); print(' ', norm(v)); print(' ', norm(s)); print()


if __name__ == '__main__':
    main()
