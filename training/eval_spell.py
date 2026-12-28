"""
Accuracy of the best v3 checkpoint on 500 test lines: raw, after spellcheck
(correct_text.py: suffix-space fix + look-alike spelling), and loose scoring.
Same 500 lines as compare_image2bichig.py (same seed), so the numbers line up.

  bash eval_spell.sh
"""
import argparse, collections, random, re, unicodedata
from pathlib import Path

from eval_corrected import lev, recognise
from correct_text import Corrector
from suffix_rules import fix_suffixes

THEIR_OK = set(chr(c) for c in list(range(0x1800, 0x180F)) + list(range(0x1810, 0x181A))
               + list(range(0x1820, 0x1879)) + list(range(0x1880, 0x18AB)) + [0x202F, 0x20])
FVS = re.compile('[\u180b\u180c\u180d\u180f]')


def norm(s, loose=False, space=False, mvs=False):
    s = FVS.sub('', unicodedata.normalize('NFC', s))
    if loose or space:
        s = s.replace('\u202f', ' ')
    if loose or mvs:
        s = s.replace('\u180e', '')
    return re.sub(r'[ \t\r\n]+', ' ', s).strip()


def score(pairs, loose=False, space=False, mvs=False, split_all=False):
    c = e = w = we = 0
    for g, o in pairs:
        g, o = norm(g, loose, space, mvs), norm(o, loose, space, mvs)
        sp = (lambda t: t.split()) if split_all else (lambda t: t.split(' '))
        gw, ow = sp(g), sp(o)
        c += len(g); e += lev(g, o); w += len(gw); we += lev(gw, ow)
    return 100 * (1 - e / c), 100 * (1 - we / w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--lexicon', required=True)
    ap.add_argument('--font', required=True)
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--no-join', action='store_true', help='model writes NNBSP itself: no suffix joining')
    ap.add_argument('--no-canon', action='store_true', help='old look-alike test (glyph ids only)')
    a = ap.parse_args()
    ok = []
    for p in [Path(x) for x in open(a.list).read().split()]:
        t = Path(str(p)[:-4] + '.gt.txt').read_text(encoding='utf-8').strip()
        if t and set(t) <= THEIR_OK:
            ok.append((p, t))
    random.Random(7).shuffle(ok)
    ok = ok[:a.n]
    out = recognise([p for p, _ in ok], a.model, 'cpu')
    cor = Corrector(a.lexicon, a.font, join=False if a.no_join else None, canon=False)
    raw = [(g, out[p]) for p, g in ok]
    spell = [(g, fix_suffixes(cor.fix(norm(out[p])))[0]) for p, g in ok]
    print(f'{len(ok)} test lines, model {a.model}\n')
    print(f"{'':28}{'characters':>12}{'words':>10}")
    rows = [('raw', raw, {}), ('after spellcheck', spell, {}),
            ('raw, space type ignored', raw, {'space': True}), ('spell, space type ignored', spell, {'space': True}),
            ('raw, MVS ignored', raw, {'mvs': True}), ('spell, MVS ignored', spell, {'mvs': True}),
            ('raw, loose', raw, {'loose': True}), ('after spellcheck, loose', spell, {'loose': True}),
            ('raw, old scoring (Dec 25)', raw, {'split_all': True}), ('spell, old scoring', spell, {'split_all': True})]
    for name, pairs, kw in rows:
        ch, wd = score(pairs, **kw)
        print(f'{name:28}{ch:11.2f}%{wd:9.2f}%')
    print('\n(loose = suffix space vs normal space and MVS ignored; old scoring = NNBSP silently counted as a space)')
    print(f'\nspellchecker: {cor.changed} words changed, {cor.mvs} MVS restored, {cor.suffix_fixed} suffixes fixed, {cor.rules} look-alike rules')
    print('\nspaces (truth / raw / spellchecked), whole test set:')
    for label, ch in [('normal space', ' '), ('suffix space NNBSP', '\u202f'), ('MVS', '\u180e')]:
        t = sum(g.count(ch) for g, _ in raw); r = sum(o.count(ch) for _, o in raw); q = sum(o.count(ch) for _, o in spell)
        print(f'  {label:20}{t:7}{r:7}{q:7}')
    same = sum(norm(g) == norm(o) for g, o in raw)
    only_space = sum(norm(g) != norm(o) and norm(g, loose=True) == norm(o, loose=True) for g, o in raw)
    print(f'  lines exactly right (raw): {same}/{len(raw)};  wrong only in space type/MVS: {only_space}')
    print('\nexamples where spellcheck changed something (truth / raw / spellchecked):')
    k = 0
    for (g, r), (_, s) in zip(raw, spell):
        if norm(r) != norm(s) and k < 6:
            print(' ', norm(g)); print(' ', norm(r)); print(' ', norm(s)); print(); k += 1


if __name__ == '__main__':
    main()
