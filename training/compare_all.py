"""
Our newest model vs image2bichig (tugstugi) vs PaddleOCR-VL-1.8 on the same test lines.
PaddleOCR-VL is not run again (15 s/line): its output from compare_paddlevl.sh
(paddlevl_out.json) is reused, so exactly its 200 lines are scored.

  python compare_all.py --paddle paddlevl_out.json --ours v4b_best.safetensors \
      --theirs image2bichig.pth --repo mongolian-nlp/image2bichig --lexicon lexicon.json --font monbaiti.ttf
"""
import argparse, json
from pathlib import Path

from eval_corrected import recognise
from correct_text import Corrector
from suffix_rules import fix_suffixes
from eval_spell import norm, score
from compare_image2bichig import their_model
from unicode_rules import standardize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--paddle', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--theirs', required=True)
    ap.add_argument('--repo', required=True)
    ap.add_argument('--lexicon', required=True)
    ap.add_argument('--font', required=True)
    a = ap.parse_args()
    d = json.load(open(a.paddle, encoding='utf-8'))
    paths = [Path(p) for p in d['out']]
    # the test text gets the same look-alike rules as the spellchecker (ᠵᠢ->ᠶ᠋ᠢ, ᠹᠸᠩ->ᠹᠧᠩ ...):
    # they only change invisible encoding, and they apply to every model alike
    gt = {p: standardize(Path(str(p)[:-4] + '.gt.txt').read_text(encoding='utf-8').strip())[0] for p in paths}

    ours = recognise(paths, a.ours, 'cpu')
    cor = Corrector(a.lexicon, a.font, join=False)          # v4b writes the suffix space itself
    spell = {p: fix_suffixes(cor.fix(norm(ours[p])))[0] for p in paths}
    run = their_model(Path(a.repo), a.theirs)
    i2b = {p: run(p) for p in paths}

    systems = [('image2bichig (tugstugi)', i2b), ('PaddleOCR-VL-1.8', {p: d['out'][str(p)] for p in paths}),
               ('ours v4b, raw', ours), ('ours v4b, after spellcheck', spell)]
    print(f'{len(paths)} test lines (the same lines for all models)\n')
    print(f"{'':30}{'chars strict':>14}{'words strict':>14}{'chars loose':>13}{'words loose':>13}{'lines 100%':>12}")
    for name, out in systems:
        pairs = [(gt[p], out[p]) for p in paths]
        c, w = score(pairs); cl, wl = score(pairs, loose=True)
        exact = sum(norm(g) == norm(o) for g, o in pairs)
        print(f'{name:30}{c:13.2f}%{w:13.2f}%{cl:12.2f}%{wl:12.2f}%{exact:12d}')
    print('\n(strict = suffix space NNBSP and MVS must be right; loose = ignored; FVS ignored everywhere;\n test text re-encoded with unicode_rules.py look-alike rules)')
    json.dump([{'file': str(p), 'truth': gt[p], 'image2bichig': i2b[p], 'paddle': d['out'][str(p)],
                'raw': ours[p], 'spell': spell[p]} for p in paths],
              open('compare_all_out.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    print('\nexamples (truth / image2bichig / PaddleOCR-VL / ours after spellcheck):')
    for p in paths[:4]:
        for t in (gt[p], i2b[p], d['out'][str(p)], spell[p]):
            print(' ', norm(t))
        print()


if __name__ == '__main__':
    main()
