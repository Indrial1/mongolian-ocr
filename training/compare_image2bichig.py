"""
Compare our Kraken model with tugstugi's image2bichig CRNN on the same test lines.

Only lines whose text image2bichig can produce at all are used (Mongolian letters,
Mongolian punctuation/digits, spaces) - so Latin, Western digits, brackets and dot
leaders, which our model also reads, are left out to keep it fair to them.
Invisible variation selectors (FVS) are ignored for both: they do not change what you see.

  python compare_image2bichig.py --list ~/mongol/v3/val_v3_clean.txt --ours v3_best.safetensors \
         --theirs image2bichig.pth --repo mongolian-nlp/image2bichig --n 500
"""
import argparse, collections, random, re, sys, unicodedata
from pathlib import Path

import cv2, numpy as np, torch

from eval_corrected import lev, recognise

THEIR_OK = set(chr(c) for c in list(range(0x1800, 0x180F)) + list(range(0x1810, 0x181A))
               + list(range(0x1820, 0x1879)) + list(range(0x1880, 0x18AB)) + [0x202F, 0x20])
FVS = re.compile('[\u180b\u180c\u180d\u180f]')


def norm(s, loose=False):
    s = FVS.sub('', unicodedata.normalize('NFC', s))
    if loose:                      # also ignore which space is used and the MVS
        s = s.replace('\u202f', ' ').replace('\u180e', '')
    return re.sub(r'\s+', ' ', s).strip()


def their_model(repo, ckpt):
    sys.path.insert(0, str(repo))
    import ocr as T
    model = T.load_model_from_checkpoint(ckpt, use_gpu=False)
    torch.set_grad_enabled(False)

    def run(path):
        img = cv2.imread(str(path), 0)
        if img.mean() < 100:
            img = 255 - img
        img = T.image_resize(img, height=T.line_size)       # our lines are already rotated like theirs
        x = torch.from_numpy(img / 255).float().unsqueeze(0).unsqueeze(0)
        pred = model(x).softmax(2).max(2)[1][:, 0].numpy()
        out, prev = [], None
        for p in pred:
            ch = T.idx2char[int(p)]
            if ch != 'B' and p != prev:
                out.append(ch)
            prev = p
        return ''.join(out)
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--theirs', required=True)
    ap.add_argument('--repo', required=True)
    ap.add_argument('--n', type=int, default=500)
    a = ap.parse_args()

    paths = [Path(p) for p in open(a.list).read().split()]
    ok = []
    for p in paths:
        gt = Path(str(p)[:-4] + '.gt.txt')
        t = gt.read_text(encoding='utf-8').strip()
        if t and set(t) <= THEIR_OK:
            ok.append((p, t))
    random.Random(7).shuffle(ok)
    ok = ok[:a.n]
    print(f'{len(ok)} test lines (Mongolian-only, from {len(paths)})', flush=True)

    theirs = their_model(Path(a.repo), a.theirs)
    t_out = {}
    for k, (p, _) in enumerate(ok):
        t_out[p] = theirs(p)
        if (k + 1) % 100 == 0: print(f'  image2bichig {k + 1}/{len(ok)}', flush=True)
    o_out = recognise([p for p, _ in ok], a.ours, 'cpu')

    for loose in (False, True):
        tot = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0])
        for p, gt in ok:
            font = p.parent.name.split('_')[0]
            g = norm(gt, loose)
            o, t = norm(o_out[p], loose), norm(t_out[p], loose)
            gw, ow, tw = g.split(), o.split(), t.split()
            for key in (font, 'ALL'):
                s = tot[key]
                s[0] += len(g); s[1] += lev(g, o); s[2] += lev(g, t)
                s[3] += len(gw); s[4] += lev(gw, ow); s[5] += lev(gw, tw)
        print('\n' + ('loose (space type + MVS ignored)' if loose else 'strict (only FVS ignored)'))
        print(f"{'font':10}{'lines':>7}  {'ours chars':>11}{'theirs chars':>13}  {'ours words':>11}{'theirs words':>13}")
        for key in sorted(tot, key=lambda k: (k == 'ALL', k)):
            s = tot[key]
            n = sum(1 for p, _ in ok if key == 'ALL' or p.parent.name.split('_')[0] == key)
            f = lambda e, n: f'{100 * (1 - e / max(1, n)):10.2f}%'
            print(f"{key:10}{n:7}  {f(s[1], s[0])} {f(s[2], s[0])}   {f(s[4], s[3])} {f(s[5], s[3])}")

    ex = ok[:5]
    print('\nexamples (truth / ours / theirs):')
    for p, gt in ex:
        print(' ', norm(gt)); print(' ', norm(o_out[p])); print(' ', norm(t_out[p])); print()


if __name__ == '__main__':
    main()
