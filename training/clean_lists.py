"""Drop training/validation lines whose text contains characters we do not want the
model to learn (Chinese, Japanese, Cyrillic, Greek, IPA, circled numbers ...).
Those come from Chinese words inside the crawled Mongolian text; in the HarfBuzz
fonts they are not even drawn, so the image would not match the text.
  python clean_lists.py train_v3_safe.txt val_v3_safe.txt   ->  *_clean.txt"""
import sys, collections
from pathlib import Path

ALLOWED = set(chr(c) for c in range(0x20, 0x7f))                       # ASCII
ALLOWED |= set(chr(c) for c in range(0x1800, 0x181a))                  # Mongolian punctuation, FVS, MVS, digits
ALLOWED |= set(chr(c) for c in range(0x1820, 0x1843))                  # Mongolian letters (incl. foreign-word letters)
ALLOWED |= set('\u202f\u200c\u200d')                                   # NNBSP, ZWNJ, ZWJ
ALLOWED |= set('éèêëáàâäãåíìîïóòôöõøúùûüçñýÿßæœÉÈÁÀÖÜÄÇÑØ')           # accented Latin (the generator uses these)
ALLOWED |= set('…‥·《》〈〉〔〕“”‘’–—°')                                # punctuation seen in the books

bad = collections.Counter(); kept_chars = collections.Counter()
for lst in sys.argv[1:]:
    out = Path(lst.replace('_safe.txt', '_clean.txt') if '_safe.txt' in lst else lst[:-4] + '_clean.txt')
    keep, drop = [], 0
    for p in open(lst, encoding='utf-8').read().split():
        gt = Path(p[:-4] + '.gt.txt').read_text(encoding='utf-8').strip()
        extra = set(gt) - ALLOWED
        if extra:
            drop += 1; bad.update(extra)
        else:
            keep.append(p); kept_chars.update(gt)
    out.write_text('\n'.join(keep) + '\n', encoding='utf-8')
    print(f'{lst}: kept {len(keep)}, dropped {drop}  ->  {out}')
print('alphabet size now:', len(kept_chars))
print('most common removed characters:', ''.join(c for c, _ in bad.most_common(60)))
